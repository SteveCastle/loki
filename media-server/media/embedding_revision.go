package media

import (
	"database/sql"
	"errors"
	"fmt"
	"log"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/stevecastle/shrike/embedvec"
)

// The tasks package registers immutable encoder profiles during init. Unknown
// models can still be exchanged by version, but cannot be generated here.
type EncoderProfile struct {
	Revision string
	Dim      int
}

var profiles = map[string]EncoderProfile{}

func RegisterEmbeddingProfile(id string, p EncoderProfile) { profiles[id] = p }
func EmbeddingProfile(id string) string                    { return profiles[id].Revision }
func EmbeddingDimension(id string) int                     { return profiles[id].Dim }

// New columns have constant defaults so SQLite need not rewrite the library.
// Legacy vectors remain available until a source changes or is re-embedded.
func initializeEmbeddingRevisions(db *sql.DB) error {
	for _, spec := range []string{"profile TEXT NOT NULL DEFAULT ''", "source_ns INTEGER", "source_size INTEGER"} {
		var found bool
		if err := db.QueryRow("SELECT EXISTS(SELECT 1 FROM pragma_table_info('media_embedding') WHERE name=?)", strings.Fields(spec)[0]).Scan(&found); err != nil {
			return err
		}
		if !found {
			if _, err := db.Exec("ALTER TABLE media_embedding ADD COLUMN " + spec); err != nil {
				return err
			}
		}
	}
	// Ingest, desktop and server operations share this database. Keep the
	// invalidation and its notification in the same transaction as the edit.
	// Backfilling unknown metadata is not by itself evidence of a file change.
	const stale = `media_path=NEW.path AND (
      source_ns IS NULL OR source_size IS NULL OR
      (NEW.size>0 AND NEW.size<>source_size) OR
      (NEW.mtime>0 AND abs(NEW.mtime-source_ns/1000000)>1))`
	_, err := db.Exec(`
 CREATE TABLE IF NOT EXISTS embedding_changes(id INTEGER PRIMARY KEY AUTOINCREMENT, media_path TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS embedding_repairs(media_path TEXT NOT NULL,model TEXT NOT NULL,PRIMARY KEY(media_path,model));
 CREATE TABLE IF NOT EXISTS embedding_profiles(model TEXT PRIMARY KEY, dim INTEGER NOT NULL, profile TEXT NOT NULL);
 CREATE TRIGGER IF NOT EXISTS invalidate_photo_revision AFTER UPDATE OF mtime,size ON media
 WHEN (NEW.mtime>0 AND OLD.mtime>0 AND abs(cast(NEW.mtime AS INTEGER)-cast(OLD.mtime AS INTEGER))>1)
   OR (NEW.size>0 AND OLD.size>0 AND NEW.size<>OLD.size)
 BEGIN
   INSERT INTO embedding_changes(media_path)
   SELECT NEW.path WHERE EXISTS(SELECT 1 FROM media_embedding WHERE media_path=NEW.path);
   INSERT INTO embedding_repairs(media_path,model)
   SELECT NEW.path,model FROM media_embedding
    WHERE model IN (SELECT model FROM embedding_profiles) AND ` + stale + `
    ON CONFLICT DO NOTHING;
   DELETE FROM media_embedding WHERE ` + stale + `;
 END;`)
	if err != nil {
		return err
	}
	for model, p := range profiles {
		if _, err = db.Exec(`INSERT INTO embedding_profiles(model,dim,profile) VALUES(?,?,?)
		 ON CONFLICT(model) DO UPDATE SET dim=excluded.dim,profile=excluded.profile WHERE profile<>excluded.profile OR dim<>excluded.dim`, model, p.Dim, p.Revision); err != nil {
			return err
		}
	}
	return err
}

// Portable and merged vectors must agree with both their declared dimension
// and a known local encoder's dimension. A blank legacy profile may be kept.
func TransferableEmbedding(model, profile string, dim int, blob []byte) bool {
	if model == "" || dim <= 0 || len(blob)/4 != dim || (EmbeddingDimension(model) > 0 && EmbeddingDimension(model) != dim) || (profile != "" && profile != EmbeddingProfile(model)) {
		return false
	}
	_, err := embedvec.DecodeChecked(blob, dim)
	return err == nil
}

var embeddingChangeHook func(*sql.DB, string)
var syncChangesMu sync.Mutex

func SetEmbeddingChangeHook(fn func(*sql.DB, string)) { embeddingChangeHook = fn }

// SyncEmbeddingChanges delivers durable cross-process invalidations without
// polling files on every vector search. Close each read before callbacks,
// including for single-connection libraries. A new edit gets a new sequence.
func SyncEmbeddingChanges(db *sql.DB, model string) {
	if db == nil || model == "" || embeddingChangeHook == nil {
		return
	}
	syncChangesMu.Lock()
	defer syncChangesMu.Unlock()
	for {
		rows, err := db.Query("SELECT id,media_path FROM embedding_changes ORDER BY id LIMIT 512")
		if err != nil {
			return
		}
		var last int64
		paths := map[string]struct{}{}
		for rows.Next() {
			var path string
			if err := rows.Scan(&last, &path); err != nil {
				rows.Close()
				return
			}
			paths[path] = struct{}{}
		}
		rows.Close()
		if rows.Err() != nil || last == 0 {
			return
		}
		for path := range paths {
			embeddingChangeHook(db, path)
		}
		if _, err := db.Exec("DELETE FROM embedding_changes WHERE id<=?", last); err != nil {
			log.Printf("defer embedding invalidation: %v", err)
			return
		}
	}
}

// EmbeddingSource is a local revision or the last observed object-store
// revision. Never use a temporary download's timestamps as object identity.
type EmbeddingSource struct{ Size, ModifiedNS int64 }

func LocalEmbeddingSource(path string) (EmbeddingSource, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return EmbeddingSource{}, err
	}
	if !fi.Mode().IsRegular() {
		return EmbeddingSource{}, errors.New("embedding requires a regular file")
	}
	return EmbeddingSource{fi.Size(), fi.ModTime().UnixNano()}, nil
}
func CaptureEmbeddingSource(db *sql.DB, path string) (EmbeddingSource, error) {
	if !strings.HasPrefix(path, "s3://") {
		return LocalEmbeddingSource(path)
	}
	var s EmbeddingSource
	err := db.QueryRow("SELECT coalesce(size,0),cast(coalesce(mtime,0) AS INTEGER)*1000000 FROM media WHERE path=?", path).Scan(&s.Size, &s.ModifiedNS)
	return s, err
}

var ErrEmbeddingChanged = errors.New("source changed while embedding, retry with the current file")

// A local query can come from the filesystem browser before the file has
// a media row. A stable vector can still be used for this request only.
var ErrEmbeddingUntracked = errors.New("embedding source is not in the library")

func invalidateEmbeddingSource(db *sql.DB, path string, current EmbeddingSource) error {
	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err = tx.Exec("INSERT INTO embedding_changes(media_path) VALUES(?)", path); err != nil {
		return err
	}
	if now, err := LocalEmbeddingSource(path); err != nil || now != current {
		return ErrEmbeddingChanged
	}
	if _, err = tx.Exec(`INSERT OR IGNORE INTO embedding_repairs(media_path,model)
     SELECT e.media_path,e.model FROM media_embedding e JOIN embedding_profiles p ON p.model=e.model
     WHERE e.media_path=? AND e.source_ns IS NOT NULL AND (e.source_size IS NOT ? OR e.source_ns IS NOT ?)`, path, current.Size, current.ModifiedNS); err != nil {
		return err
	}
	if _, err = tx.Exec("DELETE FROM media_embedding WHERE media_path=? AND (source_size IS NOT ? OR source_ns IS NOT ?)", path, current.Size, current.ModifiedNS); err != nil {
		return err
	}
	return tx.Commit()
}

// UpsertEmbeddingForSource is the publication boundary for workers. The
// pre-encode snapshot must still describe the same file at commit time.
func UpsertEmbeddingForSource(db *sql.DB, path, model string, v []float32, source EmbeddingSource) error {
	if !embedvec.Valid(v, EmbeddingDimension(model)) {
		return fmt.Errorf("invalid vector for %s", model)
	}
	now, err := CaptureEmbeddingSource(db, path)
	if err != nil {
		return err
	}
	if source != now {
		return ErrEmbeddingChanged
	}
	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	// Take the writer lock before checking the revision one last time.
	result, err := tx.Exec(`INSERT INTO media_embedding(media_path,model,dim,vector,created_at,profile,source_ns,source_size)
 SELECT path,?,?,?,?,?,?,? FROM media WHERE path=?
 AND (?=0 OR (coalesce(size,0)=? AND cast(coalesce(mtime,0) AS INTEGER)*1000000=?))
 ON CONFLICT(media_path,model) DO UPDATE SET dim=excluded.dim,vector=excluded.vector,
 created_at=excluded.created_at,profile=excluded.profile,source_ns=excluded.source_ns,source_size=excluded.source_size`,
		model, len(v), embedvec.Encode(v), time.Now().UnixMilli(), EmbeddingProfile(model), source.ModifiedNS, source.Size,
		path, strings.HasPrefix(path, "s3://"), source.Size, source.ModifiedNS)
	if err != nil {
		return err
	}
	n, err := result.RowsAffected()
	if err != nil {
		return err
	}
	if n != 1 {
		// The INSERT SELECT requires an existing media row. For local files
		// the only other condition is the filesystem revision, checked again
		// here while holding the writer lock. Never resurrect a moved item.
		if n == 0 && !strings.HasPrefix(path, "s3://") {
			if latest, statErr := LocalEmbeddingSource(path); statErr == nil && latest == source {
				return ErrEmbeddingUntracked
			}
		}
		return ErrEmbeddingChanged
	}
	if _, err = tx.Exec("DELETE FROM embedding_repairs WHERE media_path=? AND model=?", path, model); err != nil {
		return err
	}
	if !strings.HasPrefix(path, "s3://") {
		now, err = LocalEmbeddingSource(path)
		if err != nil || now != source {
			return ErrEmbeddingChanged
		}
	}
	return tx.Commit()
}
