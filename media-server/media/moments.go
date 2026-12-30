package media

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"math"
)

// Video indexes live on disk, ordered by source and presentation time. Keeping
// the model and path once per video makes a scan cheap even for long files.
// Don't rely on foreign_keys being set on every Electron/Go connection.
func initMomentSchema(db *sql.DB) error {
	_, err := db.Exec(`
 CREATE TABLE IF NOT EXISTS video_index_state (
   id INTEGER PRIMARY KEY AUTOINCREMENT,
   media_path TEXT NOT NULL, model TEXT NOT NULL,
   fps REAL NOT NULL, window_ms INTEGER NOT NULL,
   mtime INTEGER NOT NULL, size INTEGER NOT NULL,
   resume_ms INTEGER NOT NULL DEFAULT -1, complete INTEGER NOT NULL DEFAULT 0,
   dim INTEGER NOT NULL DEFAULT 0, samples INTEGER NOT NULL DEFAULT 0,
   UNIQUE(media_path,model)
 );
 CREATE INDEX IF NOT EXISTS video_index_model ON video_index_state(model,id);
 CREATE TABLE IF NOT EXISTS video_frame_embedding (
   source INTEGER NOT NULL, start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
   vector BLOB NOT NULL, PRIMARY KEY(source,start_ms)
 ) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS video_clip_embedding (
   source INTEGER NOT NULL, start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
   vector BLOB NOT NULL, PRIMARY KEY(source,start_ms)
 ) WITHOUT ROWID;
 CREATE TRIGGER IF NOT EXISTS video_index_remove AFTER DELETE ON video_index_state BEGIN
   DELETE FROM video_frame_embedding WHERE source=OLD.id;
   DELETE FROM video_clip_embedding WHERE source=OLD.id;
 END;
 CREATE TRIGGER IF NOT EXISTS video_media_remove AFTER DELETE ON media BEGIN
   DELETE FROM video_index_state WHERE media_path=OLD.path;
 END;
 CREATE TABLE IF NOT EXISTS video_transcript_state (
   id INTEGER PRIMARY KEY AUTOINCREMENT,
   media_path TEXT NOT NULL UNIQUE, model TEXT NOT NULL, digest BLOB NOT NULL,
   mtime INTEGER NOT NULL, size INTEGER NOT NULL,
   dim INTEGER NOT NULL, samples INTEGER NOT NULL
 );
 CREATE TABLE IF NOT EXISTS video_transcript_embedding (
   source INTEGER NOT NULL, start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
   excerpt TEXT NOT NULL, vector BLOB NOT NULL,
   PRIMARY KEY(source,start_ms)
 ) WITHOUT ROWID;
 CREATE TRIGGER IF NOT EXISTS video_transcript_remove AFTER DELETE ON video_transcript_state BEGIN
   DELETE FROM video_transcript_embedding WHERE source=OLD.id;
 END;
 CREATE TRIGGER IF NOT EXISTS video_transcript_media_remove AFTER DELETE ON media BEGIN
   DELETE FROM video_transcript_state WHERE media_path=OLD.path;
 END;
 CREATE TRIGGER IF NOT EXISTS video_transcript_changed AFTER UPDATE OF transcript ON media
 WHEN NEW.transcript IS NOT OLD.transcript BEGIN
   DELETE FROM video_transcript_state WHERE media_path=OLD.path;
 END;`)
	return err
}

type Moment struct {
	StartMS, EndMS int64
	Vector         []float32
}

func ClearMoments(ctx context.Context, db *sql.DB, path, model string) error {
	_, err := db.ExecContext(ctx, "DELETE FROM video_index_state WHERE media_path=? AND model=?", path, model)
	return err
}

// A new generation always gets a fresh id. Work still in flight after clear,
// re-index, or deleting the original cannot be written into its replacement.
func BeginMomentIndex(ctx context.Context, db *sql.DB, path, model string, fps float64, windowMS int64, overwrite bool) (id, resumeMS int64, complete bool, err error) {
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return 0, -1, false, err
	}
	defer tx.Rollback()
	var mtime, size int64
	err = tx.QueryRowContext(ctx, "SELECT coalesce(mtime,0),coalesce(size,0) FROM media WHERE path=?", path).Scan(&mtime, &size)
	if err != nil {
		return 0, -1, false, err
	}
	if !overwrite {
		err = tx.QueryRowContext(ctx, `SELECT id,resume_ms,complete FROM video_index_state
    WHERE media_path=? AND model=? AND mtime=? AND size=? AND fps=? AND window_ms=?`, path, model, mtime, size, fps, windowMS).Scan(&id, &resumeMS, &complete)
		if err == nil {
			return id, resumeMS, complete, nil
		}
		if !errors.Is(err, sql.ErrNoRows) {
			return 0, -1, false, err
		}
	}
	if _, err = tx.ExecContext(ctx, "DELETE FROM video_index_state WHERE media_path=? AND model=?", path, model); err != nil {
		return 0, -1, false, err
	}
	err = tx.QueryRowContext(ctx, `INSERT INTO video_index_state(media_path,model,fps,window_ms,mtime,size)
  VALUES(?,?,?,?,?,?) RETURNING id`, path, model, fps, windowMS, mtime, size).Scan(&id)
	if err != nil {
		return 0, -1, false, err
	}
	return id, -1, false, tx.Commit()
}

// Symmetric per-vector int8 quantization. Cosine divides by the stored
// vector's own length, so the scale cancels. One byte per dimension.
func quantizeMoment(v []float32) ([]byte, error) {
	var peak float64
	for _, x := range v {
		peak = math.Max(peak, math.Abs(float64(x)))
	}
	if !(peak > 0) || math.IsInf(peak, 0) {
		return nil, errors.New("invalid moment vector")
	}
	b := make([]byte, len(v))
	for i, x := range v {
		b[i] = byte(int8(math.Round(127 * float64(x) / peak)))
	}
	return b, nil
}

func momentTable(motion bool) string {
	if motion {
		return "video_clip_embedding"
	}
	return "video_frame_embedding"
}

func SaveMoments(ctx context.Context, db *sql.DB, id int64, batch []Moment, complete bool) error {
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	var motion bool
	var dim int
	var last int64
	if err = tx.QueryRowContext(ctx, "SELECT window_ms>0,dim,resume_ms FROM video_index_state WHERE id=?", id).Scan(&motion, &dim, &last); err != nil {
		return err
	}
	stmt, err := tx.PrepareContext(ctx, "INSERT INTO "+momentTable(motion)+"(source,start_ms,end_ms,vector) VALUES(?,?,?,?)")
	if err != nil {
		return err
	}
	defer stmt.Close()
	for _, m := range batch {
		if dim == 0 {
			dim = len(m.Vector)
		}
		if len(m.Vector) != dim || m.StartMS <= last || m.EndMS < m.StartMS {
			return fmt.Errorf("invalid moment at %d ms (previous %d, dimension %d)", m.StartMS, last, dim)
		}
		b, err := quantizeMoment(m.Vector)
		if err != nil {
			return err
		}
		if _, err = stmt.ExecContext(ctx, id, m.StartMS, m.EndMS, b); err != nil {
			return err
		}
		last = m.StartMS
	}
	if _, err = tx.ExecContext(ctx, "UPDATE video_index_state SET resume_ms=?,complete=?,dim=?,samples=samples+? WHERE id=?", last, complete, dim, len(batch), id); err != nil {
		return err
	}
	return tx.Commit()
}

type MomentSource struct {
	ID       int64
	Path     string
	FPS      float64
	WindowMS int64
}

// Scan in temporal order with bounded memory. Filter at the source level so
// restrictive library filters can skip entire ranges of the vector index.
func ScanMoments(ctx context.Context, db *sql.DB, model string, motion bool, allowed func(string) bool, visit func(MomentSource, int64, int64, []byte, string) error) error {
	sourcesSQL := `SELECT s.id,s.media_path,s.fps,s.window_ms FROM video_index_state s
  JOIN media m ON m.path=s.media_path WHERE s.model=? AND (s.window_ms>0)=? AND s.samples>0
  AND s.mtime=coalesce(m.mtime,0) AND s.size=coalesce(m.size,0) ORDER BY s.id`
	args := []any{model, motion}
	samplesSQL := "SELECT start_ms,end_ms,vector FROM " + momentTable(motion) + " WHERE source=? ORDER BY start_ms"
	if model == TranscriptModel {
		sourcesSQL = `SELECT s.id,s.media_path,0,0 FROM video_transcript_state s
   JOIN media m ON m.path=s.media_path WHERE s.model=? AND s.mtime=coalesce(m.mtime,0)
   AND s.size=coalesce(m.size,0) ORDER BY s.id`
		samplesSQL = "SELECT start_ms,end_ms,vector,excerpt FROM video_transcript_embedding WHERE source=? ORDER BY start_ms"
		args = []any{model}
	}
	rows, err := db.QueryContext(ctx, sourcesSQL, args...)
	if err != nil {
		return err
	}
	var sources []MomentSource
	for rows.Next() {
		var s MomentSource
		if err := rows.Scan(&s.ID, &s.Path, &s.FPS, &s.WindowMS); err != nil {
			rows.Close()
			return err
		}
		if allowed == nil || allowed(s.Path) {
			sources = append(sources, s)
		}
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return err
	}
	if len(sources) == 0 {
		return nil
	}
	stmt, err := db.PrepareContext(ctx, samplesSQL)
	if err != nil {
		return err
	}
	defer stmt.Close()
	for _, s := range sources {
		rows, err := stmt.QueryContext(ctx, s.ID)
		if err != nil {
			return err
		}
		for rows.Next() {
			var start, end int64
			var blob sql.RawBytes
			var excerpt string
			if model == TranscriptModel {
				err = rows.Scan(&start, &end, &blob, &excerpt)
			} else {
				err = rows.Scan(&start, &end, &blob)
			}
			if err != nil {
				rows.Close()
				return err
			}
			if err := visit(s, start, end, blob, excerpt); err != nil {
				rows.Close()
				return err
			}
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return err
		}
	}
	return ctx.Err()
}
