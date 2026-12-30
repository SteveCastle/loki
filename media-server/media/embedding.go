package media

import (
	"database/sql"
	"errors"
	"strings"

	"github.com/stevecastle/shrike/embedvec"
)

// StoredEmbedding pairs a media path with its decoded vector.
type StoredEmbedding struct {
	Path string
	Vec  []float32
}

// UpsertEmbedding writes (or replaces) the embedding for path under model.
func UpsertEmbedding(db *sql.DB, path, model string, vec []float32, createdAt int64) error {
	if !embedvec.Valid(vec, EmbeddingDimension(model)) {
		return errors.New("invalid embedding")
	}
	_, err := db.Exec(
		`INSERT INTO media_embedding (media_path, model, dim, vector, created_at)
		 VALUES (?,?,?,?,?)
		 ON CONFLICT(media_path, model)
		 DO UPDATE SET dim=excluded.dim, vector=excluded.vector, created_at=excluded.created_at,
         source_size=NULL, source_ns=NULL, profile=''`,
		path, model, len(vec), embedvec.Encode(vec), createdAt,
	)
	return err
}

// HasEmbedding reports whether path already has an embedding for model.
func HasEmbedding(db *sql.DB, path, model string) (bool, error) {
	_, ok, err := GetEmbedding(db, path, model)
	return ok, err
}

// GetEmbedding returns the decoded vector for path/model.
func GetEmbedding(db *sql.DB, path, model string) ([]float32, bool, error) {
	var blob []byte
	var size, ns sql.NullInt64
	var dim int
	var profile string
	err := db.QueryRow(
		`SELECT vector, dim, profile, source_size, source_ns FROM media_embedding WHERE media_path=? AND model=?`,
		path, model,
	).Scan(&blob, &dim, &profile, &size, &ns)
	if err != nil && strings.Contains(err.Error(), "no such column: profile") {
		err = db.QueryRow("SELECT vector,dim FROM media_embedding WHERE media_path=? AND model=?", path, model).Scan(&blob, &dim)
	}
	if err == sql.ErrNoRows {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	if profile != "" && profile != EmbeddingProfile(model) || EmbeddingDimension(model) > 0 && dim != EmbeddingDimension(model) {
		return nil, false, nil
	}
	v, err := embedvec.DecodeChecked(blob, dim)
	if err != nil || dim <= 0 {
		return nil, false, nil
	}
	// A disconnected volume is still searchable. A changed local file
	// invalidates all its profiles, including live in-memory candidates.
	if !strings.HasPrefix(path, "s3://") {
		if current, e := LocalEmbeddingSource(path); e == nil {
			if size.Valid && ns.Valid {
				if current.Size != size.Int64 || current.ModifiedNS != ns.Int64 {
					return nil, false, invalidateEmbeddingSource(db, path, current)
				}
			} else if profile == "" {
				// Check old rows against what the library knew about this source.
				// Avoid interpreting a volume being offline as a replacement.
				var oldSize, mtime int64
				if db.QueryRow("SELECT coalesce(size,0),cast(coalesce(mtime,0) AS INTEGER) FROM media WHERE path=?", path).Scan(&oldSize, &mtime) == nil &&
					(oldSize > 0 && oldSize != current.Size || mtime > 0 && (mtime < current.ModifiedNS/1000000-1 || mtime > current.ModifiedNS/1000000+1)) {
					return nil, false, invalidateEmbeddingSource(db, path, current)
				}
			}
		}
	}
	return v, true, nil
}

// GetEmbeddingsForPaths returns the stored embeddings for the given paths
// under model, keyed by path (absent = not embedded). Batched IN queries so
// large path sets stay under SQLite's bind-variable cap.
func GetEmbeddingsForPaths(db *sql.DB, model string, paths []string) (map[string][]float32, error) {
	out := make(map[string][]float32, len(paths))
	const batch = 500
	for lo := 0; lo < len(paths); lo += batch {
		hi := lo + batch
		if hi > len(paths) {
			hi = len(paths)
		}
		chunk := paths[lo:hi]
		placeholders := make([]byte, 0, len(chunk)*2)
		args := make([]any, 0, len(chunk)+1)
		args = append(args, model)
		for i, p := range chunk {
			if i > 0 {
				placeholders = append(placeholders, ',')
			}
			placeholders = append(placeholders, '?')
			args = append(args, p)
		}
		base := ` FROM media_embedding WHERE model = ? AND media_path IN (` + string(placeholders) + `)`
		rows, err := db.Query("SELECT media_path, vector, dim, profile"+base, args...)
		if err != nil && strings.Contains(err.Error(), "no such column: profile") {
			rows, err = db.Query("SELECT media_path, vector, dim, ''"+base, args...)
		}
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var path string
			var blob []byte
			var dim int
			var profile string
			if err := rows.Scan(&path, &blob, &dim, &profile); err != nil {
				rows.Close()
				return nil, err
			}
			if profile != "" && profile != EmbeddingProfile(model) || EmbeddingDimension(model) > 0 && dim != EmbeddingDimension(model) {
				continue
			}
			v, err := embedvec.DecodeChecked(blob, dim)
			if err != nil || dim <= 0 {
				continue
			}
			out[path] = v
		}
		if err := rows.Err(); err != nil {
			rows.Close()
			return nil, err
		}
		rows.Close()
	}
	return out, nil
}

// LoadAllEmbeddings materializes valid vectors for consumers that need the
// complete dataset. Index builds and similarity scans use StreamEmbeddings.
func LoadAllEmbeddings(db *sql.DB, model string) ([]StoredEmbedding, error) {
	var out []StoredEmbedding
	err := StreamEmbeddings(db, model, 0, func(path string, v []float32) {
		if v != nil {
			out = append(out, StoredEmbedding{Path: path, Vec: v})
		}
	})
	return out, err
}
