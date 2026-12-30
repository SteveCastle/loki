package media

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"io"
	"os"
)

type mergeVector struct {
	model, profile string
	dim            int
	data           []byte
	created        sql.NullInt64
	source         string
	stamp          EmbeddingSource
}

// Only read full bytes for files offering a compatible model that the
// survivor lacks. Hash outside the write transaction, once per file.
func mergeCandidates(ctx context.Context, db *sql.DB, target string, sources []string) (EmbeddingSource, map[string]mergeVector, map[string]bool, error) {
	candidates := make(map[string]mergeVector)
	missing := make(map[string]bool)
	targetRev, targetErr := LocalEmbeddingSource(target)
	digest := func(path string, expected EmbeddingSource) ([32]byte, bool) {
		var result [32]byte
		f, err := os.Open(path)
		if err != nil {
			return result, false
		}
		defer f.Close()
		h := sha256.New()
		if n, err := io.Copy(h, f); err != nil || n != expected.Size {
			return result, false
		}
		now, err := LocalEmbeddingSource(path)
		if err != nil || now != expected {
			return result, false
		}
		copy(result[:], h.Sum(nil))
		return result, true
	}
	var targetHash [32]byte
	hashed := false
	stmt, err := db.PrepareContext(ctx, `SELECT model,profile,dim,vector,created_at,source_size,source_ns FROM media_embedding e
  WHERE media_path=? AND NOT EXISTS(SELECT 1 FROM media_embedding t WHERE t.media_path=? AND t.model=e.model)`)
	if err != nil {
		return targetRev, nil, nil, err
	}
	defer stmt.Close()
	for _, path := range sources {
		rows, err := stmt.QueryContext(ctx, path, target)
		if err != nil {
			return targetRev, nil, nil, err
		}
		var potential []mergeVector
		source, statErr := LocalEmbeddingSource(path)
		for rows.Next() {
			var row mergeVector
			var size, ns sql.NullInt64
			if err = rows.Scan(&row.model, &row.profile, &row.dim, &row.data, &row.created, &size, &ns); err != nil {
				rows.Close()
				return targetRev, nil, nil, err
			}
			if _, have := candidates[row.model]; have {
				continue
			}
			if EmbeddingDimension(row.model) > 0 {
				missing[row.model] = true
			}
			if statErr != nil || targetErr != nil || source.Size != targetRev.Size || source.Size == 0 ||
				size.Valid && size.Int64 != source.Size || ns.Valid && ns.Int64 != source.ModifiedNS ||
				!TransferableEmbedding(row.model, row.profile, row.dim, row.data) {
				continue
			}
			row.source, row.stamp = path, source
			potential = append(potential, row)
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return targetRev, nil, nil, err
		}
		if len(potential) == 0 {
			continue
		}
		if !hashed {
			targetHash, hashed = digest(target, targetRev)
			if !hashed {
				targetErr = ErrEmbeddingChanged
				continue
			}
		}
		if hash, ok := digest(path, source); ok && hash == targetHash {
			for _, row := range potential {
				candidates[row.model] = row
			}
		}
	}
	return targetRev, candidates, missing, nil
}

func transferMergeVectors(tx *sql.Tx, target string, rev EmbeddingSource, candidates map[string]mergeVector, missing map[string]bool) (int64, error) {
	var count int64
	current, err := LocalEmbeddingSource(target)
	if err == nil && current == rev {
		for model, row := range candidates {
			if now, err := LocalEmbeddingSource(row.source); err != nil || now != row.stamp {
				continue
			}
			res, err := tx.Exec(`INSERT OR IGNORE INTO media_embedding(media_path,model,dim,vector,created_at,profile,source_size,source_ns)
    VALUES(?,?,?,?,?,?,?,?)`, target, model, row.dim, row.data, row.created, row.profile, current.Size, current.ModifiedNS)
			if err != nil {
				return 0, err
			}
			n, err := res.RowsAffected()
			if err != nil {
				return 0, err
			}
			count += n
			delete(missing, model)
		}
	}
	if count > 0 {
		if _, err := tx.Exec("INSERT INTO embedding_changes(media_path) VALUES(?)", target); err != nil {
			return 0, err
		}
	}
	for model := range missing {
		if _, err := tx.Exec("INSERT OR IGNORE INTO embedding_repairs(media_path,model) VALUES(?,?)", target, model); err != nil {
			return 0, err
		}
	}
	return count, nil
}
