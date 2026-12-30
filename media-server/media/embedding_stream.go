package media

import (
	"context"
	"database/sql"
	"math"
	"strings"

	"github.com/stevecastle/shrike/embedvec"
)

// StreamEmbeddings pages along (model,rowid) using idx_media_embedding_model.
// Close each cursor before calling out so writers can progress even on a
// single connection. A corrupt row is reported as (path,nil), never as a
// fatal scan error. A zero dim uses the registered model dimension, if known.
func StreamEmbeddings(db *sql.DB, model string, dim int, visit func(path string, vec []float32)) error {
	return StreamEmbeddingsContext(context.Background(), db, model, dim, visit)
}

func StreamEmbeddingsContext(ctx context.Context, db *sql.DB, model string, dim int, visit func(path string, vec []float32)) error {
	if dim == 0 {
		dim = EmbeddingDimension(model)
	}
	const selectRows = `SELECT e.rowid, e.media_path,
		CASE WHEN typeof(e.dim)='integer' AND typeof(e.vector)='blob' THEN e.dim END, e.vector
		FROM media_embedding e WHERE e.model=? AND e.rowid>? AND e.rowid<=?`
	const page = " ORDER BY e.rowid LIMIT 512"
	const compatible = " AND (e.profile='' OR e.profile=?)"
	var high sql.NullInt64
	if err := db.QueryRowContext(ctx, "SELECT max(rowid) FROM media_embedding WHERE model=?", model).Scan(&high); err != nil || !high.Valid {
		return err
	}
	last := int64(math.MinInt64)
	profile := EmbeddingProfile(model)
	legacy := false
	batch := make([]StoredEmbedding, 0, 512)
	for last < high.Int64 {
		var rows *sql.Rows
		var err error
		if !legacy {
			rows, err = db.QueryContext(ctx, selectRows+compatible+page, model, last, high.Int64, profile)
			legacy = err != nil && strings.Contains(err.Error(), "no such column: e.profile")
		}
		if legacy {
			rows, err = db.QueryContext(ctx, selectRows+page, model, last, high.Int64)
		}
		if err != nil {
			return err
		}
		batch = batch[:0]
		for rows.Next() {
			var item StoredEmbedding
			var blob sql.RawBytes
			var stored sql.NullInt64
			if err := rows.Scan(&last, &item.Path, &stored, &blob); err != nil {
				rows.Close()
				return err
			}
			if stored.Int64 > 0 && stored.Int64 == int64(len(blob)/4) && len(blob)%4 == 0 {
				item.Vec, _ = embedvec.DecodeChecked(blob, dim)
			}
			batch = append(batch, item)
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return err
		}
		if len(batch) == 0 {
			break
		}
		for _, item := range batch {
			if err := ctx.Err(); err != nil {
				return err
			}
			visit(item.Path, item.Vec)
		}
	}
	return ctx.Err()
}
