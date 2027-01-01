package tasks

import (
	"context"
	"database/sql"
	"math"

	"github.com/stevecastle/shrike/embedindex"
	"github.com/stevecastle/shrike/embedvec"
)

// Frame vectors live on disk. Estimate the shared visual component using
// bounded indexed seeks instead of scanning the whole library twice. Use
// the same sample for filtered and unfiltered searches, and spread samples
// over both videos and time so title cards don't define the baseline.
func frameCenter(ctx context.Context, db *sql.DB, model string, dim int) ([]float32, error) {
	const budget = 512
	// One read snapshot for the counts and the sparse frame lookups. An
	// indexing job may be appending to the same video during this query.
	tx, err := db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	rows, err := tx.QueryContext(ctx, `SELECT s.id,s.samples,s.resume_ms
		FROM video_index_state s JOIN media m ON m.path=s.media_path
		WHERE s.model=? AND s.window_ms=0 AND s.dim=? AND s.samples>0
		AND s.mtime=coalesce(m.mtime,0) AND s.size=coalesce(m.size,0)
		ORDER BY s.id`, model, dim)
	if err != nil {
		return nil, err
	}
	type source struct{ id, count, last int64 }
	var sources []source
	var total int64
	for rows.Next() {
		var s source
		if err := rows.Scan(&s.id, &s.count, &s.last); err != nil {
			rows.Close()
			return nil, err
		}
		sources = append(sources, s)
		total += s.count
	}
	rows.Close()
	if err := rows.Err(); err != nil || total < embedindex.MinCenterCount {
		return nil, err
	}
	stmt, err := tx.PrepareContext(ctx, `SELECT start_ms,vector FROM video_frame_embedding
		WHERE source=? AND start_ms>=? ORDER BY start_ms LIMIT 1`)
	if err != nil {
		return nil, err
	}
	defer stmt.Close()
	sum := make([]float64, dim)
	var used int
	n := min(total, int64(budget))
	var base int64
	j := 0
	var lastID, lastTime int64
	for i := int64(0); i < n; i++ {
		k := (2*i + 1) * total / (2 * n)
		for k >= base+sources[j].count {
			base += sources[j].count
			j++
		}
		s := sources[j]
		seek := max(int64(0), (k-base)*s.last/max(1, s.count-1))
		var at int64
		var b []byte
		err := stmt.QueryRowContext(ctx, s.id, seek).Scan(&at, &b)
		if err == sql.ErrNoRows {
			continue
		}
		if err != nil {
			return nil, err
		}
		if len(b) != dim || (s.id == lastID && at == lastTime) {
			continue
		}
		lastID, lastTime = s.id, at
		var norm int64
		for _, x := range b {
			y := int64(int8(x))
			norm += y * y
		}
		if norm == 0 {
			continue
		}
		scale := 1 / math.Sqrt(float64(norm))
		for k, x := range b {
			sum[k] += float64(int8(x)) * scale
		}
		used++
	}
	if used < embedindex.MinCenterCount {
		return nil, nil
	}
	mu := make([]float32, dim)
	for i, x := range sum {
		mu[i] = float32(x / float64(used))
	}
	return mu, nil
}

// Match the photo index's centered cosine. For a unit candidate x, compute
// ||x-mu||² as 1+||mu||²-2<x,mu>. No per-frame allocation or dequantization.
type frameSimilarity struct {
	model          string
	query, mean    []float32
	bias, normBase float64
}

func newFrameSimilarity(model string, query, mean []float32) *frameSimilarity {
	if len(mean) == 0 || len(mean) != len(query) {
		return nil
	}
	q := embedvec.Normalize(query)
	for i := range q {
		q[i] -= mean[i]
	}
	if embedvec.Cosine(q, q) < 1e-10 {
		return nil
	}
	q = embedvec.Normalize(q)
	return &frameSimilarity{
		model: model, query: q, mean: mean,
		bias:     float64(embedvec.Cosine(q, mean)),
		normBase: 1 + float64(embedvec.Cosine(mean, mean)),
	}
}

func (s *frameSimilarity) score(dot, meanDot float64) float32 {
	n2 := s.normBase - 2*meanDot
	if n2 < 1e-10 {
		return 0
	}
	return float32(min(1, max(-1, (dot-s.bias)/math.Sqrt(n2))))
}

func (s *frameSimilarity) unit(v []float32) float32 {
	return s.score(float64(embedvec.Cosine(s.query, v)), float64(embedvec.Cosine(s.mean, v)))
}

func (s *frameSimilarity) quantized(b []byte) (float32, int64) {
	var dot, meanDot float64
	var norm int64
	for i, x := range b {
		y := int64(int8(x))
		norm += y * y
		dot += float64(s.query[i]) * float64(y)
		meanDot += float64(s.mean[i]) * float64(y)
	}
	if norm == 0 {
		return 0, 0
	}
	scale := 1 / math.Sqrt(float64(norm))
	return s.score(dot*scale, meanDot*scale), norm
}
