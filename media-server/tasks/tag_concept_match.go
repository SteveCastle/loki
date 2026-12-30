package tasks

import (
	"context"
	"database/sql"
	"errors"
	"math"
)

// Fetch the exact same signed int8 row used by ScanMoments. Look it up
// again when training, since the source may have changed while queued.
func indexedConceptVector(ctx context.Context, db interface {
	QueryRowContext(context.Context, string, ...any) *sql.Row
}, sample ConceptSample) ([]float32, error) {
	m := sample.Match
	table, dimension := "video_frame_embedding", TextSearchModel().Dim
	if m.Mode == "video" {
		table, dimension = "video_clip_embedding", temporalConceptDim
	}
	var raw []byte
	err := db.QueryRowContext(ctx, `SELECT e.vector FROM video_index_state s
		JOIN media f ON f.path=s.media_path JOIN `+table+` e ON e.source=s.id
		WHERE s.media_path=? AND s.model=? AND (s.window_ms>0)=? AND s.samples>0
		AND s.mtime=coalesce(f.mtime,0) AND s.size=coalesce(f.size,0)
		AND e.start_ms=? AND e.end_ms=?`, sample.Path, m.Model, m.Mode == "video", m.StartMS, m.EndMS).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, errors.New("the selected video sample is no longer indexed. Refresh the search and select it again")
	}
	if err != nil {
		return nil, err
	}
	if len(raw) != dimension {
		return nil, errors.New("unexpected indexed training vector dimension")
	}
	var norm float64
	for _, b := range raw {
		v := float64(int8(b))
		norm += v * v
	}
	if norm == 0 {
		return nil, errors.New("empty indexed training vector")
	}
	v := make([]float32, dimension)
	scale := 1 / math.Sqrt(norm)
	for i, b := range raw {
		v[i] = float32(float64(int8(b)) * scale)
	}
	return v, nil
}
