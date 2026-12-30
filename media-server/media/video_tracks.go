package media

import (
	"context"
	"database/sql"
	"errors"
)

type VideoTrack struct {
	Kind      string  `json:"kind"`
	Model     string  `json:"model"`
	Complete  bool    `json:"complete"`
	Stale     bool    `json:"stale"`
	FPS       float64 `json:"fps"`
	WindowMS  int64   `json:"windowMs"`
	Dim       int64   `json:"dim"`
	Samples   int64   `json:"samples"`
	LastEndMS *int64  `json:"lastEndMs"`
	Bytes     int64   `json:"bytes"`
}

// VideoTracksForPath reads only indexed metadata. Each last-sample lookup
// walks the (source,start_ms) primary key backwards by one row. Transcript
// replacement is atomic, so only visual tracks can be partially complete.
func VideoTracksForPath(ctx context.Context, db *sql.DB, path string) ([]VideoTrack, bool, error) {
	tracks := []VideoTrack{}
	tx, err := db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return nil, false, err
	}
	defer tx.Rollback()
	var hasTranscript bool
	err = tx.QueryRowContext(ctx, `SELECT trim(coalesce(transcript,''),char(9,10,11,12,13,32))<>''
		FROM media WHERE path=?`, path).Scan(&hasTranscript)
	if errors.Is(err, sql.ErrNoRows) {
		return tracks, false, nil
	}
	if err != nil {
		return nil, false, err
	}

	// Match ScanMoments' SQL checks, including legacy fractional mtimes.
	// A partial index can already contain usable samples.
	rows, err := tx.QueryContext(ctx, `
		SELECT CASE WHEN s.window_ms>0 THEN 'motion' ELSE 'frames' END AS kind,
			s.model,s.complete,s.fps,s.window_ms,s.dim,s.samples,
			s.mtime<>coalesce(m.mtime,0) OR s.size<>coalesce(m.size,0),
			CASE WHEN s.window_ms>0 THEN
				(SELECT end_ms FROM video_clip_embedding WHERE source=s.id ORDER BY start_ms DESC LIMIT 1)
			ELSE
				(SELECT end_ms FROM video_frame_embedding WHERE source=s.id ORDER BY start_ms DESC LIMIT 1)
			END
		FROM video_index_state s JOIN media m ON m.path=s.media_path WHERE s.media_path=?
		UNION ALL
		SELECT 'transcript',s.model,1,0,0,s.dim,s.samples,
			s.mtime<>coalesce(m.mtime,0) OR s.size<>coalesce(m.size,0),
			(SELECT end_ms FROM video_transcript_embedding WHERE source=s.id ORDER BY start_ms DESC LIMIT 1)
		FROM video_transcript_state s JOIN media m ON m.path=s.media_path WHERE s.media_path=?
		ORDER BY kind, model`, path, path)
	if err != nil {
		return nil, false, err
	}
	defer rows.Close()
	for rows.Next() {
		var track VideoTrack
		if err := rows.Scan(&track.Kind, &track.Model, &track.Complete, &track.FPS, &track.WindowMS,
			&track.Dim, &track.Samples, &track.Stale, &track.LastEndMS); err != nil {
			return nil, false, err
		}
		track.Bytes = track.Dim * track.Samples // int8 vector payload, excluding SQLite overhead
		tracks = append(tracks, track)
	}
	return tracks, hasTranscript, rows.Err()
}
