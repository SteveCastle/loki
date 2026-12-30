package media

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"errors"
	"strings"
)

// Increment the version for incompatible changes to cue parsing or encoding.
const TranscriptModel = "clipstral-1b-bfdaf7bd/transcript-v1"

type TranscriptMoment struct {
	StartMS, EndMS int64
	Text           string
	Vector         []float32
}

func ReadTranscriptSource(ctx context.Context, db *sql.DB, path string) (string, error) {
	var text string
	err := db.QueryRowContext(ctx, "SELECT coalesce(transcript,'') FROM media WHERE path=?", path).Scan(&text)
	return text, err
}

// StoreMissingTranscript fills an empty library copy, preserving any existing
// index of this exact text. The video_transcript_changed trigger normally
// invalidates all cues on UPDATE. Move a matching row out of its scope only
// inside this transaction. Readers never see the temporary key.
func StoreMissingTranscript(ctx context.Context, db *sql.DB, path, previous, text string) error {
	if strings.TrimSpace(previous) != "" || strings.TrimSpace(text) == "" {
		return errors.New("expected a missing library transcript and nonempty captions")
	}
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	digest := sha256.Sum256([]byte(text))
	var id int64
	err = tx.QueryRowContext(ctx, `UPDATE video_transcript_state
 SET media_path=hex(randomblob(16)) WHERE media_path=? AND digest=? RETURNING id`, path, digest[:]).Scan(&id)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return err
	}
	preserve := err == nil
	result, err := tx.ExecContext(ctx, "UPDATE media SET transcript=? WHERE path=? AND coalesce(transcript,'')=?", text, path, previous)
	if err != nil {
		return err
	}
	n, err := result.RowsAffected()
	if err != nil {
		return err
	}
	if n != 1 {
		return errors.New("media or transcript changed during transcription, rerun indexing")
	}
	if preserve {
		if _, err := tx.ExecContext(ctx, "UPDATE video_transcript_state SET media_path=? WHERE id=?", path, id); err != nil {
			return err
		}
	}
	return tx.Commit()
}

func ClearTranscriptMoments(ctx context.Context, db *sql.DB, path string) error {
	_, err := db.ExecContext(ctx, "DELETE FROM video_transcript_state WHERE media_path=?", path)
	return err
}

func TranscriptIndexed(ctx context.Context, db *sql.DB, path, text string) (bool, error) {
	digest := sha256.Sum256([]byte(text))
	var indexed bool
	err := db.QueryRowContext(ctx, `SELECT EXISTS(
  SELECT 1 FROM video_transcript_state s JOIN media m ON m.path=s.media_path
  WHERE s.media_path=? AND s.model=? AND s.digest=? AND s.mtime=coalesce(m.mtime,0)
  AND s.size=coalesce(m.size,0))`, path, TranscriptModel, digest[:]).Scan(&indexed)
	return indexed, err
}

// Replace all cues together. Readers never see a partially embedded transcript
// or lose the previous index if transcription, encoding or insertion fails.
func SaveTranscriptMoments(ctx context.Context, db *sql.DB, path, text string, cues []TranscriptMoment) error {
	if len(cues) == 0 || text == "" {
		return errors.New("empty transcript")
	}
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err = tx.ExecContext(ctx, "DELETE FROM video_transcript_state WHERE media_path=?", path); err != nil {
		return err
	}
	digest := sha256.Sum256([]byte(text))
	dim := len(cues[0].Vector)
	var source int64
	err = tx.QueryRowContext(ctx, `INSERT INTO video_transcript_state(media_path,model,digest,mtime,size,dim,samples)
 SELECT path,?,?,coalesce(mtime,0),coalesce(size,0),?,? FROM media WHERE path=? RETURNING id`,
		TranscriptModel, digest[:], dim, len(cues), path).Scan(&source)
	if err != nil {
		return err
	}
	stmt, err := tx.PrepareContext(ctx, `INSERT INTO video_transcript_embedding(source,start_ms,end_ms,excerpt,vector) VALUES(?,?,?,?,?)`)
	if err != nil {
		return err
	}
	defer stmt.Close()
	for _, c := range cues {
		if c.StartMS < 0 || c.EndMS <= c.StartMS || c.Text == "" || len(c.Vector) != dim {
			return errors.New("invalid transcript cue")
		}
		b, err := quantizeMoment(c.Vector)
		if err != nil {
			return err
		}
		if _, err = stmt.ExecContext(ctx, source, c.StartMS, c.EndMS, c.Text, b); err != nil {
			return err
		}
	}
	return tx.Commit()
}
