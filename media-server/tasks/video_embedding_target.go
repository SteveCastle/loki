package tasks

import (
	"context"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"errors"
	"strings"

	"github.com/stevecastle/shrike/mediaext"
)

// The metadata panel always addresses exactly one library video. Never
// reinterpret spaces, quotes, newlines or --query in its name as a selection.
type videoEmbeddingTarget struct {
	Path  string `json:"path"`
	Model string `json:"model"`
}

func singleVideoTarget(input string) (*videoEmbeddingTarget, error) {
	encoded, ok := strings.CutPrefix(input, "--target64=")
	if !ok {
		return nil, nil
	}
	data, err := base64.StdEncoding.DecodeString(encoded)
	var t videoEmbeddingTarget
	if err != nil || json.Unmarshal(data, &t) != nil || !mediaext.IsVideo(t.Path) || strings.ContainsRune(t.Path, 0) {
		return nil, errors.New("invalid video embedding target")
	}
	return &t, nil
}

// Match both the model and the track type. This also lets the user remove
// obsolete model versions without installing their encoders. The existing
// delete triggers only remove the vectors for this source.
func (t videoEmbeddingTarget) clear(ctx context.Context, db *sql.DB, kind string) error {
	if t.Model == "" {
		return errors.New("missing video embedding model")
	}
	switch kind {
	case "frames", "motion":
		_, err := db.ExecContext(ctx, "DELETE FROM video_index_state WHERE media_path=? AND model=? AND (window_ms>0)=?", t.Path, t.Model, kind == "motion")
		return err
	case "transcript":
		_, err := db.ExecContext(ctx, "DELETE FROM video_transcript_state WHERE media_path=? AND model=?", t.Path, t.Model)
		return err
	default:
		return errors.New("choose one video embedding track")
	}
}
