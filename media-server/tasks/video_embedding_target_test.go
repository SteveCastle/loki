package tasks

import (
	"encoding/base64"
	"encoding/json"
	"testing"

	"github.com/stevecastle/shrike/media"
)

func TestVideoEmbeddingSingleTrack(t *testing.T) {
	db := newMomentTestDB(t)
	ctx := t.Context()
	path := "s3://drive/wave --query=all 映画, 1.mp4"
	other := "s3://drive/other.mp4"
	for _, p := range []string{path, other} {
		if _, err := db.Exec("INSERT INTO media(path,transcript) VALUES(?,'captions')", p); err != nil {
			t.Fatal(err)
		}
		for _, model := range []string{DefaultEmbedModelID, "legacy", MomentMotionModel} {
			fps, window := 2., int64(0)
			if model == MomentMotionModel {
				fps, window = 0, 4000
			}
			id, _, _, err := media.BeginMomentIndex(ctx, db, p, model, fps, window, false)
			if err != nil {
				t.Fatal(err)
			}
			if err := media.SaveMoments(ctx, db, id, []media.Moment{{EndMS: window, Vector: []float32{1}}}, true); err != nil {
				t.Fatal(err)
			}
		}
		if err := media.SaveTranscriptMoments(ctx, db, p, "captions", []media.TranscriptMoment{{EndMS: 1400, Text: "example", Vector: []float32{1}}}); err != nil {
			t.Fatal(err)
		}
		if err := media.UpsertEmbedding(db, p, "poster", []float32{1}, 0); err != nil {
			t.Fatal(err)
		}
	}
	run := func(model string, args ...string) {
		t.Helper()
		raw, _ := json.Marshal(videoEmbeddingTarget{Path: path, Model: model})
		input := "--target64=" + base64.StdEncoding.EncodeToString(raw)
		if paths := ResolveItems("video-embed", args, input); len(paths) != 1 || paths[0] != path {
			t.Fatal(paths)
		}
		q, j := newItemOpsJob(t, db, "video-embed", args, input)
		defer q.Close()
		if err := videoEmbedTask(j, q, nil); err != nil {
			t.Fatal(err)
		}
		if got := q.GetJob(j.ID); got.ProgressDone != 1 || got.ProgressTotal != 1 {
			t.Fatal("wrong target count")
		}
	}
	check := func(n int) {
		t.Helper()
		for _, table := range []string{"video_frame_embedding", "video_clip_embedding", "video_transcript_embedding"} {
			var count int
			if err := db.QueryRow("SELECT count(*) FROM " + table).Scan(&count); err != nil {
				t.Fatal(err)
			}
			n -= count
		}
		if n != 0 {
			t.Fatal("unexpected samples", n)
		}
		var count int
		if err := db.QueryRow("SELECT count(*) FROM media m JOIN media_embedding e ON m.path=e.media_path WHERE m.transcript='captions'").Scan(&count); err != nil || count != 2 {
			t.Fatal("lost transcript or poster", err)
		}
	}
	// A completed frame index with matching settings does not need decoding.
	run(DefaultEmbedModelID, "--mode=frames", "--fps=2", "--model="+DefaultEmbedModelID)
	check(8)
	run("legacy", "--mode=frames", "--clear")
	check(7)
	run(MomentMotionModel, "--mode=motion", "--clear")
	check(6)
	run(media.TranscriptModel, "--mode=transcript", "--clear")
	check(5)
	var left int
	if err := db.QueryRow("SELECT count(*) FROM video_index_state WHERE media_path=? AND model=?", path, DefaultEmbedModelID).Scan(&left); err != nil || left != 1 {
		t.Fatal("lost other model", err)
	}
	if _, err := singleVideoTarget("--target64=???"); err == nil {
		t.Fatal("malformed target accepted")
	}
}
