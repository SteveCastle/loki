package media

import (
	"context"
	"testing"
)

func TestVideoPathsMoveAndErase(t *testing.T) {
	ctx := context.Background()
	db := newPeopleDB(t)
	if _, err := db.Exec(`INSERT INTO media(path,mtime,size,transcript) VALUES('/old/item.mp4',100,123,'hello');
 INSERT INTO embedding_repairs(media_path,model) VALUES('/old/item.mp4','photo')`); err != nil {
		t.Fatal(err)
	}
	for model, window := range map[string]int64{"frame": 0, "motion": 4000} {
		id, _, _, err := BeginMomentIndex(ctx, db, "/old/item.mp4", model, 1, window, false)
		if err != nil {
			t.Fatal(err)
		}
		if err = SaveMoments(ctx, db, id, []Moment{{StartMS: 1000, EndMS: 5000, Vector: []float32{1, 0}}}, true); err != nil {
			t.Fatal(err)
		}
	}
	if err := SaveTranscriptMoments(ctx, db, "/old/item.mp4", "hello", []TranscriptMoment{{StartMS: 1000, EndMS: 5000, Text: "hello", Vector: []float32{0, 1}}}); err != nil {
		t.Fatal(err)
	}
	check := func(path string) {
		t.Helper()
		tracks, has, err := VideoTracksForPath(ctx, db, path)
		if err != nil || !has || len(tracks) != 3 {
			t.Fatalf("%s: tracks=%+v has transcript=%t err=%v", path, tracks, has, err)
		}
		for _, track := range tracks {
			if track.Stale || !track.Complete || track.Samples != 1 || track.LastEndMS == nil || *track.LastEndMS != 5000 {
				t.Fatalf("lost track: %+v", track)
			}
		}
		var repair string
		if err := db.QueryRow("SELECT media_path FROM embedding_repairs").Scan(&repair); err != nil || repair != path {
			t.Fatalf("repair: %q, %v", repair, err)
		}
	}
	if _, err := MovePath(ctx, db, "/old", "/new", MoveOptions{Prefix: true, DryRun: true}); err != nil {
		t.Fatal(err)
	}
	check("/old/item.mp4")
	if _, err := MovePath(ctx, db, "/old", "/new", MoveOptions{Prefix: true}); err != nil {
		t.Fatal(err)
	}
	check("/new/item.mp4")
	if _, err := MovePath(ctx, db, "/new/item.mp4", "/final.mp4", MoveOptions{}); err != nil {
		t.Fatal(err)
	}
	check("/final.mp4")
	// Simulate stale index entries left behind by an older path-only rename.
	if _, err := db.Exec("UPDATE media SET path='/elsewhere.mp4' WHERE path='/final.mp4'"); err != nil {
		t.Fatal(err)
	}
	if _, err := RemoveItemsFromDB(ctx, db, []string{"/final.mp4"}); err != nil {
		t.Fatal(err)
	}
	for _, table := range []string{"video_frame_embedding", "video_clip_embedding", "video_transcript_embedding", "video_index_state", "video_transcript_state", "embedding_repairs"} {
		var n int
		if err := db.QueryRow("SELECT count(*) FROM " + table).Scan(&n); err != nil || n != 0 {
			t.Fatalf("%s has %d rows, err=%v", table, n, err)
		}
	}
}
