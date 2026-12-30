package media

import (
	"database/sql"
	"errors"
	"testing"
)

func TestTranscriptIndexLifecycle(t *testing.T) {
	ctx := t.Context()
	db := newPeopleDB(t)
	if err := InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec("INSERT INTO media(path,transcript) VALUES('a.mp4','old')"); err != nil {
		t.Fatal(err)
	}
	cues := []TranscriptMoment{{StartMS: 0, EndMS: 1200, Text: "first", Vector: []float32{1, 0}}}
	save := func(path string) {
		t.Helper()
		if err := SaveTranscriptMoments(ctx, db, path, "old", cues); err != nil {
			t.Fatal(err)
		}
	}
	if err := SaveTranscriptMoments(ctx, db, "not-in-library", "old", cues); !errors.Is(err, sql.ErrNoRows) {
		t.Fatal(err)
	}
	save("a.mp4")
	if err := SaveTranscriptMoments(ctx, db, "a.mp4", "bad", append(cues, cues[0])); err == nil {
		t.Fatal("duplicate timestamp accepted")
	}
	if _, err := MovePath(ctx, db, "a.mp4", "b.mp4", MoveOptions{}); err != nil {
		t.Fatal(err)
	}
	check := func(text string, want bool) {
		t.Helper()
		if got, err := TranscriptIndexed(ctx, db, "b.mp4", text); err != nil || got != want {
			t.Fatal(got, err)
		}
	}
	check("old", true)
	check("changed sidecar", false)
	for _, change := range []string{"UPDATE media SET transcript='edited'", "DELETE FROM media"} {
		save("b.mp4")
		if _, err := db.Exec(change); err != nil {
			t.Fatal(err)
		}
		check("old", false)
		for _, table := range []string{"video_transcript_state", "video_transcript_embedding"} {
			var count int
			if err := db.QueryRow("SELECT count(*) FROM " + table).Scan(&count); err != nil || count != 0 {
				t.Fatal(table, count, err)
			}
		}
	}
}
