package media

import (
	"database/sql"
	"errors"
	"math"
	"testing"
)

func TestMomentIndexLifecycle(t *testing.T) {
	ctx := t.Context()
	db := newPeopleDB(t)
	if err := InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec("INSERT INTO media(path,size,mtime) VALUES('a.mp4',50,151)"); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := BeginMomentIndex(ctx, db, "missing", "f", 1, 0, false); !errors.Is(err, sql.ErrNoRows) {
		t.Fatalf("missing source: %v", err)
	}
	first := []Moment{{0, 0, []float32{-1, .5, 0}}}
	id, ts, done, err := BeginMomentIndex(ctx, db, "a.mp4", "f", 1, 0, false)
	if err != nil || id == 0 || ts != -1 || done {
		t.Fatal(id, ts, done, err)
	}
	if err := SaveMoments(ctx, db, id, first, false); err != nil {
		t.Fatal(err)
	}
	if err := SaveMoments(ctx, db, id, []Moment{{250, 250, first[0].Vector}, {500, 500, []float32{1}}}, true); err == nil {
		t.Fatal("bad dimensions accepted")
	}
	if id2, ts, done, err := BeginMomentIndex(ctx, db, "a.mp4", "f", 1, 0, false); err != nil || done || id2 != id || ts != 0 {
		t.Fatal("resume after failed batch", id2, ts, done, err)
	}
	if err := SaveMoments(ctx, db, id, []Moment{{250, 250, first[0].Vector}}, true); err != nil {
		t.Fatal(err)
	}
	if _, ts, done, err := BeginMomentIndex(ctx, db, "a.mp4", "f", 1, 0, false); err != nil || !done || ts != 250 {
		t.Fatal(ts, done, err)
	}
	motion, _, _, err := BeginMomentIndex(ctx, db, "a.mp4", "c", 0, 4000, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := SaveMoments(ctx, db, motion, []Moment{{0, 4000, []float32{1, 0}}}, true); err != nil {
		t.Fatal(err)
	}
	if _, err := MovePath(ctx, db, "a.mp4", "b.mp4", MoveOptions{}); err != nil {
		t.Fatal(err)
	}
	scan := func(want int) {
		t.Helper()
		count := 0
		err := ScanMoments(ctx, db, "f", false, nil, func(s MomentSource, a, b int64, vec []byte, _ string) error {
			if s.Path != "b.mp4" || a != b || len(vec) != 3 || int8(vec[0]) != -127 || vec[1] != 64 {
				t.Fatalf("bad moment %+v %d %v", s, a, vec)
			}
			count++
			return nil
		})
		if err != nil || count != want {
			t.Fatal(count, want, err)
		}
	}
	scan(2)
	if _, err := db.Exec("UPDATE media SET mtime=152"); err != nil {
		t.Fatal(err)
	}
	scan(0)
	if fresh, ts, done, err := BeginMomentIndex(ctx, db, "b.mp4", "f", 1, 0, false); err != nil || id == fresh || ts != -1 || done {
		t.Fatal("stale generation", fresh, ts, done, err)
	}
	if err := SaveMoments(ctx, db, id, first, true); err == nil {
		t.Fatal("orphan batch admitted")
	}
	if err := ClearMoments(ctx, db, "b.mp4", "f"); err != nil {
		t.Fatal(err)
	}
	var count int
	if err := db.QueryRow("SELECT count(*) FROM video_clip_embedding").Scan(&count); err != nil || count != 1 {
		t.Fatal(count, err)
	}
	if _, err := db.Exec("DELETE FROM media"); err != nil {
		t.Fatal(err)
	}
	for _, table := range []string{"video_index_state", "video_frame_embedding", "video_clip_embedding"} {
		if err := db.QueryRow("SELECT count(*) FROM " + table).Scan(&count); err != nil || count != 0 {
			t.Fatal(table, count, err)
		}
	}
}

func TestMomentQuantizationRejectsInvalidVectors(t *testing.T) {
	for _, v := range [][]float32{nil, {0}, {1, float32(math.NaN())}, {float32(math.Inf(1))}} {
		if _, err := quantizeMoment(v); err == nil {
			t.Error(v)
		}
	}
}
