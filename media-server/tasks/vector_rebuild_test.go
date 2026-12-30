package tasks

import (
	"errors"
	"math"
	"reflect"
	"testing"

	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
)

func TestVectorBuildReplaysCommittedWrites(t *testing.T) {
	db := newMomentTestDB(t)
	model := ActiveEmbedModel()
	ResetVectorIndexForDB(db)
	t.Cleanup(func() { SetVectorIndex(nil) })
	write := func(path string, x float32) {
		t.Helper()
		v := make([]float32, model.Dim)
		v[0] = x
		if err := media.UpsertEmbedding(db, path, model.ID, v, 0); err != nil {
			t.Fatal(err)
		}
		indexAddForDB(db, model.ID, path, v)
	}
	write("delete", 1)
	write("update", 1)
	write("unchanged", 1)
	if _, _, err := RebuildActiveIndex(db, nil); err != nil {
		t.Fatal(err)
	}
	q := make([]float32, model.Dim)
	q[0] = 1
	check := func() {
		t.Helper()
		hits, err := SearchByVector(db, model.ID, q, 5)
		want := []SimilarHit{{Path: "insert", Score: 1}, {Path: "unchanged", Score: 1}, {Path: "update", Score: -1}}
		if err != nil || !reflect.DeepEqual(hits, want) {
			t.Fatal(hits, err)
		}
	}
	_, n, err := RebuildActiveIndex(db, func(done, total int) {
		if done == 0 || done != total {
			return
		}
		// The snapshot has already been read. Progress callbacks must be
		// free to use this single-connection database and the live index.
		write("insert", 1)
		write("update", -1)
		if _, err := db.Exec("DELETE FROM media_embedding WHERE media_path='delete'"); err != nil {
			t.Fatal(err)
		}
		IndexDeleteForDB(db, "delete")
		check()
	})
	if err != nil || n != 3 {
		t.Fatal(n, err)
	}
	check()
	ResetVectorIndexForDB(db)
	check()
}

func TestVectorBuildSwitchDiscardsOldLibrary(t *testing.T) {
	old, next := newMomentTestDB(t), newMomentTestDB(t)
	ResetVectorIndexForDB(old)
	t.Cleanup(func() { SetVectorIndex(nil) })
	_, _, err := RebuildActiveIndex(old, func(done, total int) {
		ResetVectorIndexForDB(next)
	})
	if !errors.Is(err, errIndexSuperseded) || IndexedModel() != "" {
		t.Fatal(err, IndexedModel())
	}
	model, _, err := RebuildActiveIndex(next, nil)
	if err != nil {
		t.Fatal(err)
	}
	q := make([]float32, ActiveEmbedModel().Dim)
	q[0] = 1
	indexAddForDB(old, model, "stale", q)
	if IndexSize() != 0 {
		t.Fatal("late write from previous library")
	}
}

func TestVectorBuildIsolatesInvalidRows(t *testing.T) {
	db := newMomentTestDB(t)
	ResetVectorIndexForDB(db)
	t.Cleanup(func() { SetVectorIndex(nil) })
	m := ActiveEmbedModel()
	unit := make([]float32, m.Dim)
	unit[0] = 1
	bad := make([]float32, m.Dim)
	bad[0] = float32(math.NaN())
	for _, sample := range []struct {
		path string
		dim  int
		data []byte
	}{
		{"a", m.Dim, embedvec.Encode(unit)},
		{"bad-layout", m.Dim, []byte{1, 2}},
		{"wrong-model", 1, embedvec.Encode([]float32{1})},
		{"bad-dim", 1, embedvec.Encode(unit)},
		{"zero", m.Dim, make([]byte, m.Dim*4)},
		{"nan", m.Dim, embedvec.Encode(bad)},
		{"z", m.Dim, embedvec.Encode(unit)},
	} {
		if _, err := db.Exec("INSERT INTO media_embedding(media_path,model,dim,vector) VALUES(?,?,?,?)", sample.path, m.ID, sample.dim, sample.data); err != nil {
			t.Fatal(err)
		}
	}
	verify := func() {
		hits, err := SearchByVector(db, m.ID, unit, 10)
		if err != nil || len(hits) != 2 || hits[0].Path != "a" || hits[1].Path != "z" {
			t.Fatal(hits, err)
		}
	}
	verify()
	if _, n, err := RebuildActiveIndex(db, nil); err != nil || n != 2 {
		t.Fatal(n, err)
	}
	verify()
	if count, paths := InvalidEmbeddingPaths(db, m.ID, 2); count != 5 || !reflect.DeepEqual(paths, []string{"bad-dim", "bad-layout"}) {
		t.Fatal(count, paths)
	}
	if err := media.UpsertEmbedding(db, "nan", m.ID, unit, 0); err != nil {
		t.Fatal(err)
	}
	indexAddForDB(db, m.ID, "nan", unit)
	if count, _ := InvalidEmbeddingPaths(db, m.ID, 0); count != 4 || IndexSize() != 3 {
		t.Fatal(count, IndexSize())
	}
}
