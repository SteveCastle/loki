package tasks

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stevecastle/shrike/embedindex"
	"github.com/stevecastle/shrike/media"
)

func TestPhotoConceptSearch(t *testing.T) {
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(t.TempDir(), "config.json"))
	db := newMomentTestDB(t)
	ctx := t.Context()
	m := TextSearchModel()
	idx := embedindex.NewCentered()
	prev, previousModel := vectorIndex, vectorIndexModel
	t.Cleanup(func() { SetVectorIndexForModel(prev, previousModel) })
	for path, x := range map[string]float32{"yes.jpg": 1, "no.png": -1, "poster.mp4": 1} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", path); err != nil {
			t.Fatal(err)
		}
		vec := make([]float32, m.Dim)
		vec[0] = x
		if err := media.UpsertEmbedding(db, path, m.ID, vec, 0); err != nil {
			t.Fatal(err)
		}
		idx.Add(path, vec)
	}
	b, err := fitPhotoConcept(ctx, db, []ConceptSample{{Path: "yes.jpg", Positive: true}, {Path: "no.png"}}, "hand wave", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := saveConceptFile(filepath.Join(conceptDirectory("photo"), "test.json"), b); err != nil {
		t.Fatal(err)
	}
	terms := []QueryTerm{{Kind: "text", Value: "HAND-wave", Weight: 1}}
	q := MomentQuery{Scope: "everything", Terms: terms, Limit: 5}
	if q.learnedMotion() != nil {
		t.Fatal("photo model used in motion space")
	}
	for _, index := range []embedindex.VectorIndex{nil, idx} {
		SetVectorIndexForModel(index, m.ID)
		hits, err := SearchByText(ctx, db, "Hand wave", 5, nil)
		if err != nil || len(hits) != 1 || hits[0].Path != "yes.jpg" || hits[0].Score <= .5 {
			t.Fatal(hits, err)
		}
		hits, err = SearchByComposite(ctx, db, terms, 5, PathSet{"no.png": {}, "poster.mp4": {}})
		if err != nil || len(hits) != 0 {
			t.Fatal(hits, err)
		}
		hits, err = SearchBySharedConcept(ctx, db, terms, 5, nil)
		if err != nil || len(hits) != 1 || hits[0].Path != "yes.jpg" {
			t.Fatal(hits, err)
		}
		photos, err := SearchMoments(ctx, db, q)
		if err != nil || len(photos) != 1 || !photos[0].Photo || photos[0].Path != "yes.jpg" {
			t.Fatal(photos, err)
		}
	}
	if err := os.MkdirAll(conceptDirectory("video"), 0700); err != nil {
		t.Fatal(err)
	}
	publishTestConcept(t, conceptDirectory("video"), "other", "hand wave", 0)
	// Until motion data exists, the trained photo model remains searchable.
	if hits, err := SearchMoments(ctx, db, q); err != nil || len(hits) != 1 || !hits[0].Photo {
		t.Fatal(hits, err)
	}
	id, _, _, err := media.BeginMomentIndex(ctx, db, "poster.mp4", MomentMotionModel, 0, 4000, false)
	if err != nil {
		t.Fatal(err)
	}
	clip := make([]float32, 1024)
	clip[0] = 1
	if err := media.SaveMoments(ctx, db, id, []media.Moment{{StartMS: 2000, EndMS: 6000, Vector: clip}}, true); err != nil {
		t.Fatal(err)
	}
	hits, err := SearchMoments(ctx, db, q)
	if err != nil || len(hits) != 2 || hits[0].TimeMS != 4000 || hits[1].Path != "yes.jpg" || !hits[1].Photo {
		t.Fatal(hits, err)
	}
	q.Scope = "motion"
	hits, err = SearchMoments(ctx, db, q)
	if err != nil || len(hits) != 1 || hits[0].TimeMS != 4000 {
		t.Fatal(hits, err)
	}
}
