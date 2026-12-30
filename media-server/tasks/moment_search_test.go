package tasks

import (
	"database/sql"
	"testing"

	"github.com/stevecastle/shrike/embedindex"
	"github.com/stevecastle/shrike/media"
)

func TestMomentPeakSearch(t *testing.T) {
	ctx := t.Context()
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	db.SetMaxOpenConns(1)
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{"a.mp4", "b.mp4"} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", p); err != nil {
			t.Fatal(err)
		}
		id, _, _, err := media.BeginMomentIndex(ctx, db, p, "test", 1, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		var batch []media.Moment
		for i, v := range [][]float32{{1, 0}, {1, 0}, {0, 1}, {-1, 0}, {.8, .6}, {0, 1}} {
			ms := int64(i * 1000)
			batch = append(batch, media.Moment{StartMS: ms, EndMS: ms, Vector: v})
		}
		if err := media.SaveMoments(ctx, db, id, batch, true); err != nil {
			t.Fatal(err)
		}
	}
	q := MomentQuery{Limit: 10, Allowed: func(path string) bool { return path == "b.mp4" }}
	hits, err := topMoments(ctx, db, "test", false, []float32{1, 0}, q)
	if err != nil || len(hits) != 2 || hits[0].TimeMS != 0 || hits[1].TimeMS != 4000 || hits[0].Path != "b.mp4" || hits[0].Score <= hits[1].Score {
		t.Fatal(hits, err)
	}
	q.Limit = 1
	hits, err = topMoments(ctx, db, "test", false, []float32{.8, .6}, q)
	if err != nil || len(hits) != 1 || hits[0].TimeMS != 4000 {
		t.Fatal(hits, err)
	}
}

func TestVideoThumbnailFallback(t *testing.T) {
	db := newMomentTestDB(t)
	model := ActiveEmbedModel().ID
	idx := embedindex.New()
	for path, vec := range map[string][]float32{"query.jpg": {1, 0}, "a.mp4": {0, 1}, "b.mov": {1, 0}} {
		vec = photoFixture(vec)
		if err := media.UpsertEmbedding(db, path, model, vec, 0); err != nil {
			t.Fatal(err)
		}
		idx.Add(path, vec)
	}
	t.Cleanup(func() { SetVectorIndex(nil) })
	for _, index := range []embedindex.VectorIndex{nil, idx} {
		SetVectorIndexForModel(index, model)
		q := MomentQuery{Scope: "both", Terms: []QueryTerm{{Kind: "path", Value: "query.jpg", Weight: 1}}, Limit: 3, Allowed: func(path string) bool { return path != "b.mov" }}
		hits, err := SearchMoments(t.Context(), db, q)
		if err != nil || len(hits) != 1 || hits[0].Path != "a.mp4" || !hits[0].Photo {
			t.Fatal(hits, err)
		}
		q.Scope = "everything"
		hits, err = SearchMoments(t.Context(), db, q)
		if err != nil || len(hits) != 2 || hits[0].Path != "query.jpg" || hits[1].Path != "a.mp4" {
			t.Fatal(hits, err)
		}
	}
}

func TestMomentFusion(t *testing.T) {
	frames := []MomentHit{{Path: "a", TimeMS: 200}, {Path: "b", TimeMS: 8900, StartMS: 8900, EndMS: 8900}}
	clips := []MomentHit{{Path: "b", TimeMS: 8000, StartMS: 6000, EndMS: 10000}, {Path: "a", TimeMS: 15000, StartMS: 13000, EndMS: 17000}}
	hits := fuseMoments(frames, clips, 3)
	if len(hits) != 3 || hits[0].Path != "b" || hits[0].TimeMS != 8900 || hits[0].StartMS != 6000 || hits[1].Path != "a" || hits[2].Path != "a" {
		t.Fatal(hits)
	}
}

func TestTranscriptSearchAndFusion(t *testing.T) {
	ctx := t.Context()
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	db.SetMaxOpenConns(1)
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"wanted", "excluded"} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", path); err != nil {
			t.Fatal(err)
		}
		if err := media.SaveTranscriptMoments(ctx, db, path, "example", []media.TranscriptMoment{
			{StartMS: 0, EndMS: 3000, Text: "first", Vector: []float32{1, 0}},
			{StartMS: 4125, EndMS: 7000, Text: "second", Vector: []float32{0, 1}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	q := MomentQuery{Limit: 10, Allowed: func(p string) bool { return p == "wanted" }}
	cues, err := topMoments(ctx, db, media.TranscriptModel, false, []float32{1, 0}, q)
	if err != nil || len(cues) != 2 || cues[0].TimeMS != 0 || cues[1].TimeMS != 4125 || cues[0].Path != "wanted" {
		t.Fatal(cues, err)
	}
	visual := []MomentHit{{Path: "excluded", TimeMS: 1500}, {Path: "wanted", TimeMS: 5400}, {Path: "wanted", TimeMS: 12500}}
	hits := fuseMoments(visual, cues, 10)
	if len(hits) != 4 || hits[0].TimeMS != 4125 || hits[0].EndMS != 7000 || hits[0].Transcript != "second" || hits[0].Path != "wanted" {
		t.Fatal(hits)
	}
	for _, scope := range []string{"all", "transcript"} {
		_, err := SearchMoments(ctx, db, MomentQuery{Scope: scope, Limit: 10, Terms: []QueryTerm{{Kind: "image"}}})
		if err == nil {
			t.Fatal("accepted an image for", scope)
		}
	}
}
