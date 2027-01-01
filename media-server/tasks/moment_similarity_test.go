package tasks

import (
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/embedindex"
	"github.com/stevecastle/shrike/media"
)

func TestImageSimilarityMixedModels(t *testing.T) {
	ctx := t.Context()
	db := newMomentTestDB(t)
	const model = "test"
	if _, err := db.Exec("INSERT INTO media(path) VALUES ('a.mp4')"); err != nil {
		t.Fatal(err)
	}
	id, _, _, err := media.BeginMomentIndex(ctx, db, "a.mp4", model, 1, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := media.SaveMoments(ctx, db, id, []media.Moment{
		{StartMS: 0, EndMS: 0, Vector: []float32{.6, .8}},
		{StartMS: 1000, EndMS: 1000, Vector: []float32{.8, .6}},
		{StartMS: 4000, EndMS: 4000, Vector: []float32{1, 0}},
	}, true); err != nil {
		t.Fatal(err)
	}
	search := func() []MomentHit {
		photos := []MomentHit{{Photo: true, Path: "ref.jpg", Score: 1}, {Photo: true, Path: "copy.jpg", Score: 1}, {Photo: true, Path: "near.jpg", Score: .999876}}
		frames := []MomentHit{{Path: "frame.mp4", Score: .386}}
		motion := []MomentHit{{Path: "a.mp4", TimeMS: 2000, EndMS: 4000, Score: 1}, {Path: "frame.mp4", TimeMS: 1000, EndMS: 3000, Score: .98}, {Path: "missing.mp4", EndMS: 4000, Score: .96}}
		hits, err := (MomentQuery{}).mergeImageMatches(ctx, db, model, []float32{1, 0}, photos, frames, motion, 8)
		if err != nil {
			t.Fatal(err)
		}
		return hits
	}
	hits := search()
	if len(hits) != 6 || hits[0].Path != "ref.jpg" || hits[1].Path != "copy.jpg" || hits[2].Path != "near.jpg" || hits[4].Path != "frame.mp4" {
		t.Fatal(hits)
	}
	if h := hits[3]; h.Path != "a.mp4" || h.MatchStartMS != 1000 || h.TimeMS != 1000 || h.MatchModel != model || h.SimilarityScore == nil || math.Abs(float64(*h.SimilarityScore)-.8) > .01 {
		t.Fatal(h)
	}
	if h := hits[5]; !h.Supplemental || h.SimilarityScore == nil || *h.SimilarityScore != .96 {
		t.Fatal(h)
	}
	if _, err := db.Exec("UPDATE media SET size=123 WHERE path='a.mp4'"); err != nil {
		t.Fatal(err)
	}
	if hits := search(); !hits[4].Supplemental || hits[4].Path != "a.mp4" {
		t.Fatal(hits)
	}
	// A weak motion match cannot displace a better midpoint embedding,
	// while an unrelated motion-only video remains available at the end.
	withFallback, err := (MomentQuery{}).mergeImageMatches(ctx, db, model, []float32{1, 0},
		[]MomentHit{{Path: "a.mp4", Photo: true, Score: .9}},
		[]MomentHit{{Path: "other.mp4", Score: .7}},
		[]MomentHit{{Path: "a.mp4", Score: .45}, {Path: "unscored.mp4", Score: .99}}, 5)
	if err != nil || len(withFallback) != 3 || !withFallback[0].Photo || withFallback[1].Path != "other.mp4" || !withFallback[2].Supplemental {
		t.Fatal(withFallback, err)
	}
}

func TestVideoFrameReferenceSimilarity(t *testing.T) {
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(t.TempDir(), "config.json"))
	ctx, db := t.Context(), newMomentTestDB(t)
	const ref = "z.mp4"
	for _, path := range []string{ref, "a.mp4", "b.mp4", "mid.jpg", "copy.jpg"} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", path); err != nil {
			t.Fatal(err)
		}
	}
	// Neither the original files nor a model are needed for a saved frame.
	// The midpoint is deliberately unrelated to the frame at one second.
	for _, model := range []string{DefaultEmbedModelID, "dinov2-base"} {
		v := func(x, y float32) []float32 { return photoFixture([]float32{x, y}) }
		for path, vector := range map[string][]float32{
			ref: v(0, 1), "copy.jpg": v(1, 0), "mid.jpg": v(.6, .8),
		} {
			if err := media.UpsertEmbedding(db, path, model, vector, 0); err != nil {
				t.Fatal(err)
			}
		}
		for path, vector := range map[string][]float32{
			ref: v(1, 0), "a.mp4": v(1, 0), "b.mp4": v(.8, .6),
		} {
			id, _, _, err := media.BeginMomentIndex(ctx, db, path, model, 1, 0, false)
			if err != nil {
				t.Fatal(err)
			}
			if err := media.SaveMoments(ctx, db, id, []media.Moment{
				{StartMS: 0, EndMS: 0, Vector: vector},
				{StartMS: 1000, EndMS: 1000, Vector: vector},
			}, true); err != nil {
				t.Fatal(err)
			}
		}
		pos := 1.0
		q := MomentQuery{Time: &pos, FrameModel: model, Limit: 10, Terms: []QueryTerm{{Kind: "path", Value: ref, Weight: 1}}}
		for _, scope := range []string{"frames", "both", "everything"} {
			q.Scope = scope
			hits, err := SearchMoments(ctx, db, q)
			want := 3
			if scope == "everything" {
				want = 5
			}
			if err != nil || len(hits) != want || hits[0].Path != ref || hits[0].TimeMS != 1000 || hits[0].Score != 1 || hits[0].Photo {
				t.Fatalf("%s %s: %+v %v", model, scope, hits, err)
			}
			for i, hit := range hits {
				if hit.Supplemental || hit.SimilarityScore != nil || i > 0 && hit.Score > hits[i-1].Score {
					t.Fatalf("out of order: %+v", hits)
				}
			}
			if scope == "everything" && (hits[3].Path != "b.mp4" || hits[4].Path != "mid.jpg") {
				t.Fatalf("expected .8 frame ahead of .6 photo: %+v", hits)
			}
		}
		q.Limit = 1
		q.Allowed = func(p string) bool { return p == "b.mp4" }
		hits, err := SearchMoments(ctx, db, q)
		if err != nil || len(hits) != 1 || hits[0].Path != "b.mp4" {
			t.Fatalf("reference bypassed filters: %+v %v", hits, err)
		}
		pos = 0
		if v, err := q.indexedFrame(ctx, db); err != nil || v == nil {
			t.Fatal("lost timestamp zero", err)
		}
		pos = 0.999
		if v, err := q.indexedFrame(ctx, db); err != nil || v != nil {
			t.Fatal("snapped to a different frame", err)
		}
	}
	if _, err := db.Exec("DELETE FROM media_embedding WHERE media_path='mid.jpg' AND model='dinov2-base'"); err != nil {
		t.Fatal(err)
	}
	pos := 1.0
	q := MomentQuery{Scope: "everything", Limit: 10, Time: &pos, FrameModel: "dinov2-base", Terms: []QueryTerm{{Kind: "path", Value: ref, Weight: 1}}}
	hits, err := SearchMoments(ctx, db, q)
	if err != nil || len(hits) != 5 || hits[0].Path != ref || hits[4].Path != "mid.jpg" || !hits[4].Supplemental {
		t.Fatal("default-model photo should be separate", hits, err)
	}
	if _, err := db.Exec("UPDATE media SET size=42 WHERE path=?", ref); err != nil {
		t.Fatal(err)
	}
	if v, err := q.indexedFrame(ctx, db); err != nil || v != nil {
		t.Fatal("accepted stale sample", err)
	}
}

func TestFrameCenterRemovesSharedFeatures(t *testing.T) {
	ctx, db := t.Context(), newMomentTestDB(t)
	model := DefaultEmbedModelID
	// All frames share a large component. The selected frame and the
	// distractor have orthogonal details despite a raw cosine of 0.8.
	pattern := [][]float32{{2, 1, 0}, {2, 0, 1}, {2, -1, 0}, {2, 0, -1}}
	for i := 0; i < embedindex.MinCenterCount; i++ {
		path := fmt.Sprintf("%d.mp4", i)
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", path); err != nil {
			t.Fatal(err)
		}
		id, _, _, err := media.BeginMomentIndex(ctx, db, path, model, 1, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := media.SaveMoments(ctx, db, id, []media.Moment{{Vector: photoFixture(pattern[i%4])}}, true); err != nil {
			t.Fatal(err)
		}
	}
	if err := media.UpsertEmbedding(db, "related.jpg", model, photoFixture([]float32{2, .6, .8}), 0); err != nil {
		t.Fatal(err)
	}
	pos := 0.0
	q := MomentQuery{FrameModel: model, Time: &pos, Limit: 5, Terms: []QueryTerm{{Kind: "path", Value: "0.mp4", Weight: 1}},
		Allowed: func(p string) bool { return p == "0.mp4" || p == "1.mp4" || p == "related.jpg" }}
	for _, scope := range []string{"frames", "both", "everything"} {
		q.Scope = scope
		hits, err := SearchMoments(ctx, db, q)
		if err != nil || len(hits) < 2 || hits[0].Path != "0.mp4" || hits[0].Score != 1 {
			t.Fatal(scope, hits, err)
		}
		last := hits[len(hits)-1]
		if last.Path != "1.mp4" || math.Abs(float64(last.Score)) > .01 {
			t.Fatal("common component dominated scoring", hits)
		}
		if scope == "everything" && (len(hits) != 3 || hits[1].Path != "related.jpg" || math.Abs(float64(hits[1].Score)-.6) > .01) {
			t.Fatal("photo and frame scales differ", hits)
		}
	}
}

func TestEverythingImageSimilarity(t *testing.T) {
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(t.TempDir(), "config.json"))
	installed, install := modelInstalled, startModelInstall
	t.Cleanup(func() { modelInstalled, startModelInstall = installed, install })
	modelInstalled = func(string) bool { return false }
	startModelInstall = func(id string) { t.Errorf("unexpected model install: %s", id) }
	previous, previousModel := vectorIndex, vectorIndexModel
	t.Cleanup(func() { SetVectorIndexForModel(previous, previousModel) })

	db := newMomentTestDB(t)
	ctx := t.Context()
	model := ActiveEmbedModel()
	vec := func(x, y float32) []float32 {
		v := make([]float32, model.Dim)
		v[0], v[1] = x, y
		return v
	}
	// The source file is offline. Its saved embedding must also serve as
	// the frame query. Insert it last so neither insertion nor path order
	// can rescue a reference lost to a duplicate at the limit boundary.
	const ref = "z-reference.jpg"
	idx := embedindex.NewCentered()
	add := func(path string, v []float32) {
		t.Helper()
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", path); err != nil {
			t.Fatal(err)
		}
		if err := media.UpsertEmbedding(db, path, model.ID, v, 0); err != nil {
			t.Fatal(err)
		}
		idx.Add(path, v)
	}
	// Centering normally activates for large libraries. These filtered-out
	// photos shift the library mean, but the remaining stills must retain
	// their plain cosine scores for comparison with the video frame.
	for i := 0; i <= embedindex.MinCenterCount; i++ {
		add(fmt.Sprintf("excluded-%d.jpg", i), vec(0, -1))
	}
	add("lower.jpg", vec(.6, .8))
	for _, path := range []string{"a.jpg", "b.png", "c.jpg", ref} {
		add(path, vec(1, 0))
	}
	if _, err := db.Exec("INSERT INTO media(path) VALUES('frame.mp4')"); err != nil {
		t.Fatal(err)
	}
	id, _, _, err := media.BeginMomentIndex(ctx, db, "frame.mp4", model.ID, 1, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := media.SaveMoments(ctx, db, id, []media.Moment{
		{StartMS: 4200, EndMS: 4200, Vector: vec(.8, .6)},
	}, true); err != nil {
		t.Fatal(err)
	}

	for name, index := range map[string]embedindex.VectorIndex{"sqlite": nil, "memory": idx} {
		t.Run(name, func(t *testing.T) {
			SetVectorIndexForModel(index, model.ID)
			search := func(limit int, allowed func(string) bool) []MomentHit {
				t.Helper()
				hits, err := SearchMoments(ctx, db, MomentQuery{
					Scope: "everything", FrameModel: model.ID, Limit: limit, Allowed: allowed,
					Terms: []QueryTerm{{Kind: "path", Value: ref, Weight: 1}},
				})
				if err != nil {
					t.Fatal(err)
				}
				return hits
			}
			hits := search(10, func(path string) bool { return !strings.HasPrefix(path, "excluded-") })
			if len(hits) != 6 || hits[0].Path != ref {
				t.Fatalf("missing or displaced reference: %+v", hits)
			}
			seen := map[string]bool{}
			for _, h := range hits[:4] {
				if !h.Photo || seen[h.Path] || math.Abs(float64(h.Score)-1) > 1e-5 {
					t.Fatalf("expected distinct exact copies at full similarity: %+v", hits)
				}
				seen[h.Path] = true
			}
			// Indexed frame vectors are quantized to int8.
			if h := hits[4]; h.Photo || h.Path != "frame.mp4" || h.TimeMS != 4200 || math.Abs(float64(h.Score)-.8) > .01 {
				t.Fatalf("unexpected frame: %+v", h)
			}
			if h := hits[5]; !h.Photo || h.Path != "lower.jpg" || math.Abs(float64(h.Score)-.6) > 1e-5 {
				t.Fatalf("unexpected photo: %+v", h)
			}
			if top := search(1, nil); len(top) != 1 || top[0].Path != ref || top[0].Score != 1 {
				t.Fatalf("lost reference at limit one: %+v", top)
			}
			if top := search(1, func(path string) bool { return path == "b.png" || path == "frame.mp4" }); len(top) != 1 || top[0].Path != "b.png" || top[0].Score != 1 {
				t.Fatalf("filter must exclude the reference and preserve the best allowed result: %+v", top)
			}
			if hits := search(1, func(string) bool { return false }); len(hits) != 0 {
				t.Fatalf("reference bypassed the filter: %+v", hits)
			}
		})
	}
}
