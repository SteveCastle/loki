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
		hits, err := mergeImageMatches(ctx, db, model, []float32{1, 0}, photos, frames, motion, 8)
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
