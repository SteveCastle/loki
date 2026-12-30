package tasks

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/media"
)

func TestPhotoConceptFrameDescription(t *testing.T) {
	// contextEncoder rejects any text except "outdoors". The recognized
	// name should enter the query only through the learned vector.
	weights := make([]float32, 1024)
	weights[0] = 2
	model := videoConcept{Concept: "hand wave", words: []string{"hand", "wave"}}
	model.Models.Linear = conceptHead{Method: "logistic", Weights: weights, Bias: -1}
	q := MomentQuery{Terms: []QueryTerm{{Kind: "text", Value: "hand wave outdoors", Weight: 1}}}
	q.photo = matchVideoConcepts(q.Terms, []videoConcept{model})
	v, err := q.encode(t.Context(), contextEncoder{}, false)
	if err != nil || !(v[0] > v[1] && v[1] > 0) || q.photo.singleClassifier() {
		t.Fatal("lost context when combining frame query", err)
	}
	// A refined frame must still pass the classifier when its similarity to
	// the remaining description improves.
	x := make([]float32, len(weights))
	x[1] = 1
	if _, ok := q.photo.classifyPhoto(x); ok {
		t.Fatal("accepted context-only match")
	}
	x[0], x[1] = .6, .8
	if score, ok := q.photo.classifyPhoto(x); !ok || score <= .5 {
		t.Fatal(score, ok)
	}
}

func TestPhotoConceptVideoFrames(t *testing.T) {
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(t.TempDir(), "config.json"))
	// An exact classifier query needs only the saved vectors and head.
	installed, install := modelInstalled, startModelInstall
	t.Cleanup(func() { modelInstalled, startModelInstall = installed, install })
	modelInstalled = func(string) bool { return false }
	startModelInstall = func(id string) { t.Errorf("unexpected model install: %s", id) }
	db := newMomentTestDB(t)
	ctx := t.Context()
	model := TextSearchModel()
	previous, previousModel := vectorIndex, vectorIndexModel
	t.Cleanup(func() { SetVectorIndexForModel(previous, previousModel) })
	SetVectorIndexForModel(nil, model.ID)

	if _, err := db.Exec(`INSERT INTO media(path) VALUES
		('yes.jpg'),('no.jpg'),('sample.mp4'),('filtered.mp4'),('motion.mp4')`); err != nil {
		t.Fatal(err)
	}
	vec := func(x, y float32) []float32 {
		v := make([]float32, model.Dim)
		v[0], v[1] = x, y
		return v
	}
	for path, sign := range map[string]float32{"yes.jpg": 1, "no.jpg": -1, "sample.mp4": 1} {
		if err := media.UpsertEmbedding(db, path, model.ID, vec(sign, 0), 0); err != nil {
			t.Fatal(err)
		}
	}
	// All frames predate training. The middle frame is an isolated peak, so
	// only the learned decision boundary can remove it from this result set.
	for _, path := range []string{"sample.mp4", "filtered.mp4"} {
		id, _, _, err := media.BeginMomentIndex(ctx, db, path, model.ID, 1, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		if err = media.SaveMoments(ctx, db, id, []media.Moment{
			{StartMS: 0, EndMS: 0, Vector: vec(1, 0)},
			{StartMS: 3100, EndMS: 3100, Vector: vec(-1, 0)},
			{StartMS: 6450, EndMS: 6450, Vector: vec(.8, .6)},
		}, true); err != nil {
			t.Fatal(err)
		}
	}
	const phrase = "striped flag"
	artifact, err := fitPhotoConcept(ctx, db, []ConceptSample{{Path: "yes.jpg", Positive: true}, {Path: "no.jpg"}}, phrase, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err = saveConceptFile(filepath.Join(conceptDirectory("photo"), "flag.json"), artifact); err != nil {
		t.Fatal(err)
	}
	q := MomentQuery{
		FrameModel: model.ID, Limit: 12, Refine: true,
		Terms:   []QueryTerm{{Kind: "text", Value: "Striped-FLAG!", Weight: 1}},
		Allowed: func(path string) bool { return path != "filtered.mp4" },
	}
	search := func(scope string) []MomentHit {
		t.Helper()
		query := q
		query.Scope = scope
		hits, err := SearchMoments(ctx, db, query)
		if err != nil {
			t.Fatal(scope, err)
		}
		return hits
	}
	for _, scope := range []string{"frames", "both", "all"} {
		hits := search(scope)
		if len(hits) != 2 || hits[0].TimeMS != 0 || hits[1].TimeMS != 6450 {
			t.Fatalf("%s failed to retain the two matching timestamps: %+v", scope, hits)
		}
		for _, h := range hits {
			if h.Path != "sample.mp4" || h.Photo || h.Concept != phrase || h.ConceptScore <= .5 {
				t.Fatalf("%s lost the photo classifier or source filter: %+v", scope, h)
			}
		}
	}
	// The two encoders have the same dimensions but unrelated spaces.
	wrong := q
	wrong.Scope, wrong.FrameModel = "frames", "dinov2-base"
	otherID, _, _, err := media.BeginMomentIndex(ctx, db, "sample.mp4", wrong.FrameModel, 1, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if err = media.SaveMoments(ctx, db, otherID, []media.Moment{{Vector: vec(1, 0)}}, true); err != nil {
		t.Fatal(err)
	}
	if hits, err := SearchMoments(ctx, db, wrong); err == nil || !strings.Contains(err.Error(), model.DisplayName) || len(hits) != 0 {
		t.Fatalf("expected guidance to select the matching frame model, got %+v, %v", hits, err)
	}
	wrong.Scope = "everything"
	if hits, err := SearchMoments(ctx, db, wrong); err != nil || len(hits) != 1 || !hits[0].Photo || hits[0].Path != "yes.jpg" {
		t.Fatalf("expected only the compatible still photo, got %+v, %v", hits, err)
	}
	id, _, _, err := media.BeginMomentIndex(ctx, db, "motion.mp4", MomentMotionModel, 0, 4000, false)
	if err != nil {
		t.Fatal(err)
	}
	clip := make([]float32, 1024)
	clip[1] = 1
	if err = media.SaveMoments(ctx, db, id, []media.Moment{{StartMS: 2000, EndMS: 6000, Vector: clip}}, true); err != nil {
		t.Fatal(err)
	}
	// A photo-only name must not add unrelated motion or poster matches.
	hits := search("everything")
	if len(hits) != 3 || hits[0].Path != "sample.mp4" || !hits[1].Photo || hits[1].Path != "yes.jpg" || hits[2].TimeMS != 6450 {
		t.Fatalf("expected two matching frames and one photo: %+v", hits)
	}
	if err := os.MkdirAll(conceptDirectory("video"), 0700); err != nil {
		t.Fatal(err)
	}
	publishTestConcept(t, conceptDirectory("video"), "flag", phrase, 1)
	hits = search("everything")
	got := map[string]int{}
	for _, h := range hits {
		got[h.Path]++
		if h.Path == "motion.mp4" && (h.TimeMS != 4000 || h.Photo) {
			t.Fatalf("lost motion timestamp: %+v", h)
		}
	}
	if len(hits) != 4 || got["yes.jpg"] != 1 || got["sample.mp4"] != 2 || got["motion.mp4"] != 1 {
		t.Fatalf("expected both classifiers and the still photo: %+v", hits)
	}
	if hits = search("motion"); len(hits) != 1 || hits[0].Path != "motion.mp4" {
		t.Fatalf("motion search crossed classifier spaces: %+v", hits)
	}
}
