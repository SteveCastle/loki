package tasks

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stevecastle/shrike/media"
)

func publishTestConcept(t *testing.T, dir, file, name string, dim int) {
	t.Helper()
	v := make([]float32, 1024)
	v[dim] = 1
	c := videoConcept{Concept: name, Version: 1, Encoder: MomentMotionModel, Revision: clipstralRevision, Dimensions: 1024, Preprocessing: "center4-8fps-v1"}
	c.Models.Linear = conceptHead{Method: "logistic", Weights: v}
	b, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, file+".json"), b, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestConceptDecisionBoundary(t *testing.T) {
	// Two windows with positive cosine similarity. Only one lies above
	// the learned decision boundary. Magnitude and intercept both matter.
	m := learnedMotion{required: []conceptHead{{Method: "logistic", Weights: []float32{2, 0}, Bias: -1}}}
	if score, ok := m.classify([]byte{3, 4}, 5); !ok || math.Abs(float64(score)-1/(1+math.Exp(-.2))) > 1e-6 {
		t.Fatal(score, ok)
	}
	if _, ok := m.classify([]byte{1, 4}, math.Sqrt(17)); ok {
		t.Fatal("accepted classifier negative")
	}
	if _, ok := m.classify([]byte{255, 0}, 1); ok {
		t.Fatal("failed to decode signed negative")
	}
	if score, ok := m.classify([]byte{1, 1}, 2); !ok || score != .5 {
		t.Fatal("zero logit must match trainer")
	}
	if score, ok := (&learnedMotion{}).classify([]byte{1, 4}, math.Sqrt(17)); !ok || score != 0 {
		t.Fatal("prototype given classifier score")
	}
}

func TestConceptRejectsUnrelatedModalities(t *testing.T) {
	frames := []MomentHit{{Path: "unrelated"}, {Path: "match", TimeMS: 1000, StartMS: 1000, EndMS: 1000}}
	visual := defaultFalloff.fuseMatches(frames, []MomentHit{{Path: "match", EndMS: 4000, ConceptScore: .8, Concept: "wave"}}, 10, true)
	hits := defaultFalloff.fuseMatches(visual, []MomentHit{{Path: "unrelated", Transcript: "words", EndMS: 2000}, {Path: "match", Transcript: "hi", EndMS: 2000}}, 10, true)
	if len(hits) != 1 || hits[0].ConceptScore != .8 || hits[0].Transcript != "hi" || hits[0].Path != "match" {
		t.Fatal(hits)
	}
	if hits := defaultFalloff.fuseMatches(nil, frames, 5, true); len(hits) != 0 {
		t.Fatal("fallback bypassed classifier")
	}
}

func TestNamedConceptSearch(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(dir, "config.json"))
	models := filepath.Join(dir, "video-concepts")
	if err := os.Mkdir(models, 0700); err != nil {
		t.Fatal(err)
	}
	publishTestConcept(t, models, "a", "hand", 1)
	publishTestConcept(t, models, "b", "hand wave", 0)
	if err := os.WriteFile(filepath.Join(models, "bad.json"), []byte("bad"), 0600); err != nil {
		t.Fatal(err)
	}
	db := newMomentTestDB(t)
	ctx := t.Context()
	q := MomentQuery{Scope: "everything", Terms: []QueryTerm{{Kind: "text", Value: "HAND-wave!", Weight: 1}}, Limit: 2}
	if _, err := SearchMoments(ctx, db, q); err == nil {
		t.Fatal("missing motion index accepted")
	}
	for i, p := range []string{"a.mp4", "b.mp4"} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", p); err != nil {
			t.Fatal(err)
		}
		id, _, _, err := media.BeginMomentIndex(ctx, db, p, MomentMotionModel, 0, 4000, false)
		if err != nil {
			t.Fatal(err)
		}
		v := make([]float32, 1024)
		v[i] = 1
		if err := media.SaveMoments(ctx, db, id, []media.Moment{{StartMS: 2000, EndMS: 6000, Vector: v}}, true); err != nil {
			t.Fatal(err)
		}
	}
	for _, scope := range []string{"everything", "motion", "both", "all"} {
		q.Scope = scope
		hits, err := SearchMoments(ctx, db, q)
		if err != nil || len(hits) != 2 || hits[0].Path != "a.mp4" || hits[0].TimeMS != 4000 || hits[0].Concept != "hand wave" {
			t.Fatal(hits, err)
		}
	}
	publishTestConcept(t, models, "b", "hand wave", 1)
	hits, err := SearchMoments(ctx, db, q)
	if err != nil || hits[0].Path != "b.mp4" {
		t.Fatal("retraining not picked up", hits, err)
	}
	q.Allowed = func(p string) bool { return p == "a.mp4" }
	hits, err = SearchMoments(ctx, db, q)
	if err != nil || len(hits) != 1 || hits[0].Path != "a.mp4" {
		t.Fatal(hits, err)
	}
	for _, scope := range []string{"frames", "transcript"} {
		q.Scope = scope
		if q.learnedMotion() != nil {
			t.Fatal("applied motion classifier to", scope)
		}
	}
}

type contextEncoder struct{ MomentEncoder }

func (contextEncoder) Text(s string) ([]float32, error) {
	if s != "outdoors" {
		return nil, os.ErrInvalid
	}
	v := make([]float32, 1024)
	v[1] = 1
	return v, nil
}

func TestConceptWithContext(t *testing.T) {
	dir := t.TempDir()
	publishTestConcept(t, dir, "a", "hand wave", 0)
	models := loadVideoConcepts(dir)
	q := MomentQuery{Terms: []QueryTerm{{Kind: "text", Weight: 1, Value: "hand WAVE outdoors"}}}
	q.learned = matchVideoConcepts(q.Terms, models)
	v, err := q.encode(t.Context(), contextEncoder{}, true)
	if err != nil || !(v[0] > v[1] && v[1] > 0) {
		t.Fatal(err)
	}
	q.Terms[0].Value = "hand waveform"
	if matchVideoConcepts(q.Terms, models) != nil {
		t.Fatal("matched part of a word")
	}
	q.Terms[0].Value = "hand wave"
	q.Terms[0].Weight = -1
	q.learned = matchVideoConcepts(q.Terms, models)
	v, err = q.encode(t.Context(), contextEncoder{}, true)
	if err != nil || v[0] != -1 {
		t.Fatal("lost negative weight", err)
	}
	frames := []MomentHit{{Path: "a", TimeMS: 1000, StartMS: 1000, EndMS: 1000}}
	motion := []MomentHit{{Path: "a", TimeMS: 2000, EndMS: 4000, Concept: "hand wave"}}
	speech := []MomentHit{{Path: "a", EndMS: 2000, Transcript: "hi"}}
	fused := fuseMoments(fuseMoments(frames, motion, 5), speech, 5)
	if len(fused) != 1 || fused[0].Concept != "hand wave" || fused[0].Transcript != "hi" {
		t.Fatal(fused)
	}
}

func TestConceptSignedLabels(t *testing.T) {
	dir := t.TempDir()
	publishTestConcept(t, dir, "short", "hand", 0)
	publishTestConcept(t, dir, "long", "hand wave", 1)
	models := loadVideoConcepts(dir)
	negative := QueryTerm{Kind: "text", Weight: -1, Value: "hand"}
	m := matchVideoConcepts([]QueryTerm{negative}, models)
	if len(m.names) != 0 || len(m.required) != 0 || m.weights[0] != -1 {
		t.Fatal("negative term labeled or lost")
	}
	m = matchVideoConcepts([]QueryTerm{negative, {Kind: "text", Weight: 1, Value: "hand wave"}}, models)
	if len(m.names) != 1 || m.names[0] != "hand wave" || len(m.required) != 1 || len(m.weights) != 2 {
		t.Fatal(m.names)
	}
}

func TestConceptEvidenceSurvivesCue(t *testing.T) {
	frame := MomentHit{Path: "clip", TimeMS: 3200, StartMS: 3200, EndMS: 3200, HasMatch: true, MatchModel: "frame", MatchStartMS: 3000, MatchEndMS: 3000, ConceptMode: "photo", Concept: "wave", ConceptScore: .82}
	video := MomentHit{Path: "clip", StartMS: 1000, EndMS: 5000, HasMatch: true, MatchModel: "motion", MatchStartMS: 1000, MatchEndMS: 5000, ConceptMode: "video", Concept: "motion", ConceptScore: .72, LinearScore: .4, Temporal: true}
	cue := MomentHit{Path: "clip", Transcript: "hello", StartMS: 2000, EndMS: 4000, TimeMS: 2000}
	for _, want := range []MomentHit{frame, video} {
		if want.Temporal {
			frame.ConceptScore = .6
		}
		hits := defaultFalloff.fuseMatches(defaultFalloff.fuseMatches([]MomentHit{frame}, []MomentHit{video}, 4, true), []MomentHit{cue}, 4, true)
		if len(hits) != 1 || hits[0].TimeMS != 2000 || hits[0].MatchStartMS != want.MatchStartMS || hits[0].MatchEndMS != want.MatchEndMS || hits[0].MatchModel != want.MatchModel || hits[0].Temporal != want.Temporal || hits[0].LinearScore != want.LinearScore {
			t.Fatal(hits)
		}
	}
}
