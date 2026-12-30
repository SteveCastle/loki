package tasks

import (
	"encoding/json"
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
