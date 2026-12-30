package tasks

import (
	"encoding/json"
	"testing"

	"github.com/stevecastle/shrike/media"
)

func TestConceptMatchPhotoFrames(t *testing.T) {
	db := newMomentTestDB(t)
	ctx := t.Context()
	const path = "movie.mp4"
	if _, err := db.Exec("INSERT INTO media(path) VALUES('movie.mp4'); INSERT INTO tag(label) VALUES('p')"); err != nil {
		t.Fatal(err)
	}
	model := TextSearchModel()
	id, _, _, err := media.BeginMomentIndex(ctx, db, path, model.ID, 1, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	a, b := make([]float32, model.Dim), make([]float32, model.Dim)
	a[0], b[0] = 1, -1
	if err := media.SaveMoments(ctx, db, id, []media.Moment{{Vector: a}, {StartMS: 4500, EndMS: 4500, Vector: b}}, true); err != nil {
		t.Fatal(err)
	}
	sel := ConceptSelection{Label: "p"}
	add := func(at int64, model string, positive bool) error {
		playback := 7.25
		match := &ConceptMatch{Mode: "photo", Model: model, StartMS: at, EndMS: at}
		return mergeConceptExamples(ctx, db, "photo", &sel, positive, []ConceptSample{{Path: path, TimeStamp: &playback, Match: match}})
	}
	if err := add(0, model.ID, true); err != nil {
		t.Fatal(err)
	}
	if err := add(4500, model.ID, false); err != nil {
		t.Fatal(err)
	}
	if err := add(0, "unrelated", true); err == nil {
		t.Fatal("wrong model accepted")
	}
	if err := add(250, model.ID, true); err == nil {
		t.Fatal("unindexed frame accepted")
	}
	resolve := func() ([]ConceptSample, error) {
		return ResolveConceptSamples(ctx, db, "photo", sel.Label, false, sel.Positives, sel.Negatives)
	}
	samples, err := resolve()
	if err != nil {
		t.Fatal(err)
	}
	if len(samples) != 2 || samples[0].Match == nil || *samples[0].TimeStamp != 0 || *samples[1].TimeStamp != 4.5 {
		t.Fatal(samples)
	}
	if err := prepareManualPhotos(ctx, db, samples, func(string) { t.Fatal("tried to embed video poster") }); err != nil {
		t.Fatal(err)
	}
	data, err := fitPhotoConcept(ctx, db, samples, "demo", nil)
	if err != nil {
		t.Fatal(err)
	}
	var c videoConcept
	if err := json.Unmarshal(data, &c); err != nil {
		t.Fatal(err)
	}
	if !c.Models.Linear.valid(model.Dim) || c.Models.Linear.Weights[0] <= 0 || len(c.Models.Temporal.Weights) > 0 || c.Revision != media.EmbeddingProfile(model.ID) {
		t.Fatal("unexpected frame classifier")
	}
	if _, err := db.Exec("UPDATE media SET size=99"); err != nil {
		t.Fatal(err)
	}
	if _, err := resolve(); err == nil {
		t.Fatal("stale indexed frame accepted")
	}
}

func TestConceptMatchMotionBounds(t *testing.T) {
	db := newMomentTestDB(t)
	ctx := t.Context()
	if _, err := db.Exec("INSERT INTO media(path) VALUES('movie.mp4')"); err != nil {
		t.Fatal(err)
	}
	id, _, _, err := media.BeginMomentIndex(ctx, db, "movie.mp4", MomentMotionModel, 8, 4000, false)
	if err != nil {
		t.Fatal(err)
	}
	v := make([]float32, temporalConceptDim)
	v[0] = 1
	if err := media.SaveMoments(ctx, db, id, []media.Moment{{StartMS: 7000, EndMS: 9500, Vector: v}}, true); err != nil {
		t.Fatal(err)
	}
	playback := 2.5
	s := ConceptSample{Path: "movie.mp4", TimeStamp: &playback, Match: &ConceptMatch{Mode: "video", Model: MomentMotionModel, StartMS: 7000, EndMS: 9500}}
	sel := ConceptSelection{Label: "p"}
	if err := mergeConceptExamples(ctx, db, "video", &sel, false, []ConceptSample{s}); err != nil {
		t.Fatal(err)
	}
	if len(sel.Negatives) != 1 || *sel.Negatives[0].TimeStamp != 8.25 {
		t.Fatal(sel)
	}
	if start, span := sampleRange(20000, sel.Negatives[0]); start != 7000 || span != 2500 {
		t.Fatal(start, span)
	}
}
