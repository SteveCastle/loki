package tasks

import (
	"context"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/media"
)

// Use a generated photo and the installed image encoder, never the user's
// media or an on-demand model installation.
func TestConceptPaletteEmbedInstalled(t *testing.T) {
	if os.Getenv("LOWKEY_MOMENT_SMOKE") != "1" || !modelInstalled(TextSearchModel().ID) {
		t.Skip("requires installed visual search model")
	}
	previous := appconfig.Get()
	t.Cleanup(func() { appconfig.Set(previous) })
	appconfig.Set(appconfig.Config{OnnxFileTimeoutSeconds: 120})
	db := newMomentTestDB(t)
	filename := filepath.Join(t.TempDir(), "unlisted tag.png")
	img := image.NewRGBA(image.Rect(0, 0, 256, 256))
	for y := 0; y < 256; y++ {
		for x := 0; x < 256; x++ {
			img.SetRGBA(x, y, color.RGBA{uint8(x), uint8(y), 100, 255})
		}
	}
	f, err := os.Create(filename)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, img); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", filename); err != nil {
		t.Fatal(err)
	}
	var logs []string
	for range 2 {
		err := prepareManualPhotos(t.Context(), db, []ConceptSample{{Path: filename, Manual: true}}, func(msg string) { logs = append(logs, msg) })
		if err != nil {
			t.Fatal(err)
		}
	}
	v, ok, err := media.GetEmbedding(db, filename, TextSearchModel().ID)
	if err != nil || !ok || len(v) != TextSearchModel().Dim || len(logs) != 1 {
		t.Fatal("expected one stored photo embedding", len(v), logs, err)
	}
}

func TestConceptPaletteVideoMoment(t *testing.T) {
	db := candidateDB(t)
	ctx := t.Context()
	zero, one, other := 0., 1., 12.345
	sel := ConceptSelection{Label: "p", Temporal: true, All: true, Negatives: []ConceptSample{{Path: "cat.mkv", TimeStamp: &one, Tag: "a"}}}
	merge := func(positive bool, items ...ConceptSample) []ConceptSample {
		t.Helper()
		if err := mergeConceptExamples(ctx, db, "video", &sel, positive, items); err != nil {
			t.Fatal(err)
		}
		got, err := ResolveConceptSamples(ctx, db, "video", sel.Label, sel.All, sel.Positives, sel.Negatives)
		if err != nil {
			t.Fatal(err)
		}
		return got
	}
	first := ConceptSample{Path: "dog.MP4", TimeStamp: &zero}
	got := merge(false, first, first)
	if len(sel.Positives) != 1 || sel.Positives[0].Manual || len(sel.Negatives) != 2 || !sel.Negatives[1].Manual || len(got) != 4 {
		t.Fatal(sel, got)
	}
	for _, s := range got {
		if s.Path == "dog.MP4" && s.Positive != (s.TimeStamp == nil || *s.TimeStamp != 0) {
			t.Fatal("first frame confused with midpoint", s)
		}
	}
	outside := ConceptSample{Path: "bird.mov", TimeStamp: &other}
	got = merge(true, first, outside)
	if len(got) != 5 || len(sel.Positives) != 1 || !sel.Positives[0].Manual || *sel.Positives[0].TimeStamp != other || len(sel.Negatives) != 1 || !sel.All || !sel.Temporal {
		t.Fatal(sel, got)
	}
	sel.All = false
	got = merge(false, first)
	if len(got) != 3 || len(sel.Positives) != 1 || len(sel.Negatives) != 2 {
		t.Fatal("curated selection lost", sel, got)
	}
	got = merge(true, first)
	if len(got) != 3 || len(sel.Positives) != 2 || len(sel.Negatives) != 1 || sel.Positives[1].Manual {
		t.Fatal(sel, got)
	}
	if err := mergeConceptExamples(ctx, db, "video", &sel, false, []ConceptSample{{Path: "fly.png"}}); err == nil {
		t.Fatal("photo accepted as video")
	}
	if err := mergeConceptExamples(ctx, db, "video", &sel, false, []ConceptSample{{Path: "missing.mp4"}}); err == nil {
		t.Fatal("orphan assignment accepted")
	}
	if _, err := ResolveConceptSamples(ctx, db, "video", sel.Label, false, sel.Positives, []ConceptSample{sel.Positives[0]}); err == nil {
		t.Fatal("contradictory manual choices accepted")
	}
}

func TestConceptPaletteNewPhotoBecomesAutomatic(t *testing.T) {
	db := candidateDB(t)
	ctx := t.Context()
	sel := ConceptSelection{Label: "p", All: true, Negatives: []ConceptSample{{Path: "cat.jfif", Tag: "a"}}}
	if err := mergeConceptExamples(ctx, db, "photo", &sel, true, []ConceptSample{{Path: "fly.png"}}); err != nil {
		t.Fatal(err)
	}
	samples, err := ResolveConceptSamples(ctx, db, "photo", "p", true, sel.Positives, sel.Negatives)
	if err != nil || len(samples) != 3 || !samples[2].Manual || !samples[2].Positive {
		t.Fatal(samples, err)
	}
	if err := projectAllChoices(ctx, db, "photo", &sel); err != nil || len(sel.Positives) != 1 {
		t.Fatal(sel, err)
	}
	// Simulate the task saving the embedding after it was queued.
	if _, err := db.Exec("UPDATE media_embedding SET model=? WHERE media_path='fly.png'", TextSearchModel().ID); err != nil {
		t.Fatal(err)
	}
	samples, err = ResolveConceptSamples(ctx, db, "photo", "p", true, sel.Positives, sel.Negatives)
	if err != nil || len(samples) != 3 {
		t.Fatal("duplicate embedded photo", samples, err)
	}
	if err := projectAllChoices(ctx, db, "photo", &sel); err != nil || len(sel.Positives) != 0 {
		t.Fatal("manual positive counted twice", sel, err)
	}
}

func TestConceptPaletteClampedClip(t *testing.T) {
	zero := 0.
	samples := []ConceptSample{{Path: "short.mp4", Positive: true}, {Path: "short.mp4", Manual: true, TimeStamp: &zero}, {Path: "other.mp4", Positive: true}}
	paths, groups, err := groupConceptSamples(t.Context(), samples, "example", "video")
	if err != nil {
		t.Fatal(err)
	}
	enc := temporalTestEncoder{video: func([][]byte) ([]float32, error) { v := make([]float32, 1024); v[0] = 1; return v, nil }}
	probe := func(context.Context, string) (int64, error) { return 1000, nil }
	decode := func(_ context.Context, _ string, start, span int64, _ float64, visit func(int64, []byte) error) error {
		if err := visit(0, []byte{1}); err != nil {
			return err
		}
		return visit(125, []byte{2})
	}
	rows, err := collectConceptClips(t.Context(), samples, paths, groups, false, enc, probe, decode, func(int, string) {})
	if err != nil || len(rows) != 2 || rows[0].positive || !rows[1].positive {
		t.Fatal("manual choice lost to overlapping tag", err)
	}
}
