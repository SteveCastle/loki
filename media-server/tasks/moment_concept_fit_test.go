package tasks

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/media"
)

func TestFitConceptHeadMatchesCLI(t *testing.T) {
	rows := []conceptExample{
		{positive: true, linear: []float32{1, 0}},
		{positive: true, linear: []float32{0, 1}},
		{linear: []float32{-.6, -.8}},
	}
	head, err := fitConceptHead(t.Context(), rows, false, 2)
	// Reference values from scripts/train-video-concept.py fit(). The
	// unbalanced examples exercise class weighting and the shifted bias.
	if err != nil || head.Method != "logistic" || math.Abs(float64(head.Weights[0])-3.26086585) > 1e-6 || math.Abs(float64(head.Weights[1])-3.49771497) > 1e-6 || math.Abs(head.Bias-.69108142624) > 1e-6 {
		t.Fatal(head, err)
	}
	proto, err := fitConceptHead(t.Context(), rows[:2], false, 2)
	if err != nil || proto.Method != "prototype" || proto.Bias != 0 || math.Abs(float64(proto.Weights[1])-math.Sqrt(.5)) > 1e-6 {
		t.Fatal(proto, err)
	}
	rows[2].linear = rows[0].linear
	if _, err := fitConceptHead(t.Context(), []conceptExample{rows[0], rows[2]}, false, 2); err == nil {
		t.Fatal("identical classes accepted")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := fitConceptHead(ctx, rows, false, 2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestFitVideoConceptRanges(t *testing.T) {
	zero, middle, last := 0., 5.456, 11.9
	for _, c := range []struct {
		ts                    *float64
		duration, start, span int64
	}{
		{nil, 12000, 4000, 4000}, {&zero, 12000, 0, 4000}, {&middle, 12000, 3456, 4000}, {&last, 12000, 8000, 4000}, {nil, 1100, 0, 1100},
	} {
		start, span := conceptRange(c.duration, c.ts)
		if start != c.start || span != c.span {
			t.Fatal(start, span)
		}
	}
	for _, bad := range []float64{-1, math.NaN(), math.Inf(1)} {
		if _, err := fitVideoConcept(t.Context(), []ConceptSample{{Path: "test.mp4", Positive: true, TimeStamp: &bad}}, "sample", true, nil); err == nil || !strings.Contains(err.Error(), "timestamp") {
			t.Fatal(err)
		}
	}
	if _, err := fitVideoConcept(t.Context(), []ConceptSample{{Path: "photo.jpg", Positive: true}}, "photo", false, nil); err == nil || !strings.Contains(err.Error(), "invalid video") {
		t.Fatal(err)
	}
}

func TestConceptClipsSkipBrokenInputsOnly(t *testing.T) {
	first, later := 2., 8.
	samples := []ConceptSample{
		{Path: "missing.mp4", Positive: true},
		{Path: "missing.mp4", Positive: true, TimeStamp: &later},
		{Path: "damaged.mp4", Positive: true, TimeStamp: &first},
		{Path: "damaged.mp4", Positive: true, TimeStamp: &later},
		{Path: "short.mp4"},
		{Path: "valid.mp4"},
	}
	paths, groups, err := groupConceptSamples(t.Context(), samples, "test", "video")
	if err != nil {
		t.Fatal(err)
	}
	probe := func(_ context.Context, path string) (int64, error) {
		if path == "missing.mp4" {
			return 0, os.ErrNotExist
		}
		return 12000, nil
	}
	decode := func(_ context.Context, path string, start, span int64, fps float64, visit func(int64, []byte) error) error {
		if err := visit(start, []byte{1}); err != nil {
			return err
		}
		if path == "short.mp4" {
			return nil
		}
		if err := visit(start+125, []byte{2}); err != nil {
			return err
		}
		if path == "damaged.mp4" && start == 0 {
			// FFmpeg can emit frames before it encounters corruption.
			return errors.New("ffmpeg: [h264] Invalid NAL unit size")
		}
		return nil
	}
	calls := 0
	enc := temporalTestEncoder{video: func([][]byte) ([]float32, error) {
		calls++
		v := make([]float32, 1024)
		v[0] = 1
		return v, nil
	}}
	last := 0
	var lines []string
	report := func(done int, message string) {
		if done < last || done > len(samples) {
			t.Fatalf("progress %d -> %d", last, done)
		}
		last = done
		lines = append(lines, message)
	}
	rows, err := collectConceptClips(t.Context(), samples, paths, groups, true, enc, probe, decode, report)
	if err != nil || len(rows) != 2 || !rows[0].positive || rows[1].positive || calls != 12 || last != len(samples) {
		t.Fatal(len(rows), calls, last, err)
	}
	for _, part := range []string{"missing.mp4", "damaged.mp4", "Invalid NAL unit size", "short.mp4", "1 positive, 1 negative", "4 unreadable"} {
		if !strings.Contains(strings.Join(lines, "\n"), part) {
			t.Fatalf("missing %q in %v", part, lines)
		}
	}

	ignore := func(int, string) {}
	broken := errors.New("encoder disconnected")
	enc.video = func([][]byte) ([]float32, error) { return nil, broken }
	if _, err = collectConceptClips(t.Context(), samples, paths, groups, false, enc, probe, decode, ignore); !errors.Is(err, broken) {
		t.Fatal("masked encoder failure", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	stop := func(context.Context, string) (int64, error) { cancel(); return 0, os.ErrNotExist }
	if _, err = collectConceptClips(ctx, samples, paths, groups, false, enc, stop, decode, ignore); !errors.Is(err, context.Canceled) {
		t.Fatal("masked cancellation", err)
	}
}

func TestFitConceptTemporalFeatures(t *testing.T) {
	var frames []conceptFrame
	decode := func(ctx context.Context, path string, start, span int64, fps float64, visit func(int64, []byte) error) error {
		if start != 1000 || span != 4000 || fps != 8 {
			t.Fatalf("bad range: %d %d %g", start, span, fps)
		}
		for i := range 32 {
			f := conceptFrame{float64(i) / 8, []byte{byte(i)}}
			frames = append(frames, f)
			if err := visit(start+int64(i)*125, f.image); err != nil {
				return err
			}
		}
		return nil
	}
	calls := 0
	enc := temporalTestEncoder{video: func(images [][]byte) ([]float32, error) {
		calls++
		if len(images) != 16 {
			t.Fatalf("wrong number of frames: %d", len(images))
		}
		v := make([]float32, 1024)
		v[0], v[1] = float32(images[0][0]), float32(images[15][0])
		return v, nil
	}}
	row, err := conceptFeatures(t.Context(), "test.mp4", 1000, 4000, true, enc, decode)
	if err != nil || calls != 6 || len(row.linear) != 1024 || len(row.temporal) != 4096 {
		t.Fatal(calls, err)
	}
	score, err := temporalConceptScore(t.Context(), enc, frames, 4, row.temporal)
	if err != nil || math.Abs(score-1) > 1e-7 {
		t.Fatal(score, err)
	}
	calls = 0
	if _, err := conceptFeatures(t.Context(), "test.mp4", 1000, 4000, false, enc, decode); err != nil || calls != 1 {
		t.Fatal(calls, err)
	}
}

func TestFitPhotoConceptStoredVectors(t *testing.T) {
	db := newMomentTestDB(t)
	model := TextSearchModel()
	samples := []ConceptSample{{Path: "private.jpg", Tag: "secret", Positive: true}, {Path: "other.png"}}
	for i, s := range samples {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", s.Path); err != nil {
			t.Fatal(err)
		}
		v := make([]float32, model.Dim)
		v[i] = 2
		if err := media.UpsertEmbedding(db, s.Path, model.ID, v, 1); err != nil {
			t.Fatal(err)
		}
	}
	last := -1
	data, err := fitPhotoConcept(t.Context(), db, samples, "  my phrase  ", func(done, total int, msg string) {
		if total != 3 || done < last || done > total || msg == "" {
			t.Fatal(done, total, msg)
		}
		last = done
	})
	if err != nil || last != 3 || bytes.Contains(data, []byte("private")) || bytes.Contains(data, []byte("secret")) {
		t.Fatal(err, last)
	}
	var artifact videoConcept
	if err := json.Unmarshal(data, &artifact); err != nil {
		t.Fatal(err)
	}
	h := artifact.Models.Linear
	if !artifact.compatible("photo") || artifact.compatible("video") || artifact.Concept != "my phrase" || h.Method != "logistic" || h.Weights[0] <= 0 || h.Weights[1] >= 0 || artifact.Models.Temporal.Weights != nil {
		t.Fatal("invalid photo classifier")
	}
	for _, bad := range []ConceptSample{{Path: "missing.jpg"}, {Path: "video.mp4"}, {Path: "private.jpg"}} {
		if _, err := fitPhotoConcept(t.Context(), db, []ConceptSample{samples[0], bad}, "example", nil); err == nil {
			t.Fatal("invalid sample accepted", bad)
		}
	}
}

func TestFitPhotoConceptBatches(t *testing.T) {
	db := newMomentTestDB(t)
	model := TextSearchModel()
	samples := make([]ConceptSample, 501)
	v := make([]float32, model.Dim)
	v[0] = 1
	for i := range samples {
		path := fmt.Sprintf("photo-%d.jpg", i)
		samples[i] = ConceptSample{Path: path, Positive: true}
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", path); err != nil {
			t.Fatal(err)
		}
		if err := media.UpsertEmbedding(db, path, model.ID, v, 1); err != nil {
			t.Fatal(err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	data, err := fitPhotoConcept(ctx, db, samples, "example", func(done, total int, msg string) {
		if done == 500 {
			cancel()
		}
	})
	if !errors.Is(err, context.Canceled) || data != nil {
		t.Fatal("expected cancellation before fitting", err)
	}
	// Simulate a corrupt legacy row. UpsertEmbedding rejects zero vectors.
	if _, err := db.Exec("UPDATE media_embedding SET vector=zeroblob(length(vector)) WHERE media_path=? AND model=?", samples[500].Path, model.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := fitPhotoConcept(t.Context(), db, samples, "example", nil); err == nil {
		t.Fatal("invalid vector in final batch was ignored")
	}
}

// Opt-in end-to-end coverage with the installed, read-only Clipstral model.
// Compile next to bin/ so bundled ffmpeg and ffprobe resolve. No library I/O.
func TestFitVideoConceptInstalled(t *testing.T) {
	if os.Getenv("LOWKEY_MOMENT_SMOKE") != "1" {
		t.Skip("requires installed motion model")
	}
	previous := appconfig.Get()
	t.Cleanup(func() { appconfig.Set(previous) })
	appconfig.Set(appconfig.Config{OnnxFileTimeoutSeconds: 120})
	dir := t.TempDir()
	file := filepath.Join(dir, "private example.mp4")
	cmd := exec.CommandContext(t.Context(), deps.MustBundled("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=8:rate=12:size=256x160", "-c:v", "mpeg4", file)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v %s", err, out)
	}
	zero, end := 0., 8.
	samples := []ConceptSample{{Path: file, TimeStamp: &zero, Positive: true}, {Path: file, TimeStamp: &end}}
	last := -1
	data, err := fitVideoConcept(t.Context(), samples, "moving pattern", true, func(done, total int, msg string) {
		if total != 4 || done < last || done > total || msg == "" {
			t.Fatal(done, total, msg)
		}
		last = done
	})
	if err != nil || last != 4 || bytes.Contains(data, []byte("private")) {
		t.Fatal(err, last)
	}
	if err := os.WriteFile(filepath.Join(dir, "test.json"), data, 0600); err != nil {
		t.Fatal(err)
	}
	models := loadVideoConcepts(dir)
	if len(models) != 1 || models[0].Concept != "moving pattern" || !models[0].Models.Temporal.valid(4096) || models[0].Models.Linear.Method != "logistic" {
		t.Fatal("search could not load trained model")
	}
}
