package tasks

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
)

type temporalTestEncoder struct {
	MomentEncoder
	video func([][]byte) ([]float32, error)
}

func (e temporalTestEncoder) Video(images [][]byte) ([]float32, error) { return e.video(images) }

func TestTemporalConceptFeatures(t *testing.T) {
	// First presentations fall at 0, 1/8 ... 31/8 seconds. The full window
	// should keep even frames; each half-window uses 16 consecutive frames.
	var frames []conceptFrame
	for i := 0; i < 32; i++ {
		frames = append(frames, conceptFrame{float64(i) / 8, []byte{byte(i)}})
	}
	// Use non-unit synthetic embeddings, normalized to a known pattern.
	vecs := [][2]float32{{2, 0}, {0, 4}, {3, 0}, {0, -1}, {0, 2}, {-4, 0}}
	calls := 0
	enc := temporalTestEncoder{video: func(images [][]byte) ([]float32, error) {
		if len(images) != 16 {
			t.Fatalf("expected 16 frames, got %d", len(images))
		}
		for j, img := range images {
			want := 2 * j
			if calls > 0 {
				want = (calls-1)*4 + j
			}
			if int(img[0]) != want {
				t.Fatalf("window %d frame %d: got %d want %d", calls, j, img[0], want)
			}
		}
		out := make([]float32, 1024)
		out[0], out[1] = vecs[calls][0], vecs[calls][1]
		calls++
		return out, nil
	}}
	// Expected first two coordinates of each block as computed by the
	// trainer. These cover both signs and both lag averaging denominators.
	parts := []float64{1, 0, 0, .2, .75, 1.25, 2. / 3, 4. / 3}
	var norm float64
	for _, x := range parts {
		norm += x * x
	}
	for i, want := range parts {
		calls = 0
		weights := make([]float32, 4096)
		weights[(i/2)*1024+i%2] = 3
		got, err := temporalConceptScore(t.Context(), enc, frames, 4, weights)
		if err != nil || calls != 6 || math.Abs(got-want/math.Sqrt(norm)) > 1e-7 {
			t.Fatalf("part %d score=%g, calls=%d err=%v", i, got, calls, err)
		}
	}
}

func TestTemporalConceptSparseWindow(t *testing.T) {
	frames := []conceptFrame{{0, []byte{1}}, {.01, []byte{2}}, {1.8, []byte{3}}, {2, []byte{4}}}
	got := conceptWindow(frames, 0, 2)
	// Discard the second frame in the first bin and the excluded endpoint.
	if len(got) != 16 || got[7][0] != 1 || got[8][0] != 3 || got[15][0] != 3 {
		t.Fatalf("sparse window: %v", got)
	}
	for _, frame := range conceptWindow(frames, 1, .5) {
		if frame[0] != 3 {
			t.Fatalf("nearest presentation: %v", frame)
		}
	}
}

func TestTemporalConceptRerank(t *testing.T) {
	hits := []MomentHit{
		{Path: "low", StartMS: 1000, EndMS: 9000, Score: .9},
		{Path: "s3://skip/video.mp4", StartMS: 500, EndMS: 2500, Score: .8},
		{Path: "missing", StartMS: 0, EndMS: 4000, Score: .7},
		{Path: "high", StartMS: 5000, EndMS: 7000, Score: .6},
		{Path: "high", StartMS: 5000, EndMS: 7000, Score: .5},
		{Path: "tail", StartMS: 0, EndMS: 3000, Score: .4},
	}
	original := slices.Clone(hits)
	weights := make([]float32, 4096)
	weights[0] = 1
	calls := 0
	decode := func(ctx context.Context, path string, start, span int64, fps float64, visit func(int64, []byte) error) error {
		calls++
		var dim byte
		switch path {
		case "low":
			if start != 3000 || span != 4000 {
				t.Fatalf("bad centered window %d + %d", start, span)
			}
			dim = 1
		case "high":
			if start != 5000 || span != 2000 {
				t.Fatalf("bad short window %d + %d", start, span)
			}
		case "missing":
			return errors.New("offline")
		default:
			t.Fatalf("unwanted decode of %s", path)
		}
		if fps != 8 {
			t.Fatalf("unexpected sample rate %g", fps)
		}
		for i := int64(0); i < span; i += 125 {
			if err := visit(start+i, []byte{dim}); err != nil {
				return err
			}
		}
		return nil
	}
	enc := temporalTestEncoder{video: func(images [][]byte) ([]float32, error) {
		v := make([]float32, 1024)
		v[images[0][0]] = 1
		return v, nil
	}}
	if err := rerankTemporalWith(t.Context(), hits, enc, weights, decode); err != nil {
		t.Fatal(err)
	}
	if calls != 3 {
		t.Fatalf("%d decodes", calls)
	}
	for i, rank := range []int{3, 1, 2, 4, 0, 5} {
		want := original[rank]
		want.Score = original[i].Score
		if hits[i] != want {
			t.Fatalf("slot %d: %+v want %+v", i, hits[i], want)
		}
	}
}

func TestTemporalConceptFallbackAndCancellation(t *testing.T) {
	hits := []MomentHit{{Path: "s3://missing/file", StartMS: 0, EndMS: 4000}, {Path: "no-file", StartMS: 0, EndMS: 4000}}
	before := slices.Clone(hits)
	w := make([]float32, 4096)
	w[0] = 1
	if err := rerankTemporalConcept(t.Context(), hits, nil, w); err != nil || !slices.Equal(hits, before) {
		t.Fatalf("fallback: %v %v", hits, err)
	}
	if err := rerankTemporalConcept(t.Context(), hits, nil, w[:1024]); err == nil {
		t.Fatal("accepted linear weights")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := rerankTemporalConcept(ctx, hits, nil, w); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
