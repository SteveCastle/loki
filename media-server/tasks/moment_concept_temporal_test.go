package tasks

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/stevecastle/shrike/media"
)

type temporalTestEncoder struct {
	MomentEncoder
	video func([][]byte) ([]float32, error)
}

func (e temporalTestEncoder) Video(images [][]byte) ([]float32, error) { return e.video(images) }

// temporal_features() concatenates the unit full-clip embedding, mean of
// five unit subclip embeddings and mean absolute changes at lags 1 and 2.
// Accumulate its normalized dot product directly, without allocating the
// concatenated feature. A shared classifier intercept cannot affect order.
func temporalConceptScore(ctx context.Context, enc MomentEncoder, frames []conceptFrame, span float64, weights []float32) (float64, error) {
	var clips [6][]float32
	for i := range clips {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		start, length := 0., span
		if i > 0 {
			start, length = float64(i-1)*span/8, span/2
		}
		vec, err := enc.Video(conceptWindow(frames, start, length))
		if err != nil {
			return 0, err
		}
		clips[i], err = checkedMomentVector(vec, temporalConceptDim)
		if err != nil {
			return 0, err
		}
	}
	var dot, featureNorm, weightNorm float64
	for d, base := range clips[0] {
		parts := [4]float64{float64(base)}
		for i := 1; i <= 5; i++ {
			x := float64(clips[i][d])
			parts[1] += x / 5
			if i > 1 {
				parts[2] += math.Abs(x-float64(clips[i-1][d])) / 4
			}
			if i > 2 {
				parts[3] += math.Abs(x-float64(clips[i-2][d])) / 3
			}
		}
		for p, x := range parts {
			w := float64(weights[p*temporalConceptDim+d])
			dot += x * w
			featureNorm += x * x
			weightNorm += w * w
		}
	}
	if weightNorm == 0 || math.IsNaN(weightNorm) || math.IsInf(weightNorm, 0) {
		return 0, errors.New("invalid temporal concept weights")
	}
	return dot / math.Sqrt(featureNorm*weightNorm), nil
}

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

	weights := make([]float32, 4096)
	weights[0] = 1
	calls := 0
	decode := func(ctx context.Context, path string, start, span int64, fps float64, visit func(int64, []byte) error) error {
		calls++
		var dim byte
		switch path {
		case "low":
			if start != 1000 || span != 8000 {
				t.Fatalf("bad indexed window %d + %d", start, span)
			}
			dim = 1
		case "high":
			if start != 5000 || span != 2000 {
				t.Fatalf("bad short window %d + %d", start, span)
			}
		case "tail":
			dim = 0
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
	m := learnedMotion{temporal: conceptHead{Method: "logistic", Weights: weights, Bias: -.2}, vectors: [][]float32{{1}}, required: []conceptHead{{}}}
	near := []MomentHit{{Path: "high", StartMS: 10000, EndMS: 12000, TimeMS: 11000, Score: -.3}, {Path: "missing", EndMS: 4000, Score: -.1}}
	rescued := func(ctx context.Context, path string, start, span int64, fps float64, visit func(int64, []byte) error) error {
		if start == 10000 {
			return decode(ctx, path, 5000, span, fps, func(ms int64, b []byte) error { return visit(ms+5000, b) })
		}
		return decode(ctx, path, start, span, fps, visit)
	}
	got, err := m.rescoreTemporal(t.Context(), hits, near, enc, rescued, defaultFalloff)
	if err != nil {
		t.Fatal(err)
	}
	if calls != 6 || len(got) != 5 {
		t.Fatalf("decodes %d results %+v", calls, got)
	}
	var found, tail bool
	for _, h := range got {
		if h.Path == "low" {
			t.Fatal("ignored temporal bias")
		}
		if h.Path == "tail" {
			tail = h.Temporal
		}
		if h.TimeMS == 11000 {
			found = h.Temporal && h.ConceptScore > .6 && h.LinearScore < .5 && h.LinearScore > .4
		}
		if (h.Path == "missing" || h.Path == "s3://skip/video.mp4") && h.Temporal {
			t.Fatal("lost linear fallback")
		}
	}
	if !found || !tail {
		t.Fatal(got)
	}
}

func TestTemporalConceptFallbackAndCancellation(t *testing.T) {
	hits := []MomentHit{{Path: "s3://missing/file", EndMS: 4000}}
	w := make([]float32, 4096)
	w[0] = 1
	m := learnedMotion{temporal: conceptHead{Weights: w, Method: "logistic"}}
	if got, err := m.rescoreTemporal(t.Context(), hits, nil, nil, nil, defaultFalloff); err != nil || !slices.Equal(got, hits) {
		t.Fatal(got, err)
	}
	m.temporal.Weights = w[:1024]
	if _, err := m.rescoreTemporal(t.Context(), hits, nil, nil, nil, defaultFalloff); err == nil {
		t.Fatal("accepted linear weights")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := m.rescoreTemporal(ctx, hits, nil, nil, nil, defaultFalloff); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestTemporalConceptBoundaryPool(t *testing.T) {
	db := newMomentTestDB(t)
	ctx := t.Context()
	if _, err := db.Exec("INSERT INTO media(path) VALUES ('video.mp4')"); err != nil {
		t.Fatal(err)
	}
	id, _, _, err := media.BeginMomentIndex(ctx, db, "video.mp4", MomentMotionModel, 0, 4000, false)
	if err != nil {
		t.Fatal(err)
	}
	var records []media.Moment
	for i := range 42 {
		start := int64(2000 * i)
		records = append(records, media.Moment{StartMS: start, EndMS: start + 4000, Vector: []float32{float32(i - 40), 10}})
	}
	if err := media.SaveMoments(ctx, db, id, records, true); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec("UPDATE video_clip_embedding SET vector=x'01' WHERE start_ms=2000"); err != nil {
		t.Fatal(err)
	}
	w := []float32{1, 0}
	m := &learnedMotion{required: []conceptHead{{Method: "logistic", Weights: w, Bias: -.01}}, vectors: [][]float32{w}}
	var near momentHeap
	q := MomentQuery{Limit: 1, learned: m, temporalPool: &near}
	hits, err := topMoments(ctx, db, MomentMotionModel, true, w, q)
	if err != nil || len(hits) != 1 || hits[0].MatchStartMS != 82000 || hits[0].ConceptMode != "video" || hits[0].LinearScore <= .5 {
		t.Fatal(hits, err)
	}
	if len(near) > temporalMisses*4 {
		t.Fatal("unbounded near misses")
	}
	misses := distinctMoments(near, temporalMisses)
	if len(misses) != temporalMisses || misses[0].MatchStartMS != 80000 || misses[0].Score >= 0 {
		t.Fatal(misses)
	}
}
