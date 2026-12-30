package tasks

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"math"
	"os"
	"testing"
	"time"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/embedvec"
)

func TestMomentEncoderValidation(t *testing.T) {
	for _, v := range [][]float32{nil, {1}, {0, 0}, {1, float32(math.NaN())}, {float32(math.Inf(1)), 1}} {
		if _, err := checkedMomentVector(v, 2); err == nil {
			t.Errorf("accepted %v", v)
		}
	}
	if v, err := checkedMomentVector([]float32{3, 4}, 2); err != nil || v[0] != .6 || v[1] != .8 {
		t.Fatalf("normalization %v, %v", v, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	if _, err := NewMomentEncoder(ctx, "unknown-model", false); err == nil {
		t.Fatal("unknown model accepted")
	}
	cancel()
	if _, err := NewMomentEncoder(ctx, MomentMotionModel, false); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := (&clipstralEncoder{ctx: ctx}).Video([][]byte{{1}}); err == nil {
		t.Fatal("short clip accepted")
	}
	if _, err := (&frameEncoder{}).Text("query"); err == nil {
		t.Fatal("text on image-only encoder")
	}
	if _, err := (&frameEncoder{}).Video(nil); err == nil {
		t.Fatal("video on still encoder")
	}
}

func TestMomentEncoderMotionCancellation(t *testing.T) {
	// Hold the shared GPU slot as an indexing request would. A canceled
	// search must return without starting or disturbing the current worker.
	motionSession.gate <- struct{}{}
	defer func() { <-motionSession.gate }()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	result := make(chan error, 1)
	go func() {
		_, err := (&clipstralEncoder{ctx: ctx}).Text("moving")
		result <- err
	}()
	cancel()
	select {
	case err := <-result:
		if !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("queued motion call did not cancel")
	}
}

func TestMomentEncoderMissingSnapshot(t *testing.T) {
	t.Setenv("HF_HUB_CACHE", t.TempDir())
	if MomentMotionReady() {
		t.Fatal("missing snapshot marked ready")
	}
	if _, err := NewMomentEncoder(t.Context(), MomentMotionModel, true); err == nil {
		t.Fatal("missing snapshot accepted")
	}
}

// Opt-in: compile beside media-server/bin to exercise installed models and
// the app's real subprocess protocol without reading any library data.
func TestMomentEncoderInstalled(t *testing.T) {
	if os.Getenv("LOWKEY_MOMENT_SMOKE") != "1" {
		t.Skip("requires installed models")
	}
	// The standalone test process never runs the server's config loader.
	prev := appconfig.Get()
	t.Cleanup(func() { appconfig.Set(prev) })
	appconfig.Set(appconfig.Config{OnnxFileTimeoutSeconds: 120})
	frames := make([][]byte, 16)
	for i := range frames {
		img := image.NewRGBA(image.Rect(0, 0, 224, 112))
		for y := 30; y < 80; y++ {
			for x := i * 10; x < i*10+30; x++ {
				img.Set(x, y, color.White)
			}
		}
		var b bytes.Buffer
		if err := jpeg.Encode(&b, img, nil); err != nil {
			t.Fatal(err)
		}
		frames[i] = b.Bytes()
	}
	for _, id := range []string{DefaultEmbedModelID, "dinov2-base", MomentMotionModel} {
		t.Run(id, func(t *testing.T) {
			encoder, err := NewMomentEncoder(t.Context(), id, false)
			if err != nil {
				t.Fatal(err)
			}
			defer encoder.Close()
			dim := 768
			if id == MomentMotionModel {
				dim = 1024
			}
			check := func(v []float32, err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
				if len(v) != dim || math.Abs(float64(embedvec.CosineSim(v, v))-1) > .001 {
					t.Fatalf("bad %d-vector", len(v))
				}
			}
			check(encoder.Image(frames[0]))
			check(encoder.Image(frames[1]))
			if id != "dinov2-base" {
				check(encoder.Text("a white rectangle moving to the right"))
			}
			if id == MomentMotionModel {
				check(encoder.Video(frames))
			}
		})
	}
}
