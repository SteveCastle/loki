package main

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"

	depspkg "github.com/stevecastle/shrike/deps"
)

func TestVideoThumbnailStart(t *testing.T) {
	for _, c := range []struct{ duration, target, want float64 }{
		{16, 0, 6}, {16, -1, 0}, {16, 0.125, 0}, {16, 7.875, 5.875}, {16, 15.9, 12}, {16, 18, 12},
		{4, 3.99, 0}, {2, 0, 0}, {0.04, 5, 0}, {0, 0, 0}, {0, 10, 8},
	} {
		if got := videoThumbnailStart(c.duration, c.target); got != c.want {
			t.Errorf("duration=%g target=%g: start=%g want %g", c.duration, c.target, got, c.want)
		}
	}
}

func TestVideoThumbnailContextCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := generateVideoThumbnailContext(ctx, "unused", "missing", "unused", "thumbnail_path_600", 0); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancellation, got %v", err)
	}
}

func TestVideoThumbnailFourSecondWindow(t *testing.T) {
	tool := func(name string) string {
		if bin := depspkg.BundledOrEmpty(name); bin != "" {
			return bin
		}
		bin, err := exec.LookPath(name)
		if err != nil {
			t.Skipf("%s unavailable", name)
		}
		return bin
	}
	ffmpeg, ffprobe := tool("ffmpeg"), tool("ffprobe")
	dir := t.TempDir()
	source := filepath.Join(dir, "portrait.mp4")
	// Distinct first-frame colors establish which part of the source was used.
	// A longer audio stream must not move the video midpoint or last window.
	pattern := "color=black:s=540x960:r=10:d=10," +
		"drawbox=color=white:t=fill:enable='gte(t,3)'," +
		"drawbox=color=gray:t=fill:enable='gte(t,4)'," +
		"drawbox=color=red:t=fill:enable='gte(t,6)'"
	if output, err := exec.Command(ffmpeg, "-v", "error", "-f", "lavfi", "-i", pattern,
		"-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=14", source).CombinedOutput(); err != nil {
		t.Fatalf("make synthetic video: %v %s", err, output)
	}
	for _, c := range []struct {
		name, cache     string
		target          float64
		size, firstGray int
	}{
		{"first", "thumbnail_path_1200", -1, 448, 0},
		{"midpoint", "thumbnail_path_600", 0, 448, 255},
		{"tag", "thumbnail_path_100", 6.5, 100, 128},
		{"end", "thumbnail_path_600", 9.8, 448, 76},
	} {
		t.Run(c.name, func(t *testing.T) {
			preview := filepath.Join(dir, c.name+".mp4")
			if err := generateVideoThumbnailWithProbe(t.Context(), ffmpeg, ffprobe, source, preview, c.cache, c.target); err != nil {
				t.Fatal(err)
			}
			out, err := exec.Command(ffprobe, "-v", "error", "-of", "json", "-show_entries", "stream=width,height,pix_fmt,duration", preview).Output()
			if err != nil {
				t.Fatal(err)
			}
			var result struct {
				Streams []struct {
					Width, Height int
					PixFmt        string `json:"pix_fmt"`
					Duration      string
				}
			}
			if err := json.Unmarshal(out, &result); err != nil || len(result.Streams) != 1 {
				t.Fatalf("expected only video: %s", out)
			}
			stream := result.Streams[0]
			duration, err := strconv.ParseFloat(stream.Duration, 64)
			if err != nil || math.Abs(duration-4) > .05 || stream.Height != c.size || stream.Width%2 != 0 || stream.Width >= stream.Height || stream.PixFmt != "yuv420p" {
				t.Fatalf("unexpected preview: %s", out)
			}
			pixel, err := exec.Command(ffmpeg, "-v", "error", "-i", preview, "-frames:v", "1", "-vf", "scale=2:2", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1").Output()
			if err != nil || len(pixel) != 4 || math.Abs(float64(pixel[0])-float64(c.firstGray)) > 6 {
				t.Fatalf("wrong first frame: got grayscale %v want %d, err %v", pixel, c.firstGray, err)
			}
		})
	}
}
