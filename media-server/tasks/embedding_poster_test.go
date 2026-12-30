package tasks

import (
	"image/jpeg"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/stevecastle/shrike/deps"
)

// Run with the test executable next to bin/ to exercise bundled FFmpeg.
func TestEmbeddingPosterStream(t *testing.T) {
	ffmpeg := deps.BundledOrEmpty("ffmpeg")
	if ffmpeg == "" || deps.BundledOrEmpty("ffprobe") == "" {
		t.Skip("bundled FFmpeg unavailable")
	}
	dir := t.TempDir()
	file := filepath.Join(dir, "example.mp4")
	cover := filepath.Join(dir, "art.jpg")
	run := func(args ...string) {
		t.Helper()
		if out, err := exec.CommandContext(t.Context(), ffmpeg, append([]string{"-v", "error", "-nostdin"}, args...)...).CombinedOutput(); err != nil {
			t.Fatalf("%v %s", err, out)
		}
	}
	run("-f", "lavfi", "-i", "color=black:s=320x240", "-frames:v", "1", cover)
	run("-f", "lavfi", "-i", "color=black:s=160x90:r=10:d=6,drawbox=color=white:t=fill:enable='between(t,2,4)'",
		"-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=12", "-i", cover,
		"-map", "0:v", "-map", "1:a", "-map", "2:v", "-c:v:1", "copy", "-disposition:v:1", "attached_pic", file)
	if d := probeVideoDuration(t.Context(), file); d != 6 {
		t.Fatal(d)
	}
	poster, err := extractVideoFrame(t.Context(), file, filepath.Join(dir, "poster.jpg"))
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(poster)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := jpeg.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	r, _, _, _ := img.At(0, 0).RGBA()
	if img.Bounds().Dx() != 160 || r < 60000 {
		t.Fatal(img.Bounds(), r)
	}
}
