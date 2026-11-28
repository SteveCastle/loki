package tasks

import (
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestJoinVideosArgs(t *testing.T) {
	clips := []joinClip{{Path: "a.mp4", Audio: true, Duration: 5}, {Path: "b.mp4", Duration: 2.5}}
	// the clips' own sound: a silent clip gets silence of its length
	own := strings.Join(joinVideosArgs(clips, 1280, 720, "24/1", "", 0, 7.5, "mp4", "high", "out.mp4"), " ")
	for _, want := range []string{"-i a.mp4 -i b.mp4", "[0:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad,atrim=duration=5[a0]", "anullsrc=r=48000:cl=stereo,atrim=duration=2.5[a1]", "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]", "scale=1280:720", "fps=24/1", "-y out.mp4"} {
		if !strings.Contains(own, want) {
			t.Errorf("own sound lacks %q:\n%s", want, own)
		}
	}
	if strings.Contains(own, " -t ") || strings.Contains(own, "-shortest") {
		t.Errorf("own sound is cut: %s", own)
	}
	// one track over the whole result, from its start, for exactly the clips' length
	laid := strings.Join(joinVideosArgs(clips, 1280, 720, "24/1", "song.mp3", 12.5, 7.5, "mp4", "high", "out.mp4"), " ")
	for _, want := range []string{"-ss 12.5 -i song.mp3", "[v0][v1]concat=n=2:v=1:a=0[v]", "[2:a:0]aresample=48000,apad[a]", "-t 7.5"} {
		if !strings.Contains(laid, want) {
			t.Errorf("a laid track lacks %q:\n%s", want, laid)
		}
	}
	if strings.Contains(laid, "anullsrc") || strings.Contains(laid, "[0:a:0]") {
		t.Errorf("a laid track still uses the clips' sound: %s", laid)
	}
}

// Real ffmpeg (the one on PATH): three clips of two sizes (one silent) become
// one video as long as all of them, with sound, in both sound modes.
func TestJoinVideosRealFFmpeg(t *testing.T) {
	ffmpeg, err := exec.LookPath("ffmpeg")
	ffprobe, err2 := exec.LookPath("ffprobe")
	if err != nil || err2 != nil {
		t.Skip("no ffmpeg on PATH")
	}
	dir := t.TempDir()
	run := func(args ...string) {
		t.Helper()
		if out, err := exec.Command(ffmpeg, append([]string{"-y", "-loglevel", "error"}, args...)...).CombinedOutput(); err != nil {
			t.Fatalf("ffmpeg %v: %v\n%s", args, err, out)
		}
	}
	a, b, c, song := filepath.Join(dir, "a.mp4"), filepath.Join(dir, "b.mp4"), filepath.Join(dir, "c.mp4"), filepath.Join(dir, "song.wav")
	run("-f", "lavfi", "-i", "testsrc=size=320x180:rate=24", "-f", "lavfi", "-i", "sine=frequency=440", "-t", "1", "-pix_fmt", "yuv420p", a)
	run("-f", "lavfi", "-i", "testsrc=size=160x160:rate=30", "-t", "0.5", "-pix_fmt", "yuv420p", b)
	run("-f", "lavfi", "-i", "testsrc=size=320x180:rate=24", "-f", "lavfi", "-i", "sine=frequency=660", "-t", "1", "-pix_fmt", "yuv420p", c)
	run("-f", "lavfi", "-i", "sine=frequency=220", "-t", "3", song) // shorter than the clips after its start: padded
	clips := []joinClip{{Path: a, Audio: true, Duration: 1}, {Path: b, Duration: 0.5}, {Path: c, Audio: true, Duration: 1}}

	for name, track := range map[string]string{"own sound": "", "a laid track": song} {
		out := filepath.Join(dir, strings.ReplaceAll(name, " ", "_")+".mp4")
		args := joinVideosArgs(clips, 320, 180, "24/1", track, 2, 2.5, "mp4", "small", out)
		run(append(append([]string{}, args[:len(args)-2]...), out)...) // (run adds -y itself)
		probe, err := exec.Command(ffprobe, "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "compact", out).Output()
		if err != nil {
			t.Fatal(err)
		}
		got := string(probe)
		if !strings.Contains(got, "width=320|height=180") || !strings.Contains(got, "codec_type=audio") || !strings.Contains(got, "duration=2.5") {
			t.Errorf("%s: want 320x180 with sound, 2.5 s:\n%s", name, got)
		}
	}
}
