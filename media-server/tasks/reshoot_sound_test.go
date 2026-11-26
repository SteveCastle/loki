package tasks

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
)

func TestSoundTrackArgs(t *testing.T) {
	p := reshootParamsFromOptions(map[string]any{"prompt": "x", "duration": 30.0, "soundtrack": "C:/m/song.mp3", "soundstart": 12.375, "sounduse": "music"})
	args := strings.Join(buildReshootArgs(p, []string{"a.png"}, []string{"clip.mp4"}, []string{"voice.wav"}, "o.mp4", ""), " ")
	// a synced track: on the timeline from its start, before the other audio clips; the clips' soundtracks are left out
	for _, want := range []string{"--no-video-audio", "--audio-track C:/m/song.mp3@12.375 -a voice.wav"} {
		if !strings.Contains(args, want) {
			t.Errorf("args %q lack %q", args, want)
		}
	}
	// a voice: a plain reference window of the video's length, at most 30 s
	p = reshootParamsFromOptions(map[string]any{"prompt": "x", "duration": 5.0, "soundtrack": "C:/m/talk.mp4", "soundstart": 2.0, "sounduse": "voice"})
	if args := strings.Join(buildReshootArgs(p, nil, nil, nil, "o.mp4", ""), " "); !strings.Contains(args, "-a C:/m/talk.mp4@2,5.166666666666667") || strings.Contains(args, "--audio-track") {
		t.Errorf("voice args = %q", args)
	}
	p.Duration = 60
	if args := strings.Join(buildReshootArgs(p, nil, nil, nil, "o.mp4", ""), " "); !strings.Contains(args, "@2,30 ") {
		t.Errorf("long voice window not capped: %q", args)
	}
	// none: as before
	p = reshootParamsFromOptions(map[string]any{"prompt": "x"})
	if args := strings.Join(buildReshootArgs(p, nil, nil, nil, "o.mp4", ""), " "); strings.Contains(args, "--no-video-audio") || strings.Contains(args, "--audio-track") {
		t.Errorf("args without a track = %q", args)
	}
}

func TestSoundRoleGoesInTheRetentionSection(t *testing.T) {
	structured := "subject_definitions:\n<Subject 1> is the woman in <Picture 1>.\n\nretention_analysis:\n<Subject 1> (appears in [Shot 1]): fully_preserved - her face.\n\ndetailed_description:\n[Shot 1] She dances."
	got := withSoundRole(structured, soundUseMusic)
	want := "retention_analysis:\n<Subject 1> (appears in [Shot 1]): fully_preserved - her face.\n<Audio 1>: partially_copy - the music of <Audio 1>"
	if !strings.Contains(got, want) || !strings.HasSuffix(got, "[Shot 1] She dances.") {
		t.Errorf("structured:\n%s", got)
	}
	// plain prose: after it
	if got := withSoundRole("She dances on the roof.", soundUseSoundtrack); !strings.HasPrefix(got, "She dances on the roof.\n\n<Audio 1>: fully_copy") {
		t.Errorf("plain: %q", got)
	}
	// a prompt that already says what <Audio 1> is keeps its own line
	own := "She sings.\n<Audio 1>: fully_copy - her song."
	if got := withSoundRole(own, soundUseVoice); got != own {
		t.Errorf("own line replaced: %q", got)
	}
	if withSoundRole("", soundUseMusic) != "" {
		t.Error("an empty chunk prompt got a role line")
	}
}

func TestSoundTrackIsNoReferenceOfItsOwn(t *testing.T) {
	dir := t.TempDir()
	img := writeFileForTest(t, filepath.Join(dir, "hero.png"), "x")
	clip := writeFileForTest(t, filepath.Join(dir, "concert.mp4"), "x")
	a1 := writeFileForTest(t, filepath.Join(dir, "a1.mp3"), "x")
	a2 := writeFileForTest(t, filepath.Join(dir, "a2.mp3"), "x")
	a3 := writeFileForTest(t, filepath.Join(dir, "a3.mp3"), "x")
	p := reshootParams{SoundTrack: clip}
	var logs []string
	images, videos, audios, _ := planReshootInputs([]string{img, clip, a1, a2, a3}, p, func(m string) { logs = append(logs, m) })
	if len(images) != 1 || len(videos) != 0 {
		t.Errorf("images %q videos %q: the video track is not a picture reference", images, videos)
	}
	// the track takes one of the three audio slots
	if strings.Join(audios, "|") != a1+"|"+a2 || len(logs) != 1 || !strings.Contains(logs[0], "a3.mp3") {
		t.Errorf("audios %q, log %q", audios, logs)
	}
}

func TestReshootTaskWithAVoiceTrack(t *testing.T) {
	argsLog := installFakeAI(t)
	db := setupItemOpsDB(t)
	dir := t.TempDir()
	img := writeFileForTest(t, filepath.Join(dir, "hero.png"), "x")
	talk := writeFileForTest(t, filepath.Join(dir, "interview.mp4"), "x")
	q, j := newItemOpsJob(t, db, "reshoot", []string{
		"--prompt", "He says hello.", "--steps", "4", "--duration", "5", "--seed", "3",
		"--soundtrack", talk, "--soundstart", "1.5", "--sounduse", "voice",
	}, img+"\n"+talk)
	if err := reshootTask(j, q, &sync.Mutex{}); err != nil {
		t.Fatalf("reshoot: %v\n%s", err, jobLog(q, j.ID))
	}
	if got := q.GetJob(j.ID); got.State != jobqueue.StateCompleted {
		t.Fatalf("state = %v\n%s", got.State, jobLog(q, j.ID))
	}
	b, err := os.ReadFile(argsLog)
	if err != nil {
		t.Fatal(err)
	}
	var args []string
	if err := json.Unmarshal([]byte(strings.Split(strings.TrimSpace(string(b)), "\n")[0]), &args); err != nil {
		t.Fatal(err)
	}
	line := strings.Join(args, " ")
	for _, want := range []string{"-a " + talk + "@1.5,5.166666666666667", "--no-video-audio", "<Audio 1>: reference - the speaker's voice"} {
		if !strings.Contains(line, want) {
			t.Errorf("args lack %q:\n%s", want, line)
		}
	}
	if strings.Contains(line, "-v "+talk) {
		t.Errorf("the track went in as a picture reference too:\n%s", line)
	}
	if !strings.Contains(jobLog(q, j.ID), "sound track interview.mp4 from 1.50 s: its voice only") {
		t.Errorf("log lacks the track note:\n%s", jobLog(q, j.ID))
	}
}

// The result's own sound is exactly the window: as long as the picture (124
// frames = 5.1667 s), starting at the window's sample.
func TestKeepTrackSoundIsExactlyTheWindow(t *testing.T) {
	ffmpeg := toolPath("ffmpeg")
	if ffmpeg == "" {
		t.Skip("no ffmpeg")
	}
	dir := t.TempDir()
	video := filepath.Join(dir, "result.mp4")
	track := filepath.Join(dir, "track.wav")
	run := func(args ...string) {
		t.Helper()
		if out, err := exec.Command(ffmpeg, args...).CombinedOutput(); err != nil {
			t.Fatalf("ffmpeg %v: %v\n%s", args, err, out)
		}
	}
	run("-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=64x64:r=24", "-f", "lavfi", "-i", "sine=f=200:sample_rate=32000", "-map", "0:v", "-map", "1:a", "-frames:v", "124", "-t", "5.175", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", video)
	run("-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:sample_rate=44100:d=30", track)
	p := reshootParams{Duration: 5, SoundTrack: track, SoundStart: 175.0 / 24, SoundUse: soundUseSoundtrack, SoundKeep: true}
	if err := keepTrackSound(context.Background(), p, video); err != nil {
		t.Fatal(err)
	}
	probe := toolPath("ffprobe")
	if probe == "" {
		return
	}
	out, err := exec.Command(probe, "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0", video).Output()
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		f := strings.Split(strings.TrimSpace(l), ",")
		d, _ := strconv.ParseFloat(f[1], 64)
		// the picture is 124/24 s; AAC's frames round the sound to within a millisecond
		if math.Abs(d-124.0/24) > 0.002 {
			t.Errorf("%s lasts %.4f s, want %.4f", f[0], d, 124.0/24)
		}
	}
}
