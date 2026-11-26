package tasks

import (
	"context"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

// a click track: a low kick on every beat, a quiet hi-hat tick between
func clickTrack(bpm, seconds float64) []float32 {
	n := int(seconds * tempoRate)
	pcm := make([]float32, n)
	period := 60 / bpm
	for b := 0; float64(b)*period < seconds; b++ {
		at := int(float64(b) * period * tempoRate)
		for i := 0; i < tempoRate/10 && at+i < n; i++ {
			t := float64(i) / tempoRate
			pcm[at+i] += float32(0.6 * math.Exp(-t*30) * math.Sin(2*math.Pi*60*t))
		}
		hh := int((float64(b) + 0.5) * period * tempoRate)
		for i := 0; i < tempoRate/100 && hh+i < n; i++ {
			pcm[hh+i] += float32(0.05 * math.Sin(float64(i)*2.7) * math.Exp(-float64(i)/30))
		}
	}
	return pcm
}

func TestTempoOfAClickTrack(t *testing.T) {
	for _, c := range []struct{ bpm, want float64 }{{92, 92}, {120, 120}, {128, 128}, {138, 138}, {150, 75}} {
		if got := tempoOf(clickTrack(c.bpm, 12)); math.Abs(got-c.want) > 1.5 {
			t.Errorf("%v BPM: found %.1f, want %v", c.bpm, got, c.want)
		}
	}
	// no beat at all
	if got := tempoOf(make([]float32, 12*tempoRate)); got != 0 {
		t.Errorf("silence: %.1f BPM", got)
	}
}

// LOKI_TEMPO_TRACK=<file>[@start] go test ./tasks -run TempoOfARealTrack -v
func TestTempoOfARealTrack(t *testing.T) {
	spec := os.Getenv("LOKI_TEMPO_TRACK")
	if spec == "" {
		t.Skip("set LOKI_TEMPO_TRACK")
	}
	path, start := spec, 0.0
	if j := strings.LastIndex(spec, "@"); j > 2 {
		path = spec[:j]
		start, _ = strconv.ParseFloat(spec[j+1:], 64)
	}
	bpm, err := trackTempo(context.Background(), path, start, 30)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%.1f BPM", bpm)
}

// a synced track's rewrite anchors to it (tempo, mouth rules) and never times
// the music or writes the track's words as its own dialogue
func TestSoundTrackGuidance(t *testing.T) {
	req := EnhanceRequest{Model: "h3-video", Task: "video", Chunks: []int{243}, References: []EnhanceReference{{Token: "<Audio 1>", Kind: "audio", Path: "x.mp4", Use: soundUseSoundtrack, Tempo: 73}}}
	sys := enhanceSystemPrompt(req, "guide")
	for _, want := range []string{"about 73 BPM (a beat every 0.82 s)", "on the beat of <Audio 1>", "never their timing", "only while a voice is heard in <Audio 1>", "lips stay closed", "Do not write its words in <d>"} {
		if !strings.Contains(sys, want) {
			t.Errorf("soundtrack guidance lacks %q", want)
		}
	}
	if strings.Contains(sys, "Dialogue timing") {
		t.Error("the track's own voices still get a word budget")
	}
	req.References[0].Use = soundUseMusic
	if sys := enhanceSystemPrompt(req, "guide"); strings.Contains(sys, "Do not write its words") || !strings.Contains(sys, "nobody lip-syncs") || !strings.Contains(sys, "Dialogue timing") {
		t.Errorf("music guidance:\n%s", sys)
	}
	req.References[0].Use = soundUseVoice
	if sys := enhanceSystemPrompt(req, "guide"); strings.Contains(sys, "Writing for the sound track") {
		t.Error("a voice reference is not synced")
	}
}

// a sound track's file is never shown to the text model, even when the same
// video is named again as a picture reference, and the rewrite is told so
func TestSoundTrackIsNeverSeen(t *testing.T) {
	req := EnhanceRequest{Model: "h3-video", Task: "video", References: []EnhanceReference{
		{Token: "<Picture 1>", Kind: "image", Path: `X:\a.jpg`},
		{Token: "<Audio 1>", Kind: "audio", Path: `X:\clip.mp4`, Use: soundUseSoundtrack},
		{Token: "<Video 1>", Kind: "video", Path: `x:\CLIP.mp4`},
	}}
	imgs := enhanceImages(req)
	if len(imgs) != 1 || imgs[0].path != `X:\a.jpg` {
		t.Errorf("images shown: %+v", imgs)
	}
	if sys := enhanceSystemPrompt(req, "guide"); !strings.Contains(sys, "<Audio 1> is sound only, even when its file is a video") {
		t.Error("the rewrite is not told the track is sound only")
	}
}
