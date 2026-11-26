package tasks

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestMotionTrackArgsAndInputs(t *testing.T) {
	dir := t.TempDir()
	img, clip, other := filepath.Join(dir, "me.jpg"), filepath.Join(dir, "dance.mp4"), filepath.Join(dir, "other.mp4")
	for _, f := range []string{img, clip, other} {
		os.WriteFile(f, []byte("x"), 0o644)
	}
	p := reshootParams{Prompt: "summary:\nShe dances.\n\nretention_analysis:\n<Subject 1>: fully_preserved.\n\ndetailed_description:\nShe dances.", MotionTrack: clip, MotionStart: 4.5, MotionFit: "nonsense", Duration: 5}
	if !applyMotionTrack(&p) {
		t.Fatal("track not found")
	}
	if p.MotionFit != "crop" {
		t.Errorf("unknown fit kept: %q", p.MotionFit)
	}
	// the role line goes at the end of retention_analysis, once
	if !strings.Contains(p.Prompt, "<Subject 1>: fully_preserved.\n<Video 1>: attribute_transfer - only the motion of <Video 1>") {
		t.Errorf("role line:\n%s", p.Prompt)
	}
	if again := withRoleLine(p.Prompt, "<Video 1>", motionRoleLine(false)); again != p.Prompt {
		t.Error("the role line went in twice")
	}
	// the track is <Video 1>, not one of the reference clips; the other clip follows it
	images, videos, _, _ := planReshootInputs([]string{img, clip, other}, p, func(string) {})
	if len(images) != 1 || len(videos) != 1 || videos[0] != other {
		t.Errorf("inputs: %v %v", images, videos)
	}
	args := strings.Join(buildReshootArgs(p, images, videos, nil, "out.mp4", ""), " ")
	if !strings.Contains(args, "--motion-track "+clip+"@4.5 --motion-fit crop -v "+other) {
		t.Errorf("args: %s", args)
	}
	if strings.Contains(motionRoleLine(false), "moves as the camera") || !strings.Contains(motionRoleLine(true), "moves as the camera of <Video 1>") {
		t.Error("camera use")
	}
}

// a motion track is never shown to the text model, gets no tempo, and the
// rewrite anchors to its motion without borrowing what it shows
func TestMotionTrackEnhance(t *testing.T) {
	req := EnhanceRequest{Model: "h3-video", Task: "video", References: []EnhanceReference{
		{Token: "<Picture 1>", Kind: "image", Path: `X:\me.jpg`},
		{Token: "<Video 1>", Kind: "video", Path: `X:\dance.mp4`, Use: "motion"},
	}}
	if imgs := enhanceImages(req); len(imgs) != 1 || imgs[0].path != `X:\me.jpg` {
		t.Errorf("images shown: %+v", imgs)
	}
	sys := enhanceSystemPrompt(req, "guide")
	for _, want := range []string{"the video's motion track. Give it exactly this line in retention_analysis: <Video 1>: attribute_transfer", "performs the movements of <Video 1>", "Never describe or borrow anything visual from <Video 1>"} {
		if !strings.Contains(sys, want) {
			t.Errorf("motion guidance lacks %q", want)
		}
	}
	if strings.Contains(sys, "Writing for the sound track") {
		t.Error("a motion track is no sound track")
	}
}
