package tasks

import (
	"strings"
	"testing"
)

func TestSpeechFitsTheRun(t *testing.T) {
	// a ~10 s chunk: 1 s in, 1 s to settle, 2.5 words a second
	if got := speechWords(243, false); got != 20 {
		t.Errorf("first run of 243 frames = %d words, want 20", got)
	}
	// a later chunk first re-makes the 22 frames before it
	if got := speechWords(243, true); got != 19 {
		t.Errorf("later chunk of 243 frames = %d words, want 19", got)
	}
	if got := speechWords(39, false); got != 0 {
		t.Errorf("a 1.6 s run = %d words, want 0", got)
	}
}

func TestEnhanceSizesDialogueToEachRun(t *testing.T) {
	long := enhanceSystemPrompt(EnhanceRequest{Task: "video", Model: "h3-video", Chunks: []int{209, 209, 192, 192}}, "GUIDE")
	for _, want := range []string{"Dialogue timing", "segment 1: at most about 16 spoken words", "segment 2: at most about 15 spoken words", "no earlier than 1.5 s into the segment", "goes whole to the next segment"} {
		if !strings.Contains(long, want) {
			t.Errorf("long-video system prompt lacks %q", want)
		}
	}
	plain := enhanceSystemPrompt(EnhanceRequest{Task: "video", Model: "h3-video", Chunks: []int{362}}, "GUIDE")
	if !strings.Contains(plain, "this 15.1 s video: at most about 32 spoken words") || strings.Contains(plain, "segment") {
		t.Errorf("plain-video system prompt:\n%s", plain)
	}
	// other models and requests without a length say nothing about it
	if s := enhanceSystemPrompt(EnhanceRequest{Task: "video", Model: "h3-video"}, "GUIDE"); strings.Contains(s, "Dialogue timing") {
		t.Error("a video without a length got a word budget")
	}
	if s := enhanceSystemPrompt(EnhanceRequest{Task: "generate", Model: "h3-image", Chunks: []int{362}}, "GUIDE"); strings.Contains(s, "Dialogue timing") {
		t.Error("an image got a word budget")
	}
}

func TestSpeechOverrunsAreReported(t *testing.T) {
	if n := spokenWords("S1 says, <d>[English] Hello there.</d> She pauses, then <d>[English] I did <i>not</i> know.</d>"); n != 6 {
		t.Errorf("spokenWords = %d, want 6", n)
	}
	words := func(n int) string { return "<d>[English] " + strings.Repeat("word ", n) + "end.</d>" }
	req := EnhanceRequest{Model: "h3-video", Chunks: []int{243, 243}}
	notes := speechOverruns(req, EnhanceResult{Segments: []string{words(18), words(30)}})
	if len(notes) != 1 || !strings.Contains(notes[0], "chunk 2's dialogue has 31 words, about 19 fit") {
		t.Errorf("notes = %q", notes)
	}
	// a little over is fine
	if notes := speechOverruns(req, EnhanceResult{Segments: []string{words(21), words(20)}}); len(notes) != 0 {
		t.Errorf("small overrun reported: %q", notes)
	}
	if notes := speechOverruns(EnhanceRequest{Model: "h3-video", Chunks: []int{362}}, EnhanceResult{Prompt: words(45)}); len(notes) != 1 {
		t.Errorf("plain video overrun not reported: %q", notes)
	}
}

func TestH3GuideDirectsDelivery(t *testing.T) {
	g, ok := promptGuide("h3-video")
	if !ok {
		t.Fatal("no h3-video guide")
	}
	for _, want := range []string{"## Speech and delivery", "Annotate the pauses", "2.5 words a second", "only the spoken words"} {
		if !strings.Contains(g, want) {
			t.Errorf("guide lacks %q", want)
		}
	}
	if strings.Contains(g, "malcolmrey") {
		t.Error("the sources comment reached the model")
	}
}
