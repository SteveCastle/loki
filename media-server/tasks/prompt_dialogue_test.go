package tasks

import (
	"context"
	"strings"
	"testing"
)

func TestScriptLinesAndChanges(t *testing.T) {
	script := "Segment 1\n<Picture 1>: You kept it.\nThe woman: \"I thought you were gone. For good.\"\n\nSegment 2\n"
	lines := scriptLines(script)
	if len(lines) != 2 || lines[0] != "You kept it." || lines[1] != "I thought you were gone. For good." {
		t.Fatalf("lines = %q", lines)
	}
	directed := "Segment 1\n<Picture 1> [quietly, pitch dropping; eyes on the letter]: You kept it.\n(listeners: the woman stays silent, mouth closed)\n" +
		"The woman [tight, low; chin trembling]: I thought you were gone.\n(pause, about 1 s: she swallows)\nThe woman [softer, trailing off; looks down]: For good.\n"
	if c := changedLines(lines, strings.Join(scriptLines(directed), " ")); len(c) != 0 {
		t.Errorf("a line split by a pause counts as changed: %q", c)
	}
	// the prompt's <d> blocks hold the words; one line was reworded
	prompt := `she says, <d>[English] You kept it.</d> then <d>[English] I thought you had gone.</d> a pause, <d>[English] For good.</d>`
	c := changedLines(lines, promptSpeech(prompt))
	if len(c) != 1 || c[0] != lines[1] {
		t.Errorf("changed = %q", c)
	}
	if spokenKey("Don’t — stop!") != "dont stop" {
		t.Errorf("key = %q", spokenKey("Don’t — stop!"))
	}
}

func TestDialogueFirstOnlyForSpokenVideo(t *testing.T) {
	req := EnhanceRequest{Model: "h3-video", Task: "video", DialogueFirst: true}
	if !dialogueFirst(req) {
		t.Error("an H3 video request is not dialogue first")
	}
	img := req
	img.Model = "moss-image"
	if dialogueFirst(img) {
		t.Error("an image prompt is dialogue first")
	}
	// the track's own voices are the words
	req.References = []EnhanceReference{{Token: "<Audio 1>", Kind: "audio", Use: soundUseDialogue}}
	if dialogueFirst(req) {
		t.Error("a dialogue track's video is dialogue first")
	}
}

// The three passes: the script, its direction (text only), then the prompt
// with the directed script to be used word for word; a changed line is noted.
func TestEnhanceDialogueFirstPasses(t *testing.T) {
	old := textFn
	defer func() { textFn = old }()
	var calls []textRequest
	answers := []string{
		"<Picture 1>: You kept it.\n<Picture 2>: I never throw anything away.",
		"<Picture 1> [quiet, pitch dropping; eyes on the letter]: You kept it.\n(pause, about 1 s: he looks up)\n<Picture 2> [dry, flat; a half smile]: I never throw anything away.",
		"summary:\nx\n\ndetailed_description:\n<Subject 1> says quietly, <d>[English] You kept it.</d> He answers, <d>[English] I never throw things away.</d>",
		// (a line was reworded: the prompt is written once more)
		"summary:\nx\n\ndetailed_description:\n<Subject 1> says quietly, <d>[English] You kept it.</d> He answers, <d>[English] I never throw anything away.</d>",
	}
	textFn = func(ctx context.Context, logf func(string), req textRequest) (string, error) {
		calls = append(calls, req)
		return answers[len(calls)-1], nil
	}
	var log []string
	req := EnhanceRequest{
		Prompt: "<Picture 1> finds the letter and tells <Picture 2> he kept it", Model: "h3-video", Task: "video",
		References:    []EnhanceReference{{Token: "<Picture 1>", Kind: "image"}, {Token: "<Picture 2>", Kind: "image"}},
		Chunks:        []int{121},
		DialogueFirst: true,
	}
	res, err := enhancePrompt(context.Background(), req, func(s string) { log = append(log, s) })
	if err != nil {
		t.Fatal(err)
	}
	if len(calls) != 4 {
		t.Fatalf("%d model calls", len(calls))
	}
	if !strings.Contains(calls[0].System, "screenwriter") || !strings.Contains(calls[0].System, "spoken words in all") {
		t.Errorf("pass 1 system = %s", calls[0].System)
	}
	if !strings.Contains(calls[1].System, "dialogue director") || !strings.Contains(calls[1].Prompt, "You kept it.") || len(calls[1].Images) != 0 {
		t.Errorf("pass 2 = %+v", calls[1])
	}
	if !strings.Contains(calls[2].Prompt, "word for word") || !strings.Contains(calls[2].Prompt, "[dry, flat; a half smile]") || !strings.Contains(calls[2].System, "Model guide") {
		t.Errorf("pass 3 prompt = %s", calls[2].Prompt)
	}
	if len(res.Dialogue) != 2 {
		t.Errorf("dialogue = %q", res.Dialogue)
	}
	if !strings.Contains(calls[3].Prompt, "rejected") || !strings.Contains(calls[3].Prompt, "I never throw anything away.") || len(res.ChangedLines) != 0 || !strings.Contains(res.Prompt, "anything away") {
		t.Errorf("changed = %q", res.ChangedLines)
	}
	// the job's bar is shared between the passes
	p := enhanceProgress{task: "video"}
	last := 0
	for _, l := range append(log, "[text] [request] 450 tokens so far") {
		if v, ok := p.update(l); ok {
			last = v
		}
	}
	if last < 67 || last > 95 {
		t.Errorf("progress in pass 3 = %d", last)
	}

	// nobody speaks: one more call, the usual rewrite
	calls, answers = nil, []string{"NONE", "summary:\nx"}
	res, err = enhancePrompt(context.Background(), req, nil)
	if err != nil || len(calls) != 2 || strings.Contains(calls[1].Prompt, "word for word") || len(res.Dialogue) != 0 {
		t.Errorf("silent video: %d calls, %v, %+v", len(calls), err, res)
	}

	// off: one call
	calls, answers = nil, []string{"summary:\nx"}
	req.DialogueFirst = false
	if _, err = enhancePrompt(context.Background(), req, nil); err != nil || len(calls) != 1 {
		t.Errorf("off: %d calls, %v", len(calls), err)
	}
}

// The lines are divided over a long video's segments by the server: every
// segment speaks, none is overfull, no line is lost, and a prompt whose
// segment lost a line or was not written is reported.
func TestDialogueDividedOverSegments(t *testing.T) {
	a, b, c, d := "A: One two three four five.", "B: Six seven eight.", "A: Nine ten eleven twelve.", "B: Thirteen fourteen."
	budgets := []int{22, 20, 20}
	// the model put everything in segment 1 and left the others silent
	out, moved := balanceScript([][]string{{a, b, c, d}, nil, nil}, budgets)
	if !moved || len(out) != 3 {
		t.Fatalf("moved %v: %q", moved, out)
	}
	n := 0
	for i, s := range out {
		if len(s) == 0 {
			t.Errorf("segment %d is silent: %q", i+1, out)
		}
		n += len(s)
	}
	if n != 4 || out[0][0] != a || out[2][len(out[2])-1] != d {
		t.Errorf("lines lost or out of order: %q", out)
	}
	// a division that already fits is kept
	if _, moved := balanceScript([][]string{{a}, {b, c}, {d}}, budgets); moved {
		t.Error("a good division was changed")
	}
	// fewer lines than segments: no line lost
	if out, _ := balanceScript([][]string{{a, b}, nil, nil}, budgets); len(out[0])+len(out[1])+len(out[2]) != 2 {
		t.Errorf("two lines over three segments: %q", out)
	}

	segs := splitScriptSegments("Segment 1\nA: Hi there.\n\n**Segment 2:**\nB: Hello.\nSegment 3\n", 3)
	if !strings.Contains(segs[0], "Hi there") || !strings.Contains(segs[1], "Hello") || segs[2] != "" {
		t.Errorf("segments = %q", segs)
	}

	script := dialogueScript{
		Lines:    [][]string{{"One two three."}, {"Four five."}, {"Six seven."}},
		Directed: []string{"A [x; y]: One two three.", "B [x; y]: Four five.", "A [x; y]: Six seven."},
	}
	brief := dialogueBrief(script)
	if !strings.Contains(brief, "Segment 2 speaks exactly this 1 line") || !strings.Contains(brief, "3 spoken lines") {
		t.Errorf("brief = %s", brief)
	}
	// segment 2's line was written into segment 1, segment 3 not at all
	problems, missing := dialogueProblems(script, "shared", []string{
		"<d>[English] One two three.</d> then <d>[English] Four five.</d>", "she waits", "",
	})
	if len(problems) != 2 || len(missing) != 2 || missing[0] != "Four five." || missing[1] != "Six seven." {
		t.Errorf("problems = %q, missing = %q", problems, missing)
	}
	if p, _ := dialogueProblems(script, "shared", []string{"<d>One two three.</d>", "<d>[English] Four</d> a pause <d>five.</d>", "<d>Six seven.</d>"}); len(p) != 0 {
		t.Errorf("a good prompt has problems: %q", p)
	}
}
