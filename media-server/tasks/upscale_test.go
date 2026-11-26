package tasks

import (
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
)

func TestUpscaleParamsAndArgs(t *testing.T) {
	parse := func(fields map[string]string) upscaleParams {
		j := &jobqueue.Job{Arguments: uiFieldsToArgs(fields)}
		return upscaleParamsFromOptions(ParseOptions(j, upscaleOptions))
	}
	p := parse(nil)
	if p.Size != "4k" || p.Strength != 0.45 || p.Steps != 1 || p.Model != reshootModelH3 || p.Seed != -1 {
		t.Errorf("defaults = %+v", p)
	}
	p.Seed = 7
	got := strings.Join(buildUpscaleArgs(p, "C:/v/a.mp4", "C:/v/a_4k.mp4", ""), " ")
	if got != "--upscale C:/v/a.mp4 --upscale-size 4k --upscale-sigma 0.45 --seed 7 -o C:/v/a_4k.mp4" {
		t.Errorf("default args = %q", got)
	}

	p = parse(map[string]string{"size": "1080P", "strength": "5", "steps": "40", "model": "fast", "prompt": "a tram", "noaudio": "1", "seed": "3"})
	if p.Size != "1080p" || p.Strength != 0.9 || p.Steps != 8 || p.Model != reshootModelFast || !p.NoAudio {
		t.Errorf("clamped = %+v", p)
	}
	args := buildUpscaleArgs(p, "in.mp4", "out.mp4", "")
	for _, want := range []string{"--upscale-size 1080p", "--upscale-sigma 0.9", "--upscale-steps 8", "--model fast", "--prompt=a tram", "--no-audio", "--seed 3"} {
		if !strings.Contains(strings.Join(args, " "), want) {
			t.Errorf("args %q lack %q", args, want)
		}
	}
	// a long prompt goes in a file
	if a := strings.Join(buildUpscaleArgs(p, "in.mp4", "out.mp4", "p.txt"), " "); !strings.Contains(a, "--prompt-file p.txt") || strings.Contains(a, "--prompt=") {
		t.Errorf("prompt file args = %q", a)
	}
	// an unknown size is the default, not an argument the engine rejects
	if p := parse(map[string]string{"size": "8k"}); p.Size != "4k" {
		t.Errorf("size 8k -> %q", p.Size)
	}
	if got := upscaleOutputName(`C:\v\beach_reshoot.mp4`, "4k"); got != "beach_reshoot_4k.mp4" {
		t.Errorf("output name = %q", got)
	}
	// it needs the latent upscaler installed
	found := false
	for _, e := range upscaleJobSpec(p).Extra {
		found = found || e == "h3-latent-upscaler"
	}
	if !found {
		t.Error("the job spec does not ask for the latent upscaler")
	}
}

// The reshoot task's `upscale` option (the Transform flow's "Upscale to 4K"
// box) queues a job of its own on the finished video.
func TestUpscaleAfterReshoot(t *testing.T) {
	parse := func(fields map[string]string) reshootParams {
		j := &jobqueue.Job{Arguments: uiFieldsToArgs(fields)}
		return reshootParamsFromOptions(ParseOptions(j, reshootOptions))
	}
	if p := parse(map[string]string{"prompt": "x", "upscale": "4k"}); p.Upscale != "4k" {
		t.Errorf("upscale=4k read as %q", p.Upscale)
	}
	for _, off := range []string{"", "off", "no", "16k"} {
		if p := parse(map[string]string{"prompt": "x", "upscale": off}); p.Upscale != "" {
			t.Errorf("upscale=%q read as %q, want none", off, p.Upscale)
		}
	}
	// the option never reaches the engine as a flag of the generation
	p := parse(map[string]string{"prompt": "x", "upscale": "4k"})
	p.Seed = 1
	if a := strings.Join(buildReshootArgs(p, []string{"a.png"}, nil, nil, "o.mp4", ""), " "); strings.Contains(a, "upscale") {
		t.Errorf("reshoot args carry the upscale: %q", a)
	}

	q := jobqueue.NewQueue()
	id, err := queueUpscaleAfter(q, `C:\v\a_reshoot.mp4`, "4K", reshootModelFast, "10Eros.safetensors", false, true, false, "")
	if err != nil {
		t.Fatal(err)
	}
	job := q.GetJob(id)
	if job == nil || job.Command != upscaleCommand || job.Input != `C:\v\a_reshoot.mp4` {
		t.Fatalf("queued job = %+v", job)
	}
	// it is re-drawn by the model that made the video
	up := upscaleParamsFromOptions(ParseOptions(job, upscaleOptions))
	if up.Size != "4k" || up.Model != reshootModelFast || up.Dit != "10Eros.safetensors" || !up.NoLibrary || up.NoAudio {
		t.Errorf("queued params = %+v (args %q)", up, job.Arguments)
	}
	if _, err := queueUpscaleAfter(q, "a.mp4", "huge", "", "", false, false, false, ""); err == nil {
		t.Error("an unknown size was queued")
	}
}

// As a graph node: a video in, a video out, one per video.
func TestUpscaleNode(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "pic", Type: NodeInput, Kind: PortImage, Many: boolPtr(false), Value: `C:\p\a.png`},
			{ID: "words", Type: NodeText, Value: "a tram at dusk"},
			{ID: "size", Type: NodeText, Value: "2k"},
			taskNode("vid", "reshoot"),
			taskNode("big", upscaleCommand),
			taskNode("index", "embed"),
		},
		Edges: []GraphEdge{
			{From: "pic", To: "vid"},
			{From: "words", To: "vid", ToPort: "prompt"},
			{From: "vid", FromPort: "output", To: "big"},
			{From: "words", To: "big", ToPort: "prompt"},
			{From: "size", To: "big", ToPort: "size"},
			{From: "big", FromPort: "output", To: "index"},
		},
	}
	wts, _, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	big := taskByCommand(t, wts, upscaleCommand)
	vid := taskByCommand(t, wts, "reshoot")
	if b := bindingTo(t, big, ""); b.From != vid.ID || len(b.Kinds) != 1 || b.Kinds[0] != PortVideo {
		t.Errorf("upscale input = %+v, want the reshoot's video", b)
	}
	if bindingTo(t, big, "size").Value != "2k" || bindingTo(t, big, "prompt").Value != "a tram at dusk" {
		t.Errorf("upscale bindings = %+v", big.Bindings)
	}
	// the small video is an intermediate; the upscaled one is what the library indexes
	if vid.Final != jobqueue.FinalTemp || big.Final != jobqueue.FinalKeep {
		t.Errorf("results: reshoot %q, upscale %q", vid.Final, big.Final)
	}
	ix, err := indexGraph(g)
	if err != nil {
		t.Fatal(err)
	}
	if s, ok := ix.source("big", "output", 0); !ok || s.Type != PortVideo || s.list {
		t.Errorf("upscale output = %+v", s)
	}
	// a picture is not a video
	bad := Graph{Nodes: g.Nodes, Edges: []GraphEdge{{From: "pic", To: "big"}}}
	if err := ValidateGraph(bad); err == nil {
		t.Error("an image was wired into the upscale")
	}
	// the size is one of the task's choices
	g.Nodes[2].Value = "8k"
	if _, _, err := CompileGraph(g, RunInputs{}); err == nil {
		t.Error("size 8k was queued")
	}
}

// "Enhance first" and "Upscale to 4K" together: the enhance job queues the
// run with the rewrite as its prompt, and the run still carries the upscale.
func TestUpscaleSurvivesEnhanceFirst(t *testing.T) {
	// the run's arguments as POST /api/transform/enhance-prompt builds them from `then.fields`
	args := uiFieldsToArgs(map[string]string{"prompt": "she waves", "duration": "5", "upscale": "4k", "model": "fast"})
	out := enhancedArgs(args, EnhanceResult{Prompt: "A woman waves slowly at the camera."})
	p := reshootParamsFromOptions(ParseOptions(&jobqueue.Job{Arguments: out}, reshootOptions))
	if p.Prompt != "A woman waves slowly at the camera." {
		t.Errorf("prompt = %q, want the rewrite", p.Prompt)
	}
	if p.Upscale != "4k" || p.Model != reshootModelFast || p.Duration != 5 {
		t.Errorf("the rewritten run lost settings: %+v (args %q)", p, out)
	}
	// a long video's rewrite sets the chunk prompts too, and still keeps it
	long := uiFieldsToArgs(map[string]string{"prompt": "a walk", "duration": "30", "upscale": "4k"})
	out = enhancedArgs(long, EnhanceResult{Prompt: "A walk. {chunk}", Segments: []string{"to the door", "down the stairs", "into the street"}})
	p = reshootParamsFromOptions(ParseOptions(&jobqueue.Job{Arguments: out}, reshootOptions))
	if p.Upscale != "4k" || len(p.ChunkPrompts) == 0 {
		t.Errorf("the rewritten long run: upscale %q, %d chunk prompts (args %q)", p.Upscale, len(p.ChunkPrompts), out)
	}
}
