package tasks

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
)

// The chunk plan is the viewer's (intents.ts reshootChunks): these values
// were produced by that code.
func TestReshootChunksMatchesViewer(t *testing.T) {
	cases := []struct {
		seconds, chunkSeconds float64
		frames                int
		chunks                []int
	}{
		{5, 0, 124, []int{124}},
		{15, 0, 362, []int{362}},
		{16, 0, 396, []int{209, 209}},
		{30, 0, 736, []int{209, 209, 192, 192}},
		{60, 0, 1450, []int{226, 226, 226, 226, 226, 226, 226}},
		{12, 6, 294, []int{158, 158}},
		{45, 15, 1093, []int{294, 294, 294, 277}},
		{20, 5.5, 481, []int{141, 141, 141, 124}},
	}
	for _, c := range cases {
		if f := reshootFrames(c.seconds); f != c.frames {
			t.Errorf("reshootFrames(%v) = %d, want %d", c.seconds, f, c.frames)
		}
		if got := reshootChunks(c.frames, c.chunkSeconds); !reflect.DeepEqual(got, c.chunks) {
			t.Errorf("reshootChunks(%d, %v) = %v, want %v", c.frames, c.chunkSeconds, got, c.chunks)
		}
	}
}

func touch(t *testing.T, dir string, names ...string) []string {
	t.Helper()
	var out []string
	for _, n := range names {
		p := filepath.Join(dir, n)
		if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
		out = append(out, p)
	}
	return out
}

func TestPromptEnhanceRequest_VideoTokensAndChunks(t *testing.T) {
	dir := t.TempDir()
	f := touch(t, dir, "a.png", "b.png", "dance.mp4", "clip.mp4", "song.mp3", "voice.wav")
	opts := map[string]any{
		"prompt": "She dances", "target": "h3-video", "task": "", "duration": 30.0, "chunkseconds": 0.0,
		"chunkparts": "opening\n---\n\n---\nthe turn", "soundtrack": f[4], "sounduse": "music", "soundstart": 12.0,
		"motiontrack": f[2], "motioncamera": true, "seed": 7.0,
	}
	req, err := promptEnhanceRequest(opts, f, func(string) {})
	if err != nil {
		t.Fatal(err)
	}
	if req.Task != "video" || req.Model != "h3-video" || req.Seed != 7 {
		t.Errorf("task/model/seed = %s/%s/%d", req.Task, req.Model, req.Seed)
	}
	// the tracks are the first of their kind and are not references of their own
	var got []string
	for _, r := range req.References {
		got = append(got, fmt.Sprintf("%s=%s/%s", r.Token, filepath.Base(r.Path), r.Use))
	}
	want := []string{"<Picture 1>=a.png/", "<Picture 2>=b.png/", "<Video 1>=dance.mp4/motion", "<Video 2>=clip.mp4/", "<Audio 1>=song.mp3/music", "<Audio 2>=voice.wav/"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("references =\n %v\nwant\n %v", got, want)
	}
	for _, r := range req.References {
		if r.Use == "motion" && (!r.Camera || r.Start != 12) {
			t.Errorf("motion track = %+v", r)
		}
		if r.Use == "music" && r.Start != 12 {
			t.Errorf("sound track start = %v", r.Start)
		}
	}
	// 30 s is four chunks; the user's notes keep their chunk (part 2 was left empty)
	if !reflect.DeepEqual(req.Chunks, []int{209, 209, 192, 192}) {
		t.Errorf("chunks = %v", req.Chunks)
	}
	if !reflect.DeepEqual(req.Segments, []string{"opening", "", "the turn", ""}) {
		t.Errorf("segments = %q", req.Segments)
	}

	// a short video: one run, its length alone (which sizes the dialogue)
	opts["duration"], opts["chunkparts"] = 5.0, ""
	req, _ = promptEnhanceRequest(opts, f, func(string) {})
	if !reflect.DeepEqual(req.Chunks, []int{124}) || req.Segments != nil {
		t.Errorf("short video: chunks %v segments %v", req.Chunks, req.Segments)
	}
}

func TestPromptEnhanceRequest_ImageTasks(t *testing.T) {
	dir := t.TempDir()
	f := touch(t, dir, "a.png", "b.png")
	base := map[string]any{"prompt": "make it night", "task": "", "seed": -1.0}

	base["target"] = "qwen-image-edit"
	req, err := promptEnhanceRequest(base, f, func(string) {})
	if err != nil {
		t.Fatal(err)
	}
	if req.Task != "edit" || req.Image != f[0] || req.ImageToken != "<image1>" || len(req.References) != 1 || req.References[0].Token != "<image2>" {
		t.Errorf("edit request = %+v", req)
	}
	if req.Seed == 0 {
		t.Error("a random seed must not be 0 (the engine's fixed default)")
	}

	base["target"] = "moss-image"
	req, _ = promptEnhanceRequest(base, f[:1], func(string) {})
	if req.Task != "reimagine" || req.Image != f[0] || req.ImageToken != "" {
		t.Errorf("reimagine request = %+v", req)
	}
	req, _ = promptEnhanceRequest(base, nil, func(string) {})
	if req.Task != "generate" || req.Image != "" {
		t.Errorf("generate request = %+v", req)
	}

	// nothing to rewrite, or no guide for the model
	if _, err := promptEnhanceRequest(map[string]any{"prompt": "", "target": "moss-image"}, nil, func(string) {}); err == nil {
		t.Error("an empty prompt was accepted")
	}
	if _, err := promptEnhanceRequest(map[string]any{"prompt": "x", "target": "no-such-model"}, nil, func(string) {}); err == nil {
		t.Error("an unknown target was accepted")
	}
}

// The whole point of the Enhance node on a long video: its two text outputs
// reach reshoot as --prompt and --chunkprompts, one prompt per chunk.
func TestGraph_EnhanceFeedsChunkedReshoot(t *testing.T) {
	dir := t.TempDir()
	f := touch(t, dir, "photo.png", "song.mp3")
	g := Graph{
		Nodes: []GraphNode{
			{ID: "img", Type: NodeInput, Value: f[0], Y: 0},
			{ID: "snd", Type: NodeInput, Value: f[1], Y: 200},
			{ID: "txt", Type: NodeText, Value: "She walks the beach, then turns.", Y: 400},
			{ID: "enh", Type: NodeTask, Command: promptEnhanceCommand, Options: map[string]any{"seed": 3.0}},
			{ID: "vid", Type: NodeTask, Command: "reshoot", Options: map[string]any{"duration": 30.0, "sounduse": "music", "soundstart": 4.0}},
		},
		Edges: []GraphEdge{
			{From: "img", To: "vid", ToPort: "input"},
			{From: "snd", To: "vid", ToPort: "soundtrack"},
			{From: "txt", To: "enh", ToPort: "prompt"},
			{From: "enh", FromPort: "prompt", To: "vid", ToPort: "prompt"},
			{From: "enh", FromPort: "chunkprompts", To: "vid", ToPort: "chunkprompts"},
		},
	}
	wts, nodeJobs, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	enh := taskByCommand(t, wts, promptEnhanceCommand)
	// the node follows the video node it feeds: its model, its length, its track settings...
	args := strings.Join(enh.Arguments, " ")
	for _, want := range []string{"--seed=3", "--target=h3-video", "--duration=30", "--sounduse=music", "--soundstart=4"} {
		if !strings.Contains(args, want) {
			t.Errorf("enhance arguments %q lack %s", args, want)
		}
	}
	// ...and its files, without their being wired twice
	var to []string
	for _, b := range enh.Bindings {
		to = append(to, b.To+"="+filepath.Base(b.Value))
	}
	if got := strings.Join(to, " "); got != "=photo.png soundtrack=song.mp3 prompt=She walks the beach, then turns." {
		t.Errorf("enhance bindings = %q", got)
	}

	var seen EnhanceRequest
	old := enhanceFn
	defer func() { enhanceFn = old }()
	enhanceFn = func(ctx context.Context, req EnhanceRequest, logf func(string)) (EnhanceResult, error) {
		seen = req
		segs := make([]string, len(req.Chunks))
		for i := range segs {
			segs[i] = fmt.Sprintf("part %d", i+1)
		}
		return EnhanceResult{Model: req.Model, Prompt: "The shared look. <Picture 1> on a beach.", Segments: segs}, nil
	}

	q := jobqueue.NewQueue()
	if _, err := q.AddWorkflow(jobqueue.Workflow{Tasks: wts}); err != nil {
		t.Fatal(err)
	}
	j, _ := q.ClaimJob()
	if j == nil || j.ID != nodeJobs["enh"] {
		t.Fatalf("the rewrite must run first; claimed %+v", j)
	}
	if err := promptEnhanceTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(seen.Chunks, []int{209, 209, 192, 192}) {
		t.Errorf("the rewrite was asked for chunks %v", seen.Chunks)
	}
	if len(seen.References) != 2 || seen.References[0].Token != "<Picture 1>" || seen.References[1].Token != "<Audio 1>" || seen.References[1].Use != "music" || seen.References[1].Start != 4 {
		t.Errorf("the rewrite saw references %+v", seen.References)
	}

	vid, _ := q.ClaimJob()
	if vid == nil || vid.Command != "reshoot" {
		t.Fatalf("claimed %+v, want reshoot", vid)
	}
	p := reshootParamsFromOptions(ParseOptions(vid, reshootOptions))
	if p.Prompt != ComposeChunkPrompt("The shared look. <Picture 1> on a beach.", "part 1", 0) {
		t.Errorf("reshoot prompt = %q", p.Prompt)
	}
	if len(p.ChunkPrompts) != 3 {
		t.Fatalf("reshoot got %d chunk prompts, want 3 (chunks 2-4): %q", len(p.ChunkPrompts), p.ChunkPrompts)
	}
	for i, cp := range p.ChunkPrompts {
		if want := ComposeChunkPrompt("The shared look. <Picture 1> on a beach.", fmt.Sprintf("part %d", i+2), i+1); cp != want {
			t.Errorf("chunk %d prompt = %q, want %q", i+2, cp, want)
		}
	}
	if p.Duration != 30 || p.SoundTrack != f[1] || p.SoundUse != "music" {
		t.Errorf("reshoot params = %+v", p)
	}
	if vid.Input != f[0] {
		t.Errorf("reshoot input = %q", vid.Input)
	}
}

// A short video's rewrite has no chunk prompts: reshoot gets none.
func TestGraph_EnhanceShortVideoNoChunkPrompts(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "enh", Type: NodeTask, Command: promptEnhanceCommand, Options: map[string]any{"prompt": "waves"}},
			{ID: "vid", Type: NodeTask, Command: "reshoot"},
		},
		Edges: []GraphEdge{
			{From: "enh", FromPort: "prompt", To: "vid", ToPort: "prompt"},
			{From: "enh", FromPort: "chunkprompts", To: "vid", ToPort: "chunkprompts"},
		},
	}
	old := enhanceFn
	defer func() { enhanceFn = old }()
	enhanceFn = func(ctx context.Context, req EnhanceRequest, logf func(string)) (EnhanceResult, error) {
		if len(req.Chunks) != 1 || req.Chunks[0] != 124 {
			t.Errorf("chunks = %v, want one run of 124 frames (the default 5 s)", req.Chunks)
		}
		return EnhanceResult{Prompt: "Waves roll in."}, nil
	}
	q := jobqueue.NewQueue()
	if _, _, err := RunGraph(q, g, RunInputs{}); err != nil {
		t.Fatal(err)
	}
	j, _ := q.ClaimJob()
	if err := promptEnhanceTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	vid, _ := q.ClaimJob()
	if got := strings.Join(vid.Arguments, "|"); got != "--prompt=Waves roll in." {
		t.Errorf("reshoot arguments = %q", got)
	}
}

func TestGraph_GenerateTextFeedsPrompt(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "ask", Type: NodeTask, Command: generateTextCommand, Options: map[string]any{"prompt": "Describe a calm lake at dawn in one sentence.", "seed": 5.0}},
			{ID: "img", Type: NodeTask, Command: "retouch"},
		},
		Edges: []GraphEdge{{From: "ask", FromPort: "text", To: "img", ToPort: "prompt"}},
	}
	old := textFn
	defer func() { textFn = old }()
	textFn = func(ctx context.Context, logf func(string), req textRequest) (string, error) {
		if req.Prompt != "Describe a calm lake at dawn in one sentence." || req.Seed != 5 || req.Temperature != 0.7 {
			t.Errorf("text request = %+v", req)
		}
		return "  Mist lifts off still water.\n", nil
	}
	q := jobqueue.NewQueue()
	if _, _, err := RunGraph(q, g, RunInputs{}); err != nil {
		t.Fatal(err)
	}
	j, _ := q.ClaimJob()
	if j == nil || j.Command != generateTextCommand {
		t.Fatalf("claimed %+v", j)
	}
	if q.OutputIsFinal(j.ID) != true {
		// it makes no files; nothing to place either way
		t.Log("text job reported as an intermediate")
	}
	if err := generateTextTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	img, _ := q.ClaimJob()
	if img == nil || strings.Join(img.Arguments, "|") != "--prompt=Mist lifts off still water." {
		t.Errorf("retouch after the text job: %+v", img)
	}
	if img.Input != "" {
		t.Errorf("a text result must not land in the file input: %q", img.Input)
	}
}

func TestGraph_FilterNode(t *testing.T) {
	mixed := "C:\\m\\a.png\nC:\\m\\b.mp4\nC:\\m\\c.mp3\nC:\\m\\d.gif\nC:\\m\\e.webm"
	g := Graph{
		Nodes: []GraphNode{
			{ID: "src", Type: NodeInput, Value: mixed},
			{ID: "up", Type: NodeTask, Command: "ffmpeg-convert"},
			{ID: "vids", Type: NodeFilter, Kinds: []string{"video"}, Exts: []string{"GIF"}, Y: 10},
			{ID: "webm", Type: NodeFilter, Exts: []string{".webm"}},
			{ID: "all", Type: NodeFilter},
			{ID: "t1", Type: NodeTask, Command: "ffmpeg-scale"},
			{ID: "t2", Type: NodeTask, Command: "ffmpeg-reverse"},
			{ID: "t3", Type: NodeTask, Command: "hash"},
		},
		Edges: []GraphEdge{
			{From: "src", To: "vids"}, {From: "up", To: "vids"},
			{From: "vids", To: "t1", ToPort: "input"},
			{From: "vids", To: "webm"}, {From: "webm", To: "t2", ToPort: "input"},
			{From: "src", To: "all"}, {From: "all", To: "t3", ToPort: "input"},
		},
	}
	wts, _, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	up := taskByCommand(t, wts, "ffmpeg-convert")
	t1, t2, t3 := taskByCommand(t, wts, "ffmpeg-scale"), taskByCommand(t, wts, "ffmpeg-reverse"), taskByCommand(t, wts, "hash")
	// a filter is not a job; what is behind it still orders and feeds the task
	if len(wts) != 4 || len(t1.Dependencies) != 1 || t1.Dependencies[0] != up.ID {
		t.Fatalf("jobs %d, scale deps %v", len(wts), t1.Dependencies)
	}
	// behind a filter is no library task: the converted files are intermediates
	if up.Final != jobqueue.FinalTemp {
		t.Errorf("convert final = %q", up.Final)
	}

	q := jobqueue.NewQueue()
	if _, err := q.AddWorkflow(jobqueue.Workflow{Tasks: wts}); err != nil {
		t.Fatal(err)
	}
	j, _ := q.ClaimJob() // convert
	for _, n := range []string{"x.mp4", "y.wav", "z.gif", "w.webm", "v.png"} {
		_ = q.RegisterOutputFile(j.ID, `C:\o\`+n)
	}
	_ = q.CompleteJob(j.ID)
	got := map[string]string{}
	for i := 0; i < 3; i++ {
		c, _ := q.ClaimJob()
		if c == nil {
			t.Fatalf("claim %d: nothing", i)
		}
		var names []string
		for _, l := range strings.Split(c.Input, "\n") {
			names = append(names, l[strings.LastIndex(l, `\`)+1:])
		}
		got[c.Command] = strings.Join(names, " ")
		_ = q.CompleteJob(c.ID)
	}
	want := map[string]string{
		"ffmpeg-scale":   "b.mp4 d.gif e.webm x.mp4 z.gif w.webm", // video or .gif, from both sources
		"ffmpeg-reverse": "e.webm w.webm",                         // then .webm only (and the port takes video)
		"hash":           "a.png b.mp4 c.mp3 d.gif e.webm",        // an empty filter passes everything
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("filtered inputs =\n %v\nwant\n %v", got, want)
	}
	_ = t2
	_ = t3

	bad := Graph{
		Nodes: []GraphNode{{ID: "t", Type: NodeText}, {ID: "f", Type: NodeFilter}, {ID: "a", Type: NodeTask, Command: "hash"}},
		Edges: []GraphEdge{{From: "t", To: "f"}, {From: "f", To: "a", ToPort: "input"}},
	}
	if err := ValidateGraph(bad); err == nil {
		t.Error("a text wired into a filter was accepted")
	}
	loop := Graph{
		Nodes: []GraphNode{{ID: "f", Type: NodeFilter}, {ID: "g", Type: NodeFilter}, {ID: "a", Type: NodeTask, Command: "hash"}},
		Edges: []GraphEdge{{From: "f", To: "g"}, {From: "g", To: "f"}, {From: "g", To: "a", ToPort: "input"}},
	}
	if err := ValidateGraph(loop); err == nil {
		t.Error("a loop of filters was accepted")
	}
}

// Every option is also an output: another node can take the value it is set to.
func TestGraph_OptionValues(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "len", Type: NodeText, Value: "ignored"},
			{ID: "vid", Type: NodeTask, Command: "reshoot", Options: map[string]any{"duration": 12.0, "prompt": "a walk", "noaudio": true}},
			{ID: "win", Type: NodeTask, Command: audioWindowCommand},
			{ID: "enh", Type: NodeTask, Command: promptEnhanceCommand, Options: map[string]any{"target": "h3-video"}},
			{ID: "cap", Type: NodeTask, Command: "ffmpeg-caption"},
			{ID: "v2", Type: NodeTask, Command: "reshoot", Options: map[string]any{"prompt": "second"}},
		},
		Edges: []GraphEdge{
			{From: "vid", FromPort: "opt:duration", To: "win", ToPort: "length"},
			{From: "vid", FromPort: "opt:duration", To: "enh", ToPort: "duration"},
			{From: "vid", FromPort: "opt:prompt", To: "enh", ToPort: "prompt"},
			{From: "vid", FromPort: "opt:duration", To: "cap", ToPort: "text"}, // a number into a text
			{From: "vid", FromPort: "opt:noaudio", To: "v2", ToPort: "noaudio"},
			{From: "vid", FromPort: "opt:steps", To: "v2", ToPort: "steps"},     // not set: its default
			{From: "win", FromPort: "opt:length", To: "v2", ToPort: "duration"}, // through a wired option
		},
	}
	wts, nodeJobs, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	q := jobqueue.NewQueue()
	if _, err := q.AddWorkflow(jobqueue.Workflow{Tasks: wts}); err != nil {
		t.Fatal(err)
	}
	args := map[string]string{}
	for i := 0; i < len(wts); i++ {
		j, _ := q.ClaimJob()
		if j == nil {
			t.Fatalf("claim %d: nothing (a value connection must not make a job wait)", i)
		}
		for node, id := range nodeJobs {
			if id == j.ID {
				args[node] = strings.Join(j.Arguments, " ")
			}
		}
		if len(j.Dependencies) != 0 {
			t.Errorf("%s depends on %v: option values are read from the graph", j.Command, j.Dependencies)
		}
		_ = q.CompleteJob(j.ID)
	}
	want := map[string]string{
		"win": "--length=12",
		"enh": "--target=h3-video --duration=12 --prompt=a walk",
		"cap": "--text=12",
		"v2":  "--prompt=second --noaudio=true --steps=0 --duration=12",
	}
	for node, w := range want {
		if args[node] != w {
			t.Errorf("%s arguments = %q, want %q", node, args[node], w)
		}
	}

	for name, edges := range map[string][]GraphEdge{
		"a number into a switch": {{From: "vid", FromPort: "opt:duration", To: "v2", ToPort: "noaudio"}},
		"a text into a number":   {{From: "vid", FromPort: "opt:prompt", To: "v2", ToPort: "duration"}},
		"no such option":         {{From: "vid", FromPort: "opt:nope", To: "v2", ToPort: "duration"}},
		"a value into files":     {{From: "vid", FromPort: "opt:duration", To: "v2", ToPort: "input"}},
	} {
		if err := ValidateGraph(Graph{Nodes: g.Nodes, Edges: edges}); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	// a value that only exists at run time cannot be read off the node
	dyn := Graph{
		Nodes: []GraphNode{
			{ID: "ask", Type: NodeTask, Command: generateTextCommand, Options: map[string]any{"prompt": "x"}},
			{ID: "a", Type: NodeTask, Command: "retouch"},
			{ID: "b", Type: NodeTask, Command: "retouch"},
		},
		Edges: []GraphEdge{
			{From: "ask", FromPort: "text", To: "a", ToPort: "prompt"},
			{From: "a", FromPort: "opt:prompt", To: "b", ToPort: "prompt"},
		},
	}
	if _, _, err := CompileGraph(dyn, RunInputs{}); err == nil || !strings.Contains(err.Error(), "only known when the workflow runs") {
		t.Errorf("reading a run-time value off an option: %v", err)
	}
}

func TestAudioWindow(t *testing.T) {
	plan := func(o map[string]any) audioWindow {
		opts := map[string]any{"start": 0.0, "length": 0.0, "window": 1.0, "videoframes": true}
		for k, v := range o {
			opts[k] = v
		}
		return planAudioWindow(opts)
	}
	// a 5 s video is 124 frames: the window is exactly that long
	if w := plan(map[string]any{"length": 5.0}); w.Length != 124.0/24 || w.Start != 0 {
		t.Errorf("5 s window = %+v", w)
	}
	// windows step by whole lengths, so they join end to end
	w3 := plan(map[string]any{"length": 5.0, "start": 2.0, "window": 3.0})
	if want := 2 + 2*124.0/24; w3.Start != want {
		t.Errorf("window 3 starts at %v, want %v", w3.Start, want)
	}
	// starts land on the 24 fps grid
	if w := plan(map[string]any{"start": 1.03, "length": 2.0, "videoframes": false}); w.Start != 25.0/24 || w.Length != 2 {
		t.Errorf("snapped window = %+v", w)
	}
	// no length: the rest of the track (a whole video's soundtrack from 0)
	if w := plan(nil); w.Length != 0 || windowLabel(w) != "audio" {
		t.Errorf("whole track = %+v (%s)", w, windowLabel(w))
	}
	args := strings.Join(audioWindowArgs(audioWindow{Start: 1.5, Length: 124.0 / 24}, "wav", "out.wav"), " ")
	if !strings.HasPrefix(args, "-ss 1.5 -t 5.166666666666667 -vn -c:a pcm_s16le") || !strings.HasSuffix(args, "out.wav") {
		t.Errorf("ffmpeg arguments = %q", args)
	}

	// wired to a video node with no length of its own, it takes that node's
	g := Graph{
		Nodes: []GraphNode{
			{ID: "src", Type: NodeInput, Value: `C:\m\concert.mp4`},
			{ID: "win", Type: NodeTask, Command: audioWindowCommand, Options: map[string]any{"start": 30.0}},
			{ID: "vid", Type: NodeTask, Command: "reshoot", Options: map[string]any{"duration": 8.0, "prompt": "x"}},
		},
		Edges: []GraphEdge{{From: "src", To: "win", ToPort: "input"}, {From: "win", To: "vid", ToPort: "soundtrack"}},
	}
	wts, _, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	win := taskByCommand(t, wts, audioWindowCommand)
	if got := strings.Join(win.Arguments, " "); got != "--start=30 --length=8" {
		t.Errorf("window arguments = %q", got)
	}
	if win.Final != jobqueue.FinalTemp {
		t.Errorf("a window cut for the next node is an intermediate, got %q", win.Final)
	}
	vid := taskByCommand(t, wts, "reshoot")
	if len(vid.Bindings) != 1 || vid.Bindings[0].To != "soundtrack" || vid.Bindings[0].From != win.ID || !vid.Bindings[0].Single {
		t.Errorf("reshoot bindings = %+v", vid.Bindings)
	}
	// its own length wins
	g.Nodes[1].Options["length"] = 3.0
	wts, _, _ = CompileGraph(g, RunInputs{})
	if got := strings.Join(taskByCommand(t, wts, audioWindowCommand).Arguments, " "); got != "--start=30 --length=3" {
		t.Errorf("window with its own length: %q", got)
	}
}

func TestFramesHelpers(t *testing.T) {
	for in, want := range map[string]string{
		`C:\v\clip_00001.png`:           "clip",
		`C:\v\clip_00001_grayscale.png`: "clip_grayscale",
		`C:\v\holiday 2024_00012.jpg`:   "holiday 2024",
		`C:\v\00001.png`:                "00001", // nothing but a number: keep it
		`C:\v\photo.png`:                "photo",
	} {
		if got := framesStem(in); got != want {
			t.Errorf("framesStem(%q) = %q, want %q", in, got, want)
		}
	}
	if !(naturalKey("frame_2.png") < naturalKey("frame_10.png")) {
		t.Error("frame_2 must sort before frame_10")
	}
	list := concatList([]string{`C:\a b\it's_1.png`, `C:\a b\f_2.png`}, 12)
	want := "ffconcat version 1.0\nfile 'C:/a b/it'\\''s_1.png'\nduration 0.08333333333333333\nfile 'C:/a b/f_2.png'\nduration 0.08333333333333333\nfile 'C:/a b/f_2.png'\n"
	if list != want {
		t.Errorf("concat list =\n%s\nwant\n%s", list, want)
	}
	args := strings.Join(framesToVideoArgs("l.ffconcat", "s.wav", "mp4", "medium", 12, "o.mp4"), " ")
	for _, part := range []string{"-f concat -safe 0 -i l.ffconcat", "-i s.wav -map 0:v:0 -map 1:a:0 -shortest", "fps=12,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-crf 22", "-c:a aac"} {
		if !strings.Contains(args, part) {
			t.Errorf("mp4 arguments %q lack %q", args, part)
		}
	}
	if gif := strings.Join(framesToVideoArgs("l", "s.wav", "gif", "", 8, "o.gif"), " "); strings.Contains(gif, "s.wav") || !strings.Contains(gif, "palettegen") {
		t.Errorf("gif arguments = %q", gif)
	}

	// a clip taken apart, worked on frame by frame, and put back at its speed
	g := Graph{
		Nodes: []GraphNode{
			{ID: "src", Type: NodeInput, Value: `C:\v\clip.gif`},
			{ID: "split", Type: NodeTask, Command: videoFramesCommand, Options: map[string]any{"fps": 12.0}},
			{ID: "each", Type: NodeTask, Command: "ffmpeg-blur"},
			{ID: "join", Type: NodeTask, Command: framesToVideoCommand, Options: map[string]any{"format": "gif"}},
		},
		Edges: []GraphEdge{
			{From: "src", To: "split", ToPort: "input"},
			{From: "split", To: "each", ToPort: "input"},
			{From: "each", To: "join", ToPort: "input"},
			{From: "split", FromPort: "opt:fps", To: "join", ToPort: "fps"},
		},
	}
	wts, _, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	join := taskByCommand(t, wts, framesToVideoCommand)
	if got := strings.Join(join.Arguments, " "); got != "--format=gif" || len(join.Bindings) != 2 {
		t.Errorf("join arguments %q bindings %+v", got, join.Bindings)
	}
	if taskByCommand(t, wts, videoFramesCommand).Final != jobqueue.FinalTemp || join.Final != jobqueue.FinalKeep {
		t.Error("only the finished video is kept")
	}
}
