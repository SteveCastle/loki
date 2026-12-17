package tasks

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stevecastle/shrike/jobqueue"
)

// wallpaperGraph is the reference workflow: an image through the retouch
// wallpaper preset; that picture, an audio file and a prompt into reshoot;
// then the video indexed for similarity search and blurred, side by side.
func wallpaperGraph() Graph {
	return Graph{
		Nodes: []GraphNode{
			{ID: "img", Type: NodeInput, Kind: PortImage, Label: "Image", Y: 0},
			{ID: "aud", Type: NodeInput, Kind: PortAudio, Label: "Audio", Value: `C:\music\song.mp3`, Y: 300},
			{ID: "txt", Type: NodeText, Value: "She turns and smiles.\n--slow push in", Y: 600},
			{ID: "wall", Type: NodeTask, Command: "retouch", Options: map[string]any{"preset": "4kify"}, Y: 0},
			{ID: "vid", Type: NodeTask, Command: "reshoot", Options: map[string]any{"duration": 8.0, "prompt": "ignored: the text node is wired in"}},
			{ID: "index", Type: NodeTask, Command: "embed"},
			{ID: "blur", Type: NodeTask, Command: "ffmpeg-blur", Options: map[string]any{"strength": "9"}},
		},
		Edges: []GraphEdge{
			{From: "img", To: "wall", ToPort: "input"},
			{From: "aud", To: "vid", ToPort: "input"},
			{From: "wall", FromPort: "output", To: "vid", ToPort: "input"},
			{From: "txt", To: "vid", ToPort: "prompt"},
			{From: "vid", To: "index", ToPort: "input"},
			{From: "vid", To: "blur", ToPort: "input"},
		},
	}
}

func taskByCommand(t *testing.T, wts []jobqueue.WorkflowTask, cmd string) jobqueue.WorkflowTask {
	t.Helper()
	for _, w := range wts {
		if w.Command == cmd {
			return w
		}
	}
	t.Fatalf("no %s task in %+v", cmd, wts)
	return jobqueue.WorkflowTask{}
}

func TestCompileGraph_WallpaperToVideo(t *testing.T) {
	wts, nodeJobs, err := CompileGraph(wallpaperGraph(), RunInputs{Input: "C:\\pics\\photo.jpg\nC:\\pics\\clip.mp4"})
	if err != nil {
		t.Fatal(err)
	}
	if len(wts) != 4 || len(nodeJobs) != 4 {
		t.Fatalf("want 4 jobs, got %d (%v)", len(wts), nodeJobs)
	}
	if wts[0].Command != "retouch" || wts[1].Command != "reshoot" {
		t.Fatalf("jobs are not upstream first: %s, %s", wts[0].Command, wts[1].Command)
	}

	wall := taskByCommand(t, wts, "retouch")
	// the run's selection reaches the image input, minus the video in it
	if len(wall.Bindings) != 1 || wall.Bindings[0].Value != `C:\pics\photo.jpg` || wall.Bindings[0].To != "" {
		t.Errorf("retouch bindings = %+v", wall.Bindings)
	}
	if strings.Join(wall.Arguments, " ") != "--preset=4kify" {
		t.Errorf("retouch arguments = %q", wall.Arguments)
	}
	// only reshoot reads it: an intermediate
	if wall.Final != jobqueue.FinalTemp {
		t.Errorf("retouch final = %q, want temp", wall.Final)
	}

	vid := taskByCommand(t, wts, "reshoot")
	if len(vid.Dependencies) != 1 || vid.Dependencies[0] != wall.ID {
		t.Errorf("reshoot dependencies = %v", vid.Dependencies)
	}
	// top to bottom: the retouched picture (y 0), then the audio (y 300), then the prompt
	if len(vid.Bindings) != 3 {
		t.Fatalf("reshoot bindings = %+v", vid.Bindings)
	}
	if b := vid.Bindings[0]; b.From != wall.ID || b.To != "" {
		t.Errorf("reshoot first binding = %+v, want the retouch job into the input", b)
	}
	if b := vid.Bindings[1]; b.Value != `C:\music\song.mp3` || b.To != "" {
		t.Errorf("reshoot second binding = %+v, want the audio file into the input", b)
	}
	if b := vid.Bindings[2]; b.To != "prompt" || !strings.HasPrefix(b.Value, "She turns") {
		t.Errorf("reshoot prompt binding = %+v", b)
	}
	// the wired prompt replaces the node's own; duration is not the default
	if got := strings.Join(vid.Arguments, " "); got != "--duration=8" {
		t.Errorf("reshoot arguments = %q", got)
	}
	// embed works on library items, so the video is a finished file
	if vid.Final != jobqueue.FinalKeep {
		t.Errorf("reshoot final = %q, want keep", vid.Final)
	}

	for _, cmd := range []string{"embed", "ffmpeg-blur"} {
		w := taskByCommand(t, wts, cmd)
		if len(w.Dependencies) != 1 || w.Dependencies[0] != vid.ID {
			t.Errorf("%s dependencies = %v, want the reshoot job", cmd, w.Dependencies)
		}
		if len(w.Bindings) != 1 || w.Bindings[0].From != vid.ID {
			t.Errorf("%s bindings = %+v", cmd, w.Bindings)
		}
		if w.Final != jobqueue.FinalKeep {
			t.Errorf("%s final = %q, want keep (nothing follows it)", cmd, w.Final)
		}
	}
	if got := strings.Join(taskByCommand(t, wts, "ffmpeg-blur").Arguments, " "); got != "--strength=9" {
		t.Errorf("blur arguments = %q", got)
	}
}

// The queue hands each job exactly what is wired to it, when its turn comes.
func TestRunGraph_BindingsResolveAtClaim(t *testing.T) {
	q := jobqueue.NewQueue()
	ids, nodeJobs, err := RunGraph(q, wallpaperGraph(), RunInputs{Inputs: map[string]string{"Image": `C:\pics\photo.jpg`}})
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != 4 {
		t.Fatalf("queued %d jobs, want 4", len(ids))
	}

	claim := func(want string) *jobqueue.Job {
		t.Helper()
		j, err := q.ClaimJob()
		if err != nil || j == nil {
			t.Fatalf("no job to claim (want %s): %v", want, err)
		}
		if j.Command != want {
			t.Fatalf("claimed %s, want %s", j.Command, want)
		}
		return j
	}

	wall := claim("retouch")
	if wall.Input != `C:\pics\photo.jpg` {
		t.Errorf("retouch input = %q", wall.Input)
	}
	if q.OutputIsFinal(wall.ID) {
		t.Error("the retouch result should be an intermediate")
	}
	if j, _ := q.ClaimJob(); j != nil {
		t.Fatalf("%s claimed before its upstream finished", j.Command)
	}
	_ = q.RegisterOutputFile(wall.ID, `C:\pics\.loki-temp\x\photo_4k.png`, `C:\pics\photo.jpg`)
	_ = q.CompleteJob(wall.ID)

	vid := claim("reshoot")
	if want := "C:\\pics\\.loki-temp\\x\\photo_4k.png\nC:\\music\\song.mp3"; vid.Input != want {
		t.Errorf("reshoot input = %q, want %q", vid.Input, want)
	}
	opts := ParseOptions(vid, reshootOptions)
	if got := optString(opts, "prompt"); got != "She turns and smiles.\n--slow push in" {
		t.Errorf("reshoot prompt = %q", got)
	}
	if got := optFloat(opts, "duration"); got != 8 {
		t.Errorf("reshoot duration = %v", got)
	}
	if !q.OutputIsFinal(vid.ID) {
		t.Error("the video should be kept: a library task reads it")
	}
	_ = q.RegisterOutputFile(vid.ID, `C:\pics\photo_4k_reshoot.mp4`)
	_ = q.CompleteJob(vid.ID)

	// both consumers are claimable now, each with the video
	seen := map[string]bool{}
	for i := 0; i < 2; i++ {
		j, err := q.ClaimJob()
		if err != nil || j == nil {
			t.Fatalf("claim %d: %v", i, err)
		}
		seen[j.Command] = true
		if j.Input != `C:\pics\photo_4k_reshoot.mp4` {
			t.Errorf("%s input = %q", j.Command, j.Input)
		}
		if nodeJobs["index"] != j.ID && nodeJobs["blur"] != j.ID {
			t.Errorf("%s is not one of the graph's nodes", j.ID)
		}
		_ = q.CompleteJob(j.ID) // the two may share a concurrency bucket
	}
	if !seen["embed"] || !seen["ffmpeg-blur"] {
		t.Errorf("claimed %v, want embed and ffmpeg-blur", seen)
	}
}

// A file output wired to an option keeps only the kinds that option takes,
// and re-claiming a job (resume) does not stack the option twice.
func TestRunGraph_OptionPortKindsAndReclaim(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "src", Type: NodeTask, Command: "ffmpeg-convert"},
			{ID: "vid", Type: NodeTask, Command: "reshoot", Options: map[string]any{"prompt": "dance"}},
		},
		Edges: []GraphEdge{{From: "src", To: "vid", ToPort: "soundtrack"}},
	}
	q := jobqueue.NewQueue()
	if _, _, err := RunGraph(q, g, RunInputs{}); err != nil {
		t.Fatal(err)
	}
	src, _ := q.ClaimJob()
	_ = q.RegisterOutputFile(src.ID, `C:\a\notes.txt`)
	_ = q.RegisterOutputFile(src.ID, `C:\a\one.mp3`)
	_ = q.RegisterOutputFile(src.ID, `C:\a\two.mp3`)
	_ = q.CompleteJob(src.ID)

	vid, _ := q.ClaimJob()
	if vid == nil || vid.Command != "reshoot" {
		t.Fatalf("claimed %+v", vid)
	}
	want := []string{"--prompt=dance", `--soundtrack=C:\a\one.mp3`}
	if strings.Join(vid.Arguments, "|") != strings.Join(want, "|") {
		t.Errorf("arguments = %q, want %q", vid.Arguments, want)
	}
	if vid.Input != "" {
		t.Errorf("input = %q, want empty (the track is not a reference)", vid.Input)
	}

	if err := q.PauseJob(vid.ID); err != nil {
		t.Fatal(err)
	}
	if err := q.ResumeJob(vid.ID); err != nil {
		t.Fatal(err)
	}
	again, _ := q.ClaimJob()
	if again == nil || strings.Join(again.Arguments, "|") != strings.Join(want, "|") {
		t.Errorf("after resume: %+v", again)
	}
}

// A graph without a task is work in progress: it saves, it does not run.
func TestGraphWithoutTasks(t *testing.T) {
	g := Graph{Nodes: []GraphNode{{ID: "t", Type: NodeText}}}
	if err := ValidateGraph(g); err != nil {
		t.Errorf("a graph with no task yet cannot be saved: %v", err)
	}
	if err := ValidateGraph(Graph{}); err != nil {
		t.Errorf("an empty graph cannot be saved: %v", err)
	}
	if _, _, err := CompileGraph(g, RunInputs{}); err == nil {
		t.Error("a graph with no task was run")
	}
}

func TestValidateGraph_Rejects(t *testing.T) {
	task := func(id, cmd string) GraphNode { return GraphNode{ID: id, Type: NodeTask, Command: cmd} }
	cases := map[string]Graph{
		"unknown task": {Nodes: []GraphNode{task("a", "no-such-task")}},
		"duplicate id": {Nodes: []GraphNode{task("a", "embed"), task("a", "hash")}},
		"loop": {
			Nodes: []GraphNode{task("a", "ffmpeg-blur"), task("b", "ffmpeg-scale")},
			Edges: []GraphEdge{{From: "a", To: "b", ToPort: "input"}, {From: "b", To: "a", ToPort: "input"}},
		},
		"text into files": {
			Nodes: []GraphNode{{ID: "t", Type: NodeText}, task("a", "retouch")},
			Edges: []GraphEdge{{From: "t", To: "a", ToPort: "input"}},
		},
		"audio into image input": {
			Nodes: []GraphNode{task("a", "ffmpeg-extract-audio"), task("b", "dream")},
			Edges: []GraphEdge{{From: "a", To: "b", ToPort: "input"}},
		},
		"image into prompt": {
			Nodes: []GraphNode{task("a", "retouch"), task("b", "reshoot")},
			Edges: []GraphEdge{{From: "a", To: "b", ToPort: "prompt"}},
		},
		"two sound tracks": {
			Nodes: []GraphNode{{ID: "x", Type: NodeInput, Kind: PortAudio}, {ID: "y", Type: NodeInput, Kind: PortAudio}, task("b", "reshoot")},
			Edges: []GraphEdge{{From: "x", To: "b", ToPort: "soundtrack"}, {From: "y", To: "b", ToPort: "soundtrack"}},
		},
		"no such port": {
			Nodes: []GraphNode{{ID: "x", Type: NodeInput}, task("b", "reshoot")},
			Edges: []GraphEdge{{From: "x", To: "b", ToPort: "steps"}},
		},
		"into a source": {
			Nodes: []GraphNode{{ID: "x", Type: NodeInput}, task("b", "reshoot")},
			Edges: []GraphEdge{{From: "b", To: "x"}},
		},
	}
	for name, g := range cases {
		if err := ValidateGraph(g); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if err := ValidateGraph(wallpaperGraph()); err != nil {
		t.Errorf("the reference graph was rejected: %v", err)
	}
}

func TestCompileGraph_SaveQueryAndAfter(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "q", Type: NodeQuery, Value: "tag:cats"},
			{ID: "a", Type: NodeTask, Command: "ffmpeg-grayscale", Save: "keep"},
			{ID: "b", Type: NodeTask, Command: "ffmpeg-blur", Save: "temp"},
			{ID: "c", Type: NodeTask, Command: "faces-cluster"},
		},
		Edges: []GraphEdge{
			{From: "q", To: "a", ToPort: "input"},
			{From: "a", To: "b", ToPort: "input"},
			{From: "b", To: "c", ToPort: AfterPort},
		},
	}
	wts, _, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	a, b, c := taskByCommand(t, wts, "ffmpeg-grayscale"), taskByCommand(t, wts, "ffmpeg-blur"), taskByCommand(t, wts, "faces-cluster")
	if a.Final != jobqueue.FinalKeep || b.Final != jobqueue.FinalTemp {
		t.Errorf("save settings ignored: a=%q b=%q", a.Final, b.Final)
	}
	probe := &jobqueue.Job{Input: a.Bindings[0].Value}
	if got, ok := extractQueryFromJob(probe); !ok || got != "tag:cats" {
		t.Errorf("query binding %q does not read back as the query (%q)", a.Bindings[0].Value, got)
	}
	// "after" orders the jobs and passes nothing
	if len(c.Dependencies) != 1 || c.Dependencies[0] != b.ID || len(c.Bindings) != 0 {
		t.Errorf("after edge: deps=%v bindings=%+v", c.Dependencies, c.Bindings)
	}

	q := jobqueue.NewQueue()
	if _, err := q.AddWorkflow(jobqueue.Workflow{Tasks: wts}); err != nil {
		t.Fatal(err)
	}
	for _, cmd := range []string{"ffmpeg-grayscale", "ffmpeg-blur"} {
		j, _ := q.ClaimJob()
		if j == nil || j.Command != cmd {
			t.Fatalf("claimed %+v, want %s", j, cmd)
		}
		_ = q.RegisterOutputFile(j.ID, `C:\x\`+cmd+`.mp4`)
		_ = q.CompleteJob(j.ID)
	}
	last, _ := q.ClaimJob()
	if last == nil || last.Command != "faces-cluster" || last.Input != "" {
		t.Errorf("faces-cluster after blur: %+v", last)
	}
}

// An old-format workflow opens as a graph that runs the same jobs.
func TestLegacyToGraph(t *testing.T) {
	dag := []jobqueue.WorkflowTask{
		{ID: "n1", Command: "ffmpeg-scale", Arguments: []string{"--width", "640", "--mystery"}},
		{ID: "n2", Command: "ffmpeg-blur", Arguments: []string{"--strength=3"}, Dependencies: []string{"n1"}},
		{ID: "n3", Command: "save", Arguments: []string{"--mode", "replace"}, Dependencies: []string{"n2"}},
	}
	doc, _ := json.Marshal(dag)
	g, legacy, err := ParseWorkflowDoc(doc)
	if err != nil || legacy == nil {
		t.Fatalf("ParseWorkflowDoc: %v (legacy %v)", err, legacy)
	}
	if err := ValidateGraph(g); err != nil {
		t.Fatalf("converted graph is invalid: %v", err)
	}
	wts, _, err := CompileGraph(g, RunInputs{Input: `C:\v\a.mp4`})
	if err != nil {
		t.Fatal(err)
	}
	if len(wts) != 3 {
		t.Fatalf("want 3 jobs, got %d", len(wts))
	}
	scale := taskByCommand(t, wts, "ffmpeg-scale")
	if strings.Join(scale.Arguments, " ") != "--width=640 --mystery" {
		t.Errorf("scale arguments = %q", scale.Arguments)
	}
	if len(scale.Bindings) != 1 || scale.Bindings[0].Value != `C:\v\a.mp4` {
		t.Errorf("the run's input did not reach the root task: %+v", scale.Bindings)
	}
	save := taskByCommand(t, wts, "save")
	if strings.Join(save.Arguments, " ") != "--mode=replace" || len(save.Dependencies) != 1 {
		t.Errorf("save = %+v", save)
	}
	if blur := taskByCommand(t, wts, "ffmpeg-blur"); blur.Final != jobqueue.FinalTemp {
		t.Errorf("blur feeds save, so it stays temporary; got %q", blur.Final)
	}

	// a graph document parses as itself
	raw, _ := json.Marshal(wallpaperGraph())
	g2, legacy2, err := ParseWorkflowDoc(raw)
	if err != nil || legacy2 != nil || len(g2.Nodes) != 7 {
		t.Errorf("graph doc: nodes=%d legacy=%v err=%v", len(g2.Nodes), legacy2, err)
	}
}

// When a graph workflow ends, the temp folders of its intermediates go.
func TestGraphTempCleanup(t *testing.T) {
	dir := t.TempDir()
	g := Graph{
		Nodes: []GraphNode{
			{ID: "a", Type: NodeTask, Command: "ffmpeg-grayscale"},
			{ID: "b", Type: NodeTask, Command: "ffmpeg-blur"},
		},
		Edges: []GraphEdge{{From: "a", To: "b", ToPort: "input"}},
	}
	q := jobqueue.NewQueue()
	if _, _, err := RunGraph(q, g, RunInputs{}); err != nil {
		t.Fatal(err)
	}
	a, _ := q.ClaimJob()
	tmp := filepath.Join(dir, ".loki-temp", a.ID)
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		t.Fatal(err)
	}
	mid := filepath.Join(tmp, "x_grayscale.mp4")
	_ = os.WriteFile(mid, []byte("x"), 0o644)
	_ = q.RegisterOutputFile(a.ID, mid)
	_ = q.CompleteJob(a.ID)
	if _, err := os.Stat(mid); err != nil {
		t.Fatal("the intermediate was removed while a later step still needs it")
	}
	b, _ := q.ClaimJob()
	kept := filepath.Join(dir, "x_grayscale_blurred.mp4")
	_ = os.WriteFile(kept, []byte("y"), 0o644)
	_ = q.RegisterOutputFile(b.ID, kept)
	_ = q.CompleteJob(b.ID)

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(filepath.Join(dir, ".loki-temp")); os.IsNotExist(err) {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if _, err := os.Stat(filepath.Join(dir, ".loki-temp")); !os.IsNotExist(err) {
		t.Error("the workflow's temp folder is still there")
	}
	if _, err := os.Stat(kept); err != nil {
		t.Error("the kept result was removed")
	}
}

// Every declared port is well formed, and file-option ports name real options.
func TestTaskPortsDeclared(t *testing.T) {
	types := map[string]bool{PortImage: true, PortVideo: true, PortAudio: true, PortMedia: true, PortFile: true, PortFolder: true, PortText: true, PortAny: true}
	counts := map[string]bool{CountOne: true, CountMany: true, CountEach: true}
	for id, task := range GetTasks() {
		if task.IO.Category == "" {
			t.Errorf("%s: no category", id)
		}
		opts := map[string]bool{}
		for _, o := range task.Options {
			opts[o.Name] = true
		}
		names := map[string]bool{}
		for _, p := range task.IO.Inputs {
			if !types[p.Type] || p.Name == "" || names[p.Name] {
				t.Errorf("%s: bad input port %+v", id, p)
			}
			names[p.Name] = true
			if p.Name != PrimaryPort && !opts[p.Name] {
				t.Errorf("%s: input %q fills no option of that name", id, p.Name)
			}
			// only steps other features queue for themselves take "anything"
			if p.Type == PortAny && task.IO.Category != CatInternal {
				t.Errorf("%s: input %q is untyped", id, p.Name)
			}
			// a declared file input and its option are one thing: the option
			// carries the same type, so the editor draws one field for both
			if p.Name != PrimaryPort && isFileType(p.Type) {
				for _, o := range task.Options {
					if o.Name == p.Name && o.Path == "" {
						t.Errorf("%s: option %q is a file input but not marked as a path", id, o.Name)
					}
				}
			}
		}
		// no option is a second way to give what the main input already takes
		if in, ok := task.InputPort(PrimaryPort); ok && in.Type == PortFolder {
			t.Errorf("%s: a folder is given through a folder option, not the main input", id)
		}
		for _, o := range task.Options {
			if o.Path != "" && o.Path != PathFolder && o.Path != PathFile && o.Path != PathFiles {
				t.Errorf("%s: option %q has path %q", id, o.Name, o.Path)
			}
			if (o.Type == "enum" || o.Type == "multi-enum") && len(o.Choices) == 0 {
				t.Errorf("%s: option %q is a choice with no choices", id, o.Name)
			}
			if p, ok := task.OutputPort(OptionOut + o.Name); !ok || p.Type == "" {
				t.Errorf("%s: option %q has no output connector", id, o.Name)
			}
		}
		files := 0
		for _, p := range task.IO.Outputs {
			if !types[p.Type] || p.Type == PortAny || p.Name == "" || !counts[p.Count] {
				t.Errorf("%s: bad output port %+v", id, p)
			}
			if p.CountOption != "" && !opts[p.CountOption] {
				t.Errorf("%s: output counts by %q, which is no option", id, p.CountOption)
			}
			if p.Type != PortText {
				files++
				if p.Name != "output" {
					t.Errorf("%s: the file output must be named output, not %q", id, p.Name)
				}
			}
		}
		if files > 1 {
			t.Errorf("%s: more than one file output (a job registers one file list)", id)
		}
	}
}

// Every task has an "on complete" output (DonePort): it only orders tasks,
// so it connects to "after" — even from a task with no file output, such as
// cleanup — and is refused anywhere else.
func TestCompileGraph_OnCompleteOrdersTasks(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "clean", Type: NodeTask, Command: "cleanup"},
			{ID: "thumbs", Type: NodeTask, Command: "thumbnail-cleanup"},
		},
		Edges: []GraphEdge{{From: "clean", FromPort: DonePort, To: "thumbs", ToPort: AfterPort}},
	}
	wts, nodeJobs, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	thumbs := taskByCommand(t, wts, "thumbnail-cleanup")
	if len(thumbs.Dependencies) != 1 || thumbs.Dependencies[0] != nodeJobs["clean"] {
		t.Errorf("thumbnail-cleanup deps = %v, want [%s]", thumbs.Dependencies, nodeJobs["clean"])
	}

	bad := Graph{
		Nodes: []GraphNode{
			{ID: "q", Type: NodeQuery, Value: "tag:cats"},
			{ID: "hash", Type: NodeTask, Command: "hash"},
			{ID: "dims", Type: NodeTask, Command: "dimensions"},
		},
		Edges: []GraphEdge{
			{From: "q", To: "hash", ToPort: "input"},
			{From: "hash", FromPort: DonePort, To: "dims", ToPort: "input"},
		},
	}
	err = ValidateGraph(bad)
	if err == nil || !strings.Contains(err.Error(), "after") {
		t.Errorf("on complete into a file input: err = %v, want a refusal naming \"after\"", err)
	}
}
