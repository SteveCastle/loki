package tasks

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
)

func boolPtr(b bool) *bool { return &b }

func taskNode(id, command string) GraphNode {
	return GraphNode{ID: id, Type: NodeTask, Command: command}
}

// What a connection carries is checked: a file is not a folder is not a text,
// a list does not go where one file is taken, a drop-down takes its choices.
func TestGraphTypes_Rejects(t *testing.T) {
	nodes := []GraphNode{
		{ID: "one", Type: NodeInput, Kind: PortVideo, Many: boolPtr(false)},
		{ID: "list", Type: NodeInput, Kind: PortAudio, Many: boolPtr(true)},
		{ID: "dir", Type: NodeInput, Kind: PortFolder, Many: boolPtr(false)},
		{ID: "anyfile", Type: NodeInput, Kind: PortFile, Many: boolPtr(false)},
		{ID: "txt", Type: NodeText, Value: "hello"},
		taskNode("blur", "ffmpeg-blur"),
		taskNode("split", "split-dir"),
		taskNode("move", "move"),
		taskNode("hls", "hls"),
		taskNode("embed", "embed"),
		taskNode("vid", "reshoot"),
		taskNode("frames", videoFramesCommand),
		taskNode("join", framesToVideoCommand),
		taskNode("say", generateTextCommand),
		taskNode("cut", "ffmpeg-extract-audio"),
		taskNode("retouch", "retouch"),
	}
	for name, c := range map[string]struct {
		edges []GraphEdge
		want  string
	}{
		"a video into a folder option": {
			[]GraphEdge{{From: "one", To: "blur"}, {From: "blur", FromPort: "output", To: "split", ToPort: "target"}}, "cannot connect"},
		"a text into a folder option": {
			[]GraphEdge{{From: "txt", To: "split", ToPort: "target"}}, "cannot connect"},
		"a folder into files": {
			[]GraphEdge{{From: "dir", To: "retouch"}}, "cannot connect"},
		"a folder into a filter": {
			[]GraphEdge{{From: "dir", To: "f"}, {From: "f", To: "retouch"}}, "takes files"},
		"a file of no kind into media": {
			[]GraphEdge{{From: "one", To: "hls"}, {From: "hls", FromPort: "output", To: "embed"}}, "cannot connect"},
		"any file into an image input": {
			[]GraphEdge{{From: "anyfile", To: "retouch"}}, "cannot connect"},
		"a list into one file": {
			[]GraphEdge{{From: "list", To: "vid", ToPort: "soundtrack"}}, "gives a list"},
		"frames into one file": {
			[]GraphEdge{{From: "one", To: "frames"}, {From: "frames", FromPort: "output", To: "retouch"}, {From: "retouch", FromPort: "output", To: "vid", ToPort: "motiontrack"}}, "cannot connect"},
		"a per-file result of a list into one file": {
			[]GraphEdge{{From: "list", To: "cut"}, {From: "cut", FromPort: "output", To: "join", ToPort: "audio"}}, "gives a list"},
		"two connections into one file": {
			[]GraphEdge{{From: "one", To: "vid", ToPort: "motiontrack"}, {From: "one", To: "blur"}, {From: "blur", FromPort: "output", To: "vid", ToPort: "motiontrack"}}, "takes one connection"},
		"another drop-down's choices": {
			[]GraphEdge{{From: "join", FromPort: "opt:format", To: "split", ToPort: "mode"}}, "choices"},
		"a number into a drop-down": {
			[]GraphEdge{{From: "join", FromPort: "opt:fps", To: "split", ToPort: "mode"}}, "cannot connect"},
		"a text option into a drop-down": {
			[]GraphEdge{{From: "say", FromPort: "opt:prompt", To: "split", ToPort: "mode"}}, "cannot connect"},
		"a job's text into a drop-down": {
			[]GraphEdge{{From: "say", FromPort: "text", To: "split", ToPort: "mode"}}, "fixed when the workflow is queued"},
		"a job's text into a number": {
			[]GraphEdge{{From: "say", FromPort: "text", To: "join", ToPort: "fps"}}, "fixed when the workflow is queued"},
		"a file into a text": {
			[]GraphEdge{{From: "one", To: "say", ToPort: "prompt"}}, "cannot connect"},
		"a folder option's value into a text file input": {
			[]GraphEdge{{From: "split", FromPort: "opt:target", To: "join", ToPort: "audio"}}, "cannot connect"},
	} {
		ns := append([]GraphNode{}, nodes...)
		ns = append(ns, GraphNode{ID: "f", Type: NodeFilter})
		err := ValidateGraph(Graph{Nodes: ns, Edges: c.edges})
		if err == nil {
			t.Errorf("%s: accepted", name)
		} else if !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v (want it to say %q)", name, err, c.want)
		}
	}
}

func bindingTo(t *testing.T, wt jobqueue.WorkflowTask, to string) jobqueue.InputBinding {
	t.Helper()
	for _, b := range wt.Bindings {
		if b.To == to {
			return b
		}
	}
	t.Fatalf("%s has no binding into %q: %+v", wt.Command, to, wt.Bindings)
	return jobqueue.InputBinding{}
}

// The same graph, wired the way the types allow.
func TestGraphTypes_Accepts(t *testing.T) {
	dir := t.TempDir()
	g := Graph{
		Nodes: []GraphNode{
			{ID: "clip", Type: NodeInput, Kind: PortVideo, Many: boolPtr(false), Value: `C:\v\clip.mp4`},
			{ID: "dir", Type: NodeInput, Kind: PortFolder, Many: boolPtr(false), Value: dir},
			{ID: "by", Type: NodeText, Value: "date"},
			{ID: "rate", Type: NodeText, Value: " 12 "},
			{ID: "where", Type: NodeText, Value: "temp"},
			taskNode("frames", videoFramesCommand),
			{ID: "first", Type: NodePick},
			{ID: "last", Type: NodePick, Index: -1},
			taskNode("retouch", "retouch"),
			taskNode("join", framesToVideoCommand),
			taskNode("vid", "reshoot"),
			taskNode("split", "split-dir"),
			taskNode("move", "move"),
			taskNode("embed", "embed"),
		},
		Edges: []GraphEdge{
			{From: "clip", To: "frames"},
			// one frame of the list is a picture to edit; the edit of one picture is one picture
			{From: "frames", FromPort: "output", To: "first"},
			{From: "first", To: "retouch"},
			{From: "retouch", FromPort: "output", To: "vid"},
			// the whole list goes where a list is taken
			{From: "frames", FromPort: "output", To: "join"},
			{From: "rate", To: "join", ToPort: "fps"},
			// one video: fits an input that takes one file
			{From: "join", FromPort: "output", To: "vid", ToPort: "motiontrack"},
			{From: "clip", To: "vid", ToPort: "soundtrack"},
			{From: "frames", FromPort: "output", To: "last"},
			{From: "last", To: "vid"},
			// a folder into a folder option, a Text node into a drop-down, a
			// folder option's value into another folder option
			{From: "dir", To: "split", ToPort: "target"},
			{From: "by", To: "split", ToPort: "mode"},
			{From: "split", FromPort: "opt:target", To: "move", ToPort: "target"},
			{From: "split", FromPort: "output", To: "move"},
			{From: "vid", FromPort: "output", To: "embed"},
			// where a result goes is a setting like any other
			{From: "where", To: "join", ToPort: ResultPort},
		},
	}
	wts, _, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	split := taskByCommand(t, wts, "split-dir")
	if got := bindingTo(t, split, "target").Value; got != dir {
		t.Errorf("split target = %q, want the folder", got)
	}
	if got := bindingTo(t, split, "mode").Value; got != "date" {
		t.Errorf("split mode = %q", got)
	}
	if split.Input != "" || len(split.Dependencies) != 0 {
		t.Errorf("split-dir takes its folder as an option only: %+v", split)
	}
	move := taskByCommand(t, wts, "move")
	if got := bindingTo(t, move, "target").Value; got != dir {
		t.Errorf("move target = %q, want the split's folder", got)
	}
	join := taskByCommand(t, wts, framesToVideoCommand)
	if got := strings.TrimSpace(bindingTo(t, join, "fps").Value); got != "12" {
		t.Errorf("fps = %q", got)
	}
	if join.Final != jobqueue.FinalTemp {
		t.Errorf("join result = %q, want temp from the Text node", join.Final)
	}
	for _, b := range join.Bindings {
		if b.To == ResultPort {
			t.Error("the Result setting became an argument")
		}
	}
	retouch := taskByCommand(t, wts, "retouch")
	if b := bindingTo(t, retouch, ""); len(b.Filters) != 1 || b.Filters[0].Pick != 1 {
		t.Errorf("retouch input = %+v, want the first frame", b)
	}
	vid := taskByCommand(t, wts, "reshoot")
	picks := 0
	for _, b := range vid.Bindings {
		if len(b.Filters) == 1 && b.Filters[0].Pick == -1 {
			picks++
		}
	}
	if picks != 1 {
		t.Errorf("reshoot bindings = %+v, want the last frame once", vid.Bindings)
	}
	if got := bindingTo(t, vid, "soundtrack").Value; got != `C:\v\clip.mp4` {
		t.Errorf("soundtrack = %q", got)
	}

	// values wired into settings are checked when the workflow is queued
	for name, change := range map[string]func(g *Graph){
		"not a choice": func(g *Graph) { g.Nodes[2].Value = "by-size" },
		"not a number": func(g *Graph) { g.Nodes[3].Value = "fast" },
		"not a result": func(g *Graph) { g.Nodes[4].Value = "forever" },
		"a file where a folder goes": func(g *Graph) {
			f := filepath.Join(dir, "a.txt")
			_ = os.WriteFile(f, []byte("x"), 0o644)
			g.Nodes[1].Value = f
		},
		"a folder where a video goes":  func(g *Graph) { g.Nodes[0].Value = dir },
		"an image where a video goes":  func(g *Graph) { g.Nodes[0].Value = `C:\v\a.png` },
		"two files in an input of one": func(g *Graph) { g.Nodes[0].Value = "C:\\v\\a.mp4\nC:\\v\\b.mp4" },
	} {
		c := Graph{Nodes: append([]GraphNode{}, g.Nodes...), Edges: g.Edges}
		change(&c)
		if _, _, err := CompileGraph(c, RunInputs{}); err == nil {
			t.Errorf("%s: queued", name)
		}
	}
}

// How many files an output carries follows the wiring.
func TestGraphTypes_Lists(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "one", Type: NodeInput, Kind: PortVideo, Many: boolPtr(false)},
			{ID: "many", Type: NodeInput, Kind: PortVideo, Many: boolPtr(true)},
			{ID: "old", Type: NodeInput, Kind: PortVideo},
			{ID: "q", Type: NodeQuery, Value: "tag:x"},
			taskNode("a", "ffmpeg-blur"),
			taskNode("b", "ffmpeg-blur"),
			taskNode("c", "ffmpeg-blur"),
			taskNode("frames", videoFramesCommand),
			taskNode("vid", "reshoot"),
			{ID: "f", Type: NodeFilter, Kinds: []string{PortVideo}},
			{ID: "p", Type: NodePick},
			{ID: "x", Type: NodeFilter, Exts: []string{"ply"}},
		},
		Edges: []GraphEdge{
			{From: "one", To: "a"},
			{From: "many", To: "b"},
			{From: "one", To: "c"}, {From: "old", To: "c"},
			{From: "one", To: "frames"},
			{From: "a", FromPort: "output", To: "vid"},
			{From: "many", To: "f"}, {From: "f", To: "p"},
			{From: "many", To: "x"},
		},
	}
	ix, err := indexGraph(g)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		node, port string
		typ        string
		list       bool
	}{
		{"one", "", PortVideo, false},
		{"many", "", PortVideo, true},
		{"old", "", PortVideo, true}, // saved before the setting: a list, nothing it feeds takes one
		{"q", "", PortMedia, true},
		{"a", "output", PortMedia, false}, // one file in, one out
		{"b", "output", PortMedia, true},  // a list in, a list out
		{"c", "output", PortMedia, true},  // two connections are a list
		{"frames", "output", PortImage, true},
		{"vid", "output", PortVideo, false}, // one video whatever goes in
		{"f", "", PortVideo, true},
		{"p", "", PortVideo, false},
		{"x", "", PortFile, true},
		{"vid", "opt:duration", PortNumber, false},
		{"vid", "opt:refs", PortMedia, true},
	} {
		s, ok := ix.source(c.node, c.port, 0)
		if !ok || s.Type != c.typ || s.list != c.list {
			t.Errorf("%s.%s = %s list=%v ok=%v, want %s list=%v", c.node, c.port, s.Type, s.list, ok, c.typ, c.list)
		}
	}
}

func TestApplyFilters_Pick(t *testing.T) {
	files := []string{"a.png", "b.mp4", "c.png", "d.txt"}
	images := jobqueue.FileFilter{Kinds: []string{"image"}}
	for _, c := range []struct {
		steps []jobqueue.FileFilter
		want  string
	}{
		{nil, "a.png b.mp4 c.png d.txt"},
		{[]jobqueue.FileFilter{{Pick: 1}}, "a.png"},
		{[]jobqueue.FileFilter{{Pick: -1}}, "d.txt"},
		{[]jobqueue.FileFilter{images, {Pick: 2}}, "c.png"},
		{[]jobqueue.FileFilter{{Pick: 2}, images}, ""}, // the second file is no image
		{[]jobqueue.FileFilter{{Pick: 9}}, ""},
		{[]jobqueue.FileFilter{images, {Pick: -1}}, "c.png"},
	} {
		if got := strings.Join(jobqueue.ApplyFilters(files, c.steps), " "); got != c.want {
			t.Errorf("%+v = %q, want %q", c.steps, got, c.want)
		}
	}
}
