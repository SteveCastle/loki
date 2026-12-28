package tasks

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/google/uuid"
	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/jobqueue"
)

// --- workflow graphs ---
//
// A workflow is a graph of nodes joined port to port. Task nodes are the
// registered tasks, each with the typed inputs and outputs it was declared
// with (ports.go). Source nodes feed them: a media input (files given in the
// node or when the workflow runs), a text (a prompt) and a library query.
//
// Running a graph compiles it to one job per task node. An edge from another
// task becomes an InputBinding the queue resolves when the job is claimed
// (that task's output files, filtered to the kinds the port takes); an edge
// from a source node becomes a fixed value. So a node's reference pictures,
// its sound track and its prompt can each come from a different place, which
// the old "append every upstream output to the input" chaining could not say.

// GraphVersion is the format written by the editor.
const GraphVersion = 2

// Node types.
const (
	NodeTask  = "task"
	NodeInput = "input"
	NodeText  = "text"
	NodeQuery = "query"
	// NodeFilter passes on the files wired into it that match its kinds and
	// extensions. It is not a job: the connections through it are filtered.
	NodeFilter = "filter"
	// NodePick passes on one file of the list wired into it (not a job either).
	NodePick = "pick"
	// NodePreview shows, in the editor, what the outputs wired into it make
	// (pictures, videos, sound, and text such as a model's answer)
	// while a workflow runs. It is nothing to a run: no job, no effect on the
	// node it watches (which runs, and keeps or drops its result, exactly as
	// it would without the preview).
	NodePreview = "preview"
)

// Graph is a saved workflow.
type Graph struct {
	Version int         `json:"version"`
	Nodes   []GraphNode `json:"nodes"`
	Edges   []GraphEdge `json:"edges"`
}

// GraphNode is one node. Task nodes use Command, Options, Args and Save;
// source nodes use Kind, Label and Value.
type GraphNode struct {
	ID   string `json:"id"`
	Type string `json:"type"`

	// Command is the task's id; Options its option values by name (only the
	// ones that differ from the defaults need to be there).
	Command string         `json:"command,omitempty"`
	Options map[string]any `json:"options,omitempty"`
	// Args are raw extra arguments appended as they are (flags the task has
	// no declared option for).
	Args []string `json:"args,omitempty"`
	// Save says where the task's result goes: "keep" (a finished file beside
	// its source, in the library), "temp" (an intermediate, removed when the
	// workflow ends) or "" to decide from the wiring: kept when nothing takes
	// it further or a library task reads it, temporary otherwise.
	Save string `json:"save,omitempty"`

	// Kind of a media input: image, video, audio, "" for any media, file for
	// any file, folder for a directory.
	Kind string `json:"kind,omitempty"`
	// Many says a media input holds a list (true) or one file or folder
	// (false). Unset (graphs saved before it existed) it is a list unless the
	// input is wired into something that takes one.
	Many *bool `json:"many,omitempty"`
	// Index of a Pick One node: which file of the list (1 = the first, -1 =
	// the last; 0 reads as 1).
	Index int `json:"index,omitempty"`
	// Label names a media input when the workflow asks for its files.
	Label string `json:"label,omitempty"`
	// Value: a media input's paths (one per line; empty = given at run
	// time), a text node's text, a query node's search query.
	Value string `json:"value,omitempty"`

	// Kinds and Exts of a filter node: it keeps the files whose kind is one
	// of Kinds (image, video, audio) or whose extension is one of Exts. With
	// neither it keeps everything.
	Kinds []string `json:"kinds,omitempty"`
	Exts  []string `json:"exts,omitempty"`

	X float64 `json:"x"`
	Y float64 `json:"y"`
}

// GraphEdge joins an output port to an input port.
type GraphEdge struct {
	From     string `json:"from"`
	FromPort string `json:"fromPort,omitempty"`
	To       string `json:"to"`
	ToPort   string `json:"toPort,omitempty"`

	// Set while compiling, for a connection that ran through filter nodes:
	// the filters it passed, and the node it visibly arrives from (its place
	// in the top-to-bottom order).
	filters []jobqueue.FileFilter
	via     string
}

// fileFilter is a filter node's rule, extensions normalized (".mp4").
func fileFilter(n *GraphNode) jobqueue.FileFilter {
	f := jobqueue.FileFilter{}
	for _, k := range n.Kinds {
		switch k {
		case PortImage, PortVideo, PortAudio:
			f.Kinds = append(f.Kinds, k)
		}
	}
	for _, e := range n.Exts {
		e = strings.ToLower(strings.TrimSpace(e))
		if e == "" {
			continue
		}
		if !strings.HasPrefix(e, ".") {
			e = "." + e
		}
		f.Exts = append(f.Exts, e)
	}
	return f
}

// RunInputs is what a run supplies: Inputs gives a media input node its
// files by node id or label; Input (a path list, or a --query64 flag: the
// viewer's selection) goes to every media input left without files.
type RunInputs struct {
	Input  string            `json:"input"`
	Inputs map[string]string `json:"inputs"`
}

// sourceOutputType is the type of a text, query or media input node's output
// (a Filter's and a Pick One's depend on what is wired into them: source).
func sourceOutputType(n GraphNode) string {
	switch n.Type {
	case NodeText:
		return PortText
	case NodeQuery:
		return PortMedia
	}
	switch n.Kind {
	case PortImage, PortVideo, PortAudio, PortFile, PortFolder:
		return n.Kind
	}
	return PortMedia
}

type graphIndex struct {
	nodes map[string]*GraphNode
	tasks map[string]Task // by node id, task nodes only
	in    map[string][]GraphEdge
	out   map[string][]GraphEdge
	order []string // task node ids, upstream first
	// drawnIn and drawnOut are the connections as the graph has them (in and
	// out are what they mean once Filter and Pick One nodes are folded in)
	drawnIn  map[string][]GraphEdge
	drawnOut map[string][]GraphEdge
}

// previewIn is what a Preview node takes of files (it shows text as well).
var previewIn = Port{Name: PrimaryPort, Label: "watch", Type: PortMedia, Multi: true}

// source describes an output: its port (the type, a choice's values) and
// whether it carries a list.
type source struct {
	Port
	list bool
	// static: known when the workflow is queued (a Text node, an option's
	// value), so it can set a number, a switch or a choice
	static bool
}

func portOr(name string) string {
	if name == "" {
		return PrimaryPort
	}
	return name
}

// inputMany reports whether a media input node holds a list.
func (ix *graphIndex) inputMany(n *GraphNode) bool {
	if n.Many != nil {
		return *n.Many
	}
	// (a graph saved before the setting existed: read it off what it holds)
	switch len(keepKinds(n.Value, nil)) {
	case 0:
	case 1:
		return false
	default:
		return true
	}
	for _, e := range ix.drawnOut[n.ID] {
		if t, ok := ix.tasks[e.To]; ok {
			if p, ok := t.InputPort(portOr(e.ToPort)); ok && !p.Multi {
				return false
			}
		}
	}
	return true
}

// mainList reports whether a task node's main input is given a list.
func (ix *graphIndex) mainList(id string, depth int) bool {
	var into []GraphEdge
	for _, e := range ix.drawnIn[id] {
		if portOr(e.ToPort) == PrimaryPort {
			into = append(into, e)
		}
	}
	if len(into) != 1 {
		return len(into) > 1
	}
	s, ok := ix.source(into[0].From, into[0].FromPort, depth+1)
	return ok && s.list
}

// source resolves the output fromPort of node id.
func (ix *graphIndex) source(id, fromPort string, depth int) (source, bool) {
	n := ix.nodes[id]
	if n == nil || depth > len(ix.nodes)+1 {
		return source{}, false
	}
	switch n.Type {
	case NodeTask:
		p, ok := ix.tasks[id].OutputPort(fromPort)
		if !ok {
			return source{}, false
		}
		s := source{Port: p, static: strings.HasPrefix(p.Name, OptionOut)}
		switch p.Count {
		case CountMany:
			s.list = true
		case CountEach:
			s.list = ix.mainList(id, depth)
		}
		if p.CountOption != "" && !s.list {
			v, err := ix.optionValue(id, p.CountOption, 0)
			f, isNum := numberOf(v)
			s.list = err != nil || (isNum && f > 1)
		}
		return s, true
	case NodeText:
		return source{Port: Port{Name: "output", Type: PortText}, static: true}, true
	case NodeQuery:
		return source{Port: Port{Name: "output", Type: PortMedia}, list: true}, true
	case NodeInput:
		return source{Port: Port{Name: "output", Type: sourceOutputType(*n)}, list: ix.inputMany(n)}, true
	case NodePreview:
		return source{}, false // it only watches
	}
	// a Filter or a Pick One: what is wired into it, narrowed
	var types []string
	list := len(ix.drawnIn[id]) > 1
	for _, e := range ix.drawnIn[id] {
		if up, ok := ix.source(e.From, e.FromPort, depth+1); ok {
			types = append(types, produces(up.Type)...)
			list = list || up.list
		}
	}
	typ := PortMedia
	if len(types) > 0 {
		typ = typeOfKinds(types)
		if types[0] == PortFolder {
			typ = PortFolder
		}
	}
	if n.Type == NodePick {
		return source{Port: Port{Name: "output", Type: typ}}, true
	}
	if f := fileFilter(n); len(f.Kinds)+len(f.Exts) > 0 {
		kept := append([]string{}, f.Kinds...)
		for _, x := range f.Exts {
			k := jobqueue.FileKind("x" + x)
			if k == "" {
				k = PortFile
			}
			kept = append(kept, k)
		}
		typ = typeOfKinds(kept)
	}
	return source{Port: Port{Name: "output", Type: typ}, list: list}, true
}

// consumer finds the first task of one of the given commands that node id is
// wired into (the first command listed wins).
func (ix *graphIndex) consumer(id string, commands ...string) *GraphNode {
	for _, cmd := range commands {
		for _, e := range ix.out[id] {
			if n := ix.nodes[e.To]; n.Type == NodeTask && n.Command == cmd {
				return n
			}
		}
	}
	return nil
}

// reaches reports whether a connection path leads from node a to node b.
func (ix *graphIndex) reaches(a, b string) bool {
	seen := map[string]bool{}
	stack := []string{a}
	for len(stack) > 0 {
		id := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if id == b {
			return true
		}
		if seen[id] {
			continue
		}
		seen[id] = true
		for _, e := range ix.out[id] {
			stack = append(stack, e.To)
		}
	}
	return false
}

// followEnhanceInputs gives an Enhance Prompt node with no files wired into
// it the files of the node its prompt goes to: the rewrite then sees exactly
// the references (and tracks) the generation will be given, without wiring
// everything twice. A source that itself depends on the rewrite is left out.
func (ix *graphIndex) followEnhanceInputs() {
	for id, t := range ix.tasks {
		if t.ID != promptEnhanceCommand {
			continue
		}
		wired := false
		for _, e := range ix.in[id] {
			if p, _ := t.InputPort(e.ToPort); isFileType(p.Type) && e.ToPort != AfterPort {
				wired = true
			}
		}
		target := ix.consumer(id, "reshoot", "retouch", "dream")
		if wired || target == nil {
			continue
		}
		for _, e := range append([]GraphEdge{}, ix.in[target.ID]...) {
			to := ""
			switch {
			case e.ToPort == PrimaryPort, e.ToPort == "refs":
				to = PrimaryPort
			case target.Command == "reshoot" && (e.ToPort == "soundtrack" || e.ToPort == "motiontrack"):
				to = e.ToPort
			}
			if to == "" || e.From == id || ix.reaches(id, e.From) {
				continue
			}
			c := e
			c.To, c.ToPort = id, to
			if c.via == "" {
				c.via = e.From
			}
			ix.in[id] = append(ix.in[id], c)
			ix.out[e.From] = append(ix.out[e.From], c)
		}
	}
}

// followedOptions are the option values a node takes from the node it feeds
// when it has none of its own, as "--name=value" arguments:
//
//   - Enhance Prompt writes for its target's model, and for a video for its
//     length and chunk length (which decide how many chunk prompts there
//     are) and its track settings;
//   - Audio Window cuts a window as long as the video it is for.
func (ix *graphIndex) followedOptions(n *GraphNode, bound map[string]bool) []string {
	set := func(name string) bool {
		if bound[name] {
			return true // wired in: that connection decides
		}
		v, ok := n.Options[name]
		if !ok {
			return false
		}
		switch x := v.(type) {
		case string:
			return strings.TrimSpace(x) != "" && x != enhanceTargetAuto
		case float64:
			return x != 0
		}
		return true
	}
	var args []string
	copyOpt := func(from *GraphNode, name string, opts []TaskOption) {
		if set(name) {
			return
		}
		for _, o := range opts {
			if o.Name == name {
				if v, ok := from.Options[name]; ok {
					if a := optionArg(o, v); a != "" {
						args = append(args, a)
					}
				}
			}
		}
	}
	switch n.Command {
	case promptEnhanceCommand:
		target := ix.consumer(n.ID, "reshoot", "retouch", "dream")
		if target == nil {
			return nil
		}
		if !set("target") {
			model := "moss-image"
			switch target.Command {
			case "dream":
				// the guide of the model the Dream node runs (its own, else the
				// server's default): a Krea 2 or SDXL prompt is written differently
				name, _ := target.Options["model"].(string)
				if strings.TrimSpace(name) == "" {
					name = appconfig.Get().DreamModel
				}
				if g, ok := dreamPromptGuides[dreamModelArch(strings.TrimSpace(name))]; ok {
					model = g
				}
			case "reshoot":
				model = "h3-video"
			case "retouch":
				model = "qwen-image-edit"
				if m, _ := target.Options["model"].(string); retouchModel(m) == "h3" {
					model = "h3-image"
				}
			}
			args = append(args, "--target="+model)
		}
		if target.Command == "reshoot" {
			if !set("duration") {
				d := 5.0
				if v, ok := target.Options["duration"]; ok {
					if f, ok := numberOf(v); ok && f > 0 {
						d = f
					}
				}
				args = append(args, "--duration="+formatFloatArg(d))
			}
			copyOpt(target, "chunkseconds", reshootOptions)
			copyOpt(target, "sounduse", reshootOptions)
			copyOpt(target, "soundstart", reshootOptions)
			copyOpt(target, "motioncamera", reshootOptions)
		}
	case audioWindowCommand:
		if set("length") {
			return nil
		}
		if target := ix.consumer(n.ID, "reshoot"); target != nil {
			d := 5.0
			if v, ok := target.Options["duration"]; ok {
				if f, ok := numberOf(v); ok && f > 0 {
					d = f
				}
			}
			// (the task rounds it up to the frames the model makes for that length)
			args = append(args, "--length="+formatFloatArg(clampFloat(d, 0.25, reshootMaxDuration)))
		}
	}
	return args
}

// optionValue is what a task node's option is set to, as the text an
// argument carries: the value wired into it (a Text node, another node's
// option), else the node's own, else the option's default. A value that only
// exists once the workflow runs (a job's result) cannot be read this way.
func (ix *graphIndex) optionValue(nodeID, name string, depth int) (string, error) {
	n, t := ix.nodes[nodeID], ix.tasks[nodeID]
	if depth > len(ix.nodes) {
		return "", fmt.Errorf("%s.%s is wired in a loop of option values", t.ID, name)
	}
	var opt *TaskOption
	for i := range t.Options {
		if t.Options[i].Name == name {
			opt = &t.Options[i]
		}
	}
	if opt == nil && name != ResultPort {
		return "", fmt.Errorf("%s has no option %q", t.ID, name)
	}
	var lines []string
	wired := false
	for _, e := range ix.drawnIn[nodeID] {
		if portOr(e.ToPort) != name {
			continue
		}
		wired = true
		src := ix.nodes[e.From]
		switch {
		case src.Type == NodeText:
			return src.Value, nil
		case src.Type == NodeInput && strings.TrimSpace(src.Value) != "":
			lines = append(lines, keepKinds(src.Value, nil)...)
		case src.Type == NodeTask && strings.HasPrefix(e.FromPort, OptionOut):
			v, err := ix.optionValue(e.From, strings.TrimPrefix(e.FromPort, OptionOut), depth+1)
			if err != nil {
				return "", err
			}
			lines = append(lines, v)
		default:
			return "", fmt.Errorf("%s.%s is only known when the workflow runs (it comes from %s): wire that output directly instead of the option's value", t.ID, name, nodeTitle(src))
		}
	}
	if wired {
		return strings.Join(lines, "\n"), nil
	}
	if opt == nil {
		// the Result setting
		if n.Save == "" {
			return "auto", nil
		}
		return n.Save, nil
	}
	v, ok := n.Options[name]
	if !ok || v == nil {
		v = opt.Default
	}
	switch opt.Type {
	case "bool":
		b := false
		switch x := v.(type) {
		case bool:
			b = x
		case string:
			b = x == "true" || x == "1" || x == "yes"
		}
		return strconv.FormatBool(b), nil
	case "number":
		f, _ := numberOf(v)
		return formatFloatArg(f), nil
	}
	if v == nil {
		return "", nil
	}
	if s, ok := v.(string); ok {
		return s, nil
	}
	return fmt.Sprint(v), nil
}

// dreamPromptGuides is the prompt guide of each text-to-image architecture
// (the viewer's DREAM_GUIDES); MOSS-Image's for one that is not listed.
var dreamPromptGuides = map[string]string{
	"moss":  "moss-image",
	"krea2": "krea2",
	"flux2": "flux2-klein",
	"flux1": "flux2-klein", // no guide of its own: FLUX.2's prose rules
	"anima": "anima",
	"sdxl":  "sdxl",
}

// numberOf reads an option value that may have been saved as a number or as
// the text of one.
func numberOf(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case int:
		return float64(x), true
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(x), 64)
		return f, err == nil
	}
	return 0, false
}

// ValidateGraph checks that g can be compiled: known tasks, existing and
// compatible ports, one connection on single inputs, no cycles.
func ValidateGraph(g Graph) error {
	_, err := indexGraph(g)
	return err
}

func nodeTitle(n *GraphNode) string {
	if n.Type == NodeTask {
		return n.Command
	}
	if n.Label != "" {
		return n.Label
	}
	return n.Type
}

func indexGraph(g Graph) (*graphIndex, error) {
	ix := &graphIndex{
		nodes: map[string]*GraphNode{},
		tasks: map[string]Task{},
		in:    map[string][]GraphEdge{},
		out:   map[string][]GraphEdge{},

		drawnIn:  map[string][]GraphEdge{},
		drawnOut: map[string][]GraphEdge{},
	}
	for i := range g.Nodes {
		n := &g.Nodes[i]
		if n.ID == "" {
			return nil, fmt.Errorf("every node needs an id")
		}
		if ix.nodes[n.ID] != nil {
			return nil, fmt.Errorf("duplicate node id: %s", n.ID)
		}
		ix.nodes[n.ID] = n
		switch n.Type {
		case NodeTask:
			t, ok := GetTask(n.Command)
			if !ok {
				return nil, fmt.Errorf("unknown task %q", n.Command)
			}
			ix.tasks[n.ID] = t
			switch n.Save {
			case "", "auto", jobqueue.FinalKeep, jobqueue.FinalTemp:
			default:
				return nil, fmt.Errorf("%s: save must be keep, temp or empty, not %q", n.Command, n.Save)
			}
		case NodeInput:
			switch n.Kind {
			case "", "any", PortImage, PortVideo, PortAudio, PortFile, PortFolder:
			default:
				return nil, fmt.Errorf("media input: unknown kind %q", n.Kind)
			}
		case NodeText, NodeQuery, NodeFilter, NodePick, NodePreview:
		default:
			return nil, fmt.Errorf("unknown node type %q", n.Type)
		}
	}

	for _, e := range g.Edges {
		if ix.nodes[e.From] == nil || ix.nodes[e.To] == nil {
			return nil, fmt.Errorf("a connection names a node that is not in the workflow")
		}
		ix.drawnIn[e.To] = append(ix.drawnIn[e.To], e)
		ix.drawnOut[e.From] = append(ix.drawnOut[e.From], e)
	}

	// Filter and Pick One nodes are not jobs: a connection out of one stands
	// for a connection from each source wired into it, carrying the node's
	// rule along.
	passIn := map[string][]GraphEdge{}
	for _, e := range g.Edges {
		from, to := ix.nodes[e.From], ix.nodes[e.To]
		if to.Type != NodeFilter && to.Type != NodePick {
			continue
		}
		src, ok := ix.source(e.From, e.FromPort, 0)
		if !ok {
			return nil, fmt.Errorf("%s has no output to connect", nodeTitle(from))
		}
		e.FromPort = src.Name
		if from.Type == NodeTask && src.static {
			return nil, fmt.Errorf("%s takes files, not the value of an option", nodeTitle(to))
		}
		if !isFileType(src.Type) || from.Type == NodeQuery || (to.Type == NodeFilter && src.Type == PortFolder) {
			return nil, fmt.Errorf("%s takes files, not %s (%s)", nodeTitle(to), nodeTitle(from), src.Type)
		}
		if to.Type == NodePick && len(passIn[e.To]) > 0 {
			return nil, fmt.Errorf("pick one takes one connection (the list to pick from)")
		}
		passIn[e.To] = append(passIn[e.To], e)
	}
	var through func(id string, depth int) ([]GraphEdge, error)
	through = func(id string, depth int) ([]GraphEdge, error) {
		if depth > len(g.Nodes) {
			return nil, fmt.Errorf("the workflow has a loop of filters")
		}
		n := ix.nodes[id]
		own := fileFilter(n)
		if n.Type == NodePick {
			own = jobqueue.FileFilter{Pick: n.Index}
			if own.Pick == 0 {
				own.Pick = 1
			}
		}
		var out []GraphEdge
		for _, e := range passIn[id] {
			if t := ix.nodes[e.From].Type; t != NodeFilter && t != NodePick {
				out = append(out, GraphEdge{From: e.From, FromPort: e.FromPort, filters: []jobqueue.FileFilter{own}})
				continue
			}
			up, err := through(e.From, depth+1)
			if err != nil {
				return nil, err
			}
			for _, u := range up {
				u.filters = append(append([]jobqueue.FileFilter{}, u.filters...), own)
				out = append(out, u)
			}
		}
		if n.Type == NodePick && len(out) > 1 {
			// one of a list, not one of each list
			return nil, fmt.Errorf("pick one is fed by a filter with %d sources: it picks from one list, so wire one source through", len(out))
		}
		return out, nil
	}

	seen := map[string]bool{}
	wired := map[string]int{} // connections drawn into a port, before filters fan out
	for _, e := range g.Edges {
		from, to := ix.nodes[e.From], ix.nodes[e.To]
		if to.Type == NodeFilter || to.Type == NodePick {
			continue
		}
		if to.Type == NodePreview {
			// a preview only watches: it must be something that can be shown,
			// and then the connection means nothing to the run
			src, ok := ix.source(e.From, e.FromPort, 0)
			if !ok {
				return nil, fmt.Errorf("%s has no output to connect", nodeTitle(from))
			}
			// (text is shown too: a model's answer, a prompt, a Text node)
			files := portsCompatible(src.Type, previewIn) && !src.static && from.Type != NodeQuery
			if !files && src.Type != PortText {
				return nil, fmt.Errorf("a preview shows pictures, videos, sound and text, not %s (%s)", nodeTitle(from), src.Type)
			}
			continue
		}
		if from.Type == NodePreview {
			return nil, fmt.Errorf("a preview has no output: connect the node it watches instead")
		}
		t, isTask := ix.tasks[e.To]
		if !isTask {
			return nil, fmt.Errorf("%s takes no connections", nodeTitle(to))
		}
		toPort := portOr(e.ToPort)
		port, ok := t.InputPort(toPort)
		if !ok {
			return nil, fmt.Errorf("%s has no input %q", t.ID, toPort)
		}
		where := t.ID + "." + toPort
		if toPort == AfterPort {
			// order only: nothing is carried, so there is nothing to type-check
			if from.Type != NodeTask {
				return nil, fmt.Errorf("only a task can come before %s", t.ID)
			}
			if strings.HasPrefix(e.FromPort, OptionOut) {
				return nil, fmt.Errorf("%s: an option's value orders nothing, wire the task's output", where)
			}
			if op, ok := ix.tasks[e.From].OutputPort(e.FromPort); ok {
				e.FromPort = op.Name
			}
		} else {
			if e.FromPort == DonePort {
				return nil, fmt.Errorf("%s: run next (done) passes nothing, it only connects to another task's run after (after)", where)
			}
			src, ok := ix.source(e.From, e.FromPort, 0)
			if !ok {
				return nil, fmt.Errorf("%s has no output to connect", nodeTitle(from))
			}
			e.FromPort = src.Name
			if from.Type == NodeQuery && toPort != PrimaryPort {
				return nil, fmt.Errorf("a library query can only feed a task's main input, not %s", where)
			}
			if !portsCompatible(src.Type, port) {
				return nil, fmt.Errorf("cannot connect %s (%s) to %s (%s)", nodeTitle(from), src.Type, where, describePort(port))
			}
			if isValueType(port.Type) && !src.static {
				return nil, fmt.Errorf("%s is a setting, fixed when the workflow is queued: it takes a Text node or another node's option, not a result of %s", where, nodeTitle(from))
			}
			if isValueType(port.Type) && src.Type == PortText && from.Type != NodeText {
				// a Text node's text is checked when the workflow is queued; a
				// text option is never a number, a switch or a choice
				return nil, fmt.Errorf("cannot connect %s (text) to %s (%s)", nodeTitle(from), where, port.Type)
			}
			if port.Type == PortChoice && src.Type == PortChoice && !choicesFit(src.Choices, port) {
				return nil, fmt.Errorf("cannot connect %s to %s: its choices (%s) are not all choices of %s (%s)", nodeTitle(from), where, strings.Join(src.Choices, ", "), port.Label, strings.Join(port.Choices, ", "))
			}
			if src.list && !port.Multi {
				return nil, fmt.Errorf("%s takes one %s but %s gives a list: put a Pick One node between them", where, describePort(port), nodeTitle(from))
			}
		}
		key := e.From + "\x00" + e.FromPort + "\x00" + e.To + "\x00" + toPort
		if seen[key] {
			continue // the same connection twice: harmless
		}
		seen[key] = true
		e.ToPort = toPort
		wired[e.To+"\x00"+toPort]++
		if !port.Multi && wired[e.To+"\x00"+toPort] > 1 {
			return nil, fmt.Errorf("%s takes one connection", where)
		}
		if from.Type == NodeFilter || from.Type == NodePick {
			sources, err := through(e.From, 0)
			if err != nil {
				return nil, err
			}
			for _, s := range sources {
				s.To, s.ToPort, s.via = e.To, toPort, e.From
				ix.in[e.To] = append(ix.in[e.To], s)
				ix.out[s.From] = append(ix.out[s.From], s)
			}
			continue
		}
		ix.in[e.To] = append(ix.in[e.To], e)
		ix.out[e.From] = append(ix.out[e.From], e)
	}

	ix.followEnhanceInputs()

	// Upstream-first order of the task nodes (Kahn), ties in node order.
	// (a connection from an option's value is read from the graph itself: it
	// makes no job wait for another)
	pending := map[string]int{}
	for id := range ix.tasks {
		for _, e := range ix.in[id] {
			if _, ok := ix.tasks[e.From]; ok && !strings.HasPrefix(e.FromPort, OptionOut) {
				pending[id]++
			}
		}
	}
	done := map[string]bool{}
	for len(ix.order) < len(ix.tasks) {
		progressed := false
		for i := range g.Nodes {
			id := g.Nodes[i].ID
			if _, ok := ix.tasks[id]; !ok || done[id] || pending[id] > 0 {
				continue
			}
			done[id] = true
			progressed = true
			ix.order = append(ix.order, id)
			for _, e := range ix.out[id] {
				if !strings.HasPrefix(e.FromPort, OptionOut) {
					pending[e.To]--
				}
			}
		}
		if !progressed {
			return nil, fmt.Errorf("the workflow has a loop: a task's output leads back into itself")
		}
	}
	return ix, nil
}

func edgesInto(edges []GraphEdge, port string) []GraphEdge {
	var out []GraphEdge
	for _, e := range edges {
		if e.ToPort == port {
			out = append(out, e)
		}
	}
	return out
}

// optionArg renders one option value as a "--name=value" argument, or ""
// when the value is empty or the option's default.
func optionArg(o TaskOption, v any) string {
	switch o.Type {
	case "bool":
		b := false
		switch x := v.(type) {
		case bool:
			b = x
		case string:
			x = strings.ToLower(strings.TrimSpace(x))
			b = x == "true" || x == "1" || x == "yes"
		case float64:
			b = x != 0
		}
		def, _ := o.Default.(bool)
		if b == def {
			return ""
		}
		return "--" + o.Name + "=" + strconv.FormatBool(b)
	case "number":
		var f float64
		switch x := v.(type) {
		case float64:
			f = x
		case int:
			f = float64(x)
		case string:
			p, err := strconv.ParseFloat(strings.TrimSpace(x), 64)
			if err != nil {
				return ""
			}
			f = p
		default:
			return ""
		}
		if def, ok := o.Default.(float64); ok && def == f {
			return ""
		}
		if o.Default == nil && f == 0 {
			return ""
		}
		return "--" + o.Name + "=" + strconv.FormatFloat(f, 'f', -1, 64)
	}
	s, ok := v.(string)
	if !ok {
		if v == nil {
			return ""
		}
		s = fmt.Sprint(v)
	}
	if strings.TrimSpace(s) == "" {
		return ""
	}
	if def, ok := o.Default.(string); ok && def == s {
		return ""
	}
	return "--" + o.Name + "=" + s
}

// keepKinds filters a fixed path list to the kinds a port takes. Flag lines
// (a --query64 handed in as the run's input) pass through: the task resolves
// them itself.
func keepKinds(value string, kinds []string) []string {
	var out []string
	for _, l := range strings.Split(strings.ReplaceAll(value, "\r\n", "\n"), "\n") {
		l = strings.TrimSpace(l)
		if l == "" {
			continue
		}
		if strings.HasPrefix(l, "--") || len(kinds) == 0 {
			out = append(out, l)
			continue
		}
		k := jobqueue.FileKind(strings.Trim(l, `"'`))
		for _, want := range kinds {
			if k == want {
				out = append(out, l)
				break
			}
		}
	}
	return out
}

// describePort says what an input takes, for an error message.
func describePort(p Port) string {
	if p.Type == PortChoice || len(p.Accepts) == 0 {
		return p.Type
	}
	return strings.Join(p.Accepts, " / ")
}

// pathIsDir reports whether path is known to be a directory, and whether it
// could be looked at at all.
func pathIsDir(path string) (isDir, known bool) {
	st, err := os.Stat(path)
	if err != nil {
		return false, false
	}
	return st.IsDir(), true
}

// inputNodeLines is the paths of a media input node for this run: the ones
// the run names for it, else its own, else the run's general input (the
// viewer's selection) as far as it fits the node's kind. Paths given to the
// node itself must be what the node says it holds.
func (ix *graphIndex) inputNodeLines(n *GraphNode, run RunInputs) ([]string, error) {
	typ := sourceOutputType(*n)
	name := n.Label
	if name == "" {
		name = "input"
	}
	fits := func(path string) (bool, string) {
		isDir, known := pathIsDir(path)
		if typ == PortFolder {
			return !known || isDir, "a folder"
		}
		if known && isDir {
			return false, "a file (it is a folder)"
		}
		k := jobqueue.FileKind(path)
		switch typ {
		case PortFile:
			return true, ""
		case PortMedia:
			return k != "", "an image, a video or an audio file"
		}
		return k == typ, "of kind " + typ
	}
	given := ""
	if v, ok := run.Inputs[n.ID]; ok && strings.TrimSpace(v) != "" {
		given = v
	} else if v, ok := run.Inputs[n.Label]; ok && n.Label != "" && strings.TrimSpace(v) != "" {
		given = v
	} else if strings.TrimSpace(n.Value) != "" {
		given = n.Value
	}
	var lines []string
	if given != "" {
		for _, l := range keepKinds(given, nil) {
			if !strings.HasPrefix(l, "--") {
				if ok, want := fits(strings.Trim(l, `"'`)); !ok {
					return nil, fmt.Errorf("%s: %s is not %s", name, l, want)
				}
			}
			lines = append(lines, l)
		}
	} else {
		for _, l := range keepKinds(run.Input, nil) {
			if strings.HasPrefix(l, "--") {
				if typ != PortFolder {
					lines = append(lines, l) // a query: the task resolves it
				}
				continue
			}
			if ok, _ := fits(strings.Trim(l, `"'`)); ok {
				lines = append(lines, l)
			}
		}
	}
	if !ix.inputMany(n) && len(lines) > 1 {
		return nil, fmt.Errorf("%s holds one %s but was given %d: switch it to a list, or give it one", name, typ, len(lines))
	}
	return lines, nil
}

// GraphInputs lists the media inputs a run must be given files for: the
// input nodes with no files of their own.
func GraphInputs(g Graph) []GraphNode {
	var out []GraphNode
	for _, n := range g.Nodes {
		if n.Type == NodeInput && strings.TrimSpace(n.Value) == "" {
			out = append(out, n)
		}
	}
	return out
}

// CompileGraph turns a graph into the jobs of one run: one WorkflowTask per
// task node, upstream first, with fresh job ids. nodeJobs maps node id to
// job id.
func CompileGraph(g Graph, run RunInputs) (tasks []jobqueue.WorkflowTask, nodeJobs map[string]string, err error) {
	ix, err := indexGraph(g)
	if err != nil {
		return nil, nil, err
	}
	// (a graph without a task can be saved, as work in progress, but not run)
	if len(ix.tasks) == 0 {
		return nil, nil, fmt.Errorf("a workflow needs at least one task")
	}
	nodeJobs = map[string]string{}
	for _, id := range ix.order {
		nodeJobs[id] = uuid.NewString()
	}

	for _, id := range ix.order {
		n, t := ix.nodes[id], ix.tasks[id]
		wt := jobqueue.WorkflowTask{ID: nodeJobs[id], Command: t.ID, PosX: n.X, PosY: n.Y}

		// Connections read top to bottom (then left to right): the order the
		// editor shows is the order the task gets its files in.
		edges := append([]GraphEdge{}, ix.in[id]...)
		shown := func(e GraphEdge) *GraphNode {
			if e.via != "" {
				return ix.nodes[e.via]
			}
			return ix.nodes[e.From]
		}
		sort.SliceStable(edges, func(a, b int) bool {
			na, nb := shown(edges[a]), shown(edges[b])
			if na.Y != nb.Y {
				return na.Y < nb.Y
			}
			return na.X < nb.X
		})
		bound := map[string]bool{}
		deps := map[string]bool{}
		for _, e := range edges {
			port, _ := t.InputPort(e.ToPort)
			if e.ToPort == AfterPort {
				// order only: wait for that task, take nothing from it
				if dep := nodeJobs[e.From]; dep != "" && !deps[dep] {
					deps[dep] = true
					wt.Dependencies = append(wt.Dependencies, dep)
				}
				continue
			}
			if e.ToPort == ResultPort {
				continue // where the result goes: read by graphFinal
			}
			b := jobqueue.InputBinding{}
			if e.ToPort != PrimaryPort {
				b.To = e.ToPort
				bound[e.ToPort] = true
			}
			src := ix.nodes[e.From]
			switch src.Type {
			case NodeTask:
				if opt, ok := strings.CutPrefix(e.FromPort, OptionOut); ok {
					// what that node's option is set to: known now, no job to wait for
					v, err := ix.optionValue(e.From, opt, 0)
					if err != nil {
						return nil, nil, err
					}
					if err := checkValue(port, v); err != nil {
						return nil, nil, fmt.Errorf("%s.%s: %w (from %s)", t.ID, e.ToPort, err, nodeTitle(src))
					}
					b.Value = v
					break
				}
				b.From = nodeJobs[e.From]
				if op, _ := ix.tasks[e.From].OutputPort(e.FromPort); op.Type == PortText {
					b.FromValue = op.Name // that job's text result
				} else {
					b.Kinds = port.AcceptedKinds()
					b.Single = !port.Multi
					b.Filters = e.filters
				}
				if !deps[b.From] {
					deps[b.From] = true
					wt.Dependencies = append(wt.Dependencies, b.From)
				}
			case NodeText:
				if err := checkValue(port, src.Value); err != nil {
					return nil, nil, fmt.Errorf("%s.%s: %w (from the Text node)", t.ID, e.ToPort, err)
				}
				b.Value = src.Value
			case NodeQuery:
				if q := strings.TrimSpace(src.Value); q != "" {
					b.Value = "--query64=" + base64.StdEncoding.EncodeToString([]byte(q))
				}
			default: // media input
				all, err := ix.inputNodeLines(src, run)
				if err != nil {
					return nil, nil, err
				}
				var flags, paths []string
				for _, l := range all {
					if strings.HasPrefix(l, "--") {
						flags = append(flags, l)
					} else {
						paths = append(paths, strings.Trim(l, `"'`))
					}
				}
				lines := append(flags, keepKinds(strings.Join(jobqueue.ApplyFilters(paths, e.filters), "\n"), port.AcceptedKinds())...)
				if !port.Multi && len(lines) > 1 {
					lines = lines[:1]
				}
				b.Value = strings.Join(lines, "\n")
			}
			if b.From == "" && strings.TrimSpace(b.Value) == "" {
				continue // nothing to give (an input left empty): the task decides
			}
			wt.Bindings = append(wt.Bindings, b)
		}

		for _, o := range t.Options {
			v, ok := n.Options[o.Name]
			if !ok || bound[o.Name] {
				continue
			}
			if t.ID == "ffmpeg" && o.Name == "arguments" {
				// the raw ffmpeg task takes its arguments as they are
				if s, _ := v.(string); s != "" {
					wt.Arguments = append(wt.Arguments, tokenizeCommandLine(s)...)
				}
				continue
			}
			if a := optionArg(o, v); a != "" {
				wt.Arguments = append(wt.Arguments, a)
			}
		}
		wt.Arguments = append(wt.Arguments, ix.followedOptions(n, bound)...)
		wt.Arguments = append(wt.Arguments, n.Args...)

		if save, err := ix.optionValue(n.ID, ResultPort, 0); err != nil {
			return nil, nil, err
		} else if err := checkValue(Port{Type: PortChoice, Choices: resultChoices}, save); err != nil && t.hasFileOutput() {
			return nil, nil, fmt.Errorf("%s.%s: %w", t.ID, ResultPort, err)
		}
		wt.Final = graphFinal(ix, n)
		tasks = append(tasks, wt)
	}
	return tasks, nodeJobs, nil
}

// PlannedJob is one job a graph would queue, in words a person (or an agent
// authoring the graph) can check: which node it is, the arguments it would
// run with, and where each of its inputs comes from.
type PlannedJob struct {
	Node      string         `json:"node"`
	Command   string         `json:"command"`
	Arguments []string       `json:"arguments"`
	Inputs    []PlannedInput `json:"inputs"`
	// After lists the nodes whose jobs must finish first.
	After []string `json:"after"`
	// Result: keep (a finished file, in the library) or temp (an
	// intermediate, removed when the workflow ends).
	Result string `json:"result"`
}

// PlannedInput is where one input of a planned job comes from: another
// node's result (From, with Takes saying what of it), or a fixed Value.
type PlannedInput struct {
	// To is the input: "input" for the job's main input, else the option.
	To    string `json:"to"`
	From  string `json:"from,omitempty"`
	Takes string `json:"takes,omitempty"`
	Value string `json:"value,omitempty"`
}

// PlanGraph compiles g as a run would, without queueing anything.
func PlanGraph(g Graph, run RunInputs) ([]PlannedJob, error) {
	wts, nodeJobs, err := CompileGraph(g, run)
	if err != nil {
		return nil, err
	}
	nodeOf := map[string]string{}
	for node, job := range nodeJobs {
		nodeOf[job] = node
	}
	plan := make([]PlannedJob, 0, len(wts))
	for _, wt := range wts {
		p := PlannedJob{Node: nodeOf[wt.ID], Command: wt.Command, Arguments: append([]string{}, wt.Arguments...), Inputs: []PlannedInput{}, After: []string{}, Result: wt.Final}
		for _, d := range wt.Dependencies {
			p.After = append(p.After, nodeOf[d])
		}
		for _, b := range wt.Bindings {
			in := PlannedInput{To: b.To, Value: b.Value}
			if in.To == "" {
				in.To = PrimaryPort
			}
			if b.From != "" {
				in.From = nodeOf[b.From]
				switch {
				case b.FromValue != "":
					in.Takes = "its text result \"" + b.FromValue + "\""
				case len(b.Kinds) > 0:
					in.Takes = "its " + strings.Join(b.Kinds, " / ") + " files"
				default:
					in.Takes = "its files"
				}
				for _, f := range b.Filters {
					switch {
					case f.Pick != 0:
						in.Takes += fmt.Sprintf(", file %d of them", f.Pick)
					case len(f.Kinds)+len(f.Exts) > 0:
						in.Takes += ", filtered to " + strings.Join(append(append([]string{}, f.Kinds...), f.Exts...), " ")
					}
				}
				if b.Single {
					in.Takes += " (one)"
				}
			}
			p.Inputs = append(p.Inputs, in)
		}
		plan = append(plan, p)
	}
	return plan, nil
}

// PlanSavedWorkflow is PlanGraph for a saved workflow.
func PlanSavedWorkflow(q *jobqueue.Queue, id string, run RunInputs) ([]PlannedJob, error) {
	doc, err := q.GetWorkflowDoc(id)
	if err != nil {
		return nil, err
	}
	return PlanWorkflowDoc(doc, run)
}

// PlanWorkflowDoc plans a saved snapshot without re-reading it.
func PlanWorkflowDoc(doc *jobqueue.WorkflowDoc, run RunInputs) ([]PlannedJob, error) {
	g, legacy, err := ParseWorkflowDoc(doc.Doc)
	if err != nil {
		return nil, err
	}
	if legacy != nil {
		return nil, fmt.Errorf("this workflow is still in the old format: open it in the editor and save it as a graph first")
	}
	return PlanGraph(g, run)
}

// graphFinal decides where a task node's result goes (GraphNode.Save).
func graphFinal(ix *graphIndex, n *GraphNode) string {
	save, _ := ix.optionValue(n.ID, ResultPort, 0)
	switch save = strings.TrimSpace(save); save {
	case jobqueue.FinalKeep, jobqueue.FinalTemp:
		return save
	}
	taken := false
	for _, e := range ix.out[n.ID] {
		if e.ToPort == AfterPort || strings.HasPrefix(e.FromPort, OptionOut) {
			continue
		}
		if op, _ := ix.tasks[n.ID].OutputPort(e.FromPort); !isFileType(op.Type) {
			continue // a text result or an option's value, not the files
		}
		taken = true
		if ix.tasks[e.To].IO.Library {
			return jobqueue.FinalKeep
		}
	}
	if !taken {
		return jobqueue.FinalKeep
	}
	return jobqueue.FinalTemp
}

// RunGraph compiles g and queues its jobs as one workflow.
func RunGraph(q *jobqueue.Queue, g Graph, run RunInputs) (ids []string, nodeJobs map[string]string, err error) {
	wts, nodeJobs, err := CompileGraph(g, run)
	if err != nil {
		return nil, nil, err
	}
	ids, err = q.AddWorkflow(jobqueue.Workflow{Tasks: wts})
	return ids, nodeJobs, err
}

// ParseWorkflowDoc reads a stored workflow document: a graph object, or the
// old format's JSON array of tasks, which is converted to a graph.
func ParseWorkflowDoc(doc []byte) (g Graph, legacy []jobqueue.WorkflowTask, err error) {
	doc = bytes.TrimSpace(doc)
	if len(doc) > 0 && doc[0] == '[' {
		if err := json.Unmarshal(doc, &legacy); err != nil {
			return Graph{}, nil, fmt.Errorf("failed to unmarshal DAG: %w", err)
		}
		return LegacyToGraph(legacy), legacy, nil
	}
	if err := json.Unmarshal(doc, &g); err != nil {
		return Graph{}, nil, fmt.Errorf("failed to read workflow graph: %w", err)
	}
	return g, nil, nil
}

// RunSavedWorkflow runs a saved workflow by id. A graph is compiled with the
// run's inputs; a workflow still stored in the old format runs the old way
// (the input goes to its root tasks).
func RunSavedWorkflow(q *jobqueue.Queue, id string, run RunInputs) (ids []string, nodeJobs map[string]string, err error) {
	doc, err := q.GetWorkflowDoc(id)
	if err != nil {
		return nil, nil, err
	}
	return RunWorkflowDoc(q, doc, run)
}

// RunWorkflowDoc queues the same snapshot the caller validated.
func RunWorkflowDoc(q *jobqueue.Queue, doc *jobqueue.WorkflowDoc, run RunInputs) (ids []string, nodeJobs map[string]string, err error) {
	g, legacy, err := ParseWorkflowDoc(doc.Doc)
	if err != nil {
		return nil, nil, err
	}
	if legacy != nil {
		if run.Input == "" {
			run.Input = run.Inputs[legacyInputNode]
		}
		ids, err = q.RunWorkflowTasks(legacy, run.Input)
		return ids, nil, err
	}
	return RunGraph(q, g, run)
}

// legacyInputNode is the id of the media input LegacyToGraph adds for the
// run's input.
const legacyInputNode = "input"

// LegacyToGraph converts an old-format DAG (tasks with dependency lists)
// into a graph: every dependency becomes a connection from the upstream
// task's output to the task's main input, and the root tasks are fed by one
// media input, which is where a run's input used to be injected.
func LegacyToGraph(dag []jobqueue.WorkflowTask) Graph {
	g := Graph{Version: GraphVersion}
	depth := map[string]int{}
	byID := map[string]jobqueue.WorkflowTask{}
	for _, t := range dag {
		byID[t.ID] = t
	}
	var depthOf func(id string, guard int) int
	depthOf = func(id string, guard int) int {
		if d, ok := depth[id]; ok {
			return d
		}
		d := 0
		if guard < 64 {
			for _, dep := range byID[id].Dependencies {
				if x := depthOf(dep, guard+1) + 1; x > d {
					d = x
				}
			}
		}
		depth[id] = d
		return d
	}
	rows := map[int]int{}
	hasRoot := false
	for _, t := range dag {
		n := GraphNode{ID: t.ID, Type: NodeTask, Command: t.Command, X: t.PosX, Y: t.PosY}
		if task, ok := GetTask(t.Command); ok {
			n.Options, n.Args = optionsFromArgs(task, t.Arguments)
		} else {
			n.Args = t.Arguments
		}
		d := depthOf(t.ID, 0)
		if n.X == 0 && n.Y == 0 {
			n.X = float64(360 + d*340)
			n.Y = float64(80 + rows[d]*220)
			rows[d]++
		}
		g.Nodes = append(g.Nodes, n)
		// a task with no file input still ran after its dependencies
		toPort := PrimaryPort
		if task, ok := GetTask(t.Command); ok {
			if _, has := task.InputPort(PrimaryPort); !has {
				toPort = AfterPort
			}
		}
		for _, dep := range t.Dependencies {
			from := "output"
			if up, ok := GetTask(byID[dep].Command); ok && len(up.IO.Outputs) == 0 {
				from, toPort = "", AfterPort
			}
			g.Edges = append(g.Edges, GraphEdge{From: dep, FromPort: from, To: t.ID, ToPort: toPort})
		}
		if len(t.Dependencies) == 0 && toPort == PrimaryPort {
			hasRoot = true
			g.Edges = append(g.Edges, GraphEdge{From: legacyInputNode, FromPort: "output", To: t.ID, ToPort: PrimaryPort})
			if strings.TrimSpace(t.Input) != "" {
				fixed := GraphNode{ID: t.ID + "-input", Type: NodeInput, Label: "Fixed input", Value: t.Input, X: n.X - 320, Y: n.Y + 120}
				g.Nodes = append(g.Nodes, fixed)
				g.Edges = append(g.Edges, GraphEdge{From: fixed.ID, FromPort: "output", To: t.ID, ToPort: PrimaryPort})
			}
		}
	}
	if hasRoot {
		minX, minY := 0.0, 0.0
		for i, n := range g.Nodes {
			if i == 0 || n.X < minX {
				minX = n.X
			}
			if i == 0 || n.Y < minY {
				minY = n.Y
			}
		}
		many := true
		g.Nodes = append(g.Nodes, GraphNode{ID: legacyInputNode, Type: NodeInput, Label: "Input", Many: &many, X: minX - 320, Y: minY})
	}
	return g
}

// optionsFromArgs reads a task's option values back out of an argument list;
// anything that is not one of its options is kept as a raw argument.
func optionsFromArgs(t Task, args []string) (map[string]any, []string) {
	if t.ID == "ffmpeg" {
		quoted := make([]string, len(args))
		for i, a := range args {
			quoted[i] = a
			if strings.ContainsAny(a, " \t") {
				quoted[i] = `"` + a + `"`
			}
		}
		return map[string]any{"arguments": strings.Join(quoted, " ")}, nil
	}
	byName := map[string]TaskOption{}
	for _, o := range t.Options {
		byName[o.Name] = o
	}
	opts := map[string]any{}
	var rest []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if !strings.HasPrefix(a, "--") {
			rest = append(rest, a)
			continue
		}
		key, value, hasEq := strings.Cut(a[2:], "=")
		o, ok := byName[key]
		if !ok {
			rest = append(rest, a)
			continue
		}
		next := func() (string, bool) {
			if !hasEq && i+1 < len(args) && !strings.HasPrefix(args[i+1], "--") {
				i++
				return args[i], true
			}
			return value, hasEq
		}
		switch o.Type {
		case "bool":
			b := true
			if hasEq {
				b = value == "true" || value == "1" || value == "yes"
			} else if i+1 < len(args) && isBoolLiteral(args[i+1]) {
				i++
				v := strings.ToLower(args[i])
				b = v == "true" || v == "1" || v == "yes"
			}
			opts[key] = b
		case "number":
			v, _ := next()
			if f, err := strconv.ParseFloat(v, 64); err == nil {
				opts[key] = f
			}
		default:
			v, _ := next()
			opts[key] = v
		}
	}
	return opts, rest
}

// cleanupGraphTemp removes the temp folders of a finished graph workflow:
// the .loki-temp/<job id> folder of every job whose result was an
// intermediate. Kept results were never written there.
func cleanupGraphTemp(q *jobqueue.Queue, workflowID string) {
	parents := map[string]bool{}
	for _, job := range q.WorkflowJobs(workflowID) {
		if job.Final != jobqueue.FinalTemp {
			continue
		}
		for _, f := range job.OutputFiles {
			parts := strings.Split(filepath.ToSlash(filepath.Dir(f)), "/")
			for i, part := range parts {
				if part == ".loki-temp" && i+1 < len(parts) && parts[i+1] == job.ID {
					root := filepath.FromSlash(strings.Join(parts[:i+2], "/"))
					_ = os.RemoveAll(root)
					parents[filepath.Dir(root)] = true
					break
				}
			}
		}
	}
	for dir := range parents {
		_ = os.Remove(dir) // only when empty
	}
}

func init() {
	jobqueue.SetWorkflowDoneHook(cleanupGraphTemp)
}
