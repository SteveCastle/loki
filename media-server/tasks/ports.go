package tasks

import (
	"fmt"
	"strconv"
	"strings"
)

// Typed inputs and outputs of tasks: what the workflow graph connects.
//
// Every task is declared with a TaskIO (RegisterTaskIO in registry.go): the
// files it reads, the option values that can be wired in, and what it
// produces. The graph editor draws one connector per port and the graph
// compiler (graph.go) checks every edge against them.
//
// A connection is checked on two things: what it carries (an image is not a
// folder is not a text) and how many (a list of files does not go into an
// input that takes one file; a Pick One node makes one of a list).

// Port value types.
const (
	PortImage = "image"
	PortVideo = "video"
	PortAudio = "audio"
	// PortMedia is an image, a video or an audio file.
	PortMedia = "media"
	// PortFile is a file of no particular kind (a .ply, a playlist, a LoRA).
	// As an input it takes any file; as an output it only goes where any file
	// is taken (a Filter node narrows it to a kind).
	PortFile = "file"
	// PortFolder is the path of a directory.
	PortFolder = "folder"
	// PortText is a string: a prompt, a caption.
	PortText = "text"
	// PortNumber, PortBool and PortChoice are option values: a node's number,
	// switch or drop-down. They are known when the workflow is queued, so only
	// a Text node or another node's option can set them.
	PortNumber = "number"
	PortBool   = "bool"
	PortChoice = "choice"
	// PortAny is the raw input line of a task declared without ports (steps
	// other features queue for themselves): it takes anything.
	PortAny = "any"
)

// Output counts (Port.Count).
const (
	// CountOne (the default): one value.
	CountOne = ""
	// CountMany: a list, whatever went in (the frames of a video).
	CountMany = "many"
	// CountEach: one result per item of the task's main input, so a list
	// exactly when the main input is given a list.
	CountEach = "each"
)

// OptionOut prefixes the output port every option has: "opt:duration" is the
// value the node's Duration is set to, for another node's option to take.
const OptionOut = "opt:"

// ResultPort is the option every task with a file output has besides its own:
// where the result goes (GraphNode.Save).
const ResultPort = "save"

// resultChoices are the values of ResultPort.
var resultChoices = []string{"auto", "keep", "temp"}

// PrimaryPort is the name of the input port that fills a job's Input (its
// file list). Every other input port fills the option of the same name.
const PrimaryPort = "input"

// AfterPort is an input every task has ("run after" in the editor): a connection into it only orders the
// two tasks (run this one after that one), no files are passed.
const AfterPort = "after"

// DonePort is an output every task has ("run next" in the editor): it
// fires when the task's job finishes and carries nothing, so it connects only
// to another task's AfterPort. A task with no file output (cleanup) can still
// come first this way.
const DonePort = "done"

// Port is one connector of a task.
type Port struct {
	Name  string `json:"name"`
	Label string `json:"label"`
	Type  string `json:"type"`
	// Accepts (inputs) lists the types the port takes when that is not what
	// Type implies (a sound track is audio, but a video's sound works too; an
	// ingest takes files, folders and URLs).
	Accepts []string `json:"accepts,omitempty"`
	// Multi (inputs): takes a list, and several connections. A port that is
	// not Multi takes one connection carrying one value.
	Multi bool `json:"multi,omitempty"`
	// Count (outputs): CountOne, CountMany or CountEach.
	Count string `json:"count,omitempty"`
	// CountOption (outputs) names a number option that makes the output a
	// list when it is set above 1 (Dream's Count).
	CountOption string `json:"countOption,omitempty"`
	// Choices are the values of a PortChoice port.
	Choices     []string `json:"choices,omitempty"`
	Description string   `json:"description,omitempty"`
}

// TaskIO is a task's place in a workflow graph.
type TaskIO struct {
	// Category groups tasks in the editor's palette.
	Category string `json:"category"`
	Inputs   []Port `json:"inputs"`
	Outputs  []Port `json:"outputs"`
	// Library marks a task that works on library items by path (indexing,
	// describing, moving). A result wired into one must be a finished file in
	// the library, not a temp file, so the graph keeps it.
	Library bool `json:"library,omitempty"`
}

// Palette categories.
const (
	CatGenerate = "Generate"
	CatFFmpeg   = "FFmpeg"
	CatLibrary  = "Library"
	CatFiles    = "Files"
	CatOther    = "Other"
	// CatInternal tasks are steps other features queue for themselves (the
	// Scene editor's); the palette leaves them out.
	CatInternal = "Internal"
)

var mediaKinds = []string{PortImage, PortVideo, PortAudio}

// isFileType reports whether a port type carries paths (files or a folder),
// not a text or an option value.
func isFileType(t string) bool {
	switch t {
	case PortText, PortNumber, PortBool, PortChoice:
		return false
	}
	return true
}

// isValueType reports whether a port type is an option value that must be
// known when the workflow is queued.
func isValueType(t string) bool {
	return t == PortNumber || t == PortBool || t == PortChoice
}

// produces is what an output of type t may carry.
func produces(t string) []string {
	switch t {
	case PortMedia:
		return mediaKinds
	case PortAny:
		return []string{PortImage, PortVideo, PortAudio, PortFile, PortFolder, PortText}
	}
	return []string{t}
}

// accepted is what an input port takes.
func (p Port) accepted() []string {
	if len(p.Accepts) > 0 {
		return p.Accepts
	}
	switch p.Type {
	case PortMedia:
		return mediaKinds
	case PortFile:
		return []string{PortImage, PortVideo, PortAudio, PortFile}
	case PortAny:
		return []string{PortImage, PortVideo, PortAudio, PortFile, PortFolder, PortText}
	}
	return []string{p.Type}
}

// AcceptedKinds is the media kinds an input port keeps of the files it is
// given when the workflow runs (nil = every file).
func (p Port) AcceptedKinds() []string {
	var kinds []string
	for _, a := range p.accepted() {
		switch a {
		case PortImage, PortVideo, PortAudio:
			kinds = append(kinds, a)
		case PortFile, PortFolder:
			return nil
		}
	}
	if len(kinds) == len(mediaKinds) {
		return nil // every media kind: nothing to filter
	}
	return kinds
}

// typeOfKinds is the port type of files of the given kinds.
func typeOfKinds(kinds []string) string {
	seen := map[string]bool{}
	for _, k := range kinds {
		switch k {
		case PortImage, PortVideo, PortAudio:
			seen[k] = true
		case PortMedia:
			seen[PortImage], seen[PortVideo], seen[PortAudio] = true, true, true
		default:
			return PortFile
		}
	}
	switch len(seen) {
	case 0:
		return PortFile
	case 1:
		for k := range seen {
			return k
		}
	}
	return PortMedia
}

// portsCompatible reports whether an output of type from may be wired into
// the input port to (how many values it carries is checked separately).
func portsCompatible(from string, to Port) bool {
	switch to.Type {
	case PortNumber, PortBool:
		return from == to.Type || from == PortText
	case PortChoice:
		return from == PortChoice || from == PortText
	case PortText:
		// any option value can be written into a text
		return from == PortText || isValueType(from)
	}
	if isValueType(from) {
		return false
	}
	for _, a := range to.accepted() {
		for _, k := range produces(from) {
			if a == k {
				return true
			}
		}
	}
	return false
}

// choicesFit reports whether every value an output of choices from can take
// is one the input port to offers.
func choicesFit(from []string, to Port) bool {
	for _, c := range from {
		if !hasChoice(to.Choices, c) {
			return false
		}
	}
	return true
}

func hasChoice(choices []string, v string) bool {
	for _, c := range choices {
		if c == v {
			return true
		}
	}
	return false
}

// checkValue checks a value known when the workflow is queued against the
// option port it is wired into.
func checkValue(p Port, v string) error {
	v = strings.TrimSpace(v)
	switch p.Type {
	case PortNumber:
		if _, err := strconv.ParseFloat(v, 64); err != nil {
			return fmt.Errorf("%q is not a number", v)
		}
	case PortBool:
		switch strings.ToLower(v) {
		case "true", "false", "1", "0", "yes", "no":
		default:
			return fmt.Errorf("%q is not on or off (true / false)", v)
		}
	case PortChoice:
		items := []string{v}
		if p.Multi {
			items = nil
			for _, s := range strings.Split(v, ",") {
				if s = strings.TrimSpace(s); s != "" {
					items = append(items, s)
				}
			}
		}
		for _, s := range items {
			if !hasChoice(p.Choices, s) {
				return fmt.Errorf("%q is not one of %s", s, strings.Join(p.Choices, ", "))
			}
		}
	}
	return nil
}

// optionPort is the connector of an option: its input (named as the option)
// and, with the OptionOut prefix, its output.
func optionPort(o TaskOption) Port {
	p := Port{Name: o.Name, Label: o.Label, Type: PortText}
	if p.Label == "" {
		p.Label = o.Name
	}
	switch o.Type {
	case "number":
		p.Type = PortNumber
	case "bool":
		p.Type = PortBool
	case "enum":
		p.Type, p.Choices = PortChoice, o.Choices
	case "multi-enum":
		p.Type, p.Choices, p.Multi = PortChoice, o.Choices, true
	default:
		switch o.Path {
		case PathFolder:
			p.Type = PortFolder
		case PathFile, PathFiles:
			p.Type = typeOfKinds(o.Kinds)
			if len(o.Kinds) > 1 {
				p.Accepts = o.Kinds
			}
			p.Multi = o.Path == PathFiles
		}
	}
	return p
}

// --- declaration helpers (registry.go) ---

// filesIn is a task's primary input: the files it runs on.
func filesIn(typ, label string, accepts ...string) Port {
	return Port{Name: PrimaryPort, Label: label, Type: typ, Accepts: accepts, Multi: true}
}

// rawIn is the primary input of a task declared without ports.
func rawIn(label string) Port {
	return Port{Name: PrimaryPort, Label: label, Type: PortAny, Multi: true}
}

// optFiles is an input that fills a file-list option (one path per line).
func optFiles(option, label, typ string, accepts ...string) Port {
	return Port{Name: option, Label: label, Type: typ, Accepts: accepts, Multi: true}
}

// optFile is an input that fills an option taking one file.
func optFile(option, label, typ string, accepts ...string) Port {
	return Port{Name: option, Label: label, Type: typ, Accepts: accepts}
}

// textIn is an input that fills a text option (a prompt).
func textIn(option, label string) Port {
	return Port{Name: option, Label: label, Type: PortText}
}

// out is a task's file output: one file.
func out(typ, label string) Port {
	return Port{Name: "output", Label: label, Type: typ}
}

// outEach is a file output with one file per item of the main input.
func outEach(typ, label string) Port {
	return Port{Name: "output", Label: label, Type: typ, Count: CountEach}
}

// outMany is a file output that is always a list.
func outMany(typ, label string) Port {
	return Port{Name: "output", Label: label, Type: typ, Count: CountMany}
}

// textOut is a text result a task hands on (Queue.SetOutputValue under name).
func textOut(name, label string) Port {
	return Port{Name: name, Label: label, Type: PortText}
}

func taskIO(category string, inputs []Port, outputs ...Port) TaskIO {
	return TaskIO{Category: category, Inputs: inputs, Outputs: outputs}
}

func ins(p ...Port) []Port { return p }

// libraryIO is a per-item library task: it runs on media items and hands the
// processed ones on unchanged, so further library steps can follow it.
func libraryIO(typ string, accepts ...string) TaskIO {
	return TaskIO{
		Category: CatLibrary,
		Inputs:   ins(filesIn(typ, "items", accepts...)),
		Outputs:  []Port{outEach(typ, "items")},
		Library:  true,
	}
}

// ffmpegIO is a per-file ffmpeg step producing one file of outType per input.
func ffmpegIO(inType, outType string, accepts ...string) TaskIO {
	return taskIO(CatFFmpeg, ins(filesIn(inType, inType, accepts...)), outEach(outType, outType))
}

// genericIO is what a task registered without a declaration gets: a raw
// input and a file output, so it can still be placed and chained.
func genericIO() TaskIO {
	return taskIO(CatOther, ins(rawIn("input")), outEach(PortFile, "output"))
}

// hasFileOutput reports whether the task produces files (so its node has a
// Result setting).
func (t Task) hasFileOutput() bool {
	for _, p := range t.IO.Outputs {
		if isFileType(p.Type) {
			return true
		}
	}
	return false
}

// InputPort finds a task's input by name. Besides the declared ports, every
// option takes a connection of its kind, and every task has the ordering-only
// AfterPort.
func (t Task) InputPort(name string) (Port, bool) {
	if name == AfterPort {
		return Port{Name: AfterPort, Label: "run after", Type: PortAny, Multi: true}, true
	}
	for _, p := range t.IO.Inputs {
		if p.Name == name {
			return p, true
		}
	}
	for _, o := range t.Options {
		if o.Name == name {
			return optionPort(o), true
		}
	}
	if name == ResultPort && t.hasFileOutput() {
		return Port{Name: ResultPort, Label: "Result", Type: PortChoice, Choices: resultChoices}, true
	}
	return Port{}, false
}

// OutputPort finds a task's output by name ("" = its first output). A task
// has at most one file output (named "output": the files its job registers),
// any number of text outputs (the job's named OutputValues), and one output
// per option (OptionOut + its name: what the option is set to).
func (t Task) OutputPort(name string) (Port, bool) {
	if opt, ok := strings.CutPrefix(name, OptionOut); ok {
		p, ok := t.InputPort(opt)
		if !ok || opt == AfterPort || opt == PrimaryPort {
			return Port{}, false
		}
		// what the option is set to: one value, or the list a list option holds
		p.Name = name
		if p.Multi {
			p.Count = CountMany
		}
		p.Multi = false
		if len(p.Accepts) > 0 {
			p.Type, p.Accepts = typeOfKinds(p.Accepts), nil
		}
		return p, true
	}
	for _, p := range t.IO.Outputs {
		if name == "" || p.Name == name {
			return p, true
		}
	}
	return Port{}, false
}
