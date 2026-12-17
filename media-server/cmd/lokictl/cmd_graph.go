package main

import (
	"flag"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
)

// The `graph` commands author a workflow graph step by step: a saved workflow
// is fetched, changed and saved back (the server checks every connection:
// types, one file versus a list, a drop-down's choices), so a wrong step
// fails right there with the reason. Nodes are named by id; a connection end
// is `node` or `node.port`.

// graphSources are the node types that are not tasks.
var graphSources = map[string]bool{"input": true, "text": true, "query": true, "filter": true, "pick": true, "preview": true}

// savedGraph is a workflow as GET /workflows/{id} returns it.
type savedGraph struct {
	ID     string         `json:"id"`
	Name   string         `json:"name"`
	Format string         `json:"format"`
	Graph  map[string]any `json:"graph"`
}

func (g *savedGraph) nodes() []map[string]any {
	raw, _ := g.Graph["nodes"].([]any)
	out := make([]map[string]any, 0, len(raw))
	for _, n := range raw {
		if m, ok := n.(map[string]any); ok {
			out = append(out, m)
		}
	}
	return out
}

func (g *savedGraph) edges() []map[string]any {
	raw, _ := g.Graph["edges"].([]any)
	out := make([]map[string]any, 0, len(raw))
	for _, e := range raw {
		if m, ok := e.(map[string]any); ok {
			out = append(out, m)
		}
	}
	return out
}

func (g *savedGraph) setNodes(nodes []map[string]any) {
	list := make([]any, len(nodes))
	for i, n := range nodes {
		list[i] = n
	}
	g.Graph["nodes"] = list
}

func (g *savedGraph) setEdges(edges []map[string]any) {
	list := make([]any, len(edges))
	for i, e := range edges {
		list[i] = e
	}
	g.Graph["edges"] = list
}

func (g *savedGraph) node(id string) map[string]any {
	for _, n := range g.nodes() {
		if n["id"] == id {
			return n
		}
	}
	return nil
}

func loadGraph(a *App, id string) (*savedGraph, error) {
	var g savedGraph
	if err := a.Client.DoJSON("GET", "/workflows/"+id, nil, &g); err != nil {
		return nil, oldServerHint(err)
	}
	if g.Graph == nil {
		g.Graph = map[string]any{}
	}
	if g.Graph["version"] == nil {
		g.Graph["version"] = 2
	}
	return &g, nil
}

func saveGraph(a *App, g *savedGraph) error {
	var out any
	return oldServerHint(a.Client.DoJSON("PUT", "/workflows/"+g.ID, map[string]any{"name": g.Name, "graph": g.Graph}, &out))
}

// taskSchemas fetches the tasks with everything GET /tasks says of them.
func taskSchemas(a *App) (map[string]map[string]any, error) {
	var out struct {
		Tasks []map[string]any `json:"tasks"`
	}
	if err := a.Client.DoJSON("GET", "/tasks", nil, &out); err != nil {
		return nil, err
	}
	byID := map[string]map[string]any{}
	for _, t := range out.Tasks {
		if id, _ := t["id"].(string); id != "" {
			byID[id] = t
		}
	}
	return byID, nil
}

// optionValue reads NAME=VALUE for a task's option into the value the graph
// stores: a number for a number, true/false for a switch, text otherwise. An
// unknown option, or a value that is not one of a drop-down's choices, is an
// error that names what would have been right.
func optionValue(task map[string]any, name, value string) (any, error) {
	opts, _ := task["options"].([]any)
	var names []string
	for _, o := range opts {
		opt, _ := o.(map[string]any)
		n, _ := opt["name"].(string)
		names = append(names, n)
		if n != name {
			continue
		}
		switch opt["type"] {
		case "number":
			f, err := strconv.ParseFloat(strings.TrimSpace(value), 64)
			if err != nil {
				return nil, fmt.Errorf("%s is a number, got %q", name, value)
			}
			return f, nil
		case "bool":
			switch strings.ToLower(strings.TrimSpace(value)) {
			case "true", "1", "yes", "on":
				return true, nil
			case "false", "0", "no", "off":
				return false, nil
			}
			return nil, fmt.Errorf("%s is a switch (true or false), got %q", name, value)
		case "enum":
			choices, _ := opt["choices"].([]any)
			var list []string
			for _, c := range choices {
				s, _ := c.(string)
				list = append(list, s)
				if s == value {
					return value, nil
				}
			}
			return nil, fmt.Errorf("%s is one of %s, got %q", name, strings.Join(list, ", "), value)
		}
		return value, nil
	}
	sort.Strings(names)
	return nil, fmt.Errorf("%v has no option %q (it has: %s)", task["id"], name, strings.Join(names, ", "))
}

// repeated collects a flag given several times.
type repeated []string

func (r *repeated) String() string     { return strings.Join(*r, ",") }
func (r *repeated) Set(v string) error { *r = append(*r, v); return nil }

// nodeFlags are the settings `graph add` and `graph set` share.
type nodeFlags struct {
	set, unset                   repeated
	label, value, kind, save, at string
	many, kinds, exts, index     string
}

func (f *nodeFlags) register(fs *flag.FlagSet) {
	fs.Var(&f.set, "set", "NAME=VALUE: an option of a task node (repeatable)")
	fs.Var(&f.unset, "unset", "NAME: put an option of a task node back to its default (repeatable)")
	fs.StringVar(&f.label, "label", "", "an input node's name (what a run asks for)")
	fs.StringVar(&f.value, "value", "", "a text node's text, a query node's search, an input node's paths (one per line)")
	fs.StringVar(&f.kind, "kind", "", "an input node's kind: image, video, audio, file, folder, or media for any media")
	fs.StringVar(&f.many, "many", "", "true / false: whether an input node holds a list or one file")
	fs.StringVar(&f.kinds, "kinds", "", "a filter node's kinds, comma separated: image,video,audio")
	fs.StringVar(&f.exts, "exts", "", "a filter node's extensions, comma separated: mp4,png")
	fs.StringVar(&f.index, "index", "", "a pick node's file: 1 the first, -1 the last")
	fs.StringVar(&f.save, "save", "", "a task node's result: keep, temp, or auto")
	fs.StringVar(&f.at, "at", "", "X,Y: the node's place on the editor canvas")
}

// given reports which flags were on the command line.
func given(fs *flag.FlagSet) map[string]bool {
	out := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { out[f.Name] = true })
	return out
}

func splitList(s string) []any {
	var out []any
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(p), ".")); p != "" {
			out = append(out, strings.ToLower(p))
		}
	}
	return out
}

// apply writes the given flags into a node.
func (f *nodeFlags) apply(node map[string]any, has map[string]bool, tasks map[string]map[string]any) error {
	typ, _ := node["type"].(string)
	wrong := func(flagName, forType string) error {
		return fmt.Errorf("--%s is for %s nodes; %v is a %s node", flagName, forType, node["id"], typ)
	}
	if len(f.set)+len(f.unset) > 0 {
		if typ != "task" {
			return wrong("set", "task")
		}
		cmd, _ := node["command"].(string)
		task := tasks[cmd]
		if task == nil {
			return fmt.Errorf("the server has no task %q", cmd)
		}
		opts, _ := node["options"].(map[string]any)
		if opts == nil {
			opts = map[string]any{}
		}
		for _, kv := range f.set {
			name, value, ok := strings.Cut(kv, "=")
			if !ok || strings.TrimSpace(name) == "" {
				return fmt.Errorf("--set takes NAME=VALUE, got %q", kv)
			}
			v, err := optionValue(task, strings.TrimSpace(name), value)
			if err != nil {
				return err
			}
			opts[strings.TrimSpace(name)] = v
		}
		for _, name := range f.unset {
			delete(opts, strings.TrimSpace(name))
		}
		node["options"] = opts
	}
	if has["save"] {
		if typ != "task" {
			return wrong("save", "task")
		}
		switch f.save {
		case "keep", "temp":
			node["save"] = f.save
		case "", "auto":
			delete(node, "save")
		default:
			return fmt.Errorf("--save is keep, temp or auto, got %q", f.save)
		}
	}
	if has["label"] {
		if typ != "input" {
			return wrong("label", "input")
		}
		node["label"] = f.label
	}
	if has["value"] {
		if typ != "input" && typ != "text" && typ != "query" {
			return wrong("value", "input, text and query")
		}
		node["value"] = f.value
	}
	if has["kind"] {
		if typ != "input" {
			return wrong("kind", "input")
		}
		switch f.kind {
		case "image", "video", "audio", "file", "folder":
			node["kind"] = f.kind
		case "", "media", "any":
			delete(node, "kind")
		default:
			return fmt.Errorf("--kind is image, video, audio, file, folder or media, got %q", f.kind)
		}
	}
	if has["many"] {
		if typ != "input" {
			return wrong("many", "input")
		}
		b, err := strconv.ParseBool(f.many)
		if err != nil {
			return fmt.Errorf("--many is true or false, got %q", f.many)
		}
		node["many"] = b
	}
	if has["kinds"] || has["exts"] {
		if typ != "filter" {
			return wrong("kinds / --exts", "filter")
		}
		if has["kinds"] {
			node["kinds"] = splitList(f.kinds)
		}
		if has["exts"] {
			node["exts"] = splitList(f.exts)
		}
	}
	if has["index"] {
		if typ != "pick" {
			return wrong("index", "pick")
		}
		n, err := strconv.Atoi(strings.TrimSpace(f.index))
		if err != nil || n == 0 {
			return fmt.Errorf("--index is 1 for the first file, -1 for the last, got %q", f.index)
		}
		node["index"] = n
	}
	if has["at"] {
		xs, ys, ok := strings.Cut(f.at, ",")
		x, errX := strconv.ParseFloat(strings.TrimSpace(xs), 64)
		y, errY := strconv.ParseFloat(strings.TrimSpace(ys), 64)
		if !ok || errX != nil || errY != nil {
			return fmt.Errorf("--at takes X,Y, got %q", f.at)
		}
		node["x"], node["y"] = x, y
	}
	return nil
}

// newNodeID is a readable id nothing in the graph has yet: the command or
// type, numbered from the second one on.
func newNodeID(g *savedGraph, base string) string {
	base = strings.Trim(strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			return r
		}
		return '-'
	}, strings.ToLower(base)), "-")
	if base == "" {
		base = "node"
	}
	if g.node(base) == nil {
		return base
	}
	for i := 2; ; i++ {
		if id := fmt.Sprintf("%s-%d", base, i); g.node(id) == nil {
			return id
		}
	}
}

// splitEnd reads a connection end: `node` or `node.port`.
func splitEnd(s string) (node, port string) {
	node, port, _ = strings.Cut(s, ".")
	return strings.TrimSpace(node), strings.TrimSpace(port)
}

// layoutGraph places the nodes left to right by how far down the wiring they
// are, stacked in each column in the order they were added.
func layoutGraph(g *savedGraph) {
	nodes := g.nodes()
	depth := map[string]int{}
	for i := 0; i <= len(nodes); i++ { // (longest path; a loop cannot be saved, the bound is a guard)
		changed := false
		for _, e := range g.edges() {
			from, _ := e["from"].(string)
			to, _ := e["to"].(string)
			if depth[to] < depth[from]+1 {
				depth[to], changed = depth[from]+1, true
			}
		}
		if !changed {
			break
		}
	}
	next := map[int]float64{}
	for _, n := range nodes {
		id, _ := n["id"].(string)
		d := depth[id]
		height := 250.0
		switch n["type"] {
		case "task":
			// (a rough height: the editor shows the first few options)
			opts, _ := n["options"].(map[string]any)
			height = 300 + 34*float64(len(opts))
			if height > 560 {
				height = 560
			}
		case "text":
			height = 190
		case "pick":
			height = 170
		case "filter":
			height = 330
		}
		n["x"], n["y"] = float64(60+d*360), 60+next[d]
		next[d] += height
	}
	g.setNodes(nodes)
}

func init() {
	register(command{group: "graph", name: "new", args: "--name N",
		summary: "Start an empty workflow graph to build with the graph commands (POST /workflows/create)", run: cmdGraphNew})
	register(command{group: "graph", name: "show", args: "<workflow>",
		summary: "Outline a workflow graph: its nodes with what is set on them, and its connections", run: cmdGraphShow})
	register(command{group: "graph", name: "add", args: "<workflow> <task|input|text|query|filter|pick|preview> [--id ID] [--set NAME=VALUE]... [--label L] [--value V] [--kind K] [--many B] [--kinds K,..] [--exts E,..] [--index N] [--save S] [--at X,Y]",
		summary: "Add a node: a task by its id, or a source node; prints the node's id", run: cmdGraphAdd})
	register(command{group: "graph", name: "set", args: "<workflow> <node> [--set NAME=VALUE]... [--unset NAME]... [--label L] [--value V] [--kind K] [--many B] [--kinds K,..] [--exts E,..] [--index N] [--save S] [--at X,Y]",
		summary: "Change a node's settings", run: cmdGraphSet})
	register(command{group: "graph", name: "rm", args: "<workflow> <node>...",
		summary: "Remove nodes and their connections", run: cmdGraphRm})
	register(command{group: "graph", name: "connect", args: "<workflow> <from>[.port] <to>[.port]",
		summary: "Connect an output to an input (ports default to the first output and the main input)", run: cmdGraphConnect})
	register(command{group: "graph", name: "disconnect", args: "<workflow> <from>[.port] <to>[.port]",
		summary: "Remove a connection", run: cmdGraphDisconnect})
	register(command{group: "graph", name: "layout", args: "<workflow>",
		summary: "Arrange the nodes left to right along the wiring", run: cmdGraphLayout})
	register(command{group: "graph", name: "check", args: "<workflow> [--input S] [--set NAME=PATH]...",
		summary: "Show the jobs a run would queue, without running anything (POST /workflows/{id}/run?dry=1)", run: cmdGraphCheck})
	register(command{group: "graph", name: "url", args: "<workflow>",
		summary: "Print the address that opens the workflow in the node editor", run: cmdGraphURL})
}

func cmdGraphNew(a *App, args []string) int {
	fs := flag.NewFlagSet("graph new", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	name := fs.String("name", "", "workflow name (required)")
	if err := fs.Parse(args); err != nil || *name == "" {
		return a.Usage(fs, "usage: lokictl graph new --name N")
	}
	var out map[string]any
	body := map[string]any{"name": *name, "graph": map[string]any{"version": 2, "nodes": []any{}, "edges": []any{}}}
	if err := a.Client.DoJSON("POST", "/workflows/create", body, &out); err != nil {
		return a.Fail(oldServerHint(err))
	}
	return a.PrintJSON(map[string]any{"id": out["id"], "name": out["name"]})
}

// graphOutline is the readable shape of a graph: what an author needs to see
// to take the next step.
func graphOutline(g *savedGraph) map[string]any {
	var nodes []map[string]any
	for _, n := range g.nodes() {
		o := map[string]any{"id": n["id"]}
		if n["type"] == "task" {
			o["task"] = n["command"]
			if opts, _ := n["options"].(map[string]any); len(opts) > 0 {
				o["options"] = opts
			}
			if n["save"] != nil {
				o["save"] = n["save"]
			}
		} else {
			o["type"] = n["type"]
			for _, k := range []string{"label", "kind", "many", "value", "kinds", "exts", "index"} {
				if v, ok := n[k]; ok && v != nil && v != "" {
					o[k] = v
				}
			}
		}
		nodes = append(nodes, o)
	}
	var edges []string
	for _, e := range g.edges() {
		end := func(node, port any, def string) string {
			p, _ := port.(string)
			if p == "" || p == def {
				return fmt.Sprint(node)
			}
			return fmt.Sprintf("%v.%s", node, p)
		}
		edges = append(edges, end(e["from"], e["fromPort"], "output")+" -> "+end(e["to"], e["toPort"], "input"))
	}
	return map[string]any{"id": g.ID, "name": g.Name, "nodes": nodes, "connections": edges}
}

func cmdGraphShow(a *App, args []string) int {
	if len(args) != 1 {
		return a.Usage(nil, "usage: lokictl graph show <workflow>")
	}
	g, err := loadGraph(a, args[0])
	if err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(graphOutline(g))
}

func cmdGraphAdd(a *App, args []string) int {
	const usage = "usage: lokictl graph add <workflow> <task|input|text|query|filter|pick|preview> [--id ID] [--set NAME=VALUE]... (see lokictl task show <task> for a task's ports and options)"
	if len(args) < 2 || strings.HasPrefix(args[0], "-") || strings.HasPrefix(args[1], "-") {
		return a.Usage(nil, usage)
	}
	fs := flag.NewFlagSet("graph add", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	id := fs.String("id", "", "the node's id (default: the task or type, numbered when taken)")
	var nf nodeFlags
	nf.register(fs)
	if err := fs.Parse(args[2:]); err != nil {
		return a.Usage(fs, err.Error())
	}
	what := args[1]
	g, err := loadGraph(a, args[0])
	if err != nil {
		return a.Fail(err)
	}
	tasks, err := taskSchemas(a)
	if err != nil {
		return a.Fail(err)
	}
	node := map[string]any{}
	if graphSources[what] {
		node["type"] = what
		switch what {
		case "input":
			node["many"] = false
		case "pick":
			node["index"] = 1
		}
	} else {
		if tasks[what] == nil {
			return a.Fail(fmt.Errorf("%q is neither a task (lokictl task list) nor one of input, text, query, filter, pick, preview", what))
		}
		node["type"], node["command"] = "task", what
	}
	if *id != "" {
		if strings.ContainsAny(*id, ". \t") {
			return a.Fail(fmt.Errorf("a node id cannot contain a dot or a space (%q)", *id))
		}
		if g.node(*id) != nil {
			return a.Fail(fmt.Errorf("the graph already has a node %q", *id))
		}
		node["id"] = *id
	} else {
		node["id"] = newNodeID(g, what)
	}
	// to the right of what is there, until `graph layout` arranges it
	maxX := -300.0
	for _, n := range g.nodes() {
		if x, ok := n["x"].(float64); ok && x > maxX {
			maxX = x
		}
	}
	node["x"], node["y"] = maxX+360, 60.0
	if err := nf.apply(node, given(fs), tasks); err != nil {
		return a.Fail(err)
	}
	g.setNodes(append(g.nodes(), node))
	if err := saveGraph(a, g); err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(map[string]any{"node": node["id"]})
}

func cmdGraphSet(a *App, args []string) int {
	if len(args) < 2 || strings.HasPrefix(args[0], "-") || strings.HasPrefix(args[1], "-") {
		return a.Usage(nil, "usage: lokictl graph set <workflow> <node> [--set NAME=VALUE]... [--unset NAME]... [--value V] ...")
	}
	fs := flag.NewFlagSet("graph set", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var nf nodeFlags
	nf.register(fs)
	if err := fs.Parse(args[2:]); err != nil {
		return a.Usage(fs, err.Error())
	}
	has := given(fs)
	if len(has) == 0 {
		return a.Usage(fs, "nothing to change: give --set NAME=VALUE or another setting")
	}
	g, err := loadGraph(a, args[0])
	if err != nil {
		return a.Fail(err)
	}
	node := g.node(args[1])
	if node == nil {
		return a.Fail(fmt.Errorf("the graph has no node %q (lokictl graph show %s)", args[1], args[0]))
	}
	tasks, err := taskSchemas(a)
	if err != nil {
		return a.Fail(err)
	}
	if err := nf.apply(node, has, tasks); err != nil {
		return a.Fail(err)
	}
	if err := saveGraph(a, g); err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(map[string]any{"node": node["id"], "ok": true})
}

func cmdGraphRm(a *App, args []string) int {
	if len(args) < 2 {
		return a.Usage(nil, "usage: lokictl graph rm <workflow> <node>...")
	}
	g, err := loadGraph(a, args[0])
	if err != nil {
		return a.Fail(err)
	}
	gone := map[string]bool{}
	for _, id := range args[1:] {
		if g.node(id) == nil {
			return a.Fail(fmt.Errorf("the graph has no node %q", id))
		}
		gone[id] = true
	}
	var nodes, edges []map[string]any
	for _, n := range g.nodes() {
		if id, _ := n["id"].(string); !gone[id] {
			nodes = append(nodes, n)
		}
	}
	for _, e := range g.edges() {
		from, _ := e["from"].(string)
		to, _ := e["to"].(string)
		if !gone[from] && !gone[to] {
			edges = append(edges, e)
		}
	}
	g.setNodes(nodes)
	g.setEdges(edges)
	if err := saveGraph(a, g); err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(map[string]any{"removed": args[1:], "ok": true})
}

// edgeEnds resolves the two ends of a connection named on the command line.
func edgeEnds(g *savedGraph, fromArg, toArg string) (from, fromPort, to, toPort string, err error) {
	from, fromPort = splitEnd(fromArg)
	to, toPort = splitEnd(toArg)
	for _, id := range []string{from, to} {
		if g.node(id) == nil {
			return "", "", "", "", fmt.Errorf("the graph has no node %q", id)
		}
	}
	if toPort == "" {
		toPort = "input"
	}
	if fromPort == "" {
		// an "after" wire carries nothing: it leaves the task's "run next" (done)
		fromPort = "output"
		if toPort == "after" {
			fromPort = "done"
		}
	}
	return from, fromPort, to, toPort, nil
}

func cmdGraphConnect(a *App, args []string) int {
	if len(args) != 3 {
		return a.Usage(nil, "usage: lokictl graph connect <workflow> <from>[.port] <to>[.port]   (an option's value as an output is opt:NAME, e.g. video.opt:duration)")
	}
	g, err := loadGraph(a, args[0])
	if err != nil {
		return a.Fail(err)
	}
	from, fromPort, to, toPort, err := edgeEnds(g, args[1], args[2])
	if err != nil {
		return a.Fail(err)
	}
	for _, e := range g.edges() {
		if e["from"] == from && e["fromPort"] == fromPort && e["to"] == to && e["toPort"] == toPort {
			return a.PrintJSON(map[string]any{"connected": from + "." + fromPort + " -> " + to + "." + toPort, "ok": true})
		}
	}
	g.setEdges(append(g.edges(), map[string]any{"from": from, "fromPort": fromPort, "to": to, "toPort": toPort}))
	// (the server refuses a connection that does not fit, saying why)
	if err := saveGraph(a, g); err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(map[string]any{"connected": from + "." + fromPort + " -> " + to + "." + toPort, "ok": true})
}

func cmdGraphDisconnect(a *App, args []string) int {
	if len(args) != 3 {
		return a.Usage(nil, "usage: lokictl graph disconnect <workflow> <from>[.port] <to>[.port]")
	}
	g, err := loadGraph(a, args[0])
	if err != nil {
		return a.Fail(err)
	}
	from, fromPort, to, toPort, err := edgeEnds(g, args[1], args[2])
	if err != nil {
		return a.Fail(err)
	}
	_, fromGiven := splitEnd(args[1])
	_, toGiven := splitEnd(args[2])
	var kept []map[string]any
	removed := 0
	for _, e := range g.edges() {
		fp, _ := e["fromPort"].(string)
		tp, _ := e["toPort"].(string)
		// an end named without a port matches any connection between the two nodes
		if e["from"] == from && e["to"] == to && (fromGiven == "" || fp == fromPort) && (toGiven == "" || tp == toPort) {
			removed++
			continue
		}
		kept = append(kept, e)
	}
	if removed == 0 {
		return a.Fail(fmt.Errorf("there is no such connection (lokictl graph show %s)", args[0]))
	}
	g.setEdges(kept)
	if err := saveGraph(a, g); err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(map[string]any{"removed": removed, "ok": true})
}

func cmdGraphLayout(a *App, args []string) int {
	if len(args) != 1 {
		return a.Usage(nil, "usage: lokictl graph layout <workflow>")
	}
	g, err := loadGraph(a, args[0])
	if err != nil {
		return a.Fail(err)
	}
	layoutGraph(g)
	if err := saveGraph(a, g); err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(map[string]any{"ok": true, "nodes": len(g.nodes())})
}

// cmdGraphCheck is a dry run: the server compiles the graph exactly as a run
// would and answers with the jobs, each with its arguments and where its
// inputs come from. Anything that would stop a run (a value that is not one
// of a drop-down's choices, an input that needs files) is the error.
func cmdGraphCheck(a *App, args []string) int {
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return a.Usage(nil, "usage: lokictl graph check <workflow> [--input S] [--set NAME=PATH]...")
	}
	fs := flag.NewFlagSet("graph check", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	input := fs.String("input", "", "files for every media input that has none of its own")
	inputs := inputFlags{}
	fs.Var(inputs, "set", "NAME=PATH: the files of one media input (repeatable)")
	if err := fs.Parse(args[1:]); err != nil {
		return a.Usage(fs, err.Error())
	}
	body := map[string]any{"input": *input}
	if len(inputs) > 0 {
		body["inputs"] = inputs
	}
	var out any
	if err := a.Client.DoJSON("POST", "/workflows/"+args[0]+"/run?dry=1", body, &out); err != nil {
		return a.Fail(oldServerHint(err))
	}
	return a.PrintJSON(out)
}

func cmdGraphURL(a *App, args []string) int {
	if len(args) != 1 {
		return a.Usage(nil, "usage: lokictl graph url <workflow>")
	}
	g, err := loadGraph(a, args[0])
	if err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(map[string]any{"id": g.ID, "name": g.Name, "url": strings.TrimRight(a.Client.Base, "/") + "/editor?id=" + g.ID})
}
