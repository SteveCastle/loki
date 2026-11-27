package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

// readDAG loads a workflow DAG from a file (or stdin with "-"), accepting a
// bare JSON array or an object wrapping it as {"dag":[...]} / {"tasks":[...]}.
func readDAG(pathOrDash string, stdin io.Reader) ([]map[string]any, error) {
	var b []byte
	var err error
	if pathOrDash == "-" {
		b, err = io.ReadAll(stdin)
	} else {
		b, err = os.ReadFile(pathOrDash)
	}
	if err != nil {
		return nil, err
	}
	var arr []map[string]any
	if json.Unmarshal(b, &arr) == nil {
		return arr, nil
	}
	var wrapped struct {
		DAG   []map[string]any `json:"dag"`
		Tasks []map[string]any `json:"tasks"`
	}
	if err := json.Unmarshal(b, &wrapped); err != nil {
		return nil, fmt.Errorf("DAG must be a JSON array of tasks (or {\"dag\":[...]}): %w", err)
	}
	if len(wrapped.DAG) > 0 {
		return wrapped.DAG, nil
	}
	if len(wrapped.Tasks) > 0 {
		return wrapped.Tasks, nil
	}
	return nil, fmt.Errorf("no tasks found in DAG input")
}

// readWorkflow loads a workflow from a file (or stdin with "-") in either
// format: a graph (an object with "nodes" and "edges", as the node editor
// saves it and GET /workflows/{id} returns it under "graph"; also accepted
// wrapped as {"graph":{...}}), or the old task list readDAG takes. Exactly
// one of graph and dag is returned.
func readWorkflow(pathOrDash string, stdin io.Reader) (graph map[string]any, dag []map[string]any, err error) {
	var b []byte
	if pathOrDash == "-" {
		b, err = io.ReadAll(stdin)
	} else {
		b, err = os.ReadFile(pathOrDash)
	}
	if err != nil {
		return nil, nil, err
	}
	var obj map[string]any
	if json.Unmarshal(b, &obj) == nil {
		// (a workflow still in the old format is returned with its task list
		// and a converted graph: its task list is what it is)
		if g, ok := obj["graph"].(map[string]any); ok && g["nodes"] != nil && obj["format"] != "dag" {
			return g, nil, nil
		}
		if obj["nodes"] != nil {
			return obj, nil, nil
		}
	}
	dag, err = readDAG("-", strings.NewReader(string(b)))
	return nil, dag, err
}

// workflowBody is the create/update/run-adhoc request for either format.
func workflowBody(graph map[string]any, dag []map[string]any, dagKey string) map[string]any {
	if graph != nil {
		return map[string]any{"graph": graph}
	}
	return map[string]any{dagKey: dag}
}

// inputFlags collects repeated --set NAME=PATHS flags: the files of a
// graph's media inputs, by input name or node id.
type inputFlags map[string]string

func (f inputFlags) String() string { return "" }
func (f inputFlags) Set(v string) error {
	name, paths, ok := strings.Cut(v, "=")
	if !ok || strings.TrimSpace(name) == "" {
		return fmt.Errorf("want NAME=PATH (several paths separated by newlines), got %q", v)
	}
	if prev := f[name]; prev != "" {
		paths = prev + "\n" + paths
	}
	f[name] = paths
	return nil
}

// oldServerHint upgrades 404s on /workflows* with a version hint.
func oldServerHint(err error) error {
	var apiErr *APIError
	if errors.As(err, &apiErr) && apiErr.Status == http.StatusNotFound {
		apiErr.Hint = "saved-workflow routes need a current server build — rebuild media-server (npm run build:server)"
	}
	return err
}

// waitForJobs waits on several job ids; exit 0 only if all completed.
func waitForJobs(a *App, ids []string, timeout time.Duration) int {
	worst := 0
	results := make([]any, 0, len(ids))
	for _, id := range ids {
		job, code := waitForJob(a, id, timeout)
		if code > worst {
			worst = code
		}
		if job != nil {
			results = append(results, job)
		}
	}
	if pc := a.PrintJSON(results); worst == 0 && pc != 0 {
		return pc
	}
	return worst
}

func init() {
	register(command{group: "workflow", name: "list",
		summary: "List saved workflows (GET /workflows)",
		run: func(a *App, args []string) int {
			var out any
			if err := a.Client.DoJSON("GET", "/workflows", nil, &out); err != nil {
				return a.Fail(oldServerHint(err))
			}
			return a.PrintJSON(out)
		}})
	register(command{group: "workflow", name: "get", args: "<id>",
		summary: "Show a saved workflow (GET /workflows/{id})",
		run: func(a *App, args []string) int {
			if len(args) != 1 {
				return a.Usage(nil, "usage: lokictl workflow get <id>")
			}
			var out any
			if err := a.Client.DoJSON("GET", "/workflows/"+args[0], nil, &out); err != nil {
				return a.Fail(oldServerHint(err))
			}
			return a.PrintJSON(out)
		}})
	register(command{group: "workflow", name: "create", args: "--name N --dag FILE|-",
		summary: "Save a workflow (POST /workflows/create)", run: cmdWorkflowCreate})
	register(command{group: "workflow", name: "update", args: "<id> [--name N] [--dag FILE|-]",
		summary: "Update a saved workflow (PUT /workflows/{id})", run: cmdWorkflowUpdate})
	register(command{group: "workflow", name: "delete", args: "<id> --yes",
		summary: "Delete a saved workflow (DELETE /workflows/{id})", run: cmdWorkflowDelete})
	register(command{group: "workflow", name: "run", args: "<id> [--input S] [--set NAME=PATH]... [--wait] [--timeout D]",
		summary: "Run a saved workflow (POST /workflows/{id}/run)", run: cmdWorkflowRun})
	register(command{group: "workflow", name: "run-adhoc", args: "--dag FILE|- [--input S] [--set NAME=PATH]... [--wait] [--timeout D]",
		summary: "Run a one-off DAG without saving it (POST /workflow)", run: cmdWorkflowRunAdhoc})
}

func cmdWorkflowCreate(a *App, args []string) int {
	fs := flag.NewFlagSet("workflow create", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	name := fs.String("name", "", "workflow name (required)")
	dagPath := fs.String("dag", "", "workflow JSON file (a graph or a task list), or - for stdin (required)")
	if err := fs.Parse(args); err != nil {
		return a.Usage(fs, err.Error())
	}
	if *name == "" || *dagPath == "" {
		return a.Usage(fs, "usage: lokictl workflow create --name N --dag FILE|-")
	}
	graph, dag, err := readWorkflow(*dagPath, os.Stdin)
	if err != nil {
		return a.Fail(err)
	}
	body := workflowBody(graph, dag, "dag")
	body["name"] = *name
	var out any
	if err := a.Client.DoJSON("POST", "/workflows/create", body, &out); err != nil {
		return a.Fail(oldServerHint(err))
	}
	return a.PrintJSON(out)
}

func cmdWorkflowUpdate(a *App, args []string) int {
	fs := flag.NewFlagSet("workflow update", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	name := fs.String("name", "", "new name (keeps current if omitted)")
	dagPath := fs.String("dag", "", "new workflow JSON file (a graph or a task list), or - for stdin (keeps current if omitted)")
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return a.Usage(fs, "usage: lokictl workflow update <id> [--name N] [--dag FILE|-]")
	}
	id := args[0]
	if err := fs.Parse(args[1:]); err != nil {
		return a.Usage(fs, err.Error())
	}

	// Read-modify-write: fetch the current workflow, overlay the changes.
	var current struct {
		ID     string           `json:"id"`
		Name   string           `json:"name"`
		Format string           `json:"format"`
		Graph  map[string]any   `json:"graph"`
		DAG    []map[string]any `json:"dag"`
	}
	if err := a.Client.DoJSON("GET", "/workflows/"+id, nil, &current); err != nil {
		return a.Fail(oldServerHint(err))
	}
	if *name != "" {
		current.Name = *name
	}
	// a graph stays a graph; a workflow still in the old format keeps its task list
	graph, dag := current.Graph, current.DAG
	if current.Format != "graph" {
		graph = nil
	}
	if *dagPath != "" {
		g, d, err := readWorkflow(*dagPath, os.Stdin)
		if err != nil {
			return a.Fail(err)
		}
		graph, dag = g, d
	}
	body := workflowBody(graph, dag, "dag")
	body["name"] = current.Name
	var out any
	if err := a.Client.DoJSON("PUT", "/workflows/"+id, body, &out); err != nil {
		return a.Fail(oldServerHint(err))
	}
	return a.PrintJSON(out)
}

func cmdWorkflowDelete(a *App, args []string) int {
	var id string
	for _, arg := range args {
		if arg != "--yes" && arg != "-y" {
			id = arg
		}
	}
	if id == "" {
		return a.Usage(nil, "usage: lokictl workflow delete <id> --yes")
	}
	if !hasYesFlag(args) {
		return a.Usage(nil, fmt.Sprintf("this permanently deletes workflow %s — re-run with --yes to confirm", id))
	}
	if err := a.Client.DoJSON("DELETE", "/workflows/"+id, nil, nil); err != nil {
		return a.Fail(oldServerHint(err))
	}
	return a.PrintJSON(map[string]string{"status": "deleted", "id": id})
}

func cmdWorkflowRun(a *App, args []string) int {
	fs := flag.NewFlagSet("workflow run", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	input := fs.String("input", "", "files (one path per line) or a --query64 flag for every media input that has no files of its own")
	inputs := inputFlags{}
	fs.Var(inputs, "set", "NAME=PATH: the files of one media input, by its name or node id (repeatable)")
	wait := fs.Bool("wait", false, "wait for all spawned jobs to finish")
	timeout := fs.Duration("timeout", 0, "per-job wait timeout (0 = forever)")
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return a.Usage(fs, "usage: lokictl workflow run <id> [--input S] [--set NAME=PATH]... [--wait] [--timeout D]")
	}
	id := args[0]
	if err := fs.Parse(args[1:]); err != nil {
		return a.Usage(fs, err.Error())
	}
	var out struct {
		IDs []string `json:"ids"`
		// a graph's node id -> job id
		Nodes map[string]string `json:"nodes,omitempty"`
	}
	runBody := map[string]any{"input": *input}
	if len(inputs) > 0 {
		runBody["inputs"] = inputs
	}
	if err := a.Client.DoJSON("POST", "/workflows/"+id+"/run", runBody, &out); err != nil {
		return a.Fail(oldServerHint(err))
	}
	if !*wait {
		return a.PrintJSON(out)
	}
	return waitForJobs(a, out.IDs, *timeout)
}

func cmdWorkflowRunAdhoc(a *App, args []string) int {
	fs := flag.NewFlagSet("workflow run-adhoc", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	dagPath := fs.String("dag", "", "workflow JSON file (a graph or a task list), or - for stdin (required)")
	input := fs.String("input", "", "a graph's files for every media input that has none of its own")
	inputs := inputFlags{}
	fs.Var(inputs, "set", "NAME=PATH: the files of one of a graph's media inputs (repeatable)")
	wait := fs.Bool("wait", false, "wait for all spawned jobs to finish")
	timeout := fs.Duration("timeout", 0, "per-job wait timeout (0 = forever)")
	if err := fs.Parse(args); err != nil {
		return a.Usage(fs, err.Error())
	}
	if *dagPath == "" {
		return a.Usage(fs, "usage: lokictl workflow run-adhoc --dag FILE|- [--input S] [--set NAME=PATH]... [--wait] [--timeout D]")
	}
	graph, dag, err := readWorkflow(*dagPath, os.Stdin)
	if err != nil {
		return a.Fail(err)
	}
	body := workflowBody(graph, dag, "tasks")
	if graph != nil {
		body["input"] = *input
		if len(inputs) > 0 {
			body["inputs"] = inputs
		}
	}
	var out struct {
		IDs []string `json:"ids"`
		// a graph's node id -> job id
		Nodes map[string]string `json:"nodes,omitempty"`
	}
	if err := a.Client.DoJSON("POST", "/workflow", body, &out); err != nil {
		return a.Fail(err)
	}
	if !*wait {
		return a.PrintJSON(out)
	}
	return waitForJobs(a, out.IDs, *timeout)
}
