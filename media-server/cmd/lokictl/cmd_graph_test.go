package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// graphServer is a server holding one workflow: GET returns it, PUT replaces
// its graph (refusing one whose text contains "REFUSE", as the real server
// refuses a connection that does not fit), and /tasks lists two tasks.
func graphServer(t *testing.T) (*httptest.Server, *map[string]any) {
	t.Helper()
	graph := map[string]any{"version": 2, "nodes": []any{}, "edges": []any{}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/tasks":
			_, _ = w.Write([]byte(`{"tasks":[
				{"id":"reshoot","name":"Reshoot","category":"Generate","inputs":[{"name":"input","type":"media","multi":true}],"outputs":[{"name":"output","type":"video"}],
				 "options":[{"name":"duration","type":"number"},{"name":"model","type":"enum","choices":["h3","fast"]},{"name":"noaudio","type":"bool"},{"name":"prompt","type":"string"}]},
				{"id":"dream","name":"Dream","options":[{"name":"size","type":"string"}]}]}`))
		case r.URL.Path == "/workflows/create":
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"id":"wf1","name":"n"}`))
		case r.URL.Path == "/workflows/wf1/run":
			if r.URL.Query().Get("dry") != "1" {
				t.Error("graph check must be a dry run")
			}
			_, _ = w.Write([]byte(`{"jobs":[{"node":"video","command":"reshoot"}]}`))
		case r.URL.Path == "/workflows/wf1" && r.Method == http.MethodGet:
			_ = json.NewEncoder(w).Encode(map[string]any{"id": "wf1", "name": "n", "format": "graph", "graph": graph})
		case r.URL.Path == "/workflows/wf1" && r.Method == http.MethodPut:
			b, _ := io.ReadAll(r.Body)
			if strings.Contains(string(b), "REFUSE") {
				http.Error(w, "cannot connect dream (image) to reshoot.soundtrack (audio / video)", http.StatusBadRequest)
				return
			}
			var body struct {
				Graph map[string]any `json:"graph"`
			}
			_ = json.Unmarshal(b, &body)
			graph = body.Graph
			_, _ = w.Write([]byte(`{"id":"wf1"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, &graph
}

func TestGraphCommands(t *testing.T) {
	srv, graph := graphServer(t)
	run := func(fn func(*App, []string) int, args ...string) (int, string, string) {
		a, out, errOut := appForServer(srv.URL)
		code := fn(a, args)
		return code, out.String(), errOut.String()
	}
	must := func(fn func(*App, []string) int, args ...string) string {
		t.Helper()
		code, out, errOut := run(fn, args...)
		if code != 0 {
			t.Fatalf("%v: exit %d: %s", args, code, errOut)
		}
		return out
	}
	node := func(id string) map[string]any {
		for _, n := range (*graph)["nodes"].([]any) {
			if m := n.(map[string]any); m["id"] == id {
				return m
			}
		}
		return nil
	}

	if out := must(cmdGraphNew, "--name", "n"); !strings.Contains(out, `"wf1"`) {
		t.Errorf("new = %s", out)
	}
	// nodes get readable ids, numbered when taken; options are typed by the task
	if out := must(cmdGraphAdd, "wf1", "dream", "--set", "size=1344x768"); !strings.Contains(out, `"dream"`) {
		t.Errorf("add dream = %s", out)
	}
	must(cmdGraphAdd, "wf1", "reshoot", "--id", "video", "--set", "duration=5", "--set", "model=fast", "--set", "noaudio=yes", "--save", "keep")
	must(cmdGraphAdd, "wf1", "text", "--value", "she orders a drink")
	if out := must(cmdGraphAdd, "wf1", "text"); !strings.Contains(out, `"text-2"`) {
		t.Errorf("second text node = %s", out)
	}
	must(cmdGraphAdd, "wf1", "input", "--label", "Photo", "--kind", "image", "--many", "true")
	v := node("video")
	opts := v["options"].(map[string]any)
	if opts["duration"] != 5.0 || opts["model"] != "fast" || opts["noaudio"] != true || v["save"] != "keep" || v["command"] != "reshoot" {
		t.Errorf("video node = %+v", v)
	}
	if in := node("input"); in["label"] != "Photo" || in["kind"] != "image" || in["many"] != true {
		t.Errorf("input node = %+v", in)
	}
	if node("text")["value"] != "she orders a drink" || node("dream")["options"].(map[string]any)["size"] != "1344x768" {
		t.Errorf("nodes = %+v", (*graph)["nodes"])
	}

	// a wrong step says what would have been right, and changes nothing
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"wf1", "video", "--set", "model=turbo"}, "one of h3, fast"},
		{[]string{"wf1", "video", "--set", "lenght=5"}, "it has: duration, model, noaudio, prompt"},
		{[]string{"wf1", "video", "--set", "duration=long"}, "is a number"},
		{[]string{"wf1", "text", "--set", "duration=5"}, "for task nodes"},
		{[]string{"wf1", "video", "--value", "x"}, "for input, text and query nodes"},
		{[]string{"wf1", "nobody", "--set", "duration=5"}, "no node"},
	} {
		if code, _, errOut := run(cmdGraphSet, c.args...); code == 0 || !strings.Contains(errOut, c.want) {
			t.Errorf("%v: exit %d, error %q, want it to say %q", c.args, code, errOut, c.want)
		}
	}
	if code, _, errOut := run(cmdGraphAdd, "wf1", "no-such-task"); code == 0 || !strings.Contains(errOut, "neither a task") {
		t.Errorf("unknown task: %d %q", code, errOut)
	}
	if code, _, errOut := run(cmdGraphAdd, "wf1", "dream", "--id", "video"); code == 0 || !strings.Contains(errOut, "already has") {
		t.Errorf("duplicate id: %d %q", code, errOut)
	}

	// connections: ports default to the file output and the main input
	must(cmdGraphConnect, "wf1", "dream", "video")
	must(cmdGraphConnect, "wf1", "text", "video.prompt")
	must(cmdGraphConnect, "wf1", "text", "video.prompt") // again: still one
	edges := (*graph)["edges"].([]any)
	if len(edges) != 2 {
		t.Fatalf("edges = %+v", edges)
	}
	if e := edges[0].(map[string]any); e["from"] != "dream" || e["fromPort"] != "output" || e["to"] != "video" || e["toPort"] != "input" {
		t.Errorf("first edge = %+v", e)
	}
	// what the server refuses is reported with its reason, and not kept
	if code, _, errOut := run(cmdGraphAdd, "wf1", "text", "--id", "REFUSE"); code == 0 || !strings.Contains(errOut, "cannot connect dream (image)") {
		t.Errorf("a refused save: %d %q", code, errOut)
	}
	if node("REFUSE") != nil {
		t.Error("a refused change was kept")
	}

	out := must(cmdGraphShow, "wf1")
	for _, want := range []string{`"dream -> video"`, `"text -> video.prompt"`, `"task": "reshoot"`, `"duration": 5`} {
		if !strings.Contains(out, want) {
			t.Errorf("show lacks %s:\n%s", want, out)
		}
	}

	// layout: left to right along the wiring
	must(cmdGraphLayout, "wf1")
	if dx, vx := node("dream")["x"].(float64), node("video")["x"].(float64); vx <= dx {
		t.Errorf("layout: dream at %v, video at %v", dx, vx)
	}
	// unset, disconnect, remove
	must(cmdGraphSet, "wf1", "video", "--unset", "noaudio", "--save", "auto")
	if v := node("video"); v["save"] != nil || v["options"].(map[string]any)["noaudio"] != nil {
		t.Errorf("after unset: %+v", v)
	}
	must(cmdGraphDisconnect, "wf1", "text", "video")
	if n := len((*graph)["edges"].([]any)); n != 1 {
		t.Errorf("after disconnect: %d edges", n)
	}
	if code, _, _ := run(cmdGraphDisconnect, "wf1", "text", "video"); code == 0 {
		t.Error("disconnecting nothing succeeded")
	}
	must(cmdGraphRm, "wf1", "dream")
	if node("dream") != nil || len((*graph)["edges"].([]any)) != 0 {
		t.Errorf("after rm: %+v", *graph)
	}
	if out := must(cmdGraphCheck, "wf1", "--set", "Photo=C:/a.jpg"); !strings.Contains(out, `"reshoot"`) {
		t.Errorf("check = %s", out)
	}
	if out := must(cmdGraphURL, "wf1"); !strings.Contains(out, "/editor?id=wf1") {
		t.Errorf("url = %s", out)
	}
}

// A wire into "after" only orders two tasks: with no source port given it
// leaves the source's "on complete" (done), as the editor draws it, rather
// than its file output (which a task such as cleanup does not have).
func TestEdgeEndsAfterDefaultsToDone(t *testing.T) {
	g := &savedGraph{Graph: map[string]any{"nodes": []any{
		map[string]any{"id": "clean", "type": "task", "command": "cleanup"},
		map[string]any{"id": "ingest", "type": "task", "command": "ingest"},
	}}}
	_, fromPort, _, toPort, err := edgeEnds(g, "clean", "ingest.after")
	if err != nil {
		t.Fatal(err)
	}
	if fromPort != "done" || toPort != "after" {
		t.Errorf("clean -> ingest.after = %s -> %s, want done -> after", fromPort, toPort)
	}
	if _, fromPort, _, _, _ = edgeEnds(g, "clean", "ingest"); fromPort != "output" {
		t.Errorf("a file wire's source port = %q, want output", fromPort)
	}
}
