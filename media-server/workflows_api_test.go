package main

import (
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/tasks"
)

// newWorkflowTestDeps wires a Dependencies with a DB-backed queue so the
// saved-workflow CRUD handlers (which persist to the workflows table) work.
func newWorkflowTestDeps(t *testing.T) *Dependencies {
	t.Helper()
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatalf("failed to open in-memory db: %v", err)
	}
	t.Cleanup(func() { db.Close() })
	return &Dependencies{Queue: jobqueue.NewQueueWithDB(db), DB: db}
}

func TestWorkflowsAPI_CreateListRunDelete(t *testing.T) {
	deps := newWorkflowTestDeps(t)

	// Create
	body := `{"name":"w1","dag":[{"id":"a","command":"wait","input":"1"}]}`
	req := httptest.NewRequest(http.MethodPost, "/workflows/create", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	workflowCreateHandler(deps).ServeHTTP(rr, req)
	if rr.Code != http.StatusCreated {
		t.Fatalf("create status = %d, want 201; body = %s", rr.Code, rr.Body.String())
	}
	var created struct {
		ID   string `json:"id"`
		Name string `json:"name"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &created); err != nil {
		t.Fatalf("create response not JSON: %v", err)
	}
	if created.ID == "" || created.Name != "w1" {
		t.Fatalf("unexpected create response: %+v", created)
	}

	// List
	req = httptest.NewRequest(http.MethodGet, "/workflows", nil)
	rr = httptest.NewRecorder()
	workflowsListHandler(deps).ServeHTTP(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("list status = %d, want 200", rr.Code)
	}
	var list []struct {
		ID   string `json:"id"`
		Name string `json:"name"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &list); err != nil {
		t.Fatalf("list response not JSON: %v; body = %s", err, rr.Body.String())
	}
	if len(list) != 1 || list[0].Name != "w1" {
		t.Fatalf("unexpected list: %+v", list)
	}

	// Run
	req = httptest.NewRequest(http.MethodPost, "/workflows/"+created.ID+"/run", strings.NewReader(`{"input":"2"}`))
	req.SetPathValue("id", created.ID)
	rr = httptest.NewRecorder()
	workflowRunHandler(deps).ServeHTTP(rr, req)
	if rr.Code != http.StatusCreated {
		t.Fatalf("run status = %d, want 201; body = %s", rr.Code, rr.Body.String())
	}
	var run struct {
		IDs []string `json:"ids"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &run); err != nil {
		t.Fatalf("run response not JSON: %v", err)
	}
	if len(run.IDs) != 1 {
		t.Fatalf("expected 1 job id, got %v", run.IDs)
	}

	// Delete
	req = httptest.NewRequest(http.MethodDelete, "/workflows/"+created.ID, nil)
	req.SetPathValue("id", created.ID)
	rr = httptest.NewRecorder()
	workflowDetailHandler(deps).ServeHTTP(rr, req)
	if rr.Code != http.StatusNoContent {
		t.Fatalf("delete status = %d, want 204; body = %s", rr.Code, rr.Body.String())
	}
}

func TestWorkflowsAPI_DetailGetAndUpdate(t *testing.T) {
	deps := newWorkflowTestDeps(t)

	wf, err := deps.Queue.CreateWorkflow("orig", []jobqueue.WorkflowTask{{ID: "a", Command: "wait"}})
	if err != nil {
		t.Fatalf("CreateWorkflow: %v", err)
	}

	// GET detail
	req := httptest.NewRequest(http.MethodGet, "/workflows/"+wf.ID, nil)
	req.SetPathValue("id", wf.ID)
	rr := httptest.NewRecorder()
	workflowDetailHandler(deps).ServeHTTP(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("get status = %d, want 200", rr.Code)
	}

	// PUT update
	body := `{"name":"renamed","dag":[{"id":"a","command":"wait","input":"3"}]}`
	req = httptest.NewRequest(http.MethodPut, "/workflows/"+wf.ID, strings.NewReader(body))
	req.SetPathValue("id", wf.ID)
	rr = httptest.NewRecorder()
	workflowDetailHandler(deps).ServeHTTP(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("update status = %d, want 200; body = %s", rr.Code, rr.Body.String())
	}
	var updated struct {
		Name string `json:"name"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &updated); err != nil {
		t.Fatalf("update response not JSON: %v", err)
	}
	if updated.Name != "renamed" {
		t.Fatalf("update name = %q, want renamed", updated.Name)
	}
}

// A graph workflow through the HTTP handlers: saved, read back, run with the
// files of its input, and refused when its wiring is wrong.
func TestWorkflowsAPI_Graph(t *testing.T) {
	deps := newWorkflowTestDeps(t)
	do := func(h http.HandlerFunc, method, target, id, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, target, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		if id != "" {
			req.SetPathValue("id", id)
		}
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, req)
		return rr
	}
	graph := `{"nodes":[
		{"id":"in","type":"input","label":"Clip","kind":"video"},
		{"id":"only","type":"filter","exts":["mp4"]},
		{"id":"a","type":"task","command":"ffmpeg-grayscale"},
		{"id":"b","type":"task","command":"hash"}],
	 "edges":[
		{"from":"in","to":"only","toPort":"input"},
		{"from":"only","to":"a","toPort":"input"},
		{"from":"a","fromPort":"output","to":"b","toPort":"input"}]}`

	rr := do(workflowCreateHandler(deps), http.MethodPost, "/workflows/create", "", `{"name":"g1","graph":`+graph+`}`)
	if rr.Code != http.StatusCreated {
		t.Fatalf("create = %d: %s", rr.Code, rr.Body.String())
	}
	var saved struct {
		ID     string `json:"id"`
		Format string `json:"format"`
		Graph  struct {
			Version int              `json:"version"`
			Nodes   []map[string]any `json:"nodes"`
			Edges   []map[string]any `json:"edges"`
		} `json:"graph"`
		DAG    []any `json:"dag"`
		Inputs []struct {
			ID, Label, Kind string
		} `json:"inputs"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &saved); err != nil {
		t.Fatal(err)
	}
	if saved.Format != "graph" || saved.Graph.Version != 2 || len(saved.Graph.Nodes) != 4 || len(saved.Graph.Edges) != 3 || saved.DAG == nil || len(saved.DAG) != 0 {
		t.Errorf("saved = %+v", saved)
	}
	if len(saved.Inputs) != 1 || saved.Inputs[0].Label != "Clip" || saved.Inputs[0].Kind != "video" {
		t.Errorf("inputs = %+v", saved.Inputs)
	}

	// the same name again is the caller's mistake, not the server's
	if rr := do(workflowCreateHandler(deps), http.MethodPost, "/workflows/create", "", `{"name":"g1","graph":`+graph+`}`); rr.Code != http.StatusConflict {
		t.Errorf("duplicate name = %d, want 409", rr.Code)
	}
	// a graph that cannot run is not saved
	bad := `{"name":"g2","graph":{"nodes":[{"id":"t","type":"text"},{"id":"a","type":"task","command":"hash"}],"edges":[{"from":"t","to":"a","toPort":"input"}]}}`
	if rr := do(workflowCreateHandler(deps), http.MethodPost, "/workflows/create", "", bad); rr.Code != http.StatusBadRequest {
		t.Errorf("invalid graph = %d, want 400: %s", rr.Code, rr.Body.String())
	}

	rr = do(workflowRunHandler(deps), http.MethodPost, "/workflows/"+saved.ID+"/run", saved.ID, `{"inputs":{"Clip":"C:\\v\\a.mp4\nC:\\v\\b.mov"}}`)
	if rr.Code != http.StatusCreated {
		t.Fatalf("run = %d: %s", rr.Code, rr.Body.String())
	}
	var run struct {
		IDs   []string          `json:"ids"`
		Nodes map[string]string `json:"nodes"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &run); err != nil {
		t.Fatal(err)
	}
	if len(run.IDs) != 2 || run.Nodes["a"] == "" || run.Nodes["b"] == "" || run.Nodes["only"] != "" {
		t.Fatalf("run = %+v (a filter is not a job)", run)
	}
	first, _ := deps.Queue.ClaimJob()
	if first == nil || first.ID != run.Nodes["a"] || first.Input != `C:\v\a.mp4` {
		t.Errorf("first job = %+v, want grayscale on the .mp4 only", first)
	}
	if first != nil && deps.Queue.OutputIsFinal(first.ID) != true {
		t.Error("a library task reads the result: it is kept")
	}

	// the editor's Run on an unsaved graph
	rr = do(workflowHandler(deps), http.MethodPost, "/workflow", "", `{"graph":`+graph+`,"input":"C:\\v\\c.mp4"}`)
	if rr.Code != http.StatusCreated || !strings.Contains(rr.Body.String(), `"nodes"`) {
		t.Errorf("ad-hoc graph run = %d: %s", rr.Code, rr.Body.String())
	}

	// the catalogue the editor draws nodes from
	rr = do(tasksHandler(deps), http.MethodGet, "/tasks", "", "")
	var cat struct {
		Tasks []struct {
			ID      string `json:"id"`
			Inputs  []struct{ Name, Type string }
			Outputs []struct{ Name, Type string }
		} `json:"tasks"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &cat); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, task := range cat.Tasks {
		if task.ID == "prompt-enhance" {
			found = true
			if len(task.Outputs) != 2 || task.Outputs[0].Type != "text" || task.Outputs[1].Name != "chunkprompts" {
				t.Errorf("prompt-enhance outputs = %+v", task.Outputs)
			}
		}
	}
	if !found {
		t.Error("/tasks does not list prompt-enhance")
	}
}

func TestWorkflowBrowse(t *testing.T) {
	deps := newWorkflowTestDeps(t)
	dir := t.TempDir()
	for _, n := range []string{"b.mp4", "a.png", ".hidden", "notes.txt"} {
		if err := os.WriteFile(filepath.Join(dir, n), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	_ = os.Mkdir(filepath.Join(dir, "sub"), 0o755)
	get := func(path string) (int, browseResponse) {
		req := httptest.NewRequest(http.MethodGet, "/api/workflows/browse?path="+url.QueryEscape(path), nil)
		rr := httptest.NewRecorder()
		workflowBrowseHandler(deps).ServeHTTP(rr, req)
		var out browseResponse
		_ = json.Unmarshal(rr.Body.Bytes(), &out)
		return rr.Code, out
	}
	code, res := get(dir)
	if code != http.StatusOK || res.Parent == nil {
		t.Fatalf("browse = %d %+v", code, res)
	}
	var names []string
	for _, e := range res.Entries {
		names = append(names, e.Name+":"+e.Kind)
	}
	// folders first, hidden files left out, kinds by extension
	if got := strings.Join(names, " "); got != "sub: a.png:image b.mp4:video notes.txt:" {
		t.Errorf("entries = %q", got)
	}
	// a file's path opens the folder it is in
	if _, res := get(filepath.Join(dir, "a.png")); res.Path != dir {
		t.Errorf("a file path listed %q", res.Path)
	}
	if code, _ := get("relative/path"); code != http.StatusBadRequest {
		t.Errorf("relative path = %d", code)
	}
	if code, _ := get(filepath.Join(dir, "missing")); code != http.StatusNotFound {
		t.Errorf("missing folder = %d", code)
	}
	if code, res := get(""); code != http.StatusOK || res.Path != "" || len(res.Entries) == 0 {
		t.Errorf("places = %d %+v", code, res)
	}
}

func TestWorkflowExamplesAPI(t *testing.T) {
	rec := httptest.NewRecorder()
	workflowExamplesHandler()(rec, httptest.NewRequest(http.MethodGet, "/workflows/examples", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body.String())
	}
	var got []tasks.WorkflowExample
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, ex := range got {
		found = found || (ex.ID == "library-refresh" && len(ex.Graph.Nodes) > 0)
	}
	if !found {
		t.Errorf("examples = %+v, want library-refresh with its graph", got)
	}
}

func TestHomeWorkflowUsesReviewedRevisionAndLegacyInput(t *testing.T) {
	deps := newWorkflowTestDeps(t)
	wf, err := deps.Queue.CreateWorkflow("check", []jobqueue.WorkflowTask{{ID: "a", Command: "wait", Input: "1"}})
	if err != nil {
		t.Fatal(err)
	}
	revision := func() string {
		req := httptest.NewRequest(http.MethodGet, "/workflows/"+wf.ID, nil)
		req.SetPathValue("id", wf.ID)
		rr := httptest.NewRecorder()
		workflowDetailHandler(deps).ServeHTTP(rr, req)
		var view savedWorkflowJSON
		if err := json.Unmarshal(rr.Body.Bytes(), &view); err != nil || view.Revision == "" {
			t.Fatalf("missing revision: %s", rr.Body.String())
		}
		return view.Revision
	}
	run := func(rev string, want int) {
		body := `{"inputs":{"input":"3"},"revision":"` + rev + `"}`
		req := httptest.NewRequest(http.MethodPost, "/workflows/"+wf.ID+"/run", strings.NewReader(body))
		req.SetPathValue("id", wf.ID)
		rr := httptest.NewRecorder()
		workflowRunHandler(deps).ServeHTTP(rr, req)
		if rr.Code != want {
			t.Fatalf("got %d, want %d: %s", rr.Code, want, rr.Body.String())
		}
	}
	old := revision()
	if err := deps.Queue.UpdateWorkflow(wf.ID, "check", []jobqueue.WorkflowTask{{ID: "a", Command: "wait", Input: "2"}}); err != nil {
		t.Fatal(err)
	}
	run(old, http.StatusConflict)
	run(revision(), http.StatusCreated)
	job, err := deps.Queue.ClaimJob()
	if err != nil || job == nil || job.Input != "2 3" {
		t.Fatalf("unexpected job: %+v, %v", job, err)
	}
	if extra, err := deps.Queue.ClaimJob(); err != nil || extra != nil {
		t.Fatalf("stale run queued: %+v, %v", extra, err)
	}
}
