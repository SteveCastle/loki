package main

// Workflow handlers: the task catalogue the node editor builds its palette
// from, saved-workflow CRUD, and running a workflow (saved or ad hoc). This
// file has no build tags, so every platform main registers the same routes.
//
// A workflow is a graph (tasks.Graph): nodes joined port to port, compiled to
// jobs when it runs. The old format (a "dag" array of tasks with dependency
// lists) is still accepted everywhere and still runs; reading one returns it
// converted to a graph as well, so the editor can open it.

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/tasks"
)

// TaskInfo is one task of GET /tasks: its options and its typed inputs and
// outputs (the connectors of its node).
type TaskInfo struct {
	ID       string             `json:"id"`
	Name     string             `json:"name"`
	Category string             `json:"category"`
	Options  []tasks.TaskOption `json:"options"`
	Inputs   []tasks.Port       `json:"inputs"`
	Outputs  []tasks.Port       `json:"outputs"`
	Library  bool               `json:"library,omitempty"`
}

func tasksHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "Use GET", http.StatusMethodNotAllowed)
			return
		}

		// ?picks=NAME: one of the lists an option's value is picked from
		if name := r.URL.Query().Get("picks"); name != "" {
			list, err := tasks.OptionPicks(r.Context(), name)
			if err != nil {
				http.Error(w, err.Error(), http.StatusNotFound)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(list)
			return
		}

		taskMap := tasks.GetTasks()
		taskList := make([]TaskInfo, 0, len(taskMap))
		for _, t := range taskMap {
			info := TaskInfo{
				ID:       t.ID,
				Name:     t.Name,
				Category: t.IO.Category,
				Options:  t.Options,
				Inputs:   t.IO.Inputs,
				Outputs:  t.IO.Outputs,
				Library:  t.IO.Library,
			}
			if info.Options == nil {
				info.Options = []tasks.TaskOption{}
			}
			if info.Inputs == nil {
				info.Inputs = []tasks.Port{}
			}
			if info.Outputs == nil {
				info.Outputs = []tasks.Port{}
			}
			taskList = append(taskList, info)
		}
		sort.Slice(taskList, func(i, j int) bool { return taskList[i].ID < taskList[j].ID })

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"tasks": taskList})
	}
}

// workflowBody is what create, update and the ad-hoc run accept: a graph, or
// the old format's task list (`dag`, or `tasks` on POST /workflow).
type workflowBody struct {
	Name  string                  `json:"name"`
	Graph *tasks.Graph            `json:"graph"`
	DAG   []jobqueue.WorkflowTask `json:"dag"`
	Tasks []jobqueue.WorkflowTask `json:"tasks"`
	// Workflow, on POST /workflow, is the saved workflow this graph is a
	// (possibly edited) run of: the run is remembered as that workflow's last.
	Workflow string `json:"workflow"`
	tasks.RunInputs
}

// savedWorkflowJSON is a saved workflow as the API returns it. `graph` is
// always there (converted from an old-format workflow); `dag` is the stored
// task list of an old-format workflow and empty for a graph.
type savedWorkflowJSON struct {
	Revision string                  `json:"revision"`
	ID       string                  `json:"id"`
	Name     string                  `json:"name"`
	Format   string                  `json:"format"` // "graph" | "dag"
	Graph    tasks.Graph             `json:"graph"`
	DAG      []jobqueue.WorkflowTask `json:"dag"`
	// Inputs are the media inputs a run can be given files for.
	Inputs []workflowInputJSON `json:"inputs"`
}

type workflowInputJSON struct {
	ID    string `json:"id"`
	Label string `json:"label"`
	Kind  string `json:"kind"`
}

func workflowRevision(doc *jobqueue.WorkflowDoc) string {
	return fmt.Sprintf("%x", sha256.Sum256([]byte(doc.Name+"\x00"+string(doc.Doc))))
}

func savedWorkflowView(doc *jobqueue.WorkflowDoc) (*savedWorkflowJSON, error) {
	g, legacy, err := tasks.ParseWorkflowDoc(doc.Doc)
	if err != nil {
		return nil, err
	}
	out := &savedWorkflowJSON{Revision: workflowRevision(doc), ID: doc.ID, Name: doc.Name, Format: "graph", Graph: g, DAG: legacy, Inputs: []workflowInputJSON{}}
	if legacy != nil {
		out.Format = "dag"
	} else {
		out.DAG = []jobqueue.WorkflowTask{}
	}
	if out.Graph.Nodes == nil {
		out.Graph.Nodes = []tasks.GraphNode{}
	}
	if out.Graph.Edges == nil {
		out.Graph.Edges = []tasks.GraphEdge{}
	}
	for _, n := range tasks.GraphInputs(g) {
		out.Inputs = append(out.Inputs, workflowInputJSON{ID: n.ID, Label: n.Label, Kind: n.Kind})
	}
	return out, nil
}

// graphDoc validates a graph and serializes it for storage.
func graphDoc(g *tasks.Graph) (json.RawMessage, error) {
	g.Version = tasks.GraphVersion
	if err := tasks.ValidateGraph(*g); err != nil {
		return nil, err
	}
	return json.Marshal(g)
}

func writeWorkflow(w http.ResponseWriter, deps *Dependencies, id string, status int) {
	doc, err := deps.Queue.GetWorkflowDoc(id)
	if err != nil {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	view, err := savedWorkflowView(doc)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(view)
}

func writeRun(w http.ResponseWriter, deps *Dependencies, workflow string, ids []string, nodeJobs map[string]string) {
	out := map[string]any{"ids": ids}
	name := ""
	if workflow != "" && len(nodeJobs) > 0 {
		if doc, err := deps.Queue.GetWorkflowDoc(workflow); err == nil {
			name = doc.Name
		}
	}
	if run := recordWorkflowRun(workflow, name, ids, nodeJobs); run != "" {
		out["run"] = run
	}
	if nodeJobs != nil {
		// node id -> job id, so the editor can show each node's job
		out["nodes"] = nodeJobs
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusCreated)
	_ = json.NewEncoder(w).Encode(out)
}

// workflowHandler runs a workflow that is not saved: POST /workflow with a
// `graph` (and the run's `input` / `inputs`), or the old `tasks` list.
func workflowHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Use POST", http.StatusMethodNotAllowed)
			return
		}
		var req workflowBody
		if err := readJSONBody(r, &req); err != nil {
			http.Error(w, "bad json", http.StatusBadRequest)
			return
		}
		if req.Graph != nil {
			ids, nodeJobs, err := tasks.RunGraph(deps.Queue, *req.Graph, req.RunInputs)
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			writeRun(w, deps, req.Workflow, ids, nodeJobs)
			return
		}
		ids, err := deps.Queue.AddWorkflow(jobqueue.Workflow{Tasks: req.Tasks})
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeRun(w, deps, "", ids, nil)
	}
}

func workflowsListHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "Use GET", http.StatusMethodNotAllowed)
			return
		}

		list, err := deps.Queue.ListWorkflows()
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if list == nil {
			list = []jobqueue.SavedWorkflowSummary{}
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(list)
	}
}

func workflowDetailHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		if id == "" {
			http.Error(w, "missing id", http.StatusBadRequest)
			return
		}

		switch r.Method {
		case http.MethodGet:
			writeWorkflow(w, deps, id, http.StatusOK)

		case http.MethodPut:
			var req workflowBody
			if err := readJSONBody(r, &req); err != nil {
				http.Error(w, "bad json", http.StatusBadRequest)
				return
			}
			var err error
			if req.Graph != nil {
				var doc json.RawMessage
				if doc, err = graphDoc(req.Graph); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				err = deps.Queue.UpdateWorkflowDoc(id, req.Name, doc)
			} else {
				err = deps.Queue.UpdateWorkflow(id, req.Name, req.DAG)
			}
			if err != nil {
				http.Error(w, err.Error(), workflowErrorStatus(err))
				return
			}
			writeWorkflow(w, deps, id, http.StatusOK)

		case http.MethodDelete:
			if err := deps.Queue.DeleteWorkflow(id); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			w.WriteHeader(http.StatusNoContent)

		default:
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		}
	}
}

// workflowErrorStatus: a name already taken is the caller's to fix.
func workflowErrorStatus(err error) int {
	if strings.Contains(err.Error(), "UNIQUE") {
		return http.StatusConflict
	}
	return http.StatusInternalServerError
}

func workflowCreateHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Use POST", http.StatusMethodNotAllowed)
			return
		}

		var req workflowBody
		if err := readJSONBody(r, &req); err != nil {
			http.Error(w, "bad json", http.StatusBadRequest)
			return
		}

		var id string
		if req.Graph != nil {
			doc, err := graphDoc(req.Graph)
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			saved, err := deps.Queue.CreateWorkflowDoc(req.Name, doc)
			if err != nil {
				http.Error(w, err.Error(), workflowErrorStatus(err))
				return
			}
			id = saved.ID
		} else {
			saved, err := deps.Queue.CreateWorkflow(req.Name, req.DAG)
			if err != nil {
				http.Error(w, err.Error(), workflowErrorStatus(err))
				return
			}
			id = saved.ID
		}
		writeWorkflow(w, deps, id, http.StatusCreated)
	}
}

func workflowRunHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		if id == "" {
			http.Error(w, "missing id", http.StatusBadRequest)
			return
		}
		// GET: the workflow's last run (which job each node became), {} when
		// it has not run
		if r.Method == http.MethodGet {
			w.Header().Set("Content-Type", "application/json")
			if run, ok := lastWorkflowRun(id); ok {
				_ = json.NewEncoder(w).Encode(run)
			} else {
				_, _ = w.Write([]byte("{}"))
			}
			return
		}
		if r.Method != http.MethodPost {
			http.Error(w, "Use GET or POST", http.StatusMethodNotAllowed)
			return
		}

		var req struct {
			tasks.RunInputs
			Revision *string `json:"revision"`
		}
		if err := readJSONBody(r, &req); err != nil {
			http.Error(w, "bad json", http.StatusBadRequest)
			return
		}

		// Home confirms a specific revision. Use the same document for
		// comparison and execution, even if another admin saves mid-request.
		doc, err := deps.Queue.GetWorkflowDoc(id)
		if err != nil {
			http.Error(w, err.Error(), http.StatusNotFound)
			return
		}
		if req.Revision != nil && *req.Revision != workflowRevision(doc) {
			http.Error(w, "Workflow changed. Reload and review it before running.", http.StatusConflict)
			return
		}

		// ?dry=1: what the run would queue, without queueing it
		if d := r.URL.Query().Get("dry"); d != "" && d != "0" && d != "false" {
			plan, err := tasks.PlanWorkflowDoc(doc, req.RunInputs)
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"jobs": plan})
			return
		}

		ids, nodeJobs, err := tasks.RunWorkflowDoc(deps.Queue, doc, req.RunInputs)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeRun(w, deps, id, ids, nodeJobs)
	}
}

// workflowExamplesHandler lists the example workflows shipped with the
// server, which the editor offers to open as a new, unsaved workflow.
func workflowExamplesHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "Use GET", http.StatusMethodNotAllowed)
			return
		}
		examples, err := tasks.WorkflowExamples()
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(examples)
	}
}
