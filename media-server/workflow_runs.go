package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/stevecastle/shrike/platform"
)

// The last run of each saved workflow: which job each node became. The
// editor asks for it (GET /workflows/{id}/run) when it opens a workflow and
// while it is open, so a run started somewhere else (lokictl, another tab, a
// page since reloaded) shows on the graph like one started with its own Run
// button. Kept in a small file in the data folder so it outlives a restart.

type workflowRun struct {
	// Run names this run: the editor follows a run whose name it has not seen.
	Run     string            `json:"run"`
	Started time.Time         `json:"started"`
	IDs     []string          `json:"ids"`
	Nodes   map[string]string `json:"nodes"`
}

// workflowRunsFile is what is kept on disk.
type workflowRunsFile struct {
	// Last is each saved workflow's last run, by workflow id.
	Last map[string]workflowRun `json:"last"`
	// Names is the workflow's name at the time of a run, by the run's first
	// job id: what the Jobs page calls a group of jobs.
	Names map[string]string `json:"names"`
}

var workflowRuns = struct {
	sync.Mutex
	loaded bool
	byID   map[string]workflowRun
	names  map[string]string
	// path is where the runs are kept ("" = the data folder; tests set it)
	path string
}{byID: map[string]workflowRun{}, names: map[string]string{}}

// most run names remembered
const workflowRunNamesKept = 1000

// most saved workflows whose last run is remembered
const workflowRunsKept = 200

func workflowRunsPath() string {
	if workflowRuns.path != "" {
		return workflowRuns.path
	}
	// (a server run on another config, a test one, keeps its own)
	if p := os.Getenv("LOWKEY_CONFIG_PATH"); p != "" {
		return filepath.Join(filepath.Dir(p), "workflow-runs.json")
	}
	return filepath.Join(platform.GetDataDir(), "workflow-runs.json")
}

func loadWorkflowRunsLocked() {
	if workflowRuns.loaded {
		return
	}
	workflowRuns.loaded = true
	b, err := os.ReadFile(workflowRunsPath())
	if err != nil {
		return
	}
	var f workflowRunsFile
	_ = json.Unmarshal(b, &f)
	if f.Last != nil {
		workflowRuns.byID = f.Last
	}
	if f.Names != nil {
		workflowRuns.names = f.Names
	}
}

// recordWorkflowRun remembers a run of the saved workflow id (nothing for an
// unsaved one, or a run without a node map: the old format).
func recordWorkflowRun(id, name string, ids []string, nodes map[string]string) string {
	if id == "" || len(nodes) == 0 {
		return ""
	}
	run := workflowRun{Run: uuid.NewString(), Started: time.Now(), IDs: ids, Nodes: nodes}
	workflowRuns.Lock()
	defer workflowRuns.Unlock()
	loadWorkflowRunsLocked()
	workflowRuns.byID[id] = run
	for len(workflowRuns.byID) > workflowRunsKept {
		oldest := ""
		for k, r := range workflowRuns.byID {
			if oldest == "" || r.Started.Before(workflowRuns.byID[oldest].Started) {
				oldest = k
			}
		}
		delete(workflowRuns.byID, oldest)
	}
	if name != "" && len(ids) > 0 {
		if len(workflowRuns.names) >= workflowRunNamesKept {
			workflowRuns.names = map[string]string{} // (rare, and only a label is lost)
		}
		workflowRuns.names[ids[0]] = name
	}
	if b, err := json.Marshal(workflowRunsFile{Last: workflowRuns.byID, Names: workflowRuns.names}); err == nil {
		path := workflowRunsPath()
		_ = os.MkdirAll(filepath.Dir(path), 0755)
		_ = os.WriteFile(path, b, 0644)
	}
	return run.Run
}

// lastWorkflowRun is the remembered run of a saved workflow.
func lastWorkflowRun(id string) (workflowRun, bool) {
	workflowRuns.Lock()
	defer workflowRuns.Unlock()
	loadWorkflowRunsLocked()
	r, ok := workflowRuns.byID[id]
	return r, ok
}

// workflowRunName is the name of the saved workflow a group of jobs is a run
// of ("" when it is not known: an unsaved graph, a run long ago).
func workflowRunName(jobIDs []string) string {
	workflowRuns.Lock()
	defer workflowRuns.Unlock()
	loadWorkflowRunsLocked()
	for _, id := range jobIDs {
		if n, ok := workflowRuns.names[id]; ok {
			return n
		}
	}
	return ""
}
