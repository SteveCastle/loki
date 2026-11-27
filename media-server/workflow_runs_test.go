package main

import (
	"path/filepath"
	"testing"
)

// The last run of a saved workflow is remembered, replaced by a newer one,
// and read back from its file after a restart.
func TestWorkflowRunsRemembered(t *testing.T) {
	reset := func() {
		workflowRuns.Lock()
		workflowRuns.loaded = false
		workflowRuns.byID = map[string]workflowRun{}
		workflowRuns.names = map[string]string{}
		workflowRuns.Unlock()
	}
	workflowRuns.path = filepath.Join(t.TempDir(), "runs.json")
	reset()
	t.Cleanup(func() { workflowRuns.path = ""; reset() })

	if run := recordWorkflowRun("", "", []string{"j"}, map[string]string{"n": "j"}); run != "" {
		t.Error("an unsaved workflow's run was remembered")
	}
	if run := recordWorkflowRun("wf", "", []string{"j"}, nil); run != "" {
		t.Error("a run without nodes was remembered")
	}
	first := recordWorkflowRun("wf", "Bar scene", []string{"a", "a2"}, map[string]string{"dream": "a"})
	second := recordWorkflowRun("wf", "Bar scene 2", []string{"b"}, map[string]string{"dream": "b"})
	if first == "" || second == "" || first == second {
		t.Fatalf("runs = %q, %q", first, second)
	}
	reset() // a restart: only the file is left
	got, ok := lastWorkflowRun("wf")
	if !ok || got.Run != second || got.Nodes["dream"] != "b" {
		t.Errorf("after a restart: %+v, %v", got, ok)
	}
	// a group of jobs is named after the workflow as it was called then
	if n := workflowRunName([]string{"zz", "a2", "a"}); n != "Bar scene" {
		t.Errorf("run name = %q", n)
	}
	if n := workflowRunName([]string{"zz"}); n != "" {
		t.Errorf("an unknown run is named %q", n)
	}
	if _, ok := lastWorkflowRun("other"); ok {
		t.Error("a workflow that never ran has a run")
	}
}
