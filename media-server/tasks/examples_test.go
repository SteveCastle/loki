package tasks

import "testing"

// Every shipped example must compile once its run-time inputs are given, so a
// task renamed or a port changed breaks this test rather than the editor.
func TestWorkflowExamplesCompile(t *testing.T) {
	examples, err := WorkflowExamples()
	if err != nil {
		t.Fatal(err)
	}
	if len(examples) == 0 {
		t.Fatal("no examples shipped")
	}
	for _, ex := range examples {
		if ex.ID == "" || ex.Name == "" || ex.Description == "" {
			t.Errorf("%q: id, name and description are required", ex.ID)
		}
		run := RunInputs{Inputs: map[string]string{}}
		for _, n := range GraphInputs(ex.Graph) {
			run.Inputs[n.ID] = `C:\Media`
		}
		if _, _, err := CompileGraph(ex.Graph, run); err != nil {
			t.Errorf("%s: %v", ex.ID, err)
		}
	}
}

func TestLibraryRefreshExample(t *testing.T) {
	examples, _ := WorkflowExamples()
	var g *Graph
	for i := range examples {
		if examples[i].ID == "library-refresh" {
			g = &examples[i].Graph
		}
	}
	if g == nil {
		t.Fatal("library-refresh not shipped")
	}
	if ins := GraphInputs(*g); len(ins) != 1 || ins[0].Kind != "folder" {
		t.Fatalf("inputs = %+v, want one folder asked for at run time", ins)
	}
	wts, nodeJobs, err := CompileGraph(*g, RunInputs{Inputs: map[string]string{"folder": `C:\Media`}})
	if err != nil {
		t.Fatal(err)
	}
	if len(wts) != 4 {
		t.Fatalf("%d jobs, want 4", len(wts))
	}
	for cmd, after := range map[string]string{"thumbnail-cleanup": "cleanup", "ingest": "thumbs", "process": "ingest"} {
		wt := taskByCommand(t, wts, cmd)
		found := false
		for _, d := range wt.Dependencies {
			found = found || d == nodeJobs[after]
		}
		if !found {
			t.Errorf("%s deps = %v, want %s's job", cmd, wt.Dependencies, after)
		}
	}
}
