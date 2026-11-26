package tasks

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
)

func TestJudgeVerdict(t *testing.T) {
	for _, c := range []struct {
		answer string
		pass   bool
		reason string
	}{
		{"PASS\nBoth hands show five fingers.", true, "Both hands show five fingers."},
		{"FAIL\nThe left hand has six fingers.", false, "The left hand has six fingers."},
		{"fail: the face is blurred", false, "the face is blurred"},
		{"**PASS** - the sign reads OPEN.", true, "the sign reads OPEN."},
		{"The picture FAILS the criterion because of a watermark.", false, "the criterion because of a watermark."},
		{"Passed. Everything is sharp.", true, "Everything is sharp."},
		// the first verdict word decides
		{"FAIL\nIt would PASS without the extra arm.", false, "It would PASS without the extra arm."},
		// no verdict is no confirmation
		{"A passage of text about the picture.", false, "the reviewer gave no verdict: A passage of text about the picture."},
		{"", false, "the reviewer gave no verdict: "},
	} {
		pass, reason := judgeVerdict(c.answer)
		if pass != c.pass || reason != c.reason {
			t.Errorf("%q -> pass=%v %q, want pass=%v %q", c.answer, pass, reason, c.pass, c.reason)
		}
	}
}

func TestRetryArguments(t *testing.T) {
	for _, c := range []struct {
		command string
		args    []string
		want    string
	}{
		// a fixed seed moves on, so a fixed-seed workflow still repeats exactly
		{"retouch", []string{"--prompt=x", "--seed=41"}, "--prompt=x --seed=42"},
		{"reshoot", []string{"--seed", "7", "--duration=5"}, "--seed 8 --duration=5"},
		// a random seed stays random; no seed at all is random too
		{"retouch", []string{"--seed=-1"}, "--seed=-1"},
		{"retouch", []string{"--prompt=x"}, "--prompt=x"},
		// a task without a seed is run again as it is
		{"ffmpeg-blur", []string{"--seed=3"}, "--seed=3"},
	} {
		if got := strings.Join(retryArguments(c.command, c.args, 2, "why"), " "); got != c.want {
			t.Errorf("%s %v -> %q, want %q", c.command, c.args, got, c.want)
		}
	}
	if got := strings.Join(nextJudgeArgs([]string{"--criteria=sharp", "--attempt=2", "--attempts=4"}, 3), " "); got != "--criteria=sharp --attempts=4 --attempt 3" {
		t.Errorf("next judge args = %q", got)
	}
}

// judgeRig is a producer, a judge reading it and a step after the judge, as
// a graph run queues them, with the text model answering from `answers`.
type judgeRig struct {
	t       *testing.T
	q       *jobqueue.Queue
	dir     string
	asked   []string
	answers []string
}

func newJudgeRig(t *testing.T, answers ...string) *judgeRig {
	r := &judgeRig{t: t, q: jobqueue.NewQueue(), dir: t.TempDir(), answers: answers}
	oldText, oldImages := textFn, judgeImages
	textFn = func(ctx context.Context, logf func(string), req textRequest) (string, error) {
		r.asked = append(r.asked, strings.Join(req.Images, ","))
		if len(r.answers) == 0 {
			t.Fatal("the judge asked the text model more often than the test expects")
		}
		a := r.answers[0]
		r.answers = r.answers[1:]
		return a, nil
	}
	judgeImages = func(ctx context.Context, path string) ([]string, []string, error) { return []string{path}, nil, nil }
	t.Cleanup(func() { textFn, judgeImages = oldText, oldImages })
	return r
}

// claim takes the next runnable job, which must be the given command.
func (r *judgeRig) claim(command string) *jobqueue.Job {
	r.t.Helper()
	j, err := r.q.ClaimJob()
	if err != nil || j == nil || j.Command != command {
		r.t.Fatalf("next job = %+v (err %v), want a %s", j, err, command)
	}
	return j
}

// produce finishes a producer job with one result file in its temp folder.
func (r *judgeRig) produce(j *jobqueue.Job, name string) string {
	r.t.Helper()
	out := filepath.Join(r.dir, ".loki-temp", j.ID, name)
	if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
		r.t.Fatal(err)
	}
	if err := os.WriteFile(out, []byte("x"), 0o644); err != nil {
		r.t.Fatal(err)
	}
	r.q.RegisterOutputFile(j.ID, out, filepath.Join(r.dir, "source.png"))
	r.q.CompleteJob(j.ID)
	return out
}

func TestJudgeRetriesThenPasses(t *testing.T) {
	r := newJudgeRig(t, "FAIL\nSix fingers on the left hand.", "PASS\nBoth hands are right.")
	ids, err := r.q.AddWorkflow(jobqueue.Workflow{Tasks: []jobqueue.WorkflowTask{
		{ID: "prod", Command: "retouch", Arguments: []string{"--prompt=a hand", "--seed=41"}, Input: filepath.Join(r.dir, "source.png"), Final: jobqueue.FinalTemp},
		{ID: "gate", Command: judgeCommand, Arguments: []string{"--criteria=five fingers on each hand", "--attempts=3"}, Dependencies: []string{"prod"},
			Bindings: []jobqueue.InputBinding{{From: "prod"}}, Final: jobqueue.FinalTemp},
		{ID: "after", Command: "embed", Dependencies: []string{"gate"}, Bindings: []jobqueue.InputBinding{{From: "gate"}}, Final: jobqueue.FinalKeep},
	}})
	if err != nil || len(ids) != 3 {
		t.Fatalf("workflow: %v %v", ids, err)
	}

	first := r.produce(r.claim("retouch"), "hand.png")
	gate := r.claim(judgeCommand)
	if gate.Input != first {
		t.Fatalf("the judge reads %q, want the producer's result", gate.Input)
	}
	if err := judgeTask(gate, r.q, nil); err != nil {
		t.Fatal(err)
	}
	// the rejected try is over, and nothing went on to the next step
	done := r.q.GetJob("gate")
	if done.State != jobqueue.StateCompleted || len(done.OutputFiles) != 0 || done.OutputValues["verdict"] != "fail" {
		t.Errorf("first judge = %s, outputs %v, values %v", done.State, done.OutputFiles, done.OutputValues)
	}
	newProd, newGate := r.q.GetJob("prod").OutputValues[RetriedAs], done.OutputValues[RetriedAs]
	if newProd == "" || newGate == "" {
		t.Fatalf("no retry was recorded: producer %q judge %q", newProd, newGate)
	}
	after := r.q.GetJob("after")
	if len(after.Dependencies) != 1 || after.Dependencies[0] != newGate || after.Bindings[0].From != newGate {
		t.Errorf("the next step waits for %v / reads %q, want the new judge %s", after.Dependencies, after.Bindings[0].From, newGate)
	}

	// the producer runs again with the next seed, in the same workflow
	again := r.claim("retouch")
	if again.ID != newProd || again.WorkflowID != done.WorkflowID || again.Final != jobqueue.FinalTemp {
		t.Errorf("retry job = %+v", again)
	}
	if got := strings.Join(again.Arguments, " "); got != "--prompt=a hand --seed=42" {
		t.Errorf("retry arguments = %q", got)
	}
	second := r.produce(again, "hand.png")
	gate2 := r.claim(judgeCommand)
	if gate2.ID != newGate || gate2.Input != second {
		t.Fatalf("second judge = %s reading %q, want %s reading the new result", gate2.ID, gate2.Input, newGate)
	}
	if p := judgeParamsFromOptions(ParseOptions(gate2, judgeOptions)); p.Attempt != 2 || p.Attempts != 3 || p.Criteria != "five fingers on each hand" {
		t.Errorf("second judge params = %+v", p)
	}
	if err := judgeTask(gate2, r.q, nil); err != nil {
		t.Fatal(err)
	}
	passed := r.q.GetJob(newGate)
	if passed.OutputValues["verdict"] != "pass" || len(passed.OutputFiles) != 1 || passed.OutputFiles[0] != second {
		t.Errorf("second judge = values %v outputs %v", passed.OutputValues, passed.OutputFiles)
	}
	// now, and only now, the next step runs, on the result that passed
	next := r.claim("embed")
	if next.Input != second {
		t.Errorf("the next step runs on %q, want %q", next.Input, second)
	}
	if len(r.asked) != 2 || r.asked[0] != first || r.asked[1] != second {
		t.Errorf("the model was shown %v", r.asked)
	}
}

func TestJudgeGivesUp(t *testing.T) {
	// stop: the workflow ends at the judge
	r := newJudgeRig(t, "FAIL\nBlurred.")
	if _, err := r.q.AddWorkflow(jobqueue.Workflow{Tasks: []jobqueue.WorkflowTask{
		{ID: "prod", Command: "retouch", Final: jobqueue.FinalTemp},
		{ID: "gate", Command: judgeCommand, Arguments: []string{"--criteria=sharp", "--attempts=1"}, Dependencies: []string{"prod"}, Bindings: []jobqueue.InputBinding{{From: "prod"}}, Final: jobqueue.FinalTemp},
		{ID: "after", Command: "embed", Dependencies: []string{"gate"}, Bindings: []jobqueue.InputBinding{{From: "gate"}}},
	}}); err != nil {
		t.Fatal(err)
	}
	r.produce(r.claim("retouch"), "a.png")
	if err := judgeTask(r.claim(judgeCommand), r.q, nil); err == nil {
		t.Error("a failed last try did not fail the job")
	}
	if g := r.q.GetJob("gate"); g.State != jobqueue.StateError || g.OutputValues[RetriedAs] != "" {
		t.Errorf("judge = %s %v", g.State, g.OutputValues)
	}
	if a := r.q.GetJob("after"); a.State != jobqueue.StateCancelled {
		t.Errorf("the next step is %s, want cancelled", a.State)
	}

	// pass: the last result goes on anyway, marked as failed
	r = newJudgeRig(t, "FAIL\nBlurred.")
	if _, err := r.q.AddWorkflow(jobqueue.Workflow{Tasks: []jobqueue.WorkflowTask{
		{ID: "prod", Command: "retouch", Final: jobqueue.FinalTemp},
		{ID: "gate", Command: judgeCommand, Arguments: []string{"--criteria=sharp", "--attempts=1", "--onfail=pass"}, Dependencies: []string{"prod"}, Bindings: []jobqueue.InputBinding{{From: "prod"}}, Final: jobqueue.FinalTemp},
		{ID: "after", Command: "embed", Dependencies: []string{"gate"}, Bindings: []jobqueue.InputBinding{{From: "gate"}}},
	}}); err != nil {
		t.Fatal(err)
	}
	out := r.produce(r.claim("retouch"), "a.png")
	if err := judgeTask(r.claim(judgeCommand), r.q, nil); err != nil {
		t.Fatal(err)
	}
	if g := r.q.GetJob("gate"); g.State != jobqueue.StateCompleted || g.OutputValues["verdict"] != "fail" || len(g.OutputFiles) != 1 || g.OutputFiles[0] != out {
		t.Errorf("judge = %s %v %v", g.State, g.OutputValues, g.OutputFiles)
	}
}

// The last node of a workflow: what passes leaves the temp folder.
func TestJudgeKeepsWhatPasses(t *testing.T) {
	r := newJudgeRig(t, "PASS\nFine.", "FAIL\nA watermark.")
	if _, err := r.q.AddWorkflow(jobqueue.Workflow{Tasks: []jobqueue.WorkflowTask{
		{ID: "prod", Command: "retouch", Final: jobqueue.FinalTemp},
		{ID: "gate", Command: judgeCommand, Arguments: []string{"--criteria=no watermark", "--require=any"}, Dependencies: []string{"prod"}, Bindings: []jobqueue.InputBinding{{From: "prod"}}, Final: jobqueue.FinalKeep},
	}}); err != nil {
		t.Fatal(err)
	}
	prod := r.claim("retouch")
	// two results: one passes, one does not
	bad := filepath.Join(r.dir, ".loki-temp", prod.ID, "b.png")
	_ = os.MkdirAll(filepath.Dir(bad), 0o755)
	_ = os.WriteFile(bad, []byte("y"), 0o644)
	good := filepath.Join(r.dir, ".loki-temp", prod.ID, "a.png")
	_ = os.WriteFile(good, []byte("x"), 0o644)
	r.q.RegisterOutputFile(prod.ID, good, "")
	r.q.RegisterOutputFile(prod.ID, bad, "")
	r.q.CompleteJob(prod.ID)
	if err := judgeTask(r.claim(judgeCommand), r.q, nil); err != nil {
		t.Fatal(err)
	}
	g := r.q.GetJob("gate")
	kept := filepath.Join(r.dir, "a.png")
	if len(g.OutputFiles) != 1 || g.OutputFiles[0] != kept {
		t.Fatalf("outputs = %v, want only %s", g.OutputFiles, kept)
	}
	if _, err := os.Stat(kept); err != nil {
		t.Error("the result that passed was not moved beside its source")
	}
	if _, err := os.Stat(bad); err != nil {
		t.Error("the rejected result was touched")
	}
}

// As a graph node: it reads a task's result and passes it on.
func TestJudgeNode(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "pic", Type: NodeInput, Kind: PortImage, Many: boolPtr(false), Value: `C:\p\a.png`},
			{ID: "rule", Type: NodeText, Value: "both hands have five fingers"},
			{ID: "edit", Type: NodeTask, Command: "retouch", Options: map[string]any{"prompt": "wave"}},
			{ID: "gate", Type: NodeTask, Command: judgeCommand, Options: map[string]any{"attempts": 4.0}},
			taskNode("index", "embed"),
		},
		Edges: []GraphEdge{
			{From: "pic", To: "edit"},
			{From: "edit", FromPort: "output", To: "gate"},
			{From: "rule", To: "gate", ToPort: "criteria"},
			{From: "gate", FromPort: "output", To: "index"},
		},
	}
	wts, _, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	gate, edit := taskByCommand(t, wts, judgeCommand), taskByCommand(t, wts, "retouch")
	if judgeProducer(&jobqueue.Job{Bindings: gate.Bindings, Dependencies: gate.Dependencies}) != edit.ID {
		t.Errorf("the judge's producer is not the retouch job: %+v", gate.Bindings)
	}
	if bindingTo(t, gate, "criteria").Value != "both hands have five fingers" {
		t.Errorf("criteria binding = %+v", gate.Bindings)
	}
	// the judged result is an intermediate; the judge hands the library a kept file
	if edit.Final != jobqueue.FinalTemp || gate.Final != jobqueue.FinalKeep {
		t.Errorf("results: retouch %q, judge %q", edit.Final, gate.Final)
	}
	// its text results can be wired on; a text is not something to judge
	ok := Graph{Nodes: append(append([]GraphNode{}, g.Nodes...), taskNode("say", generateTextCommand)), Edges: append(append([]GraphEdge{}, g.Edges...), GraphEdge{From: "gate", FromPort: "reason", To: "say", ToPort: "prompt"})}
	if err := ValidateGraph(ok); err != nil {
		t.Errorf("the judge's reason into a prompt: %v", err)
	}
	bad := Graph{Nodes: g.Nodes, Edges: []GraphEdge{{From: "rule", To: "gate"}}}
	if err := ValidateGraph(bad); err == nil {
		t.Error("a text was wired in as the result to judge")
	}
}
