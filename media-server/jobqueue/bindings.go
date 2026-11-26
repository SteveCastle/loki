package jobqueue

import (
	"context"
	"errors"
	"log"
	"path/filepath"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/stevecastle/shrike/mediaext"
)

// InputBinding routes one source into one input of a job. A job compiled from
// a workflow graph carries a list of them, and the queue resolves the list
// when the job is claimed (its upstream jobs have finished by then), instead
// of the legacy chaining that appends every dependency's outputs to the input.
//
// The source is either another job's registered output files (From) or a
// fixed value (Value: paths one per line, or any raw input line such as a
// --query64 flag). The target is the job's input (To == "") or one of the
// task's options (To == the option's name), which is set as an argument
// "--<name>=<value>" with several files joined by newlines.
type InputBinding struct {
	To    string `json:"to,omitempty"`
	From  string `json:"from,omitempty"`
	Value string `json:"value,omitempty"`
	// FromValue (with From) takes that job's named text result (its
	// OutputValues) instead of its output files.
	FromValue string `json:"fromValue,omitempty"`
	// Kinds keeps only the files of these kinds (image, video, audio); empty
	// keeps everything. It filters a From source only: a fixed value was
	// already checked when the graph was compiled.
	Kinds []string `json:"kinds,omitempty"`
	// Single keeps only the first file (an input that takes one file).
	Single bool `json:"single,omitempty"`
	// Filters are the Filter nodes the connection passes through: a file must
	// pass every one of them.
	Filters []FileFilter `json:"filters,omitempty"`
}

// FileFilter keeps files by media kind and by extension: a file passes when
// its kind is one of Kinds or its extension one of Exts (lower case, with the
// dot). A filter with neither lets everything through.
//
// A filter with Pick set is a Pick One node instead: of the list that reaches
// it, it passes on one file, the Pick-th (1 = first, -1 = last).
type FileFilter struct {
	Kinds []string `json:"kinds,omitempty"`
	Exts  []string `json:"exts,omitempty"`
	Pick  int      `json:"pick,omitempty"`
}

// ApplyFilters runs a list of paths through the Filter and Pick One nodes of
// a connection, in the order it passes them.
func ApplyFilters(paths []string, steps []FileFilter) []string {
	for _, f := range steps {
		if f.Pick != 0 {
			i := f.Pick - 1
			if f.Pick < 0 {
				i = len(paths) + f.Pick
			}
			if i < 0 || i >= len(paths) {
				return nil
			}
			paths = []string{paths[i]}
			continue
		}
		var kept []string
		for _, p := range paths {
			if f.Pass(p) {
				kept = append(kept, p)
			}
		}
		paths = kept
	}
	return paths
}

// Pass reports whether the filter keeps path.
func (f FileFilter) Pass(path string) bool {
	if len(f.Kinds) == 0 && len(f.Exts) == 0 {
		return true
	}
	if len(f.Kinds) > 0 && kindAllowed(path, f.Kinds) {
		return true
	}
	ext := strings.ToLower(filepath.Ext(path))
	for _, e := range f.Exts {
		if ext == e {
			return true
		}
	}
	return false
}

// PassAll reports whether path passes every filter.
func PassAll(path string, filters []FileFilter) bool {
	for _, f := range filters {
		if !f.Pass(path) {
			return false
		}
	}
	return true
}

// Output placement of a graph job (Job.Final).
const (
	// FinalKeep: the task writes its result where finished files go (beside
	// the original source, in the library), even with later steps after it.
	FinalKeep = "keep"
	// FinalTemp: the result is an intermediate, written to the workflow's
	// temp folder and removed when the workflow ends.
	FinalTemp = "temp"
)

// FileKind names a path's media kind by its extension: image, video, audio,
// or "" for anything else.
func FileKind(path string) string {
	switch {
	case mediaext.IsImage(path):
		return "image"
	case mediaext.IsVideo(path):
		return "video"
	case mediaext.IsAudio(path):
		return "audio"
	}
	return ""
}

func kindAllowed(path string, kinds []string) bool {
	if len(kinds) == 0 {
		return true
	}
	k := FileKind(path)
	for _, want := range kinds {
		if k == want {
			return true
		}
	}
	return false
}

// bindingLinesLocked is the list of lines one binding contributes right now.
func (q *Queue) bindingLinesLocked(b InputBinding) []string {
	var lines []string
	if b.From != "" && b.FromValue != "" {
		if dep, ok := q.Jobs[b.From]; ok {
			if v := dep.OutputValues[b.FromValue]; strings.TrimSpace(v) != "" {
				lines = strings.Split(strings.ReplaceAll(v, "\r\n", "\n"), "\n")
			}
		}
		return lines
	} else if b.From != "" {
		if dep, ok := q.Jobs[b.From]; ok {
			for _, f := range ApplyFilters(dep.OutputFiles, b.Filters) {
				if kindAllowed(f, b.Kinds) {
					lines = append(lines, f)
				}
			}
		}
	} else {
		for _, l := range strings.Split(strings.ReplaceAll(b.Value, "\r\n", "\n"), "\n") {
			if b.To != "" || strings.TrimSpace(l) != "" {
				lines = append(lines, l)
			}
		}
	}
	if b.Single && len(lines) > 1 {
		lines = lines[:1]
	}
	return lines
}

// stripOptionArgs removes every "--name=value" argument for the given option
// names. Bound options are only ever written in that form (by the graph
// compiler and by resolveBindingsLocked), so a re-claimed job (resume,
// restart) drops what the last claim injected before injecting again.
func stripOptionArgs(args []string, names map[string]bool) []string {
	out := make([]string, 0, len(args))
	for _, a := range args {
		if strings.HasPrefix(a, "--") {
			if eq := strings.Index(a, "="); eq > 2 && names[a[2:eq]] {
				continue
			}
		}
		out = append(out, a)
	}
	return out
}

// resolveBindingsLocked builds a graph job's effective input and bound option
// arguments from its bindings. Must be called with mu held, at claim time.
func (q *Queue) resolveBindingsLocked(job *Job) {
	var input []string
	if strings.TrimSpace(job.OriginalInput) != "" {
		input = append(input, job.OriginalInput)
	}
	var order []string
	values := map[string][]string{}
	bound := map[string]bool{}
	for _, b := range job.Bindings {
		lines := q.bindingLinesLocked(b)
		if b.To == "" {
			input = append(input, lines...)
			continue
		}
		if !bound[b.To] {
			bound[b.To] = true
			order = append(order, b.To)
		}
		values[b.To] = append(values[b.To], lines...)
	}
	job.Input = strings.Join(input, "\n")

	args := stripOptionArgs(job.Arguments, bound)
	for _, name := range order {
		if v := strings.Join(values[name], "\n"); strings.TrimSpace(v) != "" {
			args = append(args, "--"+name+"="+v)
		}
	}
	job.Arguments = args
}

// OutputIsFinal reports whether the job's result is a finished file (written
// beside its source and added to the library) rather than an intermediate for
// a later step. A graph job says so itself (Final); any other job is final
// when nothing in its workflow depends on it.
func (q *Queue) OutputIsFinal(id string) bool {
	q.mu.Lock()
	final := ""
	if job, ok := q.Jobs[id]; ok {
		final = job.Final
	}
	q.mu.Unlock()
	switch final {
	case FinalKeep:
		return true
	case FinalTemp:
		return false
	}
	return !q.HasDependents(id)
}

// SetOutputValue records one of a job's named text results (see
// Job.OutputValues). A task sets them before it completes.
func (q *Queue) SetOutputValue(id, name, value string) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	job, ok := q.Jobs[id]
	if !ok {
		return errors.New("job not found")
	}
	if job.OutputValues == nil {
		job.OutputValues = map[string]string{}
	}
	job.OutputValues[name] = value
	q.markDirtyLocked(id)
	return nil
}

// workflowDoneHook is called (on its own goroutine) when the last job of a
// graph workflow reaches a terminal state.
var workflowDoneHook func(q *Queue, workflowID string)

// SetWorkflowDoneHook registers the function told when a graph workflow has
// ended (every job completed, failed or cancelled). The tasks package uses it
// to remove the workflow's temp folders.
func SetWorkflowDoneHook(fn func(q *Queue, workflowID string)) {
	workflowDoneHook = fn
}

// workflowSettledLocked fires the done hook when job (just made terminal)
// was the last unfinished job of a graph workflow. Only graph jobs (Final
// set) are checked, so ordinary jobs never pay for the scan.
func (q *Queue) workflowSettledLocked(job *Job) {
	if workflowDoneHook == nil || job.Final == "" || job.WorkflowID == "" {
		return
	}
	for _, other := range q.Jobs {
		if other.WorkflowID == job.WorkflowID && !other.State.IsTerminal() {
			return
		}
	}
	go workflowDoneHook(q, job.WorkflowID)
}

// WorkflowJobs returns copies of the jobs of one workflow, in queue order.
func (q *Queue) WorkflowJobs(workflowID string) []Job {
	q.mu.Lock()
	defer q.mu.Unlock()
	var out []Job
	if workflowID == "" {
		return out
	}
	for _, id := range q.JobOrder {
		if job, ok := q.Jobs[id]; ok && job.WorkflowID == workflowID {
			snap := *job
			snap.OutputFiles = append([]string(nil), job.OutputFiles...)
			out = append(out, snap)
		}
	}
	return out
}

// Requeue runs a finished job again behind a gate: the job `producer` is
// queued anew (its arguments passed through prodArgs, so a retry can change
// its seed) and so is `gate`, the running job that judged its result (its
// arguments through gateArgs), now waiting for and reading the new producer
// instead. Every other job that waited for the gate, or read from it, is
// re-pointed to the new gate: the rest of the workflow goes on only when a
// gate lets a result through. The gate itself is left running; the caller
// completes it. Returns the two new job ids.
func (q *Queue) Requeue(producer, gate string, prodArgs, gateArgs func([]string) []string) (newProducer, newGate string, err error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	prod, ok := q.Jobs[producer]
	if !ok {
		return "", "", errors.New("the job to run again was not found")
	}
	g, ok := q.Jobs[gate]
	if !ok {
		return "", "", errors.New("the judging job was not found")
	}
	if prodArgs == nil {
		prodArgs = func(a []string) []string { return a }
	}
	if gateArgs == nil {
		gateArgs = prodArgs
	}
	np := q.copyJobLocked(prod)
	np.Arguments = prodArgs(append([]string(nil), prod.Arguments...))
	ng := q.copyJobLocked(g)
	ng.Arguments = gateArgs(append([]string(nil), g.Arguments...))
	repoint := func(job *Job, from, to string) bool {
		changed := false
		deps := append([]string(nil), job.Dependencies...)
		for i, d := range deps {
			if d == from {
				deps[i], changed = to, true
			}
		}
		binds := append([]InputBinding(nil), job.Bindings...)
		for i := range binds {
			if binds[i].From == from {
				binds[i].From, changed = to, true
			}
		}
		if changed {
			job.Dependencies, job.Bindings = deps, binds
		}
		return changed
	}
	repoint(ng, producer, np.ID)
	if len(ng.Bindings) == 0 {
		// (a gate outside a graph reads its dependency's outputs the old way)
		ng.Input = ng.OriginalInput
	}
	for _, job := range []*Job{np, ng} {
		q.Jobs[job.ID] = job
		q.JobOrder = append(q.JobOrder, job.ID)
		q.indexJobFromDefinitionLocked(job)
		if err := q.saveJobToDB(job); err != nil {
			log.Printf("Failed to save requeued job to database: %v", err)
		}
	}
	// what waited for the gate now waits for the new one
	for id, job := range q.Jobs {
		if id == gate || id == ng.ID || id == np.ID || job.State != StatePending {
			continue
		}
		if repoint(job, gate, ng.ID) {
			if err := q.saveJobToDB(job); err != nil {
				log.Printf("Failed to save re-pointed job to database: %v", err)
			}
		}
	}
	for _, job := range []*Job{np, ng} {
		q.signalLocked(job.ID)
		if err := serializeListUpdate("create", job); err != nil {
			return np.ID, ng.ID, err
		}
	}
	return np.ID, ng.ID, nil
}

// copyJobLocked is a fresh pending copy of job (a new id, no output, no log),
// not yet in the queue. Must be called with mu held.
func (q *Queue) copyJobLocked(job *Job) *Job {
	ctx, cancel := context.WithCancel(context.Background())
	c := *job
	c.ID = uuid.NewString()
	c.Stdout = []string{}
	c.OutputFiles = []string{}
	c.SourceFiles = []string{}
	c.OutputValues = nil
	c.State = StatePending
	c.ProgressDone, c.ProgressTotal = 0, 0
	c.CreatedAt = time.Now()
	c.StartedAt, c.ClaimedAt, c.CompletedAt, c.ErroredAt = time.Time{}, time.Time{}, time.Time{}, time.Time{}
	c.Cancel, c.Ctx = cancel, ctx
	c.Dependencies = append([]string(nil), job.Dependencies...)
	c.Bindings = append([]InputBinding(nil), job.Bindings...)
	return &c
}
