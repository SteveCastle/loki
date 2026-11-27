package main

import (
	"flag"
	"fmt"
	"io"
	"strings"
	"time"
)

// jobRow mirrors jobqueue.Job's JSON shape.
type jobRow struct {
	ID            string   `json:"id"`
	Command       string   `json:"command"`
	Arguments     []string `json:"arguments"`
	Input         string   `json:"input"`
	OriginalInput string   `json:"original_input"`
	Host          string   `json:"host"`
	Dependencies  []string `json:"dependencies"`
	State         string   `json:"state"`
	CreatedAt     any      `json:"created_at"`
	StartedAt     any      `json:"started_at"`
	ClaimedAt     any      `json:"claimed_at"`
	CompletedAt   any      `json:"completed_at"`
	ErroredAt     any      `json:"errored_at"`
	DurationMs    *int64   `json:"duration_ms"`
	OutputFiles   []string `json:"output_files"`
	SourceFiles   []string `json:"source_files"`
	WorkflowID    string   `json:"workflow_id"`
	ProgressDone  int      `json:"progress_done"`
	ProgressTotal int      `json:"progress_total"`
}

// isTerminalState: paused is NOT terminal — a paused job holds its progress
// and can be resumed, so `job wait` keeps waiting through a pause.
func isTerminalState(s string) bool {
	return s == "completed" || s == "cancelled" || s == "error"
}

// pollInterval is a variable so tests can shrink it.
var pollInterval = 1 * time.Second

const pollMaxInterval = 3 * time.Second

func fetchJobs(a *App) ([]jobRow, error) {
	var jobs []jobRow
	if err := a.Client.DoJSON("GET", "/jobs/list", nil, &jobs); err != nil {
		return nil, err
	}
	return jobs, nil
}

func fetchJob(a *App, id string) (*jobRow, error) {
	jobs, err := fetchJobs(a)
	if err != nil {
		return nil, err
	}
	for i := range jobs {
		if jobs[i].ID == id {
			return &jobs[i], nil
		}
	}
	return nil, fmt.Errorf("job %q not found", id)
}

// waitForJob polls until the job reaches a terminal state. Returns the final
// job and an exit code: 0 completed, 3 error/cancelled/timed out, 1 API error.
func waitForJob(a *App, id string, timeout time.Duration) (*jobRow, int) {
	deadline := time.Time{}
	if timeout > 0 {
		deadline = time.Now().Add(timeout)
	}
	interval := pollInterval
	for {
		job, err := fetchJob(a, id)
		if err != nil {
			a.Fail(err)
			return nil, 1
		}
		if isTerminalState(job.State) {
			if job.State == "completed" {
				return job, 0
			}
			return job, 3
		}
		if !deadline.IsZero() && time.Now().After(deadline) {
			fmt.Fprintf(a.ErrOut, `{"error":"timed out waiting for job %s (state: %s)"}`+"\n", id, job.State)
			return job, 3
		}
		time.Sleep(interval)
		if interval < pollMaxInterval {
			interval += pollInterval
		}
	}
}

// buildJobInput assembles the /create input string. ParseCommand on the
// server splits on spaces honoring double quotes, with no escape syntax —
// so tokens containing spaces are quoted and embedded quotes are rejected.
func buildJobInput(task string, tokens []string) (string, error) {
	parts := []string{task}
	for _, tok := range tokens {
		if strings.Contains(tok, `"`) {
			return "", fmt.Errorf("token %q contains a double quote, which the server cannot parse — pass it via --field name=value instead", tok)
		}
		if strings.ContainsAny(tok, " \t") {
			tok = `"` + tok + `"`
		}
		parts = append(parts, tok)
	}
	return strings.Join(parts, " "), nil
}

// fieldFlags collects repeated --field k=v flags.
type fieldFlags map[string]string

func (f fieldFlags) String() string { return "" }
func (f fieldFlags) Set(v string) error {
	k, val, ok := strings.Cut(v, "=")
	if !ok || k == "" {
		return fmt.Errorf("--field wants name=value, got %q", v)
	}
	f[k] = val
	return nil
}

func init() {
	register(command{group: "job", name: "run",
		args:    "<task> [task args...] [--field k=v]... [--wait] [--follow] [--timeout D]",
		summary: "Create a job (POST /create); --wait polls until done, --follow also streams its stdout to stderr",
		run:     cmdJobRun})
	register(command{group: "job", name: "list", args: "[--state S]",
		summary: "List jobs (GET /jobs/list)", run: cmdJobList})
	register(command{group: "job", name: "get", args: "<id>",
		summary: "Show one job", run: cmdJobGet})
	register(command{group: "job", name: "wait", args: "<id> [--timeout D]",
		summary: "Block until a job reaches a terminal state", run: cmdJobWait})
	register(command{group: "job", name: "logs", args: "<id>",
		summary: "Stream a running job's stdout via SSE until it finishes (live jobs only; output is not stored)",
		run:     cmdJobLogs})
	register(command{group: "job", name: "cancel", args: "<id>",
		summary: "Cancel a job (POST /job/{id}/cancel)", run: jobAction("cancel")})
	register(command{group: "job", name: "pause", args: "<id>",
		summary: "Pause a job at the next item boundary; completed items are kept (POST /job/{id}/pause)", run: jobAction("pause")})
	register(command{group: "job", name: "resume", args: "<id> [--wait] [--follow] [--timeout D]",
		summary: "Resume a paused job (POST /job/{id}/resume); --wait/--follow as for job run", run: cmdJobResume})
	register(command{group: "job", name: "copy", args: "<id> [--wait] [--follow] [--timeout D]",
		summary: "Clone a job into a new pending job (POST /job/{id}/copy); --wait/--follow as for job run", run: cmdJobCopy})
	register(command{group: "job", name: "remove", args: "<id>",
		summary: "Remove a job from the queue (POST /job/{id}/remove)", run: jobAction("remove")})
	register(command{group: "job", name: "cancel-run", args: "<workflow_id>",
		summary: "Cancel every waiting or running job of one workflow run (POST /jobs/group/{id}/cancel)", run: jobGroupAction("cancel")})
	register(command{group: "job", name: "remove-run", args: "<workflow_id>",
		summary: "Remove one workflow run's finished jobs from the list (POST /jobs/group/{id}/remove)", run: jobGroupAction("remove")})
	register(command{group: "job", name: "clear", args: "--yes",
		summary: "Clear all finished jobs — running/pending/paused are kept (POST /jobs/clear)", run: cmdJobClear})
}

// splitControlFlags separates lokictl's own flags from task tokens: any of
// --wait/--follow/--field/--timeout is consumed wherever it appears; all
// other tokens (including task option flags like --type) pass through in
// order to the job input string.
func splitControlFlags(args []string) (tokens []string, fields fieldFlags, wait, follow bool, timeout time.Duration, err error) {
	fields = fieldFlags{}
	i := 0
	for i < len(args) {
		arg := args[i]
		name, val, hasEq := strings.Cut(arg, "=")
		takeVal := func() (string, error) {
			if hasEq {
				return val, nil
			}
			if i+1 < len(args) {
				i++
				return args[i], nil
			}
			return "", fmt.Errorf("%s requires a value", name)
		}
		switch name {
		case "--wait":
			wait = true
		case "--follow":
			follow = true
		case "--field":
			v, verr := takeVal()
			if verr != nil {
				err = verr
				return
			}
			if serr := fields.Set(v); serr != nil {
				err = serr
				return
			}
		case "--timeout":
			v, verr := takeVal()
			if verr != nil {
				err = verr
				return
			}
			d, derr := time.ParseDuration(v)
			if derr != nil {
				err = fmt.Errorf("invalid --timeout: %v", derr)
				return
			}
			timeout = d
		default:
			tokens = append(tokens, arg)
		}
		i++
	}
	return
}

func cmdJobRun(a *App, args []string) int {
	if len(args) == 0 {
		return a.Usage(nil, "usage: lokictl job run <task> [task args...] [--field k=v]... [--wait] [--follow] [--timeout D]")
	}
	task := args[0]
	tokens, fields, wait, follow, timeout, err := splitControlFlags(args[1:])
	if err != nil {
		return a.Usage(nil, err.Error())
	}
	input, err := buildJobInput(task, tokens)
	if err != nil {
		return a.Usage(nil, err.Error())
	}

	body := map[string]any{"input": input}
	if len(fields) > 0 {
		body["fields"] = fields
	}
	create := func() (string, error) {
		var created struct {
			ID string `json:"id"`
		}
		if err := a.Client.DoJSON("POST", "/create", body, &created); err != nil {
			return "", err
		}
		if created.ID == "" {
			return "", fmt.Errorf("server did not return a job id")
		}
		return created.ID, nil
	}
	if wait || follow {
		return runTrackedJob(a, follow, timeout, create)
	}
	id, err := create()
	if err != nil {
		return a.Fail(err)
	}
	if a.Quiet {
		fmt.Fprintln(a.Out, id)
		return 0
	}
	return a.PrintJSON(map[string]string{"id": id, "state": "pending"})
}

// jobIDWithControlFlags parses "<id> [--wait] [--follow] [--timeout D]" for
// commands that act on an existing job; task tokens and --field are rejected.
func jobIDWithControlFlags(args []string) (id string, wait, follow bool, timeout time.Duration, err error) {
	tokens, fields, wait, follow, timeout, err := splitControlFlags(args)
	if err != nil {
		return "", false, false, 0, err
	}
	if len(tokens) != 1 || strings.HasPrefix(tokens[0], "-") || len(fields) > 0 {
		return "", false, false, 0, fmt.Errorf("expected exactly one job id")
	}
	return tokens[0], wait, follow, timeout, nil
}

func cmdJobList(a *App, args []string) int {
	fs := flag.NewFlagSet("job list", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	state := fs.String("state", "", "filter by state (pending|in_progress|paused|completed|cancelled|error)")
	if err := fs.Parse(args); err != nil {
		return a.Usage(fs, err.Error())
	}
	jobs, err := fetchJobs(a)
	if err != nil {
		return a.Fail(err)
	}
	if *state != "" {
		filtered := jobs[:0]
		for _, j := range jobs {
			if j.State == *state {
				filtered = append(filtered, j)
			}
		}
		jobs = filtered
	}
	if jobs == nil {
		jobs = []jobRow{}
	}
	return a.PrintJSON(jobs)
}

func cmdJobGet(a *App, args []string) int {
	if len(args) != 1 {
		return a.Usage(nil, "usage: lokictl job get <id>")
	}
	job, err := fetchJob(a, args[0])
	if err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(job)
}

func cmdJobWait(a *App, args []string) int {
	fs := flag.NewFlagSet("job wait", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	timeout := fs.Duration("timeout", 0, "give up after this long (0 = wait forever)")
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return a.Usage(fs, "usage: lokictl job wait <id> [--timeout D]")
	}
	id := args[0]
	if err := fs.Parse(args[1:]); err != nil {
		return a.Usage(fs, err.Error())
	}
	job, code := waitForJob(a, id, *timeout)
	if job != nil {
		if pc := a.PrintJSON(job); code == 0 && pc != 0 {
			return pc
		}
	}
	return code
}

func cmdJobLogs(a *App, args []string) int {
	if len(args) != 1 {
		return a.Usage(nil, "usage: lokictl job logs <id>")
	}
	id := args[0]
	// Surface a clear error if the job is already done (its stdout is gone).
	if job, err := fetchJob(a, id); err == nil && isTerminalState(job.State) {
		return a.Fail(fmt.Errorf("job %s is %s — stdout is only streamed live and is not stored", id, job.State))
	}
	// Lines go to stdout here (they are the output); the command exits with
	// the job, using waitForJob's codes.
	f := startJobFollower(a, a.Out)
	f.SetID(id)
	job, code := waitForJob(a, id, 0)
	drain := followDrain
	if job == nil {
		drain = 0
	}
	f.Finish(drain)
	return code
}

func jobAction(action string) func(a *App, args []string) int {
	return func(a *App, args []string) int {
		if len(args) != 1 {
			return a.Usage(nil, fmt.Sprintf("usage: lokictl job %s <id>", action))
		}
		if err := a.Client.DoJSON("POST", "/job/"+args[0]+"/"+action, nil, nil); err != nil {
			return a.Fail(err)
		}
		return a.PrintJSON(map[string]string{"status": "ok", "action": action, "id": args[0]})
	}
}

func cmdJobCopy(a *App, args []string) int {
	id, wait, follow, timeout, err := jobIDWithControlFlags(args)
	if err != nil {
		return a.Usage(nil, "usage: lokictl job copy <id> [--wait] [--follow] [--timeout D]")
	}
	var out struct {
		ID      string `json:"id"`
		Message string `json:"message,omitempty"`
	}
	copyJob := func() (string, error) {
		if err := a.Client.DoJSON("POST", "/job/"+id+"/copy", nil, &out); err != nil {
			return "", err
		}
		if out.ID == "" {
			return "", fmt.Errorf("server did not return the new job id")
		}
		return out.ID, nil
	}
	if wait || follow {
		return runTrackedJob(a, follow, timeout, copyJob)
	}
	if _, err := copyJob(); err != nil {
		return a.Fail(err)
	}
	if a.Quiet {
		fmt.Fprintln(a.Out, out.ID)
		return 0
	}
	return a.PrintJSON(out)
}

// cmdJobResume re-queues a paused job; --wait/--follow track it from there.
func cmdJobResume(a *App, args []string) int {
	id, wait, follow, timeout, err := jobIDWithControlFlags(args)
	if err != nil {
		return a.Usage(nil, "usage: lokictl job resume <id> [--wait] [--follow] [--timeout D]")
	}
	if !wait && !follow {
		return jobAction("resume")(a, []string{id})
	}
	return runTrackedJob(a, follow, timeout, func() (string, error) {
		return id, a.Client.DoJSON("POST", "/job/"+id+"/resume", nil, nil)
	})
}

// jobGroupAction acts on every job sharing a workflow_id (one run of a
// workflow): the id is a job's `workflow_id`.
func jobGroupAction(action string) func(a *App, args []string) int {
	return func(a *App, args []string) int {
		if len(args) != 1 || strings.HasPrefix(args[0], "-") {
			return a.Usage(nil, "usage: lokictl job "+action+"-run <workflow_id>  (a job's workflow_id: lokictl job get <id>)")
		}
		var out any
		if err := a.Client.DoJSON("POST", "/jobs/group/"+args[0]+"/"+action, nil, &out); err != nil {
			return a.Fail(err)
		}
		return a.PrintJSON(out)
	}
}

func cmdJobClear(a *App, args []string) int {
	if !hasYesFlag(args) {
		return a.Usage(nil, "job clear removes ALL finished jobs (completed/cancelled/error) — re-run with --yes to confirm")
	}
	var out any
	if err := a.Client.DoJSON("POST", "/jobs/clear", nil, &out); err != nil {
		return a.Fail(err)
	}
	return a.PrintJSON(out)
}

func hasYesFlag(args []string) bool {
	for _, a := range args {
		if a == "--yes" || a == "-y" {
			return true
		}
	}
	return false
}
