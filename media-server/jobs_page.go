package main

// jobs_page.go — GET /jobs, the job list page, one page of jobs at a time.
//
// The queue keeps every job until it is cleared (hundreds, with run recipes
// and path lists in their arguments), so the page no longer renders them all:
// the search, type and state filters run here, and the page shows
// jobsPageSize of the matching jobs, newest first. ?fragment=1 answers the
// same query as JSON (the rows' HTML plus the counts), which the page fetches
// when a filter or the page changes and when the stream adds or removes jobs.
// Shared by all three platform mains.

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/renderer"
)

const jobsPageSize = 50

// jobsQuery is the list's filters, as the page keeps them in its URL:
// ?q=words&type=a,b&typeMode=hide&state=active|<n>&page=<n> (1-based), and
// group=off to list every job on its own instead of under its workflow run.
type jobsQuery struct {
	Words     []string
	Types     []string
	HideTypes bool
	State     string
	Page      int
	// Flat: no groups, every job is a row of its own.
	Flat bool
}

func parseJobsQuery(v url.Values) jobsQuery {
	q := jobsQuery{
		Words:     strings.Fields(strings.ToLower(v.Get("q"))),
		HideTypes: v.Get("typeMode") == "hide",
		State:     strings.TrimSpace(v.Get("state")),
		Flat:      v.Get("group") == "off",
		Page:      1,
	}
	for _, t := range strings.Split(v.Get("type"), ",") {
		if t = strings.TrimSpace(t); t != "" {
			q.Types = append(q.Types, t)
		}
	}
	if n, err := strconv.Atoi(v.Get("page")); err == nil && n > 1 {
		q.Page = n
	}
	return q
}

func (q jobsQuery) matches(j *jobqueue.Job) bool {
	if len(q.Types) > 0 {
		listed := false
		for _, t := range q.Types {
			if t == j.Command {
				listed = true
				break
			}
		}
		if listed == q.HideTypes {
			return false
		}
	}
	switch q.State {
	case "":
	case "active":
		if j.State != jobqueue.StatePending && j.State != jobqueue.StateInProgress && j.State != jobqueue.StatePaused {
			return false
		}
	default:
		if strconv.Itoa(int(j.State)) != q.State {
			return false
		}
	}
	if len(q.Words) == 0 {
		return true
	}
	hay := strings.ToLower(j.ID + " " + j.Command + " " + strings.Join(j.Arguments, " ") + " " + renderer.JobInputSearchText(j.Input))
	for _, w := range q.Words {
		if !strings.Contains(hay, w) {
			return false
		}
	}
	return true
}

type jobTypeCount struct {
	Name  string `json:"name"`
	Count int    `json:"count"`
}

// jobsPage is one page of the list. Total counts every job, Matched those
// passing the filters; Types are the commands of every job with their counts.
type jobsPage struct {
	// Jobs are the page's jobs in order; Entries the same jobs as the page
	// shows them: one row, or a group (a workflow run) with its rows.
	Jobs     []jobqueue.Job `json:"-"`
	Entries  []jobsEntry    `json:"-"`
	Page     int            `json:"page"`
	Pages    int            `json:"pages"`
	PageSize int            `json:"pageSize"`
	Total    int            `json:"total"`
	Matched  int            `json:"matched"`
	Types    []jobTypeCount `json:"types"`
}

// jobsGroup is a workflow run in the list: the jobs one run of a graph
// queued, shown under one header that folds them away and cancels or removes
// them together. The counts cover the whole run, whatever the filters show.
type jobsGroup struct {
	ID   string
	Name string
	// Commands is what the run is made of ("dream, 6 reshoot, join-videos"),
	// its name when the workflow's own is not known.
	Commands string
	Total    int
	Done     int
	Running  int
	Waiting  int
	Failed   int
	Stopped  int // cancelled
	// Shown is how many of its jobs pass the filters (the rows under it).
	Shown int
	// Active: something is still pending, running or paused.
	Active bool
	// State is the header's dot, as a job state.
	State jobqueue.JobState
}

// jobsEntry is one line of the list: a job, or a group and its jobs.
type jobsEntry struct {
	Group *jobsGroup
	Jobs  []jobqueue.Job
}

// groupCommands sums a run up by its commands, in the order they were queued.
func groupCommands(oldestFirst []string) string {
	n := map[string]int{}
	var order []string
	for _, c := range oldestFirst {
		if n[c] == 0 {
			order = append(order, c)
		}
		n[c]++
	}
	parts := make([]string, 0, len(order))
	for _, c := range order {
		if n[c] > 1 {
			parts = append(parts, strconv.Itoa(n[c])+" "+c)
		} else {
			parts = append(parts, c)
		}
	}
	if len(parts) > 6 {
		parts = append(parts[:6], "…")
	}
	return strings.Join(parts, ", ")
}

// buildJobsPage pages jobs (newest first, as Queue.GetJobs returns them). A
// workflow run of two jobs or more is one entry, placed where its newest
// matching job is, so a page holds jobsPageSize entries and a run is never
// split across pages. A page past the end shows the last one.
func buildJobsPage(jobs []jobqueue.Job, q jobsQuery) jobsPage {
	counts := map[string]int{}
	groups := map[string]*jobsGroup{}
	members := map[string][]int{} // workflow id -> its jobs, newest first
	for i := range jobs {
		counts[jobs[i].Command]++
		if id := jobs[i].WorkflowID; id != "" {
			members[id] = append(members[id], i)
		}
	}
	for id, idx := range members {
		if q.Flat || len(idx) < 2 {
			continue
		}
		g := &jobsGroup{ID: id, Total: len(idx)}
		ids := make([]string, 0, len(idx))
		cmds := make([]string, 0, len(idx))
		for k := len(idx) - 1; k >= 0; k-- {
			j := &jobs[idx[k]]
			ids = append(ids, j.ID)
			cmds = append(cmds, j.Command)
			switch j.State {
			case jobqueue.StateCompleted:
				g.Done++
			case jobqueue.StateInProgress:
				g.Running++
			case jobqueue.StatePending, jobqueue.StatePaused:
				g.Waiting++
			case jobqueue.StateError:
				g.Failed++
			case jobqueue.StateCancelled:
				g.Stopped++
			}
		}
		g.Active = g.Running+g.Waiting > 0
		switch {
		case g.Running > 0:
			g.State = jobqueue.StateInProgress
		case g.Waiting > 0:
			g.State = jobqueue.StatePending
		case g.Failed > 0:
			g.State = jobqueue.StateError
		case g.Stopped > 0:
			g.State = jobqueue.StateCancelled
		default:
			g.State = jobqueue.StateCompleted
		}
		g.Commands = groupCommands(cmds)
		g.Name = workflowRunName(ids)
		groups[id] = g
	}

	var entries []jobsEntry
	at := map[string]int{} // workflow id -> its entry
	matched := 0
	for i := range jobs {
		if !q.matches(&jobs[i]) {
			continue
		}
		matched++
		g := groups[jobs[i].WorkflowID]
		if g == nil {
			entries = append(entries, jobsEntry{Jobs: []jobqueue.Job{jobs[i]}})
			continue
		}
		k, ok := at[g.ID]
		if !ok {
			k = len(entries)
			at[g.ID] = k
			entries = append(entries, jobsEntry{Group: g})
		}
		entries[k].Jobs = append(entries[k].Jobs, jobs[i])
		g.Shown++
	}
	p := jobsPage{PageSize: jobsPageSize, Total: len(jobs), Matched: matched}
	p.Pages = (len(entries) + jobsPageSize - 1) / jobsPageSize
	if p.Pages < 1 {
		p.Pages = 1
	}
	p.Page = min(q.Page, p.Pages)
	from := (p.Page - 1) * jobsPageSize
	p.Entries = entries[from:min(from+jobsPageSize, len(entries))]
	for _, e := range p.Entries {
		p.Jobs = append(p.Jobs, e.Jobs...)
	}
	for name, n := range counts {
		p.Types = append(p.Types, jobTypeCount{name, n})
	}
	sort.Slice(p.Types, func(a, b int) bool { return p.Types[a].Name < p.Types[b].Name })
	return p
}

func jobsHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "Use GET", http.StatusMethodNotAllowed)
			return
		}
		page := buildJobsPage(deps.Queue.GetJobs(), parseJobsQuery(r.URL.Query()))
		if r.URL.Query().Get("fragment") != "1" {
			if err := renderer.Templates().ExecuteTemplate(w, "jobs", page); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
			}
			return
		}
		var rows bytes.Buffer
		for i := range page.Entries {
			if err := renderer.Templates().ExecuteTemplate(&rows, "jobEntry", &page.Entries[i]); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		_ = json.NewEncoder(w).Encode(struct {
			jobsPage
			Rows string `json:"rows"`
		}{page, rows.String()})
	}
}

// jobsGroupHandler acts on every job of one workflow run:
// POST /jobs/group/{id}/cancel stops what is pending, running or paused (the
// waiting ones first, so nothing new starts meanwhile), .../remove takes its
// finished jobs off the list. Answers {"count": n}.
func jobsGroupHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Use POST", http.StatusMethodNotAllowed)
			return
		}
		id, action := r.PathValue("id"), r.PathValue("action")
		if id == "" || (action != "cancel" && action != "remove") {
			http.Error(w, "use /jobs/group/{id}/cancel or /jobs/group/{id}/remove", http.StatusBadRequest)
			return
		}
		var waiting, running, finished []string
		for _, j := range deps.Queue.GetJobs() {
			if j.WorkflowID != id {
				continue
			}
			switch j.State {
			case jobqueue.StatePending, jobqueue.StatePaused:
				waiting = append(waiting, j.ID)
			case jobqueue.StateInProgress:
				running = append(running, j.ID)
			default:
				finished = append(finished, j.ID)
			}
		}
		if len(waiting)+len(running)+len(finished) == 0 {
			http.Error(w, "no jobs in that group", http.StatusNotFound)
			return
		}
		n := 0
		if action == "cancel" {
			for _, jid := range append(waiting, running...) {
				if deps.Queue.UserCancelJob(jid) == nil {
					n++
				}
			}
		} else {
			for _, jid := range finished {
				if deps.Queue.RemoveJob(jid) == nil {
					n++
				}
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"count": n})
	}
}

// nameJobRuns gives the jobs of each workflow run the saved workflow's name
// (Job.WorkflowName), where it is known, for clients that group them.
func nameJobRuns(jobs []jobqueue.Job) []jobqueue.Job {
	members := map[string][]int{}
	for i := range jobs {
		if id := jobs[i].WorkflowID; id != "" {
			members[id] = append(members[id], i)
		}
	}
	for _, idx := range members {
		if len(idx) < 2 {
			continue
		}
		ids := make([]string, len(idx))
		for k, i := range idx {
			ids[k] = jobs[i].ID
		}
		if name := workflowRunName(ids); name != "" {
			for _, i := range idx {
				jobs[i].WorkflowName = name
			}
		}
	}
	return jobs
}
