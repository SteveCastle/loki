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
// ?q=words&type=a,b&typeMode=hide&state=active|<n>&page=<n> (1-based).
type jobsQuery struct {
	Words     []string
	Types     []string
	HideTypes bool
	State     string
	Page      int
}

func parseJobsQuery(v url.Values) jobsQuery {
	q := jobsQuery{
		Words:     strings.Fields(strings.ToLower(v.Get("q"))),
		HideTypes: v.Get("typeMode") == "hide",
		State:     strings.TrimSpace(v.Get("state")),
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
	Jobs     []jobqueue.Job `json:"-"`
	Page     int            `json:"page"`
	Pages    int            `json:"pages"`
	PageSize int            `json:"pageSize"`
	Total    int            `json:"total"`
	Matched  int            `json:"matched"`
	Types    []jobTypeCount `json:"types"`
}

// buildJobsPage pages jobs (newest first, as Queue.GetJobs returns them). A
// page past the end shows the last one.
func buildJobsPage(jobs []jobqueue.Job, q jobsQuery) jobsPage {
	counts := map[string]int{}
	var matched []jobqueue.Job
	for i := range jobs {
		counts[jobs[i].Command]++
		if q.matches(&jobs[i]) {
			matched = append(matched, jobs[i])
		}
	}
	p := jobsPage{PageSize: jobsPageSize, Total: len(jobs), Matched: len(matched)}
	p.Pages = (len(matched) + jobsPageSize - 1) / jobsPageSize
	if p.Pages < 1 {
		p.Pages = 1
	}
	p.Page = min(q.Page, p.Pages)
	from := (p.Page - 1) * jobsPageSize
	p.Jobs = matched[from:min(from+jobsPageSize, len(matched))]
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
		for i := range page.Jobs {
			if err := renderer.Templates().ExecuteTemplate(&rows, "jobRow", &page.Jobs[i]); err != nil {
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
