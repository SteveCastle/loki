package main

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"net/url"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/renderer"
)

// newest first, as Queue.GetJobs returns them
func pageJobs(n int) []jobqueue.Job {
	jobs := make([]jobqueue.Job, n)
	for i := range jobs {
		k := n - 1 - i
		jobs[i] = jobqueue.Job{ID: fmt.Sprintf("job-%03d", k), Command: "retouch", State: jobqueue.StateCompleted}
		if k%3 == 0 {
			jobs[i].Command = "reshoot"
		}
		if k%10 == 0 {
			jobs[i].State = jobqueue.StatePending
		}
	}
	return jobs
}

func TestJobsPagePagesNewestFirst(t *testing.T) {
	jobs := pageJobs(120)
	p := buildJobsPage(jobs, parseJobsQuery(url.Values{}))
	if p.Total != 120 || p.Matched != 120 || p.Pages != 3 || p.Page != 1 || len(p.Jobs) != jobsPageSize {
		t.Fatalf("page 1 = %+v", p)
	}
	if p.Jobs[0].ID != "job-119" {
		t.Fatalf("first row %s, want the newest", p.Jobs[0].ID)
	}
	last := buildJobsPage(jobs, parseJobsQuery(url.Values{"page": {"3"}}))
	if len(last.Jobs) != 20 || last.Jobs[19].ID != "job-000" {
		t.Fatalf("page 3 has %d rows", len(last.Jobs))
	}
	// past the end: the last page
	if p := buildJobsPage(jobs, parseJobsQuery(url.Values{"page": {"9"}})); p.Page != 3 {
		t.Fatalf("page 9 -> %d", p.Page)
	}
	if p := buildJobsPage(nil, parseJobsQuery(url.Values{})); p.Pages != 1 || p.Page != 1 || len(p.Jobs) != 0 {
		t.Fatalf("no jobs = %+v", p)
	}
	// the type counts cover every job, not just the matching ones
	f := buildJobsPage(jobs, parseJobsQuery(url.Values{"type": {"reshoot"}}))
	if f.Matched != 40 || f.Total != 120 || len(f.Types) != 2 || f.Types[0] != (jobTypeCount{"reshoot", 40}) || f.Types[1] != (jobTypeCount{"retouch", 80}) {
		t.Fatalf("type filter = %+v", f)
	}
}

func TestJobsPageFilters(t *testing.T) {
	jobs := pageJobs(30)
	q64 := base64.StdEncoding.EncodeToString([]byte(`tag:"sunset"`))
	jobs[5].Arguments = []string{"--meta", `{"prompt":"a red fox"}`}
	jobs[6].Input = "embed --query64=" + q64
	cases := []struct {
		v    url.Values
		want int
	}{
		{url.Values{"type": {"reshoot"}, "typeMode": {"hide"}}, 20},
		{url.Values{"state": {"active"}}, 3},
		{url.Values{"state": {"2"}}, 27},
		{url.Values{"q": {"RED fox"}}, 1},    // every word, any case, in the arguments
		{url.Values{"q": {"sunset"}}, 1},     // a decoded --query64
		{url.Values{"q": {"job-02"}}, 10},    // the id
		{url.Values{"q": {"red sunset"}}, 0}, // all words must match one job
		{url.Values{"type": {"reshoot"}, "state": {"active"}}, 1},
	}
	for _, c := range cases {
		if got := buildJobsPage(jobs, parseJobsQuery(c.v)).Matched; got != c.want {
			t.Errorf("%v: %d jobs, want %d", c.v, got, c.want)
		}
	}
}

// a row shows a short form of long arguments and inputs: the page stays
// small however big a job's recipe or path list is
func TestJobRowIsBrief(t *testing.T) {
	paths := make([]string, 400)
	for i := range paths {
		paths[i] = fmt.Sprintf("C:/media/clip-%03d.mp4", i)
	}
	j := jobqueue.Job{ID: "x", Command: "ingest", Arguments: []string{"--meta", strings.Repeat("r", 5000)}, Input: strings.Join(paths, "\n")}
	var row bytes.Buffer
	if err := renderer.Templates().ExecuteTemplate(&row, "jobRow", &j); err != nil {
		t.Fatal(err)
	}
	html := row.String()
	if len(html) > 6000 {
		t.Fatalf("row is %d bytes", len(html))
	}
	if !strings.Contains(html, "clip-004.mp4") || strings.Contains(html, "clip-005.mp4") || !strings.Contains(html, "and 395 more") {
		t.Fatalf("paths not cut down:\n%s", html)
	}

	var page bytes.Buffer
	p := buildJobsPage(append(pageJobs(60), j), parseJobsQuery(url.Values{"page": {"2"}}))
	if err := renderer.Templates().ExecuteTemplate(&page, "jobs", p); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(page.String(), `window.jobsPageData = {"page":2,"pages":2,"pageSize":50,"total":61,"matched":61`) {
		t.Fatalf("page data missing")
	}
	if strings.Count(page.String(), `class="jobs-row"`) != 11 {
		t.Fatalf("page 2 should render 11 rows")
	}
}

// A workflow run's jobs are one entry under a header, wherever its jobs sit
// among the others, with counts for the whole run.
func TestJobsPageGroupsWorkflowRuns(t *testing.T) {
	jobs := pageJobs(12) // job-011 (newest) ... job-000
	for _, i := range []int{2, 5, 6} {
		jobs[i].WorkflowID = "run-a"
	}
	jobs[2].State, jobs[5].State, jobs[6].State = jobqueue.StateInProgress, jobqueue.StateError, jobqueue.StateCompleted
	jobs[9].WorkflowID = "alone" // one job: not a group
	p := buildJobsPage(jobs, parseJobsQuery(url.Values{}))
	if len(p.Entries) != 10 || len(p.Jobs) != 12 || p.Matched != 12 {
		t.Fatalf("%d entries, %d jobs, %d matched", len(p.Entries), len(p.Jobs), p.Matched)
	}
	e := p.Entries[2]
	if e.Group == nil || len(e.Jobs) != 3 || e.Jobs[0].ID != jobs[2].ID {
		t.Fatalf("entry 2 = %+v", e)
	}
	g := e.Group
	if g.Total != 3 || g.Done != 1 || g.Running != 1 || g.Failed != 1 || !g.Active || g.State != jobqueue.StateInProgress || g.Shown != 3 {
		t.Errorf("group = %+v", g)
	}
	for i, e := range p.Entries {
		if i != 2 && (e.Group != nil || len(e.Jobs) != 1) {
			t.Errorf("entry %d = %+v", i, e)
		}
	}
	// a filter shows the matching jobs of the run; the counts stay the run's
	f := buildJobsPage(jobs, parseJobsQuery(url.Values{"state": {"4"}}))
	if len(f.Entries) != 1 || f.Entries[0].Group == nil || f.Entries[0].Group.Shown != 1 || f.Entries[0].Group.Total != 3 {
		t.Errorf("filtered = %+v", f.Entries)
	}
	// group=off: every job on its own row, in the list's order
	flat := buildJobsPage(jobs, parseJobsQuery(url.Values{"group": {"off"}}))
	if len(flat.Entries) != 12 {
		t.Fatalf("flat: %d entries", len(flat.Entries))
	}
	for i, e := range flat.Entries {
		if e.Group != nil || len(e.Jobs) != 1 || e.Jobs[0].ID != jobs[i].ID {
			t.Errorf("flat entry %d = %+v", i, e)
		}
	}
	// the group renders with its header and rows
	var b bytes.Buffer
	if err := renderer.Templates().ExecuteTemplate(&b, "jobEntry", &p.Entries[2]); err != nil {
		t.Fatal(err)
	}
	html := b.String()
	for _, want := range []string{`data-group="run-a"`, "1 of 3 done", "1 running", "1 failed", "Cancel all", `id="` + jobs[5].ID + `"`, `data-workflow="run-a"`} {
		if !strings.Contains(html, want) {
			t.Errorf("group html lacks %q", want)
		}
	}
	if got := groupCommands([]string{"dream", "reshoot", "reshoot", "join-videos"}); got != "dream, 2 reshoot, join-videos" {
		t.Errorf("commands = %q", got)
	}
}
