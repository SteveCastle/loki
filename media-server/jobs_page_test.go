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
