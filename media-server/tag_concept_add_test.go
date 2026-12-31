package main

import (
	"database/sql"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

func TestConceptFeedbackDuringTraining(t *testing.T) {
	for _, fail := range []bool{false, true} {
		t.Run(map[bool]string{false: "published", true: "failed"}[fail], func(t *testing.T) {
			d := conceptTestLibrary(t, t.TempDir())
			q, ctx := d.Queue, t.Context()
			sel := tasks.ConceptSelection{Label: "parrot", Phrase: "bright plumage", All: true, Negatives: []tasks.ConceptSample{{Path: "private-night.png", Tag: "owl"}}}
			first, err := tasks.QueueTagConcept(ctx, q, "photo", sel)
			if err != nil {
				t.Fatal(err)
			}
			current, err := q.ClaimJob()
			if err != nil || current == nil || current.ID != first.JobID {
				t.Fatal(current, err)
			}
			list, err := tasks.ListTrainedTagConcepts(ctx, q, "photo")
			if err != nil || len(list) != 1 || !list[0].Busy {
				t.Fatal("initial fit unavailable", list, err)
			}
			add := func(positive bool, path string) tasks.TagConcept {
				t.Helper()
				result, err := tasks.AddConceptExamples(ctx, q, "photo", "parrot", positive, []tasks.ConceptSample{{Path: path}})
				if err != nil || !result.Batched || result.RunningJobID != first.JobID || result.JobID == first.JobID {
					t.Fatal(result, err)
				}
				return result
			}
			next := add(false, "private-blue.webp")
			if add(true, "private-blue.webp").JobID != next.JobID || add(false, "private-red.jpg").JobID != next.JobID || len(q.GetJobs()) != 2 {
				t.Fatal("expected one coalesced follow-up")
			}
			if j, _ := q.ClaimJob(); j != nil {
				t.Fatal("overlapping training jobs")
			}
			if fail {
				if err := q.ErrorJob(first.JobID); err != nil {
					t.Fatal(err)
				}
			} else {
				task, _ := tasks.GetTask(current.Command)
				if err := task.Fn(current, q, nil); err != nil {
					t.Fatal(err)
				}
				_, logs, _ := q.JobSnapshot(first.JobID, 50)
				if !strings.Contains(strings.Join(logs, " "), "Validated 2 positive and 1 negative") {
					t.Fatal("running input changed", logs)
				}
			}
			runConceptJob(t, q, next.JobID, jobqueue.StateCompleted)
			status, err := tasks.TagConceptStatus(ctx, q, "photo", "parrot")
			if err != nil || status.RunningJobID != "" || status.JobID != next.JobID || !strings.Contains(strings.Join(status.Logs, " "), "Validated 1 positive and 2 negative") {
				t.Fatal("wrong final batch", status, err)
			}
		})
	}
}

func TestConcurrentConceptFeedback(t *testing.T) {
	d := conceptTestLibrary(t, t.TempDir())
	ctx, q := t.Context(), d.Queue
	sel := tasks.ConceptSelection{Label: "parrot", Phrase: "bright plumage", All: true, Negatives: []tasks.ConceptSample{{Path: "private-night.png", Tag: "owl"}}}
	first, err := tasks.QueueTagConcept(ctx, q, "photo", sel)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.DB.Exec("INSERT INTO media(path) VALUES('one.png'),('two.png'),('three.png')"); err != nil {
		t.Fatal(err)
	}
	results := make(chan error, 3)
	for _, path := range []string{"one.png", "two.png", "three.png"} {
		go func() {
			_, err := tasks.AddConceptExamples(ctx, q, "photo", "parrot", true, []tasks.ConceptSample{{Path: path}})
			results <- err
		}()
	}
	for range 3 {
		if err := <-results; err != nil {
			t.Error(err)
		}
	}
	status, err := tasks.TagConceptStatus(ctx, q, "photo", "parrot")
	if err != nil || status.JobID != first.JobID || len(q.GetJobs()) != 1 || len(status.Selection.Positives) != 3 {
		t.Fatal("concurrent additions lost or queued more than once", status, err)
	}
}

func TestTagConceptPalette(t *testing.T) {
	root := t.TempDir()
	d := conceptTestLibrary(t, root)
	handler := tagConceptHandler(d)
	list := func(h http.HandlerFunc, mode string) []tasks.TrainedTagConcept {
		t.Helper()
		rr := postJSON(h, map[string]any{"action": "list", "mode": mode})
		var got struct{ Concepts []tasks.TrainedTagConcept }
		if rr.Code != 200 || json.Unmarshal(rr.Body.Bytes(), &got) != nil || got.Concepts == nil {
			t.Fatalf("list: %d %s", rr.Code, rr.Body.String())
		}
		return got.Concepts
	}
	add := func(label string, positive bool, want int, paths ...string) tasks.TagConcept {
		t.Helper()
		var samples []tasks.ConceptSample
		for _, path := range paths {
			samples = append(samples, tasks.ConceptSample{Path: path, Positive: !positive, Tag: "spoofed"})
		}
		rr := postJSON(handler, map[string]any{"action": "add", "label": label, "mode": "photo", "positive": positive, "samples": samples})
		var s tasks.TagConcept
		if rr.Code != want || want == 202 && (json.Unmarshal(rr.Body.Bytes(), &s) != nil || s.Selection == nil || s.JobID == "") {
			t.Fatalf("add: %d %s", rr.Code, rr.Body.String())
		}
		return s
	}
	if len(list(handler, "photo")) != 0 {
		t.Fatal("untrained tag listed")
	}
	add("parrot", true, 400, "private-blue.webp")
	selection := tasks.ConceptSelection{Label: "parrot", Phrase: "bright plumage", All: true, Negatives: []tasks.ConceptSample{{Path: "private-night.png", Tag: "owl"}}, Positives: []tasks.ConceptSample{{Path: "private-blue.webp", Tag: "parrot", Positive: true}}}
	rr := postJSON(handler, map[string]any{"action": "train", "label": "parrot", "mode": "photo", "selection": selection})
	var initial tasks.TagConcept
	if rr.Code != 202 || json.Unmarshal(rr.Body.Bytes(), &initial) != nil {
		t.Fatal(rr.Body.String())
	}
	runConceptJob(t, d.Queue, initial.JobID, jobqueue.StateCompleted)
	// Recreate the database connection and task queue as at server startup.
	var filename string
	if err := d.DB.QueryRow("SELECT file FROM pragma_database_list WHERE name='main'").Scan(&filename); err != nil {
		t.Fatal(err)
	}
	db, err := sql.Open("sqlite", filename)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	q := jobqueue.NewQueueWithDB(db)
	defer q.Close()
	d = &Dependencies{DB: db, Queue: q}
	handler = tagConceptHandler(d)
	entries := list(handler, "photo")
	if len(entries) != 1 || entries[0].Label != "parrot" || entries[0].Phrase != "bright plumage" || entries[0].Busy || entries[0].Temporal {
		t.Fatal(entries)
	}
	if len(list(handler, "video")) != 0 || len(list(tagConceptHandler(conceptTestLibrary(t, root)), "photo")) != 0 {
		t.Fatal("leaked another mode or library")
	}
	add("owl", true, 400, "private-blue.webp")
	add("parrot", true, 400, "not-in-library.jpg")
	add("parrot", false, 400, "private-red.jpg")  // would leave no positive samples
	add("parrot", true, 400, "private-night.png") // would leave no negatives
	if _, err := d.DB.Exec("INSERT INTO media(path) VALUES('new.png')"); err != nil {
		t.Fatal(err)
	}
	model := tasks.TextSearchModel()
	v := make([]float32, model.Dim)
	v[4] = 1
	if err := media.UpsertEmbedding(d.DB, "new.png", model.ID, v, 1); err != nil {
		t.Fatal(err)
	}
	added := add("parrot", true, 202, "new.png", "new.png")
	sel := added.Selection
	if !sel.All || len(sel.Positives) != 2 || len(sel.Negatives) != 1 || sel.Positives[0].Manual || !sel.Positives[1].Manual || !sel.Positives[1].Positive || sel.Positives[1].Tag != "" {
		t.Fatalf("lost exceptions or repeated addition: %+v", sel)
	}
	if !list(handler, "photo")[0].Busy {
		t.Fatal("queued concept not busy")
	}
	changed := add("parrot", false, 202, "new.png")
	restored := add("parrot", true, 202, "new.png")
	if !changed.Batched || !restored.Batched || changed.JobID != added.JobID || restored.JobID != added.JobID || len(changed.Selection.Negatives) != 2 || len(restored.Selection.Negatives) != 1 {
		t.Fatal("pending corrections should share one job and the last label should win")
	}
	runConceptJob(t, d.Queue, added.JobID, jobqueue.StateCompleted)
	// An unrelated, untagged photo is now searchable without assigning any tag.
	hits, err := tasks.SearchByText(t.Context(), d.DB, selection.Phrase, 10, nil)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, hit := range hits {
		found = found || hit.Path == "new.png"
	}
	if !found {
		t.Fatal("new positive did not reach classifier", hits)
	}
	neg := add("parrot", false, 202, "private-red.jpg")
	if len(neg.Selection.Positives) != 3 || len(neg.Selection.Negatives) != 2 || neg.Selection.Positives[1].Path != "new.png" || neg.Selection.Positives[2].Manual || !neg.Selection.Negatives[1].Manual {
		t.Fatalf("bad All exception: %+v", neg.Selection)
	}
	runConceptJob(t, d.Queue, neg.JobID, jobqueue.StateCompleted)
	restore := add("parrot", true, 202, "private-red.jpg")
	if len(restore.Selection.Positives) != 2 || len(restore.Selection.Negatives) != 1 {
		t.Fatal(restore.Selection)
	}
	runConceptJob(t, d.Queue, restore.JobID, jobqueue.StateCompleted)
	change := add("parrot", false, 202, "new.png")
	if len(change.Selection.Positives) != 1 || len(change.Selection.Negatives) != 2 || change.Selection.Negatives[1].Positive || !change.Selection.Negatives[1].Manual {
		t.Fatal(change.Selection)
	}
	runConceptJob(t, d.Queue, change.JobID, jobqueue.StateCompleted)
	var count int
	if err := d.DB.QueryRow("SELECT COUNT(*) FROM media_tag_by_category WHERE media_path='new.png'").Scan(&count); err != nil || count != 0 {
		t.Fatal("changed actual assignments")
	}
	// If the item is tagged later the explicit negative still takes precedence.
	if _, err := d.DB.Exec("INSERT INTO media_tag_by_category(media_path,tag_label,category_label,time_stamp) VALUES ('new.png','parrot','birds',0)"); err != nil {
		t.Fatal(err)
	}
	sel = change.Selection
	resolved, err := tasks.ResolveConceptSamples(t.Context(), d.DB, "photo", sel.Label, true, sel.Positives, sel.Negatives)
	if err != nil || len(resolved) != 3 {
		t.Fatal(resolved, err)
	}
	for _, s := range resolved {
		if s.Path == "new.png" && s.Positive {
			t.Fatal("tag overrode explicit negative")
		}
	}
	current, err := tasks.TagConceptStatus(t.Context(), d.Queue, "photo", "parrot")
	if err != nil || len(current.Selection.Positives) != 2 || current.Selection.Positives[1].Path != "new.png" || current.Selection.Positives[1].Manual {
		t.Fatalf("missing dynamic All exception: %+v, %v", current.Selection, err)
	}
	// Worker checks all paths again if the library changes while queued.
	queued := add("parrot", false, 202, "new.png")
	if _, err := d.DB.Exec("DELETE FROM media WHERE path='new.png'"); err != nil {
		t.Fatal(err)
	}
	runConceptJob(t, d.Queue, queued.JobID, jobqueue.StateError)
	if len(list(handler, "photo")) != 1 {
		t.Fatal("worker error removed previous model")
	}
}
