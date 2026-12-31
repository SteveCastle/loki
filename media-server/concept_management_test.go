package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/tasks"
)

func TestManageConceptAPI(t *testing.T) {
	ctx := t.Context()
	root := t.TempDir()
	d := conceptTestLibrary(t, root)
	api := tagConceptHandler(d)
	list := func(deps *Dependencies, label string) []tasks.ManagedConcept {
		t.Helper()
		r := postJSON(tagConceptHandler(deps), map[string]any{"action": "manage", "label": label})
		var body struct{ Concepts []tasks.ManagedConcept }
		if r.Code != 200 || strings.Contains(r.Body.String(), "private-") || json.Unmarshal(r.Body.Bytes(), &body) != nil || body.Concepts == nil {
			t.Fatalf("inventory %d: %s", r.Code, r.Body.String())
		}
		return body.Concepts
	}
	change := func(id, action, phrase string, want int) {
		t.Helper()
		r := postJSON(api, map[string]any{"action": action, "id": id, "mode": "photo", "phrase": phrase})
		if r.Code != want {
			t.Fatalf("%s %d: %s", action, r.Code, r.Body.String())
		}
	}
	sel := tasks.ConceptSelection{Label: "parrot", Phrase: "bright plumage", All: true, Negatives: []tasks.ConceptSample{{Path: "private-night.png", Tag: "owl"}}}
	first, err := tasks.QueueTagConcept(ctx, d.Queue, "photo", sel)
	if err != nil {
		t.Fatal(err)
	}
	pending := list(d, "parrot")
	if len(pending) != 1 || !pending[0].Busy {
		t.Fatal(pending)
	}
	change(pending[0].ID, "rename", "new name", 400)
	change(pending[0].ID, "delete", "", 400)
	runConceptJob(t, d.Queue, first.JobID, jobqueue.StateCompleted)
	other := conceptTestLibrary(t, root)
	inventory := list(d, "")
	if len(inventory) != 1 || inventory[0].Label != "parrot" || inventory[0].Origin != "tag" || inventory[0].TrainedAt == "" || inventory[0].Busy || len(list(d, "owl")) != 0 || len(list(other, "")) != 0 {
		t.Fatal(inventory)
	}
	id := inventory[0].ID
	if r := postJSON(tagConceptHandler(other), map[string]any{"action": "delete", "id": id, "mode": "photo"}); r.Code != 400 {
		t.Fatal("cross-library mutation accepted")
	}
	change("../bad", "delete", "", 400)
	change(id, "rename", "!!!", 400)
	change(id, "rename", "line\nbreak", 400)
	change(id, "rename", strings.Repeat("x", 121), 400)
	change(id, "rename", "  Blue wings  ", 200)
	change(id, "delete", "", 400)
	renamed := list(d, "parrot")[0]
	if renamed.Phrase != "Blue wings" || renamed.TrainedAt != inventory[0].TrainedAt || renamed.ID == id {
		t.Fatal(renamed)
	}
	status, err := tasks.TagConceptStatus(ctx, d.Queue, "photo", "parrot")
	if err != nil || status.Selection.Phrase != renamed.Phrase || status.JobID != first.JobID {
		t.Fatal(status, err)
	}
	if hits, err := tasks.SearchByText(ctx, d.DB, renamed.Phrase, 10, nil); err != nil || len(hits) == 0 {
		t.Fatal("renamed trigger did not work", hits, err)
	}
	queued, err := tasks.AddConceptExamples(ctx, d.Queue, "photo", "parrot", false, []tasks.ConceptSample{{Path: "private-red.jpg"}})
	if err != nil || queued.Selection.Phrase != renamed.Phrase {
		t.Fatal(queued, err)
	}
	runConceptJob(t, d.Queue, queued.JobID, jobqueue.StateCompleted)
	change(renamed.ID, "delete", "", 400)
	change(list(d, "parrot")[0].ID, "delete", "", 200)
	if len(list(d, "")) != 0 {
		t.Fatal("still listed")
	}
	if got, err := tasks.TagConceptStatus(ctx, d.Queue, "photo", "parrot"); err != nil || got.Selection != nil || got.TrainedAt != "" {
		t.Fatal(got, err)
	}
	if got, err := tasks.ListTrainedTagConcepts(ctx, d.Queue, "photo"); err != nil || len(got) != 0 {
		t.Fatal(got, err)
	}
	for table, count := range map[string]int{"tag": 2, "media": 3, "media_tag_by_category": 3, "media_embedding": 3} {
		var n int
		if err := d.DB.QueryRow("SELECT count(*) FROM " + table).Scan(&n); err != nil || n != count {
			t.Fatal(table, n, err)
		}
	}
	// A fresh fit on the same tag must not inherit the deleted trigger.
	next, err := tasks.QueueTagConcept(ctx, d.Queue, "photo", sel)
	if err != nil || next.Selection.Phrase != sel.Phrase {
		t.Fatal(next, err)
	}
}
