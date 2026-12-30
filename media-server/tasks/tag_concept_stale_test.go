package tasks

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
)

// Sibling negatives exclude the entire source if it acquires the target
// tag, even when neither the old negative nor the new palette choice is
// at the timestamp of the new assignment.
func TestConceptPaletteStaleSibling(t *testing.T) {
	for _, tc := range []struct {
		name              string
		all, lastNegative bool
		addPath           string
	}{
		{"curated same source", false, false, "cat.mkv"},
		{"all unrelated addition", true, false, "bird.mov"},
		{"last negative", false, true, "bird.mov"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			root := t.TempDir()
			t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(root, "config.json"))
			db := candidateDB(t)
			q := jobqueue.NewQueueWithDB(db)
			t.Cleanup(q.Close)
			kept := conceptSample("dog.MP4", "p", 1.5, true)
			stale := conceptSample("cat.mkv", "a", 1, false)
			sibling := conceptSample("mouse.webm", "a", -1, false)
			// Explicit choices are independent of the automatic sibling rule,
			// even when they refer to the same source as the stale negative.
			manual := conceptSample("cat.mkv", "", 42, false)
			manual.Manual = true
			sel := ConceptSelection{
				Label: "p", Phrase: "running animal", All: tc.all,
				Positives: []ConceptSample{kept}, Negatives: []ConceptSample{stale},
			}
			if !tc.lastNegative {
				sel.Negatives = append(sel.Negatives, sibling, manual)
			}
			if _, err := ResolveConceptSamples(ctx, db, "video", sel.Label, sel.All, sel.Positives, sel.Negatives); err != nil {
				t.Fatalf("initial curation should be valid: %v", err)
			}
			files, err := tagConceptFiles(ctx, db, "video", sel.Label)
			if err != nil {
				t.Fatal(err)
			}
			if filepath.Dir(files.model) != filepath.Join(root, "video-concepts") {
				t.Fatal("expected isolated concept directory")
			}
			previous, err := json.Marshal(TagConcept{JobID: "previous", Selection: &sel})
			if err != nil {
				t.Fatal(err)
			}
			if err := saveConceptFile(files.selection, previous); err != nil {
				t.Fatal(err)
			}
			publishTestConcept(t, filepath.Dir(files.model), strings.TrimSuffix(filepath.Base(files.model), ".json"), sel.Phrase, 0)

			if _, err := db.Exec("INSERT INTO media_tag_by_category VALUES('cat.mkv','p','pets',6.25)"); err != nil {
				t.Fatal(err)
			}
			// An open editor and an already queued job can both have the
			// pre-tag selection. Viewing it must not rewrite the stored draft.
			status, err := TagConceptStatus(ctx, q, "video", sel.Label)
			if err != nil || len(status.Selection.Negatives) != len(sel.Negatives)-1 {
				t.Fatal("editor did not reconcile the stale negative", err)
			}
			if saved, err := os.ReadFile(files.selection); err != nil || !bytes.Equal(saved, previous) {
				t.Fatal("reading the selection changed the saved draft", err)
			}
			rows, err := ResolveConceptSamples(ctx, db, "video", sel.Label, sel.All, sel.Positives, sel.Negatives)
			if (err != nil) != tc.lastNegative {
				t.Fatal("job did not recheck the stale negative", err)
			}
			for _, row := range rows {
				if row.Path == stale.Path && !row.Positive && !row.Manual {
					t.Fatal("kept an unsafe sibling example")
				}
			}
			add := conceptSample(tc.addPath, "", 12.75, true)
			queued, err := AddConceptExamples(ctx, q, "video", sel.Label, true, []ConceptSample{add})
			if tc.lastNegative {
				if err == nil {
					t.Fatal("queued a classifier without negatives")
				}
				saved, readErr := os.ReadFile(files.selection)
				if readErr != nil || !bytes.Equal(saved, previous) || len(q.GetJobs()) != 0 {
					t.Fatalf("invalid update replaced the old curation or queued work: %v", readErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("stale sibling blocked retraining: %v", err)
			}
			saved, err := files.read(q)
			if err != nil || saved.JobID != queued.JobID || saved.JobID == "previous" || len(q.GetJobs()) != 1 || saved.Selection == nil {
				t.Fatalf("expected a newly queued selection: %+v, %v", saved, err)
			}
			next := saved.Selection
			add.Manual = true
			if next.All != tc.all || !reflect.DeepEqual(next.Positives, []ConceptSample{kept, add}) || !reflect.DeepEqual(next.Negatives, []ConceptSample{sibling, manual}) {
				t.Fatalf("expected only stale negative removed and new positive appended: %+v", next)
			}
			if _, err := ResolveConceptSamples(ctx, db, "video", next.Label, next.All, next.Positives, next.Negatives); err != nil {
				t.Fatalf("worker cannot resolve the refreshed curation: %v", err)
			}
		})
	}
}
