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

func TestConceptStaleNegativeAssignments(t *testing.T) {
	ctx, db := t.Context(), candidateDB(t)
	if _, err := db.Exec(`INSERT INTO media_tag_by_category VALUES
		('mouse.webm','a','pets',-1), ('cat.mkv','b','pets',12.375);
		DELETE FROM media_tag_by_category WHERE media_path='cat.mkv' AND tag_label='a';
		DELETE FROM media WHERE path='bird.mov'`); err != nil {
		t.Fatal(err)
	}
	auto := func(path, tag string, sec float64) ConceptSample {
		return conceptSample(path, tag, sec, false)
	}
	manual := auto("cat.mkv", "", 19)
	manual.Manual = true
	pinned := auto("cat.mkv", "b", 12.375)
	pinned.Pinned = true
	samples := []ConceptSample{
		auto("bird.mov", "outside", 1), // stale even if the assignment survived
		auto("cat.mkv", "a", 1),        // a different tag still owns the same instant
		auto("mouse.webm", "a", 0),     // first frame
		auto("cat.mkv", "b", 1.01),     // edited timestamp
		manual, pinned,
		auto("mouse.webm", "a", -1), // midpoint
		auto("cat.mkv", "b", 1),
	}
	want := []ConceptSample{samples[2], manual, pinned, samples[6], samples[7]}
	got, err := currentConceptNegatives(ctx, db, "video", "p", samples)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("valid timestamps or curation flags lost: %+v, %v", got, err)
	}
	var logs []string
	rows, err := resolveTrainingSamples(ctx, db, "video", "p", true, nil, samples, false,
		func(line string) { logs = append(logs, line) })
	if err != nil || len(logs) != 1 || !strings.Contains(logs[0], "Skipped 3 ") {
		t.Fatal(rows, logs, err)
	}
	var negatives int
	for _, row := range rows {
		if !row.Positive {
			negatives++
		}
	}
	if negatives != len(want) {
		t.Fatal(rows)
	}
}

func TestConceptDeletedSuggestionDoesNotBlockFeedback(t *testing.T) {
	ctx, db := t.Context(), candidateDB(t)
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(t.TempDir(), "config.json"))
	q := jobqueue.NewQueueWithDB(db)
	t.Cleanup(q.Close)
	deleted := conceptSample("mouse.webm", "a", -1, false)
	kept := conceptSample("cat.mkv", "b", 2, false)
	sel := ConceptSelection{Label: "p", Phrase: "running animal", All: true, Negatives: []ConceptSample{deleted, kept}}
	files, err := tagConceptFiles(ctx, db, "video", sel.Label)
	if err != nil {
		t.Fatal(err)
	}
	if err := files.store(conceptRevision{&sel, "previous"}, nil); err != nil {
		t.Fatal(err)
	}
	publishTestConcept(t, filepath.Dir(files.model), strings.TrimSuffix(filepath.Base(files.model), ".json"), sel.Phrase, 0)
	if _, err := db.Exec(`DELETE FROM media_tag_by_category WHERE media_path='mouse.webm';
		DELETE FROM media WHERE path='mouse.webm'`); err != nil {
		t.Fatal(err)
	}
	status, err := TagConceptStatus(ctx, q, "video", sel.Label)
	if err != nil || !reflect.DeepEqual(status.Selection.Negatives, []ConceptSample{kept}) {
		t.Fatal(status, err)
	}
	add := conceptSample("bird.mov", "", 7, true)
	queued, err := AddConceptExamples(ctx, q, "video", sel.Label, true, []ConceptSample{add})
	if err != nil || queued.JobID == "" || !reflect.DeepEqual(queued.Selection.Negatives, []ConceptSample{kept}) {
		t.Fatal(queued, err)
	}
	stored, err := files.read(q)
	if err != nil || !reflect.DeepEqual(stored.Selection.Negatives, []ConceptSample{kept}) {
		t.Fatal(stored, err)
	}
}
