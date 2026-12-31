package tasks

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
)

func TestScriptConceptPalette(t *testing.T) {
	ctx := t.Context()
	root := t.TempDir()
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(root, "config.json"))
	db := candidateDB(t)
	q := jobqueue.NewQueueWithDB(db)
	t.Cleanup(q.Close)
	dir := filepath.Join(root, "video-concepts")
	if err := os.MkdirAll(filepath.Join(dir, "examples"), 0700); err != nil {
		t.Fatal(err)
	}
	phrase := "original phrase"
	name := strings.Repeat("1", 64)
	publishTestConcept(t, dir, name, phrase, 0)
	list := func() []TrainedTagConcept {
		result, err := ListTrainedTagConcepts(ctx, q, "video")
		if err != nil {
			t.Fatal(err)
		}
		return result
	}
	if len(list()) != 0 {
		t.Fatal("model with no examples should remain search-only")
	}
	path := filepath.Join(dir, name+".json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var data map[string]any
	if err = json.Unmarshal(raw, &data); err != nil {
		t.Fatal(err)
	}
	delete(data, "Models")
	data["modelSha256"] = fmt.Sprintf("%x", sha256.Sum256(raw))
	unit := func(i int) []float32 { v := make([]float32, 1024); v[i] = 1; return v }
	data["examples"] = []any{map[string]any{"positive": true, "linear": unit(0)}, map[string]any{"positive": false, "linear": unit(1)}}
	archive, err := json.Marshal(data)
	if err != nil {
		t.Fatal(err)
	}
	archivePath := filepath.Join(dir, "examples", name+".json")
	if err = os.WriteFile(archivePath, archive, 0600); err != nil {
		t.Fatal(err)
	}
	if got := list(); len(got) != 1 || got[0].Label != phrase || got[0].Busy {
		t.Fatal(got)
	}
	source, err := findScriptConcept(ctx, q, phrase)
	if err != nil {
		t.Fatal(err)
	}
	base, original, current, err := source.readExamples()
	if err != nil || len(base) != 2 || !base[0].positive || base[1].positive {
		t.Fatal("invalid training base", err)
	}
	if _, err = AddConceptExamples(ctx, q, "video", phrase, false, []ConceptSample{{Path: "missing.mp4"}}); err == nil {
		t.Fatal("accepted a missing file")
	}

	// Optionally run the complete installed encoder against synthetic footage.
	// No state from the user's library or original model is used.
	smoke := os.Getenv("LOWKEY_MOMENT_SMOKE") == "1"
	clip := "cat.mkv"
	if smoke {
		prev := appconfig.Get()
		t.Cleanup(func() { appconfig.Set(prev) })
		appconfig.Set(appconfig.Config{OnnxFileTimeoutSeconds: 120})
		clip = filepath.Join(root, "sample.mp4")
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", clip); err != nil {
			t.Fatal(err)
		}
		cmd := exec.CommandContext(ctx, deps.MustBundled("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=5:rate=12:size=256x160", "-c:v", "mpeg4", clip)
		if b, e := cmd.CombinedOutput(); e != nil {
			t.Fatal(e, string(b))
		}
	}
	sample := conceptSample(clip, "", 0, false)
	queued, err := AddConceptExamples(ctx, q, "video", phrase, false, []ConceptSample{sample})
	if err != nil || queued.JobID == "" || !list()[0].Busy {
		t.Fatal(queued, err)
	}
	for _, positive := range []bool{true, false} {
		edit, err := AddConceptExamples(ctx, q, "video", phrase, positive, []ConceptSample{sample})
		if err != nil || !edit.Batched || edit.JobID != queued.JobID || (len(edit.Selection.Positives) == 1) != positive {
			t.Fatal("script edits should share one pending job", edit, err)
		}
		queued = edit
	}
	j, err := q.ClaimJob()
	if err != nil || j == nil || j.ID != queued.JobID {
		t.Fatal(j, err)
	}
	sel := queued.Selection
	feedback, err := resolveConceptSamples(ctx, db, "video", phrase, false, sel.Positives, sel.Negatives, true)
	if err != nil || len(feedback) != 1 || feedback[0].Positive || *feedback[0].TimeStamp != 0 {
		t.Fatal(feedback, err)
	}
	if smoke {
		if err = trainTagConceptTask(j, q, nil); err != nil {
			t.Fatal(err)
		}
	} else {
		// Exercise binding a replacement classifier to the original archive.
		next, err := source.bind(raw, original, current)
		if err != nil {
			t.Fatal(err)
		}
		if err = saveConceptFile(path, next); err != nil {
			t.Fatal(err)
		}
		if err = q.CompleteJob(j.ID); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := source.bind(raw, original, current); err == nil {
		t.Fatal("allowed overwriting a newer model")
	}
	_, origin, latest, err := source.readExamples()
	if err != nil || origin != original || latest == current {
		t.Fatal("lost original training features", err)
	}
	// Link the script to a different tag while keeping the original phrase and feedback.
	sel.Label = "p"
	linked, err := json.Marshal(TagConcept{Selection: sel, JobID: j.ID})
	if err != nil {
		t.Fatal(err)
	}
	if err = saveConceptFile(source.files.selection, linked); err != nil {
		t.Fatal(err)
	}
	if got := list(); len(got) != 1 || got[0].Label != "p" || got[0].Phrase != phrase {
		t.Fatal(got)
	}
	status, err := TagConceptStatus(ctx, q, "video", "p")
	if err != nil || !status.BaseExamples || status.TrainedAt == "" || len(status.Selection.Negatives) != 1 {
		t.Fatal(status, err)
	}
	// A linked trigger can even be changed to its own tag name. The
	// standalone feature archive still uses the original phrase and digest.
	linkedModels, err := ListManagedConcepts(ctx, q, "p")
	if err != nil || len(linkedModels) != 1 || linkedModels[0].Origin != "script" {
		t.Fatal(linkedModels, err)
	}
	if err := ChangeManagedConcept(ctx, q, "video", linkedModels[0].ID, "rename", "p"); err != nil {
		t.Fatal(err)
	}
	source, err = findScriptConcept(ctx, q, "p")
	if err != nil || source.phrase != "p" || source.original != phrase {
		t.Fatal(source, err)
	}
	if _, _, digest, err := source.readExamples(); err != nil || digest != latest {
		t.Fatal("rename changed the archive binding", err)
	}
	status, err = TagConceptStatus(ctx, q, "video", "p")
	if err != nil || !status.BaseExamples || status.Selection.Phrase != "p" {
		t.Fatal("lost link when trigger and tag match", err)
	}
	replacement := []byte(strings.Replace(string(raw), phrase, "p", 1))
	bound, err := source.bind(replacement, original, latest)
	if err != nil || saveConceptFile(path, bound) != nil {
		t.Fatal(err)
	}
	if _, _, _, err := source.readExamples(); err != nil {
		t.Fatal("feedback broke renamed archive", err)
	}
	updated, err := AddConceptExamples(ctx, q, "video", "p", true, []ConceptSample{sample})
	if err != nil || updated.Selection.Label != "p" || len(updated.Selection.Negatives) != 0 || len(updated.Selection.Positives) != 1 {
		t.Fatal("reclassification failed", err)
	}
	j, err = q.ClaimJob()
	if err != nil || j == nil || j.Input != "p" || j.ID != updated.JobID {
		t.Fatal(j, err)
	}
	if err = q.CompleteJob(j.ID); err != nil {
		t.Fatal(err)
	}
	edited := *updated.Selection
	edited.Positives = []ConceptSample{conceptSample("dog.MP4", "p", 1.5, true)}
	req, err := QueueTagConcept(ctx, q, "video", edited)
	if err != nil || !req.BaseExamples || len(list()) != 1 {
		t.Fatal(req, err)
	}
	tagged, err := resolveConceptSamples(ctx, db, "video", edited.Label, false, edited.Positives, nil, true)
	if err != nil || len(tagged) != 1 || !tagged[0].Positive {
		t.Fatal(tagged, err)
	}
	if err := os.WriteFile(archivePath, []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := source.readExamples(); err == nil {
		t.Fatal("accepted wrong example archive")
	}
	if err := q.CancelJob(req.JobID); err != nil {
		t.Fatal(err)
	}
	models, err := ListManagedConcepts(ctx, q, "p")
	if err != nil || len(models) != 1 || models[0].Phrase != "p" {
		t.Fatal(models, err)
	}
	if err := ChangeManagedConcept(ctx, q, "video", models[0].ID, "delete", ""); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{path, archivePath, source.files.selection, triggerPath(path)} {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Fatal("installed script artifact remains", p, err)
		}
	}
}
