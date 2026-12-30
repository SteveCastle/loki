package main

import (
	"bytes"
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/appconfig"
	depspkg "github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

// Exercise real decoding, temporal fitting and publication via the queue
// when the local motion runtime is installed. Only generated footage is used.
func TestTagConceptVideoInstalled(t *testing.T) {
	if os.Getenv("LOWKEY_MOMENT_SMOKE") != "1" {
		t.Skip("requires installed Clipstral and ffmpeg")
	}
	previous := appconfig.Get()
	t.Cleanup(func() { appconfig.Set(previous) })
	appconfig.Set(appconfig.Config{OnnxFileTimeoutSeconds: 120})
	root := t.TempDir()
	d := conceptTestLibrary(t, root)
	addVideo := func(video, tag string) {
		t.Helper()
		if _, err := d.DB.Exec("insert into media(path) values(?)", video); err != nil {
			t.Fatal(err)
		}
		if _, err := d.DB.Exec("insert into media_tag_by_category(media_path,tag_label,category_label,time_stamp) values(?,?,'birds',3.5)", video, tag); err != nil {
			t.Fatal(err)
		}
	}
	// A tagged file can exist and still be undecodable. The other parrot
	// and owl should suffice for both the linear and temporal classifiers.
	broken := filepath.Join(root, "broken.mp4")
	if err := os.WriteFile(broken, []byte("invalid video"), 0600); err != nil {
		t.Fatal(err)
	}
	addVideo(broken, "parrot")
	for i, tag := range []string{"parrot", "owl"} {
		video := filepath.Join(root, tag+".mp4")
		pattern := []string{"testsrc2", "smptebars"}[i]
		cmd := exec.CommandContext(t.Context(), depspkg.MustBundled("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", pattern+"=duration=6:rate=12:size=256x160", "-c:v", "mpeg4", video)
		if b, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("fixture %v %s", err, b)
		}
		addVideo(video, tag)
	}
	handler := tagConceptHandler(d)
	rr := postJSON(handler, map[string]any{"action": "examples", "mode": "video", "label": "parrot", "random": true, "limit": 1})
	var page tasks.ConceptCandidates
	if rr.Code != 200 || json.Unmarshal(rr.Body.Bytes(), &page) != nil || len(page.Samples) != 1 || page.Samples[0].Tag != "owl" || page.Samples[0].TimeStamp == nil || *page.Samples[0].TimeStamp != 3.5 {
		t.Fatal(rr.Body.String())
	}
	sel := tasks.ConceptSelection{Label: "parrot", Phrase: "moving test", All: true, Negatives: page.Samples, Temporal: true}
	train := func() string {
		t.Helper()
		rr := postJSON(handler, map[string]any{"action": "train", "mode": "video", "label": "parrot", "selection": sel})
		var status tasks.TagConcept
		if rr.Code != http.StatusAccepted || json.Unmarshal(rr.Body.Bytes(), &status) != nil || status.JobID == "" {
			t.Fatal(rr.Body.String())
		}
		return status.JobID
	}
	first := train()
	runConceptJob(t, d.Queue, first, jobqueue.StateCompleted)
	_, logs, ok := d.Queue.JobSnapshot(first, 60)
	warned := false
	for _, line := range logs {
		if strings.Contains(strings.ToLower(line), "skip") && strings.Contains(line, "broken.mp4") {
			warned = true
			break
		}
	}
	if !ok || !warned {
		t.Fatalf("expected a warning naming the skipped video, got %v", logs)
	}
	files, err := filepath.Glob(filepath.Join(root, "video-concepts", "tag-*.json"))
	if err != nil || len(files) != 1 {
		t.Fatal(files, err)
	}
	b, err := os.ReadFile(files[0])
	if err != nil || !bytes.Contains(b, []byte(`"temporal"`)) || bytes.Contains(b, []byte(".mp4")) {
		t.Fatal("expected a portable temporal model", err)
	}

	// Keep the assignment and media record valid. Only decoding the sole
	// negative fails, so retraining must reject a one-class result.
	if err := os.WriteFile(filepath.Join(root, "owl.mp4"), []byte("invalid video"), 0600); err != nil {
		t.Fatal(err)
	}
	second := train()
	if second == first {
		t.Fatal("retraining did not create a new job")
	}
	runConceptJob(t, d.Queue, second, jobqueue.StateError)
	_, logs, ok = d.Queue.JobSnapshot(second, 60)
	if !ok || len(logs) == 0 || !strings.Contains(strings.ToLower(logs[len(logs)-1]), "negative") {
		t.Fatalf("expected an explanation of the missing negative class, got %v", logs)
	}
	after, err := os.ReadFile(files[0])
	if err != nil || !bytes.Equal(b, after) {
		t.Fatalf("failed retraining changed the previously published temporal model: %v", err)
	}
}

// Both the library and the application state directory are private to
// this test. No source images, models or external encoders are needed.
func conceptTestLibrary(t *testing.T, root string) *Dependencies {
	t.Helper()
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(root, "config.json"))
	db, err := sql.Open("sqlite", filepath.Join(t.TempDir(), "library.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	db.SetMaxOpenConns(1)
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	_, err = db.Exec(`INSERT INTO category(label) VALUES('birds');
		INSERT INTO tag(label,category_label) VALUES ('parrot','birds'),('owl','birds')`)
	if err != nil {
		t.Fatal(err)
	}
	model := tasks.TextSearchModel()
	for i, name := range []string{"private-red.jpg", "private-night.png", "private-blue.webp"} {
		tag := "parrot"
		if i == 1 {
			tag = "owl"
		}
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", name); err != nil {
			t.Fatal(err)
		}
		if _, err := db.Exec("INSERT INTO media_tag_by_category(media_path,category_label,tag_label,time_stamp) VALUES (?,'birds',?,0)", name, tag); err != nil {
			t.Fatal(err)
		}
		v := make([]float32, model.Dim)
		v[i] = 1
		if err := media.UpsertEmbedding(db, name, model.ID, v, 1); err != nil {
			t.Fatal(err)
		}
	}
	q := jobqueue.NewQueueWithDB(db)
	t.Cleanup(q.Close)
	return &Dependencies{DB: db, Queue: q}
}

func runConceptJob(t *testing.T, q *jobqueue.Queue, id string, want jobqueue.JobState) {
	t.Helper()
	j, err := q.ClaimJob()
	if err != nil || j == nil || j.ID != id || j.Command != "train-tag-concept" {
		t.Fatalf("claim %q: %+v, %v", id, j, err)
	}
	task, ok := tasks.GetTask(j.Command)
	if !ok {
		t.Fatal("missing concept task registration")
	}
	err = task.Fn(j, q, nil)
	snapshot, logs, ok := q.JobSnapshot(id, 30)
	if !ok || snapshot.State != want || (err == nil) != (want == jobqueue.StateCompleted) || len(logs) == 0 {
		t.Fatalf("state=%v logs=%v err=%v", snapshot.State, logs, err)
	}
	if want == jobqueue.StateCompleted && (snapshot.ProgressTotal == 0 || snapshot.ProgressDone != snapshot.ProgressTotal) {
		t.Fatalf("incomplete progress %d/%d", snapshot.ProgressDone, snapshot.ProgressTotal)
	}
}

func TestTagConceptTrainingAPI(t *testing.T) {
	root := t.TempDir()
	deps := conceptTestLibrary(t, root)
	handler := tagConceptHandler(deps)
	fetch := func(handler http.HandlerFunc, action, mode string, selection *tasks.ConceptSelection) tasks.TagConcept {
		t.Helper()
		rr := postJSON(handler, map[string]any{"action": action, "mode": mode, "label": "parrot", "selection": selection})
		want := http.StatusOK
		if action == "train" {
			want = http.StatusAccepted
		}
		var status tasks.TagConcept
		if rr.Code != want || json.Unmarshal(rr.Body.Bytes(), &status) != nil {
			t.Fatalf("%s returned %d: %s", action, rr.Code, rr.Body.String())
		}
		return status
	}
	status := func() tasks.TagConcept { return fetch(handler, "status", "photo", nil) }
	if got := status(); got.Selection != nil || got.JobID != "" || got.TrainedAt != "" {
		t.Fatal(got)
	}
	examples := func(positive bool) []tasks.ConceptSample {
		t.Helper()
		rr := postJSON(handler, map[string]any{"action": "examples", "mode": "photo", "label": "parrot", "positive": positive})
		var page tasks.ConceptCandidates
		if rr.Code != http.StatusOK || json.Unmarshal(rr.Body.Bytes(), &page) != nil || page.Category != "birds" || page.Total != len(page.Samples) {
			t.Fatalf("bad examples %d: %s", rr.Code, rr.Body.String())
		}
		return page.Samples
	}
	pos, neg := examples(true), examples(false)
	if len(pos) != 2 || len(neg) != 1 || !pos[0].Positive || neg[0].Positive {
		t.Fatal(pos, neg)
	}
	sel := tasks.ConceptSelection{Label: "parrot", Phrase: "bright plumage", All: true, Negatives: neg}
	train := func() tasks.TagConcept { return fetch(handler, "train", "photo", &sel) }
	first := train()
	if first.JobID == "" || first.State == nil || *first.State != jobqueue.StatePending {
		t.Fatal(first)
	}
	if queued, _, ok := deps.Queue.JobSnapshot(first.JobID, 0); !ok || queued.Input != "parrot" || strings.Contains(strings.Join(queued.Arguments, " "), "private-") {
		t.Fatalf("expected a queue reference to the selection: %+v", queued)
	}
	if rr := postJSON(handler, map[string]any{"action": "train", "mode": "photo", "label": "parrot", "selection": sel}); rr.Code != 400 {
		t.Fatalf("duplicate job accepted: %s", rr.Body.String())
	}
	runConceptJob(t, deps.Queue, first.JobID, jobqueue.StateCompleted)
	saved := status()
	if saved.Selection == nil || !saved.Selection.All || saved.Selection.Phrase != sel.Phrase || saved.TrainedAt == "" || len(saved.Logs) == 0 || saved.Done != saved.Total {
		t.Fatalf("missing saved selection or training status: %+v", saved)
	}
	if video := fetch(handler, "status", "video", nil); video.Selection != nil {
		t.Fatal("photo selection leaked into video")
	}
	other := conceptTestLibrary(t, root)
	if sibling := fetch(tagConceptHandler(other), "status", "photo", nil); sibling.Selection != nil {
		t.Fatal("selection leaked into another library")
	}
	artifact := func() []byte {
		t.Helper()
		files, err := filepath.Glob(filepath.Join(root, "photo-concepts", "*.json"))
		if err != nil || len(files) != 1 {
			t.Fatalf("published files: %v, %v", files, err)
		}
		b, err := os.ReadFile(files[0])
		if err != nil || bytes.Contains(b, []byte("private-")) || !bytes.Contains(b, []byte(sel.Phrase)) {
			t.Fatalf("bad model artifact: %v", err)
		}
		return b
	}
	firstModel := artifact()
	checkSearch := func(path string) {
		t.Helper()
		hits, err := tasks.SearchByText(t.Context(), deps.DB, sel.Phrase, 10, nil)
		if err != nil || len(hits) == 0 {
			t.Fatalf("trained phrase was not searchable: %v, %v", hits, err)
		}
		if path != "" && hits[0].Path != path {
			t.Fatalf("top result after retraining: %v, want %q", hits, path)
		}
		for _, hit := range hits {
			if hit.Path == neg[0].Path {
				t.Fatalf("learned negative passed the decision boundary: %v", hits)
			}
		}
	}
	checkSearch("")
	conflicting := tasks.ConceptSelection{Label: "owl", Phrase: "BRIGHT-plumage", All: true, Negatives: pos}
	if rr := postJSON(handler, map[string]any{"action": "train", "mode": "photo", "label": "owl", "selection": conflicting}); rr.Code != 400 {
		t.Fatalf("accepted a conflicting normalized phrase: %d %s", rr.Code, rr.Body.String())
	}
	// Retrain with only one of the two positive examples. The other
	// positive occupied an independent axis, so the learned head changes.
	sel = *saved.Selection
	sel.All = false
	sel.Positives = pos[:1]
	second := train()
	if second.JobID == first.JobID || second.TrainedAt == "" {
		t.Fatal(second)
	}
	runConceptJob(t, deps.Queue, second.JobID, jobqueue.StateCompleted)
	secondModel := artifact()
	if bytes.Equal(firstModel, secondModel) {
		t.Fatal("retraining did not replace classifier")
	}
	checkSearch(pos[0].Path)
	if got := status(); got.Selection == nil || got.Selection.All || len(got.Selection.Positives) != 1 || got.JobID != second.JobID {
		t.Fatal(got)
	}
	// A stale assignment between submission and execution must fail in
	// the worker, leaving the previously published classifier intact.
	third := train()
	if _, err := deps.DB.Exec("DELETE FROM media_tag_by_category WHERE tag_label='owl'"); err != nil {
		t.Fatal(err)
	}
	runConceptJob(t, deps.Queue, third.JobID, jobqueue.StateError)
	failed := status()
	if failed.Error == "" || failed.TrainedAt == "" || failed.State == nil || *failed.State != jobqueue.StateError || !bytes.Equal(secondModel, artifact()) {
		t.Fatalf("failure did not preserve trained state: %+v", failed)
	}
	checkSearch(pos[0].Path)
}

func TestTagConceptInvalidRequests(t *testing.T) {
	root := t.TempDir()
	deps := conceptTestLibrary(t, root)
	handler := tagConceptHandler(deps)
	if rr := getJSON(handler, "/"); rr.Code != http.StatusMethodNotAllowed {
		t.Fatal(rr.Code)
	}
	for _, body := range []string{
		`{}`, `{"action":"status","label":"parrot","mode":"photo"} {}`,
		`{"action":"status","mode":"photo","label":"parrot","db":"other.db"}`,
		`{"action":"examples","label":"parrot","mode":"text"}`,
		`{"action":"examples","label":"parrot","mode":"video","random":true,"positive":true}`,
		`{"action":"examples","label":"parrot","mode":"video","limit":101}`,
		`{"action":"train","label":"parrot","mode":"photo","selection":{"label":"owl"}}`,
		`{"action":"train","label":"parrot","mode":"photo","selection":{"label":"parrot","phrase":"phrase","all":true,"negatives":[]}}`,
		`{"action":"train","label":"parrot","mode":"photo","selection":{"label":"parrot","phrase":"phrase","all":true,"temporal":true,"negatives":[{"path":"x.jpg"}]}}`,
		`{"action":"train","label":"parrot","mode":"photo","selection":{"label":"parrot","phrase":"!!!","all":true,"negatives":[{"path":"x.jpg"}]}}`,
	} {
		rr := httptest.NewRecorder()
		handler(rr, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body)))
		if rr.Code != http.StatusBadRequest {
			t.Fatalf("%s: %d %s", body, rr.Code, rr.Body.String())
		}
	}
	if len(deps.Queue.GetJobs()) != 0 {
		t.Fatal("rejected request queued work")
	}
	mismatch := tagConceptHandler(&Dependencies{Queue: deps.Queue})
	if rr := postJSON(mismatch, map[string]string{"action": "status", "mode": "photo", "label": "parrot"}); rr.Code != http.StatusServiceUnavailable {
		t.Fatalf("accepted a queue from another library: %d", rr.Code)
	}
}
