package tasks

import (
	"context"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
)

func thumbnailTestInput(raw string) string {
	return "--items64=" + base64.StdEncoding.EncodeToString([]byte(raw))
}

func thumbnailTestJob(t *testing.T, raw string, paths ...string) (*jobqueue.Queue, *jobqueue.Job) {
	t.Helper()
	db := setupItemOpsDB(t)
	for _, p := range paths {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", p); err != nil {
			t.Fatal(err)
		}
	}
	q, j := newItemOpsJob(t, db, "thumbnail-regenerate", nil, thumbnailTestInput(raw))
	t.Cleanup(q.Close)
	thumbnailRegenerator.RLock()
	before := thumbnailRegenerator.run
	thumbnailRegenerator.RUnlock()
	t.Cleanup(func() { SetThumbnailRegenerator(before) })
	return q, j
}

func TestThumbnailRegenerateSelection(t *testing.T) {
	input := `[{"path":"東京, 1.mp4"},{"path":"東京, 1.mp4","timeStamp":0},{"path":"東京, 1.mp4","timeStamp":2.125},
        {"path":"東京, 1.mp4","timeStamp":2.125},{"path":"not-video.jpg"},{"path":"loop.GIF"},{"path":"voice.ogg"}]`
	q, j := thumbnailTestJob(t, input, "東京, 1.mp4", "loop.GIF", "voice.ogg", "not-video.jpg")
	var calls []previewTarget
	SetThumbnailRegenerator(func(ctx context.Context, db *sql.DB, p string, ts float64, searchPreview bool) error {
		if db != q.Db || ctx != j.Ctx {
			t.Fatal("wrong job database or context")
		}
		calls = append(calls, previewTarget{p, ts, searchPreview})
		return nil
	})
	task, ok := GetTask(j.Command)
	if !ok || !PausesGracefully(j.Command) {
		t.Fatal("task isn't registered for graceful pause")
	}
	if err := task.Fn(j, q, nil); err != nil {
		t.Fatal(err)
	}
	want := []previewTarget{{"東京, 1.mp4", 0, false}, {"東京, 1.mp4", -1, false}, {"東京, 1.mp4", 2.125, false}, {"loop.GIF", 0, false}, {"voice.ogg", 0, false}}
	if !slices.Equal(calls, want) {
		t.Fatalf("preview calls = %v", calls)
	}
	if j.ProgressDone != 5 || j.ProgressTotal != 5 || j.State != jobqueue.StateCompleted {
		t.Fatalf("wrong completion %d/%d state=%v", j.ProgressDone, j.ProgressTotal, j.State)
	}
	if !slices.Equal(j.OutputFiles, []string{"東京, 1.mp4", "loop.GIF", "voice.ogg"}) {
		t.Fatalf("outputs %v", j.OutputFiles)
	}
}

func TestThumbnailRegenerateSearchPreview(t *testing.T) {
	q, j := thumbnailTestJob(t, `[
		{"path":"a.mp4","timeStamp":0,"searchPreview":true},
		{"path":"a.mp4","timeStamp":0},
		{"path":"a.mp4","timeStamp":0,"searchPreview":false},
		{"path":"a.mp4","timeStamp":0,"searchPreview":true},
		{"path":"a.mp4","timeStamp":1.125,"searchPreview":true}
	]`, "a.mp4")
	var calls []previewTarget
	SetThumbnailRegenerator(func(ctx context.Context, db *sql.DB, p string, ts float64, searchPreview bool) error {
		calls = append(calls, previewTarget{p, ts, searchPreview})
		return nil
	})
	if err := thumbnailRegenerateTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	want := []previewTarget{{"a.mp4", -1, true}, {"a.mp4", -1, false}, {"a.mp4", 1.125, true}}
	if !slices.Equal(calls, want) || !slices.Equal(j.OutputFiles, []string{"a.mp4"}) {
		t.Fatalf("calls=%v outputs=%v", calls, j.OutputFiles)
	}
	for _, raw := range []string{`[{"path":"a.mp4","searchPreview":true}]`, `[{"path":"a.mp4","searchPreview":true,"timeStamp":null}]`} {
		if _, err := previewTargets(&jobqueue.Job{Input: thumbnailTestInput(raw)}); err == nil {
			t.Errorf("accepted search preview without timestamp: %q", raw)
		}
	}
}

func TestThumbnailRegenerateRejectInvalid(t *testing.T) {
	for _, raw := range []string{"", `[]`, `null`, `[{"path":"a.jpg"}]`, `[{"path":"a.mp4","timeStamp":-1}]`, `[{"path":"a.mp4","timeStamp":"oops"}]`, `[{"path":"a.mp4"}] false`, `[{"path":"a.mp4"},`} {
		if _, err := previewTargets(&jobqueue.Job{Input: thumbnailTestInput(raw)}); err == nil {
			t.Errorf("accepted %q", raw)
		}
	}
	if _, err := previewTargets(&jobqueue.Job{Input: "--items64=???"}); err == nil {
		t.Fatal("accepted malformed base64")
	}
}

func TestThumbnailRegenerateMissingAndPartial(t *testing.T) {
	q, j := thumbnailTestJob(t, `[{"path":"unlisted.mp4"},{"path":"bad.webm"},{"path":"removed.mkv"},{"path":"works.mp4"}]`, "bad.webm", "removed.mkv", "works.mp4")
	var called []string
	SetThumbnailRegenerator(func(ctx context.Context, db *sql.DB, p string, ts float64, searchPreview bool) error {
		called = append(called, p)
		if p == "bad.webm" {
			// Simulate a file being removed while the job runs. This write
			// also exercises the queue's single-connection configuration.
			if _, err := db.Exec("DELETE FROM media WHERE path='removed.mkv'"); err != nil {
				t.Fatal(err)
			}
			return errors.New("decode error")
		}
		return nil
	})
	if err := thumbnailRegenerateTask(j, q, nil); err == nil {
		t.Fatal("expected a partial failure")
	}
	if !slices.Equal(called, []string{"bad.webm", "works.mp4"}) {
		t.Fatalf("paths checked %v", called)
	}
	if !slices.Equal(j.OutputFiles, []string{"works.mp4"}) || j.State != jobqueue.StateError || j.ProgressDone != 4 || j.OutputValues["failed"] != "3" {
		t.Fatalf("state=%v outputs=%v done=%d failures=%v", j.State, j.OutputFiles, j.ProgressDone, j.OutputValues)
	}
}

func TestThumbnailRegenerateResume(t *testing.T) {
	q, j := thumbnailTestJob(t, `[{"path":"a.mp4","timeStamp":1},{"path":"a.mp4","timeStamp":2},{"path":"other.mp4"}]`, "a.mp4", "other.mp4")
	var calls []float64
	SetThumbnailRegenerator(func(ctx context.Context, db *sql.DB, p string, ts float64, searchPreview bool) error {
		calls = append(calls, ts)
		if len(calls) == 1 {
			return q.RequestPause(j.ID, false)
		}
		return nil
	})
	if err := thumbnailRegenerateTask(j, q, nil); !errors.Is(err, jobqueue.ErrPaused) || j.ProgressDone != 1 {
		t.Fatalf("pause=%v progress=%d", err, j.ProgressDone)
	}
	if err := q.PauseJob(j.ID); err != nil {
		t.Fatal(err)
	}
	if err := q.ResumeJob(j.ID); err != nil {
		t.Fatal(err)
	}
	resumed, err := q.ClaimJob()
	if err != nil || resumed == nil {
		t.Fatalf("reclaim failed %v", err)
	}
	if err := thumbnailRegenerateTask(resumed, q, nil); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(calls, []float64{1, 2, 0}) || !slices.Equal(resumed.OutputFiles, []string{"a.mp4", "other.mp4"}) {
		t.Fatalf("calls=%v output=%v", calls, resumed.OutputFiles)
	}
}

func TestThumbnailRegenerateCancel(t *testing.T) {
	q, j := thumbnailTestJob(t, `[{"path":"a.mp4"},{"path":"missing.mp4"},{"path":"other.mp4"},{"path":"next.mp4"}]`, "a.mp4", "other.mp4", "next.mp4")
	var n int
	SetThumbnailRegenerator(func(ctx context.Context, db *sql.DB, p string, ts float64, searchPreview bool) error {
		n++
		if p == "a.mp4" {
			return nil
		}
		j.Cancel()
		return ctx.Err()
	})
	if err := thumbnailRegenerateTask(j, q, nil); !errors.Is(err, context.Canceled) || n != 2 || j.State != jobqueue.StateCancelled {
		t.Fatalf("cancel=%v callbacks=%d state=%v", err, n, j.State)
	}
	if !slices.Equal(j.OutputFiles, []string{"a.mp4"}) || j.ProgressDone != 2 || j.OutputValues["failed"] != "1" {
		t.Fatalf("outputs=%v done=%d failures=%v", j.OutputFiles, j.ProgressDone, j.OutputValues)
	}
}

func TestThumbnailRegenerateLargeSelection(t *testing.T) {
	items := make([]map[string]string, 5000)
	paths := make([]string, len(items))
	for i := range items {
		paths[i] = fmt.Sprintf("library item %06d.mp4", i)
		items[i] = map[string]string{"path": paths[i]}
	}
	raw, err := json.Marshal(items)
	if err != nil {
		t.Fatal(err)
	}
	got, err := previewTargets(&jobqueue.Job{Arguments: []string{thumbnailTestInput(string(raw))}})
	if err != nil || len(got) != len(items) || got[len(got)-1].path != items[len(items)-1]["path"] {
		t.Fatalf("decoded %d items: %v", len(got), err)
	}
	q, j := thumbnailTestJob(t, string(raw), paths...)
	SetThumbnailRegenerator(func(context.Context, *sql.DB, string, float64, bool) error { return nil })
	if err := thumbnailRegenerateTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(j.OutputFiles, paths) || j.ProgressDone != len(paths) {
		t.Fatalf("wrong output list (%d paths), done=%d", len(j.OutputFiles), j.ProgressDone)
	}
}
