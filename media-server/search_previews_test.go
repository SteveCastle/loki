package main

import (
	"bytes"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	depspkg "github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

const previewTier = "thumbnail_path_600"

// A minimal populated mdat box passes the existing thumbnail validity check.
var cachedPreview = []byte("\x00\x00\x00\x0amdatAB")

func seedPreview(t *testing.T, p string, when time.Time) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, cachedPreview, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(p, when, when); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestSearchPreviewCleanup(t *testing.T) {
	base := t.TempDir()
	now := time.Now()
	root := filepath.Join(base, searchPreviewDir)
	old := now.Add(-25 * time.Hour)
	p := func(cache string, ts float64, age time.Duration) string {
		return seedPreview(t, getThumbnailPath("example.mp4", root, cache, ts), now.Add(-age))
	}
	expired := p(previewTier, 1, 26*time.Hour)
	over := p("thumbnail_path_1200", 2, time.Hour)
	keep := p(previewTier, 3, time.Hour/2)
	fresh := p("thumbnail_path_100", 4, time.Minute)
	other := seedPreview(t, filepath.Join(root, previewTier, "notes.mp4"), old)
	tag := seedPreview(t, getThumbnailPath("example.mp4", base, previewTier, 1), old)
	file := seedPreview(t, getThumbnailPath("example.mp4", base, previewTier, 0), old)
	check := func(path string, want bool) {
		t.Helper()
		if _, err := os.Stat(path); (want && err != nil) || (!want && !os.IsNotExist(err)) {
			t.Fatalf("%s: want present=%t, stat: %v", path, want, err)
		}
	}
	cleanSearchPreviews(base, now, searchPreviewBudget)
	check(expired, false)
	check(over, true)
	cleanSearchPreviews(base, now, int64(2*len(cachedPreview)))
	check(over, false)
	check(keep, true)
	cleanSearchPreviews(base, now, 0)
	check(keep, false)
	for _, path := range []string{fresh, other, tag, file} {
		check(path, true)
	}
}

func TestSearchPreviewRoutes(t *testing.T) {
	base := t.TempDir()
	db := setupTestDB(t)
	defer db.Close()
	deps := &Dependencies{DB: db}
	source := filepath.Join(base, "search + résumé.mp4")
	if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", source); err != nil {
		t.Fatal(err)
	}
	prev := currentConfig.DBPath
	currentConfig.DBPath = filepath.Join(base, "library.sqlite")
	defer func() { currentConfig.DBPath = prev }()
	root := filepath.Join(base, searchPreviewDir)
	search := seedPreview(t, getThumbnailPath(source, root, previewTier, 3), time.Now())
	tag := seedPreview(t, getThumbnailPath(source, base, previewTier, 3), time.Now())
	for requested, want := range map[bool]string{true: search, false: tag} {
		body, _ := json.Marshal(mediaPreviewRequest{Path: source, Cache: previewTier, TimeStamp: 3, SearchPreview: requested})
		req := httptest.NewRequest("POST", "/api/media/preview", bytes.NewReader(body))
		w := httptest.NewRecorder()
		lokiMediaPreviewHandler(deps)(w, req)
		var result string
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &result) != nil || result != want {
			t.Fatalf("search=%t: got %d %s, want %s", requested, w.Code, w.Body.String(), want)
		}
	}
	first := getThumbnailPath(source, root, previewTier, -1)
	seedPreview(t, first, time.Now())
	req := httptest.NewRequest("GET", "/media/thumbnail?searchPreview=1&ts=-1&path="+url.PathEscape(source), nil)
	w := httptest.NewRecorder()
	mediaThumbnailHandler(deps)(w, req)
	if w.Code != 200 || !bytes.Equal(w.Body.Bytes(), cachedPreview) || w.Header().Get("Cache-Control") != "private, no-store" {
		t.Fatalf("GET: %d %s", w.Code, w.Body.String())
	}
}

func TestThumbnailFailedReplacementPreservesOld(t *testing.T) {
	dest := seedPreview(t, filepath.Join(t.TempDir(), "existing.mp4"), time.Now())
	if err := replaceVideoThumbnail(t.Context(), filepath.Join(t.TempDir(), "missing-ffmpeg"), "video.mp4", dest, previewTier, 4); err == nil {
		t.Fatal("expected failure")
	}
	if data, err := os.ReadFile(dest); err != nil || !bytes.Equal(data, cachedPreview) {
		t.Fatalf("lost old preview: %v", err)
	}
	if entries, err := os.ReadDir(filepath.Dir(dest)); err != nil || len(entries) != 1 {
		t.Fatalf("temporary files left behind: %v %v", entries, err)
	}
}

// Run a compiled test beside bin/ for a real queue + SQLite + FFmpeg pass.
func TestThumbnailJobReplacesOnlySelected(t *testing.T) {
	ffmpeg := depspkg.BundledOrEmpty("ffmpeg")
	if ffmpeg == "" {
		t.Skip("requires bundled FFmpeg")
	}
	base := t.TempDir()
	db, err := sql.Open("sqlite", sqliteDSN(filepath.Join(base, "library.sqlite")))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	source := filepath.Join(base, "video + 1.mp4")
	if out, err := exec.Command(ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=blue:s=640x360:r=10:d=8", source).CombinedOutput(); err != nil {
		t.Fatalf("fixture: %v %s", err, out)
	}
	file := seedPreview(t, getThumbnailPath(source, base, previewTier, 0), time.Now())
	tag := seedPreview(t, getThumbnailPath(source, base, previewTier, 5), time.Now())
	large := seedPreview(t, getThumbnailPath(source, base, "thumbnail_path_1200", 5), time.Now())
	root := filepath.Join(base, searchPreviewDir)
	search := seedPreview(t, getThumbnailPath(source, root, previewTier, -1), time.Now())
	other := seedPreview(t, getThumbnailPath(source, root, previewTier, 5), time.Now())
	if _, err := db.Exec("INSERT INTO media(path, thumbnail_path_600) VALUES(?,?)", source, file); err != nil {
		t.Fatal(err)
	}
	wireThumbnailRegeneration(nil)
	defer tasks.SetThumbnailRegenerator(nil)
	q := jobqueue.NewQueueWithDB(db)
	defer q.Close()
	payload, _ := json.Marshal([]map[string]any{{"path": source, "timeStamp": 5}, {"path": source, "timeStamp": 0, "searchPreview": true}})
	_, err = q.AddJob("", "thumbnail-regenerate", nil, "--items64="+base64.StdEncoding.EncodeToString(payload), nil)
	if err != nil {
		t.Fatal(err)
	}
	j, err := q.ClaimJob()
	if err != nil || j == nil {
		t.Fatalf("claim: %v", err)
	}
	task, ok := tasks.GetTask(j.Command)
	if !ok {
		t.Fatal("missing task")
	}
	if err := task.Fn(j, q, nil); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{tag, large, search} {
		if data, err := os.ReadFile(p); err != nil || bytes.Equal(data, cachedPreview) || !thumbnailFileValid(p) {
			t.Fatalf("missing replacement for %s: %v", p, err)
		}
	}
	for _, p := range []string{file, other} {
		if data, err := os.ReadFile(p); err != nil || !bytes.Equal(data, cachedPreview) {
			t.Fatalf("unselected %s changed", p)
		}
	}
	var path string
	if err := db.QueryRow("SELECT thumbnail_path_600 FROM media WHERE path=?", source).Scan(&path); err != nil || path != file {
		t.Fatalf("default changed: %v %s", err, path)
	}
	if _, err := os.Stat(filepath.Join(base, "thumbnail_path_100")); !os.IsNotExist(err) {
		t.Fatal("created an unused size")
	}
}
