package main

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"testing"
	"time"

	depspkg "github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/thumbcache"
)

func testPreviewDB(t *testing.T, path string) *sql.DB {
	t.Helper()
	db, err := sql.Open("sqlite", sqliteDSN(path))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	return db
}

func managedFixture(t *testing.T) *previewManager {
	t.Helper()
	path := filepath.Join(t.TempDir(), "library.sqlite")
	m, err := openPreviews(testPreviewDB(t, path), path, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		m.stop()
		m.wg.Wait()
		if err := m.idx.Close(); err != nil {
			t.Error(err)
		}
	})
	return m
}

func TestManagedPreviewIdentity(t *testing.T) {
	m := managedFixture(t)
	file := "case + é.mp4"
	def, _ := previewIdentity(file, previewTier, 0)
	zero, _ := previewIdentity(file, previewTier, -1)
	tiny, _ := previewIdentity(file, "thumbnail_path_100", -1)
	match, _ := previewIdentity(file, "thumbnail_path_1200", 8.7214)
	other, _ := previewIdentity(file, previewTier, 8.721)
	if def.MS != -1 || zero.MS != 0 || match.MS != 8721 || tiny == zero || other != match {
		t.Fatal(def, zero, tiny, match, other)
	}
	for _, tc := range []struct {
		ts     float64
		search bool
		want   thumbcache.Key
	}{{0, false, def}, {-1, false, zero}, {0, true, zero}, {8.721, false, match}} {
		p := previewRequest{Path: file, Cache: previewTier, TimeStamp: tc.ts, Search: tc.search}
		key, err := p.key()
		if err != nil || key != tc.want {
			t.Fatalf("request %+v got %v, %v", p, key, err)
		}
	}
	if previewDigest(match) != createHash("v448\n8721\n"+file) {
		t.Fatal("desktop digest mismatch")
	}
	// A non-rounded legacy filename should be adopted without accessing FFmpeg.
	old := seedPreview(t, getThumbnailPath(file, m.legacy, previewTier, 8.7214), time.Now())
	for _, p := range []previewRequest{{Path: file, Cache: "thumbnail_path_1200", TimeStamp: 8.7214}, {Path: file, TimeStamp: 8.721, Search: true}} {
		if got, err := m.resolve(t.Context(), p); err != nil || got != old {
			t.Fatalf("expected legacy reuse %q, got %q: %v", old, got, err)
		}
	}
	if err := m.cleanup(true); err != nil {
		t.Fatal(err)
	}
	if !thumbnailFileValid(old) {
		t.Fatal("legacy preview lost")
	}
}

func TestManagedPreviewTagAndPinProtectSharedMoment(t *testing.T) {
	m := managedFixture(t)
	other := testPreviewDB(t, filepath.Join(m.legacy, "second.sqlite"))
	source := filepath.Join(m.base, "video.mp4")
	for _, db := range []*sql.DB{m.db, other} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", source); err != nil {
			t.Fatal(err)
		}
	}
	files := map[int]string{}
	for _, sec := range []int{0, 4, 8, 12} {
		p := previewRequest{Path: source, Cache: previewTier, TimeStamp: float64(sec), Search: true}
		k, _ := p.key()
		files[sec] = seedPreview(t, m.object(k, ".mp4"), time.Now())
		if _, err := m.resolve(t.Context(), p); err != nil {
			t.Fatal(err)
		}
	}
	// An explicit first-frame tag protects the shared 0s search preview.
	// Once removed, the remaining whole-file tags must not keep it alive.
	for tag, sec := range []any{-1, 4, 4, 0, nil} {
		if _, err := other.Exec("INSERT INTO media_tag_by_category(media_path,tag_label,category_label,time_stamp) VALUES(?,?,?,?)", source, tag, "test", sec); err != nil {
			t.Fatal(err)
		}
	}
	ts := 8.0
	selected := []selectedPreview{{Path: source, TimeStamp: &ts, Search: true}}
	if err := m.changePins(t.Context(), selected, true); err != nil {
		t.Fatal(err)
	}
	if err := m.cleanup(true); err != nil {
		t.Fatal(err)
	}
	for sec, f := range files {
		if thumbnailFileValid(f) != (sec != 12) {
			t.Errorf("unexpected retention at %ds", sec)
		}
	}
	if _, err := other.Exec("DELETE FROM media_tag_by_category WHERE tag_label IN ('0','1')"); err != nil {
		t.Fatal(err)
	}
	if err := m.changePins(t.Context(), selected, false); err != nil {
		t.Fatal(err)
	}
	if err := m.cleanup(true); err != nil {
		t.Fatal(err)
	}
	if !thumbnailFileValid(files[4]) || thumbnailFileValid(files[0]) || thumbnailFileValid(files[8]) {
		t.Fatal("remaining owners not respected")
	}
}

func TestManagedPreviewQueueCancellation(t *testing.T) {
	var q previewQueue
	var held []*previewFlight
	for i := 0; i < 3; i++ {
		k := thumbcache.Key{Path: "a", MS: int64(i), Profile: "v448"}
		f, err := q.acquire(t.Context(), k, previewVisible, false)
		if err != nil {
			t.Fatal(err)
		}
		held = append(held, f)
	}
	for _, ms := range []int64{0, 4} {
		ctx, cancel := context.WithTimeout(t.Context(), 15*time.Millisecond)
		_, err := q.acquire(ctx, thumbcache.Key{Path: "a", MS: ms, Profile: "v448"}, previewBackground, false)
		cancel()
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("wanted deadline while waiting: %v", err)
		}
	}
	// A backlog of video work still leaves room for photos.
	photo, err := q.acquire(t.Context(), thumbcache.Key{Path: "a.jpg", MS: -1, Profile: "i600"}, previewVisible, false)
	if err != nil {
		t.Fatal(err)
	}
	q.finish(photo)
	for _, f := range held {
		q.finish(f)
	}
	if len(q.flights) != 0 || q.running != 0 || q.video != 0 || q.background != 0 {
		t.Fatal("leaked capacity")
	}
}

func TestManagedPreviewHandlers(t *testing.T) {
	m := managedFixture(t)
	activePreviews.Lock()
	prev := activePreviews.manager
	activePreviews.manager = m
	activePreviews.Unlock()
	defer func() { activePreviews.Lock(); activePreviews.manager = prev; activePreviews.Unlock() }()
	deps := &Dependencies{DB: m.db}
	file := filepath.Join(m.base, "tag.mp4")
	if _, err := m.db.Exec("INSERT INTO media(path) VALUES (?)", file); err != nil {
		t.Fatal(err)
	}
	p := previewRequest{Path: file, TimeStamp: 5, Cache: previewTier, Search: true}
	k, _ := p.key()
	object := seedPreview(t, m.object(k, ".mp4"), time.Now())
	post := func(endpoint string, data any, want int) {
		t.Helper()
		body, _ := json.Marshal(data)
		req := httptest.NewRequest("POST", endpoint, bytes.NewReader(body))
		rec := httptest.NewRecorder()
		switch endpoint {
		case "/api/media/preview":
			lokiMediaPreviewHandler(deps)(rec, req)
		case "/api/thumbnails/access":
			previewAccessHandler(deps)(rec, req)
		default:
			previewCacheHandler(deps)(rec, req)
		}
		if rec.Code != want {
			t.Fatalf("POST %s: %d %s", endpoint, rec.Code, rec.Body.String())
		}
	}
	post("/api/media/preview", map[string]any{"path": file, "cache": previewTier, "dbPath": "wrong.sqlite"}, 409)
	post("/api/media/preview", p, 200)
	post("/api/thumbnails/access", map[string]any{"items": []previewRequest{p}, "dbPath": m.library}, 200)
	post("/api/thumbnails/cache", map[string]any{"action": "pin", "items": []previewRequest{p}}, 200)
	if e, ok := m.idx.Lookup(k); !ok || e.File != object {
		t.Fatal("missing index record")
	}
	rec := httptest.NewRecorder()
	previewCacheHandler(deps)(rec, httptest.NewRequest("GET", "/api/thumbnails/cache", nil))
	var info struct {
		Stats  thumbcache.Stats
		Policy thumbcache.Policy
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &info); err != nil || info.Stats.Protected != 1 || !info.Policy.Observe {
		t.Fatal(rec.Body.String())
	}
}

func TestManagedPreviewEncoding(t *testing.T) {
	ffmpeg := depspkg.BundledOrEmpty("ffmpeg")
	if ffmpeg == "" {
		t.Skip("requires bundled ffmpeg")
	}
	m := managedFixture(t)
	for _, ext := range []string{".mp4", ".jpg", ".png"} {
		source := filepath.Join(m.base, "example"+ext)
		args := []string{"-v", "error", "-f", "lavfi", "-i", "color=red:s=640x360:r=12:d=10"}
		if ext != ".mp4" {
			args = append(args, "-frames:v", "1")
		}
		if data, err := exec.Command(ffmpeg, append(args, source)...).CombinedOutput(); err != nil {
			t.Fatalf("source: %v %s", err, data)
		}
		p := previewRequest{Path: source, Cache: previewTier}
		if ext == ".mp4" {
			p.TimeStamp = 6
			p.Search = true
		}
		k, _ := p.key()
		var wg sync.WaitGroup
		for i := 0; i < 20; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				file, err := m.resolve(t.Context(), p)
				if err != nil || file != m.object(k, previewExtension(k)) {
					t.Errorf("%s: got %s, %v", ext, file, err)
				}
			}()
		}
		wg.Wait()
		e, ok := m.idx.Lookup(k)
		if !ok || e.Bytes == 0 || e.SourceMtime <= 0 {
			t.Fatal("missing generated entry", e)
		}
		if ext == ".mp4" && (e.StartMS != 4000 || e.EndMS != 8000) {
			t.Fatal("wrong clip range", e)
		}
		// A failed forced refresh cannot destroy the published file.
		p.Force = true
		if err := os.Remove(source); err != nil {
			t.Fatal(err)
		}
		if _, err := m.resolve(t.Context(), p); err == nil || !thumbnailFileValid(e.File) {
			t.Fatal("failed refresh damaged old preview")
		}
	}
}

func TestManagedPreviewScrollBurst(t *testing.T) {
	// Hold all video slots, queue a scroll burst, then unmount the tiles.
	// A photo still starts, and every cancelled subscriber leaves the queue.
	var q previewQueue
	var held []*previewFlight
	for i := range 3 {
		f, err := q.acquire(t.Context(), thumbcache.Key{Path: "held", MS: int64(i), Profile: "v448"}, previewVisible, false)
		if err != nil {
			t.Fatal(err)
		}
		held = append(held, f)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var wg sync.WaitGroup
	const count = 1500
	for i := range count {
		wg.Add(1)
		go func() {
			defer wg.Done()
			f, err := q.acquire(ctx, thumbcache.Key{Path: "clip", MS: int64(i), Profile: "v448"}, previewVisible, false)
			if f != nil || !errors.Is(err, context.Canceled) {
				t.Errorf("unexpected admission: %v", err)
			}
		}()
	}
	deadline := time.Now().Add(10 * time.Second)
	for {
		q.mu.Lock()
		n := len(q.flights)
		q.mu.Unlock()
		if n == count+3 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("queue failed to admit pending work")
		}
		time.Sleep(time.Millisecond)
	}
	photo, err := q.acquire(t.Context(), thumbcache.Key{Path: "photo.jpg", MS: -1, Profile: "i600"}, previewVisible, false)
	if err != nil {
		t.Fatal(err)
	}
	q.finish(photo)
	cancel()
	wg.Wait()
	for _, f := range held {
		q.finish(f)
	}
	if len(q.flights) != 0 || q.running != 0 || q.video != 0 {
		t.Fatal("stale requests remained")
	}
}

func TestManagedPreviewMove(t *testing.T) {
	m := managedFixture(t)
	p := previewRequest{Path: "before.mp4", TimeStamp: 4, Cache: previewTier}
	k, _ := p.key()
	seedPreview(t, m.object(k, ".mp4"), time.Now())
	if _, err := m.resolve(t.Context(), p); err != nil {
		t.Fatal(err)
	}
	m.moveSources([]media.MovedPath{{From: p.Path, To: "after.mp4"}})
	p.Path = "after.mp4"
	moved, _ := p.key()
	if file, err := m.resolve(t.Context(), p); err != nil || file != m.object(moved, ".mp4") || !thumbnailFileValid(file) {
		t.Fatal(file, err)
	}
	if _, ok := m.idx.Lookup(k); ok {
		t.Fatal("stale source retained")
	}
}
