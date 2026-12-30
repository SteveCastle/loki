package main

import (
	"context"
	"database/sql"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stevecastle/shrike/thumbcache"
)

func inventoryManager(t *testing.T) *previewManager {
	t.Helper()
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	db.SetMaxOpenConns(1)
	t.Cleanup(func() { db.Close() })
	_, err = db.Exec(`CREATE TABLE media(path TEXT PRIMARY KEY);
		CREATE TABLE media_tag_by_category(media_path TEXT,time_stamp REAL);
		INSERT INTO media VALUES ('test.jpg'),('video.mp4');
		INSERT INTO media_tag_by_category VALUES ('video.mp4',-1),('video.mp4',1.12345),('video.mp4',1.12345)`)
	if err != nil {
		t.Fatal(err)
	}
	m, err := openPreviews(db, filepath.Join(t.TempDir(), "library.sqlite"), nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.stop(); m.idx.Close() })
	return m
}

func writeInventoryPreview(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	data := []byte("original")
	if filepath.Ext(path) == ".mp4" {
		data = []byte{0, 0, 0, 9, 'm', 'd', 'a', 't', 1}
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
}

func assertInventory(t *testing.T, m *previewManager, action string, want int) {
	t.Helper()
	n, err := m.inventory(t.Context(), action)
	if err != nil || n != want {
		t.Fatalf("%s updated %d want %d: %v", action, n, want, err)
	}
}

func TestPreviewInventoryUntimedTags(t *testing.T) {
	m := inventoryManager(t)
	if _, err := m.db.Exec(`INSERT INTO media VALUES ('untimed.mp4');
		INSERT INTO media_tag_by_category VALUES ('untimed.mp4',0),('untimed.mp4',NULL)`); err != nil {
		t.Fatal(err)
	}
	for _, ts := range []float64{0, -1} {
		writeInventoryPreview(t, getThumbnailPath("untimed.mp4", m.legacy, previewTier, ts))
	}
	assertInventory(t, m, "inventory", 1)
	if _, ok := m.idx.Lookup(thumbcache.Key{Path: "untimed.mp4", Profile: "v448", MS: -1}); !ok {
		t.Fatal("untimed tags should reuse the midpoint file preview")
	}
}

func TestPreviewInventoryLegacy(t *testing.T) {
	m := inventoryManager(t)
	photo := getThumbnailPath("test.jpg", m.legacy, previewTiers[0], 0)
	writeInventoryPreview(t, photo)
	for _, ts := range []float64{0, -1, 1.12345} {
		for _, tier := range previewTiers[:2] {
			writeInventoryPreview(t, getThumbnailPath("video.mp4", m.legacy, tier, ts))
		}
	}
	assertInventory(t, m, "inventory", 4)
	assertInventory(t, m, "inventory", 0)
	for _, ms := range []int64{-1, 0, 1123} {
		k := thumbcache.Key{Path: "video.mp4", Profile: "v448", MS: ms}
		if _, ok := m.idx.Lookup(k); !ok {
			t.Fatalf("missing %dms", ms)
		}
	}
	key := thumbcache.Key{Path: "test.jpg", Profile: "i600", MS: -1}
	if err := m.idx.Reference(key, thumbcache.Owner{Purpose: "pin", Library: m.library}); err != nil {
		t.Fatal(err)
	}
	access := func() int64 {
		var value int64
		if err := m.idx.DB().QueryRow("SELECT accessed FROM entries WHERE path='test.jpg'").Scan(&value); err != nil {
			t.Fatal(err)
		}
		return value
	}
	before := access()
	assertInventory(t, m, "consolidate", 4)
	assertInventory(t, m, "consolidate", 0)
	if before != access() {
		t.Fatal("maintenance counted as access")
	}
	for _, path := range []string{photo, m.object(key, ".png")} {
		data, err := os.ReadFile(path)
		if err != nil || string(data) != "original" {
			t.Fatalf("wrong copy: %q, %v", data, err)
		}
	}
	s, err := m.idx.Stats(t.Context())
	if err != nil || s.Protected != 1 || s.Count != 4 || s.ByPurpose["legacy"].Count != 0 {
		t.Fatalf("stats: %+v %v", s, err)
	}
}

func TestPreviewInventoryRebuild(t *testing.T) {
	m := inventoryManager(t)
	key := thumbcache.Key{Path: "test.jpg", Profile: "i600", MS: -1}
	path := m.object(key, ".webp")
	writeInventoryPreview(t, path)
	writeInventoryPreview(t, getThumbnailPath(key.Path, m.legacy, previewTiers[0], 0))
	assertInventory(t, m, "rebuild", 1)
	got, ok := m.idx.Lookup(key)
	if !ok || got.File != path {
		t.Fatal("legacy overshadowed managed file")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Dir(path)
	names := []string{".lowkey-123.png", ".lowkey-456.png", "custom.png"}
	for i, name := range names {
		tmp := filepath.Join(dir, name)
		writeInventoryPreview(t, tmp)
		if i != 1 {
			old := time.Now().Add(-48 * time.Hour)
			if err := os.Chtimes(tmp, old, old); err != nil {
				t.Fatal(err)
			}
		}
	}
	assertInventory(t, m, "reconcile", 2)
	for i, name := range names {
		if _, err := os.Stat(filepath.Join(dir, name)); os.IsNotExist(err) != (i == 0) {
			t.Fatalf("wrong file removed: %s", name)
		}
	}
	if _, ok := m.idx.Lookup(key); ok {
		t.Fatal("missing entry retained")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := m.inventory(ctx, "rebuild"); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
