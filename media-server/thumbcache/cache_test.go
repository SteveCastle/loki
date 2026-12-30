package thumbcache

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

var (
	file   = Owner{Purpose: "file"}
	search = Owner{Purpose: "search"}
)

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func testCache(t *testing.T) *Cache {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "mix #1 世界")
	c, err := Open(dir)
	must(t, err)
	t.Cleanup(func() { must(t, c.Close()) })
	var wal string
	must(t, c.DB().QueryRow("PRAGMA journal_mode").Scan(&wal))
	if _, err := os.Stat(filepath.Join(dir, "thumbnails", "thumbnails.sqlite")); err != nil || wal != "wal" {
		t.Fatalf("sidecar file: %v mode=%s", err, wal)
	}
	return c
}

func object(t *testing.T, c *Cache, k Key, size int64) Entry {
	t.Helper()
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(fmt.Sprint(k))))
	path := filepath.Join(c.dir, "objects", digest[:2], digest[2:4], digest+".mp4")
	must(t, os.MkdirAll(filepath.Dir(path), 0755))
	f, err := os.Create(path)
	must(t, err)
	must(t, f.Truncate(size))
	must(t, f.Close())
	info, err := os.Stat(path)
	must(t, err)
	return Entry{Key: k, File: path, Bytes: size, Mtime: info.ModTime().UnixMilli(), SourceMtime: 100, StartMS: 200, EndMS: 300, Version: 1}
}

func age(t *testing.T, c *Cache, e Entry, d time.Duration) {
	t.Helper()
	must(t, c.Flush())
	_, err := c.db.Exec("UPDATE entries SET accessed=? WHERE file=?", time.Now().Add(-d).UnixMilli(), e.File)
	must(t, err)
}

func stats(t *testing.T, c *Cache) Stats {
	t.Helper()
	s, err := c.Stats(t.Context())
	must(t, err)
	return s
}

func checkFile(t *testing.T, e Entry, exists bool) {
	t.Helper()
	_, err := os.Stat(e.File)
	if exists && err != nil || !exists && !os.IsNotExist(err) {
		t.Fatalf("%s exists=%v stat=%v", e.File, exists, err)
	}
}

func TestSharedPreview(t *testing.T) {
	c := testCache(t)
	e := object(t, c, Key{"cat.mp4", "v448", 0}, 1234)
	must(t, c.Put(e, search))
	must(t, c.Put(e, search))
	if got, ok := c.LookupFile(e.File); !ok || got != e {
		t.Fatalf("lookup by file: %v (%t)", got, ok)
	}
	if _, ok := c.Lookup(Key{"cat.mp4", "v448", -1}); ok {
		t.Fatal("first frame and default mixed")
	}
	tags := []Owner{{"first.db", "tag", "a"}, {"first.db", "tag", "b"}, {"second.db", "pin", ""}}
	for _, o := range tags {
		must(t, c.Reference(e.Key, o))
		must(t, c.Reference(e.Key, o))
	}
	s := stats(t, c)
	if s.Moments != 1 || s.Count != 1 || s.Sources != 1 || s.Shared != 1 || s.Protected != 1 || s.ByPurpose["tag"] != (Usage{1, 1234}) || s.Bytes != 1234 {
		t.Fatal(s)
	}
	for _, o := range tags {
		n, err := c.Clean(t.Context(), true)
		must(t, err)
		if n != 0 {
			t.Fatal("cleared protected files")
		}
		must(t, c.Unreference(e.Key, o))
	}
	must(t, c.Reference(e.Key, file))
	n, err := c.Clean(t.Context(), true)
	must(t, err)
	if n != 0 || stats(t, c).Protected != 0 {
		t.Fatal("ordinary file reference ignored")
	}
	must(t, c.Unreference(e.Key, file))
	n, err = c.Clean(t.Context(), true)
	must(t, err)
	if n != 1 || stats(t, c).Count != 0 {
		t.Fatalf("cleared %d stats=%+v", n, stats(t, c))
	}
	checkFile(t, e, false)
}

func TestTagSynchronization(t *testing.T) {
	c := testCache(t)
	e := object(t, c, Key{"cat.mp4", "v448", 345}, 127)
	stream := func(yield func(Key, string) error) error { return yield(e.Key, "pet") }
	empty := func(yield func(Key, string) error) error { return nil }
	must(t, c.SyncTags(t.Context(), "a", stream))
	must(t, c.SyncTags(t.Context(), "b", stream))
	must(t, c.Put(e, search))
	must(t, c.SyncTags(t.Context(), "b", empty))
	err := c.SyncTags(t.Context(), "a", func(yield func(Key, string) error) error {
		must(t, yield(Key{"dog", "i100", -1}, "dog"))
		return errors.New("failed read")
	})
	if err == nil || stats(t, c).Protected != 1 {
		t.Fatal("interrupted sync lost tags")
	}
	must(t, c.Drop(e.Key))
	checkFile(t, e, true)
	if stats(t, c).Count != 0 {
		t.Fatal("dropped entry counted")
	}
	must(t, c.Put(e, search))
	must(t, c.MoveSource(e.Path, "new.mp4"))
	e.Path = "new.mp4"
	if got, ok := c.Lookup(e.Key); !ok || got != e || stats(t, c).Protected != 1 {
		t.Fatal("move displaced tag or changed file")
	}
	must(t, c.SyncTags(t.Context(), "a", empty))
	if s := stats(t, c); s.Protected != 0 || s.ByPurpose["tag"].Count != 0 {
		t.Fatal(s)
	}
}

func TestPolicyAndObservation(t *testing.T) {
	c := testCache(t)
	p := c.Policy()
	if !p.Observe || !p.Automatic || p.WebpQuality != 85 {
		t.Fatal(p)
	}
	e := object(t, c, Key{"cat.mp4", "v448", 0}, 234)
	must(t, c.Put(e, file))
	age(t, c, e, 181*24*time.Hour)
	transient := object(t, c, Key{"cat.mp4", "v448", 1}, 120)
	must(t, c.Put(transient, search))
	age(t, c, transient, 25*time.Hour)
	if n, err := c.Clean(t.Context(), false); err != nil || n != 1 || stats(t, c).ReclaimableBytes != 234 {
		t.Fatalf("should observe %d %v %+v", n, err, stats(t, c))
	}
	checkFile(t, transient, false)
	p.Observe = false
	must(t, c.SetPolicy(p))
	bad := p
	bad.LargeDays = -5
	if c.SetPolicy(bad) == nil || c.Policy() != p {
		t.Fatal("invalid policy accepted")
	}
	other, err := Open(filepath.Dir(c.dir))
	must(t, err)
	defer other.Close()
	if other.Policy() != p {
		t.Fatal("policy not persistent")
	}
	if n, err := other.Clean(t.Context(), false); err != nil || n != 1 {
		t.Fatalf("expired %d %v", n, err)
	}
	checkFile(t, e, false)
}

func TestRetentionAndLRU(t *testing.T) {
	c := testCache(t)
	p := DefaultPolicy()
	p.Observe = false
	p.SearchHours = 0
	p.MaxMiB = 4
	p.SearchMiB = 1
	must(t, c.SetPolicy(p))
	var entries []Entry
	for i, profile := range []string{"i1200", "i600", "v100", "v448", "v448", "v448", "i100"} {
		e := object(t, c, Key{fmt.Sprint(i), profile, -1}, 1<<20)
		o := file
		if i >= 3 && i <= 5 {
			o = search
		}
		must(t, c.Put(e, o))
		entries = append(entries, e)
		age(t, c, e, time.Duration(99-i)*24*time.Hour)
	}
	for range 150 {
		c.Touch(entries[3].Key)
	}
	if len(c.pending) != 1 || stats(t, c).ReclaimableBytes != 3<<20 {
		t.Fatal("coalescing or estimate")
	}
	n, err := c.Clean(t.Context(), false)
	must(t, err)
	if n != 3 || stats(t, c).Bytes != 4<<20 {
		t.Fatalf("removed %d, stats %+v", n, stats(t, c))
	}
	for i, e := range entries {
		checkFile(t, e, i != 0 && i != 4 && i != 5)
	}
	age(t, c, entries[2], 181*24*time.Hour)
	n, err = c.Clean(t.Context(), false)
	must(t, err)
	if n != 1 {
		t.Fatalf("expired video: %d", n)
	}
	checkFile(t, entries[2], false)
	p.MaxMiB = 2
	must(t, c.SetPolicy(p))
	n, err = c.Clean(t.Context(), false)
	must(t, err)
	if n != 1 {
		t.Fatalf("global LRU: %d", n)
	}
	checkFile(t, entries[1], false)
}

func TestWalkAndSafety(t *testing.T) {
	c := testCache(t)
	base := filepath.Dir(c.dir)
	legacy := Entry{Key: Key{"old", "i600", -1}, File: filepath.Join(base, "old.mp4"), Bytes: 3}
	must(t, os.WriteFile(legacy.File, []byte("old"), 0600))
	must(t, c.Put(legacy, search))
	var entries []Entry
	for i := range pageSize + 7 {
		e := object(t, c, Key{fmt.Sprint(i), "v448", 0}, 27)
		must(t, c.Put(e, search))
		entries = append(entries, e)
	}
	must(t, os.WriteFile(entries[0].File, []byte("changed"), 0600))
	must(t, os.Remove(entries[1].File))
	n, err := c.Clean(t.Context(), true)
	if err == nil || n != len(entries)-2 || stats(t, c).Count != 2 {
		t.Fatalf("removed=%d err=%v stats=%+v", n, err, stats(t, c))
	}
	checkFile(t, legacy, true)
	checkFile(t, entries[0], true)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := c.Clean(ctx, true); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	must(t, c.Walk(t.Context(), func(e Entry) error { return c.Drop(e.Key) }))
	if stats(t, c).Count != 0 {
		t.Fatal("entries left")
	}
}

func TestRedirectedShardAndUnknownObjects(t *testing.T) {
	c := testCache(t)
	entry := object(t, c, Key{"original.mp4", "v448", 300}, 40)
	must(t, c.Put(entry, search))
	dir := filepath.Dir(entry.File)
	outside := filepath.Join(filepath.Dir(c.dir), "outside")
	must(t, os.Rename(dir, outside))
	if err := os.Symlink(outside, dir); err != nil {
		if runtime.GOOS != "windows" {
			t.Skipf("symlink unavailable: %v", err)
		}
		// Non-admin Windows users can create junctions without the
		// developer-mode privilege required for symbolic links.
		cmd := exec.CommandContext(t.Context(), "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
			"New-Item -ItemType Junction -Path $env:TEST_SHARD -Target $env:TEST_EXTERNAL -ErrorAction Stop")
		cmd.Env = append(os.Environ(), "TEST_SHARD="+dir, "TEST_EXTERNAL="+outside)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Skipf("junction unavailable: %v %s", err, out)
		}
	}
	n, err := c.Clean(t.Context(), true)
	if n != 0 || err == nil {
		t.Fatalf("unsafe path accepted, removed %d, err=%v", n, err)
	}
	checkFile(t, entry, true)
}

func TestInventoryAccessAndReplacement(t *testing.T) {
	c := testCache(t)
	e := object(t, c, Key{"a.mp4", "v448", -1}, 80)
	old := e
	old.File = filepath.Join(filepath.Dir(c.dir), "unmanaged")
	old.Bytes = 512
	old.Mtime = time.Now().Add(-24 * time.Hour).UnixMilli()
	n, err := c.Import(t.Context(), []Entry{old, old})
	must(t, err)
	if n != 1 || stats(t, c).Protected != 1 {
		t.Fatal("legacy import")
	}
	must(t, c.Put(e, file))
	if dropped, err := c.DropMissing(t.Context(), old); dropped || err != nil {
		t.Fatal("racing drop", err)
	}
	if s := stats(t, c); s.ByPurpose["legacy"].Count != 0 || s.Bytes != 80 || s.Protected != 0 || s.Count != 1 {
		t.Fatal(s)
	}
}
