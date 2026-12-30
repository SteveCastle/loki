package main

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/stevecastle/shrike/thumbcache"
)

var previewTiers = []string{"thumbnail_path_600", "thumbnail_path_1200", "thumbnail_path_100"}
var shardName = regexp.MustCompile(`^[0-9a-f]{2}$`)
var previewTempName = regexp.MustCompile(`^\.lowkey-[0-9]+\.(mp4|webp|png)$`)
var legacyPreviewName = regexp.MustCompile(`^[0-9a-f]{64}(\.mp4)?$`)

// A compact prefilter, not an identity. Every positive candidate is
// checked against its full hash and expected tier on disk. No list of
// source paths or per-library file tree is retained.
type previewDigests map[uint64]uint8

const managedDigest uint8 = 1 << 3

func (d previewDigests) add(name string, bit uint8) {
	stem := strings.TrimSuffix(name, filepath.Ext(name))
	if len(stem) != 64 {
		return
	}
	prefix, err := strconv.ParseUint(stem[:16], 16, 64)
	if err == nil {
		d[prefix] |= bit
	}
}

// Read bounded pages even for old flat tiers containing millions of files.
func readPreviewDir(ctx context.Context, root *os.Root, dir string, visit func(os.DirEntry) error) error {
	info, err := root.Lstat(dir)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return nil
	}
	f, err := root.Open(dir)
	if err != nil {
		return err
	}
	defer f.Close()
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		page, err := f.ReadDir(512)
		for _, entry := range page {
			if err := visit(entry); err != nil {
				return err
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

// A nil digest set selects stale staging files only. Never remove a
// thumbnail here, including unknown objects that cannot be reverse mapped.
func walkPreviewObjects(ctx context.Context, base string, d previewDigests) (int, error) {
	root, err := os.OpenRoot(base)
	if err != nil {
		return 0, err
	}
	defer root.Close()
	n := 0
	cutoff := time.Now().Add(-24 * time.Hour)
	var walk func(string, int) error
	walk = func(dir string, depth int) error {
		return readPreviewDir(ctx, root, dir, func(entry os.DirEntry) error {
			name := entry.Name()
			if depth < 3 {
				if entry.IsDir() && ((depth == 0 && name == "objects") || (depth > 0 && shardName.MatchString(name))) {
					return walk(filepath.Join(dir, name), depth+1)
				}
				return nil
			}
			if !entry.Type().IsRegular() {
				return nil
			}
			if d != nil {
				d.add(name, managedDigest)
				return nil
			}
			if !previewTempName.MatchString(name) {
				return nil
			}
			path := filepath.Join(dir, name)
			info, err := root.Lstat(path)
			if os.IsNotExist(err) {
				return nil
			}
			if err != nil {
				return err
			}
			if info.Mode().IsRegular() && info.ModTime().Before(cutoff) {
				if err := root.Remove(path); err != nil {
					if os.IsNotExist(err) {
						return nil
					}
					return err
				}
				n++
			}
			return nil
		})
	}
	err = walk("thumbnails", 0)
	return n, err
}

// Check every ancestor below the configured root. Lstat of only the
// final file would follow a redirected tier or shard.
func previewFileInfo(base, path string) (os.FileInfo, error) {
	rel, err := filepath.Rel(base, path)
	if err != nil || !filepath.IsLocal(rel) {
		return nil, errors.New("unmanaged thumbnail path")
	}
	parts := strings.Split(rel, string(filepath.Separator))
	dir := base
	for _, part := range parts[:len(parts)-1] {
		dir = filepath.Join(dir, part)
		info, err := os.Lstat(dir)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			return nil, fmt.Errorf("invalid thumbnail tier %q", dir)
		}
	}
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, errors.New("invalid thumbnail file")
	}
	return info, nil
}

func (m *previewManager) inventory(ctx context.Context, action string) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	n := 0
	switch action {
	case "reconcile", "rebuild":
		var err error
		n, err = walkPreviewObjects(ctx, m.base, nil)
		if err != nil {
			return n, err
		}
		err = m.idx.Walk(ctx, func(e thumbcache.Entry) error {
			base := m.legacy
			if rel, err := filepath.Rel(m.base, e.File); err == nil && filepath.IsLocal(rel) {
				base = m.base
			}
			if _, err := previewFileInfo(base, e.File); !os.IsNotExist(err) {
				return nil
			}
			dropped, err := m.idx.DropMissing(ctx, e)
			if dropped {
				n++
				m.forget(e.Key)
			}
			return err
		})
		if err != nil || action == "reconcile" {
			return n, err
		}
	case "inventory", "consolidate":
	default:
		return 0, fmt.Errorf("unknown inventory action %q", action)
	}
	added, err := m.inventoryFiles(ctx, action == "rebuild")
	n += added
	if err != nil || action != "consolidate" {
		return n, err
	}
	n = 0
	err = m.idx.Walk(ctx, func(e thumbcache.Entry) error {
		if _, ok := cacheSizes[filepath.Base(filepath.Dir(e.File))]; !ok || !samePreviewPath(filepath.Dir(filepath.Dir(e.File)), m.legacy) || !legacyPreviewName.MatchString(filepath.Base(e.File)) {
			return nil
		}
		ok, err := m.consolidatePreview(ctx, e)
		if ok {
			n++
			m.forget(e.Key)
		}
		return err
	})
	return n, err
}

func (m *previewManager) inventoryFiles(ctx context.Context, rebuild bool) (int, error) {
	digests := make(previewDigests)
	root, err := os.OpenRoot(m.legacy)
	if err != nil {
		return 0, err
	}
	defer root.Close()
	for i, tier := range previewTiers {
		err = readPreviewDir(ctx, root, tier, func(entry os.DirEntry) error {
			if entry.Type().IsRegular() {
				digests.add(entry.Name(), 1<<i)
			}
			return nil
		})
		if err != nil {
			return 0, err
		}
	}
	if rebuild {
		if _, err := walkPreviewObjects(ctx, m.base, digests); err != nil {
			return 0, err
		}
	}
	if len(digests) == 0 {
		return 0, nil
	}
	n := 0
	batch := make([]thumbcache.Entry, 0, 256)
	flush := func() error {
		count, err := m.idx.Import(ctx, batch)
		if err == nil {
			n += count
		}
		batch = batch[:0]
		return err
	}
	add := func(k thumbcache.Key, base, path string, version int) error {
		if _, err := previewFileInfo(base, path); err != nil {
			return nil
		}
		if e, ok := existingPreview(k, path); ok {
			e.Version = version
			batch = append(batch, e)
			if len(batch) == cap(batch) {
				return flush()
			}
		}
		return nil
	}
	visit := func(path string, ts float64) error {
		if rebuild {
			for i, tier := range previewTiers {
				k, err := previewIdentity(path, tier, ts)
				if err != nil || (i == 1 && k.Profile == "v448") {
					continue
				}
				hash := previewDigest(k)
				prefix, _ := strconv.ParseUint(hash[:16], 16, 64)
				if digests[prefix]&managedDigest == 0 {
					continue
				}
				ext := previewExtension(k)
				if err := add(k, m.base, m.object(k, ext), 1); err != nil {
					return err
				}
				if ext == ".webp" {
					if err := add(k, m.base, m.object(k, ".png"), 1); err != nil {
						return err
					}
				}
			}
		}
		input := path
		if ts != 0 {
			input += formatTimeStamp(ts)
		}
		spellings := []string{input}
		if filepath.ToSlash(input) != input {
			spellings = append(spellings, filepath.ToSlash(input))
		}
		if filepath.FromSlash(input) != input {
			spellings = append(spellings, filepath.FromSlash(input))
		}
		for _, spelling := range spellings {
			sum := sha256.Sum256([]byte(spelling))
			mask := digests[binary.BigEndian.Uint64(sum[:8])]
			if mask == 0 {
				continue
			}
			for i, tier := range previewTiers {
				if mask&(1<<i) == 0 {
					continue
				}
				k, err := previewIdentity(path, tier, ts)
				if err != nil {
					continue
				}
				name := hex.EncodeToString(sum[:])
				if k.Profile[0] == 'v' {
					name += ".mp4"
				}
				if err := add(k, m.legacy, filepath.Join(m.legacy, tier, name), 0); err != nil {
					return err
				}
			}
		}
		return nil
	}
	err = m.eachLibrary(ctx, func(_ string, db *sql.DB) error {
		return scanPreviewSources(ctx, db, visit)
	})
	if err == nil {
		err = flush()
	}
	return n, err
}

// Close each page before inspecting the filesystem so inventory does not
// hold a library read cursor or block its WAL checkpoint during a scan.
func scanPreviewSources(ctx context.Context, db *sql.DB, visit func(string, float64) error) error {
	type source struct {
		path string
		ts   float64
	}
	var tags bool
	if err := db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM pragma_table_info('media_tag_by_category') WHERE name='time_stamp')").Scan(&tags); err != nil {
		return err
	}
	queries := []string{"SELECT rowid,path,0 FROM media WHERE rowid>? ORDER BY rowid LIMIT 512"}
	if tags {
		// Untimed tags share the file preview visited above. Only -1 and
		// positive offsets have separate timestamped thumbnail objects.
		queries = append(queries, `SELECT rowid,media_path,time_stamp
		FROM media_tag_by_category WHERE rowid>? AND (time_stamp=-1 OR time_stamp>0) ORDER BY rowid LIMIT 512`)
	}
	for _, query := range queries {
		var cursor int64
		for {
			rows, err := db.QueryContext(ctx, query, cursor)
			if err != nil {
				return err
			}
			var page []source
			for rows.Next() {
				var item source
				if err := rows.Scan(&cursor, &item.path, &item.ts); err != nil {
					rows.Close()
					return err
				}
				page = append(page, item)
			}
			rows.Close()
			if err := rows.Err(); err != nil {
				return err
			}
			for _, item := range page {
				if err := ctx.Err(); err != nil {
					return err
				}
				if err := visit(item.path, item.ts); err != nil {
					return err
				}
			}
			if len(page) < 512 {
				break
			}
		}
	}
	return nil
}

func (m *previewManager) consolidatePreview(ctx context.Context, e thumbcache.Entry) (bool, error) {
	f, err := m.queue.acquire(ctx, e.Key, previewBackground, false)
	if err != nil || f == nil {
		return false, err
	}
	defer m.queue.finish(f)
	info, err := previewFileInfo(m.legacy, e.File)
	if os.IsNotExist(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if info.ModTime().UnixMilli() != e.Mtime || info.Size() != e.Bytes {
		return false, nil
	}
	if err := m.ensureObject(e.Key); err != nil {
		return false, err
	}
	ext := previewExtension(e.Key)
	dest := m.object(e.Key, ext)
	if ext == ".webp" {
		if _, err := os.Lstat(dest); os.IsNotExist(err) {
			dest = m.object(e.Key, ".png")
		}
	}
	if _, err := previewFileInfo(m.base, dest); os.IsNotExist(err) {
		if err := copyPreview(ctx, e.File, dest); err != nil {
			return false, err
		}
	} else if err != nil {
		return false, err
	}
	copy, ok := existingPreview(e.Key, dest)
	if !ok {
		return false, fmt.Errorf("invalid consolidated preview %q", dest)
	}
	copy.Version = 1
	return m.idx.Consolidate(ctx, e, copy)
}
