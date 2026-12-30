package thumbcache

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"time"
)

var classes = []string{"search", "image", "large", "video"}
var objectName = regexp.MustCompile(`^[a-f0-9]{64}\.(mp4|webp|png)$`)

func (c *Cache) managed(file string) bool {
	name := filepath.Base(file)
	return objectName.MatchString(name) && file == filepath.Join(c.dir, "objects", name[:2], name[2:4], name)
}

// Never trust deletion paths from the index alone. Walk only the expected
// shards, reject links and replaced files, and anchor removal at os.Root.
func (c *Cache) remove(root *os.Root, e Entry) error {
	if !c.managed(e.File) {
		return errors.New("unmanaged thumbnail path")
	}
	name := filepath.Base(e.File)
	dir := "objects"
	for _, part := range []string{"", name[:2], name[2:4]} {
		dir = filepath.Join(dir, part)
		info, err := root.Lstat(dir)
		if err != nil {
			return err
		}
		if !info.IsDir() {
			return fmt.Errorf("invalid thumbnail shard %s", dir)
		}
	}
	rel := filepath.Join(dir, name)
	info, err := root.Lstat(rel)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() != e.Bytes || info.ModTime().UnixMilli() != e.Mtime {
		return fmt.Errorf("thumbnail changed since indexing: %s", rel)
	}
	return root.Remove(rel)
}

// Clean applies configured limits. Automatic scheduling is the caller's
// responsibility. Explicit clearing overrides observation and grace only
// for search-only objects. Every pass pages through indexed candidates.
func (c *Cache) Clean(ctx context.Context, clearSearch bool) (int, error) {
	c.cleanMu.Lock()
	defer c.cleanMu.Unlock()
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	p := c.Policy()
	if err := c.Flush(); err != nil {
		return 0, err
	}
	if info, err := os.Lstat(c.dir); err != nil || !info.IsDir() {
		return 0, fmt.Errorf("invalid thumbnail directory %q", c.dir)
	}
	root, err := os.OpenRoot(c.dir)
	if err != nil {
		return 0, err
	}
	defer root.Close()
	run := sweep{cache: c, root: root, clear: clearSearch}
	now := time.Now().UnixMilli()
	if clearSearch {
		err = run.pass(ctx, "search", now, 0)
	} else {
		cutoffs := p.cutoffs(now)
		for _, name := range classes {
			// Transient search results keep their own lifetime and budget
			// even while general-purpose retention is in observation.
			if p.Observe && name != "search" {
				continue
			}
			if cutoff, ok := cutoffs[name]; ok {
				if err = run.pass(ctx, name, cutoff, 0); err != nil {
					break
				}
			}
		}
		if err == nil && p.SearchMiB > 0 {
			err = run.pass(ctx, "search", now-grace.Milliseconds(), int64(p.SearchMiB)<<20)
		}
		if err == nil && !p.Observe && p.MaxMiB > 0 {
			err = run.pass(ctx, "", now-grace.Milliseconds(), int64(p.MaxMiB)<<20)
		}
	}
	if run.skipped > 0 {
		err = errors.Join(err, fmt.Errorf("could not remove %d thumbnail(s): %w", run.skipped, run.firstErr))
	}
	return run.removed, err
}

type sweep struct {
	cache            *Cache
	root             *os.Root
	clear            bool
	removed, skipped int
	firstErr         error
}

type position struct{ accessed, id int64 }

type candidate struct {
	Entry
	position
}

const pageSize = 32

func (s *sweep) pass(ctx context.Context, name string, cutoff, limit int64) error {
	var cursor position
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		more, err := s.page(ctx, name, cutoff, limit, &cursor)
		if err != nil || !more {
			return err
		}
	}
}

// Hold the writer lock from selection through unlink, so another library
// cannot interleave a tag promotion. Release it between small pages. The
// cursor advances even on unreadable or locked files so they can't starve
// the rest of the cache.
func (s *sweep) page(ctx context.Context, name string, cutoff, limit int64, cursor *position) (bool, error) {
	c := s.cache
	c.gate.Lock()
	defer c.gate.Unlock()
	tx, err := c.db.BeginTx(ctx, nil)
	if err != nil {
		return false, err
	}
	defer tx.Rollback()
	var excess int64
	if limit > 0 {
		if err := tx.QueryRowContext(ctx, "SELECT coalesce(sum(bytes),0)-? FROM totals WHERE ?='' OR class=?", limit, name, name).Scan(&excess); err != nil || excess <= 0 {
			return false, err
		}
	}
	query := `SELECT id,accessed,path,profile,ms,file,bytes,mtime FROM entries WHERE (accessed,id)>(?,?) AND accessed<=? AND `
	args := []any{cursor.accessed, cursor.id, cutoff}
	if name == "" {
		query += "class!='protected'"
	} else {
		query += "class=?"
		args = append(args, name)
	}
	rows, err := tx.QueryContext(ctx, query+" ORDER BY accessed,id LIMIT ?", append(args, pageSize)...)
	if err != nil {
		return false, err
	}
	var page []candidate
	for rows.Next() {
		var f candidate
		if err := rows.Scan(&f.id, &f.accessed, &f.Path, &f.Profile, &f.MS, &f.File, &f.Bytes, &f.Mtime); err != nil {
			rows.Close()
			return false, err
		}
		page = append(page, f)
	}
	rows.Close()
	if err := rows.Err(); err != nil || len(page) == 0 {
		return false, err
	}
	stmt, err := tx.PrepareContext(ctx, "DELETE FROM entries WHERE id=?")
	if err != nil {
		return false, err
	}
	defer stmt.Close()
	for _, f := range page {
		*cursor = f.position
		if err := ctx.Err(); err != nil {
			return false, err
		}
		if _, touched := c.pending[f.Key]; touched && !s.clear {
			continue
		}
		err := c.remove(s.root, f.Entry)
		if err != nil && !os.IsNotExist(err) {
			s.skipped++
			if s.firstErr == nil {
				s.firstErr = err
			}
			continue
		}
		if _, err := stmt.ExecContext(ctx, f.id); err != nil {
			return false, err
		}
		delete(c.pending, f.Key)
		if err == nil {
			s.removed++
		}
		excess -= f.Bytes
		if limit > 0 && excess <= 0 {
			break
		}
	}
	return len(page) == pageSize && (limit == 0 || excess > 0), tx.Commit()
}
