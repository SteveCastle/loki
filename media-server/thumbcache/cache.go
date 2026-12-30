// Package thumbcache tracks local thumbnail objects independently of the
// libraries sharing them. The contents of library databases are never opened.
package thumbcache

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	_ "modernc.org/sqlite"
)

// MS is the exact frame time in milliseconds, or -1 for a default preview.
type Key struct {
	Path, Profile string
	MS            int64
}

type Entry struct {
	Key
	File                                      string
	Bytes, Mtime, SourceMtime, StartMS, EndMS int64
	Version                                   int
}

type Owner struct {
	Library, Purpose, ID string
}

func (k Key) valid() bool {
	switch k.Profile {
	case "v448", "v100", "i100", "i600", "i1200":
		return k.Path != "" && k.MS >= -1
	}
	return false
}

func (o Owner) valid() bool {
	switch o.Purpose {
	case "file", "search", "legacy":
		return o.Library == "" && o.ID == ""
	case "pin":
		return o.Library != ""
	case "tag":
		return o.Library != "" && o.ID != ""
	}
	return false
}

type Cache struct {
	db                      *sql.DB
	dir                     string
	byKey, byFile, hasOwner *sql.Stmt
	policyMu                sync.RWMutex
	policy                  Policy
	cleanMu                 sync.Mutex
	// A lookup and its queued access must not straddle a deletion. Readers
	// share this lock except during a short eviction batch or source move.
	gate    sync.RWMutex
	flushMu sync.Mutex
	touchMu sync.Mutex
	pending map[Key]int64
}

func Open(base string) (*Cache, error) {
	if base == "" || strings.Contains(base, "://") {
		return nil, errors.New("thumbnail cache needs a local directory")
	}
	base, err := filepath.Abs(base)
	if err != nil {
		return nil, err
	}
	if strings.HasPrefix(filepath.ToSlash(base), "//") {
		return nil, errors.New("network thumbnail cache is unsupported")
	}
	dir := filepath.Join(base, "thumbnails")
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, err
	}
	if info, err := os.Lstat(dir); err != nil || !info.IsDir() {
		return nil, fmt.Errorf("invalid thumbnail directory %q", dir)
	}
	path := filepath.Join(dir, "thumbnails.sqlite")
	for _, suffix := range []string{"", "-wal", "-shm", "-journal"} {
		info, err := os.Lstat(path + suffix)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if !info.Mode().IsRegular() {
			return nil, fmt.Errorf("invalid thumbnail database file %q", path+suffix)
		}
	}
	// URI escaping is important for library names containing '?' or '#'.
	u := url.URL{Scheme: "file", Path: "/" + strings.TrimPrefix(filepath.ToSlash(path), "/")}
	db, err := sql.Open("sqlite", u.String()+"?_pragma=busy_timeout=5000&_pragma=synchronous=NORMAL&_txlock=immediate")
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(4)
	db.SetMaxIdleConns(4)
	c := &Cache{db: db, dir: dir, pending: make(map[Key]int64)}
	if err := c.init(); err != nil {
		db.Close()
		return nil, err
	}
	return c, nil
}

func (c *Cache) init() error {
	var mode string
	if err := c.db.QueryRow("PRAGMA journal_mode=WAL").Scan(&mode); err != nil {
		return err
	}
	if mode != "wal" {
		return fmt.Errorf("cannot enable WAL for thumbnail index (%s)", mode)
	}
	if _, err := c.db.Exec(schema); err != nil {
		return err
	}
	if err := c.loadPolicy(); err != nil {
		return err
	}
	var err error
	c.byKey, err = c.db.Prepare(selectEntry + " WHERE path=? AND profile=? AND ms=?")
	if err != nil {
		return err
	}
	c.byFile, err = c.db.Prepare(selectEntry + " WHERE file=? LIMIT 1")
	if err != nil {
		return err
	}
	c.hasOwner, err = c.db.Prepare("SELECT 1 FROM owners WHERE path=? AND profile=? AND ms=? AND library=? AND purpose=? AND id=?")
	return err
}

func (c *Cache) DB() *sql.DB  { return c.db }
func (c *Cache) Close() error { return errors.Join(c.Flush(), c.db.Close()) }

const selectEntry = "SELECT path,profile,ms,file,bytes,mtime,source_mtime,start_ms,end_ms,version FROM entries"

func (e *Entry) scan(row interface{ Scan(...any) error }) error {
	return row.Scan(&e.Path, &e.Profile, &e.MS, &e.File, &e.Bytes, &e.Mtime, &e.SourceMtime, &e.StartMS, &e.EndMS, &e.Version)
}

func (c *Cache) Lookup(k Key) (Entry, bool) {
	return c.lookup(c.byKey, k.Path, k.Profile, k.MS)
}

func (c *Cache) LookupFile(file string) (Entry, bool) {
	return c.lookup(c.byFile, file)
}

func (c *Cache) lookup(stmt *sql.Stmt, args ...any) (Entry, bool) {
	c.gate.RLock()
	defer c.gate.RUnlock()
	var e Entry
	if e.scan(stmt.QueryRow(args...)) != nil {
		return Entry{}, false
	}
	c.touch(e.Key)
	return e, true
}

func validFile(e Entry) bool {
	return e.Bytes >= 0 && filepath.IsAbs(e.File) && filepath.Clean(e.File) == e.File
}

func (c *Cache) Put(e Entry, o Owner) error {
	if !e.Key.valid() || !o.valid() || !validFile(e) {
		return errors.New("invalid thumbnail entry or owner")
	}
	now := time.Now().UnixMilli()
	if e.Mtime == 0 {
		e.Mtime = now
	}
	if o.Purpose == "legacy" {
		now = e.Mtime
	}
	tx, err := c.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err = tx.Exec(insertOwner, e.Path, e.Profile, e.MS, o.Library, o.Purpose, o.ID); err != nil {
		return err
	}
	_, err = tx.Exec(`INSERT INTO entries(path,profile,ms,file,bytes,mtime,source_mtime,start_ms,end_ms,version,managed,accessed)
		VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(path,profile,ms) DO UPDATE SET
		file=excluded.file, bytes=excluded.bytes, mtime=excluded.mtime, source_mtime=excluded.source_mtime,
		start_ms=excluded.start_ms, end_ms=excluded.end_ms, version=excluded.version,
		managed=excluded.managed, accessed=max(entries.accessed,excluded.accessed)`,
		e.Path, e.Profile, e.MS, e.File, e.Bytes, e.Mtime, e.SourceMtime, e.StartMS, e.EndMS, e.Version, c.managed(e.File), now)
	if err != nil {
		return err
	}
	return tx.Commit()
}

const insertOwner = "INSERT OR IGNORE INTO owners(path,profile,ms,library,purpose,id) VALUES(?,?,?,?,?,?)"

func (c *Cache) Reference(k Key, o Owner) error {
	if !k.valid() || !o.valid() {
		return errors.New("invalid thumbnail key or owner")
	}
	var one int
	args := []any{k.Path, k.Profile, k.MS, o.Library, o.Purpose, o.ID}
	if err := c.hasOwner.QueryRow(args...).Scan(&one); !errors.Is(err, sql.ErrNoRows) {
		return err
	}
	_, err := c.db.Exec(insertOwner, args...)
	return err
}

func (c *Cache) Unreference(k Key, o Owner) error {
	_, err := c.db.Exec("DELETE FROM owners WHERE path=? AND profile=? AND ms=? AND library=? AND purpose=? AND id=?",
		k.Path, k.Profile, k.MS, o.Library, o.Purpose, o.ID)
	return err
}

// Drop forgets an artifact, leaving persistent tag and pin claims in place.
func (c *Cache) Drop(k Key) error {
	_, err := c.db.Exec("DELETE FROM entries WHERE path=? AND profile=? AND ms=?", k.Path, k.Profile, k.MS)
	return err
}

func (c *Cache) MoveSource(oldPath, newPath string) error {
	if oldPath == "" || newPath == "" {
		return errors.New("empty thumbnail source path")
	}
	if oldPath == newPath {
		return nil
	}
	c.gate.Lock()
	defer c.gate.Unlock()
	if err := c.flush(); err != nil {
		return err
	}
	tx, err := c.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	// Copy pending claims as well. A conflicting destination entry aborts
	// the move instead of silently displacing another file.
	for _, query := range []string{
		"INSERT OR IGNORE INTO owners SELECT ?,profile,ms,library,purpose,id FROM owners WHERE path=?",
		"UPDATE entries SET path=? WHERE path=?",
	} {
		if _, err = tx.Exec(query, newPath, oldPath); err != nil {
			return err
		}
	}
	if _, err = tx.Exec("DELETE FROM owners WHERE path=?", oldPath); err != nil {
		return err
	}
	return tx.Commit()
}

// Walk releases the read cursor between pages and before invoking yield,
// so a caller may safely reconcile missing files with Drop or Put.
func (c *Cache) Walk(ctx context.Context, yield func(Entry) error) error {
	var cursor int64
	const pageSize = 512
	page := make([]Entry, 0, pageSize)
	for {
		rows, err := c.db.QueryContext(ctx, `SELECT id,path,profile,ms,file,bytes,mtime,source_mtime,start_ms,end_ms,version
			FROM entries WHERE id>? ORDER BY id LIMIT ?`, cursor, pageSize)
		if err != nil {
			return err
		}
		page = page[:0]
		for rows.Next() {
			var e Entry
			if err := rows.Scan(&cursor, &e.Path, &e.Profile, &e.MS, &e.File, &e.Bytes, &e.Mtime, &e.SourceMtime, &e.StartMS, &e.EndMS, &e.Version); err != nil {
				rows.Close()
				return err
			}
			page = append(page, e)
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return err
		}
		for _, e := range page {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := yield(e); err != nil {
				return err
			}
		}
		if len(page) < pageSize {
			return nil
		}
	}
}
