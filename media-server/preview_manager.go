package main

import (
	"container/list"
	"context"
	"database/sql"
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/stevecastle/shrike/storage"
	"github.com/stevecastle/shrike/thumbcache"
)

// One manager for the active library. Reopen on database switches, even
// between libraries sharing the same cache, to retire old jobs and timers.
var activePreviews struct {
	sync.RWMutex
	manager *previewManager
}

type previewManager struct {
	db                    *sql.DB
	reg                   *storage.Registry
	library, base, legacy string
	idx                   *thumbcache.Cache
	queue                 previewQueue
	ctx                   context.Context
	stop                  context.CancelFunc
	wg                    sync.WaitGroup
	hotMu                 sync.Mutex
	hot                   map[thumbcache.Key]*list.Element
	recent                list.List
	stateMu               sync.Mutex
	busy                  bool
	message               string
	stats                 thumbcache.Stats
	statsAt               time.Time
	jobs                  chan string
	tagsDirty             chan struct{}
	tagMu                 sync.Mutex
}

func previewManagerFor(db *sql.DB) *previewManager {
	activePreviews.RLock()
	defer activePreviews.RUnlock()
	m := activePreviews.manager
	if m != nil && m.db == db {
		return m
	}
	return nil
}

func switchPreviews(db *sql.DB, lib string, reg *storage.Registry) {
	activePreviews.Lock()
	old := activePreviews.manager
	activePreviews.manager = nil
	activePreviews.Unlock()
	if old != nil {
		old.stop()
		old.wg.Wait()
		if err := old.idx.Close(); err != nil {
			log.Printf("closing preview cache: %v", err)
		}
	}
	if db == nil || lib == "" || lib == ":memory:" {
		return
	}
	m, err := openPreviews(db, lib, reg)
	if err != nil {
		log.Printf("Managed thumbnails unavailable, using compatible preview generation: %v", err)
		return
	}
	activePreviews.Lock()
	activePreviews.manager = m
	activePreviews.Unlock()
	m.wg.Add(1)
	go func() { defer m.wg.Done(); m.maintain() }()
}

func openPreviews(db *sql.DB, lib string, reg *storage.Registry) (*previewManager, error) {
	lib, err := filepath.Abs(lib)
	if err != nil {
		return nil, err
	}
	legacy := filepath.Dir(lib)
	base := legacy
	if remoteCacheVolume(legacy) {
		local, err := os.UserCacheDir()
		if err != nil || os.MkdirAll(local, 0700) != nil || remoteCacheVolume(local) {
			return nil, errors.New("no local cache directory")
		}
		base = filepath.Join(local, "Lowkey", createHash(legacy))
	}
	if err := ensurePreviewDir(base, "thumbnails"); err != nil {
		return nil, err
	}
	idx, err := thumbcache.Open(base)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	m := &previewManager{db: db, library: lib, reg: reg, base: base, legacy: legacy, idx: idx, ctx: ctx, stop: cancel, hot: make(map[thumbcache.Key]*list.Element), tagsDirty: make(chan struct{}, 1), jobs: make(chan string, 1)}
	return m, nil
}

func samePreviewPath(a, b string) bool {
	a, b = filepath.Clean(a), filepath.Clean(b)
	return a == b || runtime.GOOS == "windows" && strings.EqualFold(a, b)
}

func ensurePreviewDir(base string, parts ...string) error {
	for _, part := range parts {
		base = filepath.Join(base, part)
		if info, err := os.Lstat(base); err == nil {
			if !info.IsDir() {
				return fmt.Errorf("unsafe preview directory %s", base)
			}
		} else if os.IsNotExist(err) {
			if err := os.MkdirAll(base, 0755); err != nil {
				return err
			}
			if info, err := os.Lstat(base); err != nil || !info.IsDir() {
				return fmt.Errorf("invalid preview directory %s", base)
			}
		} else {
			return err
		}
	}
	return nil
}

// Legacy API: ts=0 is default, ts=-1 means an explicit match at zero.
// Inside the index use NULL-equivalent -1 for default and actual milliseconds
// for every timed frame, including 0. Keep the unrounded ts for legacy hashes.
func previewIdentity(path, cache string, ts float64) (thumbcache.Key, error) {
	k := thumbcache.Key{Path: path, MS: -1}
	if path == "" || strings.ContainsRune(path, 0) || math.IsNaN(ts) || math.IsInf(ts, 0) || ts > 1e12 || (ts < 0 && ts != -1) {
		return k, errors.New("invalid thumbnail source or timestamp")
	}
	size, ok := cacheSizes[cache]
	if !ok {
		return k, errors.New("invalid thumbnail tier")
	}
	switch getFileType(path) {
	case "video":
		k.Profile = "v448"
		if size == 100 {
			k.Profile = "v100"
		}
		if ts == -1 {
			k.MS = 0
		} else if ts > 0 {
			k.MS = int64(math.Round(ts * 1000))
		}
	case "image":
		k.Profile = "i" + strconv.Itoa(size)
	default:
		return k, errors.New("unsupported media type")
	}
	return k, nil
}

func previewTimestamp(k thumbcache.Key) float64 {
	if k.MS < 0 {
		return 0
	}
	if k.MS == 0 {
		return -1
	}
	return float64(k.MS) / 1000
}

func previewDigest(k thumbcache.Key) string {
	return createHash(k.Profile + "\n" + strconv.FormatInt(k.MS, 10) + "\n" + k.Path)
}

func (m *previewManager) object(k thumbcache.Key, ext string) string {
	hash := previewDigest(k)
	return filepath.Join(m.base, "thumbnails", "objects", hash[:2], hash[2:4], hash+ext)
}

type previewRequest struct {
	Path      string  `json:"path"`
	Cache     string  `json:"cache"`
	TimeStamp float64 `json:"timeStamp"`
	Search    bool    `json:"searchPreview"`
	Priority  string  `json:"priority"`
	Force     bool    `json:"-"`
}

func (p previewRequest) key() (thumbcache.Key, error) {
	ts := p.TimeStamp
	if p.Search && ts == 0 {
		ts = -1
	}
	return previewIdentity(p.Path, p.Cache, ts)
}
func (p previewRequest) owner() thumbcache.Owner {
	if p.Search {
		return thumbcache.Owner{Purpose: "search"}
	}
	return thumbcache.Owner{Purpose: "file"}
}

type hotPreview struct {
	entry   thumbcache.Entry
	purpose string
	checked time.Time
	err     error
}

func (m *previewManager) forget(k thumbcache.Key) {
	m.hotMu.Lock()
	if el := m.hot[k]; el != nil {
		m.recent.Remove(el)
		delete(m.hot, k)
	}
	m.hotMu.Unlock()
}
func (m *previewManager) remember(e thumbcache.Entry, purpose string, err error) {
	m.hotMu.Lock()
	defer m.hotMu.Unlock()
	h := hotPreview{e, purpose, time.Now(), err}
	if el := m.hot[e.Key]; el != nil {
		el.Value = h
		m.recent.MoveToFront(el)
		return
	}
	m.hot[e.Key] = m.recent.PushFront(h)
	if m.recent.Len() > 16384 {
		el := m.recent.Back()
		delete(m.hot, el.Value.(hotPreview).entry.Key)
		m.recent.Remove(el)
	}
}
func (m *previewManager) cached(k thumbcache.Key, o thumbcache.Owner) (string, error) {
	m.hotMu.Lock()
	el := m.hot[k]
	var h hotPreview
	if el != nil {
		m.recent.MoveToFront(el)
		h = el.Value.(hotPreview)
	}
	m.hotMu.Unlock()
	if el != nil && time.Since(h.checked) < 30*time.Second {
		if h.err != nil && time.Since(h.checked) < 5*time.Second {
			return "", h.err
		}
		if h.err == nil && h.purpose == o.Purpose {
			m.idx.Touch(k)
			return h.entry.File, nil
		}
	}
	e, ok := m.idx.Lookup(k)
	if !ok || !m.matchesObject(e) {
		return "", nil
	}
	info, err := os.Lstat(e.File)
	if err != nil || !info.Mode().IsRegular() || info.Size() != e.Bytes || info.ModTime().UnixMilli() != e.Mtime {
		return "", nil
	}
	// Source validation is deliberately off the per-frame hot path. A missing
	// original (e.g. an offline drive) does not invalidate its working preview.
	if e.SourceMtime > 0 && !remotePreviewPath(k.Path) {
		if src, err := os.Stat(k.Path); err == nil && src.ModTime().UnixMilli() != e.SourceMtime {
			return "", nil
		}
	}
	if err := m.idx.Reference(k, o); err != nil {
		return "", err
	}
	m.remember(e, o.Purpose, nil)
	return e.File, nil
}

func (m *previewManager) resolve(ctx context.Context, p previewRequest) (string, error) {
	if p.Cache == "" {
		p.Cache = "thumbnail_path_600"
	}
	k, err := p.key()
	if err != nil {
		return "", err
	}
	if p.Search && (k.MS < 0 || k.Profile[0] != 'v') {
		return "", errors.New("search preview needs a timestamped video")
	}
	o := p.owner()
	priority := previewVisible
	if p.Priority == "background" {
		priority = previewBackground
	} else if p.Priority == "explicit" {
		priority = previewExplicit
	}
	for {
		if err := m.ctx.Err(); err != nil {
			return "", err
		}
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if !p.Force {
			if path, err := m.cached(k, o); path != "" || err != nil {
				return path, err
			}
		}
		f, err := m.queue.acquire(ctx, k, priority, remotePreviewPath(k.Path))
		if err != nil {
			return "", err
		}
		if f == nil {
			continue
		}
		defer m.queue.finish(f)
		if !p.Force {
			if path, err := m.cached(k, o); path != "" || err != nil {
				return path, err
			}
		}
		ctx, cancel := context.WithCancel(ctx)
		stop := context.AfterFunc(m.ctx, cancel)
		defer func() { stop(); cancel() }()
		e, err := m.materialize(ctx, k, p)
		if err != nil {
			if !p.Force && ctx.Err() == nil {
				m.remember(thumbcache.Entry{Key: k}, o.Purpose, err)
			}
			return "", err
		}
		if err := m.idx.Put(e, o); err != nil {
			return "", err
		}
		m.remember(e, o.Purpose, nil)
		return e.File, nil
	}
}
