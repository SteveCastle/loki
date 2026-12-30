package main

import (
	"context"
	"database/sql"
	"fmt"
	"log"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/thumbcache"
)

// Serialize maintenance per cache. Only one UI request is admitted, with no
// backlog of full inventory scans. Access writes have an independent ticker.
func (m *previewManager) enqueue(action string) bool {
	m.stateMu.Lock()
	defer m.stateMu.Unlock()
	if m.busy || m.ctx.Err() != nil {
		return false
	}
	m.busy = true
	m.message = "Working on thumbnail storage…"
	m.jobs <- action
	return true
}

func (m *previewManager) maintain() {
	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		ticker := time.NewTicker(45 * time.Second)
		defer ticker.Stop()
		for {
			select {
			case <-m.ctx.Done():
				return
			case <-ticker.C:
				if err := m.idx.Flush(); err != nil {
					log.Printf("thumbnail access flush: %v", err)
				}
			}
		}
	}()
	// Defer initial work until startup jobs and the first visible tiles have
	// had a chance to load. A sleeping host catches up on its next tick.
	sweep := time.NewTimer(45 * time.Second)
	defer sweep.Stop()
	dirty := time.NewTimer(time.Hour)
	dirty.Stop()
	defer dirty.Stop()
	for {
		select {
		case <-m.ctx.Done():
			return
		case <-m.tagsDirty:
			dirty.Reset(2 * time.Second)
		case <-dirty.C:
			if err := m.syncTags(m.ctx, false); err != nil {
				log.Printf("thumbnail tag refresh: %v", err)
			}
		case <-sweep.C:
			if m.idx.Policy().Automatic {
				if err := m.cleanup(false); err != nil {
					log.Printf("thumbnail retention skipped: %v", err)
				}
			}
			sweep.Reset(time.Hour)
		case action := <-m.jobs:
			message, err := m.runMaintenance(action)
			if err != nil {
				message = "Thumbnail maintenance failed: " + err.Error()
			}
			m.stateMu.Lock()
			m.message = message
			m.busy = false
			m.statsAt = time.Time{}
			m.stateMu.Unlock()
		}
	}
}

func (m *previewManager) runMaintenance(action string) (string, error) {
	switch action {
	case "clean", "clear-search":
		if err := m.cleanup(action == "clear-search"); err != nil {
			return "", err
		}
		return "Thumbnail cleanup complete", nil
	case "analyze":
		if err := m.syncTags(m.ctx, true); err != nil {
			return "", err
		}
		return "Usage updated", m.idx.Flush()
	case "rebuild", "reconcile", "inventory", "consolidate":
		n, err := m.inventory(m.ctx, action)
		m.resetMemory()
		if err == nil {
			err = m.syncTags(m.ctx, true)
		}
		return fmt.Sprintf("Finished %s · %d previews updated", action, n), err
	}
	return "", fmt.Errorf("unknown action")
}

func (m *previewManager) resetMemory() {
	m.hotMu.Lock()
	clear(m.hot)
	m.recent.Init()
	m.hotMu.Unlock()
	m.stateMu.Lock()
	m.statsAt = time.Time{}
	m.stateMu.Unlock()
}

func (m *previewManager) cleanup(clearSearch bool) error {
	// Never expire a clip until we've checked all libraries sharing this root.
	if err := m.syncTags(m.ctx, true); err != nil {
		return err
	}
	n, err := m.idx.Clean(m.ctx, clearSearch)
	if clearSearch || n > 0 {
		m.resetMemory()
	}
	if err == nil && !clearSearch && m.idx.Policy().Automatic {
		// The old, isolated search cache has no durable owners. The original
		// three persistent tiers are never swept here.
		cleanSearchPreviews(m.legacy, time.Now(), searchPreviewBudget)
	}
	return err
}

func (m *previewManager) eachLibrary(ctx context.Context, f func(string, *sql.DB) error) error {
	if err := f(m.library, m.db); err != nil {
		return err
	}
	files, err := os.ReadDir(m.legacy)
	if err != nil {
		return err
	}
	for _, entry := range files {
		if err := ctx.Err(); err != nil {
			return err
		}
		if !entry.Type().IsRegular() {
			continue
		}
		switch strings.ToLower(filepath.Ext(entry.Name())) {
		case ".sqlite", ".sqlite3", ".db", ".db3":
		default:
			continue
		}
		path := filepath.Join(m.legacy, entry.Name())
		if samePreviewPath(path, m.library) {
			continue
		}
		// Never create, migrate, or attach a sibling database. Backup copies
		// and browser data aren't live libraries.
		u := url.URL{Scheme: "file", Path: "/" + strings.TrimPrefix(filepath.ToSlash(path), "/")}
		db, err := sql.Open("sqlite", u.String()+"?mode=ro&_pragma=busy_timeout=3000")
		if err != nil {
			return err
		}
		db.SetMaxOpenConns(1)
		var isLibrary bool
		err = db.QueryRowContext(ctx, "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type='table' AND name='media')").Scan(&isLibrary)
		if err == nil && isLibrary {
			err = f(path, db)
		}
		db.Close()
		if err != nil {
			return fmt.Errorf("checking shared library %s: %w", entry.Name(), err)
		}
	}
	return nil
}

func (m *previewManager) syncTags(ctx context.Context, all bool) error {
	m.tagMu.Lock()
	defer m.tagMu.Unlock()
	if all {
		return m.eachLibrary(ctx, func(library string, db *sql.DB) error { return m.syncLibrary(ctx, library, db) })
	}
	return m.syncLibrary(ctx, m.library, m.db)
}

// Probe only sources with a cached timestamp. Even libraries with millions
// of photo tags need no full assignment scan during hourly retention.
func (m *previewManager) syncLibrary(ctx context.Context, library string, db *sql.DB) error {
	return m.idx.SyncTags(ctx, library, func(yield func(thumbcache.Key, string) error) error {
		var timed, covers bool
		err := db.QueryRowContext(ctx, `SELECT
   EXISTS(SELECT 1 FROM pragma_table_info('media_tag_by_category') WHERE name='time_stamp'),
   EXISTS(SELECT 1 FROM pragma_table_info('tag') WHERE name='thumbnail_path_600')`).Scan(&timed, &covers)
		if err != nil {
			return err
		}
		if covers {
			rows, err := db.QueryContext(ctx, "SELECT label,thumbnail_path_600 FROM tag WHERE thumbnail_path_600 IS NOT NULL AND thumbnail_path_600<>''")
			if err != nil {
				return err
			}
			defer rows.Close()
			for rows.Next() {
				var label, file string
				if err := rows.Scan(&label, &file); err != nil {
					return err
				}
				var k thumbcache.Key
				err = m.idx.DB().QueryRowContext(ctx, "SELECT path,profile,ms FROM entries WHERE file=? LIMIT 1", filepath.Clean(file)).Scan(&k.Path, &k.Profile, &k.MS)
				if err == sql.ErrNoRows {
					continue
				}
				if err != nil {
					return err
				}
				if err := yield(k, "cover:"+label); err != nil {
					return err
				}
			}
			if err := rows.Err(); err != nil {
				return err
			}
		}
		if !timed {
			return nil
		}
		var after string
		for {
			rows, err := m.idx.DB().QueryContext(ctx, "SELECT DISTINCT path FROM entries WHERE ms>=0 AND path>? ORDER BY path LIMIT 256", after)
			if err != nil {
				return err
			}
			var args []any
			for rows.Next() {
				if err := rows.Scan(&after); err != nil {
					rows.Close()
					return err
				}
				args = append(args, after)
			}
			rows.Close()
			if err := rows.Err(); err != nil {
				return err
			}
			if len(args) == 0 {
				return nil
			}
			// Assignment timestamps already use the preview API convention.
			// NULL/0 use the file preview and must not pin a search hit at 0s.
			query := "SELECT media_path,tag_label,coalesce(category_label,''),time_stamp FROM media_tag_by_category WHERE (time_stamp=-1 OR time_stamp>0) AND media_path IN (" + strings.Repeat("?,", len(args)-1) + "?)"
			tags, err := db.QueryContext(ctx, query, args...)
			if err != nil {
				return err
			}
			for tags.Next() {
				var path, label, category string
				var ts float64
				if err := tags.Scan(&path, &label, &category, &ts); err != nil {
					tags.Close()
					return err
				}
				k, err := previewIdentity(path, "thumbnail_path_600", ts)
				if err != nil || k.MS < 0 {
					continue
				}
				for _, profile := range []string{"v448", "v100"} {
					k.Profile = profile
					if err := yield(k, category+"\x00"+label); err != nil {
						tags.Close()
						return err
					}
				}
			}
			tags.Close()
			if err := tags.Err(); err != nil {
				return err
			}
			if len(args) < 256 {
				return nil
			}
		}
	})
}

func (m *previewManager) moveSources(paths []media.MovedPath) {
	m.tagMu.Lock()
	defer m.tagMu.Unlock()
	for _, p := range paths {
		if m.ctx.Err() != nil {
			return
		}
		// A directory move may involve many items never previewed. Avoid a
		// write transaction per uncached file.
		var known bool
		if err := m.idx.DB().QueryRowContext(m.ctx, "SELECT EXISTS(SELECT 1 FROM entries WHERE path=?) OR EXISTS(SELECT 1 FROM owners WHERE path=?)", p.From, p.From).Scan(&known); err != nil {
			return
		}
		if !known {
			continue
		}
		if err := m.idx.MoveSource(p.From, p.To); err != nil {
			log.Printf("Cache move deferred: %v", err)
		}
	}
	m.resetMemory()
	previewTagsChanged(m.db)
}
