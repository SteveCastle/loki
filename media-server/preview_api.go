package main

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/stevecastle/shrike/thumbcache"
)

func managedResponse(w http.ResponseWriter, r *http.Request, m *previewManager, p previewRequest, serve bool) {
	if r.URL.Query().Get("priority") == "background" {
		p.Priority = "background"
	}
	if _, err := p.key(); err != nil {
		httpError(w, err.Error(), 400)
		return
	}
	file, err := m.resolve(r.Context(), p)
	if err != nil {
		status := http.StatusInternalServerError
		if errors.Is(err, errPreviewOverload) {
			w.Header().Set("Retry-After", "1")
			status = 503
		}
		if os.IsNotExist(err) {
			status = 404
		}
		if r.Context().Err() == nil {
			httpError(w, "preview unavailable", status)
		}
		return
	}
	if !serve {
		writeJSON(w, file)
		return
	}
	if p.Search {
		w.Header().Set("Cache-Control", "private, no-store")
	} else {
		w.Header().Set("Cache-Control", "private, max-age=3600")
	}
	if ext := filepath.Ext(file); ext != "" {
		w.Header().Set("Content-Type", getContentType(strings.ToLower(ext)))
	}
	http.ServeFile(w, r, file)
}

func previewAccessHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		m := previewManagerFor(deps.DB)
		if m == nil {
			httpError(w, "thumbnail cache unavailable", 503)
			return
		}
		if r.Method == http.MethodGet {
			writeJSON(w, map[string]any{"version": 1, "dbPath": m.library, "root": filepath.Join(m.base, "thumbnails")})
			return
		}
		if r.Method != http.MethodPost {
			httpError(w, "use GET or POST", 405)
			return
		}
		var req struct {
			DBPath      string           `json:"dbPath"`
			Items       []previewRequest `json:"items"`
			TagsChanged bool             `json:"tagsChanged"`
		}
		r.Body = http.MaxBytesReader(w, r.Body, 8<<20)
		if err := readJSON(r, &req); err != nil || len(req.Items) > 8192 {
			httpError(w, "invalid access batch", 400)
			return
		}
		if req.DBPath != "" && !samePreviewPath(req.DBPath, m.library) {
			httpError(w, "different library", 409)
			return
		}
		if req.TagsChanged {
			previewTagsChanged(m.db)
		}
		for _, p := range req.Items {
			if p.Cache == "" {
				p.Cache = "thumbnail_path_600"
			}
			if k, err := p.key(); err == nil {
				m.idx.Touch(k)
			}
		}
		writeJSON(w, map[string]bool{"ok": true})
	}
}

type selectedPreview struct {
	Path      string   `json:"path"`
	TimeStamp *float64 `json:"timeStamp"`
	Search    bool     `json:"searchPreview"`
}

func (m *previewManager) changePins(ctx context.Context, items []selectedPreview, pin bool) error {
	if len(items) == 0 {
		return errors.New("empty selection")
	}
	seen := map[thumbcache.Key]bool{}
	for _, item := range items {
		p := previewRequest{Path: item.Path, Search: item.Search, Cache: "thumbnail_path_600", Priority: "explicit"}
		if item.TimeStamp != nil {
			if *item.TimeStamp < 0 {
				return errors.New("invalid time")
			}
			p.TimeStamp = *item.TimeStamp
			if p.TimeStamp == 0 {
				p.TimeStamp = -1
			}
		}
		k, err := p.key()
		if err != nil {
			return err
		}
		if seen[k] {
			continue
		}
		seen[k] = true
		owner := thumbcache.Owner{Purpose: "pin", Library: m.library}
		if pin {
			var exists int
			if err := m.db.QueryRowContext(ctx, "SELECT 1 FROM media WHERE path=?", item.Path).Scan(&exists); err != nil {
				return fmt.Errorf("item not in library: %w", err)
			}
			if _, err = m.resolve(ctx, p); err == nil {
				err = m.idx.Reference(k, owner)
			}
		} else {
			err = m.idx.Unreference(k, owner)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

func previewCacheHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		m := previewManagerFor(deps.DB)
		if m == nil {
			httpError(w, "thumbnail cache unavailable", 503)
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		if r.Method == http.MethodGet {
			m.stateMu.Lock()
			busy, message, stats, at := m.busy, m.message, m.stats, m.statsAt
			m.stateMu.Unlock()
			if !busy && time.Since(at) > time.Minute {
				var err error
				stats, err = m.idx.Stats(r.Context())
				if err != nil {
					httpError(w, err.Error(), 500)
					return
				}
				m.stateMu.Lock()
				m.stats = stats
				m.statsAt = time.Now()
				m.stateMu.Unlock()
			}
			if stats.ByPurpose == nil {
				stats.ByPurpose = map[string]thumbcache.Usage{}
			}
			writeJSON(w, map[string]any{"root": filepath.Join(m.base, "thumbnails"), "policy": m.idx.Policy(), "busy": busy, "message": message, "stats": stats})
			return
		}
		if r.Method != http.MethodPost {
			httpError(w, "use GET or POST", 405)
			return
		}
		var req struct {
			Action string             `json:"action"`
			Policy *thumbcache.Policy `json:"policy"`
			Items  []selectedPreview  `json:"items"`
		}
		r.Body = http.MaxBytesReader(w, r.Body, 32<<20)
		if err := readJSON(r, &req); err != nil {
			httpError(w, "invalid request", 400)
			return
		}
		var message string
		switch req.Action {
		case "save":
			if req.Policy == nil {
				httpError(w, "missing policy", 400)
				return
			}
			if err := m.idx.SetPolicy(*req.Policy); err != nil {
				httpError(w, err.Error(), 400)
				return
			}
			message = "Thumbnail settings saved"
		case "pin", "unpin":
			if err := m.changePins(r.Context(), req.Items, req.Action == "pin"); err != nil {
				httpError(w, err.Error(), 400)
				return
			}
			message = "Thumbnail protection updated"
		case "analyze", "clean", "clear-search", "inventory", "reconcile", "consolidate", "rebuild":
			if !m.enqueue(req.Action) {
				httpError(w, "thumbnail maintenance already running", 409)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			writeJSON(w, map[string]string{"message": "Thumbnail maintenance started"})
			return
		default:
			httpError(w, "unknown cache action", 400)
			return
		}
		m.stateMu.Lock()
		m.statsAt = time.Time{}
		m.message = message
		m.stateMu.Unlock()
		writeJSON(w, map[string]string{"message": message})
	}
}

func previewTagsChanged(db *sql.DB) {
	if m := previewManagerFor(db); m != nil {
		select {
		case m.tagsDirty <- struct{}{}:
		default:
		}
	}
}
