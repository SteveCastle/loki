package main

// The workflow editor's file picker: GET /api/workflows/browse lists one
// folder of this machine so a Media Input node can be given files by
// clicking instead of typing paths. Admin only, like the editor itself: an
// admin can already run tasks on any path, so listing folders shows them
// nothing they could not reach.

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

	"github.com/stevecastle/shrike/jobqueue"
)

type browseEntry struct {
	Name  string `json:"name"`
	Path  string `json:"path"`
	IsDir bool   `json:"isDir"`
	// Kind of a file: image, video, audio, or "" for anything else.
	Kind string `json:"kind,omitempty"`
	Size int64  `json:"size,omitempty"`
	// Note says what a starting place is ("Library", "Home", "Drive").
	Note string `json:"note,omitempty"`
}

type browseResponse struct {
	// Path is the folder listed; "" for the list of starting places.
	Path string `json:"path"`
	// Parent is the folder above; nil at the top of a drive, where "up"
	// leads back to the starting places.
	Parent  *string       `json:"parent"`
	Entries []browseEntry `json:"entries"`
	// Truncated: the folder holds more entries than are listed.
	Truncated bool `json:"truncated,omitempty"`
}

// browseMaxEntries caps one listing: a folder of a million files must not
// become a hundred-megabyte response.
const browseMaxEntries = 5000

// browsePlaces is where browsing starts: the library's local roots, the home
// folder and the drives.
func browsePlaces(deps *Dependencies) []browseEntry {
	var out []browseEntry
	seen := map[string]bool{}
	add := func(name, path, note string) {
		if path == "" || strings.HasPrefix(path, "s3://") {
			return
		}
		path = filepath.Clean(path)
		key := strings.ToLower(path)
		if seen[key] {
			return
		}
		if st, err := os.Stat(path); err != nil || !st.IsDir() {
			return
		}
		seen[key] = true
		if name == "" {
			name = path
		}
		out = append(out, browseEntry{Name: name, Path: path, IsDir: true, Note: note})
	}
	if deps.Storage != nil {
		for _, root := range deps.Storage.AllRoots() {
			add(root.Name, root.Path, "Library")
		}
	}
	if home, err := os.UserHomeDir(); err == nil {
		add(filepath.Base(home), home, "Home")
	}
	if runtime.GOOS == "windows" {
		for c := 'A'; c <= 'Z'; c++ {
			add(string(c)+":", string(c)+`:\`, "Drive")
		}
	} else {
		add("/", "/", "Root")
	}
	return out
}

// workflowProbeHandler tells the editor how long a media file is (GET
// /api/workflows/probe?path=), so the Audio Window node can draw its window
// on the track.
func workflowProbeHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "Use GET", http.StatusMethodNotAllowed)
			return
		}
		path := strings.TrimSpace(r.URL.Query().Get("path"))
		if path == "" || !filepath.IsAbs(path) {
			http.Error(w, "path must be absolute", http.StatusBadRequest)
			return
		}
		st, err := os.Stat(path)
		if err != nil || st.IsDir() {
			http.Error(w, "file not found", http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"path":     path,
			"kind":     jobqueue.FileKind(path),
			"duration": probeDuration(path),
		})
	}
}

func workflowBrowseHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "Use GET", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")

		path := strings.TrimSpace(r.URL.Query().Get("path"))
		if path == "" {
			_ = json.NewEncoder(w).Encode(browseResponse{Entries: browsePlaces(deps)})
			return
		}
		path = filepath.Clean(path)
		if !filepath.IsAbs(path) {
			http.Error(w, "path must be absolute", http.StatusBadRequest)
			return
		}
		// A file's path lists the folder it is in (so the picker can open
		// where a node's current file lives).
		if st, err := os.Stat(path); err == nil && !st.IsDir() {
			path = filepath.Dir(path)
		}
		dirEntries, err := os.ReadDir(path)
		if err != nil {
			http.Error(w, "cannot open this folder: "+err.Error(), http.StatusNotFound)
			return
		}

		resp := browseResponse{Path: path, Entries: []browseEntry{}}
		if parent := filepath.Dir(path); parent != path {
			resp.Parent = &parent
		}
		for _, e := range dirEntries {
			name := e.Name()
			if strings.HasPrefix(name, ".") || strings.HasPrefix(name, "$") {
				continue // hidden, .loki-temp, $RECYCLE.BIN
			}
			if len(resp.Entries) >= browseMaxEntries {
				resp.Truncated = true
				break
			}
			full := filepath.Join(path, name)
			isDir := e.IsDir()
			if e.Type()&os.ModeSymlink != 0 {
				if st, err := os.Stat(full); err == nil {
					isDir = st.IsDir()
				}
			}
			entry := browseEntry{Name: name, Path: full, IsDir: isDir}
			if !isDir {
				entry.Kind = jobqueue.FileKind(name)
				if info, err := e.Info(); err == nil {
					entry.Size = info.Size()
				}
			}
			resp.Entries = append(resp.Entries, entry)
		}
		sort.SliceStable(resp.Entries, func(i, j int) bool {
			a, b := resp.Entries[i], resp.Entries[j]
			if a.IsDir != b.IsDir {
				return a.IsDir
			}
			return strings.ToLower(a.Name) < strings.ToLower(b.Name)
		})
		_ = json.NewEncoder(w).Encode(resp)
	}
}
