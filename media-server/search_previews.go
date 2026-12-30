package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/stevecastle/shrike/appconfig"
	depspkg "github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/storage"
)

// Keep these settings and the on-disk layout in sync with Electron.
// A timestamp alone can't distinguish a transient hit from a saved tag.
const (
	searchPreviewDir      = "search-previews"
	searchPreviewLifetime = 24 * time.Hour
	searchPreviewBudget   = 1 << 30
	searchPreviewGrace    = 5 * time.Minute
)

var searchPreviewName = regexp.MustCompile(`^[a-f0-9]{64}\.mp4$`)

// Search previews always stay local, even for remote videos. Never upload
// per-query objects to persistent storage or link them from a media/tag row.
func searchThumbnail(ctx context.Context, reg *storage.Registry, path, root, cache string, ts float64, force bool) (string, error) {
	if getFileType(path) != "video" {
		return "", fmt.Errorf("search previews require a video")
	}
	if ts == 0 {
		ts = -1 // an explicit first-frame match
	}
	dest := getThumbnailPath(path, root, cache, ts)
	for _, dir := range []string{root, filepath.Dir(dest)} {
		info, err := os.Lstat(dir)
		if os.IsNotExist(err) {
			break
		}
		if err != nil || !info.IsDir() {
			return "", fmt.Errorf("invalid search preview directory %s", dir)
		}
	}
	if !force && reusableSearchPreview(dest) {
		return dest, nil
	}
	return withThumbnailSlot(ctx, dest, func() (string, error) {
		if !force && reusableSearchPreview(dest) {
			return dest, nil
		}
		ffmpeg := depspkg.BundledOrEmpty("ffmpeg")
		if ffmpeg == "" {
			return "", fmt.Errorf("ffmpeg not found")
		}
		if err := os.MkdirAll(filepath.Dir(dest), 0755); err != nil {
			return "", err
		}
		source := path
		if strings.HasPrefix(path, "s3://") {
			backend, ok := reg.BackendFor(path).(*storage.S3Backend)
			if !ok {
				return "", fmt.Errorf("no S3 backend for %s", path)
			}
			var err error
			source, err = downloadThumbnailSource(ctx, path, backend)
			if err != nil {
				return "", err
			}
			defer os.Remove(source)
		}
		if err := replaceVideoThumbnail(ctx, ffmpeg, source, dest, cache, ts); err != nil {
			return "", err
		}
		return dest, nil
	})
}

func reusableSearchPreview(path string) bool {
	info, err := os.Lstat(path)
	return err == nil && info.Mode().IsRegular() && time.Since(info.ModTime()) < searchPreviewLifetime && mp4HasFrames(path, info.Size())
}

func runSearchPreviewCleanup() {
	ticker := time.NewTicker(time.Hour)
	defer ticker.Stop()
	for {
		if path := appconfig.Get().DBPath; path != "" {
			cleanSearchPreviews(filepath.Dir(path), time.Now(), searchPreviewBudget)
		}
		<-ticker.C
	}
}

// Only scan the dedicated cache and known tiers. Do not follow directory
// links or touch legacy timestamps, which may belong to saved tags.
func cleanSearchPreviews(base string, now time.Time, budget int64) {
	root := filepath.Join(base, searchPreviewDir)
	if info, err := os.Lstat(root); err != nil || !info.IsDir() {
		return
	}
	type file struct {
		path string
		info os.FileInfo
	}
	var files []file
	var total int64
	for cache := range cacheSizes {
		dir := filepath.Join(root, cache)
		if info, err := os.Lstat(dir); err != nil || !info.IsDir() {
			continue
		}
		entries, _ := os.ReadDir(dir)
		for _, entry := range entries {
			if !searchPreviewName.MatchString(entry.Name()) {
				continue
			}
			info, err := entry.Info()
			if err != nil || !info.Mode().IsRegular() {
				continue
			}
			total += info.Size()
			if now.Sub(info.ModTime()) >= searchPreviewGrace {
				files = append(files, file{filepath.Join(dir, entry.Name()), info})
			}
		}
	}
	sort.Slice(files, func(i, j int) bool {
		return files[i].info.ModTime().Before(files[j].info.ModTime())
	})
	for _, f := range files {
		if total <= budget && now.Sub(f.info.ModTime()) < searchPreviewLifetime {
			break
		}
		// Another process may have regenerated this preview during the scan.
		info, err := os.Lstat(f.path)
		if err != nil || !os.SameFile(info, f.info) || !info.ModTime().Equal(f.info.ModTime()) {
			continue
		}
		if os.Remove(f.path) == nil {
			total -= f.info.Size()
		}
	}
}
