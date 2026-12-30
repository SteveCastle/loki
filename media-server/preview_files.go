package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	depspkg "github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/heic"
	"github.com/stevecastle/shrike/platform"
	"github.com/stevecastle/shrike/storage"
	"github.com/stevecastle/shrike/thumbcache"
)

func previewExtension(k thumbcache.Key) string {
	if k.Profile[0] == 'v' {
		return ".mp4"
	}
	switch strings.ToLower(filepath.Ext(k.Path)) {
	case ".png", ".ico", ".svg":
		return ".png"
	}
	return ".webp"
}

func existingPreview(k thumbcache.Key, file string) (thumbcache.Entry, bool) {
	info, err := os.Lstat(file)
	if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
		return thumbcache.Entry{}, false
	}
	if strings.HasSuffix(file, ".mp4") && !mp4HasFrames(file, info.Size()) {
		return thumbcache.Entry{}, false
	}
	return thumbcache.Entry{Key: k, File: file, Bytes: info.Size(), Mtime: info.ModTime().UnixMilli(), StartMS: -1, EndMS: -1}, true
}

func (m *previewManager) legacyPaths(k thumbcache.Key, p previewRequest) []string {
	caches := []string{p.Cache}
	if k.Profile == "v448" {
		if p.Cache == "thumbnail_path_1200" {
			caches = append(caches, "thumbnail_path_600")
		} else {
			caches = append(caches, "thumbnail_path_1200")
		}
	}
	ts := p.TimeStamp
	if k.MS < 0 {
		ts = 0
	} else if ts == 0 {
		ts = -1
	}
	paths := make([]string, 0, len(caches))
	for _, tier := range caches {
		paths = append(paths, getThumbnailPath(k.Path, m.legacy, tier, ts))
	}
	return paths
}

func (m *previewManager) discover(k thumbcache.Key, p previewRequest) (thumbcache.Entry, bool) {
	ext := previewExtension(k)
	if entry, ok := existingPreview(k, m.object(k, ext)); ok {
		entry.Version = 1
		return entry, true
	}
	if ext == ".webp" {
		if entry, ok := existingPreview(k, m.object(k, ".png")); ok {
			return entry, true
		}
	}
	for _, file := range m.legacyPaths(k, p) {
		if entry, ok := existingPreview(k, file); ok {
			return entry, true
		}
	}
	return thumbcache.Entry{}, false
}

// Create a fully written sibling before replacing an object. A failed encode,
// cancelled request or locked destination leaves the old preview in place.
func publishPreview(ctx context.Context, dest string, write func(string) error) error {
	tmp, err := os.CreateTemp(filepath.Dir(dest), ".lowkey-*"+filepath.Ext(dest))
	if err != nil {
		return err
	}
	file := tmp.Name()
	defer os.Remove(file)
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := write(file); err != nil {
		return err
	}
	if !thumbnailFileValid(file) {
		return errors.New("empty thumbnail")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return os.Rename(file, dest)
}

func copyPreview(ctx context.Context, source, dest string) error {
	return publishPreview(ctx, dest, func(temp string) error {
		src, err := os.Open(source)
		if err != nil {
			return err
		}
		defer src.Close()
		out, err := os.OpenFile(temp, os.O_WRONLY|os.O_TRUNC, 0600)
		if err != nil {
			return err
		}
		_, err = io.Copy(out, src)
		return errors.Join(err, out.Close())
	})
}

func (m *previewManager) ensureObject(k thumbcache.Key) error {
	hash := previewDigest(k)
	return ensurePreviewDir(m.base, "thumbnails", "objects", hash[:2], hash[2:4])
}

// The index follows moved sources immediately. Materialize a new deterministic
// name lazily so the desktop can verify the path without trusting arbitrary
// server or database file names. Keep any old tag cover path usable.
func (m *previewManager) matchesObject(e thumbcache.Entry) bool {
	if e.Version == 0 {
		return true
	}
	return samePreviewPath(e.File, m.object(e.Key, filepath.Ext(e.File)))
}

func (m *previewManager) materialize(ctx context.Context, k thumbcache.Key, p previewRequest) (thumbcache.Entry, error) {
	var e thumbcache.Entry
	prev, known := m.idx.Lookup(k)
	stale := false
	if known && prev.SourceMtime > 0 && !remotePreviewPath(k.Path) {
		if info, err := os.Stat(k.Path); err == nil && info.ModTime().UnixMilli() != prev.SourceMtime {
			stale = true
		}
	}
	if !p.Force && !stale {
		if known && !m.matchesObject(prev) {
			if info, err := previewFileInfo(m.base, prev.File); err == nil && info.Size() == prev.Bytes && info.ModTime().UnixMilli() == prev.Mtime {
				if err = m.ensureObject(k); err != nil {
					return e, err
				}
				dest := m.object(k, filepath.Ext(prev.File))
				if err := copyPreview(ctx, prev.File, dest); err != nil {
					return e, err
				}
				if entry, ok := existingPreview(k, dest); ok {
					entry.Version, entry.StartMS, entry.EndMS, entry.SourceMtime = prev.Version, prev.StartMS, prev.EndMS, prev.SourceMtime
					return entry, nil
				}
			}
		}
		if existing, ok := m.discover(k, p); ok {
			return existing, nil
		}
	}
	if err := m.ensureObject(k); err != nil {
		return e, err
	}
	ext := previewExtension(k)
	dest := m.object(k, ext)
	source := k.Path
	// Promote a pre-upgrade search hit into managed storage before the old
	// search cache expires. Never use that directory as a durable owner.
	if !known && !p.Force && k.MS >= 0 {
		ts := p.TimeStamp
		if ts == 0 {
			ts = -1
		}
		old := getThumbnailPath(k.Path, filepath.Join(m.legacy, searchPreviewDir), p.Cache, ts)
		if reusableSearchPreview(old) && copyPreview(ctx, old, dest) == nil {
			if entry, ok := existingPreview(k, dest); ok {
				return entry, nil
			}
		}
	}
	ffmpeg := depspkg.BundledOrEmpty("ffmpeg")
	if ffmpeg == "" {
		return e, errors.New("ffmpeg not found")
	}
	if strings.HasPrefix(k.Path, "s3://") {
		if m.reg == nil {
			return e, errors.New("no remote storage configured")
		}
		backend, ok := m.reg.BackendFor(k.Path).(*storage.S3Backend)
		if !ok {
			return e, errors.New("no configured S3 backend")
		}
		var err error
		source, err = downloadThumbnailSource(ctx, k.Path, backend)
		if err != nil {
			return e, err
		}
		defer os.Remove(source)
	}
	info, err := os.Stat(source)
	if err != nil {
		return e, err
	}
	if !info.Mode().IsRegular() {
		return e, errors.New("preview requires a regular file")
	}
	srcMtime := info.ModTime().UnixMilli()
	if source != k.Path {
		srcMtime = 0
	}
	if heic.IsHeic(k.Path) {
		if source == k.Path {
			source, _, err = heicDisplayFile(ctx, source, info)
			if err != nil {
				return e, err
			}
		} else {
			jpeg, err := heic.Render(ffmpeg, source)
			if err != nil {
				return e, err
			}
			source += ".jpg"
			if err := os.WriteFile(source, jpeg, 0600); err != nil {
				return e, err
			}
			defer os.Remove(source)
		}
	}
	var win previewWindow
	write := func(temp string) error {
		if k.Profile[0] == 'v' {
			return encodeVideoPreview(ctx, ffmpeg, depspkg.BundledOrEmpty("ffprobe"), source, temp, p.Cache, previewTimestamp(k), &win)
		}
		return renderPhoto(ctx, ffmpeg, source, temp, cacheSizes[p.Cache], m.idx.Policy().WebpQuality)
	}
	err = publishPreview(ctx, dest, write)
	if err != nil && ctx.Err() == nil && ext == ".webp" {
		dest = m.object(k, ".png")
		err = publishPreview(ctx, dest, write)
	}
	if err != nil {
		return e, err
	}
	e, ok := existingPreview(k, dest)
	if !ok {
		return e, errors.New("thumbnail unavailable after encoding")
	}
	e.Version = 1
	e.SourceMtime = srcMtime
	if k.Profile[0] == 'v' {
		e.StartMS = int64(math.Round(win.start * 1000))
		e.EndMS = int64(math.Round(win.end * 1000))
	}
	// A manual rebuild must also refresh existing legacy links used by tag
	// covers and older viewers. Only write known, deterministic cache paths.
	if p.Force {
		for _, old := range m.legacyPaths(k, p) {
			if stat, err := os.Lstat(old); err != nil || !stat.Mode().IsRegular() {
				continue
			}
			if dir, err := os.Lstat(filepath.Dir(old)); err != nil || !dir.IsDir() {
				continue
			}
			if err := copyPreview(ctx, dest, old); err != nil {
				return e, err
			}
		}
	}
	return e, nil
}

func renderPhoto(ctx context.Context, ffmpeg, source, dest string, size, quality int) error {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	args := []string{"-nostdin", "-v", "error", "-y", "-threads", "2", "-filter_threads", "1", "-i", source, "-vf", fmt.Sprintf("scale='min(%d,iw)':'min(%d,ih)':force_original_aspect_ratio=decrease", size, size), "-frames:v", "1", "-an", "-threads", "1"}
	if filepath.Ext(dest) == ".webp" {
		args = append(args, "-c:v", "libwebp", "-quality", fmt.Sprint(quality), "-compression_level", "3")
	} else {
		args = append(args, "-c:v", "png", "-f", "image2", "-update", "1")
	}
	cmd := exec.CommandContext(ctx, ffmpeg, append(args, dest)...)
	platform.HideSubprocessWindow(cmd)
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return fmt.Errorf("photo preview: %w", err)
	}
	return nil
}
