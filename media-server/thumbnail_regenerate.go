package main

import (
	"context"
	"database/sql"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/stevecastle/shrike/storage"
	"github.com/stevecastle/shrike/tasks"
)

// Encode beside the cached MP4. Rename replaces the previous file only after
// FFmpeg has produced a valid preview and closed it, even on a forced rebuild.
func replaceVideoThumbnail(ctx context.Context, ffmpeg, source, dest, cache string, ts float64) error {
	f, err := os.CreateTemp(filepath.Dir(dest), ".lowkey-*.mp4")
	if err != nil {
		return err
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if err := f.Close(); err != nil {
		return err
	}
	if err := generateVideoThumbnailContext(ctx, ffmpeg, source, tmp, cache, ts); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return os.Rename(tmp, dest)
}

func wireThumbnailRegeneration(reg *storage.Registry) {
	tasks.SetThumbnailRegenerator(func(ctx context.Context, db *sql.DB, path string, ts float64, searchPreview bool) error {
		return regenerateSelectedThumbnail(ctx, db, reg, path, ts, searchPreview)
	})
}

func regenerateSelectedThumbnail(ctx context.Context, db *sql.DB, reg *storage.Registry, path string, ts float64, searchPreview bool) error {
	if m := previewManagerFor(db); m != nil && (searchPreview || !strings.HasPrefix(path, "s3://")) {
		p := previewRequest{Path: path, TimeStamp: ts, Search: searchPreview, Cache: "thumbnail_path_600", Force: true, Priority: "background"}
		if _, err := m.resolve(ctx, p); err != nil {
			return err
		}
		p.Cache = "thumbnail_path_100"
		k, err := p.key()
		if err != nil {
			return err
		}
		_, indexed := m.idx.Lookup(k)
		if _, ok := m.discover(k, p); indexed || ok {
			_, err = m.resolve(ctx, p)
		}
		return err
	}
	// Follow the job's library even when a different database becomes active.
	var databasePath string
	if err := db.QueryRowContext(ctx, "SELECT file FROM pragma_database_list WHERE name='main'").Scan(&databasePath); err != nil {
		return err
	}
	if databasePath == "" {
		return fmt.Errorf("no library cache directory")
	}
	base := filepath.Dir(databasePath)
	if searchPreview {
		base = filepath.Join(base, searchPreviewDir)
	}
	// Copy Thumbnails uses the standard cache. Update other cached sizes
	// for this exact timestamp only. S3 has a single key for all sizes.
	for _, cache := range []string{"thumbnail_path_600", "thumbnail_path_1200", "thumbnail_path_100"} {
		if cache != "thumbnail_path_600" {
			if !searchPreview && strings.HasPrefix(path, "s3://") {
				break
			}
			if _, err := os.Stat(getThumbnailPath(path, base, cache, ts)); os.IsNotExist(err) {
				continue
			} else if err != nil {
				return err
			}
		}
		var err error
		if searchPreview {
			_, err = searchThumbnail(ctx, reg, path, base, cache, ts, true)
		} else {
			_, err = rebuildThumbnail(ctx, db, reg, path, base, cache, ts)
		}
		if err != nil {
			return fmt.Errorf("%s: %w", cache, err)
		}
	}
	return nil
}

func rebuildThumbnail(ctx context.Context, db *sql.DB, reg *storage.Registry, path, base, cache string, ts float64) (string, error) {
	var dest string
	var err error
	if strings.HasPrefix(path, "s3://") {
		backend, ok := reg.BackendFor(path).(*storage.S3Backend)
		if !ok {
			return "", fmt.Errorf("no S3 backend for %s", path)
		}
		dest, err = cachedS3Thumbnail(ctx, path, backend, cache, ts, true)
	} else {
		dest, err = withThumbnailSlot(ctx, thumbKey(path, cache, ts), func() (string, error) {
			return generateThumbnail(ctx, path, base, cache, ts)
		})
	}
	// Only the two default preview columns exist. A tag must never displace
	// the file's midpoint preview in the library.
	if err == nil && ts == 0 && (cache == "thumbnail_path_600" || cache == "thumbnail_path_1200") {
		_, err = db.ExecContext(ctx, "UPDATE media SET "+cache+" = ? WHERE path = ?", dest, path)
	}
	return dest, err
}
