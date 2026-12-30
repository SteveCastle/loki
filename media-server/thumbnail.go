package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	lru "github.com/hashicorp/golang-lru/v2"
	depspkg "github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/heic"
	"github.com/stevecastle/shrike/mediaext"
	"github.com/stevecastle/shrike/platform"
	"github.com/stevecastle/shrike/storage"
)

const (
	// imageThumbTimeout is the maximum time allowed for generating an image thumbnail.
	imageThumbTimeout = 30 * time.Second
	// videoThumbTimeout is the maximum time allowed for generating a video thumbnail
	// (includes ffprobe duration detection + ffmpeg encoding).
	videoThumbTimeout = 60 * time.Second
)

// thumbSem limits concurrent ffmpeg processes to prevent resource starvation.
var thumbSem = make(chan struct{}, 4)

// inflightMu guards the inflight map for thumbnail deduplication.
var inflightMu sync.Mutex

// inflight tracks thumbnails currently being generated.
// Key is "mediaPath|cache|timeStamp", value is a channel that closes when done.
var inflight = map[string]chan struct{}{}

// thumbnailFileValid reports whether an on-disk thumbnail is usable. A
// frameless .mp4 (empty mdat box) is what older builds cached for
// single-frame GIFs — ffmpeg exits 0 after seeking past the only frame — so
// those must read as missing to get regenerated.
func thumbnailFileValid(path string) bool {
	info, err := os.Stat(path)
	if err != nil || info.Size() == 0 {
		return false
	}
	if strings.ToLower(filepath.Ext(path)) != ".mp4" {
		return true
	}
	return mp4HasFrames(path, info.Size())
}

// mp4HasFrames scans top-level MP4 boxes for an mdat with a non-empty payload.
func mp4HasFrames(path string, fileSize int64) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	hdr := make([]byte, 16)
	var offset int64
	for offset+8 <= fileSize {
		if _, err := f.ReadAt(hdr[:8], offset); err != nil {
			return false
		}
		size := int64(binary.BigEndian.Uint32(hdr[:4]))
		boxType := string(hdr[4:8])
		payload := size - 8
		switch size {
		case 0: // box extends to end of file
			size = fileSize - offset
			payload = size - 8
		case 1: // 64-bit largesize follows the type
			if _, err := f.ReadAt(hdr[8:16], offset+8); err != nil {
				return false
			}
			size = int64(binary.BigEndian.Uint64(hdr[8:16]))
			payload = size - 16
		}
		if boxType == "mdat" && payload > 0 {
			return true
		}
		if size < 8 {
			return false
		}
		offset += size
	}
	return false
}

// formatTimeStamp formats a float64 timestamp the same way JavaScript's
// Number.toString() does — no trailing zeros, no exponent for normal values.
// This ensures the hash matches the Electron app's thumbnail cache.
func formatTimeStamp(ts float64) string {
	return strconv.FormatFloat(ts, 'f', -1, 64)
}

// thumbKey builds a dedup key for a thumbnail generation request.
func thumbKey(mediaPath, cache string, timeStamp float64) string {
	return fmt.Sprintf("%s|%s|%s", mediaPath, cache, formatTimeStamp(timeStamp))
}

func generateThumbnailThrottled(ctx context.Context, mediaPath, basePath, cache string, timeStamp float64) (string, error) {
	return withThumbnailSlot(ctx, thumbKey(mediaPath, cache, timeStamp), func() (string, error) {
		path := getThumbnailPath(mediaPath, basePath, cache, timeStamp)
		if thumbnailFileValid(path) {
			return path, nil
		}
		// A scroll can cancel the wait. Finish an encode once started so the
		// next tile can reuse it. Explicit regeneration jobs stay cancellable.
		return generateThumbnail(context.Background(), mediaPath, basePath, cache, timeStamp)
	})
}

// Reads and explicit rebuilds share a per-key lock and an FFmpeg concurrency
// limit. Recheck cache hits inside the lock so a waiter reuses a fresh result.
func withThumbnailSlot(ctx context.Context, key string, run func() (string, error)) (string, error) {
	for {
		inflightMu.Lock()
		ch, busy := inflight[key]
		if !busy {
			break // still holding inflightMu
		}
		inflightMu.Unlock()
		// Wait for the in-flight generation to finish
		select {
		case <-ch:
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}
	// Register ourselves as in-flight (inflightMu is held)
	done := make(chan struct{})
	inflight[key] = done
	inflightMu.Unlock()

	defer func() {
		inflightMu.Lock()
		delete(inflight, key)
		close(done)
		inflightMu.Unlock()
	}()

	// Acquire semaphore slot (waits while 4 ffmpeg processes are running)
	select {
	case thumbSem <- struct{}{}:
	case <-ctx.Done():
		return "", ctx.Err()
	}
	defer func() { <-thumbSem }()

	if err := ctx.Err(); err != nil {
		return "", err
	}
	return run()
}

// Thumbnail sizes matching the Electron app
var cacheSizes = map[string]int{
	"thumbnail_path_1200": 1200,
	"thumbnail_path_600":  600,
	"thumbnail_path_100":  100,
}

// frameGrabExtensions are the formats a thumbnail must be extracted FROM
// rather than resized: animated containers, plus .gif, which mediaext
// classifies as an image everywhere else but which needs a frame grab here.
var frameGrabExtensions = map[string]bool{
	".gif": true, ".ogg": true,
}

func getFileType(filePath string) string {
	ext := strings.ToLower(filepath.Ext(filePath))
	if frameGrabExtensions[ext] || mediaext.IsVideo(filePath) {
		return "video"
	}
	if mediaext.IsImage(filePath) {
		return "image"
	}
	return "other"
}

func createHash(input string) string {
	h := sha256.Sum256([]byte(input))
	return fmt.Sprintf("%x", h)
}

// getThumbnailPath computes the expected thumbnail path for a media file.
func getThumbnailPath(mediaPath, basePath, cache string, timeStamp float64) string {
	thumbDir := filepath.Join(basePath, cache)
	hashInput := mediaPath
	if timeStamp != 0 {
		hashInput += formatTimeStamp(timeStamp)
	}
	fileName := createHash(hashInput)
	if getFileType(mediaPath) == "video" {
		fileName += ".mp4"
	}
	return filepath.Join(thumbDir, fileName)
}

func getS3ThumbnailPath(mediaPath string, backend *storage.S3Backend, cache string, timeStamp float64) string {
	hashInput := mediaPath
	if timeStamp != 0 {
		hashInput += formatTimeStamp(timeStamp)
	}
	fileName := createHash(hashInput)
	if getFileType(mediaPath) == "video" {
		fileName += ".mp4"
	} else {
		fileName += ".png"
	}
	return backend.ThumbnailPath(fileName)
}

func generateS3ThumbnailThrottled(ctx context.Context, mediaPath string, backend *storage.S3Backend, cache string, timeStamp float64) (string, error) {
	return cachedS3Thumbnail(ctx, mediaPath, backend, cache, timeStamp, false)
}

func cachedS3Thumbnail(ctx context.Context, mediaPath string, backend *storage.S3Backend, cache string, timeStamp float64, force bool) (string, error) {
	// S3 shares one key across sizes, including timestamped previews.
	path := getS3ThumbnailPath(mediaPath, backend, cache, timeStamp)
	return withThumbnailSlot(ctx, path, func() (string, error) {
		if !force {
			exists, err := backend.Exists(ctx, path)
			if err != nil {
				return "", err
			}
			if exists {
				return path, nil
			}
		}
		return generateS3Thumbnail(ctx, mediaPath, backend, cache, timeStamp)
	})
}

func downloadThumbnailSource(ctx context.Context, mediaPath string, backend *storage.S3Backend) (string, error) {
	// Download source to temp file
	reader, err := backend.Download(ctx, mediaPath)
	if err != nil {
		return "", fmt.Errorf("failed to download %s: %w", mediaPath, err)
	}
	defer reader.Close()

	ext := filepath.Ext(mediaPath)
	tmpSource, err := os.CreateTemp("", "loki-thumb-src-*"+ext)
	if err != nil {
		return "", fmt.Errorf("failed to create temp file: %w", err)
	}
	tmpSourcePath := tmpSource.Name()
	if _, err := io.Copy(tmpSource, reader); err != nil {
		tmpSource.Close()
		os.Remove(tmpSourcePath)
		return "", fmt.Errorf("failed to write temp source: %w", err)
	}
	if err := tmpSource.Close(); err != nil {
		os.Remove(tmpSourcePath)
		return "", err
	}
	return tmpSourcePath, nil
}

func generateS3Thumbnail(ctx context.Context, mediaPath string, backend *storage.S3Backend, cache string, timeStamp float64) (string, error) {
	tmpSourcePath, err := downloadThumbnailSource(ctx, mediaPath, backend)
	if err != nil {
		return "", err
	}
	defer os.Remove(tmpSourcePath)
	ext := filepath.Ext(mediaPath)
	// Generate thumbnail to temp output using existing ffmpeg functions
	ffmpegPath := depspkg.BundledOrEmpty("ffmpeg")
	if ffmpegPath == "" {
		return "", fmt.Errorf("ffmpeg not found")
	}

	// Determine output extension
	outExt := ".png"
	if getFileType(mediaPath) == "video" {
		outExt = ".mp4"
	}
	tmpOutput, err := os.CreateTemp("", "loki-thumb-out-*"+outExt)
	if err != nil {
		return "", fmt.Errorf("failed to create temp output: %w", err)
	}
	tmpOutputPath := tmpOutput.Name()
	tmpOutput.Close()
	defer os.Remove(tmpOutputPath)

	fileType := getFileType(mediaPath)
	switch fileType {
	case "image":
		source := tmpSourcePath
		if heic.IsHeic(mediaPath) {
			// A throwaway copy: render it without filling the display cache.
			jpeg, err := heic.Render(ffmpegPath, tmpSourcePath)
			if err != nil {
				return "", err
			}
			source = tmpSourcePath + ".jpg"
			if err := os.WriteFile(source, jpeg, 0o644); err != nil {
				return "", fmt.Errorf("failed to write HEIC rendering: %w", err)
			}
			defer os.Remove(source)
		}
		if err := generateImageThumbnail(ffmpegPath, source, tmpOutputPath, cache); err != nil {
			return "", err
		}
	case "video":
		if err := generateVideoThumbnailContext(ctx, ffmpegPath, tmpSourcePath, tmpOutputPath, cache, timeStamp); err != nil {
			return "", err
		}
	default:
		return "", fmt.Errorf("unsupported file type: %s", ext)
	}

	if !thumbnailFileValid(tmpOutputPath) {
		return "", fmt.Errorf("empty thumbnail for %s", mediaPath)
	}

	// Upload result to S3
	thumbPath := getS3ThumbnailPath(mediaPath, backend, cache, timeStamp)
	outputFile, err := os.Open(tmpOutputPath)
	if err != nil {
		return "", fmt.Errorf("failed to open generated thumbnail: %w", err)
	}
	defer outputFile.Close()

	contentType := "image/png"
	if fileType == "video" {
		contentType = "video/mp4"
	}
	if err := backend.Upload(ctx, thumbPath, outputFile, contentType); err != nil {
		return "", fmt.Errorf("failed to upload thumbnail: %w", err)
	}

	return thumbPath, nil
}

// generateThumbnail creates a thumbnail for the given media file using ffmpeg.
// Returns the full path to the generated thumbnail.
func generateThumbnail(ctx context.Context, mediaPath, basePath, cache string, timeStamp float64) (string, error) {
	ffmpegPath := depspkg.BundledOrEmpty("ffmpeg")
	if ffmpegPath == "" {
		return "", fmt.Errorf("ffmpeg not found")
	}

	thumbPath := getThumbnailPath(mediaPath, basePath, cache, timeStamp)

	// Ensure the thumbnail directory exists
	if err := os.MkdirAll(filepath.Dir(thumbPath), 0755); err != nil {
		return "", fmt.Errorf("failed to create thumbnail directory: %w", err)
	}

	fileType := getFileType(mediaPath)
	switch fileType {
	case "image":
		source := mediaPath
		if heic.IsHeic(mediaPath) {
			// Scale from the display JPEG: ffmpeg won't put -vf on top of
			// the filtergraph it builds for a tile grid, and the JPEG keeps
			// the ICC profile grid assembly drops.
			info, err := os.Stat(mediaPath)
			if err != nil {
				return "", err
			}
			if source, _, err = heicDisplayFile(context.Background(), mediaPath, info); err != nil {
				return "", err
			}
		}
		if err := generateImageThumbnail(ffmpegPath, source, thumbPath, cache); err != nil {
			return "", err
		}
	case "video":
		if err := replaceVideoThumbnail(ctx, ffmpegPath, mediaPath, thumbPath, cache, timeStamp); err != nil {
			return "", err
		}
	default:
		return "", fmt.Errorf("unsupported file type for thumbnails: %s", filepath.Ext(mediaPath))
	}

	return thumbPath, nil
}

func generateImageThumbnail(ffmpegPath, mediaPath, thumbPath, cache string) error {
	targetSize := 600
	if sz, ok := cacheSizes[cache]; ok {
		targetSize = sz
	}

	scaleExpr := fmt.Sprintf("scale='min(%d,iw)':-2:force_original_aspect_ratio=decrease", targetSize)
	args := []string{
		"-y",
		"-i", mediaPath,
		"-vf", scaleExpr,
		"-f", "image2",
		"-vcodec", "png",
		"-frames:v", "1",
		thumbPath,
	}

	ctx, cancel := context.WithTimeout(context.Background(), imageThumbTimeout)
	defer cancel()

	cmd := exec.CommandContext(ctx, ffmpegPath, args...)
	platform.HideSubprocessWindow(cmd)
	if output, err := cmd.CombinedOutput(); err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			log.Printf("ffmpeg image thumbnail timed out after %v for %s", imageThumbTimeout, mediaPath)
			return fmt.Errorf("ffmpeg timed out after %v", imageThumbTimeout)
		}
		log.Printf("ffmpeg image thumbnail failed for %s: %s", mediaPath, string(output))
		return fmt.Errorf("ffmpeg failed: %w", err)
	}
	return nil
}

func generateVideoThumbnail(ffmpegPath, mediaPath, thumbPath, cache string, timeStamp float64) error {
	return generateVideoThumbnailContext(context.Background(), ffmpegPath, mediaPath, thumbPath, cache, timeStamp)
}

func generateVideoThumbnailContext(ctx context.Context, ffmpegPath, mediaPath, thumbPath, cache string, timeStamp float64) error {
	return generateVideoThumbnailWithProbe(ctx, ffmpegPath, depspkg.BundledOrEmpty("ffprobe"), mediaPath, thumbPath, cache, timeStamp)
}

// The API reserves zero for a midpoint preview and -1 for the first frame.
// Shift the window at the ends to retain four seconds whenever possible.
func videoThumbnailStart(duration, timeStamp float64) float64 {
	center := timeStamp
	if center == 0 {
		center = duration / 2
	}
	start := center - 2
	if duration > 0 {
		start = min(start, duration-4)
	}
	return max(0, start)
}

func generateVideoThumbnailWithProbe(ctx context.Context, ffmpegPath, ffprobePath, mediaPath, thumbPath, cache string, timeStamp float64) error {
	return encodeVideoPreview(ctx, ffmpegPath, ffprobePath, mediaPath, thumbPath, cache, timeStamp, nil)
}

type previewWindow struct{ start, end float64 }

// Multiple search hits and tags can touch one long source in a single scroll.
// File size and high-resolution mtime keep the probe cache revision-specific.
type durationKey struct {
	path           string
	size, modified int64
}

var previewDurations, _ = lru.New[durationKey, float64](4096)

func encodeVideoPreview(ctx context.Context, ffmpegPath, ffprobePath, mediaPath, thumbPath, cache string, timeStamp float64, window *previewWindow) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	// Get video duration using ffprobe (with its own timeout)
	durationSec := 0.0
	var revision durationKey
	if info, err := os.Stat(mediaPath); err == nil {
		revision = durationKey{mediaPath, info.Size(), info.ModTime().UnixNano()}
		durationSec, _ = previewDurations.Get(revision)
	}
	if durationSec == 0 && ffprobePath != "" {
		probeCtx, probeCancel := context.WithTimeout(ctx, 15*time.Second)
		defer probeCancel()

		probeArgs := []string{
			"-v", "quiet",
			"-print_format", "json",
			"-select_streams", "V:0",
			"-show_entries", "stream=duration:format=duration",
			mediaPath,
		}
		cmd := exec.CommandContext(probeCtx, ffprobePath, probeArgs...)
		platform.HideSubprocessWindow(cmd)
		if output, err := cmd.Output(); err == nil {
			type timing struct {
				Duration string `json:"duration"`
			}
			var result struct {
				Streams []timing `json:"streams"`
				Format  timing   `json:"format"`
			}
			if json.Unmarshal(output, &result) == nil {
				// Audio can outlast the video. Prefer the selected video stream.
				for _, source := range append(result.Streams, result.Format) {
					if d, err := strconv.ParseFloat(source.Duration, 64); err == nil && d > 0 {
						durationSec = d
						break
					}
				}
			}
		} else if ctx.Err() != nil {
			return ctx.Err()
		} else if probeCtx.Err() == context.DeadlineExceeded {
			log.Printf("ffprobe timed out for %s, proceeding without duration", mediaPath)
		}
	}

	if revision.path != "" && durationSec > 0 {
		previewDurations.Add(revision, durationSec)
	}
	thumbnailTime := videoThumbnailStart(durationSec, timeStamp)

	targetSize := 448
	if sz, ok := cacheSizes[cache]; ok {
		targetSize = min(targetSize, sz)
	}
	// Keep GIF and high-chroma sources playable on browser H.264 decoders.
	scaleExpr := fmt.Sprintf("scale='min(%d,iw)':'min(%d,ih)':force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p", targetSize, targetSize)

	run := func(seek float64) error {
		if window != nil {
			window.start, window.end = seek, seek+4
			if durationSec > 0 {
				window.end = min(window.end, durationSec)
			}
		}
		args := []string{"-v", "error", "-nostdin", "-y", "-threads", "2", "-filter_threads", "1"}
		if seek > 0 {
			args = append(args, "-ss", fmt.Sprintf("%.3f", seek))
		}
		args = append(args, "-i", mediaPath, "-map", "0:V:0", "-vf", scaleExpr, "-t", "4", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-threads", "2", "-movflags", "+faststart", thumbPath)

		encodeCtx, cancel := context.WithTimeout(ctx, videoThumbTimeout)
		defer cancel()

		cmd := exec.CommandContext(encodeCtx, ffmpegPath, args...)
		platform.HideSubprocessWindow(cmd)
		if output, err := cmd.CombinedOutput(); err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if encodeCtx.Err() == context.DeadlineExceeded {
				log.Printf("ffmpeg video thumbnail timed out after %v for %s", videoThumbTimeout, mediaPath)
				return fmt.Errorf("ffmpeg timed out after %v", videoThumbTimeout)
			}
			log.Printf("ffmpeg video thumbnail failed for %s: %s", mediaPath, string(output))
			return fmt.Errorf("ffmpeg failed: %w", err)
		}
		return nil
	}

	if err := run(thumbnailTime); err != nil {
		return err
	}
	if thumbnailFileValid(thumbPath) {
		return nil
	}
	if thumbnailTime > 0 {
		log.Printf("ffmpeg encoded no frames at %.3fs for %s, retrying from first frame", thumbnailTime, mediaPath)
		if err := run(0); err != nil {
			return err
		}
		if thumbnailFileValid(thumbPath) {
			return nil
		}
	}
	os.Remove(thumbPath)
	return fmt.Errorf("ffmpeg produced an empty thumbnail for %s", mediaPath)
}
