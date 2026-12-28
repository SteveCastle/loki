package tasks

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"
	_ "image/jpeg"
	"image/png"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	_ "golang.org/x/image/bmp"
	xdraw "golang.org/x/image/draw"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/mediaext"
	"github.com/stevecastle/shrike/platform"
	"github.com/stevecastle/shrike/transcribe"
)

func hasExistingMetadata(db *sql.DB, path, metadataType string) (bool, error) {
	query := fmt.Sprintf(`SELECT %s FROM media WHERE path = ?`, metadataType)
	var value sql.NullString
	if err := db.QueryRow(query, path).Scan(&value); err != nil {
		if err == sql.ErrNoRows {
			return false, nil
		}
		return false, err
	}
	return value.Valid && value.String != "", nil
}

// hasExistingHashAndSize reports whether path already has both a hash and a
// non-zero size. Used by the hash op's skip check so items hashed before size
// population existed still get their size repaired.
func hasExistingHashAndSize(db *sql.DB, path string) (bool, error) {
	var hash sql.NullString
	var size sql.NullInt64
	if err := db.QueryRow(`SELECT hash, size FROM media WHERE path = ?`, path).Scan(&hash, &size); err != nil {
		if err == sql.ErrNoRows {
			return false, nil
		}
		return false, err
	}
	return hash.Valid && hash.String != "" && size.Valid && size.Int64 > 0, nil
}

func hasExistingDimensions(db *sql.DB, path string) (bool, error) {
	var width, height sql.NullInt64
	if err := db.QueryRow(`SELECT width, height FROM media WHERE path = ?`, path).Scan(&width, &height); err != nil {
		if err == sql.ErrNoRows {
			return false, nil
		}
		return false, err
	}
	return width.Valid && height.Valid, nil
}

// hasExistingMtime reports whether media.mtime already holds a real timestamp,
// so the "Modified Time" op can skip it without --overwrite.
func hasExistingMtime(db *sql.DB, path string) (bool, error) {
	var mtime sql.NullInt64
	if err := db.QueryRow(`SELECT mtime FROM media WHERE path = ?`, path).Scan(&mtime); err != nil {
		if err == sql.ErrNoRows {
			return false, nil
		}
		return false, err
	}
	return mtime.Valid && mtime.Int64 > 0, nil
}

func updateMediaMetadata(db *sql.DB, path, metadataType, value string) error {
	query := fmt.Sprintf(`UPDATE media SET %s = ? WHERE path = ?`, metadataType)
	_, err := db.Exec(query, value, path)
	return err
}

// extractVideoFrame extracts a single representative frame from a video file.
// It seeks to the midpoint of the video (title cards, black intros, and fade-ins
// cluster at the start, so the middle is far more representative than frame 0),
// falling back to the first frame when the duration is unknown or the mid-seek
// yields nothing (e.g. single-frame GIFs).
//
// Parameters:
//   - ctx: context for cancellation
//   - videoPath: absolute path to the video file
//   - outputPath: desired output path (if empty, generates temp file)
//
// Returns:
//   - string: path to the extracted frame (caller is responsible for cleanup)
//   - error: if extraction fails
func extractVideoFrame(ctx context.Context, videoPath string, outputPath string) (string, error) {
	temporary := outputPath == ""
	if temporary {
		// Do not let source names supply image sequence patterns to ffmpeg.
		f, err := os.CreateTemp("", "lowkey-frame-*.jpg")
		if err != nil {
			return "", err
		}
		outputPath = f.Name()
		if err := f.Close(); err != nil {
			_ = os.Remove(outputPath)
			return "", err
		}
	}

	// Midpoint seek. Duration comes from a header-only probe; 0 means unknown.
	// Sub-second clips just take the first frame.
	seekTime := probeVideoDuration(ctx, videoPath) / 2
	if seekTime < 0.5 {
		seekTime = 0
	}

	err := runFFmpegSingleFrame(ctx, videoPath, outputPath, seekTime)
	if err != nil && seekTime > 0 && ctx.Err() == nil {
		// Mid-seek produced no frame (stream shorter than the container claims,
		// single-frame animations, etc.) — retry from the start.
		err = runFFmpegSingleFrame(ctx, videoPath, outputPath, 0)
	}
	if err != nil {
		if temporary {
			_ = os.Remove(outputPath)
		}
		return "", err
	}
	return outputPath, nil
}

// Restrict probing and extraction to standalone local media. In particular,
// never interpret a file with a video extension as a playlist or concat script.
const localMediaFormats = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,ogg,avi,asf,flv,mpeg,mpegts,m4v,h264,hevc,gif,apng,image2,jpeg_pipe,png_pipe,webp_pipe,bmp_pipe,tiff_pipe,wav,mp3,flac,aac,aiff,ape"

// runFFmpegSingleFrame extracts one frame at seekTime seconds into outputPath.
// -ss before -i is a fast keyframe-level seek (no decoding up to that point),
// so cost is roughly constant regardless of where in the video we seek.
func runFFmpegSingleFrame(ctx context.Context, videoPath, outputPath string, seekTime float64) error {
	args := []string{
		"-nostdin", "-protocol_whitelist", "file", "-format_whitelist", localMediaFormats,
	}
	// Still-image demuxers may produce no frame after even a zero seek.
	if seekTime > 0 {
		args = append(args, "-ss", fmt.Sprintf("%.3f", seekTime))
	}
	args = append(args,
		"-i", videoPath,
		"-frames:v", "1",
		"-q:v", "2",
		"-y",
		outputPath,
	)
	cmd := exec.CommandContext(ctx, deps.MustBundled("ffmpeg"), args...)
	platform.HideSubprocessWindow(cmd)
	output, err := cmd.CombinedOutput()
	if err != nil {
		// An arbitrary nonzero exit can also mean a full disk, missing input
		// or broken ffmpeg install. Only skip a known input decode failure.
		if ctx.Err() == nil && strings.Contains(string(output), "Invalid data found when processing input") {
			return fmt.Errorf("%w: %w", errUndecodable, err)
		}
		return fmt.Errorf("ffmpeg frame extraction failed (seek=%.2fs): %w\nOutput: %s",
			seekTime, err, string(output))
	}
	// ffmpeg exits 0 even when the seek lands past the last frame and nothing is
	// written, so verify the output exists.
	if info, statErr := os.Stat(outputPath); statErr != nil {
		if !os.IsNotExist(statErr) {
			return statErr
		}
		return fmt.Errorf("%w (seek=%.2fs): %w", errNoFrame, seekTime, statErr)
	} else if info.Size() == 0 {
		return errNoFrame
	}
	return nil
}

// errNoFrame is runFFmpegSingleFrame's "ffmpeg exited 0 but wrote nothing".
var errNoFrame = errors.New("ffmpeg completed but output file not found")

// probeVideoDuration returns the container duration in seconds from a
// header-only ffprobe (no frame decoding), or 0 when it can't be determined.
func probeVideoDuration(ctx context.Context, videoPath string) float64 {
	cmd := exec.CommandContext(ctx, deps.MustBundled("ffprobe"),
		"-v", "error",
		"-protocol_whitelist", "file", "-format_whitelist", localMediaFormats,
		"-show_entries", "format=duration",
		"-of", "default=noprint_wrappers=1:nokey=1",
		videoPath)
	platform.HideSubprocessWindow(cmd)
	out, err := cmd.Output()
	if err != nil {
		return 0
	}
	s := strings.TrimSpace(string(out))
	if s == "" || s == "N/A" {
		return 0
	}
	d, err := strconv.ParseFloat(s, 64)
	if err != nil || d < 0 {
		return 0
	}
	return d
}

// describeFile describes one media file with the text model.
func describeFile(ctx context.Context, q *jobqueue.Queue, jobID, mediaPath, model, customPrompt string) (string, error) {
	return imageText(ctx, q, jobID, mediaPath, textRequest{Prompt: resolveDescribePrompt(customPrompt), Model: model})
}

// imageText runs one text-model request on a media file: images as they are
// (normalized), anything else through an ffmpeg frame. req.Image is filled in.
func imageText(ctx context.Context, q *jobqueue.Queue, jobID, mediaPath string, req textRequest) (string, error) {
	var tempImagePath string
	var cleanupPaths []string
	source := "image"
	// Bytes the model reads directly; everything else (animated gif, tiff,
	// heic, avif, any video) gets an ffmpeg frame extracted first.
	if mediaext.IsDirectVisionImage(mediaPath) {
		tempImagePath = mediaPath
	} else {
		screenshotPath, err := extractVideoFrame(ctx, mediaPath, "")
		if err != nil {
			return "", fmt.Errorf("failed to extract video frame: %w", err)
		}
		cleanupPaths = append(cleanupPaths, screenshotPath)
		tempImagePath = screenshotPath
		source = "video-frame:" + filepath.Base(screenshotPath)
	}
	resizedPath, err := resizeImageIfNeeded(tempImagePath)
	if err != nil {
		for _, p := range cleanupPaths {
			_ = os.Remove(p)
		}
		return "", fmt.Errorf("failed to resize image: %w", err)
	}
	if resizedPath != tempImagePath {
		cleanupPaths = append(cleanupPaths, resizedPath)
	}
	logImageParseToJob(q, jobID, mediaPath, source, tempImagePath, resizedPath)
	logf := func(string) {}
	if q != nil && jobID != "" {
		logf = func(s string) { q.PushJobStdout(jobID, s) }
	}
	timeoutCtx, cancel := context.WithTimeout(ctx, 30*time.Minute)
	req.Image = resizedPath
	description, err := generateText(timeoutCtx, logf, req)
	cancel()
	if err != nil {
		for _, p := range cleanupPaths {
			_ = os.Remove(p)
		}
		return "", fmt.Errorf("text model: %w", err)
	}
	for _, p := range cleanupPaths {
		_ = os.Remove(p)
	}
	// Guard against a "blind" reply: the backend returned 200 with prose, but
	// the prose says it never got an image. Treat it as a failure so this text
	// is not persisted as the file's description — a silent save here is how the
	// bug hid for so long. No retry (caller decides); the job log shows it.
	if looksLikeNoImageResponse(description) {
		preview := strings.ReplaceAll(description, "\n", " ")
		if len(preview) > 160 {
			preview = preview[:160] + "…"
		}
		return "", fmt.Errorf("model returned a no-image response (image was not ingested by the backend): %q", preview)
	}
	return description, nil
}

// logImageParseToJob pushes one line into the per-job stdout (visible in the
// Jobs UI) confirming the image was located, decoded, and what is about to be
// handed to the vision backend. A healthy run and a "model went in blind" run
// previously produced identical job logs ("description: generated"); this line
// makes the difference inspectable: the true decoded format/dimensions, whether
// the file was resized/re-encoded, and the byte count actually sent. Pair it
// with the [vision:request]/[vision:response] lines in the server log.
func logImageParseToJob(q *jobqueue.Queue, jobID, originalPath, source, framePath, sentPath string) {
	if q == nil {
		return
	}
	var sentBytes int64
	if info, err := os.Stat(sentPath); err == nil {
		sentBytes = info.Size()
	}
	format, cm, w, h := "UNDECODABLE", "", 0, 0
	if f, err := os.Open(sentPath); err == nil {
		if cfg, fm, derr := image.DecodeConfig(f); derr == nil {
			format, cm, w, h = fm, colorModelName(cfg.ColorModel), cfg.Width, cfg.Height
		}
		_ = f.Close()
	}
	normalized := "no"
	if sentPath != framePath {
		normalized = "yes→" + filepath.Base(sentPath)
	}
	q.PushJobStdout(jobID, fmt.Sprintf(
		"  image: %s | source=%s | decoded=%s/%s %dx%d | normalized=%s | bytesSent=%d",
		filepath.Base(originalPath), source, format, cm, w, h, normalized, sentBytes))
}

// resizeImageIfNeeded normalizes an image for a vision backend: it guarantees
// the bytes handed to the model are in a universally-decodable format (PNG) and
// no larger than maxLongSide on the long edge.
//
// The original path is returned unchanged ONLY when the source is already a
// model-safe format (JPEG/PNG) AND within size. Anything else — webp, bmp,
// gif, tiff — is re-encoded to a PNG temp file even when it doesn't need
// resizing, so every backend gets a format it can decode.
//
// The caller is responsible for removing any returned temp file (it differs
// from the input path exactly when re-encoding happened).
func resizeImageIfNeeded(path string) (string, error) {
	// the engine scales to its own vision-token budget; this only bounds what is
	// sent (to a remote worker) and decoded
	const maxLongSide = 2560

	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	img, format, err := image.Decode(f)
	if err != nil {
		return "", fmt.Errorf("image decode failed: %w", err)
	}
	b := img.Bounds()
	longSide := b.Dx()
	if b.Dy() > longSide {
		longSide = b.Dy()
	}

	// JPEG and PNG are accepted by every vision backend we target; leave them
	// untouched when they also fit the size budget. Every other decoded format
	// is normalized below.
	safeFormat := format == "jpeg" || format == "png"
	if safeFormat && longSide <= maxLongSide {
		return path, nil
	}

	dst := img
	if longSide > maxLongSide {
		scale := float64(maxLongSide) / float64(longSide)
		w := int(float64(b.Dx()) * scale)
		h := int(float64(b.Dy()) * scale)
		if w < 1 {
			w = 1
		}
		if h < 1 {
			h = 1
		}
		resized := image.NewRGBA(image.Rect(0, 0, w, h))
		xdraw.CatmullRom.Scale(resized, resized.Bounds(), img, b, xdraw.Over, nil)
		dst = resized
	}

	out, err := os.CreateTemp("", "describe_resize_*.png")
	if err != nil {
		return "", err
	}
	tmpPath := out.Name()
	if err := png.Encode(out, dst); err != nil {
		_ = out.Close()
		_ = os.Remove(tmpPath)
		return "", err
	}
	if err := out.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return "", err
	}
	return tmpPath, nil
}

// resolveDescribePrompt returns the custom prompt when it has non-whitespace
// content, otherwise falls back to the prompt stored in app config. Extracted
// so the fallback rule can be unit-tested without a live vision backend.
func resolveDescribePrompt(custom string) string {
	if trimmed := strings.TrimSpace(custom); trimmed != "" {
		return trimmed
	}
	return appconfig.Get().DescribePrompt
}

// generateTranscriptWithFasterWhisper transcribes one file through the
// transcribe facade — the provider (local Faster-Whisper CLI today, possibly
// an HTTP service later) and its model/language/VAD settings come from config.
func generateTranscriptWithFasterWhisper(ctx context.Context, q *jobqueue.Queue, jobID string, filePath string) (string, error) {
	logFn := func(line string) {
		if q != nil && jobID != "" {
			q.PushJobStdout(jobID, "[transcribe] "+line)
		}
	}
	provider, req, err := transcribe.FromConfig(filePath, logFn)
	if err != nil {
		return "", err
	}
	if err := provider.Available(); err != nil {
		return "", err
	}
	res, err := provider.Transcribe(ctx, req)
	if err != nil {
		return "", err
	}
	return res.Text, nil
}

func getImageDimensions(path string) (int, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()
	cfg, _, err := image.DecodeConfig(f)
	if err != nil {
		return 0, 0, err
	}
	return cfg.Width, cfg.Height, nil
}

func getVideoDimensionsFFProbe(path string) (int, int, error) {
	cmd := exec.Command(deps.MustBundled("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", path)
	platform.HideSubprocessWindow(cmd)
	out, err := cmd.Output()
	if err != nil {
		return 0, 0, err
	}
	dims := strings.Split(strings.TrimSpace(string(out)), "x")
	if len(dims) != 2 {
		return 0, 0, errors.New("unexpected ffprobe output: " + string(out))
	}
	width, wErr := strconv.Atoi(dims[0])
	height, hErr := strconv.Atoi(dims[1])
	if wErr != nil || hErr != nil {
		return 0, 0, fmt.Errorf("failed to parse width/height from: %s", string(out))
	}
	return width, height, nil
}

func hashFirstNBytes(r io.Reader, n int64) (string, error) {
	if n < 0 {
		return "", errors.New("invalid byte count")
	}
	h := sha256.New()
	if _, err := io.Copy(h, io.LimitReader(r, n)); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func fileExistsInDatabase(db *sql.DB, path string) (bool, error) {
	var exists int
	if err := db.QueryRow(`SELECT 1 FROM media WHERE path = ? LIMIT 1`, path).Scan(&exists); err != nil {
		if err == sql.ErrNoRows {
			return false, nil
		}
		return false, err
	}
	return true, nil
}

// colorModelName maps a decoded color.Model to a short label. CMYK is the one
// worth watching for in JPEGs: Go decodes it fine, but the stb_image-based
// decoders in several local vision backends mishandle CMYK JPEGs and hand the
// model a blank/garbage frame — a plausible cause of "the model answered as if
// it never saw the (jpg) image" that leaves no error behind.
func colorModelName(m color.Model) string {
	switch m {
	case color.YCbCrModel:
		return "ycbcr"
	case color.CMYKModel:
		return "cmyk"
	case color.RGBAModel:
		return "rgba"
	case color.NRGBAModel:
		return "nrgba"
	case color.GrayModel:
		return "gray"
	case color.Gray16Model:
		return "gray16"
	default:
		return "other"
	}
}

// noImageResponseMarkers are first-person phrases a vision model emits when it
// got the prompt but no image — i.e. the backend never handed the image to the
// model (a non-vision model, or a preprocessor that dropped it, e.g. on an
// extreme aspect ratio). They are deliberately phrased from the model's "I
// wasn't given an image" perspective so they don't match descriptions that
// merely mention images ("a sign that reads no photography").
var noImageResponseMarkers = []string{
	"no image was provided",
	"no image provided",
	"since no image",
	"cannot see an image",
	"can't see an image",
	"cannot see any image",
	"can't see any image",
	"don't see an image",
	"do not see an image",
	"don't see any image",
	"do not see any image",
	"unable to view the image",
	"unable to see the image",
	"unable to view an image",
	"haven't provided an image",
	"have not provided an image",
	"didn't provide an image",
	"did not provide an image",
	"wasn't provided an image",
	"was not provided an image",
	"wasn't provided with an image",
	"was not provided with an image",
	"didn't receive an image",
	"did not receive an image",
	"no image attached",
	"no image was attached",
}

// looksLikeNoImageResponse reports whether content matches a known "I didn't
// get an image" pattern. Heuristic by design: it gates saving an obviously
// blind description, it does not judge correctness. Callers treat a hit as a
// failure so the bad text is never persisted to the library.
func looksLikeNoImageResponse(content string) bool {
	lc := strings.ToLower(content)
	for _, m := range noImageResponseMarkers {
		if strings.Contains(lc, m) {
			return true
		}
	}
	return false
}
