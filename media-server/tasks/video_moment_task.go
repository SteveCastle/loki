package tasks

import (
	"bufio"
	"context"
	"database/sql"
	"errors"
	"fmt"
	"io"
	"math"
	"os/exec"
	"path/filepath"
	"slices"
	"sync"
	"time"

	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/mediaext"
	"github.com/stevecastle/shrike/platform"
)

var videoEmbedOptions = []TaskOption{
	{Name: "mode", Label: "Index", Type: "enum", Choices: []string{"both", "frames", "motion", "transcript", "all", "everything"}, Default: "both", Description: "Both indexes frames and motion. All adds timestamped speech. Everything also indexes photos and representative video frames for ordinary visual search."},
	{Name: "generate-missing", Label: "Transcribe missing speech locally", Type: "bool", Default: false, Description: "In modes with speech, use Faster-Whisper for videos without transcript metadata or subtitles. Existing text is preserved."},
	{Name: "model", Label: "Frame model", Type: "enum", Choices: func() []string {
		var ids []string
		for _, m := range EmbedModelList() {
			ids = append(ids, m.ID)
		}
		return ids
	}(), Default: DefaultEmbedModelID},
	{Name: "fps", Label: "Frames per second", Type: "number", Default: 1.0, Description: "0.5, 1, 2 or 4 frames per second for still frame search"},
	{Name: "window", Label: "Motion window (seconds)", Type: "number", Default: 4.0, Description: "2, 4 or 8 seconds, with 50% overlap"},
	{Name: "overwrite", Label: "Rebuild selected indexes", Type: "bool", Default: false},
	{Name: "clear", Label: "Remove selected video embeddings only", Type: "bool", Default: false, Description: "Clear the selected indexes for the matching files. Leaves the videos and ordinary visual search intact."},
}

// DecodeMoments decodes one stream using a single FFmpeg process. The callback
// owns each JPEG. A zero rate keeps every frame, zero duration reads to EOF.
func DecodeMoments(ctx context.Context, path string, startMS, durationMS int64, fps float64, visit func(int64, []byte) error) error {
	ffmpeg := deps.BundledOrEmpty("ffmpeg")
	if ffmpeg == "" {
		return bundledMissing("ffmpeg")
	}
	return decodeMomentStream(ctx, ffmpeg, path, startMS, durationMS, fps, false, visit)
}

func decodeMomentStream(ctx context.Context, ffmpeg, path string, startMS, durationMS int64, fps float64, cuts bool, visit func(int64, []byte) error) error {
	if startMS < 0 || durationMS < 0 || fps < 0 || math.IsNaN(fps) || math.IsInf(fps, 0) {
		return errors.New("invalid video sample range")
	}
	args := []string{"-nostdin", "-hide_banner", "-nostats", "-v", "error", "-xerror", "-protocol_whitelist", "file", "-format_whitelist", localMediaFormats}
	if startMS > 0 {
		args = append(args, "-ss", fmt.Sprintf("%.3f", float64(startMS)/1000))
	}
	if durationMS > 0 {
		args = append(args, "-t", fmt.Sprintf("%.3f", float64(durationMS)/1000))
	}
	// Keep original presentation timestamps, including variable-rate videos.
	// A fixed time grid avoids the cumulative drift of t - prev_selected_t.
	filter := ""
	if fps > 0 {
		filter = fmt.Sprintf("select='isnan(prev_selected_t)+gt(floor(t*%[1]g),floor(prev_selected_t*%[1]g))", fps)
		if cuts {
			filter += "+gt(scene,0.35)"
		}
		filter += "',"
	}
	filter += "scale=w='min(448,iw)':h='min(448,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
	// FFmpeg writes one record with the exact packet size and PTS to stderr
	// before each JPEG to stdout. No filename parsing, temporary files or
	// need to guess where one JPEG ends and another starts.
	args = append(args, "-i", path, "-map", "0:V:0", "-an", "-sn", "-dn", "-vf", filter,
		"-fps_mode", "passthrough", "-enc_time_base", "1:1000000", "-c:v", "mjpeg", "-threads", "1", "-q:v", "3",
		"-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "frame {size} {pts}", "-flush_packets", "1", "-f", "image2pipe", "pipe:1")
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	cmd := exec.CommandContext(child, ffmpeg, args...)
	platform.HideSubprocessWindow(cmd)
	platform.SetBackgroundPriority(cmd)
	images, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	stats, err := cmd.StderrPipe()
	if err != nil {
		return err
	}
	if err = cmd.Start(); err != nil {
		return err
	}
	scan := bufio.NewScanner(stats)
	var count int
	for scan.Scan() {
		var size int
		var pts int64
		if n, _ := fmt.Sscanf(scan.Text(), "frame %d %d", &size, &pts); n != 2 || size <= 0 || size > 4<<20 {
			err = fmt.Errorf("ffmpeg: %.500s", scan.Text())
			break
		}
		jpeg := make([]byte, size)
		if _, err = io.ReadFull(images, jpeg); err != nil {
			break
		}
		ms := startMS + max(int64(0), (pts+500)/1000)
		if err = visit(ms, jpeg); err != nil {
			break
		}
		count++
	}
	if err == nil {
		err = scan.Err()
	}
	if err != nil {
		cancel()
	}
	waitErr := cmd.Wait()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err != nil {
		return err
	}
	if waitErr != nil {
		return fmt.Errorf("decode video: %w", waitErr)
	}
	if count == 0 {
		return errNoFrame
	}
	return nil
}

// MomentWindow converts an ordered sequence to the temporal model's 16
// inputs. Keep both endpoints, repeating frames on short or low-FPS clips.
func MomentWindow(frames [][]byte) [][]byte {
	if len(frames) == 0 {
		return nil
	}
	out := make([][]byte, 16)
	for i := range out {
		out[i] = frames[(i*(len(frames)-1)+7)/15]
	}
	return out
}

type momentTrack struct {
	model   string
	fps     float64
	window  int64
	encoder MomentEncoder
	loadErr error
}

// A track's checkpoint is the last *committed* timestamp. For motion it is
// the start of a window, so a resumed pass decodes the overlap again.
type momentWriter struct {
	*momentTrack
	id, resume int64
	pending    []media.Moment
	lastFlush  time.Time
}

func (w *momentWriter) flush(ctx context.Context, db *sql.DB, complete bool) error {
	if !complete && len(w.pending) < 32 && time.Since(w.lastFlush) < 10*time.Second {
		return nil
	}
	err := retryLocked(ctx, func() error { return media.SaveMoments(ctx, db, w.id, w.pending, complete) })
	if err == nil {
		w.pending = w.pending[:0]
		w.lastFlush = time.Now()
	}
	return err
}

func (w *momentWriter) append(ctx context.Context, db *sql.DB, start, end int64, input [][]byte) error {
	if start <= w.resume {
		return nil
	}
	var v []float32
	var err error
	if w.window == 0 {
		v, err = w.encoder.Image(input[0])
	} else {
		v, err = w.encoder.Video(MomentWindow(input))
	}
	if err != nil {
		return fmt.Errorf("encode %s at %.3fs: %w", w.model, float64(start)/1000, err)
	}
	w.pending = append(w.pending, media.Moment{StartMS: start, EndMS: end, Vector: v})
	w.resume = start
	return w.flush(ctx, db, false)
}

// motionBuffer holds a rolling window at the model's sampling rate. Never
// duplicate an already-covered half-window at EOF.
type motionBuffer struct {
	start, width, coveredUntil int64
	frames                     [][]byte
	times                      []int64
	emit                       func(int64, int64, [][]byte) error
}

func (b *motionBuffer) add(ms int64, frame []byte) error {
	if ms < b.start {
		return nil
	}
	for ms >= b.start+b.width {
		if len(b.frames) == 0 {
			// Skip a long gap without synthesizing clips.
			b.start = ms / (b.width / 2) * (b.width / 2)
			break
		}
		if err := b.emit(b.start, b.start+b.width, b.frames); err != nil {
			return err
		}
		b.coveredUntil = b.start + b.width
		b.start += b.width / 2
		for len(b.times) > 0 && b.times[0] < b.start {
			b.times = b.times[1:]
			b.frames = b.frames[1:]
		}
	}
	b.times = append(b.times, ms)
	b.frames = append(b.frames, frame)
	return nil
}

func (b *motionBuffer) finish(duration int64) error {
	if len(b.frames) == 0 {
		return nil
	}
	last := b.times[len(b.times)-1]
	if last < b.coveredUntil {
		return nil
	}
	if duration <= last {
		duration = last + max(int64(1), b.width/16)
	}
	return b.emit(b.start, min(b.start+b.width, duration), b.frames)
}

func videoTracks(opts map[string]any) ([]*momentTrack, error) {
	mode := optString(opts, "mode")
	rate := optFloat(opts, "fps")
	window := optFloat(opts, "window")
	model := optString(opts, "model")
	var tracks []*momentTrack
	if mode == "everything" && optBool(opts, "clear") {
		return nil, errors.New("choose a specific video index to clear. Everything cannot clear photo embeddings")
	}
	if mode == "frames" || mode == "both" || mode == "all" || mode == "everything" {
		if _, ok := EmbedModelByID(model); !ok {
			return nil, fmt.Errorf("unknown frame model %q", model)
		}
		if !slices.Contains([]float64{.5, 1, 2, 4}, rate) {
			return nil, errors.New("video-embed: fps must be 0.5, 1, 2 or 4")
		}
		tracks = append(tracks, &momentTrack{model: model, fps: rate})
	}
	if mode == "motion" || mode == "both" || mode == "all" || mode == "everything" {
		if !slices.Contains([]float64{2, 4, 8}, window) {
			return nil, errors.New("video-embed: window must be 2, 4 or 8 seconds")
		}
		tracks = append(tracks, &momentTrack{model: MomentMotionModel, window: int64(window) * 1000})
	}
	if len(tracks) == 0 && mode != "transcript" {
		return nil, fmt.Errorf("unknown video-embed mode %q", mode)
	}
	return tracks, nil
}

// Everything shares one resolved selection, one pause/cancel handle and one
// download per visual input. Use the existing embed op so ordinary search
// gets the same representative frame, active-index update and stats.
func indexMomentFile(ctx context.Context, db *sql.DB, path string, photo *ItemProcessor, writers []*momentWriter, logf func(string)) (bool, error) {
	local, cleanup, err := localizeItem(ctx, path)
	if err != nil {
		return false, err
	}
	defer cleanup()
	changed := false
	if photo != nil {
		var c *ItemCommit
		c, err = photo.Process(ctx, path, local)
		if err == nil && c != nil {
			err = retryLocked(ctx, c.Commit)
			changed = err == nil
		}
	}
	if len(writers) > 0 && ctx.Err() == nil {
		err = errors.Join(err, indexMomentStreams(ctx, db, local, writers, logf))
	}
	return changed, err
}

// Both indexes share one decode pass, even when loading a partially indexed
// video. Rewind to a whole grid boundary to preserve sampling after a seek.
func indexMomentStreams(ctx context.Context, db *sql.DB, path string, writers []*momentWriter, logf func(string)) error {
	var still *momentWriter
	var motion *motionBuffer
	var hz float64
	var period int64
	start := int64(math.MaxInt64)
	for _, w := range writers {
		if w.window == 0 {
			still = w
			hz = max(hz, w.fps)
			period = int64(1000 / w.fps)
			start = min(start, max(w.resume, 0)/period*period)
		} else {
			hz = max(hz, 16000/float64(w.window))
			motion = &motionBuffer{width: w.window, emit: func(a, b int64, frames [][]byte) error { return w.append(ctx, db, a, b, frames) }}
			if w.resume >= 0 {
				motion.start = w.resume + w.window/2
				motion.coveredUntil = w.resume + w.window
			}
			start = min(start, motion.start)
		}
	}
	// Every supported sample period and stride divides two seconds.
	start = start / 2000 * 2000
	var duration int64
	if deps.BundledOrEmpty("ffprobe") != "" {
		duration = int64(probeVideoDuration(ctx, path) * 1000)
	}
	lastLog := time.Now()
	lastBin := int64(-1)
	if still != nil && still.resume >= 0 {
		lastBin = still.resume / period
	}
	ffmpeg := deps.BundledOrEmpty("ffmpeg")
	if ffmpeg == "" {
		return bundledMissing("ffmpeg")
	}
	// A frame-only pass adds scene cuts. A shared decode keeps uniform
	// sampling for the temporal encoder and subsamples the stills below.
	cuts := motion == nil
	err := decodeMomentStream(ctx, ffmpeg, path, start, 0, hz, cuts, func(ms int64, jpeg []byte) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if still != nil && (cuts || ms/period > lastBin) {
			if err := still.append(ctx, db, ms, ms, [][]byte{jpeg}); err != nil {
				return err
			}
			lastBin = ms / period
		}
		if motion != nil {
			if err := motion.add(ms, jpeg); err != nil {
				return err
			}
		}
		if time.Since(lastLog) >= 10*time.Second {
			progress := fmt.Sprintf("%s at %.1fs", filepath.Base(path), float64(ms)/1000)
			if duration > 0 {
				progress += fmt.Sprintf(" of %.1fs (%.0f%%)", float64(duration)/1000, 100*float64(ms)/float64(duration))
			}
			logf(progress)
			lastLog = time.Now()
		}
		return nil
	})
	if err != nil {
		return err
	}
	if motion != nil {
		if err := motion.finish(duration); err != nil {
			return err
		}
	}
	for _, w := range writers {
		if err := w.flush(ctx, db, true); err != nil {
			return err
		}
	}
	return nil
}

func videoEmbedTask(j *jobqueue.Job, q *jobqueue.Queue, _ *sync.Mutex) error {
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	logf := func(s string) { _ = q.PushJobStdout(j.ID, s) }
	fail := func(err error) error {
		if ctx.Err() != nil {
			logf("Video indexing stopped. Saved checkpoints will be reused.")
			_ = q.CancelJob(j.ID)
			return ctx.Err()
		}
		logf(err.Error())
		_ = q.ErrorJob(j.ID)
		return err
	}
	if q.Db == nil {
		return fail(errors.New("missing library database"))
	}
	opts := ParseOptions(j, videoEmbedOptions)
	mode := optString(opts, "mode")
	target, err := singleVideoTarget(j.Input)
	if err != nil {
		return fail(err)
	}
	if target != nil {
		if mode != "frames" && mode != "motion" && mode != "transcript" {
			return fail(errors.New("choose a single video track"))
		}
		var exists bool
		if err := q.Db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM media WHERE path=?)", target.Path).Scan(&exists); err != nil {
			return fail(err)
		}
		if !exists {
			return fail(errors.New("video is no longer in the library"))
		}
		if optBool(opts, "clear") {
			q.SetJobItems(j.ID, []string{target.Path})
			_ = q.SetJobProgress(j.ID, 0, 1)
			if err := retryLocked(ctx, func() error { return target.clear(ctx, q.Db, mode) }); err != nil {
				return fail(err)
			}
			logf(fmt.Sprintf("Cleared %s embeddings (%s) for %s", mode, target.Model, target.Path))
			_ = q.RegisterOutputFile(j.ID, target.Path)
			_ = q.SetJobProgress(j.ID, 1, 1)
			_ = q.CompleteJob(j.ID)
			return nil
		}
	}
	tracks, err := videoTracks(opts)
	if err != nil {
		return fail(err)
	}
	defer func() {
		for _, t := range tracks {
			if t.encoder != nil {
				t.encoder.Close()
			}
		}
	}()
	var res resolvedItems
	if target != nil {
		res.Paths = []string{target.Path}
	} else {
		res, err = resolveJobItems(j, q)
		if err != nil {
			return fail(err)
		}
	}
	withPhotos := mode == "everything"
	paths := slices.DeleteFunc(res.Paths, func(p string) bool { return !mediaext.IsVideo(p) && !(withPhotos && mediaext.IsImage(p)) })
	slices.Sort(paths)
	paths = slices.Compact(paths)
	q.SetJobItems(j.ID, paths)
	n := len(paths)
	clearOnly := optBool(opts, "clear")
	overwrite := optBool(opts, "overwrite")
	withSpeech := mode == "transcript" || mode == "all" || withPhotos
	var photoOp *ItemProcessor
	var photoLoadErr error
	defer func() {
		if photoOp != nil && photoOp.Close != nil {
			photoOp.Close()
		}
	}()
	speech := transcriptIndexer{q: q, jobID: j.ID, embed: embedTranscript, logf: logf}
	if withSpeech && !clearOnly && optBool(opts, "generate-missing") {
		speech.generate = speech.generateLocal
		logf("Local transcription enabled for videos with no existing transcript.")
	}
	logf(fmt.Sprintf("Video Embedding: %d unique file(s), mode=%s model=%s fps=%g window=%gs overwrite=%t clear=%t",
		n, optString(opts, "mode"), optString(opts, "model"), optFloat(opts, "fps"), optFloat(opts, "window"), overwrite, clearOnly))
	// Overwrite otherwise destroys the checkpoint of a preemptively paused
	// item. Ordinary resumptions recheck the index itself for every source.
	resumed := overwrite && j.ProgressTotal == n && j.ProgressDone >= 0 && j.ProgressDone < n
	first := 0
	if resumed {
		first = j.ProgressDone
	}
	_ = q.SetJobProgress(j.ID, first, n)
	var processed, skipped, failed int
	var firstErr error
	for i := first; i < n; i++ {
		if ctx.Err() != nil {
			return fail(ctx.Err())
		}
		path := paths[i]
		var writers []*momentWriter
		var itemErr error
		var photo *ItemProcessor
		if withPhotos && photoLoadErr == nil {
			var indexed bool
			err := q.Db.QueryRowContext(ctx, "SELECT 0 FROM media WHERE path=?", path).Scan(&indexed)
			if err == nil && !overwrite {
				indexed, err = media.HasEmbedding(q.Db, path, optString(opts, "model"))
			}
			switch {
			case errors.Is(err, sql.ErrNoRows):
				logf("Skipped file outside the library: " + path)
			case err != nil:
				itemErr = err
			case !indexed || overwrite:
				if photoOp == nil {
					photoOp, photoLoadErr = prepareEmbedOp(&ItemRun{Job: j, Queue: q, Opts: opts, Workers: 1, Background: true})
					itemErr = photoLoadErr
				}
				photo = photoOp
			}
		}
		isVideo := mediaext.IsVideo(path)
		fileTracks := tracks
		if !isVideo {
			fileTracks = nil
		}
		for _, t := range fileTracks {
			if clearOnly {
				err := retryLocked(ctx, func() error { return media.ClearMoments(ctx, q.Db, path, t.model) })
				if err != nil {
					itemErr = err
					break
				}
				continue
			}
			if t.loadErr != nil {
				continue
			}
			rebuild := overwrite && !(resumed && i == first)
			if rebuild && t.encoder == nil {
				t.encoder, t.loadErr = NewMomentEncoder(ctx, t.model, true)
				if t.loadErr != nil {
					itemErr = t.loadErr
					continue
				}
			}
			w := &momentWriter{momentTrack: t, lastFlush: time.Now()}
			var done bool
			err := retryLocked(ctx, func() error {
				var e error
				w.id, w.resume, done, e = media.BeginMomentIndex(ctx, q.Db, path, t.model, t.fps, t.window, rebuild)
				return e
			})
			if errors.Is(err, sql.ErrNoRows) {
				logf("Skipped video outside the library: " + path)
				break
			}
			if err != nil {
				itemErr = err
				break
			}
			if done {
				continue
			}
			if t.encoder == nil {
				t.encoder, t.loadErr = NewMomentEncoder(ctx, t.model, true)
				if t.loadErr != nil {
					itemErr = t.loadErr
					continue
				}
			}
			writers = append(writers, w)
		}
		var photoChanged bool
		if photo != nil || len(writers) > 0 {
			var indexErr error
			photoChanged, indexErr = indexMomentFile(ctx, q.Db, path, photo, writers, logf)
			itemErr = errors.Join(itemErr, indexErr)
		}
		var speechChanged bool
		if withSpeech && isVideo && ctx.Err() == nil {
			var speechErr error
			speechChanged, speechErr = speech.index(ctx, path, overwrite, clearOnly)
			itemErr = errors.Join(itemErr, speechErr)
		}
		if ctx.Err() != nil {
			return fail(ctx.Err())
		}
		switch {
		case itemErr != nil:
			failed++
			logf(fmt.Sprintf("%s: %v", path, itemErr))
			if firstErr == nil {
				firstErr = itemErr
			}
		case len(writers) > 0 || clearOnly || speechChanged || photoChanged:
			processed++
			_ = q.RegisterOutputFile(j.ID, path)
		default:
			skipped++
		}
		_ = q.SetJobProgress(j.ID, i+1, n)
		if !withSpeech && !slices.ContainsFunc(tracks, func(t *momentTrack) bool { return t.loadErr == nil }) {
			break
		}
	}
	if withSpeech && !clearOnly {
		logf(fmt.Sprintf("Speech: %d transcribed, %d database copies saved, %d VTT files saved, %d sidecar failures, %d differing database copies preserved",
			speech.generated, speech.savedDB, speech.savedVTT, speech.sidecarFailures, speech.conflicts))
	}
	logf(fmt.Sprintf("Video Embedding: %d processed, %d skipped, %d failed", processed, skipped, failed))
	if firstErr != nil {
		return fail(fmt.Errorf("video index incomplete: %w", firstErr))
	}
	_ = q.CompleteJob(j.ID)
	return nil
}
