package tasks

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"

	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/mediaext"
	"github.com/stevecastle/shrike/platform"
)

// --- video-frames and frames-to-video ---
//
// The two ends of working on a clip picture by picture: video-frames writes a
// video's (or an animated GIF's) frames as numbered images, in order, and
// frames-to-video makes ONE video of the images wired into it, in the order
// they arrive. Between them any per-image task can run on every frame.

const (
	videoFramesCommand   = "video-frames"
	framesToVideoCommand = "frames-to-video"
)

var videoFramesOptions = []TaskOption{
	{Name: "fps", Label: "Frames per Second", Type: "number", Default: 0.0, Description: "How many frames to take per second of video; 0 = every frame"},
	{Name: "format", Label: "Image Format", Type: "enum", Choices: []string{"png", "jpg", "webp"}, Default: "png", Description: "png keeps every frame exact; jpg and webp are smaller"},
	{Name: "start", Label: "Start (s)", Type: "number", Default: 0.0, Description: "Where in the video to start"},
	{Name: "length", Label: "Length (s)", Type: "number", Default: 0.0, Description: "How much of the video to take; 0 = to the end"},
	{Name: "maxframes", Label: "Most Frames", Type: "number", Default: 0.0, Description: "Stop after this many frames; 0 = no limit"},
}

var videoFramesIO = taskIO(CatFFmpeg,
	ins(filesIn(PortMedia, "video or gif", PortVideo, PortImage)),
	outMany(PortImage, "frames"))

var framesToVideoOptions = []TaskOption{
	{Name: "fps", Label: "Frames per Second", Type: "number", Default: 24.0, Description: "How fast the frames play. Wire it from the Split node's Frames per Second to keep a clip's speed"},
	{Name: "format", Label: "Format", Type: "enum", Choices: []string{"mp4", "webm", "gif"}, Default: "mp4", Description: "mp4 (H.264), webm (VP9) or an animated gif"},
	{Name: "quality", Label: "Quality", Type: "enum", Choices: []string{"high", "medium", "small"}, Default: "high", Description: "Compression of an mp4 or webm"},
	{Name: "sortbyname", Label: "Sort by Name", Type: "bool", Default: false, Description: "Order the frames by file name (frame_2 before frame_10) instead of the order they are wired in"},
	{Name: "audio", Label: "Sound", Type: "string", Default: "", Description: "An audio file, or a video whose sound to use; the video ends with the shorter of the two"},
}

var framesToVideoIO = taskIO(CatFFmpeg,
	ins(
		filesIn(PortImage, "frames"),
		optFile("audio", "sound", PortAudio, PortAudio, PortVideo),
	),
	out(PortVideo, "video"))

// runFFmpegCmd runs one ffmpeg command, its messages going to the job log,
// and returns its real outcome.
func runFFmpegCmd(ctx context.Context, q *jobqueue.Queue, jobID, tag string, args []string) error {
	cmd := exec.CommandContext(ctx, deps.MustBundled("ffmpeg"), args...)
	platform.HideSubprocessWindow(cmd)
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	var last string
	s := bufio.NewScanner(stderr)
	s.Buffer(make([]byte, 64*1024), 1024*1024)
	for s.Scan() {
		last = s.Text()
		// the per-frame progress lines would flood the log
		if !strings.HasPrefix(last, "frame=") && !strings.HasPrefix(last, "size=") {
			_ = q.PushJobStdout(jobID, tag+": "+last)
		}
	}
	if err := cmd.Wait(); err != nil {
		if last != "" {
			return fmt.Errorf("ffmpeg failed: %s", last)
		}
		return err
	}
	return nil
}

// graphOutputDir is where a per-file task of a graph writes for the source
// abs: beside the original when its result is kept (also when the source is
// an earlier step's temp file), else the job's temp folder.
func graphOutputDir(j *jobqueue.Job, abs string) (string, error) {
	base := stripLokiTemp(abs)
	// a source inside a folder an earlier step made in its temp dir (a
	// frames folder) has no such folder beside the original
	if _, err := os.Stat(base); err != nil {
		base = filepath.Dir(base)
	}
	if j.Final == jobqueue.FinalKeep || j.WorkflowID == "" {
		return base, nil
	}
	dir := filepath.Join(base, ".loki-temp", j.ID)
	return dir, os.MkdirAll(dir, 0755)
}

func videoFramesTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	const tag = "frames"
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	fail := func(err error) error {
		q.PushJobStdout(j.ID, tag+": "+err.Error())
		q.ErrorJob(j.ID)
		return err
	}
	opts := ParseOptions(j, videoFramesOptions)
	fps := optFloat(opts, "fps")
	format := optString(opts, "format")
	if format != "jpg" && format != "webp" {
		format = "png"
	}
	start, length := optFloat(opts, "start"), optFloat(opts, "length")
	maxFrames := int(optFloat(opts, "maxframes"))

	res, err := resolveJobItemsRaw(j, q)
	if err != nil {
		return fail(fmt.Errorf("failed to resolve input: %w", err))
	}
	if len(res.Paths) == 0 {
		q.PushJobStdout(j.ID, tag+": no files to process")
		q.CompleteJob(j.ID)
		return nil
	}
	_ = q.SetJobProgress(j.ID, 0, len(res.Paths))
	for i, src := range res.Paths {
		if ctx.Err() != nil {
			return fail(ctx.Err())
		}
		if q.PauseRequested(j.ID) {
			q.PushJobStdout(j.ID, fmt.Sprintf("%s: paused at %d/%d - resume to continue", tag, i, len(res.Paths)))
			return jobqueue.ErrPaused
		}
		abs := absPath(src)
		name := strings.TrimSuffix(filepath.Base(abs), filepath.Ext(abs))
		base, derr := graphOutputDir(j, abs)
		if derr != nil {
			return fail(fmt.Errorf("failed to create the output folder: %w", derr))
		}
		dir := filepath.Join(base, name+"_frames")
		if j.Final == jobqueue.FinalKeep {
			if _, err := os.Stat(dir); err == nil {
				dir = resolveConflict(dir)
			}
		}
		if err := os.MkdirAll(dir, 0755); err != nil {
			return fail(fmt.Errorf("failed to create %s: %w", dir, err))
		}

		var args []string
		if start > 0 {
			args = append(args, "-ss", formatFloatArg(start))
		}
		args = append(args, "-i", abs)
		if length > 0 {
			args = append(args, "-t", formatFloatArg(length))
		}
		if fps > 0 {
			args = append(args, "-vf", "fps="+formatFloatArg(fps))
		} else {
			// every frame once, whatever the container's timestamps say
			args = append(args, "-fps_mode", "passthrough")
		}
		if maxFrames > 0 {
			args = append(args, "-frames:v", fmt.Sprint(maxFrames))
		}
		if format == "jpg" {
			args = append(args, "-q:v", "2")
		}
		args = append(args, "-y", filepath.Join(dir, name+"_%05d."+format))

		q.PushJobStdout(j.ID, fmt.Sprintf("%s: %s -> %s", tag, filepath.Base(abs), filepath.Base(dir)))
		if err := runFFmpegCmd(ctx, q, j.ID, tag, args); err != nil {
			return fail(fmt.Errorf("%s: %w", filepath.Base(abs), err))
		}
		entries, _ := os.ReadDir(dir)
		var frames []string
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(e.Name(), "."+format) {
				frames = append(frames, filepath.Join(dir, e.Name()))
			}
		}
		sort.Strings(frames) // zero-padded numbers: name order is frame order
		if len(frames) == 0 {
			return fail(fmt.Errorf("no frames came out of %s", filepath.Base(abs)))
		}
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: %d frames", tag, len(frames)))
		_ = q.RegisterOutputFiles(j.ID, frames)
		_ = q.SetJobProgress(j.ID, i+1, len(res.Paths))
	}
	q.CompleteJob(j.ID)
	return nil
}

var digitRuns = regexp.MustCompile(`\d+`)

// framesStem names a video after its first frame, without the frame number:
// clip_00001_grayscale.png -> clip_grayscale. The frame number is the last
// run of three or more digits standing as a word of its own (a year earlier
// in the name stays).
func framesStem(first string) string {
	base := path.Base(slashKey(first)) // a worker's Windows path on a Linux server too
	stem := strings.TrimSuffix(base, path.Ext(base))
	isSep := func(b byte) bool { return strings.IndexByte("_-. ", b) >= 0 }
	isDigit := func(b byte) bool { return b >= '0' && b <= '9' }
	for end := len(stem); end > 0; end-- {
		if !isDigit(stem[end-1]) || (end < len(stem) && !isSep(stem[end])) {
			continue
		}
		start := end
		for start > 0 && isDigit(stem[start-1]) {
			start--
		}
		if end-start >= 3 && start > 0 && isSep(stem[start-1]) {
			if out := strings.TrimRight(stem[:start-1]+stem[end:], "_-. "); out != "" {
				return out
			}
		}
		end = start + 1
	}
	return stem
}

// naturalKey orders names with numbers by their value (frame_2 < frame_10).
func naturalKey(s string) string {
	return digitRuns.ReplaceAllStringFunc(strings.ToLower(s), func(d string) string {
		return fmt.Sprintf("%012s", d)
	})
}

// concatList is an ffmpeg concat-demuxer script playing frames at fps.
func concatList(frames []string, fps float64) string {
	var b strings.Builder
	b.WriteString("ffconcat version 1.0\n")
	quote := func(p string) string {
		return "'" + strings.ReplaceAll(slashKey(p), "'", `'\''`) + "'"
	}
	for _, f := range frames {
		fmt.Fprintf(&b, "file %s\nduration %s\n", quote(f), formatFloatArg(1/fps))
	}
	// the demuxer drops the last entry's duration unless the file is named again
	if len(frames) > 0 {
		fmt.Fprintf(&b, "file %s\n", quote(frames[len(frames)-1]))
	}
	return b.String()
}

// framesToVideoArgs are the ffmpeg arguments making output from a concat list.
func framesToVideoArgs(list, audio, format, quality string, fps float64, output string) []string {
	args := []string{"-f", "concat", "-safe", "0", "-i", list}
	if audio != "" && format != "gif" {
		args = append(args, "-i", audio, "-map", "0:v:0", "-map", "1:a:0", "-shortest")
	}
	rate := formatFloatArg(fps)
	crf := map[string]string{"high": "17", "medium": "22", "small": "28"}[quality]
	if crf == "" {
		crf = "17"
	}
	switch format {
	case "gif":
		args = append(args, "-vf", "fps="+rate+",split[a][b];[a]palettegen[p];[b][p]paletteuse")
	case "webm":
		args = append(args, "-vf", "fps="+rate, "-c:v", "libvpx-vp9", "-crf", map[string]string{"17": "24", "22": "31", "28": "38"}[crf], "-b:v", "0", "-pix_fmt", "yuv420p")
		if audio != "" {
			args = append(args, "-c:a", "libopus")
		}
	default:
		// even sizes: H.264 in yuv420p cannot hold an odd width or height
		args = append(args, "-vf", "fps="+rate+",scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", crf, "-pix_fmt", "yuv420p", "-movflags", "+faststart")
		if audio != "" {
			args = append(args, "-c:a", "aac", "-b:a", "256k")
		}
	}
	return append(args, "-y", output)
}

func framesToVideoTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	const tag = "frames-to-video"
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	fail := func(err error) error {
		q.PushJobStdout(j.ID, tag+": "+err.Error())
		q.ErrorJob(j.ID)
		return err
	}
	opts := ParseOptions(j, framesToVideoOptions)
	fps := optFloat(opts, "fps")
	if fps <= 0 {
		fps = 24
	}
	fps = clampFloat(fps, 0.1, 240)
	format := optString(opts, "format")
	if format != "webm" && format != "gif" {
		format = "mp4"
	}
	audio := strings.TrimSpace(optString(opts, "audio"))
	if audio != "" {
		audio = absPath(strings.Split(audio, "\n")[0])
		if _, err := os.Stat(audio); err != nil {
			return fail(fmt.Errorf("sound not found: %s", audio))
		}
	}

	res, err := resolveJobItemsRaw(j, q)
	if err != nil {
		return fail(fmt.Errorf("failed to resolve input: %w", err))
	}
	var frames []string
	for _, p := range res.Paths {
		p = absPath(p)
		if !mediaext.IsImage(p) {
			q.PushJobStdout(j.ID, tag+": skipping "+filepath.Base(p)+" (not an image)")
			continue
		}
		if _, err := os.Stat(p); err != nil {
			q.PushJobStdout(j.ID, tag+": skipping missing file "+p)
			continue
		}
		frames = append(frames, p)
	}
	if len(frames) == 0 {
		return fail(fmt.Errorf("needs at least one image"))
	}
	if optBool(opts, "sortbyname") {
		sort.SliceStable(frames, func(a, b int) bool {
			return naturalKey(filepath.Base(frames[a])) < naturalKey(filepath.Base(frames[b]))
		})
	}

	first := frames[0]
	dir, derr := graphOutputDir(j, first)
	if derr != nil {
		return fail(fmt.Errorf("failed to create the output folder: %w", derr))
	}
	output := filepath.Join(dir, framesStem(first)+"_video."+format)
	if j.Final == jobqueue.FinalKeep || j.WorkflowID == "" {
		if _, err := os.Stat(output); err == nil {
			output = resolveConflict(output)
		}
	}

	list, err := os.CreateTemp("", "loki-frames-*.ffconcat")
	if err != nil {
		return fail(err)
	}
	defer os.Remove(list.Name())
	if _, err := list.WriteString(concatList(frames, fps)); err != nil {
		list.Close()
		return fail(err)
	}
	list.Close()

	_ = q.SetJobProgress(j.ID, 0, 1)
	q.PushJobStdout(j.ID, fmt.Sprintf("%s: %d frames at %s fps (%.2f s) -> %s", tag, len(frames), formatFloatArg(fps), float64(len(frames))/fps, filepath.Base(output)))
	if err := runFFmpegCmd(ctx, q, j.ID, tag, framesToVideoArgs(list.Name(), audio, format, optString(opts, "quality"), fps, output)); err != nil {
		return fail(err)
	}
	var created []string
	if j.Final == "" {
		// outside a graph the file still has to exist
		if st, err := os.Stat(output); err != nil || st.Size() == 0 {
			return fail(fmt.Errorf("no video was produced"))
		}
	} else if err := graphOutputDone(j, q, tag, output, &created); err != nil {
		return err
	}
	broadcastMediaCreated(j.ID, created)
	q.RegisterOutputFile(j.ID, output, first)
	_ = q.SetJobProgress(j.ID, 1, 1)
	q.CompleteJob(j.ID)
	return nil
}
