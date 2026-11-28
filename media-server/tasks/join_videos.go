package tasks

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/mediaext"
)

// --- join-videos ---
//
// Makes ONE video of the videos wired into it, one after another in the order
// they are wired (the shots of a sequence). Clips of another size or frame
// rate than the first are fitted to it (scaled inside, padded), so any mix
// joins. The sound is the clips' own, end to end (silence for a clip without
// any), or one sound track laid over the whole result from Sound Start: the
// song a music video's shots were made to.

const joinVideosCommand = "join-videos"

var joinVideosOptions = []TaskOption{
	{Name: "soundtrack", Label: "Sound Track", Type: "string", Default: "", Description: "An audio file, or a video whose sound to use, laid over the whole result instead of the clips' own sound"},
	{Name: "soundstart", Label: "Sound Start (s)", Type: "number", Default: 0.0, Description: "Where in the sound track the result starts"},
	{Name: "format", Label: "Format", Type: "enum", Choices: []string{"mp4", "webm"}, Default: "mp4", Description: "mp4 (H.264) or webm (VP9)"},
	{Name: "quality", Label: "Quality", Type: "enum", Choices: []string{"high", "medium", "small"}, Default: "high", Description: "Compression of the result"},
	{Name: "sortbyname", Label: "Sort by Name", Type: "bool", Default: false, Description: "Order the clips by file name instead of the order they are wired in"},
}

var joinVideosIO = taskIO(CatFFmpeg,
	ins(
		filesIn(PortVideo, "videos"),
		optFile("soundtrack", "sound track", PortAudio, PortAudio, PortVideo),
	),
	out(PortVideo, "video"))

// joinClip is one clip to join: whether it has sound, and how long it is
// (for the silence that stands in when it has none).
type joinClip struct {
	Path     string
	Audio    bool
	Duration float64
}

// joinVideosArgs are the ffmpeg arguments joining clips into output at w x h
// and fps (the first clip's). track, when set, is the sound of the whole
// result from trackStart; total (the clips' summed length) then ends it.
func joinVideosArgs(clips []joinClip, w, h int, fps, track string, trackStart, total float64, format, quality, output string) []string {
	var args []string
	for _, c := range clips {
		args = append(args, "-i", c.Path)
	}
	var f strings.Builder
	var pads strings.Builder
	own := track == ""
	for i, c := range clips {
		fmt.Fprintf(&f, "[%d:v:0]scale=%d:%d:force_original_aspect_ratio=decrease,pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=%s,format=yuv420p[v%d];", i, w, h, w, h, fps, i)
		fmt.Fprintf(&pads, "[v%d]", i)
		if !own {
			continue
		}
		if c.Audio {
			// cut (or padded) to exactly the picture's length: a decoded AAC
			// stream runs a few hundredths of a second past its video, and
			// concat would open that gap in the sound at every join and hold
			// a frame to cover it
			fit := ""
			if c.Duration > 0 {
				fit = ",apad,atrim=duration=" + formatFloatArg(c.Duration)
			}
			fmt.Fprintf(&f, "[%d:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo%s[a%d];", i, fit, i)
		} else {
			fmt.Fprintf(&f, "anullsrc=r=48000:cl=stereo,atrim=duration=%s[a%d];", formatFloatArg(c.Duration), i)
		}
		fmt.Fprintf(&pads, "[a%d]", i)
	}
	if own {
		fmt.Fprintf(&f, "%sconcat=n=%d:v=1:a=1[v][a]", pads.String(), len(clips))
	} else {
		if trackStart > 0 {
			args = append(args, "-ss", formatFloatArg(trackStart))
		}
		args = append(args, "-i", track)
		// (padded with silence: a track that ends early must not cut the picture)
		fmt.Fprintf(&f, "%sconcat=n=%d:v=1:a=0[v];[%d:a:0]aresample=48000,apad[a]", pads.String(), len(clips), len(clips))
	}
	args = append(args, "-filter_complex", f.String(), "-map", "[v]", "-map", "[a]")
	crf := map[string]string{"high": "17", "medium": "22", "small": "28"}[quality]
	if crf == "" {
		crf = "17"
	}
	if format == "webm" {
		args = append(args, "-c:v", "libvpx-vp9", "-crf", map[string]string{"17": "24", "22": "31", "28": "38"}[crf], "-b:v", "0", "-c:a", "libopus")
	} else {
		args = append(args, "-c:v", "libx264", "-crf", crf, "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "256k")
	}
	if !own {
		if total > 0 {
			args = append(args, "-t", formatFloatArg(total))
		} else {
			args = append(args, "-shortest")
		}
	}
	return append(args, "-y", output)
}

// probeJoinClip reads what joining needs of a clip (a variable so tests can
// stand in an answer).
var probeJoinClip = func(ctx context.Context, path string) (videoInfo, float64, error) {
	info, err := probeVideoInfo(ctx, path)
	if err != nil {
		return info, 0, err
	}
	return info, probeVideoDuration(ctx, path), nil
}

func joinVideosTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	const tag = joinVideosCommand
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	fail := func(err error) error {
		q.PushJobStdout(j.ID, tag+": "+err.Error())
		q.ErrorJob(j.ID)
		return err
	}
	opts := ParseOptions(j, joinVideosOptions)
	format := optString(opts, "format")
	if format != "webm" {
		format = "mp4"
	}
	track := strings.TrimSpace(optString(opts, "soundtrack"))
	if track != "" {
		track = absPath(strings.Split(track, "\n")[0])
		if _, err := os.Stat(track); err != nil {
			return fail(fmt.Errorf("sound track not found: %s", track))
		}
		if !probeHasAudio(track) {
			return fail(fmt.Errorf("the sound track has no sound: %s", filepath.Base(track)))
		}
	}
	trackStart := optFloat(opts, "soundstart")
	if trackStart < 0 {
		trackStart = 0
	}

	res, err := resolveJobItemsRaw(j, q)
	if err != nil {
		return fail(fmt.Errorf("failed to resolve input: %w", err))
	}
	var paths []string
	for _, p := range res.Paths {
		p = absPath(p)
		if !mediaext.IsVideo(p) {
			q.PushJobStdout(j.ID, tag+": skipping "+filepath.Base(p)+" (not a video)")
			continue
		}
		if _, err := os.Stat(p); err != nil {
			q.PushJobStdout(j.ID, tag+": skipping missing file "+p)
			continue
		}
		paths = append(paths, p)
	}
	if len(paths) == 0 {
		return fail(fmt.Errorf("needs at least one video"))
	}
	if optBool(opts, "sortbyname") {
		sort.SliceStable(paths, func(a, b int) bool {
			return naturalKey(filepath.Base(paths[a])) < naturalKey(filepath.Base(paths[b]))
		})
	}

	var clips []joinClip
	var w, h int
	var fps string
	total := 0.0
	known := true
	for i, p := range paths {
		info, dur, err := probeJoinClip(ctx, p)
		if err != nil {
			return fail(fmt.Errorf("%s: %w", filepath.Base(p), err))
		}
		if i == 0 {
			// (even: H.264 in yuv420p cannot hold an odd width or height)
			w, h, fps = info.W/2*2, info.H/2*2, info.FPS
		}
		if dur <= 0 {
			known = false
			if !info.Audio && track == "" {
				return fail(fmt.Errorf("%s: cannot read its length", filepath.Base(p)))
			}
		}
		total += dur
		clips = append(clips, joinClip{Path: p, Audio: info.Audio, Duration: dur})
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: %d. %s (%dx%d, %.2f s)", tag, i+1, filepath.Base(p), info.W, info.H, dur))
	}
	if !known {
		total = 0
	}

	first := paths[0]
	dir, derr := graphOutputDir(j, first)
	if derr != nil {
		return fail(fmt.Errorf("failed to create the output folder: %w", derr))
	}
	stem := strings.TrimSuffix(filepath.Base(first), filepath.Ext(first))
	output := filepath.Join(dir, stem+"_joined."+format)
	if j.Final == jobqueue.FinalKeep || j.WorkflowID == "" {
		if _, err := os.Stat(output); err == nil {
			output = resolveConflict(output)
		}
	}

	_ = q.SetJobProgress(j.ID, 0, 1)
	q.PushJobStdout(j.ID, fmt.Sprintf("%s: %d clips at %dx%d -> %s", tag, len(clips), w, h, filepath.Base(output)))
	if err := runFFmpegCmd(ctx, q, j.ID, tag, joinVideosArgs(clips, w, h, fps, track, trackStart, total, format, optString(opts, "quality"), output)); err != nil {
		return fail(err)
	}
	var created []string
	if j.Final == "" {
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
