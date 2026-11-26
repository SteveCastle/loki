package tasks

import (
	"fmt"
	"math"
	"path/filepath"
	"sync"

	"github.com/stevecastle/shrike/jobqueue"
)

// --- audio-window ---
//
// Cuts one window out of a longer sound: an audio file, or the soundtrack of
// a video (so a clip can feed any audio input with just its sound). It is the
// workflow graph's version of the Transform flow's sound-track window, and it
// keeps the same timing rule: a window lies on the video model's 24 fps frame
// grid, so a window cut for a video is exactly that video's frames long and
// consecutive windows join end to end into the original track.
//
// Length 0 follows the Reshoot node the window is wired to (the graph
// compiler fills in that node's generation length, snapped to the frames the
// model really makes); with nothing to follow it runs to the end of the
// track. Window steps on by whole lengths: window 2 starts where window 1
// ended.

const audioWindowCommand = "audio-window"

// audioWindowFPS is the video model's frame rate: the grid windows lie on.
const audioWindowFPS = 24.0

var audioWindowFormats = []string{"wav", "flac", "mp3", "m4a"}

var audioWindowOptions = []TaskOption{
	{Name: "start", Label: "Start (s)", Type: "number", Default: 0.0, Description: "Where in the track window 1 starts (snapped to the 24 fps frame grid)"},
	{Name: "length", Label: "Length (s)", Type: "number", Default: 0.0, Description: "The window's length. 0 = the wired Reshoot node's generation length (exactly its frames), else to the end of the track"},
	{Name: "window", Label: "Window", Type: "number", Default: 1.0, Description: "Which window: 1 starts at Start, 2 one length later, and so on, so windows join end to end"},
	{Name: "videoframes", Label: "Match Video Frames", Type: "bool", Default: true, Description: "Round the length up to what the video model really makes for it (17k+5 frames at 24 fps: 5 s is 124 frames, 5.167 s), so the window is exactly as long as a video generated with that length"},
	{Name: "format", Label: "Format", Type: "enum", Choices: audioWindowFormats, Default: "wav", Description: "wav and flac keep the cut sample-exact; mp3 and m4a are smaller"},
}

var audioWindowIO = taskIO(CatFFmpeg,
	ins(filesIn(PortMedia, "track", PortAudio, PortVideo)),
	outEach(PortAudio, "audio"))

// audioWindow is a window in seconds, on the frame grid. length 0 = to the end.
type audioWindow struct {
	Start, Length float64
}

// snapToFrames rounds seconds to the nearest frame of the 24 fps grid.
func snapToFrames(s float64) float64 {
	return math.Round(s*audioWindowFPS) / audioWindowFPS
}

// planAudioWindow resolves the options to the window that is cut.
func planAudioWindow(opts map[string]any) audioWindow {
	w := audioWindow{
		Start:  snapToFrames(math.Max(0, optFloat(opts, "start"))),
		Length: snapToFrames(math.Max(0, optFloat(opts, "length"))),
	}
	if v, ok := opts["videoframes"].(bool); (!ok || v) && w.Length > 0 {
		w.Length = reshootSeconds(w.Length)
	}
	if n := int(optFloat(opts, "window")); n > 1 && w.Length > 0 {
		w.Start += float64(n-1) * w.Length
	}
	return w
}

// audioWindowArgs are the ffmpeg arguments after "-i <input>". The seek is an
// output option, so the cut is sample-accurate rather than keyframe-aligned.
func audioWindowArgs(w audioWindow, format, output string) []string {
	args := []string{"-ss", formatFloatArg(w.Start)}
	if w.Length > 0 {
		args = append(args, "-t", formatFloatArg(w.Length))
	}
	args = append(args, "-vn")
	switch format {
	case "flac":
		args = append(args, "-c:a", "flac")
	case "mp3":
		args = append(args, "-c:a", "libmp3lame", "-q:a", "2")
	case "m4a":
		args = append(args, "-c:a", "aac", "-b:a", "256k")
	default:
		args = append(args, "-c:a", "pcm_s16le", "-ar", "48000")
	}
	return append(args, "-y", output)
}

func audioWindowTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	opts := ParseOptions(j, audioWindowOptions)
	w := planAudioWindow(opts)
	format := optString(opts, "format")
	known := false
	for _, f := range audioWindowFormats {
		known = known || f == format
	}
	if !known {
		format = "wav"
	}
	if w.Length > 0 {
		q.PushJobStdout(j.ID, fmt.Sprintf("audio-window: %.3f s from %.3f s (%d frames at 24 fps)", w.Length, w.Start, int(math.Round(w.Length*audioWindowFPS))))
	} else {
		q.PushJobStdout(j.ID, fmt.Sprintf("audio-window: from %.3f s to the end of the track", w.Start))
	}
	return runFFmpegOnFiles(j, q, mu, func(abs, dir, name, ext string) ([]string, string) {
		output := filepath.Join(dir, fmt.Sprintf("%s_%s.%s", name, windowLabel(w), format))
		return audioWindowArgs(w, format, output), output
	})
}

// windowLabel names a window in a file name: "12.5s-5.208s", or "audio" for
// a whole track.
func windowLabel(w audioWindow) string {
	if w.Length <= 0 && w.Start == 0 {
		return "audio"
	}
	if w.Length <= 0 {
		return formatFloatArg(math.Round(w.Start*1000)/1000) + "s-end"
	}
	return formatFloatArg(math.Round(w.Start*1000)/1000) + "s-" + formatFloatArg(math.Round(w.Length*1000)/1000) + "s"
}
