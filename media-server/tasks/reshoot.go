package tasks

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/mediaext"
)

// --- reshoot (loki-reshoot) ---
//
// Wraps the standalone `loki-reshoot` CLI (MiniMax H3, or the distilled
// 8-step FastH3 Omni with `model` = fast): reference images,
// videos and audio -> one video with sound. Unlike retouch this task is NOT
// per-file: every input of the job (plus the `refs` option) becomes one
// reference of a single generation, producing ONE `<first>_reshoot.mp4`
// beside the first input (or in the workflow temp dir when chained).

// Models loki-reshoot can run (`--model`). h3 is the original MiniMax H3
// ref2va (20 steps); fast is FastH3 Omni, distilled for exactly 8 steps.
const (
	reshootModelH3   = "h3"
	reshootModelFast = "fast"
)

// reshootDefaultSteps is the step count a model runs when none is given.
func reshootDefaultSteps(model string) int {
	if model == reshootModelFast {
		return 8
	}
	return 20
}

// ReshootModelChoice is one extra diffusion model a reshoot job can pick
// (`dit`), from Config.ReshootModels: a file and the recipe it samples with.
type ReshootModelChoice struct {
	File   string `json:"file"`
	Label  string `json:"label"`
	Recipe string `json:"recipe"` // reshootModelH3 | reshootModelFast
}

// ReshootModelChoices is Config.ReshootModels cleaned up: blank files
// dropped, duplicates dropped, recipe h3 unless fast, label = the file name
// without its extension unless given.
func ReshootModelChoices(c appconfig.Config) []ReshootModelChoice {
	out := []ReshootModelChoice{}
	seen := map[string]bool{}
	for _, m := range c.ReshootModels {
		file := strings.TrimSpace(m.File)
		if file == "" || seen[strings.ToLower(file)] {
			continue
		}
		seen[strings.ToLower(file)] = true
		ch := ReshootModelChoice{File: file, Label: strings.TrimSpace(m.Label), Recipe: reshootModelH3}
		if strings.EqualFold(strings.TrimSpace(m.Recipe), reshootModelFast) {
			ch.Recipe = reshootModelFast
		}
		if ch.Label == "" {
			ch.Label = strings.TrimSuffix(filepath.Base(file), filepath.Ext(file))
		}
		out = append(out, ch)
	}
	return out
}

// applyReshootDit checks a job's `dit` against the configured models and
// takes the model's recipe (and, when the steps were the old model's
// default, the new one's). Only listed files can be chosen: a job must not
// point the engine at an arbitrary path.
func applyReshootDit(c appconfig.Config, p *reshootParams) error {
	if p.Dit == "" {
		return nil
	}
	for _, m := range ReshootModelChoices(c) {
		if strings.EqualFold(m.File, p.Dit) {
			if m.Recipe != p.Model && p.Steps == reshootDefaultSteps(p.Model) {
				p.Steps = reshootDefaultSteps(m.Recipe)
			}
			p.Dit, p.Model = m.File, m.Recipe
			return nil
		}
	}
	return fmt.Errorf("%q is not one of the server's reshoot models (config.json reshootModels)", p.Dit)
}

// CLI limits on references per kind.
const (
	reshootMaxImages = 9
	reshootMaxVideos = 3
	reshootMaxAudios = 3
)

var reshootOptions = []TaskOption{
	{Name: "animate", Label: "Living Photo", Type: "bool", Default: false, Description: "Animate the first image with natural ambient life (the CLI writes the prompt; set Describe)"},
	{Name: "describe", Label: "Describe Subject", Type: "string", Default: "", Description: "With Living Photo: one sentence naming the subject and setting"},
	{Name: "shake", Label: "Camera Shake", Type: "enum", Choices: []string{"none", "subtle", "handheld"}, Default: "subtle", Description: "With Living Photo: camera behaviour"},
	{Name: "loop", Label: "Seamless Loop", Type: "bool", Default: false, Description: "With Living Photo: a frame-perfect loop: the clip ends on the photo again, every motion is a cycle and the camera drifts back, so the last frame flows into the first"},
	{Name: "prompt", Label: "Prompt", Type: "string", Default: "", Description: "Full prompt (use <Picture 1>, <Video 1>, <Audio 1> tags); with Living Photo it adds direction"},
	{Name: "duration", Label: "Duration (s)", Type: "number", Default: 5.0, Description: "Seconds (0.25-300; snapped up to the model's frame grid). Past 15 s the engine makes a long video of chained chunks (one pass)"},
	{Name: "chunkseconds", Label: "Chunk Length (s)", Type: "number", Default: 0.0, Description: "Long videos: the longest chunk, 5.2-15 s; 0 = the engine's default (10). Set, it also makes any video longer than one chunk a long one"},
	{Name: "chunkprompts", Label: "Chunk Prompts", Type: "string", Default: "", Description: "Long videos: the prompts of chunks 2, 3, ..., separated by lines of ---; the last one repeats (empty = the main prompt throughout)"},
	{Name: "size", Label: "Size", Type: "string", Default: "", Description: "Output size WxH (multiples of 32); empty = native / megapixels"},
	{Name: "native", Label: "Native Canvas", Type: "bool", Default: true, Description: "Snap to the model's native canvas for the first reference's aspect (ignored when Size is set)"},
	{Name: "megapixels", Label: "Megapixels", Type: "number", Default: 0.4, Description: "Pixel budget when Native is off and no Size is given"},
	{Name: "model", Label: "Model", Type: "enum", Choices: []string{reshootModelH3, reshootModelFast}, Default: reshootModelH3, Description: "h3 = MiniMax H3 (best quality, 20 steps); fast = FastH3 Omni, distilled for 8 steps: about 2.5x faster end to end (4-5x faster sampling), may be lower quality (needs the fasth3-omni dependency besides MiniMax H3's)"},
	{Name: "dit", Label: "Diffusion Model", Type: "string", Picks: PicksReshootModels, Default: "", Description: "One of the server's extra reshoot models (config.json reshootModels, by file name): runs that file with its own recipe instead of H3 / FastH3 Omni; empty = the model above"},
	{Name: "steps", Label: "Steps", Type: "number", Default: 0.0, Description: "Sampling steps (4-60); 0 = the model's default (20 for h3, 8 for fast)"},
	{Name: "passes", Label: "Passes", Type: "number", Default: 2.0, Description: "2 = best quality: a low-resolution pass, a learned latent upscale, then a short refine at the output size (the ErosMax two-pass workflow; needs the h3-latent-upscaler dependency); 1 = fast: one pass at the output size"},
	{Name: "seed", Label: "Seed", Type: "number", Default: -1.0, Description: "Noise seed; -1 = random (logged)"},
	{Name: "refsize", Label: "Reference Image Size", Type: "enum", Choices: []string{"match", "max"}, Default: "match", Description: "match = scaled to the generation's area; max = up to 2048px (better identity, much slower)"},
	{Name: "noaudio", Label: "No Audio", Type: "bool", Default: false, Description: "Do not generate/mux audio"},
	{Name: "novideoaudio", Label: "Ignore Video Soundtracks", Type: "bool", Default: false, Description: "Do not use the soundtracks of reference videos"},
	{Name: "meta", Label: "Recipe (JSON)", Type: "string", Default: "", Description: "A JSON object stamped verbatim into the result's generation record as `meta` (the Transform flow's intent + settings, to rebuild a saved task from a result); dropped for engines too old to take it"},
	{Name: "upscale", Label: "Upscale When Done", Type: "enum", Choices: append([]string{"off"}, upscaleSizes...), Default: "off", Description: "Queue an upscale of the finished video as a job of its own (the Upscale task): 4k, 2k or 1080p. The video itself is kept; the larger one lands beside it"},
	{Name: "fixfaces", Label: "Fix Faces When Done", Type: "bool", Default: false, Description: "Queue a face and eye pass of the finished video as a job of its own (the Fix Faces task), after the upscale when there is one: small faces are re-drawn enlarged, with the first picture as the reference"},
	{Name: "nolibrary", Label: "Keep Out of Library", Type: "bool", Default: false, Description: "Scratch output (the Scene editor's layers): write the result beside the input but don't add it to the library or jump the viewer to it"},
	{Name: "refs", Label: "Extra References", Type: "string", Path: PathFiles, Kinds: []string{PortImage, PortVideo, PortAudio}, Default: "", Description: "Extra reference images/videos/audio, one absolute path per line"},
	{Name: "soundtrack", Label: "Sound Track", Type: "string", Default: "", Description: "An audio file or a video whose sound drives the result's sound, as <Audio 1> (the clips' own soundtracks are then left out); also counted out of the inputs"},
	{Name: "soundstart", Label: "Sound Track Start (s)", Type: "number", Default: 0.0, Description: "Where in the sound track the video starts; the window is the video's length (each chunk of a long video hears its own part)"},
	{Name: "soundkeep", Label: "Keep the Track's Sound", Type: "bool", Default: false, Description: "With a synced sound track: the result's sound is the track's own (exactly the window) instead of the generated one, so results made window after window join end to end into the original track"},
	{Name: "motiontrack", Label: "Motion Track", Type: "string", Default: "", Description: "A video whose movement the result performs, as <Video 1> (only its motion: not its sound, people, setting or look); also counted out of the inputs"},
	{Name: "motionstart", Label: "Motion Track Start (s)", Type: "number", Default: 0.0, Description: "Where in the motion track the video starts; the window is the video's length (each chunk of a long video follows its own part)"},
	{Name: "motionfit", Label: "Motion Track Framing", Type: "enum", Choices: motionFits, Default: "crop", Description: "How the motion track fills the output's shape: crop to fill, pad to fit (black bars) or stretch"},
	{Name: "motioncamera", Label: "Follow the Track's Camera", Type: "bool", Default: false, Description: "Also take the motion track's camera move (else the camera follows the prompt)"},
	{Name: "sounduse", Label: "Sound Track Use", Type: "enum", Choices: soundUses, Default: soundUseSoundtrack, Description: "soundtrack = its music, voices and sounds, in sync; music = its music in sync, new voices and sounds; dialogue = its speech lip-synced, new music and sounds; voice = its voice timbre only, new words"},
}

type reshootParams struct {
	Model string // reshootModelH3 | reshootModelFast
	// Dit is a configured extra model's file (the `dit` option, checked by
	// applyReshootDit), passed as --dit; empty = Model's own file.
	Dit      string
	Animate  bool
	Describe string
	Shake    string
	// Loop (with Animate) asks the engine for a seamless loop (--loop).
	Loop       bool
	Prompt     string
	Duration   float64
	Size       string
	Native     bool
	Megapixels float64
	Steps      int
	// Passes is 2 (two-pass: low-res pass, latent upscale, refine) or 1; 0 =
	// the engine predates --passes, so the flag is left out (one pass).
	Passes int
	// ChunkSeconds and ChunkPrompts shape a long video (past 15 s or past
	// ChunkSeconds when set): the longest chunk (0 = the engine's default) and
	// the prompts of chunks 2, 3, ...
	ChunkSeconds float64
	ChunkPrompts []string
	// ChunkPromptsFile, when set, holds ChunkPrompts for the engine (long ones).
	ChunkPromptsFile string
	Seed             int64
	RefSize          string
	NoAudio          bool
	NoVideoAudio     bool
	Refs             []string
	// SoundTrack, SoundStart and SoundUse: the sound track (reshoot_sound.go).
	SoundTrack string
	SoundStart float64
	SoundUse   string
	// SoundKeep puts the track's own sound (exactly the window) on the result
	// instead of the generated one (keepTrackSound), for synced uses.
	SoundKeep bool
	// MotionTrack, MotionStart, MotionFit and MotionCamera: the motion track
	// (reshoot_motion.go).
	MotionTrack  string
	MotionStart  float64
	MotionFit    string
	MotionCamera bool
	// NoLibrary keeps a finished result out of the library (scratch work).
	NoLibrary bool
	// Upscale names the size ("4k", ...) a finished result is upscaled to by
	// a job queued after this one (queueUpscaleAfter); empty = none.
	Upscale string
	// FixFaces queues the face and eye pass on the finished result
	// (queueFixFacesAfter), after the upscale when there is one.
	FixFaces bool
	// Meta is the caller's recipe (JSON object) for the generation record;
	// MetaFile, when set by the task, carries a long one instead.
	Meta     string
	MetaFile string
}

func reshootParamsFromOptions(opts map[string]any) reshootParams {
	p := reshootParams{
		Model:        strings.ToLower(strings.TrimSpace(optString(opts, "model"))),
		Dit:          strings.TrimSpace(optString(opts, "dit")),
		Animate:      optBool(opts, "animate"),
		Describe:     strings.TrimSpace(optString(opts, "describe")),
		Shake:        strings.ToLower(strings.TrimSpace(optString(opts, "shake"))),
		Loop:         optBool(opts, "loop"),
		Prompt:       strings.TrimSpace(optString(opts, "prompt")),
		Size:         strings.TrimSpace(optString(opts, "size")),
		Native:       true,
		Megapixels:   optFloat(opts, "megapixels"),
		RefSize:      strings.ToLower(strings.TrimSpace(optString(opts, "refsize"))),
		NoAudio:      optBool(opts, "noaudio"),
		NoVideoAudio: optBool(opts, "novideoaudio"),
		Refs:         splitPathList(optString(opts, "refs")),
		SoundTrack:   strings.TrimSpace(optString(opts, "soundtrack")),
		SoundStart:   math.Max(0, optFloat(opts, "soundstart")),
		SoundUse:     strings.ToLower(strings.TrimSpace(optString(opts, "sounduse"))),
		SoundKeep:    optBool(opts, "soundkeep"),
		MotionTrack:  strings.TrimSpace(optString(opts, "motiontrack")),
		MotionStart:  math.Max(0, optFloat(opts, "motionstart")),
		MotionFit:    strings.ToLower(strings.TrimSpace(optString(opts, "motionfit"))),
		MotionCamera: optBool(opts, "motioncamera"),
		NoLibrary:    optBool(opts, "nolibrary"),
		Meta:         strings.TrimSpace(optString(opts, "meta")),
	}
	if u := strings.ToLower(strings.TrimSpace(optString(opts, "upscale"))); isUpscaleSize(u) {
		p.Upscale = u
	}
	p.FixFaces = optBool(opts, "fixfaces")
	if v, ok := opts["native"].(bool); ok {
		p.Native = v
	}
	switch p.Shake {
	case "none", "subtle", "handheld":
	default:
		p.Shake = "subtle"
	}
	if p.Model != reshootModelFast {
		p.Model = reshootModelH3
	}
	if p.RefSize != "max" {
		p.RefSize = "match"
	}
	d := 5.0
	if _, ok := opts["duration"]; ok {
		d = optFloat(opts, "duration")
	}
	if d == 0 {
		d = 5
	}
	p.Duration = clampFloat(d, 0.25, reshootMaxDuration)
	if cs := optFloat(opts, "chunkseconds"); cs > 0 {
		p.ChunkSeconds = clampFloat(cs, 5.2, 15.08)
	}
	p.ChunkPrompts = splitChunkPrompts(optString(opts, "chunkprompts"))
	if p.Megapixels <= 0 {
		p.Megapixels = 0.4
	}
	steps := int(optFloat(opts, "steps"))
	if steps == 0 {
		steps = reshootDefaultSteps(p.Model)
	}
	p.Steps = clampInt(steps, 4, 60)
	p.Passes = 2
	if int(optFloat(opts, "passes")) == 1 || isLongReshoot(p) {
		// long videos run one pass for now
		p.Passes = 1
	}
	p.Seed = -1
	if _, ok := opts["seed"]; ok {
		p.Seed = int64(optFloat(opts, "seed"))
	}
	return p
}

// reshootMaxDuration is the longest video the engine makes (5 minutes); past
// reshootMaxRunDuration it chains chunks.
const (
	reshootMaxDuration    = 300.0
	reshootMaxRunDuration = 15.08
)

// writeChunkPromptsFile writes a long video's chunk prompts (a JSON array) to
// a temp file when together they are long: seven detailed prompts on the
// command line come close to what Windows allows. "" = pass them as
// arguments (short, or an engine from before --chunk-prompts-file).
func writeChunkPromptsFile(ctx context.Context, tool aiToolRun, p reshootParams) (string, error) {
	n := 0
	for _, cp := range p.ChunkPrompts {
		n += len(cp)
	}
	if !isLongReshoot(p) || n <= aiLongPromptBytes || !aiToolHelpHas(ctx, tool, "--chunk-prompts-file") {
		return "", nil
	}
	data, err := json.Marshal(p.ChunkPrompts)
	if err != nil {
		return "", err
	}
	f, err := os.CreateTemp("", "loki-chunks-*.json")
	if err != nil {
		return "", err
	}
	_, err = f.Write(data)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(f.Name())
		return "", err
	}
	return f.Name(), nil
}

// splitChunkPrompts splits the chunkprompts option at lines of three or more
// dashes, dropping empty prompts.
func splitChunkPrompts(s string) []string {
	var out []string
	var cur []string
	flush := func() {
		if t := strings.TrimSpace(strings.Join(cur, "\n")); t != "" {
			out = append(out, t)
		}
		cur = nil
	}
	for _, line := range strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n") {
		if t := strings.TrimSpace(line); len(t) >= 3 && strings.Trim(t, "-") == "" {
			flush()
			continue
		}
		cur = append(cur, line)
	}
	flush()
	return out
}

// isLongReshoot reports whether the engine makes p in chained chunks.
func isLongReshoot(p reshootParams) bool {
	return p.Duration > reshootMaxRunDuration || (p.ChunkSeconds > 0 && p.Duration > p.ChunkSeconds)
}

// classifyReshootInputs splits reference paths by kind (extension):
// images -> -i, videos -> -v, audio -> -a; anything else is skipped.
// Duplicate paths are dropped silently.
func classifyReshootInputs(paths []string) (images, videos, audios, skipped []string) {
	seen := map[string]bool{}
	for _, p := range paths {
		key := strings.ToLower(filepath.Clean(p))
		if seen[key] {
			continue
		}
		seen[key] = true
		switch {
		case mediaext.IsImage(p):
			images = append(images, p)
		case mediaext.IsVideo(p):
			videos = append(videos, p)
		case mediaext.IsAudio(p):
			audios = append(audios, p)
		default:
			skipped = append(skipped, p)
		}
	}
	return
}

// capReshootInputs enforces the CLI's per-kind reference limits, returning
// the kept lists and the dropped paths.
func capReshootInputs(images, videos, audios []string) (imgs, vids, auds, dropped []string) {
	take := func(in []string, n int) []string {
		if len(in) <= n {
			return in
		}
		dropped = append(dropped, in[n:]...)
		return in[:n]
	}
	return take(images, reshootMaxImages), take(videos, reshootMaxVideos), take(audios, reshootMaxAudios), dropped
}

// buildReshootArgs builds the loki-reshoot argument list. With Animate the
// first image becomes --animate and the rest -i. Free text uses the
// `--flag=value` form; promptFile (non-empty) replaces the inline prompt.
func buildReshootArgs(p reshootParams, images, videos, audios []string, output, promptFile string) []string {
	var args []string
	// h3 is the engine's default: its args stay exactly what engines from
	// before --model accept.
	if p.Model == reshootModelFast {
		args = append(args, "--model", reshootModelFast)
	}
	if p.Dit != "" {
		args = append(args, "--dit", p.Dit)
	}
	imgs := images
	if p.Animate && len(imgs) > 0 {
		args = append(args, "--animate", imgs[0])
		imgs = imgs[1:]
		if p.Describe != "" {
			args = append(args, "--describe="+p.Describe)
		}
		args = append(args, "--shake", p.Shake)
		if p.Loop {
			args = append(args, "--loop")
		}
	}
	if promptFile != "" {
		args = append(args, "--prompt-file", promptFile)
	} else if p.Prompt != "" {
		args = append(args, "--prompt="+p.Prompt)
	}
	if p.MetaFile != "" {
		args = append(args, "--meta-file", p.MetaFile)
	} else if p.Meta != "" {
		args = append(args, "--meta="+p.Meta)
	}
	args = append(args, "-d", formatFloatArg(p.Duration))
	switch {
	case p.Size != "":
		args = append(args, "--size", p.Size)
	case p.Native:
		args = append(args, "--native")
	default:
		args = append(args, "--megapixels", formatFloatArg(p.Megapixels))
	}
	args = append(args, "--steps", strconv.Itoa(p.Steps))
	if p.Passes > 0 {
		args = append(args, "--passes", strconv.Itoa(p.Passes))
	}
	if isLongReshoot(p) {
		if p.ChunkSeconds > 0 {
			args = append(args, "--chunk-seconds", formatFloatArg(p.ChunkSeconds))
		}
		if p.ChunkPromptsFile != "" {
			args = append(args, "--chunk-prompts-file", p.ChunkPromptsFile)
		} else {
			for _, cp := range p.ChunkPrompts {
				args = append(args, "--chunk-prompt="+cp)
			}
		}
	}
	if p.Seed >= 0 {
		args = append(args, "--seed", strconv.FormatInt(p.Seed, 10))
	}
	args = append(args, "--ref-image-size", p.RefSize)
	if p.NoAudio {
		args = append(args, "--no-audio")
	}
	// with a sound track the clips' own soundtracks are left out: the track is <Audio 1>
	if p.NoVideoAudio || p.SoundTrack != "" {
		args = append(args, "--no-video-audio")
	}
	for _, f := range imgs {
		args = append(args, "-i", f)
	}
	args = append(args, motionTrackArgs(p)...)
	for _, f := range videos {
		args = append(args, "-v", f)
	}
	args = append(args, soundTrackArgs(p)...)
	for _, f := range audios {
		args = append(args, "-a", f)
	}
	args = append(args, "-o", output)
	return args
}

// planReshootInputs resolves a job's paths plus the `refs` option into the
// kept reference lists (missing, unsupported and over-the-limit files are
// reported through logf and dropped). all is every existing file in input
// order (the output is named after the first kept one). Shared by the task
// and the prompt preview.
func planReshootInputs(paths []string, p reshootParams, logf func(string)) (images, videos, audios, all []string) {
	for _, f := range append(append([]string{}, paths...), p.Refs...) {
		f = absPath(f)
		if _, err := os.Stat(f); err != nil {
			logf("skipping missing file " + f)
			continue
		}
		all = append(all, f)
	}
	// the tracks are no references of their own kind: a sound track gives only its sound, a motion track only its motion
	refs := all
	tracks := map[string]bool{}
	for _, t := range []string{p.SoundTrack, p.MotionTrack} {
		if t != "" {
			tracks[strings.ToLower(filepath.Clean(absPath(t)))] = true
		}
	}
	if len(tracks) > 0 {
		refs = nil
		for _, f := range all {
			if !tracks[strings.ToLower(filepath.Clean(f))] {
				refs = append(refs, f)
			}
		}
	}
	images, videos, audios, skipped := classifyReshootInputs(refs)
	for _, s := range skipped {
		logf("skipping unsupported file " + filepath.Base(s))
	}
	images, videos, audios, dropped := capReshootInputs(images, videos, audios)
	// the track takes one of the audio slots
	if p.SoundTrack != "" && len(audios) >= reshootMaxAudios {
		dropped = append(dropped, audios[reshootMaxAudios-1:]...)
		audios = audios[:reshootMaxAudios-1]
	}
	if p.MotionTrack != "" && len(videos) >= reshootMaxVideos {
		dropped = append(dropped, videos[reshootMaxVideos-1:]...)
		videos = videos[:reshootMaxVideos-1]
	}
	for _, d := range dropped {
		logf(fmt.Sprintf("dropping %s (limit: %d images, %d videos, %d audio clips)", filepath.Base(d), reshootMaxImages, reshootMaxVideos, reshootMaxAudios))
	}
	return images, videos, audios, all
}

func reshootTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	const tag = "reshoot"
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	fail := func(msg string, err error) error {
		q.PushJobStdout(j.ID, tag+": "+msg)
		q.ErrorJob(j.ID)
		if err == nil {
			err = fmt.Errorf("%s: %s", tag, msg)
		}
		return err
	}

	p := reshootParamsFromOptions(ParseOptions(j, reshootOptions))
	if err := applyReshootDit(appconfig.Get(), &p); err != nil {
		return fail(err.Error(), err)
	}

	bin, err := resolveAITool(ctx, q, j.ID, tag, reshootJobSpec(p))
	if err != nil {
		return fail(err.Error(), err)
	}
	defer bin.Release()
	if p.Model == reshootModelFast {
		if !aiToolHelpHas(ctx, bin, "--model") {
			return fail("this loki-reshoot is too old for the fast model (FastH3 Omni); update it (Dependencies page, or your own build on PATH) or use the H3 model", nil)
		}
		if p.Dit == "" {
			q.PushJobStdout(j.ID, fmt.Sprintf("%s: model FastH3 Omni, %d steps", tag, p.Steps))
		}
	}
	if p.Dit != "" {
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: model %s (%s recipe), %d steps", tag, p.Dit, p.Model, p.Steps))
	}
	if p.Animate && p.Loop {
		if !aiToolHelpHas(ctx, bin, "--loop") {
			return fail("this loki-reshoot is too old for seamless loops; update it (Dependencies page, or your own build on PATH) or turn Loop off", nil)
		}
		q.PushJobStdout(j.ID, tag+": seamless loop")
	}
	if isLongReshoot(p) {
		if !aiToolHelpHas(ctx, bin, "--chunk-seconds") {
			return fail("this loki-reshoot is too old for videos longer than 15 s; update it (Dependencies page, or your own build on PATH) or shorten the video", nil)
		}
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: long video (%.1f s) in chained chunks, one pass", tag, p.Duration))
	}
	if p.SoundTrack != "" {
		if !applySoundTrack(&p) {
			return fail("sound track not found: "+p.SoundTrack, nil)
		}
		if soundSynced(p.SoundUse) && !aiToolHelpHas(ctx, bin, "--audio-track") {
			return fail("this loki-reshoot is too old to follow a sound track; update it (Dependencies page, or your own build on PATH) or use the track as a voice reference", nil)
		}
		q.PushJobStdout(j.ID, tag+": "+soundTrackNote(p))
	}
	if p.MotionTrack != "" {
		if !applyMotionTrack(&p) {
			return fail("motion track not found: "+p.MotionTrack, nil)
		}
		if !aiToolHelpHas(ctx, bin, "--motion-track") {
			return fail("this loki-reshoot is too old to follow a motion track; update it (Dependencies page, or your own build on PATH)", nil)
		}
		q.PushJobStdout(j.ID, tag+": "+motionTrackNote(p))
	}
	if p.Passes == 2 {
		if aiToolHelpHas(ctx, bin, "--passes") {
			q.PushJobStdout(j.ID, tag+": two passes (low-resolution pass, latent upscale, refine)")
		} else {
			q.PushJobStdout(j.ID, tag+": this loki-reshoot predates two-pass generation; running one pass (update it for the best-quality mode)")
			p.Passes = 0
		}
	}

	res, rerr := resolveJobItemsRaw(j, q)
	if rerr != nil {
		return fail("failed to resolve input: "+rerr.Error(), rerr)
	}
	if res.FromQuery {
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: query: %s", tag, res.Query))
	}

	images, videos, audios, all := planReshootInputs(res.Paths, p, func(msg string) { q.PushJobStdout(j.ID, tag+": "+msg) })

	if len(images)+len(videos)+len(audios) == 0 && p.SoundTrack == "" && p.MotionTrack == "" {
		return fail("needs at least one reference image, video or audio file", nil)
	}
	if p.Animate && len(images) == 0 {
		return fail("living photo (animate) needs an image input", nil)
	}
	if !p.Animate && p.Prompt == "" {
		return fail("needs a prompt (or enable animate for a living photo)", nil)
	}

	// The output is named after the first kept reference, in input order.
	kept := map[string]bool{p.SoundTrack: p.SoundTrack != "", p.MotionTrack: p.MotionTrack != ""}
	for _, l := range [][]string{images, videos, audios} {
		for _, f := range l {
			kept[f] = true
		}
	}
	first := ""
	for _, f := range all {
		if kept[f] {
			first = f
			break
		}
	}
	if p.Animate {
		first = images[0]
	}

	seed, random := resolveSeed(p.Seed)
	p.Seed = seed
	if random {
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: seed %d (random)", tag, seed))
	} else {
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: seed %d", tag, seed))
	}

	units := p.Steps + 2
	_ = q.SetJobProgress(j.ID, 0, units)

	select {
	case <-ctx.Done():
		return fail("task canceled", ctx.Err())
	default:
	}
	if q.PauseRequested(j.ID) {
		q.PushJobStdout(j.ID, tag+": paused before start - resume to continue")
		return jobqueue.ErrPaused
	}

	terminal := q.OutputIsFinal(j.ID)
	var created []string
	defer func() {
		if terminal && !p.NoLibrary {
			broadcastMediaCreated(j.ID, created)
		}
	}()

	outputDir, derr := aiOutputDir(j, terminal, first)
	if derr != nil {
		return fail("failed to create temp dir: "+derr.Error(), derr)
	}
	stem := strings.TrimSuffix(filepath.Base(first), filepath.Ext(first))
	output := filepath.Join(outputDir, stem+"_reshoot.mp4")
	if terminal {
		if _, err := os.Stat(output); err == nil {
			output = resolveConflict(output)
		}
	}

	promptFile, perr := writePromptFile(p.Prompt)
	if perr != nil {
		return fail("failed to write prompt file: "+perr.Error(), perr)
	}
	if promptFile != "" {
		defer os.Remove(promptFile)
	}
	if f, err := writeChunkPromptsFile(ctx, bin, p); err != nil {
		return fail("failed to write chunk prompts file: "+err.Error(), err)
	} else if f != "" {
		p.ChunkPromptsFile = f
		defer os.Remove(f)
	}
	cleanupMeta, merr := prepareMeta(ctx, q, j.ID, tag, bin, &p.Meta, &p.MetaFile)
	if merr != nil {
		return fail("failed to write recipe file: "+merr.Error(), merr)
	}
	defer cleanupMeta()

	args := buildReshootArgs(p, images, videos, audios, output, promptFile)
	mode := "prompt"
	if p.Animate {
		mode = "living photo"
	}
	q.PushJobStdout(j.ID, fmt.Sprintf("%s: %s, %d image(s), %d video(s), %d audio -> %s", tag, mode, len(images), len(videos), len(audios), filepath.Base(output)))
	_ = q.SetJobProgress(j.ID, 1, units)

	out, waitErr := runAICLI(ctx, q, j.ID, tag, bin, args, func(i, n int) {
		done := 1 + i*p.Steps/n
		if done > units-1 {
			done = units - 1
		}
		_ = q.SetJobProgress(j.ID, done, units)
	})
	for _, l := range out {
		if l != "" {
			q.PushJobStdout(j.ID, tag+": output "+l)
		}
	}
	if ctx.Err() != nil {
		return fail("task canceled", ctx.Err())
	}
	if waitErr != nil {
		return fail("failed: "+waitErr.Error(), waitErr)
	}
	if _, err := os.Stat(output); err == nil && p.SoundKeep && p.SoundTrack != "" && soundSynced(p.SoundUse) {
		if err := keepTrackSound(ctx, p, output); err != nil {
			q.PushJobStdout(j.ID, tag+": warning: could not put the track's own sound on the result (it keeps the generated sound): "+err.Error())
		} else {
			q.PushJobStdout(j.ID, fmt.Sprintf("%s: the result has the track's own sound, %.3f s from %.3f s", tag, reshootSeconds(p.Duration), p.SoundStart))
		}
	}
	info, statErr := os.Stat(output)
	if statErr != nil {
		return fail("no output produced", nil)
	}
	if terminal && !p.NoLibrary {
		if err := insertMediaRecord(q.Db, output, info.Size()); err != nil {
			q.PushJobStdout(j.ID, tag+": failed to add to library: "+err.Error())
		}
	}
	q.PushJobStdout(j.ID, tag+": completed -> "+output)
	q.RegisterOutputFile(j.ID, output, first)
	created = append(created, output)
	// the upscale is a job of its own after this one, on the finished file (in
	// a workflow graph the result goes to the next node instead: wire an
	// Upscale node there)
	// (the face pass comes after the upscale when both are asked for: the
	// faces are then re-drawn at the larger size; the upscale job queues it)
	faceRef := ""
	if len(images) > 0 {
		faceRef = images[0]
	}
	switch {
	case p.Upscale == "" && !p.FixFaces:
	case !terminal:
		q.PushJobStdout(j.ID, tag+": not upscaling or fixing the faces of an intermediate result (add those nodes after this one)")
	case p.Upscale != "":
		if id, err := queueUpscaleAfter(q, output, p.Upscale, p.Model, p.Dit, p.NoAudio, p.NoLibrary, p.FixFaces, faceRef); err != nil {
			q.PushJobStdout(j.ID, tag+": could not queue the upscale: "+err.Error())
		} else if p.FixFaces {
			q.PushJobStdout(j.ID, fmt.Sprintf("%s: queued the %s upscale as job %s (the face pass follows it)", tag, p.Upscale, id))
		} else {
			q.PushJobStdout(j.ID, fmt.Sprintf("%s: queued the %s upscale as job %s", tag, p.Upscale, id))
		}
	default:
		if id, err := queueFixFacesAfter(q, output, faceRef, p.Model, p.Dit, p.NoLibrary); err != nil {
			q.PushJobStdout(j.ID, tag+": could not queue the face pass: "+err.Error())
		} else {
			q.PushJobStdout(j.ID, tag+": queued the face pass as job "+id)
		}
	}
	_ = q.SetJobProgress(j.ID, units, units)
	q.CompleteJob(j.ID)
	return nil
}
