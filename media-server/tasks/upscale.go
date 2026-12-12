package tasks

import (
	"context"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/mediaext"
)

// --- upscale (loki-reshoot --upscale) ---
//
// Re-makes a finished video at a larger size, 4K by default, with the video
// model itself (SyncTile: the clip's latent is enlarged by the learned latent
// upscaler, noised a little and denoised again in overlapping tiles that are
// blended after every step, so no seam shows; see tools/loki-reshoot
// src/upscale.rs). Per-file: each input video gives one `<name>_4k.mp4`
// beside it (or in the workflow's temp folder when a later step takes it).
// The sound is the video's own.
//
// It is a graph node of its own, and the reshoot task queues one after itself
// when its `upscale` option names a size (queueUpscaleAfter).

const upscaleCommand = "upscale"

// upscaleSizes are the boxes a video is fitted into (the engine's
// --upscale-size names).
var upscaleSizes = []string{"4k", "2k", "1080p"}

const (
	upscaleDefaultSize     = "4k"
	upscaleDefaultStrength = 0.45
)

var upscaleOptions = []TaskOption{
	{Name: "size", Label: "Size", Type: "enum", Choices: upscaleSizes, Default: upscaleDefaultSize, Description: "The box the video is fitted into, keeping its shape: 4k = 3840x2160 (2160x3840 for a portrait video), 2k = 2560x1440, 1080p = 1920x1080"},
	{Name: "strength", Label: "New Detail", Type: "number", Default: upscaleDefaultStrength, Description: "How much of the picture is re-made (0.1-0.9, the noise level the refinement starts from). 0.45 adds fine detail and keeps the content; higher re-draws more and drifts further from the source"},
	{Name: "steps", Label: "Steps", Type: "number", Default: 1.0, Description: "Refinement steps (1-8). One is the tested setting; more cost that many times the model runs"},
	{Name: "prompt", Label: "Prompt", Type: "string", Default: "", Description: "What the video shows, for the model that re-draws the detail. Empty = the prompt the video was made with (read from the file), else a neutral one"},
	{Name: "model", Label: "Model", Type: "enum", Choices: []string{reshootModelH3, reshootModelFast}, Default: reshootModelH3, Description: "The video model that re-draws the detail: h3 = MiniMax H3, fast = FastH3 Omni"},
	{Name: "dit", Label: "Diffusion Model", Type: "string", Picks: PicksReshootModels, Default: "", Description: "One of the server's extra reshoot models (config.json reshootModels, by file name) instead of Model's own file"},
	{Name: "seed", Label: "Seed", Type: "number", Default: -1.0, Description: "Noise seed; -1 = random (logged)"},
	{Name: "noaudio", Label: "No Audio", Type: "bool", Default: false, Description: "Leave the video's sound out of the result"},
	{Name: "fixfaces", Label: "Fix Faces When Done", Type: "bool", Default: false, Description: "Queue a face and eye pass of the upscaled video as a job of its own (the Fix Faces task): the re-drawn faces then hold the larger size's detail"},
	{Name: "facereference", Label: "Face Reference", Type: "string", Path: PathFile, Kinds: []string{PortImage}, Default: "", Description: "With Fix Faces When Done: a picture of the person (empty = the first picture the video was made from)"},
	{Name: "nolibrary", Label: "Keep Out of Library", Type: "bool", Default: false, Description: "Write the result beside the video but don't add it to the library"},
}

var upscaleIO = taskIO(CatGenerate,
	ins(filesIn(PortVideo, "video"), textIn("prompt", "prompt")),
	outEach(PortVideo, "video"))

type upscaleParams struct {
	Size     string
	Strength float64
	Steps    int
	Prompt   string
	Model    string
	Dit      string
	Seed     int64
	NoAudio  bool
	// NoLibrary keeps a finished result out of the library.
	NoLibrary bool
	// FixFaces queues the face pass on each result (queueFixFacesAfter), with
	// FaceReference as its reference picture.
	FixFaces      bool
	FaceReference string
}

func upscaleParamsFromOptions(opts map[string]any) upscaleParams {
	p := upscaleParams{
		Size:      strings.ToLower(strings.TrimSpace(optString(opts, "size"))),
		Strength:  optFloat(opts, "strength"),
		Steps:     int(optFloat(opts, "steps")),
		Prompt:    strings.TrimSpace(optString(opts, "prompt")),
		Model:     strings.ToLower(strings.TrimSpace(optString(opts, "model"))),
		Dit:       strings.TrimSpace(optString(opts, "dit")),
		NoAudio:   optBool(opts, "noaudio"),
		NoLibrary: optBool(opts, "nolibrary"),

		FixFaces:      optBool(opts, "fixfaces"),
		FaceReference: strings.TrimSpace(optString(opts, "facereference")),
	}
	if !isUpscaleSize(p.Size) {
		p.Size = upscaleDefaultSize
	}
	if p.Strength <= 0 {
		p.Strength = upscaleDefaultStrength
	}
	p.Strength = clampFloat(p.Strength, 0.1, 0.9)
	p.Steps = clampInt(p.Steps, 1, 8)
	if p.Model != reshootModelFast {
		p.Model = reshootModelH3
	}
	p.Seed = -1
	if _, ok := opts["seed"]; ok {
		p.Seed = int64(optFloat(opts, "seed"))
	}
	return p
}

func isUpscaleSize(s string) bool {
	for _, k := range upscaleSizes {
		if k == s {
			return true
		}
	}
	return false
}

// applyUpscaleDit checks `dit` against the configured reshoot models and
// takes that model's recipe, as a reshoot job does.
func applyUpscaleDit(c appconfig.Config, p *upscaleParams) error {
	rp := reshootParams{Model: p.Model, Dit: p.Dit}
	if err := applyReshootDit(c, &rp); err != nil {
		return err
	}
	p.Model, p.Dit = rp.Model, rp.Dit
	return nil
}

// buildUpscaleArgs builds the loki-reshoot argument list of one video.
// promptFile (non-empty) replaces the inline prompt.
func buildUpscaleArgs(p upscaleParams, input, output, promptFile string) []string {
	args := []string{"--upscale", input, "--upscale-size", p.Size, "--upscale-sigma", formatFloatArg(p.Strength)}
	if p.Steps > 1 {
		args = append(args, "--upscale-steps", strconv.Itoa(p.Steps))
	}
	if p.Model == reshootModelFast {
		args = append(args, "--model", reshootModelFast)
	}
	if p.Dit != "" {
		args = append(args, "--dit", p.Dit)
	}
	if promptFile != "" {
		args = append(args, "--prompt-file", promptFile)
	} else if p.Prompt != "" {
		args = append(args, "--prompt="+p.Prompt)
	}
	if p.Seed >= 0 {
		args = append(args, "--seed", strconv.FormatInt(p.Seed, 10))
	}
	if p.NoAudio {
		args = append(args, "--no-audio")
	}
	return append(args, "-o", output)
}

// upscaleOutputName is the result's file name: the video's, with the size.
func upscaleOutputName(input, size string) string {
	base := path.Base(slashKey(input)) // a worker's Windows path on a Linux server too
	stem := strings.TrimSuffix(base, path.Ext(base))
	return stem + "_" + size + ".mp4"
}

// upscaleJobSpec is what an upscale needs installed: the reshoot engine with
// the chosen model, and the latent upscaler.
func upscaleJobSpec(p upscaleParams) aiToolSpec {
	s := reshootSpec(p.Model, p.Dit)
	s.Extra = append(append([]string{}, s.Extra...), "h3-latent-upscaler")
	return s
}

func upscaleTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	const tag = "upscale"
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

	p := upscaleParamsFromOptions(ParseOptions(j, upscaleOptions))
	if err := applyUpscaleDit(appconfig.Get(), &p); err != nil {
		return fail(err.Error(), err)
	}

	res, rerr := resolveJobItemsRaw(j, q)
	if rerr != nil {
		return fail("failed to resolve input: "+rerr.Error(), rerr)
	}
	var videos []string
	for _, f := range res.Paths {
		f = absPath(f)
		switch _, err := os.Stat(f); {
		case err != nil:
			q.PushJobStdout(j.ID, tag+": skipping missing file "+f)
		case !mediaext.IsVideo(f):
			q.PushJobStdout(j.ID, tag+": skipping "+filepath.Base(f)+" (not a video)")
		default:
			videos = append(videos, f)
		}
	}
	if len(videos) == 0 {
		return fail("needs a video to upscale", nil)
	}

	bin, err := resolveAITool(ctx, q, j.ID, tag, upscaleJobSpec(p))
	if err != nil {
		return fail(err.Error(), err)
	}
	defer bin.Release()
	if !aiToolHelpHas(ctx, bin, "--upscale-size") {
		return fail("this loki-reshoot is too old to upscale a video; update it (Dependencies page, or your own build on PATH)", nil)
	}
	model := "MiniMax H3"
	if p.Model == reshootModelFast {
		model = "FastH3 Omni"
	}
	if p.Dit != "" {
		model = p.Dit
	}
	q.PushJobStdout(j.ID, fmt.Sprintf("%s: to %s, new detail %s in %d step(s), model %s", tag, p.Size, formatFloatArg(p.Strength), p.Steps, model))

	seed, random := resolveSeed(p.Seed)
	p.Seed = seed
	if random {
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: seed %d (random)", tag, seed))
	} else {
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: seed %d", tag, seed))
	}

	// progress: each video is `per` units; the engine reports its whole run
	// (loading, the tiles, the 4K decode) as steps of one count
	const per = 100
	total := len(videos) * per
	_ = q.SetJobProgress(j.ID, 0, total)

	terminal := q.OutputIsFinal(j.ID)
	var created []string
	defer func() {
		if terminal && !p.NoLibrary {
			broadcastMediaCreated(j.ID, created)
		}
	}()

	promptFile, perr := writePromptFile(p.Prompt)
	if perr != nil {
		return fail("failed to write prompt file: "+perr.Error(), perr)
	}
	if promptFile != "" {
		defer os.Remove(promptFile)
	}

	failed := 0
	for i, video := range videos {
		select {
		case <-ctx.Done():
			return fail("task canceled", ctx.Err())
		default:
		}
		if q.PauseRequested(j.ID) {
			q.PushJobStdout(j.ID, tag+": paused - resume to continue")
			return jobqueue.ErrPaused
		}
		base := i * per
		outputDir, derr := aiOutputDir(j, terminal, video)
		if derr != nil {
			return fail("failed to create temp dir: "+derr.Error(), derr)
		}
		output := filepath.Join(outputDir, upscaleOutputName(video, p.Size))
		if terminal {
			if _, err := os.Stat(output); err == nil {
				output = resolveConflict(output)
			}
		}
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: %s -> %s", tag, filepath.Base(video), filepath.Base(output)))
		_ = q.SetJobProgress(j.ID, base+1, total)

		out, waitErr := runAICLI(ctx, q, j.ID, tag, bin, buildUpscaleArgs(p, video, output, promptFile), func(k, n int) {
			done := 1 + k*(per-1)/n
			if done > per-1 {
				done = per - 1
			}
			_ = q.SetJobProgress(j.ID, base+done, total)
		})
		for _, l := range out {
			if l != "" {
				q.PushJobStdout(j.ID, tag+": output "+l)
			}
		}
		if ctx.Err() != nil {
			return fail("task canceled", ctx.Err())
		}
		info, statErr := os.Stat(output)
		if waitErr != nil || statErr != nil {
			failed++
			msg := "no output produced"
			if waitErr != nil {
				msg = waitErr.Error()
			}
			q.PushJobStdout(j.ID, fmt.Sprintf("%s: %s failed: %s", tag, filepath.Base(video), msg))
			if len(videos) == 1 {
				return fail("failed: "+msg, waitErr)
			}
			continue
		}
		if terminal && !p.NoLibrary {
			if err := insertMediaRecord(q.Db, output, info.Size()); err != nil {
				q.PushJobStdout(j.ID, tag+": failed to add to library: "+err.Error())
			}
		}
		q.PushJobStdout(j.ID, tag+": completed -> "+output)
		q.RegisterOutputFile(j.ID, output, video)
		created = append(created, output)
		if p.FixFaces {
			if !terminal {
				q.PushJobStdout(j.ID, tag+": not fixing the faces of an intermediate result (add a Fix Faces node after this one)")
			} else if id, err := queueFixFacesAfter(q, output, p.FaceReference, p.Model, p.Dit, p.NoLibrary); err != nil {
				q.PushJobStdout(j.ID, tag+": could not queue the face pass: "+err.Error())
			} else {
				q.PushJobStdout(j.ID, tag+": queued the face pass as job "+id)
			}
		}
		_ = q.SetJobProgress(j.ID, base+per, total)
	}
	if failed == len(videos) {
		return fail("every video failed", nil)
	}
	if failed > 0 {
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: %d of %d videos failed", tag, failed, len(videos)))
	}
	_ = q.SetJobProgress(j.ID, total, total)
	q.CompleteJob(j.ID)
	return nil
}

// queueUpscaleAfter queues the upscale of a finished video as a job of its
// own (the `upscale` option of the task that made it): the result lands
// beside the video, which stays as it is. model and dit are the ones that
// made the video, so the detail is re-drawn by the same model.
func queueUpscaleAfter(q *jobqueue.Queue, video, size, model, dit string, noAudio, noLibrary, fixFaces bool, faceReference string) (string, error) {
	size = strings.ToLower(strings.TrimSpace(size))
	if !isUpscaleSize(size) {
		return "", fmt.Errorf("unknown upscale size %q (expected %s)", size, strings.Join(upscaleSizes, ", "))
	}
	args := []string{"--size=" + size}
	if model == reshootModelFast {
		args = append(args, "--model="+reshootModelFast)
	}
	if dit != "" {
		args = append(args, "--dit="+dit)
	}
	if noAudio {
		args = append(args, "--noaudio=true")
	}
	if noLibrary {
		args = append(args, "--nolibrary=true")
	}
	if fixFaces {
		args = append(args, "--fixfaces=true")
		if faceReference != "" {
			args = append(args, "--facereference="+faceReference)
		}
	}
	return q.AddJob("", upscaleCommand, args, video, nil)
}
