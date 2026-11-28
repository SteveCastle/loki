package tasks

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/mediaext"
)

// --- text nodes of the workflow graph ---
//
// Two tasks whose result is text, handed to the next node through their text
// outputs (Queue.SetOutputValue) rather than as files:
//
//   prompt-enhance  rewrites a prompt for the model that will run it, with
//                   that model's guide (prompt_enhance.go). For a long video
//                   it writes the shared part and one part per chunk, and
//                   hands them on as `prompt` (chunk 1's whole prompt) and
//                   `chunkprompts` (the others), which are exactly reshoot's
//                   two options of those names.
//   generate-text   one free run of the text model: a prompt, optionally a
//                   system prompt and pictures to look at.
//
// Both run loki-scribe and take the text-model buckets like a describe job.

const (
	promptEnhanceCommand = "prompt-enhance"
	generateTextCommand  = "generate-text"
	// enhanceTargetAuto: take the model from the node the prompt is wired to.
	enhanceTargetAuto = "auto"
)

// Stubbed by tests: the model runs.
var (
	enhanceFn = enhancePrompt
	textFn    = generateText
)

var promptEnhanceOptions = []TaskOption{
	{Name: "prompt", Label: "Prompt", Type: "string", Default: "", Description: "The prompt to rewrite. For a long video: what every chunk shares, or the whole story to divide between the chunks"},
	{Name: "target", Label: "Written For", Type: "enum", Choices: append([]string{enhanceTargetAuto}, PromptGuideModels()...), Default: enhanceTargetAuto, Description: "The model the prompt is for (its prompting guide is followed). auto = the node the prompt is wired to: h3-video for Reshoot, qwen-image-edit or h3-image for Retouch, moss-image for Dream"},
	{Name: "task", Label: "Prompt Kind", Type: "enum", Choices: []string{"", "generate", "reimagine", "edit", "video"}, Default: "", Description: "What the prompt drives; empty = what the target model does"},
	{Name: "duration", Label: "Video Length (s)", Type: "number", Default: 0.0, Description: "Video prompts: the video's length, which sizes the dialogue and decides the chunks. 0 = the wired Reshoot node's Duration (else 5)"},
	{Name: "chunkseconds", Label: "Chunk Length (s)", Type: "number", Default: 0.0, Description: "Video prompts: the longest chunk of a long video. 0 = the wired Reshoot node's (else the engine's default)"},
	{Name: "chunkparts", Label: "Chunk Notes", Type: "string", Default: "", Description: "Long videos: your own text for chunks 1, 2, ..., separated by lines of ---. Empty parts are written for you"},
	{Name: "dialoguefirst", Label: "Write the Dialogue First", Type: "bool", Default: false, Description: "Video prompts with speech: three passes instead of one. The spoken lines are written alone, then given their delivery and pauses, then the prompt is built around them word for word. Slower; ignored when nobody speaks"},
	{Name: "sounduse", Label: "Sound Track Use", Type: "enum", Choices: append([]string{""}, soundUses...), Default: "", Description: "With a sound track wired in: what the video takes from it. Empty = the wired Reshoot node's"},
	{Name: "soundstart", Label: "Sound Track Start (s)", Type: "number", Default: 0.0, Description: "Where in the sound track the video starts"},
	{Name: "motioncamera", Label: "Follow the Motion Track's Camera", Type: "bool", Default: false, Description: "With a motion track wired in: the camera move is the track's too"},
	{Name: "seed", Label: "Seed", Type: "number", Default: -1.0, Description: "Sampling seed: the same prompt and seed give the same rewrite; -1 = another take every run"},
	{Name: "soundtrack", Label: "Sound Track", Type: "string", Default: "", Description: "The audio file or clip whose sound the video follows (heard by the video model, never shown to the text model)"},
	{Name: "motiontrack", Label: "Motion Track", Type: "string", Default: "", Description: "The clip whose movement the video performs"},
}

// promptEnhanceIO: the files are the references the target model will be
// given (the rewrite names them by their tokens and looks at the pictures).
// Left unwired, the node reads what is wired to the node it feeds.
var promptEnhanceIO = taskIO(CatGenerate,
	ins(
		filesIn(PortMedia, "references"),
		textIn("prompt", "prompt"),
		optFile("soundtrack", "sound track", PortAudio, PortAudio, PortVideo),
		optFile("motiontrack", "motion track", PortVideo),
	),
	textOut("prompt", "prompt"),
	textOut("chunkprompts", "chunk prompts"))

var generateTextOptions = []TaskOption{
	{Name: "prompt", Label: "Prompt", Type: "string", Default: "", Required: true, Description: "What to write or answer. With pictures wired in, it is asked about them"},
	{Name: "system", Label: "System Prompt", Type: "string", Default: "", Description: "Standing instructions for the text model (its role, the form of the answer)"},
	{Name: "maxtokens", Label: "Max Tokens", Type: "number", Default: 0.0, Description: "The longest answer, in tokens; 0 = the server's default"},
	{Name: "temperature", Label: "Temperature", Type: "number", Default: 0.7, Description: "Sampling temperature (0.1-1.5); lower is more literal"},
	{Name: "seed", Label: "Seed", Type: "number", Default: -1.0, Description: "Sampling seed; -1 = another answer every run"},
}

var generateTextIO = taskIO(CatGenerate,
	ins(
		filesIn(PortMedia, "pictures", PortImage, PortVideo),
		textIn("prompt", "prompt"),
		textIn("system", "system prompt"),
	),
	textOut("text", "text"))

// --- chunk plan (loki-reshoot extend::plan; the viewer's reshootChunks) ---

const (
	// reshootRunFrames is one run of the video model (~15 s).
	reshootRunFrames = 362
	// reshootChunkFrames is a long video's default longest chunk (~10 s).
	reshootChunkFrames = 243
)

// reshootFrames is the frame count loki-reshoot makes for a duration.
func reshootFrames(seconds float64) int {
	return int(math.Round(reshootSeconds(seconds) * 24))
}

// reshootChunks is the frame counts of the runs that make a frames-long
// video: itself, or a long video's chained chunks. chunkSeconds is the Chunk
// Length option (0 = the engine's default); set, a video longer than one such
// chunk is chained too.
func reshootChunks(frames int, chunkSeconds float64) []int {
	chunk := reshootChunkFrames
	if chunkSeconds > 0 {
		chunk = min(reshootRunFrames, reshootFrames(chunkSeconds))
	}
	if frames <= reshootRunFrames && (chunkSeconds <= 0 || frames <= chunk) {
		return []int{frames}
	}
	// in units of 17 frames: chunk 1 = 17a + 5, a later one adds its length less the context
	ctxUnits := (enhanceContextFrames - 5) / 17
	units := (frames - 5) / 17
	limit := (chunk - 5) / 17
	more := int(math.Ceil(float64(units-limit) / float64(limit-ctxUnits)))
	n := more + 1
	w := units + more*ctxUnits
	out := make([]int, n)
	for i := range out {
		u := w / n
		if i < w%n {
			u++
		}
		out[i] = 17*u + 5
	}
	return out
}

// splitChunkParts splits the chunkparts option at lines of dashes, keeping
// empty parts in place (part 2 stays chunk 2's when part 1 is empty).
func splitChunkParts(s string) []string {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	var out, cur []string
	for _, line := range strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n") {
		if t := strings.TrimSpace(line); len(t) >= 3 && strings.Trim(t, "-") == "" {
			out = append(out, strings.TrimSpace(strings.Join(cur, "\n")))
			cur = nil
			continue
		}
		cur = append(cur, line)
	}
	return append(out, strings.TrimSpace(strings.Join(cur, "\n")))
}

// enhanceTaskFor is what a target model's prompt drives when the node does
// not say.
func enhanceTaskFor(target string, hasImage bool) string {
	switch target {
	case "h3-video":
		return "video"
	case "qwen-image-edit":
		return "edit"
	case "h3-image":
		if hasImage {
			return "edit"
		}
		return "generate"
	}
	if hasImage {
		return "reimagine"
	}
	return "generate"
}

// promptEnhanceRequest builds the rewrite's request from the node's options
// and the files wired into it, the way the Transform flow builds it for the
// same job: the references get the tokens the target model's task gives them.
func promptEnhanceRequest(opts map[string]any, files []string, logf func(string)) (EnhanceRequest, error) {
	req := EnhanceRequest{Prompt: strings.TrimSpace(optString(opts, "prompt"))}
	var images []string
	for _, f := range files {
		if mediaext.IsImage(f) {
			images = append(images, f)
		}
	}

	req.Model = strings.TrimSpace(optString(opts, "target"))
	if req.Model == "" || req.Model == enhanceTargetAuto {
		// nothing said and nothing wired to follow: go by what came in
		switch {
		case len(files) > len(images) || optFloat(opts, "duration") > 0:
			req.Model = "h3-video"
		case len(images) > 0:
			req.Model = "qwen-image-edit"
		default:
			req.Model = "moss-image"
		}
	}
	req.Task = strings.TrimSpace(optString(opts, "task"))
	if req.Task == "" {
		req.Task = enhanceTaskFor(req.Model, len(images) > 0)
	}

	switch req.Task {
	case "video":
		p := reshootParams{
			SoundTrack:   strings.TrimSpace(optString(opts, "soundtrack")),
			SoundStart:   math.Max(0, optFloat(opts, "soundstart")),
			SoundUse:     strings.ToLower(strings.TrimSpace(optString(opts, "sounduse"))),
			MotionTrack:  strings.TrimSpace(optString(opts, "motiontrack")),
			MotionCamera: optBool(opts, "motioncamera"),
		}
		if p.SoundTrack != "" {
			p.SoundTrack = absPath(p.SoundTrack)
			if p.SoundUse == "" {
				p.SoundUse = soundUseSoundtrack
			}
		}
		if p.MotionTrack != "" {
			p.MotionTrack = absPath(p.MotionTrack)
		}
		imgs, videos, audios, _ := planReshootInputs(files, p, logf)
		for i, f := range imgs {
			req.References = append(req.References, EnhanceReference{Token: fmt.Sprintf("<Picture %d>", i+1), Kind: "image", Path: f})
		}
		// a track is the first of its kind: <Video 1>, <Audio 1>
		v := 0
		if p.MotionTrack != "" {
			v++
			start := p.SoundStart // a clip that is both tracks shares the sound track's window
			req.References = append(req.References, EnhanceReference{Token: "<Video 1>", Kind: "video", Path: p.MotionTrack, Use: "motion", Start: start, Camera: p.MotionCamera})
		}
		for i, f := range videos {
			req.References = append(req.References, EnhanceReference{Token: fmt.Sprintf("<Video %d>", v+i+1), Kind: "video", Path: f})
		}
		a := 0
		if p.SoundTrack != "" {
			a++
			req.References = append(req.References, EnhanceReference{Token: "<Audio 1>", Kind: "audio", Path: p.SoundTrack, Use: p.SoundUse, Start: p.SoundStart})
		}
		for i, f := range audios {
			req.References = append(req.References, EnhanceReference{Token: fmt.Sprintf("<Audio %d>", a+i+1), Kind: "audio", Path: f})
		}

		// The run lengths: one entry sizes the dialogue of a plain video, two
		// or more make the prompt a chunked one.
		d := optFloat(opts, "duration")
		if d <= 0 {
			d = 5
		}
		d = clampFloat(d, 0.25, reshootMaxDuration)
		cs := optFloat(opts, "chunkseconds")
		if cs > 0 {
			cs = clampFloat(cs, 5.2, 15.08)
		}
		req.Chunks = reshootChunks(reshootFrames(d), cs)
		req.DialogueFirst = optBool(opts, "dialoguefirst")
		if len(req.Chunks) > 1 {
			parts := splitChunkParts(optString(opts, "chunkparts"))
			req.Segments = make([]string, len(req.Chunks))
			copy(req.Segments, parts)
		}
	case "edit":
		// the picture being edited is <image1>, the rest its references
		for i, f := range images {
			if i == 0 {
				req.Image, req.ImageToken = f, "<image1>"
				continue
			}
			req.References = append(req.References, EnhanceReference{Token: fmt.Sprintf("<image%d>", i+1), Kind: "image", Path: f})
		}
	case "reimagine":
		if len(images) > 0 {
			req.Image = images[0] // the picture being redrawn has no token
		}
	}

	if s := optFloat(opts, "seed"); s >= 0 {
		req.Seed = uint64(s)
	} else {
		seed, _ := resolveSeed(-1)
		req.Seed = uint64(seed) + 1 // never 0: that is the engine's fixed default
	}
	if _, err := validateEnhance(req); err != nil {
		return req, err
	}
	return req, nil
}

// enhancedPrompts are the two texts a rewrite hands to the job it is for: its
// prompt and, for a chunked one (a long video), the prompts of chunks 2, 3,
// ... joined by lines of --- (reshoot's chunkprompts option). Each chunk's is
// its whole prompt: the shared part with the chunk's own part in place.
func enhancedPrompts(res EnhanceResult) (prompt, chunkPrompts string) {
	if len(res.Segments) == 0 {
		return res.Prompt, ""
	}
	prompts := make([]string, len(res.Segments))
	for i, sg := range res.Segments {
		prompts[i] = ComposeChunkPrompt(res.Prompt, sg, i)
	}
	return prompts[0], strings.Join(prompts[1:], "\n---\n")
}

// existingFiles drops the paths that are not files on disk.
func existingFiles(paths []string, logf func(string)) []string {
	var out []string
	for _, p := range paths {
		p = absPath(p)
		if st, err := os.Stat(p); err != nil || st.IsDir() {
			logf("skipping missing file " + p)
			continue
		}
		out = append(out, p)
	}
	return out
}

func promptEnhanceTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	const tag = "enhance"
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	logf := func(s string) { q.PushJobStdout(j.ID, s) }
	fail := func(err error) error {
		logf(tag + ": " + err.Error())
		q.ErrorJob(j.ID)
		return err
	}
	res0, rerr := resolveJobItemsRaw(j, q)
	if rerr != nil {
		return fail(fmt.Errorf("failed to resolve input: %w", rerr))
	}
	files := existingFiles(res0.Paths, func(s string) { logf(tag + ": " + s) })
	req, err := promptEnhanceRequest(ParseOptions(j, promptEnhanceOptions), files, func(s string) { logf(tag + ": " + s) })
	if err != nil {
		return fail(err)
	}
	what := "rewriting the prompt for " + req.Model
	if n := len(req.Chunks); n > 1 {
		what += fmt.Sprintf(": a long video in %d chunks", n)
	}
	if len(req.References) > 0 {
		tokens := make([]string, len(req.References))
		for i, r := range req.References {
			tokens[i] = r.Token + " " + filepath.Base(r.Path)
		}
		what += " (" + strings.Join(tokens, ", ") + ")"
	}
	logf(tag + ": " + what)

	start := time.Now()
	prog := enhanceProgress{task: req.Task}
	_ = q.SetJobProgress(j.ID, 0, 100)
	res, err := enhanceFn(ctx, req, func(line string) {
		logf(line)
		if p, ok := prog.update(line); ok {
			_ = q.SetJobProgress(j.ID, p, 100)
		}
	})
	if err != nil {
		if ctx.Err() != nil {
			return err // cancelled or paused: the queue settles the job
		}
		return fail(err)
	}
	prompt, chunkPrompts := enhancedPrompts(res)
	logf(fmt.Sprintf("%s: done in %.1fs", tag, time.Since(start).Seconds()))
	logf(tag + ": prompt: " + prompt)
	if chunkPrompts != "" {
		for i, cp := range strings.Split(chunkPrompts, "\n---\n") {
			logf(fmt.Sprintf("%s: chunk %d: %s", tag, i+2, cp))
		}
	}
	if len(res.MissingTokens) > 0 {
		logf(fmt.Sprintf("%s: warning: the rewrite dropped %s", tag, strings.Join(res.MissingTokens, ", ")))
	}
	for _, n := range res.SpeechNotes {
		logf(fmt.Sprintf("%s: warning: %s", tag, n))
	}
	_ = q.SetOutputValue(j.ID, "prompt", prompt)
	_ = q.SetOutputValue(j.ID, "chunkprompts", chunkPrompts)
	_ = q.SetJobProgress(j.ID, 100, 100)
	q.CompleteJob(j.ID)
	return nil
}

func generateTextTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	const tag = "text"
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	logf := func(s string) { q.PushJobStdout(j.ID, s) }
	fail := func(err error) error {
		logf(tag + ": " + err.Error())
		q.ErrorJob(j.ID)
		return err
	}
	opts := ParseOptions(j, generateTextOptions)
	req := textRequest{
		Prompt:      strings.TrimSpace(optString(opts, "prompt")),
		System:      strings.TrimSpace(optString(opts, "system")),
		MaxTokens:   int(optFloat(opts, "maxtokens")),
		Temperature: clampFloat(optFloat(opts, "temperature"), 0.1, 1.5),
		NoRepeat:    true,
	}
	if req.Prompt == "" {
		return fail(fmt.Errorf("needs a prompt"))
	}
	if s := optFloat(opts, "seed"); s >= 0 {
		req.Seed = uint64(s)
	} else {
		seed, _ := resolveSeed(-1)
		req.Seed = uint64(seed) + 1
	}

	res0, rerr := resolveJobItemsRaw(j, q)
	if rerr != nil {
		return fail(fmt.Errorf("failed to resolve input: %w", rerr))
	}
	var cleanup []string
	defer func() {
		for _, p := range cleanup {
			_ = os.Remove(p)
		}
	}()
	for _, f := range existingFiles(res0.Paths, func(s string) { logf(tag + ": " + s) }) {
		if !mediaext.IsImage(f) && !mediaext.IsVideo(f) {
			logf(tag + ": skipping " + filepath.Base(f) + " (not a picture or a video)")
			continue
		}
		if len(req.Images) >= enhanceMaxImages {
			logf(fmt.Sprintf("%s: reading the first %d pictures only", tag, enhanceMaxImages))
			break
		}
		p, tmp, err := visionImage(ctx, f)
		cleanup = append(cleanup, tmp...)
		if err != nil {
			return fail(fmt.Errorf("reading %s: %w", filepath.Base(f), err))
		}
		req.Images = append(req.Images, p)
	}
	if n := len(req.Images); n > 1 {
		req.MaxImageTokens = max(384, min(1024, 4096/n))
	}
	logf(fmt.Sprintf("%s: writing (%d picture(s))", tag, len(req.Images)))
	_ = q.SetJobProgress(j.ID, 0, 100)
	prog := enhanceProgress{}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	answer, err := textFn(ctx, func(line string) {
		logf(line)
		if p, ok := prog.update(line); ok {
			_ = q.SetJobProgress(j.ID, p, 100)
		}
	}, req)
	if err != nil {
		if j.Ctx != nil && j.Ctx.Err() != nil {
			return err
		}
		return fail(err)
	}
	answer = strings.TrimSpace(answer)
	if answer == "" {
		return fail(fmt.Errorf("the text model returned nothing"))
	}
	logf(tag + ": " + answer)
	_ = q.SetOutputValue(j.ID, "text", answer)
	_ = q.SetJobProgress(j.ID, 100, 100)
	q.CompleteJob(j.ID)
	return nil
}
