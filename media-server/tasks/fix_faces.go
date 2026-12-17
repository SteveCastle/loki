package tasks

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/mediaext"
	"github.com/stevecastle/shrike/platform"
)

// --- fix-faces (loki-reshoot --refine-regions) ---
//
// The face and eye pass: small faces in a generated video come out smeared,
// because they cover only a few cells of the model's latent. This task finds
// the faces (the face scan's detector, on every 6th frame), and has the video
// model re-draw each one enlarged: a square around the face is cropped for
// its stretch of frames, blown up to 1024 px, partly noised and denoised
// again with a reference picture attached so the face stays the person's
// own, then pasted back keeping the video's colour and light (the engine's
// side: tools/loki-reshoot src/regions.rs; after SyncTile Studio's face
// pass). A face that is already large gets the same treatment on a tighter
// square around its eyes instead.
//
// Per video: `<name>_faces.mp4` beside it. A graph node of its own, and the
// reshoot and upscale tasks queue one after themselves when asked
// (queueFixFacesAfter). After an upscale is the better place: the pasted
// face then holds 4K detail.

const fixFacesCommand = "fix-faces"

// Planning constants, in frames of the 24 fps video and pixels of the source.
const (
	// faceSampleEvery: the detector looks at every Nth frame.
	faceSampleEvery = 6
	// faceRegionFrames is the longest stretch one model run re-draws (5.2 s);
	// longer appearances are cut into stretches that share faceRegionFade
	// frames and cross-fade over them.
	faceRegionFrames = 124
	faceRegionFade   = 8
	// faceMargin enlarges the detector's (tight) box to the square that is
	// re-drawn: forehead, chin and some hair.
	faceMargin = 1.35
	// eyesMargin: the eye square's side over the distance between the eyes.
	eyesMargin = 2.6
	// faceWorkSize is the size a region is re-drawn at (the engine's
	// --region-size): a square this large or larger gains nothing.
	faceWorkSize = 1024
	// faceMinSide: below this a face is too small to carry anything back.
	faceMinSide = 32
	// eyesFromSide: a face square at least this large also gets an eye pass
	// (below it the face pass magnifies the eyes enough).
	eyesFromSide = 320
	// A face counts when it is seen on a quarter of the sampled frames, at
	// most faceSteadySamples (2 s) and at least faceMinSamples of them, with a
	// mean detector score of faceMinScore: anything less is a false alarm or
	// gone too soon to matter.
	faceMinSamples    = 3
	faceSteadySamples = 8
	faceMinScore      = 0.7
)

const (
	fixTargetBoth  = "both"
	fixTargetFaces = "faces"
	fixTargetEyes  = "eyes"
)

var fixFacesOptions = []TaskOption{
	{Name: "target", Label: "Fix", Type: "enum", Choices: []string{fixTargetBoth, fixTargetFaces, fixTargetEyes}, Default: fixTargetBoth, Description: "faces = re-draw small and medium faces; eyes = re-draw the eyes of large faces; both = whichever each face needs"},
	{Name: "strength", Label: "Strength", Type: "number", Default: 0.2, Description: "How much of each face is re-made (0.05-0.6). 0.2 repairs a smeared face and keeps the expression; from about 0.35 the eyes start to move"},
	{Name: "reference", Label: "Reference Picture", Type: "string", Path: PathFile, Kinds: []string{PortImage}, Default: "", Description: "A picture of the person, so the re-drawn face stays theirs. Empty = the first picture the video was made from (read from the video), else none"},
	{Name: "maxfaces", Label: "Most Faces", Type: "number", Default: 4.0, Description: "Fix at most this many faces (the largest ones); each costs a model run per 5 s it is on screen"},
	{Name: "model", Label: "Model", Type: "enum", Choices: []string{reshootModelH3, reshootModelFast}, Default: reshootModelH3, Description: "The video model that re-draws the faces: h3 = MiniMax H3, fast = FastH3 Omni"},
	{Name: "dit", Label: "Diffusion Model", Type: "string", Picks: PicksReshootModels, Default: "", Description: "One of the server's extra reshoot models (config.json reshootModels, by file name) instead of Model's own file"},
	{Name: "seed", Label: "Seed", Type: "number", Default: -1.0, Description: "Noise seed; -1 = random (logged)"},
	{Name: "nolibrary", Label: "Keep Out of Library", Type: "bool", Default: false, Description: "Write the result beside the video but don't add it to the library"},
}

var fixFacesIO = taskIO(CatGenerate,
	ins(filesIn(PortVideo, "video"), optFile("reference", "reference", PortImage)),
	outEach(PortVideo, "video"))

type fixFacesParams struct {
	Target    string
	Strength  float64
	Reference string
	MaxFaces  int
	Model     string
	Dit       string
	Seed      int64
	NoLibrary bool
}

func fixFacesParamsFromOptions(opts map[string]any) fixFacesParams {
	p := fixFacesParams{
		Target:    strings.ToLower(strings.TrimSpace(optString(opts, "target"))),
		Strength:  optFloat(opts, "strength"),
		Reference: strings.TrimSpace(optString(opts, "reference")),
		MaxFaces:  int(optFloat(opts, "maxfaces")),
		Model:     strings.ToLower(strings.TrimSpace(optString(opts, "model"))),
		Dit:       strings.TrimSpace(optString(opts, "dit")),
		NoLibrary: optBool(opts, "nolibrary"),
	}
	switch p.Target {
	case fixTargetFaces, fixTargetEyes:
	default:
		p.Target = fixTargetBoth
	}
	if p.Strength <= 0 {
		p.Strength = 0.2
	}
	p.Strength = clampFloat(p.Strength, 0.05, 0.6)
	if p.MaxFaces <= 0 {
		p.MaxFaces = 4
	}
	p.MaxFaces = clampInt(p.MaxFaces, 1, 12)
	if p.Model != reshootModelFast {
		p.Model = reshootModelH3
	}
	p.Seed = -1
	if _, ok := opts["seed"]; ok {
		p.Seed = int64(optFloat(opts, "seed"))
	}
	return p
}

// --- planning: detections -> regions (pure) ---

// faceBox is one detected face on one sampled frame, in pixels of the video.
type faceBox struct {
	X, Y, W, H float64
	// the two eyes (0 when the detector gave none)
	EyeAX, EyeAY, EyeBX, EyeBY float64
	Score                      float64
}

func (b faceBox) hasEyes() bool { return b.EyeAX > 0 && b.EyeBX > 0 }

// faceSample is the faces of one sampled frame.
type faceSample struct {
	Frame int
	Faces []faceBox
}

// faceRegion is one square the engine re-draws (its --regions file entry).
type faceRegion struct {
	Kind    string `json:"kind"`
	X       int    `json:"x"`
	Y       int    `json:"y"`
	Size    int    `json:"size"`
	Start   int    `json:"start"`
	Frames  int    `json:"frames"`
	FadeOut int    `json:"fade_out,omitempty"`
	// Keys move the square with its subject: [frame, x, y] corners at the
	// sampled frames (the engine goes linearly in between).
	Keys [][3]float64 `json:"keys,omitempty"`
}

type faceTrack struct {
	frames []int
	boxes  []faceBox
}

func (t *faceTrack) area() float64 {
	sum := 0.0
	for _, b := range t.boxes {
		sum += b.W * b.H
	}
	return sum / float64(len(t.boxes))
}

func boxIoU(a, b faceBox) float64 {
	x0, y0 := math.Max(a.X, b.X), math.Max(a.Y, b.Y)
	x1, y1 := math.Min(a.X+a.W, b.X+b.W), math.Min(a.Y+a.H, b.Y+b.H)
	if x1 <= x0 || y1 <= y0 {
		return 0
	}
	inter := (x1 - x0) * (y1 - y0)
	return inter / (a.W*a.H + b.W*b.H - inter)
}

// trackFaces joins the detections of consecutive sampled frames into tracks:
// a face continues the track whose last box it overlaps most, unless that
// track has been unseen for over a second (the person left; whoever appears
// there next is a new stretch).
func trackFaces(samples []faceSample) []*faceTrack {
	const maxGap = 24
	var tracks []*faceTrack
	for _, s := range samples {
		taken := map[int]bool{}
		for _, b := range s.Faces {
			best, bestIoU := -1, 0.15
			for i, t := range tracks {
				if taken[i] || s.Frame-t.frames[len(t.frames)-1] > maxGap {
					continue
				}
				if v := boxIoU(t.boxes[len(t.boxes)-1], b); v > bestIoU {
					best, bestIoU = i, v
				}
			}
			if best < 0 {
				tracks = append(tracks, &faceTrack{})
				best = len(tracks) - 1
			}
			taken[best] = true
			tracks[best].frames = append(tracks[best].frames, s.Frame)
			tracks[best].boxes = append(tracks[best].boxes, b)
		}
	}
	// A re-drawn square is told it holds a face, so a false alarm would get one
	// painted in: only what the detector kept seeing, and was sure of, counts.
	need := len(samples) / 4
	if need > faceSteadySamples {
		need = faceSteadySamples
	}
	if need < faceMinSamples {
		need = faceMinSamples
	}
	var kept []*faceTrack
	for _, t := range tracks {
		score := 0.0
		for _, b := range t.boxes {
			score += b.Score
		}
		if len(t.frames) >= need && score/float64(len(t.boxes)) >= faceMinScore {
			kept = append(kept, t)
		}
	}
	return kept
}

// evenSide is a square's side: even, and no larger than the frame.
func evenSide(side float64, w, h int) int {
	return int(math.Min(side, math.Min(float64(w), float64(h)))) / 2 * 2
}

// trackPoint is a track on one sampled frame, smoothed over its neighbours
// (the detector's boxes jitter by a pixel or two; the square must not).
type trackPoint struct {
	frame          int
	cx, cy, side   float64 // the face: centre and longest side
	ex, ey, eyeGap float64 // the eyes: midpoint and distance (eyeGap 0 = none seen)
}

func smoothTrack(t *faceTrack) []trackPoint {
	n := len(t.frames)
	raw := make([]trackPoint, n)
	for k, b := range t.boxes {
		raw[k] = trackPoint{frame: t.frames[k], cx: b.X + b.W/2, cy: b.Y + b.H/2, side: math.Max(b.W, b.H)}
		if b.hasEyes() {
			raw[k].ex, raw[k].ey = (b.EyeAX+b.EyeBX)/2, (b.EyeAY+b.EyeBY)/2
			raw[k].eyeGap = math.Hypot(b.EyeAX-b.EyeBX, b.EyeAY-b.EyeBY)
		}
	}
	out := make([]trackPoint, n)
	for k := range raw {
		p := trackPoint{frame: raw[k].frame}
		cnt, eyes := 0.0, 0.0
		for j := k - 1; j <= k+1; j++ {
			if j < 0 || j >= n {
				continue
			}
			cnt++
			p.cx, p.cy, p.side = p.cx+raw[j].cx, p.cy+raw[j].cy, p.side+raw[j].side
			if raw[j].eyeGap > 0 {
				eyes++
				p.ex, p.ey, p.eyeGap = p.ex+raw[j].ex, p.ey+raw[j].ey, p.eyeGap+raw[j].eyeGap
			}
		}
		p.cx, p.cy, p.side = p.cx/cnt, p.cy/cnt, p.side/cnt
		if eyes > 0 {
			p.ex, p.ey, p.eyeGap = p.ex/eyes, p.ey/eyes, p.eyeGap/eyes
		}
		out[k] = p
	}
	return out
}

// planFaceRegions turns the sampled detections of a w x h video of `frames`
// frames into the squares to re-draw: each face track is cut into stretches
// of at most faceRegionFrames (cross-fading), and each stretch is one square
// of a fixed size that follows the face (its `keys`), so a face moving across
// the picture stays centred in its crop. notes says what was left out and why.
func planFaceRegions(samples []faceSample, w, h, frames int, target string, maxFaces int) (regions []faceRegion, notes []string) {
	tracks := trackFaces(samples)
	sort.SliceStable(tracks, func(a, b int) bool {
		return tracks[a].area()*float64(len(tracks[a].frames)) > tracks[b].area()*float64(len(tracks[b].frames))
	})
	if len(tracks) > maxFaces {
		notes = append(notes, fmt.Sprintf("%d faces found, fixing the %d largest", len(tracks), maxFaces))
		tracks = tracks[:maxFaces]
	}
	sort.SliceStable(tracks, func(a, b int) bool { return tracks[a].frames[0] < tracks[b].frames[0] })
	// a square of `side` following the points' (x, y), as an engine region
	follow := func(kind string, pts []trackPoint, side int, start, n, fade int, at func(p trackPoint) (float64, float64)) faceRegion {
		r := faceRegion{Kind: kind, Size: side, Start: start, Frames: n, FadeOut: fade}
		for _, p := range pts {
			cx, cy := at(p)
			x := math.Max(0, math.Min(cx-float64(side)/2, float64(w-side)))
			y := math.Max(0, math.Min(cy-float64(side)/2, float64(h-side)))
			r.Keys = append(r.Keys, [3]float64{float64(p.frame), math.Round(x*100) / 100, math.Round(y*100) / 100})
		}
		r.X, r.Y = int(math.Round(r.Keys[0][1])), int(math.Round(r.Keys[0][2]))
		return r
	}
	for ti, t := range tracks {
		pts := smoothTrack(t)
		// the track's frames, a little past its first and last sighting (the
		// detector sees every 6th frame only); a face still there on the last
		// sampled frame is there to the end
		first := t.frames[0] - faceSampleEvery/2
		if first < 0 {
			first = 0
		}
		last := t.frames[len(t.frames)-1] + faceSampleEvery/2
		if last > frames-1 || t.frames[len(t.frames)-1]+faceSampleEvery > frames-1 {
			last = frames - 1
		}
		span := last - first + 1
		// stretches of at most faceRegionFrames, each sharing faceRegionFade frames with the next
		var starts []int
		for s := first; ; s += faceRegionFrames - faceRegionFade {
			starts = append(starts, s)
			if s+faceRegionFrames >= first+span {
				break
			}
		}
		tooSmall, tooLarge := 0, 0
		for si, s := range starts {
			end := s + faceRegionFrames
			if end > first+span {
				end = first + span
			}
			fade := 0
			if si+1 < len(starts) {
				fade = faceRegionFade
			}
			// the track's points during the stretch (and one either side, so the square keeps moving at its ends)
			var in []trackPoint
			faceSide, eyeGap := 0.0, 0.0
			for _, p := range pts {
				if p.frame < s-faceSampleEvery || p.frame >= end+faceSampleEvery {
					continue
				}
				in = append(in, p)
				faceSide = math.Max(faceSide, p.side)
				eyeGap = math.Max(eyeGap, p.eyeGap)
			}
			if len(in) == 0 {
				continue
			}
			side := evenSide(faceSide*faceMargin, w, h)
			if side < faceMinSide {
				tooSmall++
				continue
			}
			if target != fixTargetEyes {
				if side >= faceWorkSize {
					tooLarge++
				} else {
					regions = append(regions, follow("face", in, side, s, end-s, fade, func(p trackPoint) (float64, float64) { return p.cx, p.cy }))
				}
			}
			if target != fixTargetFaces && eyeGap > 0 && side >= eyesFromSide {
				var withEyes []trackPoint
				for _, p := range in {
					if p.eyeGap > 0 {
						withEyes = append(withEyes, p)
					}
				}
				if es := evenSide(eyeGap*eyesMargin, w, h); es >= faceMinSide && es < faceWorkSize {
					regions = append(regions, follow("eyes", withEyes, es, s, end-s, fade, func(p trackPoint) (float64, float64) { return p.ex, p.ey }))
				}
			}
		}
		if tooSmall > 0 {
			notes = append(notes, fmt.Sprintf("face %d: under %d px for part of its time on screen, left as it is there", ti+1, faceMinSide))
		}
		if tooLarge > 0 && target == fixTargetFaces {
			notes = append(notes, fmt.Sprintf("face %d: already %d px or larger, nothing to gain from a face pass (the eye pass is for these)", ti+1, faceWorkSize))
		}
	}
	return regions, notes
}

// --- detection (the face scan's worker) ---

// detectVideoFaces finds the faces on every faceSampleEvery-th frame of a
// video (as the engine counts frames: at 24 fps). A variable so tests plan
// regions without the detector.
var detectVideoFaces = detectVideoFacesONNX

func detectVideoFacesONNX(ctx context.Context, video string, logf func(string)) (samples []faceSample, w, h, frames int, err error) {
	info, err := probeVideoInfo(ctx, video)
	if err != nil {
		return nil, 0, 0, 0, fmt.Errorf("reading the video: %w", err)
	}
	w, h = info.W/2*2, info.H/2*2
	dir, err := os.MkdirTemp("", "loki-faces-*")
	if err != nil {
		return nil, 0, 0, 0, err
	}
	defer os.RemoveAll(dir)
	// every 6th frame of the 24 fps video, no larger than the detector can use
	vf := fmt.Sprintf("fps=24,select='not(mod(n\\,%d))',scale='min(1280,iw)':-2", faceSampleEvery)
	cmd := exec.CommandContext(ctx, deps.MustBundled("ffmpeg"), "-v", "error", "-nostdin", "-i", video, "-an", "-vf", vf, "-fps_mode", "vfr", "-q:v", "3", filepath.Join(dir, "%06d.jpg"))
	platform.HideSubprocessWindow(cmd)
	if out, ferr := cmd.CombinedOutput(); ferr != nil {
		return nil, 0, 0, 0, fmt.Errorf("sampling frames: %v: %s", ferr, strings.TrimSpace(string(out)))
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.jpg"))
	sort.Strings(files)
	if len(files) == 0 {
		return nil, 0, 0, 0, fmt.Errorf("no frames could be read from the video")
	}
	// the video's frames at 24 fps: by its length (the last sampled frame is up
	// to faceSampleEvery - 1 frames before the end)
	frames = (len(files)-1)*faceSampleEvery + 1
	if n := int(math.Round(probeVideoDuration(ctx, video) * 24)); n > frames && n < frames+2*faceSampleEvery {
		frames = n
	}

	m, ok := FaceModelByID("sface")
	if !ok {
		m = ActiveFaceModel()
	}
	if err := EnsureModels(ctx, logf, faceModelDeps([]string{m.ID})...); err != nil {
		return nil, 0, 0, 0, fmt.Errorf("face detector: %w", err)
	}
	detectorPath, err := FaceDetectorPathFor(m)
	if err != nil {
		return nil, 0, 0, 0, err
	}
	recognizerPath, err := FaceRecognizerPath(m)
	if err != nil {
		return nil, 0, 0, 0, err
	}
	secondaryPath, err := FaceSecondaryPath(m)
	if err != nil {
		return nil, 0, 0, 0, err
	}
	bin := deps.BundledOrEmpty("embed")
	if bin == "" {
		return nil, 0, 0, 0, fmt.Errorf("the face detector (embed) is not installed")
	}
	_, threads := ResolveFaceResources()
	ortLib, provider := resolveONNXRuntime(FaceProviderFromConfig())
	// small faces are the point: well under the face scan's 40 px floor
	args := append(buildFacesServeArgs(detectorPath, recognizerPath, secondaryPath, ortLib, m, provider, threads), "--min-size=12", "--min-score=0.6")
	worker, err := startServeWorker(ctx, bin, args, false)
	if err != nil {
		return nil, 0, 0, 0, fmt.Errorf("starting the face detector: %w", err)
	}
	defer worker.kill()
	for i, f := range files {
		if ctx.Err() != nil {
			return nil, 0, 0, 0, ctx.Err()
		}
		if err := worker.writeLine(f); err != nil {
			return nil, 0, 0, 0, err
		}
		line, ok := worker.readLine()
		if !ok {
			return nil, 0, 0, 0, fmt.Errorf("the face detector stopped: %s", worker.stderrString())
		}
		if _, failed := workerReplyError(line); failed {
			continue // an unreadable frame (ERR or SKIP): no faces on it
		}
		faces, perr := parseFaceBoxes(line, w, h)
		if perr != nil {
			return nil, 0, 0, 0, perr
		}
		samples = append(samples, faceSample{Frame: i * faceSampleEvery, Faces: faces})
	}
	return samples, w, h, frames, nil
}

// parseFaceBoxes reads one line of the detector worker (coordinates relative
// to the image) into pixel boxes of a w x h video.
func parseFaceBoxes(line string, w, h int) ([]faceBox, error) {
	var parsed faceLineJSON
	if err := json.Unmarshal([]byte(line), &parsed); err != nil {
		return nil, fmt.Errorf("decode faces JSON: %w", err)
	}
	fw, fh := float64(w), float64(h)
	out := make([]faceBox, 0, len(parsed.Faces))
	for _, f := range parsed.Faces {
		out = append(out, faceBox{
			X: f.X * fw, Y: f.Y * fh, W: f.W * fw, H: f.H * fh, Score: f.Score,
			EyeAX: f.Landmarks[0][0] * fw, EyeAY: f.Landmarks[0][1] * fh,
			EyeBX: f.Landmarks[1][0] * fw, EyeBY: f.Landmarks[1][1] * fh,
		})
	}
	return out, nil
}

// --- the reference picture ---

// videoComment reads a video's `comment` tag (the engines' generation record).
var videoComment = func(ctx context.Context, video string) string {
	cmd := exec.CommandContext(ctx, deps.MustBundled("ffprobe"), "-v", "error", "-show_entries", "format_tags=comment", "-of", "default=nw=1:nk=1", video)
	platform.HideSubprocessWindow(cmd)
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// recordReferenceImage finds, in a generation record (as JSON), the first
// picture the video was made from: <Picture 1> of the run, looking through
// the records of the steps since (an upscale and a face pass keep theirs).
func recordReferenceImage(comment string) string {
	var rec map[string]any
	if json.Unmarshal([]byte(comment), &rec) != nil {
		return ""
	}
	for depth := 0; depth < 6 && rec != nil; depth++ {
		if inputs, ok := rec["inputs"].([]any); ok {
			for _, in := range inputs {
				m, _ := in.(map[string]any)
				tag, _ := m["tag"].(string)
				path, _ := m["path"].(string)
				if strings.HasPrefix(tag, "<Picture") && path != "" && path != "-" && mediaext.IsImage(path) {
					return path
				}
			}
		}
		var next map[string]any
		for _, key := range []string{"upscale", "refine_regions"} {
			if step, ok := rec[key].(map[string]any); ok {
				if src, ok := step["source_record"].(map[string]any); ok {
					next = src
				}
			}
		}
		rec = next
	}
	return ""
}

// --- the task ---

// buildFixFacesArgs builds the loki-reshoot argument list of one video.
func buildFixFacesArgs(p fixFacesParams, video, regionsFile, reference, output string) []string {
	args := []string{"--refine-regions", video, "--regions", regionsFile, "--region-size", strconv.Itoa(faceWorkSize), "--region-denoise", formatFloatArg(p.Strength)}
	if reference != "" {
		args = append(args, "-i", reference)
	}
	if p.Model == reshootModelFast {
		args = append(args, "--model", reshootModelFast)
	}
	if p.Dit != "" {
		args = append(args, "--dit", p.Dit)
	}
	if p.Seed >= 0 {
		args = append(args, "--seed", strconv.FormatInt(p.Seed, 10))
	}
	return append(args, "-o", output)
}

func fixFacesOutputName(input string) string {
	base := path.Base(slashKey(input)) // a worker's Windows path on a Linux server too
	return strings.TrimSuffix(base, path.Ext(base)) + "_faces.mp4"
}

func fixFacesTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	const tag = "fix-faces"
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
	logf := func(msg string) { q.PushJobStdout(j.ID, tag+": "+msg) }

	p := fixFacesParamsFromOptions(ParseOptions(j, fixFacesOptions))
	rp := reshootParams{Model: p.Model, Dit: p.Dit}
	if err := applyReshootDit(appconfig.Get(), &rp); err != nil {
		return fail(err.Error(), err)
	}
	p.Model, p.Dit = rp.Model, rp.Dit

	res, rerr := resolveJobItemsRaw(j, q)
	if rerr != nil {
		return fail("failed to resolve input: "+rerr.Error(), rerr)
	}
	var videos []string
	for _, f := range res.Paths {
		f = absPath(f)
		switch _, err := os.Stat(f); {
		case err != nil:
			logf("skipping missing file " + f)
		case !mediaext.IsVideo(f):
			logf("skipping " + filepath.Base(f) + " (not a video)")
		default:
			videos = append(videos, f)
		}
	}
	if len(videos) == 0 {
		return fail("needs a video", nil)
	}
	if p.Reference != "" {
		p.Reference = absPath(p.Reference)
		if _, err := os.Stat(p.Reference); err != nil || !mediaext.IsImage(p.Reference) {
			return fail("the reference picture was not found (or is not an image): "+p.Reference, nil)
		}
	}

	seed, random := resolveSeed(p.Seed)
	p.Seed = seed
	if random {
		logf(fmt.Sprintf("seed %d (random)", seed))
	} else {
		logf(fmt.Sprintf("seed %d", seed))
	}

	// each video: 10 units finding the faces, 90 re-drawing them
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

	var bin aiToolRun
	haveBin := false
	defer func() {
		if haveBin {
			bin.Release()
		}
	}()
	failed := 0
	for i, video := range videos {
		select {
		case <-ctx.Done():
			return fail("task canceled", ctx.Err())
		default:
		}
		if q.PauseRequested(j.ID) {
			logf("paused - resume to continue")
			return jobqueue.ErrPaused
		}
		base := i * per
		logf("finding faces in " + filepath.Base(video))
		samples, w, h, frames, derr := detectVideoFaces(ctx, video, logf)
		if ctx.Err() != nil {
			return fail("task canceled", ctx.Err())
		}
		if derr != nil {
			failed++
			logf(filepath.Base(video) + " failed: " + derr.Error())
			if len(videos) == 1 {
				return fail("failed: "+derr.Error(), derr)
			}
			continue
		}
		_ = q.SetJobProgress(j.ID, base+10, total)
		regions, notes := planFaceRegions(samples, w, h, frames, p.Target, p.MaxFaces)
		for _, n := range notes {
			logf(n)
		}
		if len(regions) == 0 {
			// nothing to fix is not a failure: the video goes on as it is
			logf("no face to fix in " + filepath.Base(video) + ": the video is passed on unchanged")
			q.RegisterOutputFile(j.ID, video, video)
			_ = q.SetJobProgress(j.ID, base+per, total)
			continue
		}
		nFace, nEyes := 0, 0
		for _, r := range regions {
			if r.Kind == "eyes" {
				nEyes++
			} else {
				nFace++
			}
		}
		reference := p.Reference
		if reference == "" {
			if ref := recordReferenceImage(videoComment(ctx, video)); ref != "" {
				if _, err := os.Stat(ref); err == nil {
					reference = ref
				}
			}
		}
		refNote := "no reference picture (the faces are re-drawn from the video alone)"
		if reference != "" {
			refNote = "reference " + filepath.Base(reference)
		}
		logf(fmt.Sprintf("%s: %d face and %d eye region(s) to re-draw, strength %s, %s", filepath.Base(video), nFace, nEyes, formatFloatArg(p.Strength), refNote))

		if !haveBin {
			b, err := resolveAITool(ctx, q, j.ID, tag, reshootSpec(p.Model, p.Dit))
			if err != nil {
				return fail(err.Error(), err)
			}
			bin, haveBin = b, true
			if !aiToolHelpHas(ctx, bin, "--refine-regions") {
				return fail("this loki-reshoot is too old to fix faces; update it (Dependencies page, or your own build on PATH)", nil)
			}
		}
		regionsFile, werr := writeFaceRegions(regions)
		if werr != nil {
			return fail("failed to write the regions file: "+werr.Error(), werr)
		}
		outputDir, oerr := aiOutputDir(j, terminal, video)
		if oerr != nil {
			os.Remove(regionsFile)
			return fail("failed to create temp dir: "+oerr.Error(), oerr)
		}
		output := filepath.Join(outputDir, fixFacesOutputName(video))
		if terminal {
			if _, err := os.Stat(output); err == nil {
				output = resolveConflict(output)
			}
		}
		out, waitErr := runAICLI(ctx, q, j.ID, tag, bin, buildFixFacesArgs(p, video, regionsFile, reference, output), func(k, n int) {
			done := 10 + k*(per-11)/n
			if done > per-1 {
				done = per - 1
			}
			_ = q.SetJobProgress(j.ID, base+done, total)
		})
		os.Remove(regionsFile)
		for _, l := range out {
			if l != "" {
				logf("output " + l)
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
			logf(filepath.Base(video) + " failed: " + msg)
			if len(videos) == 1 {
				return fail("failed: "+msg, waitErr)
			}
			continue
		}
		if terminal && !p.NoLibrary {
			if err := insertMediaRecord(q.Db, output, info.Size()); err != nil {
				logf("failed to add to library: " + err.Error())
			}
		}
		logf("completed -> " + output)
		q.RegisterOutputFile(j.ID, output, video)
		created = append(created, output)
		_ = q.SetJobProgress(j.ID, base+per, total)
	}
	if failed == len(videos) {
		return fail("every video failed", nil)
	}
	_ = q.SetJobProgress(j.ID, total, total)
	q.CompleteJob(j.ID)
	return nil
}

// writeFaceRegions writes the engine's --regions file to a temp file.
func writeFaceRegions(regions []faceRegion) (string, error) {
	f, err := os.CreateTemp("", "loki-regions-*.json")
	if err != nil {
		return "", err
	}
	defer f.Close()
	if err := json.NewEncoder(f).Encode(map[string]any{"regions": regions}); err != nil {
		os.Remove(f.Name())
		return "", err
	}
	return f.Name(), nil
}

// queueFixFacesAfter queues the face pass of a finished video as a job of its
// own (the `fixfaces` option of the task that made it). reference is the
// first picture the video was made from ("" = read from the video).
func queueFixFacesAfter(q *jobqueue.Queue, video, reference, model, dit string, noLibrary bool) (string, error) {
	var args []string
	if reference != "" {
		args = append(args, "--reference="+reference)
	}
	if model == reshootModelFast {
		args = append(args, "--model="+reshootModelFast)
	}
	if dit != "" {
		args = append(args, "--dit="+dit)
	}
	if noLibrary {
		args = append(args, "--nolibrary=true")
	}
	return q.AddJob("", fixFacesCommand, args, video, nil)
}
