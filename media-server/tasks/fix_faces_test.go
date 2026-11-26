package tasks

import (
	"context"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
)

// a face of side s at (x, y) on a sampled frame, with eyes where a face has them
func faceAt(x, y, s float64) faceBox {
	return faceBox{X: x, Y: y, W: s, H: s, Score: 0.9, EyeAX: x + 0.3*s, EyeAY: y + 0.4*s, EyeBX: x + 0.7*s, EyeBY: y + 0.4*s}
}

func samplesOf(frames int, at func(f int) []faceBox) []faceSample {
	var out []faceSample
	for f := 0; f < frames; f += faceSampleEvery {
		out = append(out, faceSample{Frame: f, Faces: at(f)})
	}
	return out
}

func TestPlanFaceRegions(t *testing.T) {
	const w, h = 1344, 768

	// one small face that stays put for a 5 s clip: one face square, no eye pass
	still := samplesOf(124, func(int) []faceBox { return []faceBox{faceAt(600, 200, 80)} })
	regions, _ := planFaceRegions(still, w, h, 124, fixTargetBoth, 4)
	if len(regions) != 1 {
		t.Fatalf("regions = %+v, want one", regions)
	}
	r := regions[0]
	if r.Kind != "face" || r.Start != 0 || r.Frames != 124 || r.FadeOut != 0 {
		t.Errorf("region = %+v", r)
	}
	// the square is the face with its margin, centred on it, on even pixels
	if r.Size != 108 || r.X%2 != 0 || r.Y%2 != 0 || r.X > 600 || r.X+r.Size < 680 || r.Y > 200 || r.Y+r.Size < 280 {
		t.Errorf("square = %d at %d,%d, want 108 around the face at 600,200", r.Size, r.X, r.Y)
	}

	if len(r.Keys) < 20 || r.Keys[0][0] != 0 {
		t.Errorf("keys = %v, want one per sampled frame", r.Keys)
	}

	// a face that drifts: the square stays the face's own size and follows it
	drift := samplesOf(124, func(f int) []faceBox { return []faceBox{faceAt(300+float64(f), 300, 80)} })
	regions, _ = planFaceRegions(drift, w, h, 124, fixTargetFaces, 4)
	if len(regions) != 1 || regions[0].Size != 108 {
		t.Fatalf("drifting face: %+v, want one square of the face's size", regions)
	}
	keys := regions[0].Keys
	for i, k := range keys {
		// the face's centre at that frame is at x 340 + frame: the square is centred on it (to the smoothing)
		if cx := k[1] + 54; math.Abs(cx-(340+k[0])) > 3.5 || math.Abs(k[2]+54-340) > 0.01 {
			t.Errorf("key %d = %v: centre %.1f, want about %.0f", i, k, cx, 340+k[0])
		}
		if i > 0 && k[0] <= keys[i-1][0] {
			t.Errorf("keys are not in frame order: %v", keys)
		}
	}

	// 30 s on screen: stretches of at most 124 frames that share 8 frames and cross-fade
	long := samplesOf(736, func(int) []faceBox { return []faceBox{faceAt(600, 200, 80)} })
	regions, _ = planFaceRegions(long, w, h, 736, fixTargetFaces, 4)
	if len(regions) < 6 {
		t.Fatalf("a 30 s face gave %d stretches", len(regions))
	}
	for i, r := range regions {
		if r.Frames > faceRegionFrames || r.Frames < 1 {
			t.Errorf("stretch %d has %d frames", i, r.Frames)
		}
		if i+1 < len(regions) {
			next := regions[i+1]
			if r.FadeOut != faceRegionFade || next.Start != r.Start+r.Frames-faceRegionFade {
				t.Errorf("stretch %d (%d+%d, fade %d) does not hand over to the next at %d", i, r.Start, r.Frames, r.FadeOut, next.Start)
			}
		} else if r.FadeOut != 0 || r.Start+r.Frames != 736 {
			// (a face still there on the last sampled frame is there to the last frame)
			t.Errorf("last stretch = %+v, want it to end with the video without fading", r)
		}
	}

	// a large face: no face pass (nothing to gain), an eye pass instead
	big := samplesOf(124, func(int) []faceBox { return []faceBox{faceAt(400, 100, 500)} })
	regions, _ = planFaceRegions(big, w, h, 124, fixTargetBoth, 4)
	var kinds []string
	for _, r := range regions {
		kinds = append(kinds, r.Kind)
	}
	if strings.Join(kinds, ",") != "face,eyes" {
		t.Fatalf("large face regions = %v, want a face and an eye pass", kinds)
	}
	eyes := regions[1]
	// the eyes are at x 550..750, y 300: the square holds both and is much smaller than the face's
	if eyes.X > 550 || eyes.X+eyes.Size < 750 || eyes.Y > 300 || eyes.Y+eyes.Size < 300 || eyes.Size >= regions[0].Size || len(eyes.Keys) == 0 {
		t.Errorf("eye square = %+v (face square %+v)", eyes, regions[0])
	}
	if regions, _ = planFaceRegions(big, w, h, 124, fixTargetEyes, 4); len(regions) != 1 || regions[0].Kind != "eyes" {
		t.Errorf("eyes only = %+v", regions)
	}
	// a face past the working size in a 4K frame: its eyes only, with a note when faces were asked for
	huge := samplesOf(124, func(int) []faceBox { return []faceBox{faceAt(1000, 400, 800)} })
	if regions, _ = planFaceRegions(huge, 3840, 2160, 124, fixTargetBoth, 4); len(regions) != 1 || regions[0].Kind != "eyes" {
		t.Errorf("huge face = %+v, want its eyes only", regions)
	}
	if regions, notes := planFaceRegions(huge, 3840, 2160, 124, fixTargetFaces, 4); len(regions) != 0 || len(notes) == 0 {
		t.Errorf("huge face, faces only = %+v %v", regions, notes)
	}

	// two people: two tracks, kept apart; a one-frame false alarm is dropped
	two := samplesOf(124, func(f int) []faceBox {
		out := []faceBox{faceAt(200, 200, 90), faceAt(900, 250, 70)}
		if f == 60 {
			out = append(out, faceAt(50, 600, 40))
		}
		return out
	})
	if regions, _ = planFaceRegions(two, w, h, 124, fixTargetFaces, 4); len(regions) != 2 {
		t.Errorf("two people = %d regions: %+v", len(regions), regions)
	}
	// the cap keeps the largest
	regions, notes := planFaceRegions(two, w, h, 124, fixTargetFaces, 1)
	if len(regions) != 1 || regions[0].X > 200 || regions[0].X+regions[0].Size < 290 || len(notes) == 0 {
		t.Errorf("capped = %+v %v, want the larger face and a note", regions, notes)
	}

	// someone who leaves and someone else who comes later in the same place are two stretches
	swap := samplesOf(248, func(f int) []faceBox {
		if f < 60 || f >= 180 {
			return []faceBox{faceAt(600, 200, 80)}
		}
		return nil
	})
	regions, _ = planFaceRegions(swap, w, h, 248, fixTargetFaces, 4)
	if len(regions) != 2 || regions[0].Start+regions[0].Frames > 70 || regions[1].Start < 170 {
		t.Errorf("leave and return = %+v, want two separate stretches", regions)
	}

	// no faces, or only specks: nothing to do
	if regions, _ = planFaceRegions(samplesOf(124, func(int) []faceBox { return nil }), w, h, 124, fixTargetBoth, 4); len(regions) != 0 {
		t.Errorf("no faces = %+v", regions)
	}
	if regions, _ = planFaceRegions(samplesOf(124, func(int) []faceBox { return []faceBox{faceAt(10, 10, 14)} }), w, h, 124, fixTargetBoth, 4); len(regions) != 0 {
		t.Errorf("a 14 px speck = %+v", regions)
	}
	// a face at the frame's corner keeps its square inside the frame
	corner := samplesOf(124, func(int) []faceBox { return []faceBox{faceAt(1280, 700, 64)} })
	regions, _ = planFaceRegions(corner, w, h, 124, fixTargetFaces, 4)
	if len(regions) != 1 || regions[0].X+regions[0].Size > w || regions[0].Y+regions[0].Size > h {
		t.Errorf("corner face = %+v leaves the %dx%d frame", regions, w, h)
	}
}

func TestParseFaceBoxes(t *testing.T) {
	line := `{"image_w":640,"image_h":360,"faces":[{"x":0.5,"y":0.25,"w":0.1,"h":0.2,"score":0.9,"landmarks":[[0.52,0.3],[0.58,0.3],[0.55,0.35],[0.53,0.4],[0.57,0.4]],"vec":""}]}`
	faces, err := parseFaceBoxes(line, 1920, 1080)
	if err != nil || len(faces) != 1 {
		t.Fatalf("faces = %+v err %v", faces, err)
	}
	f := faces[0]
	if f.X != 960 || f.Y != 270 || f.W != 192 || f.H != 216 || !f.hasEyes() || int(f.EyeAX) != 998 || int(f.EyeBX) != 1113 {
		t.Errorf("box = %+v", f)
	}
	if _, err := parseFaceBoxes("nonsense", 10, 10); err == nil {
		t.Error("a bad line was accepted")
	}
}

func TestRecordReferenceImage(t *testing.T) {
	made := `{"tool":"loki-reshoot","prompt":"x","inputs":[{"tag":"<Audio 1>","path":"C:/a/song.mp3"},{"tag":"<Picture 1>","path":"C:/a/her.jpg"},{"tag":"<Picture 2>","path":"C:/a/him.jpg"}]}`
	if got := recordReferenceImage(made); got != "C:/a/her.jpg" {
		t.Errorf("reference = %q", got)
	}
	// an upscaled, then face-fixed video still knows the picture it started from
	upscaled := `{"tool":"loki-reshoot","upscale":{"source":"a.mp4","source_record":` + made + `}}`
	fixed := `{"tool":"loki-reshoot","refine_regions":{"source":"a_4k.mp4","source_record":` + upscaled + `}}`
	for _, rec := range []string{upscaled, fixed} {
		if got := recordReferenceImage(rec); got != "C:/a/her.jpg" {
			t.Errorf("reference through later steps = %q", got)
		}
	}
	for _, rec := range []string{"", "not json", `{"inputs":[{"tag":"<Video 1>","path":"C:/a/v.mp4"}]}`, `{"inputs":[{"tag":"<Picture 1>","path":"-"}]}`} {
		if got := recordReferenceImage(rec); got != "" {
			t.Errorf("%q gave reference %q", rec, got)
		}
	}
}

func TestFixFacesParamsAndArgs(t *testing.T) {
	parse := func(fields map[string]string) fixFacesParams {
		return fixFacesParamsFromOptions(ParseOptions(&jobqueue.Job{Arguments: uiFieldsToArgs(fields)}, fixFacesOptions))
	}
	p := parse(nil)
	if p.Target != fixTargetBoth || p.Strength != 0.2 || p.MaxFaces != 4 || p.Model != reshootModelH3 || p.Seed != -1 {
		t.Errorf("defaults = %+v", p)
	}
	p = parse(map[string]string{"target": "EYES", "strength": "3", "maxfaces": "99", "model": "fast", "seed": "9", "reference": "C:/a/her.jpg"})
	if p.Target != fixTargetEyes || p.Strength != 0.6 || p.MaxFaces != 12 || p.Model != reshootModelFast || p.Reference != "C:/a/her.jpg" {
		t.Errorf("clamped = %+v", p)
	}
	got := strings.Join(buildFixFacesArgs(p, "v.mp4", "r.json", "C:/a/her.jpg", "v_faces.mp4"), " ")
	if got != "--refine-regions v.mp4 --regions r.json --region-size 1024 --region-denoise 0.6 -i C:/a/her.jpg --model fast --seed 9 -o v_faces.mp4" {
		t.Errorf("args = %q", got)
	}
	// without a reference the faces are re-drawn from the video alone
	if a := strings.Join(buildFixFacesArgs(p, "v.mp4", "r.json", "", "o.mp4"), " "); strings.Contains(a, " -i ") {
		t.Errorf("args without a reference = %q", a)
	}
	if got := fixFacesOutputName(`C:\v\beach_reshoot_4k.mp4`); got != "beach_reshoot_4k_faces.mp4" {
		t.Errorf("output name = %q", got)
	}
}

// The boxes on the Transform review step: the face pass is its own job after
// the video, and after the upscale when both are ticked.
func TestFixFacesChain(t *testing.T) {
	parse := func(fields map[string]string) reshootParams {
		return reshootParamsFromOptions(ParseOptions(&jobqueue.Job{Arguments: uiFieldsToArgs(fields)}, reshootOptions))
	}
	p := parse(map[string]string{"prompt": "x", "fixfaces": "1", "upscale": "4k"})
	if !p.FixFaces || p.Upscale != "4k" {
		t.Errorf("both boxes = %+v", p)
	}
	if parse(map[string]string{"prompt": "x"}).FixFaces {
		t.Error("the face pass is on by default")
	}
	p.Seed = 1
	if a := strings.Join(buildReshootArgs(p, []string{"a.png"}, nil, nil, "o.mp4", ""), " "); strings.Contains(a, "fixfaces") || strings.Contains(a, "refine") {
		t.Errorf("reshoot args carry the face pass: %q", a)
	}

	q := jobqueue.NewQueue()
	// faces alone: straight after the video, with the picture it was made from
	id, err := queueFixFacesAfter(q, `C:\v\a_reshoot.mp4`, `C:\p\her.jpg`, reshootModelFast, "10Eros.safetensors", false)
	if err != nil {
		t.Fatal(err)
	}
	job := q.GetJob(id)
	fp := fixFacesParamsFromOptions(ParseOptions(job, fixFacesOptions))
	if job.Command != fixFacesCommand || job.Input != `C:\v\a_reshoot.mp4` || fp.Reference != `C:\p\her.jpg` || fp.Model != reshootModelFast || fp.Dit != "10Eros.safetensors" {
		t.Errorf("face job = %+v params %+v", job, fp)
	}
	// both: the upscale job carries the face pass on to its own result
	id, err = queueUpscaleAfter(q, `C:\v\a_reshoot.mp4`, "4k", reshootModelFast, "", false, false, true, `C:\p\her.jpg`)
	if err != nil {
		t.Fatal(err)
	}
	up := upscaleParamsFromOptions(ParseOptions(q.GetJob(id), upscaleOptions))
	if !up.FixFaces || up.FaceReference != `C:\p\her.jpg` || up.Size != "4k" {
		t.Errorf("upscale job params = %+v", up)
	}
	// and the upscale's own engine call knows nothing of it
	up.Seed = 1
	if a := strings.Join(buildUpscaleArgs(up, "in.mp4", "out.mp4", ""), " "); strings.Contains(a, "face") {
		t.Errorf("upscale args carry the face pass: %q", a)
	}
	// "Enhance first" keeps both
	out := enhancedArgs(uiFieldsToArgs(map[string]string{"prompt": "she waves", "upscale": "4k", "fixfaces": "1"}), EnhanceResult{Prompt: "A woman waves."})
	p = parse(nil)
	p = reshootParamsFromOptions(ParseOptions(&jobqueue.Job{Arguments: out}, reshootOptions))
	if !p.FixFaces || p.Upscale != "4k" || p.Prompt != "A woman waves." {
		t.Errorf("after the rewrite: %+v", p)
	}
}

// As a graph node: a video and an optional reference picture in, a video out.
func TestFixFacesNode(t *testing.T) {
	g := Graph{
		Nodes: []GraphNode{
			{ID: "pic", Type: NodeInput, Kind: PortImage, Many: boolPtr(false), Value: `C:\p\her.png`},
			{ID: "words", Type: NodeText, Value: "she waves"},
			taskNode("vid", "reshoot"),
			taskNode("big", upscaleCommand),
			taskNode("faces", fixFacesCommand),
		},
		Edges: []GraphEdge{
			{From: "pic", To: "vid"},
			{From: "words", To: "vid", ToPort: "prompt"},
			{From: "vid", FromPort: "output", To: "big"},
			{From: "big", FromPort: "output", To: "faces"},
			{From: "pic", To: "faces", ToPort: "reference"},
		},
	}
	wts, _, err := CompileGraph(g, RunInputs{})
	if err != nil {
		t.Fatal(err)
	}
	faces := taskByCommand(t, wts, fixFacesCommand)
	if b := bindingTo(t, faces, ""); b.From != taskByCommand(t, wts, upscaleCommand).ID {
		t.Errorf("face pass input = %+v, want the upscaled video", b)
	}
	if b := bindingTo(t, faces, "reference"); b.Value != `C:\p\her.png` {
		t.Errorf("reference = %+v", b)
	}
	if faces.Final != jobqueue.FinalKeep {
		t.Errorf("the last step's result = %q", faces.Final)
	}
	// a video is not a reference picture
	bad := Graph{Nodes: g.Nodes, Edges: []GraphEdge{{From: "vid", FromPort: "output", To: "faces", ToPort: "reference"}}}
	if err := ValidateGraph(bad); err == nil {
		t.Error("a video was wired in as the reference picture")
	}
}

// Opt-in: the real detector on a real video (CPU), printing the plan.
//
//	LOKI_FACES_E2E=<video> go test ./tasks -run FixFacesDetectEndToEnd -v
func TestFixFacesDetectEndToEnd(t *testing.T) {
	video := os.Getenv("LOKI_FACES_E2E")
	if video == "" {
		t.Skip("set LOKI_FACES_E2E to a video file")
	}
	samples, w, h, frames, err := detectVideoFacesONNX(context.Background(), video, func(s string) { t.Log(s) })
	if err != nil {
		t.Fatal(err)
	}
	found := 0
	for _, s := range samples {
		found += len(s.Faces)
	}
	t.Logf("%dx%d, %d frames, %d sampled frames, %d detections", w, h, frames, len(samples), found)
	for _, s := range samples[:min(3, len(samples))] {
		t.Logf("frame %d: %+v", s.Frame, s.Faces)
	}
	regions, notes := planFaceRegions(samples, w, h, frames, fixTargetBoth, 4)
	for _, n := range notes {
		t.Log("note: " + n)
	}
	for _, r := range regions {
		t.Logf("region %+v", r)
	}
	if len(samples) == 0 {
		t.Error("no frames were sampled")
	}
}
