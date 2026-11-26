package tasks

import (
	"fmt"
	"math"
	"path/filepath"
	"strings"
)

// A reshoot job's motion track (the `motiontrack` option): a video whose
// movement the result performs, from `motionstart` seconds. It is always
// <Video 1>, comes framed on the output's shape (`motionfit`: crop to fill,
// pad to fit, stretch) and gives only its motion: never its sound, and the
// prompt keeps its people, clothes, setting and light out (the role line).
// loki-reshoot's --motion-track slices it like a sound track: frame 0 sees
// motionstart, and each chunk of a long video gets the frames under its own,
// so window after window and chunk after chunk the movement stays in step.
// `motioncamera` also takes its camera move.

var motionFits = []string{"crop", "pad", "stretch"}

// motionTrackArgs is the track's engine arguments.
func motionTrackArgs(p reshootParams) []string {
	if p.MotionTrack == "" {
		return nil
	}
	fit := p.MotionFit
	if fit == "" {
		fit = "crop"
	}
	return []string{"--motion-track", p.MotionTrack + "@" + formatFloatArg(math.Max(0, p.MotionStart)), "--motion-fit", fit}
}

// motionRoleLine is the retention line that tells the model what to take
// from the track: its movement, nothing it shows.
func motionRoleLine(camera bool) string {
	cam := "the camera follows this prompt, not <Video 1>"
	if camera {
		cam = "the camera moves as the camera of <Video 1> does"
	}
	return "<Video 1>: attribute_transfer - only the motion of <Video 1> is used: the subject performs exactly its movements (body, limbs, head, hands and their timing), in step with it all the way through; nothing it shows is kept (not its people, faces, bodies, clothing, setting, light or colours), and " + cam + "."
}

// withRoleLine adds a reference's role line to a prompt: at the end of its
// retention_analysis section when it has one, else after it. A prompt that
// already gives the token a line of its own is left alone.
func withRoleLine(prompt, token, role string) string {
	if strings.TrimSpace(prompt) == "" {
		return prompt
	}
	lines := strings.Split(prompt, "\n")
	for _, l := range lines {
		if t := strings.TrimSpace(l); strings.HasPrefix(t, token+":") || strings.HasPrefix(t, token+" (") {
			return prompt
		}
	}
	for i, l := range lines {
		if !strings.EqualFold(strings.TrimSpace(l), "retention_analysis:") {
			continue
		}
		// the section runs to the next header (a line ending in a colon) or a blank line after its entries
		end := i + 1
		for end < len(lines) {
			t := strings.TrimSpace(lines[end])
			if t == "" || (strings.HasSuffix(t, ":") && !strings.Contains(t, " ")) {
				break
			}
			end++
		}
		out := append(append(append([]string{}, lines[:end]...), role), lines[end:]...)
		return strings.Join(out, "\n")
	}
	return strings.TrimRight(prompt, "\n") + "\n\n" + role
}

// applyMotionTrack readies p's track: an absolute path, a known fit, and its
// role line in the prompt and every chunk's prompt. ok is false when the file
// is missing.
func applyMotionTrack(p *reshootParams) (ok bool) {
	if p.MotionTrack == "" {
		return true
	}
	p.MotionTrack = absPath(p.MotionTrack)
	if !fileExists(p.MotionTrack) {
		return false
	}
	known := false
	for _, f := range motionFits {
		known = known || p.MotionFit == f
	}
	if !known {
		p.MotionFit = "crop"
	}
	role := motionRoleLine(p.MotionCamera)
	p.Prompt = withRoleLine(p.Prompt, "<Video 1>", role)
	for i, cp := range p.ChunkPrompts {
		p.ChunkPrompts[i] = withRoleLine(cp, "<Video 1>", role)
	}
	return true
}

// motionTrackNote is the job log's line about the track.
func motionTrackNote(p reshootParams) string {
	cam := ""
	if p.MotionCamera {
		cam = " and its camera move"
	}
	return fmt.Sprintf("motion track %s from %.2f s: its motion%s only (%s to the output's shape)", filepath.Base(p.MotionTrack), p.MotionStart, cam, p.MotionFit)
}

// motionGuidance tells the rewrite how to write for a motion track: the video
// model sees its movement and copies it, so the prompt anchors to it and
// borrows nothing visual from it.
func motionGuidance(r EnhanceReference) string {
	t := r.Token
	return fmt.Sprintf("\nWriting for the motion track %s: the video model copies its movement by itself; neither you nor it uses anything it shows.\n"+
		"- Anchor to it in plain words: the subject performs the movements of %s, in step with it, and say what kind of movement it is only where the user says so. Do not invent the moves or their timing.\n"+
		"- Never describe or borrow anything visual from %s (people, faces, bodies, clothing, setting, light, colours, props): everything seen comes from the picture references and the user's words.\n"+
		"- Keep the subject's whole body in frame when the movement needs it, and keep the camera calm unless the user asks otherwise.\n", t, t, t)
}
