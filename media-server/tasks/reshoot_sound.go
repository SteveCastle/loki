package tasks

import (
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/platform"
)

// A reshoot job's sound track (the `soundtrack` option): one audio file, or a
// video's soundtrack, that drives the generated video's sound from
// `soundstart` seconds. It is always <Audio 1> (the clips' own soundtracks are
// left out, so the numbering is the caller's), and how the model uses it is
// `sounduse`:
//
//	soundtrack  its music, voices and sounds are the video's, in sync
//	music       its music is the score, in sync; voices and sounds are new
//	dialogue    its speech is the dialogue, lip-synced; music and sounds are new
//	voice       its voice timbre and delivery only: new words, not in sync
//
// The synced uses run it as loki-reshoot's --audio-track (frame 0 hears
// soundstart; each chunk of a long video gets the part under its own frames);
// voice is a plain --ref-audio window of the video's length (up to 30 s).
const (
	soundUseSoundtrack = "soundtrack"
	soundUseMusic      = "music"
	soundUseDialogue   = "dialogue"
	soundUseVoice      = "voice"
)

var soundUses = []string{soundUseSoundtrack, soundUseMusic, soundUseDialogue, soundUseVoice}

// soundSynced reports whether a use lays the track on the video's timeline.
func soundSynced(use string) bool { return use != soundUseVoice }

// reshootSeconds is how long loki-reshoot makes a `duration`-second video:
// the frame count snapped up to 17k+5 at 24 fps.
func reshootSeconds(duration float64) float64 {
	n := max(5, int(math.Round(duration*24)))
	for n%17 != 5 {
		n++
	}
	return float64(n) / 24
}

// soundTrackArgs is the track's engine arguments.
func soundTrackArgs(p reshootParams) []string {
	if p.SoundTrack == "" {
		return nil
	}
	start := formatFloatArg(math.Max(0, p.SoundStart))
	if soundSynced(p.SoundUse) {
		return []string{"--audio-track", p.SoundTrack + "@" + start}
	}
	return []string{"-a", p.SoundTrack + "@" + start + "," + formatFloatArg(math.Min(reshootSeconds(p.Duration), 30))}
}

// soundRoleLine is the retention line that tells the model what to take from
// the track (the H3 guide's markers), for prompts that do not say it already.
func soundRoleLine(use string) string {
	switch use {
	case soundUseMusic:
		return "<Audio 1>: partially_copy - the music of <Audio 1> is the video's music, playing in sync with the picture: every movement and cut lands on its beat; voices and other sounds are new."
	case soundUseDialogue:
		return "<Audio 1>: partially_copy - the speech in <Audio 1> is the video's dialogue, in sync with the picture: whoever speaks on screen says its words with matching lip movements, only while its voice is heard; music and other sounds are new."
	case soundUseVoice:
		return "<Audio 1>: reference - the speaker's voice timbre and delivery follow <Audio 1> without copying it; the words are new."
	default:
		return "<Audio 1>: fully_copy - the video's soundtrack is <Audio 1>: its music, voices and sounds play in sync with the picture, every movement lands on its beat, and whoever sings or speaks it on screen moves their lips with its voice, only while that voice is heard."
	}
}

// soundSpeaks reports whether a use takes its voices from the track (the
// words are the track's, not the prompt's).
func soundSpeaks(use string) bool { return use == soundUseSoundtrack || use == soundUseDialogue }

// soundTrackGuidance tells the rewrite how to write for a synced track: the
// video model hears it and does the syncing, so the prompt anchors movement
// and mouths to <Audio 1> and never times the music itself (community
// practice: tempo as a reference, explicit mouth rules instead of lyrics).
func soundTrackGuidance(r EnhanceReference) string {
	if !soundSynced(r.Use) {
		return ""
	}
	t := r.Token
	var b strings.Builder
	fmt.Fprintf(&b, "\nWriting for the sound track %s: the video model hears it and syncs the picture to it by itself, so the prompt only anchors to it.\n", t)
	if r.Tempo > 0 {
		fmt.Fprintf(&b, "- %s runs at about %.0f BPM (a beat every %.2f s). Pick moves of that pace and feel, and keep its energy all the way through.\n", t, r.Tempo, 60/r.Tempo)
	}
	fmt.Fprintf(&b, "- Anchor movement to it in plain words: dancing or moving on the beat of %s, each step, hit, sway or hip move landing on the beat. Describe the moves, never their timing: no beat counts, timestamps for musical events or claims about what the music does (no drops, fades, builds or tempo changes of your own).\n", t)
	if r.Use == soundUseMusic {
		b.WriteString("- Its voices are not used: nobody lip-syncs to it.\n")
		return b.String()
	}
	fmt.Fprintf(&b, "- Decide whether someone on screen performs its voice. If so, say it plainly (\"<Subject 1> sings the vocals of %s\" or \"speaks its words\"), keep their face visible in close or medium framing while they do, and give the mouth rules: the lips move only while a voice is heard in %s, matching its phrases, syllables and breaths; a held note keeps one open vowel shape; between lines the lips close or relax. Do not write its words in <d> blocks: they come from the track.\n", t, t)
	b.WriteString("- If nobody on screen performs it, write that their lips stay closed and the voice is off-screen. Never write half-measures such as \"lips parting as if singing along\".\n")
	return b.String()
}

// withSoundRole adds the track's role line to a prompt: at the end of its
// retention_analysis section when it has one, else after it. A prompt that
// already gives <Audio 1> a line of its own is left alone.
func withSoundRole(prompt, use string) string {
	if strings.TrimSpace(prompt) == "" {
		return prompt
	}
	lines := strings.Split(prompt, "\n")
	for _, l := range lines {
		if strings.HasPrefix(strings.TrimSpace(l), "<Audio 1>:") || strings.HasPrefix(strings.TrimSpace(l), "<Audio 1> (") {
			return prompt
		}
	}
	role := soundRoleLine(use)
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

// applySoundTrack readies p's track: an absolute path, a known use, and its
// role line in the prompt and every chunk's prompt. ok is false when the file
// is missing.
func applySoundTrack(p *reshootParams) (ok bool) {
	if p.SoundTrack == "" {
		return true
	}
	p.SoundTrack = absPath(p.SoundTrack)
	if !fileExists(p.SoundTrack) {
		return false
	}
	known := false
	for _, u := range soundUses {
		known = known || p.SoundUse == u
	}
	if !known {
		p.SoundUse = soundUseSoundtrack
	}
	p.Prompt = withSoundRole(p.Prompt, p.SoundUse)
	for i, cp := range p.ChunkPrompts {
		p.ChunkPrompts[i] = withSoundRole(cp, p.SoundUse)
	}
	return true
}

// keepTrackSoundArgs are the ffmpeg arguments that put the track's own sound
// under a result instead of the generated one: exactly the window the video
// was made for (frames/24 s from soundstart), so results made window after
// window join end to end into the original track. The picture is copied and
// the generation record (the comment tag) kept.
func keepTrackSoundArgs(p reshootParams, video, out string) []string {
	return []string{
		"-v", "error", "-nostdin", "-y",
		"-i", video,
		"-ss", strconv.FormatFloat(p.SoundStart, 'f', -1, 64), "-t", strconv.FormatFloat(reshootSeconds(p.Duration), 'f', -1, 64), "-i", p.SoundTrack,
		"-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "0",
		"-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
		// silence past the end of the track keeps the sound as long as the picture
		"-af", "apad", "-t", strconv.FormatFloat(reshootSeconds(p.Duration), 'f', -1, 64),
		"-movflags", "+faststart", out,
	}
}

// keepTrackSound replaces the generated sound of `video` with the track's
// own (keepTrackSoundArgs), in place.
func keepTrackSound(ctx context.Context, p reshootParams, video string) error {
	ffmpeg := toolPath("ffmpeg")
	if ffmpeg == "" {
		return fmt.Errorf("ffmpeg is not installed")
	}
	tmp := strings.TrimSuffix(video, filepath.Ext(video)) + ".tracksound" + filepath.Ext(video)
	cmd := exec.CommandContext(ctx, ffmpeg, keepTrackSoundArgs(p, video, tmp)...)
	platform.HideSubprocessWindow(cmd)
	if out, err := cmd.CombinedOutput(); err != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("%v: %s", err, strings.TrimSpace(string(out)))
	}
	return os.Rename(tmp, video)
}

// toolPath is a bundled tool, else one on PATH, else "".
func toolPath(name string) string {
	if p := deps.BundledOrEmpty(name); p != "" {
		return p
	}
	p, _ := exec.LookPath(name)
	return p
}

// soundTrackNote is the job log's line about the track.
func soundTrackNote(p reshootParams) string {
	what := map[string]string{
		soundUseSoundtrack: "the whole soundtrack, in sync",
		soundUseMusic:      "its music, in sync",
		soundUseDialogue:   "its dialogue, lip-synced",
		soundUseVoice:      "its voice only",
	}[p.SoundUse]
	return fmt.Sprintf("sound track %s from %.2f s: %s", filepath.Base(p.SoundTrack), p.SoundStart, what)
}
