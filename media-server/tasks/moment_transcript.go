package tasks

import (
	"context"
	"errors"
	"fmt"
	"html"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/stevecastle/shrike/media"
)

// Faster-Whisper stores the original WebVTT in media.transcript and writes a
// .vtt sidecar. Support short VTT clocks and SubRip comma fractions as well.
// Limit hours to three digits so pathological timestamps never reach the player.
var cueClock = regexp.MustCompile(`^(?:([0-9]{1,3}):)?([0-5]?[0-9]):([0-5][0-9])(?:[.,]([0-9]{1,3}))?$`)
var cueMarkup = regexp.MustCompile(`(?i)</?(?:b|i|u|c|v|lang|ruby|rt|font)(?:[.\s][^>]*)?>|<[0-9:.,]+>`)

func cueMillis(clock string) (int64, bool) {
	parts := cueClock.FindStringSubmatch(clock)
	if parts == nil {
		return 0, false
	}
	// All components are bounded digits. An omitted component means zero.
	h, _ := strconv.Atoi(parts[1])
	m, _ := strconv.Atoi(parts[2])
	s, _ := strconv.Atoi(parts[3])
	fraction, _ := strconv.Atoi((parts[4] + "000")[:3])
	return int64(h*3600+m*60+s)*1000 + int64(fraction), true
}

// Retain one phrase per cue so a match opens at the actual start of speech.
// Plain OCR text, identifiers, notes and malformed timing blocks have no
// playback position and must not produce a fake hit at zero.
func parseTranscript(text string) []media.TranscriptMoment {
	text = strings.TrimPrefix(text, "\ufeff")
	text = strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n")
	var cues []media.TranscriptMoment
	var start, end int64
	var body strings.Builder
	skip := false
	finish := func() {
		if end > start && body.Len() > 0 {
			phrase := html.UnescapeString(cueMarkup.ReplaceAllString(body.String(), ""))
			phrase = strings.Join(strings.Fields(phrase), " ")
			if phrase != "" {
				// Bad sidecars sometimes leave the last subtitle open for hours.
				// Bound the interval used for temporal overlap and rank fusion.
				cues = append(cues, media.TranscriptMoment{StartMS: start, EndMS: min(end, start+60_000), Text: phrase})
			}
		}
		start, end = 0, 0
		body.Reset()
	}
	for line := range strings.Lines(text) {
		line = strings.TrimSpace(line)
		if line == "" {
			finish()
			skip = false
			continue
		}
		if skip {
			continue
		}
		if end == 0 && (line == "NOTE" || strings.HasPrefix(line, "NOTE ") || strings.HasPrefix(line, "NOTE\t") || line == "STYLE" || line == "REGION") {
			skip = true
			continue
		}
		if a, b, ok := strings.Cut(line, "-->"); ok {
			finish()
			fields := strings.Fields(b) // optional positioning settings after the end
			if len(fields) == 0 {
				continue
			}
			lo, validLo := cueMillis(strings.TrimSpace(a))
			hi, validHi := cueMillis(fields[0])
			if validLo && validHi && hi > lo {
				start, end = lo, hi
			}
			continue
		}
		if end > 0 {
			body.WriteString(line)
			body.WriteByte(' ')
		}
	}
	finish()
	// Multiple speakers can start together. The library identifies a result
	// by path and time, so keep both lines under a single timestamp.
	sort.SliceStable(cues, func(i, j int) bool { return cues[i].StartMS < cues[j].StartMS })
	out := cues[:0]
	for len(cues) > 0 {
		cue := cues[0]
		cues = cues[1:]
		if len(cues) > 0 && cues[0].StartMS == cue.StartMS {
			lines := []string{cue.Text}
			seen := map[string]bool{cue.Text: true}
			for len(cues) > 0 && cues[0].StartMS == cue.StartMS {
				next := cues[0]
				cues = cues[1:]
				cue.EndMS = max(cue.EndMS, next.EndMS)
				if !seen[next.Text] {
					lines = append(lines, next.Text)
					seen[next.Text] = true
				}
			}
			cue.Text = strings.Join(lines, " ")
		}
		out = append(out, cue)
	}
	return out
}

func embedTranscript(ctx context.Context, text string) ([]media.TranscriptMoment, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	cues := parseTranscript(text)
	if len(cues) == 0 {
		return nil, nil
	}
	encoder, err := NewMomentEncoder(ctx, MomentMotionModel, true)
	if err != nil {
		return nil, err
	}
	defer encoder.Close()
	for i := range cues {
		cues[i].Vector, err = encoder.Text(cues[i].Text)
		if err != nil {
			return nil, fmt.Errorf("encode transcript at %d ms: %w", cues[i].StartMS, err)
		}
	}
	return cues, nil
}

func embedTranscriptQuery(ctx context.Context, terms []QueryTerm) ([]float32, error) {
	if len(terms) == 0 {
		return nil, errors.New("enter text to search the transcript")
	}
	for _, term := range terms {
		if term.Kind != "text" || strings.TrimSpace(term.Value) == "" {
			return nil, errors.New("transcript search accepts text only")
		}
	}
	encoder, err := NewMomentEncoder(ctx, MomentMotionModel, false)
	if err != nil {
		return nil, err
	}
	defer encoder.Close()
	return (MomentQuery{Terms: terms}).encode(ctx, encoder, false)
}
