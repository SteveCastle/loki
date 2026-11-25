package tasks

import (
	"fmt"
	"math"
	"regexp"
	"strings"
)

// Spoken-line timing for MiniMax H3 prompts (the guide's "Speech and
// delivery"; numbers from community testing, see the guide's sources): about
// 2.5 words a second, the first line about 1 s in, about 1 s after the last
// one for the reaction. A later chunk of a long video re-makes the previous
// chunk's last frames first (enhanceContextFrames), and a line started in them
// comes out as gibberish, so its speech starts a little after them.
const (
	speechWordsPerSecond = 2.5
	speechLeadIn         = 1.0
	speechSettle         = 1.0
	speechAfterContext   = 0.6
)

// speechWords is how many spoken words fit one run of `frames` frames: the
// first run of a video, or (continuation) a later chunk of a long one.
func speechWords(frames int, continuation bool) int {
	lead := speechLeadIn
	if continuation {
		lead = float64(enhanceContextFrames)/24 + speechAfterContext
	}
	return max(0, int(math.Floor(speechWordsPerSecond*(float64(frames)/24-lead-speechSettle))))
}

// speechBudgetLines tells the text model how much dialogue each run holds;
// "" for a request that says nothing about the video's length.
func speechBudgetLines(req EnhanceRequest) string {
	if req.Model != "h3-video" || len(chunkSpans(req.Chunks)) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\nDialogue timing: if the video has spoken lines, count their words (inside <d> only) against these limits. Fewer words are fine; hushed or emotional delivery and every pause take some of the time.\n")
	if len(req.Chunks) == 1 {
		fmt.Fprintf(&b, "- this %s video: at most about %d spoken words in all, the first line starting about 1 s in.\n", secs(float64(req.Chunks[0])/24), speechWords(req.Chunks[0], false))
		b.WriteString("When the user's dialogue does not fit, keep their exact words and shorten nothing they quoted, but spend no time on extra lines of your own; when they only describe what is said, write lines that fit.\n")
		return b.String()
	}
	for i, f := range req.Chunks {
		if i == 0 {
			fmt.Fprintf(&b, "- segment 1: at most about %d spoken words, the first line starting about 1 s in.\n", speechWords(f, false))
		} else {
			fmt.Fprintf(&b, "- segment %d: at most about %d spoken words. Its first %s re-make the end of segment %d, so its first line starts no earlier than %s into the segment, or %s when someone else speaks than at the end of segment %d.\n",
				i+1, speechWords(f, true), secs(float64(enhanceContextFrames)/24), i, secs(float64(enhanceContextFrames)/24+speechAfterContext), secs(float64(enhanceContextFrames)/24+speechAfterContext+0.5), i)
		}
	}
	b.WriteString("Place the dialogue so each segment's lines fit its limit: a line that would overflow goes whole to the next segment. Keep the user's exact quoted words; when they only describe what is said, write lines that fit.\n")
	return b.String()
}

var (
	dialogueBlock = regexp.MustCompile(`(?s)<d>(.*?)</d>`)
	dialogueLang  = regexp.MustCompile(`^\s*\[[^\]]*\]`)
	innerTag      = regexp.MustCompile(`<[^>]*>`)
)

// spokenWords counts the words inside a prompt's <d> blocks.
func spokenWords(prompt string) int {
	n := 0
	for _, m := range dialogueBlock.FindAllStringSubmatch(prompt, -1) {
		n += len(strings.Fields(innerTag.ReplaceAllString(dialogueLang.ReplaceAllString(m[1], ""), " ")))
	}
	return n
}

// speechOverruns lists the runs whose dialogue is well past what they hold
// (a rewrite the user should shorten before spending GPU time on it).
func speechOverruns(req EnhanceRequest, out EnhanceResult) []string {
	if req.Model != "h3-video" || len(chunkSpans(req.Chunks)) == 0 {
		return nil
	}
	over := func(words, fits int) bool { return words > fits+max(2, fits/5) }
	if len(req.Chunks) == 1 {
		if w, fits := spokenWords(out.Prompt), speechWords(req.Chunks[0], false); over(w, fits) {
			return []string{fmt.Sprintf("the dialogue has %d words, about %d fit %s", w, fits, secs(float64(req.Chunks[0])/24))}
		}
		return nil
	}
	var notes []string
	for i, sg := range out.Segments {
		if i >= len(req.Chunks) {
			break
		}
		if w, fits := spokenWords(sg), speechWords(req.Chunks[i], i > 0); over(w, fits) {
			notes = append(notes, fmt.Sprintf("chunk %d's dialogue has %d words, about %d fit", i+1, w, fits))
		}
	}
	return notes
}
