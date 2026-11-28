package tasks

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"unicode"
)

// "Dialogue first" (EnhanceRequest.DialogueFirst): a video prompt's rewrite
// in three passes of the text model instead of one, so the spoken lines get
// its whole attention before anything else is written:
//
//  1. the script: only who says what, sized to the video (writeDialogue);
//  2. the direction: every line's delivery, a visible cue and the pauses,
//     with the words left alone (directDialogue);
//  3. the prompt itself, as always, with the directed script handed over to
//     be used word for word (dialogueBrief in the user message).
//
// It is for H3 video only, and not for a sound track whose own voices are
// the words (there is nothing to write). A video nobody speaks in comes back
// from pass 1 as NONE and is rewritten in the one usual pass.

const (
	dialoguePasses = 3
	// dialogueNone is pass 1's answer for a video without speech.
	dialogueNone = "NONE"
)

// dialogueFirst reports whether the rewrite writes the dialogue first.
func dialogueFirst(req EnhanceRequest) bool {
	if !req.DialogueFirst || req.Model != "h3-video" {
		return false
	}
	for _, r := range req.References {
		if r.Use != "" && r.Use != "motion" && soundSpeaks(r.Use) {
			return false
		}
	}
	return true
}

// dialogueBudget tells the script writer how many words fit, run by run
// ("" when the request says nothing about the video's length).
func dialogueBudget(req EnhanceRequest) string {
	spans := chunkSpans(req.Chunks)
	if len(spans) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\nTiming: natural speech runs about 2.5 words a second, slower when hushed or emotional, and every pause takes time too.\n")
	if len(spans) == 1 {
		fmt.Fprintf(&b, "- The video is %s long: at most about %d spoken words in all. Fewer is fine.\n", secs(spans[0][1]), speechWords(req.Chunks[0], false))
		return b.String()
	}
	fmt.Fprintf(&b, "The video is %s long and is made in %d consecutive segments. Divide the lines over them in story order; a line goes whole into one segment and is never repeated:\n", secs(spans[len(spans)-1][1]), len(spans))
	for i, sp := range spans {
		fmt.Fprintf(&b, "- segment %d (%s to %s): at most about %d spoken words\n", i+1, secs(sp[0]), secs(sp[1]), speechWords(req.Chunks[i], i > 0))
	}
	b.WriteString("Use the time: write enough lines that every segment has someone speaking, each segment filled to somewhere between half and all of its limit.\n")
	return b.String()
}

// dialogueCast names the references for the script writer and the director.
func dialogueCast(req EnhanceRequest) string {
	var b strings.Builder
	for _, r := range req.References {
		if r.Use != "" {
			continue // a track: nobody in it speaks the prompt's lines
		}
		fmt.Fprintf(&b, "- %s (%s)\n", r.Token, r.Kind)
	}
	if b.Len() == 0 {
		return ""
	}
	return "\nThe video is made from these inputs, which the user's text names by these tokens:\n" + b.String()
}

func dialogueScriptSystem(req EnhanceRequest) string {
	var b strings.Builder
	b.WriteString("You are a gifted screenwriter. You write the spoken dialogue of one short video, and nothing else: no description, no stage directions, no camera, no sound.\n\n")
	b.WriteString("The user's text is a brief, not a script. It says who is there, what happens and what the talk is about or has to achieve. Your job is to invent the lines that make that moment worth watching: dialogue with a voice, an edge and something at stake, the kind an audience remembers.\n\n")
	b.WriteString("How to write it:\n")
	b.WriteString("- Do not transcribe the brief. \"She thanks him\" is not \"Thank you\": find what this person, with this history, would really say at this moment, and what they would leave unsaid. Let people talk around the point, deflect, tease, interrupt themselves, answer a question with another one.\n")
	b.WriteString("- Give every speaker their own voice: word choice, rhythm and attitude that could only be theirs. Two people never sound alike.\n")
	b.WriteString("- Prefer the specific and surprising to the generic: a concrete detail, an odd turn of phrase, a line with wit, bite or tenderness. No cliches, no stock phrases, no one announcing their feelings or explaining the plot.\n")
	b.WriteString("- Shape the exchange: it opens on something that pulls the listener in, it turns, and its last line lands (a reversal, a button, a question left hanging).\n")
	b.WriteString("- Spoken language: contractions, fragments, short sentences that are easy to say aloud.\n")
	b.WriteString("- You may add lines, beats and turns the brief does not mention, as long as they serve what it asks for. Everything the brief says must be said or must happen in the talk still does.\n")
	b.WriteString("\nLimits:\n")
	b.WriteString("- Words the user put in quotes, or clearly gave as an exact line, are kept exactly as written, every one of them, in their order. Never reword, shorten or translate them; write around them.\n")
	b.WriteString("- Only the people in the brief speak. Keep to its situation, tone and intent: invent the words, not a different scene.\n")
	b.WriteString("- A video in which the brief has nobody speak has no dialogue.\n")
	b.WriteString("- Write each line in the language the user asks for it in; English when they do not say.\n")
	b.WriteString("- Only the words to be spoken: no ellipses, dashes, parentheses, emotions or sounds such as sighs and laughs.\n")
	b.WriteString(dialogueCast(req))
	if n := len(enhanceImages(req)); n > 0 {
		b.WriteString("\nThe attached pictures show who and what is in the video: use them to tell who would speak and how, never to invent lines.\n")
	}
	b.WriteString(dialogueBudget(req))
	b.WriteString("\nAnswer format, and nothing around it:\n")
	b.WriteString("- one line per spoken line: the speaker as the user names them (a reference token where they use one, else a short label such as the woman), a colon, then the words.\n")
	if len(chunkSpans(req.Chunks)) > 1 {
		b.WriteString("- above each segment's lines a line of its own: Segment 1, Segment 2, ... (every segment, in order, each with its lines under it).\n")
	}
	fmt.Fprintf(&b, "- if nobody speaks in this video, answer with the single word %s.\n", dialogueNone)
	return b.String()
}

func dialogueDirectionSystem(req EnhanceRequest) string {
	var b strings.Builder
	b.WriteString("You are a dialogue director. You are given a video's premise and its finished script. You add the performance to every line, and you never touch the words.\n\n")
	b.WriteString("For every line of the script, in its order:\n")
	b.WriteString("- the delivery: how the emotion sounds (pitch, intonation such as rising, falling, flat or trailing off, pace, volume, and voice texture such as breathy, tight or cracking). One clear delivery per line, never conflicting directions such as excited, whispered and fast. A named emotion alone is weak: say how it is heard.\n")
	b.WriteString("- one visible cue on the speaker's face or body that belongs to that line.\n")
	b.WriteString("- the pauses: where the meaning calls for one (hesitation, a realisation, emphasis, a reaction), split the line there and write the pause between the two parts with its rough length and what is seen during it. Varied lengths, and not after every sentence. Most short lines have none.\n")
	b.WriteString("- what the listeners do while the line is spoken: silent, mouths closed, one small reaction.\n")
	b.WriteString("\nHard rules:\n")
	b.WriteString("- Every spoken word stays exactly as in the script: same words, same order, same language, nothing added, dropped or reworded. A line split by a pause still holds all of its words.\n")
	b.WriteString("- Keep the speakers' labels and, for a video in segments, the Segment headings and which lines are under each.\n")
	b.WriteString("- Directions are in English, short, and describe only what is heard and seen. No camera, no setting, no new action beyond the cue.\n")
	b.WriteString(dialogueCast(req))
	if d := dialogueBudget(req); d != "" {
		b.WriteString(d)
		b.WriteString("Pauses come out of the same time: keep them short where a run's words are near its limit.\n")
	}
	b.WriteString("\nAnswer format, and nothing around it. For each line:\n")
	b.WriteString("SPEAKER [delivery; visible cue]: the words\n")
	b.WriteString("and between the two parts of a split line, or between two lines, where there is a pause:\n")
	b.WriteString("(pause, about 1 s: what is seen)\n")
	b.WriteString("and after a line, when someone listens:\n")
	b.WriteString("(listeners: what they do, silently)\n")
	return b.String()
}

var (
	dialogueSegmentHead = regexp.MustCompile(`(?i)^[#*\s]*segment\s*\d+\b[^\n]*$`)
	dialogueAside       = regexp.MustCompile(`^\s*\(.*\)\s*$`)
	dialogueSpeaker     = regexp.MustCompile(`^\s*[-*]?\s*[^:\n\[]{1,80}?(?:\s*\[[^\]\n]*\])?\s*:\s*(.+)$`)
)

// scriptLines are the spoken texts of a script (pass 1's, or the directed
// one): what follows each speaker's colon, without quotes; headings and
// bracketed asides are not lines.
func scriptLines(script string) []string {
	var out []string
	for _, line := range strings.Split(script, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || dialogueSegmentHead.MatchString(line) || dialogueAside.MatchString(line) {
			continue
		}
		m := dialogueSpeaker.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		if t := strings.TrimSpace(trimQuotes(strings.TrimSpace(m[1]))); t != "" {
			out = append(out, t)
		}
	}
	return out
}

// spokenKey is a text's words alone, for comparing what is spoken: lower
// case, letters and digits only, one space between words.
func spokenKey(s string) string {
	var b strings.Builder
	space := false
	for _, r := range strings.ToLower(s) {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			if space && b.Len() > 0 {
				b.WriteByte(' ')
			}
			space = false
			b.WriteRune(r)
		case r == '\'' || r == '’':
			// (don't = dont: an apostrophe is not a word break)
		default:
			space = true
		}
	}
	return b.String()
}

// changedLines are the script's lines whose words are not all spoken, in
// order, in `spoken` (the words of a later pass). A line split by pauses
// still matches: only the words count.
func changedLines(script []string, spoken string) []string {
	hay := " " + spokenKey(spoken) + " "
	var out []string
	for _, l := range script {
		k := spokenKey(l)
		if k != "" && !strings.Contains(hay, " "+k+" ") {
			out = append(out, l)
		}
	}
	return out
}

// promptSpeech is everything spoken in a prompt: its <d> blocks' words.
func promptSpeech(prompts ...string) string {
	var b strings.Builder
	for _, p := range prompts {
		for _, m := range dialogueBlock.FindAllStringSubmatch(p, -1) {
			b.WriteString(innerTag.ReplaceAllString(dialogueLang.ReplaceAllString(m[1], ""), " "))
			b.WriteByte(' ')
		}
	}
	return b.String()
}

// --- which segment speaks which line ---
//
// The text model is poor at dividing a script over a long video's segments
// (lines dropped, a segment left without any), so the division is the
// server's: the script's lines are laid out over the segments here
// (balanceScript), every later pass is given each segment's lines by name,
// and the finished prompt is checked segment by segment (dialogueProblems),
// with one more try when something is missing.

var dialogueSegmentSplit = regexp.MustCompile(`(?im)^[#*\s]*segment\s*(\d+)\b[^\n]*$`)

// splitScriptSegments cuts a script (or a directed one) at its Segment
// headings into n blocks; text above the first heading, and headings past n,
// go to the nearest segment. A script without headings is all segment 1.
func splitScriptSegments(text string, n int) []string {
	out := make([]string, max(n, 1))
	locs := dialogueSegmentSplit.FindAllStringSubmatchIndex(text, -1)
	if len(locs) == 0 {
		out[0] = strings.TrimSpace(text)
		return out
	}
	add := func(k int, s string) {
		k = min(max(k, 0), len(out)-1)
		if s = strings.TrimSpace(s); s != "" {
			out[k] = strings.TrimSpace(out[k] + "\n" + s)
		}
	}
	add(0, text[:locs[0][0]])
	for i, loc := range locs {
		num := 0
		fmt.Sscanf(text[loc[2]:loc[3]], "%d", &num)
		end := len(text)
		if i+1 < len(locs) {
			end = locs[i+1][0]
		}
		add(num-1, text[loc[1]:end])
	}
	return out
}

// speakerLines are a script block's lines as written ("SPEAKER: words").
func speakerLines(block string) []string {
	var out []string
	for _, line := range strings.Split(block, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || dialogueSegmentHead.MatchString(line) || dialogueAside.MatchString(line) {
			continue
		}
		if dialogueSpeaker.MatchString(line) {
			out = append(out, line)
		}
	}
	return out
}

func lineWords(lines []string) int {
	n := 0
	for _, l := range scriptLines(strings.Join(lines, "\n")) {
		n += len(strings.Fields(l))
	}
	return n
}

// dialogueBudgets are the spoken words each run of the video holds.
func dialogueBudgets(req EnhanceRequest) []int {
	out := make([]int, len(req.Chunks))
	for i, f := range req.Chunks {
		out[i] = speechWords(f, i > 0)
	}
	return out
}

// balanceScript lays the script's lines (in order, none dropped) over the
// segments. The model's own division is kept when every segment speaks and
// none is far over its word budget; otherwise the lines are divided here in
// proportion to the budgets, every segment getting at least one line while
// there are lines enough.
func balanceScript(segs [][]string, budgets []int) (out [][]string, moved bool) {
	n := len(segs)
	var all []string
	ok := true
	for i, s := range segs {
		all = append(all, s...)
		fits := 0
		if i < len(budgets) {
			fits = budgets[i]
		}
		if len(s) == 0 || lineWords(s) > fits+max(3, fits/4) {
			ok = false
		}
	}
	if ok || n < 2 || len(all) == 0 {
		return segs, false
	}
	total := 0
	for _, b := range budgets {
		total += max(b, 1)
	}
	cum := make([]int, len(all)+1)
	for i, l := range all {
		cum[i+1] = cum[i] + max(lineWords([]string{l}), 1)
	}
	out = make([][]string, n)
	start, share := 0, 0
	for k := 0; k < n; k++ {
		if k == n-1 {
			out[k] = all[start:]
			break
		}
		if k < len(budgets) {
			share += max(budgets[k], 1)
		}
		target := float64(cum[len(all)]) * float64(share) / float64(total)
		// the cut after line `end-1`: nearest the target, leaving a line for
		// this segment and one for each segment still to come where possible
		lo, hi := start+1, len(all)-(n-1-k)
		if hi < lo {
			lo, hi = start, max(start, min(len(all), hi)) // fewer lines than segments
			if hi < lo {
				hi = lo
			}
		}
		end, best := lo, -1.0
		for e := lo; e <= hi; e++ {
			d := float64(cum[e]) - target
			if d < 0 {
				d = -d
			}
			if best < 0 || d < best {
				end, best = e, d
			}
		}
		out[k] = all[start:end]
		start = end
	}
	return out, true
}

// joinSegments writes blocks back as one text under Segment headings (no
// headings for a video made in one run).
func joinSegments(blocks []string) string {
	if len(blocks) == 1 {
		return strings.TrimSpace(blocks[0])
	}
	var b strings.Builder
	for i, s := range blocks {
		fmt.Fprintf(&b, "Segment %d\n", i+1)
		if s = strings.TrimSpace(s); s != "" {
			b.WriteString(s + "\n")
		} else {
			b.WriteString("(nobody speaks in this segment)\n")
		}
		b.WriteString("\n")
	}
	return strings.TrimSpace(b.String())
}

// dialogueScript is what passes 1 and 2 hand on: per segment (one for a
// plain video), the spoken lines and their directed text.
type dialogueScript struct {
	Lines    [][]string // the spoken words, a line each
	Directed []string   // the lines with delivery, cues and pauses
}

func (d dialogueScript) all() []string {
	var out []string
	for _, s := range d.Lines {
		out = append(out, s...)
	}
	return out
}

// dialogueBrief hands the directed script to the pass that writes the prompt.
func dialogueBrief(d dialogueScript) string {
	var b strings.Builder
	n := len(d.Lines)
	total := len(d.all())
	fmt.Fprintf(&b, "\n\nThe dialogue of this video is already written and directed, below: %d spoken lines. It is final:\n", total)
	b.WriteString("- Put every spoken line into the prompt word for word, in this order, each inside its own <d> block as the guide shows. Change, add and drop no spoken word, and write no other spoken line.\n")
	b.WriteString("- Give each line the delivery and the visible cue written in its brackets, outside <d> just before it, in the guide's wording.\n")
	b.WriteString("- Where the script has a pause, close the <d> block, write the pause with its length and what is seen, and go on in a new <d> block.\n")
	b.WriteString("- Use the listeners' notes for their silent reactions.\n")
	if n > 1 {
		b.WriteString("- The lines are already divided over the segments. Each segment part must speak exactly the lines listed under its heading: all of them, no line from another segment, none left out. Write every segment part, each with its own summary and detailed_description, and count the lines when you are done.\n")
	}
	b.WriteString("Build the rest of the prompt (who, where, the action, the camera, the sound) around this performance.\n")
	for i, dir := range d.Directed {
		b.WriteString("\n")
		if n > 1 {
			switch k := len(d.Lines[i]); k {
			case 0:
				fmt.Fprintf(&b, "Segment %d: nobody speaks. Fill it with action and silent reactions.\n", i+1)
				continue
			case 1:
				fmt.Fprintf(&b, "Segment %d speaks exactly this 1 line:\n", i+1)
			default:
				fmt.Fprintf(&b, "Segment %d speaks exactly these %d lines:\n", i+1, k)
			}
		}
		b.WriteString(strings.TrimSpace(dir) + "\n")
	}
	return b.String()
}

// dialogueProblems checks a written prompt against the script, segment by
// segment: a segment part that was not written, and every line its segment
// does not speak word for word. missing are those lines.
func dialogueProblems(d dialogueScript, prompt string, segments []string) (problems, missing []string) {
	if len(d.Lines) < 2 {
		missing = changedLines(d.all(), promptSpeech(prompt))
		for _, l := range missing {
			problems = append(problems, fmt.Sprintf("this line is not spoken word for word: %q", l))
		}
		return problems, missing
	}
	for i, lines := range d.Lines {
		part := ""
		if i < len(segments) {
			part = segments[i]
		}
		if strings.TrimSpace(part) == "" {
			problems = append(problems, fmt.Sprintf("segment %d was not written at all", i+1))
			missing = append(missing, lines...)
			continue
		}
		for _, l := range changedLines(lines, promptSpeech(part)) {
			problems = append(problems, fmt.Sprintf("segment %d does not speak this line word for word: %q", i+1, l))
			missing = append(missing, l)
		}
	}
	return problems, missing
}

// dialogueRetry is the note added to the request when the prompt is written
// a second time.
func dialogueRetry(problems []string) string {
	return "\n\nA first attempt at this prompt was rejected because:\n- " + strings.Join(problems, "\n- ") +
		"\nWrite the whole prompt again, complete, with every segment part and every listed line in its own segment."
}

// writeDialogue runs passes 1 and 2. A script without lines means nobody
// speaks: the caller rewrites in one pass.
func writeDialogue(ctx context.Context, req EnhanceRequest, base textRequest, user string, logf func(string)) (dialogueScript, error) {
	var d dialogueScript
	say := func(s string) {
		if logf != nil {
			logf(s)
		}
	}
	sayAll := func(tag, text string) {
		for _, l := range strings.Split(text, "\n") {
			if l = strings.TrimSpace(l); l != "" {
				say(tag + ": " + l)
			}
		}
	}
	segments := max(len(chunkSpans(req.Chunks)), 1)
	say(fmt.Sprintf("pass 1 of %d: writing the dialogue", dialoguePasses))
	script := base
	script.System = dialogueScriptSystem(req)
	script.Prompt = "Write the dialogue for this video.\n\n" + user
	script.MaxTokens = min(500+200*segments, 2000)
	// invention wants a looser hand than the rewrite does
	script.Temperature = 0.95
	answer, err := textFn(ctx, logf, script)
	if err != nil {
		return d, err
	}
	answer = cleanEnhanced(answer)
	if len(scriptLines(answer)) == 0 {
		if !strings.EqualFold(strings.Trim(answer, " .\n"), dialogueNone) {
			say("note: the text model's script had no lines that could be read")
		}
		return d, nil
	}
	raw := make([][]string, segments)
	for i, block := range splitScriptSegments(answer, segments) {
		raw[i] = speakerLines(block)
	}
	raw, moved := balanceScript(raw, dialogueBudgets(req))
	if moved {
		say("note: the lines were divided over the segments again, so every segment speaks and none is overfull")
	}
	blocks := make([]string, segments)
	d.Lines = make([][]string, segments)
	for i, lines := range raw {
		blocks[i] = strings.Join(lines, "\n")
		d.Lines[i] = scriptLines(blocks[i])
	}
	answer = joinSegments(blocks)
	sayAll("script", answer)

	say(fmt.Sprintf("pass 2 of %d: directing the delivery and the pauses", dialoguePasses))
	direct := base
	direct.Images, direct.MaxImageTokens = nil, 0 // the words and the premise are enough
	direct.System = dialogueDirectionSystem(req)
	direct.Prompt = "The premise:\n\n" + user + "\n\nThe script:\n\n" + answer
	direct.MaxTokens = min(900+400*segments, 4000)
	directed, err := textFn(ctx, logf, direct)
	if err != nil {
		return d, err
	}
	// segment by segment: a direction that changed, moved or lost a segment's
	// words is not used, the lines as written go on instead
	d.Directed = make([]string, segments)
	for i, block := range splitScriptSegments(cleanEnhanced(directed), segments) {
		got := scriptLines(block)
		if len(d.Lines[i]) == 0 {
			continue
		}
		if len(changedLines(d.Lines[i], strings.Join(got, " "))) > 0 || lineWords(speakerLines(block)) != lineWords(raw[i]) {
			if segments > 1 {
				say(fmt.Sprintf("note: the direction changed segment %d's words, so its lines go on without it", i+1))
			} else {
				say("note: the direction changed the script's words, so the lines go on without it")
			}
			d.Directed[i] = blocks[i]
			continue
		}
		d.Directed[i] = block
	}
	sayAll("directed", joinSegments(d.Directed))
	say(fmt.Sprintf("pass 3 of %d: writing the prompt", dialoguePasses))
	return d, nil
}
