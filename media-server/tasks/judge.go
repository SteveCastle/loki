package tasks

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/mediaext"
)

// --- judge (a workflow graph's quality gate) ---
//
// The text model looks at what the node before it made and judges it against
// a written criterion. A result that passes goes on to the next nodes. One
// that fails sends the work back: the job that made it is queued again with
// another seed, followed by a new judge, and everything that was waiting for
// this judge now waits for that one (jobqueue.Requeue). After `attempts`
// tries the judge either stops the workflow there or lets the last result
// through, as its On Fail setting says.
//
// What a retry changes about the producer is decided in one place,
// retryArguments: today a new seed; the judge's reason is handed to it too,
// for a later version that adjusts the prompt or settings.

const judgeCommand = "judge"

const (
	judgeFailStop = "stop"
	judgeFailPass = "pass"
	judgeAll      = "all"
	judgeAny      = "any"
	// judgeVideoFrames is how many frames of a video the model is shown.
	judgeVideoFrames = 3
	// RetriedAs is the output value a job carries when its work was queued
	// again: the id of the job that replaced it (the editor follows it).
	RetriedAs = "retried_as"
)

var judgeOptions = []TaskOption{
	{Name: "criteria", Label: "Criteria", Type: "string", Required: true, Default: "", Description: "What the result must be to pass, in plain words: \"both hands have five fingers\", \"the face is sharp and looks at the camera\", \"no text or watermark\""},
	{Name: "attempts", Label: "Most Tries", Type: "number", Default: 3.0, Description: "How many results are made at most (1-10). After a failed one the node before this is run again with another seed"},
	{Name: "onfail", Label: "On Fail", Type: "enum", Choices: []string{judgeFailStop, judgeFailPass}, Default: judgeFailStop, Description: "When the last try fails too: stop = the workflow ends here with an error; pass = the last result goes on anyway"},
	{Name: "require", Label: "Of Several", Type: "enum", Choices: []string{judgeAll, judgeAny}, Default: judgeAll, Description: "When the node before made several files: all = every one must pass; any = one is enough, and only the ones that pass go on"},
	// which try this is; set by the judge itself when it queues the next one
	{Name: "attempt", Label: "Try", Type: "number", Default: 1.0, Description: "Internal: the number of this try"},
}

var judgeIO = taskIO(CatOther,
	ins(filesIn(PortMedia, "result", PortImage, PortVideo), textIn("criteria", "criteria")),
	outEach(PortMedia, "passed"),
	textOut("verdict", "verdict"),
	textOut("reason", "reason"))

type judgeParams struct {
	Criteria string
	Attempts int
	OnFail   string
	Require  string
	Attempt  int
}

func judgeParamsFromOptions(opts map[string]any) judgeParams {
	p := judgeParams{
		Criteria: strings.TrimSpace(optString(opts, "criteria")),
		Attempts: int(optFloat(opts, "attempts")),
		OnFail:   strings.ToLower(strings.TrimSpace(optString(opts, "onfail"))),
		Require:  strings.ToLower(strings.TrimSpace(optString(opts, "require"))),
		Attempt:  int(optFloat(opts, "attempt")),
	}
	if p.Attempts <= 0 {
		p.Attempts = 3
	}
	p.Attempts = clampInt(p.Attempts, 1, 10)
	if p.OnFail != judgeFailPass {
		p.OnFail = judgeFailStop
	}
	if p.Require != judgeAny {
		p.Require = judgeAll
	}
	if p.Attempt < 1 {
		p.Attempt = 1
	}
	return p
}

const judgeSystem = `You are a strict quality reviewer for generated pictures and videos. You are shown one result (a picture, or a few frames of a video in order) and one criterion. Decide whether the result meets the criterion, judging only what you can see.

Answer in exactly this form and nothing else:
PASS or FAIL
One sentence saying what you saw that decides it.`

// judgeVerdict reads the model's answer: pass or fail, and its reason. An
// answer that says neither is a fail (the result was not confirmed).
func judgeVerdict(answer string) (pass bool, reason string) {
	text := strings.TrimSpace(answer)
	upper := strings.ToUpper(text)
	iPass, ePass := wordIndex(upper, "PASS")
	iFail, eFail := wordIndex(upper, "FAIL")
	switch {
	case iPass < 0 && iFail < 0:
		return false, "the reviewer gave no verdict: " + firstLine(text)
	case iFail < 0 || (iPass >= 0 && iPass < iFail):
		pass = true
	}
	// the reason is what follows the verdict word
	at, end := iFail, eFail
	if pass {
		at, end = iPass, ePass
	}
	reason = strings.TrimSpace(strings.TrimLeft(text[end:], " \t\r\n.:,-*"))
	if reason == "" {
		reason = strings.TrimSpace(text[:at])
	}
	return pass, firstLine(reason)
}

// wordIndex finds word in s as a whole word (so "PASSAGE" is no verdict),
// returning where it starts and ends (-1 when it is not there).
func wordIndex(s, word string) (int, int) {
	letter := func(b byte) bool { return b >= 'A' && b <= 'Z' }
	for from := 0; ; {
		i := strings.Index(s[from:], word)
		if i < 0 {
			return -1, -1
		}
		i += from
		end := i + len(word)
		// (PASSED / FAILED / FAILS count: the verdict in running text)
		for _, suffix := range []string{"ED", "S"} {
			if strings.HasPrefix(s[end:], suffix) {
				end += len(suffix)
				break
			}
		}
		if (i == 0 || !letter(s[i-1])) && (end >= len(s) || !letter(s[end])) {
			return i, end
		}
		from = i + len(word)
	}
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexAny(s, "\r\n"); i >= 0 {
		s = strings.TrimSpace(s[:i])
	}
	return s
}

// judgeImages is what the model is shown of one result: a picture itself, or
// judgeVideoFrames frames of a video (near its start, middle and end). The
// second value lists temp files to remove afterwards.
var judgeImages = func(ctx context.Context, path string) (images, cleanup []string, err error) {
	if !mediaext.IsVideo(path) {
		p, tmp, err := visionImage(ctx, path)
		return []string{p}, tmp, err
	}
	dur := probeVideoDuration(ctx, path)
	for i := 0; i < judgeVideoFrames; i++ {
		at := dur * (float64(i) + 0.5) / judgeVideoFrames
		frame, ferr := sampleVideoFrame(ctx, path, at)
		if ferr != nil {
			if len(images) > 0 {
				break // a short clip: what was read is enough
			}
			return nil, cleanup, fmt.Errorf("extracting a frame: %w", ferr)
		}
		cleanup = append(cleanup, filepath.Dir(frame))
		p, tmp, verr := visionImage(ctx, frame)
		cleanup = append(cleanup, tmp...)
		if verr != nil {
			return nil, cleanup, verr
		}
		images = append(images, p)
		if dur <= 0 {
			break
		}
	}
	return images, cleanup, nil
}

// judgeOne asks the text model about one result.
func judgeOne(ctx context.Context, logf func(string), path, criteria string, seed uint64) (bool, string, error) {
	images, cleanup, err := judgeImages(ctx, path)
	defer func() {
		for _, p := range cleanup {
			_ = os.RemoveAll(p)
		}
	}()
	if err != nil {
		return false, "", err
	}
	what := "picture"
	if mediaext.IsVideo(path) {
		what = fmt.Sprintf("video (%d frames of it, in order)", len(images))
	}
	req := textRequest{
		System:      judgeSystem,
		Prompt:      fmt.Sprintf("The result is a %s.\n\nCriterion: %s\n\nDoes the result meet the criterion?", what, criteria),
		Images:      images,
		MaxTokens:   160,
		Temperature: 0.2,
		NoRepeat:    true,
		Seed:        seed,
	}
	if n := len(images); n > 1 {
		req.MaxImageTokens = max(384, min(1024, 4096/n))
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	answer, err := textFn(ctx, logf, req)
	if err != nil {
		return false, "", err
	}
	pass, reason := judgeVerdict(answer)
	return pass, reason, nil
}

// retryArguments is what the job that made a rejected result runs with on its
// next try: its own arguments, changed so the result comes out different.
// Today that is the seed: a random seed stays random, a fixed one moves on by
// one per try (so a fixed-seed workflow still repeats exactly). reason is
// the judge's objection, for changes to the prompt or settings later on.
func retryArguments(command string, args []string, attempt int, reason string) []string {
	_ = reason
	t, ok := GetTask(command)
	if !ok {
		return args
	}
	hasSeed := false
	for _, o := range t.Options {
		hasSeed = hasSeed || o.Name == "seed"
	}
	if !hasSeed {
		return args
	}
	out := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		a := args[i]
		value, inline := "", false
		switch {
		case strings.HasPrefix(a, "--seed="):
			value, inline = strings.TrimPrefix(a, "--seed="), true
		case a == "--seed" && i+1 < len(args):
			value = args[i+1]
			i++
		default:
			out = append(out, a)
			continue
		}
		if n, err := strconv.ParseInt(strings.TrimSpace(value), 10, 64); err == nil && n >= 0 {
			value = strconv.FormatInt(n+1, 10)
		}
		if inline {
			out = append(out, "--seed="+value)
		} else {
			out = append(out, "--seed", value)
		}
	}
	return out
}

// judgeProducer is the job whose result this judge reads: the job its input
// is bound to in a graph, else (chained the old way) its one dependency.
func judgeProducer(j *jobqueue.Job) string {
	for _, b := range j.Bindings {
		if b.To == "" && b.From != "" {
			return b.From
		}
	}
	if len(j.Dependencies) == 1 {
		return j.Dependencies[0]
	}
	return ""
}

// nextJudgeArgs is the judge's own arguments for the next try.
func nextJudgeArgs(args []string, attempt int) []string {
	return withArg(stripOption(args, "attempt"), "--attempt", strconv.Itoa(attempt))
}

// stripOption drops --name and --name=value (and a separate value) from args.
func stripOption(args []string, name string) []string {
	out := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		switch {
		case strings.HasPrefix(args[i], "--"+name+"="):
		case args[i] == "--"+name:
			if i+1 < len(args) && !strings.HasPrefix(args[i+1], "--") {
				i++
			}
		default:
			out = append(out, args[i])
		}
	}
	return out
}

func judgeTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	const tag = "judge"
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	logf := func(s string) { q.PushJobStdout(j.ID, tag+": "+s) }
	fail := func(err error) error {
		logf(err.Error())
		q.ErrorJob(j.ID)
		return err
	}
	p := judgeParamsFromOptions(ParseOptions(j, judgeOptions))
	if p.Criteria == "" {
		return fail(fmt.Errorf("needs a criterion to judge by"))
	}
	res, rerr := resolveJobItemsRaw(j, q)
	if rerr != nil {
		return fail(fmt.Errorf("failed to resolve input: %w", rerr))
	}
	var files []string
	for _, f := range existingFiles(res.Paths, logf) {
		if mediaext.IsImage(f) || mediaext.IsVideo(f) {
			files = append(files, f)
		} else {
			logf("skipping " + filepath.Base(f) + " (not a picture or a video)")
		}
	}
	producer := judgeProducer(j)
	if len(files) == 0 {
		// nothing came out of the node before: that is a failed try too
		logf("there is no result to judge")
	}
	logf(fmt.Sprintf("try %d of %d: %q", p.Attempt, p.Attempts, p.Criteria))
	_ = q.SetJobProgress(j.ID, 0, max(1, len(files)))

	seed, _ := resolveSeed(-1)
	var passed, rejected []string
	var reasons []string
	for i, f := range files {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		ok, reason, err := judgeOne(ctx, func(string) {}, f, p.Criteria, uint64(seed)+uint64(i)+1)
		if err != nil {
			if j.Ctx != nil && j.Ctx.Err() != nil {
				return err
			}
			return fail(fmt.Errorf("judging %s: %w", filepath.Base(f), err))
		}
		verdict := "FAIL"
		if ok {
			verdict = "PASS"
			passed = append(passed, f)
		} else {
			rejected = append(rejected, f)
		}
		logf(fmt.Sprintf("%s: %s. %s", filepath.Base(f), verdict, reason))
		reasons = append(reasons, reason)
		_ = q.SetJobProgress(j.ID, i+1, len(files))
	}
	ok := len(files) > 0 && len(rejected) == 0
	if p.Require == judgeAny {
		ok = len(passed) > 0
	}
	reason := strings.Join(reasons, " | ")
	_ = q.SetOutputValue(j.ID, "reason", reason)

	finish := func(verdict string, out []string) error {
		_ = q.SetOutputValue(j.ID, "verdict", verdict)
		terminal := q.OutputIsFinal(j.ID)
		var created []string
		for _, f := range out {
			final := f
			if terminal {
				// the result this workflow ends with leaves the temp folder
				// it was made in and joins the library
				if kept, err := keepJudged(q, f); err != nil {
					logf("could not keep " + filepath.Base(f) + ": " + err.Error())
				} else if kept != f {
					final = kept
					created = append(created, kept)
				}
			}
			q.RegisterOutputFile(j.ID, final, f)
		}
		broadcastMediaCreated(j.ID, created)
		q.CompleteJob(j.ID)
		return nil
	}

	if ok {
		if p.Require == judgeAny && len(rejected) > 0 {
			logf(fmt.Sprintf("passed: %d of %d go on", len(passed), len(files)))
		} else {
			logf("passed")
		}
		return finish("pass", passed)
	}

	if p.Attempt < p.Attempts && producer != "" {
		prodJob := q.GetJob(producer)
		if prodJob == nil {
			return fail(fmt.Errorf("the job that made the result is gone: it cannot be run again"))
		}
		next := p.Attempt + 1
		newProd, newJudge, err := q.Requeue(producer, j.ID,
			func(a []string) []string { return retryArguments(prodJob.Command, a, next, reason) },
			func(a []string) []string { return nextJudgeArgs(a, next) })
		if err != nil {
			return fail(fmt.Errorf("could not queue another try: %w", err))
		}
		logf(fmt.Sprintf("failed: running %s again (try %d of %d) as job %s, judged by job %s", prodJob.Command, next, p.Attempts, newProd, newJudge))
		// where the work went, for whoever follows this run
		_ = q.SetOutputValue(producer, RetriedAs, newProd)
		_ = q.SetOutputValue(j.ID, RetriedAs, newJudge)
		_ = q.SetOutputValue(j.ID, "verdict", "fail")
		q.CompleteJob(j.ID)
		return nil
	}

	why := fmt.Sprintf("failed after %d tries", p.Attempt)
	if producer == "" {
		why = "failed, and nothing before this node can be run again (its input is not another task's result)"
	}
	if p.OnFail == judgeFailPass {
		logf(why + ": letting the last result through")
		return finish("fail", files)
	}
	_ = q.SetOutputValue(j.ID, "verdict", "fail")
	return fail(fmt.Errorf("%s: %s", why, reason))
}

// keepJudged moves a result out of a workflow temp folder to where finished
// files go (beside its source) and adds it to the library. A file that is
// not in a temp folder is already where it belongs.
func keepJudged(q *jobqueue.Queue, path string) (string, error) {
	dir := stripLokiTemp(path)
	if filepath.Clean(dir) == filepath.Clean(filepath.Dir(path)) {
		return path, nil
	}
	dst := filepath.Join(dir, filepath.Base(path))
	if _, err := os.Stat(dst); err == nil {
		dst = resolveConflict(dst)
	}
	if err := moveFile(path, dst); err != nil {
		return path, err
	}
	if info, err := os.Stat(dst); err == nil && q.Db != nil {
		if err := insertMediaRecord(q.Db, dst, info.Size()); err != nil {
			return dst, nil // moved; the library insert is not what the caller waits for
		}
	}
	return dst, nil
}
