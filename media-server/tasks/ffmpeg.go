package tasks

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/platform"
)

var ffmpegCustomOptions = []TaskOption{
	{Name: "arguments", Label: "FFmpeg Arguments", Type: "string", Required: true, Description: "Raw ffmpeg args. Templates: {input}, {dir}, {base}, {name}, {ext}, {idx}"},
}

// runFFmpegOnFiles gathers files from query or input, then calls buildArgs for
// each file to obtain the ffmpeg argument list and output path. It prepends
// "-i <abs>" automatically and handles cancellation, progress, and chaining.
func runFFmpegOnFiles(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex, buildArgs func(abs, dir, name, ext string) (args []string, outputPath string)) error {
	ctx := j.Ctx

	res, rerr := resolveJobItemsRaw(j, q)
	if rerr != nil {
		q.PushJobStdout(j.ID, "ffmpeg: failed to resolve input: "+rerr.Error())
		q.ErrorJob(j.ID)
		return rerr
	}
	if res.FromQuery {
		q.PushJobStdout(j.ID, fmt.Sprintf("ffmpeg: query: %s", res.Query))
	}
	files := res.Paths

	if len(files) == 0 {
		q.PushJobStdout(j.ID, "ffmpeg: no files to process")
		q.CompleteJob(j.ID)
		return nil
	}
	_ = q.SetJobProgress(j.ID, 0, len(files))
	var created []string
	defer func() { broadcastMediaCreated(j.ID, created) }()

	for done, src := range files {
		select {
		case <-ctx.Done():
			q.PushJobStdout(j.ID, "ffmpeg: task canceled")
			q.ErrorJob(j.ID)
			return ctx.Err()
		default:
		}
		if q.PauseRequested(j.ID) {
			q.PushJobStdout(j.ID, fmt.Sprintf("ffmpeg: paused at %d/%d - resume to continue", done, len(files)))
			return jobqueue.ErrPaused
		}

		abs := src
		if a, err := filepath.Abs(src); err == nil {
			abs = filepath.FromSlash(a)
		}
		dir := filepath.Dir(abs)
		base := filepath.Base(abs)
		ext := filepath.Ext(abs)
		name := strings.TrimSuffix(base, ext)

		// Use temp directory for workflow jobs.
		// Strip any existing .loki-temp from dir so chained jobs
		// stay at the same depth instead of nesting.
		outputDir := dir
		if j.Final != "" {
			// a graph node: beside the original when its result is kept, else its temp folder
			d, err := graphOutputDir(j, abs)
			if err != nil {
				q.PushJobStdout(j.ID, "ffmpeg: failed to create temp dir: "+err.Error())
				q.ErrorJob(j.ID)
				return err
			}
			outputDir = d
		} else if j.WorkflowID != "" {
			originalDir := stripLokiTemp(abs)
			outputDir = filepath.Join(originalDir, ".loki-temp", j.ID)
			if err := os.MkdirAll(outputDir, 0755); err != nil {
				q.PushJobStdout(j.ID, "ffmpeg: failed to create temp dir: "+err.Error())
				q.ErrorJob(j.ID)
				return err
			}
		}

		args, outputPath := buildArgs(abs, outputDir, name, ext)
		if j.Final == jobqueue.FinalKeep {
			if _, err := os.Stat(outputPath); err == nil {
				free := resolveConflict(outputPath)
				for i := range args {
					if args[i] == outputPath {
						args[i] = free
					}
				}
				outputPath = free
			}
		}

		// Prepend -i <input>
		finalArgs := append([]string{"-i", abs}, args...)

		q.PushJobStdout(j.ID, "ffmpeg: running on "+base+" -> "+filepath.Base(outputPath))

		ffmpegPath := deps.MustBundled("ffmpeg")
		cmd := exec.CommandContext(ctx, ffmpegPath, finalArgs...)
		platform.HideSubprocessWindow(cmd)

		stdout, err := cmd.StdoutPipe()
		if err != nil {
			q.PushJobStdout(j.ID, "ffmpeg: stdout pipe error: "+err.Error())
			q.ErrorJob(j.ID)
			return err
		}
		stderr, err := cmd.StderrPipe()
		if err != nil {
			q.PushJobStdout(j.ID, "ffmpeg: stderr pipe error: "+err.Error())
			q.ErrorJob(j.ID)
			return err
		}

		doneErr := make(chan struct{})
		go func() {
			s := bufio.NewScanner(stderr)
			for s.Scan() {
				_ = q.PushJobStdout(j.ID, "ffmpeg: "+s.Text())
			}
			close(doneErr)
		}()

		if err := cmd.Start(); err != nil {
			q.PushJobStdout(j.ID, "ffmpeg: failed to start: "+err.Error())
			q.ErrorJob(j.ID)
			return err
		}

		scan := bufio.NewScanner(stdout)
		for scan.Scan() {
			_ = q.PushJobStdout(j.ID, scan.Text())
		}
		_ = cmd.Wait()
		<-doneErr

		if err := graphOutputDone(j, q, "ffmpeg", outputPath, &created); err != nil {
			return err
		}
		q.PushJobStdout(j.ID, "ffmpeg: completed for "+base)
		q.RegisterOutputFile(j.ID, outputPath, abs)
		_ = q.SetJobProgress(j.ID, done+1, len(files))
	}

	q.CompleteJob(j.ID)
	return nil
}

// graphOutputDone settles one output of a graph job (Job.Final set; any other
// job is left as it always was). ffmpeg's exit status is not checked by these
// tasks, so the file itself is the proof: a missing one fails the job rather
// than handing a path that does not exist to the next node. A kept result is
// added to the library and collected in created for the completion notice.
func graphOutputDone(j *jobqueue.Job, q *jobqueue.Queue, tag, output string, created *[]string) error {
	if j.Final == "" {
		return nil
	}
	info, err := os.Stat(output)
	if err != nil || info.Size() == 0 {
		q.PushJobStdout(j.ID, tag+": no output produced: "+filepath.Base(output))
		q.ErrorJob(j.ID)
		return fmt.Errorf("%s: no output produced: %s", tag, output)
	}
	if j.Final == jobqueue.FinalKeep && q.Db != nil {
		if err := insertMediaRecord(q.Db, output, info.Size()); err != nil {
			q.PushJobStdout(j.ID, tag+": failed to add to library: "+err.Error())
		}
	}
	if j.Final == jobqueue.FinalKeep {
		*created = append(*created, output)
	}
	return nil
}

// ffmpegTask runs ffmpeg per selected file with placeholder expansion.
func ffmpegTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	ctx := j.Ctx

	res, rerr := resolveJobItemsRaw(j, q)
	if rerr != nil {
		q.PushJobStdout(j.ID, "ffmpeg: failed to resolve input: "+rerr.Error())
		q.ErrorJob(j.ID)
		return rerr
	}
	if res.FromQuery {
		q.PushJobStdout(j.ID, fmt.Sprintf("ffmpeg: query: %s", res.Query))
	}
	files := res.Paths

	if len(files) == 0 {
		q.PushJobStdout(j.ID, "ffmpeg: no files to process")
		q.CompleteJob(j.ID)
		return nil
	}

	templateArgs := append([]string{}, j.Arguments...)
	if len(templateArgs) == 0 {
		q.PushJobStdout(j.ID, "ffmpeg: no arguments provided for ffmpeg")
		q.CompleteJob(j.ID)
		return nil
	}
	_ = q.SetJobProgress(j.ID, 0, len(files))
	var created []string
	defer func() { broadcastMediaCreated(j.ID, created) }()

	for idx, src := range files {
		select {
		case <-ctx.Done():
			q.PushJobStdout(j.ID, "ffmpeg: task canceled")
			q.ErrorJob(j.ID)
			return ctx.Err()
		default:
		}
		if q.PauseRequested(j.ID) {
			q.PushJobStdout(j.ID, fmt.Sprintf("ffmpeg: paused at %d/%d - resume to continue", idx, len(files)))
			return jobqueue.ErrPaused
		}

		abs := src
		if a, err := filepath.Abs(src); err == nil {
			abs = filepath.FromSlash(a)
		}
		dir := filepath.Dir(abs)
		base := filepath.Base(abs)
		ext := filepath.Ext(abs)
		name := strings.TrimSuffix(base, ext)
		idxStr := strconv.Itoa(idx + 1)

		// Use temp directory for workflow jobs.
		// Strip any existing .loki-temp from dir so chained jobs
		// stay at the same depth instead of nesting.
		outputDir := dir
		if j.Final == jobqueue.FinalKeep {
			// a graph node keeping its result: beside the original
			outputDir = stripLokiTemp(abs)
		} else if j.WorkflowID != "" {
			originalDir := stripLokiTemp(abs)
			outputDir = filepath.Join(originalDir, ".loki-temp", j.ID)
			if err := os.MkdirAll(outputDir, 0755); err != nil {
				q.PushJobStdout(j.ID, "ffmpeg: failed to create temp dir: "+err.Error())
				q.ErrorJob(j.ID)
				return err
			}
		}

		expanded := make([]string, len(templateArgs))
		for i, ta := range templateArgs {
			s := ta
			s = strings.ReplaceAll(s, "{input}", abs)
			s = strings.ReplaceAll(s, "{dir}", dir)
			s = strings.ReplaceAll(s, "{base}", base)
			s = strings.ReplaceAll(s, "{name}", name)
			s = strings.ReplaceAll(s, "{ext}", ext)
			s = strings.ReplaceAll(s, "{idx}", idxStr)
			expanded[i] = s
		}

		hasInput := false
		for _, e := range expanded {
			if e == "-i" || strings.Contains(e, "-i=") || strings.Contains(e, "-i:") {
				hasInput = true
				break
			}
		}
		finalArgs := expanded
		if !hasInput {
			finalArgs = append([]string{"-i", abs}, expanded...)
		}

		// Auto-generate output path if not provided.
		// ffmpeg expects the output as the last arg. If the last arg starts with "-"
		// or the args are all flags, append an auto-generated output path.
		outputPath := ""
		needsOutput := true
		if len(finalArgs) > 0 {
			last := finalArgs[len(finalArgs)-1]
			// If last arg doesn't start with "-" and contains a path separator or extension,
			// treat it as a user-provided output path
			if !strings.HasPrefix(last, "-") && (strings.Contains(last, string(filepath.Separator)) || strings.Contains(last, "/") || strings.Contains(last, ".")) {
				needsOutput = false
				outputPath = last
			}
		}
		if needsOutput {
			outputPath = filepath.Join(outputDir, name+"_output"+ext)
			finalArgs = append(finalArgs, outputPath)
		}

		q.PushJobStdout(j.ID, "ffmpeg: running on "+base+" -> "+filepath.Base(outputPath))

		ffmpegPath := deps.MustBundled("ffmpeg")
		cmd := exec.CommandContext(ctx, ffmpegPath, finalArgs...)
		platform.HideSubprocessWindow(cmd)

		stdout, err := cmd.StdoutPipe()
		if err != nil {
			q.PushJobStdout(j.ID, "ffmpeg: stdout pipe error: "+err.Error())
			q.ErrorJob(j.ID)
			return err
		}
		stderr, err := cmd.StderrPipe()
		if err != nil {
			q.PushJobStdout(j.ID, "ffmpeg: stderr pipe error: "+err.Error())
			q.ErrorJob(j.ID)
			return err
		}

		doneErr := make(chan struct{})
		go func() {
			s := bufio.NewScanner(stderr)
			for s.Scan() {
				_ = q.PushJobStdout(j.ID, "ffmpeg: "+s.Text())
			}
			close(doneErr)
		}()

		if err := cmd.Start(); err != nil {
			q.PushJobStdout(j.ID, "ffmpeg: failed to start: "+err.Error())
			q.ErrorJob(j.ID)
			return err
		}

		scan := bufio.NewScanner(stdout)
		for scan.Scan() {
			_ = q.PushJobStdout(j.ID, scan.Text())
		}
		_ = cmd.Wait()
		<-doneErr

		if err := graphOutputDone(j, q, "ffmpeg", outputPath, &created); err != nil {
			return err
		}
		q.PushJobStdout(j.ID, "ffmpeg: completed for "+base)
		q.RegisterOutputFile(j.ID, outputPath, abs)
		_ = q.SetJobProgress(j.ID, idx+1, len(files))
	}

	q.CompleteJob(j.ID)
	return nil
}
