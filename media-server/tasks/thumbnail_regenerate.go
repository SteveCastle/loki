package tasks

import (
	"context"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/mediaext"
)

// The server owns the cache paths, storage backends and per-key generation
// locks. Each job keeps its own database, even if the active library changes.
var thumbnailRegenerator struct {
	sync.RWMutex
	run func(context.Context, *sql.DB, string, float64, bool) error
}

func SetThumbnailRegenerator(fn func(ctx context.Context, db *sql.DB, path string, previewTime float64, searchPreview bool) error) {
	thumbnailRegenerator.Lock()
	thumbnailRegenerator.run = fn
	thumbnailRegenerator.Unlock()
}

type previewTarget struct {
	path          string
	time          float64 // thumbnail API convention: default 0, explicit first frame -1
	searchPreview bool
}

// /create puts the last token into Input. A workflow may instead pass
// --items64 as an argument. Decode in order so ProgressDone is resumable.
func previewTargets(j *jobqueue.Job) ([]previewTarget, error) {
	input := strings.TrimSpace(j.Input)
	encoded, _ := ParseOptions(j, []TaskOption{{Name: "items64", Type: "string"}})["items64"].(string)
	if strings.HasPrefix(input, "--items64=") {
		encoded = strings.TrimPrefix(input, "--items64=")
	}
	var targets []previewTarget
	seen := map[previewTarget]bool{}
	add := func(p string, ts *float64, searchPreview bool) error {
		if j.Ctx != nil && j.Ctx.Err() != nil {
			return j.Ctx.Err()
		}
		if strings.TrimSpace(p) == "" || strings.ContainsRune(p, 0) {
			return errors.New("invalid video path")
		}
		if searchPreview && ts == nil {
			return errors.New("search preview requires a timestamp")
		}
		ext := mediaext.Ext(p)
		if !mediaext.IsVideo(p) && ext != ".gif" && ext != ".ogg" {
			return nil
		}
		target := previewTarget{path: p, searchPreview: searchPreview}
		if ts != nil {
			if *ts < 0 {
				return errors.New("video timestamp must be nonnegative")
			}
			target.time = *ts
			if *ts == 0 {
				target.time = -1
			}
		}
		if !seen[target] {
			seen[target] = true
			targets = append(targets, target)
		}
		return nil
	}
	if encoded != "" {
		dec := json.NewDecoder(base64.NewDecoder(base64.StdEncoding, strings.NewReader(encoded)))
		dec.DisallowUnknownFields()
		if first, err := dec.Token(); err != nil || first != json.Delim('[') {
			return nil, errors.New("invalid thumbnail selection, expected an items64 array")
		}
		for dec.More() {
			var item struct {
				Path          string   `json:"path"`
				TimeStamp     *float64 `json:"timeStamp"`
				SearchPreview bool     `json:"searchPreview"`
			}
			if err := dec.Decode(&item); err != nil {
				return nil, fmt.Errorf("invalid thumbnail selection: %w", err)
			}
			if err := add(item.Path, item.TimeStamp, item.SearchPreview); err != nil {
				return nil, err
			}
		}
		if end, err := dec.Token(); err != nil || end != json.Delim(']') || dec.Decode(&struct{}{}) != io.EOF {
			return nil, errors.New("invalid end of thumbnail selection")
		}
	} else if !strings.HasPrefix(input, "--") {
		// A library workflow can supply plain files for default previews.
		for _, p := range parseInputPaths(input) {
			if err := add(p, nil, false); err != nil {
				return nil, err
			}
		}
	}
	if len(targets) == 0 {
		return nil, errors.New("select one or more library videos to regenerate")
	}
	return targets, nil
}

func thumbnailRegenerateTask(j *jobqueue.Job, q *jobqueue.Queue, _ *sync.Mutex) error {
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	logf := jobLogf(q, j.ID)
	fail := func(err error) error {
		if ctx.Err() != nil {
			_ = q.CancelJob(j.ID)
			return ctx.Err()
		}
		logf(err.Error())
		_ = q.ErrorJob(j.ID)
		return err
	}
	thumbnailRegenerator.RLock()
	run := thumbnailRegenerator.run
	thumbnailRegenerator.RUnlock()
	if run == nil {
		return fail(errors.New("thumbnail regeneration is unavailable"))
	}
	if q.Db == nil {
		return fail(errors.New("no library database"))
	}
	targets, err := previewTargets(j)
	if err != nil {
		return fail(err)
	}

	// An indexed point lookup immediately before each preview avoids
	// binding thousands of paths or keeping a reader open across FFmpeg.
	lookup, err := q.Db.PrepareContext(ctx, "SELECT path FROM media WHERE path=?")
	if err != nil {
		return fail(err)
	}
	defer lookup.Close()
	paths := make([]string, 0, len(targets))
	output := make(map[string]bool)
	for _, t := range targets {
		if _, ok := output[t.path]; !ok {
			output[t.path] = false
			paths = append(paths, t.path)
		}
	}
	q.SetJobItems(j.ID, paths)
	for _, p := range j.OutputFiles {
		output[p] = true
	}
	total := len(targets)
	done, failed := 0, 0
	if j.ProgressTotal == total && j.ProgressDone > 0 && j.ProgressDone <= total {
		done = j.ProgressDone
		failed, _ = strconv.Atoi(j.OutputValues["failed"])
	}
	_ = q.SetJobProgress(j.ID, done, total)
	// Register successes in batches before advancing the resume cursor.
	// Time-based updates keep progress visible even on slow decodes.
	const batchSize = 256
	pending := make([]string, 0, batchSize)
	savedDone, savedFailed := done, failed
	lastUpdate := time.Now()
	flush := func() {
		if done == savedDone {
			return
		}
		_ = q.RegisterOutputFiles(j.ID, pending)
		pending = pending[:0]
		if failed != savedFailed {
			_ = q.SetOutputValue(j.ID, "failed", strconv.Itoa(failed))
			savedFailed = failed
		}
		_ = q.SetJobProgress(j.ID, done, total)
		savedDone = done
		lastUpdate = time.Now()
	}
	for _, target := range targets[done:] {
		if ctx.Err() != nil || q.PauseRequested(j.ID) {
			break
		}
		var path string
		err := lookup.QueryRowContext(ctx, target.path).Scan(&path)
		if errors.Is(err, sql.ErrNoRows) {
			err = errors.New("video is not in this library")
		}
		if err == nil {
			err = run(ctx, q.Db, path, target.time, target.searchPreview)
		}
		if err != nil {
			if ctx.Err() != nil {
				break
			}
			failed++
			if failed <= 20 {
				logf(fmt.Sprintf("Could not regenerate %q: %v", target.path, err))
			}
		} else if !output[path] {
			output[path] = true
			pending = append(pending, path)
		}
		done++
		if done-savedDone >= batchSize || time.Since(lastUpdate) >= time.Second {
			flush()
		}
	}
	flush()
	if ctx.Err() != nil {
		return fail(ctx.Err())
	}
	if done < total {
		logf(fmt.Sprintf("Paused after %d of %d previews", done, total))
		return jobqueue.ErrPaused
	}
	if failed > 0 {
		return fail(fmt.Errorf("regenerated %d of %d video previews, %d failed", total-failed, total, failed))
	}
	logf(fmt.Sprintf("Regenerated %d video preview(s) across %d file(s)", total, len(paths)))
	return q.CompleteJob(j.ID)
}
