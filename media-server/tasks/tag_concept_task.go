package tasks

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/platform"
)

const tagConceptCommand = "train-tag-concept"

// Only serialize selection changes and publication, never fitting or decoding.
var conceptWrites sync.Mutex

type TagConcept struct {
	Selection    *ConceptSelection `json:"selection,omitempty"`
	Batched      bool              `json:"batched,omitempty"`
	RunningJobID string            `json:"runningJobId,omitempty"`
	running      *conceptRevision
	hasPrevious  bool
	BaseExamples bool               `json:"baseExamples,omitempty"`
	TrainedAt    string             `json:"trainedAt,omitempty"`
	JobID        string             `json:"jobId,omitempty"`
	State        *jobqueue.JobState `json:"state,omitempty"`
	Error        string             `json:"error,omitempty"`
	Logs         []string           `json:"logs,omitempty"`
	Done         int                `json:"done,omitempty"`
	Total        int                `json:"total,omitempty"`
}

// Keep the latest editable selection at the original location. When a
// follow-up is reserved, also retain the claimed worker's immutable input
// until the next worker starts. Both revisions survive a server restart.
type conceptRevision struct {
	Selection *ConceptSelection `json:"selection"`
	JobID     string            `json:"jobId"`
}

type conceptRecord struct {
	conceptRevision
	Running *conceptRevision `json:"running,omitempty"`
}

type conceptFiles struct{ selection, model string }

func conceptDirectory(mode string) string {
	base := platform.GetDataDir()
	if platform.UnderGoTest() {
		base = platform.StateDir()
	}
	return filepath.Join(base, mode+"-concepts")
}

// Keep curation private to a library. Only the classifier is shared with search.
// Use the library on the actual queue connection, including after a DB switch.
func tagConceptFiles(ctx context.Context, db *sql.DB, mode, label string) (conceptFiles, error) {
	if mode != "video" && mode != "photo" || strings.TrimSpace(label) == "" {
		return conceptFiles{}, errors.New("choose a tag and Photo or Video")
	}
	var library string
	if err := db.QueryRowContext(ctx, "SELECT file FROM pragma_database_list WHERE name='main'").Scan(&library); err != nil {
		return conceptFiles{}, err
	}
	name := tagConceptName(library, label)
	dir := conceptDirectory(mode)
	return conceptFiles{filepath.Join(dir, "selections", name), filepath.Join(dir, name)}, nil
}

func tagConceptName(library, label string) string {
	return fmt.Sprintf("tag-%x.json", sha256.Sum256([]byte(library+"\x00"+label)))
}

func (files conceptFiles) read(q *jobqueue.Queue) (TagConcept, error) {
	var status TagConcept
	b, err := os.ReadFile(files.selection)
	if errors.Is(err, os.ErrNotExist) {
		return status, nil
	}
	if err != nil {
		return status, err
	}
	var record conceptRecord
	if err = json.Unmarshal(b, &record); err != nil {
		return status, err
	}
	status.JobID, status.Selection = record.JobID, record.Selection
	if prev := record.Running; prev != nil && prev.Selection != nil {
		status.hasPrevious = true
		if j, _, ok := q.JobSnapshot(prev.JobID, 0); ok && !j.State.IsTerminal() {
			status.running, status.RunningJobID = prev, prev.JobID
		}
	}
	if status.Selection == nil {
		return status, errors.New("missing saved selection")
	}
	status.Selection.Phrase = conceptTrigger(files.model, status.Selection.Phrase)
	if status.running != nil {
		status.running.Selection.Phrase = status.Selection.Phrase
	}
	status.BaseExamples = strings.HasPrefix(filepath.Base(files.selection), "script-")
	if info, e := os.Stat(files.model); e == nil {
		status.TrainedAt = info.ModTime().UTC().Format(time.RFC3339)
	} else if !errors.Is(e, os.ErrNotExist) {
		return status, e
	}
	if j, lines, ok := q.JobSnapshot(status.JobID, 60); ok {
		status.State = &j.State
		status.Done, status.Total, status.Logs = j.ProgressDone, j.ProgressTotal, lines
		if j.State == jobqueue.StateError && len(lines) > 0 {
			status.Error = lines[len(lines)-1]
		}
	}
	return status, nil
}

func TagConceptStatus(ctx context.Context, q *jobqueue.Queue, mode, label string) (TagConcept, error) {
	files, err := tagConceptFiles(ctx, q.Db, mode, label)
	if err != nil {
		return TagConcept{}, err
	}
	status, err := files.read(q)
	if err == nil && mode == "video" && status.Selection == nil {
		source, ok, e := lookupScriptConcept(ctx, q, label, true)
		if e != nil {
			return TagConcept{}, e
		}
		if ok {
			status, err = source.files.read(q)
		}
	}
	if err == nil && status.Selection != nil && !conceptBusy(status) {
		status.Selection.Negatives, err = currentConceptNegatives(ctx, q.Db, mode, label, status.Selection.Negatives)
	}
	if err == nil && status.Selection != nil && status.Selection.All {
		err = projectAllChoices(ctx, q.Db, mode, status.Selection)
	}
	return status, err
}

func saveConceptFile(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".concept-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = f.Write(data)
	if err == nil {
		err = f.Sync()
	}
	if err = errors.Join(err, f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func (files conceptFiles) checkPhrase(mode, phrase string) error {
	words := conceptWords(phrase)
	for _, c := range loadConcepts(conceptDirectory(mode), mode) {
		if c.file != files.model && slices.Equal(c.words, words) {
			return errors.New("another concept already uses this search phrase. Choose a different phrase")
		}
	}
	return nil
}

func QueueTagConcept(ctx context.Context, q *jobqueue.Queue, mode string, sel ConceptSelection) (TagConcept, error) {
	if mode == "video" {
		source, ok, err := lookupScriptConcept(ctx, q, sel.Label, true)
		if err != nil {
			return TagConcept{}, err
		}
		if ok {
			status, err := source.files.read(q)
			if err != nil {
				return TagConcept{}, err
			}
			return source.queueLinked(ctx, q, sel, status.JobID, false)
		}
	}
	return queueTagConcept(ctx, q, mode, sel, "")
}

func validConceptPhrase(phrase string) bool {
	return utf8.RuneCountInString(phrase) <= 120 && strings.IndexFunc(phrase, unicode.IsControl) < 0 &&
		strings.IndexFunc(phrase, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }) >= 0
}

func queueTagConcept(ctx context.Context, q *jobqueue.Queue, mode string, sel ConceptSelection, expectedID string) (TagConcept, error) {
	var empty TagConcept
	files, err := tagConceptFiles(ctx, q.Db, mode, sel.Label)
	if err != nil {
		return empty, err
	}
	sel.Phrase = strings.TrimSpace(sel.Phrase)
	if !validConceptPhrase(sel.Phrase) {
		return empty, errors.New("use a one-line search phrase up to 120 characters with a letter or number")
	}
	if mode == "photo" && sel.Temporal {
		return empty, errors.New("temporal training is only available for videos")
	}
	if (!sel.All && len(sel.Positives) == 0) || len(sel.Negatives) == 0 {
		return empty, errors.New("choose both positive and negative examples")
	}
	if sel.Positives == nil {
		sel.Positives = []ConceptSample{}
	}
	// Recheck membership in the worker, after any queue delay, before reading files.
	var exists bool
	if err = q.Db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM tag WHERE label=?)", sel.Label).Scan(&exists); err != nil {
		return empty, err
	}
	if !exists {
		return empty, errors.New("tag no longer exists in this library")
	}
	before := len(sel.Negatives)
	sel.Negatives, err = currentConceptNegatives(ctx, q.Db, mode, sel.Label, sel.Negatives)
	if err != nil {
		return empty, err
	}
	if len(sel.Negatives) == 0 {
		return empty, errors.New(needNewNegatives)
	}
	return files.enqueue(q, mode, sel, expectedID, before-len(sel.Negatives), false, expectedID != "")
}

func (files conceptFiles) store(rev conceptRevision, running *conceptRevision) error {
	b, err := json.Marshal(rev)
	if err != nil {
		return err
	}
	if len(b) > 16<<20 {
		return errors.New("selection exceeds 16 MiB")
	}
	if running != nil {
		b, err = json.Marshal(conceptRecord{rev, running})
		if err != nil {
			return err
		}
	}
	return saveConceptFile(files.selection, b)
}

func skippedConceptNegatives(n int) string {
	return fmt.Sprintf("Skipped %d outdated negative example(s) after media or tag changes.", n)
}

func (files conceptFiles) enqueue(q *jobqueue.Queue, mode string, sel ConceptSelection, expectedID string, skipped int, script, feedback bool) (TagConcept, error) {
	var empty TagConcept
	conceptWrites.Lock()
	defer conceptWrites.Unlock()
	old, err := files.read(q)
	if err != nil {
		return empty, err
	}
	if conceptBusy(old) && !feedback {
		return empty, errors.New("this concept is already queued or training")
	}
	if (script || expectedID != "") && old.JobID != expectedID {
		return empty, errors.New("this concept changed, refresh and try again")
	}
	if old.TrainedAt != "" && old.Selection.Phrase != sel.Phrase {
		return empty, errors.New("retrain using the existing search phrase")
	}
	if err = files.checkPhrase(mode, sel.Phrase); err != nil {
		return empty, err
	}
	// The embedding bucket runs one job at a time. Queue a normal job
	// without a success dependency so a failed fit cannot strand feedback.
	prior := conceptRevision{old.Selection, old.JobID}
	running := old.running
	reuse := old.State != nil && (*old.State == jobqueue.StatePending || *old.State == jobqueue.StatePaused)
	id := old.JobID
	if !reuse {
		id = uuid.NewString()
		if old.State != nil && *old.State == jobqueue.StateInProgress {
			running = &prior
		}
	}
	if err = files.store(conceptRevision{&sel, id}, running); err != nil {
		return empty, err
	}
	if !reuse {
		args := []string{mode, id}
		if script {
			args = append(args, "script")
		}
		if _, err = q.AddJob(id, tagConceptCommand, args, sel.Label, nil); err != nil {
			if old.Selection == nil {
				_ = os.Remove(files.selection)
			} else {
				err = errors.Join(err, files.store(prior, old.running))
			}
			return empty, err
		}
	}
	if reuse || running != nil {
		_ = q.PushJobStdout(id, "Feedback saved. This run will include all edits received before training starts.")
	}
	if skipped > 0 {
		_ = q.PushJobStdout(id, skippedConceptNegatives(skipped))
	}
	result, err := files.read(q)
	result.Batched = reuse || running != nil
	return result, err
}

func trainTagConceptTask(j *jobqueue.Job, q *jobqueue.Queue, _ *sync.Mutex) error {
	ctx := j.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	log := func(s string) { _ = q.PushJobStdout(j.ID, s) }
	err := runTagConcept(ctx, j, q, log)
	if err != nil {
		if ctx.Err() != nil {
			log("Training stopped before publication.")
			_ = q.CancelJob(j.ID)
		} else {
			log("Training failed: " + err.Error())
			_ = q.ErrorJob(j.ID)
		}
		return err
	}
	return q.CompleteJob(j.ID)
}

// ClaimJob can race a pending edit. Take the input under the same lock as
// enqueue, then release it before doing any decoding or fitting.
func (files conceptFiles) trainingSelection(q *jobqueue.Queue, revision string) (*ConceptSelection, error) {
	conceptWrites.Lock()
	defer conceptWrites.Unlock()
	status, err := files.read(q)
	if err != nil {
		return nil, err
	}
	if prev := status.running; prev != nil && prev.JobID == revision {
		return prev.Selection, nil
	}
	if status.Selection == nil || status.JobID != revision {
		return nil, errors.New("this selection was replaced. Retrain from Edit Tag")
	}
	if status.hasPrevious {
		if err := files.store(conceptRevision{status.Selection, revision}, nil); err != nil {
			return nil, err
		}
	}
	return status.Selection, nil
}

func runTagConcept(ctx context.Context, j *jobqueue.Job, q *jobqueue.Queue, log func(string)) error {
	script := len(j.Arguments) == 3 && j.Arguments[0] == "video" && j.Arguments[2] == "script"
	if len(j.Arguments) != 2 && !script {
		return errors.New("start training from Edit Tag")
	}
	mode, revision := j.Arguments[0], j.Arguments[1]
	var source scriptConcept
	var files conceptFiles
	var err error
	if script {
		source, err = findScriptConcept(ctx, q, j.Input)
		files = source.files
	} else {
		files, err = tagConceptFiles(ctx, q.Db, mode, j.Input)
	}
	if err != nil {
		return err
	}
	sel, err := files.trainingSelection(q, revision)
	if err != nil {
		return err
	}
	var base []conceptExample
	var origin, previous string
	if script {
		if source.temporal != sel.Temporal || source.phrase != sel.Phrase {
			return errors.New("the script model changed. Try again")
		}
		base, origin, previous, err = source.readExamples()
		if err != nil {
			return err
		}
		log(fmt.Sprintf("Retraining %q with %d original cached examples and the selected feedback", sel.Phrase, len(base)))
	} else {
		log(fmt.Sprintf("Training %s concept %q from tag %q", mode, sel.Phrase, sel.Label))
	}
	samples, err := resolveTrainingSamples(ctx, q.Db, mode, sel.Label, sel.All, sel.Positives, sel.Negatives, script, log)
	if err != nil {
		return err
	}
	positive := 0
	for _, s := range samples {
		if s.Positive {
			positive++
		}
	}
	log(fmt.Sprintf("Validated %d positive and %d negative examples", positive, len(samples)-positive))
	var last time.Time
	progress := func(done, total int, message string) {
		// Avoid a queue write and SSE broadcast per vector on large photo jobs.
		update := done == 0 || done >= total-2 || time.Since(last) >= time.Second
		if update {
			_ = q.SetJobProgress(j.ID, done, total+1)
			last = time.Now()
		}
		// Keep every skipped input in the log even during a fast batch.
		if message != "" && (update || strings.HasPrefix(message, "Skipped ") || strings.HasPrefix(message, "Usable clips:")) {
			log(message)
		}
	}
	var model []byte
	if mode == "photo" {
		if err := prepareManualPhotos(ctx, q.Db, samples, log); err != nil {
			return err
		}
		log("Using stored image embeddings")
		model, err = fitPhotoConcept(ctx, q.Db, samples, sel.Phrase, progress)
	} else {
		log(fmt.Sprintf("Encoding four-second video clips (temporal training: %t)", sel.Temporal))
		model, err = fitVideoConceptWithExamples(ctx, samples, sel.Phrase, sel.Temporal, base, progress)
	}
	if err != nil {
		return err
	}
	var c videoConcept
	if len(model) > 1<<20 || json.Unmarshal(model, &c) != nil || !c.compatible(mode) || c.Concept != sel.Phrase || sel.Temporal && !c.Models.Temporal.valid(4096) {
		return errors.New("trainer returned an incompatible model")
	}
	conceptWrites.Lock()
	defer conceptWrites.Unlock()
	current, err := files.read(q)
	if err != nil {
		return err
	}
	if current.JobID != revision && current.RunningJobID != revision {
		return errors.New("selection changed during training")
	}
	if err = files.checkPhrase(mode, sel.Phrase); err != nil {
		return err
	}
	if err = ctx.Err(); err != nil {
		return err
	}
	if script {
		model, err = source.bind(model, origin, previous)
		if err != nil {
			return err
		}
	}
	if err = saveConceptFile(files.model, model); err != nil {
		return err
	}
	if snapshot, _, ok := q.JobSnapshot(j.ID, 0); ok {
		_ = q.SetJobProgress(j.ID, snapshot.ProgressTotal, snapshot.ProgressTotal)
	}
	log(fmt.Sprintf("Published %q. Use this phrase in %s search or Everything.", sel.Phrase, mode))
	return nil
}
