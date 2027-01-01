package tasks

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
)

type TrainedTagConcept struct {
	Label    string `json:"label"`
	Phrase   string `json:"phrase"`
	Busy     bool   `json:"busy"`
	Temporal bool   `json:"temporal"`
}

func conceptBusy(s TagConcept) bool {
	return s.running != nil || s.State != nil && !s.State.IsTerminal()
}

// Offer editable local selections, including first fits that haven't
// published a model yet, and feature archives from the standalone trainer.
func ListTrainedTagConcepts(ctx context.Context, q *jobqueue.Queue, mode string) ([]TrainedTagConcept, error) {
	if mode != "photo" && mode != "video" {
		return nil, errors.New("choose photo or video")
	}
	result := []TrainedTagConcept{}
	var scripts []TrainedTagConcept
	dir := conceptDirectory(mode)
	for _, model := range loadConcepts(dir, mode) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		name := filepath.Base(model.file)
		if !strings.HasPrefix(name, "tag-") {
			if mode == "video" {
				source, ok, err := scriptSource(ctx, q.Db, model)
				if err != nil {
					return nil, err
				}
				if ok {
					status, err := source.files.read(q)
					if err != nil {
						return nil, err
					}
					scripts = append(scripts, TrainedTagConcept{source.label(status), model.Concept, conceptBusy(status), source.temporal})
				}
			}
			continue
		}
		files := conceptFiles{filepath.Join(dir, "selections", name), model.file}
		saved, err := files.read(q)
		if err != nil || saved.Selection == nil || saved.Selection.Phrase != model.Concept || saved.JobID == "" {
			continue
		}
		sel := saved.Selection
		match, err := tagConceptFiles(ctx, q.Db, mode, sel.Label)
		if err != nil {
			return nil, err
		}
		if match != files {
			continue
		}
		var exists bool
		if err := q.Db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM tag WHERE label=?)", sel.Label).Scan(&exists); err != nil {
			return nil, err
		}
		if exists {
			result = append(result, TrainedTagConcept{sel.Label, sel.Phrase, conceptBusy(saved), sel.Temporal})
		}
	}
	for _, job := range q.ActiveJobsForCommand(tagConceptCommand) {
		if len(job.Arguments) != 2 || job.Arguments[0] != mode {
			continue
		}
		label := job.OriginalInput
		if slices.ContainsFunc(result, func(c TrainedTagConcept) bool { return c.Label == label }) {
			continue
		}
		files, err := tagConceptFiles(ctx, q.Db, mode, label)
		if err != nil {
			return nil, err
		}
		status, err := files.read(q)
		if err == nil && status.Selection != nil && status.Selection.Label == label && (status.JobID == job.ID || status.RunningJobID == job.ID) {
			result = append(result, TrainedTagConcept{label, status.Selection.Phrase, true, status.Selection.Temporal})
		}
	}
	for _, script := range scripts {
		// Older clients identify a selection by its label. Never make two
		// entries address the same target.
		if !slices.ContainsFunc(result, func(c TrainedTagConcept) bool { return c.Label == script.Label }) {
			result = append(result, script)
		}
	}
	slices.SortFunc(result, func(a, b TrainedTagConcept) int {
		return strings.Compare(strings.ToLower(a.Phrase), strings.ToLower(b.Phrase))
	})
	return result, nil
}

// Several feedback requests can now share a job ID. Serialize their
// read/merge/write cycles without holding up publication or training.
var feedbackWrites sync.Mutex

func AddConceptExamples(ctx context.Context, q *jobqueue.Queue, mode, label string, positive bool, items []ConceptSample) (TagConcept, error) {
	feedbackWrites.Lock()
	defer feedbackWrites.Unlock()
	var empty TagConcept
	if len(items) == 0 {
		return empty, errors.New("select at least one example")
	}
	files, err := tagConceptFiles(ctx, q.Db, mode, label)
	if err != nil {
		return empty, err
	}
	saved, err := files.read(q)
	if err != nil {
		return empty, err
	}
	sel := saved.Selection
	if sel == nil || saved.JobID == "" || sel.Label != label || (!conceptBusy(saved) && !slices.ContainsFunc(loadConcepts(conceptDirectory(mode), mode), func(m videoConcept) bool {
		return m.file == files.model && m.Concept == sel.Phrase
	})) {
		if mode == "video" {
			source, err := findScriptConcept(ctx, q, label)
			if err != nil {
				return empty, err
			}
			return source.add(ctx, q, positive, items)
		}
		return empty, errors.New("choose an existing trained concept in this library")
	}
	if err := mergeConceptExamples(ctx, q.Db, mode, sel, positive, items); err != nil {
		return empty, err
	}
	// Catch a reclassification that empties either class before replacing
	// the saved curation. The job repeats validation against a fresh snapshot.
	if _, err := ResolveConceptSamples(ctx, q.Db, mode, label, sel.All, sel.Positives, sel.Negatives); err != nil {
		return empty, err
	}
	return queueTagConcept(ctx, q, mode, *sel, saved.JobID)
}

// Check the library key, never the file system. A photo can be new to
// visual search: the logged worker will generate its normal embedding.
const conceptMembership = `SELECT EXISTS(SELECT 1 FROM media_tag_by_category a WHERE a.media_path=m.path AND a.tag_label=? AND (? OR (` + conceptTime + `)=?)),
 EXISTS(SELECT 1 FROM media_embedding e WHERE e.media_path=m.path AND e.model=?)
 FROM media m WHERE m.path=?`

// The editor counts All as current eligible tag members minus exceptions
// plus manual positives. Reconcile that view when a new embedding or tag
// makes an earlier manual choice an ordinary member. Keep the persisted
// override until the user edits it, including after a server restart.
func projectAllChoices(ctx context.Context, db *sql.DB, mode string, sel *ConceptSelection) error {
	manual := func(s ConceptSample) bool { return s.Manual }
	if !slices.ContainsFunc(sel.Positives, manual) && !slices.ContainsFunc(sel.Negatives, manual) {
		return nil
	}
	stmt, err := db.PrepareContext(ctx, conceptMembership)
	if err != nil {
		return err
	}
	defer stmt.Close()
	var pos []ConceptSample
	overrides := make(map[sampleMoment]bool)
	for _, s := range sel.Negatives {
		if !s.Manual {
			continue
		}
		k, err := checkedMoment(mode, s)
		if err != nil {
			return err
		}
		overrides[k] = true
	}
	check := func(s ConceptSample) (sampleMoment, bool, error) {
		k, err := checkedMoment(mode, s)
		if err != nil {
			return k, false, err
		}
		if mode == "photo" && s.Match != nil {
			return k, false, nil
		}
		var tagged, embedded bool
		err = stmt.QueryRowContext(ctx, sel.Label, mode == "photo", k.time, TextSearchModel().ID, k.path).Scan(&tagged, &embedded)
		if errors.Is(err, sql.ErrNoRows) {
			return k, false, nil
		}
		return k, tagged && (mode == "video" || embedded), err
	}
	for _, s := range sel.Positives {
		if !s.Manual {
			k, err := checkedMoment(mode, s)
			if err != nil {
				return err
			}
			if !overrides[k] {
				pos = append(pos, s)
			}
			continue
		}
		_, auto, err := check(s)
		if err != nil {
			return err
		}
		if !auto || s.Match != nil {
			pos = append(pos, s)
		}
	}
	for _, s := range sel.Negatives {
		if !s.Manual {
			continue
		}
		k, auto, err := check(s)
		if err != nil {
			return err
		}
		if auto {
			pos = append(pos, conceptSample(k.path, sel.Label, k.time, true))
		}
	}
	if pos == nil {
		pos = []ConceptSample{}
	}
	sel.Positives = pos
	return nil
}

func mergeConceptExamples(ctx context.Context, db *sql.DB, mode string, sel *ConceptSelection, positive bool, items []ConceptSample) error {
	tx, err := db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return err
	}
	defer tx.Rollback()
	stmt, err := tx.PrepareContext(ctx, conceptMembership)
	if err != nil {
		return err
	}
	defer stmt.Close()
	selected := make(map[sampleMoment]bool, len(items))
	var pos, neg []ConceptSample
	for _, s := range items {
		k, err := checkedMoment(mode, s)
		if err != nil {
			return err
		}
		if selected[k] {
			continue
		}
		selected[k] = true
		var tagged, embedded bool
		err = stmt.QueryRowContext(ctx, sel.Label, mode == "photo", k.time, TextSearchModel().ID, k.path).Scan(&tagged, &embedded)
		if errors.Is(err, sql.ErrNoRows) {
			return fmt.Errorf("%s is not in this library", filepath.Base(k.path))
		}
		if err != nil {
			return err
		}
		ordinary := conceptSample(k.path, sel.Label, k.time, true)
		manual := conceptSample(k.path, "", k.time, positive)
		manual.Manual = true
		if s.Match != nil {
			if _, err := indexedConceptVector(ctx, tx, s); err != nil {
				return err
			}
			manual.Match = s.Match
			// A tag on a video never makes it an ordinary photo.
			if mode == "photo" {
				tagged = false
			}
		}
		if positive {
			if s.Match != nil || !tagged || mode == "photo" && !embedded {
				pos = append(pos, manual)
			} else if !sel.All {
				pos = append(pos, ordinary)
			}
		} else {
			if tagged && sel.All {
				pos = append(pos, ordinary)
			}
			neg = append(neg, manual)
		}
	}
	// Replace the precise media instant in either class. Other timestamps on
	// the same video and all unrelated exceptions keep their current order.
	replace := func(s ConceptSample) bool { k, err := checkedMoment(mode, s); return err == nil && selected[k] }
	sel.Positives = append(slices.DeleteFunc(sel.Positives, replace), pos...)
	sel.Negatives = append(slices.DeleteFunc(sel.Negatives, replace), neg...)
	return nil
}

// Only called after ResolveConceptSamples has confirmed library membership
// and media type. Index each new photo once using the normal image pipeline.
func prepareManualPhotos(ctx context.Context, db *sql.DB, samples []ConceptSample, log func(string)) error {
	model := TextSearchModel()
	ready := false
	for _, s := range samples {
		if !s.Manual || s.Match != nil {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		ok, err := media.HasEmbedding(db, s.Path, model.ID)
		if err != nil {
			return err
		}
		if ok {
			continue
		}
		if !ready {
			if err := EnsureModels(ctx, log, model.ID); err != nil {
				return err
			}
			ready = true
		}
		log("Embedding photo " + filepath.Base(s.Path))
		local, cleanup, err := localizeItem(ctx, s.Path)
		if err != nil {
			return err
		}
		_, saved, err := embedForQueryAt(ctx, db, model, s.Path, local)
		cleanup()
		if err == nil && !saved {
			err = media.ErrEmbeddingUntracked
		}
		if err != nil {
			return fmt.Errorf("could not index photo %q: %w", filepath.Base(s.Path), err)
		}
	}
	return nil
}
