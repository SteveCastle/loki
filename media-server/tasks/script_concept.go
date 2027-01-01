package tasks

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/stevecastle/shrike/jobqueue"
)

// The standalone trainer publishes a phrase-named classifier plus a local
// feature archive. Never infer training examples from a classifier alone.
// Keep feedback paths library-specific and out of the search artifact.
type scriptConcept struct {
	files    conceptFiles
	temporal bool
	examples string
	phrase   string
	original string
}

func scriptSource(ctx context.Context, db *sql.DB, m videoConcept) (scriptConcept, bool, error) {
	var source scriptConcept
	name := filepath.Base(m.file)
	key, err := hex.DecodeString(strings.TrimSuffix(name, ".json"))
	if err != nil || len(key) != sha256.Size {
		return source, false, nil
	}
	examples := filepath.Join(filepath.Dir(m.file), "examples", name)
	if info, e := os.Lstat(examples); e != nil || !info.Mode().IsRegular() || info.Size() > 256<<20 {
		return source, false, nil
	}
	scoped, err := tagConceptFiles(ctx, db, "video", m.original)
	if err != nil {
		return source, false, err
	}
	scoped.model = m.file
	scoped.selection = filepath.Join(filepath.Dir(scoped.selection), "script-"+filepath.Base(scoped.selection))
	if m.FeedbackLibrary != "" && m.FeedbackLibrary != filepath.Base(scoped.selection) {
		return source, false, nil
	}
	return scriptConcept{scoped, m.Models.Temporal.valid(4096), examples, m.Concept, m.original}, true, nil
}

// A script selection is keyed by library and original phrase. A different
// label links it to a library tag without copying or renaming the classifier.
func (s scriptConcept) label(status TagConcept) string {
	if status.Selection != nil && status.Selection.Phrase == s.phrase && status.Selection.Label != "" {
		return status.Selection.Label
	}
	return s.original
}

func lookupScriptConcept(ctx context.Context, q *jobqueue.Queue, label string, linkedOnly bool) (scriptConcept, bool, error) {
	for _, m := range loadVideoConcepts(conceptDirectory("video")) {
		source, ok, err := scriptSource(ctx, q.Db, m)
		if err != nil {
			return scriptConcept{}, false, err
		}
		if !ok {
			continue
		}
		status, err := source.files.read(q)
		if err != nil {
			return scriptConcept{}, false, err
		}
		if source.label(status) == label && (!linkedOnly || label != source.original) {
			return source, true, nil
		}
	}
	return scriptConcept{}, false, nil
}

func findScriptConcept(ctx context.Context, q *jobqueue.Queue, label string) (scriptConcept, error) {
	source, ok, err := lookupScriptConcept(ctx, q, label, false)
	if err == nil && !ok {
		err = errors.New("choose an existing trained concept in this library")
	}
	return source, err
}

func (s scriptConcept) add(ctx context.Context, q *jobqueue.Queue, positive bool, items []ConceptSample) (TagConcept, error) {
	old, err := s.files.read(q)
	if err != nil {
		return TagConcept{}, err
	}
	sel := ConceptSelection{Label: s.label(old), Phrase: s.phrase, Temporal: s.temporal}
	if old.Selection != nil {
		sel.All = old.Selection.All
		sel.Positives = old.Selection.Positives
		sel.Negatives = old.Selection.Negatives
	}
	if err := mergeConceptExamples(ctx, q.Db, "video", &sel, positive, items); err != nil {
		return TagConcept{}, err
	}
	if sel.Label != s.original {
		return s.queueLinked(ctx, q, sel, old.JobID, true)
	}
	// A phrase may also be a real tag. Script feedback never depends on
	// a matching assignment or on the contents of that tag.
	for i := range sel.Positives {
		sel.Positives[i].Manual = true
		sel.Positives[i].Tag = ""
	}
	return s.files.enqueue(q, "video", sel, old.JobID, 0, true, true)
}

func (s scriptConcept) queueLinked(ctx context.Context, q *jobqueue.Queue, sel ConceptSelection, expectedID string, feedback bool) (TagConcept, error) {
	if sel.Phrase != s.phrase || sel.Temporal != s.temporal {
		return TagConcept{}, errors.New("keep the linked concept's original phrase and motion setting")
	}
	before := len(sel.Negatives)
	neg, err := currentConceptNegatives(ctx, q.Db, "video", sel.Label, sel.Negatives)
	if err != nil {
		return TagConcept{}, err
	}
	sel.Negatives = neg
	if !sel.All && len(sel.Positives)+len(neg) == 0 {
		return TagConcept{}, errors.New("select at least one additional example")
	}
	return s.files.enqueue(q, "video", sel, expectedID, before-len(neg), true, feedback)
}

func (s scriptConcept) readExamples() ([]conceptExample, string, string, error) {
	raw, err := os.ReadFile(s.files.model)
	if err != nil {
		return nil, "", "", err
	}
	current := fmt.Sprintf("%x", sha256.Sum256(raw))
	var model videoConcept
	if json.Unmarshal(raw, &model) != nil || !model.compatible("video") || model.Concept != s.original {
		return nil, "", "", errors.New("script model changed")
	}
	origin := model.FeedbackSource
	if origin == "" {
		origin = current
	}
	data, err := os.ReadFile(s.examples)
	if err != nil {
		return nil, "", "", err
	}
	var base struct {
		Version, Dimensions                                    int
		Concept, Encoder, Revision, Preprocessing, ModelSHA256 string
		Examples                                               []struct {
			Positive         *bool
			Linear, Temporal []float32
		}
	}
	if json.Unmarshal(data, &base) != nil || base.ModelSHA256 != origin || base.Version != model.Version || base.Concept != model.Concept ||
		base.Dimensions != model.Dimensions || base.Encoder != model.Encoder || base.Revision != model.Revision || base.Preprocessing != model.Preprocessing ||
		len(base.Examples) == 0 {
		return nil, "", "", errors.New("the cached examples do not match this script model. Export them again from the training folder")
	}
	rows := make([]conceptExample, 0, len(base.Examples))
	valid := func(v []float32, dim int) bool {
		if len(v) != dim {
			return false
		}
		var norm float64
		for _, x := range v {
			norm += float64(x) * float64(x)
		}
		return norm > 0.999 && norm < 1.001
	}
	for _, e := range base.Examples {
		if e.Positive == nil || !valid(e.Linear, model.Dimensions) || s.temporal && !valid(e.Temporal, 4096) {
			return nil, "", "", errors.New("invalid cached script example")
		}
		rows = append(rows, conceptExample{*e.Positive, e.Linear, e.Temporal})
	}
	return rows, origin, current, nil
}

// Preserve the original archive identity across successive feedback runs.
// Only the digests go in the model. The feature archive stays unchanged.
func (s scriptConcept) bind(model []byte, origin, current string) ([]byte, error) {
	latest, err := os.ReadFile(s.files.model)
	if err != nil {
		return nil, err
	}
	if fmt.Sprintf("%x", sha256.Sum256(latest)) != current {
		return nil, errors.New("the script model changed during training. Try again")
	}
	var result map[string]json.RawMessage
	if err = json.Unmarshal(model, &result); err != nil {
		return nil, err
	}
	// Keep the archive identity stable even after the search trigger changes.
	if s.original != s.phrase {
		delete(result, "Concept")
		result["concept"], _ = json.Marshal(s.original)
	}
	result["feedbackSource"], _ = json.Marshal(origin)
	result["feedbackLibrary"], _ = json.Marshal(filepath.Base(s.files.selection))
	return json.Marshal(result)
}
