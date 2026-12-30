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
	scoped, err := tagConceptFiles(ctx, db, "video", m.Concept)
	if err != nil {
		return source, false, err
	}
	scoped.model = m.file
	scoped.selection = filepath.Join(filepath.Dir(scoped.selection), "script-"+filepath.Base(scoped.selection))
	if m.FeedbackLibrary != "" && m.FeedbackLibrary != filepath.Base(scoped.selection) {
		return source, false, nil
	}
	return scriptConcept{scoped, m.Models.Temporal.valid(4096), examples, m.Concept}, true, nil
}

func findScriptConcept(ctx context.Context, db *sql.DB, phrase string) (scriptConcept, error) {
	for _, m := range loadVideoConcepts(conceptDirectory("video")) {
		if m.Concept == phrase {
			source, ok, err := scriptSource(ctx, db, m)
			if err != nil {
				return scriptConcept{}, err
			}
			if ok {
				return source, nil
			}
		}
	}
	return scriptConcept{}, errors.New("choose an existing trained concept in this library")
}

func (s scriptConcept) add(ctx context.Context, q *jobqueue.Queue, positive bool, items []ConceptSample) (TagConcept, error) {
	old, err := s.files.read(q)
	if err != nil {
		return TagConcept{}, err
	}
	if conceptBusy(old) {
		return TagConcept{}, errors.New("this concept is already queued or training")
	}
	sel := ConceptSelection{Label: s.phrase, Phrase: s.phrase, Temporal: s.temporal}
	if old.Selection != nil {
		sel.Positives = old.Selection.Positives
		sel.Negatives = old.Selection.Negatives
	}
	if err := mergeConceptExamples(ctx, q.Db, "video", &sel, positive, items); err != nil {
		return TagConcept{}, err
	}
	// A phrase may also be a real tag. Script feedback never depends on
	// a matching assignment or on the contents of that tag.
	for i := range sel.Positives {
		sel.Positives[i].Manual = true
		sel.Positives[i].Tag = ""
	}
	return s.files.enqueue(q, "video", sel, old.JobID, 0, true)
}

func (s scriptConcept) readExamples() ([]conceptExample, string, string, error) {
	raw, err := os.ReadFile(s.files.model)
	if err != nil {
		return nil, "", "", err
	}
	current := fmt.Sprintf("%x", sha256.Sum256(raw))
	var model videoConcept
	if json.Unmarshal(raw, &model) != nil || !model.compatible("video") || model.Concept != s.phrase {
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
	result["feedbackSource"], _ = json.Marshal(origin)
	result["feedbackLibrary"], _ = json.Marshal(filepath.Base(s.files.selection))
	return json.Marshal(result)
}
