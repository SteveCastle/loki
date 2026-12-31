package tasks

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/stevecastle/shrike/jobqueue"
)

// Trigger overrides are keyed by installed artifact, never by user input.
// A single atomic write updates search and the editor without rewriting model
// weights, resetting the training date, or invalidating a Python archive hash.
func triggerPath(model string) string {
	return filepath.Join(filepath.Dir(model), "triggers", filepath.Base(model)+".txt")
}

func conceptTrigger(model, fallback string) string {
	if raw, err := os.ReadFile(triggerPath(model)); err == nil && validConceptPhrase(string(raw)) {
		return string(raw)
	}
	return fallback
}

// Expose only summary information. Paths, training examples and learned
// weights stay on the server.
type ManagedConcept struct {
	ID        string             `json:"id"`
	Mode      string             `json:"mode"`
	Origin    string             `json:"origin"`
	Label     string             `json:"label,omitempty"`
	Phrase    string             `json:"phrase"`
	Temporal  bool               `json:"temporal"`
	Busy      bool               `json:"busy"`
	State     *jobqueue.JobState `json:"state,omitempty"`
	TrainedAt string             `json:"trainedAt,omitempty"`

	files   conceptFiles
	archive string
}

func (c *ManagedConcept) paths() []string {
	return []string{c.files.model, c.files.selection, triggerPath(c.files.model), c.archive}
}

// A stale browser tab must not be able to delete a replacement model or
// a selection from a different library. Recompute the ID before each edit.
func (c *ManagedConcept) identify(library string) error {
	h := sha256.New()
	fmt.Fprintf(h, "%s\x00%s\x00%s\x00%s", library, c.Mode, filepath.Base(c.files.model), c.Phrase)
	for _, path := range c.paths() {
		if path == "" {
			continue
		}
		info, err := os.Lstat(path)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() {
			return errors.New("invalid concept file")
		}
		fmt.Fprintf(h, "\x00%s\x00%d\x00%d", path, info.Size(), info.ModTime().UnixNano())
	}
	c.ID = fmt.Sprintf("%x", h.Sum(nil))
	return nil
}

func ListManagedConcepts(ctx context.Context, q *jobqueue.Queue, label string) ([]ManagedConcept, error) {
	var library string
	if err := q.Db.QueryRowContext(ctx, "SELECT file FROM pragma_database_list WHERE name='main'").Scan(&library); err != nil {
		return nil, err
	}
	out := []ManagedConcept{}
	wanted := tagConceptName(library, label)
	add := func(c ManagedConcept, status TagConcept) error {
		if label != "" && label != c.Label {
			return nil
		}
		c.State, c.Busy = status.State, conceptBusy(status)
		if err := c.identify(library); err != nil {
			return err
		}
		out = append(out, c)
		return nil
	}
	for _, mode := range []string{"photo", "video"} {
		dir := conceptDirectory(mode)
		// Include pending and unsuccessful first runs even before a classifier
		// exists. Validate the library key for each saved tag selection.
		selections := filepath.Join(dir, "selections")
		entries, err := os.ReadDir(selections)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		for _, e := range entries {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			name := e.Name()
			if label != "" && name != wanted {
				continue
			}
			if !e.Type().IsRegular() || !strings.HasPrefix(name, "tag-") || !strings.HasSuffix(name, ".json") {
				continue
			}
			files := conceptFiles{filepath.Join(selections, name), filepath.Join(dir, name)}
			status, err := files.read(q)
			if err != nil || status.Selection == nil {
				continue
			}
			sel := status.Selection
			if label != "" && sel.Label != label {
				continue
			}
			if name != tagConceptName(library, sel.Label) {
				continue
			}
			c := ManagedConcept{Mode: mode, Origin: "tag", Label: sel.Label, Phrase: sel.Phrase, Temporal: sel.Temporal, TrainedAt: status.TrainedAt, files: files}
			if err := add(c, status); err != nil {
				return nil, err
			}
		}
		scripts := loadMatchingConcepts(dir, mode, func(name string) bool { return !strings.HasPrefix(name, "tag-") })
		for _, model := range scripts {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			info, err := os.Stat(model.file)
			if err != nil {
				continue
			}
			c := ManagedConcept{Mode: mode, Origin: "script", Phrase: model.Concept, Temporal: model.Models.Temporal.valid(4096), TrainedAt: info.ModTime().UTC().Format(time.RFC3339), files: conceptFiles{model: model.file}}
			var status TagConcept
			if mode == "video" {
				source, ok, err := scriptSource(ctx, q.Db, model)
				if err != nil {
					return nil, err
				}
				if ok {
					c.files, c.archive = source.files, source.examples
					status, err = source.files.read(q)
					if err != nil {
						return nil, err
					}
					if linked := source.label(status); linked != source.original {
						c.Label = linked
					}
				} else if model.FeedbackLibrary != "" {
					continue
				}
			}
			if err := add(c, status); err != nil {
				return nil, err
			}
		}
	}
	slices.SortFunc(out, func(a, b ManagedConcept) int {
		return strings.Compare(strings.ToLower(a.Phrase), strings.ToLower(b.Phrase))
	})
	return out, nil
}

// Mutation and feedback use the same lock order. No edit can race a job
// submission, overwrite a newly published model, or resurrect deleted picks.
func ChangeManagedConcept(ctx context.Context, q *jobqueue.Queue, mode, id, action, phrase string) error {
	feedbackWrites.Lock()
	defer feedbackWrites.Unlock()
	conceptWrites.Lock()
	defer conceptWrites.Unlock()
	all, err := ListManagedConcepts(ctx, q, "")
	if err != nil {
		return err
	}
	for _, c := range all {
		if c.ID != id || c.Mode != mode {
			continue
		}
		if c.Busy {
			return errors.New("wait for training and queued feedback to finish before changing this concept")
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		switch action {
		case "delete":
			return c.remove()
		case "rename":
			phrase = strings.TrimSpace(phrase)
			if !validConceptPhrase(phrase) {
				return errors.New("use a one-line search phrase up to 120 characters with a letter or number")
			}
			if phrase == c.Phrase {
				return nil
			}
			for _, other := range all {
				if other.Mode == mode && other.ID != id && slices.Equal(conceptWords(other.Phrase), conceptWords(phrase)) {
					return errors.New("another concept already uses this search phrase")
				}
			}
			if err := c.files.checkPhrase(mode, phrase); err != nil {
				return err
			}
			if c.TrainedAt == "" {
				status, err := c.files.read(q)
				if err != nil {
					return err
				}
				if status.Selection == nil {
					return errors.New("selection no longer available")
				}
				status.Selection.Phrase = phrase
				return c.files.store(conceptRevision{status.Selection, status.JobID}, nil)
			}
			return saveConceptFile(triggerPath(c.files.model), []byte(phrase))
		default:
			return errors.New("unknown concept change")
		}
	}
	return errors.New("the concept changed or is no longer available in this library. Refresh and try again")
}

// Move the exact installed files out of discovery first. If any file is
// locked, roll back before deleting anything. No media or tags are touched.
func (c ManagedConcept) remove() error {
	suffix := ".removing-" + uuid.NewString()
	var moved []string
	for _, path := range c.paths() {
		if path == "" {
			continue
		}
		err := os.Rename(path, path+suffix)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			for i := len(moved) - 1; i >= 0; i-- {
				err = errors.Join(err, os.Rename(moved[i]+suffix, moved[i]))
			}
			return err
		}
		moved = append(moved, path)
	}
	var err error
	for _, path := range moved {
		err = errors.Join(err, os.Remove(path+suffix))
	}
	return err
}
