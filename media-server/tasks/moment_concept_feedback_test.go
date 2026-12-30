package tasks

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"reflect"
	"strings"
	"testing"
)

type feedbackEncoder struct {
	MomentEncoder
	encoded int
	closed  bool
}

func (e *feedbackEncoder) Video(_ [][]byte) ([]float32, error) {
	e.encoded++
	v := make([]float32, temporalConceptDim)
	v[2] = 1
	return v, nil
}
func (e *feedbackEncoder) Close() { e.closed = true }

func feedbackReader(e *feedbackEncoder) conceptClipReader {
	return conceptClipReader{
		open: func(context.Context) (MomentEncoder, error) { return e, nil },
		probe: func(_ context.Context, path string) (int64, error) {
			if path == "missing.mp4" {
				return 0, os.ErrNotExist
			}
			return 10000, nil
		},
		decode: func(_ context.Context, path string, start, span int64, _ float64, visit func(int64, []byte) error) error {
			if path == "broken.mp4" {
				return errors.New("unreadable")
			}
			if err := visit(start, []byte{1}); err != nil {
				return err
			}
			return visit(start+span/2, []byte{2})
		},
	}
}

func feedbackBase() []conceptExample {
	rows := make([]conceptExample, 3)
	for i := range rows {
		rows[i] = conceptExample{positive: i == 0, linear: make([]float32, 1024), temporal: make([]float32, 4096)}
		rows[i].linear[i] = 1
		rows[i].temporal[i] = 1
	}
	return rows
}

func TestConceptFeedbackFit(t *testing.T) {
	for _, positive := range []bool{false, true} {
		for _, temporal := range []bool{false, true} {
			t.Run(map[bool]string{true: "positive", false: "negative"}[positive]+map[bool]string{true: " temporal", false: " linear"}[temporal], func(t *testing.T) {
				original := feedbackBase()
				// The caller owns the full backing array, including unused capacity.
				base := original[:2]
				ts := 4.25
				samples := []ConceptSample{{Path: "missing.mp4", Positive: positive}, {Path: "motion.mp4", TimeStamp: &ts, Positive: positive}}
				before, _ := json.Marshal(samples)
				total := 3
				if temporal {
					total++
				}
				last := -1
				var messages []string
				progress := func(done, max int, message string) {
					if max != total || done < last || done > max || message == "" {
						t.Fatalf("progress %d/%d: %q", done, max, message)
					}
					last = done
					messages = append(messages, message)
				}
				e := new(feedbackEncoder)
				data, err := feedbackReader(e).fit(t.Context(), samples, "movement", temporal, base, progress)
				if err != nil {
					t.Fatal(err)
				}
				if last != total || !e.closed || e.encoded != map[bool]int{true: 6, false: 1}[temporal] || !strings.Contains(strings.Join(messages, "\n"), "Skipped video") {
					t.Fatal(e, messages)
				}
				after, _ := json.Marshal(samples)
				if !reflect.DeepEqual(original, feedbackBase()) || !bytes.Equal(before, after) {
					t.Fatal("mutated caller's vectors or samples")
				}
				var model videoConcept
				if err := json.Unmarshal(data, &model); err != nil || !model.compatible("video") || model.Concept != "movement" || bytes.Contains(data, []byte(".mp4")) {
					t.Fatal("invalid model", err)
				}
				check := func(h conceptHead) {
					if h.Method != "logistic" || h.Weights[0] <= 0 || h.Weights[1] >= 0 || h.Weights[2] == 0 || (h.Weights[2] > 0) != positive {
						t.Fatal("head did not learn both original classes and the new feedback")
					}
				}
				check(model.Models.Linear)
				if temporal {
					if !model.Models.Temporal.valid(4096) {
						t.Fatal("missing temporal head")
					}
					check(model.Models.Temporal)
				} else if model.Models.Temporal.Weights != nil {
					t.Fatal("unexpected temporal head")
				}
			})
		}
	}
}

func TestConceptFeedbackRejectUnusableClips(t *testing.T) {
	ctx := t.Context()
	base := feedbackBase()[:2]
	for _, samples := range [][]ConceptSample{nil, {{Path: "missing.mp4"}, {Path: "broken.mp4", Positive: true}}} {
		data, err := feedbackReader(new(feedbackEncoder)).fit(ctx, samples, "test", false, base, nil)
		if data != nil || err == nil || !strings.Contains(err.Error(), "Previous model unchanged") {
			t.Fatal("no usable feedback must prevent publication", err)
		}
	}
	for _, positive := range []bool{false, true} {
		samples := []ConceptSample{{Path: "motion.mp4", Positive: positive}}
		if data, err := feedbackReader(new(feedbackEncoder)).fit(ctx, samples, "test", false, nil, nil); err == nil || data != nil {
			t.Fatal("one-sided training without base was accepted")
		}
		if data, err := fitVideoConceptWithExamples(ctx, samples, "test", false, base[:1], nil); err == nil || data != nil || !strings.Contains(err.Error(), "cached") {
			t.Fatal("one-sided base was accepted", err)
		}
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := fitVideoConceptWithExamples(canceled, []ConceptSample{{Path: "motion.mp4"}}, "test", false, base, nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
