package tasks

import (
	"context"
	"database/sql"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode"

	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
)

type conceptHead struct {
	Method  string
	Weights []float32
	Bias    float64
}
type videoConcept struct {
	FeedbackSource, FeedbackLibrary           string
	Version, Dimensions                       int
	Concept, Encoder, Revision, Preprocessing string
	Models                                    struct{ Linear, Temporal conceptHead }
	words                                     []string
	file                                      string
	original                                  string // stable name used by standalone training archives
}

func (h conceptHead) valid(dim int) bool {
	if (h.Method != "prototype" && h.Method != "logistic") || len(h.Weights) != dim {
		return false
	}
	var norm float64
	for _, w := range h.Weights {
		norm += float64(w) * float64(w)
	}
	return norm > 1e-12 && !math.IsInf(norm, 0) && !math.IsInf(h.Bias, 0) && !math.IsNaN(h.Bias)
}

func conceptWords(text string) []string {
	return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && !unicode.IsMark(r)
	})
}

// The trainer publishes small, self-contained JSON heads by atomic replacement.
// Read on demand so training or removing a concept takes effect on the next query.
// Model filenames never come from search terms.
func loadVideoConcepts(dir string) []videoConcept {
	return loadConcepts(dir, "video")
}

func (c videoConcept) compatible(mode string) bool {
	if c.Version != 1 || !c.Models.Linear.valid(c.Dimensions) {
		return false
	}
	if mode == "photo" {
		m := TextSearchModel()
		return c.Encoder == m.ID && (c.Revision == m.ID || c.Revision != "" && c.Revision == media.EmbeddingProfile(m.ID)) && c.Dimensions == m.Dim && c.Preprocessing == "media-embedding-v1"
	}
	return c.Encoder == MomentMotionModel && c.Revision == clipstralRevision && c.Dimensions == 1024 && c.Preprocessing == "center4-8fps-v1"
}

func loadConcepts(dir, mode string) []videoConcept {
	return loadMatchingConcepts(dir, mode, nil)
}

func loadMatchingConcepts(dir, mode string, include func(name string) bool) []videoConcept {
	entries, _ := os.ReadDir(dir)
	var out []videoConcept
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), ".json") || !e.Type().IsRegular() || include != nil && !include(e.Name()) {
			continue
		}
		info, err := e.Info()
		if err != nil || info.Size() > 1<<20 {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		var c videoConcept
		if json.Unmarshal(data, &c) != nil || !c.compatible(mode) {
			continue
		}
		c.file = filepath.Join(dir, e.Name())
		c.original = c.Concept
		c.Concept = conceptTrigger(c.file, c.Concept)
		c.words = conceptWords(c.Concept)
		if len(c.words) > 0 {
			out = append(out, c)
		}
	}
	// Prefer "hand wave" over a shorter concept called "hand".
	slices.SortStableFunc(out, func(a, b videoConcept) int { return len(b.words) - len(a.words) })
	return out
}

type learnedMotion struct {
	names     []string
	vectors   [][]float32
	weights   []float32
	remaining []QueryTerm
	temporal  conceptHead
	required  []conceptHead
}

// The trainer fits w·x + b on unit-length inputs. Cosine alone orders a
// single head correctly, but drops both its scale and its decision boundary.
// Require each positive classifier to accept the same window. Prototypes
// and negative blend terms only provide ranking information.
func (m *learnedMotion) classify(b []byte, length float64) (float32, bool) {
	if len(m.required) == 0 {
		return 0, true
	}
	margin := math.Inf(1)
	for _, head := range m.required {
		var dot float64
		for i, w := range head.Weights {
			dot += float64(w) * float64(int8(b[i]))
		}
		value := dot/length + head.Bias
		if value < 0 {
			return 0, false
		}
		margin = min(margin, value)
	}
	return classifierConfidence(margin)
}

// A bounded model score, not a calibrated probability of correctness.
func classifierConfidence(margin float64) (float32, bool) {
	if margin < 0 {
		return 0, false
	}
	return float32(1 / (1 + math.Exp(-margin))), true
}

func matchVideoConcepts(terms []QueryTerm, concepts []videoConcept) *learnedMotion {
	var m learnedMotion
	for _, t := range terms {
		if t.Kind != "text" || t.Weight == 0 {
			m.remaining = append(m.remaining, t)
			continue
		}
		words := conceptWords(t.Value)
		var rest []string
		var found []videoConcept
		for len(words) > 0 {
			var match *videoConcept
			for i := range concepts {
				c := &concepts[i]
				if len(c.words) > 0 && len(words) >= len(c.words) && slices.Equal(words[:len(c.words)], c.words) {
					match = c
					break
				}
			}
			if match == nil {
				rest = append(rest, words[0])
				words = words[1:]
				continue
			}
			words = words[len(match.words):]
			found = append(found, *match)
		}
		if len(found) == 0 {
			m.remaining = append(m.remaining, t)
			continue
		}
		share := t.Weight
		if len(rest) > 0 {
			// Keep the remaining description in the same Clipstral space, without
			// asking the base model to interpret a name it was never taught.
			share *= .65
			t.Weight -= share
			t.Value = strings.Join(rest, " ")
			m.remaining = append(m.remaining, t)
		}
		for _, c := range found {
			if share > 0 && c.Models.Linear.Method == "logistic" && !slices.Contains(m.names, c.Concept) {
				m.names = append(m.names, c.Concept)
				m.required = append(m.required, c.Models.Linear)
			}
			m.vectors = append(m.vectors, c.Models.Linear.Weights)
			m.weights = append(m.weights, share/float32(len(found)))
			if share > 0 && c.Models.Temporal.valid(4096) {
				m.temporal = c.Models.Temporal
			}
		}
	}
	if len(m.vectors) == 0 {
		return nil
	}
	if len(m.remaining) > 0 || len(m.vectors) != 1 {
		m.temporal = conceptHead{}
	}
	return &m
}

func (q *MomentQuery) learnedMotion() *learnedMotion {
	if q.Scope == "frames" || q.Scope == "transcript" {
		return nil
	}
	for _, term := range q.Terms {
		if term.Kind == "text" && term.Weight != 0 {
			dir := conceptDirectory("video")
			return matchVideoConcepts(q.Terms, loadVideoConcepts(dir))
		}
	}
	return nil
}

func (m *learnedMotion) label(hits []MomentHit) {
	name := strings.Join(m.names, ", ")
	for i := range hits {
		hits[i].Concept = name
	}
}

func (m *learnedMotion) exactSearch(ctx context.Context, db *sql.DB, q MomentQuery) ([]MomentHit, error) {
	v, err := embedvec.Combine(m.vectors, m.weights)
	if err != nil {
		return nil, err
	}
	limit := q.Limit
	var near momentHeap
	refine := q.Refine && len(m.temporal.Weights) > 0 && MomentMotionReady()
	if refine {
		q.Limit = max(q.Limit, temporalLeaders)
		if m.singleClassifier() && m.temporal.Method == "logistic" {
			q.temporalPool = &near
		}
	}
	hits, err := topMoments(ctx, db, MomentMotionModel, true, v, q)
	if err != nil {
		return nil, err
	}
	if refine && (len(hits) > 0 || len(near) > 0) {
		enc, err := NewMomentEncoder(ctx, MomentMotionModel, false)
		if err == nil {
			defer enc.Close()
			restoreMotionScores(hits)
			hits, err = m.rescoreTemporal(ctx, hits, distinctMoments(near, temporalMisses), enc, DecodeMoments, q.falloff)
			if err != nil {
				return nil, err
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	hits = hits[:min(limit, len(hits))]
	m.label(hits)
	return hits, nil
}
