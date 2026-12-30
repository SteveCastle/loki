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
	"github.com/stevecastle/shrike/platform"
)

type conceptHead struct {
	Method  string
	Weights []float32
}
type videoConcept struct {
	Version, Dimensions                       int
	Concept, Encoder, Revision, Preprocessing string
	Models                                    struct{ Linear, Temporal conceptHead }
	words                                     []string
}

func (h conceptHead) valid(dim int) bool {
	if (h.Method != "prototype" && h.Method != "logistic") || len(h.Weights) != dim {
		return false
	}
	var norm float64
	for _, w := range h.Weights {
		norm += float64(w) * float64(w)
	}
	return norm > 1e-12 && !math.IsInf(norm, 0)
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
	entries, _ := os.ReadDir(dir)
	var out []videoConcept
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), ".json") || !e.Type().IsRegular() {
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
		if json.Unmarshal(data, &c) != nil || c.Version != 1 || c.Encoder != MomentMotionModel ||
			c.Revision != clipstralRevision || c.Dimensions != 1024 || c.Preprocessing != "center4-8fps-v1" ||
			!c.Models.Linear.valid(1024) {
			continue
		}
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
	temporal  []float32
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
			if !slices.Contains(m.names, c.Concept) {
				m.names = append(m.names, c.Concept)
			}
			// The intercept is constant across clips. The unit weight direction
			// ranks normalized motion vectors in the same order as the trained head.
			m.vectors = append(m.vectors, c.Models.Linear.Weights)
			m.weights = append(m.weights, share/float32(len(found)))
			if share > 0 && c.Models.Temporal.valid(4096) {
				m.temporal = c.Models.Temporal.Weights
			}
		}
	}
	if len(m.vectors) == 0 {
		return nil
	}
	if len(m.remaining) > 0 || len(m.vectors) != 1 {
		m.temporal = nil
	}
	return &m
}

func (q *MomentQuery) learnedMotion() *learnedMotion {
	if q.Scope == "frames" || q.Scope == "transcript" {
		return nil
	}
	for _, term := range q.Terms {
		if term.Kind == "text" && term.Weight != 0 {
			dir := filepath.Join(platform.GetDataDir(), "video-concepts")
			if platform.UnderGoTest() {
				dir = filepath.Join(platform.StateDir(), "video-concepts")
			}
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
	hits, err := topMoments(ctx, db, MomentMotionModel, true, v, q)
	if err != nil {
		return nil, err
	}
	if q.Refine && len(hits) > 1 && len(m.temporal) > 0 && MomentMotionReady() {
		enc, err := NewMomentEncoder(ctx, MomentMotionModel, false)
		if err != nil {
			return nil, err
		}
		defer enc.Close()
		if err := rerankTemporalConcept(ctx, hits, enc, m.temporal); err != nil {
			return nil, err
		}
	}
	m.label(hits)
	return hits, nil
}
