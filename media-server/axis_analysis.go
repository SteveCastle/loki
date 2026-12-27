package main

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"net/http"
	"sort"
	"strings"

	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

const axisSampleSize = 2048
const axisBins = 4096

type axisExample struct {
	Path  string  `json:"path"`
	Score float32 `json:"score"`
}

type axisStats struct {
	Pair         [2]string     `json:"pair"`
	Distance     float64       `json:"distance"`
	Fraction     float64       `json:"fraction"`
	Percentile   float64       `json:"percentile"`
	Source       float32       `json:"source"`
	Low          []axisExample `json:"low"`
	High         []axisExample `json:"high"`
	Histogram    []int         `json:"histogram"`
	Points       []float32     `json:"points"`
	Correlations []*float64    `json:"correlations"`
	direction    []float32
	mean, rank   float64
	cross        []float64
}

type axisSuggestion struct {
	Pair      [2]string `json:"pair"`
	Alignment float64   `json:"alignment"`
	Component int       `json:"component"`
}

type axisSummary struct {
	Count         int              `json:"count"`
	Paths         []string         `json:"paths"`
	Axes          []*axisStats     `json:"axes"`
	PCA           [3]float64       `json:"pca"`
	Suggestions   []axisSuggestion `json:"suggestions"`
	Skipped       [][2]string      `json:"skipped"`
	TotalVariance float64          `json:"totalVariance"`
}

func axisDirection(left, right []float32) ([]float32, float64) {
	diff := make([]float32, len(left))
	var squared float64
	for i, x := range left {
		diff[i] = right[i] - x
		squared += float64(diff[i]) * float64(diff[i])
	}
	if squared < 1e-12 {
		return nil, 0
	}
	// Unit endpoints: half the squared chord length is cosine distance.
	return embedvec.Normalize(diff), squared / 2
}

func (s *semanticExplorer) axisAnalysis(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Path, Scope, Query string
		Neighbors          int
	}
	if !semanticPost(w, r, &req) {
		return
	}
	ctx, m := r.Context(), tasks.TextSearchModel()
	source, err := s.image(m, req.Path)
	if err != nil {
		httpError(w, err.Error(), 404)
		return
	}
	words, err := s.vocabulary(ctx, m)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	custom, err := s.customAxes(ctx, m.ID)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	var paths []string
	switch req.Scope {
	case "library":
	case "filter":
		if strings.TrimSpace(req.Query) == "" {
			httpError(w, "Enter a library query.", 400)
			return
		}
		paths, err = media.GetPathsByQuery(s.db, req.Query)
		if err != nil {
			httpError(w, err.Error(), 400)
			return
		}
	case "neighbors":
		if req.Neighbors < 2 || req.Neighbors > axisSampleSize {
			httpError(w, "Choose 2 to 2048 neighbors.", 400)
			return
		}
		hits, err := tasks.SearchByVector(s.db, m.ID, source, req.Neighbors+1)
		if err != nil {
			httpError(w, err.Error(), 500)
			return
		}
		for _, h := range semanticHits(hits, req.Path, req.Neighbors) {
			paths = append(paths, h.Path)
		}
	default:
		httpError(w, "Unknown comparison group.", 400)
		return
	}

	pairs := append(custom, semanticAxes...)
	result := newAxisSummary(source, words, pairs)
	if len(result.Axes) == 0 {
		httpError(w, "No usable axes yet. Prepare concepts in Semantic Explorer.", 422)
		return
	}
	err = result.measure(ctx, source, func(visit func(string, []float32)) error {
		if req.Scope != "library" {
			for lo := 0; lo < len(paths); lo += 500 {
				if err := ctx.Err(); err != nil {
					return err
				}
				chunk := paths[lo:min(lo+500, len(paths))]
				vs, err := media.GetEmbeddingsForPaths(s.db, m.ID, chunk)
				if err != nil {
					return err
				}
				for _, p := range chunk {
					visit(p, vs[p])
				}
			}
			return nil
		}
		rows, err := s.db.QueryContext(ctx, "SELECT media_path,vector FROM media_embedding WHERE model=? AND dim=? ORDER BY rowid", m.ID, m.Dim)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var p string
			var b []byte
			if err := rows.Scan(&p, &b); err != nil {
				return err
			}
			if v, err := embedvec.Decode(b); err == nil {
				visit(p, v)
			}
		}
		return rows.Err()
	}, words, pairs)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	if result.Count < 2 {
		httpError(w, fmt.Sprintf("Found %d usable items. Choose a group with at least two indexed items.", result.Count), 422)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, result)
}

func newAxisSummary(source []float32, words []concept, pairs [][2]string) *axisSummary {
	vectors := map[string][]float32{}
	for _, c := range words {
		vectors[c.Label] = c.vec
	}
	result := &axisSummary{Suggestions: []axisSuggestion{}, Skipped: [][2]string{}}
	for _, pair := range pairs {
		a, b := vectors[pair[0]], vectors[pair[1]]
		if a == nil || b == nil {
			result.Skipped = append(result.Skipped, pair)
			continue
		}
		direction, distance := axisDirection(a, b)
		if direction == nil {
			result.Skipped = append(result.Skipped, pair)
			continue
		}
		result.Axes = append(result.Axes, &axisStats{Pair: pair, Distance: distance, direction: direction, Source: embedvec.Cosine(source, direction), Histogram: make([]int, axisBins), cross: make([]float64, len(result.Axes)+1)})
	}
	return result
}

// All scalar statistics use the entire group. Only PCA and plotting need
// retained rows, selected by deterministic reservoir sampling.
func (r *axisSummary) measure(ctx context.Context, source []float32, scan func(func(string, []float32)) error, words []concept, pairs [][2]string) error {
	rng := rand.New(rand.NewSource(42))
	var sample [][]float32
	mean := make([]float64, len(source))
	delta := make([]float64, len(r.Axes))
	var total float64
	err := scan(func(path string, v []float32) {
		if !validSemanticVector(v, len(source)) {
			return
		}
		x := embedvec.Normalize(v)
		r.Count++
		n := float64(r.Count)
		// Welford updates for the trace and the triangular covariance matrix.
		for j, val := range x {
			d := float64(val) - mean[j]
			mean[j] += d / n
			total += d * (float64(val) - mean[j])
		}
		for i, a := range r.Axes {
			score := embedvec.Cosine(x, a.direction)
			delta[i] = float64(score) - a.mean
			a.mean += delta[i] / n
			for j := 0; j <= i; j++ {
				a.cross[j] += delta[j] * (float64(score) - a.mean)
			}
			if score < a.Source {
				a.rank++
			} else if score == a.Source {
				a.rank += 0.5
			}
			bin := int((float64(score) + 1) * (axisBins / 2))
			a.Histogram[min(axisBins-1, max(0, bin))]++
			item := axisExample{path, score}
			a.Low = keepExtreme(a.Low, item, false)
			a.High = keepExtreme(a.High, item, true)
		}
		if r.Count <= axisSampleSize {
			sample = append(sample, x)
			r.Paths = append(r.Paths, path)
		} else if j := rng.Intn(r.Count); j < axisSampleSize {
			sample[j], r.Paths[j] = x, path
		}
	})
	if err != nil {
		return err
	}
	if r.Count < 2 {
		return nil
	}
	r.TotalVariance = total / float64(r.Count)
	for i, a := range r.Axes {
		a.Percentile = a.rank / float64(r.Count)
		if total > 0 {
			a.Fraction = a.cross[i] / total
		}
		for _, v := range sample {
			a.Points = append(a.Points, embedvec.Cosine(v, a.direction))
		}
		a.Correlations = make([]*float64, len(r.Axes))
		for j, b := range r.Axes {
			denom := math.Sqrt(a.cross[i] * b.cross[j])
			if denom > 0 {
				corr := r.Axes[max(i, j)].cross[min(i, j)] / denom
				corr = min(1, max(-1, corr))
				a.Correlations[j] = &corr
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if total > 0 {
		comps, variance := embedvec.PrincipalDirections3(sample)
		r.PCA = variance
		r.discover(comps, words, pairs)
	}
	return nil
}

func keepExtreme(items []axisExample, item axisExample, high bool) []axisExample {
	const k = 4
	i := 0
	for i < len(items) && ((high && items[i].Score >= item.Score) || (!high && items[i].Score <= item.Score)) {
		i++
	}
	if i >= k {
		return items
	}
	if len(items) < k {
		items = append(items, item)
	}
	copy(items[i+1:], items[i:])
	items[i] = item
	return items
}

// Shortlist opposite ends of each component, then rank pairs by alignment
// of the unit text difference, excluding saved and already suggested pairs.
func (r *axisSummary) discover(comps [][]float64, words []concept, pairs [][2]string) {
	used := map[[2]string]bool{}
	for _, p := range pairs {
		used[p] = true
	}
	type candidate struct {
		concept
		score float64
	}
	for k, pc := range comps {
		if r.PCA[k] < 1e-8 {
			continue
		}
		list := make([]candidate, len(words))
		for i, c := range words {
			list[i].concept = c
			for j, x := range c.vec {
				list[i].score += pc[j] * float64(x)
			}
		}
		sort.SliceStable(list, func(i, j int) bool { return list[i].score < list[j].score })
		best := axisSuggestion{Component: k + 1}
		n := min(16, len(list)/2)
		for _, left := range list[:n] {
			for _, right := range list[len(list)-n:] {
				p := [2]string{left.Label, right.Label}
				if used[p] || used[[2]string{p[1], p[0]}] {
					continue
				}
				_, distance := axisDirection(left.vec, right.vec)
				if distance == 0 {
					continue
				}
				alignment := (right.score - left.score) / math.Sqrt(2*distance)
				if alignment > best.Alignment {
					best.Pair = p
					best.Alignment = min(1, alignment)
				}
			}
		}
		if best.Alignment > 0 {
			used[best.Pair] = true
			r.Suggestions = append(r.Suggestions, best)
		}
	}
}
