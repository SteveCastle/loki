package tasks

import (
	"container/heap"
	"math"
	"slices"
)

// Gaussian soft suppression. At the default width the penalty at 2, 4, 8 and 12 seconds is
// approximately 63%, 47%, 14% and 2%. Truncate at four standard deviations.
type motionFalloff int64 // milliseconds until the full score is restored

func (width motionFalloff) motionRank(score float32, gap int64) float32 {
	if gap >= int64(width) {
		return score
	}
	z := 4 * float64(gap) / float64(width)
	// Subtract rather than multiply so a negative cosine never improves.
	magnitude := math.Abs(float64(score))
	return score - float32(0.70*magnitude*math.Exp(-0.5*z*z))
}

type motionCandidate struct {
	hit  *MomentHit
	rank float32
}

type motionQueue []motionCandidate

func (q motionQueue) Len() int { return len(q) }
func (q motionQueue) Less(i, j int) bool {
	if q[i].rank != q[j].rank {
		return q[i].rank > q[j].rank
	}
	return betterMoment(*q[i].hit, *q[j].hit)
}
func (q motionQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *motionQueue) Push(x any)   { *q = append(*q, x.(motionCandidate)) }
func (q *motionQueue) Pop() any {
	n := len(*q) - 1
	v := (*q)[n]
	*q = (*q)[:n]
	return v
}

// Select from the oversampled pool before applying the result limit. Only
// already selected timestamps can push another result down. Recheck the
// current leader lazily: a queued rank is an upper bound since adding a
// neighbor can only decrease the distance. Never compound penalties.
func (width motionFalloff) rankMoments(hits []MomentHit, limit int) []MomentHit {
	if width <= momentSpacingMS || !slices.ContainsFunc(hits, func(h MomentHit) bool { return h.ConceptMode == "video" }) {
		return distinctMoments(hits, limit)
	}
	q := make(motionQueue, len(hits))
	for i := range hits {
		q[i] = motionCandidate{&hits[i], hits[i].Score}
	}
	heap.Init(&q)
	// The existing two-second exclusion guarantees at most one winner
	// per bin. Look only in the fixed neighborhood, even for long videos.
	type key struct {
		path string
		bin  int64
	}
	radius := (int64(width) + momentSpacingMS - 1) / momentSpacingMS
	out := make([]MomentHit, 0, min(limit, len(hits)))
	used := make(map[key]*MomentHit, cap(out))
	for len(q) > 0 && len(out) < limit {
		h := q[0].hit
		bin := h.TimeMS / momentSpacingMS
		gap := int64(width)
		for i := bin - radius; i <= bin+radius; i++ {
			if other := used[key{h.Path, i}]; other != nil {
				d := absMillis(h.TimeMS - other.TimeMS)
				if d < momentSpacingMS || h.ConceptMode == "video" || other.ConceptMode == "video" {
					gap = min(gap, d)
				}
			}
		}
		if gap < momentSpacingMS {
			heap.Pop(&q)
			continue
		}
		rank := width.motionRank(h.Score, gap)
		if rank < q[0].rank {
			q[0].rank = rank
			heap.Fix(&q, 0)
			continue
		}
		heap.Pop(&q)
		used[key{h.Path, bin}] = h
		selected := *h
		if rank != h.Score {
			selected.setRank(rank)
		}
		out = append(out, selected)
	}
	return out
}

// Refinement runs on a single motion track before fusion. Start its new
// ranking from the original measurements, including offline fallbacks.
func restoreMotionScores(hits []MomentHit) {
	for i := range hits {
		if score := hits[i].SimilarityScore; score != nil {
			hits[i].Score = *score
			hits[i].SimilarityScore = nil
		}
	}
}
