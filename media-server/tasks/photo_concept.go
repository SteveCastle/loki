package tasks

import (
	"context"
	"database/sql"
	"math"

	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/mediaext"
)

// Use the same phrase matching and term weights in both modes, but never
// compare a motion classifier to a photo vector or a video poster frame.
func learnedPhoto(terms []QueryTerm) *learnedMotion {
	for _, term := range terms {
		if term.Kind == "text" && term.Weight != 0 {
			return matchVideoConcepts(terms, loadConcepts(conceptDirectory("photo"), "photo"))
		}
	}
	return nil
}

func (m *learnedMotion) photoSearch(ctx context.Context, db *sql.DB, limit int, allow PathSet, shared bool) ([]SimilarHit, error) {
	if limit <= 0 {
		return nil, nil
	}
	q := MomentQuery{Limit: limit}
	hits, err := q.classifiedPhotos(ctx, db, m, func(path string) bool { _, ok := allow[path]; return allow == nil || ok }, shared)
	if err != nil {
		return nil, err
	}
	out := make([]SimilarHit, len(hits))
	for i, h := range hits {
		out[i] = SimilarHit{Path: h.Path, Score: h.Score}
	}
	return out, nil
}

type photoRanker func() func([]float32) (float32, bool)

func (m *learnedMotion) singleClassifier() bool {
	return len(m.required) == 1 && len(m.vectors) == 1 && len(m.remaining) == 0
}

// Full-precision equivalent of classify for normalized photos and refined
// video frames. Preserve the decision boundary even in a blended query.
func (m *learnedMotion) classifyPhoto(x []float32) (float32, bool) {
	if len(m.required) == 0 {
		return 0, true
	}
	margin := math.Inf(1)
	for _, head := range m.required {
		if len(head.Weights) != len(x) {
			return 0, false
		}
		value := float64(embedvec.Cosine(head.Weights, x)) + head.Bias
		if value < 0 {
			return 0, false
		}
		margin = min(margin, value)
	}
	return classifierConfidence(margin)
}

func (q MomentQuery) classifiedPhotos(ctx context.Context, db *sql.DB, m *learnedMotion, keep func(string) bool, shared bool) ([]MomentHit, error) {
	vecs, weights := m.vectors, m.weights
	model := TextSearchModel()
	// Everything already encoded the entire prompt in this space, including
	// any timestamped reference. Don't encode the description a second time.
	reuse := !shared && q.frameQuery != nil && model.ID == q.FrameModel
	if !reuse && len(m.remaining) > 0 {
		// Reference paths without text must still be resolved in the same
		// multimodal space as the trained classifier.
		for _, t := range m.remaining {
			var v []float32
			var err error
			switch t.Kind {
			case "image":
				v, err = ImageQueryVectorForBytes(ctx, model, t.Image)
			case "path":
				v, err = ImageQueryVectorForPath(ctx, db, model, t.Value)
			case "text":
				v, _, err = TextQueryVector(ctx, t.Value)
			}
			if err != nil {
				return nil, err
			}
			vecs = append(vecs, v)
			weights = append(weights, t.Weight)
		}
	}
	var score func() func([]float32) float32
	if shared {
		var pos, neg [][]float32
		var pw, nw []float32
		for i, v := range vecs {
			if w := weights[i]; w > 0 {
				pos = append(pos, embedvec.Normalize(v))
				pw = append(pw, w)
			} else if w < 0 {
				neg = append(neg, embedvec.Normalize(v))
				nw = append(nw, -w)
			}
		}
		sq, err := embedvec.NewSharedQuery(pos, pw, neg, nw, embedvec.DefaultSharedBeta, embedvec.DefaultSharedLambda)
		if err != nil {
			return nil, err
		}
		score = sq.Scorer
	} else {
		v := q.frameQuery
		if !reuse {
			var err error
			v, err = embedvec.Combine(vecs, weights)
			if err != nil {
				return nil, err
			}
		}
		score = func() func([]float32) float32 { return func(x []float32) float32 { return embedvec.Cosine(v, x) } }
	}
	// Apply every positive classifier before ranking, including when a filter
	// or a strongly weighted description would otherwise swamp the top results.
	rank := func() func([]float32) (float32, bool) {
		similarity := score()
		return func(x []float32) (float32, bool) {
			if len(x) != model.Dim {
				return 0, false
			}
			if confidence, ok := m.classifyPhoto(x); !ok || m.singleClassifier() {
				return confidence, ok
			}
			return similarity(x), true
		}
	}
	return q.rankPhotos(ctx, db, model, nil, true, func(path string) bool { return keep(path) && mediaext.IsImage(path) }, rank)
}
