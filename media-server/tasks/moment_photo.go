package tasks

import (
	"container/heap"
	"context"
	"database/sql"
	"errors"
	"sort"

	"github.com/stevecastle/shrike/embedindex"
	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/mediaext"
)

// Everything uses the ordinary photo index alongside timestamped video results.
// The general Video modes fall back to video thumbnails only when no eligible
// moment exists. Specific requests like speech-only must never do that.
func SearchMoments(ctx context.Context, db *sql.DB, q MomentQuery) ([]MomentHit, error) {
	everything := q.Scope == "everything"
	// Match once per query so a concurrent retrain cannot give the still
	// images and the frame scan different versions of the classifier.
	if everything || q.Scope == "frames" || q.Scope == "both" || q.Scope == "all" {
		q.photo = learnedPhoto(q.Terms)
	}
	if everything {
		q.Scope = "all"
		for _, term := range q.Terms {
			if term.Kind != "text" {
				q.Scope = "both"
				break
			}
		}
	}
	moments, err := searchIndexedMoments(ctx, db, &q, everything)
	if err != nil {
		return nil, err
	}
	if q.photo == nil && q.learned != nil && (len(q.learned.remaining) == 0 || len(q.learned.required) > 0) {
		return moments, nil
	}
	if !everything && (q.photo != nil || len(moments) > 0 || (q.Scope != "all" && q.Scope != "both")) {
		return moments, nil
	}
	skip := make(map[string]bool, len(moments)+len(q.motionHits))
	for _, hit := range moments {
		skip[hit.Path] = true
	}
	for _, hit := range q.motionHits {
		skip[hit.Path] = true
	}
	keep := func(path string) bool {
		return !skip[path] && (everything || mediaext.IsVideo(path)) && (q.Allowed == nil || q.Allowed(path))
	}
	var photos []MomentHit
	if q.photo != nil {
		photos, err = q.classifiedPhotos(ctx, db, q.photo, keep, false)
	} else {
		photos, err = q.photoMatches(ctx, db, keep)
	}
	if err != nil {
		return nil, err
	}
	if q.stillReference() {
		return mergeImageMatches(photos, moments, q.motionHits, q.FrameModel == ActiveEmbedModel().ID, q.Limit), nil
	}
	if q.photo != nil && q.learned == nil && q.photo.singleClassifier() {
		// Both use the same decision function. Keep the timestamp first on ties.
		return mergeByScore(moments, photos, q.Limit), nil
	}
	if len(moments) == 0 {
		return photos, nil
	}
	if len(photos) == 0 {
		return moments, nil
	}
	// Both lists have independent score scales. Alternate by rank, with the
	// timestamped result first on ties. Keep the order through SQL expansion.
	out := make([]MomentHit, 0, q.Limit)
	for i := 0; len(out) < q.Limit && (i < len(moments) || i < len(photos)); i++ {
		if i < len(moments) {
			out = append(out, moments[i])
		}
		if i < len(photos) && len(out) < q.Limit {
			out = append(out, photos[i])
		}
	}
	for i := range out {
		out[i].setRank(61 / float32(61+i))
	}
	return out, nil
}

// Merge only measurements in the same embedding space with the same
// normalization. The first list wins ties. Both inputs are already sorted.
func mergeByScore(a, b []MomentHit, limit int) []MomentHit {
	out := make([]MomentHit, 0, min(limit, len(a)+len(b)))
	for len(out) < limit && (len(a) > 0 || len(b) > 0) {
		if len(b) == 0 || len(a) > 0 && a[0].Score >= b[0].Score {
			out = append(out, a[0])
			a = a[1:]
		} else {
			out = append(out, b[0])
			b = b[1:]
		}
	}
	return out
}

const exactSimilarity = 1 - 1e-6

func mergeImageMatches(photos, frames, motion []MomentHit, sameModel bool, limit int) []MomentHit {
	// Keep exact copies ahead of any cross-model ranking. Otherwise the
	// highest-ranked video would outrank every copy regardless of similarity.
	n := 0
	for n < len(photos) && photos[n].Score >= exactSimilarity {
		n++
	}
	if n >= limit {
		return photos[:limit]
	}
	visual := photos[n:]
	other := frames
	if sameModel {
		visual = mergeByScore(visual, frames, limit-n)
		other = motion
	}
	if len(other) == 0 {
		return append(photos[:n], visual...)
	}
	if len(photos) == 0 && len(visual) == 0 {
		return other
	}
	// Motion (or an alternate frame model) needs rank fusion. Preserve
	// the raw measurement separately, including for a one-sided tail.
	rest := fuseMoments(visual, other, limit-n)
	rest = rest[:min(len(rest), limit-n)]
	for i := range rest {
		rest[i].setRank(61 / float32(62+i))
	}
	return append(photos[:n], rest...)
}

func (q MomentQuery) photoMatches(ctx context.Context, db *sql.DB, keep func(string) bool) ([]MomentHit, error) {
	model := ActiveEmbedModel()
	text := false
	for _, t := range q.Terms {
		if t.Kind == "text" {
			text = true
			model = TextSearchModel()
			break
		}
	}
	// Reuse a query already encoded for the frame index if possible.
	v := q.frameQuery
	if v == nil || model.ID != q.FrameModel {
		if q.Time != nil {
			enc, err := NewMomentEncoder(ctx, model.ID, false)
			if err != nil {
				return nil, err
			}
			defer enc.Close()
			v, err = q.encode(ctx, enc, false)
			if err != nil {
				return nil, err
			}
		} else {
			_, vecs, weights, _, err := compositeVectors(ctx, db, q.Terms)
			if err != nil {
				return nil, err
			}
			v, err = embedvec.Combine(vecs, weights)
			if err != nil {
				return nil, err
			}
		}
	}
	if q.stillReference() && q.Terms[0].Kind == "path" && keep(q.Terms[0].Value) {
		// Compute the reference's own similarity separately so a large set
		// of identical vectors cannot evict it at the top-k boundary.
		path := q.Terms[0].Value
		base, ok, err := media.GetEmbedding(db, path, model.ID)
		if err != nil {
			return nil, err
		}
		if ok && embedvec.CosineSim(v, base) >= exactSimilarity {
			ref := MomentHit{Path: path, Score: 1, Photo: true}
			if q.Limit == 1 {
				return []MomentHit{ref}, nil
			}
			q.Limit--
			hits, err := q.rankPhotos(ctx, db, model, v, text, func(p string) bool { return p != path && keep(p) }, nil)
			if err != nil {
				return nil, err
			}
			return append([]MomentHit{ref}, hits...), nil
		}
	}
	return q.rankPhotos(ctx, db, model, v, text, keep, nil)
}

func (q MomentQuery) rankPhotos(ctx context.Context, db *sql.DB, model EmbedModel, v []float32, text bool, keep func(string) bool, rank photoRanker) ([]MomentHit, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	vectorIndexMu.Lock()
	if vectorIndex != nil && (vectorIndexModel == "" || vectorIndexModel == model.ID) {
		var raw []embedindex.SearchHit
		if rank != nil {
			raw = vectorIndex.SearchRanked(q.Limit, keep, rank)
		} else {
			scoring := scoringFor(text)
			if q.stillReference() && q.FrameModel == model.ID {
				scoring = embedindex.ScorePlain
			}
			raw = vectorIndex.SearchWhere(v, q.Limit, keep, scoring)
		}
		vectorIndexMu.Unlock()
		hits := make([]MomentHit, len(raw))
		for i, h := range raw {
			hits[i] = MomentHit{Path: h.Path, Score: min(1, h.Score), Photo: true}
		}
		return hits, ctx.Err()
	}
	vectorIndexMu.Unlock()

	// While the photo index is loading, don't materialize another full copy.
	rows, err := db.QueryContext(ctx, `SELECT media_path,vector FROM media_embedding WHERE model=?`, model.ID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var hits momentHeap
	var score func([]float32) (float32, bool)
	if rank != nil {
		score = rank()
	}
	for rows.Next() {
		var path string
		var b sql.RawBytes
		if err := rows.Scan(&path, &b); err != nil {
			return nil, err
		}
		if !keep(path) {
			continue
		}
		candidate, err := embedvec.Decode(b)
		if err != nil {
			return nil, err
		}
		var match float32
		if rank != nil {
			var ok bool
			match, ok = score(embedvec.Normalize(candidate))
			if !ok {
				continue
			}
		} else if len(candidate) != len(v) {
			return nil, errors.New("incompatible photo index dimensions")
		} else {
			match = embedvec.CosineSim(v, candidate)
		}
		h := MomentHit{Path: path, Score: match, Photo: true}
		if len(hits) < q.Limit {
			heap.Push(&hits, h)
		} else if betterMoment(h, hits[0]) {
			hits[0] = h
			heap.Fix(&hits, 0)
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	sort.Slice(hits, func(i, j int) bool { return betterMoment(hits[i], hits[j]) })
	return hits, nil
}
