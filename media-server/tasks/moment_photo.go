package tasks

import (
	"container/heap"
	"context"
	"database/sql"
	"errors"
	"sort"

	"github.com/stevecastle/shrike/embedindex"
	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/mediaext"
)

// Everything uses the ordinary photo index alongside timestamped video results.
// The general Video modes fall back to video thumbnails only when no eligible
// moment exists. Specific requests like speech-only must never do that.
func SearchMoments(ctx context.Context, db *sql.DB, q MomentQuery) ([]MomentHit, error) {
	everything := q.Scope == "everything"
	var photo *learnedMotion
	if everything && q.Limit > 0 {
		photo = learnedPhoto(q.Terms)
		if photo != nil {
			video := q.learnedMotion()
			var indexed bool
			if video != nil {
				if err := db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM video_index_state WHERE model=? AND samples>0)", MomentMotionModel).Scan(&indexed); err != nil {
					return nil, err
				}
			}
			// An untrained motion encoder can't interpret a photo-only phrase.
			if !indexed && len(photo.required) > 0 {
				return q.classifiedPhotos(ctx, db, photo, func(path string) bool { return q.Allowed == nil || q.Allowed(path) }, false)
			}
		}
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
	moments, err := searchIndexedMoments(ctx, db, &q)
	if err != nil {
		return nil, err
	}
	if photo == nil && q.learned != nil && (len(q.learned.remaining) == 0 || len(q.learned.required) > 0) {
		return moments, nil
	}
	if !everything && (len(moments) > 0 || (q.Scope != "all" && q.Scope != "both")) {
		return moments, nil
	}
	skip := make(map[string]bool, len(moments))
	for _, hit := range moments {
		skip[hit.Path] = true
	}
	keep := func(path string) bool {
		return !skip[path] && (everything || mediaext.IsVideo(path)) && (q.Allowed == nil || q.Allowed(path))
	}
	var photos []MomentHit
	if photo != nil {
		photos, err = q.classifiedPhotos(ctx, db, photo, keep, false)
	} else {
		photos, err = q.photoMatches(ctx, db, keep)
	}
	if err != nil {
		return nil, err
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
		out[i].Score = 61 / float32(61+i)
	}
	return out, nil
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
			raw = vectorIndex.SearchWhere(v, q.Limit, keep, scoringFor(text))
		}
		vectorIndexMu.Unlock()
		hits := make([]MomentHit, len(raw))
		for i, h := range raw {
			hits[i] = MomentHit{Path: h.Path, Score: h.Score, Photo: true}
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
