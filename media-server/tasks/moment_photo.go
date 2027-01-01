package tasks

import (
	"context"
	"database/sql"
	"math"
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
	skip := make(map[string]bool, len(moments))
	for _, hit := range moments {
		skip[hit.Path] = true
	}
	keep := func(path string) bool {
		return !skip[path] && (everything || mediaext.IsVideo(path)) && (q.Allowed == nil || q.Allowed(path))
	}
	// When the selected frame model differs from the Photo default, a
	// video query should retain its own embedding space. Switching here
	// would demote even an exact frame to an alternate-model fallback.
	if len(moments) > 0 && q.videoReference() && q.FrameModel != ActiveEmbedModel().ID {
		return q.videoWithAlternatePhotos(ctx, db, moments, keep)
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
	if q.appearanceReference() {
		model := ActiveEmbedModel().ID
		candidates := q.motionHits
		if q.FrameModel != model {
			candidates = append(moments, candidates...)
			moments = nil
		}
		return q.mergeImageMatches(ctx, db, model, q.frameQuery, photos, moments, candidates, q.Limit)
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

func (q MomentQuery) videoWithAlternatePhotos(ctx context.Context, db *sql.DB, moments []MomentHit, keep func(string) bool) ([]MomentHit, error) {
	model, _ := EmbedModelByID(q.FrameModel)
	photos, err := q.rankPhotos(ctx, db, model, q.frameQuery, false, keep, nil)
	if err != nil {
		return nil, err
	}
	primary, err := q.mergeImageMatches(ctx, db, model.ID, q.frameQuery, photos, moments, q.motionHits, q.Limit)
	if err != nil || len(primary) == q.Limit {
		return primary, err
	}
	// Everything may also include photos indexed only by another
	// model. Use that model's own reference and label these separately.
	skip := make(map[string]bool, len(primary))
	for _, h := range primary {
		skip[h.Path] = true
	}
	q.FrameModel = ActiveEmbedModel().ID
	q.frameQuery, err = q.indexedFrame(ctx, db)
	if err != nil {
		return nil, err
	}
	if q.frameQuery == nil && !modelInstalled(q.FrameModel) {
		return primary, nil
	}
	q.Limit -= len(primary)
	extra, err := q.photoMatches(ctx, db, func(p string) bool { return !skip[p] && keep(p) })
	if err != nil {
		// An offline original must not lose usable indexed frame hits.
		if len(primary) > 0 && q.frameQuery == nil {
			return primary, ctx.Err()
		}
		return nil, err
	}
	for _, h := range extra {
		h.Supplemental = true
		primary = append(primary, h)
	}
	return rankWithFallbacks(primary), nil
}

// Preserve comparable measurements for display, with other models last.
func rankWithFallbacks(out []MomentHit) []MomentHit {
	if len(out) > 0 && out[len(out)-1].Supplemental {
		for i := range out {
			out[i].setRank(61 / float32(61+i))
		}
	}
	return out
}

// Merge only measurements in the same embedding space with the same
// normalization. The selected frame wins ties, then the first list.
func mergeByScore(a, b []MomentHit, limit int) []MomentHit {
	out := make([]MomentHit, 0, min(limit, len(a)+len(b)))
	for len(out) < limit && (len(a) > 0 || len(b) > 0) {
		if len(b) == 0 || len(a) > 0 && (a[0].Score > b[0].Score || a[0].Score == b[0].Score && !b[0].reference) {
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

const currentFrameSQL = `FROM video_index_state s
	JOIN media m ON m.path=s.media_path
	JOIN video_frame_embedding f ON f.source=s.id
	WHERE s.media_path=? AND s.model=? AND s.window_ms=0 AND s.samples>0
	AND s.mtime=coalesce(m.mtime,0) AND s.size=coalesce(m.size,0)`

// Motion finds additional windows. Only the best current, compatible frame
// in each window can compete with photos by appearance. No source file I/O.
func (q MomentQuery) mergeImageMatches(ctx context.Context, db *sql.DB, model string, query []float32, photos, frames, candidates []MomentHit, limit int) ([]MomentHit, error) {
	if len(candidates) == 0 {
		return mergeByScore(photos, frames, limit), nil
	}
	stmt, err := db.PrepareContext(ctx, "SELECT f.start_ms, f.vector "+currentFrameSQL+
		" AND f.start_ms>=? AND f.start_ms<? ORDER BY f.start_ms")
	if err != nil {
		return nil, err
	}
	defer stmt.Close()
	query = embedvec.Normalize(query)
	for i, c := range candidates {
		rows, err := stmt.QueryContext(ctx, c.Path, model, c.StartMS, max(c.StartMS+1, c.EndMS))
		if err != nil {
			return nil, err
		}
		var best MomentHit
		for rows.Next() {
			var ms int64
			var b sql.RawBytes
			if err := rows.Scan(&ms, &b); err != nil {
				rows.Close()
				return nil, err
			}
			if len(b) != len(query) {
				continue
			}
			var score float32
			if q.frameScore != nil && q.frameScore.model == model {
				var norm int64
				score, norm = q.frameScore.quantized(b)
				if norm == 0 {
					continue
				}
			} else {
				dot, norm := momentDotAndNorm[float64](query, b)
				if norm == 0 {
					continue
				}
				score = min(1, float32(dot/math.Sqrt(float64(norm))))
			}
			if best.HasMatch && best.Score >= score {
				continue
			}
			best = MomentHit{Path: c.Path, TimeMS: ms, StartMS: ms, EndMS: ms, Score: score,
				HasMatch: true, MatchModel: model, ConceptMode: "photo", MatchStartMS: ms, MatchEndMS: ms}
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return nil, err
		}
		if !best.HasMatch {
			// Sort behind every cosine, retaining the measurement and source
			// model for display. Time suppression favors a comparable sample.
			best = c
			best.Supplemental = true
			best.setRank(-2 - float32(i))
		}
		frames = append(frames, best)
	}
	// A motion-only candidate must not hide a better midpoint embedding
	// for the same file. Keep a timestamp when we have a comparable frame,
	// otherwise prefer the measured midpoint to a different model's score.
	comparable := make(map[string]bool, len(frames))
	for _, h := range frames {
		if !h.Supplemental {
			comparable[h.Path] = true
		}
	}
	kept := photos[:0]
	for _, h := range photos {
		if !comparable[h.Path] {
			kept = append(kept, h)
			comparable[h.Path] = true
		}
	}
	filtered := frames[:0]
	for _, h := range frames {
		if !h.Supplemental || !comparable[h.Path] {
			filtered = append(filtered, h)
		}
	}
	out := mergeByScore(kept, distinctMoments(filtered, limit), limit)
	return rankWithFallbacks(out), ctx.Err()
}

func (q *MomentQuery) photoMatches(ctx context.Context, db *sql.DB, keep func(string) bool) ([]MomentHit, error) {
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
		if q.Time != nil && !q.stillReference() {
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
	q.frameQuery = v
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
			sub := *q
			sub.Limit--
			hits, err := sub.rankPhotos(ctx, db, model, v, text, func(p string) bool { return p != path && keep(p) }, nil)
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
	media.SyncEmbeddingChanges(db, model.ID)
	if rank == nil && !text && q.frameScore != nil && q.frameScore.model == model.ID {
		rank = func() func([]float32) (float32, bool) {
			return func(unit []float32) (float32, bool) {
				return q.frameScore.unit(unit), true
			}
		}
	}
	vectorIndexMu.Lock()
	if indexMatchesDB(db, model.ID) {
		var raw []embedindex.SearchHit
		if rank != nil {
			raw = vectorIndex.SearchRanked(q.Limit, keep, rank)
		} else {
			scoring := scoringFor(text)
			if q.appearanceReference() {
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
	dim := model.Dim
	if rank == nil {
		dim = len(v)
	}
	var hits momentHeap
	var score func([]float32) (float32, bool)
	if rank != nil {
		score = rank()
	}
	err := media.StreamEmbeddingsContext(ctx, db, model.ID, dim, func(path string, candidate []float32) {
		if candidate == nil || !keep(path) {
			return
		}
		var match float32
		if rank != nil {
			var ok bool
			match, ok = score(embedvec.Normalize(candidate))
			if !ok {
				return
			}
		} else {
			match = embedvec.CosineSim(v, candidate)
		}
		hits.offer(MomentHit{Path: path, Score: match, Photo: true}, q.Limit)
	})
	if err != nil {
		return nil, err
	}
	sort.Slice(hits, func(i, j int) bool { return betterMoment(hits[i], hits[j]) })
	return hits, nil
}
