package main

import (
	"errors"
	"net/http"
	"sort"

	"github.com/stevecastle/shrike/mediaext"

	"github.com/stevecastle/shrike/tasks"
)

func momentStatusHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var frames, clips, transcripts, videos, bytes int64
		err := deps.DB.QueryRowContext(r.Context(), `SELECT
   coalesce(sum(CASE WHEN window_ms=0 THEN samples END),0),
   coalesce(sum(CASE WHEN window_ms>0 THEN samples END),0),
   coalesce(sum(CASE WHEN window_ms IS NULL THEN samples END),0),
   count(DISTINCT media_path),coalesce(sum(samples*dim),0)
   FROM (SELECT media_path,window_ms,samples,dim FROM video_index_state WHERE samples>0
   UNION ALL SELECT media_path,NULL,samples,dim FROM video_transcript_state)`).Scan(&frames, &clips, &transcripts, &videos, &bytes)
		if err != nil {
			httpError(w, err.Error(), 500)
			return
		}
		writeJSON(w, map[string]any{"frames": frames, "clips": clips, "transcripts": transcripts, "videos": videos, "bytes": bytes, "motionReady": tasks.MomentMotionReady()})
	}
}

func queryMoments(deps *Dependencies, r *http.Request, p Predicate, limit int, allow tasks.PathSet) ([]tasks.MomentHit, error) {
	base := tasks.QueryTerm{Weight: 1, Value: p.Value}
	switch p.Type {
	case "similar":
		base.Kind = "path"
	case "clip":
		img, err := decodeImageDataURL(p.Value)
		if err != nil {
			return nil, err
		}
		base.Kind, base.Image, base.Value = "image", img, ""
	case "visual":
		base.Kind = "text"
	default:
		return nil, errors.New("video search requires a visual, image or clip query")
	}
	terms, err := compositeTerms(base, p)
	if err != nil {
		return nil, err
	}
	for _, t := range terms {
		if t.Kind == "path" && !mediaReadAllowed(deps, r, t.Value) {
			return nil, errors.New("reference is outside the library and storage roots")
		}
	}
	if len(p.Nodes) == 0 && p.Text != "" && len(terms) == 2 {
		terms[0].Weight = 1 - terms[1].Weight
	}
	q := tasks.MomentQuery{Scope: p.Scope, FrameModel: p.FrameModel, Time: p.MomentTime, Terms: terms, Limit: limit, Refine: p.Refine == nil || *p.Refine}
	if allow != nil {
		q.Allowed = func(path string) bool { _, ok := allow[path]; return ok }
	}
	return tasks.SearchMoments(r.Context(), deps.DB, q)
}

// SQL handles the existing boolean filters, including OR branches. Expand
// each surviving source once, even if several timestamped tags joined it.
func expandMoments(items []mediaItemJSON, hits []tasks.MomentHit, scores map[string]float32) []mediaItemJSON {
	byPath := make(map[string][]tasks.MomentHit)
	order := make(map[string]int, len(hits))
	for i, h := range hits {
		if len(byPath[h.Path]) == 0 {
			order[h.Path] = i + 1
		}
		byPath[h.Path] = append(byPath[h.Path], h)
	}
	out := make([]mediaItemJSON, 0, len(items)+len(hits))
	for _, item := range items {
		matches, ok := byPath[item.Path]
		if !ok {
			score := scores[item.Path]
			item.Score = &score
			out = append(out, item)
			continue
		}
		for _, h := range matches {
			item.SimilarityScore = h.SimilarityScore
			item.Supplemental = h.Supplemental
			item.MomentConcept, item.MomentTranscript = h.Concept, h.Transcript
			item.MomentConceptScore = h.ConceptScore
			item.MomentTemporal, item.MomentLinearScore = h.Temporal, h.LinearScore
			item.ConceptMatch = nil
			item.PhotoFallback = false
			if h.HasMatch && !h.Photo {
				item.ConceptMatch = &tasks.ConceptMatch{Mode: h.ConceptMode, Model: h.MatchModel, StartMS: h.MatchStartMS, EndMS: h.MatchEndMS}
			}
			if h.Photo {
				item.PhotoFallback = mediaext.IsVideo(h.Path)
				item.TimeStamp, item.MomentStart, item.MomentEnd = nil, nil, nil
				item.Score = &h.Score
				out = append(out, item)
				continue
			}
			t, start, end := float64(h.TimeMS)/1000, float64(h.StartMS)/1000, float64(h.EndMS)/1000
			item.TimeStamp, item.MomentStart, item.MomentEnd, item.Score = &t, &start, &end, &h.Score
			out = append(out, item)
		}
		byPath[item.Path] = nil
	}
	sort.SliceStable(out, func(i, j int) bool {
		if *out[i].Score == *out[j].Score {
			return order[out[i].Path] < order[out[j].Path]
		}
		return *out[i].Score > *out[j].Score
	})
	return out
}
