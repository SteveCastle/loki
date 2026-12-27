package main

import (
	"context"
	"net/http"
	"sort"

	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

var semanticAxes = [][2]string{
	{"photograph", "illustration"}, {"realistic", "abstract art"}, {"warm colors", "cool colors"},
	{"daylight", "night"}, {"muted colors", "vibrant colors"}, {"soft light", "hard light"},
	{"minimalism", "maximalism"}, {"close-up", "wide shot"}, {"peaceful", "energetic"},
	{"vintage", "modern"}, {"natural", "industrial"}, {"soft focus", "sharp focus"},
}

type wordScore struct {
	concept
	Score   float32 `json:"score"`
	Library float32 `json:"library"`
	Nearby  float32 `json:"nearby"`
}

type cloudWord struct {
	Index int `json:"index"`
	Near  int `json:"near"`
}

type semanticReport struct {
	Words      []wordScore            `json:"words"`
	Clouds     map[string][]cloudWord `json:"clouds"`
	Axes       [][2]string            `json:"axes"`
	CustomAxes [][2]string            `json:"customAxes"`
	Hits       []tasks.SimilarHit     `json:"hits"`
	Sample     int                    `json:"sample"`
	Neighbors  int                    `json:"neighbors"`
}

// Select stable, scattered row IDs from the model index before reading any
// blobs. A full library of vectors can be many GB. A dot with the mean of
// normalized images equals the average of their individual cosines.
func (s *semanticExplorer) libraryMean(ctx context.Context, m tasks.EmbedModel) ([]float32, int, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT vector FROM media_embedding WHERE rowid IN (
        SELECT rowid FROM media_embedding WHERE model=?
        ORDER BY ((rowid * 2654435761) & 4294967295) LIMIT 256)`, m.ID)
	if err != nil {
		return nil, 0, err
	}
	defer rows.Close()
	var vs [][]float32
	for rows.Next() {
		var b []byte
		if err := rows.Scan(&b); err != nil {
			return nil, 0, err
		}
		if v, err := embedvec.Decode(b); err == nil && validSemanticVector(v, m.Dim) {
			vs = append(vs, embedvec.Normalize(v))
		}
	}
	return semanticMean(vs, m.Dim), len(vs), rows.Err()
}

func semanticMean(vs [][]float32, dim int) []float32 {
	mean := make([]float32, dim)
	for _, v := range vs {
		for j, x := range v {
			mean[j] += x / float32(len(vs))
		}
	}
	return mean
}

func (s *semanticExplorer) analyze(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		httpError(w, "use GET", 405)
		return
	}
	path := r.URL.Query().Get("path")
	m := tasks.TextSearchModel()
	img, err := s.image(m, path)
	if err != nil {
		httpError(w, err.Error(), 404)
		return
	}
	words, err := s.vocabulary(r.Context(), m)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	hits, err := tasks.SearchByVector(s.db, m.ID, img, 49)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	report := semanticReport{Hits: semanticHits(hits, path, 48), Axes: semanticAxes, Words: []wordScore{}, Clouds: map[string][]cloudWord{}}
	report.CustomAxes, err = s.customAxes(r.Context(), m.ID)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	paths := []string{}
	for _, h := range report.Hits[:min(16, len(report.Hits))] {
		paths = append(paths, h.Path)
	}
	neighbors, err := media.GetEmbeddingsForPaths(s.db, m.ID, paths)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	var vs [][]float32
	for _, p := range paths {
		if v := neighbors[p]; validSemanticVector(v, m.Dim) {
			vs = append(vs, embedvec.Normalize(v))
		}
	}
	report.Neighbors = len(vs)
	nearby := semanticMean(vs, m.Dim)
	library, n, err := s.libraryMean(r.Context(), m)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	report.Sample = n
	for _, c := range words {
		score := embedvec.Cosine(img, c.vec)
		report.Words = append(report.Words, wordScore{c, score, score - embedvec.Cosine(library, c.vec), score - embedvec.Cosine(nearby, c.vec)})
	}
	for _, mode := range []string{"score", "library", "nearby"} {
		scores := make([]float32, len(words))
		for i, v := range report.Words {
			switch mode {
			case "score":
				scores[i] = v.Score
			case "library":
				scores[i] = v.Library
			case "nearby":
				scores[i] = v.Nearby
			}
		}
		report.Clouds[mode] = selectCloud(words, scores)
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, report)
}

// Diversify a shortlist by matching pursuit. The score of each candidate
// against the residual after taking a unit vector w is s[i] - s[w]·cos(i,w).
// Keep most of the original relevance so later terms still fit the image.
// The closest earlier label also gives the cloud a placement anchor.
func selectCloud(words []concept, scores []float32) []cloudWord {
	order := make([]int, len(words))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool { return scores[order[i]] > scores[order[j]] })
	order = order[:min(120, len(order))]
	cloud := []cloudWord{}
	if len(order) == 0 {
		return cloud
	}
	near := make([]int, len(words))
	closest := make([]float32, len(words))
	residual := append([]float32(nil), scores...)
	for i := range near {
		near[i] = -1
	}
	for len(order) > 0 && len(cloud) < 48 {
		best := 0
		var value float32
		for pos, i := range order {
			adjusted := 0.7*scores[i] + 0.3*residual[i]
			if pos == 0 || adjusted > value {
				best, value = pos, adjusted
			}
		}
		winner := order[best]
		cloud = append(cloud, cloudWord{winner, near[winner]})
		order = append(order[:best], order[best+1:]...)
		for _, i := range order {
			sim := embedvec.Cosine(words[i].vec, words[winner].vec)
			residual[i] -= max(0, residual[winner]) * sim
			if sim > closest[i] {
				closest[i] = sim
				near[i] = winner
			}
		}
	}
	return cloud
}
