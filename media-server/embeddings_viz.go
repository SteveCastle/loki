package main

import (
	_ "embed"
	"encoding/json"
	"net/http"
	"strconv"

	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/mediaext"
	"github.com/stevecastle/shrike/renderer"
	"github.com/stevecastle/shrike/tasks"
)

// -----------------------------------------------------------------------------
// Embedding-space visualization (shared across all platform mains).
//
//   GET /viz/                        — index page listing all visualizations
//   GET /viz/embeddings              — WebGL 3D scatter of the embedding space
//   GET /api/embeddings/projection   — PCA-projected [x,y,z] points for a model
//
// The page lets you orbit/zoom a 3D projection of the vector index, hover
// points for media previews, and switch between embedding models to compare
// how each one clusters the same library.
// -----------------------------------------------------------------------------

//go:embed vizstatic/embeddings.html
var embeddingsVizHTML []byte

//go:embed vizstatic/index.html
var vizIndexHTML []byte

//go:embed vizstatic/preview.js
var vizPreviewJS []byte

// The original and its thumbnail can require different players (e.g. GIF
// originals have MP4 thumbnails). Keep both in sync with the server.
func vizPreviewHandler() http.HandlerFunc {
	type format struct {
		MIME      string `json:"mime"`
		Thumbnail string `json:"thumbnail"`
	}
	formats := make(map[string]format)
	for _, ext := range mediaext.MediaExts() {
		formats[ext] = format{mediaext.MimeType(ext), getFileType(ext)}
	}
	data, _ := json.Marshal(formats)
	script := append([]byte("const vizPreviewFormats = "+string(data)+";\n"), vizPreviewJS...)
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			httpError(w, "use GET", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/javascript; charset=utf-8")
		w.Write(script)
	}
}

// RegisterVizRoutes wires the visualization pages + their data APIs onto mux.
// Called from each platform's main file alongside the other API routes.
func RegisterVizRoutes(mux *http.ServeMux, deps *Dependencies) {
	// "/viz/" (subtree) also makes ServeMux 301 bare "/viz" here; the specific
	// page patterns below are longer, so they win over the index.
	mux.HandleFunc("/viz/", renderer.ApplyMiddlewares(vizIndexPageHandler(), renderer.RoleAdmin))
	mux.HandleFunc("/viz/preview.js", renderer.ApplyMiddlewares(vizPreviewHandler(), renderer.RoleAdmin))
	mux.HandleFunc("/viz/embeddings", renderer.ApplyMiddlewares(embeddingsVizPageHandler(), renderer.RoleAdmin))
	mux.HandleFunc("/api/embeddings/projection", renderer.ApplyMiddlewares(embeddingsProjectionHandler(deps), renderer.RoleAdmin))
	registerSemanticExplorer(mux, deps)

	// Path-coverage treemap (treemap_viz.go).
	tm := newTreemapAPI(deps)
	mux.HandleFunc("/viz/treemap", renderer.ApplyMiddlewares(treemapPageHandler(), renderer.RoleAdmin))
	mux.HandleFunc("/api/treemap", renderer.ApplyMiddlewares(tm.dataHandler(), renderer.RoleAdmin))
	mux.HandleFunc("/api/treemap/metrics", renderer.ApplyMiddlewares(treemapMetricsHandler(deps), renderer.RoleAdmin))
}

func vizIndexPageHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			httpError(w, "use GET", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write(vizIndexHTML)
	}
}

func embeddingsVizPageHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			httpError(w, "use GET", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write(embeddingsVizHTML)
	}
}

// embeddingsProjectionHandler reduces a model's stored embeddings to 3D via
// PCA and returns them as parallel paths/points arrays. When the library
// exceeds ?limit (default 4000, max 20000) it stride-samples deterministically
// so reloads show the same cloud. ?model accepts any model with stored rows —
// including ones no longer in the registry — so old and new models can be
// compared side by side.
func embeddingsProjectionHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			httpError(w, "use GET", http.StatusMethodNotAllowed)
			return
		}
		model := r.URL.Query().Get("model")
		if model == "" {
			model = tasks.ActiveEmbedModel().ID
		}
		limit := 4000
		if v := r.URL.Query().Get("limit"); v != "" {
			n, err := strconv.Atoi(v)
			if err != nil || n <= 0 {
				httpError(w, "invalid limit", http.StatusBadRequest)
				return
			}
			limit = n
		}
		if limit > 20000 {
			limit = 20000
		}

		all, err := media.LoadAllEmbeddings(deps.DB, model)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		// Rows must share one dimension for PCA; anchor on the first row's dim
		// and drop strays (e.g. rows written mid-migration by another model
		// build). LoadAllEmbeddings returns a stable DB order, keeping the
		// stride sample below deterministic across reloads.
		var dim int
		rows := all[:0]
		for _, e := range all {
			if dim == 0 {
				dim = len(e.Vec)
			}
			if len(e.Vec) == dim && dim > 0 {
				rows = append(rows, e)
			}
		}
		total := len(rows)

		// Deterministic stride sample down to limit.
		sampled := rows
		if total > limit {
			sampled = make([]media.StoredEmbedding, 0, limit)
			stride := float64(total) / float64(limit)
			for i := 0; i < limit; i++ {
				sampled = append(sampled, rows[int(float64(i)*stride)])
			}
		}

		// Normalize (embedding similarity is cosine, so unit-sphere geometry
		// is what the visualization should reflect), then project.
		paths := make([]string, len(sampled))
		vecs := make([][]float32, len(sampled))
		for i, e := range sampled {
			paths[i] = e.Path
			vecs[i] = embedvec.Normalize(e.Vec)
		}
		points, variance := embedvec.ProjectPCA3(vecs)

		writeJSON(w, map[string]any{
			"model":    model,
			"dim":      dim,
			"total":    total,
			"count":    len(points),
			"variance": []float64{variance[0], variance[1], variance[2]},
			"paths":    paths,
			"points":   points,
		})
	}
}
