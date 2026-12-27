package main

import (
	"context"
	"database/sql"
	_ "embed"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/renderer"
	"github.com/stevecastle/shrike/tasks"
)

//go:embed vizstatic/semantic.html
var semanticHTML []byte

//go:embed vizstatic/concepts.txt
var conceptList string

//go:embed vizstatic/axis-analysis.html
var axisAnalysisHTML []byte

type semanticExplorer struct {
	db     *sql.DB
	encode func(context.Context, []string) ([][]float32, tasks.EmbedModel, error)
	// Only one worker should load the text model for this feature at a time.
	mu *sync.Mutex
}

func registerSemanticExplorer(mux *http.ServeMux, deps *Dependencies) {
	var mu sync.Mutex
	mux.HandleFunc("/viz/semantic", renderer.ApplyMiddlewares(semanticPage, renderer.RoleAdmin))
	mux.HandleFunc("GET /viz/axis-analysis", renderer.ApplyMiddlewares(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write(axisAnalysisHTML)
	}, renderer.RoleAdmin))
	for path, handler := range map[string]func(*semanticExplorer, http.ResponseWriter, *http.Request){
		"/api/semantic/browse":        (*semanticExplorer).browse,
		"/api/semantic/concepts":      (*semanticExplorer).concepts,
		"/api/semantic/axes":          (*semanticExplorer).axes,
		"/api/semantic/axis-analysis": (*semanticExplorer).axisAnalysis,
		"/api/semantic/analyze":       (*semanticExplorer).analyze,
		"/api/semantic/search":        (*semanticExplorer).search,
	} {
		mux.HandleFunc(path, renderer.ApplyMiddlewares(func(w http.ResponseWriter, r *http.Request) {
			// Resolve the current library on each request after a database switch.
			handler(&semanticExplorer{db: deps.DB, encode: tasks.TextQueryVectors, mu: &mu}, w, r)
		}, renderer.RoleAdmin))
	}
}

func semanticPage(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		httpError(w, "use GET", 405)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Write(semanticHTML)
}

func (s *semanticExplorer) browse(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		httpError(w, "use GET", 405)
		return
	}
	m := tasks.TextSearchModel()
	q := r.URL.Query()
	offset, _ := strconv.Atoi(q.Get("offset"))
	// Use rowid order within the model index so the first page does not
	// require a sort of the entire library.
	order := "rowid"
	if q.Get("shuffle") == "1" {
		order = "random()"
	}
	rows, err := s.db.QueryContext(r.Context(), `SELECT media_path FROM media_embedding
        WHERE model=? AND dim=? AND (?='' OR instr(lower(media_path),lower(?))>0)
        ORDER BY `+order+` LIMIT 25 OFFSET ?`, m.ID, m.Dim, q.Get("q"), q.Get("q"), max(0, offset))
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	defer rows.Close()
	paths := []string{}
	for rows.Next() {
		var p string
		if err := rows.Scan(&p); err != nil {
			httpError(w, err.Error(), 500)
			return
		}
		paths = append(paths, p)
	}
	if err := rows.Err(); err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	writeJSON(w, map[string]any{"model": m.ID, "paths": paths[:min(24, len(paths))], "more": len(paths) > 24})
}

type concept struct {
	Label    string `json:"label"`
	Category string `json:"category"`
	vec      []float32
}

// Start with the axis endpoints and interleave the categories. Even the
// first partial batch should give a useful cloud while the rest encodes.
func starterConcepts() []concept {
	var groups [][]string
	categories := map[string]string{}
	for _, line := range strings.Split(strings.TrimSpace(conceptList), "\n") {
		fields := strings.Split(strings.TrimSpace(line), "|")
		groups = append(groups, fields[1:])
		for _, label := range fields[1:] {
			categories[label] = fields[0]
		}
	}
	var result []concept
	take := func(label string) {
		if group, ok := categories[label]; ok {
			result = append(result, concept{Label: label, Category: group})
			delete(categories, label)
		}
	}
	for _, pair := range semanticAxes {
		take(pair[0])
		take(pair[1])
	}
	for i := 0; len(categories) > 0; i++ {
		for _, g := range groups {
			if i < len(g) {
				take(g[i])
			}
		}
	}
	return result
}

var starters = starterConcepts()

func validSemanticVector(v []float32, dim int) bool {
	if len(v) != dim {
		return false
	}
	norm := embedvec.Cosine(v, v)
	return norm > 0 && norm < 1e10
}

func (s *semanticExplorer) vocabulary(ctx context.Context, m tasks.EmbedModel) ([]concept, error) {
	rows, err := s.db.QueryContext(ctx, "SELECT label,category,vector FROM semantic_concept WHERE model=? ORDER BY label", m.ID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var words []concept
	for rows.Next() {
		var c concept
		var b []byte
		if err := rows.Scan(&c.Label, &c.Category, &b); err != nil {
			return nil, err
		}
		v, err := embedvec.Decode(b)
		if err == nil && validSemanticVector(v, m.Dim) {
			c.vec = embedvec.Normalize(v)
			words = append(words, c)
		}
	}
	return words, rows.Err()
}

func semanticPost(w http.ResponseWriter, r *http.Request, body any) bool {
	if r.Method != http.MethodPost {
		httpError(w, "use POST", 405)
		return false
	}
	r.Body = http.MaxBytesReader(w, r.Body, 16384)
	if strings.TrimSpace(strings.SplitN(r.Header.Get("Content-Type"), ";", 2)[0]) != "application/json" || readJSON(r, body) != nil {
		httpError(w, "expected JSON", 400)
		return false
	}
	return true
}

func conceptLabel(raw string) string {
	label := strings.ToLower(strings.Join(strings.Fields(raw), " "))
	if utf8.RuneCountInString(label) > 80 || strings.IndexFunc(label, unicode.IsControl) >= 0 {
		return ""
	}
	return label
}

func (s *semanticExplorer) concepts(w http.ResponseWriter, r *http.Request) {
	var req struct{ Action, Label string }
	if !semanticPost(w, r, &req) {
		return
	}
	ctx := r.Context()
	s.mu.Lock()
	defer s.mu.Unlock()
	m := tasks.TextSearchModel()
	label := conceptLabel(req.Label)
	if (req.Action == "add" || req.Action == "remove") && label == "" {
		httpError(w, "Enter a concept of 1 to 80 characters.", 400)
		return
	}
	if req.Action == "remove" {
		var inUse bool
		if err := s.db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM semantic_axis WHERE model=? AND ? IN (left_label,right_label))", m.ID, label).Scan(&inUse); err != nil {
			httpError(w, err.Error(), 500)
			return
		}
		if inUse {
			httpError(w, "This concept is used by a saved axis. Remove that axis in the Axes tab first.", 409)
			return
		}
		_, err := s.db.ExecContext(ctx, "DELETE FROM semantic_concept WHERE model=? AND label=? AND category='Custom'", m.ID, label)
		if err != nil {
			httpError(w, err.Error(), 500)
			return
		}
		writeJSON(w, map[string]string{"label": label})
		return
	}
	words, err := s.vocabulary(ctx, m)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	known := make(map[string]bool, len(words))
	for _, c := range words {
		known[c.Label] = true
	}
	var pending []concept
	for _, c := range starters {
		if !known[c.Label] {
			pending = append(pending, c)
		}
	}
	switch req.Action {
	case "prepare":
		// A separate transaction per batch makes initialization resumable.
		batch := pending[:min(96, len(pending))]
		if len(batch) > 0 {
			if err := s.store(ctx, m, batch, nil); err != nil {
				httpError(w, err.Error(), 503)
				return
			}
		}
		writeJSON(w, map[string]int{"ready": len(starters) - len(pending) + len(batch), "total": len(starters)})
	case "add":
		if !known[label] {
			if err := s.store(ctx, m, []concept{newConcept(label)}, nil); err != nil {
				httpError(w, err.Error(), 503)
				return
			}
		}
		writeJSON(w, map[string]any{"label": label, "existing": known[label]})
	default:
		httpError(w, "unknown concept action", 400)
	}
}

func (s *semanticExplorer) customAxes(ctx context.Context, model string) ([][2]string, error) {
	rows, err := s.db.QueryContext(ctx, "SELECT left_label,right_label FROM semantic_axis WHERE model=? ORDER BY rowid DESC", model)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	pairs := [][2]string{}
	for rows.Next() {
		var pair [2]string
		if err := rows.Scan(&pair[0], &pair[1]); err != nil {
			return nil, err
		}
		pairs = append(pairs, pair)
	}
	return pairs, rows.Err()
}

func (s *semanticExplorer) axes(w http.ResponseWriter, r *http.Request) {
	var req struct{ Action, Left, Right string }
	if !semanticPost(w, r, &req) {
		return
	}
	pair := [2]string{conceptLabel(req.Left), conceptLabel(req.Right)}
	if pair[0] == "" || pair[1] == "" || pair[0] == pair[1] {
		httpError(w, "Enter two different concepts of 1 to 80 characters each.", 400)
		return
	}
	ctx := r.Context()
	s.mu.Lock()
	defer s.mu.Unlock()
	m := tasks.TextSearchModel()
	if req.Action == "remove" {
		if _, err := s.db.ExecContext(ctx, "DELETE FROM semantic_axis WHERE model=? AND left_label=? AND right_label=?", m.ID, pair[0], pair[1]); err != nil {
			httpError(w, err.Error(), 500)
			return
		}
		writeJSON(w, pair)
		return
	}
	if req.Action != "add" {
		httpError(w, "unknown axis action", 400)
		return
	}
	custom, err := s.customAxes(ctx, m.ID)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	for _, saved := range append(custom, semanticAxes...) {
		if pair == saved || pair == [2]string{saved[1], saved[0]} {
			httpError(w, "These concepts are already paired on an axis.", 409)
			return
		}
	}
	var batch []concept
	for _, label := range pair {
		var blob []byte
		err := s.db.QueryRowContext(ctx, "SELECT vector FROM semantic_concept WHERE model=? AND label=?", m.ID, label).Scan(&blob)
		if err != nil && err != sql.ErrNoRows {
			httpError(w, err.Error(), 500)
			return
		}
		if v, err := embedvec.Decode(blob); err != nil || !validSemanticVector(v, m.Dim) {
			batch = append(batch, newConcept(label))
		}
	}
	if err := s.store(ctx, m, batch, &pair); err != nil {
		httpError(w, err.Error(), 503)
		return
	}
	writeJSON(w, pair)
}

func newConcept(label string) concept {
	for _, seed := range starters {
		if seed.Label == label {
			return seed
		}
	}
	return concept{Label: label, Category: "Custom"}
}

// Encode before taking a write lock. Save an axis and any new endpoints
// together, including when both endpoints were already cached.
func (s *semanticExplorer) store(ctx context.Context, m tasks.EmbedModel, batch []concept, axis *[2]string) error {
	var vecs [][]float32
	if len(batch) > 0 {
		prompts := make([]string, len(batch))
		for i, c := range batch {
			prompts[i] = c.Label
		}
		var model tasks.EmbedModel
		var err error
		vecs, model, err = s.encode(ctx, prompts)
		if err != nil {
			return err
		}
		if model.ID != m.ID || len(vecs) != len(batch) {
			return errors.New("text model changed during encoding, please retry")
		}
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for i, c := range batch {
		if !validSemanticVector(vecs[i], m.Dim) {
			return fmt.Errorf("invalid text vector for %q", c.Label)
		}
		_, err = tx.ExecContext(ctx, `INSERT OR REPLACE INTO semantic_concept(model,label,category,vector) VALUES(?,?,?,?)`,
			m.ID, c.Label, c.Category, embedvec.Encode(embedvec.Normalize(vecs[i])))
		if err != nil {
			return err
		}
	}
	if axis != nil {
		if _, err := tx.ExecContext(ctx, "INSERT INTO semantic_axis(model,left_label,right_label) VALUES(?,?,?)", m.ID, axis[0], axis[1]); err != nil {
			return err
		}
	}
	return tx.Commit()
}

func (s *semanticExplorer) image(m tasks.EmbedModel, path string) ([]float32, error) {
	v, ok, err := media.GetEmbedding(s.db, path, m.ID)
	if err != nil {
		return nil, err
	}
	if !ok || !validSemanticVector(v, m.Dim) {
		return nil, fmt.Errorf("no usable %s embedding for this item", m.ID)
	}
	return embedvec.Normalize(v), nil
}

// A concept click searches by text alone. Signed weights optionally steer
// from the selected image, using plain cross-modal cosine in both cases.
func (s *semanticExplorer) search(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Path  string
		Terms map[string]float32
	}
	if !semanticPost(w, r, &req) {
		return
	}
	if len(req.Terms) == 0 || len(req.Terms) > 16 {
		httpError(w, "use 1 to 16 concepts", 400)
		return
	}
	m := tasks.TextSearchModel()
	var vecs [][]float32
	var weights []float32
	if req.Path != "" {
		v, err := s.image(m, req.Path)
		if err != nil {
			httpError(w, err.Error(), 404)
			return
		}
		vecs = append(vecs, v)
		weights = append(weights, 1)
	}
	// A steering adjustment only needs the involved labels. Avoid loading
	// the entire dictionary on each slider change.
	for label, weight := range req.Terms {
		if weight == 0 || weight < -4 || weight > 4 {
			httpError(w, "invalid concept weight", 400)
			return
		}
		var blob []byte
		err := s.db.QueryRowContext(r.Context(), "SELECT vector FROM semantic_concept WHERE model=? AND label=?", m.ID, label).Scan(&blob)
		if err != nil && err != sql.ErrNoRows {
			httpError(w, err.Error(), 500)
			return
		}
		v, err := embedvec.Decode(blob)
		if err != nil || !validSemanticVector(v, m.Dim) {
			httpError(w, "unknown concept, refresh the vocabulary", 400)
			return
		}
		vecs = append(vecs, v)
		weights = append(weights, weight)
	}
	query, err := embedvec.Combine(vecs, weights)
	if err != nil {
		httpError(w, err.Error(), 400)
		return
	}
	hits, err := tasks.SearchByTextVector(s.db, m.ID, query, 49, nil)
	if err != nil {
		httpError(w, err.Error(), 500)
		return
	}
	writeJSON(w, semanticHits(hits, req.Path, 48))
}

func semanticHits(hits []tasks.SimilarHit, path string, limit int) []tasks.SimilarHit {
	out := make([]tasks.SimilarHit, 0, limit)
	for _, hit := range hits {
		if hit.Path != path {
			out = append(out, hit)
		}
		if len(out) == limit {
			break
		}
	}
	return out
}
