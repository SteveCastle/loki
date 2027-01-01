package main

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	depspkg "github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/platform"
	"github.com/stevecastle/shrike/storage"
	"github.com/stevecastle/shrike/tasks"
)

// redirectToPresigned sends the browser to a presigned URL for an s3://
// object, matching mediaFileHandler's serving strategy.
func redirectToPresigned(w http.ResponseWriter, r *http.Request, backend storage.Backend, path string) {
	u, err := backend.MediaURL(path)
	if err != nil {
		log.Printf("Failed to generate presigned URL for %s: %v", path, err)
		http.Error(w, "Failed to generate media URL", http.StatusInternalServerError)
		return
	}
	http.Redirect(w, r, u, http.StatusFound)
}

// wireRemoteExistence gives the media package a way to answer existence for
// s3:// paths (browser Exists flag, existence-filtered samplers). The
// registry is updated in place on config reload, so capturing it once at
// startup is safe. Network errors report as existing — "unknown" must not
// render as missing.
func wireRemoteExistence(reg *storage.Registry) {
	const remoteExistsConcurrency = 16
	// Library cleanup groups paths by the configured root containing them
	// and refuses to forget items on a root it cannot see — a bucket that was
	// removed from the configuration must not read as "every object gone".
	media.SetRemoteRootChecker(func(root string) bool { return reg.BackendFor(root) != nil })
	media.SetCleanupRootResolver(func(p string) (string, bool) {
		if lb, ok := reg.BackendFor(p).(*storage.LocalBackend); ok && lb != nil {
			return lb.RootPath(), true
		}
		return "", false
	})
	media.SetRemoteExistsChecker(func(paths []string) map[string]bool {
		out := make(map[string]bool, len(paths))
		if len(paths) == 0 {
			return out
		}
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		sem := make(chan struct{}, remoteExistsConcurrency)
		var mu sync.Mutex
		var wg sync.WaitGroup
		for _, p := range paths {
			backend := reg.BackendFor(p)
			if backend == nil {
				out[p] = false
				continue
			}
			wg.Add(1)
			go func(p string, b storage.Backend) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				exists, err := b.Exists(ctx, p)
				mu.Lock()
				out[p] = exists || err != nil
				mu.Unlock()
			}(p, backend)
		}
		wg.Wait()
		return out
	})
}

func formatFileSize(bytes int64) string {
	const (
		KB = 1024
		MB = KB * 1024
		GB = MB * 1024
	)
	switch {
	case bytes >= GB:
		return fmt.Sprintf("%.2f GB", float64(bytes)/float64(GB))
	case bytes >= MB:
		return fmt.Sprintf("%.2f MB", float64(bytes)/float64(MB))
	case bytes >= KB:
		return fmt.Sprintf("%.2f KB", float64(bytes)/float64(KB))
	default:
		return fmt.Sprintf("%d Bytes", bytes)
	}
}

// ---- Request/Response types ----

type mediaRequest struct {
	Tags []string `json:"tags"`
	Mode string   `json:"mode"`
}

type searchRequest struct {
	Description   string   `json:"description"`
	Tags          []string `json:"tags"`
	FilteringMode string   `json:"filteringMode"`
}

type pathRequest struct {
	Path string `json:"path"`
}

type mediaPreviewRequest struct {
	DBPath   string `json:"dbPath"`
	Priority string `json:"priority"`

	SearchPreview bool    `json:"searchPreview"`
	Path          string  `json:"path"`
	Cache         any     `json:"cache"`
	TimeStamp     float64 `json:"timeStamp"`
}

type gifMetadataResponse struct {
	FrameCount int     `json:"frameCount"`
	Duration   float64 `json:"duration"`
}

type mediaMetadataResponse struct {
	Width    int     `json:"width"`
	Height   int     `json:"height"`
	Duration float64 `json:"duration,omitempty"`
}

type descriptionRequest struct {
	Path        string `json:"path"`
	Description string `json:"description"`
}

// ---- Helper ----

func writeJSON(w http.ResponseWriter, data any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(data)
}

func readJSON(r *http.Request, v any) error {
	return json.NewDecoder(r.Body).Decode(v)
}

func httpError(w http.ResponseWriter, msg string, code int) {
	http.Error(w, fmt.Sprintf(`{"error":%q}`, msg), code)
}

// ---- Transactions ----

type sqlStmt struct {
	query string
	args  []any
}

func stmt(query string, args ...any) sqlStmt { return sqlStmt{query, args} }

func execEach(tx *sql.Tx, stmts ...sqlStmt) error {
	for _, s := range stmts {
		if _, err := tx.Exec(s.query, s.args...); err != nil {
			return err
		}
	}
	return nil
}

// runTx runs fn in a transaction and commits only if every statement
// succeeded; otherwise it rolls back and writes the error response
// (409 for a uniqueness conflict, e.g. renaming onto an existing label).
// Reports whether the transaction committed. The multi-statement handlers
// used to ignore each Exec and commit regardless, so a rename onto an
// existing label could move the assignments while the label update failed,
// and still answer 200.
func runTx(w http.ResponseWriter, db *sql.DB, fn func(tx *sql.Tx) error) bool {
	tx, err := db.Begin()
	if err != nil {
		httpError(w, err.Error(), http.StatusInternalServerError)
		return false
	}
	if err := fn(tx); err != nil {
		_ = tx.Rollback()
		code := http.StatusInternalServerError
		if strings.Contains(err.Error(), "UNIQUE constraint failed") {
			code = http.StatusConflict
		}
		httpError(w, err.Error(), code)
		return false
	}
	if err := tx.Commit(); err != nil {
		httpError(w, err.Error(), http.StatusInternalServerError)
		return false
	}
	return true
}

// ---- Media handlers ----

func lokiMediaHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req mediaRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}

		if len(req.Tags) == 0 {
			// No tags: return all media with full item fields
			rows, err := deps.DB.QueryContext(r.Context(), `
				SELECT m.path, '' AS tag_label, '' AS category_label,
					0 AS weight, 0 AS time_stamp, 0 AS created_at,
					m.height, m.width, m.elo, m.battles, COALESCE(m.mtime, 0)
				FROM media m ORDER BY m.path`)
			if err != nil {
				httpError(w, err.Error(), http.StatusInternalServerError)
				return
			}
			defer rows.Close()
			streamMediaRows(w, rows, scanTagJoinItem)
			return
		}

		// With tags: filter by tag assignments, return full item fields
		mode := strings.ToUpper(req.Mode)
		if mode == "" {
			mode = "EXCLUSIVE"
		}

		placeholders := make([]string, len(req.Tags))
		args := make([]any, len(req.Tags))
		for i, t := range req.Tags {
			placeholders[i] = "?"
			args[i] = t
		}
		ph := strings.Join(placeholders, ",")

		var query string
		if mode == "EXCLUSIVE" {
			query = fmt.Sprintf(`
				SELECT mtbc.media_path, mtbc.tag_label, mtbc.category_label,
					mtbc.weight, mtbc.time_stamp, mtbc.created_at,
					m.height, m.width, m.elo, m.battles, COALESCE(m.mtime, 0)
				FROM media_tag_by_category mtbc
				LEFT JOIN media m ON m.path = mtbc.media_path
				WHERE mtbc.tag_label IN (%s)
				GROUP BY mtbc.media_path
				HAVING COUNT(DISTINCT mtbc.tag_label) = ?
				ORDER BY mtbc.media_path`, ph)
			args = append(args, len(req.Tags))
		} else {
			query = fmt.Sprintf(`
				SELECT mtbc.media_path, mtbc.tag_label, mtbc.category_label,
					mtbc.weight, mtbc.time_stamp, mtbc.created_at,
					m.height, m.width, m.elo, m.battles, COALESCE(m.mtime, 0)
				FROM media_tag_by_category mtbc
				LEFT JOIN media m ON m.path = mtbc.media_path
				WHERE mtbc.tag_label IN (%s)
				ORDER BY mtbc.media_path`, ph)
		}

		rows, err := deps.DB.QueryContext(r.Context(), query, args...)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		defer rows.Close()
		streamMediaRows(w, rows, scanTagJoinItem)
	}
}

func lokiMediaSearchHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req searchRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}

		query := `SELECT m.path, '' AS tag_label, '' AS category_label,
			0 AS weight, 0 AS time_stamp, 0 AS created_at,
			m.height, m.width, m.elo, m.battles, COALESCE(m.mtime, 0)
			FROM media m WHERE m.description LIKE ? ORDER BY m.path`
		rows, err := deps.DB.QueryContext(r.Context(), query, "%"+req.Description+"%")
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		defer rows.Close()
		streamMediaRows(w, rows, scanTagJoinItem)
	}
}

func lokiSimilarHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Query().Get("path")
		if path == "" {
			httpError(w, "path is required", http.StatusBadRequest)
			return
		}
		limit := 50
		if l := r.URL.Query().Get("limit"); l != "" {
			if n, err := strconv.Atoi(l); err == nil && n > 0 {
				limit = n
			}
		}
		hits, err := tasks.SimilarByPathOrEmbed(r.Context(), deps.DB, tasks.ActiveEmbedModel().ID, path, limit, nil)
		if err != nil {
			log.Printf("similar search failed (path=%q model=%q): %v", path, tasks.ActiveEmbedModel().ID, err)
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, hits)
	}
}

func lokiVisualSearchHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query().Get("q")
		if q == "" {
			httpError(w, "q is required", http.StatusBadRequest)
			return
		}
		limit := 50
		if l := r.URL.Query().Get("limit"); l != "" {
			if n, err := strconv.Atoi(l); err == nil && n > 0 {
				limit = n
			}
		}
		hits, err := tasks.SearchByText(r.Context(), deps.DB, q, limit, nil)
		if err != nil {
			log.Printf("visual (text) search failed (q=%q): %v", q, err)
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, hits)
	}
}

// decodeImageDataURL decodes a base64 image payload, with or without a
// `data:<mime>;base64,` prefix — the renderer's clip predicates carry a PNG
// data URL so the same value can double as the chip thumbnail.
func decodeImageDataURL(s string) ([]byte, error) {
	if strings.HasPrefix(s, "data:") {
		i := strings.Index(s, ",")
		if i < 0 {
			return nil, errors.New("malformed data URL")
		}
		s = s[i+1:]
	}
	return base64.StdEncoding.DecodeString(s)
}

// blendTextWeight resolves a blended predicate's text share: clamped to [0,1],
// defaulting to an even 0.5 when the client sent text without a weight.
func blendTextWeight(w *float64) float32 {
	if w == nil {
		return 0.5
	}
	v := *w
	if v < 0 {
		v = 0
	}
	if v > 1 {
		v = 1
	}
	return float32(v)
}

// compositeTerms builds the term list for a multi-node similarity predicate:
// the base term (the predicate's own value, weight 1) plus every blend node,
// each with its signed weight (0..1 magnitude, negated by Negative). The
// legacy Text field folds in as one more text term for mixed old/new clients.
func compositeTerms(base tasks.QueryTerm, p Predicate) ([]tasks.QueryTerm, error) {
	terms := []tasks.QueryTerm{base}
	if t := strings.TrimSpace(p.Text); t != "" {
		terms = append(terms, tasks.QueryTerm{Kind: "text", Value: t, Weight: blendTextWeight(p.TextWeight)})
	}
	for _, n := range p.Nodes {
		w := float32(1)
		if n.Weight != nil {
			w = blendTextWeight(n.Weight) // same 0..1 clamp
		}
		if w == 0 {
			continue // zero-weight nodes contribute nothing
		}
		if n.Negative {
			w = -w
		}
		switch n.Kind {
		case "image":
			terms = append(terms, tasks.QueryTerm{Kind: "path", Value: n.Value, Weight: w})
		case "clip":
			img, err := decodeImageDataURL(n.Value)
			if err != nil {
				return nil, fmt.Errorf("blend node clip: %w", err)
			}
			terms = append(terms, tasks.QueryTerm{Kind: "image", Image: img, Weight: w})
		case "text":
			if v := strings.TrimSpace(n.Value); v != "" {
				terms = append(terms, tasks.QueryTerm{Kind: "text", Value: v, Weight: w})
			}
		default:
			return nil, fmt.Errorf("unknown blend node kind %q", n.Kind)
		}
	}
	return terms, nil
}

// searchComposite dispatches a multi-node similarity predicate by its
// BlendMode: "shared" scores candidates against every positive term at once
// (must-match-all), anything else blends the terms into one centroid vector
// (the historical behavior).
func searchComposite(ctx context.Context, db *sql.DB, p Predicate, terms []tasks.QueryTerm, limit int, allow tasks.PathSet) ([]tasks.SimilarHit, error) {
	if p.BlendMode == "shared" {
		return tasks.SearchBySharedConcept(ctx, db, terms, limit, allow)
	}
	return tasks.SearchByComposite(ctx, db, terms, limit, allow)
}

// sortItemsByScore orders items (each a map with "path") by descending score
// from scoreByPath, attaching item["score"]. Stable for equal scores.
// isVisualPredicate reports whether p is resolved via the embedding backend —
// the same guard the resolution loop and platform.ts use: a visual type with a
// non-empty value.
func isVisualPredicate(p Predicate) bool {
	return (p.Type == "similar" || p.Type == "visual" || p.Type == "clip" || p.Type == "face") &&
		p.Value != ""
}

// allAndPredicates reports whether every connector in the left-to-right
// predicate chain is AND, mirroring BuildMediaQuery: a predicate's explicit
// Join overrides mode, and empty-value predicates don't participate.
func allAndPredicates(preds []Predicate, mode string) bool {
	defaultJoin := "AND"
	if mode == "OR" {
		defaultJoin = "OR"
	}
	first := true
	for _, p := range preds {
		if p.Value == "" {
			continue
		}
		if first {
			// The first valid predicate is the base; its own Join is unused.
			first = false
			continue
		}
		join := p.Join
		if join != "AND" && join != "OR" {
			join = defaultJoin
		}
		if join != "AND" {
			return false
		}
	}
	return true
}

// resolveFilterPaths runs the query's NON-visual predicates and returns the
// matching path set — the universe an all-AND query's similarity scans are
// restricted to. A broad filter can return a large set; that is the price of
// filter-first semantics, and the subsequent vector scan only scores this set,
// so narrow filters make the search cheaper, not costlier.
func resolveFilterPaths(deps *Dependencies, preds []Predicate, mode string) (tasks.PathSet, error) {
	sqlPreds := make([]Predicate, 0, len(preds))
	for _, p := range preds {
		switch p.Type {
		case "similar", "visual", "clip", "face":
			continue
		}
		sqlPreds = append(sqlPreds, p)
	}
	querySQL, params := BuildMediaQuery(sqlPreds, mode)
	rows, err := deps.DB.Query(querySQL, params...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	allow := tasks.PathSet{}
	for rows.Next() {
		// Same 10-column positional scan as the result loop; only path is kept.
		var path string
		var elo, weight, timeStamp sql.NullFloat64
		var height, width, createdAt, battles sql.NullInt64
		var tagLabel sql.NullString
		if err := rows.Scan(&path, &elo, &height, &width,
			&weight, &tagLabel, &timeStamp, &createdAt, &battles, new(int64)); err != nil {
			continue
		}
		allow[path] = struct{}{}
	}
	return allow, rows.Err()
}

// maxVisualCandidateLimit bounds a widened similarity chip: past this the
// "top N most similar" is effectively the whole library anyway.
const maxVisualCandidateLimit = 1_000_000

// predicateLimit is a visual predicate's candidate cap: its own Limit when
// set (clamped to maxVisualCandidateLimit), else def.
func predicateLimit(p Predicate, def int) int {
	if p.Limit <= 0 {
		return def
	}
	if p.Limit > maxVisualCandidateLimit {
		return maxVisualCandidateLimit
	}
	return p.Limit
}

func lokiMediaQueryHandler(deps *Dependencies) http.HandlerFunc {
	type queryRequest struct {
		Predicates []Predicate `json:"predicates"`
		Mode       string      `json:"mode"`
	}
	// Candidate cap for visual predicates: we pull the top-N most similar paths
	// from the ANN/brute-force search, then compose them with the other SQL
	// predicates. 1000 balances recall vs. the SQL IN-list size (well under
	// SQLite's 32766 var cap). For all-AND queries the similarity scan is
	// restricted to the set matching the OTHER predicates first, so
	// `visual:x AND tag:y` returns the top-N most similar items WITHIN tag:y —
	// not tag:y intersected with the global top-N (which silently dropped
	// matches ranked beyond the cap).
	const visualCandidateLimit = 1000

	return func(w http.ResponseWriter, r *http.Request) {
		var req queryRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}

		// Filter-first: when every predicate is AND-composed and the query
		// mixes visual and SQL predicates, resolve the SQL side into a path
		// set the similarity scans are restricted to. OR/mixed chains keep
		// resolve-then-compose — there the visual predicate stands alone in
		// the boolean expression rather than narrowing the others.
		hasVisualPred := false
		hasSQLPred := false
		for _, p := range req.Predicates {
			if isVisualPredicate(p) {
				hasVisualPred = true
			} else if p.Value != "" {
				hasSQLPred = true
			}
		}
		var allow tasks.PathSet
		if hasVisualPred && hasSQLPred && allAndPredicates(req.Predicates, req.Mode) {
			var err error
			allow, err = resolveFilterPaths(deps, req.Predicates, req.Mode)
			if err != nil {
				httpError(w, err.Error(), http.StatusInternalServerError)
				return
			}
		}

		// Resolve visual predicates (similar/visual/clip) into path sets before
		// BuildMediaQuery, which is pure and cannot call the model.
		scoreByPath := map[string]float32{}
		var moments []tasks.MomentHit
		var scoped bool
		hasVisual := false
		for i := range req.Predicates {
			pt := req.Predicates[i].Type
			val := req.Predicates[i].Value
			if isVisualPredicate(req.Predicates[i]) {
				hasVisual = true
				if allow != nil && len(allow) == 0 {
					// The SQL filter matched nothing: the intersection is empty
					// no matter what the scan would return, so skip the model
					// call entirely (Resolved stays nil → clause (1=0)).
					continue
				}
				var hits []tasks.SimilarHit
				var err error
				// The chip's own cap (widened 1000 at a time), else the default.
				limit := predicateLimit(req.Predicates[i], visualCandidateLimit)
				if p := req.Predicates[i]; p.Scope != "" {
					if scoped {
						httpError(w, "Use one video moment search at a time. Combine references on that chip.", http.StatusBadRequest)
						return
					}
					scoped = true
					found, err := queryMoments(deps, r, p, limit, allow)
					if err != nil {
						httpError(w, err.Error(), http.StatusBadRequest)
						return
					}
					if !p.Exclude {
						moments = found
					}
					seen := tasks.PathSet{}
					for _, h := range found {
						if _, ok := seen[h.Path]; ok {
							continue
						}
						seen[h.Path] = struct{}{}
						req.Predicates[i].Resolved = append(req.Predicates[i].Resolved, h.Path)
					}
					continue
				}
				// An image predicate carrying text becomes a blended query: one
				// combined vector ((1-w)*image + w*text) cosine-scanned once,
				// rather than two independently-resolved path sets.
				blendText := strings.TrimSpace(req.Predicates[i].Text)
				hasNodes := len(req.Predicates[i].Nodes) > 0
				switch pt {
				case "similar":
					if hasNodes {
						var terms []tasks.QueryTerm
						terms, err = compositeTerms(tasks.QueryTerm{Kind: "path", Value: val, Weight: 1}, req.Predicates[i])
						if err == nil {
							hits, err = searchComposite(r.Context(), deps.DB, req.Predicates[i], terms, limit, allow)
						}
					} else if blendText != "" {
						hits, err = tasks.SearchByPathAndText(r.Context(), deps.DB, val, blendText, blendTextWeight(req.Predicates[i].TextWeight), limit, allow)
					} else {
						hits, err = tasks.SimilarByPathOrEmbed(r.Context(), deps.DB, tasks.ActiveEmbedModel().ID, val, limit, allow)
					}
				case "clip":
					// A captured screen region: the value is a PNG data URL.
					var image []byte
					if image, err = decodeImageDataURL(val); err == nil {
						if hasNodes {
							var terms []tasks.QueryTerm
							terms, err = compositeTerms(tasks.QueryTerm{Kind: "image", Image: image, Weight: 1}, req.Predicates[i])
							if err == nil {
								hits, err = searchComposite(r.Context(), deps.DB, req.Predicates[i], terms, limit, allow)
							}
						} else if blendText != "" {
							hits, err = tasks.SearchByImageAndText(r.Context(), deps.DB, image, blendText, blendTextWeight(req.Predicates[i].TextWeight), limit, allow)
						} else {
							hits, err = tasks.SearchByImage(r.Context(), deps.DB, image, limit, allow)
						}
					}
				case "face":
					// Face identity: the value is a library path ("find this
					// person") or a captured-region PNG data URL. Matches by
					// face embedding, collapsed to one hit per media item.
					var faceHits []tasks.FaceHit
					if strings.HasPrefix(val, "data:") {
						var image []byte
						if image, err = decodeImageDataURL(val); err == nil {
							faceHits, err = tasks.SearchFacesByImage(r.Context(), deps.DB, image, limit, allow)
						}
					} else {
						faceHits, err = tasks.SearchFacesByMediaPath(r.Context(), deps.DB, val, limit, allow)
					}
					hits = tasks.FaceHitsToMediaHits(faceHits)
				default: // "visual": free-text → image search, composable like similar/clip
					if hasNodes {
						var terms []tasks.QueryTerm
						terms, err = compositeTerms(tasks.QueryTerm{Kind: "text", Value: val, Weight: 1}, req.Predicates[i])
						if err == nil {
							hits, err = searchComposite(r.Context(), deps.DB, req.Predicates[i], terms, limit, allow)
						}
					} else {
						hits, err = tasks.SearchByText(r.Context(), deps.DB, val, limit, allow)
					}
				}
				if err != nil {
					// A clip/face value can be a multi-hundred-KB data URL — log its size, not the payload.
					logVal := val
					if pt == "clip" || strings.HasPrefix(val, "data:") {
						logVal = fmt.Sprintf("<%s %d bytes>", pt, len(val))
					}
					log.Printf("query: %s predicate %q failed (model=%q): %v", pt, logVal, tasks.ActiveEmbedModel().ID, err)
					httpError(w, err.Error(), http.StatusInternalServerError)
					return
				}
				paths := make([]string, 0, len(hits))
				for _, h := range hits {
					paths = append(paths, h.Path)
					// Merge scores with MAX so multi-predicate composites keep the best.
					if s, ok := scoreByPath[h.Path]; !ok || h.Score > s {
						scoreByPath[h.Path] = h.Score
					}
				}
				req.Predicates[i].Resolved = paths
			}
		}

		querySQL, params := BuildMediaQuery(req.Predicates, req.Mode)
		// QueryContext: a superseded query (the user edited a chip) stops
		// scanning when its client goes away instead of running to the end.
		rows, err := deps.DB.QueryContext(r.Context(), querySQL, params...)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		defer rows.Close()

		if !hasVisual {
			// Plain SQL order: stream it, so a million-row result never sits
			// in memory.
			streamMediaRows(w, rows, scanQueryItem)
			return
		}
		items, err := collectMediaRows(rows, scanQueryItem)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if len(moments) > 0 {
			items = expandMoments(items, moments, scoreByPath)
		} else {
			sortMediaItemsByScore(items, scoreByPath)
			// SQL expansion can return identical photos in a different order.
			// Resolve only exact ties for a standalone reference.
			if len(req.Predicates) == 1 && len(items) > 1 {
				p := req.Predicates[0]
				if p.Type == "similar" && !p.Exclude && p.Scope == "" && p.Text == "" && len(p.Nodes) == 0 {
					for i, item := range items {
						if *item.Score != *items[0].Score {
							break
						}
						if item.Path == p.Value {
							copy(items[1:i+1], items[:i])
							items[0] = item
							break
						}
					}
				}
			}
		}
		writeMediaItems(w, items)
	}
}

func lokiMediaMetadataHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req pathRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		// Opens the file itself (generation text chunks): scope it for
		// public visitors like the preview and file handlers, or any local
		// path on the server is readable.
		if !mediaReadAllowed(deps, r, req.Path) {
			httpError(w, "path is not within any configured storage root", http.StatusForbidden)
			return
		}

		var width, height, size sql.NullInt64
		var description, transcript, hash sql.NullString
		deps.DB.QueryRow(
			"SELECT width, height, size, description, transcript, hash FROM media WHERE path = ?",
			req.Path,
		).Scan(&width, &height, &size, &description, &transcript, &hash)

		fileMetadata := map[string]any{
			"size":     "0 Bytes",
			"modified": "",
			"width":    0,
			"height":   0,
		}
		if width.Valid {
			fileMetadata["width"] = int(width.Int64)
		}
		if height.Valid {
			fileMetadata["height"] = int(height.Int64)
		}
		if size.Valid {
			fileMetadata["size"] = formatFileSize(size.Int64)
		}

		resp := map[string]any{
			"fileMetadata": fileMetadata,
			"hash":         "",
		}
		if description.Valid {
			resp["description"] = description.String
		}
		if transcript.Valid {
			resp["transcript"] = transcript.String
		}
		if hash.Valid {
			resp["hash"] = hash.String
		}
		// What an AI generator wrote into the file (ComfyUI workflow, WebUI
		// parameters…) — local files only; a remote object just has none.
		if chunks := readGenerationText(req.Path); chunks != nil {
			resp["textChunks"] = chunks
		}
		writeJSON(w, resp)
	}
}

func lokiMediaTagsHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req pathRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}

		rows, err := deps.DB.Query(`
			SELECT tag_label, category_label, weight, time_stamp
			FROM media_tag_by_category
			WHERE media_path = ?`, req.Path)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		defer rows.Close()

		var tags []map[string]any
		for rows.Next() {
			var tagLabel, catLabel string
			var weight, timeStamp float64
			rows.Scan(&tagLabel, &catLabel, &weight, &timeStamp)
			tags = append(tags, map[string]any{
				"tag_label":      tagLabel,
				"category_label": catLabel,
				"weight":         weight,
				"time_stamp":     timeStamp,
			})
		}
		if tags == nil {
			tags = []map[string]any{}
		}
		writeJSON(w, map[string]any{"tags": tags})
	}
}

func lokiUpdateDescriptionHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req descriptionRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}

		_, err := deps.DB.Exec("UPDATE media SET description = ? WHERE path = ?", req.Description, req.Path)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{})
	}
}

func lokiMediaPreviewHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req mediaPreviewRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		// Reads/generates a thumbnail from req.Path — scope it for anon.
		if !mediaReadAllowed(deps, r, req.Path) {
			httpError(w, "path is not within any configured storage root", http.StatusForbidden)
			return
		}

		// Return the thumbnail path if it exists in DB
		var thumbPath sql.NullString
		cacheStr, ok := req.Cache.(string)
		if !ok || cacheStr == "" {
			// cache is false or not a string — no thumbnail to look up
			writeJSON(w, nil)
			return
		}
		cache := cacheStr
		// Whitelist cache column names to prevent SQL injection
		switch cache {
		case "thumbnail_path_100", "thumbnail_path_600", "thumbnail_path_1200":
			// valid
		default:
			cache = "thumbnail_path_600"
		}
		if m := previewManagerFor(deps.DB); m != nil && (!strings.HasPrefix(req.Path, "s3://") || req.SearchPreview || req.DBPath != "") {
			if req.DBPath != "" && !samePreviewPath(req.DBPath, m.library) {
				httpError(w, "different library", http.StatusConflict)
				return
			}
			managedResponse(w, r, m, previewRequest{Path: req.Path, Cache: cache, TimeStamp: req.TimeStamp, Search: req.SearchPreview, Priority: req.Priority}, false)
			return
		}
		if req.DBPath != "" {
			httpError(w, "managed thumbnails unavailable", http.StatusServiceUnavailable)
			return
		}
		if req.SearchPreview {
			if currentConfig.DBPath == "" || getFileType(req.Path) != "video" {
				httpError(w, "a library and video are required for search previews", http.StatusBadRequest)
				return
			}
			root := filepath.Join(filepath.Dir(currentConfig.DBPath), searchPreviewDir)
			path, err := searchThumbnail(r.Context(), deps.Storage, req.Path, root, cache, req.TimeStamp, false)
			if err != nil {
				httpError(w, "search preview generation failed", http.StatusInternalServerError)
				return
			}
			writeJSON(w, path)
			return
		}
		if req.TimeStamp == 0 {
			deps.DB.QueryRow(
				fmt.Sprintf("SELECT %s FROM media WHERE path = ?", cache),
				req.Path,
			).Scan(&thumbPath)
		}

		if thumbPath.Valid && thumbPath.String != "" {
			if strings.HasPrefix(thumbPath.String, "s3://") {
				backend := deps.Storage.BackendFor(thumbPath.String)
				if backend != nil {
					exists, _ := backend.Exists(r.Context(), thumbPath.String)
					if exists {
						writeJSON(w, thumbPath.String)
						return
					}
				}
			} else if _, err := os.Stat(thumbPath.String); err == nil {
				writeJSON(w, thumbPath.String)
				return
			}
		}

		// Generate thumbnail — S3 or local
		if strings.HasPrefix(req.Path, "s3://") {
			backend := deps.Storage.BackendFor(req.Path)
			if backend == nil {
				writeJSON(w, nil)
				return
			}
			s3b, ok := backend.(*storage.S3Backend)
			if !ok {
				writeJSON(w, nil)
				return
			}
			generated, err := generateS3ThumbnailThrottled(r.Context(), req.Path, s3b, cache, req.TimeStamp)
			if err != nil {
				log.Printf("S3 thumbnail generation failed for %s: %v", req.Path, err)
				httpError(w, fmt.Sprintf("S3 thumbnail generation failed: %v", err), http.StatusInternalServerError)
				return
			}
			if req.TimeStamp == 0 {
				deps.DB.Exec(
					fmt.Sprintf("UPDATE media SET %s = ? WHERE path = ?", cache),
					generated, req.Path,
				)
			}
			log.Printf("Generated S3 thumbnail for %s → %s", req.Path, generated)
			writeJSON(w, generated)
			return
		}

		// Local thumbnail generation
		dbPath := currentConfig.DBPath
		if dbPath == "" {
			writeJSON(w, nil)
			return
		}
		basePath := filepath.Dir(dbPath)

		// Check if thumbnail already exists on disk (e.g. generated by the
		// Electron app which doesn't store the path in the DB).
		expectedPath := getThumbnailPath(req.Path, basePath, cache, req.TimeStamp)
		if thumbnailFileValid(expectedPath) {
			// Thumbnail exists on disk — store in DB for future lookups and return
			if req.TimeStamp == 0 {
				deps.DB.Exec(
					fmt.Sprintf("UPDATE media SET %s = ? WHERE path = ?", cache),
					expectedPath, req.Path,
				)
			}
			writeJSON(w, expectedPath)
			return
		}

		generated, err := generateThumbnailThrottled(r.Context(), req.Path, basePath, cache, req.TimeStamp)
		if err != nil {
			log.Printf("Thumbnail generation failed for %s: %v", req.Path, err)
			httpError(w, fmt.Sprintf("thumbnail generation failed: %v", err), http.StatusInternalServerError)
			return
		}
		if req.TimeStamp == 0 {
			deps.DB.Exec(
				fmt.Sprintf("UPDATE media SET %s = ? WHERE path = ?", cache),
				generated, req.Path,
			)
		}
		log.Printf("Generated thumbnail for %s → %s", req.Path, generated)
		writeJSON(w, generated)
	}
}

// mediaThumbnailHandler serves thumbnail bytes directly via GET.
// It generates the thumbnail on-demand if it doesn't exist yet.
// Query params: path (required), cache (default thumbnail_path_600), ts (optional timestamp for video).
func mediaThumbnailHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "Use GET", http.StatusMethodNotAllowed)
			return
		}

		rawPath := getRawQueryParam(r.URL.RawQuery, "path")
		if rawPath == "" {
			http.Error(w, "Missing path parameter", http.StatusBadRequest)
			return
		}
		filePath, err := url.PathUnescape(rawPath)
		if err != nil {
			http.Error(w, "Invalid path encoding", http.StatusBadRequest)
			return
		}
		filePath = strings.TrimSpace(filePath)
		if filePath == "" {
			http.Error(w, "Empty file path", http.StatusBadRequest)
			return
		}

		// Validate cache parameter
		cache := r.URL.Query().Get("cache")
		switch cache {
		case "thumbnail_path_100", "thumbnail_path_600", "thumbnail_path_1200":
			// valid
		default:
			cache = "thumbnail_path_600"
		}

		// Parse optional timestamp (float to match Electron's behavior)
		timeStamp := 0.0
		if tsStr := r.URL.Query().Get("ts"); tsStr != "" {
			if v, err := strconv.ParseFloat(tsStr, 64); err == nil {
				timeStamp = v
			}
		}

		search, _ := strconv.ParseBool(r.URL.Query().Get("searchPreview"))
		if m := previewManagerFor(deps.DB); m != nil && (search || !strings.HasPrefix(filePath, "s3://")) {
			if !mediaReadAllowed(deps, r, filePath) {
				httpError(w, "media access denied", http.StatusForbidden)
				return
			}
			managedResponse(w, r, m, previewRequest{Path: filePath, Cache: cache, TimeStamp: timeStamp, Search: search}, true)
			return
		}
		if search {
			if !mediaReadAllowed(deps, r, filePath) {
				http.Error(w, "path is not within any configured storage root", http.StatusForbidden)
				return
			}
			if currentConfig.DBPath == "" || getFileType(filePath) != "video" {
				http.Error(w, "a library and video are required for search previews", http.StatusBadRequest)
				return
			}
			root := filepath.Join(filepath.Dir(currentConfig.DBPath), searchPreviewDir)
			path, err := searchThumbnail(r.Context(), deps.Storage, filePath, root, cache, timeStamp, false)
			if err != nil {
				http.Error(w, "Search preview generation failed", http.StatusInternalServerError)
				return
			}
			w.Header().Set("Cache-Control", "private, no-store")
			w.Header().Set("Content-Type", "video/mp4")
			http.ServeFile(w, r, path)
			return
		}

		// A thumbnail recorded in the DB wins — for S3 media it's an
		// s3:// object we can only find through the DB, and the POST
		// preview handler stores its results there.
		var dbThumb sql.NullString
		if timeStamp == 0 {
			deps.DB.QueryRow(
				fmt.Sprintf("SELECT %s FROM media WHERE path = ?", cache),
				filePath,
			).Scan(&dbThumb)
		}
		if dbThumb.Valid && strings.HasPrefix(dbThumb.String, "s3://") {
			if backend := deps.Storage.BackendFor(dbThumb.String); backend != nil {
				if exists, _ := backend.Exists(r.Context(), dbThumb.String); exists {
					redirectToPresigned(w, r, backend, dbThumb.String)
					return
				}
			}
		}

		// S3 source: generate to the bucket (downloads the object, renders
		// with ffmpeg, uploads the thumb) and redirect to a presigned URL.
		if strings.HasPrefix(filePath, "s3://") {
			backend := deps.Storage.BackendFor(filePath)
			if backend == nil {
				http.Error(w, "No storage backend for path", http.StatusNotFound)
				return
			}
			s3b, ok := backend.(*storage.S3Backend)
			if !ok {
				http.Error(w, "Path is not on S3 storage", http.StatusBadRequest)
				return
			}
			generated, genErr := generateS3ThumbnailThrottled(r.Context(), filePath, s3b, cache, timeStamp)
			if genErr != nil {
				log.Printf("S3 thumbnail generation failed for %s: %v", filePath, genErr)
				http.Error(w, "Thumbnail generation failed", http.StatusInternalServerError)
				return
			}
			if timeStamp == 0 {
				deps.DB.Exec(
					fmt.Sprintf("UPDATE media SET %s = ? WHERE path = ?", cache),
					generated, filePath,
				)
			}
			redirectToPresigned(w, r, backend, generated)
			return
		}

		// Non-admin requesters may only thumbnail local files inside a
		// configured storage root.
		if !pathAllowedForRequest(deps, r, filePath) {
			http.Error(w, "path is not within any configured storage root", http.StatusForbidden)
			return
		}

		dbPath := currentConfig.DBPath
		if dbPath == "" {
			http.Error(w, "No database configured", http.StatusInternalServerError)
			return
		}
		basePath := filepath.Dir(dbPath)

		// Check if thumbnail already exists on disk (DB-recorded local path
		// first — it may have been generated with different inputs — then
		// the deterministic computed path).
		thumbPath := ""
		if dbThumb.Valid && dbThumb.String != "" && !strings.HasPrefix(dbThumb.String, "s3://") {
			if thumbnailFileValid(dbThumb.String) {
				thumbPath = dbThumb.String
			}
		}
		if thumbPath == "" {
			thumbPath = getThumbnailPath(filePath, basePath, cache, timeStamp)
		}
		if !thumbnailFileValid(thumbPath) {
			// Not on disk — check if the source file exists before generating
			if !media.CheckFileExists(filePath) {
				http.Error(w, "Source file not found", http.StatusNotFound)
				return
			}

			// Generate the thumbnail
			generated, genErr := generateThumbnailThrottled(r.Context(), filePath, basePath, cache, timeStamp)
			if genErr != nil {
				log.Printf("Thumbnail generation failed for %s: %v", filePath, genErr)
				http.Error(w, "Thumbnail generation failed", http.StatusInternalServerError)
				return
			}
			thumbPath = generated

			// Store in DB for future lookups
			if timeStamp == 0 {
				deps.DB.Exec(
					fmt.Sprintf("UPDATE media SET %s = ? WHERE path = ?", cache),
					thumbPath, filePath,
				)
			}
		}

		// Serve the thumbnail file
		fileInfo, err := os.Stat(thumbPath)
		if err != nil {
			http.Error(w, "Thumbnail not found after generation", http.StatusInternalServerError)
			return
		}

		// Let ServeFile sniff extensionless image thumbnails from their bytes.
		if ext := filepath.Ext(thumbPath); ext != "" {
			w.Header().Set("Content-Type", getContentType(strings.ToLower(ext)))
		}

		// Thumbnails are content-addressed (SHA256 hash) — cache aggressively
		w.Header().Set("Cache-Control", "public, max-age=86400, immutable")
		etag := fmt.Sprintf(`"%s-%d"`, filepath.Base(thumbPath), fileInfo.Size())
		w.Header().Set("ETag", etag)

		if r.Header.Get("If-None-Match") == etag {
			w.WriteHeader(http.StatusNotModified)
			return
		}

		http.ServeFile(w, r, thumbPath)
	}
}

// lokiMediaDeleteHandler removes an item from the library. The file itself is
// never touched (the desktop viewer trashes it before its own cleanup; the web
// UI intentionally leaves files alone) — but the database cleanup is the FULL
// reference set, shared with /api/media/forget: faces and their assertions,
// scan markers, and the battle log too, not just media/tags/embeddings.
func lokiMediaDeleteHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req pathRequest
		if err := readJSON(r, &req); err != nil || strings.TrimSpace(req.Path) == "" {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		res, err := eraseMediaReferences(r.Context(), deps, req.Path)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, res)
	}
}

// eraseMediaReferences removes every database reference to a path via
// media.RemoveItemsFromDB: the media row, tags, embeddings, faces and their
// face-id-keyed assertions (vetoes, cannot-links, ban memberships), person
// cover pointers, scan markers, and battle-log rows — with the registered
// removal hook evicting the path from the vector and face indexes. Shared by
// /api/media/delete and /api/media/forget so their table lists can't drift.
// Mirrored in the Electron viewer (eraseMediaReferences in src/main/media.ts).
func eraseMediaReferences(ctx context.Context, deps *Dependencies, path string) (map[string]any, error) {
	// RemoveItemsFromDB removes the full reference set — faces and their
	// id-keyed assertions, person covers, scan markers, battle-log rows —
	// and reports per-table counts, so nothing is deleted or counted here
	// separately (a second pass would only ever see zero).
	res, err := media.RemoveItemsFromDB(ctx, deps.DB, []string{path})
	if err != nil {
		return nil, err
	}
	media.InvalidateRandomSampleCache()
	if res.FacesRemoved > 0 {
		// The item's faces were in someone's group — open People views are
		// now showing stale counts.
		broadcastPeopleChanged()
	}
	return map[string]any{
		"path":       path,
		"media":      res.MediaItemsRemoved,
		"tags":       res.TagsRemoved,
		"embeddings": res.EmbeddingsRemoved,
		"faces":      res.FacesRemoved,
		"battles":    res.BattlesRemoved,
	}, nil
}

// lokiMediaMoveHandler re-points every database reference from one path to
// another — the bookkeeping half of moving a file on disk. The filesystem is
// never touched; the caller has already moved the file(s).
//
// POST /api/media/move {from, to, prefix?, dryRun?}
//   - prefix: from/to are folders; everything under from moves under to,
//     keeping its sub-path (segment-aligned, so /a/foo never drags /a/foobar).
//   - dryRun: performs the move and rolls it back, so the reported counts are
//     exactly what a real run would change.
//
// A destination that already belongs to another item is a 409, not a merge.
func lokiMediaMoveHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			From   string `json:"from"`
			To     string `json:"to"`
			Prefix bool   `json:"prefix"`
			DryRun bool   `json:"dryRun"`
		}
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		res, err := media.MovePath(r.Context(), deps.DB, req.From, req.To, media.MoveOptions{
			Prefix: req.Prefix,
			DryRun: req.DryRun,
			AfterCommit: func(paths []media.MovedPath) {
				if m := previewManagerFor(deps.DB); m != nil {
					m.moveSources(paths)
				}
			},
		})
		if err != nil {
			var conflict *media.MoveConflictError
			if errors.As(err, &conflict) {
				// 409 with the offending paths: the caller has to decide
				// whether to delete the destination or pick another one.
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusConflict)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"error":     conflict.Error(),
					"conflicts": conflict.Conflicts,
				})
				return
			}
			httpError(w, err.Error(), http.StatusBadRequest)
			return
		}

		if !res.DryRun && res.Items > 0 {
			// Derived in-memory state is keyed by path: the vector index needs
			// re-keying or similarity search keeps returning the old path, and
			// the face index's path→keys map needs the same.
			for _, p := range res.Paths {
				tasks.IndexRenamePath(deps.DB, p.From, p.To)
				tasks.FaceIndexRenamePath(p.From, p.To)
			}
			if res.Truncated {
				// Too many rows to re-key one by one — the next rebuild is the
				// honest fix, and searches stay correct via the DB meanwhile.
				log.Printf("media move: %d items moved, index re-keyed for the first %d; rebuild the index to refresh the rest",
					res.Items, len(res.Paths))
			}
			if res.Rows["face.media_path"] > 0 {
				broadcastPeopleChanged()
			}
		}
		writeJSON(w, res)
	}
}

// lokiMediaForgetHandler erases every database reference to a path WITHOUT
// touching the file: tags, the media row, embeddings, faces (plus the curation
// assertions keyed by those face ids), scan markers, and battle-log rows. It's
// the cleanup for media the viewer can't load — the file is gone or
// permanently unreachable, so there is nothing to trash, only stale rows that
// keep the item in queries, similarity results, and people groups.
// POST /api/media/forget {path} → the per-table counts it removed.
// lokiMediaMergeMetadataHandler consolidates a multi-selection into its FIRST
// path — the synchronous "Merge" action behind the viewer's context-palette
// selection (mirrored by mergeItemMetadata in the Electron main process; keep
// the two in step). The actual work — additive tag/embedding/transcript merge,
// .vtt sidecar move, then deleting the sources and erasing their database
// references — lives in media.MergeInto, shared with the dedupe task.
//
// POST /api/media/merge-metadata {paths: [target, source, ...]}
func lokiMediaMergeMetadataHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Paths []string `json:"paths"`
		}
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		var target string
		var sources []string
		for i, p := range req.Paths {
			p = strings.TrimSpace(p)
			if p == "" {
				continue
			}
			if i == 0 {
				target = p
			} else if p != target {
				sources = append(sources, p)
			}
		}
		if target == "" || len(sources) == 0 {
			httpError(w, "need a target and at least one source path", http.StatusBadRequest)
			return
		}

		res, err := media.MergeInto(r.Context(), deps.DB, target, sources)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if res.FacesRemoved > 0 {
			// The sources' faces were in someone's group — open People views
			// are now showing stale counts.
			broadcastPeopleChanged()
		}
		writeJSON(w, res)
	}
}

func lokiMediaForgetHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req pathRequest
		if err := readJSON(r, &req); err != nil || strings.TrimSpace(req.Path) == "" {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		res, err := eraseMediaReferences(r.Context(), deps, req.Path)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, res)
	}
}

func lokiGifMetadataHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req pathRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		// ffprobe runs on req.Path (a subprocess that speaks network
		// protocols) — scope it for anon so it can't probe arbitrary files
		// or URLs.
		if !mediaReadAllowed(deps, r, req.Path) {
			httpError(w, "path is not within any configured storage root", http.StatusForbidden)
			return
		}
		// Use ffprobe to get gif metadata
		cmd := exec.Command(depspkg.MustBundled("ffprobe"), "-v", "error", "-count_frames",
			"-select_streams", "v:0", "-show_entries",
			"stream=nb_read_frames,duration", "-of", "json", req.Path)
		platform.HideSubprocessWindow(cmd)
		out, err := cmd.Output()
		if err != nil {
			writeJSON(w, nil)
			return
		}

		var probe struct {
			Streams []struct {
				NbReadFrames string `json:"nb_read_frames"`
				Duration     string `json:"duration"`
			} `json:"streams"`
		}
		if err := json.Unmarshal(out, &probe); err != nil || len(probe.Streams) == 0 {
			writeJSON(w, nil)
			return
		}

		frames, _ := strconv.Atoi(probe.Streams[0].NbReadFrames)
		dur, _ := strconv.ParseFloat(probe.Streams[0].Duration, 64)
		writeJSON(w, gifMetadataResponse{FrameCount: frames, Duration: dur})
	}
}

// ---- Taxonomy types ----

type tagRequest struct {
	Label         string  `json:"label"`
	CategoryLabel string  `json:"categoryLabel"`
	Weight        float64 `json:"weight"`
}

type renameRequest struct {
	Label    string `json:"label"`
	NewLabel string `json:"newLabel"`
}

type moveTagRequest struct {
	Label         string `json:"label"`
	CategoryLabel string `json:"categoryLabel"`
}

type orderRequest struct {
	Labels []string `json:"labels"`
}

type weightRequest struct {
	Label  string  `json:"label"`
	Weight float64 `json:"weight"`
}

type updateTimestampRequest struct {
	MediaPath    string  `json:"mediaPath"`
	TagLabel     string  `json:"tagLabel"`
	OldTimestamp float64 `json:"oldTimestamp"`
	NewTimestamp float64 `json:"newTimestamp"`
}

type removeTimestampRequest struct {
	MediaPath string  `json:"mediaPath"`
	TagLabel  string  `json:"tagLabel"`
	Timestamp float64 `json:"timestamp"`
}

type assignmentRequest struct {
	MediaPaths      []string  `json:"mediaPaths"`
	MediaPath       string    `json:"mediaPath"`
	TagLabel        string    `json:"tagLabel"`
	CategoryLabel   string    `json:"categoryLabel"`
	TimeStamp       float64   `json:"timeStamp"`
	ApplyTagPreview bool      `json:"applyTagPreview"`
	TimeStamps      []float64 `json:"timeStamps,omitempty"`
}

type deleteAssignmentRequest struct {
	// MediaPaths (bulk) takes precedence over MediaPath when non-empty.
	MediaPaths []string `json:"mediaPaths"`
	MediaPath  string   `json:"mediaPath"`
	Tag        struct {
		TagLabel       string  `json:"tag_label"`
		TimeStamp      float64 `json:"time_stamp"`
		ExactTimestamp bool    `json:"exactTimestamp"`
	} `json:"tag"`
}

type assignmentWeightRequest struct {
	MediaPath      string  `json:"mediaPath"`
	TagLabel       string  `json:"tagLabel"`
	Weight         float64 `json:"weight"`
	MediaTimeStamp float64 `json:"mediaTimeStamp"`
}

type labelRequest struct {
	Label string `json:"label"`
}

// ---- Taxonomy handlers ----

// Returns the category list only (no tags). Pairs with lokiTaxonomyTagsHandler
// so the renderer can lazy-load tags one category at a time.
func lokiCategoriesHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		rows, err := deps.DB.Query(`
			SELECT label,
			       COALESCE(weight, 0) AS weight,
			       COALESCE(description, '') AS description,
			       COALESCE(tag_view_mode, 'card') AS tag_view_mode,
			       CASE WHEN tag_grouping = 'off' THEN 'off' ELSE 'on' END AS tag_grouping,
			       CASE WHEN thumbnail_shape = 'portrait' THEN 'portrait' ELSE 'landscape' END AS thumbnail_shape
			FROM category
			ORDER BY weight`)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		defer rows.Close()

		type categoryInfo struct {
			Label          string  `json:"label"`
			Weight         float64 `json:"weight"`
			Description    string  `json:"description"`
			TagViewMode    string  `json:"tagViewMode"`
			TagGrouping    string  `json:"tagGrouping"`
			ThumbnailShape string  `json:"thumbnailShape"`
		}
		result := []categoryInfo{}
		for rows.Next() {
			var c categoryInfo
			if err := rows.Scan(&c.Label, &c.Weight, &c.Description, &c.TagViewMode, &c.TagGrouping, &c.ThumbnailShape); err != nil {
				httpError(w, err.Error(), http.StatusInternalServerError)
				return
			}
			result = append(result, c)
		}
		writeJSON(w, result)
	}
}

// Returns tag rows. With ?category=<label> returns just that category's tags;
// without the param returns every tag (used by the search box on first focus).
func lokiTaxonomyTagsHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		category := r.URL.Query().Get("category")
		// Comma-separated categories to leave out. The command palette passes
		// "Suggested", the autotagger's catch-all bucket, which on a real
		// library is ~97% of the tag table — filtering it here keeps those rows
		// off the wire entirely. Mirrors the excludeCategories arg on the
		// Electron IPC handler (src/main/taxonomy.ts).
		var exclude []string
		for _, c := range strings.Split(r.URL.Query().Get("excludeCategory"), ",") {
			if c = strings.TrimSpace(c); c != "" {
				exclude = append(exclude, c)
			}
		}

		// One category's tags also carry the tag group each is listed under.
		// The all-tags list (search index, ~190K rows) stays thin.
		if category != "" {
			lokiCategoryTags(w, deps, category)
			return
		}

		var rows *sql.Rows
		var err error
		switch {
		case len(exclude) > 0:
			rows, err = deps.DB.Query(`
				SELECT label,
				       COALESCE(category_label, '') AS category_label,
				       COALESCE(weight, 0) AS weight
				FROM tag
				WHERE category_label IS NULL
				   OR category_label NOT IN (`+placeholders(len(exclude))+`)
				ORDER BY category_label, weight`, toArgs(exclude)...)
		default:
			rows, err = deps.DB.Query(`
				SELECT label,
				       COALESCE(category_label, '') AS category_label,
				       COALESCE(weight, 0) AS weight
				FROM tag
				ORDER BY category_label, weight`)
		}
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		defer rows.Close()

		type tagInfo struct {
			Label    string  `json:"label"`
			Category string  `json:"category"`
			Weight   float64 `json:"weight"`
		}
		result := []tagInfo{}
		for rows.Next() {
			var t tagInfo
			if err := rows.Scan(&t.Label, &t.Category, &t.Weight); err != nil {
				httpError(w, err.Error(), http.StatusInternalServerError)
				return
			}
			result = append(result, t)
		}
		writeJSON(w, result)
	}
}

func lokiCategoryTags(w http.ResponseWriter, deps *Dependencies, category string) {
	rows, err := deps.DB.Query(`
		SELECT label,
		       COALESCE(category_label, '') AS category_label,
		       COALESCE(weight, 0) AS weight,
		       group_label
		FROM tag
		WHERE category_label = ?
		ORDER BY weight`, category)
	if err != nil {
		httpError(w, err.Error(), http.StatusInternalServerError)
		return
	}
	defer rows.Close()

	type tagInfo struct {
		Label    string  `json:"label"`
		Category string  `json:"category"`
		Weight   float64 `json:"weight"`
		Group    *string `json:"group"`
	}
	result := []tagInfo{}
	for rows.Next() {
		var t tagInfo
		var group sql.NullString
		if err := rows.Scan(&t.Label, &t.Category, &t.Weight, &group); err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if group.Valid && group.String != "" {
			g := group.String
			t.Group = &g
		}
		result = append(result, t)
	}
	writeJSON(w, result)
}

// lokiTaxonomyTagHandler returns full detail for a SINGLE tag.
//
// The counterpart to /api/taxonomy/tags staying thin (label/category/weight for
// the whole ~190K-row table): surfaces that need a tag's description — the
// edit-tag modal — ask for just the row they are editing instead of paying for
// the field on every row. Mirrors the Electron `get-tag` IPC handler.
func lokiTaxonomyTagHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		label := r.URL.Query().Get("label")
		if label == "" {
			httpError(w, "label is required", http.StatusBadRequest)
			return
		}

		var (
			category    string
			weight      float64
			description string
			thumbnail   string
			group       string
		)
		err := deps.DB.QueryRow(`
			SELECT COALESCE(category_label, '') AS category_label,
			       COALESCE(weight, 0) AS weight,
			       COALESCE(description, '') AS description,
			       COALESCE(thumbnail_path_600, '') AS thumbnail_path_600,
			       COALESCE(group_label, '') AS group_label
			FROM tag
			WHERE label = ?`, label).Scan(&category, &weight, &description, &thumbnail, &group)
		if err == sql.ErrNoRows {
			httpError(w, "tag not found", http.StatusNotFound)
			return
		}
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}

		var thumbnailPath *string
		if thumbnail != "" {
			thumbnailPath = &thumbnail
		}
		var groupLabel *string
		if group != "" {
			groupLabel = &group
		}
		writeJSON(w, struct {
			Label       string  `json:"label"`
			Category    string  `json:"category"`
			Weight      float64 `json:"weight"`
			Description string  `json:"description"`
			Thumbnail   *string `json:"thumbnail_path_600"`
			Group       *string `json:"group"`
		}{
			Label:       label,
			Category:    category,
			Weight:      weight,
			Description: description,
			Thumbnail:   thumbnailPath,
			Group:       groupLabel,
		})
	}
}

func lokiTaxonomyHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Must return the same shape as the Electron app:
		// { "categoryLabel": { label: string, weight: number, tags: [{label, category, weight}] } }
		rows, err := deps.DB.Query(`
			SELECT
				c.label AS category_label,
				c.weight AS category_weight,
				COALESCE(c.tag_view_mode, '') AS category_tag_view_mode,
				COALESCE(t.label, '') AS tag_label,
				COALESCE(t.category_label, '') AS tag_category,
				COALESCE(t.weight, 0) AS tag_weight
			FROM category c
			LEFT JOIN tag t ON c.label = t.category_label
			ORDER BY c.weight, t.weight`)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		defer rows.Close()

		type tagInfo struct {
			Label    string  `json:"label"`
			Category string  `json:"category"`
			Weight   float64 `json:"weight"`
		}
		type categoryInfo struct {
			Label       string    `json:"label"`
			Weight      float64   `json:"weight"`
			TagViewMode string    `json:"tagViewMode"`
			Tags        []tagInfo `json:"tags"`
		}

		catMap := make(map[string]*categoryInfo)
		catOrder := []string{}

		for rows.Next() {
			var catLabel, catTagViewMode, tagLabel, tagCategory string
			var catWeight, tagWeight float64
			rows.Scan(&catLabel, &catWeight, &catTagViewMode, &tagLabel, &tagCategory, &tagWeight)

			cat, exists := catMap[catLabel]
			if !exists {
				mode := catTagViewMode
				if mode == "" {
					mode = "card"
				}
				cat = &categoryInfo{Label: catLabel, Weight: catWeight, TagViewMode: mode, Tags: []tagInfo{}}
				catMap[catLabel] = cat
				catOrder = append(catOrder, catLabel)
			}
			if tagLabel != "" {
				cat.Tags = append(cat.Tags, tagInfo{
					Label: tagLabel, Category: tagCategory, Weight: tagWeight,
				})
			}
		}

		result := make(map[string]any)
		for _, label := range catOrder {
			result[label] = catMap[label]
		}
		writeJSON(w, result)
	}
}

func lokiCreateTagHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req tagRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		_, err := deps.DB.Exec(
			"INSERT INTO tag (label, category_label, weight) VALUES (?, ?, ?)",
			req.Label, req.CategoryLabel, req.Weight)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{"label": req.Label})
	}
}

func lokiRenameTagHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer previewTagsChanged(deps.DB)
		var req renameRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			return execEach(tx,
				stmt("UPDATE tag SET label = ? WHERE label = ?", req.NewLabel, req.Label),
				stmt("UPDATE media_tag_by_category SET tag_label = ? WHERE tag_label = ?", req.NewLabel, req.Label))
		}) {
			return
		}
		writeJSON(w, map[string]string{})
	}
}

func lokiMoveTagHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req moveTagRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		// Groups belong to a category, so a tag leaves its group when it moves.
		// Its assignments move with it: deleting the old category would
		// otherwise delete them by their stale category_label.
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			return execEach(tx,
				stmt("UPDATE tag SET category_label = ?, group_label = NULL WHERE label = ?", req.CategoryLabel, req.Label),
				stmt("UPDATE media_tag_by_category SET category_label = ? WHERE tag_label = ?", req.CategoryLabel, req.Label))
		}) {
			return
		}
		writeJSON(w, map[string]string{})
	}
}

// DELETE /api/tags {label, categoryLabel?} — a categoryLabel that isn't the
// tag's own is a 409, so a caller working from a stale view of the taxonomy
// can't delete a tag it thinks lives elsewhere.
func lokiDeleteTagHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer previewTagsChanged(deps.DB)
		var req struct {
			Label         string `json:"label"`
			CategoryLabel string `json:"categoryLabel"`
		}
		if err := readJSON(r, &req); err != nil || req.Label == "" {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		if req.CategoryLabel != "" {
			var owner sql.NullString
			err := deps.DB.QueryRow("SELECT category_label FROM tag WHERE label = ?", req.Label).Scan(&owner)
			if err != nil && err != sql.ErrNoRows {
				httpError(w, err.Error(), http.StatusInternalServerError)
				return
			}
			if err == nil && owner.String != req.CategoryLabel {
				httpError(w, fmt.Sprintf("tag %q belongs to category %q, not %q", req.Label, owner.String, req.CategoryLabel), http.StatusConflict)
				return
			}
		}
		var removed int64
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			res, err := tx.Exec("DELETE FROM media_tag_by_category WHERE tag_label = ?", req.Label)
			if err != nil {
				return err
			}
			removed, _ = res.RowsAffected()
			_, err = tx.Exec("DELETE FROM tag WHERE label = ?", req.Label)
			return err
		}) {
			return
		}
		// Cascade may have removed paths from the swipe pool.
		media.InvalidateRandomSampleCache()
		writeJSON(w, map[string]any{"label": req.Label, "assignments": removed})
	}
}

func lokiOrderTagsHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req orderRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			for i, label := range req.Labels {
				if _, err := tx.Exec("UPDATE tag SET weight = ? WHERE label = ?", float64(i), label); err != nil {
					return err
				}
			}
			return nil
		}) {
			return
		}
		writeJSON(w, map[string]string{})
	}
}

func lokiUpdateTagWeightHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req weightRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		deps.DB.Exec("UPDATE tag SET weight = ? WHERE label = ?", req.Weight, req.Label)
		writeJSON(w, map[string]string{})
	}
}

func lokiUpdateTimestampHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer previewTagsChanged(deps.DB)
		var req updateTimestampRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		deps.DB.Exec(`UPDATE media_tag_by_category SET time_stamp = ?
			WHERE media_path = ? AND tag_label = ? AND time_stamp = ?`,
			req.NewTimestamp, req.MediaPath, req.TagLabel, req.OldTimestamp)
		writeJSON(w, map[string]string{})
	}
}

func lokiRemoveTimestampHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer previewTagsChanged(deps.DB)
		var req removeTimestampRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		// Check if there's already a tag without timestamp
		var count int
		deps.DB.QueryRow(`SELECT COUNT(*) FROM media_tag_by_category
			WHERE media_path = ? AND tag_label = ? AND time_stamp = 0`,
			req.MediaPath, req.TagLabel).Scan(&count)

		if count > 0 {
			// Already has non-timestamped entry, just delete the timestamped one
			deps.DB.Exec(`DELETE FROM media_tag_by_category
				WHERE media_path = ? AND tag_label = ? AND time_stamp = ?`,
				req.MediaPath, req.TagLabel, req.Timestamp)
		} else {
			// Set timestamp to 0
			deps.DB.Exec(`UPDATE media_tag_by_category SET time_stamp = 0
				WHERE media_path = ? AND tag_label = ? AND time_stamp = ?`,
				req.MediaPath, req.TagLabel, req.Timestamp)
		}
		// Either branch can shift this path's row out of the swipe sampler's view.
		media.InvalidateRandomSampleCache()
		writeJSON(w, map[string]string{})
	}
}

func lokiTagPreviewHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req labelRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		// Return the thumbnail_path_600 from the tag table (a single string, like Electron)
		var thumbPath sql.NullString
		deps.DB.QueryRow(`SELECT thumbnail_path_600 FROM tag WHERE label = ?`, req.Label).Scan(&thumbPath)
		if thumbPath.Valid && thumbPath.String != "" {
			writeJSON(w, thumbPath.String)
		} else {
			writeJSON(w, nil)
		}
	}
}

func lokiTagCountHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req labelRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		var count int
		deps.DB.QueryRow(`
			SELECT COUNT(DISTINCT media_path) FROM media_tag_by_category
			WHERE tag_label = ?`, req.Label).Scan(&count)
		writeJSON(w, map[string]int{"count": count})
	}
}

func lokiCategoryCountHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		category := r.URL.Query().Get("category")
		var count int
		// Optional cap: COUNT(DISTINCT media_path) walks a table row per index
		// entry, which takes 20+ seconds on the huge autotag "Suggested"
		// category. The SPA's suggestion badge passes a cap so the count stops
		// early; callers that need the exact count (lokictl) omit it.
		if cap, err := strconv.Atoi(r.URL.Query().Get("cap")); err == nil && cap > 0 {
			deps.DB.QueryRow(`SELECT COUNT(*) FROM (
				SELECT DISTINCT media_path FROM media_tag_by_category
				WHERE category_label = ? LIMIT ?)`, category, cap).Scan(&count)
		} else {
			deps.DB.QueryRow(`SELECT COUNT(DISTINCT media_path) FROM media_tag_by_category WHERE category_label = ?`, category).Scan(&count)
		}
		writeJSON(w, count)
	}
}

// ---- Category handlers ----

func lokiCreateCategoryHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req tagRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		_, err := deps.DB.Exec(
			"INSERT INTO category (label, weight) VALUES (?, ?)",
			req.Label, req.Weight)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{"label": req.Label})
	}
}

func lokiRenameCategoryHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req renameRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		// tag.category_label references category(label); with foreign keys on,
		// renaming the parent first fails unless the check waits for commit.
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			return execEach(tx,
				stmt("PRAGMA defer_foreign_keys = ON"),
				stmt("UPDATE category SET label = ? WHERE label = ?", req.NewLabel, req.Label),
				stmt("UPDATE tag SET category_label = ? WHERE category_label = ?", req.NewLabel, req.Label),
				stmt("UPDATE tag_group SET category_label = ? WHERE category_label = ?", req.NewLabel, req.Label),
				stmt("UPDATE media_tag_by_category SET category_label = ? WHERE category_label = ?", req.NewLabel, req.Label))
		}) {
			return
		}
		writeJSON(w, map[string]string{})
	}
}

func lokiUpdateCategoryTagViewModeHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Label string `json:"label"`
			Mode  string `json:"mode"`
		}
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		if req.Label == "" {
			httpError(w, "missing label", http.StatusBadRequest)
			return
		}
		if _, err := deps.DB.Exec(
			"UPDATE category SET tag_view_mode = ? WHERE label = ?",
			req.Mode, req.Label,
		); err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{})
	}
}

func lokiUpdateCategoryTagGroupingHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Label string `json:"label"`
			Mode  string `json:"mode"`
		}
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		if req.Label == "" {
			httpError(w, "missing label", http.StatusBadRequest)
			return
		}
		mode := "on"
		if req.Mode == "off" {
			mode = "off"
		}
		if _, err := deps.DB.Exec(
			"UPDATE category SET tag_grouping = ? WHERE label = ?",
			mode, req.Label,
		); err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{})
	}
}

func lokiUpdateCategoryThumbnailShapeHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Label string `json:"label"`
			Shape string `json:"shape"`
		}
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		if req.Label == "" {
			httpError(w, "missing label", http.StatusBadRequest)
			return
		}
		shape := "landscape"
		if req.Shape == "portrait" {
			shape = "portrait"
		}
		if _, err := deps.DB.Exec(
			"UPDATE category SET thumbnail_shape = ? WHERE label = ?",
			shape, req.Label,
		); err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{})
	}
}

// categoryAssignmentsWhere selects the assignments a category owns: those of
// tags filed under it, plus rows still labelled with it whose tag no longer
// exists. Never a row whose tag now lives in another category — keying off
// media_tag_by_category.category_label alone would delete those.
const categoryAssignmentsWhere = `(tag_label IN (SELECT label FROM tag WHERE category_label = ?)
	OR (category_label = ? AND tag_label NOT IN (SELECT label FROM tag)))`

// categoryImpact is what deleting a category removes.
type categoryImpact struct {
	Label       string `json:"label"`
	Exists      bool   `json:"exists"`
	Tags        int64  `json:"tags"`
	Groups      int64  `json:"groups"`
	Assignments int64  `json:"assignments"`
	Media       int64  `json:"media"`
}

func readCategoryImpact(q interface {
	QueryRow(string, ...any) *sql.Row
}, label string) (categoryImpact, error) {
	im := categoryImpact{Label: label}
	var n int64
	if err := q.QueryRow("SELECT COUNT(*) FROM category WHERE label = ?", label).Scan(&n); err != nil {
		return im, err
	}
	im.Exists = n > 0
	if err := q.QueryRow("SELECT COUNT(*) FROM tag WHERE category_label = ?", label).Scan(&im.Tags); err != nil {
		return im, err
	}
	if err := q.QueryRow("SELECT COUNT(*) FROM tag_group WHERE category_label = ?", label).Scan(&im.Groups); err != nil {
		return im, err
	}
	if err := q.QueryRow("SELECT COUNT(*), COUNT(DISTINCT media_path) FROM media_tag_by_category WHERE "+categoryAssignmentsWhere,
		label, label).Scan(&im.Assignments, &im.Media); err != nil {
		return im, err
	}
	return im, nil
}

// GET /api/categories/impact?label=<label> — what DELETE /api/categories
// would remove, without removing it.
func lokiCategoryImpactHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		label := r.URL.Query().Get("label")
		if label == "" {
			httpError(w, "missing label", http.StatusBadRequest)
			return
		}
		im, err := readCategoryImpact(deps.DB, label)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, im)
	}
}

// DELETE /api/categories {label} — removes the category, its tags, groups and
// their assignments; responds with what was removed.
func lokiDeleteCategoryHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer previewTagsChanged(deps.DB)
		var req labelRequest
		if err := readJSON(r, &req); err != nil || req.Label == "" {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		var im categoryImpact
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			var err error
			if im, err = readCategoryImpact(tx, req.Label); err != nil {
				return err
			}
			return execEach(tx,
				stmt("DELETE FROM media_tag_by_category WHERE "+categoryAssignmentsWhere, req.Label, req.Label),
				stmt("DELETE FROM tag WHERE category_label = ?", req.Label),
				stmt("DELETE FROM tag_group WHERE category_label = ?", req.Label),
				stmt("DELETE FROM category WHERE label = ?", req.Label))
		}) {
			return
		}
		// Cascade may have removed paths from the swipe pool.
		media.InvalidateRandomSampleCache()
		writeJSON(w, im)
	}
}

// ---- Tag group handlers ----
//
// Tag groups are a visual level between a category and its tags: a tag_group
// row per (category, label) and tag.group_label on each grouped tag. Nothing
// in the query paths reads them. Mirrors the tag-group IPC handlers in the
// desktop viewer (src/main/taxonomy.ts).

type tagGroupRequest struct {
	CategoryLabel string  `json:"categoryLabel"`
	Label         string  `json:"label"`
	NewLabel      string  `json:"newLabel"`
	Weight        float64 `json:"weight"`
	Hidden        bool    `json:"hidden"`
	ViewMode      string  `json:"viewMode"`
}

func readTagGroupRequest(w http.ResponseWriter, r *http.Request) (tagGroupRequest, bool) {
	var req tagGroupRequest
	if err := readJSON(r, &req); err != nil {
		httpError(w, "bad request", http.StatusBadRequest)
		return req, false
	}
	if req.CategoryLabel == "" || req.Label == "" {
		httpError(w, "missing categoryLabel or label", http.StatusBadRequest)
		return req, false
	}
	return req, true
}

// GET /api/taxonomy/groups?category=<label> — the category's groups in order.
func lokiTagGroupsHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		category := r.URL.Query().Get("category")
		type groupInfo struct {
			Label    string  `json:"label"`
			Weight   float64 `json:"weight"`
			Hidden   bool    `json:"hidden"`
			ViewMode *string `json:"viewMode"`
		}
		result := []groupInfo{}
		if category == "" {
			writeJSON(w, result)
			return
		}
		rows, err := deps.DB.Query(`
			SELECT label, COALESCE(weight, 0), COALESCE(hidden, 0) != 0,
			       CASE WHEN view_mode IN ('card', 'list') THEN view_mode END
			FROM tag_group
			WHERE category_label = ?
			ORDER BY weight, label`, category)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		defer rows.Close()
		for rows.Next() {
			var g groupInfo
			var viewMode sql.NullString
			if err := rows.Scan(&g.Label, &g.Weight, &g.Hidden, &viewMode); err != nil {
				httpError(w, err.Error(), http.StatusInternalServerError)
				return
			}
			if viewMode.Valid {
				g.ViewMode = &viewMode.String
			}
			result = append(result, g)
		}
		writeJSON(w, result)
	}
}

func lokiCreateTagGroupHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		req, ok := readTagGroupRequest(w, r)
		if !ok {
			return
		}
		// New groups go to the end of the category's list.
		if _, err := deps.DB.Exec(`
			INSERT INTO tag_group (category_label, label, weight)
			VALUES (?, ?, (SELECT COALESCE(MAX(weight), 0) + 1
			               FROM tag_group WHERE category_label = ?))
			ON CONFLICT(category_label, label) DO NOTHING`,
			req.CategoryLabel, req.Label, req.CategoryLabel); err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{"label": req.Label})
	}
}

func lokiRenameTagGroupHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		req, ok := readTagGroupRequest(w, r)
		if !ok {
			return
		}
		if req.NewLabel == "" || req.NewLabel == req.Label {
			writeJSON(w, map[string]string{})
			return
		}
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			return execEach(tx,
				stmt("UPDATE tag_group SET label = ? WHERE category_label = ? AND label = ?", req.NewLabel, req.CategoryLabel, req.Label),
				stmt("UPDATE tag SET group_label = ? WHERE category_label = ? AND group_label = ?", req.NewLabel, req.CategoryLabel, req.Label))
		}) {
			return
		}
		writeJSON(w, map[string]string{})
	}
}

// Deleting a group never deletes its tags — they become ungrouped.
func lokiDeleteTagGroupHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		req, ok := readTagGroupRequest(w, r)
		if !ok {
			return
		}
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			return execEach(tx,
				stmt("DELETE FROM tag_group WHERE category_label = ? AND label = ?", req.CategoryLabel, req.Label),
				stmt("UPDATE tag SET group_label = NULL WHERE category_label = ? AND group_label = ?", req.CategoryLabel, req.Label))
		}) {
			return
		}
		writeJSON(w, map[string]string{})
	}
}

func lokiUpdateTagGroupWeightHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		req, ok := readTagGroupRequest(w, r)
		if !ok {
			return
		}
		if _, err := deps.DB.Exec(
			"UPDATE tag_group SET weight = ? WHERE category_label = ? AND label = ?",
			req.Weight, req.CategoryLabel, req.Label); err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{})
	}
}

// PUT /api/tag-groups/hidden {categoryLabel, label, hidden} — a hidden group
// is left out of the taxonomy panel unless the viewer shows hidden groups.
func lokiUpdateTagGroupHiddenHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		req, ok := readTagGroupRequest(w, r)
		if !ok {
			return
		}
		hidden := 0
		if req.Hidden {
			hidden = 1
		}
		if _, err := deps.DB.Exec(
			"UPDATE tag_group SET hidden = ? WHERE category_label = ? AND label = ?",
			hidden, req.CategoryLabel, req.Label); err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{})
	}
}

// PUT /api/tag-groups/view-mode {categoryLabel, label, viewMode} — 'card' or
// 'list' overrides the category's tag view mode for this group; anything else
// (usually "") clears the override.
func lokiUpdateTagGroupViewModeHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		req, ok := readTagGroupRequest(w, r)
		if !ok {
			return
		}
		var mode any
		if req.ViewMode == "card" || req.ViewMode == "list" {
			mode = req.ViewMode
		}
		if _, err := deps.DB.Exec(
			"UPDATE tag_group SET view_mode = ? WHERE category_label = ? AND label = ?",
			mode, req.CategoryLabel, req.Label); err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, map[string]string{})
	}
}

// PUT /api/tags/group {label, groupLabel} — an empty groupLabel ungroups.
// A group not yet in the tag's category is created at the end of its list, so
// a grouped tag always has a tag_group row to render under.
func lokiSetTagGroupHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Label      string `json:"label"`
			GroupLabel string `json:"groupLabel"`
		}
		if err := readJSON(r, &req); err != nil || req.Label == "" {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		var category sql.NullString
		if err := deps.DB.QueryRow("SELECT category_label FROM tag WHERE label = ?", req.Label).Scan(&category); err != nil {
			if err == sql.ErrNoRows {
				httpError(w, "tag not found", http.StatusNotFound)
				return
			}
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if req.GroupLabel == "" {
			if _, err := deps.DB.Exec("UPDATE tag SET group_label = NULL WHERE label = ?", req.Label); err != nil {
				httpError(w, err.Error(), http.StatusInternalServerError)
				return
			}
			writeJSON(w, map[string]string{})
			return
		}
		if !category.Valid || category.String == "" {
			httpError(w, "tag has no category to group under", http.StatusBadRequest)
			return
		}
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			return execEach(tx,
				stmt(`INSERT INTO tag_group (category_label, label, weight)
					VALUES (?, ?, (SELECT COALESCE(MAX(weight), 0) + 1
					               FROM tag_group WHERE category_label = ?))
					ON CONFLICT(category_label, label) DO NOTHING`,
					category.String, req.GroupLabel, category.String),
				stmt("UPDATE tag SET group_label = ? WHERE label = ?", req.GroupLabel, req.Label))
		}) {
			return
		}
		writeJSON(w, map[string]string{})
	}
}

// ---- Assignment handlers ----

// resolveThumbnailPath returns a servable thumbnail path for mediaPath,
// generating one (and recording it on the media row) when none exists yet.
// Mirrors the POST /api/media/preview get-or-generate flow for both local
// and s3:// media. cache must be a whitelisted thumbnail column name.
func resolveThumbnailPath(ctx context.Context, deps *Dependencies, mediaPath, cache string, timeStamp float64) (string, error) {
	if m := previewManagerFor(deps.DB); m != nil && !strings.HasPrefix(mediaPath, "s3://") {
		return m.resolve(ctx, previewRequest{Path: mediaPath, Cache: cache, TimeStamp: timeStamp, Priority: "explicit"})
	}
	var dbThumb sql.NullString
	if timeStamp == 0 {
		deps.DB.QueryRow(
			fmt.Sprintf("SELECT %s FROM media WHERE path = ?", cache),
			mediaPath,
		).Scan(&dbThumb)
	}
	if dbThumb.Valid && dbThumb.String != "" {
		if strings.HasPrefix(dbThumb.String, "s3://") {
			if b := deps.Storage.BackendFor(dbThumb.String); b != nil {
				if ok, _ := b.Exists(ctx, dbThumb.String); ok {
					return dbThumb.String, nil
				}
			}
		} else if thumbnailFileValid(dbThumb.String) {
			return dbThumb.String, nil
		}
	}

	if strings.HasPrefix(mediaPath, "s3://") {
		backend := deps.Storage.BackendFor(mediaPath)
		s3b, ok := backend.(*storage.S3Backend)
		if backend == nil || !ok {
			return "", fmt.Errorf("no S3 backend for %s", mediaPath)
		}
		generated, err := generateS3ThumbnailThrottled(ctx, mediaPath, s3b, cache, timeStamp)
		if err != nil {
			return "", err
		}
		if timeStamp == 0 {
			deps.DB.Exec(
				fmt.Sprintf("UPDATE media SET %s = ? WHERE path = ?", cache),
				generated, mediaPath,
			)
		}
		return generated, nil
	}

	dbPath := currentConfig.DBPath
	if dbPath == "" {
		return "", fmt.Errorf("no database configured")
	}
	basePath := filepath.Dir(dbPath)
	generated := getThumbnailPath(mediaPath, basePath, cache, timeStamp)
	if !thumbnailFileValid(generated) {
		var genErr error
		generated, genErr = generateThumbnailThrottled(ctx, mediaPath, basePath, cache, timeStamp)
		if genErr != nil {
			return "", genErr
		}
	}
	if timeStamp == 0 {
		deps.DB.Exec(
			fmt.Sprintf("UPDATE media SET %s = ? WHERE path = ?", cache),
			generated, mediaPath,
		)
	}
	return generated, nil
}

func lokiCreateAssignmentHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer previewTagsChanged(deps.DB)
		var req assignmentRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		paths := req.MediaPaths
		if len(paths) == 0 && req.MediaPath != "" {
			paths = []string{req.MediaPath}
		}
		if len(paths) == 0 || req.TagLabel == "" {
			httpError(w, "missing required fields", http.StatusBadRequest)
			return
		}
		if req.TimeStamps != nil && len(req.TimeStamps) != len(paths) {
			httpError(w, "expected one timestamp per selected item", http.StatusBadRequest)
			return
		}
		timeAt := func(i int) float64 {
			if req.TimeStamps != nil {
				return req.TimeStamps[i]
			}
			return req.TimeStamp
		}
		// An assignment's category_label always mirrors its tag's category:
		// category deletes and counts key off it, so a stale or mismatched
		// value silently misfiles (or later deletes) the assignment.
		createTag, status, err := resolveAssignmentCategory(deps.DB, &req)
		if err != nil {
			httpError(w, err.Error(), status)
			return
		}
		// Get current count for weight calculation. Read outside the write
		// transaction: a read-then-write transaction in WAL fails with
		// SQLITE_BUSY_SNAPSHOT (no busy wait) if another writer commits between.
		var count int
		deps.DB.QueryRow("SELECT COUNT(*) FROM media_tag_by_category WHERE tag_label = ?", req.TagLabel).Scan(&count)
		if !runTx(w, deps.DB, func(tx *sql.Tx) error {
			if createTag {
				if _, err := tx.Exec(`INSERT INTO tag (label, category_label, weight)
					VALUES (?, ?, (SELECT COALESCE(MAX(weight), 0) + 1 FROM tag WHERE category_label = ?))
					ON CONFLICT(label) DO NOTHING`,
					req.TagLabel, req.CategoryLabel, req.CategoryLabel); err != nil {
					return err
				}
			}
			for i, p := range paths {
				if _, err := tx.Exec(`INSERT INTO media_tag_by_category
					(media_path, tag_label, category_label, weight, time_stamp, created_at)
					VALUES (?, ?, ?, ?, ?, strftime('%s','now'))
					ON CONFLICT(media_path, tag_label, category_label, time_stamp) DO NOTHING`,
					p, req.TagLabel, req.CategoryLabel, count, timeAt(i)); err != nil {
					return err
				}
				count++
			}
			return nil
		}) {
			return
		}
		// New assignments may add previously-untagged paths to the swipe pool.
		media.InvalidateRandomSampleCache()

		// Shift-drag (or the tag-preview toggle): the tagged media's
		// thumbnail becomes the tag's preview image, mirroring the
		// Electron main-process behavior (src/main/taxonomy.ts).
		if req.ApplyTagPreview {
			thumb, err := resolveThumbnailPath(
				r.Context(), deps, paths[0], "thumbnail_path_600", timeAt(0),
			)
			if err != nil {
				log.Printf("apply tag preview for %q: %v", req.TagLabel, err)
			} else {
				deps.DB.Exec(
					"UPDATE tag SET thumbnail_path_600 = ? WHERE label = ?",
					thumb, req.TagLabel,
				)
			}
		}
		writeJSON(w, map[string]string{})
	}
}

// resolveAssignmentCategory pins req.CategoryLabel to the tag's own category.
// A tag that doesn't exist yet is created in the requested category (which
// must exist); naming a different category than the tag's is a 409 rather
// than a second, divergent filing of the same tag.
func resolveAssignmentCategory(db *sql.DB, req *assignmentRequest) (createTag bool, status int, err error) {
	var owner sql.NullString
	switch err := db.QueryRow("SELECT category_label FROM tag WHERE label = ?", req.TagLabel).Scan(&owner); {
	case err == sql.ErrNoRows:
		if req.CategoryLabel == "" {
			return false, http.StatusBadRequest, fmt.Errorf("tag %q does not exist; pass categoryLabel to create it", req.TagLabel)
		}
		var n int
		if err := db.QueryRow("SELECT COUNT(*) FROM category WHERE label = ?", req.CategoryLabel).Scan(&n); err != nil {
			return false, http.StatusInternalServerError, err
		}
		if n == 0 {
			return false, http.StatusBadRequest, fmt.Errorf("category %q does not exist", req.CategoryLabel)
		}
		return true, 0, nil
	case err != nil:
		return false, http.StatusInternalServerError, err
	}
	if owner.Valid && owner.String != "" {
		if req.CategoryLabel != "" && req.CategoryLabel != owner.String {
			return false, http.StatusConflict, fmt.Errorf("tag %q belongs to category %q, not %q", req.TagLabel, owner.String, req.CategoryLabel)
		}
		req.CategoryLabel = owner.String
	}
	return false, 0, nil
}

func lokiDeleteAssignmentHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer previewTagsChanged(deps.DB)
		var req deleteAssignmentRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		tagLabel := req.Tag.TagLabel
		timeStamp := req.Tag.TimeStamp
		paths := req.MediaPaths
		if len(paths) == 0 {
			paths = []string{req.MediaPath}
		}
		for _, p := range paths {
			// A chip can select the whole-file assignment (NULL or zero).
			// Preserve legacy bulk removal of all times when unscoped.
			var err error
			if timeStamp != 0 || req.Tag.ExactTimestamp {
				_, err = deps.DB.Exec(`DELETE FROM media_tag_by_category
					WHERE media_path = ? AND tag_label = ? AND COALESCE(time_stamp, 0) = ?`,
					p, tagLabel, timeStamp)
			} else {
				_, err = deps.DB.Exec(`DELETE FROM media_tag_by_category
					WHERE media_path = ? AND tag_label = ?`,
					p, tagLabel)
			}
			if err != nil {
				httpError(w, err.Error(), http.StatusInternalServerError)
				return
			}
		}
		// Person tags mirror face assignments: once an item no longer carries
		// the person's tag at any timestamp, removing it means "this person is
		// not in this item" — discard their faces from the group (veto +
		// cannot-links) so clustering can't put them back.
		if person, found, err := media.GetPersonByName(deps.DB, tagLabel); err == nil && found {
			rejected := false
			for _, p := range paths {
				var remaining int
				deps.DB.QueryRow(`SELECT COUNT(*) FROM media_tag_by_category
					WHERE media_path = ? AND tag_label = ?`, p, tagLabel).Scan(&remaining)
				if remaining > 0 {
					continue // a timestamped copy survives; still tagged
				}
				if ids, err := media.RejectPersonFacesOnMedia(deps.DB, p, person.ID); err == nil && len(ids) > 0 {
					rejected = true
				}
			}
			if rejected {
				broadcastPeopleChanged()
			}
		}
		// Removing the path's last tag drops it from the swipe pool.
		media.InvalidateRandomSampleCache()
		writeJSON(w, map[string]string{})
	}
}

func lokiUpdateAssignmentWeightHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req assignmentWeightRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		if req.MediaTimeStamp != 0 {
			deps.DB.Exec(`UPDATE media_tag_by_category SET weight = ?
				WHERE media_path = ? AND tag_label = ? AND time_stamp = ?`,
				req.Weight, req.MediaPath, req.TagLabel, req.MediaTimeStamp)
		} else {
			deps.DB.Exec(`UPDATE media_tag_by_category SET weight = ?
				WHERE media_path = ? AND tag_label = ?`,
				req.Weight, req.MediaPath, req.TagLabel)
		}
		writeJSON(w, map[string]string{})
	}
}

// ---- Thumbnail handlers ----

func lokiThumbnailsHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req pathRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}

		var thumb600, thumb1200 sql.NullString
		deps.DB.QueryRow(
			"SELECT thumbnail_path_600, thumbnail_path_1200 FROM media WHERE path = ?",
			req.Path).Scan(&thumb600, &thumb1200)

		type thumbInfo struct {
			Cache  string `json:"cache"`
			Path   string `json:"path"`
			Exists bool   `json:"exists"`
			Size   int64  `json:"size"`
		}

		var results []thumbInfo
		if m := previewManagerFor(deps.DB); m != nil && !strings.HasPrefix(req.Path, "s3://") {
			for _, tier := range []string{"thumbnail_path_100", "thumbnail_path_600", "thumbnail_path_1200"} {
				p := previewRequest{Path: req.Path, Cache: tier}
				k, err := p.key()
				if err != nil {
					continue
				}
				e, ok := m.idx.Lookup(k)
				if !ok {
					e, ok = m.discover(k, p)
				}
				if ok {
					if info, err := os.Stat(e.File); err == nil {
						results = append(results, thumbInfo{tier, e.File, true, info.Size()})
						continue
					}
				}
				results = append(results, thumbInfo{tier, m.object(k, previewExtension(k)), false, 0})
			}
			writeJSON(w, results)
			return
		}
		for _, t := range []struct {
			cache string
			path  sql.NullString
		}{
			{"thumbnail_path_600", thumb600},
			{"thumbnail_path_1200", thumb1200},
		} {
			if t.path.Valid && t.path.String != "" {
				info, err := os.Stat(t.path.String)
				exists := err == nil
				var size int64
				if exists {
					size = info.Size()
				}
				results = append(results, thumbInfo{
					Cache: t.cache, Path: t.path.String,
					Exists: exists, Size: size,
				})
			}
		}
		if results == nil {
			results = []thumbInfo{}
		}
		writeJSON(w, results)
	}
}

func lokiRegenerateThumbnailHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			DBPath    string  `json:"dbPath"`
			Search    bool    `json:"searchPreview"`
			Path      string  `json:"path"`
			Cache     string  `json:"cache"`
			TimeStamp float64 `json:"timeStamp"`
		}
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		// Whitelist cache column names
		cache := req.Cache
		switch cache {
		case "thumbnail_path_100", "thumbnail_path_600", "thumbnail_path_1200":
			// valid
		default:
			cache = "thumbnail_path_600"
		}

		dbPath := currentConfig.DBPath
		if dbPath == "" {
			httpError(w, "no database configured", http.StatusInternalServerError)
			return
		}
		basePath := filepath.Dir(dbPath)

		if m := previewManagerFor(deps.DB); m != nil && (req.DBPath != "" || req.Search || !strings.HasPrefix(req.Path, "s3://")) {
			if req.DBPath != "" && !samePreviewPath(req.DBPath, m.library) {
				httpError(w, "different library", http.StatusConflict)
				return
			}
			managedResponse(w, r, m, previewRequest{Path: req.Path, Cache: cache, TimeStamp: req.TimeStamp, Search: req.Search, Force: true, Priority: "explicit"}, false)
			return
		}
		if req.DBPath != "" {
			httpError(w, "managed thumbnails unavailable", http.StatusServiceUnavailable)
			return
		}
		generated, err := rebuildThumbnail(r.Context(), deps.DB, deps.Storage, req.Path, basePath, cache, req.TimeStamp)
		if err != nil {
			httpError(w, err.Error(), http.StatusInternalServerError)
			return
		}

		writeJSON(w, generated)
	}
}

// ---- Settings & Session handlers ----

// In-memory settings store (persisted to a JSON file)
var lokiSettings = make(map[string]any)
var lokiSession = make(map[string]any)

func lokiSettingsGetHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, lokiSettings)
	}
}

func lokiSettingsPutHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Accept either {key, value} for single setting or {key1: val1, key2: val2} for batch
		var raw map[string]any
		if err := readJSON(r, &raw); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		if key, ok := raw["key"].(string); ok {
			// Single setting: {key: "foo", value: "bar"}
			lokiSettings[key] = raw["value"]
		} else {
			// Batch: {key1: val1, key2: val2, ...}
			for k, v := range raw {
				lokiSettings[k] = v
			}
		}
		writeJSON(w, map[string]string{})
	}
}

func lokiSessionGetAllHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, lokiSession)
	}
}

func lokiSessionGetHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Extract key from path: /api/session/{key}
		key := strings.TrimPrefix(r.URL.Path, "/api/session/")
		if key == "" {
			writeJSON(w, lokiSession)
			return
		}
		writeJSON(w, lokiSession[key])
	}
}

func lokiSessionPutHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		key := strings.TrimPrefix(r.URL.Path, "/api/session/")
		if key == "" {
			// Bulk update
			var updates map[string]any
			if err := readJSON(r, &updates); err != nil {
				httpError(w, "bad request", http.StatusBadRequest)
				return
			}
			for k, v := range updates {
				lokiSession[k] = v
			}
		} else {
			var value any
			if err := readJSON(r, &value); err != nil {
				httpError(w, "bad request", http.StatusBadRequest)
				return
			}
			lokiSession[key] = value
		}
		writeJSON(w, map[string]string{})
	}
}

func lokiSessionDeleteHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		lokiSession = make(map[string]any)
		writeJSON(w, map[string]string{})
	}
}

func lokiSessionDeleteKeysHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Keys []string `json:"keys"`
		}
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		for _, k := range req.Keys {
			delete(lokiSession, k)
		}
		writeJSON(w, map[string]string{})
	}
}

// ---- Database handler ----

func lokiDBLoadHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req pathRequest
		if err := readJSON(r, &req); err != nil {
			httpError(w, "bad request", http.StatusBadRequest)
			return
		}
		// Database switching: update the deps.DB to point to new file
		// For now, just acknowledge
		writeJSON(w, map[string]string{})
	}
}

// ---- SPA handler ----

// spaETags caches each embedded SPA file's content-hash ETag; the embedded
// FS never changes while the process runs.
var spaETags sync.Map // path -> string

func spaETag(spaFS fs.FS, name string) string {
	if v, ok := spaETags.Load(name); ok {
		return v.(string)
	}
	data, err := fs.ReadFile(spaFS, name)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(data)
	etag := `"` + hex.EncodeToString(sum[:12]) + `"`
	spaETags.Store(name, etag)
	return etag
}

func lokiSPAHandler(spaFS fs.FS) http.HandlerFunc {
	fileServer := http.FileServer(http.FS(spaFS))
	return func(w http.ResponseWriter, r *http.Request) {
		// Check if the file exists in the embedded FS
		reqPath := strings.TrimPrefix(r.URL.Path, "/app/")
		if reqPath == "" {
			reqPath = "index.html"
		}
		if f, err := spaFS.Open(reqPath); err == nil {
			f.Close()
			// The bundle files are NOT content-hashed (renderer.js keeps its
			// name across releases) and embedded files carry no modtime, so
			// any heuristic caching serves a stale app after a server
			// upgrade. Force revalidation on every load.
			w.Header().Set("Cache-Control", "no-cache")
			// ...but give revalidation something to match: without a
			// validator every load re-downloaded the multi-MB chunks. A
			// content-hash ETag lets ServeContent answer 304.
			if etag := spaETag(spaFS, reqPath); etag != "" {
				w.Header().Set("ETag", etag)
			}
			// Serve the static file
			http.StripPrefix("/app/", fileServer).ServeHTTP(w, r)
			return
		}
		// Fallback: serve index.html for SPA routing
		indexData, err := fs.ReadFile(spaFS, "index.html")
		if err != nil {
			http.Error(w, "index.html not found", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-cache")
		w.Write(indexData)
	}
}
