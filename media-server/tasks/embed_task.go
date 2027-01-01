package tasks

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"sort"
	"strings"
	"sync"

	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/embedindex"
	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/platform"
)

// EmbedModelID is the default (SigLIP 2) embedding model ID. The *active* model
// is resolved at runtime from config via ActiveEmbedModel() — this constant is
// the canonical default identity and is what tests embed under. Vectors are
// stored keyed by model ID, so models coexist non-destructively. See
// embedmodels.go for the registry of supported models.
const EmbedModelID = DefaultEmbedModelID

// EmbedDim is the default (SigLIP 2 base) embedding dimension. Per-model
// dimensions live in the registry (EmbedModel.Dim); this remains for the
// default-model code paths and tests.
const EmbedDim = 768

// SimilarHit is one ranked similarity result.
type SimilarHit struct {
	Path  string  `json:"path"`
	Score float32 `json:"score"`
}

// -----------------------------------------------------------------------------
// Package-level vector index — serialised behind a single mutex so concurrent
// embed workers can call indexAdd without data-racing on the index.
// -----------------------------------------------------------------------------

var (
	vectorIndexMu sync.Mutex
	vectorIndex   embedindex.VectorIndex
	// vectorIndexModel records which embedding model the installed index holds.
	// "" is a wildcard (matches any model) — used by tests and the legacy
	// SetVectorIndex entry point. Production installs an index for a specific
	// model so searches for a *different* model fall back to brute-force rather
	// than querying the wrong model's vectors.
	vectorIndexModel string
)

// SetVectorIndex installs a model-agnostic (wildcard) ANN index. Prefer
// SetVectorIndexForModel in production; this is retained for tests and callers
// that operate on a single known model. nil disables it → brute-force.
func SetVectorIndex(idx embedindex.VectorIndex) {
	SetVectorIndexForModel(idx, "")
}

// SetVectorIndexForModel installs the active ANN index and records the model it
// was built for. Searches whose model differs skip the index (brute-force).
func SetVectorIndexForModel(idx embedindex.VectorIndex, model string) {
	vectorIndexMu.Lock()
	clearVectorBuildLocked(nil)
	vectorIndex = idx
	vectorIndexModel = model
	vectorIndexMu.Unlock()
}

// IndexedModel returns the model ID the installed index was built for ("" when
// none or wildcard).
func IndexedModel() string {
	vectorIndexMu.Lock()
	defer vectorIndexMu.Unlock()
	return vectorIndexModel
}

// IndexSize returns the number of active (non-tombstoned) vectors in the
// installed index, or 0 when none is installed. Exported for the index-status
// API alongside IndexedModel.
func IndexSize() int {
	vectorIndexMu.Lock()
	defer vectorIndexMu.Unlock()
	if vectorIndex == nil {
		return 0
	}
	return vectorIndex.Len()
}

// indexSearch runs a locked ANN search for model, restricted to allow when
// non-nil. ok is false when no index is installed or the index holds a
// different model's vectors (caller brute-forces).
func indexSearch(model string, query []float32, k int, allow PathSet, s embedindex.Scoring) ([]embedindex.SearchHit, bool) {
	return indexSearchForDB(nil, model, query, k, allow, s)
}

func indexSearchForDB(db *sql.DB, model string, query []float32, k int, allow PathSet, s embedindex.Scoring) ([]embedindex.SearchHit, bool) {
	media.SyncEmbeddingChanges(db, model)
	vectorIndexMu.Lock()
	defer vectorIndexMu.Unlock()
	if !indexMatchesDB(db, model) {
		return nil, false
	}
	return vectorIndex.SearchScored(query, k, allow, s), true
}

// indexSearchShared runs a locked shared-concept search for model, restricted
// to allow when non-nil. ok is false when no index is installed or the index
// holds a different model's vectors (caller brute-forces).
func indexSearchShared(db *sql.DB, model string, spec embedindex.SharedSpec, k int, allow PathSet, s embedindex.Scoring) ([]embedindex.SearchHit, bool, error) {
	media.SyncEmbeddingChanges(db, model)
	vectorIndexMu.Lock()
	defer vectorIndexMu.Unlock()
	if !indexMatchesDB(db, model) {
		return nil, false, nil
	}
	hits, err := vectorIndex.SearchSharedScored(spec, k, allow, s)
	return hits, true, err
}

// indexAdd inserts one vector into the active index under lock, but only when
// the index holds the same model (or is a wildcard). No-op if no index.
func indexAdd(model, path string, vec []float32) {
	indexAddForDB(nil, model, path, vec)
}

func indexAddForDB(db *sql.DB, model, path string, vec []float32) {
	vectorIndexMu.Lock()
	defer vectorIndexMu.Unlock()
	recordVectorChange(db, model, path)
	if indexMatchesDB(db, model) {
		if vectorIndexDB != nil && !embedvec.Valid(vec, media.EmbeddingDimension(model)) {
			return
		}
		vectorIndex.Add(path, vec)
		delete(invalidEmbeddings, path)
	}
}

// IndexDelete removes a path from the active index under lock (no-op if none).
// It is exported so loki_api.go (package main) can call it on single-item deletion.
func IndexDelete(path string) {
	IndexDeleteForDB(nil, path)
}

func IndexDeleteForDB(db *sql.DB, path string) {
	IndexDeleteForModel(db, "", path)
}

func IndexDeleteForModel(db *sql.DB, model, path string) {
	vectorIndexMu.Lock()
	defer vectorIndexMu.Unlock()
	recordVectorChange(db, model, path)
	if indexMatchesDB(db, model) {
		vectorIndex.Delete(path)
		delete(invalidEmbeddings, path)
	}
}

// IndexRenamePath re-keys a path in the live vector index after its database
// rows have been rewritten (see media.MovePath). Without it, similarity search
// keeps returning the OLD path until the next index rebuild — a hit the media
// handler then can't serve. The vector is re-read from the DB under the new
// path rather than carried across, so this is also correct when the row was
// re-embedded in between. No-op when nothing is indexed for the model.
func IndexRenamePath(db *sql.DB, from, to string) {
	IndexDeleteForDB(db, from)
	vectorIndexMu.Lock()
	recordVectorChange(db, "", to)
	vectorIndexMu.Unlock()
	model := IndexedModel()
	if model == "" {
		// Wildcard/no index installed: fall back to the configured model, the
		// one a production index would have been built for.
		model = ActiveEmbedModel().ID
	}
	vec, ok, err := media.GetEmbedding(db, to, model)
	if err != nil || !ok {
		return
	}
	indexAddForDB(db, model, to, vec)
}

// IndexProgress is called during a build with the number of vectors added so
// far and the total, so callers can render progress. nil disables reporting.
type IndexProgress func(done, total int)

// RebuildActiveIndex builds the ANN index for the currently-configured active
// model and installs it (tagged with that model). Used at startup and after the
// active model changes in config. onProgress (may be nil) is invoked as the
// index builds. Returns the installed model ID and vector count, or an error (in
// which case the previous index is left untouched).
func RebuildActiveIndex(db *sql.DB, onProgress IndexProgress) (string, int, error) {
	return rebuildVectorIndex(db, onProgress)
}

// BuildIndexFromDB constructs an ANN index from all stored vectors for model,
// reporting progress to onProgress (may be nil) as vectors are inserted.
func BuildIndexFromDB(db *sql.DB, model string, onProgress IndexProgress) (embedindex.VectorIndex, error) {
	b := newVectorBuild(db, model)
	err := b.scan(onProgress)
	return b.index, err
}

// PathSet restricts a similarity search to a subset of media paths (nil = no
// restriction). Composed queries resolve their SQL predicates into a PathSet
// first, so the vector scan ranks within the filtered set instead of the
// whole library.
type PathSet map[string]struct{}

// SearchByVector returns the top-limit most similar media to query using the
// installed ANN index (when present) or brute-force cosine over all stored
// embeddings. No self-exclusion is performed — callers that need it (e.g.
// SimilarByPath) must filter afterward.
func SearchByVector(db *sql.DB, model string, query []float32, limit int) ([]SimilarHit, error) {
	return searchByVectorWithin(db, model, query, limit, nil)
}

// searchByVectorWithin is SearchByVector restricted to allow (nil = whole
// library), scored the installed index's way. Use it for image queries; text
// and blended queries must use searchByVectorCrossModal.
func searchByVectorWithin(db *sql.DB, model string, query []float32, limit int, allow PathSet) ([]SimilarHit, error) {
	return searchByVectorScored(db, model, query, limit, allow, embedindex.ScoreDefault)
}

// searchByVectorCrossModal is searchByVectorWithin for a query vector carrying
// a TEXT-encoder component. Such a vector is not drawn from the stored image
// distribution, so the library mean must not be subtracted from it — see
// embedindex.ScorePlain.
func searchByVectorCrossModal(db *sql.DB, model string, query []float32, limit int, allow PathSet) ([]SimilarHit, error) {
	return searchByVectorScored(db, model, query, limit, allow, embedindex.ScorePlain)
}

func searchByVectorScored(db *sql.DB, model string, query []float32, limit int, allow PathSet, s embedindex.Scoring) ([]SimilarHit, error) {
	if !embedvec.Valid(query, 0) {
		return nil, errors.New("invalid query vector")
	}
	if raw, ok := indexSearchForDB(db, model, query, limit, allow, s); ok {
		hits := make([]SimilarHit, 0, len(raw))
		for _, h := range raw {
			hits = append(hits, SimilarHit{Path: h.Path, Score: h.Score})
		}
		return hits, nil
	}
	// Preserve plain cosine for the ordinary SQLite fallback. Centering a
	// cold image search would require a second full pass and change the
	// established ordering of filtered and widened queries.
	return streamSimilar(db, model, len(query), limit, allow, func(v []float32) float32 {
		return embedvec.CosineSim(query, v)
	})
}

// sortSimilar orders hits the same way embedindex does — score descending,
// path ascending on ties — so the brute-force fallback and the installed index
// return identical result orders, not just identical scores.
func sortSimilar(hits []SimilarHit) {
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].Path < hits[j].Path
	})
}

// Match the warm index's centering policy without retaining a second copy
// of every vector. Cross-modal queries need only the ranking pass.
func coldIndexCenter(db *sql.DB, model string, dim int, s embedindex.Scoring) ([]float32, error) {
	if s == embedindex.ScorePlain {
		return nil, nil
	}
	sum := make([]float64, dim)
	count := 0
	err := media.StreamEmbeddings(db, model, dim, func(_ string, v []float32) {
		if v == nil {
			return
		}
		count++
		for i, x := range embedvec.Normalize(v) {
			sum[i] += float64(x)
		}
	})
	if err != nil || count < embedindex.MinCenterCount {
		return nil, err
	}
	mu := make([]float32, dim)
	for i, x := range sum {
		mu[i] = float32(x / float64(count))
	}
	return mu, nil
}

// Keep a bounded set of contenders instead of retaining all embeddings.
func streamSimilar(db *sql.DB, model string, dim, limit int, allow PathSet, score func([]float32) float32) ([]SimilarHit, error) {
	hits := make([]SimilarHit, 0)
	err := media.StreamEmbeddings(db, model, dim, func(path string, v []float32) {
		if v == nil {
			return
		}
		if _, ok := allow[path]; allow != nil && !ok {
			return
		}
		hits = append(hits, SimilarHit{Path: path, Score: score(v)})
		if limit > 0 && len(hits)-limit >= max(1024, limit) {
			sortSimilar(hits)
			hits = hits[:limit]
		}
	})
	if err != nil {
		return nil, err
	}
	sortSimilar(hits)
	if limit > 0 && len(hits) > limit {
		hits = hits[:limit]
	}
	return hits, nil
}

func centerBy(v, mu []float32) []float32 {
	if len(v) != len(mu) {
		return v
	}
	c := make([]float32, len(v))
	for d := range v {
		c[d] = v[d] - mu[d]
	}
	return embedvec.Normalize(c)
}

// searchSharedWithin runs a shared-concept ("must match all") multi-example
// search via the installed index, or brute-force over all stored embeddings
// when none matches the model. For an image-only query the brute-force path
// mirrors the centered index: above embedindex.MinCenterCount vectors it
// subtracts the library mean before scoring, so rankings don't depend on
// whether the index happened to be installed. A cross-modal query
// (ScorePlain) is never centered on either path.
func searchSharedWithin(db *sql.DB, model string, spec embedindex.SharedSpec, limit int, allow PathSet, s embedindex.Scoring) ([]SimilarHit, error) {
	if raw, ok, err := indexSearchShared(db, model, spec, limit, allow, s); ok {
		if err != nil {
			return nil, err
		}
		hits := make([]SimilarHit, 0, len(raw))
		for _, h := range raw {
			hits = append(hits, SimilarHit{Path: h.Path, Score: h.Score})
		}
		return hits, nil
	}
	if len(spec.Pos) == 0 {
		return nil, errors.New("shared search requires at least one positive example")
	}
	dim := len(spec.Pos[0])
	mu, err := coldIndexCenter(db, model, dim, s)
	if err != nil {
		return nil, err
	}
	center := func(v []float32) []float32 {
		if mu == nil {
			return v
		}
		return centerBy(v, mu)
	}
	prep := func(vs [][]float32) [][]float32 {
		out := make([][]float32, len(vs))
		for i, v := range vs {
			out[i] = center(embedvec.Normalize(v))
		}
		return out
	}
	sq, err := embedvec.NewSharedQuery(prep(spec.Pos), spec.PosW, prep(spec.Neg), spec.NegW,
		embedvec.DefaultSharedBeta, embedvec.DefaultSharedLambda)
	if err != nil {
		return nil, err
	}
	score := sq.Scorer()
	return streamSimilar(db, model, dim, limit, allow, func(v []float32) float32 { return score(center(embedvec.Normalize(v))) })
}

// SimilarByPath returns the top-limit most similar media to path, INCLUDING the
// query item itself — it has cosine similarity 1.0, so it ranks first, which is
// the desired "find similar" UX (you see the source item, then its neighbours).
// When an ANN index is installed it uses that; otherwise it falls back to
// brute-force cosine over all stored embeddings.
func SimilarByPath(db *sql.DB, model, path string, limit int) ([]SimilarHit, error) {
	query, ok, err := media.GetEmbedding(db, path, model)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("no embedding for %q (model %q)", path, model)
	}
	return SearchByVector(db, model, query, limit)
}

// SimilarByPathOrEmbed is like SimilarByPath but, when the query item has no
// stored embedding for the model yet, it embeds the file on the fly so
// "find similar" works on any media — not only already-indexed items — and
// persists the result so subsequent searches are instant. allow restricts the
// results (not the query item) to a path subset; nil = whole library.
func SimilarByPathOrEmbed(ctx context.Context, db *sql.DB, modelID, path string, limit int, allow PathSet) ([]SimilarHit, error) {
	vec, ok, err := media.GetEmbedding(db, path, modelID)
	if err != nil {
		return nil, err
	}
	if !ok {
		m, found := EmbedModelByID(modelID)
		if !found {
			m = ActiveEmbedModel()
		}
		modelID = m.ID
		vec, ok, err = embedForQueryAt(ctx, db, m, path, path)
		if err != nil {
			return nil, err
		}
		if !ok {
			// An external reference must not replace a real result in an exact tie.
			return searchByVectorWithin(db, modelID, vec, limit, allow)
		}
	}
	hits, err := searchByVectorWithin(db, modelID, vec, limit, allow)
	if _, allowed := allow[path]; err != nil || len(hits) == 0 || allow != nil && !allowed || hits[0].Score < exactSimilarity {
		return hits, err
	}
	// An exact tie can evict the source when the limit is smaller than
	// the number of identical vectors. Keep the reference first.
	for i, h := range hits {
		if h.Path == path {
			if h.Score >= exactSimilarity {
				copy(hits[1:i+1], hits[:i])
				hits[0] = SimilarHit{Path: path, Score: 1}
			}
			return hits, nil
		}
	}
	if len(hits) == limit && hits[len(hits)-1].Score >= exactSimilarity {
		copy(hits[1:], hits[:len(hits)-1])
		hits[0] = SimilarHit{Path: path, Score: 1}
	}
	return hits, nil
}

// embedForQueryAt returns the vector and whether it belongs to the library.
// For S3 the readable temporary file differs from the library path.
func embedForQueryAt(ctx context.Context, db *sql.DB, m EmbedModel, dbPath, filePath string) ([]float32, bool, error) {
	source, err := media.CaptureEmbeddingSource(db, dbPath)
	if err != nil {
		return nil, false, err
	}
	fresh, err := embedFileWithModel(ctx, filePath, m)
	if err != nil {
		return nil, false, fmt.Errorf("embed query item %q: %w", dbPath, err)
	}
	return publishQueryEmbedding(db, m, dbPath, fresh, source)
}

func publishQueryEmbedding(db *sql.DB, m EmbedModel, dbPath string, fresh []float32, source media.EmbeddingSource) ([]float32, bool, error) {
	err := media.UpsertEmbeddingForSource(db, dbPath, m.ID, fresh, source)
	if errors.Is(err, media.ErrEmbeddingUntracked) {
		return fresh, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	indexAddForDB(db, m.ID, dbPath, fresh)
	return fresh, true, nil
}

// ImageQueryVectorForPath returns path's image embedding under m: the stored
// vector when present, otherwise embedded on the fly (and persisted). Used as
// the image half of a blended image+text query.
func ImageQueryVectorForPath(ctx context.Context, db *sql.DB, m EmbedModel, path string) ([]float32, error) {
	return ImageQueryVectorForPathAt(ctx, db, m, path, path)
}

// ImageQueryVectorForPathAt is ImageQueryVectorForPath for media whose
// readable file lives somewhere other than its library path (s3:// items
// downloaded to a temp file): the DB lookup/persist key is dbPath, the
// bytes come from filePath.
func ImageQueryVectorForPathAt(ctx context.Context, db *sql.DB, m EmbedModel, dbPath, filePath string) ([]float32, error) {
	vec, ok, err := media.GetEmbedding(db, dbPath, m.ID)
	if err != nil {
		return nil, err
	}
	if ok {
		return vec, nil
	}
	vec, _, err = embedForQueryAt(ctx, db, m, dbPath, filePath)
	return vec, err
}

// embedSubprocessError wraps a failed embed-subprocess run, surfacing the
// subprocess's stderr (captured into ExitError.Stderr by cmd.Output) so the real
// cause is visible instead of a bare "exit status 1".
func embedSubprocessError(err error) error {
	var ee *exec.ExitError
	if errors.As(err, &ee) && len(ee.Stderr) > 0 {
		return fmt.Errorf("embed subprocess failed: %s: %w", strings.TrimSpace(string(ee.Stderr)), err)
	}
	return fmt.Errorf("embed subprocess failed: %w", err)
}

func shouldSkipEmbed(db *sql.DB, path, model string) bool {
	ok, err := media.HasEmbedding(db, path, model)
	return err == nil && ok
}

// runEmbedSubprocess invokes embed.exe for one image and returns the decoded,
// already-L2-normalized vector. The model profile drives preprocessing
// (mean/std, crop, input/output tensor names, dimension, pooling) so different
// models — e.g. SigLIP 2 (pooled output) vs DINOv2 (CLS of last_hidden_state) —
// share one binary. imageModelPath is the on-disk path to the model's image
// encoder.
func runEmbedSubprocess(ctx context.Context, embedBin, imageModelPath, ortLib, imagePath string, m EmbedModel) ([]float32, error) {
	args := []string{
		"--model=" + imageModelPath,
		"--image=" + imagePath,
		fmt.Sprintf("--dim=%d", m.Dim),
		"--input=" + m.ImgInput,
		"--output=" + m.ImgOutput,
		fmt.Sprintf("--width=%d", m.Width),
		fmt.Sprintf("--height=%d", m.Height),
		fmt.Sprintf("--mean=%g,%g,%g", m.Mean[0], m.Mean[1], m.Mean[2]),
		fmt.Sprintf("--std=%g,%g,%g", m.Std[0], m.Std[1], m.Std[2]),
	}
	if m.CropPct > 0 && m.CropPct < 1 {
		args = append(args, fmt.Sprintf("--crop-pct=%g", m.CropPct), "--crop-mode="+m.CropMode)
	}
	if m.Pooling != "" {
		args = append(args, "--pooling="+m.Pooling)
	}
	if ortLib != "" {
		args = append(args, "--ort="+ortLib)
	}
	// Independent deadline: query-time embeds run on a REQUEST context, and a
	// client that never disconnects must not be able to wedge this handler
	// (and its socket) forever behind a hung ONNX call.
	ctx, cancel := context.WithTimeout(ctx, OnnxFileTimeout())
	defer cancel()
	cmd := exec.CommandContext(ctx, embedBin, args...)
	platform.HideSubprocessWindow(cmd)
	out, err := cmd.Output()
	if err != nil {
		return nil, embedSubprocessError(err)
	}
	line := strings.TrimSpace(string(out))
	raw, err := base64.StdEncoding.DecodeString(line)
	if err != nil {
		return nil, fmt.Errorf("decode base64 vector: %w", err)
	}
	return embedvec.Decode(raw)
}

func runEmbedTextSubprocess(ctx context.Context, embedBin, textModel, tokenizer, ortLib string, texts []string, m EmbedModel) ([][]float32, error) {
	args := []string{
		"--text-model=" + textModel,
		"--tokenizer=" + tokenizer,
		fmt.Sprintf("--dim=%d", m.Dim),
	}
	if m.TextInput != "" {
		args = append(args, "--text-input="+m.TextInput)
	}
	if m.TextOutput != "" {
		args = append(args, "--text-output="+m.TextOutput)
	}
	if m.SeqLen > 0 {
		args = append(args, fmt.Sprintf("--seq-len=%d", m.SeqLen))
	}
	if ortLib != "" {
		args = append(args, "--ort="+ortLib)
	}
	var input []byte
	if len(texts) == 1 {
		args = append(args, "--text="+texts[0])
	} else {
		args = append(args, "--text-batch")
		input, _ = json.Marshal(texts)
	}
	// Same independent deadline as runEmbedSubprocess: a hung text encode must
	// not pin a request handler forever.
	ctx, cancel := context.WithTimeout(ctx, OnnxFileTimeout())
	defer cancel()
	cmd := exec.CommandContext(ctx, embedBin, args...)
	cmd.Stdin = bytes.NewReader(input)
	platform.HideSubprocessWindow(cmd)
	out, err := cmd.Output()
	if err != nil {
		return nil, embedSubprocessError(err)
	}
	lines := strings.Fields(string(out))
	if len(lines) != len(texts) {
		return nil, fmt.Errorf("encoder returned %d vectors for %d prompts", len(lines), len(texts))
	}
	vecs := make([][]float32, len(lines))
	for i, line := range lines {
		raw, err := base64.StdEncoding.DecodeString(line)
		if err != nil || len(raw) != 4*m.Dim {
			return nil, fmt.Errorf("invalid %s vector at index %d", m.ID, i)
		}
		vecs[i], _ = embedvec.Decode(raw)
	}
	return vecs, nil
}

// TextQueryVector encodes text with the multimodal text-search model's text
// encoder and returns the vector plus the model it belongs to (which is also
// the image-embedding space the vector must be matched/blended against).
// Returns an error (not a panic) when the model, tokenizer, or embed binary
// is absent.
func TextQueryVector(ctx context.Context, text string) ([]float32, EmbedModel, error) {
	vecs, model, err := TextQueryVectors(ctx, []string{text})
	if err != nil {
		return nil, model, err
	}
	return vecs[0], model, nil
}

// TextQueryVectors encodes a group of prompts in one worker process.
func TextQueryVectors(ctx context.Context, texts []string) ([][]float32, EmbedModel, error) {
	// Text->image search needs a text encoder; resolve the multimodal model
	// (the active model if it's multimodal, otherwise SigLIP 2). Vectors are
	// matched against this model's image embeddings.
	m := TextSearchModel()
	if len(texts) == 0 {
		return nil, m, fmt.Errorf("no prompts to encode")
	}
	if !m.Multimodal || m.TextModelFile == "" {
		return nil, m, fmt.Errorf("model %q does not support text search", m.ID)
	}
	// Never block a search on a 1.5 GB download: start it in the background
	// and say so.
	if err := startModelInstalls("visual search model", m.ID); err != nil {
		return nil, m, err
	}
	textModel, err := deps.ModelPath(m.ID, m.TextModelFile)
	if err != nil {
		return nil, m, fmt.Errorf("text model not installed: %w", err)
	}
	if textModel == "" {
		return nil, m, fmt.Errorf("text model not installed")
	}
	tokenizer, err := deps.ModelPath(m.ID, m.TokenizerFile)
	if err != nil {
		return nil, m, fmt.Errorf("tokenizer not installed: %w", err)
	}
	if tokenizer == "" {
		return nil, m, fmt.Errorf("tokenizer not installed")
	}
	ortLib := deps.BundledOrEmpty("onnxruntime")
	embedBin := deps.BundledOrEmpty("embed")
	if embedBin == "" {
		return nil, m, bundledMissing("embed")
	}
	vec, err := runEmbedTextSubprocess(ctx, embedBin, textModel, tokenizer, ortLib, texts, m)
	if err != nil {
		return nil, m, err
	}
	return vec, m, nil
}

// SearchByText encodes text via the SigLIP 2 text encoder subprocess and
// returns the top-limit most similar media by cosine similarity, restricted
// to allow when non-nil. Returns an error (not a panic) when the model,
// tokenizer, or embed binary is absent.
func SearchByText(ctx context.Context, db *sql.DB, text string, limit int, allow PathSet) ([]SimilarHit, error) {
	if m := learnedPhoto([]QueryTerm{{Kind: "text", Value: text, Weight: 1}}); m != nil {
		return m.photoSearch(ctx, db, limit, allow, false)
	}
	vec, m, err := TextQueryVector(ctx, text)
	if err != nil {
		return nil, err
	}
	return searchByVectorCrossModal(db, m.ID, vec, limit, allow)
}

// SearchByTextVector matches an already-encoded text-query vector (from
// TextQueryVector) against modelID's image embeddings. Cross-modal, so the
// scoring is plain cosine — never mean-centered (see embedindex.ScorePlain).
// Lets paginating callers (the swipe text mode) cache the text vector
// instead of re-running the text-encoder subprocess for every page.
func SearchByTextVector(db *sql.DB, modelID string, vec []float32, limit int, allow PathSet) ([]SimilarHit, error) {
	return searchByVectorCrossModal(db, modelID, vec, limit, allow)
}

// embedModelOverrideFromJob returns an explicit `--model=<id>` (or `--model
// <id>`) from the job arguments when present. Lets an embed job target a model
// other than the configured active one (background migration).
func embedModelOverrideFromJob(j *jobqueue.Job) (string, bool) {
	for i := 0; i < len(j.Arguments); i++ {
		arg := j.Arguments[i]
		if strings.HasPrefix(arg, "--model=") {
			if v := strings.TrimSpace(arg[len("--model="):]); v != "" {
				return v, true
			}
		}
		if arg == "--model" && i+1 < len(j.Arguments) {
			if v := strings.TrimSpace(j.Arguments[i+1]); v != "" {
				return v, true
			}
		}
	}
	return "", false
}
