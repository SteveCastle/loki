package tasks

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/platform"
)

// Fit the same versioned heads as scripts/train-video-concept.py. Only the
// portable classifier is returned. Input paths, tags and clips stay local.
func fitVideoConcept(ctx context.Context, samples []ConceptSample, phrase string, temporal bool, progress func(done, total int, message string)) ([]byte, error) {
	paths, groups, err := groupConceptSamples(ctx, samples, phrase, "video")
	if err != nil {
		return nil, err
	}
	done, total := 0, len(samples)+1
	if temporal {
		total++
	}
	report := func(message string) {
		if progress != nil {
			progress(done, total, message)
		}
	}
	report("Preparing Clipstral")
	enc, err := NewMomentEncoder(ctx, MomentMotionModel, true)
	if err != nil {
		return nil, err
	}
	defer enc.Close()
	// Localize and probe a source once even if there are many tags on it.
	// Only one clip's JPEGs are live. Keep float32 vectors between clips.
	rows := make([]conceptExample, 0, len(samples))
	for _, path := range paths {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		report("Reading " + filepath.Base(path))
		err := func() error {
			local, cleanup, err := localizeItem(ctx, path)
			if err != nil {
				return err
			}
			defer cleanup()
			duration, err := conceptDuration(ctx, local)
			if err != nil {
				return err
			}
			seen := make(map[int64]bool)
			for _, i := range groups[path] {
				if err := ctx.Err(); err != nil {
					return err
				}
				s := samples[i]
				start, span := conceptRange(duration, s.TimeStamp)
				if label, ok := seen[start]; ok {
					if label != s.Positive {
						return fmt.Errorf("the same clip at %.3fs is both positive and negative", float64(start)/1000)
					}
					done++
					report("Skipped duplicate clip")
					continue
				}
				seen[start] = s.Positive
				report(fmt.Sprintf("Encoding clip %d of %d", done+1, len(samples)))
				row, err := conceptFeatures(ctx, local, start, span, temporal, enc, DecodeMoments)
				if err != nil {
					return fmt.Errorf("clip at %.3fs: %w", float64(start)/1000, err)
				}
				row.positive = s.Positive
				rows = append(rows, row)
				done++
			}
			return nil
		}()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", filepath.Base(path), err)
		}
	}
	return conceptArtifact(ctx, rows, phrase, temporal, func(step int, message string) { done = len(samples) + step; report(message) }, MomentMotionModel, clipstralRevision, "center4-8fps-v1", temporalConceptDim)
}

type conceptExample struct {
	positive         bool
	linear, temporal []float32
}

func groupConceptSamples(ctx context.Context, samples []ConceptSample, phrase, mode string) ([]string, map[string][]int, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	phrase = strings.TrimSpace(phrase)
	if len(conceptWords(phrase)) == 0 || strings.ContainsAny(phrase, "\r\n") {
		return nil, nil, errors.New("enter a searchable phrase on one line")
	}
	var paths []string
	groups := make(map[string][]int)
	positive := false
	for i, s := range samples {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		if _, err := checkedMoment(mode, s); err != nil {
			return nil, nil, fmt.Errorf("sample %d (%s): %w", i+1, filepath.Base(s.Path), err)
		}
		if groups[s.Path] == nil {
			paths = append(paths, s.Path)
		} else if mode == "photo" && samples[groups[s.Path][0]].Positive != s.Positive {
			return nil, nil, fmt.Errorf("%s: the same photo is both positive and negative", filepath.Base(s.Path))
		}
		groups[s.Path] = append(groups[s.Path], i)
		positive = positive || s.Positive
	}
	if !positive {
		return nil, nil, errors.New("add a positive example first")
	}
	return paths, groups, nil
}

// Photos use only existing vectors in the text-search space. Never fall back
// to decoding media, running a video model or recomputing missing vectors.
func fitPhotoConcept(ctx context.Context, db *sql.DB, samples []ConceptSample, phrase string, progress func(done, total int, message string)) ([]byte, error) {
	paths, groups, err := groupConceptSamples(ctx, samples, phrase, "photo")
	if err != nil {
		return nil, err
	}
	if db == nil {
		return nil, errors.New("photo training requires a library")
	}
	done, total := 0, len(samples)+1
	report := func(message string) {
		if progress != nil {
			progress(done, total, message)
		}
	}
	model := TextSearchModel()
	rows := make([]conceptExample, 0, len(paths))
	for lo := 0; lo < len(paths); lo += 500 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		report("Reading photo embeddings")
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		batch := paths[lo:min(lo+500, len(paths))]
		vecs, err := media.GetEmbeddingsForPaths(db, model.ID, batch)
		if err != nil {
			return nil, fmt.Errorf("read photo embeddings: %w", err)
		}
		for _, path := range batch {
			vec, ok := vecs[path]
			if !ok {
				return nil, fmt.Errorf("%s: missing %s photo embedding. Index the photo before training", filepath.Base(path), model.ID)
			}
			if len(vec) != model.Dim {
				return nil, fmt.Errorf("%s: unexpected photo embedding dimension %d", filepath.Base(path), len(vec))
			}
			indices := groups[path]
			rows = append(rows, conceptExample{positive: samples[indices[0]].Positive, linear: embedvec.Normalize(vec)})
			done += len(indices)
		}
	}
	return conceptArtifact(ctx, rows, phrase, false, func(step int, message string) { done = len(samples) + step; report(message) }, model.ID, model.ID, "media-embedding-v1", model.Dim)
}

func conceptArtifact(ctx context.Context, rows []conceptExample, phrase string, temporal bool, report func(int, string), encoder, revision, preprocessing string, dim int) ([]byte, error) {
	models := make(map[string]any)
	for _, mode := range []string{"linear", "temporal"} {
		if mode == "temporal" && !temporal {
			break
		}
		report(len(models), "Fitting "+mode+" classifier")
		head, err := fitConceptHead(ctx, rows, mode == "temporal", dim)
		if err != nil {
			return nil, fmt.Errorf("%s classifier: %w", mode, err)
		}
		models[mode] = map[string]any{"method": head.Method, "weights": head.Weights, "bias": head.Bias}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	data, err := json.Marshal(map[string]any{
		"version": 1, "concept": strings.TrimSpace(phrase), "encoder": encoder, "revision": revision,
		"preprocessing": preprocessing, "dimensions": dim, "models": models,
	})
	if err != nil {
		return nil, err
	}
	if len(data) > 1<<20 {
		return nil, errors.New("trained model exceeds the search model size limit")
	}
	report(len(models), "Classifier ready")
	return data, nil
}

// Prefer video duration over container duration (for example, audio may
// continue after the picture ends). Match the CLI's local codec whitelist.
func conceptDuration(ctx context.Context, path string) (int64, error) {
	probe := deps.BundledOrEmpty("ffprobe")
	if probe == "" {
		return 0, bundledMissing("ffprobe")
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, probe, "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", localMediaFormats, "-select_streams", "V:0", "-show_entries", "stream=duration:format=duration", "-of", "json", path)
	platform.HideSubprocessWindow(cmd)
	out, err := cmd.Output()
	if ctx.Err() != nil {
		return 0, ctx.Err()
	}
	if err != nil {
		return 0, fmt.Errorf("could not probe original video: %w", err)
	}
	type source struct{ Duration string }
	var info struct {
		Streams []source
		Format  source
	}
	if err := json.Unmarshal(out, &info); err != nil {
		return 0, err
	}
	if len(info.Streams) == 0 {
		return 0, errors.New("no video track")
	}
	for _, s := range []source{info.Streams[0], info.Format} {
		if d, err := strconv.ParseFloat(s.Duration, 64); err == nil && d > 0 && d <= 1e9 {
			return max(1, int64(math.Round(d*1000))), nil
		}
	}
	return 0, errors.New("could not determine video duration")
}

func conceptRange(duration int64, ts *float64) (int64, int64) {
	span := min(int64(4000), duration)
	center := duration / 2
	if ts != nil {
		center = int64(math.Round(*ts * 1000))
	}
	return max(0, min(duration-span, center-span/2)), span
}

func conceptFeatures(ctx context.Context, path string, start, span int64, temporal bool, enc MomentEncoder, decode conceptDecoder) (conceptExample, error) {
	var row conceptExample
	frames := make([]conceptFrame, 0, 32)
	decodeCtx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	err := decode(decodeCtx, path, start, span, 8, func(ms int64, image []byte) error {
		frames = append(frames, conceptFrame{float64(ms-start) / 1000, image})
		return decodeCtx.Err()
	})
	cancel()
	if err != nil {
		return row, err
	}
	if len(frames) < 2 {
		return row, errors.New("need at least two decoded frames for motion")
	}
	length := float64(span) / 1000
	window := func(at, duration float64) ([]float32, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		v, err := enc.Video(conceptWindow(frames, at, duration))
		if err != nil {
			return nil, err
		}
		return checkedMomentVector(v, temporalConceptDim)
	}
	row.linear, err = window(0, length)
	if err != nil || !temporal {
		return row, err
	}

	// Match temporalConceptScore: five half-length windows, overlapping by
	// 75%, then pool their mean and mean absolute changes at lags 1 and 2.
	var local [5][]float32
	for i := range local {
		local[i], err = window(float64(i)*length/8, length/2)
		if err != nil {
			return row, err
		}
	}
	const d = temporalConceptDim
	parts := make([]float32, 4*d)
	copy(parts, row.linear)
	for j := range d {
		var mean, lag1, lag2 float64
		for i, v := range local {
			x := float64(v[j])
			mean += x
			if i >= 1 {
				lag1 += math.Abs(x - float64(local[i-1][j]))
			}
			if i >= 2 {
				lag2 += math.Abs(x - float64(local[i-2][j]))
			}
		}
		parts[d+j], parts[2*d+j], parts[3*d+j] = float32(mean/5), float32(lag1/4), float32(lag2/3)
	}
	row.temporal = embedvec.Normalize(parts)
	return row, nil
}

func fitConceptHead(ctx context.Context, rows []conceptExample, temporal bool, dim int) (conceptHead, error) {
	var h conceptHead
	if temporal {
		dim *= 4
	}
	features := func(r conceptExample) []float32 {
		if temporal {
			return r.temporal
		}
		return r.linear
	}
	pos, neg := make([]float64, dim), make([]float64, dim)
	np := 0
	for _, r := range rows {
		if err := ctx.Err(); err != nil {
			return h, err
		}
		sum := neg
		if r.positive {
			sum = pos
			np++
		}
		v := features(r)
		if len(v) != dim {
			return h, errors.New("unexpected embedding size")
		}
		norm := 0.
		for j, x := range v {
			sum[j] += float64(x)
			norm += float64(x) * float64(x)
		}
		if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
			return h, errors.New("invalid or empty embedding")
		}
	}
	nn := len(rows) - np
	if np == 0 {
		return h, errors.New("add a positive example first")
	}
	h.Weights = make([]float32, dim)
	if nn == 0 {
		h.Method = "prototype"
		for j, x := range pos {
			h.Weights[j] = float32(x / float64(np))
		}
		h.Weights = embedvec.Normalize(h.Weights)
	} else {
		h.Method = "logistic"
		pw, nw := .5/float64(np), .5/float64(nn)
		center := pos
		for j := range center {
			center[j] = pw*pos[j] + nw*neg[j]
		}
		w, g := make([]float64, dim), make([]float64, dim)
		offset := func() float64 {
			var dot float64
			for j, x := range center {
				dot += x * w[j]
			}
			return dot
		}
		// Balanced, centered L2 logistic regression. Apply centering to the
		// intercept and gradient rather than keeping a second dense matrix.
		for step := 0; step < 800; step++ {
			clear(g)
			b := h.Bias - offset()
			db := 0.
			for i, r := range rows {
				if i%64 == 0 && ctx.Err() != nil {
					return conceptHead{}, ctx.Err()
				}
				x := features(r)
				z := b
				for j, v := range x {
					z += float64(v) * w[j]
				}
				p := 1 / (1 + math.Exp(-max(-50, min(50, z))))
				residual := nw * p
				if r.positive {
					residual = pw * (p - 1)
				}
				db += residual
				for j, v := range x {
					g[j] += residual * float64(v)
				}
			}
			norm := 0.
			for j := range w {
				dw := g[j] - db*center[j] + .003*w[j]
				norm += dw * dw
				w[j] -= 3 * dw
			}
			h.Bias -= 3 * db
			if math.Sqrt(norm)+math.Abs(db) < 1e-7 {
				break
			}
		}
		h.Bias -= offset()
		for j, x := range w {
			h.Weights[j] = float32(x)
		}
	}
	if !h.valid(dim) || math.IsNaN(h.Bias) || math.IsInf(h.Bias, 0) {
		return conceptHead{}, errors.New("examples have indistinguishable or invalid features")
	}
	return h, nil
}
