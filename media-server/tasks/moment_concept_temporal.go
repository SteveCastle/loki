package tasks

import (
	"context"
	"errors"
	"math"
	"sort"
	"strings"
)

const temporalConceptDim = 1024

type conceptFrame struct {
	seconds float64 // relative to the sampled four-second clip
	image   []byte
}

// Match scripts/train-video-concept.py window(): take the first presentation
// in each occupied time bin, then repeat images to fill the encoder's input.
// For sparse clips a subwindow can be empty even when the full clip isn't.
func conceptWindow(frames []conceptFrame, start, length float64) [][]byte {
	var occupied [16]bool
	images := make([][]byte, 0, len(occupied))
	var nearest []byte
	distance := math.Inf(1)
	for _, f := range frames {
		if d := math.Abs(f.seconds - start - length/2); d < distance {
			nearest, distance = f.image, d
		}
		if f.seconds < start || f.seconds >= start+length {
			continue
		}
		bin := min(15, int((f.seconds-start)*16/length))
		if !occupied[bin] {
			occupied[bin] = true
			images = append(images, f.image)
		}
	}
	if len(images) == 0 && nearest != nil {
		images = append(images, nearest)
	}
	return MomentWindow(images)
}

// temporal_features() concatenates the unit full-clip embedding, mean of
// five unit subclip embeddings and mean absolute changes at lags 1 and 2.
// Accumulate its normalized dot product directly, without allocating the
// concatenated feature. A shared classifier intercept cannot affect order.
func temporalConceptScore(ctx context.Context, enc MomentEncoder, frames []conceptFrame, span float64, weights []float32) (float64, error) {
	var clips [6][]float32
	for i := range clips {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		start, length := 0., span
		if i > 0 {
			start, length = float64(i-1)*span/8, span/2
		}
		vec, err := enc.Video(conceptWindow(frames, start, length))
		if err != nil {
			return 0, err
		}
		clips[i], err = checkedMomentVector(vec, temporalConceptDim)
		if err != nil {
			return 0, err
		}
	}
	var dot, featureNorm, weightNorm float64
	for d, base := range clips[0] {
		parts := [4]float64{float64(base)}
		for i := 1; i <= 5; i++ {
			x := float64(clips[i][d])
			parts[1] += x / 5
			if i > 1 {
				parts[2] += math.Abs(x-float64(clips[i-1][d])) / 4
			}
			if i > 2 {
				parts[3] += math.Abs(x-float64(clips[i-2][d])) / 3
			}
		}
		for p, x := range parts {
			w := float64(weights[p*temporalConceptDim+d])
			dot += x * w
			featureNorm += x * x
			weightNorm += w * w
		}
	}
	if weightNorm == 0 || math.IsNaN(weightNorm) || math.IsInf(weightNorm, 0) {
		return 0, errors.New("invalid temporal concept weights")
	}
	return dot / math.Sqrt(featureNorm*weightNorm), nil
}

func rerankTemporalConcept(ctx context.Context, hits []MomentHit, enc MomentEncoder, weights []float32) error {
	return rerankTemporalWith(ctx, hits, enc, weights, DecodeMoments)
}

type conceptDecoder func(context.Context, string, int64, int64, float64, func(int64, []byte) error) error

// Rerank only the successful slots: a missing file cannot displace a result,
// and temporal classifier margins are not comparable to the tail's cosines.
func rerankTemporalWith(ctx context.Context, hits []MomentHit, enc MomentEncoder, weights []float32, decode conceptDecoder) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(weights) != 4*temporalConceptDim {
		return errors.New("invalid temporal concept dimensions")
	}
	type sample struct {
		path        string
		start, span int64
	}
	type scored struct {
		hit   MomentHit
		score float64
	}
	type candidate struct {
		slot int
		clip sample
	}
	var candidates []candidate
	for i, h := range hits[:min(5, len(hits))] {
		if h.Path == "" || strings.Contains(h.Path, "://") || h.Photo || h.Transcript != "" || h.StartMS < 0 || h.EndMS <= h.StartMS {
			continue
		}
		duration := h.EndMS - h.StartMS
		span := min(duration, 4000)
		start := h.StartMS + (duration-span)/2
		candidates = append(candidates, candidate{i, sample{h.Path, start, span}})
	}
	if len(candidates) < 2 {
		return nil
	}

	var ranked []scored
	var slots []int
	cache := make(map[sample]float64)
	for _, c := range candidates {
		if err := ctx.Err(); err != nil {
			return err
		}
		clip := c.clip
		score, ok := cache[clip]
		if !ok {
			// A single 8 fps pass supplies the full clip and all five
			// overlapping subclips, including VFR or very short sources.
			frames := make([]conceptFrame, 0, 32)
			err := decode(ctx, clip.path, clip.start, clip.span, 8, func(ms int64, image []byte) error {
				frames = append(frames, conceptFrame{float64(ms-clip.start) / 1000, image})
				return ctx.Err()
			})
			if err != nil || len(frames) < 2 {
				continue
			}
			score, err = temporalConceptScore(ctx, enc, frames, float64(clip.span)/1000, weights)
			if err != nil {
				return err
			}
			cache[clip] = score
		}
		ranked = append(ranked, scored{hits[c.slot], score})
		slots = append(slots, c.slot)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	sort.SliceStable(ranked, func(i, j int) bool { return ranked[i].score > ranked[j].score })
	for i, slot := range slots {
		ranked[i].hit.Score = hits[slot].Score
		hits[slot] = ranked[i].hit
	}
	return nil
}
