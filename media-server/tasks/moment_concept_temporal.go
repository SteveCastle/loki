package tasks

import (
	"context"
	"errors"
	"math"
	"strings"

	"github.com/stevecastle/shrike/embedvec"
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

type conceptDecoder func(context.Context, string, int64, int64, float64, func(int64, []byte) error) error

const (
	temporalLeaders = 8
	temporalMisses  = 4
)

// Use exactly the training feature extractor, including full precision,
// normalization and bias. A failed decode leaves the linear decision intact.
// The extra pool contains rejected windows with their signed margin in Score.
func (m *learnedMotion) rescoreTemporal(ctx context.Context, hits, near []MomentHit, enc MomentEncoder, decode conceptDecoder, width motionFalloff) ([]MomentHit, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	head := m.temporal
	if !head.valid(4 * temporalConceptDim) {
		return nil, errors.New("invalid temporal classifier")
	}
	logistic := head.Method == "logistic" && m.singleClassifier()
	type sample struct {
		path        string
		start, span int64
	}
	cache := make(map[sample]float64)
	out := make([]MomentHit, 0, len(hits)+len(near))
	evaluate := func(h MomentHit, accepted bool) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		duration := h.EndMS - h.StartMS
		if h.Path != "" && !strings.Contains(h.Path, "://") && !h.Photo && h.Transcript == "" && h.StartMS >= 0 && duration > 0 && duration <= 8000 {
			clip := sample{h.Path, h.StartMS, duration}
			score, ok := cache[clip]
			if !ok {
				row, err := conceptFeatures(ctx, clip.path, clip.start, clip.span, true, enc, decode)
				if err == nil {
					if logistic {
						score = float64(embedvec.Cosine(head.Weights, row.temporal)) + head.Bias
					} else {
						score = float64(embedvec.CosineSim(head.Weights, row.temporal))
					}
					cache[clip] = score
					ok = true
				} else if ctx.Err() != nil {
					return ctx.Err()
				}
			}
			if ok {
				h.Temporal = true
				if logistic {
					if !accepted {
						h.LinearScore = float32(1 / (1 + math.Exp(-float64(h.Score))))
					}
					h.ConceptScore, accepted = classifierConfidence(score)
					h.Score = h.ConceptScore
				} else {
					h.Score = float32(score)
				}
			}
		}
		if accepted {
			out = append(out, h)
		}
		return nil
	}
	for i, h := range hits {
		if i >= temporalLeaders {
			out = append(out, hits[i:]...)
			break
		}
		if err := evaluate(h, true); err != nil {
			return nil, err
		}
	}
	if logistic {
		for _, h := range near[:min(temporalMisses, len(near))] {
			if err := evaluate(h, false); err != nil {
				return nil, err
			}
		}
	}
	return width.rankMoments(out, len(out)), ctx.Err()
}
