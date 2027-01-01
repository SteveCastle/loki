package tasks

import (
	"container/heap"
	"context"
	"database/sql"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/mediaext"
)

type MomentQuery struct {
	Scope, FrameModel string
	Time              *float64 // seconds, present for an explicit reference frame including zero
	Terms             []QueryTerm
	Refine            bool
	Limit             int
	Allowed           func(string) bool
	frameQuery        []float32
	frameScore        *frameSimilarity
	indexedTime       *int64 // exact stored frame used as the query, in milliseconds
	motionHits        []MomentHit
	learned           *learnedMotion
	photo             *learnedMotion
	temporalPool      *momentHeap
	falloff           motionFalloff
}

type MomentHit struct {
	Path, Transcript string
	Concept          string
	ConceptScore     float32
	// The indexed sample survives playback refinement and transcript fusion.
	HasMatch, Temporal, Supplemental bool
	ConceptMode, MatchModel          string
	MatchStartMS, MatchEndMS         int64
	LinearScore                      float32
	Photo                            bool // whole-file hit without a temporal match
	TimeMS, StartMS, EndMS           int64
	Score                            float32
	// When rank fusion replaces Score, keep the original measurement for display.
	SimilarityScore *float32
	step            int64
	reference       bool // break exact ties in favor of the selected frame
}

func (h *MomentHit) copyEvidence(src MomentHit) {
	h.Concept, h.ConceptScore = src.Concept, src.ConceptScore
	h.LinearScore, h.Temporal = src.LinearScore, src.Temporal
	h.ConceptMode, h.MatchModel = src.ConceptMode, src.MatchModel
	h.HasMatch, h.MatchStartMS, h.MatchEndMS = src.HasMatch, src.MatchStartMS, src.MatchEndMS
}

func (h *MomentHit) setRank(rank float32) {
	if h.SimilarityScore == nil {
		raw := h.Score
		h.SimilarityScore = &raw
	}
	h.Score = rank
}

// Only an image may use its whole-file embedding as the query frame.
func (q MomentQuery) stillReference() bool {
	if len(q.Terms) != 1 || q.Terms[0].Weight <= 0 {
		return false
	}
	t := q.Terms[0]
	return t.Kind == "image" || (t.Kind == "path" && mediaext.IsImage(t.Value))
}

// A single visual reference asks for nearest neighbors by appearance. A
// video contributes its selected frame (or midpoint), never its whole-file
// embedding in place of a specific timestamp. Motion-only stays clip-based.
func (q MomentQuery) videoReference() bool {
	return len(q.Terms) == 1 && q.Terms[0].Weight > 0 &&
		q.Terms[0].Kind == "path" && mediaext.IsVideo(q.Terms[0].Value)
}

func (q MomentQuery) appearanceReference() bool {
	return q.stillReference() || q.videoReference()
}

// Reuse the exact, current sample when searching from a previous result.
// Never round to the nearest indexed second across a possible scene cut.
func (q *MomentQuery) indexedFrame(ctx context.Context, db *sql.DB) ([]float32, error) {
	if q.Time == nil || !q.videoReference() {
		return nil, nil
	}
	if !(*q.Time >= 0 && *q.Time <= 1e9) {
		return nil, errors.New("invalid reference time")
	}
	ms := int64(math.Round(*q.Time * 1000))
	var b []byte
	err := db.QueryRowContext(ctx, "SELECT f.vector "+currentFrameSQL+" AND f.start_ms=?",
		q.Terms[0].Value, q.FrameModel, ms).Scan(&b)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	v := make([]float32, len(b))
	for i, x := range b {
		v[i] = float32(int8(x))
	}
	v, err = checkedMomentVector(v, media.EmbeddingDimension(q.FrameModel))
	if err != nil {
		return nil, nil // corrupt or obsolete sample: decode the actual frame
	}
	q.indexedTime = &ms
	return v, nil
}

func (q MomentQuery) classifier(motion bool) *learnedMotion {
	if motion {
		return q.learned
	}
	return q.photo
}

func (q MomentQuery) encode(ctx context.Context, enc MomentEncoder, motion bool) ([]float32, error) {
	var vecs [][]float32
	var weights []float32
	terms := q.Terms
	if m := q.classifier(motion); m != nil {
		terms = m.remaining
		vecs = append(vecs, m.vectors...)
		weights = append(weights, m.weights...)
	}
	for i, t := range terms {
		var v []float32
		var err error
		switch t.Kind {
		case "text":
			v, err = enc.Text(t.Value)
		case "image":
			v, err = enc.Image(t.Image)
		case "path":
			var pos *float64
			if i == 0 {
				pos = q.Time
			}
			v, err = encodeMomentPath(ctx, enc, t.Value, pos, motion)
		default:
			return nil, errors.New("unsupported moment query term")
		}
		if err != nil {
			return nil, err
		}
		vecs = append(vecs, v)
		weights = append(weights, t.Weight)
	}
	return embedvec.Combine(vecs, weights)
}

func encodeMomentPath(ctx context.Context, enc MomentEncoder, path string, pos *float64, motion bool) ([]float32, error) {
	local, clean, err := localizeItem(ctx, path)
	if err != nil {
		return nil, err
	}
	defer clean()
	if !mediaext.IsVideo(path) {
		if !mediaext.IsImage(path) {
			return nil, errors.New("choose a video or image reference")
		}
		img, tmp, err := extractFrameForFile(ctx, local, OnnxFileTimeout())
		if err != nil {
			return nil, err
		}
		if tmp != "" {
			defer os.Remove(tmp)
		}
		data, err := os.ReadFile(img)
		if err != nil {
			return nil, err
		}
		return enc.Image(data)
	}
	duration := int64(probeVideoDuration(ctx, local) * 1000)
	start := duration / 2
	if pos != nil {
		if *pos < 0 || *pos > 1e9 {
			return nil, errors.New("invalid reference time")
		}
		start = int64(math.Round(*pos * 1000))
	}
	if !motion {
		// A seek directly to the playhead can skip the frame on screen:
		// FFmpeg discards frames before the seek time. Keep the last PTS
		// at or before the playhead, including a paused very last frame.
		var frame []byte
		for _, lead := range []int64{125, 2000} {
			from := max(0, start-lead)
			err = DecodeMoments(ctx, local, from, start-from+1, 0, func(ms int64, b []byte) error {
				if ms <= start {
					frame = b
				}
				return nil
			})
			if err != nil && !errors.Is(err, errNoFrame) {
				return nil, err
			}
			if frame != nil {
				return enc.Image(frame)
			}
			if from == 0 {
				break
			}
		}
		return nil, errors.New("no frame at reference time")
	}
	const length = 4000
	start = max(0, start-length/2)
	if duration > 0 {
		start = min(start, max(0, duration-length))
	}
	var frames [][]byte
	err = DecodeMoments(ctx, local, start, length, 4, func(ms int64, b []byte) error {
		frames = append(frames, b)
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(frames) == 0 {
		return nil, errors.New("no frames at reference time")
	}
	return enc.Video(MomentWindow(frames))
}

// A bounded min heap retains candidates only, never the library vectors.
type momentHeap []MomentHit

func (h momentHeap) Len() int           { return len(h) }
func (h momentHeap) Less(i, j int) bool { return betterMoment(h[j], h[i]) }
func (h momentHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *momentHeap) Push(v any)        { *h = append(*h, v.(MomentHit)) }
func (h *momentHeap) Pop() any          { n := len(*h) - 1; v := (*h)[n]; *h = (*h)[:n]; return v }
func (h *momentHeap) offer(hit MomentHit, capacity int) {
	if len(*h) < capacity {
		heap.Push(h, hit)
	} else if betterMoment(hit, (*h)[0]) {
		(*h)[0] = hit
		heap.Fix(h, 0)
	}
}
func betterMoment(a, b MomentHit) bool {
	if a.Score != b.Score {
		return a.Score > b.Score
	}
	if a.reference != b.reference {
		return a.reference
	}
	if a.Path != b.Path {
		return a.Path < b.Path
	}
	return a.TimeMS < b.TimeMS
}

func momentDotAndNorm[T float32 | float64](query []float32, b []byte) (T, int64) {
	var dot T
	var norm int64
	for i, x := range query {
		y := int64(int8(b[i]))
		dot += T(x) * T(y)
		norm += y * y
	}
	return dot, norm
}

func topMoments(ctx context.Context, db *sql.DB, model string, motion bool, query []float32, q MomentQuery) ([]MomentHit, error) {
	query = embedvec.Normalize(query)
	classifier := q.classifier(motion)
	if model == media.TranscriptModel {
		classifier = nil
	}
	// The exact single-concept query and its classifier point in the same direction.
	// Use the unscaled weights once so the learned bias stays meaningful.
	singleHead := classifier != nil && classifier.singleClassifier()
	centered := !motion && classifier == nil && q.frameScore != nil && q.frameScore.model == model
	if singleHead {
		query = classifier.required[0].Weights
	}
	var h momentHeap
	capacity := max(64, q.Limit*4)
	// Collapse a run of adjacent high-scoring samples to its local peaks
	// before it can crowd unrelated scenes out of the candidate heap.
	var prev MomentHit
	var invalid, valid int
	var left float32 = -2
	push := func() {
		if prev.Path == "" || prev.Score <= left {
			return
		}
		h.offer(prev, capacity)
	}
	err := media.ScanMoments(ctx, db, model, motion, q.Allowed, func(src media.MomentSource, start, end int64, b []byte, excerpt string) error {
		if len(query) != len(b) {
			invalid++
			return nil
		}
		var dot float32
		var raw float64
		var norm int64
		if singleHead {
			raw, norm = momentDotAndNorm[float64](query, b)
		} else if centered {
			dot, norm = q.frameScore.quantized(b)
		} else {
			dot, norm = momentDotAndNorm[float32](query, b)
		}
		if norm == 0 {
			invalid++
			return nil
		}
		valid++
		step := src.WindowMS / 2
		if !motion && src.FPS > 0 {
			step = int64(1000 / src.FPS)
		}
		var length float64
		if !centered {
			length = math.Sqrt(float64(norm))
			dot /= float32(length)
		}
		hit := MomentHit{Path: src.Path, TimeMS: (start + end) / 2, StartMS: start, EndMS: end, Score: min(1, dot), step: step}
		if !motion && q.indexedTime != nil && start == *q.indexedTime && src.Path == q.Terms[0].Value && hit.Score >= .99999 {
			// The same int8 sample can lose a few ULPs during normalization.
			// Let it win even inside a run of identical adjacent frames.
			hit.Score, hit.reference = 1, true
		}
		if model != media.TranscriptModel {
			hit.HasMatch, hit.MatchModel = true, model
			hit.MatchStartMS, hit.MatchEndMS = start, end
			hit.ConceptMode = "photo"
			if motion {
				hit.ConceptMode = "video"
			}
		}
		if classifier != nil {
			var accepted bool
			if singleHead {
				margin := raw/length + classifier.required[0].Bias
				hit.ConceptScore, accepted = classifierConfidence(margin)
				hit.Score = hit.ConceptScore
				if !accepted && q.temporalPool != nil {
					hit.Score = float32(margin)
				}
			} else {
				hit.ConceptScore, accepted = classifier.classify(b, length)
			}
			hit.LinearScore = hit.ConceptScore
			if !accepted {
				if motion && q.temporalPool != nil {
					// Keep only the rejected windows nearest the linear boundary.
					q.temporalPool.offer(hit, temporalMisses*4)
				}
				// Rejected windows must neither occupy a candidate slot nor
				// suppress an adjacent accepted clip in peak selection.
				push()
				prev = MomentHit{}
				left = -2
				return nil
			}
		}
		// Cues are independent phrases. Keep their starts even when adjacent
		// phrases have very similar scores, then apply the usual time grouping.
		if model == media.TranscriptModel {
			hit.TimeMS, hit.Transcript = start, excerpt
			prev = hit
			push()
			prev = MomentHit{}
			return nil
		}
		if prev.Path != src.Path || hit.reference || hit.TimeMS-prev.TimeMS > max(2000, step*2) {
			push()
			left = -2
		} else {
			if prev.Score >= hit.Score {
				push()
			}
			left = prev.Score
		}
		prev = hit
		return nil
	})
	if err != nil {
		return nil, err
	}
	if invalid > 0 && valid == 0 {
		return nil, fmt.Errorf("incompatible %s video index, rebuild it with Video Embedding", model)
	}
	push()
	return q.falloff.rankMoments(h, q.Limit), nil
}

const momentSpacingMS = 2000

func distinctMoments(h []MomentHit, limit int) []MomentHit {
	sort.Slice(h, func(i, j int) bool { return betterMoment(h[i], h[j]) })
	// One key per two-second interval, checking neighboring bins as well.
	type key struct {
		path string
		bin  int64
	}
	used := map[key]int64{}
	out := h[:0]
	for _, hit := range h {
		bin := hit.TimeMS / momentSpacingMS
		near := false
		for i := bin - 1; i <= bin+1; i++ {
			if t, ok := used[key{hit.Path, i}]; ok && absMillis(t-hit.TimeMS) < momentSpacingMS {
				near = true
				break
			}
		}
		if near {
			continue
		}
		used[key{hit.Path, bin}] = hit.TimeMS
		out = append(out, hit)
		if len(out) >= limit {
			break
		}
	}
	return out
}
func absMillis(t int64) int64 {
	if t < 0 {
		return -t
	}
	return t
}

// Reciprocal rank fusion avoids comparing raw cosine values from two
// unrelated model spaces. Fuse frames with clips first, then fuse that
// visual ranking with speech. A cue must contain the visual timestamp on
// the same path. Use its start so playback includes the whole phrase.
func (width motionFalloff) fuseMatches(frames, clips []MomentHit, limit int, requireConcept bool) []MomentHit {
	if len(frames) == 0 {
		return acceptedMatches(clips, requireConcept)
	}
	if len(clips) == 0 {
		return acceptedMatches(frames, requireConcept)
	}
	type key struct {
		path   string
		second int64
	}
	byTime := map[key]int{}
	// Leave room for the extra weight of learned motion evidence without
	// clipping the scores of overlapping hits at the top of the ranking.
	scale := float32(30.5)
	for _, list := range [][]MomentHit{frames, clips} {
		for _, hit := range list {
			if hit.Concept != "" {
				scale = 61 / 2.5
				break
			}
		}
	}
	rank := func(i int) float32 { return scale / float32(61+i) }
	for i := range frames {
		frames[i].setRank(rank(i))
		if frames[i].Concept != "" {
			frames[i].Score *= 1.5
		}
		byTime[key{frames[i].Path, frames[i].TimeMS / 1000}] = i
	}
	out := append(make([]MomentHit, 0, len(frames)+len(clips)), frames...)
	for i, c := range clips {
		c.setRank(rank(i))
		if c.Concept != "" {
			c.Score *= 1.5
		}
		best := -1
		for sec := c.StartMS / 1000; sec <= c.EndMS/1000; sec++ {
			if j, ok := byTime[key{c.Path, sec}]; ok && frames[j].TimeMS >= c.StartMS && frames[j].TimeMS <= c.EndMS && (best < 0 || j < best) {
				best = j
			}
		}
		if best < 0 {
			out = append(out, c)
			continue
		}
		if c.Transcript != "" {
			// Only the highest ranked overlapping cue contributes to a visual hit.
			if out[best].Transcript == "" {
				c.Score += out[best].Score
				c.copyEvidence(out[best])
				c.SimilarityScore = out[best].SimilarityScore
				out[best] = c
			}
		} else if out[best].EndMS == out[best].StartMS {
			out[best].Score += c.Score
			if c.ConceptScore > out[best].ConceptScore || out[best].Concept == "" {
				out[best].copyEvidence(c)
			}
			out[best].StartMS, out[best].EndMS = c.StartMS, c.EndMS
		}
	}
	return width.rankMoments(acceptedMatches(out, requireConcept), limit)
}

// With a named classifier, frame and speech evidence may boost a matching
// clip but cannot introduce standalone hits that bypass the classifier.
func acceptedMatches(hits []MomentHit, required bool) []MomentHit {
	if !required {
		return hits
	}
	out := hits[:0]
	for _, hit := range hits {
		if hit.ConceptScore > 0 {
			out = append(out, hit)
		}
	}
	return out
}

// Only re-decode the leading candidates, and only for local sources. A
// missing/offline file does not make the rest of the search unusable.
func (q MomentQuery) refineMoments(ctx context.Context, hits []MomentHit, enc MomentEncoder, query []float32, motion bool) {
	photo := q.photo
	for i := range hits[:min(5, len(hits))] {
		h := &hits[i]
		if strings.HasPrefix(h.Path, "s3://") || ctx.Err() != nil {
			continue
		}
		start, end := h.StartMS, h.EndMS
		fps := float64(0)
		if motion {
			fps = 4
		} else {
			radius := min(1000, max(125, h.step/2))
			start, end = max(0, h.TimeMS-radius), h.TimeMS+radius
		}
		bestTime, bestScore, bestConcept := h.TimeMS, h.Score, h.ConceptScore
		if motion {
			bestScore = -2
		}
		count := 0
		err := DecodeMoments(ctx, h.Path, start, end-start+1, fps, func(ms int64, b []byte) error {
			if count >= 64 {
				return nil
			}
			count++
			v, err := enc.Image(b)
			if err != nil {
				return err
			}
			s := embedvec.CosineSim(query, v)
			if !motion && q.frameScore != nil {
				s = q.frameScore.unit(embedvec.Normalize(v))
			}
			var confidence float32
			if !motion && photo != nil {
				var ok bool
				confidence, ok = photo.classifyPhoto(embedvec.Normalize(v))
				if !ok {
					return nil
				}
				if photo.singleClassifier() {
					s = confidence
				}
			}
			if s > bestScore {
				bestScore = s
				bestTime = ms
				bestConcept = confidence
			}
			return nil
		})
		if err != nil || count == 0 {
			continue
		}
		h.TimeMS = bestTime
		if !motion {
			h.Score = bestScore
			h.ConceptScore = bestConcept
			h.StartMS = bestTime
			h.EndMS = bestTime
		}
	}
}

func searchIndexedMoments(ctx context.Context, db *sql.DB, q *MomentQuery, everything bool) ([]MomentHit, error) {
	speech := q.Scope == "transcript" || q.Scope == "all"
	if speech {
		for _, term := range q.Terms {
			if term.Kind != "text" || strings.TrimSpace(term.Value) == "" {
				return nil, errors.New("transcript search requires a text query")
			}
		}
	}
	if !speech && q.Scope != "both" && q.Scope != "motion" && q.Scope != "frames" {
		return nil, errors.New("invalid video search scope")
	}
	if q.FrameModel == "" {
		q.FrameModel = DefaultEmbedModelID
	}
	if _, ok := EmbedModelByID(q.FrameModel); !ok {
		return nil, errors.New("unknown video frame model")
	}
	if q.Limit < 1 || len(q.Terms) == 0 {
		return nil, errors.New("empty video search")
	}
	if q.Scope != "frames" && q.Scope != "transcript" {
		// One library setting snapshot for the scan, refinement and fusion.
		q.falloff = motionFalloff(media.MotionFalloffSeconds(db)) * 1000
	}
	q.learned = q.learnedMotion()
	exactMotion := q.learned != nil && len(q.learned.remaining) == 0
	// A learned phrase is meaningful only in the spaces it was trained in.
	// Don't search for its literal spelling in untrained motion or speech.
	if exactMotion || q.photo != nil {
		speech = false
	}
	var frames, clips, cues []MomentHit
	var motionText []float32
	var available bool
	for _, motion := range []bool{false, true} {
		if q.Scope == "transcript" || (motion && q.Scope == "frames") || (!motion && q.Scope == "motion") {
			continue
		}
		model := q.FrameModel
		if motion {
			if q.photo != nil && q.learned == nil {
				continue
			}
			model = MomentMotionModel
		} else if q.photo != nil {
			if expected := TextSearchModel(); model != expected.ID {
				if !everything && q.learned == nil {
					return nil, fmt.Errorf("this Photo concept needs %s video frames", expected.DisplayName)
				}
				continue
			}
		} else if exactMotion {
			continue
		}
		var indexed bool
		err := db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM video_index_state WHERE model=? AND samples>0)", model).Scan(&indexed)
		if err != nil {
			return nil, err
		}
		if !indexed {
			if motion && q.learned != nil && q.photo == nil {
				return nil, errors.New("this learned concept needs motion data. Select videos and choose Index → Video → Start indexing")
			}
			continue
		}
		available = true
		if motion && exactMotion {
			clips, err = q.learned.exactSearch(ctx, db, *q)
			if err != nil {
				return nil, err
			}
			continue
		}
		// Reuse the very same still vector used to index this path. A second
		// FFmpeg decode can change orientation, color, crop or compression.
		var v []float32
		if !motion && q.stillReference() && q.Terms[0].Kind == "path" {
			path := q.Terms[0].Value
			v, _, err = media.GetEmbedding(db, path, model)
			if err != nil {
				return nil, err
			}
			if v == nil && everything && model == ActiveEmbedModel().ID {
				local, clean, err := localizeItem(ctx, path)
				if err != nil {
					return nil, err
				}
				defer clean()
				v, _, err = embedForQueryAt(ctx, db, ActiveEmbedModel(), path, local)
				if err != nil {
					return nil, err
				}
			}
		} else if !motion {
			v, err = q.indexedFrame(ctx, db)
			if err != nil {
				return nil, err
			}
		}
		// Exact frame concepts require only the stored head and int8 index.
		// Optional refinement can use an installed encoder but must not
		// trigger a download or prevent searching an offline library.
		var enc MomentEncoder
		optionalMotion := motion && (everything || len(frames) > 0) && q.appearanceReference()
		if v == nil && (motion || q.photo == nil || len(q.photo.remaining) != 0) {
			enc, err = NewMomentEncoder(ctx, model, false)
			if err != nil {
				if optionalMotion && ctx.Err() == nil {
					continue
				}
				return nil, err
			}
		} else if q.Refine && modelInstalled(model) {
			enc, _ = NewMomentEncoder(ctx, model, false)
		}
		if enc != nil {
			defer enc.Close()
		}
		if v == nil {
			v, err = q.encode(ctx, enc, motion)
			if err != nil {
				if optionalMotion && ctx.Err() == nil {
					continue
				}
				return nil, err
			}
		}
		if speech && motion && q.learned == nil {
			motionText = v
		}
		if !motion {
			q.frameQuery = v
			if q.appearanceReference() {
				mean, err := frameCenter(ctx, db, model, len(v))
				if err != nil {
					return nil, err
				}
				q.frameScore = newFrameSimilarity(model, v, mean)
			}
		}
		hits, err := topMoments(ctx, db, model, motion, v, *q)
		if err != nil {
			return nil, err
		}
		if q.Refine && enc != nil && !optionalMotion {
			if motion {
				restoreMotionScores(hits)
			}
			q.refineMoments(ctx, hits, enc, v, motion)
			hits = q.falloff.rankMoments(hits, q.Limit)
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if motion {
			if q.learned != nil {
				q.learned.label(hits)
			}
			clips = hits
		} else {
			if q.photo != nil {
				q.photo.label(hits)
			}
			frames = hits
		}
	}
	if speech {
		var indexed bool
		if err := db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM video_transcript_state WHERE model=?)", media.TranscriptModel).Scan(&indexed); err != nil {
			return nil, err
		}
		if indexed {
			available = true
			// Motion and speech use the same text tower. Encode the prompt just once.
			var err error
			if motionText == nil {
				motionText, err = embedTranscriptQuery(ctx, q.Terms)
				if err != nil {
					return nil, err
				}
			}
			cues, err = topMoments(ctx, db, media.TranscriptModel, false, motionText, *q)
			if err != nil {
				return nil, err
			}
		} else if q.Scope == "transcript" {
			return nil, errors.New("no indexed transcripts yet. Choose Transcripts under Index videos first")
		}
	}
	if !available && !everything && q.photo != nil {
		return nil, fmt.Errorf("this Photo concept needs indexed %s video frames. Choose Index → Video → Frames", TextSearchModel().DisplayName)
	}
	if !available && q.Scope != "all" && q.Scope != "both" {
		return nil, errors.New("no indexed video moments for this model yet. Choose Index videos in the context palette first")
	}
	if q.appearanceReference() {
		if everything {
			q.motionHits = clips
			return frames, nil
		}
		if len(frames) > 0 && len(clips) > 0 {
			return q.mergeImageMatches(ctx, db, q.FrameModel, q.frameQuery, nil, frames, clips, q.Limit)
		}
	}
	required := q.learned != nil && len(q.learned.required) > 0 || q.photo != nil && len(q.photo.required) > 0
	visual := q.falloff.fuseMatches(frames, clips, q.Limit, required)
	return q.falloff.fuseMatches(visual, cues, q.Limit, required), nil
}
