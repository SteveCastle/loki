package tasks

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stevecastle/shrike/media"
)

const defaultFalloff motionFalloff = media.DefaultMotionFalloffSeconds * 1000

func fuseMoments(frames, clips []MomentHit, limit int) []MomentHit {
	return defaultFalloff.fuseMatches(frames, clips, limit, false)
}

func TestMotionPenaltyCurve(t *testing.T) {
	for seconds, want := range map[int64]float64{2: .366, 4: .528, 8: .856, 10: .941, 12: .980, 14: .994, 18: 1, 30: 1} {
		got := defaultFalloff.motionRank(1, seconds*1000)
		if math.Abs(float64(got)-want) > .001 || (seconds >= 18 && got != 1) {
			t.Fatalf("at %ds got %f, want %f", seconds, got, want)
		}
	}
	if defaultFalloff.motionRank(-.2, 2000) >= -.2 {
		t.Fatal("a negative similarity was promoted")
	}
}

func TestMotionDiversity(t *testing.T) {
	clip := func(path string, ms int64, score float32) MomentHit {
		return MomentHit{Path: path, TimeMS: ms, Score: score, ConceptMode: "video"}
	}
	// The middle candidate lies between two stronger picks. Use its
	// nearest neighbor only, even when it is reconsidered multiple times.
	hits := []MomentHit{
		clip("a", 6000, .99), clip("a", 8000, .97), clip("a", 0, 1),
		clip("a", 1999, .999), clip("b", 6000, .91), clip("a", 30000, .90),
	}
	out := defaultFalloff.rankMoments(hits, len(hits))
	if len(out) != 5 || out[0].TimeMS != 0 || out[1].Path != "b" || out[2].TimeMS != 30000 || out[3].TimeMS != 8000 || out[4].TimeMS != 6000 {
		t.Fatal(out)
	}
	if out[4].Score != defaultFalloff.motionRank(.99, 2000) || out[4].SimilarityScore == nil || *out[4].SimilarityScore != .99 || out[2].Score != .90 || out[1].Score != .91 {
		t.Fatal("penalties compounded, crossed paths or changed similarity", out)
	}
	restoreMotionScores(out)
	again := defaultFalloff.rankMoments(out, len(out))
	if again[4].Score != defaultFalloff.motionRank(.99, 2000) || again[4].TimeMS != 6000 {
		t.Fatal("refinement applied suppression twice", again)
	}
}

func TestMotionDiversityBeforeLimit(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(dir, "config.json"))
	models := filepath.Join(dir, "video-concepts")
	if err := os.Mkdir(models, 0700); err != nil {
		t.Fatal(err)
	}
	publishTestConcept(t, models, "run", "run", 0)
	ctx, db := t.Context(), newMomentTestDB(t)
	if _, err := db.Exec("INSERT INTO media(path) VALUES ('a.mp4')"); err != nil {
		t.Fatal(err)
	}
	id, _, _, err := media.BeginMomentIndex(ctx, db, "a.mp4", MomentMotionModel, 0, 4000, false)
	if err != nil {
		t.Fatal(err)
	}
	var samples []media.Moment
	for _, s := range []struct {
		ms   int64
		x, y float32
	}{
		{0, 1, 0}, {2000, -1, 0}, {4000, .96, .28}, {30000, .8, .6},
	} {
		v := make([]float32, 1024)
		v[0], v[1] = s.x, s.y
		samples = append(samples, media.Moment{StartMS: s.ms, EndMS: s.ms + 4000, Vector: v})
	}
	if err := media.SaveMoments(ctx, db, id, samples, true); err != nil {
		t.Fatal(err)
	}
	for _, scope := range []string{"motion", "all", "everything"} {
		q := MomentQuery{Scope: scope, Limit: 2, Terms: []QueryTerm{{Kind: "text", Value: "run", Weight: 1}}}
		hits, err := SearchMoments(ctx, db, q)
		if err != nil || len(hits) != 2 || hits[0].TimeMS != 2000 || hits[1].TimeMS != 32000 {
			t.Fatal(scope, hits, err)
		}
		q.Limit = 3
		hits, err = SearchMoments(ctx, db, q)
		if err != nil || len(hits) != 3 {
			t.Fatal(scope, hits, err)
		}
		h := hits[2]
		if h.MatchStartMS != 4000 || h.MatchEndMS != 8000 || h.SimilarityScore == nil || *h.SimilarityScore != h.ConceptScore || h.ConceptScore <= hits[1].ConceptScore || h.Score >= hits[1].Score {
			t.Fatal("lost original classifier evidence", hits)
		}
	}
	q := MomentQuery{Scope: "motion", Limit: 2, Terms: []QueryTerm{{Kind: "text", Value: "run", Weight: 1}}}
	for _, check := range []struct {
		width  int
		second int64
	}{{0, 6000}, {4, 6000}, {23, 32000}} {
		if err := media.SetMotionFalloffSeconds(db, check.width); err != nil {
			t.Fatal(err)
		}
		hits, err := SearchMoments(ctx, db, q)
		if err != nil || len(hits) != 2 || hits[1].TimeMS != check.second {
			t.Fatal(check, hits, err)
		}
	}
}

func TestMotionDiversityFusion(t *testing.T) {
	clips := []MomentHit{{Path: "a", TimeMS: 2000, EndMS: 4000, ConceptMode: "video", Score: .98}}
	frames := []MomentHit{
		{Path: "a", TimeMS: 2100, StartMS: 2100, EndMS: 2100, Score: .97},
		{Path: "a", TimeMS: 6100, StartMS: 6100, EndMS: 6100, Score: .96},
		{Path: "b", TimeMS: 2100, StartMS: 2100, EndMS: 2100, Score: .95},
	}
	plain := defaultFalloff.rankMoments(append([]MomentHit(nil), frames...), 2)
	if plain[1].Path != "a" || plain[1].Score != .96 {
		t.Fatal("frame-only ranking changed", plain)
	}
	fused := fuseMoments(frames, clips, 3)
	if len(fused) != 3 || fused[0].TimeMS != 2100 || fused[1].Path != "b" || fused[2].TimeMS != 6100 || fused[2].SimilarityScore == nil || *fused[2].SimilarityScore != .96 {
		t.Fatal(fused)
	}
}
