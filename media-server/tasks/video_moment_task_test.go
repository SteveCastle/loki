package tasks

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/base64"
	"errors"
	"image/jpeg"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/platform"
)

func TestVideoEmbedOptions(t *testing.T) {
	if _, ok := GetTask("video-embed"); !ok {
		t.Fatal("video-embed not registered")
	}
	for _, tt := range []struct {
		args []string
		n    int
	}{
		{nil, 2},
		{[]string{"--mode=everything"}, 2},
		{[]string{"--mode=everything", "--clear"}, 0},
		{[]string{"--mode=motion", "--window=8"}, 1},
		{[]string{"--mode", "frames", "--model=dinov2-base", "--fps=0.5"}, 1},
		{[]string{"--mode=unknown"}, 0},
		{[]string{"--model=unknown"}, 0},
		{[]string{"--fps=-1"}, 0},
		{[]string{"--window=3"}, 0},
	} {
		opts := ParseOptions(&jobqueue.Job{Arguments: tt.args}, videoEmbedOptions)
		got, err := videoTracks(opts)
		if len(got) != tt.n || (err != nil) != (tt.n == 0) {
			t.Errorf("%v: tracks=%d err=%v", tt.args, len(got), err)
		}
	}
}

func TestVideoMomentWindow(t *testing.T) {
	if MomentWindow(nil) != nil {
		t.Fatal("empty sequence")
	}
	for _, n := range []int{1, 4, 16, 32} {
		src := make([][]byte, n)
		for i := range src {
			src[i] = []byte{byte(i)}
		}
		out := MomentWindow(src)
		if len(out) != 16 || out[0][0] != 0 || int(out[15][0]) != n-1 {
			t.Fatalf("incorrect resampling of %d inputs: %v", n, out)
		}
		for i := 1; i < len(out); i++ {
			if out[i][0] < out[i-1][0] {
				t.Fatalf("reversed order %v", out)
			}
		}
	}
}

func TestVideoMotionOverlap(t *testing.T) {
	for _, tt := range []struct {
		end  int64
		want [][2]int64
	}{
		{300, [][2]int64{{0, 300}}},
		{4000, [][2]int64{{0, 4000}}},
		{5100, [][2]int64{{0, 4000}, {2000, 5100}}},
		{8000, [][2]int64{{0, 4000}, {2000, 6000}, {4000, 8000}}},
	} {
		var got [][2]int64
		b := motionBuffer{width: 4000, emit: func(a, b int64, frames [][]byte) error {
			if len(frames) > 16 || len(frames) == 0 || int64(frames[0][0])*250 != a {
				t.Fatalf("wrong frames for %d: %v", a, frames)
			}
			got = append(got, [2]int64{a, b})
			return nil
		}}
		for i := int64(0); i < tt.end; i += 250 {
			if err := b.add(i, []byte{byte(i / 250)}); err != nil {
				t.Fatal(err)
			}
		}
		if err := b.finish(tt.end); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%d: got %v want %v", tt.end, got, tt.want)
		}
	}
}

func makeMomentTestVideo(t *testing.T) (string, string) {
	t.Helper()
	ffmpeg, err := filepath.Abs(filepath.Join("..", "bin", "ffmpeg"+platform.BinaryExtension()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = os.Stat(ffmpeg); err != nil {
		t.Skip("requires bundled ffmpeg")
	}
	path := filepath.Join(t.TempDir(), "test video.mp4")
	cmd := exec.CommandContext(t.Context(), ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=3:rate=10:size=64x32",
		"-vf", "select='eq(n,0)+eq(n,2)+eq(n,7)+eq(n,12)+eq(n,18)+eq(n,23)'", "-fps_mode", "vfr", "-c:v", "mpeg4", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("create video: %v %s", err, out)
	}
	return ffmpeg, path
}

func TestDecodeMomentVFR(t *testing.T) {
	ffmpeg, path := makeMomentTestVideo(t)
	for _, tt := range []struct {
		start, length int64
		rate          float64
		want          []int64
	}{
		{0, 0, 0, []int64{0, 200, 700, 1200, 1800, 2300}},
		{0, 0, 1, []int64{0, 1200, 2300}},
		{600, 1000, 0, []int64{700, 1200}},
	} {
		var got []int64
		err := decodeMomentStream(t.Context(), ffmpeg, path, tt.start, tt.length, tt.rate, false, func(ms int64, data []byte) error {
			_, err := jpeg.Decode(bytes.NewReader(data))
			got = append(got, ms)
			return err
		})
		if err != nil || !slices.Equal(got, tt.want) {
			t.Errorf("%+v: got %v %v", tt, got, err)
		}
	}
	errStop := errors.New("enough")
	err := decodeMomentStream(t.Context(), ffmpeg, path, 0, 0, 0, false, func(int64, []byte) error { return errStop })
	if !errors.Is(err, errStop) {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	err = decodeMomentStream(ctx, ffmpeg, path, 0, 0, 0, false, func(int64, []byte) error { cancel(); return nil })
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestVideoEmbedCutBetweenSamples(t *testing.T) {
	ffmpeg, err := filepath.Abs(filepath.Join("..", "bin", "ffmpeg"+platform.BinaryExtension()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = os.Stat(ffmpeg); err != nil {
		t.Skip("requires bundled ffmpeg")
	}
	path := filepath.Join(t.TempDir(), "cut.mp4")
	cmd := exec.CommandContext(t.Context(), ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:duration=1.5:rate=10:size=64x32",
		"-vf", "drawbox=color=white:t=fill:enable='gte(t,0.4)'", "-c:v", "mpeg4", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("create video: %v %s", err, out)
	}
	var times []int64
	err = decodeMomentStream(t.Context(), ffmpeg, path, 0, 0, 1, true, func(ms int64, _ []byte) error {
		times = append(times, ms)
		return nil
	})
	if err != nil || !slices.Equal(times, []int64{0, 400, 1000}) {
		t.Fatalf("cuts: %v %v", times, err)
	}
}

func newMomentTestDB(t *testing.T) *sql.DB {
	t.Helper()
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	db.SetMaxOpenConns(1)
	t.Cleanup(func() { db.Close() })
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	return db
}

func TestVideoEmbedSelection(t *testing.T) {
	db := newMomentTestDB(t)
	ctx := t.Context()
	dir := t.TempDir()
	a, b, c := filepath.Join(dir, "first.mp4"), filepath.Join(dir, "other.mp4"), filepath.Join(dir, "first.jpg")
	for _, p := range []string{a, b, c} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES (?)", p); err != nil {
			t.Fatal(err)
		}
		id, _, _, err := media.BeginMomentIndex(ctx, db, p, DefaultEmbedModelID, 1, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := media.SaveMoments(ctx, db, id, []media.Moment{{StartMS: 0, Vector: []float32{1}}}, true); err != nil {
			t.Fatal(err)
		}
	}
	// No files on disk. The first task must skip previously completed tracks,
	// non-video inputs and duplicates without loading any models.
	q, j := newItemOpsJob(t, db, "video-embed", []string{"--mode=frames"}, a+"\n"+a+"\n"+c)
	if err := videoEmbedTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	if job := q.GetJob(j.ID); job.ProgressTotal != 1 || job.ProgressDone != 1 {
		t.Fatal("expected one video")
	}
	q.Close()
	query := base64.StdEncoding.EncodeToString([]byte(`path:"*first.*"`))
	q, j = newItemOpsJob(t, db, "video-embed", []string{"--query64=" + query, "--clear", "--mode=frames"}, "")
	defer q.Close()
	if err := videoEmbedTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{a, b, c} {
		var n int
		if err := db.QueryRow("SELECT COUNT(*) FROM video_index_state WHERE media_path=?", p).Scan(&n); err != nil {
			t.Fatal(err)
		}
		if (n == 0) != (p == a) {
			t.Errorf("%s: expected only matching video cleared", p)
		}
	}
}

func TestEverythingTaskSelection(t *testing.T) {
	db := newMomentTestDB(t)
	dir := t.TempDir()
	image := filepath.Join(dir, "chosen.jpg")
	for _, name := range []string{"chosen.jpg", "chosen.mp3", "another.mp4", "another.jpg"} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES (?)", filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	v := make([]float32, EmbedDim)
	v[0] = 1
	if err := media.UpsertEmbedding(db, image, "dinov2-base", v, 0); err != nil {
		t.Fatal(err)
	}
	query := "--query64=" + base64.StdEncoding.EncodeToString([]byte(`path:"*chosen.*"`))
	q, j := newItemOpsJob(t, db, "video-embed", []string{"--mode=everything", "--model=dinov2-base"}, query)
	defer q.Close()
	if err := videoEmbedTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	if job := q.GetJob(j.ID); job.ProgressTotal != 1 || job.ProgressDone != 1 {
		t.Fatal("expected only the matching photo")
	}
	if ok, err := media.HasEmbedding(db, image, "dinov2-base"); err != nil || !ok {
		t.Fatal("lost photo embedding")
	}
}

// Opt in with LOWKEY_MOMENT_SMOKE=1 and compile the test binary next to
// media-server/bin. Use installed encoders but never open a real library.
func TestVideoEmbedInstalled(t *testing.T) {
	if os.Getenv("LOWKEY_MOMENT_SMOKE") != "1" {
		t.Skip("requires installed models")
	}
	prev := appconfig.Get()
	t.Cleanup(func() { appconfig.Set(prev) })
	appconfig.Set(appconfig.Config{OnnxFileTimeoutSeconds: 120})
	ctx := t.Context()
	db := newMomentTestDB(t)
	ffmpeg := deps.MustBundled("ffmpeg")
	path := filepath.Join(t.TempDir(), "moving pattern.mp4")
	cmd := exec.CommandContext(ctx, ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=6:rate=10:size=448x320", "-c:v", "mpeg4", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("create source: %v %s", err, out)
	}
	photo := filepath.Join(filepath.Dir(path), "still.jpg")
	if err := runFFmpegSingleFrame(ctx, path, photo, 1); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+".vtt", []byte(testMomentVTT), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec("INSERT INTO media(path) VALUES (?), (?), (?)", path, photo, filepath.Join(filepath.Dir(path), "other.jpg")); err != nil {
		t.Fatal(err)
	}
	q, j := newItemOpsJob(t, db, "video-embed", []string{"--mode=everything"}, path+"\n"+photo+"\n"+path)
	defer q.Close()
	if err := videoEmbedTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	rows, err := media.LoadAllEmbeddings(db, DefaultEmbedModelID)
	if err != nil || len(rows) != 2 {
		t.Fatalf("ordinary search: %d rows, %v", len(rows), err)
	}
	if ok, err := media.TranscriptIndexed(ctx, db, path, testMomentVTT); err != nil || !ok {
		t.Fatalf("speech index: %v %v", ok, err)
	}
	for model, want := range map[string]int{DefaultEmbedModelID: 6, MomentMotionModel: 2} {
		var n int
		if err := db.QueryRow("SELECT samples FROM video_index_state WHERE model=? AND complete=1", model).Scan(&n); err != nil || n != want {
			t.Fatalf("expected %d samples for %s, got %d: %v", want, model, n, err)
		}
	}
	pos := 1.2
	for _, scope := range []string{"frames", "motion", "both"} {
		query := MomentQuery{Scope: scope, Terms: []QueryTerm{{Kind: "path", Value: path, Weight: 1}}, Time: &pos, Limit: 10, Refine: true}
		if scope == "both" {
			query.Terms = []QueryTerm{{Kind: "text", Value: "colorful moving pattern", Weight: 1}}
			query.Time = nil
		}
		hits, err := SearchMoments(ctx, db, query)
		if err != nil || len(hits) == 0 || hits[0].Path != path || hits[0].TimeMS < 0 || hits[0].TimeMS >= 6000 {
			t.Fatalf("%s search: %v %v", scope, hits, err)
		}
	}
}
