package tasks

import (
	"context"
	"encoding/base64"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/transcribe"
)

const testMomentVTT = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHello\n"

func testTranscriptIndex(t *testing.T) (*transcriptIndexer, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "movie.mp4")
	db := newMomentTestDB(t)
	if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", path); err != nil {
		t.Fatal(err)
	}
	return &transcriptIndexer{
		q:    &jobqueue.Queue{Db: db},
		logf: func(msg string) { t.Log(msg) },
		embed: func(_ context.Context, text string) ([]media.TranscriptMoment, error) {
			parsed := parseTranscript(text)
			for i := range parsed {
				parsed[i].Vector = []float32{1, 0}
			}
			return parsed, nil
		},
	}, path
}

func TestVideoTranscriptSourceEdits(t *testing.T) {
	s, path := testTranscriptIndex(t)
	db := s.q.Db
	ctx := t.Context()
	s.generate = func(context.Context, string) (string, error) { t.Fatal("unexpected transcription"); return "", nil }
	setDB := func(text string) {
		t.Helper()
		if _, err := db.Exec("UPDATE media SET transcript=? WHERE path=?", text, path); err != nil {
			t.Fatal(err)
		}
	}
	index := func(want string, rebuild, changed bool) {
		t.Helper()
		wrote, err := s.index(ctx, path, rebuild, false)
		if err != nil || wrote != changed {
			t.Fatalf("changed=%t err=%v", wrote, err)
		}
		if ok, err := media.TranscriptIndexed(ctx, db, path, want); err != nil || !ok {
			t.Fatalf("wrong content: %v", err)
		}
	}
	setDB(testMomentVTT)
	index(testMomentVTT, false, true)
	index(testMomentVTT, false, false)
	index(testMomentVTT, true, true)
	candidates := media.VttSidecarCandidates(path)
	write := func(file, text string) {
		if err := os.WriteFile(file, []byte(text), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write(candidates[0], "bad timestamps")
	index(testMomentVTT, false, false)
	other := strings.ReplaceAll(testMomentVTT, "Hello", "Edited")
	write(candidates[1], other)
	index(other, false, true)
	write(candidates[0], testMomentVTT)
	index(testMomentVTT, false, true)
	setDB("preserve this metadata")
	index(testMomentVTT, false, true)
	write(candidates[0], "invalid")
	if err := os.Remove(candidates[1]); err != nil {
		t.Fatal(err)
	}
	if changed, err := s.index(ctx, path, true, false); err != nil || changed {
		t.Fatalf("invalid source: %v %v", changed, err)
	}
	if ok, err := media.TranscriptIndexed(ctx, db, path, testMomentVTT); err != nil || ok {
		t.Fatalf("stale source: %v %v", ok, err)
	}
	if got, err := media.ReadTranscriptSource(ctx, db, path); err != nil || got != "preserve this metadata" {
		t.Fatalf("overwritten source: %q, %v", got, err)
	}
}

func TestVideoTranscriptGeneration(t *testing.T) {
	s, path := testTranscriptIndex(t)
	ctx := t.Context()
	if changed, err := s.index(ctx, path, true, false); changed || err != nil {
		t.Fatalf("generated without opt-in: %v %v", changed, err)
	}
	calls := 0
	s.generate = func(context.Context, string) (string, error) { calls++; return testMomentVTT, nil }
	for i := range 2 {
		if changed, err := s.index(ctx, path, false, false); err != nil || changed != (i == 0) {
			t.Fatalf("generated %d: %v %v", i, changed, err)
		}
	}
	if calls != 1 {
		t.Fatalf("transcribed %d times", calls)
	}
	if _, err := s.index(ctx, path, false, true); err != nil {
		t.Fatal(err)
	}
	if got, err := media.ReadTranscriptSource(ctx, s.q.Db, path); err != nil || got != testMomentVTT {
		t.Fatalf("stored VTT: %q %v", got, err)
	}
	file := media.VttSidecarCandidates(path)[0]
	if written, err := writeNewVTT(path, "unexpected replacement"); err == nil || written {
		t.Fatal("existing file must be preserved and reported")
	}
	if got, err := os.ReadFile(file); err != nil || string(got) != testMomentVTT {
		t.Fatalf("sidecar: %q %v", got, err)
	}
}

func TestVideoTranscriptPreserveConcurrentEdit(t *testing.T) {
	s, path := testTranscriptIndex(t)
	s.generate = func(context.Context, string) (string, error) {
		_, err := s.q.Db.Exec("UPDATE media SET transcript='edited' WHERE path=?", path)
		return testMomentVTT, err
	}
	if _, err := s.index(t.Context(), path, false, false); err == nil {
		t.Fatal("expected conflict")
	}
	if got, err := media.ReadTranscriptSource(t.Context(), s.q.Db, path); err != nil || got != "edited" {
		t.Fatalf("edit lost: %q %v", got, err)
	}
	if _, err := os.Stat(media.VttSidecarCandidates(path)[0]); !os.IsNotExist(err) {
		t.Fatalf("unexpected sidecar: %v", err)
	}
}

func TestVideoTranscriptTaskScope(t *testing.T) {
	if !slices.Contains(ResolveResources("video-embed", nil, ""), HostBucketLocalCompute) {
		t.Fatal("missing local compute limit")
	}
	db := newMomentTestDB(t)
	ctx := t.Context()
	dir := t.TempDir()
	paths := []string{filepath.Join(dir, "chosen.mp4"), filepath.Join(dir, "chosen.webm"), filepath.Join(dir, "chosen.jpg"), filepath.Join(dir, "other.mp4")}
	for _, p := range paths {
		if _, err := db.Exec("INSERT INTO media(path,transcript) VALUES (?,?)", p, testMomentVTT); err != nil {
			t.Fatal(err)
		}
		cues := parseTranscript(testMomentVTT)
		cues[0].Vector = []float32{1}
		if err := media.SaveTranscriptMoments(ctx, db, p, testMomentVTT, cues); err != nil {
			t.Fatal(err)
		}
	}
	query := "--query64=" + base64.StdEncoding.EncodeToString([]byte("path:\"*chosen.*\""))
	q, j := newItemOpsJob(t, db, "video-embed", []string{"--mode=transcript", "--clear"}, query)
	defer q.Close()
	if err := videoEmbedTask(j, q, nil); err != nil {
		t.Fatal(err)
	}
	if job := q.GetJob(j.ID); job.ProgressTotal != 2 || job.ProgressDone != 2 {
		t.Fatal("expected two matching videos")
	}
	for i, p := range paths {
		if ok, err := media.TranscriptIndexed(ctx, db, p, testMomentVTT); err != nil || ok != (i >= 2) {
			t.Fatalf("wrong scope: %s %v %v", p, ok, err)
		}
	}
}

func TestVideoTranscriptModes(t *testing.T) {
	for _, mode := range []string{"transcript", "all", "both"} {
		opts := ParseOptions(&jobqueue.Job{Arguments: []string{"--mode=" + mode}}, videoEmbedOptions)
		tracks, err := videoTracks(opts)
		if err != nil || (len(tracks) == 0) != (mode == "transcript") || optBool(opts, "generate-missing") {
			t.Fatalf("%s mode: %d visual tracks, %v", mode, len(tracks), err)
		}
	}
}

// Opt in with a short spoken WAV and an already-installed local Whisper
// executable and large-v3-turbo model. The temporary test library and video
// are private, and the supplied audio file is only read.
func TestVideoTranscriptWhisperInstalled(t *testing.T) {
	wav := os.Getenv("LOWKEY_MOMENT_WHISPER_WAV")
	if wav == "" {
		t.Skip("requires a speech fixture and installed Whisper")
	}
	prev := appconfig.Get()
	t.Cleanup(func() { appconfig.Set(prev) })
	appconfig.Set(appconfig.Config{TranscriptionModel: "large-v3-turbo", TranscriptionLanguage: "en"})
	t.Setenv("HF_HUB_OFFLINE", "1")
	provider, err := transcribe.Active()
	if err != nil {
		t.Fatal(err)
	}
	if err := provider.Available(); err != nil {
		t.Fatal(err)
	}
	s, path := testTranscriptIndex(t)
	ctx := t.Context()
	cmd := exec.CommandContext(ctx, deps.MustBundled("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=12:rate=10:size=64x32", "-i", wav, "-c:v", "mpeg4", "-c:a", "aac", "-shortest", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("create input: %v %s", err, out)
	}
	s.generate = s.generateLocal
	if changed, err := s.index(ctx, path, false, false); err != nil || !changed {
		t.Fatalf("generate and index: %v %v", changed, err)
	}
	dbText, err := media.ReadTranscriptSource(ctx, s.q.Db, path)
	if err != nil || len(parseTranscript(dbText)) == 0 {
		t.Fatalf("stored VTT empty: %v", err)
	}
	sideText, err := os.ReadFile(media.VttSidecarCandidates(path)[0])
	if err != nil || string(sideText) != dbText {
		t.Fatalf("VTT sidecar mismatch: %v", err)
	}
}

func TestVideoTranscriptRepairExistingIndex(t *testing.T) {
	for _, missing := range []string{"library", "sidecar"} {
		t.Run(missing, func(t *testing.T) {
			s, path := testTranscriptIndex(t)
			ctx := t.Context()
			db := s.q.Db
			side := media.VttSidecarCandidates(path)
			sideIdx := 0
			if missing == "library" {
				sideIdx = 1
				if err := os.WriteFile(side[sideIdx], []byte(testMomentVTT), 0600); err != nil {
					t.Fatal(err)
				}
			} else if _, err := db.Exec("UPDATE media SET transcript=? WHERE path=?", testMomentVTT, path); err != nil {
				t.Fatal(err)
			}
			cues := parseTranscript(testMomentVTT)
			cues[0].Vector = []float32{1, 0}
			if err := media.SaveTranscriptMoments(ctx, db, path, testMomentVTT, cues); err != nil {
				t.Fatal(err)
			}
			s.embed = func(context.Context, string) ([]media.TranscriptMoment, error) {
				t.Fatal("unexpected re-embedding")
				return nil, nil
			}
			for i := 0; i < 2; i++ {
				if changed, err := s.index(ctx, path, false, false); err != nil || changed != (i == 0) {
					t.Fatalf("repair %d: changed %v, %v", i, changed, err)
				}
			}
			if stored, err := media.ReadTranscriptSource(ctx, db, path); err != nil || stored != testMomentVTT {
				t.Fatalf("library: %q %v", stored, err)
			}
			if missing == "library" {
				if _, err := os.Stat(side[0]); !os.IsNotExist(err) {
					t.Fatal("created a duplicate sidecar")
				}
				if s.savedDB != 1 || s.savedVTT != 0 {
					t.Fatal("bad import counts")
				}
			} else if s.savedVTT != 1 || s.savedDB != 0 {
				t.Fatal("bad export counts")
			}
			if data, err := os.ReadFile(side[sideIdx]); err != nil || string(data) != testMomentVTT {
				t.Fatalf("sidecar %q %v", data, err)
			}
		})
	}
}

func TestVideoTranscriptSavedBeforeEmbeddingFailure(t *testing.T) {
	s, path := testTranscriptIndex(t)
	ctx := t.Context()
	s.generate = func(context.Context, string) (string, error) { return testMomentVTT, nil }
	s.embed = func(context.Context, string) ([]media.TranscriptMoment, error) { return nil, os.ErrInvalid }
	if _, err := s.index(ctx, path, false, false); err == nil {
		t.Fatal("expected embedding failure")
	}
	if s.generated != 1 || s.savedDB != 1 || s.savedVTT != 1 {
		t.Fatal("transcript was not saved")
	}
	if got, err := media.ReadTranscriptSource(ctx, s.q.Db, path); err != nil || got != testMomentVTT {
		t.Fatal("database copy missing")
	}
	if data, err := os.ReadFile(media.VttSidecarCandidates(path)[0]); err != nil || string(data) != testMomentVTT {
		t.Fatal("sidecar copy missing")
	}
}

func TestVideoTranscriptSidecarClockConversion(t *testing.T) {
	input := "1\r\n00:00:01,100 --> 00:02:05,200\r\nHello, 123\r\n"
	want := "WEBVTT\n\n1\n00:00:01.100 --> 00:02:05.200\nHello, 123\n"
	if got := sidecarVTT(input); got != want {
		t.Fatalf("VTT was %q", got)
	}
}
