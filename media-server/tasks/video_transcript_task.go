package tasks

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/platform"
	"github.com/stevecastle/shrike/transcribe"
)

type transcriptIndexer struct {
	q        *jobqueue.Queue
	jobID    string
	embed    func(context.Context, string) ([]media.TranscriptMoment, error)
	generate func(context.Context, string) (string, error) // nil unless explicitly requested
	logf     func(string)
}

// Electron edits sidecars in place. Follow the viewer's candidate order so
// edits supersede an older copy of the Whisper output in media.transcript.
func transcriptSource(ctx context.Context, path, stored string) (text string, exists bool, err error) {
	exists = strings.TrimSpace(stored) != ""
	// S3 transcription stores the artifact in the database. Don't issue
	// multiple network requests for every existing timed database transcript.
	remote := strings.HasPrefix(path, "s3://")
	if remote && len(parseTranscript(stored)) > 0 {
		return stored, true, nil
	}
	var readErr error
	for _, candidate := range media.VttSidecarCandidates(path) {
		sidecar, e := readTranscriptSidecar(ctx, candidate)
		if e != nil {
			readErr = e
			continue
		}
		if strings.TrimSpace(sidecar) == "" {
			continue
		}
		exists = true
		if len(parseTranscript(sidecar)) > 0 {
			return sidecar, true, nil
		}
	}
	if len(parseTranscript(stored)) > 0 {
		return stored, true, nil
	}
	// An inaccessible source isn't a missing source. Don't transcribe or
	// clear a previously valid index when a drive is temporarily offline.
	return "", exists, readErr
}

func readTranscriptSidecar(ctx context.Context, path string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	var r io.ReadCloser
	var err error
	if strings.HasPrefix(path, "s3://") {
		if storageReg == nil {
			return "", errors.New("no storage registry configured")
		}
		b := storageReg.BackendFor(path)
		if b == nil {
			return "", fmt.Errorf("no storage backend for %s", path)
		}
		ok, e := b.Exists(ctx, path)
		if e != nil || !ok {
			return "", e
		}
		r, err = b.Download(ctx, path)
	} else {
		st, e := os.Lstat(path)
		if errors.Is(e, os.ErrNotExist) {
			return "", nil
		}
		if e != nil {
			return "", e
		}
		if !st.Mode().IsRegular() {
			return "", fmt.Errorf("not a regular subtitle file: %s", path)
		}
		r, err = os.Open(path)
	}
	if err != nil {
		return "", err
	}
	defer r.Close()
	const maxVtt = 16 << 20
	data, err := io.ReadAll(io.LimitReader(r, maxVtt+1))
	if err != nil {
		return "", err
	}
	if len(data) > maxVtt {
		return "", fmt.Errorf("subtitle file larger than 16 MiB: %s", path)
	}
	return string(data), nil
}

func (s *transcriptIndexer) index(ctx context.Context, path string, overwrite, clearOnly bool) (bool, error) {
	db := s.q.Db
	clear := func() error {
		return retryLocked(ctx, func() error { return media.ClearTranscriptMoments(ctx, db, path) })
	}
	if clearOnly {
		return true, clear()
	}
	stored, err := media.ReadTranscriptSource(ctx, db, path)
	if errors.Is(err, sql.ErrNoRows) {
		s.logf("Skipped video outside the library: " + path)
		return false, nil
	}
	if err != nil {
		return false, err
	}
	text, exists, err := transcriptSource(ctx, path, stored)
	if err != nil {
		return false, err
	}
	if text == "" {
		if err := clear(); err != nil {
			return false, err
		}
		if exists {
			s.logf("Skipped transcript without usable timestamps, existing text preserved: " + path)
			return false, nil
		}
		if s.generate == nil {
			return false, nil
		}
		text, err = s.generate(ctx, path)
		if err != nil {
			return false, err
		}
		if len(parseTranscript(text)) == 0 {
			s.logf("No timestamped speech found: " + path)
			return false, nil
		}
		if err := s.storeGenerated(ctx, path, stored, text); err != nil {
			return false, err
		}
	}
	if !overwrite {
		indexed, err := media.TranscriptIndexed(ctx, db, path, text)
		if err != nil || indexed {
			return false, err
		}
	}
	cues, err := s.embed(ctx, text)
	if err != nil {
		return false, err
	}
	if len(cues) == 0 {
		return false, errors.New("no transcript embeddings returned")
	}
	err = retryLocked(ctx, func() error { return media.SaveTranscriptMoments(ctx, db, path, text, cues) })
	return err == nil, err
}

// Re-check missing captions after transcription so an edit made while the
// model was running wins. Persist generated captions even if embedding later
// fails. A retry will index the saved transcript without transcribing again.
func (s *transcriptIndexer) storeGenerated(ctx context.Context, path, previous, text string) error {
	_, exists, err := transcriptSource(ctx, path, previous)
	if err != nil {
		return err
	}
	if exists {
		return errors.New("captions changed during transcription, rerun indexing")
	}
	err = retryLocked(ctx, func() error {
		result, e := s.q.Db.ExecContext(ctx, "UPDATE media SET transcript=? WHERE path=? AND coalesce(transcript,'')=?", text, path, previous)
		if e != nil {
			return e
		}
		n, e := result.RowsAffected()
		if e != nil {
			return e
		}
		if n != 1 {
			return errors.New("media or transcript changed during transcription, rerun indexing")
		}
		return nil
	})
	if err != nil {
		return err
	}
	notifyProgress(ProgressTranscript, 1)
	broadcastMetadataUpdated(s.jobID, path, "transcript")
	if !strings.HasPrefix(path, "s3://") {
		if err := writeNewVTT(path, text); err != nil {
			s.logf(fmt.Sprintf("Transcript saved in the library. Could not create a VTT sidecar for %s: %v", path, err))
		}
	}
	return nil
}

func writeNewVTT(path, text string) error {
	candidates := media.VttSidecarCandidates(path)
	for _, candidate := range candidates {
		if _, err := os.Lstat(candidate); err == nil {
			return nil
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	f, err := os.OpenFile(candidates[0], os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	_, writeErr := io.WriteString(f, text)
	if err := errors.Join(writeErr, f.Close()); err != nil {
		_ = os.Remove(f.Name())
		return err
	}
	return nil
}

// Whisper writes a VTT beside its input. Give it a private audio file so it
// cannot overwrite an existing subtitle or pick up a stale artifact. Keep
// initial silence for videos whose audio stream starts after the first frame.
func (s *transcriptIndexer) generateLocal(ctx context.Context, path string) (string, error) {
	source, cleanup, err := localizeItem(ctx, path)
	if err != nil {
		return "", err
	}
	defer cleanup()
	dir, err := os.MkdirTemp("", "lowkey-video-transcript-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)
	audio := filepath.Join(dir, "speech.flac")
	provider, req, err := transcribe.FromConfig(audio, func(line string) { s.logf("[transcribe] " + line) })
	if err != nil {
		return "", err
	}
	if provider.ID() != "whisper-cli" {
		return "", errors.New("video embedding requires local Faster-Whisper for missing speech")
	}
	ffmpeg := deps.BundledOrEmpty("ffmpeg")
	ffprobe := deps.BundledOrEmpty("ffprobe")
	if ffmpeg == "" || ffprobe == "" {
		return "", errors.New("transcription requires bundled FFmpeg and FFprobe")
	}
	probe := exec.CommandContext(ctx, ffprobe, "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", localMediaFormats,
		"-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", source)
	platform.HideSubprocessWindow(probe)
	info, err := probe.Output()
	if err != nil {
		return "", fmt.Errorf("check for speech audio: %w", err)
	}
	if strings.TrimSpace(string(info)) == "" {
		return "", nil
	}
	if inst, ok := provider.(transcribe.Installable); ok {
		if err := EnsureModels(ctx, s.logf, inst.MissingDeps()...); err != nil {
			return "", err
		}
	}
	if err := provider.Available(); err != nil {
		return "", err
	}
	cmd := exec.CommandContext(ctx, ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", localMediaFormats,
		"-i", source, "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-c:a", "flac", audio)
	platform.HideSubprocessWindow(cmd)
	platform.SetBackgroundPriority(cmd)
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("extract speech audio: %w", err)
	}
	res, err := provider.Transcribe(ctx, req)
	if err != nil {
		return "", err
	}
	return res.Text, nil
}
