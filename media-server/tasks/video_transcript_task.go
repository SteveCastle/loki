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
	q                                                        *jobqueue.Queue
	jobID                                                    string
	embed                                                    func(context.Context, string) ([]media.TranscriptMoment, error)
	generate                                                 func(context.Context, string) (string, error) // nil unless explicitly requested
	logf                                                     func(string)
	generated, savedDB, savedVTT, sidecarFailures, conflicts int
}

// Electron edits sidecars in place. Follow the viewer's candidate order so
// edits supersede an older copy of the Whisper output in media.transcript.
func transcriptSource(ctx context.Context, path, stored string) (text string, exists, fromSidecar bool, err error) {
	exists = strings.TrimSpace(stored) != ""
	// S3 transcription stores the artifact in the database. Don't issue
	// multiple network requests for every existing timed database transcript.
	remote := strings.HasPrefix(path, "s3://")
	if remote && len(parseTranscript(stored)) > 0 {
		return stored, true, false, nil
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
			// A VTT exported from a legacy SRT database row is equivalent.
			// Keep the original digest so the next run can reuse its vectors.
			if stored != sidecar && stored != "" && sidecarVTT(stored) == sidecar {
				return stored, true, true, nil
			}
			return sidecar, true, true, nil
		}
	}
	if len(parseTranscript(stored)) > 0 {
		return stored, true, false, nil
	}
	// An inaccessible source isn't a missing source. Don't transcribe or
	// clear a previously valid index when a drive is temporarily offline.
	return "", exists, false, readErr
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
	text, exists, fromSidecar, err := transcriptSource(ctx, path, stored)
	changed := false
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
		// A subtitle editor may have saved a file while Whisper was running.
		if _, exists, _, err := transcriptSource(ctx, path, stored); err != nil {
			return false, err
		} else if exists {
			return false, errors.New("captions changed during transcription, rerun indexing")
		}
		s.generated++
	}

	// Repair either missing copy before the digest check. A current vector
	// index says nothing about whether the viewer can open the transcript.
	if strings.TrimSpace(stored) == "" {
		if err := retryLocked(ctx, func() error {
			return media.StoreMissingTranscript(ctx, db, path, stored, text)
		}); err != nil {
			return false, err
		}
		s.savedDB++
		changed = true
		notifyProgress(ProgressTranscript, 1)
	} else if fromSidecar && stored != text {
		// Don't overwrite a separate annotation or edited DB transcript.
		s.conflicts++
	}
	if !fromSidecar && !strings.HasPrefix(path, "s3://") {
		written, err := writeNewVTT(path, text)
		if err != nil {
			s.sidecarFailures++
			s.logf(fmt.Sprintf("Transcript saved in the library. Could not create a VTT sidecar for %s: %v", path, err))
		} else if written {
			s.savedVTT++
			changed = true
		}
	}
	if changed {
		// Publish only after the sidecar is readable. An early invalidation
		// could otherwise cause a mounted transcript panel to cache null.
		broadcastMetadataUpdated(s.jobID, path, "transcript")
	}
	if !overwrite {
		indexed, err := media.TranscriptIndexed(ctx, db, path, text)
		if err != nil || indexed {
			return changed, err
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

// Preserve complete VTT verbatim. Older database imports can contain SubRip
// clocks. Convert just their timing lines, keeping cue text and original ends.
func sidecarVTT(text string) string {
	if strings.HasPrefix(strings.TrimPrefix(text, "\ufeff"), "WEBVTT") {
		return text
	}
	lines := strings.Split(strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n"), "\n")
	for i, line := range lines {
		start, end, ok := strings.Cut(line, "-->")
		if !ok {
			continue
		}
		fields := strings.Fields(end)
		if len(fields) == 0 {
			continue
		}
		lo, ok1 := cueMillis(strings.TrimSpace(start))
		hi, ok2 := cueMillis(fields[0])
		if !ok1 || !ok2 || hi <= lo {
			continue
		}
		clock := func(ms int64) string {
			return fmt.Sprintf("%02d:%02d:%02d.%03d", ms/3600000, ms/60000%60, ms/1000%60, ms%1000)
		}
		fields[0] = clock(hi)
		lines[i] = clock(lo) + " --> " + strings.Join(fields, " ")
	}
	return "WEBVTT\n\n" + strings.Join(lines, "\n")
}

func writeNewVTT(path, text string) (bool, error) {
	candidates := media.VttSidecarCandidates(path)
	for _, candidate := range candidates {
		if _, err := os.Lstat(candidate); err == nil {
			return false, fmt.Errorf("existing subtitle left untouched: %s", candidate)
		} else if !errors.Is(err, os.ErrNotExist) {
			return false, err
		}
	}
	dest := candidates[0]
	// A hard link publishes the complete file without overwriting a caption
	// created concurrently. Use exclusive creation on shares without links.
	content := sidecarVTT(text)
	write := func(f *os.File) error {
		_, writeErr := io.WriteString(f, content)
		return errors.Join(writeErr, f.Close())
	}
	if temp, err := os.CreateTemp(filepath.Dir(dest), ".lowkey-subtitles-*"); err == nil {
		defer os.Remove(temp.Name())
		if err := write(temp); err != nil {
			return false, err
		}
		if err := os.Link(temp.Name(), dest); err == nil {
			return true, nil
		} else if errors.Is(err, os.ErrExist) {
			return false, err
		}
	}
	f, err := os.OpenFile(dest, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return false, err
	}
	if err := write(f); err != nil {
		_ = os.Remove(f.Name())
		return false, err
	}
	return true, nil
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
