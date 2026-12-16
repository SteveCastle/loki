package tasks

// ops_metadata.go — the former "metadata" task's subtasks, each broken out as
// a standalone ItemOp: describe, transcribe, hash, dimensions. Each runs as
// its own task and can be combined with any other op into a single per-file
// pass (see the "process" task and runItemOps).

import (
	"context"
	"fmt"
	"os"
	"strings"

	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/mediaext"
	"github.com/stevecastle/shrike/transcribe"
)

// The per-item ops classify their inputs by extension; the lists live in
// mediaext so they cannot drift from the ingest, query and thumbnail sides.
var (
	imageExts = mediaext.ImageExts()
	videoExts = mediaext.VideoExts()
	audioExts = mediaext.AudioExts()
)

// registerBuiltinItemOps installs the built-in per-item operations. Called at
// the top of the registry init so task registration can reference the ops.
func registerBuiltinItemOps() {
	RegisterItemOp(ItemOp{
		ID:   "describe",
		Name: "Description (LLM Vision)",
		Options: []TaskOption{
			{Name: "model", Label: "Text Model", Type: "string", Description: "Override the configured text model (a GGUF path, Hugging Face publisher/repo, or model name)"},
			{Name: "prompt", Label: "Custom Prompt", Type: "string", Description: "Override the configured describe prompt for this run"},
		},
		// enough items in flight for loki-scribe's batches (see scribe.go)
		Concurrency: scribeConcurrency,
		Applies:     extAppliesFn(append(append([]string{}, imageExts...), videoExts...)...),
		Prepare:     prepareDescribeOp,
	})

	registerTextCaptureItemOp()

	RegisterItemOp(ItemOp{
		ID:      "transcribe",
		Name:    "Transcript",
		Applies: extAppliesFn(append(append([]string{}, videoExts...), audioExts...)...),
		Prepare: prepareTranscribeOp,
	})

	RegisterItemOp(ItemOp{
		ID:          "hash",
		Name:        "Hash + Size",
		Concurrency: func() int { return 4 },
		Prepare:     prepareHashOp,
	})

	RegisterItemOp(ItemOp{
		ID:          "dimensions",
		Name:        "Dimensions",
		Concurrency: func() int { return 4 },
		Applies:     extAppliesFn(append(append([]string{}, imageExts...), videoExts...)...),
		Prepare:     prepareDimensionsOp,
	})

	RegisterItemOp(ItemOp{
		ID:          "mtime",
		Name:        "Modified Time",
		Concurrency: func() int { return 8 },
		Prepare:     prepareMtimeOp,
	})

	registerEmbedItemOp()
	registerAutotagItemOp()
	registerFacesItemOp()
}

func prepareDescribeOp(run *ItemRun) (*ItemProcessor, error) {
	q, jobID := run.Queue, run.Job.ID
	model, _ := run.Opts["model"].(string)
	prompt, _ := run.Opts["prompt"].(string)
	db := q.Db

	return &ItemProcessor{
		SkipExisting: func(path string) (bool, error) { return hasExistingMetadata(db, path, "description") },
		Process: func(ctx context.Context, path, localPath string) (*ItemCommit, error) {
			description, err := describeFile(ctx, q, jobID, localPath, model, prompt)
			if err != nil {
				return nil, err
			}
			return &ItemCommit{
				Commit: func() error {
					if err := updateMediaMetadata(db, path, "description", description); err != nil {
						return err
					}
					notifyProgress(ProgressDescription, 1)
					return nil
				},
				Detail: "description generated",
			}, nil
		},
	}, nil
}

func prepareTranscribeOp(run *ItemRun) (*ItemProcessor, error) {
	q, jobID := run.Queue, run.Job.ID
	db := q.Db

	// A local engine that isn't installed yet is downloaded on first use
	// (logged to the job), then the run proceeds.
	if p, err := transcribe.Active(); err == nil {
		if inst, ok := p.(transcribe.Installable); ok {
			if err := EnsureModels(run.Job.Ctx, jobLogf(q, jobID), inst.MissingDeps()...); err != nil {
				return nil, err
			}
		}
	}

	return &ItemProcessor{
		SkipExisting: func(path string) (bool, error) { return hasExistingMetadata(db, path, "transcript") },
		Process: func(ctx context.Context, path, localPath string) (*ItemCommit, error) {
			transcript, err := generateTranscriptWithFasterWhisper(ctx, q, jobID, localPath)
			if err != nil {
				return nil, err
			}
			return &ItemCommit{
				Commit: func() error {
					if err := updateMediaMetadata(db, path, "transcript", transcript); err != nil {
						return err
					}
					notifyProgress(ProgressTranscript, 1)
					return nil
				},
				Detail: "transcript generated",
			}, nil
		},
	}, nil
}

func prepareHashOp(run *ItemRun) (*ItemProcessor, error) {
	const maxBytes = 3 * 1024 * 1024
	db := run.Queue.Db

	return &ItemProcessor{
		// The op writes hash AND size; a hash alone must not skip the item, or
		// rows whose size was never populated (older S3 ingests) stay 0 forever.
		SkipExisting: func(path string) (bool, error) { return hasExistingHashAndSize(db, path) },
		Process: func(ctx context.Context, path, localPath string) (*ItemCommit, error) {
			fi, err := os.Stat(localPath)
			if err != nil {
				return nil, fmt.Errorf("stat: %w", err)
			}
			file, err := os.Open(localPath)
			if err != nil {
				return nil, fmt.Errorf("open: %w", err)
			}
			hashVal, err := hashFirstNBytes(file, maxBytes)
			file.Close()
			if err != nil {
				return nil, fmt.Errorf("hash: %w", err)
			}
			size := fi.Size()
			return &ItemCommit{
				Commit: func() error {
					if _, err := db.Exec(`UPDATE media SET hash = ?, size = ? WHERE path = ?`, hashVal, size, path); err != nil {
						return err
					}
					// One UPDATE sets both columns, so both coverage counters advance.
					notifyProgress(ProgressHash, 1)
					notifyProgress(ProgressSize, 1)
					return nil
				},
				Detail: "hash generated",
			}, nil
		},
	}, nil
}

// prepareMtimeOp records each file's last-modified time into media.mtime. It
// applies to every media type (mtime is a property of any file) and needs no
// extension filter. The value comes from the filesystem (local) or the
// object store's LastModified (s3://) rather than a download, so it is cheap
// and accurate for remote libraries too.
func prepareMtimeOp(run *ItemRun) (*ItemProcessor, error) {
	db := run.Queue.Db
	return &ItemProcessor{
		SkipExisting: func(path string) (bool, error) { return hasExistingMtime(db, path) },
		Process: func(ctx context.Context, path, localPath string) (*ItemCommit, error) {
			mtimeMs, err := fileMtime(ctx, path, localPath)
			if err != nil {
				return nil, fmt.Errorf("stat mtime: %w", err)
			}
			if mtimeMs <= 0 {
				// Unknown mtime (a store that omits it) — nothing to store; leave
				// the row NULL so it isn't marked as done with a bogus zero.
				return nil, nil
			}
			return &ItemCommit{
				Commit: func() error {
					if _, err := db.Exec(`UPDATE media SET mtime = ? WHERE path = ?`, mtimeMs, path); err != nil {
						return err
					}
					notifyProgress(ProgressMtime, 1)
					return nil
				},
				Detail: "modified time recorded",
			}, nil
		},
	}, nil
}

// fileMtime returns a media path's last-modified time in ms since the epoch.
// Local files are stat'd directly; s3:// items use the backend's object
// metadata (HeadObject) so the true LastModified is recorded rather than the
// timestamp of a throwaway download.
func fileMtime(ctx context.Context, path, localPath string) (int64, error) {
	if !strings.HasPrefix(path, "s3://") {
		fi, err := os.Stat(path)
		if err != nil {
			return 0, err
		}
		return fi.ModTime().UnixMilli(), nil
	}
	if storageReg != nil {
		if b := storageReg.BackendFor(path); b != nil {
			mm, _, err := b.Stat(ctx, path)
			if err != nil {
				return 0, err
			}
			return int64(mm), nil
		}
	}
	fi, err := os.Stat(localPath)
	if err != nil {
		return 0, err
	}
	return fi.ModTime().UnixMilli(), nil
}

func prepareDimensionsOp(run *ItemRun) (*ItemProcessor, error) {
	db := run.Queue.Db
	isImage := extAppliesFn(imageExts...)

	return &ItemProcessor{
		SkipExisting: func(path string) (bool, error) { return hasExistingDimensions(db, path) },
		Process: func(ctx context.Context, path, localPath string) (*ItemCommit, error) {
			var width, height int
			var err error
			// Type by the LIBRARY path's extension; bytes from the local copy.
			if isImage(path) {
				width, height, err = getImageDimensions(localPath)
			} else {
				width, height, err = getVideoDimensionsFFProbe(localPath)
			}
			if err != nil {
				return nil, fmt.Errorf("get dimensions: %w", err)
			}
			return &ItemCommit{
				Commit: func() error {
					if _, err := db.Exec(`UPDATE media SET width = ?, height = ? WHERE path = ?`, width, height, path); err != nil {
						return err
					}
					// The swipe sampler caches an orientation class per path;
					// fresh dimensions may reclassify this item.
					media.InvalidateRandomSampleCache()
					notifyProgress(ProgressDimensions, 1)
					return nil
				},
				Detail: fmt.Sprintf("dimensions %dx%d", width, height),
			}, nil
		},
	}, nil
}
