package tasks

import (
	"context"
	"database/sql"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/mediaext"
)

// ingestLocalTask scans local directories for media files and adds them to the database
// This is the legacy entry point; prefer ingestLocalTaskWithOptions for new code.
func ingestLocalTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	return ingestLocalTaskWithOptions(j, q, mu, IngestOptions{})
}

// scannedFile is one media file emitted by the streaming scanner.
type scannedFile struct {
	path    string
	size    int64
	mtimeMs int64 // last-modified time, ms since the epoch; 0 = unknown
}

// scanState is shared between the walker goroutine and the ingest loop so
// heartbeats can report activity even through long stretches of directories
// that contain no media at all.
type scanState struct {
	entries atomic.Int64 // every directory entry visited
	dir     atomic.Value // string: directory currently being walked
}

func (s *scanState) currentDir() string {
	v, _ := s.dir.Load().(string)
	return v
}

// scanHeartbeatInterval paces the "still scanning" stdout lines and the
// time-based batch flush. Each stdout push rewrites the job row, so this must
// stay coarse.
const scanHeartbeatInterval = 2 * time.Second

// maxWalkWarnings caps per-entry skip warnings in stdout; the remainder is
// summarized in one line at the end of the scan.
const maxWalkWarnings = 20

// ingestLocalTaskWithOptions scans local directories for media files and adds
// them to the database. Discovery streams: files are inserted (in short
// batched transactions) while the walk is still running, the job progress bar
// grows as files are found, and heartbeat lines show scan activity even when
// no media has turned up yet. It supports optional follow-up tasks based on
// the provided IngestOptions.
func ingestLocalTaskWithOptions(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex, opts IngestOptions) error {
	ctx := j.Ctx

	var dirPath string
	recursive := opts.Recursive
	if j.Input != "" {
		dirPath = strings.TrimSpace(j.Input)
	} else {
		dirPath = "."
	}
	for _, arg := range j.Arguments {
		switch strings.ToLower(arg) {
		case "-r", "--recursive":
			recursive = true
		}
		if !strings.HasPrefix(arg, "-") && arg != "" {
			dirPath = arg
		}
	}

	if err := ensureMediaTableSchema(q.Db); err != nil {
		q.PushJobStdout(j.ID, fmt.Sprintf("Error setting up database schema: %v", err))
		q.ErrorJob(j.ID)
		return err
	}

	q.PushJobStdout(j.ID, fmt.Sprintf("Starting media file ingestion from: %s", dirPath))
	if recursive {
		q.PushJobStdout(j.ID, "Scanning recursively...")
	}

	// One query up front so each discovered file can be classified (and
	// inserted) the moment the walker finds it.
	existingPaths, err := getExistingMediaPaths(q.Db, dirPath)
	if err != nil {
		q.PushJobStdout(j.ID, fmt.Sprintf("Error loading existing database entries: %v", err))
		q.ErrorJob(j.ID)
		return err
	}

	scan := &scanState{}
	var walkWarnings atomic.Int64
	warn := func(msg string) {
		if walkWarnings.Add(1) <= maxWalkWarnings {
			q.PushJobStdout(j.ID, msg)
		}
	}

	filesCh := make(chan scannedFile, 512)
	walkDone := make(chan error, 1)
	walkCtx, stopWalk := context.WithCancel(ctx)
	defer stopWalk()
	go func() {
		err := streamMediaFiles(walkCtx, dirPath, recursive, filesCh, scan, warn)
		close(filesCh)
		walkDone <- err
	}()

	batch := newMediaInsertBatch(ctx, q.Db)

	var (
		allFiles       []string // every media file scanned (for tag application)
		insertedFiles  []string
		existingCount  int
		flushedInserts int
	)
	discovered := func() int { return len(allFiles) }
	reportProgress := func() {
		if n := discovered(); n > 0 {
			_ = q.SetJobProgress(j.ID, existingCount+flushedInserts, n)
		}
	}
	flush := func() error {
		_, err := batch.Flush()
		if err != nil {
			return err
		}
		flushedInserts = len(insertedFiles)
		reportProgress()
		return nil
	}
	// Only committed files are available to downstream workflow steps.
	// Do not restart the retry window after a failed flush.
	finishPartial := func() {
		insertedFiles = insertedFiles[:flushedInserts]
		if len(insertedFiles) > 0 {
			_ = q.RegisterOutputFiles(j.ID, insertedFiles)
		}
	}
	fail := func(what string, err error) error {
		finishPartial()
		q.PushJobStdout(j.ID, fmt.Sprintf("%s: %v", what, err))
		q.ErrorJob(j.ID)
		return err
	}

	ticker := time.NewTicker(scanHeartbeatInterval)
	defer ticker.Stop()

	var lastBeatEntries int64 = -1
scanLoop:
	for {
		select {
		case <-ctx.Done():
			if _, err := batch.Flush(); err == nil {
				flushedInserts = len(insertedFiles)
			}
			finishPartial()
			<-walkDone
			q.PushJobStdout(j.ID, fmt.Sprintf("Task was canceled — %d file(s) added before cancel", len(insertedFiles)))
			_ = q.CancelJob(j.ID)
			return ctx.Err()
		case <-ticker.C:
			if err := flush(); err != nil {
				return fail("Error writing to database", err)
			}
			// Heartbeat only when the walk moved; a genuinely stuck walk
			// (dead network share) would otherwise repeat the same line.
			if entries := scan.entries.Load(); entries != lastBeatEntries {
				lastBeatEntries = entries
				q.PushJobStdout(j.ID, fmt.Sprintf(
					"Scanning: %d entries examined, %d media files found (%d new) — %s",
					entries, discovered(), len(insertedFiles), scan.currentDir()))
			}
		case f, ok := <-filesCh:
			if !ok {
				break scanLoop
			}
			allFiles = append(allFiles, f.path)
			if prior, exists := existingPaths[f.path]; exists {
				existingCount++
				if !prior.changed(f.size, f.mtimeMs) {
					continue
				}
				batch.Add(f.path, f.size, f.mtimeMs)
			} else {
				batch.Add(f.path, f.size, f.mtimeMs)
				insertedFiles = append(insertedFiles, f.path)
			}
			if batch.Full() {
				if err := flush(); err != nil {
					return fail("Error writing to database", err)
				}
			}
		}
	}
	if err := flush(); err != nil {
		return fail("Error writing to database", err)
	}

	if extra := walkWarnings.Load() - maxWalkWarnings; extra > 0 {
		q.PushJobStdout(j.ID, fmt.Sprintf("...and %d more unreadable entries skipped", extra))
	}
	if walkErr := <-walkDone; walkErr != nil {
		if ctx.Err() != nil {
			finishPartial()
			q.PushJobStdout(j.ID, "Task was canceled")
			_ = q.CancelJob(j.ID)
			return ctx.Err()
		}
		return fail("Error scanning directory", walkErr)
	}

	if n := discovered(); n > 0 {
		_ = q.SetJobProgress(j.ID, n, n)
	}
	q.PushJobStdout(j.ID, fmt.Sprintf("Scan complete: %d media files found (%d new, %d already in database)",
		discovered(), len(insertedFiles), existingCount))

	if discovered() == 0 {
		q.PushJobStdout(j.ID, "No media files found to ingest")
		q.CompleteJob(j.ID)
		return nil
	}
	if len(insertedFiles) == 0 && len(opts.Tags) == 0 {
		q.PushJobStdout(j.ID, "All files already exist in database")
		q.CompleteJob(j.ID)
		return nil
	}

	q.PushJobStdout(j.ID, fmt.Sprintf("Ingestion completed: %d files added to database", len(insertedFiles)))
	if len(insertedFiles) > 0 {
		_ = q.RegisterOutputFiles(j.ID, insertedFiles)
	}

	// Apply tags to ALL scanned media files (both new and existing)
	if len(opts.Tags) > 0 {
		applyIngestTags(q.Db, j.ID, q, allFiles, opts.Tags)
	}

	// Queue follow-up tasks for each inserted file
	queueFollowUpTasks(q, j.ID, insertedFiles, opts)

	select {
	case <-ctx.Done():
		q.PushJobStdout(j.ID, "Task was canceled")
		_ = q.CancelJob(j.ID)
		return ctx.Err()
	default:
	}
	q.CompleteJob(j.ID)
	return nil
}

// ensureMediaTableSchema ensures the media table has all required columns
func ensureMediaTableSchema(db *sql.DB) error {
	createTableSQL := `
	CREATE TABLE IF NOT EXISTS media (
		path TEXT PRIMARY KEY,
		description TEXT,
		transcript TEXT,
		hash TEXT,
		size INTEGER,
		width INTEGER,
		height INTEGER
	);`
	if _, err := db.Exec(createTableSQL); err != nil {
		return fmt.Errorf("failed to create media table: %w", err)
	}
	_, _ = db.Exec(`ALTER TABLE media ADD COLUMN width INTEGER;`)
	_, _ = db.Exec(`ALTER TABLE media ADD COLUMN height INTEGER;`)
	_, _ = db.Exec(`ALTER TABLE media ADD COLUMN mtime INTEGER;`)
	return nil
}

// streamMediaFiles walks dir (recursively if specified) and sends each media
// file on out as soon as it is found. Unreadable entries below the root are
// reported through warn and skipped; only a failure on the root itself (bad
// path, no permission) fails the scan. WalkDir is used over Walk so
// non-media entries cost no stat call, and sizes come from the DirEntry
// (free on Windows, one lstat elsewhere) instead of a second os.Stat.
func streamMediaFiles(ctx context.Context, dir string, recursive bool, out chan<- scannedFile, scan *scanState, warn func(string)) error {
	isMedia := mediaext.IsMedia
	return filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			if path == dir {
				return err
			}
			warn(fmt.Sprintf("Warning: skipping %s: %v", path, err))
			return nil
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		scan.entries.Add(1)
		if d.IsDir() {
			if !recursive && path != dir {
				return filepath.SkipDir
			}
			scan.dir.Store(path)
			return nil
		}
		if !isMedia(path) {
			return nil
		}
		p := path
		if abs, absErr := filepath.Abs(path); absErr == nil {
			p = filepath.FromSlash(abs)
		}
		var size, mtimeMs int64
		if d.Type()&fs.ModeSymlink != 0 {
			if fi, statErr := os.Stat(path); statErr == nil {
				size, mtimeMs = fi.Size(), fi.ModTime().UnixMilli()
			}
		} else if fi, infoErr := d.Info(); infoErr == nil {
			size, mtimeMs = fi.Size(), fi.ModTime().UnixMilli()
		}
		select {
		case out <- scannedFile{path: p, size: size, mtimeMs: mtimeMs}:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	})
}

type ingestRevision struct{ size, mtime int64 }

func (r ingestRevision) changed(size, mtime int64) bool {
	return (size > 0 && size != r.size) || (mtime != 0 && mtime != r.mtime)
}
func getExistingMediaPaths(db *sql.DB, dirPath string) (map[string]ingestRevision, error) {
	query := `SELECT path,coalesce(size,0),cast(coalesce(mtime,0) AS INTEGER) FROM media`
	var args []interface{}
	if dirPath != "" && dirPath != "." {
		if absDir, err := filepath.Abs(dirPath); err == nil {
			dirPath = filepath.FromSlash(absDir)
		}
		query += ` WHERE path LIKE ?`
		args = append(args, dirPath+"%")
	}
	return readIngestRevisions(db, query, args...)
}

func readIngestRevisions(db *sql.DB, query string, args ...any) (map[string]ingestRevision, error) {
	rows, err := db.Query(query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	result := make(map[string]ingestRevision)
	for rows.Next() {
		var path string
		var r ingestRevision
		if err := rows.Scan(&path, &r.size, &r.mtime); err != nil {
			return nil, err
		}
		result[path] = r
	}
	return result, nil
}

// MediaUpsertSQL is the shared upsert for media rows; parameters are path,
// size, mtime (ms since the epoch, 0 = unknown, stored as NULL). Existing rows
// are left alone except for two columns, each judged on its own so a value
// that is unknown this time never clobbers a stored one:
//   - a real size from a timestamped listing supersedes a stale size.
//     Without a timestamp only backfill a missing size.
//   - mtime follows the file: set when missing, and refreshed when the file
//     has been modified since, so the viewer's date sort stays true.
const MediaUpsertSQL = `INSERT INTO media (path, size, mtime) VALUES (?, ?, NULLIF(?, 0))
	ON CONFLICT(path) DO UPDATE SET
		size = CASE WHEN excluded.size > 0 AND (media.size IS NULL OR media.size = 0 OR excluded.mtime IS NOT NULL)
			THEN excluded.size ELSE media.size END,
		mtime = COALESCE(excluded.mtime, media.mtime)
	WHERE (excluded.size > 0 AND (media.size IS NULL OR media.size = 0 OR (excluded.mtime IS NOT NULL AND media.size IS NOT excluded.size)))
		OR (excluded.mtime IS NOT NULL AND media.mtime IS NOT excluded.mtime)`

// mediaInsertBatchSize bounds how many rows share one transaction. Small
// enough that a batch commits well inside the heartbeat interval (so streamed
// files become visible quickly and other writers aren't starved), large
// enough to amortize the per-transaction fsync that made one-row-per-insert
// ingestion crawl.
const mediaInsertBatchSize = 400

// mediaInsertBatch collects media rows and stores them in short transactions.
// Nothing is written before Flush: files arrive at the speed of the disk scan,
// and a transaction left open between them kept every other writer out.
type mediaInsertBatch struct {
	ctx  context.Context
	db   *sql.DB
	rows []scannedFile
}

func newMediaInsertBatch(ctx context.Context, db *sql.DB) *mediaInsertBatch {
	return &mediaInsertBatch{ctx: ctx, db: db}
}

func (b *mediaInsertBatch) Add(path string, size, mtimeMs int64) {
	b.rows = append(b.rows, scannedFile{path: path, size: size, mtimeMs: mtimeMs})
}

// Full reports whether the batch has reached the size one transaction may have.
func (b *mediaInsertBatch) Full() bool { return len(b.rows) >= mediaInsertBatchSize }

// Flush stores the collected rows and returns how many there were. The rows
// stay in the batch when it fails.
// New media rows enter the swipe pool (the sampler universe is the media
// table), so the sample cache is invalidated once per batch, not per row.
func (b *mediaInsertBatch) Flush() (int, error) {
	if len(b.rows) == 0 {
		return 0, nil
	}
	var affected int64
	err := retryLocked(b.ctx, func() (err error) {
		affected, err = b.store()
		return err
	})
	if err != nil {
		return 0, err
	}
	n := len(b.rows)
	b.rows = b.rows[:0]
	if affected > 0 {
		media.InvalidateRandomSampleCache()
	}
	return n, nil
}

func (b *mediaInsertBatch) store() (affected int64, err error) {
	tx, err := b.db.Begin()
	if err != nil {
		return 0, err
	}
	defer tx.Rollback()
	stmt, err := tx.Prepare(MediaUpsertSQL)
	if err != nil {
		return 0, err
	}
	defer stmt.Close()
	for _, r := range b.rows {
		res, err := stmt.Exec(r.path, r.size, r.mtimeMs)
		if err != nil {
			return 0, fmt.Errorf("inserting %s: %w", r.path, err)
		}
		if n, raErr := res.RowsAffected(); raErr == nil {
			affected += n
		}
	}
	return affected, tx.Commit()
}

// insertMediaRecord inserts a basic media record into the database in its own
// transaction. Batch callers should use mediaInsertBatch instead. The mtime is
// read off the file here (callers register a file they just wrote or
// downloaded); a path that isn't a local file is stamped later, on browse or
// by the Modified Time op.
func insertMediaRecord(db *sql.DB, path string, size int64) error {
	var mtimeMs int64
	if !strings.HasPrefix(path, "s3://") {
		if fi, statErr := os.Stat(path); statErr == nil {
			mtimeMs = fi.ModTime().UnixMilli()
		}
	}
	res, err := db.Exec(MediaUpsertSQL, path, size, mtimeMs)
	if err == nil {
		// A new media row enters the swipe pool (the sampler universe is the
		// media table). Cheap flag set; skipped for no-op upserts.
		if n, raErr := res.RowsAffected(); raErr == nil && n > 0 {
			media.InvalidateRandomSampleCache()
		}
	}
	return err
}
