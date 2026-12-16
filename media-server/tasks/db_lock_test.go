package tasks

import (
	"context"
	"database/sql"
	"fmt"
	"path/filepath"
	"testing"
	"time"
)

// openLockDB opens a library on disk the way two programs share one: WAL, a
// connection pool per program, and a wait for the lock short enough to test.
func openLockDB(t *testing.T, path string) *sql.DB {
	t.Helper()
	db, err := sql.Open("sqlite", "file:"+path+"?_pragma=busy_timeout=50&_pragma=journal_mode=WAL&_pragma=synchronous=NORMAL")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	return db
}

func lockTestLibrary(t *testing.T) (ours, other *sql.DB) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "lib.sqlite")
	ours, other = openLockDB(t, path), openLockDB(t, path)
	for _, s := range []string{
		`CREATE TABLE media (path TEXT PRIMARY KEY, description TEXT, transcript TEXT, hash TEXT, size INTEGER, width INTEGER, height INTEGER, mtime INTEGER)`,
		`CREATE TABLE other (n INTEGER)`,
	} {
		if _, err := ours.Exec(s); err != nil {
			t.Fatal(err)
		}
	}
	return ours, other
}

// holdWriteLock takes the write lock on db and gives it back after d.
func holdWriteLock(t *testing.T, db *sql.DB, d time.Duration) (released <-chan struct{}) {
	t.Helper()
	conn, err := db.Conn(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := conn.ExecContext(context.Background(), `BEGIN IMMEDIATE`); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		time.Sleep(d)
		_, _ = conn.ExecContext(context.Background(), `COMMIT`)
		conn.Close()
	}()
	t.Cleanup(func() { <-done })
	return done
}

// Files arrive as fast as the disk is scanned, which can be slowly. Waiting for
// the next one must not keep everybody else from writing.
func TestInsertBatchLeavesTheDatabaseFreeBetweenFiles(t *testing.T) {
	ours, other := lockTestLibrary(t)
	batch := newMediaInsertBatch(context.Background(), ours)
	for i := 0; i < 3; i++ {
		batch.Add(fmt.Sprintf(`C:\pics\%d.jpg`, i), 1, 0)
		if _, err := other.Exec(`INSERT INTO other VALUES (?)`, i); err != nil {
			t.Fatalf("another writer was kept out after file %d: %v", i, err)
		}
	}
	if n, err := batch.Flush(); err != nil || n != 3 {
		t.Fatalf("Flush = %d, %v; want 3 files", n, err)
	}
	var n int
	if err := ours.QueryRow(`SELECT COUNT(*) FROM media`).Scan(&n); err != nil || n != 3 {
		t.Fatalf("%d files stored (%v), want 3", n, err)
	}
}

func TestInsertBatchWaitsOutALock(t *testing.T) {
	ours, other := lockTestLibrary(t)
	batch := newMediaInsertBatch(context.Background(), ours)
	holdWriteLock(t, other, 600*time.Millisecond)
	batch.Add(`C:\pics\a.jpg`, 1, 0)
	if n, err := batch.Flush(); err != nil || n != 1 {
		t.Fatalf("Flush = %d, %v; want the file stored once the lock was gone", n, err)
	}
}

// A result can be minutes of GPU work; a lock that outlasts the driver's own
// wait must not throw it away.
func TestItemResultSurvivesALockedDatabase(t *testing.T) {
	ours, other := lockTestLibrary(t)
	paths := writeTempMedia(t, ours, 1)
	RegisterItemOp(ItemOp{
		ID: "lock-test", Name: "Lock Test",
		Prepare: func(run *ItemRun) (*ItemProcessor, error) {
			return &ItemProcessor{Process: func(ctx context.Context, path, _ string) (*ItemCommit, error) {
				holdWriteLock(t, other, 600*time.Millisecond)
				return &ItemCommit{Commit: func() error {
					_, err := ours.Exec(`UPDATE media SET description = 'kept' WHERE path = ?`, path)
					return err
				}}, nil
			}}, nil
		},
	})
	t.Cleanup(func() { delete(itemOps, "lock-test") })
	q, j := newItemOpsJob(t, ours, "process", nil, `"`+paths[0]+`"`)
	if err := runItemOps(j, q, []string{"lock-test"}, false); err != nil {
		t.Fatal(err)
	}
	var got sql.NullString
	if err := ours.QueryRow(`SELECT description FROM media WHERE path = ?`, paths[0]).Scan(&got); err != nil {
		t.Fatal(err)
	}
	if got.String != "kept" {
		t.Fatalf("the result was lost; job log: %q", q.GetJob(j.ID).Stdout)
	}
}

// Anything but a lock is reported at once.
func TestRetryLockedStopsAtOtherErrors(t *testing.T) {
	calls := 0
	err := retryLocked(context.Background(), func() error { calls++; return sql.ErrNoRows })
	if err != sql.ErrNoRows || calls != 1 {
		t.Fatalf("err %v after %d calls, want ErrNoRows after 1", err, calls)
	}
}

func TestRetryLockedStopsWhenTheJobIsCancelled(t *testing.T) {
	ours, other := lockTestLibrary(t)
	released := holdWriteLock(t, other, 800*time.Millisecond)
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	err := retryLocked(ctx, func() error { _, err := ours.Exec(`INSERT INTO other VALUES (1)`); return err })
	if !isLockedError(err) {
		t.Fatalf("err = %v, want the lock error", err)
	}
	select {
	case <-released:
		t.Fatal("kept waiting after the job was cancelled")
	default:
	}
}
