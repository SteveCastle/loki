package tasks

import (
	"context"
	"errors"
	"time"
)

// How long a job's write keeps trying while another program or job has the
// database locked. The driver's own wait (busy_timeout, 5s) is sized for a
// person waiting on a page; a job can wait longer, and giving up throws away
// work that may have taken the GPU minutes.
const (
	lockedRetryFor   = 2 * time.Minute
	lockedRetryPause = 100 * time.Millisecond
)

// isLockedError reports whether err is SQLite's SQLITE_BUSY or SQLITE_LOCKED,
// extended codes included.
func isLockedError(err error) bool {
	var coded interface{ Code() int }
	if !errors.As(err, &coded) {
		return false
	}
	primary := coded.Code() & 0xff
	return primary == 5 || primary == 6
}

// retryLocked runs fn until it ends in anything but a lock error, the job is
// cancelled or lockedRetryFor has passed. fn runs again from the start, so it
// must be safe to repeat.
func retryLocked(ctx context.Context, fn func() error) error {
	giveUp := time.Now().Add(lockedRetryFor)
	for {
		err := fn()
		if !isLockedError(err) || time.Now().After(giveUp) {
			return err
		}
		select {
		case <-ctx.Done():
			return err
		case <-time.After(lockedRetryPause):
		}
	}
}
