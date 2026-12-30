package thumbcache

import (
	"context"
	"errors"
	"time"
)

// SyncTags builds a private staging set without holding a write lock on
// the cache while the library is being read. Only a complete successful
// enumeration can replace that library's claims. No other owner is changed.
func (c *Cache) SyncTags(ctx context.Context, library string, stream func(yield func(Key, string) error) error) error {
	if library == "" {
		return errors.New("empty tag library")
	}
	conn, err := c.db.Conn(ctx)
	if err != nil {
		return err
	}
	defer conn.Close()
	if _, err = conn.ExecContext(ctx, `DROP TABLE IF EXISTS temp.tag_stage;
		CREATE TEMP TABLE tag_stage(path TEXT,profile TEXT,ms INTEGER,id TEXT,
			PRIMARY KEY(path,profile,ms,id)) WITHOUT ROWID`); err != nil {
		return err
	}
	defer conn.ExecContext(context.Background(), "DROP TABLE IF EXISTS temp.tag_stage")
	stmt, err := conn.PrepareContext(ctx, "INSERT OR IGNORE INTO tag_stage VALUES(?,?,?,?)")
	if err != nil {
		return err
	}
	var stageErr error
	err = stream(func(k Key, id string) error {
		if stageErr != nil {
			return stageErr
		}
		if !k.valid() || id == "" {
			stageErr = errors.New("invalid thumbnail tag")
		} else {
			_, stageErr = stmt.ExecContext(ctx, k.Path, k.Profile, k.MS, id)
		}
		return stageErr
	})
	if err = errors.Join(err, stageErr, stmt.Close()); err != nil {
		return err
	}
	tx, err := conn.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := tx.ExecContext(ctx, `DELETE FROM owners WHERE library=? AND purpose='tag' AND NOT EXISTS (
		SELECT 1 FROM tag_stage t WHERE t.path=owners.path AND t.profile=owners.profile
		AND t.ms=owners.ms AND t.id=owners.id)`, library); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `INSERT OR IGNORE INTO owners(path,profile,ms,library,purpose,id)
		SELECT path,profile,ms,?,'tag',id FROM tag_stage`, library); err != nil {
		return err
	}
	return tx.Commit()
}

const touchLimit = 8192

func (c *Cache) Touch(k Key) {
	c.gate.RLock()
	defer c.gate.RUnlock()
	c.touch(k)
}

// Repeated hits occupy one slot until the next scheduled flush. Apply
// backpressure at the hard limit rather than accumulating unbounded work.
func (c *Cache) touch(k Key) {
	for {
		c.touchMu.Lock()
		if _, ok := c.pending[k]; ok || len(c.pending) < touchLimit {
			c.pending[k] = time.Now().UnixMilli()
			c.touchMu.Unlock()
			return
		}
		c.touchMu.Unlock()
		if err := c.flush(); err != nil {
			return // Next scheduled Flush reports the underlying error.
		}
	}
}

func (c *Cache) Flush() error {
	c.gate.RLock()
	defer c.gate.RUnlock()
	return c.flush()
}

func (c *Cache) flush() error {
	c.flushMu.Lock()
	defer c.flushMu.Unlock()
	c.touchMu.Lock()
	if len(c.pending) == 0 {
		c.touchMu.Unlock()
		return nil
	}
	batch := c.pending
	c.pending = make(map[Key]int64)
	c.touchMu.Unlock()
	err := c.writeTouches(batch)
	if err != nil {
		c.touchMu.Lock()
		for k, ms := range batch {
			if len(c.pending) >= touchLimit {
				break
			}
			c.pending[k] = max(c.pending[k], ms)
		}
		c.touchMu.Unlock()
	}
	return err
}

func (c *Cache) writeTouches(batch map[Key]int64) error {
	tx, err := c.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	stmt, err := tx.Prepare("UPDATE entries SET accessed=? WHERE path=? AND profile=? AND ms=? AND accessed<?")
	if err != nil {
		return err
	}
	defer stmt.Close()
	for k, ms := range batch {
		if _, err := stmt.Exec(ms, k.Path, k.Profile, k.MS, ms); err != nil {
			return err
		}
	}
	return tx.Commit()
}
