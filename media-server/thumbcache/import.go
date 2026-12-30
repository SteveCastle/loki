package thumbcache

import (
	"context"
	"errors"
)

// Import adds previously unknown artifacts in one bounded batch. In contrast
// with a user request, inventory is not an access. Repeated scans do not
// modify an existing entry, its owners, or its eviction order.
func (c *Cache) Import(ctx context.Context, batch []Entry) (int, error) {
	if len(batch) == 0 {
		return 0, nil
	}
	tx, err := c.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback()
	add, err := tx.PrepareContext(ctx, `INSERT INTO entries(path,profile,ms,file,bytes,mtime,source_mtime,start_ms,end_ms,version,managed,accessed)
		VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(path,profile,ms) DO NOTHING`)
	if err != nil {
		return 0, err
	}
	defer add.Close()
	claim, err := tx.PrepareContext(ctx, insertOwner)
	if err != nil {
		return 0, err
	}
	defer claim.Close()
	n := 0
	for _, e := range batch {
		if !e.Key.valid() || !validFile(e) {
			return 0, errors.New("invalid thumbnail import")
		}
		managed := c.managed(e.File)
		result, err := add.ExecContext(ctx, e.Path, e.Profile, e.MS, e.File, e.Bytes, e.Mtime, e.SourceMtime, e.StartMS, e.EndMS, e.Version, managed, e.Mtime)
		if err != nil {
			return 0, err
		}
		changed, err := result.RowsAffected()
		if err != nil {
			return 0, err
		}
		if changed == 0 {
			continue
		}
		purpose := "legacy"
		if managed {
			purpose = "file"
		}
		if _, err := claim.ExecContext(ctx, e.Path, e.Profile, e.MS, "", purpose, ""); err != nil {
			return 0, err
		}
		n++
	}
	return n, tx.Commit()
}

// DropMissing is conditional on the snapshot seen during reconciliation.
// A replacement published in the meantime takes precedence.
func (c *Cache) DropMissing(ctx context.Context, e Entry) (bool, error) {
	r, err := c.db.ExecContext(ctx, `DELETE FROM entries WHERE path=? AND profile=? AND ms=?
		AND file=? AND mtime=? AND bytes=?`, e.Path, e.Profile, e.MS, e.File, e.Mtime, e.Bytes)
	if err != nil {
		return false, err
	}
	n, err := r.RowsAffected()
	return n > 0, err
}

// Consolidate redirects a legacy entry to a verified local copy. Keep its
// existing access time, tag and pin owners, including other libraries'.
func (c *Cache) Consolidate(ctx context.Context, old, e Entry) (bool, error) {
	if old.Key != e.Key || !validFile(e) || !c.managed(e.File) {
		return false, errors.New("invalid thumbnail consolidation")
	}
	tx, err := c.db.BeginTx(ctx, nil)
	if err != nil {
		return false, err
	}
	defer tx.Rollback()
	r, err := tx.ExecContext(ctx, `UPDATE entries SET file=?,bytes=?,mtime=?,version=?,managed=1
		WHERE path=? AND profile=? AND ms=? AND file=? AND mtime=? AND bytes=? AND managed=0`,
		e.File, e.Bytes, e.Mtime, e.Version, e.Path, e.Profile, e.MS, old.File, old.Mtime, old.Bytes)
	if err != nil {
		return false, err
	}
	n, err := r.RowsAffected()
	if err != nil || n == 0 {
		return false, err
	}
	if _, err = tx.ExecContext(ctx, insertOwner, e.Path, e.Profile, e.MS, "", "file", ""); err != nil {
		return false, err
	}
	return true, tx.Commit()
}
