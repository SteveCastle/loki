package thumbcache

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"time"
)

type Policy struct {
	SearchHours int  `json:"searchHours"`
	SearchMiB   int  `json:"searchMiB"`
	ImageDays   int  `json:"imageDays"`
	LargeDays   int  `json:"largeDays"`
	VideoDays   int  `json:"videoDays"`
	MaxMiB      int  `json:"maxMiB"`
	WebpQuality int  `json:"webpQuality"`
	Automatic   bool `json:"automatic"`
	Observe     bool `json:"observe"`
}

func DefaultPolicy() Policy {
	return Policy{SearchHours: 24, SearchMiB: 1024, ImageDays: 180, LargeDays: 60, VideoDays: 180, WebpQuality: 85, Automatic: true, Observe: true}
}

func (p Policy) validate() error {
	for _, n := range []int{p.SearchHours, p.SearchMiB, p.ImageDays, p.LargeDays, p.VideoDays, p.MaxMiB} {
		if n < 0 || n > 1<<30 {
			return errors.New("invalid thumbnail retention limit")
		}
	}
	if p.WebpQuality < 1 || p.WebpQuality > 100 {
		return errors.New("thumbnail quality must be between 1 and 100")
	}
	return nil
}

func (c *Cache) loadPolicy() error {
	c.policy = DefaultPolicy()
	var encoded string
	if err := c.db.QueryRow("SELECT policy FROM settings WHERE id=1").Scan(&encoded); errors.Is(err, sql.ErrNoRows) {
		return nil
	} else if err != nil {
		return err
	}
	if err := json.Unmarshal([]byte(encoded), &c.policy); err != nil {
		return err
	}
	return c.policy.validate()
}

func (c *Cache) Policy() Policy {
	c.policyMu.RLock()
	defer c.policyMu.RUnlock()
	return c.policy
}

func (c *Cache) SetPolicy(p Policy) error {
	if err := p.validate(); err != nil {
		return err
	}
	encoded, err := json.Marshal(p)
	if err != nil {
		return err
	}
	c.policyMu.Lock()
	defer c.policyMu.Unlock()
	_, err = c.db.Exec("INSERT INTO settings(id,policy) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET policy=excluded.policy", string(encoded))
	if err == nil {
		c.policy = p
	}
	return err
}

type Usage struct {
	Count int64 `json:"count"`
	Bytes int64 `json:"bytes"`
}

type Stats struct {
	Usage
	Sources          int64            `json:"sources"`
	Moments          int64            `json:"moments"`
	Shared           int64            `json:"shared"`
	Protected        int64            `json:"protected"`
	ReclaimableBytes int64            `json:"reclaimableBytes"`
	ByPurpose        map[string]Usage `json:"byPurpose"`
}

const grace = 5 * time.Minute

func (p Policy) cutoffs(now int64) map[string]int64 {
	result := make(map[string]int64)
	for class, hours := range map[string]int64{"search": int64(p.SearchHours), "image": 24 * int64(p.ImageDays), "large": 24 * int64(p.LargeDays), "video": 24 * int64(p.VideoDays)} {
		if hours > 0 {
			result[class] = now - hours*time.Hour.Milliseconds()
		}
	}
	return result
}

func (c *Cache) Stats(ctx context.Context) (Stats, error) {
	var s Stats
	if err := c.Flush(); err != nil {
		return s, err
	}
	// Claims for a tag or pin may predate the file. Group them by entry
	// before counting so ten tags still only charge a single copy.
	err := c.db.QueryRowContext(ctx, `SELECT
		coalesce(sum(count),0),coalesce(sum(bytes),0),coalesce(sum(count) FILTER (WHERE class='protected'),0),
		(SELECT count(*) FROM (SELECT DISTINCT path FROM entries)),
		(SELECT count(*) FROM (SELECT DISTINCT path,ms FROM entries WHERE ms>=0)),
		(SELECT count(*) FROM entries e WHERE EXISTS (SELECT 1 FROM owners o
			WHERE o.path=e.path AND o.profile=e.profile AND o.ms=e.ms LIMIT 1 OFFSET 1))
		FROM totals`).Scan(&s.Count, &s.Bytes, &s.Protected, &s.Sources, &s.Moments, &s.Shared)
	if err != nil {
		return s, err
	}
	s.ByPurpose = map[string]Usage{"file": {}, "search": {}, "tag": {}, "pin": {}, "legacy": {}}
	rows, err := c.db.QueryContext(ctx, `SELECT purpose,count(*),sum(bytes) FROM (
		SELECT e.id,o.purpose,e.bytes FROM entries e JOIN owners o USING(path,profile,ms)
		GROUP BY e.id,o.purpose) GROUP BY purpose`)
	if err != nil {
		return s, err
	}
	defer rows.Close()
	for rows.Next() {
		var purpose string
		var u Usage
		if err := rows.Scan(&purpose, &u.Count, &u.Bytes); err != nil {
			return s, err
		}
		s.ByPurpose[purpose] = u
	}
	if err := rows.Err(); err != nil {
		return s, err
	}
	// Count expired bytes first. A size cap only adds its remaining
	// overage, bounded by the bytes old enough to evict. The final file
	// may cross the target by up to one object per cap.
	now := time.Now().UnixMilli()
	p := c.Policy()
	cutoffs := p.cutoffs(now)
	var eligible int64
	for _, name := range classes {
		var expired, available int64
		err := c.db.QueryRowContext(ctx, `SELECT coalesce(sum(bytes) FILTER(WHERE accessed<=?),0), coalesce(sum(bytes),0)
			FROM entries WHERE class=? AND accessed<=?`, cutoffs[name], name, now-grace.Milliseconds()).Scan(&expired, &available)
		if err != nil {
			return s, err
		}
		eligible += available
		if name == "search" && p.SearchMiB > 0 {
			var size int64
			if err := c.db.QueryRowContext(ctx, "SELECT coalesce(sum(bytes),0) FROM totals WHERE class='search'").Scan(&size); err != nil {
				return s, err
			}
			expired = max(expired, min(available, size-(int64(p.SearchMiB)<<20)))
		}
		s.ReclaimableBytes += expired
	}
	if p.MaxMiB > 0 {
		s.ReclaimableBytes = max(s.ReclaimableBytes, min(eligible, s.Bytes-(int64(p.MaxMiB)<<20)))
	}
	return s, nil
}
