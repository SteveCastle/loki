// src/__tests__/query-sql.test.ts
import { buildMediaQuery } from '../main/query-sql';
import type { Predicate } from '../renderer/query/types';

const norm = (s: string) => s.replace(/\s+/g, ' ').trim();

describe('buildMediaQuery', () => {
  it('returns base query with no predicates', () => {
    const { sql, params } = buildMediaQuery([], 'AND');
    expect(norm(sql)).toBe(
      norm('SELECT media.path, media.elo, media.height, media.width, NULL AS weight, NULL AS tag_label, NULL AS time_stamp, NULL AS created_at, media.battles AS battles, media.mtime AS modified_ms FROM media')
    );
    expect(params).toEqual([]);
  });

  it('drives a single include-tag query from the indexed tag table (no media scan)', () => {
    const preds: Predicate[] = [{ type: 'tag', value: 'portrait', exclude: false }];
    const { sql, params } = buildMediaQuery(preds, 'AND');
    // Fast path: FROM media_tag_by_category filtered by tag_label, not a full
    // `media` scan with a correlated EXISTS subquery.
    expect(sql).toContain('FROM media_tag_by_category mtcw');
    expect(sql).toContain('WHERE mtcw.tag_label = ?');
    expect(sql).not.toContain('EXISTS');
    // Ordering is done in the renderer; no SQL sort, and description is not
    // returned (only filtered).
    expect(sql).not.toContain('ORDER BY');
    expect(sql).not.toContain('description');
    expect(params).toEqual(['portrait']);
  });

  it('builds exclude tag with NOT EXISTS', () => {
    const { sql } = buildMediaQuery([{ type: 'tag', value: 'x', exclude: true }], 'AND');
    expect(norm(sql)).toContain('NOT EXISTS');
  });

  it('compiles faces:ungrouped to "has faces, none grouped"', () => {
    const { sql, params } = buildMediaQuery(
      [{ type: 'faces', value: 'ungrouped', exclude: false }],
      'AND'
    );
    expect(sql).toContain(
      'EXISTS (SELECT 1 FROM face f WHERE f.media_path = media.path AND COALESCE(f.person_id, 0) = 0)'
    );
    // One grouped face disqualifies the item — it already carries its person
    // tag and must not show under "ungrouped".
    expect(sql).toContain(
      'NOT EXISTS (SELECT 1 FROM face g WHERE g.media_path = media.path AND COALESCE(g.person_id, 0) <> 0)'
    );
    expect(params).toEqual([]);

    const excluded = buildMediaQuery(
      [
        { type: 'tag', value: 't', exclude: false },
        { type: 'faces', value: 'ungrouped', exclude: true },
      ],
      'AND'
    );
    expect(excluded.sql).toContain('(NOT (EXISTS (SELECT 1 FROM face f');

    // Unknown values match nothing — never everything.
    const bogus = buildMediaQuery(
      [{ type: 'faces', value: 'bogus', exclude: false }],
      'AND'
    );
    expect(bogus.sql).toContain('1=0');
  });

  it('compiles dupe:<id> / dupe:pending / dupe:any over the duplicate tables', () => {
    const byId = buildMediaQuery(
      [{ type: 'dupe', value: '12', exclude: false }],
      'AND'
    );
    expect(byId.sql).toContain(
      'EXISTS (SELECT 1 FROM duplicate_member dm WHERE dm.media_path = media.path AND dm.group_id = ? AND dm.excluded = 0)'
    );
    expect(byId.params).toEqual(['12']);

    const pending = buildMediaQuery(
      [{ type: 'dupe', value: 'pending', exclude: false }],
      'AND'
    );
    expect(pending.sql).toContain("dg.status = 'pending'");
    expect(pending.sql).toContain('dm.excluded = 0');
    expect(pending.params).toEqual([]);

    const any = buildMediaQuery(
      [{ type: 'dupe', value: 'any', exclude: true }],
      'AND'
    );
    expect(any.sql).toContain(
      '(NOT (EXISTS (SELECT 1 FROM duplicate_member dm WHERE dm.media_path = media.path)))'
    );

    // Unknown values match nothing — never everything.
    for (const value of ['bogus', '0', '-3', '1.5']) {
      const bogus = buildMediaQuery(
        [{ type: 'dupe', value, exclude: false }],
        'AND'
      );
      expect(bogus.sql).toContain('1=0');
      expect(bogus.params).toEqual([]);
    }
  });

  it('compiles orientation:landscape/portrait/square from width vs height', () => {
    const landscape = buildMediaQuery(
      [{ type: 'orientation', value: 'landscape', exclude: false }],
      'AND'
    );
    expect(landscape.sql).toContain(
      '(media.width > 0 AND media.height > 0 AND media.width > media.height)'
    );
    expect(landscape.params).toEqual([]);

    const portrait = buildMediaQuery(
      [{ type: 'orientation', value: 'portrait', exclude: false }],
      'AND'
    );
    expect(portrait.sql).toContain('media.width < media.height');

    const square = buildMediaQuery(
      [{ type: 'orientation', value: 'square', exclude: false }],
      'AND'
    );
    expect(square.sql).toContain('media.width = media.height');

    // Exclude wraps in NOT so unknown-dimension items are kept, not hidden.
    const excluded = buildMediaQuery(
      [{ type: 'orientation', value: 'landscape', exclude: true }],
      'AND'
    );
    expect(excluded.sql).toContain(
      '(NOT (media.width > 0 AND media.height > 0 AND media.width > media.height))'
    );

    // Unknown values match nothing — never everything.
    const bogus = buildMediaQuery(
      [{ type: 'orientation', value: 'diagonal', exclude: false }],
      'AND'
    );
    expect(bogus.sql).toContain('1=0');
  });

  it('drives a single category from the indexed category table (DISTINCT, no media scan)', () => {
    const { sql, params } = buildMediaQuery([{ type: 'category', value: 'Studio', exclude: false }], 'AND');
    expect(sql).toContain('SELECT DISTINCT media_path FROM media_tag_by_category WHERE category_label = ?');
    expect(sql).toContain('JOIN media ON media.path = cat.media_path');
    expect(sql).toContain('NULL AS weight'); // a category has no single per-tag weight
    expect(params).toEqual(['Studio']);
  });

  it('drives an OR-set of categories from category_label IN (DISTINCT)', () => {
    const { sql, params } = buildMediaQuery(
      [
        { type: 'category', value: 'A', exclude: false },
        { type: 'category', value: 'B', exclude: false },
      ],
      'OR'
    );
    expect(sql).toContain('WHERE category_label IN (?, ?)');
    expect(sql).toContain('JOIN media ON media.path = cat.media_path');
    expect(params).toEqual(['A', 'B']);
  });

  it('a tag drives over a category (category becomes an EXISTS conjunct)', () => {
    const { sql, params } = buildMediaQuery(
      [
        { type: 'tag', value: 't', exclude: false },
        { type: 'category', value: 'C', exclude: false },
      ],
      'AND'
    );
    expect(sql).toContain('FROM media_tag_by_category mtcw'); // tag drive
    expect(sql).toContain('mtc.category_label = ?'); // category as EXISTS
    expect(params).toEqual(['t', 'C']);
  });

  it('wraps path/description/hash values in % for LIKE', () => {
    const { sql, params } = buildMediaQuery(
      [
        { type: 'path', value: 'a', exclude: false },
        { type: 'description', value: 'b', exclude: true },
        { type: 'hash', value: 'c', exclude: false },
      ],
      'AND'
    );
    expect(sql).toContain('media.path LIKE ?');
    expect(sql).toContain('media.description NOT LIKE ?'); // filtered...
    expect(sql).not.toContain('AS description'); // ...but never returned
    expect(sql).toContain('media.hash LIKE ?');
    expect(params).toEqual(['%a%', '%b%', '%c%']);
  });

  it('drives an OR-set of include-tags from a tag_label IN lookup', () => {
    const { sql, params } = buildMediaQuery(
      [
        { type: 'tag', value: 'a', exclude: false },
        { type: 'tag', value: 'b', exclude: false },
      ],
      'OR'
    );
    // No media scan: indexed IN over the tag table.
    expect(sql).toContain('FROM media_tag_by_category mtcw');
    expect(sql).toContain('WHERE mtcw.tag_label IN (?, ?)');
    expect(sql).not.toContain('EXISTS');
    expect(sql).not.toContain('ORDER BY');
    expect(params).toEqual(['a', 'b']);
  });

  it('drives from the first AND-tag and adds other tags as conjunct EXISTS', () => {
    const { sql, params } = buildMediaQuery(
      [
        { type: 'tag', value: 'a', exclude: false },
        { type: 'tag', value: 'b', exclude: false },
      ],
      'AND'
    );
    expect(sql).toContain('FROM media_tag_by_category mtcw');
    expect(sql).toContain('WHERE mtcw.tag_label = ?');
    expect(sql).toContain('AND (EXISTS');
    expect(sql).toContain('mtc.tag_label = ?'); // EXISTS for tag b
    expect(params).toEqual(['a', 'b']); // drive tag a, then EXISTS b
  });

  it('treats EXCLUSIVE like AND (drives from first tag)', () => {
    const { sql, params } = buildMediaQuery(
      [{ type: 'tag', value: 'a', exclude: false }, { type: 'tag', value: 'b', exclude: false }],
      'EXCLUSIVE'
    );
    expect(sql).toContain('FROM media_tag_by_category mtcw');
    expect(sql).toContain('AND (EXISTS');
    expect(params).toEqual(['a', 'b']);
  });

  it('linear: a second tag with an OR join unions (the reported bug)', () => {
    // [a, b(OR)] reads "a OR b" — must be a UNION, not an intersection.
    const { sql, params } = buildMediaQuery(
      [
        { type: 'tag', value: 'a', exclude: false }, // base (first chip)
        { type: 'tag', value: 'b', exclude: false, join: 'OR' },
      ],
      'AND'
    );
    expect(sql).toContain('WHERE mtcw.tag_label IN (?, ?)');
    expect(sql).not.toContain('EXISTS'); // not an intersection
    expect(params).toEqual(['a', 'b']);
  });

  it('linear: all-OR connectors union every tag (first chip join ignored)', () => {
    const { sql, params } = buildMediaQuery(
      [
        { type: 'tag', value: 'a', exclude: false, join: 'AND' }, // base — ignored
        { type: 'tag', value: 'b', exclude: false, join: 'OR' },
        { type: 'tag', value: 'c', exclude: false, join: 'OR' },
      ],
      'AND'
    );
    expect(sql).toContain('WHERE mtcw.tag_label IN (?, ?, ?)');
    expect(params).toEqual(['a', 'b', 'c']);
  });

  it('mixed AND/OR connectors fall back to a left-to-right media scan', () => {
    // [a, b(OR), c(AND)] reads "(a OR b) AND c".
    const { sql } = buildMediaQuery(
      [
        { type: 'tag', value: 'a', exclude: false },
        { type: 'tag', value: 'b', exclude: false, join: 'OR' },
        { type: 'tag', value: 'c', exclude: false, join: 'AND' },
      ],
      'AND'
    );
    expect(sql).toContain('FROM media');
    expect(norm(sql)).toContain(') OR ('); // a OR b
    expect(norm(sql)).toContain(') AND ('); // (...) AND c
  });

  it('an OR bucket mixing tags with a non-tag falls back to a media scan', () => {
    const { sql } = buildMediaQuery(
      [
        { type: 'tag', value: 'a', exclude: false, join: 'OR' },
        { type: 'path', value: 'p', exclude: false, join: 'OR' },
      ],
      'AND'
    );
    // Mixed OR bucket (tag OR path) can't be an indexed tag IN — media scan.
    expect(sql).toContain('FROM media');
    expect(norm(sql)).toContain(') OR (');
  });

  it('exposes weight/tag/timestamp columns for an include-tag query', () => {
    const { sql, params } = buildMediaQuery(
      [{ type: 'tag', value: 'cat', exclude: false }],
      'AND'
    );
    expect(sql).toContain('mtcw.time_stamp AS time_stamp');
    expect(sql).toContain('mtcw.weight AS weight');
    expect(params[0]).toBe('cat');
  });

  it('selects NULL tag columns and no join when there is no include tag', () => {
    const { sql } = buildMediaQuery(
      [{ type: 'path', value: 'x', exclude: false }],
      'AND'
    );
    expect(sql).toContain('NULL AS weight');
    expect(sql).not.toContain('LEFT JOIN');
  });
});
