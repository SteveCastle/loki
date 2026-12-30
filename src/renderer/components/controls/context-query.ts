// Pure query-string builders for the context palette. Kept in their own module
// (no XState / platform imports) so they can be unit-tested directly without
// dragging in the renderer's state/platform module graph.

import type { Predicate } from '../../query/types';

// Same containers as mediaext.IsVideo. The task filters query matches again.
export const isIndexableVideo = (path: string) =>
  /\.(mp4|mov|avi|mkv|webm|wmv|m4v|mpeg|mpg)$/i.test(path);

export const isIndexableImage = (path: string) =>
  /\.(jpg|jpeg|jfif|pjpeg|pjp|png|webp|avif|gif|bmp|tif|tiff|heic|heif)$/i.test(path);

export function indexJobInput(paths: string[], videoOnly: boolean): string {
  const files = Array.from(new Set(paths.filter((path) =>
    isIndexableVideo(path) || (!videoOnly && isIndexableImage(path))
  )));
  if (!files.length) return '';
  // ParseCommand uses a quoted, newline-separated path list with no escape
  // syntax. Do not let an unusual filename change which items get indexed.
  if (files.some((p) => /["\r\n]/.test(p))) {
    throw new Error('This selection includes a filename with quotes or a line break. Use a folder or tag query.');
  }
  return `"${files.join('\n')}"`;
}

// Wrap a value in double quotes so multi-word values (e.g. "Exchange Student")
// survive the server lexer's whitespace splitting. Embedded quotes are escaped.
export function quoteValue(value: string): string {
  return `"${value.replace(/"/g, '\\"')}"`;
}

// Map a unified predicate type to its legacy task-query prefix. The task query
// path (autotag/embed/metadata via getMediaPathsByQueryFast) uses the legacy
// lexer, which understands tag/category/path/description/hash, AND/OR/NOT and
// parentheses. visual/similar/clip predicates have no legacy/SQL representation
// (they need the embedding backend), so they are omitted from task queries.
export const LEGACY_PREFIX: Partial<Record<Predicate['type'], string>> = {
  tag: 'tag:',
  category: 'category:',
  path: 'path:',
  description: 'description:',
  hash: 'hash:',
  orientation: 'orientation:',
  // Face-presence filter (faces:ungrouped) — the server task lexer compiles
  // it to an EXISTS over the face table (media/search.go).
  faces: 'faces:',
  // Duplicate-candidate groups (dupe:<id> | pending | any) — media/search.go
  // compiles it to an EXISTS over duplicate_member.
  dupe: 'dupe:',
};

// Predicate types whose unified-query semantics are a substring match (the
// client filters with LIKE '%value%' — see query/types.ts). The server's task
// lexer only produces a LIKE when the value contains a wildcard, so these must
// be serialized as '*value*'; a bare value would be an exact `=` match.
const SUBSTRING_TYPES = new Set<Predicate['type']>([
  'path',
  'description',
  'hash',
]);

function legacyClause(p: Predicate): string | null {
  const prefix = LEGACY_PREFIX[p.type];
  if (!prefix || !p.value) return null;
  const value = SUBSTRING_TYPES.has(p.type) ? `*${p.value}*` : p.value;
  const clause = `${prefix}${quoteValue(value)}`;
  return p.exclude ? `NOT ${clause}` : clause;
}

// Serialize the unified query predicates into the legacy task-query string,
// mirroring BuildMediaQuery's LEFT-ASSOCIATIVE per-predicate join composition
// (parenthesized so the legacy parser's precedence matches the unified query).
// This is what makes context-menu task actions operate on EXACTLY the media the
// search input shows — not just the include-tags. Returns "" when no predicate
// is representable (e.g. filesystem browsing, or a visual-only query).
export function buildLegacyQuery(
  predicates: Predicate[],
  filteringMode: string
): string {
  const defaultJoin = filteringMode === 'OR' ? 'OR' : 'AND'; // EXCLUSIVE -> AND
  let expr = '';
  for (const p of predicates) {
    const clause = legacyClause(p);
    if (!clause) continue;
    if (!expr) {
      expr = clause;
      continue;
    }
    const join = p.join === 'AND' || p.join === 'OR' ? p.join : defaultJoin;
    expr = `(${expr} ${join} ${clause})`;
  }
  return expr;
}

/** If initialFile is a media file path, return its parent directory; otherwise return as-is. */
export function getDirFromInitialFile(initialFile: string): string {
  const lastSegment = initialFile.split(/[/\\]/).pop() || '';
  if (lastSegment.includes('.')) {
    const sep = initialFile.includes('\\') ? '\\' : '/';
    const idx = initialFile.lastIndexOf(sep);
    let dir = idx > 0 ? initialFile.slice(0, idx) : initialFile;
    // Ensure Windows drive-letter roots keep their trailing separator (e.g. "D:" → "D:\")
    if (/^[A-Za-z]:$/.test(dir)) {
      dir += sep;
    }
    return dir;
  }
  return initialFile;
}

/**
 * Build the path query for a filesystem-loaded library context so it matches
 * the *current* list view.
 *
 * - Non-recursive: `pathdir:"dir"` matches files directly inside the directory
 *   only (server expands it to `LIKE 'dir/%' AND NOT LIKE 'dir/%/%'`).
 * - Recursive: the list view includes files from every subdirectory, so the
 *   query must match all paths *under* the directory. We emit a trailing-`*`
 *   wildcard, which the server's query lexer turns into a prefixed LIKE
 *   (`path:"dir/*"` → `m.path LIKE 'dir/%'`) — exactly the nested rows the
 *   `pathdir` form deliberately excludes via its `NOT LIKE 'dir/%/%'` clause.
 */
export function buildLibraryPathQuery(
  initialFile: string,
  recursive: boolean
): string {
  const dir = getDirFromInitialFile(initialFile);
  if (!recursive) {
    return `pathdir:"${dir}"`;
  }
  const sep = dir.includes('\\') ? '\\' : '/';
  const base = dir.endsWith(sep) ? dir : dir + sep;
  return `path:"${base}*"`;
}
