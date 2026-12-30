// Multi-item selection for the context palette.
//
// Shift+right-click opens the palette anchored on an item. While it is open:
//   - shift+right-click on another item adds the whole visual range from the
//     anchor to that item (in the list's current filtered/sorted order);
//   - ctrl/cmd+click (or ctrl+right-click) toggles just that one item.
// Tasks launched from the palette then act on the accumulated path list,
// submitted as a newline-separated list rather than a query.

export type ExtendMode = 'range' | 'single';

// Library assignments store 0/NULL for the whole file and -1 for the first
// frame. Search hits already use real seconds, including zero. Selection
// keys, feedback and regeneration use undefined for the midpoint.
export function previewSeconds(seconds?: number | null, searchPreview = false) {
  if (seconds == null || (!searchPreview && seconds === 0)) return undefined;
  return seconds === -1 ? 0 : seconds;
}

// File actions operate on unique paths. Preview actions also distinguish
// multiple moments in the same file, and a temporary search preview from
// a timestamped tag at the same time. NUL cannot occur in a path.
export function previewKey(path: string, seconds?: number, searchPreview = false): string {
  if (seconds == null) return path;
  return `${path}\0${seconds}${searchPreview ? '\0search' : ''}`;
}

export function previewSource(key: string) {
  const [path, seconds, kind] = key.split('\0');
  return {
    path,
    timeStamp: seconds == null ? undefined : Number(seconds),
    searchPreview: kind === 'search' || undefined,
  };
}

/**
 * extendSelection returns the new selection after a modifier-click on `path`
 * (at display index `idx`) while the palette is open.
 *
 * Range mode walks `items` — the SAME filtered/sorted array the list renders,
 * so indices line up with what the user sees — from the anchor to the clicked
 * item, inclusive in either direction, and appends everything not already
 * selected (existing order preserved, no duplicates). Without a usable anchor
 * (palette opened from the detail view or the library background) it degrades
 * to a single add. Single mode toggles: clicking an already-selected item
 * removes it, so mis-clicks are correctable without starting over.
 */
export function extendSelection(
  existing: string[],
  mode: ExtendMode,
  anchorIdx: number | null,
  idx: number | undefined,
  path: string,
  items: Array<{ path: string; timeStamp?: number; momentStart?: number }>,
  timed = false
): string[] {
  const itemKey = (i: number) => {
    const item = items[i];
    if (!timed || !item) return item?.path;
    const search = item.momentStart != null;
    return previewKey(item.path, previewSeconds(item.timeStamp, search), search);
  };
  if (mode === 'single' || anchorIdx === null || typeof idx !== 'number') {
    const key =
      timed && idx != null && items[idx]?.path === path ? itemKey(idx) : path;
    if (mode === 'single' && existing.includes(key)) {
      return existing.filter((p) => p !== key);
    }
    return existing.includes(key) ? existing : [...existing, key];
  }
  const lo = Math.max(0, Math.min(anchorIdx, idx));
  const hi = Math.min(items.length - 1, Math.max(anchorIdx, idx));
  const have = new Set(existing);
  const added: string[] = [];
  for (let i = lo; i <= hi; i++) {
    const p = itemKey(i);
    if (p && !have.has(p)) {
      have.add(p);
      added.push(p);
    }
  }
  return added.length ? [...existing, ...added] : existing;
}
