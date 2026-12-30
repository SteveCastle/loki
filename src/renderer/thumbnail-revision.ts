import { useSyncExternalStore } from 'react';
import { normalizePath } from './media-changes';

// Regeneration rewrites the same preview files. Change both the preview query
// key and the media URL, including for virtualized tiles mounted later.
const revisions = new Map<string, number>();
const listeners = new Set<() => void>();
let revision = 0;

export function refreshThumbnails(paths: string[]) {
  if (!paths.length) return;
  revision = Math.max(Date.now(), revision + 1);
  for (const path of paths) revisions.set(normalizePath(path), revision);
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useThumbnailRevision(path: string) {
  const key = normalizePath(path);
  return useSyncExternalStore(subscribe, () => revisions.get(key) ?? 0);
}
