import { useSyncExternalStore } from 'react';
import {
  DINO,
  SIGLIP,
  includesSpeech,
  momentScopes,
  preferredFrameModel,
  type MomentScope,
  type SearchMode,
  type VideoScope,
} from './moments';

export const SEARCH_OPTIONS_KEY = 'loki.media.searchOptions';

interface SearchOptions {
  meaning: boolean;
  mode: SearchMode;
  video: VideoScope;
  frameModel?: string;
  refine: boolean;
}

function parse(raw: string | null): SearchOptions {
  let saved: Partial<SearchOptions> = {};
  try {
    saved = JSON.parse(raw ?? '{}') ?? {};
  } catch {
    // Corrupt or older preferences should never block opening the palette.
  }
  return {
    meaning: saved.meaning === true,
    mode:
      saved.mode === 'photo' || saved.mode === 'video'
        ? saved.mode
        : 'everything',
    video:
      saved.video && momentScopes.includes(saved.video) ? saved.video : 'all',
    frameModel:
      saved.frameModel === DINO || saved.frameModel === SIGLIP
        ? saved.frameModel
        : undefined,
    refine: saved.refine !== false,
  };
}

// The taxonomy sidebar and the command palette may both be mounted.
// A storage event only reaches other windows, so also notify local readers.
const listeners = new Set<() => void>();
let snapshot = parse(null);
let serialized: string | null = null;

export function searchOptions(): SearchOptions {
  try {
    const raw = localStorage.getItem(SEARCH_OPTIONS_KEY);
    if (raw !== serialized) {
      serialized = raw;
      snapshot = parse(raw);
    }
  } catch {
    // Use the session copy if browser storage is unavailable.
  }
  return snapshot;
}

function syncStorage(event: StorageEvent) {
  if (event.key !== SEARCH_OPTIONS_KEY && event.key !== null) return;
  searchOptions();
  listeners.forEach((notify) => notify());
}

function subscribe(listener: () => void) {
  if (listeners.size === 0) {
    searchOptions();
    window.addEventListener('storage', syncStorage);
  }
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0)
      window.removeEventListener('storage', syncStorage);
  };
}

// Avoid synchronous storage reads on every keystroke or pointer update.
function getSnapshot() {
  return listeners.size ? snapshot : searchOptions();
}

export function useSearchOptions() {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

export function rememberSearch(patch: Partial<SearchOptions>) {
  const next = JSON.stringify({ ...searchOptions(), ...patch });
  snapshot = parse(next);
  try {
    localStorage.setItem(SEARCH_OPTIONS_KEY, next);
    serialized = next;
  } catch {
    // Keep the in-memory change even if the storage quota was exceeded.
  }
  listeners.forEach((notify) => notify());
}

// Both search controls keep the last video settings when switching modes.
export function rememberSearchScope(
  scope?: MomentScope,
  frameModel?: string,
  refine?: boolean
) {
  rememberSearch({
    mode: scope === 'everything' ? 'everything' : scope ? 'video' : 'photo',
    ...(scope && scope !== 'everything' && { video: scope }),
    ...(frameModel && { frameModel }),
    ...(refine !== undefined && { refine }),
  });
}

export function savedScope(
  options: SearchOptions,
  text: boolean
): MomentScope | undefined {
  if (options.mode === 'photo') return undefined;
  if (options.mode === 'everything') return 'everything';
  return !text && includesSpeech(options.video) ? 'both' : options.video;
}

// Apply preferences only to fresh searches. Restoring a query from history
// must keep its exact scope, model, reference timestamp and refinement.
export function referenceOptions() {
  const options = searchOptions();
  const scope = savedScope(options, false);
  if (!scope) return {};
  return {
    scope,
    frameModel: options.frameModel ?? preferredFrameModel(),
    ...(options.refine ? {} : { refine: false }),
  };
}
