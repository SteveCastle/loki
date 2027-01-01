// Platform abstraction layer
// Detects Electron vs Web and routes calls accordingly
import { PreviewScheduler } from '../preview-scheduler';

export const isElectron =
  typeof window !== 'undefined' &&
  typeof (window as any).electron !== 'undefined';

// A reference picker window (components/scene/pick-bridge.ts): the viewer booted
// with ?pick=<request> to choose media for another window. It restores the last
// session to browse from but never writes it back, so picking can't move the
// viewer the user came from.
export const isPickerWindow =
  typeof window !== 'undefined' &&
  new URLSearchParams(window.location.search).has('pick');

// Base URL of the local Lowkey Media Server (job queue, deps, AI tasks).
// In web mode the SPA is served by that same server, so relative URLs work
// and this is ''. In Electron the preload discovers the configured port
// (LOWKEY_PORT env > the server's config.json > default 10111 "L0K1") and
// exposes the base; fall back to the default if the preload predates it.
export const mediaServerBase: string = isElectron
  ? (window as any).electron?.mediaServerBase || 'http://localhost:10111'
  : '';

// Whether the local media server appears to be INSTALLED (its config.json
// exists — the Go server writes one on first run — or LOWKEY_PORT points at
// one explicitly). Distinguishes "not installed" from "installed but not
// running" in server-dependent UI. Web mode is served BY the server, so it is
// always true there; older preloads don't expose the flag, in which case we
// default to true so the UI never claims "not installed" without evidence.
export const mediaServerConfigured: boolean = isElectron
  ? ((window as any).electron?.mediaServerConfigured ?? true)
  : true;

export const capabilities = {
  fileSystemAccess: true,
  clipboard: isElectron,
  windowControls: isElectron,
  autoUpdate: isElectron,
  shutdown: isElectron,
  // Visual similarity search requires the media-server embedding backend;
  // it is unavailable in the local-only Electron path.
  visualSearch: !isElectron,
  regionCapture: isElectron,
  // HLS streaming is served by the media server (see hlsUrl); the Electron
  // app plays files directly, so the setting is hidden and forced off there.
  hlsStreaming: !isElectron,
};

// Diagnostics: forward renderer errors/load failures to the main-process file
// logger (app-log.jsonl) in Electron; in web mode just log to the console.
export interface RendererLogEntry {
  level?: 'error' | 'warn' | 'info';
  scope: string;
  message: string;
  data?: unknown;
  error?: unknown;
}

export function logEvent(entry: RendererLogEntry): void {
  try {
    if (isElectron && (window as any).electron?.logEvent) {
      (window as any).electron.logEvent({
        ...entry,
        error:
          entry.error instanceof Error
            ? {
                name: entry.error.name,
                message: entry.error.message,
                stack: entry.error.stack,
              }
            : entry.error,
      });
    } else {
      // eslint-disable-next-line no-console
      console.error('[log]', entry.scope, entry.message, entry.error ?? '');
    }
  } catch {
    // never let logging throw
  }
}

// Channels whose handler living in the main process could, in a pathological
// state, never settle (e.g. a DB lock SQLite doesn't time out). A renderer-side
// backstop converts that into a rejection so the XState machine's onError fires
// instead of spinning forever. Generous values: this is a safety net, not the
// primary timeout (those live in the main process). load-files is intentionally
// absent — recursive scans of huge trees are legitimately long; its hang case
// is handled at the source by the child-process inactivity watchdog.
const INVOKE_TIMEOUT_MS: Record<string, number> = {
  'load-db': 75_000,
};

// In-flight visual query (Electron path): newest query aborts the previous
// one so re-runs can't stack sockets against the media-server origin.
let visualQueryAbortRef: AbortController | null = null;
// In-flight library query (web path): same latest-wins contract.
let webQueryAbortRef: AbortController | null = null;

// A library query that was superseded by a newer one or cancelled by the user.
// Not a failure: the machine has already moved on, so callers must not toast.
export class QueryCancelledError extends Error {
  constructor() {
    super('Search cancelled');
    this.name = 'QueryCancelledError';
  }
}
export const isQueryCancelled = (err: unknown): boolean =>
  (err as { name?: string })?.name === 'QueryCancelledError';

function invokeTimeout<T>(channel: string, promise: Promise<T>): Promise<T> {
  const ms = INVOKE_TIMEOUT_MS[channel];
  if (!ms) return promise;
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`invoke('${channel}') timed out after ${ms}ms`));
    }, ms);
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      }
    );
  });
}

// ---- Types ----

type ThumbnailCache =
  | 'thumbnail_path_100'
  | 'thumbnail_path_600'
  | 'thumbnail_path_1200';
type ImageCache = 'thumbnail_path_1200' | 'thumbnail_path_600' | false;

export interface ThumbnailInfo {
  cache: ThumbnailCache;
  path: string;
  exists: boolean;
  size: number;
}

interface GifMetadata {
  frameCount: number;
  duration: number;
}

// ---- Helpers for web mode ----

function authFetch(url: string, opts: RequestInit = {}): Promise<Response> {
  return fetch(url, { ...opts, credentials: 'include' });
}

async function handleResponse(res: Response): Promise<any> {
  if (res.status === 401) {
    window.location.href = '/login';
    return;
  }
  if (res.status === 501) throw new Error('Not available in web mode');
  if (!res.ok) {
    const data = await res.json().catch(() => undefined);
    throw new Error(data?.error || `API error: ${res.status}`);
  }
  const text = await res.text();
  return text ? JSON.parse(text) : undefined;
}

function jsonPost(url: string, body: any, signal?: AbortSignal): Promise<any> {
  return authFetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  }).then(handleResponse);
}

function jsonPut(url: string, body: any): Promise<any> {
  return authFetch(url, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).then(handleResponse);
}

function jsonDelete(url: string, body: any): Promise<any> {
  return authFetch(url, {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).then(handleResponse);
}

// ---- Channel-to-endpoint mapping (web mode only) ----

interface EndpointMapping {
  url: string;
  method: string;
  argsToBody: (args: unknown[]) => any;
}

function channelToEndpoint(channel: string): EndpointMapping | null {
  const map: Record<string, EndpointMapping> = {
    'load-file-metadata': {
      url: '/api/media/metadata',
      method: 'POST',
      argsToBody: (args) => ({ path: args[0] }),
    },
    'load-tags-by-media-path': {
      url: '/api/media/tags',
      method: 'POST',
      // Callers pass either an item object ({ path }) or a bare path string.
      argsToBody: (args) => ({
        path: (args[0] as { path?: string })?.path ?? args[0],
      }),
    },
    'update-description': {
      url: '/api/media/description',
      method: 'PUT',
      argsToBody: (args) => ({ path: args[0], description: args[1] }),
    },
    // An image's captured text (the media transcript column).
    'update-transcript': {
      url: '/api/media/transcript',
      method: 'POST',
      argsToBody: (args) => ({ path: args[0], transcript: args[1] }),
    },
    // record-battle args: [winnerPath, loserPath, outcome?]
    'record-battle': {
      url: '/api/media/battle',
      method: 'POST',
      argsToBody: (args) => ({
        winnerPath: args[0],
        loserPath: args[1],
        outcome: args[2],
      }),
    },
    'delete-file': {
      url: '/api/media/delete',
      method: 'DELETE',
      argsToBody: (args) => ({ path: args[0] }),
    },
    // Erase a path's database rows without touching the file — the cleanup for
    // media that can no longer be loaded.
    'forget-media': {
      url: '/api/media/forget',
      method: 'POST',
      argsToBody: (args) => ({ path: args[0] }),
    },
    // Consolidate tags/embeddings/transcript from a multi-selection onto its
    // first item (synchronous, additive — no job, nothing deleted).
    'merge-item-metadata': {
      url: '/api/media/merge-metadata',
      method: 'POST',
      argsToBody: (args) => ({ paths: args[0] }),
    },
    // Re-point every database reference after a file moved on disk.
    // move-media args: [from, to, prefix?, dryRun?]
    'move-media': {
      url: '/api/media/move',
      method: 'POST',
      argsToBody: (args) => ({
        from: args[0],
        to: args[1],
        prefix: !!args[2],
        dryRun: !!args[3],
      }),
    },
    'load-categories': {
      url: '/api/taxonomy/categories',
      method: 'GET',
      argsToBody: () => null,
    },
    'load-category-tags': {
      url: '/api/taxonomy/tags',
      // For GET we treat the returned object as query string params.
      method: 'GET',
      argsToBody: (args) => ({ category: args[0] }),
    },
    'load-all-tags': {
      url: '/api/taxonomy/tags',
      method: 'GET',
      // args[0] is an optional list of categories to leave out (the command
      // palette excludes "Suggested"). Sent comma-separated so the server can
      // filter in SQL; a server that ignores it just returns everything and the
      // client-side applyScope pass trims it. See search/tag-scopes.ts.
      argsToBody: (args) => {
        const exclude = Array.isArray(args?.[0]) ? (args[0] as string[]) : [];
        return exclude.length ? { excludeCategory: exclude.join(',') } : null;
      },
    },
    // Full detail for one tag (description included). The all-tags list is
    // deliberately thin, so anything needing a description asks per tag.
    'get-tag': {
      url: '/api/taxonomy/tag',
      method: 'GET',
      argsToBody: (args) => ({ label: args[0] }),
    },
    'get-category-count': {
      url: '/api/taxonomy/category-count',
      method: 'GET',
      argsToBody: (args) => ({ category: args[0], cap: args[1] }),
    },
    'create-tag': {
      url: '/api/tags',
      method: 'POST',
      argsToBody: (args) => ({
        label: args[0],
        categoryLabel: args[1],
        weight: args[2],
      }),
    },
    'rename-tag': {
      url: '/api/tags/rename',
      method: 'PUT',
      argsToBody: (args) => ({ label: args[0], newLabel: args[1] }),
    },
    'move-tag': {
      url: '/api/tags/move',
      method: 'PUT',
      argsToBody: (args) => ({ label: args[0], categoryLabel: args[1] }),
    },
    'delete-tag': {
      url: '/api/tags',
      method: 'DELETE',
      argsToBody: (args) => ({ label: args[0] }),
    },
    'order-tags': {
      url: '/api/tags/order',
      method: 'PUT',
      argsToBody: (args) => ({ labels: args[0] }),
    },
    'update-tag-weight': {
      url: '/api/tags/weight',
      method: 'PUT',
      argsToBody: (args) => ({ label: args[0], weight: args[1] }),
    },
    // update-timestamp args: [mediaPath, tagLabel, oldTimestamp, newTimestamp]
    'update-timestamp': {
      url: '/api/tags/timestamp',
      method: 'PUT',
      argsToBody: (args) => ({
        mediaPath: args[0],
        tagLabel: args[1],
        oldTimestamp: args[2],
        newTimestamp: args[3],
      }),
    },
    // remove-timestamp args: [mediaPath, tagLabel, timestamp]
    'remove-timestamp': {
      url: '/api/tags/timestamp',
      method: 'DELETE',
      argsToBody: (args) => ({
        mediaPath: args[0],
        tagLabel: args[1],
        timestamp: args[2],
      }),
    },
    'create-category': {
      url: '/api/categories',
      method: 'POST',
      argsToBody: (args) => ({ label: args[0], weight: args[1] }),
    },
    'rename-category': {
      url: '/api/categories/rename',
      method: 'PUT',
      argsToBody: (args) => ({ label: args[0], newLabel: args[1] }),
    },
    'update-category-tag-view-mode': {
      url: '/api/categories/tag-view-mode',
      method: 'PUT',
      argsToBody: (args) => ({ label: args[0], mode: args[1] }),
    },
    'update-category-tag-grouping': {
      url: '/api/categories/tag-grouping',
      method: 'PUT',
      argsToBody: (args) => ({ label: args[0], mode: args[1] }),
    },
    'update-category-thumbnail-shape': {
      url: '/api/categories/thumbnail-shape',
      method: 'PUT',
      argsToBody: (args) => ({ label: args[0], shape: args[1] }),
    },
    // Tag groups: a visual level between a category and its tags.
    'load-tag-groups': {
      url: '/api/taxonomy/groups',
      method: 'GET',
      argsToBody: (args) => ({ category: args[0] }),
    },
    'create-tag-group': {
      url: '/api/tag-groups',
      method: 'POST',
      argsToBody: (args) => ({ categoryLabel: args[0], label: args[1] }),
    },
    'rename-tag-group': {
      url: '/api/tag-groups/rename',
      method: 'PUT',
      argsToBody: (args) => ({
        categoryLabel: args[0],
        label: args[1],
        newLabel: args[2],
      }),
    },
    'delete-tag-group': {
      url: '/api/tag-groups',
      method: 'DELETE',
      argsToBody: (args) => ({ categoryLabel: args[0], label: args[1] }),
    },
    'update-tag-group-weight': {
      url: '/api/tag-groups/weight',
      method: 'PUT',
      argsToBody: (args) => ({
        categoryLabel: args[0],
        label: args[1],
        weight: args[2],
      }),
    },
    'update-tag-group-hidden': {
      url: '/api/tag-groups/hidden',
      method: 'PUT',
      argsToBody: (args) => ({
        categoryLabel: args[0],
        label: args[1],
        hidden: !!args[2],
      }),
    },
    // mode null follows the category's tag view mode.
    'update-tag-group-view-mode': {
      url: '/api/tag-groups/view-mode',
      method: 'PUT',
      argsToBody: (args) => ({
        categoryLabel: args[0],
        label: args[1],
        viewMode: args[2] ?? '',
      }),
    },
    // groupLabel null ungroups the tag.
    'set-tag-group': {
      url: '/api/tags/group',
      method: 'PUT',
      argsToBody: (args) => ({ label: args[0], groupLabel: args[1] ?? '' }),
    },
    'delete-category': {
      url: '/api/categories',
      method: 'DELETE',
      argsToBody: (args) => ({ label: args[0] }),
    },
    // create-assignment args: [mediaPaths, tagLabel, categoryLabel, timeStamp, applyTagPreview, timeStamps?]
    'create-assignment': {
      url: '/api/assignments',
      method: 'POST',
      argsToBody: (args) => ({
        mediaPaths: args[0],
        tagLabel: args[1],
        categoryLabel: args[2],
        timeStamp: args[3],
        applyTagPreview: args[4],
        timeStamps: args[5],
      }),
    },
    // delete-assignment args: [mediaPath: string, tag: {tag_label, time_stamp}]
    'delete-assignment': {
      url: '/api/assignments',
      method: 'DELETE',
      argsToBody: (args) => ({
        mediaPath: args[0],
        tag: args[1], // object with tag_label and time_stamp
      }),
    },
    // update-assignment-weight args: [mediaPath, tagLabel, weight, mediaTimeStamp?]
    'update-assignment-weight': {
      url: '/api/assignments/weight',
      method: 'PUT',
      argsToBody: (args) => ({
        mediaPath: args[0],
        tagLabel: args[1],
        weight: args[2],
        mediaTimeStamp: args[3],
      }),
    },
    'load-db': {
      url: '/api/db/load',
      method: 'POST',
      argsToBody: (args) => ({ path: args[0] }),
    },
    'load-files': {
      url: '/api/fs/scan',
      method: 'POST',
      argsToBody: (args) => ({ path: args[0], recursive: args[2] ?? false }),
    },
  };
  return map[channel] ?? null;
}

// ---- Core platform functions ----

export let invoke: (channel: string, args?: unknown[]) => Promise<any>;
export let send: (channel: string, args?: unknown[]) => void;
export let on: (
  channel: string,
  callback: (...args: unknown[]) => void
) => () => void;
export let mediaUrl: (path: string, version?: string | number) => string;
// Stream web search previews from the source's thumbnail endpoint. A direct
// cache path could expire or be outside the viewer's permitted media roots.
export const searchPreviewUrl = isElectron
  ? null
  : (path: string, cache: string, ts: number, version: number) =>
      `/media/thumbnail?path=${encodeURIComponent(path)}&cache=${cache}&ts=${ts}&searchPreview=1` +
      (version ? `&v=${version}` : '');
export let hlsUrl: ((path: string) => string) | null;
/** Converted copies of videos the browser can't decode (main/playable-video.ts).
 * Null on the web, where HLS does that job. */
export let playableVideo: {
  lookup: (path: string) => Promise<
    { status: 'ready'; path: string } | { status: 'missing' | 'failed' | 'needed' }
  >;
  open: (
    path: string
  ) => Promise<{ status: 'ready'; path: string } | { status: 'missing' | 'failed' }>;
  cancel: (path: string) => void;
} | null = null;

export let appArgs: {
  dbPath?: string;
  filePath?: string;
  appUserData?: string;
  /** Set by the Electron preload; joins renderer startup marks to the main
   * process timeline in app-log.jsonl. Absent in web mode. */
  bootId?: string;
  appVersion?: string;
  /** A window opened on one file (Electron secondary window, web `?file=`):
   * starts with the detail panel full-window. */
  openedForFile?: boolean;
};

export let store: {
  get(key: string, defaultValue?: any): any;
  set(key: string, value: any): void;
  getMany(pairs: [string, any][]): Record<string, any>;
};

export let sessionStore: {
  get(key: string): Promise<any>;
  set(key: string, value: any): Promise<void>;
  getAll(): Promise<any>;
  setMany(entries: Record<string, any>): Promise<void>;
  clear(): Promise<void>;
  clearKeys(keys: string[]): Promise<void>;
  flush(): Promise<void>;
};

export let transcript: {
  loadTranscript(filePath: string): Promise<any>;
  modifyTranscript(input: any): Promise<any>;
  deleteTranscriptCue(input: { mediaPath: string; cueIndex: number }): Promise<boolean>;
  insertTranscriptCue(input: {
    mediaPath: string;
    startTime: string;
    endTime: string;
    text?: string;
  }): Promise<number>;
};

// ---- Typed wrappers ----

export let loadMediaFromDB: (
  tags: string[],
  mode?: string
) => Promise<any>;

export let loadMediaByDescriptionSearch: (
  description: string,
  tags?: string[],
  filteringMode?: string
) => Promise<any>;

export let loadMediaByQuery: (
  predicates: import('./query/types').Predicate[],
  mode?: string,
  authToken?: string | null
) => Promise<any>;

// Stop the in-flight library query (both the SQL scan and a visual request).
// Safe to call when nothing is running.
export let cancelMediaQuery: () => void;

export let fetchMediaPreview: (
  path: string,
  cache: ImageCache,
  timeStamp?: number,
  // Tiles provide a signal so leaving the viewport relinquishes their slot.
  signal?: AbortSignal,
  searchPreview?: boolean
) => Promise<string | null>;

// A React Query hit may never reach a generator. Report actual playback,
// coalescing rapid remounts into bounded best-effort batches.
const displayed = new Map<string, {path: string; cache: string; timeStamp: number; searchPreview: boolean}>();
let touchTimer: ReturnType<typeof setTimeout> | undefined;
export function reportThumbnailAccess(path: string, cache: ThumbnailCache | false, timeStamp = 0, searchPreview = false) {
  if (!cache) return;
  const item = { path, cache, timeStamp, searchPreview };
  displayed.set(JSON.stringify(item), item);
  if (displayed.size >= 128) sendAccess();
  else if (!touchTimer) touchTimer = setTimeout(sendAccess, 1000);
}

function sendAccess() {
  clearTimeout(touchTimer);
  touchTimer = undefined;
  const items = Array.from(displayed.values());
  displayed.clear();
  if (isElectron) window.electron.touchMediaPreviews?.(items);
  else void authFetch('/api/thumbnails/access', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ items }),
  }).catch(() => undefined);
}

export let fetchTagPreview: (tag: string) => Promise<string | null>;

export let fetchTagCount: (tag: string) => Promise<number>;

export let listThumbnails: (
  filePath: string
) => Promise<ThumbnailInfo[]>;

export let regenerateThumbnail: (
  filePath: string,
  cache: ThumbnailCache,
  timeStamp?: number
) => Promise<string>;

export let getGifMetadata: (
  filePath: string
) => Promise<GifMetadata | null>;

export let findSubtitle: (
  videoPath: string
) => Promise<{ ext: 'srt' | 'vtt'; content: string } | null>;

export let captureRegion:
  | ((rect: { x: number; y: number; width: number; height: number }) => Promise<Uint8Array | null>)
  | undefined;

// ---- Platform initialization ----

if (isElectron) {
  // Electron mode: delegate to window.electron.*
  invoke = (channel, args) => {
    const p = window.electron.ipcRenderer.invoke(channel as any, args ?? []);
    return invokeTimeout(channel, p).catch((err) => {
      // Record every failed/timed-out IPC call so a stuck load leaves a trail
      // in app-log.jsonl. Re-throw so existing onError handling is unchanged.
      logEvent({
        scope: `invoke:${channel}`,
        message: `invoke('${channel}') failed`,
        error: err,
      });
      throw err;
    });
  };
  send = (channel, args) =>
    window.electron.ipcRenderer.sendMessage(channel as any, args ?? []);
  on = (channel, cb) => window.electron.ipcRenderer.on(channel, cb) ?? (() => {});
  mediaUrl = (path, version) =>
    window.electron.url.format({
      protocol: 'gsm',
      pathname: path,
      search: version ? `?v=${version}` : undefined,
    });
  hlsUrl = null; // HLS not available in Electron mode (no Go server)
  playableVideo = {
    lookup: (path) =>
      window.electron.ipcRenderer.invoke('playable-video', [path, 'lookup']) as any,
    open: (path) =>
      window.electron.ipcRenderer.invoke('playable-video', [path]) as any,
    cancel: (path) => {
      window.electron.ipcRenderer.invoke('cancel-playable-video', [path]);
    },
  };
  appArgs = (window as any).appArgs ?? {};
  store = window.electron.store;
  sessionStore = window.electron.sessionStore;
  transcript = window.electron.transcript;
  loadMediaFromDB = window.electron.loadMediaFromDB as any;
  loadMediaByDescriptionSearch = window.electron.loadMediaByDescriptionSearch;
  const electronLoadMediaByQuery = window.electron.loadMediaByQuery as any;
  loadMediaByQuery = async (predicates, mode = 'AND', authToken) => {
    // Match the server's guard (loki_api.go): only a visual predicate with a
    // non-empty value is resolved via the embedding backend, so only route
    // (and require auth) when there's actually a visual query to run.
    const hasVisual = predicates.some(
      (p) =>
        (p.type === 'similar' ||
          p.type === 'visual' ||
          p.type === 'clip' ||
          p.type === 'face') &&
        p.value !== ''
    );
    if (!hasVisual) {
      // Normal queries stay on the fast local SQLite path. Main runs them on
      // an interruptible per-window lane and answers a superseded/cancelled
      // request with { cancelled: true } (media-query-lanes.ts).
      const res = await electronLoadMediaByQuery(predicates, mode);
      if (res?.cancelled) throw new QueryCancelledError();
      return res;
    }
    // Visual similarity needs the embedding backend, which only the media
    // server has. Electron and the server share the same SQLite DB, so we
    // route just these queries to the local server. Requires being logged in.
    if (!authToken) {
      throw new Error(
        'Visual search requires logging in to the local media server.'
      );
    }
    // Latest-wins: abort any still-running visual query before starting a new
    // one, and cap each at 2 minutes. Without this, every re-run (blend slider
    // commits, rapid chip edits) stacked another in-flight request — and since
    // Chromium allows only 6 connections per origin, a few slow/hung queries
    // starved the socket pool and made the server look unreachable until the
    // app was restarted.
    visualQueryAbortRef?.abort();
    const controller = new AbortController();
    visualQueryAbortRef = controller;
    const timer = setTimeout(() => controller.abort(), 120_000);
    let res: Response;
    try {
      res = await fetch(`${mediaServerBase}/api/media/query`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${authToken}`,
        },
        body: JSON.stringify({ predicates, mode }),
        signal: controller.signal,
      });
    } catch (err) {
      if (controller.signal.aborted) {
        // Still the current controller → our own timeout fired; otherwise a
        // newer query or cancelMediaQuery() took the slot and aborted us.
        if (visualQueryAbortRef === controller) {
          throw new Error('Visual search timed out after 2 minutes.');
        }
        throw new QueryCancelledError();
      }
      throw err;
    } finally {
      clearTimeout(timer);
      if (visualQueryAbortRef === controller) visualQueryAbortRef = null;
    }
    if (!res.ok) {
      const detail = await res.json().catch(() => undefined);
      throw new Error(
        detail?.error || `Visual search failed (HTTP ${res.status}). Is the media server running?`
      );
    }
    const library = await res.json();
    return { library: library || [], cursor: 0 };
  };
  cancelMediaQuery = () => {
    const visual = visualQueryAbortRef;
    visualQueryAbortRef = null; // released first: the abort reads as a cancel
    visual?.abort();
    invoke('cancel-media-query', []).catch(() => undefined);
  };
  // An AbortSignal can't cross IPC. Each mounted consumer has its own ID.
  let nextPreviewId = 0;
  fetchMediaPreview = async (path, cache, timeStamp, signal, searchPreview) => {
    if (signal?.aborted) return null;
    if (!signal || !window.electron.cancelMediaPreview) {
      return searchPreview
        ? window.electron.fetchMediaPreview(path, cache, timeStamp, true)
        : window.electron.fetchMediaPreview(path, cache, timeStamp);
    }
    const id = String(++nextPreviewId);
    const cancel = () => window.electron.cancelMediaPreview(id);
    signal.addEventListener('abort', cancel, {once: true});
    try {
      return await window.electron.fetchMediaPreview(path, cache, timeStamp, !!searchPreview, id);
    } finally {
      signal.removeEventListener('abort', cancel);
    }
  };
  fetchTagPreview = window.electron.fetchTagPreview;
  fetchTagCount = window.electron.fetchTagCount;
  listThumbnails = window.electron.listThumbnails;
  regenerateThumbnail = window.electron.regenerateThumbnail;
  getGifMetadata = window.electron.getGifMetadata;
  findSubtitle = ((videoPath: string) =>
    window.electron.ipcRenderer.invoke('find-subtitle', [videoPath])) as any;
  captureRegion = (window.electron as any).captureRegion;
} else {
  // Web mode

  const urlParams = new URLSearchParams(window.location.search);
  appArgs = {
    dbPath: urlParams.get('db') ?? 'web', // Always truthy in web mode so state machine skips file selection
    filePath: urlParams.get('file') ?? undefined,
    openedForFile: !!urlParams.get('file'),
  };

  // Channels that are Electron-only and should silently return undefined
  const stubbedChannels = [
    'select-db',
    // Web scans are one HTTP request with no streaming; leaving the
    // loading state already discards the result.
    'cancel-load-files',
    'refresh-library', 'copy-file-into-clipboard',
    'check-for-updates',
  ];

  invoke = async (channel, args) => {
    // Special handling: file browser modal for select-directory and select-file
    if (channel === 'select-directory') {
      const { openFileBrowser } = await import('./components/controls/file-browser-modal');
      return openFileBrowser('directory');
    }
    if (channel === 'select-file') {
      const { openFileBrowser } = await import('./components/controls/file-browser-modal');
      return openFileBrowser('file');
    }
    // "Find Media": there is no native dialog in the browser, so the
    // server-backed file browser stands in. Returns the Electron handler's
    // shape — the caller turns it into a move-media call either way. Cancel
    // rejects; the caller treats that as "never mind".
    if (channel === 'select-new-path') {
      const { openFileBrowser } = await import('./components/controls/file-browser-modal');
      const newPath = await openFileBrowser('file');
      if (!newPath) return null;
      return {
        newPath,
        path: String(args?.[0] ?? ''),
        updateAll: !!args?.[1],
      };
    }

    if (stubbedChannels.includes(channel)) {
      console.warn(`[platform] Stubbed in web mode: ${channel}`);
      return undefined;
    }
    const mapping = channelToEndpoint(channel);
    if (!mapping) {
      console.warn(`[platform] Not implemented in web mode: ${channel}`);
      return undefined;
    }
    const body = mapping.argsToBody(args ?? []);
    if (mapping.method === 'GET') {
      // GET endpoints treat the returned object as URL query params.
      let url = mapping.url;
      if (body && typeof body === 'object') {
        const qs = new URLSearchParams();
        for (const [key, value] of Object.entries(body)) {
          if (value === undefined || value === null) continue;
          qs.append(key, String(value));
        }
        const q = qs.toString();
        if (q) url += `?${q}`;
      }
      return authFetch(url).then(handleResponse);
    }
    if (mapping.method === 'PUT') return jsonPut(mapping.url, body);
    if (mapping.method === 'DELETE') return jsonDelete(mapping.url, body);
    return jsonPost(mapping.url, body);
  };

  send = (channel, args) => {
    // Window controls, mapped to their closest browser equivalents. The
    // palette renders the same traffic-light buttons in both environments.
    if (channel === 'shutdown') {
      // "Close" the viewer: leave the SPA for the server's home page.
      window.location.href = '/';
      return;
    }
    if (channel === 'toggle-fullscreen') {
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
      } else {
        document.documentElement.requestFullscreen().catch(() => {});
      }
      return;
    }
    if (channel === 'minimize') {
      // No tab minimize exists; the palette draws this as the "windowed"
      // control, so restore from fullscreen when in it.
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
      }
      return;
    }
    if (channel === 'set-always-on-top') return;
    if (channel === 'open-external' && args?.[0]) {
      window.open(String(args[0]), '_blank');
      return;
    }
    invoke(channel, args).catch(() => {});
  };

  on = () => () => {};

  mediaUrl = (path, version) => {
    let qs = `path=${encodeURIComponent(path)}`;
    if (version) qs += `&v=${encodeURIComponent(String(version))}`;
    return `/media/file?${qs}`;
  };

  hlsUrl = (path) =>
    `/media/hls?path=${encodeURIComponent(path)}`;

  // Settings store: localStorage-backed for persistence across reloads
  const SETTINGS_KEY = 'loki-settings';
  let _settingsCache: Record<string, any> = {};
  try {
    const stored = localStorage.getItem(SETTINGS_KEY);
    if (stored) _settingsCache = JSON.parse(stored);
  } catch {}
  const _settingsLoaded = Promise.resolve();

  // Expose the settings loaded promise for boot sequence
  (window as any).__settingsLoaded = _settingsLoaded;

  const _persistSettings = () => {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(_settingsCache));
    } catch {}
  };

  store = {
    get: (key, defaultValue) => {
      const val = _settingsCache[key];
      return val !== undefined ? val : defaultValue;
    },
    set: (key, value) => {
      _settingsCache[key] = value;
      _persistSettings();
    },
    getMany: (pairs) => {
      const result: Record<string, any> = {};
      pairs.forEach(([k, def]) => {
        const val = _settingsCache[k];
        result[k] = val !== undefined ? val : def;
      });
      return result;
    },
  };

  // Session store: localStorage-backed for persistence across reloads
  const SESSION_KEY = 'loki-session';
  let _sessionCache: Record<string, any> = {};
  try {
    const stored = localStorage.getItem(SESSION_KEY);
    if (stored) _sessionCache = JSON.parse(stored);
  } catch {}

  // Persist only lightweight session keys (skip library/previous - too large for localStorage)
  const SESSION_PERSIST_KEYS = ['query', 'cursor'];
  let _sessionDirty = false;
  let _sessionTimer: ReturnType<typeof setTimeout> | null = null;
  const _persistSession = () => {
    try {
      const toSave: Record<string, any> = {};
      for (const key of SESSION_PERSIST_KEYS) {
        if (_sessionCache[key] !== undefined) toSave[key] = _sessionCache[key];
      }
      localStorage.setItem(SESSION_KEY, JSON.stringify(toSave));
      _sessionDirty = false;
    } catch {}
  };
  const _schedulePersist = () => {
    _sessionDirty = true;
    if (_sessionTimer) clearTimeout(_sessionTimer);
    _sessionTimer = setTimeout(_persistSession, 200);
  };

  sessionStore = {
    get: async (key) => {
      return _sessionCache[key];
    },
    set: async (key, value) => {
      _sessionCache[key] = value;
      _schedulePersist();
    },
    getAll: async () => {
      return { ..._sessionCache };
    },
    setMany: async (entries) => {
      Object.assign(_sessionCache, entries);
      _schedulePersist();
    },
    clear: async () => {
      _sessionCache = {};
      _persistSession();
    },
    clearKeys: async (keys) => {
      keys.forEach((k) => delete _sessionCache[k]);
      _schedulePersist();
    },
    flush: async () => {
      if (_sessionDirty) _persistSession();
    },
  };

  transcript = {
    loadTranscript: async () => {
      throw new Error('Transcripts not yet available in web mode');
    },
    modifyTranscript: async () => {
      throw new Error('Transcripts not yet available in web mode');
    },
    deleteTranscriptCue: async () => {
      throw new Error('Transcripts not yet available in web mode');
    },
    insertTranscriptCue: async () => {
      throw new Error('Transcripts not yet available in web mode');
    },
  };

  loadMediaFromDB = async (tags, mode = 'EXCLUSIVE') => {
    const library = await jsonPost('/api/media', { tags, mode });
    return { library: library || [], cursor: 0 };
  };

  loadMediaByDescriptionSearch = async (description, tags, filteringMode) => {
    const library = await jsonPost('/api/media/search', { description, tags, filteringMode });
    return { library: library || [], cursor: 0 };
  };

  loadMediaByQuery = async (predicates, mode = 'AND', _authToken) => {
    // Latest-wins: a re-run aborts the request it supersedes instead of
    // stacking sockets (the server's visual search honours the request
    // context, so it stops working on it too).
    webQueryAbortRef?.abort();
    const controller = new AbortController();
    webQueryAbortRef = controller;
    try {
      const library = await jsonPost(
        '/api/media/query',
        { predicates, mode },
        controller.signal
      );
      return { library: library || [], cursor: 0 };
    } catch (err) {
      if (controller.signal.aborted) throw new QueryCancelledError();
      throw err;
    } finally {
      if (webQueryAbortRef === controller) webQueryAbortRef = null;
    }
  };

  cancelMediaQuery = () => {
    const controller = webQueryAbortRef;
    webQueryAbortRef = null;
    controller?.abort();
  };

  const previews = new PreviewScheduler(10, 3);
  fetchMediaPreview = (path, cache, timeStamp, signal, searchPreview) =>
    previews.request(JSON.stringify([path, cache, timeStamp, !!searchPreview]), signal,
      (controller, background) => jsonPost(
        '/api/media/preview' + (background ? '?priority=background' : ''),
        { path, cache, timeStamp, searchPreview: searchPreview || undefined },
        controller
      ));

  fetchTagPreview = (tag) =>
    jsonPost('/api/tags/preview', { label: tag });

  fetchTagCount = (tag) =>
    jsonPost('/api/tags/count', { label: tag }).then((r: any) => r.count);

  listThumbnails = (filePath) =>
    jsonPost('/api/thumbnails', { path: filePath });

  regenerateThumbnail = (filePath, cache, timeStamp) =>
    jsonPost('/api/thumbnails/regenerate', {
      path: filePath,
      cache,
      timeStamp,
    });

  // The server gives the duration in seconds. The viewer times loops in
  // milliseconds, as the desktop app's reader gives them: read as they came,
  // every GIF looked a millisecond or two long and reported a loop on every
  // check.
  getGifMetadata = async (filePath) => {
    const metadata = await jsonPost('/api/media/gif-metadata', {
      path: filePath,
    });
    return metadata && { ...metadata, duration: metadata.duration * 1000 };
  };

  findSubtitle = async () => null;
}

// A picker window reads the session (to start where the viewer was) but every
// write is dropped: its browsing must not become the viewer's restored state.
if (isPickerWindow) {
  const readOnly = sessionStore;
  const ignore = async () => undefined;
  sessionStore = {
    get: (key) => readOnly.get(key),
    getAll: () => readOnly.getAll(),
    set: ignore,
    setMany: ignore,
    clear: ignore,
    clearKeys: ignore,
    flush: ignore,
  };
}

/**
 * Open a media file in a new viewer window, leaving this one untouched: the
 * new window boots on the file's folder with it selected, exactly as a
 * double-click launch would. Electron asks main for a window (a secondary
 * window with its own launch file); the web build opens a tab of the SPA
 * with `?file=`, keeping the current library selection (`db`).
 */
export function openInNewWindow(filePath: string): void {
  if (!filePath) return;
  if (isElectron) {
    send('open-media-window', [filePath]);
    return;
  }
  const url = new URL(window.location.href);
  url.search = '';
  url.hash = '';
  const db = new URLSearchParams(window.location.search).get('db');
  if (db) url.searchParams.set('db', db);
  url.searchParams.set('file', filePath);
  window.open(url.toString(), '_blank', 'noopener');
}
