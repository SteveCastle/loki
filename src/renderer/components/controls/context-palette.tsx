import React, {
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { useSelector } from '@xstate/react';
import { useQueryClient } from '@tanstack/react-query';
import useComponentSize from '@rehooks/component-size';
import { GlobalStateContext } from '../../state';
import { resultTagTime } from '../../tag-assignment';
import {
  capabilities,
  mediaServerBase,
  isElectron,
  invoke,
  send,
  store,
} from '../../platform';
import { TEXT_CAPTURE_LANGUAGES } from '../metadata/text-capture';
import { subscribeStream, streamConnected } from '../../stream-bus';
import { onIdleAfterFirstPaint } from '../../first-paint';
import { displayTagLabel } from '../../tag-display';
import {
  previewKey,
  previewSeconds,
  previewSource,
} from '../../context-selection';
import type { FeedbackSource } from '../../query/tag-concepts';
import type { Predicate } from '../../query/types';
import useOnClickOutside from '../../hooks/useOnClickOutside';
import { absorbNextClick } from '../../absorb-next-click';
import filter from '../../filter';
import { ScenePickPaletteSection } from '../scene/pick-banner';
import LoginWidget from './login-widget';
import SelectionTags from './selection-tags';
import {
  getDirFromInitialFile,
  buildLibraryPathQuery,
  buildLegacyQuery,
  isIndexableVideo,
  isIndexableImage,
  jobPaths,
  quoteValue,
  LEGACY_PREFIX,
} from './context-query';
import {
  addOrMergeSimilarityPredicate,
  groupSimilarPredicate,
} from '../../query/reducer';
import {
  changeMomentScope,
  isMomentSource,
  referenceQuery,
  readIndexOptions,
} from '../../query/moments';
import { referenceOptions } from '../../query/search-preferences';
import { ReferenceSearchMode } from '../query-input/search-mode';
import VideoIndexOptions from './video-moments';
import {
  allTracks,
  generationRequest,
  planGeneration,
  savedTracks,
  TRACKS_KEY,
  videoJobs,
  type TargetKind,
  type VideoTracks,
} from './index-plan';
import ConceptActions from './concept-actions';
import ContextTabs, { type ContextTab } from './context-tabs';
import { FileTypes, getFileType } from '../../../file-types';
import CopyThumbnails from './copy-thumbnails';
import FileThumbnails from './file-thumbnails';
import { updateCache } from './thumbnail-cache';
import {
  fetchStatus,
  startModelDownload,
  isDownloadableState,
  isDownloadingState,
  type DepStatus,
} from '../../onboarding/api';
import {
  TASK_REQUIREMENTS,
  depsApiBase,
  fmtSize,
} from '../../onboarding/requirements';
import { DREAM_ENABLED } from '../../features';
import TransformSection from '../transform/transform-section';
import { GlyphScene } from '../transform/icons';
import { canStartScene, openSceneEditor } from '../scene/launch';
import { mediaKind, type IntentId } from '../transform/intents';
import {
  openTransformFlow,
  templateSettings,
  type PromptTemplate,
} from '../transform/store';
import { openTrainLora } from '../train-lora/store';
import { isTrainImage } from '../train-lora/plan';
import SavedPicker, { type SavedWorkflow } from './saved-picker';
import './context-palette.css';

// Media types Lowkey Studio can actually import (mirrors the importFiles
// filter in studio/app.js — video, image, gif). Gates the "Open in Studio"
// action so it never launches on e.g. an audio file it would silently drop.
const STUDIO_MEDIA_RE =
  /\.(mp4|webm|mov|mkv|avi|m4v|flv|gif|jpe?g|jfif|png|webp|avif|bmp)$/i;

// Still images the desktop wallpaper can be set from.
const WALLPAPER_MEDIA_RE = /\.(jpe?g|jfif|png|webp|avif|bmp)$/i;

// Generation mode for the metadata chips. `missing` only fills gaps; `all`
// replaces existing metadata (passes `--overwrite`). The mode is chosen once
// via the panel-wide toggle and applied to whichever chip is clicked.
type GenMode = 'missing' | 'all';

// What the palette's jobs act on.
//
// `selection` is the discrete right-clicked file (plus anything shift/ctrl-
// clicked into it) and is submitted as an explicit path list. `library` widens
// to the whole current library view and is submitted as a base64 query — the
// only form that can address more media than the client has loaded, and the
// only way to run a job over an entire tag/filter/directory at once.
//
// Before the multi-select palette, item right-clicks implicitly targeted the
// library whenever the item wasn't under the cursor; now every item right-click
// targets that file, so this toggle is how the library-wide scope is reached.
type Scope = 'selection' | 'library';

type MetadataType = {
  label: string;
  // Keep persisted chip names stable when changing a user-facing label.
  displayLabel?: string;
  // The index chip is resolved per media type when Generate is pressed.
  ops: string[];
  // When true and the current context is a folder (pathdir query), the `missing`
  // mode appends `tagcount:<3` to the query before base64 encoding so already-
  // tagged media are skipped. Only applied when this chip runs ALONE — a
  // combined job shares one query and must not restrict the other ops.
  skipTaggedInFolder?: boolean;
};

// (--query64 must stay the LAST token — the server treats the final token as
// the job input.)
const METADATA_TYPES: MetadataType[] = [
  { label: 'Tags', ops: ['autotag'], skipTaggedInFolder: true },
  { label: 'Descriptions', ops: ['describe'] },
  // Speech for video/audio, the text in the picture for images (each op
  // only touches the files it applies to).
  { label: 'Transcripts', ops: ['transcribe', 'capture-text'] },
  { label: 'File info', ops: ['hash', 'dimensions'] },
  { label: 'Embeddings', displayLabel: 'Index', ops: [] },
  { label: 'Faces', ops: ['faces'] },
];

// The chip selection persists across palette opens and app restarts.
const SELECTED_TYPES_STORAGE_KEY = 'loki.contextPalette.selectedTypes';
const TAB_STORAGE_KEY = 'loki.contextPalette.tab';

// SelectionTags fetches per-item tags for the whole working set to compute
// the shared-tag intersection — one request per path. Fine for a hand-picked
// selection; a library-scope working set needs a ceiling or a broad view
// floods the request pool (renderer socket starvation).
const SELECTION_TAGS_MAX = 500;

// Stable empty array so the selection selector never re-renders on identity
// when a pre-selection machine snapshot lacks the field.
const EMPTY_SELECTION: string[] = [];

// loadSelectedTypes restores the persisted chip selection, dropping any label
// that no longer exists (chips get renamed/removed across versions).
function loadSelectedTypes(): string[] {
  try {
    const raw = localStorage.getItem(SELECTED_TYPES_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const known = new Set(METADATA_TYPES.map((m) => m.label));
    return parsed.filter(
      (l): l is string => typeof l === 'string' && known.has(l)
    );
  } catch {
    return [];
  }
}

type ContextTarget =
  | { type: 'library' }
  | ({
      type: 'file';
      momentTime?: number;
      searchPreview?: boolean;
    } & FeedbackSource)
  | { type: 'tag'; tag: string }
  | { type: 'category'; category: string };

function buildQuery(
  target: ContextTarget,
  libraryContext: {
    currentStateType: 'fs' | 'db';
    predicates: Predicate[];
    textFilter: string;
    initialFile: string;
    settings: { filteringMode: string; recursive: boolean };
  }
): string {
  switch (target.type) {
    case 'file':
      return `path:"${target.path}"`;
    case 'tag':
      return `tag:${quoteValue(target.tag)}`;
    case 'category':
      return `category:${quoteValue(target.category)}`;
    case 'library': {
      const { predicates, initialFile, settings } = libraryContext;
      // Match the FULL unified query the search input shows — every predicate
      // type, excludes (NOT), and per-predicate AND/OR joins — not just tags.
      const legacy = buildLegacyQuery(predicates, settings.filteringMode);
      if (legacy) return legacy;
      // No representable predicates (filesystem browsing): match the current
      // list view. When recursive browsing is on the list spans subdirectories,
      // so match every path under the directory; otherwise its immediate children.
      return buildLibraryPathQuery(initialFile, settings.recursive);
    }
  }
}

function buildLabel(
  target: ContextTarget,
  libraryContext: {
    currentStateType: 'fs' | 'db';
    predicates: Predicate[];
    textFilter: string;
    initialFile: string;
  }
): string {
  switch (target.type) {
    case 'file': {
      const name = target.path.split(/[/\\]/).pop() || target.path;
      return name;
    }
    case 'tag':
      return `Tag: ${target.tag}`;
    case 'category':
      return `Category: ${target.category}`;
    case 'library': {
      const { predicates, initialFile } = libraryContext;
      const n = predicates.filter(
        (p) => LEGACY_PREFIX[p.type] && p.value
      ).length;
      if (n > 0) {
        return `${n} filter${n !== 1 ? 's' : ''} selected`;
      }
      const dir = getDirFromInitialFile(initialFile);
      return `Directory: ${dir.split(/[/\\]/).filter(Boolean).pop() || dir}`;
    }
  }
}

type JobState = 'pending' | 'in_progress' | 'completed' | 'cancelled' | 'error';

interface JobInfo {
  id: string;
  command: string;
  state: JobState;
  input: string;
}

const JOB_TITLES: Record<string, string> = {
  metadata: 'Metadata',
  autotag: 'Auto-Tagging',
  embed: 'Photo index',
  'video-embed': 'Search index',
  'thumbnail-regenerate': 'Regenerate thumbnails',
  faces: 'Face Scan',
  'faces-cluster': 'Face Clustering',
  dedupe: 'Deduplicate',
  '4kify': '4K Upscale',
  retouch: 'Retouch',
  reshoot: 'Reshoot',
  dream: 'Dream',
  'find-duplicates': 'Find Duplicates',
  'merge-duplicates': 'Merge Duplicate Groups',
};

function useActiveJobs(isOpen: boolean, authToken: string | null): JobInfo[] {
  const [jobs, setJobs] = useState<JobInfo[]>([]);

  useEffect(() => {
    if (!isOpen) {
      setJobs([]);
      return;
    }

    const fetchJobs = async () => {
      try {
        const headers: HeadersInit = {};
        if (authToken) headers['Authorization'] = `Bearer ${authToken}`;
        const res = await fetch(`${mediaServerBase}/jobs/list`, {
          method: 'GET',
          headers,
          signal: AbortSignal.timeout(3000),
        });
        if (res.ok) {
          const data = await res.json();
          const active = (data as JobInfo[]).filter(
            (j) => j.state === 'pending' || j.state === 'in_progress'
          );
          setJobs(active);
        }
      } catch {
        // Ignore — server may be unavailable
      }
    };
    fetchJobs();

    // Shared /stream bus — the palette must never cost an extra socket
    // (Chromium caps connections per origin at 6; see stream-bus.ts).
    return subscribeStream((type, event) => {
      if (type !== 'create' && type !== 'update' && type !== 'delete') return;
      try {
        const parsed = JSON.parse(event.data);
        const job = parsed?.job as JobInfo | undefined;
        if (!job) return;
        setJobs((prev) => {
          const without = prev.filter((j) => j.id !== job.id);
          if (job.state === 'pending' || job.state === 'in_progress') {
            return [...without, job];
          }
          return without;
        });
      } catch {
        // Ignore malformed events
      }
    });
  }, [isOpen, authToken]);

  return jobs;
}

function useSavedWorkflows(
  isOpen: boolean,
  authToken: string | null
): SavedWorkflow[] {
  const [workflows, setWorkflows] = useState<SavedWorkflow[]>([]);

  useEffect(() => {
    if (!isOpen || !authToken) {
      setWorkflows([]);
      return;
    }
    const fetchWorkflows = async () => {
      try {
        const headers: HeadersInit = {
          Authorization: `Bearer ${authToken}`,
        };
        const res = await fetch(`${mediaServerBase}/workflows`, {
          method: 'GET',
          headers,
          signal: AbortSignal.timeout(3000),
        });
        if (res.ok) {
          const data = await res.json();
          setWorkflows(data as SavedWorkflow[]);
        }
      } catch {
        // Ignore
      }
    };
    fetchWorkflows();
  }, [isOpen, authToken]);

  return workflows;
}

// Dependency state for the Generate chips — polls only while the palette is
// open, so a closed palette costs nothing. Progress rides along in `detail`
// (no EventSource: palette sessions are short and connection slots are scarce).
function useDeps(isOpen: boolean): {
  deps: Map<string, DepStatus>;
  refreshDeps: () => void;
} {
  const [deps, setDeps] = useState<Map<string, DepStatus>>(new Map());

  const refreshDeps = useCallback(async () => {
    try {
      const items = await fetchStatus(depsApiBase);
      setDeps(new Map(items.map((d) => [d.id, d])));
    } catch {
      // Deps API unavailable — chips stay ungated and jobs fail with their
      // own (polite) in-log errors, same as before this feature existed.
    }
  }, []);

  useEffect(() => {
    if (!isOpen) return undefined;
    refreshDeps();
    const t = window.setInterval(refreshDeps, 3000);
    return () => window.clearInterval(t);
  }, [isOpen, refreshDeps]);

  return { deps, refreshDeps };
}

// One row per Generate chip whose dependency needs attention: a Download
// button for missing models/tools, live progress while installing, and a
// non-blocking hint for external tools like Ollama.
function DepRequirementRows({
  deps,
  onChange,
}: {
  deps: Map<string, DepStatus>;
  onChange: () => void;
}) {
  const rows = Object.entries(TASK_REQUIREMENTS)
    .map(([label, req]) => ({ label, req, dep: deps.get(req.depId) }))
    .filter(({ req, dep }) => {
      if (!dep) return false;
      return isDownloadableState(dep.state) || isDownloadingState(dep.state);
    });
  if (rows.length === 0) return null;

  return (
    <div className="dep-rows">
      {rows.map(({ label, req, dep }) => {
        const d = dep!;
        if (isDownloadingState(d.state)) {
          const inst = d.detail || {};
          const done: number = inst.bytes_done ?? 0;
          const total: number = inst.bytes_total ?? d.size_bytes ?? 0;
          const pct =
            total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
          return (
            <div key={label} className="dep-row">
              <span>
                {req.feature}: downloading… {fmtSize(done)} / {fmtSize(total)} (
                {pct}%)
              </span>
              <div className="dep-progress">
                <div
                  className="dep-progress-fill"
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        }
        return (
          <div key={label} className="dep-row">
            <span>
              {req.feature} needs a one-time download ({fmtSize(d.size_bytes)}).
              {d.state === 'failed' && d.error
                ? ` Last attempt failed: ${d.error}`
                : ''}
            </span>
            <button
              type="button"
              className="dep-download-btn"
              onClick={async () => {
                try {
                  await startModelDownload(req.depId, depsApiBase);
                } catch {
                  /* row will show failed state on next poll */
                }
                onChange();
              }}
            >
              {d.state === 'failed' ? 'Retry download' : 'Download'}
            </button>
          </div>
        );
      })}
    </div>
  );
}

export default function ContextPalette() {
  const { libraryService } = useContext(GlobalStateContext);
  const queryClient = useQueryClient();

  const display = useSelector(
    libraryService,
    (state) => state.context.contextPalette.display
  );
  // The palette is primarily a job/AI launcher — hidden entirely for
  // view-only public visitors (see render guard below the hooks).
  const canWrite = useSelector(
    libraryService,
    (state) => state.context.canWrite
  );
  const position = useSelector(
    libraryService,
    (state) => state.context.contextPalette.position
  );
  const target = useSelector(
    libraryService,
    (state) => state.context.contextPalette.target
  ) as ContextTarget;
  // Multi-item selection accumulated while the palette is open (shift+right-
  // click = range from the opening item, ctrl+click = one item). When
  // non-empty, tasks run on this explicit list instead of a query. The
  // fallback covers machine snapshots from before the field existed
  // (rehydrated sessions, older test stubs).
  const selection = useSelector(
    libraryService,
    (state) => state.context.contextPalette.selection ?? EMPTY_SELECTION
  );
  const previews = useSelector(
    libraryService,
    (state) => state.context.contextPalette.previewSelection
  );
  const currentStateType = useSelector(
    libraryService,
    (state) => state.context.currentStateType
  );
  const dbQuery = useSelector(libraryService, (state) => state.context.dbQuery);
  const predicates = useSelector(
    libraryService,
    (state) => state.context.query.predicates
  );
  const textFilter = useSelector(
    libraryService,
    (state) => state.context.textFilter
  );
  const initialFile = useSelector(
    libraryService,
    (state) => state.context.initialFile
  );
  const filteringMode = useSelector(
    libraryService,
    (state) => state.context.settings.filteringMode
  );
  const recursive = useSelector(
    libraryService,
    (state) => state.context.settings.recursive
  );
  const library = useSelector(libraryService, (state) => state.context.library);
  const libraryLoadId = useSelector(
    libraryService,
    (state) => state.context.libraryLoadId
  );
  const streaming = useSelector(
    libraryService,
    (state) => state.context.streaming
  );
  const filters = useSelector(
    libraryService,
    (state) => state.context.settings.filters
  );
  const sortBy = useSelector(
    libraryService,
    (state) => state.context.settings.sortBy
  );
  const authToken = useSelector(
    libraryService,
    (state) => state.context.authToken
  );
  const applyTagPreview = useSelector(
    libraryService,
    (state) => state.context.settings.applyTagPreview
  );

  const paletteRef = useRef<HTMLDivElement>(null);
  const { width, height } = useComponentSize(paletteRef);

  const activeJobs = useActiveJobs(display, authToken);
  const savedWorkflows = useSavedWorkflows(display, authToken);
  const { deps, refreshDeps } = useDeps(display);

  // Generation mode for the metadata chips. Resets to the non-destructive
  // `missing` on every open so a previous `all` (replace) choice is never sticky.
  const [genMode, setGenMode] = useState<GenMode>('missing');
  // Multi-select chip state. Persisted across opens AND app restarts —
  // the picked set is a preference ("these are the ops I generate"), and
  // nothing launches without an explicit Run click, so stickiness is safe
  // (unlike the mode, which deliberately snaps back to `missing`).
  //
  // NOT hydrated in the initializer: this component mounts in the app's very
  // first render, and the session's first localStorage access synchronously
  // loads the profile's storage database — measured at 5.6s of blocked
  // renderer when the leveldb couldn't be opened cleanly. Nothing may touch
  // localStorage before the user's media is on screen.
  const [selectedTypes, setSelectedTypes] = useState<string[]>(EMPTY_SELECTION);
  const [tracks, setTracks] = useState<VideoTracks>(allTracks);
  const [generateSpeech, setGenerateSpeech] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [generationError, setGenerationError] = useState('');
  const [chosenTab, setChosenTab] = useState<string>();
  const selectTab = (tab: ContextTab) => {
    setChosenTab(tab);
    try {
      localStorage.setItem(TAB_STORAGE_KEY, tab);
    } catch {
      // Keep the tab in memory when storage is unavailable.
    }
  };
  const selectionHydrated = useRef(false);
  useEffect(
    () =>
      onIdleAfterFirstPaint(() => {
        const stored = loadSelectedTypes();
        selectionHydrated.current = true;
        // If the user already toggled chips before hydration, their live
        // choice wins over the stored one.
        setSelectedTypes((prev) => (prev === EMPTY_SELECTION ? stored : prev));
        try {
          const tab = localStorage.getItem(TAB_STORAGE_KEY);
          if (tab)
            setChosenTab(
              (prev) => prev ?? (tab === 'Metadata' ? 'Search' : tab)
            );
        } catch {
          // Use the default tab.
        }
      }),
    []
  );
  // Job scope. Resets to the narrow `selection` on every open for the same
  // reason genMode does — a sticky library-wide scope would silently turn the
  // next single-file right-click into a whole-library job.
  const [scope, setScope] = useState<Scope>('selection');
  useEffect(() => {
    if (display) {
      setGenMode('missing');
      setScope('selection');
      setTracks(savedTracks());
      setGenerateSpeech(false);
      setGenerationError('');
    }
  }, [display]);
  useEffect(() => {
    // Never write before the deferred hydration above has run: the mount-time
    // pass would clobber the stored selection with the empty default (and
    // writing is a localStorage touch of its own).
    if (!selectionHydrated.current) return;
    try {
      localStorage.setItem(
        SELECTED_TYPES_STORAGE_KEY,
        JSON.stringify(selectedTypes)
      );
    } catch {
      // Storage unavailable (private mode, quota) — selection just won't persist.
    }
  }, [selectedTypes]);

  // Server health. A live SSE connection on the shared stream bus is proof
  // the server is reachable without spending a socket; the /health probe is
  // the fallback when the bus isn't connected. Never latch: while the palette
  // is open and the server looks down, keep re-probing so a recovered server
  // (or a freed-up socket pool) is noticed without closing the palette.
  const [serverAvailable, setServerAvailable] = useState<boolean | null>(null);
  useEffect(() => {
    if (!display) {
      setServerAvailable(null);
      return;
    }
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const check = async () => {
      if (cancelled) return;
      if (streamConnected()) {
        setServerAvailable(true);
        return;
      }
      let ok = false;
      try {
        const headers: HeadersInit = {};
        if (authToken) headers['Authorization'] = `Bearer ${authToken}`;
        const res = await fetch(`${mediaServerBase}/health`, {
          method: 'GET',
          headers,
          signal: AbortSignal.timeout(5000),
        });
        ok = res.ok;
      } catch {
        ok = false;
      }
      if (cancelled) return;
      setServerAvailable(ok);
      if (!ok) timer = setTimeout(check, 4000); // retry while open
    };
    check();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [display, authToken]);

  // Positioning (same pattern as CommandPalette)
  const [computedPosition, setComputedPosition] = useState<{
    left: number;
    top: number;
  }>({ left: -9999, top: -9999 });
  const [positionReady, setPositionReady] = useState(false);

  const getMenuPosition = useCallback(
    (x: number, y: number, w: number, h: number) => {
      const margin = 8;
      const maxLeft = Math.max(margin, window.innerWidth - w - margin);
      const maxTop = Math.max(margin, window.innerHeight - h - margin);
      return {
        left: Math.min(Math.max(x, margin), maxLeft),
        top: Math.min(Math.max(y, margin), maxTop),
      };
    },
    []
  );

  const recomputePosition = useCallback(() => {
    const el = paletteRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pw = Math.max(rect.width || 0, width || 0, 280);
    const ph = Math.max(rect.height || 0, height || 0, 100);
    const px = typeof position?.x === 'number' ? position.x : 0;
    const py = typeof position?.y === 'number' ? position.y : 0;
    const next = getMenuPosition(px, py, pw, ph);
    setComputedPosition(next);
    setPositionReady(true);
  }, [getMenuPosition, position?.x, position?.y, width, height]);

  useLayoutEffect(() => {
    if (!display) return;
    recomputePosition();
  }, [display, recomputePosition]);

  useEffect(() => {
    if (!display) return;
    const onResize = () => recomputePosition();
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [display, recomputePosition]);

  useEffect(() => {
    if (!display) {
      setPositionReady(false);
      setComputedPosition({ left: -9999, top: -9999 });
    }
  }, [display]);

  // Close on click outside.
  //
  // In trackpad/touchpad mode the detail view binds its own onClick (cursor
  // advance/decrement). Without intervention the click that dismisses the
  // palette also lands on the detail handler and jumps to a different media
  // item — absorb the trailing `click` in the capture phase so closing never
  // doubles as navigation. (Same treatment as the command palette.)
  useOnClickOutside(paletteRef, (event) => {
    if (!display) return;
    // Modifier-clicks on list items grow the palette's selection (shift =
    // range, ctrl/cmd = single) — they must never dismiss the palette. This
    // fires on mousedown, before the item's click/contextmenu handler runs.
    if (event.shiftKey || event.ctrlKey || event.metaKey) return;
    // Defensive: walk up from the click target like the command palette does
    // — its ref-based containment check has been observed to misfire on
    // clicks inside the palette (pill × buttons re-render under the pointer).
    const target = event.target as HTMLElement | null;
    if (
      target &&
      typeof target.closest === 'function' &&
      target.closest('.ContextPalette')
    ) {
      return;
    }
    absorbNextClick();
    libraryService.send('HIDE_CONTEXT_PALETTE');
  });

  // Close on Escape
  useEffect(() => {
    if (!display) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        libraryService.send('HIDE_CONTEXT_PALETTE');
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [display, libraryService]);

  // Close on library change — but NOT on streaming growth. While a directory
  // load streams in, EVERY LOAD_FILES_BATCH (and the final stream-complete
  // assign) mints a new libraryLoadId for the SAME logical load — that id
  // exists so list views re-key, not to signal a library switch. Closing on
  // those made the palette collapse the instant the next batch arrived. A
  // loadId change counts as a switch only when it didn't originate from an
  // in-flight stream; a genuinely new load STARTED mid-stream is caught by
  // its initialFile change instead.
  const prevLibraryLoadId = useRef(libraryLoadId);
  const prevStreaming = useRef(streaming);
  const prevInitialFile = useRef(initialFile);
  useEffect(() => {
    const loadIdSwitched =
      prevLibraryLoadId.current &&
      prevLibraryLoadId.current !== libraryLoadId &&
      !prevStreaming.current;
    const loadTargetSwitched = prevInitialFile.current !== initialFile;
    if (display && (loadIdSwitched || loadTargetSwitched)) {
      libraryService.send('HIDE_CONTEXT_PALETTE');
    }
    prevLibraryLoadId.current = libraryLoadId;
    prevStreaming.current = streaming;
    prevInitialFile.current = initialFile;
  }, [display, libraryLoadId, streaming, initialFile, libraryService]);

  // Derived data
  const libraryCtx = {
    currentStateType,
    predicates,
    textFilter,
    initialFile,
    settings: { filteringMode, recursive },
  };
  const items = filter(libraryLoadId, textFilter, library, filters, sortBy);
  // The scope toggle only exists for file targets — tag/category/library
  // contexts are already queries. File-only shortcuts disappear when the
  // scope covers the whole view.
  const canScopeToLibrary =
    target.type === 'file' && !!serverAvailable && !!authToken;
  const libraryScope = canScopeToLibrary && scope === 'library';
  // Widening to library scope re-targets everything the palette submits at the
  // current view, exactly as if the palette had been opened from the panel
  // background, and sets the discrete selection aside.
  const effectiveTarget: ContextTarget = libraryScope
    ? { type: 'library' }
    : target;
  // Explicit multi-selection wins over the single-file/query context: tasks
  // run on these paths, passed as ONE quoted newline-joined token (newline is
  // the path-list separator — commas are valid path characters).
  const similarTargetPath =
    effectiveTarget.type === 'file' ? effectiveTarget.path : '';
  const hasSelection = !libraryScope && selection.length > 0;
  const multiSelection = !libraryScope && selection.length > 1;
  const libraryLabel = buildLabel({ type: 'library' }, libraryCtx);
  const contextLabel = multiSelection
    ? `${selection.length} files selected`
    : buildLabel(effectiveTarget, libraryCtx);
  // The paths the multi-item "Selection" actions (Merge, selection tags)
  // operate on: the discrete multi-selection normally; with scope widened to
  // the library, the whole filtered view — the query-selected media the
  // toggle names. Those actions take explicit path lists, so the client-side
  // view IS the query result here.
  const selectionScopePaths = useMemo(
    () =>
      libraryScope ? Array.from(new Set(items.map((i) => i.path))) : selection,
    [libraryScope, items, selection]
  );
  const multiItemActions =
    (multiSelection || libraryScope) && selectionScopePaths.length > 1;
  // Keep the individual search hits for tagging. File operations such as
  // Merge still operate strictly on the distinct selectionScopePaths.
  const tagMoments = useMemo(() => {
    if (!display || selectionScopePaths.length > SELECTION_TAGS_MAX) return;
    const rows = libraryScope ? items : previews?.map(previewSource);
    if (rows && rows.length > 1 && rows.some((row) => resultTagTime(row) != null))
      return rows;
  }, [display, selectionScopePaths, libraryScope, items, previews]);
  const queryString = buildQuery(effectiveTarget, libraryCtx);
  const isFolderContext =
    effectiveTarget.type === 'library' &&
    !(currentStateType === 'db' && dbQuery.tags.length > 0);
  const encode64 = (q: string) =>
    btoa(
      new TextEncoder()
        .encode(q)
        .reduce((s, b) => s + String.fromCharCode(b), '')
    );
  const query64 = encode64(queryString);

  // Visual/vector similarity search. With a discrete multi-selection it
  // searches for media most similar to the GROUP: one composite `similar`
  // predicate whose base is the first-selected item and whose other items
  // join as equal-weight image blend nodes — the server combines all the
  // vectors into a single query (the group centroid) instead of intersecting
  // per-item result sets. A single file falls back to the classic
  // find-similar. No server job either way.
  const targetPaths = hasSelection
    ? selection
    : similarTargetPath
    ? [similarTargetPath]
    : [];
  const indexFiles = targetPaths.length ? targetPaths : null;
  const similarSearchPaths = targetPaths.filter(
    (path) => mediaKind(path) !== 'audio'
  );
  const referencePath = indexFiles?.length === 1 ? indexFiles[0] : '';
  const anchor = libraryService.getSnapshot().context.contextPalette.anchorIdx;
  const pick = previews?.length === 1 ? previewSource(previews[0]) : undefined;
  const referenceTime =
    (pick?.path === referencePath ? pick?.timeStamp : undefined) ??
    (target.type === 'file' && target.path === referencePath
      ? target.momentTime ??
        (anchor != null && items[anchor]?.path === referencePath
          ? previewSeconds(
              items[anchor].timeStamp,
              items[anchor].momentStart != null
            )
          : undefined)
      : undefined);
  const handleFindSimilar = () => {
    if (similarSearchPaths.length === 0) return;
    const options: Partial<Predicate> = referenceOptions();
    const video = isIndexableVideo(referencePath);
    const predicate = {
      ...groupSimilarPredicate(
        similarSearchPaths,
        filteringMode === 'OR' ? 'OR' : 'AND'
      ),
      ...options,
      ...(options.scope && video && referenceTime != null
        ? { momentTime: referenceTime }
        : {}),
    };
    const existing =
      filteringMode !== 'EXCLUSIVE' &&
      predicates.find((p) => isMomentSource(p) && !p.exclude);
    if (!existing) {
      libraryService.send({ type: 'ADD_PREDICATE', data: { predicate } });
    } else {
      // A blend node can't carry a timestamp. Use the video as the new
      // reference, keeping the nonvisual filters. Images can still blend,
      // but the resulting query needs the mode chosen in the dropdown.
      let next: Predicate[];
      if (video && options.scope && options.frameModel) {
        next = referenceQuery(
          predicates,
          filteringMode,
          referencePath,
          options.scope,
          options.frameModel,
          referenceTime,
          options.refine !== false
        );
      } else {
        const merged = addOrMergeSimilarityPredicate(
          { predicates },
          predicate,
          filteringMode
        );
        const source = merged.predicates.find(
          (p) => isMomentSource(p) && !p.exclude
        );
        next = source
          ? changeMomentScope(
              merged.predicates,
              source,
              options.scope,
              options.frameModel,
              options.refine !== false
            )
          : merged.predicates;
      }
      libraryService.send({
        type: 'APPLY_QUERY_STATE',
        data: { predicates: next },
      });
    }
    libraryService.send('HIDE_CONTEXT_PALETTE');
  };

  // Face-identity search for the right-clicked file: "show me more of this
  // person". Adds a `face` predicate (the server scans the file on the fly if
  // needed, takes its largest face, and matches against the face index).
  const handleFindPerson = () => {
    libraryService.send({
      type: 'ADD_PREDICATE',
      data: {
        predicate: {
          type: 'face',
          value: similarTargetPath,
          exclude: false,
          join: filteringMode === 'OR' ? 'OR' : 'AND',
        },
      },
    });
    libraryService.send('HIDE_CONTEXT_PALETTE');
  };

  // Merge the discrete multi-selection into its FIRST item, synchronously
  // (no job): tags/embeddings/transcript are consolidated onto the first
  // item, the transcript sidecar moves with it, and the other files are
  // deleted from disk with all their database references erased. In Electron
  // this runs against the local library over IPC; in web mode it hits the
  // synchronous /api/media/merge-metadata endpoint.
  //
  // Two-click confirm (the media-error / People-panel pattern): the first
  // click arms the button, the second runs the merge. Deleting files is not
  // undoable, so changing the selection or leaving Cleanup disarms it.
  const [merging, setMerging] = useState(false);
  // Wallpaper picker: null = closed, otherwise the monitors to choose from.
  const [wallpaperMonitors, setWallpaperMonitors] = useState<
    | null
    | {
        id: string;
        index: number;
        width: number;
        height: number;
        primary: boolean;
      }[]
  >(null);
  const [mergeArmed, setMergeArmed] = useState(false);
  // Disarm on every palette open, and whenever the selection or scope
  // changes — a confirm click must never land on a different set than the one
  // that was armed. (The palette stays mounted while hidden, so armed state
  // would otherwise survive into the next right-click.)
  useEffect(() => {
    setMergeArmed(false);
  }, [display, selection, scope, chosenTab]);
  const handleMergeSelection = async () => {
    if (selectionScopePaths.length < 2 || merging) return;
    if (!mergeArmed) {
      setMergeArmed(true);
      window.setTimeout(() => setMergeArmed(false), 4000);
      return;
    }
    setMergeArmed(false);
    setMerging(true);
    try {
      const result = (await invoke('merge-item-metadata', [
        selectionScopePaths,
      ])) as {
        target: string;
        tags: number;
        embeddings: number;
        transcript: boolean;
        deleted: string[];
        failed: string[];
      };
      // Deleted sources leave the in-memory library immediately (their DB
      // rows are already gone), and every metadata cache the merge touched
      // refetches so the target's panels show the consolidated data.
      if (result.deleted?.length) {
        libraryService.send('REMOVE_MERGED_FILES', {
          data: { paths: result.deleted },
        });
      }
      queryClient.invalidateQueries({ queryKey: ['tags-by-path'] });
      queryClient.invalidateQueries({ queryKey: ['metadata'] });
      queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
      queryClient.invalidateQueries({ queryKey: ['embeddings'] });
      queryClient.invalidateQueries({ queryKey: ['transcript'] });

      const targetName = result.target.split(/[\\/]/).pop() || result.target;
      const parts = [
        `${result.tags} tag${result.tags === 1 ? '' : 's'}`,
        `${result.embeddings} embedding${result.embeddings === 1 ? '' : 's'}`,
      ];
      if (result.transcript) parts.push('transcript');
      const failNote = result.failed?.length
        ? ` — ${result.failed.length} source${
            result.failed.length === 1 ? '' : 's'
          } could not be deleted`
        : '';
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: result.failed?.length ? 'info' : 'success',
          title: `Merged ${selectionScopePaths.length} items into ${targetName}`,
          message: `Copied ${parts.join(', ')}; ${
            result.deleted?.length ?? 0
          } file${
            (result.deleted?.length ?? 0) === 1 ? '' : 's'
          } deleted${failNote}`,
        },
      });
      libraryService.send('HIDE_CONTEXT_PALETTE');
    } catch (e) {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Merge failed',
          message: e instanceof Error ? e.message : 'Could not merge items',
        },
      });
    } finally {
      setMerging(false);
    }
  };

  // Dedupe: find byte-identical files in the current context and collapse
  // each duplicate group server-side (the `dedupe` task) — tags, embeddings,
  // and transcripts consolidate onto one surviving copy, the redundant files
  // are deleted from disk with their database references erased, and
  // zero-byte files go too. The discrete multi-selection submits as a path
  // list; any wider context (library view, tag, category) submits as the
  // base64 query, exactly like the generate jobs. A single file has nothing
  // to deduplicate against, so the action hides for that context.
  //
  // Deleting files is not undoable, so it shares Merge's two-click arm.
  const [dedupeArmed, setDedupeArmed] = useState(false);
  useEffect(() => {
    setDedupeArmed(false);
  }, [display, selection, scope, chosenTab]);
  // Review-only counterpart of dedupe: the find-duplicates task records
  // visually identical items as groups in the Duplicates panel instead of
  // merging or deleting anything, so it needs no confirmation click. Same
  // target-tail contract (selection list or the current query).
  const handleFindDuplicates = async () => {
    const targetTail = hasSelection
      ? `"${selection.join('\n')}"`
      : `--query64=${query64}`;
    try {
      const headers: HeadersInit = { 'Content-Type': 'application/json' };
      if (authToken) headers['Authorization'] = `Bearer ${authToken}`;
      const res = await fetch(`${mediaServerBase}/create`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ input: `find-duplicates ${targetTail}` }),
        signal: AbortSignal.timeout(10000),
        redirect: 'error',
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      libraryService.send('HIDE_CONTEXT_PALETTE');
    } catch {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Failed to Create Job',
          message: 'Could not communicate with job service',
        },
      });
    }
  };
  const canDedupe =
    !!serverAvailable &&
    !!authToken &&
    (multiSelection || effectiveTarget.type !== 'file');
  const handleDedupe = async () => {
    if (!dedupeArmed) {
      setDedupeArmed(true);
      window.setTimeout(() => setDedupeArmed(false), 4000);
      return;
    }
    setDedupeArmed(false);
    // Same tail contract as the generate jobs: the job target must be the
    // LAST token (the server takes the final token as the job input).
    const targetTail = hasSelection
      ? `"${selection.join('\n')}"`
      : `--query64=${query64}`;
    try {
      const headers: HeadersInit = { 'Content-Type': 'application/json' };
      if (authToken) headers['Authorization'] = `Bearer ${authToken}`;
      const res = await fetch(`${mediaServerBase}/create`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ input: `dedupe ${targetTail}` }),
        signal: AbortSignal.timeout(10000),
        redirect: 'error',
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      // Job toast (and the library reload on completion) arrive via the SSE
      // stream in ToastSystem.
      libraryService.send('HIDE_CONTEXT_PALETTE');
    } catch {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Failed to Create Job',
          message: 'Could not communicate with job service',
        },
      });
      libraryService.send('HIDE_CONTEXT_PALETTE');
    }
  };

  // Electron-only: hand the right-clicked file — or the whole multi-selection
  // — to Lowkey Studio. The main process opens (or reuses) the studio window
  // with every path auto-imported (each becomes an ?import= entry the studio
  // feeds through its normal import pipeline). Non-importable files in the
  // selection are dropped rather than blocking the launch. Playback pauses
  // first — the viewer keeps running behind the studio window, and its audio
  // bleeding into an editing session is never wanted.
  const studioPaths = (hasSelection ? selection : [similarTargetPath]).filter(
    (p) => !!p && STUDIO_MEDIA_RE.test(p)
  );
  const handleOpenInStudio = () => {
    if (studioPaths.length === 0) return;
    if (libraryService.getSnapshot().context.videoPlayer.playing) {
      libraryService.send('TOGGLE_PLAY_PAUSE');
    }
    send('open-studio', studioPaths);
    libraryService.send('HIDE_CONTEXT_PALETTE');
  };

  // Electron + Windows: set the right-clicked image as the desktop wallpaper
  // on one chosen monitor (or all). The monitor list comes from the shell's
  // IDesktopWallpaper API in the main process; the picker row opens below the
  // header. Single still images only.
  const wallpaperCandidate = hasSelection
    ? selection.length === 1
      ? selection[0]
      : ''
    : similarTargetPath;
  const wallpaperPath = WALLPAPER_MEDIA_RE.test(wallpaperCandidate || '')
    ? wallpaperCandidate
    : '';
  const canSetWallpaper =
    isElectron && /windows/i.test(navigator.userAgent) && !!wallpaperPath;
  useEffect(() => {
    setWallpaperMonitors(null);
  }, [display, wallpaperPath]);
  const handleToggleWallpaper = async () => {
    if (wallpaperMonitors) {
      setWallpaperMonitors(null);
      return;
    }
    try {
      const monitors = await invoke('list-monitors', []);
      if (!Array.isArray(monitors) || monitors.length === 0) {
        throw new Error('No monitors found');
      }
      setWallpaperMonitors(monitors);
    } catch (e) {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Could not list monitors',
          message: e instanceof Error ? e.message : String(e),
        },
      });
    }
  };
  const handleSetWallpaper = async (monitorId: string, label: string) => {
    try {
      await invoke('set-wallpaper', [wallpaperPath, monitorId]);
      libraryService.send({
        type: 'ADD_TOAST',
        data: { type: 'success', title: 'Wallpaper set', message: label },
      });
    } catch (e) {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Failed to set wallpaper',
          message: e instanceof Error ? e.message : String(e),
        },
      });
    }
    setWallpaperMonitors(null);
    libraryService.send('HIDE_CONTEXT_PALETTE');
  };

  // Transform: the local AI engines (`retouch` = loki-retouch for images,
  // `reshoot` = loki-reshoot for video). Acts on the discrete selection, or the
  // single right-clicked file. The section offers one-click presets and opens
  // the Transform flow (see ../transform) for everything else.
  const transformCandidates = hasSelection ? selection : [similarTargetPath];
  const transformPaths = transformCandidates.filter(
    (p) => !!p && mediaKind(p) !== 'other'
  );
  const canTransform =
    !!serverAvailable && !!authToken && transformPaths.length > 0;
  // Generate (loki-dream) makes a new picture from a prompt and needs no
  // selection, so (in builds that have it) the Transform row is offered
  // whenever the server is.
  const canGenerate =
    !!serverAvailable &&
    !!authToken &&
    (DREAM_ENABLED || transformPaths.length > 0);
  // Train LoRA (loki-tune via the server's train-lora task). With the scope widened to the library (or a tag /
  // category / view target) it trains on the query's images: the server resolves the query, so every match counts,
  // not just the right-clicked file. The view's images give the count when the view is the query.
  const loraByQuery =
    effectiveTarget.type !== 'file' && !hasSelection && !!queryString;
  const loraImages = loraByQuery
    ? items.map((i) => i.path).filter(isTrainImage)
    : transformPaths.filter(isTrainImage);
  const loraCount =
    loraByQuery && effectiveTarget.type !== 'library'
      ? null
      : loraImages.length;
  const canTrainLora =
    !!serverAvailable && !!authToken && (loraByQuery || loraImages.length > 0);
  // Continuing an earlier training run needs no images: offered whenever jobs can be launched.
  const canContinueLora = !!serverAvailable && !!authToken;
  // The Scene editor takes one image or video.
  const canScene =
    canTransform &&
    transformPaths.length === 1 &&
    canStartScene(transformPaths[0]);
  // Playback position (seconds) of the video on screen — only meaningful when
  // the ONE targeted file is that video; a retouch job samples that frame.
  const getTransformVideoTime = (): number | undefined => {
    if (transformPaths.length !== 1 || mediaKind(transformPaths[0]) !== 'video')
      return undefined;
    const ctx = libraryService.getSnapshot().context;
    const current = filter(
      ctx.libraryLoadId,
      ctx.textFilter,
      ctx.library,
      ctx.settings.filters,
      ctx.settings.sortBy
    )[ctx.cursor];
    const key = (p?: string) => (p || '').replace(/\\/g, '/').toLowerCase();
    const t = ctx.videoPlayer.actualVideoTime;
    if (
      key(current?.path) &&
      key(current?.path) === key(transformPaths[0]) &&
      Number.isFinite(t) &&
      t > 0
    ) {
      return t;
    }
    return undefined;
  };

  // Person context: when the right-clicked tag is a person (its name exists
  // in /api/people — i.e. a People-category tag), the palette offers person
  // actions (rename) that keep the person table and its taxonomy tag in sync.
  // Renaming through the normal tag editor would desync them.
  const [personTarget, setPersonTarget] = useState<{
    id: number;
    name: string;
  } | null>(null);
  const [personRename, setPersonRename] = useState('');
  useEffect(() => {
    setPersonTarget(null);
    setPersonRename('');
    if (!display || target.type !== 'tag' || !authToken) return;
    const controller = new AbortController();
    (async () => {
      try {
        const res = await fetch(`${mediaServerBase}/api/people`, {
          headers: { Authorization: `Bearer ${authToken}` },
          signal: controller.signal,
        });
        if (!res.ok) return;
        const people = (await res.json()) as Array<{
          id: number;
          name: string;
        }>;
        const match = people.find(
          (p) => p.name === (target as { tag: string }).tag
        );
        if (match) {
          setPersonTarget(match);
          setPersonRename(displayTagLabel(match.name));
        }
      } catch {
        // server unavailable — no person section
      }
    })();
    return () => controller.abort();
  }, [display, target, authToken]);

  const handleRenamePerson = async () => {
    if (
      !personTarget ||
      !personRename.trim() ||
      personRename === displayTagLabel(personTarget.name)
    ) {
      return;
    }
    try {
      const res = await fetch(
        `${mediaServerBase}/api/people/${personTarget.id}/rename`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
          },
          body: JSON.stringify({ name: personRename.trim() }),
        }
      );
      if (!res.ok) {
        const body = await res.text();
        throw new Error(body || `HTTP ${res.status}`);
      }
      // The rename cascades to the person's People-category tag rows on the
      // server; refresh everything that renders those tags client-side.
      queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
      queryClient.invalidateQueries({ queryKey: ['metadata'] });
      queryClient.invalidateQueries({ queryKey: ['tags-by-path'] });
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'success',
          title: 'Person renamed',
          message: `${displayTagLabel(
            personTarget.name
          )} → ${personRename.trim()}`,
        },
      });
      libraryService.send('HIDE_CONTEXT_PALETTE');
    } catch (e) {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Rename failed',
          message: e instanceof Error ? e.message : 'Could not rename person',
        },
      });
    }
  };

  // Chip selection: chips toggle; the Run button launches everything the
  // user picked as ONE combined job (plus a parallel faces job when chosen).
  // Translation target for image text (shared with the Transcript tab).
  const [captureLanguage, setCaptureLanguage] = useState<string>(
    () => (store.get('textCapture.language', '') as string) || ''
  );
  // Re-read on each open: the Transcript tab may have changed it since.
  useEffect(() => {
    if (display) {
      setCaptureLanguage(
        (store.get('textCapture.language', '') as string) || ''
      );
    }
  }, [display]);
  const pickCaptureLanguage = (v: string) => {
    setCaptureLanguage(v);
    store.set('textCapture.language', v);
  };

  function requirementFor(meta: MetadataType, video = tracks) {
    // Motion and speech alone don't require the image encoder.
    if (
      meta.label === 'Embeddings' &&
      !video.midpoint &&
      !video.frames &&
      indexFiles?.every(isIndexableVideo)
    )
      return undefined;
    return TASK_REQUIREMENTS[meta.label];
  }

  const toggleType = (meta: MetadataType, video = tracks) => {
    // Point-of-use gate: a job whose model/tool isn't installed would only
    // fail later inside its log where casual users never look. Downloadable
    // deps show a Download button right under the chip instead.
    const alreadySelected = selectedTypes.includes(meta.label);
    if (!alreadySelected) {
      const req = requirementFor(meta, video);
      const dep = req ? deps.get(req.depId) : undefined;
      if (
        // Transcripts still captures image text without the speech tool.
        meta.label !== 'Transcripts' &&
        req &&
        req.kind === 'downloadable' &&
        dep &&
        isDownloadableState(dep.state)
      ) {
        libraryService.send({
          type: 'ADD_TOAST',
          data: {
            type: 'info',
            title: `${req.feature} needs a one-time download`,
            message: `Use the Download button under the ${
              meta.displayLabel ?? meta.label
            } chip (${fmtSize(dep.size_bytes)}).`,
          },
        });
        return;
      }
      if (req && dep && isDownloadingState(dep.state)) {
        libraryService.send({
          type: 'ADD_TOAST',
          data: {
            type: 'info',
            title: `${req.feature} is still downloading`,
            message: 'Select this again once the download finishes.',
          },
        });
        return;
      }
    }
    setSelectedTypes((prev) =>
      alreadySelected
        ? prev.filter((l) => l !== meta.label)
        : [...prev, meta.label]
    );
  };

  const [queueingThumbnails, setQueueingThumbnails] = useState(false);
  const [pinning, setPinning] = useState<'pin' | 'unpin' | null>(null);

  async function postJob(endpoint: string, body: object) {
    const headers: HeadersInit = { 'Content-Type': 'application/json' };
    if (authToken) headers['Authorization'] = `Bearer ${authToken}`;
    const res = await fetch(mediaServerBase + endpoint, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(15000),
      redirect: 'error',
    });
    if (!res.ok)
      throw new Error((await res.text()).slice(0, 180) || `HTTP ${res.status}`);
    libraryService.send('HIDE_CONTEXT_PALETTE');
  }

  async function submitJob(input: string) {
    try {
      await postJob('/create', { input });
    } catch {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Failed to Create Job',
          message: 'Could not communicate with job service',
        },
      });
      libraryService.send('HIDE_CONTEXT_PALETTE');
    }
  }

  // A saved transform opens the Transform flow at its settings, to check and run.
  const handleOpenSavedTransform = (intent: IntentId, t: PromptTemplate) => {
    openTransformFlow({
      paths: transformPaths,
      videoTime: getTransformVideoTime(),
      intent,
      phase: 'shape',
      settings: templateSettings(intent, t),
    });
    libraryService.send('HIDE_CONTEXT_PALETTE');
  };

  const handleRunWorkflow = async (workflow: SavedWorkflow) => {
    try {
      const headers: HeadersInit = { 'Content-Type': 'application/json' };
      if (authToken) headers['Authorization'] = `Bearer ${authToken}`;
      // Workflow input is passed verbatim (no shell-style tokenization), so
      // an explicit selection goes in as a raw newline-separated path list.
      const workflowInput = hasSelection
        ? selection.join('\n')
        : queryString
        ? `--query64=${query64}`
        : '';
      const res = await fetch(
        `${mediaServerBase}/workflows/${workflow.id}/run`,
        {
          method: 'POST',
          headers,
          body: JSON.stringify({ input: workflowInput }),
          signal: AbortSignal.timeout(10000),
          redirect: 'error',
        }
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      libraryService.send('HIDE_CONTEXT_PALETTE');
    } catch {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Failed to Run Workflow',
          message: 'Could not communicate with job service',
        },
      });
      libraryService.send('HIDE_CONTEXT_PALETTE');
    }
  };

  // Several selected moments can share a path. Preserve each timestamp,
  // including 0 (the first frame), separately from an untimed preview.
  const previewTargets = useMemo(
    () =>
      display && canWrite && hasSelection && serverAvailable && authToken
        ? Array.from(new Set(previews ?? selection))
            .map(previewSource)
            .filter(
              ({ path }) =>
                isIndexableImage(path) ||
                isIndexableVideo(path) ||
                /\.ogg$/i.test(path)
            )
        : [],
    [
      display,
      canWrite,
      hasSelection,
      serverAvailable,
      authToken,
      previews,
      selection,
    ]
  );
  const thumbnailTargets = previewTargets.filter(
    ({ path }) => isIndexableVideo(path) || /\.(gif|ogg)$/i.test(path)
  );
  const setPinned = async (action: 'pin' | 'unpin') => {
    if (!authToken || !previewTargets.length || pinning) return;
    const palette = libraryService.getSnapshot().context.contextPalette;
    setPinning(action);
    try {
      const message = await updateCache(authToken, {
        action,
        items: previewTargets,
      });
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'success',
          title: action === 'pin' ? 'Previews pinned' : 'Previews unpinned',
          message,
        },
      });
      if (libraryService.getSnapshot().context.contextPalette === palette) {
        libraryService.send('HIDE_CONTEXT_PALETTE');
      }
    } catch (e) {
      const reason = e instanceof Error ? e.message : 'Check the media server.';
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Could not update preview pins',
          message:
            previewTargets.length > 1
              ? `${reason} Some pins may already have changed.`
              : reason,
        },
      });
    } finally {
      setPinning(null);
    }
  };
  const regenerateThumbnails = async () => {
    if (!thumbnailTargets.length || queueingThumbnails) return;
    setQueueingThumbnails(true);
    try {
      const encoded = encode64(JSON.stringify(thumbnailTargets));
      await submitJob(`thumbnail-regenerate --items64=${encoded}`);
    } finally {
      setQueueingThumbnails(false);
    }
  };

  // The detail player supplies its current time, including zero. List
  // selections carry each picked moment separately, even within one file.
  const samples = useMemo<FeedbackSource[]>(() => {
    if (!display || !canWrite || !serverAvailable || !authToken) return [];
    const selected = previewTargets.filter(
      ({ path }) => isIndexableImage(path) || isIndexableVideo(path)
    );
    if (!selected.length && isIndexableImage(referencePath)) {
      return [
        {
          path: referencePath,
          momentConcept:
            target.type === 'file' ? target.momentConcept : undefined,
        },
      ];
    }
    // Preview keys address playback, while training uses the original
    // indexed frame/window. Keep pin, copy and regeneration payloads intact.
    if (
      selected.length > 1 ||
      (selected.length &&
        target.type === 'file' &&
        (target.path !== selected[0].path ||
          (target.momentTime !== selected[0].timeStamp && previews?.length)))
    ) {
      if (!predicates.some(isMomentSource)) return selected;
      const byPreview = new Map<string, FeedbackSource>();
      for (const row of items) {
        if (!row.conceptMatch && !row.momentConcept) continue;
        byPreview.set(
          previewKey(
            row.path,
            previewSeconds(row.timeStamp, row.momentStart != null),
            row.momentStart != null
          ),
          row
        );
      }
      return selected.map((sample) => {
        const row = byPreview.get(
          previewKey(sample.path, sample.timeStamp, sample.searchPreview)
        );
        return row
          ? {
              ...sample,
              conceptMatch: row.conceptMatch,
              momentConcept: row.momentConcept,
            }
          : sample;
      });
    }
    if (target.type !== 'file') return selected;
    if (!isIndexableVideo(referencePath))
      return selected.map((s) => ({
        ...s,
        momentConcept: target.momentConcept,
      }));
    return [
      {
        path: referencePath,
        conceptMatch: target.conceptMatch,
        momentConcept: target.momentConcept,
        timeStamp: selected[0]?.timeStamp ?? referenceTime,
        searchPreview: selected[0]?.searchPreview ?? target.searchPreview,
      },
    ];
  }, [
    display,
    canWrite,
    serverAvailable,
    authToken,
    previewTargets,
    previews,
    referencePath,
    referenceTime,
    predicates,
    items,
    target,
  ]);

  if (!display || !canWrite) return null;

  const style: React.CSSProperties = positionReady
    ? {
        left: computedPosition.left,
        top: computedPosition.top,
        visibility: 'visible',
      }
    : { left: -9999, top: -9999, visibility: 'hidden' };

  const online = !!serverAvailable && !!authToken;
  const canSearch = !!capabilities.visualSearch || online;
  const canIndex = indexFiles
    ? indexFiles.some((p) => isIndexableImage(p) || isIndexableVideo(p))
    : effectiveTarget.type !== 'library' || filters !== 'audio';
  const canVideo = indexFiles
    ? indexFiles.some(isIndexableVideo)
    : effectiveTarget.type !== 'library' ||
      (filters !== 'static' && filters !== 'audio');
  const availableTypes = METADATA_TYPES.filter(
    (m) => canIndex || m.label !== 'Embeddings'
  );
  const selected = availableTypes.filter((m) =>
    selectedTypes.includes(m.label)
  );
  const indexing = canIndex && selectedTypes.includes('Embeddings');
  const indexSummary = Object.values(tracks).every(Boolean)
    ? 'All video indexes'
    : [
        tracks.midpoint && 'Midpoint',
        tracks.frames && 'Frames',
        tracks.motion && 'Motion',
        tracks.speech && 'Speech',
      ]
        .filter(Boolean)
        .join(' · ');
  const whisper = deps.get(TASK_REQUIREMENTS.Transcripts?.depId);
  const speechAvailable =
    !whisper ||
    !(isDownloadableState(whisper.state) || isDownloadingState(whisper.state));
  const ops = selected
    .flatMap((m) => m.ops)
    .filter((op) => op !== 'transcribe' || speechAvailable);

  // Resolve the same view for every task. Visual predicates and local filters
  // cannot be represented by the server's legacy query syntax.
  const generationTarget = (kind: TargetKind) => {
    const exactView =
      effectiveTarget.type === 'library' &&
      (predicates.some((p) => !LEGACY_PREFIX[p.type]) ||
        !!textFilter ||
        filters === 'static' ||
        filters === 'video' ||
        filters === 'audio');
    if (indexFiles || exactView) {
      const paths = indexFiles ?? items.map((item) => item.path);
      switch (kind) {
        case 'metadata':
          return jobPaths(paths);
        case 'visual':
          return jobPaths(
            paths.filter((p) => isIndexableImage(p) || isIndexableVideo(p))
          );
        case 'videos':
          return jobPaths(paths.filter(isIndexableVideo));
        case 'images':
          return jobPaths(paths.filter(isIndexableImage));
      }
    }
    if (!queryString) return '';
    let query = queryString;
    if (kind === 'images') query = `(${query}) AND filetype:image`;
    if (
      kind === 'metadata' &&
      selected.length === 1 &&
      selected[0].skipTaggedInFolder &&
      isFolderContext &&
      genMode === 'missing'
    )
      query += ' tagcount:<3';
    return '--query64=' + encode64(query);
  };

  const runGeneration = async (clear = false) => {
    if (generating || (!clear && !selected.length)) return;
    if (clear) {
      const names = [
        tracks.frames && 'frames',
        tracks.motion && 'motion',
        tracks.speech && 'speech',
      ].filter(Boolean);
      if (
        !names.length ||
        !window.confirm(
          `Clear video indexes for ${names.join(
            ', '
          )}? Photos, midpoints, transcripts and tags will be kept.`
        )
      )
        return;
    }
    setGenerating(true);
    setGenerationError('');
    try {
      const jobs = clear
        ? videoJobs(tracks, generationTarget('videos'), readIndexOptions(), {
            clear: true,
          })
        : planGeneration({
            ops,
            index: indexing,
            video: canVideo ? tracks : undefined,
            generate: generateSpeech,
            overwrite: genMode === 'all',
            language: captureLanguage,
            target: generationTarget,
          });
      const { endpoint, body } = generationRequest(jobs);
      await postJob(endpoint, body);
    } catch (error) {
      setGenerationError(
        error instanceof Error
          ? error.message
          : 'Unable to queue the selected operations.'
      );
    } finally {
      setGenerating(false);
    }
  };

  const canManageSelection = multiItemActions && (isElectron || online);
  const canTagSelection = canManageSelection || (!!tagMoments && (isElectron || online));
  const canCopy =
    isElectron &&
    hasSelection &&
    selection.some((path) => getFileType(path, true) === FileTypes.Video);
  const tabs: ContextTab[] = [];
  if (online || canTagSelection) tabs.push('Search');
  const showFileThumbnails =
    (isElectron || online) &&
    (isIndexableImage(referencePath) ||
      isIndexableVideo(referencePath) ||
      /\.ogg$/i.test(referencePath));
  if (canCopy || previewTargets.length || canSetWallpaper || showFileThumbnails)
    tabs.push('Previews');
  if (canGenerate) tabs.push('Create');
  if (canTrainLora || canContinueLora || samples.length) tabs.push('Train');
  if (canManageSelection || canDedupe) tabs.push('Cleanup');
  if (online) tabs.push('Jobs');
  // A temporary fallback for this selection shouldn't replace the preference.
  const activeTab = tabs.find((tab) => tab === chosenTab) ?? tabs[0];

  const quickActions = (
    <>
      {isElectron && studioPaths.length > 0 && (
        <button
          type="button"
          className="context-quick-action"
          onClick={handleOpenInStudio}
          title={
            studioPaths.length > 1
              ? `Open ${studioPaths.length} items in Studio`
              : 'Open in Studio'
          }
          aria-label="Studio"
        >
          <svg
            width={16}
            height={16}
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <rect x="3" y="9" width="18" height="11" rx="2" />
            <path d="M3 9l1.8-4.6 16.2 1.7-1 2.9" />
            <path d="M8.5 4.9L7 9" />
            <path d="M13.7 5.4L12.2 9" />
            <path d="M18.8 6L17.4 9" />
          </svg>
        </button>
      )}
      {canScene && (
        <button
          type="button"
          className="context-quick-action"
          onClick={() => {
            openSceneEditor(
              transformPaths[0],
              referenceTime ?? getTransformVideoTime()
            );
            libraryService.send('HIDE_CONTEXT_PALETTE');
          }}
          title="Open in Scene editor"
          aria-label="Scene editor"
        >
          <GlyphScene size={16} />
        </button>
      )}
      {canSearch &&
        similarTargetPath &&
        mediaKind(similarTargetPath) !== 'audio' && (
          <button
            type="button"
            className="context-quick-action"
            onClick={handleFindPerson}
            title={
              multiSelection
                ? `Find the person in ${buildLabel(
                    effectiveTarget,
                    libraryCtx
                  )}`
                : 'Find this person by face'
            }
            aria-label="Find person"
          >
            <svg
              width={16}
              height={16}
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <circle cx="12" cy="8" r="4" />
              <path d="M4 21c0-4 3.6-6.5 8-6.5s8 2.5 8 6.5" />
            </svg>
          </button>
        )}
      {canSearch && similarSearchPaths.length > 0 && (
        <div className="context-similarity">
          <button
            type="button"
            className="context-quick-action"
            onClick={handleFindSimilar}
            title={
              multiSelection
                ? `Find media similar to these ${similarSearchPaths.length} items (combined search)`
                : 'Find visually similar'
            }
            aria-label="Similarity search"
          >
            <svg
              width={16}
              height={16}
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <circle cx="11" cy="11" r="7" />
              <line x1="21" y1="21" x2="16.5" y2="16.5" />
              <path d="M11 8l.9 1.8 1.9.3-1.4 1.4.3 1.9-1.7-.9-1.7.9.3-1.9L8.2 10.1l1.9-.3z" />
            </svg>
          </button>
          <ReferenceSearchMode path={similarSearchPaths[0]} />
        </div>
      )}
    </>
  );

  const searchPanel = (
    <>
      {personTarget && serverAvailable && authToken && (
        <div className="context-palette-person">
          <span className="action-group-title">Person</span>
          <div className="person-rename-row">
            <input
              className="person-rename-input"
              type="text"
              value={personRename}
              onChange={(e) => setPersonRename(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleRenamePerson();
                e.stopPropagation();
              }}
              placeholder="Person name"
              aria-label="Rename person"
            />
            <button
              type="button"
              className="person-rename-btn"
              onClick={handleRenamePerson}
              disabled={
                !personRename.trim() || personRename === personTarget.name
              }
            >
              Rename
            </button>
          </div>
        </div>
      )}
      {serverAvailable && authToken && (
        <div className={`generate-block${genMode === 'all' ? ' caution' : ''}`}>
          <div className="generate-mode-row">
            <span className="generate-label">Metadata</span>
            <div
              className="mode-toggle"
              role="radiogroup"
              aria-label="Generation mode"
            >
              <button
                type="button"
                role="radio"
                aria-checked={genMode === 'missing'}
                className={`mode-opt${genMode === 'missing' ? ' active' : ''}`}
                onClick={() => setGenMode('missing')}
              >
                Missing
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={genMode === 'all'}
                className={`mode-opt${genMode === 'all' ? ' active' : ''}`}
                onClick={() => setGenMode('all')}
              >
                Replace all
              </button>
            </div>
          </div>
          <div className="type-chips">
            {availableTypes.map((meta) => {
              const chipLabel = meta.displayLabel ?? meta.label;
              const req = requirementFor(meta);
              const dep = req ? deps.get(req.depId) : undefined;
              const needsDownload =
                !!req &&
                req.kind === 'downloadable' &&
                !!dep &&
                isDownloadableState(dep.state);
              const downloading =
                !!req && !!dep && isDownloadingState(dep.state);
              const isSelected = selectedTypes.includes(meta.label);
              const chip = (
                <button
                  key={meta.label}
                  type="button"
                  aria-label={chipLabel}
                  role="checkbox"
                  aria-checked={isSelected}
                  className={`type-chip${needsDownload ? ' needs-dep' : ''}${
                    isSelected ? ' selected' : ''
                  }`}
                  onClick={() => toggleType(meta)}
                  title={
                    needsDownload
                      ? `${req!.feature} needs a one-time download first`
                      : isSelected
                      ? `Remove ${chipLabel.toLowerCase()} from this run`
                      : `Add ${chipLabel.toLowerCase()} to this run`
                  }
                >
                  {isSelected && <span className="chip-check">✓</span>}
                  {chipLabel}
                  {needsDownload && <span className="dep-badge">setup</span>}
                  {downloading && (
                    <span className="dep-badge downloading">…</span>
                  )}
                </button>
              );
              if (meta.label !== 'Embeddings' || !canVideo) return chip;
              return (
                <div key={meta.label} className="index-chip">
                  {chip}
                  <VideoIndexOptions
                    authToken={authToken}
                    tracks={tracks}
                    generate={generateSpeech}
                    setGenerate={(enabled) => {
                      setGenerateSpeech(enabled);
                      if (!isSelected) toggleType(meta);
                    }}
                    transcribing={ops.includes('transcribe')}
                    busy={generating}
                    onClear={() => runGeneration(true)}
                    change={(next) => {
                      setTracks(next);
                      if (!next.speech) setGenerateSpeech(false);
                      if (!isSelected) toggleType(meta, next);
                      try {
                        localStorage.setItem(TRACKS_KEY, JSON.stringify(next));
                      } catch {
                        /* Session only. */
                      }
                    }}
                  />
                </div>
              );
            })}
          </div>
          {selectedTypes.includes('Transcripts') &&
            (!indexFiles || indexFiles.some(isIndexableImage)) && (
              <label className="capture-language">
                <span>Text in images</span>
                <select
                  value={captureLanguage}
                  onChange={(e) => pickCaptureLanguage(e.target.value)}
                  onKeyDown={(e) => e.stopPropagation()}
                  title="Image text is translated into this language, whatever it is written in"
                >
                  <option value="">Server default language</option>
                  <option value="Original">As written</option>
                  {TEXT_CAPTURE_LANGUAGES.map((l) => (
                    <option key={l} value={l}>
                      Translate to {l}
                    </option>
                  ))}
                </select>
              </label>
            )}
          <div className="generate-run-row">
            <button
              type="button"
              className="generate-run-btn"
              disabled={generating || selected.length === 0}
              onClick={() => runGeneration()}
            >
              {generating ? 'Queuing…' : 'Generate'}
              {selected.length > 1 && (
                <span className="generate-run-count">{selected.length}</span>
              )}
            </button>
            <span className="generate-run-hint">
              {selected.length === 0
                ? 'Pick one or more operations'
                : genMode === 'all'
                ? 'Replaces existing output'
                : indexing && canVideo
                ? indexSummary
                : 'Fills what’s missing'}
            </span>
          </div>
          {generationError && <span role="alert">{generationError}</span>}
          <DepRequirementRows deps={deps} onChange={refreshDeps} />
        </div>
      )}
      {canTagSelection && (
        <div className="context-palette-merge">
          {(tagMoments ?? selectionScopePaths).length <= SELECTION_TAGS_MAX ? (
            <SelectionTags
              key={effectiveTarget.type}
              selection={selectionScopePaths}
              moments={tagMoments}
              active={activeTab === 'Search'}
              applyTagPreview={applyTagPreview}
              authToken={authToken}
              libraryService={libraryService}
            />
          ) : (
            <span className="merge-selection-note">
              too many items for shared-tag editing (max {SELECTION_TAGS_MAX}) —
              narrow the view, or use tag drag-and-drop with Ctrl held
            </span>
          )}
        </div>
      )}
    </>
  );

  const previewsPanel = (
    <>
      {canCopy && (
        <CopyThumbnails
          selection={previews ?? selection}
          notify={(event) => libraryService.send(event)}
          close={() => libraryService.send('HIDE_CONTEXT_PALETTE')}
        />
      )}

      {thumbnailTargets.length > 0 && (
        <button
          type="button"
          className="merge-selection-btn"
          title="Rebuild the selected video previews at their displayed timestamps"
          onClick={regenerateThumbnails}
          disabled={queueingThumbnails}
        >
          Regenerate thumbnails ({thumbnailTargets.length})
        </button>
      )}

      {previewTargets.length > 0 && (
        <div className="context-preview-pins">
          <button
            type="button"
            className="merge-selection-btn"
            disabled={!!pinning}
            title="Protect the standard previews for this selection from cleanup"
            onClick={() => setPinned('pin')}
          >
            {pinning === 'pin'
              ? 'Pinning…'
              : `Pin previews (${previewTargets.length})`}
          </button>
          <button
            type="button"
            className="merge-selection-btn"
            disabled={!!pinning}
            title="Remove pin protection from the selected previews"
            onClick={() => setPinned('unpin')}
          >
            {pinning === 'unpin' ? 'Unpinning…' : 'Unpin previews'}
          </button>
        </div>
      )}

      {canSetWallpaper && (
        <button
          type="button"
          className="merge-selection-btn context-shortcut"
          onClick={handleToggleWallpaper}
          title="Set as wallpaper on a monitor"
          aria-label="Set as wallpaper"
          aria-expanded={!!wallpaperMonitors}
        >
          <svg
            width="14"
            height="14"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <rect x="2" y="4" width="20" height="13" rx="2" />
            <path d="M8 21h8M12 17v4" />
            <path d="M2 14l5-4 4 3 4-3 7 5" />
          </svg>
          Set as wallpaper
        </button>
      )}
      {canSetWallpaper && wallpaperMonitors && (
        <div className="context-scope-row">
          <span className="scope-label">Wallpaper</span>
          <div className="mode-toggle" role="group" aria-label="Monitor">
            {wallpaperMonitors.map((m) => (
              <button
                key={m.id}
                type="button"
                className="mode-opt"
                onClick={() =>
                  handleSetWallpaper(
                    m.id,
                    `Monitor ${m.index + 1} (${m.width}×${m.height})`
                  )
                }
                title={`${m.width}×${m.height}${m.primary ? ' — primary' : ''}`}
              >
                {`${m.index + 1}${m.primary ? '★' : ''} · ${m.width}×${
                  m.height
                }`}
              </button>
            ))}
            {wallpaperMonitors.length > 1 && (
              <button
                type="button"
                className="mode-opt"
                onClick={() => handleSetWallpaper('*', 'All monitors')}
              >
                All
              </button>
            )}
          </div>
        </div>
      )}
      {showFileThumbnails && activeTab === 'Previews' && (
        <FileThumbnails key={referencePath} path={referencePath} />
      )}
    </>
  );

  const createPanel = canGenerate && (
    <TransformSection
      paths={canTransform ? transformPaths : []}
      authToken={authToken}
      getVideoTime={getTransformVideoTime}
      onDone={() => libraryService.send('HIDE_CONTEXT_PALETTE')}
      notify={(type, title, message) =>
        libraryService.send({
          type: 'ADD_TOAST',
          data: { type, title, message },
        })
      }
    />
  );

  const trainingPanel = (
    <>
      {samples.length > 0 && authToken && (
        <ConceptActions
          samples={samples}
          authToken={authToken}
          onClose={() => libraryService.send('HIDE_CONTEXT_PALETTE')}
        />
      )}
      {(canTrainLora || canContinueLora) && (
        <div className="context-palette-merge">
          <span className="action-group-title">LoRA</span>
          {canTrainLora && (
            <>
              <button
                type="button"
                className="merge-selection-btn"
                onClick={() => {
                  openTrainLora(
                    loraByQuery
                      ? {
                          paths: loraImages,
                          count: loraCount,
                          query64,
                          label: contextLabel,
                          authToken,
                        }
                      : { paths: transformPaths, authToken }
                  );
                  libraryService.send('HIDE_CONTEXT_PALETTE');
                }}
                title="Train a MOSS-Image (Kromoss) LoRA on these images: captions, training, checkpoints and previews run on the server (loki-tune)"
              >
                {loraCount === null
                  ? 'Train LoRA…'
                  : loraCount > 1
                  ? `Train LoRA on ${loraCount} images…`
                  : 'Train LoRA…'}
              </button>
              <span className="merge-selection-note">
                {loraByQuery
                  ? `every image in ${contextLabel}`
                  : loraImages.length > 1
                  ? 'a character, style, object or concept from the selection'
                  : 'select more images first (15–50 work best)'}
              </span>
            </>
          )}
          <button
            type="button"
            className="merge-selection-btn"
            onClick={() => {
              openTrainLora({ paths: [], authToken, mode: 'continue' });
              libraryService.send('HIDE_CONTEXT_PALETTE');
            }}
            title="Train an earlier LoRA run further from one of its checkpoints (more steps, another learning rate)"
          >
            Continue a LoRA run…
          </button>
          <span className="merge-selection-note">
            more steps from a checkpoint, with its previews
          </span>
        </div>
      )}
    </>
  );

  const cleanupPanel = (
    <>
      {canDedupe && (
        <div className="context-palette-merge">
          <span className="action-group-title">Cleanup</span>
          <button
            type="button"
            className="merge-selection-btn"
            onClick={handleFindDuplicates}
            title="Group visually identical items (by visual embedding) into duplicate groups for review in the Duplicates panel. Nothing is merged or deleted."
          >
            {multiSelection
              ? `Find duplicates among ${selection.length} selected`
              : 'Find duplicates to review'}
          </button>
          <span className="merge-selection-note">
            review-only — groups appear in the Duplicates panel
          </span>
          <button
            type="button"
            className={`merge-selection-btn${dedupeArmed ? ' danger' : ''}`}
            onClick={handleDedupe}
            title={
              dedupeArmed
                ? 'Click again to start — redundant copies and zero-byte files will be deleted from disk'
                : 'Find byte-identical duplicates, merge their tags, embeddings, and transcripts onto one copy, and delete the rest (zero-byte files too). Asks to confirm.'
            }
          >
            {dedupeArmed
              ? 'Confirm — deletes duplicate files'
              : multiSelection
              ? `Dedupe ${selection.length} selected files`
              : 'Dedupe duplicates'}
          </button>
          <span className="merge-selection-note">
            {multiSelection
              ? 'exact copies among the selection merge into one'
              : `runs over ${contextLabel}`}
          </span>
        </div>
      )}
      {canManageSelection && (
        <div className="context-palette-merge">
          <span className="action-group-title">
            {libraryScope ? 'Current view' : 'Selection'}
          </span>
          <button
            type="button"
            className={`merge-selection-btn${mergeArmed ? ' danger' : ''}`}
            onClick={handleMergeSelection}
            disabled={merging}
            title={
              mergeArmed
                ? `Click again to merge — the other ${
                    selectionScopePaths.length - 1
                  } file${
                    selectionScopePaths.length - 1 === 1 ? '' : 's'
                  } will be deleted from disk`
                : `Copy tags, embeddings, and the transcript onto the first ${
                    libraryScope ? 'item in the view' : 'selected item'
                  }, then delete the other files. Asks to confirm.`
            }
          >
            {merging
              ? 'Merging…'
              : mergeArmed
              ? `Confirm — deletes ${selectionScopePaths.length - 1} file${
                  selectionScopePaths.length - 1 === 1 ? '' : 's'
                }`
              : `Merge ${selectionScopePaths.length} items into first`}
          </button>
          <span className="merge-selection-note">
            keeps “{(selectionScopePaths[0] || '').split(/[\\/]/).pop()}” — the
            other {selectionScopePaths.length - 1} file
            {selectionScopePaths.length - 1 === 1 ? '' : 's'} will be deleted
          </span>
        </div>
      )}
    </>
  );

  const jobsPanel = (
    <>
      {serverAvailable && authToken && activeJobs.length > 0 && (
        <div className="context-palette-footer">
          <div className="footer-title">Active Jobs</div>
          <div className="footer-jobs-scroll">
            {activeJobs.map((job) => (
              <div key={job.id} className="footer-job">
                <span className={`job-indicator ${job.state}`} />
                <span className="job-label">
                  {JOB_TITLES[job.command] || job.command}
                </span>
                <span className="job-state">{job.state.replace('_', ' ')}</span>
                <button
                  className="job-cancel"
                  onClick={async () => {
                    try {
                      const headers: HeadersInit = {};
                      if (authToken)
                        headers['Authorization'] = `Bearer ${authToken}`;
                      await fetch(`${mediaServerBase}/job/${job.id}/cancel`, {
                        method: 'POST',
                        headers,
                      });
                    } catch {
                      // ignore
                    }
                  }}
                  title="Cancel job"
                >
                  &times;
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
      {serverAvailable && authToken && (
        <SavedPicker
          workflows={savedWorkflows}
          transformPaths={canTransform ? transformPaths : []}
          transformReady={canGenerate}
          onRunWorkflow={handleRunWorkflow}
          onOpenTransform={handleOpenSavedTransform}
        />
      )}
      <p className="context-jobs-empty">
        No active jobs or saved actions for this selection.
      </p>
    </>
  );

  return (
    <div
      className="ContextPalette"
      ref={paletteRef}
      style={style}
      onKeyDown={(event) => {
        if (event.key !== 'Escape') event.stopPropagation();
      }}
    >
      <div className="context-palette-header">
        <span
          className="context-label"
          title={
            multiSelection && selection.length <= 20
              ? selection.join('\n')
              : contextLabel
          }
        >
          {contextLabel}
        </span>
        <div className="context-header-right">
          {effectiveTarget.type === 'library' && (
            <span className="context-count">{items.length} items</span>
          )}
          {quickActions}
        </div>
      </div>

      {canScopeToLibrary && (
        <div className="context-scope-row">
          <span className="scope-label">Apply to</span>
          <div className="mode-toggle" role="radiogroup" aria-label="Job scope">
            <button
              type="button"
              role="radio"
              aria-checked={!libraryScope}
              className={`mode-opt${!libraryScope ? ' active' : ''}`}
              onClick={() => setScope('selection')}
              title={
                selection.length > 1
                  ? `Run on the ${selection.length} selected files`
                  : 'Run on this file only'
              }
            >
              {selection.length > 1 ? 'Selection' : 'This file'}
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={libraryScope}
              className={`mode-opt${libraryScope ? ' active' : ''}`}
              onClick={() => setScope('library')}
              title={`Run on everything in the current view as a query — ${libraryLabel} (${items.length} items)`}
            >
              Current view
            </button>
          </div>
        </div>
      )}

      <ScenePickPaletteSection
        paths={transformCandidates.filter(Boolean) as string[]}
        onDone={() => libraryService.send('HIDE_CONTEXT_PALETTE')}
      />

      {serverAvailable === false && (
        <div className="context-palette-unavailable">
          Job service unavailable at {mediaServerBase || 'this server'}
        </div>
      )}

      {serverAvailable === null && (
        <div className="context-palette-checking">Checking job service...</div>
      )}

      {serverAvailable && !authToken && (
        <div className="context-palette-login">
          <LoginWidget />
        </div>
      )}

      {activeTab && (
        <ContextTabs
          tabs={tabs}
          active={activeTab}
          onSelect={selectTab}
          jobCount={activeJobs.length}
          panels={{
            Search: searchPanel,
            Previews: previewsPanel,
            Create: createPanel,
            Train: trainingPanel,
            Cleanup: cleanupPanel,
            Jobs: jobsPanel,
          }}
        />
      )}
    </div>
  );
}
