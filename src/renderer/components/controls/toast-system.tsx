import React, { useCallback, useContext, useEffect, useRef, useState } from 'react';
import { useSelector } from '@xstate/react';
import { useQueryClient } from '@tanstack/react-query';
import { GlobalStateContext } from '../../state';
import { send, mediaServerBase, isElectron, on, openInNewWindow } from '../../platform';
import { subscribeStream } from '../../stream-bus';
import { refreshThumbnails } from '../../thumbnail-revision';
import { baseName, jobInputPaths, navigateToMedia } from '../../job-paths';
import filter from '../../filter';
import {
  MediaChange,
  mergePaths,
  parseMediaChange,
  planMediaChange,
  samePath,
} from '../../media-changes';
import './toast-system.css';

type JobState =
  | 'pending'
  | 'in_progress'
  | 'completed'
  | 'cancelled'
  | 'error'
  | 'paused';

interface JobRunnerJob {
  id: string;
  command: string;
  arguments: string[];
  input: string;
  state: JobState; // 0=Pending, 1=InProgress, 2=Completed, 3=Cancelled, 4=Error, 5=Paused
  created_at: string;
  claimed_at?: string;
  completed_at?: string;
  errored_at?: string;
  progress_done?: number;
  progress_total?: number;
  output_files?: string[] | null;
  // Set between a pause request and the job actually parking (graceful
  // pauses wait for the current item; GPU runs stop at once).
  pause_requested?: boolean;
}

interface Toast {
  id: string;
  type: 'success' | 'error' | 'info';
  title: string;
  message?: string;
  timestamp: number;
  durationMs?: number;
  files?: string[];
}

interface JobToastProps {
  job: JobRunnerJob;
  // Files the job wrote, announced by media-created / media-updated
  // (media-changes.ts). Each opens in a new window.
  results?: string[];
  onClear: () => void;
  // Timed auto-dismiss: hides the toast but, unlike onClear, lets a later
  // update for the same job bring it back.
  onExpire: () => void;
  // Pause/resume the job. Item-loop jobs pause after the current item; long
  // GPU runs stop at once and restart their item on resume. Shown for
  // active and paused jobs.
  onPauseResume: () => void;
}

// parseFlag pulls a CLI flag value out of a job's raw input string, e.g.
// parseFlag('metadata --type description --apply all', 'type') === 'description'.
const parseFlag = (input: string, flag: string): string | null => {
  if (!input) return null;
  const m = input.match(new RegExp(`--${flag}[=\\s]+([\\w-]+)`));
  return m ? m[1] : null;
};

// parseOpsFlag reads a combined job's --ops list (comma-separated op ids).
const parseOpsFlag = (input: string): string | null => {
  const m = input?.match(/--ops[=\s]+([\w,-]+)/);
  return m ? m[1] : null;
};

// argValue reads the value following a `--flag` in a job's argument list.
const argValue = (args: string[], flag: string): string | null => {
  const i = args.indexOf(`--${flag}`);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : null;
};

// Titles for tasks with nothing more specific to say (any task the switch in
// getJobTitle does not name); anything missing here is title-cased from its
// command, so a new task never shows its raw id.
const JOB_TITLES: Record<string, string> = {
  'capture-text': 'Transcribing Image Text',
  'thumbnail-cleanup': 'Cleaning Up Thumbnails',
  hls: 'Preparing Video Streaming',
  'split-dir': 'Splitting Folder',
  'lora-dataset': 'Building LoRA Dataset',
  'train-lora': 'Training LoRA',
  'ffmpeg-scale': 'Scaling Video',
  'ffmpeg-convert': 'Converting Media',
  'ffmpeg-extract-audio': 'Extracting Audio',
  'ffmpeg-extract-audio-clip': 'Extracting Audio Clip',
  'ffmpeg-screenshot': 'Taking Screenshot',
  'ffmpeg-thumbnail': 'Making Thumbnail',
  'ffmpeg-reverse': 'Reversing Video',
  'ffmpeg-speed': 'Changing Speed',
  'ffmpeg-grayscale': 'Converting to Grayscale',
  'ffmpeg-blur': 'Blurring Video',
  'ffmpeg-resize': 'Resizing Media',
  'ffmpeg-crop': 'Cropping Media',
  'ffmpeg-rotate': 'Rotating Media',
  'ffmpeg-caption': 'Adding Captions',
  'ffmpeg-thumbsheet': 'Making Thumbnail Sheet',
  splat: 'Building 3D Scene',
  'scene-render': 'Rendering Scene',
  'scene-lock': 'Locking Scene Edges',
  'scene-heal-merge': 'Healing Scene Seam',
  'scene-track': 'Tracking Scene Mask',
  'scene-recolour': 'Recolouring Scene',
  'enhance-prompt': 'Enhancing Prompt',
  save: 'Saving File',
};

// titleCaseCommand: "scene-render" -> "Scene Render".
const titleCaseCommand = (command: string): string =>
  command
    .split(/[-_\s]+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');

// getJobTitle returns a short, human-readable title for a background job.
export const getJobTitle = (job: JobRunnerJob): string => {
  switch (job.command) {
    case 'wait':
      return 'Wait';
    case 'gallery-dl':
      return 'Gallery Download';
    case 'dce':
      return 'DCE';
    case 'yt-dlp':
      return 'Video Download';
    case 'ffmpeg':
      return 'Processing Media';
    case 'remove':
      return 'Removing Media';
    case 'cleanup':
      return 'Cleaning Up';
    case 'thumbnail-regenerate':
      if (job.state === 'completed') return 'Video Thumbnails Regenerated';
      if (job.state === 'error') return 'Could Not Regenerate All Thumbnails';
      if (job.state === 'cancelled') return 'Thumbnail Regeneration Cancelled';
      return 'Regenerating Video Thumbnails';
    case 'ingest':
      return 'Importing Media';
    case 'move':
      return 'Moving Media';
    case 'embed':
      return 'Photo index';
    case 'train-tag-concept':
      if (job.state === 'completed') return 'Concept trained';
      if (job.state === 'error') return 'Concept training failed';
      if (job.state === 'cancelled') return 'Concept training cancelled';
      return 'Training concept';
    case 'video-embed':
      return 'Search index';
    case 'autotag':
      return 'Auto-Tagging';
    case 'retouch':
    case '4kify': {
      // Options travel as `--key value` arguments (the input is just the paths).
      const args = job.arguments || [];
      switch (argValue(args, 'preset')) {
        case 'restore':
          return 'Restoring Image';
        case 'upscale':
          return 'Upscaling Image';
        case '4kify':
        case '4kify-phone':
          return 'Making Wallpaper';
        default:
          return args.includes('--combine') ? 'Combining Images' : 'Editing Image';
      }
    }
    case 'reshoot':
      return (job.arguments || []).includes('--animate') ? 'Bringing Photo to Life' : 'Generating Video';
    case 'dream': {
      // No input image: a new picture (Generate); an image: img2img (Reimagine), or inpainting with a mask.
      const args = job.arguments || [];
      if (args.includes('--mask')) return 'Inpainting Image';
      if (jobInputPaths(job.input).length > 0) return 'Reimagining Image';
      return Number(argValue(args, 'count')) > 1 ? 'Generating Images' : 'Generating Image';
    }
    case 'faces':
      return 'Scanning Faces';
    case 'faces-cluster':
      return job.input.includes('--reset')
        ? 'Rebuilding Face Groups'
        : 'Grouping Faces into People';
    case 'assign-person':
      return 'Assigning Person';
    case 'describe':
      return 'Generating Descriptions';
    case 'transcribe':
      return 'Transcribing Audio';
    case 'hash':
      return 'Hashing Files';
    case 'dimensions':
      return 'Reading Dimensions';
    case 'process': {
      // The context menu's Transcripts chip: speech + image text together.
      const ops = (
        parseOpsFlag([...(job.arguments || []), job.input || ''].join(' ')) || ''
      )
        .split(',')
        .filter(Boolean);
      if (ops.length && ops.every((o) => o === 'transcribe' || o === 'capture-text')) {
        return 'Transcribing Media';
      }
      return 'Processing Media';
    }
    case 'dedupe':
      return 'Removing Duplicates';
    case 'find-duplicates':
      return job.input.includes('--reset')
        ? 'Rebuilding Duplicate Groups'
        : 'Finding Duplicate Candidates';
    case 'merge-duplicates':
      return job.input.includes('--dry-run')
        ? 'Previewing Duplicate Merge'
        : 'Merging Duplicate Groups';
    case 'metadata':
      switch (parseFlag(job.input, 'type')) {
        case 'description':
          return 'Generating Descriptions';
        case 'transcript':
          return 'Transcribing Audio';
        case 'hash':
          return 'Hashing Files';
        case 'dimensions':
          return 'Reading Dimensions';
        default:
          return 'Generating Metadata';
      }
    default:
      return JOB_TITLES[job.command] ?? titleCaseCommand(job.command);
  }
};

// getJobSubtitle returns a one-line description of what the job is doing and why
// — context that reassures the user the right thing was kicked off.
const getJobSubtitle = (job: JobRunnerJob): string | null => {
  switch (job.command) {
    case 'embed':
      return 'Indexing photos and video thumbnails.';
    case 'train-tag-concept':
      return [job.arguments?.[0] === 'photo' ? 'Photo' : 'Video', job.input].filter(Boolean).join(' · ');
    case 'video-embed':
      return 'Updating search for matching files.';
    case 'autotag':
      return 'Detecting tags from each image’s content.';
    case 'retouch':
    case '4kify':
      return 'Running the local image model on your GPU.';
    case 'reshoot':
      return 'Running the local video model on your GPU. This can take a few minutes.';
    case 'dream':
      return jobInputPaths(job.input).length > 0
        ? 'Running the local image model on your GPU.'
        : 'Painting a new picture on your GPU; it lands in your Generated folder.';
    case 'faces':
      return 'Finding faces and characters so they can be grouped into people.';
    case 'faces-cluster':
      return job.input.includes('--reset')
        ? 'Regrouping the unnamed clusters from scratch — named people are kept.'
        : 'Matching new faces to your people; nothing already grouped is moved.';
    case 'assign-person':
      return 'Assigning this person’s face across the selected items.';
    case 'describe':
      return 'Writing AI descriptions of your media.';
    case 'transcribe':
      return 'Transcribing speech into searchable text.';
    case 'capture-text':
      return 'Reading the text in your images (comics as a script).';
    case 'hash':
      return 'Computing content hashes to find duplicates.';
    case 'dimensions':
      return 'Reading the width & height of your media.';
    case 'process':
      return 'Applying multiple operations to each file in one pass.';
    case 'dedupe':
      return 'Finding exact duplicates, merging their metadata, and deleting the copies.';
    case 'find-duplicates':
      return 'Grouping visually identical items for review in the Duplicates panel — nothing is merged or deleted.';
    case 'merge-duplicates':
      return job.input.includes('--dry-run')
        ? 'Counting what accepting every pending duplicate group would merge and delete.'
        : 'Accepting every pending duplicate group: merging each into its anchor and deleting the other copies.';
    case 'metadata':
      switch (parseFlag(job.input, 'type')) {
        case 'description':
          return 'Writing AI descriptions of your media.';
        case 'transcript':
          return 'Transcribing speech into searchable text.';
        case 'hash':
          return 'Computing content hashes to find duplicates.';
        case 'dimensions':
          return 'Reading the width & height of your media.';
        default:
          return 'Generating metadata for your media.';
      }
    case 'ingest':
      return 'Scanning and importing files into your library.';
    case 'move':
      return 'Relocating files on disk.';
    case 'cleanup':
      return 'Removing orphaned entries from the library.';
    case 'remove':
      return 'Removing media from the library.';
    case 'ffmpeg':
      return 'Transcoding media.';
    case 'yt-dlp':
      return 'Downloading video from the web.';
    case 'gallery-dl':
      return 'Downloading a gallery from the web.';
    default:
      return null;
  }
};

// How long a job toast lingers after its last update before fading away.
// Finished jobs go quickly; running/queued ones stay until they've been quiet
// for a while (any progress or state update restarts the clock).
const JOB_TOAST_CLOSE_MS = 250;
// A toast offering result files stays long enough to reach for a link.
const RESULT_TOAST_MS = 15000;
const jobToastLingerMs = (state: JobState, hasResults: boolean): number => {
  if (hasResults) return RESULT_TOAST_MS;
  if (state === 'completed') return 3000;
  if (state === 'error' || state === 'cancelled') return 6000;
  return 12000;
};

// How many result files a toast lists before collapsing the rest into "+N".
const RESULTS_SHOWN = 4;

// Result files as links that open each one in a new window, so the user's
// current view is never moved (media-changes.ts has the full contract).
const ResultFiles: React.FC<{ paths: string[] }> = ({ paths }) => {
  const more = paths.length - RESULTS_SHOWN;
  return (
    <div className="toast-results">
      {paths.slice(0, RESULTS_SHOWN).map((p) => (
        <button
          type="button"
          key={p}
          className="toast-result"
          title={`Open in a new window: ${p}`}
          onClick={(e) => {
            e.stopPropagation();
            openInNewWindow(p);
          }}
        >
          <span className="toast-result-name">{baseName(p)}</span>
          <span className="toast-result-open" aria-hidden>
            ↗
          </span>
        </button>
      ))}
      {more > 0 && <span className="toast-result-more">+{more} more</span>}
    </div>
  );
};

const JobToast: React.FC<JobToastProps> = ({
  job,
  results,
  onClear,
  onExpire,
  onPauseResume,
}) => {
  const [isClosing, setIsClosing] = useState(false);
  const [hovered, setHovered] = useState(false);
  const hasResults = !!results && results.length > 0;
  const onExpireRef = useRef(onExpire);
  onExpireRef.current = onExpire;

  // Auto-dismiss: fade out, then drop the toast (view-only — the job is
  // untouched). Hovering pauses the countdown; any update restarts it.
  useEffect(() => {
    setIsClosing(false);
    if (hovered) return undefined;
    let removeTimer: number | undefined;
    const timer = window.setTimeout(() => {
      setIsClosing(true);
      removeTimer = window.setTimeout(
        () => onExpireRef.current(),
        JOB_TOAST_CLOSE_MS
      );
    }, jobToastLingerMs(job.state, hasResults));
    return () => {
      window.clearTimeout(timer);
      if (removeTimer !== undefined) window.clearTimeout(removeTimer);
    };
  }, [job.state, job.progress_done, job.progress_total, hovered, results?.length]);

  const { libraryService } = useContext(GlobalStateContext);
  const status = job.state;
  // Optimistic "pausing" between the click and the server's update event;
  // cleared whenever the job's state changes (paused, finished, failed).
  const [pauseClicked, setPauseClicked] = useState(false);
  useEffect(() => {
    setPauseClicked(false);
  }, [status]);
  const pausing =
    status === 'in_progress' && (pauseClicked || !!job.pause_requested);
  const title = getJobTitle(job);
  const subtitle = getJobSubtitle(job);

  // Extract file path from input - look for quoted paths or file-like arguments
  const extractFilePath = (input: string): string | null => {
    if (!input) return null;

    // Match quoted paths first (most reliable)
    // Supports both double and single quotes
    const quotedMatch = input.match(/["']([^"']+)["']/);
    if (quotedMatch) {
      return quotedMatch[1];
    }

    const trimmedInput = input.trim();

    // If the whole string looks like a path and contains spaces,
    // it's likely a single path passed as input (common for ingest/metadata jobs)
    const hasPathSeparator =
      trimmedInput.includes('/') || trimmedInput.includes('\\');
    const hasDriveLetter = /^[a-zA-Z]:/.test(trimmedInput);
    const hasMediaExtension =
      /\.(mp4|mkv|avi|mov|m4v|webm|mp3|wav|flac|aac|ogg|m4a|opus|jpg|jpeg|jfif|webp|avif|heic|heif|png|gif|vtt|srt|ass)$/i.test(
        trimmedInput
      );

    if (hasPathSeparator || hasDriveLetter || hasMediaExtension) {
      // If it doesn't look like a complex command with flags, treat the whole thing as a path
      const hasFlags = /\s--?[a-zA-Z0-9]/.test(trimmedInput);
      if (!hasFlags) {
        return trimmedInput;
      }
    }

    // Fallback: look for path-like strings (original logic, but slightly improved)
    // We try to match as much as possible that looks like a path
    const pathMatch = input.match(
      /([^\s]+(?:\/|\\)[^\s]*|[^\s]*\.[a-zA-Z0-9]{2,4})/
    );
    if (pathMatch) {
      return pathMatch[1];
    }

    return null;
  };

  // A thumbnail selection is encoded as a single --items64 argument.
  const filePath = ['thumbnail-regenerate', 'train-tag-concept'].includes(job.command)
    ? null
    : extractFilePath(job.input);

  const handleOpenJobDetail = () => {
    send('open-external', [`${mediaServerBase}/job/${job.id}`]);
  };

  const progressDone = job.progress_done ?? 0;
  const progressTotal = job.progress_total ?? 0;
  const progressPct =
    progressTotal > 0
      ? Math.max(0, Math.min(100, Math.round((progressDone / progressTotal) * 100)))
      : 0;

  return (
    <div
      className={`toast job-toast ${isClosing ? 'closing' : ''}`}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <div className="toast-content toast-clickable" onClick={handleOpenJobDetail}>
        <div
          className={[
            'loading-animation',
            status === 'in_progress' ? 'in_progress' : '',
            status === 'pending' ? 'pending' : '',
            status === 'paused' ? 'paused' : '',
            status === 'error' ? 'error' : '',
            status === 'completed' ? 'completed' : '',
          ].join(' ')}
        ></div>
        <div className="toast-text">
          <span className="toast-title">
            {title}
            {status === 'paused' ? ' (paused)' : ''}
            {pausing ? ' (pausing…)' : ''}
          </span>
          {subtitle && <span className="toast-message">{subtitle}</span>}
          {progressTotal > 0 && (
            <div className="toast-progress">
              <div className="toast-progress-track">
                <div
                  className="toast-progress-fill"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
              <span className="toast-progress-label">
                {progressDone}/{progressTotal}
              </span>
            </div>
          )}
          {hasResults && <ResultFiles paths={results!} />}
          {!hasResults && filePath && (
            <div className="toast-file-path-container">
              <span
                className="toast-file-path"
                onClick={(e) => {
                  e.stopPropagation();
                  navigateToMedia(libraryService as any, filePath);
                }}
                title={filePath}
              >
                {filePath}
              </span>
            </div>
          )}
        </div>
      </div>
      {(status === 'pending' ||
        status === 'in_progress' ||
        status === 'paused') && (
        <button
          type="button"
          className="toast-pause"
          disabled={pausing}
          onClick={(e) => {
            e.stopPropagation();
            if (status !== 'paused') setPauseClicked(true);
            onPauseResume();
          }}
          title={
            status === 'paused'
              ? 'Resume'
              : pausing
              ? 'Pausing…'
              : 'Pause — finished work is kept; a running generation stops and restarts on resume'
          }
        >
          {status === 'paused' ? '▶' : '⏸'}
        </button>
      )}
      <div
        className="toast-close"
        onClick={onClear}
        title="Dismiss this notification — the job keeps running"
      >
        ×
      </div>
    </div>
  );
};

interface ActionToastProps {
  toast: Toast;
  onClear: () => void;
}

const ActionToast: React.FC<ActionToastProps> = ({ toast, onClear }) => {
  const [isClosing, setIsClosing] = useState(false);
  const [hovered, setHovered] = useState(false);
  const clearedRef = useRef(false);

  const handleClear = () => {
    if (clearedRef.current) return;
    clearedRef.current = true;
    setIsClosing(true);
    setTimeout(() => {
      onClear();
    }, 250);
  };

  useEffect(() => {
    // Auto-dismiss action toasts after specified duration or default 4
    // seconds; hovering holds the toast (so its links can be reached) and
    // leaving restarts the clock.
    if (hovered) return undefined;
    const timer = setTimeout(
      () => {
        handleClear();
      },
      typeof toast.durationMs === 'number' ? toast.durationMs : 4000
    );

    return () => clearTimeout(timer);
  }, [toast.durationMs, hovered]);

  return (
    <div
      className={`toast action-toast ${toast.type} ${
        isClosing ? 'closing' : ''
      }`}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <div className="toast-content">
        <div className={`toast-indicator ${toast.type}`}></div>
        <div className="toast-text">
          <span className="toast-title">{toast.title}</span>
          {toast.message && (
            <span className="toast-message">{toast.message}</span>
          )}
          {toast.files && toast.files.length > 0 && (
            <ResultFiles paths={toast.files} />
          )}
        </div>
      </div>
      <div className="toast-close" onClick={handleClear}>
        ×
      </div>
    </div>
  );
};

// The path of the item under the cursor (what the detail view shows), or
// null before a library is loaded.
function currentPath(context: any): string | null {
  if (!context || !Array.isArray(context.library)) return null;
  const view = filter(
    context.libraryLoadId,
    context.textFilter,
    context.library,
    context.settings?.filters,
    context.settings?.sortBy
  );
  return view?.[context.cursor]?.path ?? null;
}

function resultToastTitle(kind: MediaChange['kind'], count: number): string {
  if (kind === 'updated') return count === 1 ? 'File updated' : `${count} files updated`;
  return count === 1 ? 'New file ready' : `${count} new files ready`;
}

export function ToastSystem() {
  const queryClient = useQueryClient();
  const { libraryService } = useContext(GlobalStateContext);
  const authToken = useSelector(
    libraryService,
    (state) => state.context.authToken
  );
  const [jobs, setJobs] = useState<Map<string, JobRunnerJob>>(new Map());

  // Jobs whose toast the user dismissed with the × button. Clearing a toast is
  // a view-only action — it hides the notification and never touches the job —
  // so we must also suppress the toast when later SSE updates for that job
  // arrive (otherwise a progress/state update would resurrect it).
  const dismissedJobsRef = useRef<Set<string>>(new Set());

  // Result files announced per job (media-created / media-updated), shown on
  // that job's toast. jobsRef mirrors `jobs` so stream handlers can tell
  // whether a job's toast is still up without re-subscribing.
  const [results, setResults] = useState<Map<string, string[]>>(new Map());
  const jobsRef = useRef(jobs);
  jobsRef.current = jobs;

  const forgetResults = useCallback(
    (jobId: string) =>
      setResults((prev) => {
        if (!prev.has(jobId)) return prev;
        const next = new Map(prev);
        next.delete(jobId);
        return next;
      }),
    []
  );

  // The one place media written by a job or by Studio is handled; the
  // decisions are media-changes.ts's planMediaChange. Overwrites drop cached
  // previews and reload the file on screen; files worth showing go on the
  // job's toast, or on a toast of their own when that job's toast is gone
  // (dismissed, expired, started before the app opened, or a Studio save).
  const applyMediaChange = useCallback(
    (change: MediaChange) => {
      const { context } = libraryService.getSnapshot();
      const plan = planMediaChange(change, currentPath(context), {
        jumpToNew: !!context.settings?.showNewJobOutput,
      });
      if (plan.reveal.length > 0) {
        libraryService.send({ type: 'REVEAL_NEW_MEDIA', paths: plan.reveal });
      }
      if (plan.refresh.length > 0) {
        for (const p of plan.refresh) {
          queryClient.invalidateQueries(['media', 'preview', p]);
        }
        queryClient.invalidateQueries(['media']);
        // The detail view busts its media URL when the file on screen is
        // among these (see detail.tsx): that is the in-place reload.
        window.dispatchEvent(
          new CustomEvent('loki-media-updated', {
            detail: { paths: plan.refresh },
          })
        );
      }
      if (plan.announce.length === 0) return;
      const { jobId } = change;
      if (
        jobId &&
        jobsRef.current.has(jobId) &&
        !dismissedJobsRef.current.has(jobId)
      ) {
        setResults((prev) =>
          new Map(prev).set(
            jobId,
            mergePaths(prev.get(jobId) ?? [], plan.announce)
          )
        );
        return;
      }
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'success',
          title: resultToastTitle(change.kind, plan.announce.length),
          files: plan.announce,
          durationMs: RESULT_TOAST_MS,
        },
      });
    },
    [queryClient, libraryService]
  );

  const toasts = useSelector(
    libraryService,
    (state) => state.context.toasts || []
  );

  // All /stream consumption goes through the shared bus (one EventSource for
  // the whole renderer — see stream-bus.ts for why): reconnects, zombie
  // detection, and availability all live there, so this component just
  // subscribes to events.
  useEffect(() => {
    type JobEventPayload = { job: JobRunnerJob };
    const parseJobEvent = (data: string): JobEventPayload | null => {
      try {
        const parsed: unknown = JSON.parse(data);
        if (
          parsed &&
          typeof parsed === 'object' &&
          'job' in (parsed as Record<string, unknown>)
        ) {
          return parsed as JobEventPayload;
        }
        return null;
      } catch (e) {
        console.error('Malformed SSE data:', e, data);
        return null;
      }
    };

    const onCreate = (event: MessageEvent) => {
      const data = parseJobEvent(event.data);
      if (!data || !data.job) return;
      const job = data.job as JobRunnerJob;
      console.log('Job created:', job);
      if (dismissedJobsRef.current.has(job.id)) return;
      setJobs((prev) => new Map(prev).set(job.id, job));
      // No toast for job creation - the job toast itself shows the status
    };

    const onUpdate = (event: MessageEvent) => {
      const data = parseJobEvent(event.data);
      if (!data || !data.job) return;
      const job = data.job as JobRunnerJob;
      console.log('Job updated:', job);
      // A dismissed toast stays hidden; the query invalidations below still run
      // so data refreshes regardless of whether the toast is showing.
      if (!dismissedJobsRef.current.has(job.id)) {
        setJobs((prev) => new Map(prev).set(job.id, job));
      }

      // A partially successful job can have outputs even on cancellation or
      // failure. Only refresh previews, leaving the current video playing.
      if (
        job.command === 'thumbnail-regenerate' &&
        ['completed', 'cancelled', 'error'].includes(job.state) &&
        job.output_files?.length
      ) {
        refreshThumbnails(job.output_files);
      }

      // Speech indexing can backfill either the library or a .vtt file.
      // A partial job may already have restored earlier items.
      if (
        job.command === 'video-embed' &&
        ['completed', 'cancelled', 'error'].includes(job.state)
      ) {
        queryClient.invalidateQueries(['embeddings']);
        queryClient.invalidateQueries(['file-metadata']);
        queryClient.invalidateQueries(['transcript']);
      }

      // Handle job completion
      if (job.state === 'completed') {
        // Completed
        // Invalidate queries for metadata-producing jobs (the split-out ops
        // and the combined "process" task included)
        const metadataCommands = [
          'metadata',
          'ingest',
          'describe',
          'transcribe',
          'capture-text',
          'hash',
          'dimensions',
          'process',
        ];
        if (metadataCommands.includes(job.command)) {
          queryClient.invalidateQueries(['transcript']);
          queryClient.invalidateQueries(['media']);
          queryClient.invalidateQueries(['file-metadata']);
          queryClient.invalidateQueries(['tags-by-path']);
        }

        if (job.command === 'autotag' || job.command === 'process') {
          queryClient.invalidateQueries(['tags-by-path']);
          queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
        }

        if (job.command === 'assign-person') {
          // Assignments sync People-category tag rows; the People grid itself
          // refreshes via the job's people-updated broadcasts.
          queryClient.invalidateQueries(['tags-by-path']);
          queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
          queryClient.invalidateQueries(['metadata']);
        }

        if (job.command === 'dedupe' || job.command === 'merge-duplicates') {
          // Dedupe / merge-duplicates deleted duplicate files from disk and consolidated their
          // rows — the set of available media itself changed, so re-query the
          // current view (same reload as media-created) and drop every cache
          // that could still name a deleted path or miss merged metadata.
          queryClient.invalidateQueries(['media']);
          queryClient.invalidateQueries(['tags-by-path']);
          queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
          queryClient.invalidateQueries(['metadata']);
          queryClient.invalidateQueries(['embeddings']);
          queryClient.invalidateQueries(['transcript']);
          const snapshot = libraryService.getSnapshot();
          if (snapshot.matches({ library: 'loadedFromDB' })) {
            libraryService.send({ type: 'SORTED_WEIGHTS' });
          } else if (snapshot.matches({ library: 'loadedFromFS' })) {
            libraryService.send('REFRESH_LIBRARY');
          }
        }

        if (job.command === 'find-duplicates') {
          // Review-only: no media changed, but the Duplicates panel's groups
          // and counts did (the panel also follows the job's live
          // duplicates-updated broadcasts while it runs).
          queryClient.invalidateQueries({ queryKey: ['taxonomy', 'duplicates'] });
        }
      }
    };

    const onDelete = (event: MessageEvent) => {
      const data = parseJobEvent(event.data);
      if (!data || !data.job) return;
      const jobId = data.job.id;
      dismissedJobsRef.current.delete(jobId);
      setJobs((prev) => {
        const newJobs = new Map(prev);
        newJobs.delete(jobId);
        return newJobs;
      });
      forgetResults(jobId);
    };

    // Item-level progress events ({id, done, total}) — merge into the job's
    // toast so long-running tasks show a live bar.
    const onProgress = (event: MessageEvent) => {
      try {
        const p = JSON.parse(event.data) as {
          id?: string;
          done?: number;
          total?: number;
        };
        const jobId = p.id;
        if (!jobId || typeof p.total !== 'number') return;
        setJobs((prev) => {
          const existing = prev.get(jobId);
          if (!existing) return prev; // job not shown (started before app opened)
          const newJobs = new Map(prev);
          newJobs.set(jobId, {
            ...existing,
            progress_done: p.done ?? 0,
            progress_total: p.total ?? 0,
          });
          return newJobs;
        });
      } catch {
        // Best-effort parse; ignore malformed events
      }
    };

    // One bus subscription covers all event types; reconnects and zombie
    // detection live in the bus itself.
    return subscribeStream((type, event) => {
      switch (type) {
        case 'create':
          onCreate(event);
          break;
        case 'update':
          onUpdate(event);
          break;
        case 'delete':
          onDelete(event);
          break;
        case 'progress':
          onProgress(event);
          break;
        case 'media-updated':
        case 'media-created': {
          const change = parseMediaChange(
            type === 'media-created' ? 'created' : 'updated',
            event.data
          );
          if (change) applyMediaChange(change);
          break;
        }
        case 'metadata-updated': {
          // A job stored new metadata for these items (e.g. a transcript,
          // one image at a time): refresh whatever panel shows it. The file
          // is unchanged, so no preview reload or announcement.
          const paths = parseMediaChange('updated', event.data)?.paths ?? [];
          if (paths.length > 0) {
            for (const key of ['file-metadata', 'transcript']) {
              queryClient.invalidateQueries({
                queryKey: [key],
                predicate: (q) =>
                  paths.some((p) => samePath(p, q.queryKey[1] as string)),
              });
            }
          }
          break;
        }
        default:
          break;
      }
    });
  }, [queryClient, applyMediaChange, forgetResults]);

  // Studio edit-and-save (Electron): the main process reports files it just
  // wrote to disk, as overwrites or brand-new files (an image saved as a
  // video alongside the original). Same contract as a job's output.
  useEffect(() => {
    if (!isElectron) return undefined;
    return on('studio-media-saved', (...args: unknown[]) => {
      const paths = ((args[0] as string[]) || []).filter(Boolean);
      if (paths.length === 0) return;
      applyMediaChange({ kind: args[1] === true ? 'created' : 'updated', paths });
    });
  }, [applyMediaChange]);

  // Clearing a toast is view-only: hide the notification, leave the job alone
  // (pause/resume has its own button; the job detail page can cancel). We also
  // record the id so a later SSE update for the same job doesn't resurrect it.
  const removeJobToast = (job: JobRunnerJob) => {
    forgetResults(job.id);
    setJobs((prev) => {
      const newJobs = new Map(prev);
      newJobs.delete(job.id);
      return newJobs;
    });
  };

  const handleClearJob = (job: JobRunnerJob) => {
    dismissedJobsRef.current.add(job.id);
    forgetResults(job.id);
    setJobs((prev) => {
      const newJobs = new Map(prev);
      newJobs.delete(job.id);
      return newJobs;
    });
  };

  // Graceful pause / resume: the server parks the job after its current item
  // (all completed work is kept) and resumes from where it stopped. The
  // toast's state flips via the SSE update event.
  const handlePauseResumeJob = async (job: JobRunnerJob) => {
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 5000);
      const action = job.state === 'paused' ? 'resume' : 'pause';
      const headers: HeadersInit = {};
      if (authToken) {
        headers['Authorization'] = `Bearer ${authToken}`;
      }
      const res = await fetch(`${mediaServerBase}/job/${job.id}/${action}`, {
        method: 'POST',
        headers,
        signal: controller.signal,
      });
      clearTimeout(timeoutId);
      if (!res.ok) {
        const text = (await res.text().catch(() => '')).trim();
        throw new Error(text || `HTTP ${res.status}`);
      }
    } catch (error) {
      console.error('Failed to pause/resume job:', error);
      const msg = error instanceof Error ? error.message : String(error);
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: `Failed to ${job.state === 'paused' ? 'resume' : 'pause'} job`,
          message:
            msg === 'The user aborted a request.' || msg.includes('abort')
              ? 'The job service did not respond'
              : msg,
        },
      });
    }
  };

  const handleClearToast = (toastId: string) => {
    libraryService.send({ type: 'REMOVE_TOAST', data: { id: toastId } });
  };

  // Create array from jobs Map
  const jobsArray = Array.from(jobs, ([key, value]) => ({ key, value }));

  return (
    <div className="ToastSystem">
      {/* Job Toasts */}
      {jobsArray.map(({ key, value: job }) => (
        <JobToast
          key={key}
          job={job}
          results={results.get(key)}
          onClear={() => handleClearJob(job)}
          onExpire={() => removeJobToast(job)}
          onPauseResume={() => handlePauseResumeJob(job)}
        />
      ))}

      {/* Action Toasts */}
      {toasts.map((toast) => (
        <ActionToast
          key={toast.id}
          toast={toast}
          onClear={() => handleClearToast(toast.id)}
        />
      ))}
    </div>
  );
}
