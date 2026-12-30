import { useEffect, useState } from 'react';
import { mediaServerBase } from '../../platform';
import { fmtSize } from '../../onboarding/requirements';
import SearchModeSwitch from '../search-mode-switch';
import {
  rememberSearch,
  savedScope,
  useSearchOptions,
} from '../../query/search-preferences';
import {
  DINO,
  INDEX_OPTIONS_KEY,
  includesSpeech,
  momentNames,
  momentScopes,
  SIGLIP,
  timeLabel,
  type MomentScope,
  type SearchMode,
  type VideoScope,
} from '../../query/moments';

interface IndexOptions {
  model: string;
  fps: number;
  window: number;
}

interface IndexStatus {
  frames: number;
  clips: number;
  transcripts: number;
  videos: number;
  bytes: number;
  motionReady: boolean;
}

function readOptions(): IndexOptions {
  let saved: Partial<IndexOptions> = {};
  try {
    saved = JSON.parse(localStorage.getItem(INDEX_OPTIONS_KEY) ?? '{}') ?? {};
  } catch {
    // Browsing with storage disabled still works.
  }
  return {
    model: saved.model === DINO ? DINO : SIGLIP,
    fps: saved.fps && [0.5, 1, 2, 4].includes(saved.fps) ? saved.fps : 1,
    window: saved.window && [2, 4, 8].includes(saved.window) ? saved.window : 4,
  };
}

type Props = {
  authToken: string;
  canIndex: boolean;
  canVideo: boolean;
  // May need to materialize the exact current search results. Only compute
  // this after the user starts the job, never while opening the palette.
  target: (videoOnly: boolean) => string;
  reference?: 'video' | 'image';
  momentTime?: number;
  onSearch: (scope: MomentScope, model: string) => void;
  onQueued: () => void;
};

export default function VideoMoments({
  authToken,
  canIndex,
  canVideo,
  target,
  reference,
  momentTime,
  onSearch,
  onQueued,
}: Props) {
  const [options, setOptions] = useState(readOptions);
  const search = useSearchOptions();
  const previous = savedScope(search, false);
  const frameScope = reference === 'image' ? 'both' : 'frames';
  const findSimilar = (scope: VideoScope) => {
    rememberSearch({ mode: 'video', video: scope });
    onSearch(scope, search.frameModel ?? options.model);
  };
  const [expanded, setExpanded] = useState(false);
  const [status, setStatus] = useState<IndexStatus>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [overwrite, setOverwrite] = useState(false);
  const [generate, setGenerate] = useState(false);
  const { model, fps, window: seconds } = options;
  const [requested, setRequested] = useState<SearchMode>('everything');
  const [custom, setCustom] = useState<VideoScope>('all');
  const choice = canVideo ? requested : 'photo';
  const mode = choice === 'video' ? custom : 'all';
  const speech = choice !== 'photo' && includesSpeech(mode);
  const frames =
    choice !== 'photo' &&
    (mode === 'frames' || mode === 'both' || mode === 'all');
  const motion =
    choice !== 'photo' &&
    (mode === 'motion' || mode === 'both' || mode === 'all');
  // Combined search uses the same text prompt for speech and visuals.
  // DINOv2 is image-only and cannot encode that prompt.
  const frameModel = mode === 'all' ? SIGLIP : model;
  const edit = (patch: Partial<IndexOptions>) => {
    const next = { ...options, ...patch };
    setOptions(next);
    try {
      localStorage.setItem(INDEX_OPTIONS_KEY, JSON.stringify(next));
    } catch {
      // Preferences are optional.
    }
  };

  useEffect(() => {
    if (!expanded) return undefined;
    const controller = new AbortController();
    fetch(`${mediaServerBase}/api/media/moments/status`, {
      headers: { Authorization: `Bearer ${authToken}` },
      signal: controller.signal,
    })
      .then(async (res) => {
        if (res.ok) {
          const data: IndexStatus = await res.json();
          if (!controller.signal.aborted) setStatus(data);
        }
      })
      .catch(() => {}); // Status is informational. Job creation reports errors.
    return () => controller.abort();
  }, [expanded, authToken]);

  const submit = async (clear: boolean) => {
    if (busy || (clear && choice !== 'video')) return;
    setError('');
    try {
      const tail = target(choice === 'video');
      if (!tail) throw new Error('No matching files to index.');
      if (
        clear &&
        !window.confirm(
          `Clear the ${momentNames[
            mode
          ].toLowerCase()} index for matching videos? The videos, transcripts and tags will be kept.`
        )
      )
        return;
      setBusy(true);
      const input = [
        ...(choice === 'photo'
          ? ['embed']
          : [
              'video-embed',
              `--mode=${choice === 'everything' ? choice : mode}`,
            ]),
        ...(frames ? [`--model=${frameModel}`, `--fps=${fps}`] : []),
        ...(motion ? [`--window=${seconds}`] : []),
        ...(speech && generate && !clear ? ['--generate-missing'] : []),
        ...(clear ? ['--clear'] : overwrite ? ['--overwrite'] : []),
        tail,
      ].join(' ');
      const res = await fetch(`${mediaServerBase}/create`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${authToken}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ input }),
        signal: AbortSignal.timeout(15000),
        redirect: 'error',
      });
      if (!res.ok)
        throw new Error(
          (await res.text()).slice(0, 180) || `HTTP ${res.status}`
        );
      onQueued();
    } catch (e) {
      setError(
        e instanceof Error ? e.message : 'Unable to queue video embedding.'
      );
    } finally {
      setBusy(false);
    }
  };

  if (!canIndex && !reference) return null;
  return (
    <section className="video-moments" aria-label="Search and indexing">
      {reference && (
        <div className="generate-mode-row">
          <span className="generate-label">Match</span>
          <div className="mode-toggle" role="group" aria-label="Find similar">
            <button
              type="button"
              className={`mode-opt${previous === frameScope ? ' active' : ''}`}
              aria-pressed={previous === frameScope}
              onClick={() => findSimilar(frameScope)}
              title={
                reference === 'video' && momentTime == null
                  ? 'Search using the middle frame'
                  : 'Find visually similar frames'
              }
            >
              {reference === 'image'
                ? 'Video moments'
                : momentTime != null
                ? 'This frame'
                : 'Middle frame'}
            </button>
            {reference === 'video' && (
              <button
                type="button"
                className={`mode-opt${previous === 'motion' ? ' active' : ''}`}
                aria-pressed={previous === 'motion'}
                onClick={() => findSimilar('motion')}
                title={`Find motion like the clip around ${
                  momentTime == null ? 'the midpoint' : timeLabel(momentTime)
                }`}
              >
                {momentTime == null ? 'Motion' : 'This motion'}
              </button>
            )}
          </div>
        </div>
      )}
      {canIndex && (
        <>
          <div className="generate-mode-row">
            <span className="generate-label">Index</span>
            <SearchModeSwitch
              index
              video={canVideo}
              mode={choice}
              onChange={(next) => {
                setRequested(next);
                setCustom('all');
                setGenerate(false);
                setOverwrite(false);
                setExpanded(false);
                setError('');
              }}
            />
          </div>
          {speech && (
            <div className="video-transcript-mode">
              <label className="capture-language">
                <input
                  type="checkbox"
                  checked={generate}
                  onChange={(e) => setGenerate(e.target.checked)}
                />
                Generate missing transcripts
              </label>
              <div className="video-transcript-hint">
                {generate
                  ? 'Transcribe missing speech locally and save it in the library and beside the video as .vtt.'
                  : 'Use existing transcripts only. Fill missing library and local .vtt copies.'}
              </div>
            </div>
          )}
          <div className="generate-mode-row">
            <button
              type="button"
              className="generate-run-btn"
              disabled={busy}
              onClick={() => submit(false)}
              title={
                choice === 'photo'
                  ? 'Index photos and one thumbnail per video'
                  : choice === 'video'
                  ? 'Index matching video moments'
                  : 'Index photos, video thumbnails, frames, motion and speech'
              }
            >
              {busy
                ? 'Queuing…'
                : overwrite
                ? 'Rebuild index'
                : 'Start indexing'}
            </button>
            <button
              type="button"
              className="video-moments-options"
              aria-expanded={expanded}
              onClick={() => setExpanded(!expanded)}
              title="Search index options and coverage"
            >
              {expanded ? '▴' : '▾'}{' '}
              {mode === 'all' ? 'Options' : momentNames[mode]}
            </button>
          </div>
          {expanded && (
            <div
              className="video-index-fields"
              onKeyDown={(e) => e.stopPropagation()}
            >
              {choice === 'video' && (
                <label className="capture-language">
                  <span>Include</span>
                  <select
                    value={mode}
                    onChange={(e) => {
                      const next = e.target.value as VideoScope;
                      if (!includesSpeech(next)) setGenerate(false);
                      setCustom(next);
                    }}
                  >
                    {momentScopes.map((s) => (
                      <option key={s} value={s}>
                        {momentNames[s]}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {frames && (
                <>
                  <label className="capture-language">
                    <span>Frame model</span>
                    <select
                      value={frameModel}
                      disabled={mode === 'all'}
                      onChange={(e) => edit({ model: e.target.value })}
                    >
                      <option value={SIGLIP}>SigLIP 2</option>
                      <option value={DINO}>DINOv2 · image only</option>
                    </select>
                  </label>
                  <label className="capture-language">
                    <span>Sample rate</span>
                    <select
                      value={fps}
                      onChange={(e) => edit({ fps: Number(e.target.value) })}
                    >
                      <option value="0.5">Every 2 seconds</option>
                      <option value="1">Every second</option>
                      <option value="2">2 frames per second</option>
                      <option value="4">4 frames per second</option>
                    </select>
                  </label>
                </>
              )}
              {motion && (
                <label className="capture-language">
                  <span>Clipstral</span>
                  <select
                    value={seconds}
                    onChange={(e) => edit({ window: Number(e.target.value) })}
                  >
                    {[2, 4, 8].map((n) => (
                      <option key={n} value={n}>
                        {n} second clips
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label className="capture-language">
                <input
                  type="checkbox"
                  checked={overwrite}
                  onChange={(e) => setOverwrite(e.target.checked)}
                />
                Rebuild existing embeddings
              </label>
              {status && choice !== 'photo' && (
                <p>
                  {status.videos.toLocaleString()} videos ·{' '}
                  {status.frames.toLocaleString()} frames ·{' '}
                  {status.clips.toLocaleString()} clips
                  {' · '}
                  {(status.transcripts ?? 0).toLocaleString()} transcript cues
                  {status.bytes > 0 && ` · ${fmtSize(status.bytes)}`}
                </p>
              )}
              {status?.motionReady === false && (motion || speech) && (
                <p>
                  Motion and transcript search require Clipstral on the server.
                  Choose Frames only to use the image model.
                </p>
              )}
              {choice === 'video' && (
                <button
                  type="button"
                  className="video-moments-options"
                  disabled={busy}
                  onClick={() => submit(true)}
                >
                  Clear video index · {momentNames[mode]}…
                </button>
              )}
            </div>
          )}
          {error && <span role="alert">{error}</span>}
        </>
      )}
    </section>
  );
}
