import { useEffect, useState } from 'react';
import { mediaServerBase } from '../../platform';
import { fmtSize } from '../../onboarding/requirements';
import {
  DINO,
  INDEX_OPTIONS_KEY,
  SIGLIP,
  timeLabel,
  type MomentScope,
} from '../../query/moments';

interface IndexOptions {
  mode: MomentScope;
  model: string;
  fps: number;
  window: number;
}

interface IndexStatus {
  frames: number;
  clips: number;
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
    mode:
      saved.mode === 'motion' || saved.mode === 'frames' ? saved.mode : 'both',
    model: saved.model === DINO ? DINO : SIGLIP,
    fps: saved.fps && [0.5, 1, 2, 4].includes(saved.fps) ? saved.fps : 1,
    window: saved.window && [2, 4, 8].includes(saved.window) ? saved.window : 4,
  };
}

type Props = {
  authToken: string;
  canIndex: boolean;
  // May need to materialize the exact current search results. Only compute
  // this after the user starts the job, never while opening the palette.
  target: () => string;
  reference?: 'video' | 'image';
  momentTime?: number;
  onSearch: (scope: MomentScope, model: string) => void;
  onQueued: () => void;
};

export default function VideoMoments({
  authToken,
  canIndex,
  target,
  reference,
  momentTime,
  onSearch,
  onQueued,
}: Props) {
  const [options, setOptions] = useState(readOptions);
  const [expanded, setExpanded] = useState(false);
  const [status, setStatus] = useState<IndexStatus>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [overwrite, setOverwrite] = useState(false);
  const { mode, model, fps, window: seconds } = options;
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
    if (busy) return;
    setError('');
    try {
      const tail = target();
      if (!tail) throw new Error('No matching videos to index.');
      if (
        clear &&
        !window.confirm(
          'Remove the selected video embeddings for matching files? The original videos and tags will be kept.'
        )
      )
        return;
      setBusy(true);
      const input = [
        'video-embed',
        `--mode=${mode}`,
        `--model=${model}`,
        `--fps=${fps}`,
        `--window=${seconds}`,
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
    <section className="video-moments" aria-label="Video moments">
      {reference && (
        <div className="generate-mode-row">
          <span className="generate-label">Find similar</span>
          <div className="mode-toggle">
            <button
              type="button"
              className="mode-opt"
              onClick={() => onSearch('frames', model)}
              title={
                reference === 'video' && momentTime == null
                  ? 'Search using the middle frame'
                  : 'Find visually similar frames'
              }
            >
              {reference === 'image'
                ? 'Video frames'
                : momentTime != null
                ? 'This frame'
                : 'Middle frame'}
            </button>
            {reference === 'video' && (
              <button
                type="button"
                className="mode-opt"
                onClick={() => onSearch('motion', model)}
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
            <button
              type="button"
              className="generate-run-btn"
              disabled={busy}
              onClick={() => submit(false)}
              title="Run Video Embedding on matching videos. Existing work is reused unless you choose to rebuild."
            >
              {busy
                ? 'Queuing…'
                : overwrite
                ? 'Reindex videos'
                : 'Index videos'}
            </button>
            <button
              type="button"
              className="video-moments-options"
              aria-expanded={expanded}
              onClick={() => setExpanded(!expanded)}
              title="Video embedding options and coverage"
            >
              {mode === 'both'
                ? 'Frames + motion'
                : mode === 'frames'
                ? 'Frames'
                : 'Motion'}{' '}
              {expanded ? '▴' : '▾'}
            </button>
          </div>
          {expanded && (
            <div
              className="video-index-fields"
              onKeyDown={(e) => e.stopPropagation()}
            >
              <label className="capture-language">
                <span>Index</span>
                <select
                  value={mode}
                  onChange={(e) =>
                    edit({ mode: e.target.value as MomentScope })
                  }
                >
                  <option value="both">Frames + motion</option>
                  <option value="frames">Frames only</option>
                  <option value="motion">Motion only</option>
                </select>
              </label>
              {mode !== 'motion' && (
                <>
                  <label className="capture-language">
                    <span>Frame model</span>
                    <select
                      value={model}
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
              {mode !== 'frames' && (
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
              {status && (
                <p>
                  {status.videos.toLocaleString()} videos ·{' '}
                  {status.frames.toLocaleString()} frames ·{' '}
                  {status.clips.toLocaleString()} clips
                  {status.bytes > 0 && ` · ${fmtSize(status.bytes)}`}
                </p>
              )}
              {status?.motionReady === false && mode !== 'frames' && (
                <p>
                  Motion requires Clipstral on the server. Choose frames only to
                  use the image model.
                </p>
              )}
              <button
                type="button"
                className="video-moments-options"
                disabled={busy}
                onClick={() => submit(true)}
              >
                Clear selected index for matching files…
              </button>
            </div>
          )}
          {error && <span role="alert">{error}</span>}
        </>
      )}
    </section>
  );
}
