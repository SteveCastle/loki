import { useEffect, useState } from 'react';
import { mediaServerBase } from '../../platform';
import { fmtSize } from '../../onboarding/requirements';
import usePalettePopover from '../../hooks/usePalettePopover';
import {
  DINO,
  INDEX_OPTIONS_KEY,
  readIndexOptions,
  type IndexOptions,
  SIGLIP,
} from '../../query/moments';
import { allTracks, type VideoTracks } from './index-plan';

interface IndexStatus {
  frames: number;
  clips: number;
  transcripts: number;
  videos: number;
  bytes: number;
  motionReady: boolean;
}

const choices = [
  ['midpoint', 'Midpoint', 'One image from the middle of each video'],
  ['frames', 'Frames', 'Sample still frames throughout each video'],
  ['motion', 'Motion', 'Index short video clips for motion search'],
  ['speech', 'Speech', 'Index timestamped transcript text'],
] as const;

type Props = {
  authToken: string;
  tracks: VideoTracks;
  change: (tracks: VideoTracks) => void;
  generate: boolean;
  setGenerate: (value: boolean) => void;
  transcribing: boolean;
  onClear: () => void;
  busy: boolean;
};

export default function VideoIndexOptions({
  authToken,
  tracks,
  change,
  generate,
  setGenerate,
  transcribing,
  onClear,
  busy,
}: Props) {
  const { open, setOpen, root, trigger, panel, id } = usePalettePopover();
  const [options, setOptions] = useState(readIndexOptions);
  const [status, setStatus] = useState<IndexStatus>();
  const { model, fps, window: seconds } = options;
  const { frames, motion, speech } = tracks;
  const selected = choices.filter(([key]) => tracks[key]);
  const close = () => {
    setOpen(false);
    trigger.current?.focus();
  };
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
    if (!open) return undefined;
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
  }, [open, authToken]);

  return (
    <div
      className="index-options"
      ref={root}
      onBlur={(event) => {
        if (
          event.relatedTarget &&
          !event.currentTarget.contains(event.relatedTarget as Node)
        )
          setOpen(false);
      }}
      onKeyDown={(event) => {
        if (event.key === 'Escape' && open) {
          event.stopPropagation();
          event.preventDefault();
          close();
        }
      }}
    >
      <button
        type="button"
        className="index-trigger"
        ref={trigger}
        title={
          'Video indexing · ' + selected.map(([, name]) => name).join(', ')
        }
        aria-label="Video indexing options"
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => setOpen(!open)}
      >
        <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
          <path
            d="m2 4 4 4 4-4"
            stroke="currentColor"
            strokeWidth="1.6"
            fill="none"
          />
        </svg>
      </button>
      {open && (
        <div
          className="query-mode-options video-index-fields"
          role="dialog"
          aria-label="Video indexing"
          id={id}
          ref={panel}
        >
          <div className="generate-mode-row">
            <strong>Video indexing</strong>
            <button type="button" className="person-rename-btn" onClick={close}>
              Done
            </button>
          </div>
          <div className="index-presets">
            <button type="button" onClick={() => change(allTracks)}>
              All
            </button>
            <button
              type="button"
              onClick={() =>
                change({
                  midpoint: true,
                  frames: false,
                  motion: false,
                  speech: false,
                })
              }
            >
              Midpoint only
            </button>
          </div>
          <div className="index-tracks">
            {choices.map(([key, name, description]) => (
              <label key={key} title={description}>
                <input
                  type="checkbox"
                  checked={tracks[key]}
                  disabled={selected.length === 1 && tracks[key]}
                  onChange={() => change({ ...tracks, [key]: !tracks[key] })}
                />
                {name}
              </label>
            ))}
          </div>
          {speech &&
            (transcribing ? (
              <span>
                Speech will use the transcripts generated in this run.
              </span>
            ) : (
              <label title="Off uses existing transcripts only. New transcripts are saved to the library and .vtt files.">
                <input
                  type="checkbox"
                  checked={generate}
                  onChange={(e) => setGenerate(e.target.checked)}
                />
                Generate missing transcripts
              </label>
            ))}
          {(frames || motion || speech) && (
            <details>
              <summary>Advanced settings and coverage</summary>
              {frames && (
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
              {motion && (
                <label className="capture-language">
                  <span>Motion window</span>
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
              {status && (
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
                  Use Midpoint or Frames to index without it.
                </p>
              )}

              <button
                type="button"
                className="index-clear"
                disabled={busy}
                onClick={onClear}
              >
                Clear selected video tracks…
              </button>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
