// Direct's motion track: pick a clip among the inputs whose movement the result performs, and choose which part of
// it. Like the sound track, the window is exactly as long as the video (its real frame count at 24 fps) and moves on
// the frame grid: click or drag the filmstrip, step window by window, or nudge with the keys. The preview shows the
// clip in the output's shape as the engine frames it (crop to fill, pad to fit, stretch), and a long video's chunks
// are marked in the window, each playable on its own: those frames are what the engine gives that chunk
// (loki-reshoot --motion-track). A clip that is also the sound track shares its window.
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { soundChunkSpans, toFrame, type MotionFit, type MotionTrack } from './intents';
import { Segmented, type SegOption } from './segmented';
import { fmtTime, parseTime } from './sound-track';

const FIT_OPTIONS: Array<SegOption<MotionFit>> = [
  { value: 'crop', label: 'Crop', sub: 'fill the frame' },
  { value: 'pad', label: 'Fit', sub: 'whole clip, bars' },
  { value: 'stretch', label: 'Stretch', sub: 'squash to fit' },
];
const OBJECT_FIT: Record<MotionFit, React.CSSProperties['objectFit']> = { crop: 'cover', pad: 'contain', stretch: 'fill' };

const STRIP_FRAMES = 16;

function baseName(p: string): string {
  return p.split(/[\\/]/).pop() || p;
}

/** The clip's length and a filmstrip of it (frames grabbed from a hidden player, one after another). */
function useFilmstrip(url: string | null): { duration: number | null; frames: Array<HTMLCanvasElement | null> } {
  const [duration, setDuration] = useState<number | null>(null);
  const [frames, setFrames] = useState<Array<HTMLCanvasElement | null>>([]);
  useEffect(() => {
    if (!url) return undefined;
    let live = true;
    setDuration(null);
    setFrames([]);
    const v = document.createElement('video');
    v.muted = true;
    v.preload = 'auto';
    v.crossOrigin = 'anonymous';
    const grabbed: Array<HTMLCanvasElement | null> = [];
    let i = 0;
    const seekNext = () => {
      if (!live || !Number.isFinite(v.duration) || i >= STRIP_FRAMES) return;
      v.currentTime = ((i + 0.5) * v.duration) / STRIP_FRAMES;
    };
    v.onloadedmetadata = () => {
      if (!live) return;
      if (Number.isFinite(v.duration)) setDuration(v.duration);
      seekNext();
    };
    v.onseeked = () => {
      if (!live) return;
      try {
        const c = document.createElement('canvas');
        const h = 72;
        c.height = h;
        c.width = Math.max(1, Math.round((h * (v.videoWidth || 16)) / (v.videoHeight || 9)));
        c.getContext('2d')?.drawImage(v, 0, 0, c.width, c.height);
        grabbed[i] = c;
      } catch {
        grabbed[i] = null;
      }
      i += 1;
      setFrames([...grabbed]);
      seekNext();
    };
    v.src = url;
    return () => {
      live = false;
      v.removeAttribute('src');
      v.load();
    };
  }, [url]);
  return { duration, frames };
}

function drawStrip(canvas: HTMLCanvasElement | null, frames: Array<HTMLCanvasElement | null>) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const g = canvas.getContext('2d');
  if (!g) return;
  g.clearRect(0, 0, w, h);
  const cell = w / STRIP_FRAMES;
  frames.forEach((f, i) => {
    if (!f) return;
    // each cell shows the middle of its frame, cropped to the cell
    const scale = Math.max(cell / f.width, h / f.height);
    const sw = cell / scale;
    const sh = h / scale;
    g.drawImage(f, (f.width - sw) / 2, (f.height - sh) / 2, sw, sh, i * cell, 0, Math.ceil(cell), h);
  });
}

export interface MotionTrackEditorProps {
  /** Inputs whose motion can be the track (videos), in input order. */
  candidates: string[];
  track: MotionTrack | null;
  /** The video's length in seconds (its frames at 24 fps). */
  windowSeconds: number;
  /** The video's chunk frame counts (one entry for a plain run). */
  chunks: number[];
  /** The output's width / height (the preview's shape); null = not known yet. */
  aspect: number | null;
  /** When the same clip is the sound track: its start, which the motion window follows. */
  linkedStart: number | null;
  mediaUrl: (path: string) => string;
  onChange: (track: MotionTrack | null) => void;
}

export default function MotionTrackEditor({ candidates, track, windowSeconds, chunks, aspect, linkedStart, mediaUrl, onChange }: MotionTrackEditorProps) {
  const url = track ? mediaUrl(track.path) : null;
  const { duration, frames } = useFilmstrip(url);
  const len = windowSeconds;
  const linked = linkedStart !== null;
  const maxStart = duration !== null ? Math.max(0, Math.floor((duration - len) * 24) / 24) : Infinity;
  const start = track ? Math.min(toFrame(linked ? (linkedStart as number) : track.start), maxStart) : 0;
  const end = start + len;
  const spans = useMemo(() => (chunks.length > 1 ? soundChunkSpans(chunks, start) : []), [chunks, start]);

  const setStart = useCallback(
    (t: number) => {
      if (!track || linked) return;
      const next = Math.min(Math.max(0, toFrame(t)), maxStart);
      if (next !== track.start) onChange({ ...track, start: next });
    },
    [track, linked, maxStart, onChange]
  );

  // --- the preview: the window's first frame, or the range being played
  const video = useRef<HTMLVideoElement>(null);
  const raf = useRef(0);
  const [playing, setPlaying] = useState<{ to: number; label: string } | null>(null);
  const [at, setAt] = useState<number | null>(null);
  const stop = useCallback(() => {
    cancelAnimationFrame(raf.current);
    video.current?.pause();
    setPlaying(null);
    setAt(null);
  }, []);
  const play = (from: number, to: number, label: string) => {
    const v = video.current;
    if (!v) return;
    cancelAnimationFrame(raf.current);
    v.currentTime = from;
    setPlaying({ to, label });
    setAt(from);
    const tick = () => {
      if (v.currentTime >= to || v.ended) {
        stop();
        if (video.current) video.current.currentTime = start;
        return;
      }
      setAt(v.currentTime);
      raf.current = requestAnimationFrame(tick);
    };
    void v.play().then(
      () => {
        raf.current = requestAnimationFrame(tick);
      },
      () => stop()
    );
  };
  // a new window stops what plays and shows its first frame
  useEffect(() => {
    stop();
    if (video.current && Number.isFinite(start)) video.current.currentTime = start;
  }, [start, len, track?.path, stop]);
  useEffect(() => () => cancelAnimationFrame(raf.current), []);

  // --- the filmstrip: the whole clip, the window on it
  const strip = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    drawStrip(strip.current, frames);
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => drawStrip(strip.current, frames)) : null;
    if (ro && strip.current) ro.observe(strip.current);
    return () => ro?.disconnect();
  }, [frames]);
  const dragging = useRef(false);
  const placeFromStrip = (e: React.PointerEvent<HTMLDivElement>) => {
    if (duration === null || (e.target as HTMLElement).closest('button')) return;
    const box = e.currentTarget.getBoundingClientRect();
    setStart(((e.clientX - box.left) / Math.max(1, box.width)) * duration - len / 2);
  };
  const onKey = (e: React.KeyboardEvent) => {
    const step = e.shiftKey ? 1 : 1 / 24;
    const keys: Record<string, () => void> = {
      ArrowLeft: () => setStart(start - step),
      ArrowRight: () => setStart(start + step),
      PageUp: () => setStart(start - len),
      PageDown: () => setStart(start + len),
      Home: () => setStart(0),
      End: () => setStart(maxStart),
      ' ': () => (playing ? stop() : play(start, end, 'window')),
    };
    const k = keys[e.key];
    if (k) {
      e.preventDefault();
      k();
    }
  };
  const pct = (t: number) => (duration ? `${(t / duration) * 100}%` : '0%');

  const [startText, setStartText] = useState<string | null>(null);
  const commitStart = () => {
    if (startText === null) return;
    const t = parseTime(startText);
    if (t !== null) setStart(t);
    setStartText(null);
  };

  const pick = (path: string | null) => {
    if (!path) onChange(null);
    else if (track?.path !== path) onChange({ path, start: 0, fit: track?.fit ?? 'crop', camera: track?.camera ?? false });
  };
  const label = playing?.label;
  const shortClip = duration !== null && duration < len - 1 / 48;

  return (
    <div className="ts-sound ts-motion">
      <div className="ts-sound-sources" role="radiogroup" aria-label="Motion track source">
        <button type="button" role="radio" aria-checked={!track} className={`ts-sound-src${!track ? ' active' : ''}`} onClick={() => pick(null)}>
          None
        </button>
        {candidates.map((p) => {
          const active = track?.path === p;
          return (
            <button key={p} type="button" role="radio" aria-checked={active} className={`ts-sound-src${active ? ' active' : ''}`} onClick={() => pick(p)} title={p}>
              <span className="ts-sound-src-thumb">
                <video src={`${mediaUrl(p)}#t=0.1`} preload="metadata" muted playsInline />
              </span>
              <span className="ts-sound-src-name">{baseName(p)}</span>
              <small>its motion</small>
            </button>
          );
        })}
      </div>

      {track && url && (
        <>
          <div className="ts-motion-stage">
            <div className="ts-motion-frame" style={{ aspectRatio: aspect ? String(aspect) : '16 / 9' }} title="The clip as the engine frames it in the output's shape">
              <video ref={video} src={url} muted playsInline preload="auto" style={{ objectFit: OBJECT_FIT[track.fit] }} />
              <span className="ts-motion-time">{fmtTime(at ?? start)}</span>
            </div>
            <div className="ts-motion-side">
              <Segmented<MotionFit> label="How the clip fills the frame" value={track.fit} onChange={(fit) => onChange({ ...track, fit })} options={FIT_OPTIONS} />
              <label className="ts-check">
                <input type="checkbox" checked={!!track.camera} onChange={(e) => onChange({ ...track, camera: e.target.checked })} />
                <span>Follow its camera move too</span>
              </label>
            </div>
          </div>

          <div
            className="ts-sound-detail ts-motion-strip"
            role="slider"
            tabIndex={0}
            aria-label="Motion window start"
            aria-valuemin={0}
            aria-valuemax={Number.isFinite(maxStart) ? maxStart : undefined}
            aria-valuenow={start}
            aria-valuetext={`${fmtTime(start)} to ${fmtTime(end)}`}
            aria-disabled={linked}
            onKeyDown={onKey}
            onPointerDown={(e) => {
              dragging.current = true;
              e.currentTarget.setPointerCapture?.(e.pointerId);
              placeFromStrip(e);
            }}
            onPointerMove={(e) => dragging.current && placeFromStrip(e)}
            onPointerUp={() => {
              dragging.current = false;
            }}
            title={linked ? 'The window follows the sound track (same clip)' : 'Click or drag to move the window · ← → one frame, Shift one second · PgUp/PgDn a whole window · Space plays'}
          >
            <canvas ref={strip} aria-hidden="true" />
            {duration !== null && (
              <>
                <div className="ts-sound-shade" style={{ left: 0, width: pct(start) }} />
                <div className="ts-sound-shade" style={{ left: pct(Math.min(end, duration)), right: 0 }} />
                <div className="ts-sound-win" style={{ left: pct(start), width: `calc(${pct(Math.min(end, duration))} - ${pct(start)})` }}>
                  <span className="ts-sound-win-edge">{fmtTime(start)}</span>
                  <span className="ts-sound-win-edge end">{fmtTime(end)}</span>
                </div>
                {spans.map(([a, b], i) => (
                  <React.Fragment key={i}>
                    {i > 0 && <div className="ts-sound-cut" style={{ left: pct(a) }} />}
                    <button
                      type="button"
                      className={`ts-sound-chunk${label === `chunk ${i + 1}` ? ' playing' : ''}`}
                      style={{ left: pct(a), width: `calc(${pct(b)} - ${pct(a)})` }}
                      onClick={() => (label === `chunk ${i + 1}` ? stop() : play(a, b, `chunk ${i + 1}`))}
                      aria-label={`Play chunk ${i + 1}: ${fmtTime(a)} to ${fmtTime(b)}`}
                      title={`Chunk ${i + 1} follows ${fmtTime(a)} – ${fmtTime(b)} · click to play it`}
                    >
                      {i + 1}
                    </button>
                  </React.Fragment>
                ))}
                {at !== null && <div className="ts-sound-head" style={{ left: pct(at) }} />}
              </>
            )}
            {duration === null && <span className="ts-sound-msg">Reading the clip…</span>}
          </div>

          <div className="ts-sound-bar">
            <button
              type="button"
              className={`ts-sound-btn primary${label === 'window' ? ' on' : ''}`}
              onClick={() => (label === 'window' ? stop() : play(start, end, 'window'))}
              aria-label={label === 'window' ? 'Stop' : 'Play the window'}
            >
              {label === 'window' ? '■ Stop' : '▶ Play'}
            </button>
            <button type="button" className="ts-sound-btn" onClick={() => setStart(start - len)} disabled={linked || start <= 0} title="The window before this one (consecutive, no overlap)">
              ◀ Previous
            </button>
            <button type="button" className="ts-sound-btn" onClick={() => setStart(start + len)} disabled={linked || start >= maxStart} title="The window right after this one (exactly one video later): make the next part of the clip">
              Next ▶
            </button>
            <label className="ts-sound-start">
              <span>Start</span>
              <input
                type="text"
                inputMode="decimal"
                disabled={linked}
                value={startText ?? fmtTime(start)}
                onChange={(e) => setStartText(e.target.value)}
                onFocus={(e) => {
                  setStartText(fmtTime(start));
                  e.currentTarget.select();
                }}
                onBlur={commitStart}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    commitStart();
                  } else if (e.key === 'Escape') {
                    setStartText(null);
                  }
                }}
                aria-label="Motion window start (m:ss.cc)"
                spellCheck={false}
              />
            </label>
            <span className="ts-sound-span">
              → {fmtTime(end)} · {Math.round(len * 24)} frames
              {duration !== null ? ` of ${fmtTime(duration)}` : ''}
            </span>
          </div>

          <p className="ts-note">
            The video performs this part of the clip’s movement, frame for frame. Only its motion is used: not its sound, people, clothes, setting or light
            {track.camera ? '' : ', nor its camera'}.
            {spans.length > 1 ? ` Each of the ${spans.length} chunks follows its own part (click a number to watch it).` : ''} It is <code>&lt;Video 1&gt;</code> in the prompt, and the run tells the model what to take from it.
          </p>
          {linked && <p className="ts-note">It is also the sound track, so the moves follow the sound track’s window: move that one.</p>}
          {shortClip && <p className="ts-note warn">The clip is {fmtTime(duration as number)} long, shorter than the video: its last frame is held for the rest.</p>}
        </>
      )}
    </div>
  );
}

/** An image's width / height once it loads (the output's shape when the video follows its first picture). */
export function useImageAspect(url: string | null): number | null {
  const [aspect, setAspect] = useState<number | null>(null);
  useEffect(() => {
    setAspect(null);
    if (!url) return undefined;
    let live = true;
    const img = new Image();
    img.onload = () => {
      if (live && img.naturalWidth && img.naturalHeight) setAspect(img.naturalWidth / img.naturalHeight);
    };
    img.src = url;
    return () => {
      live = false;
    };
  }, [url]);
  return aspect;
}
