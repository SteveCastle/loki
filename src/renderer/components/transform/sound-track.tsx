// Direct's sound track: pick an audio file or a clip among the inputs, say what its sound drives, and choose which
// part of it the video hears. The window is exactly as long as the video (its real frame count at 24 fps) and moves
// on the frame grid: drag the waveform under it, click the overview, step window by window, or nudge with the keys.
// A long video's chunks are marked inside the window, and each one can be played on its own: that part is what the
// engine gives that chunk (loki-reshoot --audio-track).
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { mediaKind, soundChunkSpans, toFrame, VOICE_MAX_SECONDS, type SoundTrack, type SoundUse } from './intents';
import { Segmented, type SegOption } from './segmented';
import { GlyphMusic } from './icons';

const USE_OPTIONS: Array<SegOption<SoundUse>> = [
  { value: 'soundtrack', label: 'Soundtrack', sub: 'music + voices, in sync' },
  { value: 'music', label: 'Music', sub: 'its beat, new voices' },
  { value: 'dialogue', label: 'Dialogue', sub: 'lip-sync its words' },
  { value: 'voice', label: 'Voice', sub: 'its voice, new words' },
];

const USE_NOTES: Record<SoundUse, string> = {
  soundtrack: 'The video’s sound is this part of the track: its music, voices and sounds play in sync, and voices are lip-synced on screen.',
  music: 'The video plays to this part of the track’s music, in sync: movement and cuts follow its beat. Voices and other sounds are new.',
  dialogue: 'The speech in this part of the track is the dialogue: whoever speaks on screen says its words, lip-synced. Music and other sounds are new.',
  voice: `Only the voice is taken from this part (its timbre and delivery, up to ${VOICE_MAX_SECONDS} s); the words come from the prompt.`,
};

/** m:ss.cc */
export function fmtTime(t: number): string {
  const s = Math.max(0, t);
  const m = Math.floor(s / 60);
  const rest = s - m * 60;
  return `${m}:${rest.toFixed(2).padStart(5, '0')}`;
}

/** "1:02.5", "62.5" or "62" -> seconds; null when it is not a time. */
export function parseTime(text: string): number | null {
  const m = text.trim().match(/^(?:(\d+):)?(\d+(?:\.\d*)?)$/);
  if (!m) return null;
  return (m[1] ? parseInt(m[1], 10) * 60 : 0) + parseFloat(m[2]);
}

// --- the track's sound: its length and a waveform --------------------------------------------------------------

interface TrackSound {
  /** Seconds, once known (from the media element's metadata, or the decoded sound). */
  duration: number | null;
  /** Peak level per bucket (0..1) over the whole track, once decoded; null = none (yet, or not readable here). */
  peaks: Float32Array | null;
  status: 'loading' | 'ready' | 'nowave';
}

const PEAK_BUCKETS = 4000;
/** Files past this size are not decoded for a waveform (it would hold the whole file in memory). */
const WAVE_MAX_BYTES = 400 * 1024 * 1024;
const waveCache = new Map<string, Promise<{ duration: number; peaks: Float32Array } | null>>();

function decodeWave(url: string): Promise<{ duration: number; peaks: Float32Array } | null> {
  const hit = waveCache.get(url);
  if (hit) return hit;
  const job = (async () => {
    const AC: typeof AudioContext | undefined = (window as any).AudioContext || (window as any).webkitAudioContext;
    if (!AC || typeof fetch !== 'function') return null;
    const res = await fetch(url);
    if (!res.ok) return null;
    const size = Number(res.headers.get('content-length') || 0);
    if (size > WAVE_MAX_BYTES) return null;
    const bytes = await res.arrayBuffer();
    const ctx = new AC();
    try {
      const buf = await ctx.decodeAudioData(bytes);
      const peaks = new Float32Array(PEAK_BUCKETS);
      const per = buf.length / PEAK_BUCKETS;
      for (let c = 0; c < buf.numberOfChannels; c += 1) {
        const d = buf.getChannelData(c);
        for (let b = 0; b < PEAK_BUCKETS; b += 1) {
          let m = peaks[b];
          const end = Math.min(d.length, Math.floor((b + 1) * per));
          // (a stride keeps long tracks quick; peaks of music stay visible)
          const step = Math.max(1, Math.floor(per / 256));
          for (let i = Math.floor(b * per); i < end; i += step) {
            const v = Math.abs(d[i]);
            if (v > m) m = v;
          }
          peaks[b] = m;
        }
      }
      let top = 0;
      peaks.forEach((v) => {
        top = Math.max(top, v);
      });
      if (top > 0) peaks.forEach((v, i) => (peaks[i] = Math.sqrt(v / top)));
      return { duration: buf.duration, peaks };
    } finally {
      void ctx.close();
    }
  })().catch(() => null);
  waveCache.set(url, job);
  return job;
}

function useTrackSound(url: string | null): TrackSound {
  const [state, setState] = useState<TrackSound>({ duration: null, peaks: null, status: 'loading' });
  useEffect(() => {
    if (!url) return undefined;
    let live = true;
    setState({ duration: null, peaks: null, status: 'loading' });
    // the length comes quickly from the metadata; the waveform when the sound is decoded
    const probe = new Audio();
    probe.preload = 'metadata';
    probe.onloadedmetadata = () => {
      if (live && Number.isFinite(probe.duration)) setState((s) => ({ ...s, duration: s.duration ?? probe.duration }));
    };
    probe.src = url;
    void decodeWave(url).then((w) => {
      if (!live) return;
      setState((s) => (w ? { duration: w.duration, peaks: w.peaks, status: 'ready' } : { ...s, status: 'nowave' }));
    });
    return () => {
      live = false;
      probe.removeAttribute('src');
      probe.load();
    };
  }, [url]);
  return state;
}

/** Draws the waveform of [t0, t1] seconds into a canvas the size of its box. */
function drawWave(canvas: HTMLCanvasElement | null, peaks: Float32Array | null, duration: number, t0: number, t1: number) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const g = canvas.getContext('2d');
  if (!g) return;
  g.clearRect(0, 0, w, h);
  const mid = h / 2;
  g.fillStyle = getComputedStyle(canvas).color || 'rgba(255,255,255,0.45)';
  if (!peaks || duration <= 0) {
    g.fillRect(0, mid - dpr / 2, w, dpr);
    return;
  }
  const n = peaks.length;
  for (let x = 0; x < w; x += 1) {
    const a = t0 + ((t1 - t0) * x) / w;
    const b = t0 + ((t1 - t0) * (x + 1)) / w;
    if (b < 0 || a > duration) continue;
    const i0 = Math.max(0, Math.floor((a / duration) * n));
    const i1 = Math.min(n, Math.max(i0 + 1, Math.ceil((b / duration) * n)));
    let m = 0;
    for (let i = i0; i < i1; i += 1) m = Math.max(m, peaks[i]);
    const half = Math.max(dpr / 2, m * (mid - dpr));
    g.fillRect(x, mid - half, 1, half * 2);
  }
}

// --- playback of a range ----------------------------------------------------------------------------------------

function useRangePlayer(url: string | null) {
  const audio = useRef<HTMLAudioElement | null>(null);
  const raf = useRef(0);
  const [playing, setPlaying] = useState<{ from: number; to: number; label: string } | null>(null);
  const [at, setAt] = useState<number | null>(null);
  const stop = useCallback(() => {
    cancelAnimationFrame(raf.current);
    audio.current?.pause();
    setPlaying(null);
    setAt(null);
  }, []);
  useEffect(() => {
    if (!url) return undefined;
    const a = new Audio();
    a.preload = 'auto';
    a.src = url;
    audio.current = a;
    return () => {
      cancelAnimationFrame(raf.current);
      a.pause();
      a.removeAttribute('src');
      a.load();
      audio.current = null;
      setPlaying(null);
      setAt(null);
    };
  }, [url]);
  const play = useCallback(
    (from: number, to: number, label: string) => {
      const a = audio.current;
      if (!a) return;
      cancelAnimationFrame(raf.current);
      a.currentTime = from;
      setPlaying({ from, to, label });
      setAt(from);
      const tick = () => {
        if (a.currentTime >= to || a.ended) {
          stop();
          return;
        }
        setAt(a.currentTime);
        raf.current = requestAnimationFrame(tick);
      };
      void a.play().then(
        () => {
          raf.current = requestAnimationFrame(tick);
        },
        () => stop()
      );
    },
    [stop]
  );
  return { play, stop, playing, at };
}

// --- the editor -------------------------------------------------------------------------------------------------

export interface SoundTrackEditorProps {
  /** Inputs whose sound can be the track (audio files and videos), in input order. */
  candidates: string[];
  track: SoundTrack | null;
  /** How long the window is: the video's length (a voice reference at most 30 s). */
  windowSeconds: number;
  /** The video's chunk frame counts (one entry for a plain run). */
  chunks: number[];
  mediaUrl: (path: string) => string;
  onChange: (track: SoundTrack | null) => void;
}

function baseName(p: string): string {
  return p.split(/[\\/]/).pop() || p;
}

export default function SoundTrackEditor({ candidates, track, windowSeconds, chunks, mediaUrl, onChange }: SoundTrackEditorProps) {
  const url = track ? mediaUrl(track.path) : null;
  const sound = useTrackSound(url);
  const player = useRangePlayer(url);
  const len = windowSeconds;
  const duration = sound.duration;
  // the last start that keeps the whole window on the track (a track shorter than the video starts at 0)
  const maxStart = duration !== null ? Math.max(0, Math.floor((duration - len) * 24) / 24) : Infinity;
  const start = track ? Math.min(toFrame(track.start), maxStart) : 0;
  const end = start + len;
  const synced = track?.use !== 'voice';
  const spans = useMemo(() => (synced && chunks.length > 1 ? soundChunkSpans(chunks, start) : []), [synced, chunks, start]);

  const setStart = useCallback(
    (t: number) => {
      if (!track) return;
      const next = Math.min(Math.max(0, toFrame(t)), maxStart);
      if (next !== track.start) onChange({ ...track, start: next });
    },
    [track, maxStart, onChange]
  );

  // a new window stops what plays
  const { stop } = player;
  useEffect(() => stop(), [start, len, track?.path, stop]);

  // --- detail view: the window with a little of the track either side; dragging slides the track under it
  const pad = Math.max(0.5, len * 0.2);
  const view0 = start - pad;
  const view1 = end + pad;
  const detail = useRef<HTMLCanvasElement>(null);
  const overview = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    drawWave(detail.current, sound.peaks, duration ?? 0, view0, view1);
  }, [sound.peaks, duration, view0, view1]);
  useEffect(() => {
    drawWave(overview.current, sound.peaks, duration ?? 0, 0, duration ?? 1);
  }, [sound.peaks, duration]);
  useEffect(() => {
    // the canvases follow their boxes
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => {
      drawWave(detail.current, sound.peaks, duration ?? 0, view0, view1);
      drawWave(overview.current, sound.peaks, duration ?? 0, 0, duration ?? 1);
    }) : null;
    if (ro && detail.current) ro.observe(detail.current);
    if (ro && overview.current) ro.observe(overview.current);
    return () => ro?.disconnect();
  }, [sound.peaks, duration, view0, view1]);

  const drag = useRef<{ x: number; start: number; secsPerPx: number; moved: boolean } | null>(null);
  const onDetailDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest('button')) return;
    const box = e.currentTarget.getBoundingClientRect();
    drag.current = { x: e.clientX, start, secsPerPx: (view1 - view0) / Math.max(1, box.width), moved: false };
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };
  const onDetailMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d) return;
    const dx = e.clientX - d.x;
    if (Math.abs(dx) > 2) d.moved = true;
    // the track moves with the pointer: dragging left brings later sound into the window
    if (d.moved) setStart(d.start - dx * d.secsPerPx);
  };
  const onDetailUp = () => {
    drag.current = null;
  };

  const overviewDrag = useRef(false);
  const placeFromOverview = (e: React.PointerEvent<HTMLDivElement>) => {
    if (duration === null) return;
    const box = e.currentTarget.getBoundingClientRect();
    const t = ((e.clientX - box.left) / Math.max(1, box.width)) * duration;
    setStart(t - len / 2);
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
      ' ': () => (player.playing ? player.stop() : player.play(start, end, 'window')),
    };
    const k = keys[e.key];
    if (k) {
      e.preventDefault();
      k();
    }
  };

  const [startText, setStartText] = useState<string | null>(null);
  const commitStart = () => {
    if (startText === null) return;
    const t = parseTime(startText);
    if (t !== null) setStart(t);
    setStartText(null);
  };

  const pick = (path: string | null) => {
    if (!path) {
      onChange(null);
      return;
    }
    if (track?.path === path) return;
    // a clip (a music video as often as people talking) keeps its whole soundtrack, a music file gives its music
    const use: SoundUse = track?.use ?? (mediaKind(path) === 'video' ? 'soundtrack' : 'music');
    onChange({ path, use, start: 0, keep: track?.keep ?? use === 'soundtrack' });
  };
  // the whole soundtrack is the one use where the track's own sound is the result's (nothing new is generated in it)
  const setUse = (use: SoundUse) => {
    if (track) onChange({ ...track, use, keep: use === 'soundtrack' ? true : track.use === 'soundtrack' ? false : track.keep });
  };

  const pct = (t: number) => `${((t - view0) / (view1 - view0)) * 100}%`;
  const playLabel = player.playing?.label;
  const shortTrack = duration !== null && duration < len - 1 / 48;

  return (
    <div className="ts-sound">
      <div className="ts-sound-sources" role="radiogroup" aria-label="Sound track source">
        <button type="button" role="radio" aria-checked={!track} className={`ts-sound-src${!track ? ' active' : ''}`} onClick={() => pick(null)}>
          None
        </button>
        {candidates.map((p) => {
          const active = track?.path === p;
          const video = mediaKind(p) === 'video';
          return (
            <button key={p} type="button" role="radio" aria-checked={active} className={`ts-sound-src${active ? ' active' : ''}`} onClick={() => pick(p)} title={p}>
              {video ? (
                <span className="ts-sound-src-thumb">
                  <video src={`${mediaUrl(p)}#t=0.1`} preload="metadata" muted playsInline />
                </span>
              ) : (
                <GlyphMusic />
              )}
              <span className="ts-sound-src-name">{baseName(p)}</span>
              {video ? <small>its sound</small> : null}
            </button>
          );
        })}
      </div>

      {track && (
        <>
          <Segmented<SoundUse> label="What the sound track drives" value={track.use} onChange={setUse} options={USE_OPTIONS} />

          <div
            className="ts-sound-overview"
            onPointerDown={(e) => {
              overviewDrag.current = true;
              e.currentTarget.setPointerCapture?.(e.pointerId);
              placeFromOverview(e);
            }}
            onPointerMove={(e) => overviewDrag.current && placeFromOverview(e)}
            onPointerUp={() => {
              overviewDrag.current = false;
            }}
            title="Click or drag to move the window along the whole track"
          >
            <canvas ref={overview} aria-hidden="true" />
            {duration !== null && duration > 0 && (
              <div
                className="ts-sound-overview-win"
                style={{ left: `${(start / duration) * 100}%`, width: `${(Math.min(len, duration) / duration) * 100}%` }}
              />
            )}
            {duration !== null && player.at !== null && <div className="ts-sound-overview-head" style={{ left: `${(player.at / duration) * 100}%` }} />}
          </div>

          <div
            className="ts-sound-detail"
            role="slider"
            tabIndex={0}
            aria-label="Sound window start"
            aria-valuemin={0}
            aria-valuemax={Number.isFinite(maxStart) ? maxStart : undefined}
            aria-valuenow={start}
            aria-valuetext={`${fmtTime(start)} to ${fmtTime(end)}`}
            onKeyDown={onKey}
            onPointerDown={onDetailDown}
            onPointerMove={onDetailMove}
            onPointerUp={onDetailUp}
            onPointerCancel={onDetailUp}
            title="Drag the sound to slide it under the window · ← → one frame, Shift one second · PgUp/PgDn a whole window · Space plays"
          >
            <canvas ref={detail} aria-hidden="true" />
            <div className="ts-sound-shade" style={{ left: 0, width: pct(start) }} />
            <div className="ts-sound-shade" style={{ left: pct(end), right: 0 }} />
            <div className="ts-sound-win" style={{ left: pct(start), width: `calc(${pct(end)} - ${pct(start)})` }}>
              <span className="ts-sound-win-edge">{fmtTime(start)}</span>
              <span className="ts-sound-win-edge end">{fmtTime(end)}</span>
            </div>
            {spans.map(([a, b], i) => (
              <React.Fragment key={i}>
                {i > 0 && <div className="ts-sound-cut" style={{ left: pct(a) }} />}
                <button
                  type="button"
                  className={`ts-sound-chunk${playLabel === `chunk ${i + 1}` ? ' playing' : ''}`}
                  style={{ left: pct(a), width: `calc(${pct(b)} - ${pct(a)})` }}
                  onClick={() => (playLabel === `chunk ${i + 1}` ? player.stop() : player.play(a, b, `chunk ${i + 1}`))}
                  aria-label={`Play chunk ${i + 1}: ${fmtTime(a)} to ${fmtTime(b)}`}
                  title={`Chunk ${i + 1} hears ${fmtTime(a)} – ${fmtTime(b)} · click to play it`}
                >
                  {i + 1}
                </button>
              </React.Fragment>
            ))}
            {player.at !== null && <div className="ts-sound-head" style={{ left: pct(player.at) }} />}
            {sound.status === 'loading' && !sound.peaks && <span className="ts-sound-msg">Reading the sound…</span>}
          </div>

          <div className="ts-sound-bar">
            <button
              type="button"
              className={`ts-sound-btn primary${playLabel === 'window' ? ' on' : ''}`}
              onClick={() => (playLabel === 'window' ? player.stop() : player.play(start, end, 'window'))}
              aria-label={playLabel === 'window' ? 'Stop' : 'Play the window'}
            >
              {playLabel === 'window' ? '■ Stop' : '▶ Play'}
            </button>
            <button type="button" className="ts-sound-btn" onClick={() => setStart(start - len)} disabled={start <= 0} title="The window before this one (consecutive, no overlap)">
              ◀ Previous
            </button>
            <button
              type="button"
              className="ts-sound-btn"
              onClick={() => setStart(start + len)}
              disabled={start >= maxStart}
              title="The window right after this one (exactly one video later, no gap or overlap): make the next part of the track"
            >
              Next ▶
            </button>
            <label className="ts-sound-start">
              <span>Start</span>
              <input
                type="text"
                inputMode="decimal"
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
                aria-label="Sound window start (m:ss.cc)"
                spellCheck={false}
              />
            </label>
            <span className="ts-sound-span">
              → {fmtTime(end)} · {Math.round(len * 24)} frames
              {duration !== null ? ` of ${fmtTime(duration)}` : ''}
            </span>
          </div>

          {synced && (
            <label className="ts-check">
              <input type="checkbox" checked={!!track.keep} onChange={(e) => onChange({ ...track, keep: e.target.checked })} />
              <span>
                Put the track’s own sound on the result{' '}
                <span className="ts-sound-keep-hint">
                  {track.use === 'soundtrack'
                    ? '· exact, so results made window after window join into the original track'
                    : '· replaces the new voices and sounds with the track’s'}
                </span>
              </span>
            </label>
          )}
          <p className="ts-note">
            {USE_NOTES[track.use]}
            {spans.length > 1 ? ` Each of the ${spans.length} chunks hears its own part (the numbers in the window; click one to hear it).` : ''}
            {' '}It is <code>&lt;Audio 1&gt;</code> in the prompt, and the run tells the model what to take from it.
          </p>
          {shortTrack && <p className="ts-note warn">The track is {fmtTime(duration as number)} long, shorter than the video: the rest of the video has no sound to follow.</p>}
          {sound.status === 'nowave' && duration === null && <p className="ts-note warn">Couldn’t read this file’s sound here; the server can still use it.</p>}
          {sound.status === 'nowave' && duration !== null && <p className="ts-note">No waveform for this file (too big, or its sound can’t be read here); the window still works.</p>}
        </>
      )}
    </div>
  );
}
