/*
 * slangfx studio — beat grid.
 *
 * One audio-bearing clip is nominated the SNAP TRACK. Its audio is analyzed
 * and the timeline then offers a musical grid that every other clip edge,
 * keyframe and drop snaps to. Three kinds of grid come out of one analysis,
 * and the snap track picks which one is live (`grid.mode`):
 *
 *   hits   the DRUM HITS themselves — onsets detected separately in the
 *          kick, snare and hat bands (a kick and a snare together are two
 *          hits), weighted by how hard each lands against its band's local
 *          level. Snapping to a hit is ms-accurate to the attack, which no
 *          tempo grid can be.
 *   beats  the TRACKED BEATS: the beat pulse followed through the track by
 *          a dynamic-programming beat tracker (a port of librosa's), each
 *          beat pulled onto the drum hit it lands on. Follows tempo drift;
 *          subdivisions are interpolated between consecutive beats.
 *   grid   a STEADY grid from one bpm + bar offset, the classic model —
 *          what a loop or a quantized track wants, and the fallback for
 *          projects analyzed before hits and beats existed.
 *
 * The grid is stored on the comp as plain JSON and is DERIVED from the clip
 * it names, never copied out of it:
 *
 *   comp.grid = { clipId, mode, bpm, offset, beatsPerBar, division, show,
 *                 beats: [src s…], beatPhase, hits: [[src s, strength, band]…],
 *                 hitBand, hitMin }
 *
 *   Every time is SOURCE time (the analysis's own frame of reference), so
 *   retiming the clip, trimming it, or sliding it along the timeline carries
 *   the grid with it — comp time of a source instant is
 *   clip.start + (src − clip.in) / rate, the same mapping the player uses.
 *
 * This module is UI-free (no DOM, no Web Audio) so it can run under node.
 * Drum hits are band-wise SuperFlux onset detection (see detectHits); the
 * beat tracker is a port of librosa's beat_track. All kept in this one file
 * so the test harnesses can load it from a data: URL.
 */

/** Snap granularities. `beats` is in quarter-note beats; bars scale with the
 * time signature. Triplets divide their parent note by three. */
export const DIVISIONS = [
  { id: '2bar', label: '2 bars', beats: (bpb) => bpb * 2 },
  { id: 'bar', label: '1 bar', beats: (bpb) => bpb },
  { id: '1/2', label: '1/2', beats: () => 2 },
  { id: '1/4', label: '1/4 (beat)', beats: () => 1 },
  { id: '1/4T', label: '1/4 triplet', beats: () => 2 / 3 },
  { id: '1/8', label: '1/8', beats: () => 0.5 },
  { id: '1/8T', label: '1/8 triplet', beats: () => 1 / 3 },
  { id: '1/16', label: '1/16', beats: () => 0.25 },
  { id: '1/16T', label: '1/16 triplet', beats: () => 1 / 6 },
  { id: '1/32', label: '1/32', beats: () => 0.125 },
];
export const DEFAULT_DIVISION = '1/4';

/** What the timeline snaps to. */
export const GRID_MODES = [
  { id: 'hits', label: 'drum hits' },
  { id: 'beats', label: 'tracked beats' },
  { id: 'grid', label: 'steady grid' },
];
export const DEFAULT_MODE = 'hits';

/** Hit bands, by index as stored: 0 kick (low), 1 snare (mid), 2 hat (high). */
export const HIT_BANDS = [
  { id: 'all', label: 'all hits', bands: [0, 1, 2] },
  { id: 'kick', label: 'kicks', bands: [0] },
  { id: 'snare', label: 'snares', bands: [1] },
  { id: 'hat', label: 'hats', bands: [2] },
];
export const DEFAULT_HIT_MIN = 0.15;

const divisionOf = (id) => DIVISIONS.find((d) => d.id === id) ?? DIVISIONS.find((d) => d.id === DEFAULT_DIVISION);

/* ---- tempo + bar line (steady grid) -------------------------------------- */

const HOP = 64;                 // envelope hop, in decimated samples
const TARGET_SR = 12000;        // decimated rate — kick/snare/hat energy all survives
const BINS = 256;               // phase-histogram resolution

/** Onset strength per hop, full-band and low-band only (kick-weighted, which
 * is what picks the bar's downbeat). Both are spectral-flux style: rises in
 * log-compressed band energy, minus a local mean so a sustained loud passage
 * doesn't read as one long onset. */
function onsetEnvelopes(samples, sr) {
  const factor = Math.max(1, Math.floor(sr / TARGET_SR));
  const dsr = sr / factor;
  const hopSec = (HOP * factor) / sr;
  const frames = Math.floor(samples.length / factor / HOP);
  if (frames < 8) return null;

  // One-pole low-pass at ~150 Hz splits the signal; the remainder is "high".
  const a = 1 - Math.exp((-2 * Math.PI * 150) / dsr);
  let lp = 0;
  const lowE = new Float64Array(frames);
  const highE = new Float64Array(frames);
  for (let f = 0; f < frames; f++) {
    let le = 0, he = 0;
    for (let k = 0; k < HOP; k++) {
      let x = 0;
      const base = (f * HOP + k) * factor;
      for (let j = 0; j < factor; j++) x += samples[base + j];
      x /= factor;
      lp += a * (x - lp);
      const hi = x - lp;
      le += lp * lp;
      he += hi * hi;
    }
    lowE[f] = Math.sqrt(le / HOP);
    highE[f] = Math.sqrt(he / HOP);
  }

  const compress = (e) => {
    let max = 0;
    for (let i = 0; i < e.length; i++) if (e[i] > max) max = e[i];
    const out = new Float64Array(e.length);
    if (max < 1e-9) return out;
    const k = Math.log1p(60);
    for (let i = 0; i < e.length; i++) out[i] = Math.log1p((60 * e[i]) / max) / k;
    return out;
  };
  const low = compress(lowE), high = compress(highE);

  const flux = (c) => {
    const out = new Float64Array(frames);
    for (let i = 1; i < frames; i++) out[i] = Math.max(0, c[i] - c[i - 1]);
    return out;
  };
  const detrend = (e) => {
    // moving mean over ~0.5 s via prefix sums
    const win = Math.max(3, Math.round(0.5 / hopSec));
    const pre = new Float64Array(e.length + 1);
    for (let i = 0; i < e.length; i++) pre[i + 1] = pre[i] + e[i];
    const out = new Float64Array(e.length);
    for (let i = 0; i < e.length; i++) {
      const lo = Math.max(0, i - win), hi = Math.min(e.length, i + win + 1);
      out[i] = Math.max(0, e[i] - (pre[hi] - pre[lo]) / (hi - lo));
    }
    return out;
  };
  const fl = flux(low), fh = flux(high);
  const all = new Float64Array(frames);
  for (let i = 0; i < frames; i++) all[i] = fl[i] + fh[i];
  return { all: detrend(all), low: detrend(fl), lowE, hopSec, frames };
}

/** Peakiness of the onset envelope folded at `period` frames: how much of
 * the onset energy lands in one phase. Returns the best phase, in frames. */
function foldScore(env, period) {
  const hist = new Float64Array(BINS);
  let total = 0;
  for (let i = 0; i < env.length; i++) {
    const v = env[i];
    if (!v) continue;
    const ph = (i / period) % 1;
    hist[Math.min(BINS - 1, Math.floor(ph * BINS))] += v;
    total += v;
  }
  if (total <= 0) return { score: 0, phase: 0 };
  // Box-smooth circularly over ~1.5 frames of the period.
  const w = Math.max(1, Math.round((BINS * 1.5) / period) | 1);
  const half = (w - 1) >> 1;
  let best = -1, bestBin = 0;
  for (let b = 0; b < BINS; b++) {
    let s = 0;
    for (let k = -half; k <= half; k++) s += hist[(b + k + BINS) % BINS];
    if (s > best) { best = s; bestBin = b; }
  }
  return { score: best / total, phase: ((bestBin + 0.5) / BINS) * period };
}

/**
 * Find a steady tempo and bar line in mono audio.
 * @param {Float32Array} samples
 * @param {number} sr
 * @returns {{bpm:number, offset:number, confidence:number}|null}
 *   offset = SOURCE time (s) of a bar line, in [0, one bar).
 */
export function analyzeBeats(samples, sr, { beatsPerBar = 4, minBpm = 70, maxBpm = 180 } = {}) {
  const env = onsetEnvelopes(samples, sr);
  if (!env) return null;
  const { all, lowE, hopSec, frames } = env;

  // Coarse tempo: autocorrelation of onset strength, biased toward the
  // 100–140 range where a pulse is most often felt, with the double-period
  // peak lending support (a true beat repeats at its own multiples).
  const acf = (lag) => {
    let s = 0;
    for (let i = 0; i + lag < frames; i++) s += all[i] * all[i + lag];
    return s / Math.max(1, frames - lag);
  };
  const lagLo = Math.floor(60 / maxBpm / hopSec);
  const lagHi = Math.ceil(60 / minBpm / hopSec);
  let bestLag = 0, bestScore = -1;
  for (let lag = lagLo; lag <= lagHi; lag++) {
    const bpm = 60 / (lag * hopSec);
    const prior = Math.exp(-0.5 * (Math.log2(bpm / 120) / 0.8) ** 2);
    const s = (acf(lag) + 0.5 * acf(lag * 2)) * prior;
    if (s > bestScore) { bestScore = s; bestLag = lag; }
  }
  if (bestLag <= 0 || bestScore <= 0) return null;

  // Fine tempo + phase: scan ±3% and keep the most sharply peaked fold.
  const bpm0 = 60 / (bestLag * hopSec);
  let best = { score: -1, bpm: bpm0, phase: 0 };
  for (let pct = -3; pct <= 3.0001; pct += 0.05) {
    const bpm = bpm0 * (1 + pct / 100);
    const r = foldScore(all, 60 / bpm / hopSec);
    if (r.score > best.score) best = { score: r.score, bpm, phase: r.phase };
  }
  const period = 60 / best.bpm;                        // seconds per beat
  // A frame's flux marks a rise somewhere inside it: take its centre.
  let offset = (best.phase + 0.5) * hopSec;

  // Which beat is the "one"? Kicks (low-band onsets) usually land there.
  const bpb = Math.max(1, Math.round(beatsPerBar));
  const votes = new Float64Array(bpb);
  const beats = Math.floor((frames * hopSec - offset) / period);
  for (let n = 0; n < beats; n++) {
    const c = Math.round((offset + n * period) / hopSec - 0.5);
    // Raw (uncompressed) low-band level just after the beat: an accented
    // kick on the one is louder than the others, which flux compression flattens.
    let l = 0;
    for (let d = 0; d <= 3; d++) {
      const i = c + d;
      if (i >= 0 && i < frames) l = Math.max(l, lowE[i]);
    }
    votes[n % bpb] += l;
  }
  let down = 0;
  for (let k = 1; k < bpb; k++) if (votes[k] > votes[down] * 1.02) down = k;
  offset += down * period;
  offset %= period * bpb;

  return {
    bpm: best.bpm,
    offset,
    // uniform onsets would put ~1.5 frames/period of the energy in the window
    confidence: Math.max(0, Math.min(1, (best.score * (60 / best.bpm / hopSec) / 1.5 - 1) / 10)),
  };
}

/* ---- drum hits: band-wise onset detection --------------------------------
 * This is drum transcription, not generic onset detection. A kick lives in
 * a handful of the spectrum's bands, so one full-band flux curve lets a hat
 * pattern, a bass line or a loud chorus bury it, and one label per hit
 * loses the snare that lands on a kick. So, after SuperFlux (Böck &
 * Widmer 2013) and the band-wise detection functions of drum transcription
 * (Klapuri 1999, Gillet & Richard 2008):
 *
 *   1. resample to 22.05 kHz through a windowed-sinc low-pass (no aliased
 *      cymbal folding down into the snare band); a 46 ms Hann STFT every
 *      5.8 ms for the snare and hat bands, and a 93 ms one at the same
 *      frames (low band decimated ×8) for the kick band, where 46 ms is
 *      only two cycles of a 40 Hz bass note;
 *   2. log-compressed magnitude, log1p(γ|X|), with γ set from a robust loud
 *      level of the track, so one impact can't set the scale for the rest;
 *   3. SuperFlux per bin (the rise over the max of the bin and its
 *      neighbours two frames back, so vibrato and slow swells don't count),
 *      pooled within three drum bands: kick 30–150 Hz (mean), snare/clap/
 *      tom 150 Hz–5 kHz and hat/cymbal 5–11 kHz (median across the band —
 *      a drum rises everywhere at once, a note only in its partials);
 *   4. every band peak-picked ON ITS OWN against an adaptive threshold — the
 *      local mean plus δ × the band's moving maximum over ±1.5 s — so a
 *      quiet verse keeps its hits and a busy hat line can't hide a kick;
 *   5. every candidate timed to the millisecond on its own band of the
 *      signal (zero-phase filtered: no delay), at the first ~1 ms bucket a
 *      quarter of the way up the attack;
 *   6. every candidate then judged on the spectrum that ARRIVED at that
 *      attack (makeArrival): a kick lands low power and decays, where a
 *      bass note holds; a snare or clap lands broadband noise across 1–5 kHz
 *      (a note's partials, or a kick's leak, cover a few bins), not as
 *      top-heavy as a hat; a hat lands its energy above 5 kHz. That rejects
 *      one drum leaking into another's band and pitched sounds in the mix.
 *
 * Simultaneous drums are separate hits: a kick and a snare on one instant
 * are two entries, so filtering to snares still finds that snare. */

const A_SR = 22050;              // analysis rate
const A_FFT = 1024;              // 46 ms window
const A_HOP = 128;               // 5.8 ms frames
const A_LAG = 2;                 // SuperFlux lag (~11.6 ms)
/** [lo, hi) Hz of the kick, snare and hat bands, by stored band index. */
export const DRUM_BANDS = [[30, 150], [150, 5000], [5000, A_SR / 2 + 1]];
/** Peak threshold per band, as a fraction of the band's local maximum. */
const BAND_DELTA = [0.2, 0.2, 0.2];

/** In-place iterative radix-2 complex FFT. */
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci;
        const ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

/** Resample to `outRate`. Downsampling goes through a Blackman-windowed
 * sinc low-pass at 0.45 × the new rate first: plain interpolation folds
 * 11–22 kHz cymbal energy back down onto the bands below. */
function resample(samples, sr, outRate) {
  if (sr === outRate) return samples;
  const step = sr / outRate;
  const n = Math.floor(samples.length / step);
  const out = new Float32Array(n);
  const len = samples.length;
  let at = (j) => samples[j] ?? 0;
  if (step > 1) {
    const fc = (0.45 * outRate) / sr;            // cutoff, cycles per input sample
    const half = Math.ceil(4 / fc);
    const taps = new Float64Array(2 * half + 1);
    let sum = 0;
    for (let k = -half; k <= half; k++) {
      const x = 2 * fc * k;
      const sinc = k === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
      const w = 0.42 + 0.5 * Math.cos((Math.PI * k) / (half + 1)) + 0.08 * Math.cos((2 * Math.PI * k) / (half + 1));
      sum += taps[k + half] = sinc * w;
    }
    for (let k = 0; k < taps.length; k++) taps[k] /= sum;
    at = (j) => {
      let s = 0;
      const lo = Math.max(0, j - half), hi = Math.min(len - 1, j + half);
      for (let m = lo; m <= hi; m++) s += samples[m] * taps[m - j + half];
      return s;
    };
  }
  for (let i = 0; i < n; i++) {
    const p = i * step;
    const j = Math.floor(p);
    const a = at(j), b = j + 1 < len ? at(j + 1) : a;
    out[i] = a + (b - a) * (p - j);
  }
  return out;
}

/** Zero-phase (forward + backward) 2nd-order Butterworth low- or high-pass:
 * the band a hit is timed on, with no filter delay added to the attack. */
function filtfilt(x, type, f0, sr) {
  const w = (2 * Math.PI * f0) / sr, c = Math.cos(w), al = Math.sin(w) / (2 * Math.SQRT1_2);
  const b0 = type === 'lp' ? (1 - c) / 2 : (1 + c) / 2;
  const b1 = type === 'lp' ? 1 - c : -(1 + c);
  const a0 = 1 + al, a1 = -2 * c, a2 = 1 - al;
  const B0 = b0 / a0, B1 = b1 / a0, B2 = b0 / a0, A1 = a1 / a0, A2 = a2 / a0;
  const y = new Float32Array(x.length);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = B0 * x[i] + B1 * x1 + B2 * x2 - A1 * y1 - A2 * y2;
    x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v;
  }
  x1 = x2 = y1 = y2 = 0;
  for (let i = x.length - 1; i >= 0; i--) {
    const u = y[i];
    const v = B0 * u + B1 * x1 + B2 * x2 - A1 * y1 - A2 * y2;
    x2 = x1; x1 = u; y2 = y1; y1 = v; y[i] = v;
  }
  return y;
}

/** Sliding maximum over [i − w, i + w] (monotonic deque, O(n)). */
function movingMax(x, w) {
  const n = x.length, out = new Float64Array(n), q = new Int32Array(n);
  let h = 0, t = 0;
  for (let i = 0, j = 0; i < n; i++) {
    for (; j < n && j <= i + w; j++) {
      while (t > h && x[q[t - 1]] <= x[j]) t--;
      q[t++] = j;
    }
    while (q[h] < i - w) h++;
    out[i] = x[q[h]];
  }
  return out;
}

const quantile = (x, q) => {
  const s = Float64Array.from(x).sort();
  return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : 0;
};

/**
 * SuperFlux onset functions for the given bands of `x`,
 * one value per frame (frame t centred on sample t × hop). `pool` per band:
 * 'mean' or 'median' of the per-bin rises. Streams the STFT: only the last
 * A_LAG + 1 spectra are kept.
 */
function stftBands(x, sr, nFft, hop, frames, bands, pool) {
  const nb = nFft / 2 + 1;
  const binHz = sr / nFft;
  const bandOf = new Int8Array(nb).fill(-1);
  const count = new Int32Array(bands.length);
  for (let k = 0; k < nb; k++) {
    const f = k * binHz;
    const b = bands.findIndex(([lo, hi]) => f >= lo && f < hi);
    bandOf[k] = b;
    if (b >= 0) count[b]++;
  }
  const win = new Float64Array(nFft);
  let winPow = 0;
  for (let i = 0; i < nFft; i++) { win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nFft); winPow += win[i] * win[i]; }

  // γ: a bin of noise-like signal at the track's loud (95th pct) frame RMS
  // sits 40 dB above the knee of log1p, so the compression is logarithmic —
  // level-independent — over the range drums actually play at.
  const rmsF = new Float64Array(frames);
  const stride = Math.max(1, nFft >> 8);
  for (let t = 0; t < frames; t++) {
    let s = 0, c = 0;
    for (let i = t * hop - nFft / 2; i < t * hop + nFft / 2; i += stride) {
      if (i >= 0 && i < x.length) { s += x[i] * x[i]; c++; }
    }
    rmsF[t] = c ? Math.sqrt(s / c) : 0;
  }
  const gamma = 100 / (Math.max(1e-6, quantile(rmsF, 0.95)) * Math.sqrt(winPow));

  const odf = bands.map(() => new Float64Array(frames));
  const ring = new Float32Array((A_LAG + 1) * nb);
  const re = new Float64Array(nFft), im = new Float64Array(nFft);
  const sum = new Float64Array(bands.length);
  const rises = Array.from(count, (c) => new Float32Array(c));
  const fill = new Int32Array(bands.length);
  for (let t = 0; t < frames; t++) {
    const centre = t * hop;
    for (let i = 0; i < nFft; i++) {
      const j = centre - nFft / 2 + i;
      re[i] = (j >= 0 && j < x.length ? x[j] : 0) * win[i];
      im[i] = 0;
    }
    fft(re, im);
    const cur = (t % (A_LAG + 1)) * nb;
    const old = ((t + 1) % (A_LAG + 1)) * nb;    // the spectrum A_LAG frames back
    for (let k = 0; k < nb; k++) ring[cur + k] = Math.log1p(gamma * Math.sqrt(re[k] * re[k] + im[k] * im[k]));
    if (t < A_LAG) continue;
    sum.fill(0);
    fill.fill(0);
    for (let k = 0; k < nb; k++) {
      const b = bandOf[k];
      if (b < 0) continue;
      let m = ring[old + k];
      if (k > 0 && ring[old + k - 1] > m) m = ring[old + k - 1];
      if (k + 1 < nb && ring[old + k + 1] > m) m = ring[old + k + 1];
      const d = Math.max(0, ring[cur + k] - m);
      sum[b] += d;
      rises[b][fill[b]++] = d;
    }
    for (let b = 0; b < bands.length; b++) {
      if (pool[b] === 'median') {
        const r = rises[b].subarray(0, fill[b]).sort();
        odf[b][t] = r.length ? r[r.length >> 1] : 0;
      } else {
        odf[b][t] = sum[b] / Math.max(1, count[b]);
      }
    }
  }
  return { odf };
}

/** Kick band analysis: the low band decimated ×8 (2.76 kHz) and read with
 * a 93 ms window at the same 5.8 ms frames. A 46 ms window spans only two
 * cycles of a 40 Hz bass note, so its power wobbles with the note's phase
 * and fakes onsets and decays; a longer window resolves the sub band. */
const LOW_DECIM = 8;
const LOW_FFT = 256;

/**
 * Per-band onset functions, one value per 5.8 ms frame
 * (frame t centred on sample t × A_HOP of the 22.05 kHz signal): the kick
 * band (mean rise, from the long-window low analysis) and the snare and hat
 * bands (MEDIAN rise across the band — the percussive half of harmonic /
 * percussive separation: a drum rises across the whole band at once, a
 * sung note, chord or lead line only in its partials, which the median
 * ignores).
 */
function bandOnsets(y, low) {
  const frames = Math.floor(y.length / A_HOP) + 1;
  const hi = stftBands(y, A_SR, A_FFT, A_HOP, frames, DRUM_BANDS.slice(1), ['median', 'median']);
  const dec = new Float32Array(Math.floor(low.length / LOW_DECIM));
  for (let i = 0; i < dec.length; i++) dec[i] = low[i * LOW_DECIM];
  const lo = stftBands(dec, A_SR / LOW_DECIM, LOW_FFT, A_HOP / LOW_DECIM, frames, [DRUM_BANDS[0]], ['mean']);
  return { odf: [lo.odf[0], ...hi.odf], dec, frames, hopSec: A_HOP / A_SR };
}

/** One frame's power spectrum of `x` centred on sample `centre`, as mean
 * square per bin (Parseval, one-sided). */
function makeSpectrum(nFft) {
  const win = new Float64Array(nFft);
  let winPow = 0;
  for (let i = 0; i < nFft; i++) { win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nFft); winPow += win[i] * win[i]; }
  const norm = 2 / (nFft * winPow);
  const re = new Float64Array(nFft), im = new Float64Array(nFft);
  return (x, centre) => {
    const c = Math.round(centre);
    for (let i = 0; i < nFft; i++) {
      const j = c - nFft / 2 + i;
      re[i] = (j >= 0 && j < x.length ? x[j] : 0) * win[i];
      im[i] = 0;
    }
    fft(re, im);
    const p = new Float64Array(nFft / 2 + 1);
    for (let k = 0; k < p.length; k++) p[k] = (re[k] * re[k] + im[k] * im[k]) * norm;
    return p;
  };
}

/** Bands the arrival of a hit is judged in (Hz): the kick's (read from the
 * long-window low analysis), a snare's body, its wires, and the hats' —
 * kept inside the resampler's passband (it rolls off from 0.45 × A_SR), so
 * densities compare like for like. */
const FEATURE_BANDS = { low: [30, 150], body: [150, 1000], wires: [1000, 5000], high: [5000, 9500] };

/**
 * What arrived with an attack at time `ta`: per feature band the power that
 * rose (`rise`, per-bin rises summed: what a sound already playing holds
 * doesn't count), how much of it is still there ~85 ms on (`held`: a drum
 * decays, a bass note, chord or sung note stays), and how much of the band
 * the rise covers (`cover`, the share of bins that got at least a tenth of
 * the mean rise: noise — snare wires, claps — lands in nearly every bin;
 * a note's partials or a kick's leak land in a few). Coverage rather than
 * spectral flatness, which one bin masked by a held note zeroes.
 * "Before" is the per-bin maximum (±1 bin) over frames whose window ends
 * before the attack, "after" the maximum over frames that have taken it in.
 */
function makeArrival(y, dec) {
  const main = makeSpectrum(A_FFT), low = makeSpectrum(LOW_FFT);
  const mainHz = A_SR / A_FFT, lowHz = A_SR / LOW_DECIM / LOW_FFT;
  const binsOf = ([lo, hi], hz, n) => [Math.max(0, Math.ceil(lo / hz)), Math.min(n - 1, Math.ceil(hi / hz) - 1)];
  const read = (spec, x, sr, nFft, ta, laterSec) => {
    const half = nFft / 2, step = nFft / 8;
    const at = ta * sr;
    // "Before" is the most each bin (or its neighbour) held over the frames
    // before the attack, so a fluctuating background, vibrato or a partial
    // drifting a bin over isn't counted as something arriving.
    const p0 = spec(x, at - half);
    for (let j = 1; j <= 3; j++) { const p = spec(x, at - half - j * step); for (let k = 0; k < p.length; k++) if (p[k] > p0[k]) p0[k] = p[k]; }
    const pre = new Float64Array(p0.length);
    for (let k = 0; k < p0.length; k++) pre[k] = Math.max(p0[k], p0[k - 1] ?? 0, p0[k + 1] ?? 0);
    const post = spec(x, at);
    for (const d of [half / 2, half]) { const p = spec(x, at + d); for (let k = 0; k < p.length; k++) if (p[k] > post[k]) post[k] = p[k]; }
    const later = spec(x, at + half + laterSec * sr);
    return { pre, post, later };
  };
  const band = ({ pre, post, later }, [k0, k1]) => {
    let rise = 0, held = 0;
    const n = k1 - k0 + 1;
    for (let k = k0; k <= k1; k++) {
      const r = Math.max(0, post[k] - pre[k]);
      rise += r;
      held += Math.min(r, Math.max(0, later[k] - pre[k]));
    }
    let covered = 0;
    const floor = (0.1 * rise) / n;
    for (let k = k0; k <= k1; k++) if (post[k] - pre[k] > floor) covered++;
    return { rise, held: rise > 0 ? held / rise : 1, cover: rise > 0 ? covered / n : 0, width: n };
  };
  const lowBins = binsOf(FEATURE_BANDS.low, lowHz, LOW_FFT / 2 + 1);
  const mainBins = ['body', 'wires', 'high'].map((b) => binsOf(FEATURE_BANDS[b], mainHz, A_FFT / 2 + 1));
  return (ta) => {
    const l = read(low, dec, A_SR / LOW_DECIM, LOW_FFT, ta, 0.03);
    const m = read(main, y, A_SR, A_FFT, ta, 0.06);
    const low_ = band(l, lowBins);
    const [body, wires, high] = mainBins.map((bins) => band(m, bins));
    // per-Hz density, so bands of different widths compare
    for (const [b, w] of [[low_, lowHz], [body, mainHz], [wires, mainHz], [high, mainHz]]) b.density = b.rise / (b.width * w);
    return { low: low_, body, wires, high };
  };
}

/** librosa.util.peak_pick: a frame is a peak when it is the max of
 * [i−preMax, i+postMax], exceeds the mean of [i−preAvg, i+postAvg] by
 * `delta` (a number, or an array of per-frame deltas), and sits more than
 * `wait` frames after the previous peak. */
export function peakPick(x, { preMax, postMax, preAvg, postAvg, delta, wait }) {
  const n = x.length;
  const peaks = [];
  let last = -Infinity;
  const pre = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + x[i];
  for (let i = 0; i < n; i++) {
    const m0 = Math.max(0, i - preMax), m1 = Math.min(n, i + postMax + 1);
    let max = -Infinity;
    for (let j = m0; j < m1; j++) if (x[j] > max) max = x[j];
    if (x[i] < max || !(x[i] > 0)) continue;
    const a0 = Math.max(0, i - preAvg), a1 = Math.min(n, i + postAvg + 1);
    const mean = (pre[a1] - pre[a0]) / (a1 - a0);
    if (x[i] < mean + (typeof delta === 'number' ? delta : delta[i])) continue;
    if (i - last <= wait) continue;
    last = i;
    peaks.push(i);
  }
  return peaks;
}

/** Half the analysis window, per band (s): a transient enters a frame's
 * window this long before its centre, so the flux peak can lead the attack
 * by about this much. */
const HALF_WIN = [LOW_FFT / 2 / (A_SR / LOW_DECIM), A_FFT / 2 / A_SR, A_FFT / 2 / A_SR];
const ENV_HALF_WINDOW = HALF_WIN[0];
/** Where an unrefined beat time is placed after its onset frame. */
const ENV_LEAD = A_HOP / A_SR;

/**
 * Drum hits in mono audio: SOURCE times at millisecond precision, each with
 * a strength in (0, 1] relative to how hard that band is playing around it
 * and a band — 0 kick, 1 snare / clap / tom, 2 hat / cymbal. Drums that land
 * together are separate entries. Sorted by time.
 * @returns {{hits: Array<[number, number, number]>, env: Float64Array,
 *            kick: Float64Array, hopSec: number}|null}
 */
export function detectHits(samples, sr, { delta = BAND_DELTA } = {}) {
  const y = resample(samples, sr, A_SR);
  if (y.length < A_FFT * 4) return null;
  // What each band's hits are timed on (zero-phase: no delay on the
  // attack): the kick below 150 Hz; a snare by its wires above 2 kHz, clear
  // of the pads, chords and voices whose beating partials make a 150 Hz+
  // level ripple like an attack; a hat above 5 kHz.
  const bandSignal = [filtfilt(y, 'lp', 150, A_SR), filtfilt(y, 'hp', 2000, A_SR), filtfilt(y, 'hp', 5000, A_SR)];
  const { odf, dec, frames, hopSec } = bandOnsets(y, filtfilt(y, 'lp', 300, A_SR));
  const arrival = makeArrival(y, dec);
  const fps = 1 / hopSec;
  const deltas = typeof delta === 'number' ? DRUM_BANDS.map(() => delta) : delta;

  // Each band's local scale: its moving max over ±1.5 s, floored at a
  // fraction of its typical level so silence and fades don't turn noise
  // into hits.
  const scale = odf.map((o) => {
    const s = movingMax(o, Math.round(1.5 * fps));
    const floor = Math.max(1e-6, 0.15 * quantile(s, 0.75));
    for (let i = 0; i < s.length; i++) if (s[i] < floor) s[i] = floor;
    return s;
  });

  // Is a candidate this band's drum? Judged on what arrived at its attack
  // (makeArrival). Each test names the confusion it rules out.
  const midDensity = (a) => (a.body.rise + a.wires.rise) / (FEATURE_BANDS.wires[1] - FEATURE_BANDS.body[0]);
  const accept = [
    // kick: the rise is mostly low — not a snare's or tom's body — and it
    // decays like a struck drum rather than holding like a bass note
    (a) => a.low.rise >= 0.3 * (a.low.rise + a.body.rise + a.wires.rise) && a.low.held < 0.85,
    // snare / clap: wires — broadband noise in 1–5 kHz (a kick's leak has
    // none; a chord, lead or voice has partials, not a flat rise), about as
    // dense as anything arriving above 5 kHz (a hat's noise is far denser
    // up there; a snare with a strong, struck body may be flatter on top —
    // a chord stab's body holds), a body denser than the hat band, and
    // struck, not held
    (a) => a.wires.rise > 0 && a.wires.cover >= 0.4 && a.wires.rise >= 0.005 * a.low.rise &&
      a.wires.density >= (midDensity(a) >= 3 * a.high.density && a.body.held < 0.3 ? 0.4 : 0.8) * a.high.density &&
      midDensity(a) >= 1.3 * a.high.density &&
      (a.body.held * a.body.rise + a.wires.held * a.wires.rise) < 0.7 * (a.body.rise + a.wires.rise),
    // hat / cymbal: real energy above 5 kHz, denser than whatever arrived
    // in the mid (a snare's own noise tail reaches up there too)
    (a) => a.high.rise > 0 && a.high.density >= 0.4 * midDensity(a),
  ];

  // ~1 ms RMS of each band of the signal, for timing each hit on its attack
  // (buckets of `fine` samples; converted through the sample rate, not a
  // nominal millisecond, or the error grows along the track).
  const fine = Math.max(1, Math.round(A_SR / 1000));
  const fineSec = fine / A_SR;
  const nFine = Math.floor(y.length / fine);
  const rmsOf = (x) => {
    const r = new Float64Array(nFine);
    for (let k = 0; k < nFine; k++) {
      let s = 0;
      for (let i = 0; i < fine; i++) { const v = x[k * fine + i]; s += v * v; }
      r[k] = Math.sqrt(s / fine);
    }
    return r;
  };
  // The kick band's level is a 12 ms peak-hold of |x| instead: a 1 ms RMS
  // of a 40 Hz bass falls to nothing at every zero crossing, and the
  // "quietest point" would land after the kick's attack, not before it.
  const holdOf = (x, sec) => {
    const r = new Float64Array(nFine), w = Math.max(1, Math.round(sec / fineSec));
    const m = new Float64Array(nFine);
    for (let k = 0; k < nFine; k++) {
      let v = 0;
      for (let i = 0; i < fine; i++) { const a = Math.abs(x[k * fine + i]); if (a > v) v = a; }
      m[k] = v;
    }
    const held = movingMax(m, w);            // centred ±w …
    for (let k = 0; k < nFine; k++) r[k] = held[Math.max(0, k - w)];   // … shifted: max over [k−2w, k]
    return r;
  };

  const hits = [];
  for (let b = 0; b < DRUM_BANDS.length; b++) {
    const o = odf[b], sc = scale[b];
    const thr = new Float64Array(frames);
    for (let i = 0; i < frames; i++) thr[i] = deltas[b] * sc[i];
    const peaks = peakPick(o, {
      preMax: Math.round(0.02 * fps), postMax: Math.round(0.02 * fps),
      preAvg: Math.round(0.1 * fps), postAvg: Math.round(0.1 * fps),
      delta: thr, wait: Math.round(0.03 * fps),
    });
    const rms = b === 0 ? holdOf(bandSignal[0], 0.006) : rmsOf(bandSignal[b]);
    let lastT = -1;
    for (const p of peaks) {
      // The attack lies from just before the flux lag ahead of the peak
      // frame up to the leading edge of its window — and for the kick's long
      // window, up to half a window before the peak too: a kick swelling in
      // over a held bass note can peak the flux as late as the window's
      // centre. In there, the onset is where the band's 1 ms level first
      // climbs a quarter of the way from the quietest point to the loudest
      // — the start of the rise, whether the hit is a sample-sharp click or
      // a sine kick swelling over its first cycle.
      const lead = b === 0 ? HALF_WIN[0] : 0.005;
      const k0 = Math.max(0, Math.floor((p * hopSec - lead - A_LAG * hopSec) / fineSec));
      const k1 = Math.min(nFine - 1, Math.ceil((p * hopSec + HALF_WIN[b] + 2 * hopSec) / fineSec));
      let floorK = k0, floorV = Infinity, peakV = 0;
      for (let k = k0; k <= k1; k++) if (rms[k] < floorV) { floorV = rms[k]; floorK = k; }
      for (let k = floorK; k <= k1; k++) if (rms[k] > peakV) peakV = rms[k];
      const level = floorV + 0.25 * (peakV - floorV);
      let bestK = Math.round((p * hopSec + ENV_LEAD) / fineSec);
      for (let k = floorK; k <= k1; k++) if (rms[k] >= level) { bestK = k; break; }
      const t = +(bestK * fineSec).toFixed(4);
      // Is it this band's drum? Judged on the power that arrived at the attack.
      const strength = Math.min(1, o[p] / sc[p]);
      if (t - lastT < 0.025) continue;   // two frames resolving to one attack
      if (!accept[b](arrival(t))) continue;
      lastT = t;
      hits.push([t, +Math.max(0.001, strength).toFixed(3), b]);
    }
  }
  hits.sort((a, c) => a[0] - c[0] || a[2] - c[2]);

  // For the beat tracker: the bands' onset functions, each over its own
  // local scale (so the pulse is followed through quiet passages), hats at
  // half weight; and the kick band alone.
  const env = new Float64Array(frames), kick = new Float64Array(frames);
  const w = [1, 1, 0.5];
  for (let i = 0; i < frames; i++) {
    for (let b = 0; b < DRUM_BANDS.length; b++) env[i] += w[b] * Math.min(1, odf[b][i] / scale[b][i]);
    kick[i] = Math.min(1, odf[0][i] / scale[0][i]);
  }
  return { hits, env, kick, hopSec };
}

/* ---- beat tracking: dynamic programming (librosa.beat.beat_track port) ---
 * Ellis's tracker: a local score (the onset envelope smoothed over a
 * fraction of a beat) plus a transition cost that punishes intervals far
 * from the tempo period, maximized by DP; beats are read back from the best
 * final position and trimmed where the pulse fades out. */

/**
 * @param {Float64Array} env   onset envelope (frames)
 * @param {number} period      beat period in frames (not rounded)
 * @returns {number[]} beat frame indices
 */
export function trackBeatsDP(env, period, { tightness = 100 } = {}) {
  const n = env.length;
  const P = Math.max(1, Math.round(period));
  // Local score: envelope / std, convolved with a Gaussian of width P/32.
  let mean = 0;
  for (let i = 0; i < n; i++) mean += env[i];
  mean /= Math.max(1, n);
  let varc = 0;
  for (let i = 0; i < n; i++) varc += (env[i] - mean) ** 2;
  const std = Math.sqrt(varc / Math.max(1, n)) || 1;
  const win = [];
  for (let k = -P; k <= P; k++) win.push(Math.exp(-0.5 * ((k * 32) / P) ** 2));
  const local = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = -P; k <= P; k++) {
      const j = i + k;
      if (j >= 0 && j < n) s += (env[j] / std) * win[k + P];
    }
    local[i] = s;
  }
  let localMax = 0;
  for (let i = 0; i < n; i++) if (local[i] > localMax) localMax = local[i];

  const lagLo = -2 * P, lagHi = -Math.round(P / 2);
  const txwt = [];
  for (let lag = lagLo; lag <= lagHi; lag++) txwt.push(-tightness * Math.log(-lag / P) ** 2);
  const cum = new Float64Array(n);
  const back = new Int32Array(n).fill(-1);
  let first = true;
  for (let i = 0; i < n; i++) {
    let best = -Infinity, bestJ = -1;
    for (let lag = lagLo; lag <= lagHi; lag++) {
      const j = i + lag;
      if (j < 0) continue;
      const s = txwt[lag - lagLo] + cum[j];
      if (s > best) { best = s; bestJ = j; }
    }
    if (bestJ < 0) { cum[i] = local[i]; continue; }
    cum[i] = local[i] + best;
    // Leading silence: don't chain beats back into nothing.
    if (first && local[i] < 0.01 * localMax) back[i] = -1;
    else { back[i] = bestJ; first = false; }
  }
  // Last beat: the last local maximum of the cumulative score that is at
  // least half the median local maximum (so a fade-out tail doesn't count).
  const maxes = [];
  for (let i = 1; i < n - 1; i++) if (cum[i] > cum[i - 1] && cum[i] >= cum[i + 1]) maxes.push(i);
  if (!maxes.length) return [];
  const sorted = maxes.map((i) => cum[i]).sort((a, b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)];
  let last = -1;
  for (const i of maxes) if (cum[i] * 2 > med) last = i;
  if (last < 0) return [];
  const beats = [];
  for (let i = last; i >= 0; i = back[i]) beats.push(i);
  beats.reverse();
  // Trim: drop leading/trailing beats whose smoothed local score is weak.
  const boe = beats.map((b) => local[b]);
  const hann = [0, 0.5, 1, 0.5, 0];
  const smooth = boe.map((_, i) => {
    let s = 0;
    for (let k = -2; k <= 2; k++) s += (boe[i + k] ?? 0) * hann[k + 2];
    return s;
  });
  const thr = 0.5 * Math.sqrt(smooth.reduce((a, v) => a + v * v, 0) / Math.max(1, smooth.length));
  let lo = -1, hi = -1;
  smooth.forEach((v, i) => { if (v > thr) { if (lo < 0) lo = i; hi = i; } });
  return lo < 0 ? beats : beats.slice(lo, hi + 1);
}

/**
 * The whole analysis: steady tempo + bar line, drum hits, and tracked beats
 * pulled onto the hits they land on.
 * @returns {{bpm, offset, confidence, hits, beats, beatPhase}|null}
 */
export function analyzeTrack(samples, sr, { beatsPerBar = 4, minBpm = 70, maxBpm = 180, delta } = {}) {
  const steady = analyzeBeats(samples, sr, { beatsPerBar, minBpm, maxBpm });
  const detected = detectHits(samples, sr, delta == null ? {} : { delta });
  if (!steady && !detected) return null;
  const bpb = Math.max(1, Math.round(beatsPerBar));
  if (!detected) return { ...steady, hits: [], beats: [], beatPhase: 0 };
  const { hits, env, kick, hopSec } = detected;
  let bpm = steady?.bpm ?? 120;
  let beats = [];
  let beatPhase = 0;
  if (steady) {
    // Track on the full flux plus the kick onsets: the pulse is carried by
    // kick and snare, and a hat pattern between them must not win the
    // phase (it is often the sharper transient).
    const dpEnv = new Float64Array(env.length);
    for (let i = 0; i < env.length; i++) dpEnv[i] = env[i] + kick[i];
    const frames = trackBeatsDP(dpEnv, 60 / bpm / hopSec);
    // Each tracked beat lands on the drum hit nearest it (within 40 ms),
    // which is where the ear puts the beat and where a cut should go.
    const times = hits.map((h) => h[0]);
    beats = frames.map((f) => {
      const t = f * hopSec + ENV_LEAD;
      const near = nearestIn(times, t);
      return near != null && Math.abs(near - t) <= 0.05 ? near : +t.toFixed(4);
    });
    beats = beats.filter((t, i) => i === 0 || t > beats[i - 1] + 0.05);
    if (beats.length >= 4) {
      const gaps = beats.slice(1).map((t, i) => t - beats[i]).sort((a, b) => a - b);
      bpm = 60 / gaps[Math.floor(gaps.length / 2)];
    }
    // The "one": kicks (low-band flux) vote by beat position in the bar.
    const votes = new Float64Array(bpb);
    beats.forEach((t, i) => {
      // The flux peak runs up to half a window ahead of the attack the
      // beat sits on, so look back that far for the kick.
      const f = Math.round((t - ENV_LEAD) / hopSec);
      let v = 0;
      for (let d = -Math.ceil(ENV_HALF_WINDOW / hopSec); d <= 2; d++) v = Math.max(v, kick[f + d] ?? 0);
      votes[i % bpb] += v;
    });
    for (let k = 1; k < bpb; k++) if (votes[k] > votes[beatPhase] * 1.02) beatPhase = k;
  }
  let offset = steady?.offset ?? 0;
  if (beats.length > beatPhase) {
    const bar = (60 / bpm) * bpb;
    offset = ((beats[beatPhase] % bar) + bar) % bar;
  }
  return { bpm, offset, confidence: steady?.confidence ?? 0, hits, beats, beatPhase };
}

/** Nearest value in a sorted array, or null when empty. */
function nearestIn(sorted, t) {
  if (!sorted.length) return null;
  let lo = 0, hi = sorted.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] <= t) lo = mid;
    else hi = mid;
  }
  return Math.abs(sorted[lo] - t) <= Math.abs(sorted[hi] - t) ? sorted[lo] : sorted[hi];
}

/* ---- the grid as a function of its clip --------------------------------- */

const clipRateOf = (clip) => (Number.isFinite(clip?.rate) && clip.rate > 0 ? clip.rate : 1);

/** Which grid the snap track offers, honouring what the analysis produced:
 * a project analyzed before hits and beats existed has only the steady grid. */
export function gridMode(grid) {
  const want = grid?.mode ?? (grid?.hits?.length ? DEFAULT_MODE : 'grid');
  if (want === 'hits' && grid?.hits?.length) return 'hits';
  if (want === 'beats' && grid?.beats?.length >= 2) return 'beats';
  if (want === 'hits' && grid?.beats?.length >= 2) return 'beats';
  return 'grid';
}

/** The hits the snap track currently offers: band filter + strength floor. */
export function activeHits(grid) {
  const band = HIT_BANDS.find((b) => b.id === (grid?.hitBand ?? 'all')) ?? HIT_BANDS[0];
  const min = Number.isFinite(grid?.hitMin) ? grid.hitMin : DEFAULT_HIT_MIN;
  const sel = (grid?.hits ?? []).filter((h) => h[1] >= min && band.bands.includes(h[2]));
  if (band.bands.length < 2) return sel;
  // Drums that land together are stored once per band; across bands they
  // are one instant to snap to — the earliest attack, the strongest band.
  const out = [];
  for (const h of sel) {
    const last = out[out.length - 1];
    if (last && h[0] - last[0] < MERGE_SEC) {
      if (h[1] > last[1]) out[out.length - 1] = [last[0], h[1], h[2]];
      continue;
    }
    out.push(h);
  }
  return out;
}
const MERGE_SEC = 0.012;

/** Comp-time geometry of the grid: seconds per beat, and the comp time of a
 * bar line. Null when the grid has no usable tempo or its clip is gone. */
export function gridGeometry(grid, clip) {
  if (!grid || !clip || !(grid.bpm > 0)) return null;
  const rate = clipRateOf(clip);
  const beat = 60 / grid.bpm / rate;
  const bar = clip.start + ((grid.offset ?? 0) - (clip.in ?? 0)) / rate;
  return { beat, bar, bpb: Math.max(1, Math.round(grid.beatsPerBar ?? 4)) };
}

/**
 * The grid as a clock: comp time ↔ musical position, in beats from the bar
 * anchor (0 is a bar line, `bpb` the next). Follows the tracked beats —
 * tempo drift and all, interpolated between beats and extrapolated at their
 * median period past either end — unless the steady grid is the live mode
 * or there are no tracked beats. `toComp` maps a SOURCE time (a hit) into
 * the comp. Null when the grid has no usable tempo or its clip is gone.
 */
export function beatClock(grid, clip) {
  const g = gridGeometry(grid, clip);
  if (!g) return null;
  const bpb = g.bpb;
  const toComp = (src) => srcToComp(clip, src);
  const beats = grid.beats;
  if (gridMode(grid) === 'grid' || !(beats?.length >= 2)) {
    return { bpb, toComp, timeAt: (b) => g.bar + b * g.beat, beatAt: (t) => (t - g.bar) / g.beat };
  }
  const n = beats.length;
  const gaps = beats.slice(1).map((t, i) => t - beats[i]).sort((a, b) => a - b);
  const period = gaps[Math.floor(gaps.length / 2)] || 60 / (grid.bpm || 120);
  const phase = (((grid.beatPhase ?? 0) % bpb) + bpb) % bpb;
  const at = (i) => (i < 0 ? beats[0] + i * period : i >= n ? beats[n - 1] + (i - n + 1) * period : beats[i]);
  const srcAt = (x) => { const i = Math.floor(x); return at(i) + (x - i) * (at(i + 1) - at(i)); };
  const idxOf = (s) => {
    if (s <= beats[0]) return (s - beats[0]) / period;
    if (s >= beats[n - 1]) return n - 1 + (s - beats[n - 1]) / period;
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (beats[mid] <= s) lo = mid; else hi = mid; }
    return lo + (s - beats[lo]) / (beats[hi] - beats[lo] || period);
  };
  return {
    bpb, toComp,
    timeAt: (b) => srcToComp(clip, srcAt(b + phase)),
    beatAt: (t) => idxOf(compToSrc(clip, t)) - phase,
  };
}

/** Comp seconds between snap lines at the grid's chosen granularity (for
 * tracked beats and hits: the typical spacing — the real lines are
 * wherever the music put them). */
export function gridStep(grid, clip) {
  const g = gridGeometry(grid, clip);
  if (!g) return 0;
  if (gridMode(grid) === 'hits') return activeHits(grid).length ? g.beat : 0;
  return divisionOf(grid.division).beats(g.bpb) * g.beat;
}

const srcToComp = (clip, src) => clip.start + (src - (clip.in ?? 0)) / clipRateOf(clip);
const compToSrc = (clip, t) => (clip.in ?? 0) + (t - clip.start) * clipRateOf(clip);

/** Tracked-beat lines in a SOURCE window: positions in beats from the bar
 * anchor at every `step` beats, interpolated between consecutive tracked
 * beats and extrapolated at the median period past either end. */
function beatLinesSrc(grid, s0, s1, maxLines) {
  const beats = grid.beats;
  const bpb = Math.max(1, Math.round(grid.beatsPerBar ?? 4));
  const step = divisionOf(grid.division).beats(bpb);
  const gaps = beats.slice(1).map((t, i) => t - beats[i]).sort((a, b) => a - b);
  const period = gaps[Math.floor(gaps.length / 2)] || 60 / (grid.bpm || 120);
  const n = beats.length;
  const at = (i) => (i < 0 ? beats[0] + i * period : i >= n ? beats[n - 1] + (i - n + 1) * period : beats[i]);
  const phase = ((grid.beatPhase ?? 0) % bpb + bpb) % bpb;
  // Beat index range covering the window (±1 for interpolation).
  const idxOf = (s) => (s < beats[0] ? (s - beats[0]) / period
    : s > beats[n - 1] ? n - 1 + (s - beats[n - 1]) / period
      : (() => { let i = 0; while (i < n - 1 && beats[i + 1] <= s) i++; return i + (s - beats[i]) / (beats[i + 1] - beats[i] || period); })());
  const p0 = Math.ceil((idxOf(s0) - phase) / step - 1e-9);
  const p1 = Math.floor((idxOf(s1) - phase) / step + 1e-9);
  const out = [];
  for (let k = p0; k <= p1 && out.length < maxLines; k++) {
    const pos = phase + k * step;
    const i = Math.floor(pos + 1e-9);
    const f = pos - i;
    const t = at(i) + f * (at(i + 1) - at(i));
    const beatsFromBar = k * step;
    const nearInt = (x) => Math.abs(x - Math.round(x)) < 1e-6;
    const kind = nearInt(beatsFromBar / bpb) ? 'bar' : nearInt(beatsFromBar) ? 'beat' : 'sub';
    out.push({ src: t, kind });
  }
  return out;
}

/** Every grid line in [t0, t1] (comp seconds), tagged 'bar' | 'beat' |
 * 'sub' — or, in hits mode, 'hit' with `s` (strength) and `band`.
 * `maxLines` guards against a pathological zoom (the caller thins on screen
 * density). */
export function gridLines(grid, clip, t0, t1, maxLines = 4000) {
  const g = gridGeometry(grid, clip);
  if (!g || !(t1 > t0)) return [];
  const mode = gridMode(grid);
  if (mode === 'hits') {
    const s0 = compToSrc(clip, t0), s1 = compToSrc(clip, t1);
    const out = [];
    for (const [src, s, band] of activeHits(grid)) {
      if (src < s0 - 1e-9 || src > s1 + 1e-9) continue;
      out.push({ t: srcToComp(clip, src), kind: 'hit', s, band });
      if (out.length >= maxLines) break;
    }
    return out;
  }
  if (mode === 'beats') {
    return beatLinesSrc(grid, compToSrc(clip, t0), compToSrc(clip, t1), maxLines)
      .map(({ src, kind }) => ({ t: srcToComp(clip, src), kind }));
  }
  const step = gridStep(grid, clip);
  if (!(step > 0)) return [];
  const out = [];
  const k0 = Math.ceil((t0 - g.bar) / step - 1e-9);
  const eps = 1e-6;
  for (let k = k0; out.length < maxLines; k++) {
    const t = g.bar + k * step;
    if (t > t1 + 1e-9) break;
    const beats = (k * step) / g.beat;           // distance from a bar line, in beats
    const nearInt = (x) => Math.abs(x - Math.round(x)) < eps;
    const kind = nearInt(beats / g.bpb) ? 'bar' : nearInt(beats) ? 'beat' : 'sub';
    out.push({ t, kind });
  }
  return out;
}

/** The grid line nearest `t` (comp seconds), or null if there is no grid. */
export function nearestGridLine(grid, clip, t) {
  const g = gridGeometry(grid, clip);
  const step = gridStep(grid, clip);
  if (!g || !(step > 0)) return null;
  const mode = gridMode(grid);
  if (mode === 'grid') return g.bar + Math.round((t - g.bar) / step) * step;
  // Hits and tracked beats are irregular: look a few steps either side
  // (hits: a couple of beats — a snap only reaches a few pixels anyway).
  const reach = mode === 'hits' ? 2 * g.beat : Math.max(2 * step, g.beat);
  let best = null;
  for (const line of gridLines(grid, clip, t - reach, t + reach, 500))
    if (best == null || Math.abs(line.t - t) < Math.abs(best - t)) best = line.t;
  return best;
}

/** The first grid line at or after `t` (comp seconds), or null. */
export function nextGridLine(grid, clip, t) {
  const g = gridGeometry(grid, clip);
  const step = gridStep(grid, clip);
  if (!g || !(step > 0)) return null;
  if (gridMode(grid) === 'grid') return g.bar + Math.ceil((t - g.bar) / step - 1e-6) * step;
  for (let reach = Math.max(step, g.beat); reach < 1e4; reach *= 4) {
    const line = gridLines(grid, clip, t - 1e-6, t + reach, 2000).find((l) => l.t >= t - 1e-6);
    if (line) return line.t;
  }
  return null;
}

/** "128 BPM · 1/8" / "128 BPM · 1,204 hits (kicks)" — the badge text. */
export function gridSummary(grid) {
  if (!grid) return '';
  const bpm = `${+grid.bpm.toFixed(2)} BPM`;
  const mode = gridMode(grid);
  if (mode === 'hits') {
    const band = HIT_BANDS.find((b) => b.id === (grid.hitBand ?? 'all')) ?? HIT_BANDS[0];
    const n = activeHits(grid).length;
    return `${bpm} · ${n.toLocaleString()} ${band.id === 'all' ? 'hits' : band.label}`;
  }
  const div = divisionOf(grid.division).label.replace(/ \(beat\)$/, '');
  return mode === 'beats' ? `${bpm} · beats · ${div}` : `${bpm} · ${div}`;
}

export function divisionLabel(id) { return divisionOf(id).label; }
