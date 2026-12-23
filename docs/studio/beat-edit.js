/*
 * slangfx studio — cut to the beat.
 *
 * Re-edits a track's clips onto the snap track's beat grid: the clips play
 * back to back in their current order, each cut to one of the musical
 * lengths the user allows (bars, beats, subdivisions), chosen by a strategy.
 * Lengths are counted on the grid's CLOCK (beat-grid.js `beatClock`), so a
 * bar is a bar of the music even where the tempo drifts, and each cut can
 * then be pulled onto the kick or snare hit it lands next to.
 *
 * Only `start`, `dur` and (for a repeated clip) the trim move: clips are
 * trimmed, never retimed, so the footage plays at its own speed. With
 * "fill", the clip list repeats until the song ends, each repeat carrying
 * on through its footage from where the last use stopped.
 *
 * This module is UI-free (no DOM, no model): app.js gathers the clips and
 * applies the plan, the tests drive it directly.
 */

/** Allowed lengths, longest first. `beats` is in quarter-note beats. */
export const EDIT_LENGTHS = [
  { id: '4bar', label: '4 bars', beats: (bpb) => bpb * 4 },
  { id: '2bar', label: '2 bars', beats: (bpb) => bpb * 2 },
  { id: 'bar', label: '1 bar', beats: (bpb) => bpb },
  { id: '1/2', label: '1/2', beats: () => 2 },
  { id: '1/4', label: '1/4', beats: () => 1 },
  { id: '1/8', label: '1/8', beats: () => 0.5 },
  { id: '1/16', label: '1/16', beats: () => 0.25 },
];
export const DEFAULT_LENGTHS = ['bar', '1/2', '1/4'];

/** How each clip's length is picked from the allowed ones. */
export const EDIT_STRATEGIES = [
  { id: 'nearest', label: 'Keep the edit’s rhythm', hint: 'every clip takes the allowed length closest to how long it is now — the same edit, locked to the music' },
  { id: 'cycle', label: 'Repeat a pattern', hint: 'the allowed lengths take turns, longest to shortest: 1 bar, 1/2, 1/4, 1 bar, 1/2, …' },
  { id: 'random', label: 'Shuffle', hint: 'a random allowed length for every clip — apply again for a different shuffle' },
  { id: 'music', label: 'Follow the drums', hint: 'busy drums get short shots, sparse passages long ones — the cutting rate rides the energy' },
];
export const DEFAULT_STRATEGY = 'nearest';

/** Allowed length ids → beats, longest first, without duplicates. */
export function lengthsInBeats(ids, bpb) {
  const set = new Set(ids);
  const out = [];
  for (const l of EDIT_LENGTHS) {
    if (!set.has(l.id)) continue;
    const b = l.beats(bpb);
    if (b > 0 && !out.includes(b)) out.push(b);
  }
  return out.sort((a, b) => b - a);
}

/** Small seeded PRNG (mulberry32): the same seed gives the same shuffle. */
export function seededRandom(seed) {
  let a = (seed >>> 0) || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Index of the first value ≥ t in a sorted array. */
function lowerBound(arr, t) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] < t) lo = mid + 1; else hi = mid; }
  return lo;
}

/**
 * Drum density → a length per position: hits per beat over the bar ahead
 * of a beat, ranked against every bar of the song (so "busy" means busy
 * for THIS track), mapped onto the lengths longest-for-sparsest.
 */
function makeDensityRank(clock, hits) {
  if (hits.length < 2) return () => 0.5;
  const { bpb } = clock;
  const densityAt = (b) => {
    const t0 = clock.timeAt(b), t1 = clock.timeAt(b + bpb);
    return (lowerBound(hits, t1) - lowerBound(hits, t0)) / bpb;
  };
  const b0 = Math.floor(clock.beatAt(hits[0])), b1 = Math.ceil(clock.beatAt(hits[hits.length - 1]));
  const sample = [];
  for (let b = b0; b <= b1 && sample.length < 20000; b++) sample.push(densityAt(b));
  sample.sort((a, b) => a - b);
  return (b) => {
    const d = densityAt(b);
    const below = lowerBound(sample, d);
    let equal = 0;
    while (below + equal < sample.length && sample[below + equal] === d) equal++;
    return (below + equal / 2) / sample.length;
  };
}

/**
 * Plan one track's re-edit.
 * @param {object} o
 * @param {{bpb:number, timeAt:(b:number)=>number, beatAt:(t:number)=>number}} o.clock
 * @param {Array<{dur:number, avail:number}>} o.clips  the track's clips in
 *   order: their current length and how many comp seconds of footage they
 *   can show from their current trim (Infinity: stills, loops, remaps)
 * @param {number[]} o.lengths   allowed lengths in beats (any order)
 * @param {string} o.strategy    an EDIT_STRATEGIES id
 * @param {number} o.startBeat   where the first clip starts, in beats
 * @param {number|null} [o.endTime]  fill: repeat the clips until this comp
 *   time and end there; null plays each clip once
 * @param {number[]} [o.hits]    sorted comp times of the kick / snare hits
 * @param {boolean} [o.pull]     pull each cut onto a hit within 1/8 beat
 * @param {number} [o.seed]      for 'shuffle'
 * @param {number} [o.minDur]    shortest clip (a frame)
 * @returns {Array<{clip:number, start:number, dur:number, offset:number}>}
 *   in timeline order; `offset` is comp seconds into the clip's footage
 *   from its original trim (non-zero only for a repeated use)
 */
export function planBeatEdit({
  clock, clips, lengths, strategy = DEFAULT_STRATEGY, startBeat = 0,
  endTime = null, hits = [], pull = true, seed = 1, minDur = 1 / 60,
}) {
  const lens = [...new Set(lengths)].filter((l) => l > 0).sort((a, b) => b - a);
  if (!clips.length || !lens.length || !clock) return [];
  const n = lens.length;
  const rand = seededRandom(seed);
  const rank = strategy === 'music' ? makeDensityRank(clock, hits) : null;
  const span = (b, L) => clock.timeAt(b + L) - clock.timeAt(b);

  // The allowed length nearest a preferred one, among those that fit.
  const nearestTo = (pool, want) => pool.reduce((best, L) =>
    (Math.abs(Math.log(L / want)) < Math.abs(Math.log(best / want)) ? L : best), pool[0]);

  const cuts = [];        // [{clip, b0, b1}] in beats
  const used = clips.map(() => 0);
  let b = startBeat;
  for (let k = 0; k < 100000; k++) {
    if (endTime == null && k >= clips.length) break;
    const t0 = clock.timeAt(b);
    if (endTime != null && t0 >= endTime - minDur) break;
    const ci = k % clips.length;
    const c = clips[ci];
    // A repeat carries on through the footage; when what is left can't
    // hold even the shortest allowed length, it starts from the top.
    // (A cut the song's end trims only needs footage up to that end.)
    let off = used[ci];
    const needs = (L) => (endTime == null ? span(b, L) : Math.min(span(b, L), endTime - t0));
    const fitsFrom = (o) => lens.filter((L) => needs(L) <= c.avail - o + 1e-6);
    let fits = fitsFrom(off);
    if (!fits.length && off > 0) { off = 0; fits = fitsFrom(0); }
    const pool = fits.length ? fits : [lens[n - 1]];
    let L;
    if (strategy === 'cycle') L = nearestTo(pool, lens[k % n]);
    else if (strategy === 'random') L = pool[Math.floor(rand() * pool.length)];
    else if (strategy === 'music') L = nearestTo(pool, lens[Math.min(n - 1, Math.floor(rank(b) * n))]);
    else {
      // nearest: the length closest to the clip's own, in seconds
      L = pool.reduce((best, l) =>
        (Math.abs(Math.log(span(b, l) / c.dur)) < Math.abs(Math.log(span(b, best) / c.dur)) ? l : best), pool[0]);
    }
    cuts.push({ clip: ci, b0: b, b1: b + L, off });
    used[ci] = off + needs(L);
    b += L;
  }
  if (!cuts.length) return [];

  // Boundaries in comp time: the first start, then every cut's end.
  const edges = [clock.timeAt(cuts[0].b0), ...cuts.map((c) => clock.timeAt(c.b1))];
  if (endTime != null && edges[edges.length - 1] > endTime) edges[edges.length - 1] = endTime;
  if (pull && hits.length) {
    // The song's end stays where it is; every other edge may move onto
    // a kick or snare within an eighth of a beat, never past a neighbour.
    const last = endTime != null ? edges.length - 2 : edges.length - 1;
    for (let i = 0; i <= last; i++) {
      const bi = i === 0 ? cuts[0].b0 : cuts[i - 1].b1;
      const tol = span(bi, 1) / 8;
      const j = lowerBound(hits, edges[i]);
      let best = null;
      for (const h of [hits[j - 1], hits[j]]) {
        if (h == null || Math.abs(h - edges[i]) > tol) continue;
        if (best == null || Math.abs(h - edges[i]) < Math.abs(best - edges[i])) best = h;
      }
      if (best == null) continue;
      const lo = i > 0 ? edges[i - 1] + minDur : -Infinity;
      const hi = i + 1 < edges.length ? edges[i + 1] - minDur : Infinity;
      if (best >= lo && best <= hi) edges[i] = best;
    }
  }

  // Offsets from the final lengths (a pulled cut moves them by ms).
  const out = [];
  const pos = clips.map(() => 0);
  cuts.forEach((c, i) => {
    const start = edges[i], dur = edges[i + 1] - edges[i];
    if (!(dur >= minDur * 0.999)) return;
    const off = c.off === 0 ? 0 : pos[c.clip];
    out.push({ clip: c.clip, start, dur, offset: off });
    pos[c.clip] = off + dur;
  });
  return out;
}
