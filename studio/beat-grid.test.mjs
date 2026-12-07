import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const src = readFileSync(new URL('./beat-grid.js', import.meta.url), 'utf8');
const { analyzeBeats, gridLines, nearestGridLine, gridStep } =
  await import(`data:text/javascript;base64,${Buffer.from(src).toString('base64')}`);

/** Kick on every beat (accented on the one), hats on the off-beats. */
function drumLoop(bpm, offset, secs = 40, sr = 44100) {
  const out = new Float32Array(secs * sr);
  const period = 60 / bpm;
  for (let n = 0; ; n++) {
    const t = offset + n * period;
    if (t >= secs) break;
    const kick = (n % 4 === 0 ? 1 : 0.6);
    for (let i = 0; i < 0.12 * sr; i++) {
      const k = Math.floor(t * sr) + i;
      if (k < out.length) out[k] += kick * Math.sin(2 * Math.PI * (55 + 90 * Math.exp(-i / 800)) * i / sr) * Math.exp(-i / 2500);
    }
    const th = t + period / 2;
    let seed = n * 7919 + 1;
    for (let i = 0; i < 0.03 * sr; i++) {
      const k = Math.floor(th * sr) + i;
      seed = (seed * 16807) % 2147483647;
      if (k < out.length) out[k] += 0.25 * ((seed / 2147483647) * 2 - 1) * Math.exp(-i / 400);
    }
  }
  return out;
}

for (const [bpm, offset] of [[128, 0.23], [100, 0.5], [90, 0.07], [150, 0.31]]) {
  test(`finds ${bpm} bpm @ ${offset}s`, () => {
    const r = analyzeBeats(drumLoop(bpm, offset), 44100);
    assert.ok(Math.abs(r.bpm - bpm) < 0.4, `bpm ${r.bpm}`);
    const bar = (60 / bpm) * 4;
    let d = Math.abs(((r.offset - offset) % bar + bar) % bar);
    d = Math.min(d, bar - d);
    assert.ok(d < 0.02, `offset ${r.offset} vs ${offset} (off by ${d})`);
  });
}

test('grid lines, steps and nearest', () => {
  const grid = { bpm: 120, offset: 0.1, beatsPerBar: 4, division: '1/8' };
  const clip = { start: 2, in: 0, rate: 1 };
  assert.ok(Math.abs(gridStep(grid, clip) - 0.25) < 1e-9);
  assert.ok(Math.abs(nearestGridLine(grid, clip, 2.31) - 2.35) < 1e-9);
  const lines = gridLines(grid, clip, 2.1, 4.2);
  assert.deepEqual(lines.map((l) => l.kind).slice(0, 5), ['bar', 'sub', 'beat', 'sub', 'beat']);
  // retimed 2x: beats twice as close
  assert.ok(Math.abs(gridStep(grid, { ...clip, rate: 2 }) - 0.125) < 1e-9);
});

/* ---- drum hits + tracked beats ------------------------------------------ */

const { detectHits, analyzeTrack, trackBeatsDP, peakPick, gridMode, activeHits, nextGridLine } =
  await import(`data:text/javascript;base64,${Buffer.from(src).toString('base64')}`);

/** Kick / snare / hat pattern at explicit times, with an optional tempo
 * ramp: beats drift from bpm0 to bpm1 across the clip. */
function drumKit({ bpm0, bpm1 = bpm0, secs = 30, sr = 44100, offset = 0.2 }) {
  const out = new Float32Array(secs * sr);
  const kicks = [], snares = [], hats = [];
  let t = offset, n = 0;
  while (t < secs - 0.2) {
    const hit = (time, kind) => {
      const k0 = Math.round(time * sr);
      if (kind === 'kick') {
        for (let i = 0; i < 0.15 * sr; i++) out[k0 + i] += 0.9 * Math.sin(2 * Math.PI * (50 + 80 * Math.exp(-i / 700)) * i / sr) * Math.exp(-i / 3000);
      } else if (kind === 'snare') {
        let seed = k0 * 31 + 7;
        for (let i = 0; i < 0.12 * sr; i++) {
          seed = (seed * 16807) % 2147483647;
          out[k0 + i] += (0.35 * ((seed / 2147483647) * 2 - 1) + 0.4 * Math.sin(2 * Math.PI * 190 * i / sr)) * Math.exp(-i / 1800);
        }
      } else {
        let seed = k0 * 13 + 3, prev = 0;
        for (let i = 0; i < 0.03 * sr; i++) {
          seed = (seed * 16807) % 2147483647;
          // high-passed noise (difference of successive samples), as a real
          // hat is: plain white noise is a snare's wires without the body
          const w = (seed / 2147483647) * 2 - 1;
          out[k0 + i] += 0.3 * (w - prev) * Math.exp(-i / 350);
          prev = w;
        }
      }
    };
    const beat = n % 4;
    if (beat === 0 || beat === 2) { hit(t, 'kick'); kicks.push(t); }
    if (beat === 1 || beat === 3) { hit(t, 'snare'); snares.push(t); }
    const period = 60 / (bpm0 + (bpm1 - bpm0) * (t / secs));
    hit(t + period / 2, 'hat'); hats.push(t + period / 2);
    t += period;
    n++;
  }
  return { samples: out, kicks, snares, hats, beats: [...kicks, ...snares].sort((a, b) => a - b) };
}

const nearest = (arr, t) => arr.reduce((best, v) => (Math.abs(v - t) < Math.abs(best - t) ? v : best), arr[0]);

test('detectHits finds every kick, snare and hat to within 3 ms and tags the band', () => {
  const kit = drumKit({ bpm0: 124 });
  const { hits } = detectHits(kit.samples, 44100);
  const byBand = [0, 1, 2].map((b) => hits.filter((h) => h[2] === b).map((h) => h[0]));
  // A sine kick ramps up over its first cycle, so its steepest rise is a
  // few ms in; the noise-based snare and hat are sample-sharp.
  for (const [truth, band, name, tol] of [[kit.kicks, 0, 'kick', 0.006], [kit.snares, 1, 'snare', 0.003], [kit.hats, 2, 'hat', 0.003]]) {
    for (const t of truth) {
      const got = nearest(byBand[band], t);
      assert.ok(Math.abs(got - t) < tol, `${name} at ${t.toFixed(3)} → ${got?.toFixed(3)}`);
    }
    // No spurious extra hits of that band (within a tolerant count).
    assert.ok(byBand[band].length <= truth.length + 2, `${name}: ${byBand[band].length} hits for ${truth.length} events`);
  }
  for (const h of hits) assert.ok(h[1] > 0 && h[1] <= 1);
});

/** A mix, not a drum kit: four-on-the-floor kick with snare on 2 and 4
 * (landing ON kicks), 16th hats with an open hat on the off-beat, a crash
 * every 4 bars, a retriggered sub bass, a pad, offbeat chord stabs and a
 * legato lead with vibrato — first half of the drums 6 dB down. */
function fullMix({ secs = 24, sr = 44100, bpm = 124 } = {}) {
  const out = new Float32Array(secs * sr);
  let seed = 4242;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  const add = (t, len, f) => { const k0 = Math.round(t * sr); for (let i = 0; i < len * sr && k0 + i < out.length; i++) out[k0 + i] += f(i); };
  const period = 60 / bpm, start = 1;
  const kicks = [], snares = [];
  for (let n = 0; start + n * period < secs - 0.5; n++) {
    const t = start + n * period, g = t < secs / 2 ? 0.5 : 1;
    add(t, 0.8, (i) => g * 0.8 * Math.sin(2 * Math.PI * (45 + 70 * Math.exp(-i / 600)) * i / sr) * Math.exp(-i / 5000));
    kicks.push(t);
    if (n % 2) {
      add(t, 0.5, (i) => g * (0.3 * rnd() + 0.3 * Math.sin(2 * Math.PI * 200 * i / sr)) * Math.exp(-i / 2000));
      snares.push(t);
      add(t + period / 2, 0.8, (i) => { let v = 0; for (const f of [261.6, 329.6, 392]) for (let h = 1; h <= 4; h++) v += Math.sin(2 * Math.PI * f * h * i / sr) / (h * h); return 0.08 * v * Math.exp(-i / 20000) * Math.min(1, i / 40); });
    }
    for (let s = 0; s < 4; s++) {
      let prev = 0;
      add(t + (s * period) / 4, s === 2 ? 0.4 : 0.06, (i) => { const w = rnd(), hp = w - prev; prev = w; return g * 0.25 * hp * Math.exp(-i / (s === 2 ? 3000 : 300)); });
    }
    if (n % 16 === 0) { let prev = 0; add(t, 3, (i) => { const w = rnd(), hp = w - prev; prev = w; return g * 0.5 * hp * Math.exp(-i / 30000); }); }
  }
  let bassPh = 0, leadPh = 0;
  for (let i = 0; i < out.length; i++) {
    const tt = i / sr;
    if (tt < start) continue;
    const note = Math.floor((tt - start) / (period / 2)), ph = ((tt - start) % (period / 2)) / (period / 2);
    bassPh += (2 * Math.PI * [41.2, 41.2, 55, 49, 41.2, 61.7, 55, 49][note % 8]) / sr;
    out[i] += 0.3 * Math.sin(bassPh) * (ph < 0.9 ? 1 : (1 - ph) * 10) * (1 - 0.3 * Math.exp(-ph * 20));
    out[i] += 0.06 * (Math.sin(2 * Math.PI * 220 * tt) + Math.sin(2 * Math.PI * 277 * tt) + Math.sin(2 * Math.PI * 330 * tt) + 0.5 * rnd());
    const k = Math.floor((tt - start - 0.1) / (period * 1.5));
    leadPh += (2 * Math.PI * [523, 587, 659, 784, 659, 587][((k % 6) + 6) % 6] * (1 + 0.006 * Math.sin(2 * Math.PI * 5.5 * tt))) / sr;
    let v = 0; for (let h = 1; h <= 5; h++) v += Math.sin(h * leadPh) / h;
    out[i] += 0.07 * v;
  }
  return { samples: out, kicks, snares };
}

test('in a full mix, kicks and snares are found per band — snares on kicks, quiet sections too', () => {
  const mix = fullMix();
  const r = analyzeTrack(mix.samples, 44100);
  const view = (hitBand) => activeHits({ hits: r.hits, hitBand });   // default strength floor
  const found = (truth, hits) => truth.filter((t) => hits.some((h) => Math.abs(h[0] - t) < 0.015)).length;
  const falses = (truth, hits) => hits.filter((h) => !truth.some((t) => Math.abs(h[0] - t) < 0.015)).length;
  const kicks = view('kick'), snares = view('snare'), all = view('all');
  const quiet = (a) => a.filter((t) => t < 12);
  assert.ok(found(mix.kicks, kicks) >= 0.9 * mix.kicks.length, `kicks: ${found(mix.kicks, kicks)}/${mix.kicks.length}`);
  assert.ok(found(quiet(mix.kicks), kicks) >= 0.85 * quiet(mix.kicks).length, `quiet kicks: ${found(quiet(mix.kicks), kicks)}/${quiet(mix.kicks).length}`);
  // every snare here lands on a kick: one label per hit used to lose them all
  assert.ok(found(mix.snares, snares) >= 0.85 * mix.snares.length, `snares: ${found(mix.snares, snares)}/${mix.snares.length}`);
  assert.ok(falses(mix.snares, snares) <= 0.15 * snares.length, `${falses(mix.snares, snares)} of ${snares.length} snares are not snares`);
  assert.ok(falses(mix.kicks, kicks) <= 0.25 * kicks.length, `${falses(mix.kicks, kicks)} of ${kicks.length} kicks are not kicks`);
  // "all hits" merges drums that land together into one instant, losing none
  assert.ok(found(mix.kicks, all) >= Math.max(found(mix.kicks, kicks), 0.9 * mix.kicks.length), `all hits: ${found(mix.kicks, all)}/${mix.kicks.length}`);
  assert.ok(all.length < kicks.length + snares.length + view('hat').length, 'coincident hits are merged in "all hits"');
});

test('the tracked beats follow a tempo ramp and land on the hits', () => {
  const kit = drumKit({ bpm0: 118, bpm1: 130, secs: 40 });
  const r = analyzeTrack(kit.samples, 44100);
  assert.ok(r.beats.length >= kit.beats.length * 0.9, `only ${r.beats.length} of ${kit.beats.length} beats`);
  for (const b of r.beats) {
    const t = nearest(kit.beats, b);
    assert.ok(Math.abs(t - b) < 0.006, `beat ${b.toFixed(3)} vs ${t.toFixed(3)}`);
  }
  assert.ok(r.hits.length > kit.beats.length);
  // The downbeat is a kick: the bar anchor sits on a kick, not a snare.
  const anchor = r.beats[r.beatPhase];
  assert.ok(Math.abs(nearest(kit.kicks, anchor) - anchor) < 0.004, `bar anchor ${anchor} is not on a kick`);
});

test('grid modes: hits snap to hits, beats interpolate subdivisions, steady grid is unchanged', () => {
  const clip = { start: 1, in: 0, rate: 1 };
  const grid = {
    bpm: 120, offset: 0.5, beatsPerBar: 4, division: '1/8', mode: 'hits',
    beats: [0.5, 1.0, 1.52, 2.0, 2.5], beatPhase: 1,
    hits: [[0.5, 1, 0], [0.75, 0.3, 2], [1.0, 0.8, 1], [1.52, 0.9, 0], [2.0, 0.1, 1]],
  };
  assert.equal(gridMode(grid), 'hits');
  assert.equal(activeHits(grid).length, 4);                     // the 0.1 snare is under hitMin
  assert.ok(Math.abs(nearestGridLine(grid, clip, 1.8) - 1.75) < 1e-9);
  assert.ok(Math.abs(nearestGridLine(grid, clip, 2.6) - 2.52) < 1e-9);
  assert.deepEqual(gridLines(grid, clip, 1.4, 2.1).map((l) => [l.t, l.kind, l.band]), [[1.5, 'hit', 0], [1.75, 'hit', 2], [2.0, 'hit', 1]]);
  grid.hitBand = 'kick';
  assert.deepEqual(gridLines(grid, clip, 1, 4).map((l) => l.t), [1.5, 2.52]);

  grid.mode = 'beats';
  assert.equal(gridMode(grid), 'beats');
  const lines = gridLines(grid, clip, 2.0, 3.0);
  // beats at comp 2.0, 2.52, 3.0 (phase 1 → the bar is at 1.0 comp); 1/8 halves each interval
  assert.deepEqual(lines.map((l) => [+l.t.toFixed(3), l.kind]),
    [[2, 'bar'], [2.26, 'sub'], [2.52, 'beat'], [2.76, 'sub'], [3, 'beat']]);
  assert.ok(Math.abs(nearestGridLine(grid, clip, 2.3) - 2.26) < 1e-9);
  assert.ok(Math.abs(nextGridLine(grid, clip, 2.3) - 2.52) < 1e-9);
  // Past the last tracked beat the grid carries on at the median period.
  assert.ok(Math.abs(nearestGridLine(grid, clip, 4.52) - 4.5) < 1e-6);

  grid.mode = 'grid';
  assert.ok(Math.abs(nearestGridLine(grid, clip, 2.3) - 2.25) < 1e-9);
  // An old project without hits or beats stays on the steady grid.
  assert.equal(gridMode({ bpm: 120, offset: 0, mode: 'hits' }), 'grid');
});

test('peakPick and the DP tracker behave on a clean pulse', () => {
  const env = new Float64Array(400);
  for (let i = 10; i < 400; i += 20) env[i] = 1;
  assert.deepEqual(peakPick(env, { preMax: 3, postMax: 1, preAvg: 5, postAvg: 5, delta: 0.1, wait: 3 }).slice(0, 3), [10, 30, 50]);
  const beats = trackBeatsDP(env, 20);
  assert.ok(beats.length >= 18, `${beats.length} beats`);
  for (const b of beats) assert.equal((b - 10) % 20, 0, `beat at frame ${b}`);
});
