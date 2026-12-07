import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const load = (f) => import(`data:text/javascript;base64,${readFileSync(new URL(f, import.meta.url)).toString('base64')}`);
const { planBeatEdit, lengthsInBeats, seededRandom } = await load('./beat-edit.js');
const { beatClock } = await load('./beat-grid.js');

// 120 BPM steady grid, bar line at 0, snap clip at comp 0: a beat is 0.5 s.
const steady = beatClock({ bpm: 120, offset: 0, beatsPerBar: 4, mode: 'grid' }, { start: 0, in: 0, rate: 1 });
const clipsOf = (durs, avail = Infinity) => durs.map((dur) => ({ dur, avail }));
const near = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;
const contiguous = (plan) => plan.every((e, i) => i === 0 || near(e.start, plan[i - 1].start + plan[i - 1].dur));

test('lengths: ids to beats, longest first', () => {
  assert.deepEqual(lengthsInBeats(['1/4', 'bar', '1/2', '2bar'], 4), [8, 4, 2, 1]);
  assert.deepEqual(lengthsInBeats(['bar', '1/2'], 2), [2]);   // in 2/4 a bar IS a half note
});

test('keep the rhythm: each clip takes the nearest allowed length, back to back from the start beat', () => {
  const plan = planBeatEdit({ clock: steady, clips: clipsOf([1.9, 0.6, 0.45, 2.2]), lengths: [4, 2, 1], strategy: 'nearest', startBeat: 4, pull: false });
  assert.deepEqual(plan.map((e) => e.clip), [0, 1, 2, 3]);
  assert.deepEqual(plan.map((e) => e.dur), [2, 0.5, 0.5, 2]);
  assert.equal(plan[0].start, 2);   // beat 4 = the second bar line
  assert.ok(contiguous(plan));
});

test('repeat a pattern: lengths take turns, longest first', () => {
  const plan = planBeatEdit({ clock: steady, clips: clipsOf([1, 1, 1, 1, 1]), lengths: [1, 4, 2], strategy: 'cycle', pull: false });
  assert.deepEqual(plan.map((e) => e.dur), [2, 1, 0.5, 2, 1]);
});

test('shuffle is seeded: same seed, same edit; and only allowed lengths', () => {
  const run = (seed) => planBeatEdit({ clock: steady, clips: clipsOf(Array(30).fill(1)), lengths: [4, 2, 1], strategy: 'random', seed, pull: false }).map((e) => e.dur);
  assert.deepEqual(run(7), run(7));
  assert.notDeepEqual(run(7), run(8));
  assert.ok(run(7).every((d) => [2, 1, 0.5].includes(d)));
  assert.ok(seededRandom(3)() !== seededRandom(4)());
});

test('a clip never runs past its footage when a shorter allowed length fits', () => {
  // 0.7 s of footage left: 1 bar (2 s) and 1/2 (1 s) would loop it; 1/4 fits
  const plan = planBeatEdit({ clock: steady, clips: [{ dur: 3, avail: 0.7 }, { dur: 3, avail: Infinity }], lengths: [4, 2, 1], strategy: 'nearest', pull: false });
  assert.deepEqual(plan.map((e) => e.dur), [0.5, 2]);
});

test('fill: the clips repeat until the song ends, ending exactly there, repeats carry on through the footage', () => {
  const plan = planBeatEdit({ clock: steady, clips: clipsOf([2, 2], 5), lengths: [4], strategy: 'cycle', endTime: 9, pull: false });
  assert.deepEqual(plan.map((e) => e.clip), [0, 1, 0, 1, 0]);
  assert.ok(near(plan.at(-1).start + plan.at(-1).dur, 9));
  assert.ok(near(plan.at(-1).dur, 1));                 // the last bar is cut at the song's end
  assert.deepEqual(plan.map((e) => e.offset), [0, 0, 2, 2, 4]);
  // a third use of 5 s of footage would run out at 6 s: it starts over
  const again = planBeatEdit({ clock: steady, clips: clipsOf([2], 5), lengths: [4], strategy: 'cycle', endTime: 8, pull: false });
  assert.deepEqual(again.map((e) => e.offset), [0, 2, 0, 2]);
});

test('cuts are pulled onto a kick or snare within 1/8 beat, never further', () => {
  // cuts would be at 0, 1, 2, 3; hits 20 ms late at 1 and 2, one 100 ms off at 3
  const hits = [1.02, 2.02, 3.1];
  const plan = planBeatEdit({ clock: steady, clips: clipsOf([1, 1, 1, 1]), lengths: [2], strategy: 'cycle', hits, pull: true });
  const edges = plan.map((e) => e.start);
  assert.ok(near(edges[1], 1.02) && near(edges[2], 2.02), `${edges}`);
  assert.ok(near(edges[3], 3), 'a hit 1/5 beat away is not a pull');
  assert.ok(contiguous(plan));
});

test('follow the drums: busy passages get short shots, sparse ones long', () => {
  const hits = [];
  for (let t = 0; t < 16; t += 2) hits.push(t);              // sparse: one hit per bar
  for (let t = 16; t < 32; t += 0.25) hits.push(t);          // busy: 16ths
  const plan = planBeatEdit({ clock: steady, clips: clipsOf(Array(60).fill(1)), lengths: [8, 4, 1], strategy: 'music', hits, endTime: 32, pull: false });
  const early = plan.filter((e) => e.start < 14).map((e) => e.dur);
  // (the last cut is trimmed at the song's end, so leave it out)
  const late = plan.slice(0, -1).filter((e) => e.start > 17).map((e) => e.dur);
  assert.ok(early.every((d) => d >= 2), `sparse: ${early}`);
  assert.ok(late.every((d) => d === 0.5), `busy: ${late}`);
});

test('bars are bars of the music: on tracked beats that drift, cuts land on the beats', () => {
  // tempo ramps: beat gaps grow 0.40 → 0.55 s; bar line on beat 1 (phase 1)
  const beats = [0.1];
  for (let i = 1; i < 40; i++) beats.push(+(beats[i - 1] + 0.4 + 0.15 * (i / 40)).toFixed(4));
  const clock = beatClock({ bpm: 128, offset: 0, beatsPerBar: 4, mode: 'beats', beats, beatPhase: 1 }, { start: 3, in: 0, rate: 1 });
  const plan = planBeatEdit({ clock, clips: clipsOf([2, 2, 2, 2]), lengths: [4], strategy: 'cycle', pull: false });
  plan.forEach((e, k) => assert.ok(near(e.start, 3 + beats[1 + 4 * k]), `cut ${k} at ${e.start} vs beat ${3 + beats[1 + 4 * k]}`));
  assert.ok(near(clock.beatAt(3 + beats[5]), 4));
});
