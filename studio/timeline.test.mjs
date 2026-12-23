import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';
import { JSDOM } from 'jsdom';

const read = (name) => readFileSync(new URL(name, import.meta.url), 'utf8');
const moduleURL = (source) => `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`;
const modelURL = moduleURL(read('./comp.js'));
const model = await import(modelURL);
const dom = new JSDOM('<body></body>');
Object.assign(globalThis, {
  document: dom.window.document, window: dom.window,
  innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1,
  requestAnimationFrame: (f) => setTimeout(f, 0), cancelAnimationFrame: (id) => clearTimeout(id),
  ResizeObserver: class { observe() {} },
});
const { Timeline } = await import(moduleURL(read('./timeline.js')
  .replace("'./comp.js'", JSON.stringify(modelURL))
  .replace("'./icons.js'", JSON.stringify(moduleURL(read('./icons.js'))))
  .replace("'./beat-grid.js'", JSON.stringify(moduleURL(read('./beat-grid.js'))))));

// Exercise the app's functions without booting its GPU renderer and asset store.
const app = read('./app.js');
function appFunction(name, context) {
  const start = app.indexOf(`function ${name}(`);
  assert.ok(start >= 0);
  const end = app.indexOf('\n}', start) + 2;
  const async = app.slice(start - 6, start) === 'async ' ? 'async ' : '';
  return vm.runInNewContext(`(${async}${app.slice(start, end)})`, context);
}
const noop = () => {};

/** syncMedia plus the slot helpers it leans on, sharing one context. */
function mediaContext(extra) {
  const context = {
    ...model, playing: true, audioState: {}, drivenEval: noop,
    loopSrc: (t, len) => t % len, clipSlots: new Map(), slotOwners: new Map(), audioCtx: null,
    loopMix: { src: null },
    document, $: () => document.body, applyAudioPrefsTo: noop,
    uploadVideoFrame: noop, isScrubbing: () => false,
    fx: { device: { createTexture: () => ({ createView: () => ({}), destroy: noop }) } },
    GPUTextureUsage: {},
    ...extra,
  };
  for (const name of ['assignMediaSlots', 'sameFrames', 'mediaInstance', 'syncMediaElement', 'syncMedia'])
    context[name] = appFunction(name, context);
  return context;
}
function setup() {
  const comp = model.newComp({ dur: 30 });
  const history = new model.History();
  let time = 25;
  const host = {
    comp: () => comp, history, time: () => time, setTime: (t) => { time = t; },
    assetOf: () => null, status: noop,
    onModelChange: () => model.ensureDur(comp),
  };
  const root = document.createElement('div');
  document.body.replaceChildren(root);
  const timeline = new Timeline(root, host);
  timeline.zoomFit = noop;
  return { comp, history, host, timeline };
}

test('dropping a bin asset over an occupied row creates a separate track at the drop time', () => {
  for (const kind of ['video', 'audio', 'image']) {
    const { comp, host, timeline } = setup();
    const existing = model.newTrack('Existing');
    existing.clips.push({ id: 'old', start: 0, dur: 30 });
    comp.tracks.push(existing);
    const asset = { id: 'asset', name: 'Imported', kind, duration: 5, w: 1280, h: 720 };
    const place = appFunction('placeAssetClip', { ...model, comp, DEFAULT_VIDEO_DUR: 5 });
    let added;
    host.addAssetAt = (id, t, trackIdx) => {
      assert.equal(id, asset.id);
      added = place(asset, t, trackIdx);
    };
    timeline.rowsEl.innerHTML = '<div class="tl-row track"></div>';
    const drop = new dom.window.MouseEvent('drop', { clientX: 120, clientY: 0, bubbles: true });
    Object.defineProperty(drop, 'dataTransfer', {
      value: { getData: () => asset.id, files: [] },
    });
    timeline.scrollEl.dispatchEvent(drop);
    assert.equal(comp.tracks.length, 2);
    assert.equal(existing.clips.length, 1);
    assert.notEqual(model.trackOf(comp, added), existing);
    assert.equal(added.start, 2);
  }
});

test('dragging the visual stack to + Layer lifts it above the video in one undo step', () => {
  const { comp, history, host, timeline } = setup();
  host.onSelect = noop;
  const first = model.newEffect({ fxKind: 'preset', label: 'First' });
  first.params.mix = { anim: true, keys: [{ t: 1, v: 0.5, e: 'in' }], driver: { freq: 2, phase: 0.25 } };
  const last = model.newEffect({ fxKind: 'custom', label: 'Last', source: 'shader' });
  last.enabled = false;
  const audio = model.newEffect({ fxKind: 'audio', audioId: 'gain', label: 'Gain' });
  const video = { id: 'video', kind: 'media', start: 3, dur: 4, effects: [first, audio, last] };
  const adj = model.newFxClip(null, 0, 12);
  comp.tracks.push({ clips: [adj] }, { clips: [video] });
  const before = structuredClone(comp);
  const ctx = {
    ...model, comp, history, timeline, document, collapsedSections: new Set(),
    onModelChange: noop, setStatus: noop,
    clipTakesAudioFx: c => c === video,
    clipTakesVisualFx: appFunction('clipTakesVisualFx', {}),
  };
  ctx.moveClipEffects = appFunction('moveClipEffects', ctx);
  const gripFor = appFunction('effectGrip', ctx);
  const add = timeline.$('.tl-add-layer');
  timeline.headRows.innerHTML = '<div class="tl-head-row track" data-track-idx="0"></div>';
  const head = timeline.headRows.firstChild;
  const send = (el, type) => {
    const event = new dom.window.MouseEvent(type, { bubbles: true, cancelable: true });
    Object.defineProperty(event, 'dataTransfer', {
      value: { types: ['application/x-lowkey-effects'], setData: noop },
    });
    el.dispatchEvent(event);
  };
  const stack = gripFor(video, [first, last]);
  const sound = gripFor(video, [audio]);
  document.body.append(stack, sound);
  send(sound, 'dragstart');
  assert.equal(document.querySelector('.fx-drop-ready'), null);
  send(sound, 'dragend');
  send(stack, 'dragstart');
  send(add, 'dragover');
  assert.ok(add.classList.contains('fx-drop-over'));
  send(add, 'drop');
  assert.equal(document.querySelector('.fx-drop-ready'), null);
  const lifted = comp.tracks[1].clips[0];
  assert.equal(lifted.kind, 'fx');
  assert.equal(lifted.start, video.start);
  assert.equal(lifted.dur, video.dur);
  assert.deepEqual(lifted.effects, [first, last]);
  assert.deepEqual(video.effects, [audio]);
  assert.ok(timeline.selClips.has(lifted.id));
  assert.deepEqual(history.undo(comp), before);
  assert.deepEqual(history.redo(before), comp);

  // Moving one effect to a longer adjustment keeps its absolute timing.
  const single = gripFor(lifted, [first], 'ƒx');
  document.body.append(single);
  send(single, 'dragstart');
  send(head, 'drop');
  assert.deepEqual(adj.effects, [first]);
  assert.deepEqual(lifted.effects, [last]);
  assert.equal(first.params.mix.keys[0].t, 4);
  assert.equal(first.params.mix.driver.phase, -5.75);
});

test('trim to a clip that ends mid-frame keeps its exact end (no black sliver, no short cycle)', () => {
  const { comp, timeline } = setup();
  const loop = { id: 'loop', kind: 'audio', start: 0, dur: 3.7537, props: {} };
  comp.tracks.push({ clips: [loop] });
  timeline._clipMenu(10, 10, loop);
  [...document.querySelectorAll('.ctx-item')]
    .find((row) => row.textContent === 'Trim comp length to clip').click();
  assert.equal(comp.dur, 3.7537);
  // The last rendered frame still falls inside the clip.
  assert.ok(model.lastFrame(comp) < 3.7537);
  assert.equal(model.activeClips(comp, model.lastFrame(comp)).length, 1);
});

test('trim uses the right-clicked clip endpoint and survives updates, saving, undo and redo', () => {
  const { comp, history, host, timeline } = setup();
  const short = { id: 'short', kind: 'audio', start: 2, dur: 4, props: {} };
  const long = { id: 'long', kind: 'audio', start: 0, dur: 30, props: {} };
  comp._autoSize = true;
  comp.tracks.push({ clips: [short] }, { clips: [long] });
  timeline.selClips.add(long.id);
  timeline._clipMenu(10, 10, short);
  [...document.querySelectorAll('.ctx-item')]
    .find((row) => row.textContent === 'Trim comp length to clip').click();
  assert.equal(comp.dur, 6);
  assert.equal(host.time(), 6);
  assert.equal(long.dur, 30);
  host.onModelChange();
  appFunction('fitDurToContent', { comp })();
  assert.equal(comp.dur, 6);
  const restored = JSON.parse(JSON.stringify(comp));
  model.ensureDur(restored);
  assert.equal(restored.dur, 6);
  const undone = history.undo(comp);
  assert.equal(undone.dur, 30);
  assert.equal(undone.autoDuration, undefined);
  const redone = history.redo(undone);
  model.ensureDur(redone);
  assert.equal(redone.dur, 6);
});

test('ordinary compositions still grow to fit their clips', () => {
  const comp = model.newComp({ dur: 5 });
  comp.tracks.push({ clips: [{ start: 3, dur: 12 }] });
  model.ensureDur(comp);
  assert.equal(comp.dur, 15);
});

test('hide and mute independently control preview visuals and preview/export audio', () => {
  for (const kind of ['media', 'audio']) for (const hidden of [false, true]) for (const muted of [false, true]) {
    const clip = { id: 'clip', assetId: 'asset', kind, start: 0, dur: 5, in: 0, props: {} };
    const comp = model.newComp({ dur: 5 });
    comp.tracks.push({ hidden, muted, clips: [clip] });
    const el = { paused: true, currentTime: 0, play() { this.paused = false; return Promise.resolve(); }, pause() { this.paused = true; } };
    const assets = new Map([['asset', { id: 'asset', kind: kind === 'media' ? 'video' : 'audio', ready: true, duration: 5, el }]]);
    const context = mediaContext({ comp, assets });
    const syncMedia = context.syncMedia;
    let visualClips;
    const tick = appFunction('tick', {
      ...model, comp, syncMedia, tCur: 1, playing: true,
      clock: { t: 1, perf: 0 }, performance: { now: () => 0 },
      requestAnimationFrame: noop, fx: { inputTexture: {}, render: noop },
      offlineJob: null, rotoJob: null, loopJob: null, trimPreviewT: null, rotoEdit: null, idleFrame: () => false,
      loopMix: { src: null }, syncLoopMix: noop, looping: true, exportMode: false,
      compFrame: (t) => Math.round(t * 30),
      renderSplats: noop, renderDepths: noop, prepareMotionBlur: noop,
      prepareMasks: noop, prepareMediaFx: (t, clips) => { visualClips = clips; },
      compositeFrame: noop, syncFxChain: noop, applyParams: noop,
      timeline: { updatePlayhead: noop }, updateInspectorLive: noop, updateGizmo: noop,
    });
    tick();
    assert.equal(el.paused, false);
    assert.equal(el.muted, muted);
    assert.equal(visualClips.length, kind === 'media' && !hidden ? 1 : 0);
    const audioEntries = appFunction('audioEntries', context);
    assert.equal(audioEntries(false).length, muted ? 0 : 1);
    assert.equal(audioEntries(true).length, 1);
  }
});

test('two clips of one video play at once through separate elements', () => {
  // A muted visible copy over a hidden audio-only copy (and the reverse):
  // each keeps its own element, so neither's mute or seek leaks into the other.
  for (const [topMuted, bottomMuted] of [[true, false], [false, true]]) {
    const top = { id: 'top', assetId: 'asset', kind: 'media', start: 0, dur: 5, in: 0, props: {} };
    const bottom = { id: 'bottom', assetId: 'asset', kind: 'media', start: 0, dur: 5, in: 2, props: {} };
    const comp = model.newComp({ dur: 5 });
    comp.tracks.push({ muted: topMuted, clips: [top] }, { hidden: true, muted: bottomMuted, clips: [bottom] });
    const el = document.createElement('video');
    const assets = new Map([['asset', { id: 'asset', kind: 'video', ready: true, duration: 5, el, w: 4, h: 4 }]]);
    const context = mediaContext({ comp, assets });
    dom.window.HTMLMediaElement.prototype.play = function () { this._playing = true; return Promise.resolve(); };
    context.syncMedia(1, model.activeClips(comp, 1, 'media'));
    const topEl = context.clipSlots.get('top').el;
    const bottomEl = context.clipSlots.get('bottom').el;
    assert.notEqual(topEl, bottomEl);
    assert.equal(topEl.muted, topMuted);
    assert.equal(bottomEl.muted, bottomMuted);
    assert.ok(topEl._playing && bottomEl._playing);
    assert.equal(topEl.currentTime, 1);
    assert.equal(bottomEl.currentTime, 3);
    // The asset's own element stays with the clip that already had it.
    const owner = assets.get('asset')._ownerClip;
    context.syncMedia(1.1, model.activeClips(comp, 1.1, 'media'));
    assert.equal(assets.get('asset')._ownerClip, owner);
    assert.equal(context.clipSlots.get(owner).el, el);
  }
});

test('a copy in step with its original draws the original element’s frames', () => {
  const orig = { id: 'orig', assetId: 'asset', kind: 'media', start: 0, dur: 5, in: 0, props: {} };
  const copy = { id: 'copy', assetId: 'asset', kind: 'media', start: 0, dur: 5, in: 0, props: {} };
  const comp = model.newComp({ dur: 5 });
  comp.tracks.push({ muted: true, clips: [copy] }, { clips: [orig] });
  const el = document.createElement('video');
  const asset = { id: 'asset', kind: 'video', ready: true, duration: 5, el, w: 4, h: 4, _ownerClip: 'orig' };
  const context = mediaContext({ comp, assets: new Map([['asset', asset]]) });
  context.syncMedia(1, model.activeClips(comp, 1, 'media'));
  assert.equal(context.clipSlots.get('copy'), asset);   // exact frames, no ghosting
  assert.ok(asset.instances.get('copy').el.paused);      // muted: no second decode
  copy.in = 1;                                           // out of step: its own decoder
  context.syncMedia(1, model.activeClips(comp, 1, 'media'));
  assert.equal(context.clipSlots.get('copy'), asset.instances.get('copy'));
});

test('Ctrl+S does not split clips', () => {
  const { comp, timeline } = setup();
  comp.tracks.push({ clips: [{ id: 'a', kind: 'media', start: 20, dur: 10, in: 0, props: {} }] });
  let splits = 0;
  timeline.splitAtPlayhead = () => { splits++; };
  for (const mod of [{ ctrlKey: true }, { metaKey: true }])
    document.dispatchEvent(new window.KeyboardEvent('keydown', { key: 's', ...mod, bubbles: true }));
  assert.equal(splits, 0);
  document.dispatchEvent(new window.KeyboardEvent('keydown', { key: 's', bubbles: true }));
  assert.equal(splits, 1);
});

test('export settling waits only on effect stacks of clips live at t', async () => {
  const live = { building: false, dirty: true, promise: Promise.resolve() };
  const offscreen = { building: false, dirty: true, promise: Promise.resolve() };
  const mediaChains = new Map([['live', live], ['off', offscreen]]);
  let renders = 0;
  const settle = appFunction('prepareMediaFxSettled', {
    mediaChains, Promise, Set,
    prepareMediaFx: () => { renders++; live.dirty = false; },   // only live stacks get synced
  });
  await settle(0, [{ clip: { id: 'live' } }]);
  assert.equal(renders, 1);
});

test('a video matte source never seeks a media element (syncMedia owns them)', () => {
  const clip = { id: 'src', assetId: 'asset', kind: 'media', start: 0, dur: 5, in: 1, props: {} };
  const comp = model.newComp({ dur: 5 });
  comp.tracks.push({ hidden: true, clips: [clip] });
  let seeks = 0;
  const el = { readyState: 4, seeking: false, get currentTime() { return 0; }, set currentTime(v) { seeks++; } };
  const node = { kind: 'layer', sourceClipId: 'src' };
  let composited = 0;
  const prepare = appFunction('prepareNodeSources', {
    ...model, comp, assets: new Map([['asset', { id: 'asset', kind: 'video', ready: true, duration: 5, el }]]),
    syncGifFrame: noop, uploadVideoFrame: () => { throw new Error('matte path must not upload'); },
    drawForClip: () => ({ clipId: 'src' }), ensureMatteTarget: () => ({ view: {} }),
    compositor: { composite: () => { composited++; } }, prepareRotoNode: noop,
  });
  prepare([node], 2, () => ({}));
  assert.equal(seeks, 0);
  assert.equal(node.active, true);
  assert.equal(composited, 1);
});

test('split and duplicate hand each new clip its source clip for state the model lacks', () => {
  const { comp, host, timeline } = setup();
  const clip = { id: 'a', kind: 'media', start: 20, dur: 10, in: 0, props: {}, effects: [] };
  comp.tracks.push({ clips: [clip] });
  const pairs = [];
  host.cloneClipState = (from, to) => pairs.push([from, to]);
  timeline.selClips = new Set(['a']);
  timeline.splitAtPlayhead();   // playhead at 25
  const right = comp.tracks.flatMap((tr) => tr.clips).find((c) => c.id !== 'a');
  assert.deepEqual(pairs, [['a', right.id]]);
  pairs.length = 0;
  timeline.selClips = new Set(['a']);
  timeline.duplicateSelection();
  assert.equal(pairs.length, 1);
  assert.equal(pairs[0][0], 'a');
  assert.ok(comp.tracks.some((tr) => tr.clips.some((c) => c.id === pairs[0][1])));
});

test('autosave: held while restoring, written in order, failures reported', async () => {
  const writes = [];
  const errors = [];
  let payload = 0;
  const context = {
    Promise, JSON, setTimeout, clearTimeout,
    restoring: false, saveAfterRestore: false, saveTimer: null, saveError: null,
    legacyAutosaveCleared: true, saveChain: Promise.resolve(), AUTOSAVE_KEY: 'autosave',
    projectJSON: (extra) => JSON.stringify({ n: ++payload, ...extra }),
    idbSet: (key, val) => new Promise((r) => setTimeout(() => { writes.push(JSON.parse(val).n); r(); }, 5 - writes.length)),
    reportSaveError: (e) => errors.push(e), updateProjectButton: noop, setStatus: noop,
    localStorage: { removeItem: noop }, UNLOAD_JOURNAL_KEY: 'j', Date,
  };
  const save = appFunction('saveProject', context);
  context.restoring = true;
  await save();
  assert.deepEqual(writes, []);            // nothing stored mid-restore…
  assert.equal(context.saveAfterRestore, true);   // …but remembered
  context.restoring = false;
  save(); save();
  await save();
  assert.deepEqual(writes, [1, 2, 3]);     // in the order taken
  context.idbSet = () => Promise.reject(new Error('QuotaExceededError'));
  await save();
  assert.equal(errors.length, 1);
});

test('boot restores the newer of the IndexedDB autosave and the unload journal', async () => {
  const store = {};
  const make = (idb) => appFunction('readAutosave', {
    JSON, console, AUTOSAVE_KEY: 'autosave', UNLOAD_JOURNAL_KEY: 'j', PROJECT_KEY: 'legacy',
    idbGet: async () => idb, localStorage: { getItem: (k) => store[k] ?? null },
  });
  const idb = JSON.stringify({ comp: { v: 'idb' }, savedAt: 100 });
  store.j = JSON.stringify({ comp: { v: 'journal' }, savedAt: 200 });
  assert.equal((await make(idb)()).comp.v, 'journal');     // unload flush is newer
  store.j = JSON.stringify({ comp: { v: 'journal' }, savedAt: 50 });
  assert.equal((await make(idb)()).comp.v, 'idb');         // stale journal loses
  delete store.j;
  store.legacy = JSON.stringify({ comp: { v: 'legacy' } });
  assert.equal((await make(null)()).comp.v, 'legacy');     // pre-IndexedDB projects
});

test('the payload keeps media that failed to restore', () => {
  const offlineAssets = new Map([['gone', { id: 'gone', name: 'gone.mp4', kind: 'video', offline: true }]]);
  const payload = appFunction('projectPayload', {
    comp: { tracks: [] }, clipMasks: new Map(), masksLoaded: true, tCur: 0, projectName: 'p',
    assets: new Map([['ok', { id: 'ok', name: 'ok.mp4', kind: 'video' }]]), offlineAssets,
    serializeMaskState: noop,
  })();
  assert.equal(JSON.stringify(payload.assets.map((a) => a.id)), '["ok","gone"]');
});

test('idle frames: paused and quiet skips the pipeline, with a keep-alive', () => {
  const context = {
    playing: false, isScrubbing: () => false, trimPreviewT: null, recorder: null,
    maskEdit: null, shapeDraw: null, splatNav: null,
    IDLE_AFTER_MS: 600, IDLE_FRAME_MS: 250, lastActivity: 0, lastIdleFrame: 0,
  };
  const idle = appFunction('idleFrame', context);
  assert.equal(idle(300), false);          // just active: render
  assert.equal(idle(1000), false);         // quiet, keep-alive due: render…
  assert.equal(idle(1016), true);          // …then skip
  assert.equal(idle(1200), true);
  assert.equal(idle(1251), false);         // next keep-alive
  context.playing = true;
  assert.equal(idle(1300), false);         // playback always renders
  context.playing = false;
  context.lastActivity = 1290;
  assert.equal(idle(1300), false);         // fresh input: render
});

test('trimming a loop-cycled clip keeps the picture under the playhead', async () => {
  for (const [rev, edge] of [[false, 'l'], [true, 'r']]) {
    const { comp, host, timeline } = setup();
    Object.assign(host, { looping: () => false, playing: () => false, setTrimPreview: noop, onModelChange: noop, onSelect: noop });
    timeline.snap = false;
    const clip = { id: 'loop', kind: 'media', assetId: 'a', start: 2, dur: 8, in: 1, rate: 1,
      loopSpan: 1.5, loopPhase: 0.4, reversed: rev, props: {}, effects: [] };
    comp.tracks.push({ clips: [clip] });
    const ref = structuredClone(clip);
    timeline.render = noop;   // jsdom has no canvas; the drag math is what's under test
    const handle = document.createElement('div');
    handle.className = `tl-handle ${edge}`;
    const px = 0.7 * timeline.pps;
    const at = (x) => ({ clientX: x, clientY: 5, bubbles: true, pointerId: 1, button: 0, buttons: 1 });
    const x0 = 100;
    timeline._clipPointerDown({ ...at(x0), target: handle, preventDefault: noop }, handle, comp.tracks[0], clip, 0);
    window.dispatchEvent(new window.MouseEvent('pointermove', at(x0 + (edge === 'l' ? px : -px))));
    window.dispatchEvent(new window.MouseEvent('pointerup', at(x0 + (edge === 'l' ? px : -px))));
    assert.ok(Math.abs((clip.dur) - 7.3) < 1e-6, `trimmed (${edge}): dur ${clip.dur}`);
    for (let i = 0; i < 7.3 * 30; i++) {
      const tt = clip.start + i / 30;
      const got = model.srcTime(clip, tt);
      const want = model.srcTime(ref, tt);
      assert.ok(Math.abs(got - want) < 1e-6, `${rev ? 'reversed' : 'forward'} ${tt}: ${got} vs ${want}`);
    }
  }
});

test('GIF copies on separate clips get separate frames', () => {
  const frames = [0, 1, 2, 3].map((i) => ({ start: i * 0.5, dur: 0.5, bitmap: { i } }));
  const a = { id: 'g1', assetId: 'gif', kind: 'media', start: 0, dur: 2, in: 0, props: {} };
  const b = { id: 'g2', assetId: 'gif', kind: 'media', start: 0, dur: 2, in: 1, props: {} };
  const comp = model.newComp({ dur: 2 });
  comp.tracks.push({ clips: [a] }, { clips: [b] });
  const uploads = [];
  const gif = { id: 'gif', kind: 'gif', ready: true, duration: 2, frames, w: 4, h: 4, texture: { id: 'asset' } };
  const context = mediaContext({ comp, assets: new Map([['gif', gif]]) });
  context.fx = {
    device: {
      createTexture: () => ({ createView: () => ({}), destroy: noop }),
      queue: { copyExternalImageToTexture: (src, dst) => uploads.push([src.source.i, dst.texture]) },
    },
  };
  context.noteActivity = noop;
  for (const name of ['syncGifFrame', 'clipSlot']) context[name] = appFunction(name, context);
  context.syncMedia(0.1, model.activeClips(comp, 0.1, 'media'));
  const slotA = context.clipSlots.get('g1');
  const slotB = context.clipSlots.get('g2');
  assert.notEqual(slotA, slotB);
  assert.notEqual(slotA.texture, slotB.texture);
  assert.equal(slotA._frameIdx === 0 ? slotB._frameIdx : slotA._frameIdx, 2);   // in = 1 s → frame 2
});

test('a cancelled loop-finder walk stops even after the finder let go of it', async () => {
  const frames = [{ start: 0, dur: 1, bitmap: {} }];
  const context = {
    loopJob: null, LOOP_FEAT_W: 4, LOOP_FEAT_H: 4, loopSrc: model.loopSrc, clamp: model.clamp, Promise,
    OffscreenCanvas: class { getContext() { return { drawImage: noop, getImageData: () => ({ data: new Uint8ClampedArray(64) }) }; } },
    loopAnalysisElement: async () => ({}), Array, Math, Float32Array, nextTask: async () => {},
  };
  const sample = appFunction('sampleLoopFeatures', context);
  const out = await sample({ kind: 'gif', duration: 1, frames }, [0, 0.5], null, { cancel: true });
  assert.equal(out, null);
});

test('roto masks on loop-cycled clips map every frame to its own source frame', () => {
  for (const extra of [{ reversed: true }, { loopMode: 'pingpong' }, { loopMode: 'pingpong', reversed: true }, {}]) {
    const clip = { id: 'c', kind: 'media', assetId: 'a', start: 0, dur: 4, in: 0.5, rate: 1, loopSpan: 1.5, props: {}, ...extra };
    const comp = model.newComp({ dur: 4, fps: 30 });
    const ctx = { ...model, comp, Map, Math };
    const plan = appFunction('rotoWalkPlan', ctx)(clip, { kind: 'video' });
    const node = { seq: { count: plan.total, src0: plan.src0, srcStep: plan.srcStep } };
    const index = appFunction('rotoFrameIndex', ctx);
    for (let f = 0; f < 120; f++) {
      const tt = f / 30;
      const i = index(node, clip, tt);
      const slotSrc = plan.src0 + i * plan.srcStep;
      assert.ok(Math.abs(slotSrc - model.srcTime(clip, tt)) <= Math.abs(plan.srcStep) / 2 + 1e-9,
        `${JSON.stringify(extra)} frame ${f}: slot ${slotSrc.toFixed(3)} vs src ${model.srcTime(clip, tt).toFixed(3)}`);
    }
    // each source frame analyzed once, not once per cycle
    assert.ok(plan.frames.length <= Math.round(1.5 * 30) + 2, `${plan.frames.length} frames walked`);
  }
});

test('saving serializes live masks without writing them into the comp', () => {
  const clip = { id: 'c', kind: 'media', start: 0, dur: 1, props: {}, mask: { stale: true } };
  const other = { id: 'd', kind: 'media', start: 0, dur: 1, props: {} };
  const comp = { tracks: [{ clips: [clip, other] }] };
  const ctx = {
    comp, JSON, Set, clipMasks: new Map([['c', { nodes: [1] }]]), masksLoaded: true,
    serializeMaskState: (m) => ({ fresh: m.nodes.length }),
    projectPayload: () => ({ comp, assets: [] }),
  };
  const json = appFunction('projectJSON', ctx)({ savedAt: 5 });
  const out = JSON.parse(json);
  assert.deepEqual(out.comp.tracks[0].clips[0].mask, { fresh: 1 });
  assert.equal(out.comp.tracks[0].clips[1].mask, null);   // no live mask: none saved
  assert.equal(out.savedAt, 5);
  assert.deepEqual(clip.mask, { stale: true });            // the live comp is untouched
  assert.equal('mask' in other, false);
});

test('decoded audio: one shared decode, transient read failures not cached', async () => {
  let decodes = 0;
  let reads = 0;
  const ctx = {
    Promise, console, performance, setTimeout, clearTimeout, AUDIO_SR: 48000, AUDIO_KEEP_MS: 60000,
    idbGet: async () => { reads++; if (reads === 1) throw new Error('transient'); return { arrayBuffer: async () => new ArrayBuffer(8) }; },
    OfflineAudioContext: class { decodeAudioData() { decodes++; return Promise.resolve({ duration: 1 }); } },
  };
  ctx.touchAssetAudio = appFunction('touchAssetAudio', ctx);
  const decode = appFunction('decodeAssetAudio', ctx);
  const asset = { id: 'a', name: 'a.wav' };
  assert.equal(await decode(asset), null);       // read failed…
  assert.equal(asset._audioBuf, undefined);      // …and is not remembered
  const [x, y] = await Promise.all([decode(asset), decode(asset)]);
  assert.equal(decodes, 1);                      // concurrent callers share it
  assert.equal(x, y);
  clearTimeout(asset._audioTimer);
});

test('a deleted clip parks its mask (GPU freed) and gets it back on undo', () => {
  const clip = { id: 'm', kind: 'media', start: 0, dur: 1, props: {} };
  const comp = { tracks: [{ clips: [clip] }] };
  const node = { id: 'n1', kind: 'paint' };
  const st = { nodes: [node] };
  const freed = [];
  const built = [];
  const ctx = {
    ...model, comp, clipMasks: new Map([['m', st]]), parkedMasks: new Map(), PARKED_MAX: 24,
    mediaMaskTargets: new Map([['m', { tex: { destroy: () => freed.push('target') } }]]),
    destroyMaskNodeGpu: (n) => freed.push(n.id), fx: { maskComposer: { destroyPost: noop } },
    prepareMaskNode: noop, buildMediaMaskGpu: (id) => built.push(id), markChainDirty: noop,
  };
  const gc = appFunction('gcClipMasks', ctx);
  comp.tracks[0].clips = [];          // delete
  gc();
  assert.equal(ctx.clipMasks.has('m'), false);
  assert.deepEqual(freed, ['n1', 'target']);
  assert.equal(ctx.parkedMasks.get('m'), st);
  comp.tracks[0].clips = [clip];      // undo
  gc();
  assert.equal(ctx.clipMasks.get('m'), st);
  assert.deepEqual(built, ['m']);
});

test('shape assets whose clip is gone free their texture', () => {
  const disposed = [];
  const assets = new Map([['shape:gone', { id: 'shape:gone', kind: 'shape' }], ['v', { id: 'v', kind: 'video' }]]);
  const ctx = {
    fx: { device: {} }, comp: { tracks: [] }, assets, Set,
    isShapeClip: () => false, ensureShapeAsset: noop, disposeAsset: (a) => disposed.push(a.id),
  };
  appFunction('reconcileShapeAssets', ctx)();
  assert.deepEqual(disposed, ['shape:gone']);
  assert.equal(assets.has('v'), true);
});

test('an edit recorded mid-drag folds into the drag instead of erasing it', () => {
  const comp = model.newComp({ dur: 10 });
  comp.tracks.push({ clips: [{ id: 'a', kind: 'media', start: 0, dur: 2, props: {} }] });
  const h = new model.History();
  h.begin(comp);                                   // drag starts
  comp.tracks[0].clips[0].start = 1;
  h.record(comp, () => { comp.tracks[0].clips[0].dur = 3; });   // shortcut mid-drag
  assert.equal(h.undoStack.length, 0);             // not recorded on its own…
  assert.equal(h.open, true);
  comp.tracks[0].clips[0].start = 2;
  h.commit(comp);                                  // drag ends
  assert.equal(h.undoStack.length, 1);             // …one step for the whole gesture
  assert.equal(JSON.parse(h.undoStack[0]).tracks[0].clips[0].start, 0);
  h.begin(comp);
  h.cancel();                                      // a click that never dragged
  assert.equal(h.open, false);
  h.record(comp, () => { comp.tracks[0].clips[0].start = 4; });
  assert.equal(h.undoStack.length, 2);
});

test('the inspector fallback focus is not a selection to delete or split', () => {
  const { comp, host, timeline } = setup();
  const a = { id: 'a', kind: 'media', start: 20, dur: 10, in: 0, props: {}, effects: [] };
  const b = { id: 'b', kind: 'media', start: 20, dur: 10, in: 0, props: {}, effects: [] };
  comp.tracks.push({ clips: [a] }, { clips: [b] });
  let fallback = true;
  Object.assign(host, { isFallbackSelection: () => fallback, onModelChange: noop, status: noop, onSelect: noop });
  timeline.render = noop;
  timeline.selClips = new Set(['a']);               // parked by the inspector
  timeline.deleteSelection();
  assert.equal(comp.tracks.flatMap((tr) => tr.clips).length, 2);   // nothing deleted
  timeline.splitAtPlayhead();                       // no real selection: split everything under the playhead
  assert.equal(comp.tracks.flatMap((tr) => tr.clips).length, 4);
  fallback = false;                                 // a real pick acts as before
  timeline.selClips = new Set(['b']);
  timeline.deleteSelection();
  assert.ok(!comp.tracks.flatMap((tr) => tr.clips).some((c) => c.id === 'b'));
});

test('effect defaults: keyed by what the effect is, applied to fresh params', () => {
  const store = {};
  const ctx = {
    ...model, JSON, Object, Number, EFFECT_DEFAULTS_KEY: 'k',
    localStorage: { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; } },
    isAudioEffect: (e) => e.fxKind === 'audio',
    setStatus: noop, renderInspector: noop,
  };
  for (const name of ['loadEffectDefaults', 'effectDefaultsKey', 'userDefaultsFor', 'defaultParams', 'saveEffectDefaults', 'clearEffectDefaults'])
    ctx[name] = appFunction(name, ctx);
  const preset = { id: 'e1', name: 'camera-shake', fxKind: 'preset', path: 'shaders/motion/camera-shake/camera-shake.slangp', params: {} };
  assert.equal(ctx.effectDefaultsKey(preset), 'preset:shaders/motion/camera-shake/camera-shake.slangp');
  assert.equal(ctx.effectDefaultsKey({ fxKind: 'audio', audioId: 'reverb' }), 'audio:reverb');
  assert.equal(ctx.effectDefaultsKey({ fxKind: 'custom' }), null);              // unsaved shader: no identity
  assert.equal(ctx.effectDefaultsKey({ fxKind: 'custom', savedName: 'glow' }), 'custom:glow');
  assert.equal(JSON.stringify(ctx.defaultParams(preset)), '{}');                // nothing saved yet

  // Save: the values at the playhead of every parameter.
  const clip = { id: 'c', start: 0, effects: [preset] };
  ctx.effectPropDefs = () => [{ key: 'fx:e1:hit' }, { key: 'fx:e1:rate' }];
  ctx.parsePropKey = (k) => ({ name: k.split(':')[2] });
  ctx.valueAt = (c, k) => (k.endsWith('hit') ? 0.7 : 9);
  ctx.saveEffectDefaults(clip, preset);
  const fresh = ctx.defaultParams({ ...preset, id: 'e2' });
  assert.equal(fresh.hit.v, 0.7);
  assert.equal(fresh.rate.v, 9);
  assert.equal(fresh.hit.anim, false);
  assert.notEqual(fresh.hit, ctx.defaultParams(preset).hit);                    // each effect gets its own props

  // Garbage in storage is ignored; clearing restores the built-in start.
  store.k = JSON.stringify({ [ctx.effectDefaultsKey(preset)]: { hit: 'x', rate: 3 } });
  assert.equal(JSON.stringify(Object.keys(ctx.defaultParams(preset))), '["rate"]');
  ctx.clearEffectDefaults(preset);
  assert.equal(JSON.stringify(ctx.defaultParams(preset)), '{}');
});

test('duplicating a multi-selection keeps the gaps between clips and selects the copies', () => {
  const { comp, timeline } = setup();
  const a = model.newTrack('A'), b = model.newTrack('B');
  const clip = (id, start, dur) => ({ id, kind: 'audio', name: id, start, dur, props: {}, effects: [] });
  a.clips.push(clip('a1', 2, 3), clip('a2', 8, 2));      // gap of 3s inside track A
  b.clips.push(clip('b1', 4, 1));
  comp.tracks.push(a, b);
  timeline.selClips = new Set(['a1', 'a2', 'b1']);
  timeline.duplicateSelection();                          // selection spans 2..10 → shift by 8
  const starts = (t) => t.clips.map((c) => c.start).sort((x, y) => x - y);
  assert.deepEqual(starts(a), [2, 8]);          // originals stay put
  assert.deepEqual(starts(b), [4]);
  const copied = comp.tracks.filter((tr) => tr !== a && tr !== b).map(starts).sort((x, y) => x[0] - y[0]);
  assert.deepEqual(copied, [[2, 8], [4]]);      // same timing as the sources
  assert.equal(timeline.selClips.size, 3);
  assert.ok(![...timeline.selClips].some((id) => ['a1', 'a2', 'b1'].includes(id)));
  assert.equal(new Set(comp.tracks.flatMap((t) => t.clips.map((c) => c.id))).size, 6);
});

test('duplicates go on new tracks above their sources with the same timing', () => {
  const { comp, timeline } = setup();
  const a = model.newTrack('A'), b = model.newTrack('B');
  const clip = (id, start, dur) => ({ id, kind: 'audio', name: id, start, dur, props: {}, effects: [] });
  a.clips.push(clip('a1', 1, 2), clip('a2', 6, 1), clip('blocker', 8, 2));
  b.clips.push(clip('b1', 3, 1));
  comp.tracks.push(a, b);
  timeline.selClips = new Set(['a1', 'a2', 'b1']);
  timeline.duplicateSelection();          
  assert.equal(comp.tracks.length, 4);
  assert.deepEqual(comp.tracks[1], a);    // originals untouched, copies sit above each
  assert.deepEqual(a.clips.map((c) => c.start), [1, 6, 8]);
  assert.deepEqual(comp.tracks[0].clips.map((c) => c.start), [1, 6]);
  assert.deepEqual(comp.tracks[2].clips.map((c) => c.start), [3]);
  assert.equal(comp.tracks[3], b);
  assert.equal(timeline.selClips.size, 3);
});

test('overlap helpers: fitStart stops at neighbours, resolveOverlaps spills to a new track', () => {
  const clip = (id, start, dur) => ({ id, kind: 'audio', name: id, start, dur, props: {}, effects: [] });
  const t = model.newTrack('T');
  const x = clip('x', 0, 2), y = clip('y', 5, 2), mover = clip('m', 3, 2);
  t.clips.push(x, y);
  assert.equal(model.fitStart(t, mover, 1.5), 2);        // pushed right of x
  assert.equal(model.fitStart(t, mover, 4.4), 3);        // gap is [2,5] — 2 long clip fits to 3
  assert.equal(model.fitStart(t, clip('big', 0, 4), 1), 7); // only the open end fits
  assert.deepEqual(model.trackWalls(t, clip('w', 2, 3)), { left: 2, right: 5 });

  const comp = model.newComp({ dur: 10 });
  const tr = model.newTrack('T');
  tr.clips.push(clip('p', 0, 4), clip('q', 3, 4), clip('r', 5, 1));
  comp.tracks.push(tr);
  assert.equal(model.resolveOverlaps(comp, new Set(['q'])), 2);   // q is being edited: it stays
  for (const track of comp.tracks)
    for (const c of track.clips) for (const d of track.clips)
      if (c !== d) assert.ok(c.start >= d.start + d.dur - 1e-9 || d.start >= c.start + c.dur - 1e-9);
  assert.ok(comp.tracks.some((track) => track.clips.some((c) => c.id === 'q')));
});

test('staggering with a snap track active puts each clip on a grid line without overlap', () => {
  const { comp, timeline } = setup();
  const music = { id: 'music', kind: 'audio', name: 'music', start: 0, dur: 30, in: 0, rate: 1, props: {}, effects: [] };
  const m = model.newTrack('M'); m.clips.push(music);
  const a = model.newTrack('A');
  const clip = (id, start, dur) => ({ id, kind: 'audio', name: id, start, dur, props: {}, effects: [] });
  a.clips.push(clip('x', 1.1, 0.7), clip('y', 5, 0.4), clip('z', 9, 1.3));
  comp.tracks.push(m, a);
  comp.grid = { clipId: 'music', bpm: 120, offset: 0, beatsPerBar: 4, division: '1/4' };   // lines every 0.5s
  timeline.selClips = new Set(['x', 'y', 'z']);
  timeline.staggerSelection();
  assert.deepEqual(a.clips.map((c) => c.start), [1, 2, 2.5]);   // 1.1→1.0, then next line ≥1.7, ≥2.4
  comp.grid.division = '1/2';                                    // lines every 1s
  timeline.staggerSelection();
  assert.deepEqual(a.clips.map((c) => c.start), [1, 2, 3]);
});

/** Drag one of a clip's edge handles by `dt` seconds, with optional modifiers. */
function dragEdge(timeline, comp, clip, edge, dt, mods = {}) {
  timeline.snap = false;
  timeline.render = noop;   // jsdom has no canvas; the drag math is what's under test
  const handle = document.createElement('div');
  handle.className = `tl-handle ${edge}`;
  const at = (x) => ({ clientX: x, clientY: 5, bubbles: true, pointerId: 1, button: 0, buttons: 1 });
  const track = comp.tracks.find((tr) => tr.clips.includes(clip));
  timeline._clipPointerDown({ ...at(100), ...mods, target: handle, preventDefault: noop }, handle, track, clip, 0);
  window.dispatchEvent(new window.MouseEvent('pointermove', at(100 + dt * timeline.pps)));
  window.dispatchEvent(new window.MouseEvent('pointerup', at(100 + dt * timeline.pps)));
}
function cutSetup() {
  const s = setup();
  Object.assign(s.host, { looping: () => false, playing: () => false, setTrimPreview: noop, onSelect: noop });
  const mk = (id, start, dur, inn) => ({ id, kind: 'media', assetId: id, start, dur, in: inn, rate: 1, props: {}, effects: [] });
  s.a = mk('a', 0, 5, 2);
  s.b = mk('b', 5, 5, 3);
  s.c = mk('c', 12, 4, 0);
  s.comp.tracks.push({ clips: [s.a, s.b, s.c] });
  return s;
}
const near = (got, want, msg) => assert.ok(Math.abs(got - want) < 1e-6, `${msg}: ${got} vs ${want}`);

test('dragging the cut between two clips rolls it: one gives what the other takes', () => {
  for (const [grab, edge] of [['a', 'r'], ['b', 'l']]) {
    for (const dt of [-1, 1]) {
      const s = cutSetup();
      const before = model.srcTime(s.b, 7);
      dragEdge(s.timeline, s.comp, s[grab], edge, dt);
      near(s.a.start, 0, 'a stays put');
      near(s.a.dur, 5 + dt, 'a end follows the cut');
      near(s.b.start, 5 + dt, 'b starts at the cut');
      near(s.b.start + s.b.dur, 10, 'b end stays put');
      near(s.b.in, 3 + dt, 'b source moves with its head');
      near(s.c.start, 12, 'nothing else moves');
      // Footage that was on screen away from the cut is still the same footage.
      near(model.srcTime(s.b, 7), before, 'b picture unchanged');
      near(model.srcTime(s.a, 2), 4, 'a picture unchanged');
      const undone = s.history.undo(s.comp).tracks[0].clips;   // one undo step restores both clips
      near(undone[0].dur, 5, 'undo: a');
      near(undone[1].start, 5, 'undo: b');
    }
  }
});

test('a roll stops where the incoming clip runs out of footage', () => {
  const s = cutSetup();
  dragEdge(s.timeline, s.comp, s.a, 'r', -4.5);   // b has only 3s of head to give
  near(s.b.start, 2, 'cut stops at b source start');
  near(s.b.in, 0, 'b in');
  near(s.a.dur, 2, 'a ends at the cut');
});

test('Alt trims one clip alone; Shift ripples the clips after it', () => {
  let s = cutSetup();
  dragEdge(s.timeline, s.comp, s.a, 'r', -1, { altKey: true });
  near(s.a.dur, 4, 'alt: a shortened');
  near(s.b.start, 5, 'alt: b untouched');
  near(s.b.dur, 5, 'alt: b length');

  s = cutSetup();
  dragEdge(s.timeline, s.comp, s.a, 'r', -1, { shiftKey: true });
  near(s.a.dur, 4, 'ripple: a shortened');
  near(s.b.start, 4, 'ripple: b follows');
  near(s.b.dur, 5, 'ripple: b keeps its length');
  near(s.b.in, 3, 'ripple: b keeps its footage');
  near(s.c.start, 11, 'ripple: c keeps its gap');

  s = cutSetup();
  dragEdge(s.timeline, s.comp, s.b, 'l', 1, { shiftKey: true });   // cut 1s off b's head
  near(s.b.start, 5, 'ripple head: b stays butted to a');
  near(s.b.dur, 4, 'ripple head: b shortened');
  near(s.b.in, 4, 'ripple head: b footage advanced');
  near(s.c.start, 11, 'ripple head: c follows');
});

test('the split tool cuts the clicked clip, or every track with no clip named', () => {
  const s = cutSetup();
  const d = { id: 'd', kind: 'media', assetId: 'd', start: 0, dur: 10, in: 0, rate: 1, props: {}, effects: [] };
  s.comp.tracks.push({ clips: [d] });
  assert.equal(s.timeline.cutAt(7, 'b'), 1);
  assert.equal(s.comp.tracks[0].clips.length, 4);
  assert.equal(s.comp.tracks[1].clips.length, 1);
  near(s.b.dur, 2, 'b cut at 7');
  assert.equal(s.timeline.cutAt(3), 2);            // a and d
  assert.equal(s.comp.tracks[1].clips.length, 2);
  assert.equal(s.history.undo(s.comp).tracks[1].clips.length, 1);  // one undo step per cut

  // The hover line's time: snaps to frames, never onto the hovered clip's own edge.
  s.timeline.snap = true;
  s.timeline.scrollEl.getBoundingClientRect = () => ({ left: 0 });
  const el = { dataset: { clipId: 'b' } };
  const hit = s.timeline._cutTarget(5.02 * s.timeline.pps, el);
  assert.equal(hit.clip.id, 'b');
  near(hit.t, 5 + 1 / 30, 'first cuttable frame');
  s.timeline.setTool('razor');
  assert.ok(s.timeline.root.classList.contains('tool-razor'));
  document.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  assert.equal(s.timeline.tool, 'select');
});
