/*
 * slangfx studio — web editor UI.
 *
 * After-Effects-style editor built on the lowkey-studio engine:
 *
 *   comp.js        composition model — tracks, clips, keyframes, undo
 *   compositor.js  WebGPU compositing of media clips into the frame
 *   timeline.js    the zoomable timeline / keyframe panel
 *   audio-fx.js    the Web Audio effect catalogue (reverb, EQ, filters…)
 *   app.js (this)  playback clock + multi-video sync, audio mixing, fx
 *                  chain management, inspector panel, import/export,
 *                  project persistence
 *
 * Render path per frame:
 *   1. active media clips → sync video elements to the comp clock,
 *      upload current frames
 *   2. a media clip carrying its OWN effect stack renders in isolation
 *      first: the clip alone into a private chain's input texture, its
 *      effects run there, and the processed result is what composites —
 *      so those effects touch nothing but that clip (see mediaChains)
 *   3. every media clip composites into the engine input texture with its
 *      animated transform
 *   4. active fx clips (adjustment layers) → the engine layer chain, one
 *      engine layer per effect in each clip's stack, rebuilt only when the
 *      active set changes; every shader param is driven from its keyframe
 *      track each frame
 *   5. fx.render() runs the chain and presents to the canvas
 *
 * Sound runs on its own path: every clip with audio (a video, or an audio
 * clip) gets a Web Audio chain — source → its audio effects → its volume
 * fader → the master gain — rebuilt when its stack changes and re-driven
 * from the same keyframe/driver machinery every frame. The offline
 * exporter rebuilds the identical graph in an OfflineAudioContext with
 * those curves baked as scheduled ramps.
 */

import { SlangFx, loadToolchain, parsePreset, dirnameOf } from './engine/index.js';
import { renameReserved } from './engine/preprocess.js';
import {
  newComp, newTrack, newMediaClip, newAudioClip, newFxClip, clipEnd, evalProp, upsertKey,
  keyNear, activeClips, findClip, ensureDur, removeEmptyTracks, quantize, lastFrame,
  clamp, History, uid, newProp, migrateComp, trackOf, MEDIA_PROPS, hasSource,
  allClipsBottomUp,
  newEffect, effectsOf, findEffect, effectPropKey, parsePropKey, eachClipProp,
  isAudioEffect, visualEffectsOf, audioEffectsOf,
  clipRate, clipReversed, clipLoopSpan, clipLoopPhase, clipPingPong, clipPlayingBackward, srcTime, clipSourceSpan, retimeClip, loopSrc, wrappedSrcTime,
  clipTimeRemap, enableTimeRemap, disableTimeRemap, freezeClipAt, clipSpeedAt, TIME_PROP,
  newTrackClip, resolveOverlaps, SPLAT_PROPS, isSplatClip, DEPTH_PROPS, isDepthClip, reidEffects,
} from './comp.js';
import {
  SPLAT_EXTS, parseSplatFile, uploadScene, SplatRenderer, frameCamera, sceneBounds,
  captureCamera, resolveUp,
  cameraBasis, paintSplatThumb,
} from './splat.js';
import { Compositor, BLEND_MODES } from './compositor.js';
import {
  DRIVER_WAVES, DRIVER_BANDS, DRIVER_FOLLOWS, DRIVER_MODES,
  DRIVER_TRACK_CHANNELS, DRIVER_TRACK_REFS,
  newDriver, applyDriver,
} from './driver.js';
import { analyzeMixAsync, detectBeats, sampleLevel, samplePulse } from './audio-analysis.js';
import { AUDIO_EFFECTS, audioEffectDef, controlTargets } from './audio-fx.js';
import {
  analyzeTrack, DIVISIONS, DEFAULT_DIVISION, GRID_MODES, DEFAULT_MODE, HIT_BANDS, DEFAULT_HIT_MIN,
  gridMode, activeHits, gridSummary, beatClock,
} from './beat-grid.js';
import { EDIT_LENGTHS, DEFAULT_LENGTHS, EDIT_STRATEGIES, DEFAULT_STRATEGY, lengthsInBeats, planBeatEdit } from './beat-edit.js';
import {
  GRADE_PRIMARIES, GRADE_WHEELS, newGrade, isNeutralGrade, resetGradePart, wheelHueColor,
  gradeUniforms, parseCube, lutToStrip,
} from './color-grade.js';
import { responseWidget } from './audio-widgets.js';
import { LAYER_ICONS, clipIcon, shapeIconCanvas } from './icons.js';
import { Muxer as WebMMuxer, ArrayBufferTarget } from './vendor/webm-muxer.mjs';
import { Muxer as MP4Muxer, ArrayBufferTarget as MP4Target } from './vendor/mp4-muxer.mjs';
import { Timeline, fmtTimecode, fmtSpeed, showMenu } from './timeline.js';
import { LOOP_GOOD, seamScore, scoreLoopSeams, blendPlan, blendWeight, loopChannel } from './loop-seams.js';
import { makeShaderEditor, CHEAT_HTML } from './shader-editor.js';
import * as roto from './roto.js';
import * as rotoSam from './roto-sam.js';
import * as depth from './depth.js';
import * as server from './server.js';
import { MotionBlur, shutterTimes } from './motion-blur.js';

const $ = (id) => document.getElementById(id);
const statusEl = $('status');
const canvas = $('preview');
const inspectorEl = $('inspector');
// The sidebar's mode (Inspector | Color) and the colour panel's state —
// declared up here because renderInspector reads them from the first render.
const SIDEBAR_KEY = 'lowkey-studio.sidebar-mode';
const colorPanelEl = $('color-panel');
let sidebarMode = (() => {
  try { return localStorage.getItem(SIDEBAR_KEY) === 'color' ? 'color' : 'inspect'; } catch { return 'inspect'; }
})();
let colorPick = null;        // a track chosen in the colour panel (else: follow focus)
let gradeCompare = false;    // "hold to compare": every track grade reads neutral
const lutBitmaps = new Map();   // lut id -> ImageBitmap | 'loading' | 'error'
const addLayerSearch = $('add-layer-search');
const addLayerList = $('add-layer-list');

const VIDEO_EXTS = /\.(mp4|mov|mkv|webm|avi|m4v)$/i;
const AUDIO_EXTS = /\.(mp3|wav|m4a|aac|ogg|oga|opus|flac|weba|wma|aif|aiff)$/i;
const GIF_EXT = /\.gif$/i;
const PROJECT_KEY = 'lowkey-studio.project.v2';
const DEFAULT_VIDEO_DUR = 4;   // fallback when a video reports no duration

// ?app=1 — running embedded in a host app (the Electron viewer). Hides the
// marketing site chrome; the flag is preserved across the post-import URL
// cleanup so it survives reloads.
const APP_HOST = new URLSearchParams(location.search).get('app') === '1';
if (APP_HOST) document.body.classList.add('app-host');

/** Status line. Pass `frac` (0..1) for a job that takes long enough to
 * want watching — the line grows a fill along its bottom edge. Any plain
 * setStatus afterwards clears it. */
function setStatus(msg, frac = null) {
  statusEl.textContent = msg;
  statusEl.classList.toggle('busy', frac != null);
  if (frac != null) statusEl.style.setProperty('--p', `${(clamp(frac, 0, 1) * 100).toFixed(1)}%`);
}

/* =====================================================================
 * Custom (hand-written) shader plumbing — virtual files served to the
 * engine's readFile under a reserved prefix, one directory per fx clip.
 * =================================================================== */

const CUSTOM_PREFIX = 'custom/';
const virtualFiles = new Map();
let customCounter = 0;

const CUSTOM_PRESET = `shaders = 1
shader0        = custom.slang
filter_linear0 = true
scale_type0    = viewport
scale0         = 1.0
wrap_mode0     = clamp_to_edge
`;

const CUSTOM_BOILERPLATE = `#version 450

// Hand-written slang shader — edit and hit Compile.
//
// Declare a tunable with one line and it appears in the inspector AND
// as a keyframable property lane on the timeline:
//   //@param name "Label" default min max step
//
// Inputs the engine fills in every frame:
//   Source            everything composited below this clip
//   vTexCoord         0..1 UV, (0,0) = top-left
//   params.SourceSize (w, h, 1/w, 1/h) of Source
//   params.OutputSize (w, h, 1/w, 1/h) of this pass
//   params.FrameCount frame counter (uint)
//   params.Time       seconds (comp time)

layout(push_constant) uniform Push
{
    vec4  SourceSize;
    vec4  OutputSize;
    uint  FrameCount;
    float Time;
} params;

//@param amount "Mix" 1.0 0.0 1.0 0.01
//@param wobble "Wobble (px)" 6.0 0.0 64.0 0.5
//@param speed  "Speed" 1.5 0.0 8.0 0.05

layout(std140, set = 0, binding = 0) uniform UBO { mat4 MVP; } global;

#pragma stage vertex
layout(location = 0) in vec4 Position;
layout(location = 1) in vec2 TexCoord;
layout(location = 0) out vec2 vTexCoord;
void main() { gl_Position = global.MVP * Position; vTexCoord = TexCoord; }

#pragma stage fragment
layout(location = 0) in vec2 vTexCoord;
layout(location = 0) out vec4 FragColor;
layout(set = 0, binding = 2) uniform sampler2D Source;

void main()
{
    vec2 uv = vTexCoord;
    uv.x += sin(uv.y * 24.0 + params.Time * speed * 6.2832)
            * wobble * params.SourceSize.z;

    vec3 c = texture(Source, uv).rgb;
    c *= vec3(1.05, 0.95, 1.10);              // playground: make it yours

    vec3 base = texture(Source, vTexCoord).rgb;
    FragColor = vec4(mix(base, c, amount), 1.0);
}
`;

/* ---- saved shaders (localStorage) ---------------------------------- */

const SAVED_KEY = 'lowkey-studio.saved-shaders';

function loadSaved() {
  try { return JSON.parse(localStorage.getItem(SAVED_KEY)) ?? {}; }
  catch { return {}; }
}

function storeSaved(saves) {
  localStorage.setItem(SAVED_KEY, JSON.stringify(saves));
  if (addLayerList.classList.contains('open')) rebuildAddMenu();
}

/* =====================================================================
 * Global state
 * =================================================================== */

let fx = null;
let compositor = null;
let manifest = { categories: [], effects: [] };

let comp = newComp({ width: 1280, height: 720, fps: 30, dur: 12 });
comp._autoSize = true;
let projectName = null;
const history = new History();

const assets = new Map();        // assetId -> asset record
// One engine layer spec per EFFECT (an effect is a clip's stack entry), so
// compiled runtimes and their saved params survive chain rebuilds.
const fxSpecs = new Map();       // effectId -> engine layer spec (persistent)
const paramMetaCache = new Map();// effectId -> [{name, desc, min, max, step, default}]
// Live mask stacks, one per clip, for both kinds: on an fx clip the mask
// gates the clip's whole effect group; on a media clip it cuts the clip's
// alpha. Serialized back onto clip.mask when the project saves.
const clipMasks = new Map();     // clipId -> maskState {opacity, invert, nodes, ...}
// False until loadClipMasks has hydrated the current project, so a save
// racing the restore can't blank out masks it hasn't read yet.
let masksLoaded = false;

let tCur = 0;
let playing = false;
let looping = true;
// Gapless looped preview sound (see syncLoopMix); declared up here because
// pause()/setTime() reach it.
const LOOP_MIX_MAX_SEC = 180;
const loopMix = { key: '', buf: null, building: false, src: null, gain: null, t0: 0, len: 0 };
let clock = { perf: 0, t: 0 };
let timeline = null;

let trimPreviewT = null;   // render-time override while trimming a clip edge

let chainKey = '';
let chainDirty = false;
let chainBuilding = false;
let chainPromise = Promise.resolve();

/* Per-media-clip effect chains. A media clip's own effects must not touch
 * anything else, so they can't live in the shared adjustment chain: each
 * such clip gets a private headless SlangFx over the same device (compiled
 * modules are shared through fx.moduleCache), fed a transparent frame
 * holding that clip alone. */
const mediaChains = new Map();   // clipId -> {fx, key, dirty, building, promise}

let recorder = null;
let exportMode = false;

/* =====================================================================
 * Boot
 * =================================================================== */

async function boot() {
  if (!navigator.gpu) {
    setStatus('WebGPU is not available. Use Chrome/Edge 113+ (or enable WebGPU).');
    return;
  }
  // Shader paths ("shaders/x/y.slangp") resolve against the studio dir.
  const ROOT = new URL('./', location.href);
  const rootUrl = (p) => new URL(p.replace(/^\/+/, ''), ROOT);
  try {
    const toolchain = await loadToolchain();
    // Splat scenes are big storage buffers (48 B a splat + SH): ask for
    // whatever the adapter allows instead of the 128 MB default binding.
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter found');
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    fx = await SlangFx.create({
      device,
      canvas,
      toolchain,
      readFile: async (p) => {
        const clean = p.replace(/^\/+/, '');
        if (virtualFiles.has(clean)) return virtualFiles.get(clean);
        const res = await fetch(rootUrl(p));
        if (!res.ok) throw new Error(`HTTP ${res.status} for ${p}`);
        return res.text();
      },
      readImage: async (p) => {
        const res = await fetch(rootUrl(p));
        if (!res.ok) throw new Error(`HTTP ${res.status} for ${p}`);
        return createImageBitmap(await res.blob());
      },
    });
  } catch (e) {
    setStatus(`init failed: ${e.message}`);
    throw e;
  }
  compositor = new Compositor(fx.device);
  motionBlur = new MotionBlur(fx.device);
  // Media stacked above an adjustment layer is layered onto that layer's
  // output so only effects higher in the stack process it (see
  // compositeFrame). One clip contributes several engine layers, so this
  // fires once, after the last effect in the clip's group.
  fx.onAfterLayer = (encoder, layer) => {
    if (layer.maskGroup && layer.maskGroup.tail !== layer) return;
    const draws = fxOverlays.get(layer.clipId);
    if (!draws?.length) return;
    const view = layer.blendView ?? layer.runtime.finalPass.fboView;
    compositor.composite(encoder, view, comp.width, comp.height, draws, { over: true });
  };

  try {
    manifest = await (await fetch('effects.json')).json();
  } catch {
    manifest = { categories: [], effects: [] };
    setStatus('effects.json missing — run: node web/tools/build-manifest.mjs');
  }

  timeline = new Timeline($('timeline'), timelineHost);
  const launch = await collectLaunchImports();
  if (launch.files.length) {
    // Launched by a host app (e.g. the Lowkey viewer) with media to edit:
    // preserve the previous session, then import into a fresh comp. The
    // import param is stripped (other params survive) so a reload doesn't
    // import a second copy.
    await stashAutosavedProject();
    masksLoaded = true;   // fresh comp — nothing to hydrate
    await importFiles(launch.files, { t: 0 });
    fitDurToContent();
    if (launch.saveBack) {
      comp._saveBack = launch.saveBack;   // persists via the autosave payload
      scheduleSave();
    }
    const params = new URLSearchParams(location.search);
    params.delete('import');
    const qs = params.toString();
    window.history.replaceState(null, '', location.pathname + (qs ? `?${qs}` : ''));
  } else {
    await restoreProject();
  }
  updateSaveBackButton();
  await applyCompSize();
  document.body.classList.add('has-media');
  refreshDropHint();
  timeline.zoomFit();
  timeline.render();
  renderInspector();
  setStatus('ready — import media or add an effect');
  // Once per boot, after the session has settled: free stored media nothing
  // references any more (see sweepStorage).
  setTimeout(sweepStorage, 3000);
  window.fx = fx;                 // console/debug access
  window.comp = () => comp;
  // Console/test handle. Sound especially needs one: a mixdown has no
  // picture to eyeball, so renderCompAudio is the only way to see it.
  // The host app (Electron viewer) calls this when "Open in Studio" is used
  // while this window is already open: the media joins the current project
  // as new tracks at the start of the timeline instead of replacing it.
  window.studioAddLaunchImports = async (entries) => {
    const { files } = await collectLaunchImports(entries);
    if (!files.length) return false;
    pause();
    await importFiles(files, { t: 0, trackIdx: null });
    return true;
  };
  window.studio = {
    timeline, assets, onModelChange,
    importFiles, addAssetAt, setBinOpen, removeAsset,
    renderCompAudio, mixCompAudio, audioEntries, audioChains,
    audioDrive, audioSignal, syncAudioDrive: () => syncAudioDrive(),
    mediaChains, parkedMasks, sweepStorage, projectJSON,
    saveEffectDefaults, clearEffectDefaults, resetEffectToDefaults, addEffectToClip,
    // Roto is network + model driven — the console handle is how tests
    // drive it without clicking through the picker.
    clipMasks, analyzeRotoNode, startRotoEdit, stopRotoEdit,
    makeDepthLayer, analyzeDepthClip, addDepthBlur, depthRenderers, depthAtComp,
    rotoJobState: () => rotoJob,
  };
  requestAnimationFrame(tick);
}

async function applyCompSize() {
  canvas.width = comp.width;
  canvas.height = comp.height;
  // A splat renders at the comp's size, so its "source" is the frame.
  for (const a of assets.values())
    if (a.kind === 'splat' || a.kind === 'depth') { a.w = comp.width; a.h = comp.height; }
  await fx.setSourceSize(comp.width, comp.height);
  chainDirty = true;
  rescaleMasks();
  applyViewSizing();
}

function refreshDropHint() {
  const empty = comp.tracks.every((t) => t.clips.length === 0);
  $('drop-hint').style.display = empty ? '' : 'none';
}

/* =====================================================================
 * Playback clock + per-frame render
 * =================================================================== */

let scrubUntil = 0;   // paused setTime marks a short scrub window

function setTime(t) {
  tCur = clamp(quantize(t, comp.fps), 0, lastFrame(comp));
  if (playing) {
    clock = { perf: performance.now(), t: tCur };
    stopLoopMix();   // restarts from the new position on the next tick
  }
  else scrubUntil = performance.now() + 150;
  timeline?.updatePlayhead();
}

const isScrubbing = () => !playing && performance.now() < scrubUntil;

/** The comp frame index at t — what presets see as FrameCount, so grain,
 * flicker and feedback advance per comp frame (not per display refresh),
 * freeze while paused, and match the export frame for frame. */
const compFrame = (t) => Math.round(t * comp.fps);

/* Idle frames: paused, with nothing happening, the frame can't change — yet
 * every rAF used to re-upload each video frame, recompose masks, run every
 * effect chain and blit, 60–144 times a second. Activity (any input event,
 * a landed seek or frame upload, a finished chain build, media coming
 * ready) keeps full-rate rendering for IDLE_AFTER_MS; past that the
 * pipeline runs at IDLE_FPS only — a keep-alive that also heals any change
 * no hook reports, so a missed source costs at most a quarter second. */
const IDLE_AFTER_MS = 600;
const IDLE_FRAME_MS = 250;
let lastActivity = 0;
let lastIdleFrame = 0;
function noteActivity() { lastActivity = performance.now(); }
for (const ev of ['pointerdown', 'pointermove', 'pointerup', 'wheel', 'keydown', 'keyup', 'input', 'change', 'resize', 'focus'])
  addEventListener(ev, noteActivity, { capture: true, passive: true });

/** True when this tick can skip the pipeline: paused, no interaction in
 * flight, nothing reported recently, and the keep-alive isn't due. */
function idleFrame(now) {
  if (playing || isScrubbing() || trimPreviewT != null || recorder || maskEdit || shapeDraw || splatNav)
    return false;
  if (now - lastActivity < IDLE_AFTER_MS) return false;
  if (now - lastIdleFrame >= IDLE_FRAME_MS) { lastIdleFrame = now; return false; }
  return true;
}

function togglePlay() { playing ? pause() : play(); }

function play() {
  ensureAudio();
  stopRotoEdit();   // picking is a paused-frame interaction
  if (tCur >= lastFrame(comp) - 1e-6) tCur = 0;
  playing = true;
  clock = { perf: performance.now(), t: tCur };
}

function pause() {
  playing = false;
  stopLoopMix();
  tCur = clamp(quantize(tCur, comp.fps), 0, lastFrame(comp));
}

function tick() {
  requestAnimationFrame(tick);
  if (!fx?.inputTexture) return;
  // The offline render loop owns the pipeline; roto analysis owns the media
  // elements' seek position, as does the loop finder's sampling walk (its
  // candidate preview plays normally). Copies' extra decoders aren't theirs
  // to drive, so they hold still rather than play on unsynced.
  if (offlineJob || rotoJob || loopJob?.busy) {
    pauseMediaInstances();
    return;
  }

  if (playing) {
    if (loopMix.src) {
      // Looping on the mix: its audio clock is the master, so picture and
      // sound stay locked however many times the comp wraps.
      tCur = loopMixTime();
      clock = { perf: performance.now(), t: tCur };
    } else {
      tCur = clock.t + (performance.now() - clock.perf) / 1000;
    }
    if (tCur >= comp.dur) {
      if (exportMode) {
        finishExport();
        tCur = lastFrame(comp);
        pause();
      } else if (looping) {
        // Keep the overshoot: dropping it lost up to a display frame per
        // wrap, which piled up as drift against the sound.
        tCur %= comp.dur;
        clock = { perf: performance.now(), t: tCur };
      } else {
        tCur = lastFrame(comp);
        pause();
      }
    }
    syncLoopMix();
  }

  if (idleFrame(performance.now())) return;

  // While a trim handle is being dragged, render the frame at the cut
  // point instead of the playhead (the playhead UI itself stays put).
  // Past the comp's last frame (a comp whose end isn't a whole frame) the
  // picture holds that frame, as the export does: rendering the sliver
  // after a clip that ends mid-frame showed black just before every wrap.
  const t = trimPreviewT ?? (playing ? Math.min(tCur, lastFrame(comp)) : tCur);
  const activeMedia = activeClips(comp, t, 'media');
  const activeAudio = activeClips(comp, t, 'audio');
  syncMedia(t, activeMedia, activeAudio);
  renderSplats(t, activeMedia);   // before anything samples a splat clip's texture
  renderDepths(t, activeMedia);   // …or a depth layer's (after syncMedia: the source frame guides it)
  prepareMotionBlur(t, activeMedia.filter(({ track }) => !track.hidden));
  prepareMasks(t);       // media masks must compose before compositeFrame samples them
  prepareMediaFx(t, activeMedia.filter(({ track }) => !track.hidden));
  compositeFrame(t);
  syncFxChain(t);
  applyParams(t);
  fx.render(null, t, compFrame(t));
  timeline.updatePlayhead();
  updateInspectorLive();
  updateGizmo();
  // Scrubbing while framing a roto subject: refresh the box/matte overlay
  // for the new frame (serialized inside — at most one preview in flight).
  if (rotoEdit && !playing && rotoOverlayT !== tCur) {
    rotoOverlayT = tCur;
    updateRotoOverlay();
  }
}

/* ---- property drivers ------------------------------------------------
 * Oscillator + audio-reactive modulation of any keyframable property
 * (model + math in driver.js). Audio drivers read per-frame band
 * envelopes precomputed by audio-analysis.js from an offline mixdown of
 * EVERY video clip's audio — including muted/hidden tracks, so a muted
 * "beat track" can drive visuals without being audible. The analysis is
 * keyed on the clips' audio arrangement and recomputed in the background
 * when it drifts; until it lands, audio drivers read 0. */

const DRIVE_SR = 22050;   // analysis-only sample rate (bands top out ~11 kHz)

const audioDrive = {
  key: '',           // arrangement fingerprint the current data was built for
  data: null,        // { fps, frames, bands } from analyzeMix
  beats: new Map(),  // `${band}|${sensitivity}` -> ascending beat times
  progress: null,    // { text, frac } while an analysis is running
};
let audioDriveJob = null;

/* Decoding and filtering a full song is seconds of work, and it is the one
 * thing standing between attaching an audio driver and seeing it move — so
 * it reports where it has got to, in the status line and in every open
 * driver panel. */
function setAudioDriveProgress(text, frac) {
  audioDrive.progress = text ? { text, frac } : null;
  if (text) setStatus(text, frac);
  refreshDriverHints();
}

/** The line under an audio driver's controls: what the analysis is doing
 * right now, or what this driver is listening to once it is done. */
function driverHintText() {
  if (audioDrive.progress) return audioDrive.progress.text;
  if (audioDrive.data) return 'audio drivers hear every video track — muted “beat tracks” too';
  return compHasAudioDrivers() && audioEntries(true).length
    ? 'analyzing audio…'
    : 'no video clips with audio in the comp — this driver reads 0';
}

/* Panels are built once and left open while the analysis runs behind them,
 * so the hint is refreshed in place rather than re-rendered. */
function refreshDriverHints() {
  for (const el of document.querySelectorAll('.drv-hint')) el.textContent = driverHintText();
}

/** Clips whose audio participates in the mix — video clips and audio
 * clips alike. Drivers analyze all of them; the audible export path
 * excludes muted tracks, independently of visual visibility. */
function audioEntries(includeMuted) {
  const out = [];
  for (const track of comp.tracks) {
    if (!includeMuted && track.muted) continue;
    for (const clip of track.clips) {
      if (!hasSource(clip) || clip.start >= comp.dur) continue;
      const asset = assets.get(clip.assetId);
      if (asset?.ready && (asset.kind === 'video' || asset.kind === 'audio'))
        out.push({ clip, asset });
    }
  }
  return out;
}

function audioDriveKey() { return audioMixKey(true); }

/** Fingerprint of everything that shapes the comp's audio mix (muted
 * tracks included or not). */
function audioMixKey(includeMuted) {
  const parts = [comp.dur, comp.fps];
  for (const { clip, asset } of audioEntries(includeMuted)) {
    const vol = clip.props.volume;
    const remap = clipTimeRemap(clip);
    parts.push(asset.id, clip.start, clip.dur, clip.in, clipRate(clip),
      clipReversed(clip) ? 'rev' : 'fwd', clipLoopSpan(clip), clip.loopMode, clipLoopPhase(clip),
      remap ? JSON.stringify({ v: remap.v, anim: remap.anim, keys: remap.keys }) : '',
      vol ? JSON.stringify({ v: vol.v, anim: vol.anim, keys: vol.keys }) : '',
      // Effects colour the mix the analysis hears, so they belong in its
      // fingerprint: adding a reverb has to re-derive the envelopes.
      JSON.stringify(audioEffectsOf(clip).map((e) =>
        [e.audioId, e.enabled !== false, e.params])));
  }
  return parts.join('|');
}

function compHasAudioDrivers() {
  let found = false;
  for (const track of comp.tracks)
    for (const clip of track.clips)
      eachClipProp(clip, (p) => {
        if (p?.driver?.enabled && p.driver.source === 'audio') found = true;
      });
  return found;
}

/** (Re)build the band envelopes when any audio driver needs them and the
 * comp's audio arrangement changed. Fire-and-forget from edits; awaited
 * by the offline renderer so exports never race the analysis. */
function syncAudioDrive() {
  if (!compHasAudioDrivers()) return audioDriveJob;
  const key = audioDriveKey();
  if (key === audioDrive.key) return audioDriveJob;
  audioDrive.key = key;   // claim first so concurrent calls dedupe
  /* Report only while this job is still the current one — a newer edit
   * owns the readout the moment it claims the key. */
  const report = (text, frac) => {
    if (audioDrive.key === key) setAudioDriveProgress(text, frac);
  };
  report('analyzing audio for drivers…', 0);
  audioDriveJob = (async () => {
    // Analysis mixes with BASE values (evalProp, not drivenEval): a driver
    // on Volume — or on a filter cutoff — must not feed back into its own
    // input signal.
    const mix = await mixCompAudio(DRIVE_SR, audioEntries(true), 1, {
      driven: false,
      // Decoding is the first third of the wait and the only part that
      // can name what it is chewing on.
      onStage: (s) => report(s.phase === 'decode'
        ? `analyzing audio — decoding ${s.name} (${s.done + 1}/${s.total})`
        : 'analyzing audio — mixing tracks…', s.phase === 'decode' ? 0.3 * (s.done / s.total) : 0.35),
    });
    if (audioDrive.key !== key) return;   // superseded by a newer edit
    audioDrive.data = mix
      ? await analyzeMixAsync(mix.getChannelData(0), DRIVE_SR, comp.fps, {
        onProgress: ({ frac }) => report(`analyzing audio — ${Math.round(frac * 100)}%`, 0.4 + 0.6 * frac),
        yieldTo: nextTask,
      })
      : null;
    if (audioDrive.key !== key) return;
    audioDrive.beats.clear();
    setAudioDriveProgress(null);
    setStatus(mix ? 'audio analysis ready — drivers are live'
      : 'no audio in the comp — audio drivers read 0');
  })().catch((e) => {
    if (audioDrive.key === key) {
      setAudioDriveProgress(null);
      // Release the claim: a failed run left its key in place, so every
      // later sync saw "already analyzed" and the drivers stayed on stale
      // data until some unrelated audio edit changed the key.
      audioDrive.key = '';
    }
    console.warn('slangfx: audio analysis failed:', e);
  });
  return audioDriveJob;
}

/** Resolve an audio driver to 0..1 at COMP time t. */
function audioSignal(d, t) {
  const data = audioDrive.data;
  if (!data) return 0;
  const env = data.bands[d.band] ?? data.bands.level;
  if (d.follow === 'beat') {
    const sens = +d.sensitivity || 1.5;
    const key = `${d.band}|${sens.toFixed(2)}`;
    let beats = audioDrive.beats.get(key);
    if (!beats) {
      beats = detectBeats(env, data.fps, sens);
      audioDrive.beats.set(key, beats);
    }
    return samplePulse(beats, t, +d.decay || 0.35);
  }
  return sampleLevel(env, data.fps, t, d.release == null ? 0.25 : +d.release || 0);
}

/** Resolve a 'track' driver: a channel of a tracker null's BAKED keyframes
 * at COMP time t, in that channel's own units (px / ° / %). Reads
 * evalProp — base keys only, never the tracker's own driver — so a chain
 * of references can never recurse. 'delta' subtracts the track's first
 * value, turning the channel into pure motion for 'add' mode; 'abs' is
 * the raw value, for pinning a layer onto the object with 'replace'.
 * Unresolvable (deleted tracker, wrong kind) reads 0, like audio. */
function trackSignal(d, t) {
  const clip = d.trackClipId ? findClip(comp, d.trackClipId)?.clip : null;
  if (!clip || clip.kind !== 'track') return 0;
  const prop = clip.props[d.channel === 'scale' ? 'scaleX' : d.channel] ?? clip.props.x;
  const v = evalProp(prop, t - clip.start);
  return d.trackRef === 'delta' ? v - evalProp(prop, 0) : v;
}

/** evalProp + the prop's driver (if enabled). tc is clip-relative (the
 * oscillator time base), tComp absolute (the audio/tracker timeline). */
function drivenEval(prop, tc, tComp) {
  const base = evalProp(prop, tc);
  const d = prop?.driver;
  if (!d?.enabled) return base;
  return applyDriver(base, d, tc,
    (drv) => audioSignal(drv, tComp), (drv) => trackSignal(drv, tComp));
}

/* ---- media sync ---------------------------------------------------- */

/* ---- media slots ----------------------------------------------------
 * A clip plays through a SLOT: a media element plus (for video) the
 * texture its frames land in. The asset itself is the first slot. When
 * several clips of one file are live at once — a blurred copy over the
 * original, a masked copy, an audio-only copy on a hidden track — each
 * further clip gets an instance of its own (element, texture, audio
 * source), so every layer keeps its own time, frames, mute and audio
 * chain instead of fighting over one element. */

const clipSlots = new Map();   // clipId -> slot it played through this frame
const slotOwners = new Map();  // assetId -> clip on the asset's own element

/** Two clips showing the same source frames now and a frame on — a copy
 * stacked in step with its original (blurred over it, masked over it). */
function sameFrames(a, b, t) {
  const tol = 0.25 / comp.fps;
  return Math.abs(srcTime(a, t) - srcTime(b, t)) < tol
    && Math.abs(srcTime(a, t + 1 / comp.fps) - srcTime(b, t + 1 / comp.fps)) < tol;
}

/** Hand each live clip of a timed asset a slot. The asset's own element
 * stays with the clip that already has it, so a copy starting mid-play
 * never steals it (and its decode position) from the original. */
function assignMediaSlots(entries) {
  clipSlots.clear();
  slotOwners.clear();
  const live = new Map();   // assetId -> clipIds live this frame
  for (const { clip } of entries) {
    const asset = assets.get(clip.assetId);
    if (!asset?.ready) continue;
    if (asset.kind === 'gif' ? !asset.frames?.length
      : (!asset.el || (asset.kind !== 'video' && asset.kind !== 'audio'))) continue;
    if (!live.has(asset.id)) live.set(asset.id, []);
    live.get(asset.id).push(clip.id);
  }
  for (const [assetId, clipIds] of live) {
    const asset = assets.get(assetId);
    if (!clipIds.includes(asset._ownerClip)) asset._ownerClip = clipIds[0];
    slotOwners.set(assetId, entries.find((e) => e.clip.id === asset._ownerClip).clip);
    for (const id of clipIds)
      clipSlots.set(id, id === asset._ownerClip ? asset : mediaInstance(asset, id));
  }
}

/** The extra slot for one clip of an asset (built on first use). */
function mediaInstance(asset, clipId) {
  asset.instances ??= new Map();
  let inst = asset.instances.get(clipId);
  if (!inst && asset.kind === 'gif') {
    // A decoded frame strip has no element — a copy just needs its own
    // texture and frame index.
    inst = { name: asset.name, w: asset.w, h: asset.h, _frameIdx: -1 };
    inst.texture = fx.device.createTexture({
      label: `asset ${asset.name} (clip ${clipId})`,
      size: [asset.w, asset.h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    inst.view = inst.texture.createView();
    asset.instances.set(clipId, inst);
    return inst;
  }
  if (!inst) {
    const el = document.createElement(asset.kind === 'audio' ? 'audio' : 'video');
    el.playsInline = true;
    // A retimed clip shifts pitch, as the export mix does (its
    // AudioBufferSourceNode.playbackRate can't preserve it).
    el.preservesPitch = false;
    el.preload = 'auto';
    el.loop = true;
    el.crossOrigin = 'anonymous';
    el.src = asset.url;
    $('media-pool').appendChild(el);
    applyAudioPrefsTo(el);
    inst = { name: asset.name, el, w: asset.w, h: asset.h, audioNode: null };
    if (asset.kind === 'video') {
      inst.texture = fx.device.createTexture({
        label: `asset ${asset.name} (clip ${clipId})`,
        size: [asset.w, asset.h],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      inst.view = inst.texture.createView();
      // Until its own decode lands, show the asset's current frame rather
      // than a blank texture.
      if (asset.el.readyState >= 2) uploadVideoFrame(inst, asset.el);
    }
    asset.instances.set(clipId, inst);
  }
  if (audioCtx && !inst.audioNode) {
    try {
      inst.audioNode = audioCtx.createMediaElementSource(inst.el);
    } catch (e) {
      console.warn('slangfx: could not attach audio for', asset.name, e);
    }
  }
  return inst;
}

function disposeMediaInstance(inst) {
  if (inst.el) {
    inst.el.pause();
    inst.el.removeAttribute('src');
    inst.el.load();
    inst.el.remove();
  }
  try { inst.audioNode?.disconnect(); } catch {}
  inst.texture?.destroy();
}

/** Drop instances whose clip is gone. */
function gcMediaInstances() {
  for (const asset of assets.values())
    for (const [clipId, inst] of asset.instances ?? [])
      if (findClip(comp, clipId)?.clip?.assetId !== asset.id) {
        disposeMediaInstance(inst);
        asset.instances.delete(clipId);
      }
}

function pauseMediaInstances() {
  for (const asset of assets.values())
    for (const inst of asset.instances?.values() ?? [])
      if (inst.el && !inst.el.paused) inst.el.pause();
}

/** The slot a clip draws from: its instance while it shares the file with
 * another live clip, else the asset. */
function clipSlot(clip, asset) {
  return clipSlots.get(clip.id) ?? asset;
}

function syncMedia(t, activeMedia, activeAudio = []) {
  const entries = [...activeMedia, ...activeAudio];
  assignMediaSlots(entries);
  const used = new Set();
  for (const { track, clip } of entries) {
    const asset = assets.get(clip.assetId);
    if (!asset?.ready) continue;
    if (asset.kind === 'gif') {
      syncGifFrame(asset, clip, t, clipSlot(clip, asset));
      continue;
    }
    if (asset.kind !== 'video' && asset.kind !== 'audio') continue;
    // A timed asset always builds its element before it reports ready, but
    // this runs every frame: one missing element must not become a storm
    // of exceptions that takes the whole render loop down.
    const slot = clipSlots.get(clip.id);
    if (!slot) continue;
    if (slot !== asset && asset.kind === 'video' && sameFrames(clip, slotOwners.get(asset.id), t)) {
      // In step with the clip on the asset's own element: draw that
      // element's frames — exact (two free-running decoders drift apart
      // within the drift tolerance, which ghosts a copy stacked on its
      // original) and one decode cheaper. The instance carries only sound.
      clipSlots.set(clip.id, asset);
      if (track.muted) continue;
    }
    used.add(slot);
    syncMediaElement(asset, slot, track, clip, t);
  }
  for (const asset of assets.values()) {
    if ((asset.kind === 'video' || asset.kind === 'audio')
      && asset.ready && !used.has(asset) && asset.el && !asset.el.paused)
      asset.el.pause();
    for (const inst of asset.instances?.values() ?? [])
      if (inst.el && !used.has(inst) && !inst.el.paused) inst.el.pause();
  }
}

/** Sync one slot's element to its clip. Only the asset's own slot has a
 * scrub proxy; an instance seeks its full-res element. */
function syncMediaElement(asset, slot, track, clip, t) {
  const el = slot.el;
  // An instance standing in only for sound (its clip draws the asset's
  // frames) has nothing to upload.
  const frames = asset.kind === 'video' && clipSlots.get(clip.id) === slot;
  // Audio: master prefs × track mute × the clip's animated Volume. With
  // the Web Audio mixer up, level and effects live in the clip's chain
  // and the element runs wide open; without it, fall back to the
  // element's own volume (no effects, but still audible).
  el.muted = !!audioState.muted || !!track.muted || !!loopMix.src;
  const clipVol = clip.props.volume
    ? clamp(drivenEval(clip.props.volume, t - clip.start, t) / 100, 0, 1) : 1;
  const chain = slot.audioNode ? audioChainFor(clip) : null;
  if (chain) {
    el.volume = 1;
    routeAssetToChain(slot, chain);
    applyAudioChain(chain, clip, t, clipVol);
  } else {
    el.volume = clamp((audioState.volume ?? 1) * clipVol, 0, 1);
  }
  // Source time, wrapped so clips longer than their source loop.
  const src = srcTime(clip, t);
  const len = asset.duration ?? 0;
  const desired = loopSrc(src, len, clipPlayingBackward(clip, t));
  // A retimed clip plays its element fast or slow; the drift correction
  // below then keeps it locked to the comp clock. Browsers accept
  // 0.0625–16 and throw outside it, so the rate is clamped. Under a
  // time remap the speed is the curve's slope over the coming frame,
  // so a ramp re-paces the element as it goes.
  const speed = clipSpeedAt(clip, t, 1 / comp.fps);
  const rate = clamp(speed, 0.0625, 16);
  if (el.playbackRate !== rate) el.playbackRate = rate;
  // No browser plays media backwards: while the transport runs, a
  // reversed clip stays paused and chases the comp clock with seeks,
  // exactly like scrubbing (its audio is silent in the preview — the
  // export mix plays a reversed buffer and is the real thing). A
  // freeze frame or a crawl below the rate floor can't free-run either
  // and is chased the same way.
  const rev = speed < 0.0625;
  let proxyScrub = false;
  if (playing && !rev) {
    if (el.paused) {
      el.currentTime = desired;
      el.play().catch(() => {});
    } else {
      // Drift correction, measured around the loop seam.
      let drift = Math.abs(el.currentTime - desired);
      if (len > 0.02) drift = Math.min(drift, len - drift);
      if (drift > 0.15) el.currentTime = desired;
    }
  } else if (asset.kind === 'audio') {
    // Nothing to show for sound: park the element on the scrub position
    // so hitting play starts from the right sample. (A reversed clip
    // lands here while playing too — parked, not chased: seeking an
    // audio element every tick buys nothing audible.)
    if (!el.paused) el.pause();
    if (!playing && Math.abs(el.currentTime - desired) > 0.5 / comp.fps)
      el.currentTime = desired;
  } else {
    if (!el.paused) el.pause();
    if (!slot._seekedHook) {
      slot._seekedHook = true;
      // Upload the moment a seek lands (the per-tick poll below can be a
      // frame late) and clear the latest-wins target.
      el.addEventListener('seeked', () => {
        slot._seekTarget = null;
        // (an instance's clip is fixed; the asset's own slot changes hands)
        if (asset.ready && el.readyState >= 2
          && (slot === asset || clipSlots.get(clip.id) === slot)) uploadVideoFrame(slot);
      });
    }
    // Reversed playback chases the same way a scrub does — and wants
    // the proxy for the same reason: full-res long-GOP seeks can't keep
    // frame pace.
    const chasing = isScrubbing() || (playing && rev);
    const proxyOk = chasing && proxiesEnabled && slot === asset;
    if (proxyOk) ensureScrubProxy(asset);
    if (proxyOk && asset.proxyEl?.readyState >= 2) {
      // Scrub against the all-intra proxy — its seeks land in
      // milliseconds. The full-res element stays put; once the scrub
      // settles the branch below re-seeks it and its 'seeked' upload
      // sharpens the frame.
      proxyScrub = true;
      scrubProxyTo(asset, desired);
    } else if (Math.abs(el.currentTime - desired) > 0.5 / comp.fps) {
      // Latest-wins: while scrubbing, retargeting mid-seek cancels the
      // stale seek instead of queueing behind it.
      const tgt = slot._seekTarget;
      if ((chasing || !el.seeking) && (tgt == null || Math.abs(tgt - desired) > 0.5 / comp.fps)) {
        slot._seekTarget = desired;
        el.currentTime = desired;
      }
    }
  }
  // Paused on the frame already in the texture: nothing to upload.
  if (frames && !proxyScrub && el.readyState >= 2
      && (playing || el.seeking || slot._uploadedAt !== el.currentTime))
    uploadVideoFrame(slot);
}

/* A GIF is a pre-decoded frame strip, not a <video>: pick the loop frame
 * for the clip's local time, upload only when it changes. */
function syncGifFrame(asset, clip, t, slot = asset) {
  const src = srcTime(clip, t);
  const len = asset.duration || 1;
  const local = loopSrc(src, len, clipPlayingBackward(clip, t));
  let idx = asset.frames.findIndex((f) => local < f.start + f.dur);
  if (idx < 0) idx = asset.frames.length - 1;
  if (idx !== slot._frameIdx) {
    slot._frameIdx = idx;
    fx.device.queue.copyExternalImageToTexture(
      { source: asset.frames[idx].bitmap }, { texture: slot.texture }, [asset.w, asset.h]);
    noteActivity();
  }
}

/* Firefox's WebGPU rejects HTMLVideoElement as a copyExternalImageToTexture
 * source (TypeError; only bitmaps/canvases are accepted), so after the first
 * rejection all video uploads reroute through a 2D scratch canvas. */
let videoNeedsCanvasHop = false;

function uploadVideoFrame(asset, sourceEl = asset.el, scale = false) {
  noteActivity();   // a new picture is in: render it (see idleFrame)
  // What's in the texture now: a paused element at the same time needn't
  // upload again. A proxy (or other source) frame is never "current".
  asset._uploadedAt = sourceEl === asset.el ? sourceEl.currentTime : null;
  if (!videoNeedsCanvasHop && !scale) {
    try {
      fx.device.queue.copyExternalImageToTexture(
        { source: sourceEl }, { texture: asset.texture }, [asset.w, asset.h]);
      return;
    } catch (e) {
      if (!(e instanceof TypeError)) return;   // frame not ready
      videoNeedsCanvasHop = true;
    }
  }
  // Canvas hop: Firefox video uploads, and proxy frames that need scaling
  // up to the asset's full-res texture.
  const c = (asset.scratch ??= new OffscreenCanvas(asset.w, asset.h));
  const ctx2d = (asset.scratchCtx ??= c.getContext('2d'));
  ctx2d.drawImage(sourceEl, 0, 0, asset.w, asset.h);
  try {
    fx.device.queue.copyExternalImageToTexture(
      { source: c }, { texture: asset.texture }, [asset.w, asset.h]);
  } catch { /* frame not ready */ }
}

/* ---- scrub proxies ---------------------------------------------------
 * Seeking long-GOP video decodes forward from the previous keyframe —
 * often dozens of frames — so full-res scrubbing lags. Each video gets a
 * low-res ALL-INTRA VP8 proxy (every frame a keyframe → seeks land in
 * milliseconds), built once with WebCodecs at ~3x real time and cached in
 * IndexedDB. While the playhead scrubs, the proxy feeds the asset texture;
 * when it settles, the full-res seek sharpens the frame. */

const PROXY_H = 720;
const proxyKey = (asset) => `proxy:${PROXY_H}:${asset.id}`;   // height-versioned
const PROXIES_KEY = 'lowkey-studio.scrub-proxies';
let proxiesEnabled = localStorage.getItem(PROXIES_KEY) !== '0';
let proxyQueue = Promise.resolve();   // builds run one at a time

function setProxiesEnabled(on) {
  proxiesEnabled = on;
  try { localStorage.setItem(PROXIES_KEY, on ? '1' : '0'); } catch {}
  setStatus(on
    ? 'scrub proxies on — fast scrubbing, full-res sharpens on release'
    : 'scrub proxies off — scrubbing shows full-res frames directly');
}

function ensureScrubProxy(asset) {
  if (asset.kind !== 'video' || !asset.ready || asset.proxyState) return;
  if ((asset.duration ?? 0) < 1) { asset.proxyState = 'unavailable'; return; }
  if (typeof VideoEncoder === 'undefined'
      || !('requestVideoFrameCallback' in HTMLVideoElement.prototype)) {
    asset.proxyState = 'unavailable';
    return;
  }
  if (document.hidden) return;   // rVFC stalls hidden — retry on a later scrub
  asset.proxyState = 'building';
  proxyQueue = proxyQueue.then(async () => {
    try {
      let blob = await idbGet(proxyKey(asset)).catch(() => null);
      if (!blob) {
        blob = await transcodeScrubProxy(asset);
        idbSet(proxyKey(asset), blob).catch(() => {});
      }
      attachScrubProxy(asset, blob);
    } catch (e) {
      console.warn(`slangfx: scrub proxy failed for '${asset.name}':`, e);
      asset.proxyState = 'unavailable';
    }
  });
}

function attachScrubProxy(asset, blob) {
  const el = document.createElement('video');
  el.muted = true;
  el.preload = 'auto';
  el.src = URL.createObjectURL(blob);
  el.addEventListener('seeked', () => {
    // `playing` covers reversed-clip playback — the only thing that seeks
    // the proxy while the transport runs.
    if (asset.ready && el.readyState >= 2 && (isScrubbing() || playing))
      uploadVideoFrame(asset, el, true);
  });
  $('media-pool').appendChild(el);
  asset.proxyEl = el;
  asset.proxyState = 'ready';
}

function scrubProxyTo(asset, desired) {
  const p = asset.proxyEl;
  const d = Math.min(desired, Number.isFinite(p.duration) ? p.duration : desired);
  if (asset._proxyTarget != null && Math.abs(asset._proxyTarget - d) < 1e-3) return;
  asset._proxyTarget = d;
  p.currentTime = d;   // all-intra: retargeting mid-seek is nearly free
}

async function transcodeScrubProxy(asset) {
  const src = document.createElement('video');
  src.muted = true;
  src.preload = 'auto';
  src.src = asset.url;
  await new Promise((res, rej) => {
    const timer = setTimeout(() => rej(new Error('metadata timeout')), 12_000);
    src.onloadedmetadata = () => { clearTimeout(timer); res(); };
    src.onerror = () => { clearTimeout(timer); rej(new Error('open failed')); };
  });
  const scale = Math.min(1, PROXY_H / src.videoHeight);
  const w = Math.max(2, Math.round((src.videoWidth * scale) / 2) * 2);
  const h = Math.max(2, Math.round((src.videoHeight * scale) / 2) * 2);
  const muxer = new WebMMuxer({
    target: new ArrayBufferTarget(),
    video: { codec: 'V_VP8', width: w, height: h },
  });
  let encError = null;
  const enc = new VideoEncoder({
    // A muxer throw here would otherwise surface as an uncaught error and
    // leave the build to the watchdog.
    output: (chunk, meta) => { try { muxer.addVideoChunk(chunk, meta); } catch (e) { encError = e; } },
    error: (e) => { encError = e; },
  });
  enc.configure({ codec: 'vp8', width: w, height: h, bitrate: 8_000_000, latencyMode: 'realtime' });
  const cnv = new OffscreenCanvas(w, h);
  const c2 = cnv.getContext('2d');
  // Frame 0 explicitly: the first rVFC can land well into the file (a busy
  // main thread drops frames at 3× speed), and WebM's first chunk must be
  // at timestamp 0 — the muxer rejected anything else, failing the proxy.
  if (src.readyState < 2) {
    await new Promise((res, rej) => {
      const timer = setTimeout(() => rej(new Error('first frame timeout')), 12_000);
      src.addEventListener('loadeddata', () => { clearTimeout(timer); res(); }, { once: true });
    });
  }
  c2.drawImage(src, 0, 0, w, h);
  const first = new VideoFrame(cnv, { timestamp: 0 });
  enc.encode(first, { keyFrame: true });
  first.close();
  let last = 0;
  await new Promise((res, rej) => {
    // Watchdog so a wedged decode (or a window hidden mid-build, which
    // stops rVFC) can't hang the proxy queue forever.
    let watchdog = setTimeout(() => rej(new Error('transcode stalled')), 20_000);
    const kick = () => {
      clearTimeout(watchdog);
      watchdog = setTimeout(() => rej(new Error('transcode stalled')), 20_000);
    };
    const pump = (_now, meta) => {
      if (encError) return rej(encError);
      kick();
      if (meta.mediaTime > last + 1e-4 && enc.encodeQueueSize < 12) {
        last = meta.mediaTime;
        c2.drawImage(src, 0, 0, w, h);
        const frame = new VideoFrame(cnv, { timestamp: Math.round(meta.mediaTime * 1e6) });
        enc.encode(frame, { keyFrame: true });   // all-intra
        frame.close();
      }
      if (!src.ended) src.requestVideoFrameCallback(pump);
    };
    src.onended = () => { clearTimeout(watchdog); res(); };
    src.onerror = () => { clearTimeout(watchdog); rej(new Error('decode error')); };
    src.requestVideoFrameCallback(pump);
    src.playbackRate = 3;   // dropped frames just thin the proxy slightly
    src.play().catch(rej);
  }).finally(() => {
    src.pause();
    src.removeAttribute('src');
    src.load();
    src.remove();
  });
  if (encError) throw encError;
  await enc.flush();
  enc.close();
  muxer.finalize();
  return new Blob([muxer.target.buffer], { type: 'video/webm' });
}

/** The clip's raw draw: its source texture under its animated transform.
 * This is the geometric truth (gizmo, bounds, matte sources, and the
 * isolate pass that feeds the clip's own effects all want it). */
function drawForClip(clip, t) {
  const asset = assets.get(clip.assetId);
  if (!asset?.ready) return null;
  const tc = t - clip.start;
  const mm = mediaMaskTargets.get(clip.id);
  const maskState = clipMasks.get(clip.id);
  // A stack whose nodes are all inactive (e.g. a roto node before its
  // analysis exists) must not cut the clip — an empty compose is black,
  // which would blank the whole clip rather than leave it alone.
  const masked = mm?.view
    && maskState?.nodes?.some((n) => n.enabled !== false && n.active !== false);
  // A splat clip shows its own camera's render, not a shared asset texture;
  // a copy of a file playing alongside another shows its own instance's.
  let view = clipSlot(clip, asset).view;
  if (asset.kind === 'splat') {
    view = splatRenderers.get(clip.id)?.view;
    if (!view) return null;
  }
  // A depth layer shows its own render (see renderDepths); none = no picture.
  if (asset.kind === 'depth') {
    const r = depthRenderers.get(clip.id);
    if (!r?.active) return null;
    view = r.compView;
  }
  return {
    clipId: clip.id,
    view,
    w: asset.w,
    h: asset.h,
    x: drivenEval(clip.props.x, tc, t),
    y: drivenEval(clip.props.y, tc, t),
    // Negative scale mirrors the media on that axis.
    scaleX: drivenEval(clip.props.scaleX, tc, t) / 100,
    scaleY: drivenEval(clip.props.scaleY, tc, t) / 100,
    rot: drivenEval(clip.props.rot, tc, t),
    opacity: clamp(drivenEval(clip.props.opacity, tc, t) / 100, 0, 1),
    blend: clip.blend ?? 'normal',
    maskView: masked ? mm.view : null,
    maskOpacity: masked ? maskState.opacity ?? 1 : 0,
    maskInvert: masked ? !!maskState.invert : false,
  };
}

/** What actually composites for a media clip: the raw draw, or — when the
 * clip carries its own effect stack — the stack's output as a full-frame
 * quad (the transform already happened in the isolate pass), still wearing
 * the clip's opacity, blend mode and mask. */
function compositeDrawForClip(clip, t) {
  const d = drawForClip(clip, t);
  if (!d) return null;
  const processed = mediaFxViews.get(clip.id);
  if (!processed) return motionDraw(clip, d);
  return {
    ...d,
    clipId: `${clip.id}:fxout`,
    view: processed.view,
    covView: processed.covView,
    // The isolate composited the clip over transparent black, so the
    // chain's colour is premultiplied; the compositor undoes that against
    // the matte's coverage rather than multiplying by it a second time.
    premultiplied: true,
    w: comp.width, h: comp.height,
    x: comp.width / 2, y: comp.height / 2,
    scaleX: 1, scaleY: 1, rot: 0,
  };
}

/* Axis-aligned bounding box of every visible media clip's transformed
 * quad at comp time t, or null when nothing is on screen. */
/** AABB of one clip's transformed quad at comp time t, or null. */
function clipBounds(clip, t) {
  const d = drawForClip(clip, t);
  if (!d) return null;
  const hw = (d.w * Math.abs(d.scaleX)) / 2;
  const hh = (d.h * Math.abs(d.scaleY)) / 2;
  const r = (d.rot * Math.PI) / 180;
  const c = Math.cos(r), s = Math.sin(r);
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [px, py] of [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]) {
    const x = d.x + px * c - py * s;
    const y = d.y + px * s + py * c;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { minX, minY, maxX, maxY };
}

function contentBounds(t) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const { track, clip } of activeClips(comp, t, 'media')) {
    if (track.hidden) continue;
    const b = clipBounds(clip, t);
    if (!b) continue;
    minX = Math.min(minX, b.minX); maxX = Math.max(maxX, b.maxX);
    minY = Math.min(minY, b.minY); maxY = Math.max(maxY, b.maxY);
  }
  return minX === Infinity ? null : { minX, minY, maxX, maxY };
}

/** Resize the comp to a bounding box and slide every clip so the box
 * lands centred in the new frame. The inverse of "fit in frame": instead
 * of moving the layer to suit the comp, the comp is cut to suit it. */
async function fitCompToBounds(b, label) {
  const bw = Math.max(1, b.maxX - b.minX);
  const bh = Math.max(1, b.maxY - b.minY);
  const W = clamp(2 * Math.round(bw / 2), 16, 7680);
  const H = clamp(2 * Math.round(bh / 2), 16, 4320);
  const dx = (W - bw) / 2 - b.minX;
  const dy = (H - bh) / 2 - b.minY;
  history.record(comp, () => {
    for (const track of comp.tracks)
      for (const c of track.clips) {
        if (c.kind !== 'media') continue;
        addToProp(c.props.x, dx);
        addToProp(c.props.y, dy);
      }
    comp.width = W;
    comp.height = H;
    comp._autoSize = false;
  });
  await applyCompSize();
  setTime(tCur);
  onModelChange({ structural: true });
  setStatus(`comp fit to ${label}: ${W}×${H}`);
}

/* Layer-true rendering: walking the stack bottom → top, media below the
 * first effect goes into the chain input; media sitting ABOVE an effect
 * is composited onto that effect's output (via fx.onAfterLayer), so only
 * effects higher in the stack see it. An effect therefore affects exactly
 * the tracks beneath it — the After Effects adjustment-layer rule. */
let fxOverlays = new Map();   // fx clipId -> media draws layered above it

function compositeFrame(t) {
  const base = [];
  fxOverlays = new Map();
  let curFx = null;           // nearest effect below the media being placed
  for (const { track, clip } of activeClips(comp, t)) {
    // Tracker nulls never composite — they only carry a transform.
    if (track.hidden || clip.kind === 'audio' || clip.kind === 'track') continue;
    if (clip.kind === 'fx') {
      // Broken / still-compiling effects are skipped by the engine, so
      // media above them merges down to the previous working adjustment
      // layer. An empty (or wholly failed) stack is not a barrier.
      if (clip.enabled !== false && clipHasLiveLayers(clip.id)) curFx = clip.id;
      continue;
    }
    const d = compositeDrawForClip(clip, t);
    if (!d) continue;
    if (curFx) {
      if (!fxOverlays.has(curFx)) fxOverlays.set(curFx, []);
      fxOverlays.get(curFx).push(d);
    } else {
      base.push(d);
    }
  }
  const encoder = fx.device.createCommandEncoder();
  // Transparent base: the composite's alpha is true COVERAGE (an opaque
  // clear would blend every pixel to a=1 and destroy it). On screen nothing
  // changes — the canvas blit ignores alpha over an opaque surface — but
  // the PNG screenshot reads this alpha to keep roto/key cuts transparent.
  compositor.composite(encoder, fx.inputView, comp.width, comp.height, base,
    { transparent: true });
  fx.device.queue.submit([encoder.finish()]);
}

/* ---- fx chain -------------------------------------------------------
 * An engine layer is one EFFECT. The layers a clip contributes carry that
 * clip's id as their engine `groupId`, which is what makes the engine treat
 * the stack as a single masked group (see SlangFx.rebuild). */

function specFor(clip, effect) {
  let spec = fxSpecs.get(effect.id);
  // A media chain can still be tearing down when a moved effect starts
  // rendering on its new owner (also on undo). Never let the two engines
  // share a mutable runtime pointer or the old clip's mask resources.
  if (spec && spec.clipId !== clip.id) {
    spec.runtime?.destroy();
    spec.runtime = null;
    spec = {
      clipId: clip.id, groupId: clip.id, effectId: effect.id, enabled: true,
      path: spec.path, dir: spec.dir, textureOverrides: spec.textureOverrides,
      runtime: null, savedParams: null, error: null, lastCompileError: spec.lastCompileError,
    };
    fxSpecs.set(effect.id, spec);
  }
  if (!spec) {
    spec = {
      clipId: clip.id, effectId: effect.id, groupId: clip.id,
      enabled: true, runtime: null, error: null, savedParams: null, label: effect.name,
    };
    if (effect.fxKind === 'custom') {
      const dir = `${CUSTOM_PREFIX}${customCounter++}/`;
      virtualFiles.set(dir + 'custom.slangp', CUSTOM_PRESET);
      virtualFiles.set(dir + 'custom.slang', effect.source ?? CUSTOM_BOILERPLATE);
      spec.dir = dir;
      spec.path = dir + 'custom.slangp';
    } else {
      spec.path = effect.path;
    }
    fxSpecs.set(effect.id, spec);
    restoreSpecExtras(clip, effect, spec);
  }
  spec.label = effect.name;
  return spec;
}

/** Rehydrate an effect's persisted overlay textures onto a fresh spec.
 * (Masks belong to the clip and load in loadClipMasks.) */
async function restoreSpecExtras(clip, effect, spec) {
  let dirty = false;
  for (const [name, o] of Object.entries(effect.overlay ?? {})) {
    if (o.kind === 'text' && o.state?.text) {
      (spec.textureOverrides ??= {})[name] = renderTitleCanvas(o.state);
      dirty = true;
    } else if (o.kind === 'image' && o.dataURL) {
      const img = new Image();
      await new Promise((res) => { img.onload = res; img.onerror = res; img.src = o.dataURL; });
      if (img.width) {
        (spec.textureOverrides ??= {})[name] = await createImageBitmap(img);
        dirty = true;
      }
    }
  }
  if (dirty) markChainDirty(clip.id);
}

/** Enabled VISUAL effects of a clip, in application order — i.e. the ones
 * that become engine layers. Audio effects share the same stack but never
 * reach the GPU (see audioChainFor). */
function liveEffects(clip) {
  return visualEffectsOf(clip).filter((e) => e.enabled !== false);
}

/* ---- track colour grade ------------------------------------------------
 * A track's grade (`track.grade`, color-grade.js) is applied to every media
 * clip on it as the FIRST layer of the clip's own chain: footage is
 * corrected before any creative effect sees it, and a clip dragged onto a
 * graded track is graded without anyone touching it. The grade is colour
 * only, so it never joins the coverage (matte) chain — a clip with nothing
 * but a grade keeps its plain silhouette. A neutral or switched-off grade
 * isn't in the chain at all, so an ungraded track costs nothing. */

const GRADE_PRESET = 'shaders/color/grade/grade.slangp';

/** The grade a track applies, or null when it would change nothing. */
function trackGrade(track) {
  const g = track?.grade;
  return g && g.enabled !== false && !isNeutralGrade(g) ? g : null;
}

/** The synthetic effect entry a graded track puts first in a clip's chain. */
function gradeEntry(clip) {
  if (clip.kind !== 'media') return null;
  return trackGrade(trackOf(comp, clip))
    ? { id: `grade:${clip.id}`, name: 'Track grade', fxKind: 'preset', path: GRADE_PRESET, grade: true }
    : null;
}

/** The layers a media clip's private chain runs: the track grade, then
 * the clip's own enabled visual effects. */
function chainEffects(clip) {
  const ge = gradeEntry(clip);
  const own = liveEffects(clip);
  return ge ? [ge, ...own] : own;
}

/* LUT textures, decoded once from the project's strip PNGs (comp.luts).
 * A chain is built with the LUT only once its bitmap exists; stackKey
 * includes that readiness, so the chain rebuilds the moment it lands.
 * (The cache, `lutBitmaps`, is declared at the top of the file.) */
function lutBitmap(id) {
  if (!id) return null;
  const have = lutBitmaps.get(id);
  if (have && typeof have === 'object') return have;
  if (have) return null;
  const entry = comp.luts?.[id];
  if (!entry?.dataURL) return null;
  lutBitmaps.set(id, 'loading');
  fetch(entry.dataURL)
    .then((r) => r.blob())
    // Exact texel values: no colour management, no premultiply.
    .then((b) => createImageBitmap(b, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }))
    .then((bmp) => { lutBitmaps.set(id, bmp); noteActivity(); })
    .catch((e) => { lutBitmaps.set(id, 'error'); console.warn('slangfx: LUT decode failed:', e); });
  return null;
}

/** Enabled audio effects of a clip, in signal-chain order. */
function liveAudioEffects(clip) {
  return audioEffectsOf(clip).filter((e) => e.enabled !== false);
}

/** Layer specs for one clip's stack. The FIRST spec carries the clip's mask
 * — the engine builds the group mask on the head and blends at the tail. */
function specsForStack(clip) {
  const effects = liveEffects(clip);
  const mask = clipMasks.get(clip.id) ?? null;
  return effects.map((effect, i) => {
    const spec = specFor(clip, effect);
    spec.maskState = i === 0 ? mask : null;
    return spec;
  });
}

function activeFxEntries(t) {
  return activeClips(comp, t, 'fx')
    .filter(({ track, clip }) => !track.hidden && clip.enabled !== false);
}

/** Identity of the built chain: which effects, in which order, under which
 * clip. Changing any of it forces a rebuild. */
function stackKey(clip) {
  const grade = (e) => {
    const id = trackGrade(trackOf(comp, clip))?.lut?.id;
    return `grade~${id && lutBitmap(id) ? id : 'nolut'}`;
  };
  const effects = clip.kind === 'media' ? chainEffects(clip) : liveEffects(clip);
  return `${clip.id}[${effects.map((e) => (e.grade ? grade(e) : e.id)).join(',')}]`;
}

function syncFxChain(t) {
  if (chainBuilding) return chainPromise;
  const entries = activeFxEntries(t);
  const key = entries.map((e) => stackKey(e.clip)).join('|');
  if (key === chainKey && !chainDirty) return chainPromise;
  chainKey = key;
  chainDirty = false;
  chainBuilding = true;
  fx.layers = entries.flatMap(({ clip }) => specsForStack(clip));
  chainPromise = fx.rebuild()
    .catch((e) => console.error('slangfx: chain rebuild failed:', e))
    .finally(() => { chainBuilding = false; noteActivity(); });
  return chainPromise;
}

/** Mark the chain that owns `clipId` for rebuild (the shared adjustment
 * chain, or that media clip's private one). Omit the id to dirty all. */
function markChainDirty(clipId = null) {
  if (clipId == null) {
    chainDirty = true;
    for (const entry of mediaChains.values()) entry.dirty = true;
    return;
  }
  const entry = mediaChains.get(clipId);
  if (entry) entry.dirty = true;
  else chainDirty = true;
}

/* ---- per-media effect chains ---------------------------------------- */

/** The chain for a media clip's own effects, created on first use. Returns
 * null until the (async) engine is ready, so callers fall back to the raw
 * clip for that frame. */
function newChain() {
  return SlangFx.create({
    device: fx.device,
    toolchain: fx.toolchain,
    readFile: fx.readFile,
    readImage: fx.readImage,
    moduleCache: fx.moduleCache,   // compile each shader once per device
  }).then(async (chain) => {
    await chain.setSourceSize(comp.width, comp.height);
    return chain;
  });
}

/** The chains for a media clip's own effects, created on first use. Returns
 * null until the (async) engine is ready, so callers fall back to the raw
 * clip for that frame.
 *
 * Two chains, same preset stack: `fx` carries the colour, `matte` carries
 * the coverage. They're separate engines rather than two passes through one
 * because a preset's feedback/history buffers must not interleave colour
 * and matte frames. See prepareMediaFx for why the matte exists at all. */
function mediaChainFor(clip) {
  let entry = mediaChains.get(clip.id);
  if (!entry) {
    entry = { fx: null, matte: null, key: '', dirty: true, building: true, promise: null };
    mediaChains.set(clip.id, entry);
    entry.promise = Promise.all([newChain(), newChain()]).then(([colour, matte]) => {
      entry.fx = colour;
      entry.matte = matte;
    }).catch((e) => {
      console.error('slangfx: media chain create failed:', e);
    }).finally(() => { entry.building = false; noteActivity(); });
  }
  return entry.fx && entry.matte ? entry : null;
}

function destroyMediaChain(clipId) {
  const entry = mediaChains.get(clipId);
  if (!entry) return;
  mediaChains.delete(clipId);
  mediaFxViews.delete(clipId);
  Promise.resolve(entry.promise).finally(() => {
    // destroy() frees each layer's runtime and nulls the spec's pointer, so
    // a spec that outlives the chain can't hand out a destroyed runtime.
    // (The pointers used to be nulled FIRST, so destroy() found nothing to
    // free and every torn-down chain leaked its runtimes.)
    entry.fx?.destroy();
    entry.matte?.destroy();
    compositor.release(`${clipId}:iso`);
    compositor.release(`${clipId}:matte`);
    compositor.release(`${clipId}:fxout`);
  });
}

/** Resize every private chain with the comp (see applyCompSize). Forcing
 * `key` empty makes the next sync re-lay the stack over the new textures. */
function resizeMediaChains() {
  for (const entry of mediaChains.values()) {
    if (!entry.fx) continue;
    entry.key = '';
    entry.building = true;
    entry.promise = Promise.all([
      entry.fx.setSourceSize(comp.width, comp.height),
      entry.matte?.setSourceSize(comp.width, comp.height),
    ])
      .catch((e) => console.error('slangfx: media chain resize failed:', e))
      .finally(() => { entry.building = false; });
  }
}

/** Release compositor uniforms keyed by clips that no longer exist (keys are
 * `<clipId>` or `<clipId>:<role>`). */
function gcCompositorItems() {
  const live = new Set();
  for (const track of comp.tracks) for (const clip of track.clips) live.add(clip.id);
  for (const key of [...compositor.items.keys()])
    if (!live.has(String(key).split(':')[0])) compositor.release(key);
}

/** Drop chains for clips that were deleted or lost their effects. */
function gcMediaChains() {
  for (const clipId of [...mediaChains.keys()]) {
    const clip = findClip(comp, clipId)?.clip;
    if (!clip || clip.kind !== 'media' || !chainEffects(clip).length)
      destroyMediaChain(clipId);
  }
}

/** Release per-effect runtime state (compiled layer, param metadata,
 * editor draft) for effects that no longer exist in the comp. Nulling
 * `runtime` is what makes this safe mid-frame: the engine skips layers
 * without one, so a stale chain built before the edit renders nothing for
 * the removed effect instead of sampling freed textures. */
function gcEffectState() {
  const live = new Set();
  for (const track of comp.tracks)
    for (const clip of track.clips) {
      for (const effect of effectsOf(clip)) live.add(effect.id);
      if (clip.kind === 'media' && trackGrade(track)) live.add(`grade:${clip.id}`);
    }
  for (const [id, spec] of fxSpecs) {
    if (live.has(id)) continue;
    spec.runtime?.destroy();
    spec.runtime = null;
    fxSpecs.delete(id);
  }
  for (const id of [...paramMetaCache.keys()]) if (!live.has(id)) paramMetaCache.delete(id);
  for (const id of [...editorDrafts.keys()]) if (!live.has(id)) editorDrafts.delete(id);
  for (const id of [...openEffects]) if (!live.has(id)) openEffects.delete(id);
}

function syncMediaChain(clip, entry) {
  if (entry.building) return entry.promise;
  const key = stackKey(clip);
  if (key === entry.key && !entry.dirty) return entry.promise;
  entry.key = key;
  entry.dirty = false;
  entry.building = true;
  // No group mask here: a media clip's mask cuts its alpha at composite
  // time (green screen), which already covers the effected result.
  const effects = chainEffects(clip);
  entry.fx.layers = effects.map((effect) => {
    const spec = specFor(clip, effect);
    spec.maskState = null;
    if (effect.grade) {
      // The track grade: its LUT (if loaded) replaces the identity strip.
      spec.grade = true;
      const bmp = lutBitmap(trackGrade(trackOf(comp, clip))?.lut?.id);
      spec.textureOverrides = bmp ? { LUT: bmp } : null;
    }
    return spec;
  });
  // The matte chain runs the same presets over its own runtimes. Distinct
  // spec objects: the engine writes layer.runtime into them, and the two
  // chains must not fight over that pointer. The grade is colour only and
  // can't move coverage, so it stays out of the matte.
  entry.matte.layers = effects.filter((effect) => !effect.grade).map((effect) => ({
    ...specFor(clip, effect), maskState: null, runtime: null, textureOverrides: null,
  }));
  entry.promise = Promise.all([entry.fx.rebuild(), entry.matte.rebuild()])
    .catch((e) => console.error('slangfx: media chain rebuild failed:', e))
    .finally(() => { entry.building = false; noteActivity(); });
  return entry.promise;
}

/**
 * Render every effected media clip in isolation. For each: composite the
 * clip alone (its transform, full opacity, no mask, transparent
 * background) into its chain's input, run the stack, and remember the
 * processed view for compositeFrame.
 *
 * Coverage is the subtle part. A slang preset is written for an opaque
 * framebuffer and signs off with `FragColor = vec4(rgb, 1.0)`, so the
 * alpha coming out of a chain says nothing about where the effect
 * actually landed. Guessing costs us either way: assume the clip's
 * original silhouette and an effect can never grow (a blur has nothing
 * to soften into); trust the shader's alpha and every effect covers the
 * whole comp.
 *
 * So we don't guess. The same stack runs a second time over a white
 * silhouette, and whatever it does to those pixels is what it did to the
 * coverage — a blur blurs it, a warp warps it, a colour grade leaves it
 * alone. That output is the matte, and it costs one extra chain run per
 * effected media clip.
 */
const mediaFxViews = new Map();   // clipId -> {view, covView}

function prepareMediaFx(t, activeMedia) {
  mediaFxViews.clear();
  for (const { clip } of activeMedia) {
    if (!chainEffects(clip).length) continue;
    const entry = mediaChainFor(clip);
    if (!entry) continue;
    const d = drawForClip(clip, t);
    if (!d) continue;
    syncMediaChain(clip, entry);
    const chain = entry.fx;
    const matte = entry.matte;
    if (!chain.inputView || !matte.inputView) continue;

    const encoder = fx.device.createCommandEncoder();
    // ':iso' / ':matte' key their own compositor items so these draws
    // don't fight the clip's on-screen draw over one uniform buffer.
    const iso = {
      ...motionDraw(clip, d), opacity: 1, blend: 'normal',
      maskView: null, covView: null,
    };
    compositor.composite(encoder, chain.inputView, comp.width, comp.height,
      [{ ...iso, clipId: `${clip.id}:iso` }], { transparent: true });
    compositor.composite(encoder, matte.inputView, comp.width, comp.height,
      [{ ...iso, clipId: `${clip.id}:matte`, matte: true }], { transparent: true });
    fx.device.queue.submit([encoder.finish()]);

    applyParamsFor(chain, t);
    chain.render(null, t, compFrame(t));
    applyParamsFor(matte, t, /* isMatte */ true);
    matte.render(null, t, compFrame(t));

    const view = chain.finalView;
    if (view === chain.inputView) continue;   // nothing built yet
    mediaFxViews.set(clip.id, {
      view,
      covView: matte.finalView,   // where the effect actually reached
    });
  }
}

function applyParamsFor(engine, t, isMatte = false) {
  for (const layer of engine.layers) {
    const rt = layer.runtime;
    if (!rt) continue;
    const hit = findClip(comp, layer.clipId);
    if (layer.grade) {
      // The track grade reads its track's numbers, not effect params. The
      // LUT mix only counts when this runtime actually has the LUT bound.
      const g = hit && !gradeCompare ? trackGrade(hit.track) : null;
      const u = gradeUniforms(g ?? newGrade(), !!rt.textureOverrides?.LUT);
      for (const meta of rt.paramMeta) rt.paramValues.set(meta.name, u[meta.name] ?? meta.default);
      continue;
    }
    const effect = hit && findEffect(hit.clip, layer.effectId);
    if (!effect) continue;
    const tc = t - hit.clip.start;
    for (const meta of rt.paramMeta) {
      const prop = effect.params?.[meta.name];
      let v = prop ? drivenEval(prop, tc, t) : meta.default;
      // The matte chain measures where pixels went, not what colour they
      // became: params a shader declares `#pragma matte_ignore` (invert,
      // tint, dim — anything purely colorimetric) are forced off so they
      // can't punch holes in the white coverage silhouette.
      if (isMatte && meta.matteIgnore) v = 0;
      // Angle params wrap (720° is two turns, not "stuck at max"); the
      // rest clamp to the range the shader declares.
      if (meta.max > meta.min) {
        const span = meta.max - meta.min;
        v = span >= 180 && ANGLE_PARAM_RE.test(`${meta.name} ${meta.desc ?? ''}`)
          ? meta.min + (((v - meta.min) % span) + span) % span
          : clamp(v, meta.min, meta.max);
      }
      rt.paramValues.set(meta.name, v);
    }
  }
}

function applyParams(t) {
  applyParamsFor(fx, t);
}

/** True when a clip currently contributes at least one working layer. */
function clipHasLiveLayers(clipId) {
  return fx.layers.some((l) => l.clipId === clipId && l.runtime);
}

/** Shader parameter metadata for one effect without needing an active
 * chain — parses the preset and compiles its modules (cached), so
 * custom-shader compile errors also surface here. */
async function ensureParamMeta(clip, effect) {
  const cached = paramMetaCache.get(effect.id);
  if (cached) return cached === 'loading' ? null : cached;
  paramMetaCache.set(effect.id, 'loading');
  const spec = specFor(clip, effect);
  try {
    const text = await fx.readFile(spec.path);
    const preset = parsePreset(text, dirnameOf(spec.path));
    const seen = new Map();
    for (const pass of preset.passes) {
      const mod = await fx.compileModule(pass.path);
      for (const p of mod.params) if (!seen.has(p.name)) seen.set(p.name, { ...p });
    }
    for (const ov of preset.params) {
      const m = seen.get(renameReserved(ov.name));
      if (m) m.default = ov.value;
    }
    const metas = [...seen.values()];
    paramMetaCache.set(effect.id, metas);
    spec.lastCompileError = null;
    timeline.render();
    renderInspector();
    return metas;
  } catch (e) {
    paramMetaCache.delete(effect.id);
    spec.lastCompileError = String(e.message ?? e);
    renderInspector();
    throw e;
  }
}

/* =====================================================================
 * Property editing policy (shared by timeline + inspector)
 * =================================================================== */

function mediaPropDefs() {
  const W = comp.width, H = comp.height;
  return [
    { key: 'x', label: 'Position X', min: -W, max: 2 * W, step: 1, unit: 'px', def: W / 2 },
    { key: 'y', label: 'Position Y', min: -H, max: 2 * H, step: 1, unit: 'px', def: H / 2 },
    { key: 'scaleX', label: 'Scale X', min: -400, max: 400, step: 0.1, unit: '%', def: 100 },
    { key: 'scaleY', label: 'Scale Y', min: -400, max: 400, step: 0.1, unit: '%', def: 100 },
    { key: 'rot', label: 'Rotation', min: -180, max: 180, step: 0.1, unit: '°', def: 0, cyclic: true },
    { key: 'opacity', label: 'Opacity', min: 0, max: 100, step: 0.1, unit: '%', def: 100 },
    { key: 'volume', label: 'Volume', min: 0, max: 100, step: 0.1, unit: '%', def: 100 },
  ];
}

/** An audio clip's only intrinsic property (everything else it can do is
 * an audio effect). */
function audioClipPropDefs() {
  return [{ key: 'volume', label: 'Volume', min: 0, max: 100, step: 0.1, unit: '%', def: 100 }];
}

/**
 * Shader authors prefix parameter descriptions with the preset's own name
 * ("Exposure: mix", "MotionTrails: response curve") because in RetroArch
 * every parameter of every pass lands in one flat list. Here they're
 * already inside that effect's card, so the prefix is dead weight — and
 * it's the part that pushes the actual name out of a narrow panel.
 *
 * Only strips when something readable is left: "Saturation" on the
 * saturation effect keeps its name, and "Exposure (stops)" keeps its,
 * since "(stops)" alone says nothing.
 */
const ANGLE_PARAM_RE = /\b(angle|rotation|rotate|rot|hue|spin|twist|heading|bearing)\b/i;

function trimParamLabel(label, effectName) {
  const words = String(effectName || '').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  let rest = String(label).trim();
  for (const w of words) {
    const m = rest.match(new RegExp(`^${w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}[\\s:_-]*`, 'i'));
    if (!m) break;
    const next = rest.slice(m[0].length);
    // Keep going only while the remainder still reads as a name.
    if (!/^[a-z0-9]/i.test(next)) break;
    rest = next;
  }
  if (rest === String(label).trim()) return label;
  return rest.charAt(0).toUpperCase() + rest.slice(1);
}

/** Parameter defs for one effect, keyed in the clip-wide namespace. Returns
 * [] (and kicks off the compile) while the metadata is still loading. */
function effectPropDefs(clip, effect) {
  // Audio effects declare their parameters up front — nothing to compile,
  // so they're never in the "loading" state a shader can be.
  if (isAudioEffect(effect)) {
    const def = audioEffectDef(effect.audioId);
    return (def?.params ?? []).map((p) => ({
      key: effectPropKey(effect.id, p.name),
      effectId: effect.id,
      effectName: effect.name,
      label: p.label,
      min: p.min,
      max: p.max,
      step: p.step,
      unit: p.unit,
      def: p.def,
      // Frequencies and times get a logarithmic slider; the value itself
      // is unchanged, only the travel that reaches it.
      scale: p.scale ?? null,
    }));
  }
  const metas = paramMetaCache.get(effect.id);
  if (!metas || metas === 'loading') {
    if (!metas) ensureParamMeta(clip, effect).catch(() => {});
    return [];
  }
  return metas.map((m) => {
    const full = m.desc || m.name;
    return {
      // An angle-like parameter that spans degrees wraps like Rotation.
      cyclic: ANGLE_PARAM_RE.test(`${m.name} ${full}`) && m.max - m.min >= 180,
      key: effectPropKey(effect.id, m.name),
      effectId: effect.id,
      effectName: effect.name,
      label: trimParamLabel(full, effect.name),
      fullLabel: full,
      min: m.min,
      max: m.max,
      step: m.step || 0.001,
      unit: '',
      def: m.default,
    };
  });
}

/** Every editable property of a clip: its transform (media) followed by the
 * parameters of each effect in its stack, in stack order. */
/** The time-remap row: its value is a source time, so the slider spans
 * the file (and any key already pointing past it) in frame steps.
 * Not drivable — the curve is the one thing that must stay exact. */
function timePropDef(clip) {
  const asset = assets.get(clip.assetId);
  const prop = clipTimeRemap(clip);
  let max = asset?.duration ?? 0;
  if (prop) for (const k of prop.keys) max = Math.max(max, k.v);
  max = Math.max(max, prop?.v ?? 0, 1);
  return {
    key: TIME_PROP, label: 'Time Remap', min: 0, max, step: 1 / comp.fps,
    unit: 's', def: 0, noDriver: true,
  };
}

function propDefs(clip) {
  const defs = [];
  // The time curve leads: it decides which source frame the rest see.
  if (clipTimeRemap(clip)) defs.push(timePropDef(clip));
  if (clip.kind === 'media') {
    // Volume only makes sense (and sound) for video assets.
    const video = assets.get(clip.assetId)?.kind === 'video';
    for (const d of mediaPropDefs()) if (video || d.key !== 'volume') defs.push(d);
    if (isSplatClip(clip)) defs.push(...splatPropDefs(clip));
    if (isDepthClip(clip)) defs.push(...depthPropDefs(clip));
  } else if (clip.kind === 'track') {
    // A null has no picture: no opacity, no volume — just the transform.
    defs.push(...mediaPropDefs().filter((d) => d.key !== 'opacity' && d.key !== 'volume'));
  } else if (clip.kind === 'audio') {
    defs.push(...audioClipPropDefs());
  }
  for (const effect of effectsOf(clip)) defs.push(...effectPropDefs(clip, effect));
  return defs;
}

function defFor(clip, key) {
  return propDefs(clip).find((d) => d.key === key) ?? { def: 0, min: 0, max: 0, step: 0.001 };
}

function getProp(clip, key) {
  const { effectId, name } = parsePropKey(key);
  if (!effectId) return clip.props?.[name] ?? null;
  return findEffect(clip, effectId)?.params?.[name] ?? null;
}

function getOrCreateProp(clip, key) {
  const { effectId, name } = parsePropKey(key);
  if (!effectId) return clip.props[name];
  const effect = findEffect(clip, effectId);
  if (!effect) return null;
  return ((effect.params ??= {})[name] ??= newProp(defFor(clip, key).def));
}

function relTime(clip) {
  return clamp(quantize(tCur - clip.start, comp.fps), 0, clip.dur);
}

function valueAt(clip, key) {
  const prop = getProp(clip, key);
  return prop ? evalProp(prop, tCur - clip.start) : defFor(clip, key).def;
}

/** Set a property value at the playhead: writes a keyframe when the
 * property is animated, otherwise the static value. `tRel` pins the
 * keyframe time — slider drags pass their drag-start time so a moving
 * playhead doesn't spray a key per input event. */
function setPropValueLive(clip, key, v, tRel = null) {
  const prop = getOrCreateProp(clip, key);
  if (!prop) return;
  if (prop.anim) upsertKey(prop, tRel ?? relTime(clip), v);
  else prop.v = v;
}

function setPropValue(clip, key, v) {
  history.record(comp, () => setPropValueLive(clip, key, v));
  onModelChange({ structural: false, propKey: key });
}

function toggleAnim(clip, key) {
  history.record(comp, () => {
    const prop = getOrCreateProp(clip, key);
    if (!prop) return;
    if (prop.anim) {
      prop.v = evalProp(prop, tCur - clip.start);   // freeze at current value
      prop.keys = [];
      prop.anim = false;
    } else {
      upsertKey(prop, relTime(clip), prop.v);
    }
  });
  onModelChange({ structural: false });
}

function toggleKey(clip, key) {
  history.record(comp, () => {
    const prop = getOrCreateProp(clip, key);
    if (!prop) return;
    const t = relTime(clip);
    const eps = 0.5 / comp.fps;
    const existing = keyNear(prop, t, eps);
    if (existing && prop.anim) {
      prop.keys.splice(prop.keys.indexOf(existing), 1);
      if (prop.keys.length === 0) prop.anim = false;
    } else {
      upsertKey(prop, t, evalProp(prop, tCur - clip.start));
    }
  });
  onModelChange({ structural: false });
}

/** Every property of `clips` back to its default — transform (scale to the
 * fit-to-frame size the layer had when it was placed), a splat's camera to
 * its opening view, effect parameters to the shader's own defaults — with
 * keyframes and drivers cleared. One undo step for the lot. */
function resetClipProps(clips) {
  const list = clips.filter(Boolean);
  if (!list.length) return;
  history.record(comp, () => {
    for (const clip of list) {
      const fresh = (p, v) => {
        if (!p) return;
        p.v = v;
        p.anim = false;
        p.keys = [];
        delete p.driver;
      };
      const asset = hasSource(clip) ? assets.get(clip.assetId) : null;
      for (const d of propDefs(clip)) {
        if (parsePropKey(d.key).effectId) continue;   // effects below
        fresh(clip.props?.[d.key], d.def);
      }
      if (clip.kind === 'media' && asset?.w && asset.kind !== 'splat'
          && (asset.w !== comp.width || asset.h !== comp.height) && !isShapeClip(clip)) {
        const fit = Math.round(Math.min(comp.width / asset.w, comp.height / asset.h) * 10000) / 100;
        clip.props.scaleX.v = fit;
        clip.props.scaleY.v = fit;
      }
      if (isSplatClip(clip) && asset?.scene) {
        const cam = splatHomeCamera(asset, clip.splat.upAxis);
        for (const k of SPLAT_CAM_KEYS) clip.props[k].v = cam[CAM_FIELD[k]];
        clip.splat.orbitDist = cam.dist;
      }
      if (clip.kind === 'media') clip.blend = 'normal';
      // Back to each effect's defaults: the user's saved ones where set;
      // otherwise dropping a param's PropTrack IS its default (params are
      // created on touch from the shader's or audio effect's own value).
      for (const eff of effectsOf(clip)) eff.params = defaultParams(eff);
    }
  });
  for (const clip of list) markChainDirty(clip.id);
  onModelChange({ structural: false });
  setStatus(list.length > 1 ? `reset ${list.length} clips to their defaults` : `reset ${list[0].name} to its defaults`);
}

/* ---- model change fan-out ------------------------------------------ */

/** `propKey` marks the change as one property's value — a slider let go of,
 * a number typed in. Those can't restructure the panel, so the inspector
 * updates that row in place rather than rebuilding: a rebuild costs the
 * scroll position and the keyboard focus of whatever the user is in the
 * middle of adjusting. */
function onModelChange({ structural = false, transient = false, propKey = null } = {}) {
  ensureDur(comp);
  // No blanket markChainDirty(): it rebuilt EVERY effect chain on every
  // edit — every drag tick included — and a rebuild drops the runtimes
  // before the async rebuild lands, so effects blinked off mid-drag.
  // Chains re-sync by stack identity (syncFxChain / syncMediaChain compare
  // stackKey every frame: effect added, removed, reordered, toggled, or an
  // fx clip moved), parameters are live uniforms, and the in-place changes a
  // key can't see (overlays, shader source, mask structure, comp size,
  // undo/redo) mark their chain explicitly.
  if (transient) return;
  // One lane, one clip at a time: anything the edit pushed onto another
  // clip (retime, stretch, import…) moves to its own track. Clips the user
  // is acting on (selected) hold their place.
  const spilled = resolveOverlaps(comp, timeline.selClips);
  if (spilled) setStatus(`${spilled} clip${spilled > 1 ? 's' : ''} moved to new tracks to avoid overlapping`);
  removeEmptyTracks(comp);   // e.g. the last clip was dragged off a track
  gcEffectState();           // deleted effects release their compiled state
  gcMediaChains();           // clips that lost their effects release theirs
  gcAudioChains();           // …and their audio graphs
  gcMediaInstances();        // …and copies of a file their extra decoders
  gcSplatRenderers();        // deleted splat clips release their sort buffers
  gcDepthRenderers();        // …and depth layers their targets
  gcMotionBlur();            // …and clips that turned motion blur off, its targets
  gcClipMasks();             // deleted clips park their masks (GPU freed); undone ones return
  gcCompositorItems();       // …and release their compositor uniforms
  reconcileShapeAssets();    // duplicated/split shape clips get their own asset
  reconcileDepthAssets();    // …and so do depth layers
  syncAudioDrive();          // no-op unless audio drivers exist + audio changed
  if (comp.grid && !findClip(comp, comp.grid.clipId)) delete comp.grid;   // snap track deleted
  refreshDropHint();
  timeline.render();
  if (propKey) syncInspProp(propKey);
  else renderInspector();
  renderMediaBin();          // clip counts on the cards track the model
  scheduleSave();
}

function appUndo() {
  // Mid-gesture the gesture still mutates the current comp and commits when
  // it ends; undoing under it would replace the comp it's editing and let
  // its commit wipe the redo stack.
  if (history.open) { setStatus('finish the current drag first'); return; }
  const prev = history.undo(comp);
  if (prev) { comp = prev; afterModelReplace('undo'); }
  else setStatus('nothing to undo');
}

function appRedo() {
  if (history.open) { setStatus('finish the current drag first'); return; }
  const next = history.redo(comp);
  if (next) { comp = next; afterModelReplace('redo'); }
  else setStatus('nothing to redo');
}

function afterModelReplace(what) {
  rehydrateMissingAssets();   // undoing "remove media" brings its clips back
  // Undo/redo can move, retime or re-volume audio like any edit: the
  // driver envelopes follow (they used to stay on the pre-undo mix, so a
  // slid-then-undone track left audio-reactive effects out of sync).
  syncAudioDrive();
  stopMaskEdit();
  stopRotoEdit();
  syncCustomSources();
  reconcileShapeAssets();   // undo/redo may restore stale shape settings
  reconcileDepthAssets();
  gcEffectState();
  gcMediaChains();
  gcAudioChains();
  gcMediaInstances();
  gcSplatRenderers();
  gcDepthRenderers();
  gcMotionBlur();
  gcClipMasks();
  gcCompositorItems();
  chainKey = '';
  markChainDirty();
  tCur = clamp(tCur, 0, lastFrame(comp));
  // The restored state may carry a different comp size than the canvas.
  if (canvas.width !== comp.width || canvas.height !== comp.height)
    applyCompSize();
  refreshDropHint();
  timeline.render();
  renderInspector();
  renderMediaBin();
  scheduleSave();
  setStatus(what);
}

/** After undo/redo the clip's source text may differ from the virtual
 * file that the engine compiles — resync + invalidate. */
function syncCustomSources() {
  for (const track of comp.tracks)
    for (const clip of track.clips)
      for (const effect of effectsOf(clip)) {
        if (effect.fxKind !== 'custom') continue;
        const spec = fxSpecs.get(effect.id);
        if (!spec) continue;
        const cur = virtualFiles.get(spec.dir + 'custom.slang');
        if (cur !== effect.source) {
          virtualFiles.set(spec.dir + 'custom.slang', effect.source);
          fx.invalidateModules(spec.dir);
          paramMetaCache.delete(effect.id);
          markChainDirty(clip.id);
        }
      }
}

/* =====================================================================
 * Timeline host interface
 * =================================================================== */

const timelineHost = {
  comp: () => comp,
  time: () => tCur,
  setTime,
  playing: () => playing,
  togglePlay,
  cloneClipState: cloneClipMask,
  looping: () => looping,
  toggleLoop: () => { looping = !looping; },
  history,
  assetOf: (id) => assets.get(id) ?? null,
  propList: (clip) => propDefs(clip),
  getProp,
  valueAt,
  setPropValue,
  toggleAnim,
  toggleKey,
  onModelChange,
  onSelect: () => { focusIsFallback = false; pickedTitle = null; colorPick = null; renderInspector(); },
  trackGraded: (track) => !!trackGrade(track),
  openColor: (trackIdx) => { colorPick = comp.tracks[trackIdx] ?? null; setSidebarMode('color'); },
  isFallbackSelection: () => focusIsFallback,
  addMediaAt: (files, t, trackIdx) => importFiles(files, { t, trackIdx }),
  addAssetAt: (assetId, t, trackIdx) => addAssetAt(assetId, t, trackIdx),
  setTrimPreview: (t) => {
    trimPreviewT = t;
    const badge = $('trim-badge');
    if (badge) badge.hidden = t == null;
  },
  status: setStatus,
  retime: (clips) => openRetimeDialog(clips),
  timeRemap: (clip, what) => timeRemapAction(clip, what),
  resetProps: (clips) => resetClipProps(clips),
  findLoop: (clip) => openLoopFinder(clip),
  makeDepthLayer: (clip) => makeDepthLayer(clip),
  setSnapTrack: (clip) => setSnapTrack(clip),
  clearSnapTrack,
  beatEdit: (opts) => beatEditAction(opts),
  undo: appUndo,
  redo: appRedo,
  addLayerMenu: (anchor) => showAddLayerMenu(anchor),
};

/* =====================================================================
 * Media import + assets
 * =================================================================== */

/** Decode every frame of an animated GIF up front (WebCodecs
 * ImageDecoder — Chromium-only, which WebGPU already requires).
 * Returns { frames: [{bitmap, start, dur}], dur } in seconds. */
async function decodeGifFrames(file) {
  const dec = new ImageDecoder({ data: await file.arrayBuffer(), type: 'image/gif' });
  await dec.tracks.ready;
  const count = dec.tracks.selectedTrack.frameCount;
  const frames = [];
  let t = 0;
  for (let i = 0; i < count; i++) {
    const { image } = await dec.decode({ frameIndex: i });
    // VideoFrame.duration is µs; renderers clamp near-zero GIF delays.
    const dur = Math.max((image.duration || 100_000) / 1e6, 0.02);
    frames.push({ bitmap: await createImageBitmap(image), start: t, dur });
    image.close();
    t += dur;
  }
  dec.close();
  return { frames, dur: t };
}

async function createAsset(file, id = null) {
  if (SPLAT_EXTS.test(file.name)) return createSplatAsset(file, id);
  const isGif = file.type === 'image/gif' || GIF_EXT.test(file.name);
  const isAudio = !isGif && (file.type.startsWith('audio/') || AUDIO_EXTS.test(file.name));
  const isVideo = !isGif && !isAudio
    && (file.type.startsWith('video/') || VIDEO_EXTS.test(file.name));
  const asset = {
    id: id ?? uid('asset'),
    kind: isVideo ? 'video' : isAudio ? 'audio' : isGif ? 'gif' : 'image',
    name: file.name,
    file,
    url: URL.createObjectURL(file),
    ready: false,
    w: 0, h: 0,
    duration: null,
    el: null,
    texture: null,
    view: null,
  };
  assets.set(asset.id, asset);

  if (isVideo || isAudio) {
    // Sound files ride the same <video>-shaped path as video (play, seek,
    // loop, drift correction) — only with an <audio> element and no frames.
    const el = document.createElement(isAudio ? 'audio' : 'video');
    el.playsInline = true;
    // A retimed clip shifts pitch, as the export mix does (its
    // AudioBufferSourceNode.playbackRate can't preserve it).
    el.preservesPitch = false;
    el.preload = 'auto';
    el.loop = true;                 // clips longer than their source loop
    el.crossOrigin = 'anonymous';
    el.src = asset.url;
    $('media-pool').appendChild(el);
    asset.el = el;
    // A stalled decode (bad codec, corrupt file) must never wedge the app —
    // give metadata a generous window, then fail this asset and move on.
    await new Promise((res, rej) => {
      const timer = setTimeout(() => rej(new Error(`timed out opening ${file.name}`)), 12_000);
      el.onloadedmetadata = () => { clearTimeout(timer); res(); };
      el.onerror = () => { clearTimeout(timer); rej(new Error(`could not open ${file.name}`)); };
    }).catch((e) => {
      assets.delete(asset.id);
      el.remove();
      throw e;
    });
    asset.w = el.videoWidth ?? 0;
    asset.h = el.videoHeight ?? 0;
    asset.duration = Number.isFinite(el.duration) ? el.duration : null;
    applyAudioPrefsTo(el);
    attachAudio(asset);
    if (isAudio) {
      // No texture, no frames — just peaks for the timeline, in the
      // background so a long track doesn't stall the import.
      asset.ready = true;
      buildWaveform(asset).catch(() => {});
      return asset;
    }
  } else if (asset.kind === 'gif' && typeof ImageDecoder !== 'undefined') {
    let decoded;
    try {
      decoded = await decodeGifFrames(file);
    } catch (e) {
      assets.delete(asset.id);
      throw new Error(`could not decode ${file.name}`);
    }
    if (decoded.frames.length > 1) {
      asset.frames = decoded.frames;
      asset.duration = decoded.dur;
      asset._frameIdx = 0;
    } else {
      asset.kind = 'image';               // single-frame GIF is just a still
      asset.bitmap = decoded.frames[0].bitmap;
    }
    const first = decoded.frames[0].bitmap;
    asset.w = first.width;
    asset.h = first.height;
  } else {
    // Plain images — and GIFs on the off chance ImageDecoder is missing,
    // where createImageBitmap still yields the first frame as a still.
    if (asset.kind === 'gif') asset.kind = 'image';
    const bitmap = await createImageBitmap(file);
    asset.w = bitmap.width;
    asset.h = bitmap.height;
    asset.bitmap = bitmap;
  }

  asset.texture = fx.device.createTexture({
    label: `asset ${asset.name}`,
    size: [asset.w, asset.h],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  asset.view = asset.texture.createView();
  const firstFrame = asset.bitmap ?? asset.frames?.[0].bitmap;
  if (firstFrame)
    fx.device.queue.copyExternalImageToTexture({ source: firstFrame }, { texture: asset.texture }, [asset.w, asset.h]);
  asset.ready = true;
  return asset;
}

/** An already-imported asset that is plausibly the same file — the
 * re-import guard that keeps one source from piling up in the bin. */
/* ---- stored-media identity and the storage sweep ----------------------
 * Blobs live in IndexedDB keyed asset:<id>, shared by every project. A
 * content fingerprint (size + SHA-256 of the first and last 2 MB) maps a
 * file to the blob already stored for it, so re-importing — or launching
 * Studio again on the same file — reuses it. At boot, once the session is
 * saved, sweepStorage deletes blobs, proxies and roto records that neither
 * the autosave nor any saved project references (nothing else could ever
 * load them: undo history starts empty at boot). */
const ASSET_INDEX_KEY = 'asset-index';   // fingerprint -> asset id

async function mediaFingerprint(file) {
  try {
    const span = 2 * 1024 * 1024;
    const head = await file.slice(0, span).arrayBuffer();
    const tail = file.size > span ? await file.slice(Math.max(span, file.size - span)).arrayBuffer() : new ArrayBuffer(0);
    const buf = new Uint8Array(head.byteLength + tail.byteLength);
    buf.set(new Uint8Array(head), 0);
    buf.set(new Uint8Array(tail), head.byteLength);
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
    return `${file.size}:${[...digest].map((b) => b.toString(16).padStart(2, '0')).join('')}`;
  } catch {
    return null;   // no fingerprint: just store a fresh copy
  }
}

async function storedAssetFor(fp) {
  try {
    const id = (await idbGet(ASSET_INDEX_KEY))?.[fp];
    return id && (await idbGet(`asset:${id}`)) ? id : null;
  } catch {
    return null;
  }
}

async function rememberStoredAsset(fp, id) {
  const index = (await idbGet(ASSET_INDEX_KEY)) ?? {};
  index[fp] = id;
  await idbSet(ASSET_INDEX_KEY, index);
}

function idbKeys() {
  return idbOpen().then((db) => new Promise((resolve, reject) => {
    const rq = db.transaction('media', 'readonly').objectStore('media').getAllKeys();
    rq.onsuccess = () => resolve(rq.result);
    rq.onerror = () => reject(rq.error);
  }));
}

/** Every asset id and mask node id a saved payload references. */
function payloadRefs(data, refs) {
  for (const meta of data?.assets ?? []) refs.assets.add(meta.id);
  for (const track of data?.comp?.tracks ?? [])
    for (const clip of track.clips ?? []) {
      if (clip.assetId) refs.assets.add(clip.assetId);
      for (const node of clip.mask?.nodes ?? []) refs.nodes.add(node.id);
      if (clip.depth?.store) refs.depth.add(clip.depth.store);
    }
}

async function sweepStorage() {
  try {
    await saveProject();   // the autosave must reflect this session first
    const refs = { assets: new Set(), nodes: new Set(), depth: new Set() };
    payloadRefs(await readAutosave(), refs);
    payloadRefs({ comp }, refs);
    // Live state too, in case a write is still landing.
    for (const a of assets.values()) refs.assets.add(a.id);
    for (const st of [...clipMasks.values(), ...parkedMasks.values()])
      for (const node of st.nodes) refs.nodes.add(node.id);
    const keys = (await idbKeys()).map(String);
    for (const key of keys.filter((k) => k.startsWith('project:'))) {
      try {
        const raw = await idbGet(key);
        payloadRefs(typeof raw === 'string' ? JSON.parse(raw) : raw, refs);
      } catch (e) {
        console.warn('slangfx: storage sweep skipped (unreadable project):', key, e);
        return;   // can't know what it references — delete nothing
      }
    }
    let freed = 0;
    for (const key of keys) {
      const [kind, ...rest] = key.split(':');
      const id = rest[rest.length - 1];
      const dead = (kind === 'asset' && !refs.assets.has(id))
        || (kind === 'proxy' && !refs.assets.has(id))
        || (kind === 'roto' && !refs.nodes.has(id))
        || (kind === 'depth' && !refs.depth.has(id));
      if (dead) { await idbDelete(key); freed++; }
    }
    const index = (await idbGet(ASSET_INDEX_KEY)) ?? {};
    let pruned = false;
    for (const [fp, id] of Object.entries(index))
      if (!refs.assets.has(id)) { delete index[fp]; pruned = true; }
    if (pruned) await idbSet(ASSET_INDEX_KEY, index);
    // Projects the old 20-entry index forgot become listed again.
    const listed = new Set(projectIndex().map((p) => p.name));
    const lost = keys.filter((k) => k.startsWith('project:')).map((k) => k.slice(8)).filter((n) => !listed.has(n));
    if (lost.length) {
      try {
        localStorage.setItem(PROJECT_INDEX_KEY, JSON.stringify([...projectIndex(), ...lost.map((name) => ({ name, savedAt: 0 }))]));
      } catch {}
    }
    if (freed) console.info(`slangfx: storage sweep freed ${freed} unreferenced record(s)`);
  } catch (e) {
    console.warn('slangfx: storage sweep failed:', e);
  }
}

function findExistingAsset(file) {
  for (const a of assets.values())
    if (a.kind !== 'shape' && a.kind !== 'depth' && a.name === file.name && a.file?.size === file.size)
      return a;
  return null;
}

/** The very first media item defines the comp size; anything after that
 * is scaled to fit inside the existing frame. */
async function maybeAdoptCompSize(asset) {
  const noMediaYet = !comp.tracks.some((tr) => tr.clips.some((c) => c.kind === 'media'));
  if (noMediaYet && asset.w) {
    comp.width = asset.w;
    comp.height = asset.h;
    await applyCompSize();
  }
}

/** Build a clip for `asset` and place it on a track (a new one when
 * trackIdx is null). Timed sources land at `at` with their source length.
 * Stills span the whole comp with `imageFull` (the import default) and
 * otherwise land at `at` with a starter duration, like a drag from the
 * bin onto a specific spot. Returns the new clip. */
function placeAssetClip(asset, at, trackIdx = null, { imageFull = false } = {}) {
  let clip;
  if (asset.kind === 'splat') {
    // A splat is a still scene: like an image it spans the comp on import,
    // and gets the starter length when placed deliberately.
    clip = imageFull
      ? newMediaClip(comp, asset, 0, Math.max(1 / comp.fps, comp.dur))
      : newMediaClip(comp, asset, quantize(at, comp.fps), DEFAULT_VIDEO_DUR);
    initSplatClip(clip, asset);
  } else if (asset.kind === 'audio') {
    const dur = quantize(Math.max(asset.duration ?? DEFAULT_VIDEO_DUR, 1 / comp.fps), comp.fps);
    clip = newAudioClip(asset, quantize(at, comp.fps), dur);
  } else if (asset.kind === 'video') {
    const dur = quantize(Math.max(asset.duration ?? DEFAULT_VIDEO_DUR, 1 / comp.fps), comp.fps);
    clip = newMediaClip(comp, asset, quantize(at, comp.fps), dur);
  } else if (imageFull) {
    clip = newMediaClip(comp, asset, 0, Math.max(1 / comp.fps, comp.dur));
  } else {
    // Stills placed deliberately (bin drag) — animated GIFs keep their
    // loop length, plain images get the default starter duration.
    const dur = quantize(Math.max(asset.duration ?? DEFAULT_VIDEO_DUR, 1 / comp.fps), comp.fps);
    clip = newMediaClip(comp, asset, quantize(at, comp.fps), dur);
  }
  if (clip.kind === 'media' && asset.w && (asset.w !== comp.width || asset.h !== comp.height)) {
    const fit = Math.round(Math.min(comp.width / asset.w, comp.height / asset.h) * 10000) / 100;
    clip.props.scaleX.v = fit;
    clip.props.scaleY.v = fit;
  }

  let track = trackIdx != null ? comp.tracks[trackIdx] : null;
  if (!track) {
    track = newTrack(clip.name);
    // Audio has no place in the visual stacking order, so its tracks
    // gather at the bottom (DAW-style) instead of covering the picture.
    if (clip.kind === 'audio') comp.tracks.push(track);
    else comp.tracks.unshift(track);
  }
  track.clips.push(clip);
  if (comp._autoSize && comp.autoDuration !== false) comp.dur = Math.max(comp.dur, clipEnd(clip));
  return clip;
}

async function importFiles(files, { t = null, trackIdx = null, binOnly = false } = {}) {
  const media = [...files].filter((f) =>
    f.type.startsWith('video/') || f.type.startsWith('image/') || f.type.startsWith('audio/')
    || VIDEO_EXTS.test(f.name) || GIF_EXT.test(f.name) || AUDIO_EXTS.test(f.name)
    || SPLAT_EXTS.test(f.name));
  if (!media.length) return;
  let at = t ?? tCur;
  let reused = 0;
  history.begin(comp);
  for (const file of media) {
    // The same file imported again reuses the existing asset — new clips
    // keep pointing at one copy of the media instead of stacking duplicates.
    let asset = findExistingAsset(file);
    if (asset) {
      reused++;
    } else {
      setStatus(`importing ${file.name}…`);
      // Already stored (an earlier import, another project, a previous
      // "Open in Studio" launch)? Reuse that blob instead of storing another
      // full copy of the same media.
      const fp = await mediaFingerprint(file);
      const storedId = fp ? await storedAssetFor(fp) : null;
      try {
        asset = await createAsset(file, storedId && !assets.has(storedId) ? storedId : null);
      } catch (e) {
        setStatus(`import failed: ${e.message}`);
        continue;
      }
      if (asset.id !== storedId) {
        idbSet(`asset:${asset.id}`, file)
          .then(() => fp && rememberStoredAsset(fp, asset.id))
          .catch((e) => setStatus(`⚠ could not store ${file.name} — it will be missing after a reload (${e?.message ?? e})`));
      }
      if (asset.kind === 'video') ensureScrubProxy(asset);   // background build
    }
    if (binOnly) continue;               // into the media bin, no clip

    await maybeAdoptCompSize(asset);
    // Videos and audio land at the playhead with their source length;
    // images fill the whole timeline by default (trim down as needed).
    const clip = placeAssetClip(asset, at, trackIdx, { imageFull: true });
    // Only timed sources advance the drop cursor (images span the full comp).
    if (asset.kind === 'video' || asset.kind === 'audio') at = clipEnd(clip);
    timeline.selectClip(clip.id);
  }
  ensureDur(comp);
  history.commit(comp);
  if (binOnly) {
    renderMediaBin();
    scheduleSave();                      // the bin's asset list rides the project payload
    setStatus(`added ${media.length} item${media.length > 1 ? 's' : ''} to the media bin`);
    return;
  }
  onModelChange({ structural: true });
  timeline.zoomFit();
  setStatus(`imported ${media.length} item${media.length > 1 ? 's' : ''}`
    + (reused ? ` (${reused} reused from the media bin)` : ''));
}

/** Place a clip for an already-imported asset — a media-bin drag onto the
 * timeline, or a double-click on a bin card (lands at the playhead). */
async function addAssetAt(assetId, t, trackIdx = null) {
  const asset = assets.get(assetId);
  if (!asset?.ready) {
    setStatus('that media is still loading — try again in a moment');
    return null;
  }
  history.begin(comp);
  await maybeAdoptCompSize(asset);
  const clip = placeAssetClip(asset, Math.max(0, t), trackIdx);
  ensureDur(comp);
  history.commit(comp);
  onModelChange({ structural: true });
  timeline.selectClip(clip.id);
  setStatus(`added ${clip.name}`);
  return clip;
}

$('file-input').addEventListener('change', (e) => {
  if (e.target.files.length) importFiles([...e.target.files]);
  e.target.value = '';
});

document.body.addEventListener('dragover', (e) => e.preventDefault());
document.body.addEventListener('drop', (e) => {
  e.preventDefault();
  // A bin card dropped on the preview (the timeline handles its own drops):
  // a new clip for that asset at the playhead, on a track of its own.
  const assetId = e.dataTransfer.getData('application/x-lowkey-asset');
  if (assetId) { addAssetAt(assetId, tCur, null); return; }
  if (e.dataTransfer.files.length) importFiles([...e.dataTransfer.files]);
});

/* =====================================================================
 * Media bin — one card per imported asset. A single import can back any
 * number of clips: drag a card onto the timeline (or double-click it) to
 * cut another clip from the same underlying media.
 * =================================================================== */

const BIN_OPEN_KEY = 'lowkey-studio.bin-open';
const binEl = $('media-bin');
const binListEl = $('media-bin-list');
const binBtn = $('btn-media-bin');

const binAssets = () => [...assets.values()].filter((a) => a.kind !== 'shape' && a.kind !== 'depth');

function assetUseCount(assetId) {
  let n = 0;
  for (const track of comp.tracks)
    for (const clip of track.clips)
      if (clip.assetId === assetId) n++;
  return n;
}

function setBinOpen(open) {
  binEl.hidden = !open;
  binBtn.classList.toggle('active', open);
  try { localStorage.setItem(BIN_OPEN_KEY, open ? '1' : ''); } catch {}
  if (open) renderMediaBin();
}

binBtn.addEventListener('click', () => setBinOpen(binEl.hidden));
if (localStorage.getItem(BIN_OPEN_KEY) === '1') setBinOpen(true);

// Files dropped (or picked) directly on the bin import WITHOUT touching the
// timeline — organize first, place clips later.
binEl.addEventListener('dragover', (e) => { e.preventDefault(); e.stopPropagation(); });
binEl.addEventListener('drop', (e) => {
  e.preventDefault();
  e.stopPropagation();
  if (e.dataTransfer.files.length) importFiles([...e.dataTransfer.files], { binOnly: true });
});
$('bin-file-input').addEventListener('change', (e) => {
  if (e.target.files.length) importFiles([...e.target.files], { binOnly: true });
  e.target.value = '';
});

function renderMediaBin() {
  if (binEl.hidden) return;
  binListEl.textContent = '';
  const list = binAssets();
  if (!list.length) {
    const empty = document.createElement('div');
    empty.className = 'bin-empty';
    empty.textContent = 'nothing imported yet — drop files here, or use Import media';
    binListEl.appendChild(empty);
    return;
  }
  for (const asset of list) binListEl.appendChild(binCard(asset));
}

function binCard(asset) {
  const card = document.createElement('div');
  card.className = 'bin-card' + (asset.ready ? '' : ' loading');
  card.draggable = !!asset.ready;
  card.dataset.assetId = asset.id;
  card.title = `${asset.name}\ndrag onto the timeline — double-click adds at the playhead`;

  const thumb = document.createElement('div');
  thumb.className = 'bin-thumb';
  paintBinThumb(asset, thumb);
  card.appendChild(thumb);

  const name = document.createElement('div');
  name.className = 'bin-name';
  name.textContent = asset.name;
  card.appendChild(name);

  const uses = assetUseCount(asset.id);
  const meta = document.createElement('div');
  meta.className = 'bin-meta';
  const bits = [asset.kind];
  if (asset.duration != null) bits.push(`${(+asset.duration.toFixed(1))}s`);
  else if (asset.w) bits.push(`${asset.w}×${asset.h}`);
  bits.push(uses ? `${uses} clip${uses > 1 ? 's' : ''}` : 'unused');
  meta.textContent = bits.join(' · ');
  card.appendChild(meta);

  const del = document.createElement('button');
  del.className = 'bin-del';
  del.textContent = '✕';
  del.title = 'remove from the project';
  del.addEventListener('click', (e) => {
    e.stopPropagation();
    requestRemoveAsset(asset, del);
  });
  card.appendChild(del);

  card.addEventListener('dragstart', (e) => {
    e.dataTransfer.setData('application/x-lowkey-asset', asset.id);
    e.dataTransfer.effectAllowed = 'copy';
  });
  card.addEventListener('dblclick', () => addAssetAt(asset.id, tCur, null));
  return card;
}

/** Fill a card's thumbnail box: stills and GIFs from their bitmap, videos
 * from the media element's current frame (waiting for first data if
 * needed), audio from its waveform peaks. Falls back to a kind glyph. */
function paintBinThumb(asset, holder) {
  if (asset.kind === 'splat') {
    holder.textContent = '';
    if (asset.scene) holder.appendChild(paintSplatThumb(asset.scene, asset.defaultUp, 200, 64));
    else holder.textContent = '✦';
    return;
  }
  if (asset.kind === 'audio') {
    const img = document.createElement('img');
    img.alt = '';
    if (asset.waveform) img.src = asset.waveform;
    else buildWaveform(asset).then((url) => { if (url) img.src = url; }).catch(() => {});
    holder.textContent = '';
    holder.appendChild(img);
    return;
  }
  const paint = () => {
    const src = asset.bitmap ?? asset.frames?.[0]?.bitmap
      ?? (asset.kind === 'video' && asset.el?.readyState >= 2 ? asset.el : null);
    if (!src || !asset.w) return false;
    const W = 200, H = 64;
    const cv = document.createElement('canvas');
    cv.width = W;
    cv.height = H;
    const ctx = cv.getContext('2d');
    const s = Math.min(W / asset.w, H / asset.h);
    ctx.drawImage(src, (W - asset.w * s) / 2, (H - asset.h * s) / 2, asset.w * s, asset.h * s);
    holder.textContent = '';
    holder.appendChild(cv);
    return true;
  };
  if (!paint()) {
    holder.textContent = asset.kind === 'video' ? '🎞' : '🖼';
    if (asset.kind === 'video' && asset.el)
      asset.el.addEventListener('loadeddata', paint, { once: true });
  }
}

function requestRemoveAsset(asset, anchor) {
  const uses = assetUseCount(asset.id);
  if (!uses) { removeAsset(asset); return; }
  const r = anchor.getBoundingClientRect();
  showMenu(r.left, r.bottom + 4, [
    {
      label: `Remove "${asset.name}" and its ${uses} clip${uses > 1 ? 's' : ''}`,
      danger: true,
      action: () => removeAsset(asset),
    },
    { label: 'Keep it', action: () => {} },
  ]);
}

/** Drop an asset from the project: its clips, its runtime handles, and its
 * stored blobs. Blobs are shared across saved projects by asset id, so
 * another project still referencing this media will report it missing on
 * load — same recovery as any lost blob: re-import. */
function removeAsset(asset) {
  history.begin(comp);
  for (const track of comp.tracks)
    track.clips = track.clips.filter((c) => c.assetId !== asset.id);
  history.commit(comp);
  disposeAsset(asset);
  assets.delete(asset.id);
  // The blob stays: the removal is undoable (undo rehydrates the media from
  // it — rehydrateMissingAssets), and blobs are shared by id with saved
  // projects that may still use this file.
  onModelChange({ structural: true });
  setStatus(`removed ${asset.name}`);
}

/* =====================================================================
 * Audio — one WebAudio mixer so playback and recordings hear every
 * active video clip.
 * =================================================================== */

const AUDIO_KEY = 'lowkey-studio.audio';
const muteBtn = $('btn-mute');
const volumeSlider = $('volume');
let audioCtx = null;
let masterGain = null;
let recordDest = null;

function audioPrefs() {
  try { return JSON.parse(localStorage.getItem(AUDIO_KEY)) ?? {}; }
  catch { return {}; }
}

/* Master audio state — combined per frame in syncMedia with each clip's
 * animated Volume and its track's mute flag. */
const audioState = { muted: audioPrefs().muted ?? false, volume: audioPrefs().volume ?? 1 };

function applyAudioPrefsTo(el) {
  el.volume = audioState.volume;
  el.muted = audioState.muted;
}

/** Master level rides the mixer's output gain when the graph is up; when
 * it isn't, syncMedia folds it into each element's own volume. */
function applyMasterVolume() {
  if (masterGain) masterGain.gain.value = audioState.volume ?? 1;
}

function updateAudioUI() {
  muteBtn.textContent = (audioState.muted || audioState.volume === 0) ? '🔇' : '🔊';
  volumeSlider.value = String(audioState.volume);
}

function setAudioPrefs({ muted, volume }) {
  if (muted != null) audioState.muted = muted;
  if (volume != null) audioState.volume = volume;
  applyMasterVolume();
  try { localStorage.setItem(AUDIO_KEY, JSON.stringify(audioState)); } catch {}
  updateAudioUI();
}

/* ---- gapless looped preview sound ------------------------------------
 * Media elements can't loop a comp cleanly: wrapping makes every element
 * seek back, and a seek always drops a slice of sound — an audible skip
 * each cycle. While the transport loops a comp of a sane length, the
 * sound instead comes from the export's own offline mix of the comp,
 * played on a looping AudioBufferSourceNode (sample-exact at the wrap),
 * and the picture follows that audio clock. The elements keep playing for
 * their frames, muted. An edit re-renders the mix in the background; the
 * old one plays until the new one lands. Until the first mix exists (or
 * for long comps, or with looping off) the elements play the sound. */

function stopLoopMix() {
  if (!loopMix.src) return;
  try { loopMix.src.stop(); } catch {}
  loopMix.src.disconnect();
  loopMix.src = null;
}

/** Comp time now, by the mix's clock (what is being heard, latency aside). */
function loopMixTime() {
  const heard = audioCtx.currentTime - (audioCtx.outputLatency || audioCtx.baseLatency || 0);
  const t = (heard - loopMix.t0) % loopMix.len;
  return t < 0 ? t + loopMix.len : t;
}

function syncLoopMix() {
  const wanted = playing && looping && !exportMode && audioCtx?.state === 'running'
    && comp.dur > 0.1 && comp.dur <= LOOP_MIX_MAX_SEC;
  if (!wanted) { stopLoopMix(); return; }
  const key = audioMixKey(false);
  if (key !== loopMix.key && !loopMix.building) {
    loopMix.building = true;
    renderCompAudio()
      .then((buf) => {
        if (audioMixKey(false) !== key) return;   // edited again meanwhile: next tick rebuilds
        loopMix.buf = buf;
        loopMix.key = key;
        stopLoopMix();   // swap in at the current position
      })
      .catch((e) => {
        console.warn('slangfx: looped preview mix failed, elements play the sound:', e);
        loopMix.buf = null;
        loopMix.key = key;
      })
      .finally(() => { loopMix.building = false; });
  }
  if (!loopMix.buf) return;
  if (!loopMix.gain) {
    loopMix.gain = audioCtx.createGain();
    loopMix.gain.connect(masterGain);
  }
  loopMix.gain.gain.value = audioState.muted ? 0 : 1;
  if (loopMix.src) return;
  const len = Math.min(comp.dur, loopMix.buf.duration);
  if (len < 0.05) return;
  const src = audioCtx.createBufferSource();
  src.buffer = loopMix.buf;
  src.loop = true;
  src.loopStart = 0;
  src.loopEnd = len;
  src.connect(loopMix.gain);
  // Start a beat ahead so the first sample lands where the picture will be.
  const lead = 0.03;
  const latency = audioCtx.outputLatency || audioCtx.baseLatency || 0;
  const off = (((tCur + lead) % len) + len) % len;
  const when = audioCtx.currentTime + lead;
  src.start(when, off);
  loopMix.t0 = when - off + latency;
  loopMix.len = len;
  loopMix.src = src;
}

function ensureAudio() {
  if (!audioCtx) {
    try {
      audioCtx = new AudioContext();
      masterGain = audioCtx.createGain();
      masterGain.gain.value = audioState.volume ?? 1;
      masterGain.connect(audioCtx.destination);
      recordDest = audioCtx.createMediaStreamDestination();
      masterGain.connect(recordDest);
      for (const a of assets.values()) attachAudio(a);
    } catch (e) {
      console.warn('slangfx: audio mixer unavailable:', e);
    }
  }
  audioCtx?.resume().catch(() => {});
}

function attachAudio(asset) {
  if (!audioCtx || asset.audioNode) return;
  if (asset.kind !== 'video' && asset.kind !== 'audio') return;
  try {
    asset.audioNode = audioCtx.createMediaElementSource(asset.el);
    // Left unconnected on purpose: syncMedia routes it into the chain of
    // whichever clip is playing it (routeAssetToChain).
  } catch (e) {
    console.warn('slangfx: could not attach audio for', asset.name, e);
  }
}

/* ---- per-clip audio chains -------------------------------------------
 * source → [audio effects, in stack order] → volume fader → master.
 *
 * The chain belongs to the CLIP but the source belongs to the SLOT (the
 * asset's element, or an instance when copies of one file play at once —
 * see media slots) — hence the routing step: whichever clip a slot is
 * playing re-points that slot's source node at its own chain input.
 *
 * Rebuilds are keyed on the stack, so dragging a parameter never touches
 * the graph — only the AudioParams it drives. */

const audioChains = new Map();   // clipId -> chain entry

function audioStackKey(clip) {
  return liveAudioEffects(clip).map((e) => `${e.id}:${e.audioId}`).join(',');
}

/** Build (or reuse) the graph for one clip. Returns null when the mixer
 * never came up. */
function audioChainFor(clip) {
  if (!audioCtx) return null;
  const key = audioStackKey(clip);
  const existing = audioChains.get(clip.id);
  if (existing && existing.key === key) return existing;
  if (existing) destroyAudioChain(clip.id);

  const input = audioCtx.createGain();
  const gain = audioCtx.createGain();     // the clip's Volume, post-effects
  const units = [];
  let cur = input;
  for (const effect of liveAudioEffects(clip)) {
    const def = audioEffectDef(effect.audioId);
    if (!def) continue;
    let unit;
    try {
      unit = def.build(audioCtx);
    } catch (e) {
      console.warn(`slangfx: audio effect '${effect.audioId}' failed to build:`, e);
      continue;
    }
    cur.connect(unit.input);
    cur = unit.output;
    units.push({ effect, def, unit });
  }
  cur.connect(gain);
  gain.connect(masterGain);
  const entry = { clipId: clip.id, key, input, gain, units };
  audioChains.set(clip.id, entry);
  return entry;
}

function destroyAudioChain(clipId) {
  const entry = audioChains.get(clipId);
  if (!entry) return;
  audioChains.delete(clipId);
  // Disconnect from the input side out; anything still routed into it (a
  // paused element) lands on a dead-end gain rather than the speakers.
  entry.input.disconnect();
  for (const { unit } of entry.units) {
    try { unit.output.disconnect(); } catch {}
    try { unit.input.disconnect(); } catch {}
  }
  entry.gain.disconnect();
  for (const asset of assets.values())
    for (const slot of [asset, ...(asset.instances?.values() ?? [])])
      if (slot._routedTo === clipId) slot._routedTo = null;
}

/** Drop chains whose clip is gone (or lost its audio). */
function gcAudioChains() {
  for (const clipId of [...audioChains.keys()]) {
    const clip = findClip(comp, clipId)?.clip;
    if (!clip || !hasSource(clip)) destroyAudioChain(clipId);
  }
}

function routeAssetToChain(asset, entry) {
  if (asset._routedTo === entry.clipId && asset._routedKey === entry.key) return;
  try {
    asset.audioNode.disconnect();
    asset.audioNode.connect(entry.input);
    asset._routedTo = entry.clipId;
    asset._routedKey = entry.key;
  } catch (e) {
    console.warn('slangfx: audio routing failed for', asset.name, e);
  }
}

/** Push this frame's parameter values into a live chain. Every audio
 * parameter is an AudioParam by design (see audio-fx.js), so they all
 * glide the same way — setTargetAtTime, which keeps a dragged slider or a
 * keyframe ramp from clicking. */
function applyAudioChain(entry, clip, t, clipVol) {
  const now = audioCtx.currentTime;
  const tc = t - clip.start;
  for (const { effect, def, unit } of entry.units) {
    for (const p of def.params) {
      const prop = effect.params?.[p.name];
      const v = prop ? drivenEval(prop, tc, t) : p.def;
      for (const c of controlTargets(unit, p.name))
        c.param.setTargetAtTime(c.map ? c.map(v) : v, now, 0.01);
    }
  }
  entry.gain.gain.setTargetAtTime(clipVol, now, 0.01);
}

/* ---- waveform thumbnails ---------------------------------------------
 * One peaks image per audio asset, rendered once at a fixed width and used
 * as a CSS background by the timeline. The clip stretches and offsets that
 * one image, so zooming and trimming cost nothing and a re-render never
 * touches sample data. */

const WAVE_W = 1600;
const WAVE_H = 64;

async function buildWaveform(asset) {
  if (asset.waveform) return asset.waveform;
  asset._waveJob ??= (async () => {
    const buf = await decodeAssetAudio(asset);
    if (!buf) return null;
    const cv = document.createElement('canvas');
    cv.width = WAVE_W;
    cv.height = WAVE_H;
    const c2d = cv.getContext('2d');
    const data = buf.getChannelData(0);
    const step = data.length / WAVE_W;
    c2d.fillStyle = 'rgba(255, 255, 255, 0.5)';
    for (let x = 0; x < WAVE_W; x++) {
      const lo = Math.floor(x * step);
      const hi = Math.min(data.length, Math.floor((x + 1) * step));
      let peak = 0;
      for (let i = lo; i < hi; i++) {
        const v = Math.abs(data[i]);
        if (v > peak) peak = v;
      }
      const h = Math.max(1, peak * WAVE_H);
      c2d.fillRect(x, (WAVE_H - h) / 2, 1, h);
    }
    asset.waveform = cv.toDataURL('image/png');
    timeline?.render();
    return asset.waveform;
  })().catch((e) => {
    console.warn(`slangfx: waveform failed for '${asset.name}':`, e);
    return null;
  });
  return asset._waveJob;
}

muteBtn.addEventListener('click', () => {
  const muted = !audioState.muted;
  setAudioPrefs({ muted, volume: muted ? audioState.volume : (audioState.volume || 0.5) });
});

volumeSlider.addEventListener('input', () => {
  const v = parseFloat(volumeSlider.value);
  setAudioPrefs({ volume: v, muted: v === 0 ? undefined : false });
});
updateAudioUI();

/* =====================================================================
 * Viewer sizing / zoom / fullscreen
 * =================================================================== */

const viewer = $('viewer');
const canvasStack = $('canvas-stack');
const zoomReadout = $('zoom-readout');
const VIEWMODE_KEY = 'lowkey-studio.viewmode';

/* Free view — wheel zoom / pan layered over Fit. The frame gets an
 * explicit pixel size and offset inside the pane (no CSS transforms, so
 * every getBoundingClientRect-based mapping — gizmo, snapping, mask
 * painting — keeps working untouched). zoom multiplies the fit scale;
 * panX/panY offset the frame center from the pane center in screen px. */
let freeView = null;
const ZOOM_MIN = 0.05;
const ZOOM_MAX = 32;

function fitScale() {
  return Math.min(viewer.clientWidth / canvas.width, viewer.clientHeight / canvas.height) || 1;
}

function applyViewSizing() {
  if (freeView && !document.fullscreenElement) {
    viewer.classList.add('free-view');
    const s = fitScale() * freeView.zoom;
    const w = Math.max(1, canvas.width * s);
    const h = Math.max(1, canvas.height * s);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    canvas.style.maxWidth = '';
    canvas.style.maxHeight = '';
    canvasStack.style.left = `${(viewer.clientWidth - w) / 2 + freeView.panX}px`;
    canvasStack.style.top = `${(viewer.clientHeight - h) / 2 + freeView.panY}px`;
    zoomReadout.hidden = false;
    zoomReadout.textContent = `${Math.round(s * 100)}%`;
    return;
  }
  viewer.classList.remove('free-view');
  canvasStack.style.left = '';
  canvasStack.style.top = '';
  zoomReadout.hidden = true;
  if (viewer.classList.contains('size-fit') && !document.fullscreenElement) {
    // True fit: scale the canvas up OR down to fill the pane (contain).
    const scale = fitScale();
    if (Number.isFinite(scale) && scale > 0) {
      canvas.style.width = `${Math.max(1, Math.floor(canvas.width * scale))}px`;
      canvas.style.height = `${Math.max(1, Math.floor(canvas.height * scale))}px`;
    }
    canvas.style.maxWidth = '';
    canvas.style.maxHeight = '';
  } else {
    canvas.style.width = '';
    canvas.style.height = '';
    canvas.style.maxWidth = '';
    canvas.style.maxHeight = '';
  }
}

new ResizeObserver(applyViewSizing).observe(viewer);
document.addEventListener('fullscreenchange', applyViewSizing);

function setViewMode(mode) {
  freeView = null;
  viewer.className = `size-${mode}`;
  for (const b of document.querySelectorAll('#view-controls .btn[data-mode]'))
    b.classList.toggle('active', b.dataset.mode === mode);
  applyViewSizing();
  try { localStorage.setItem(VIEWMODE_KEY, mode); } catch {}
}

for (const b of document.querySelectorAll('#view-controls .btn[data-mode]'))
  b.addEventListener('click', () => setViewMode(b.dataset.mode));
zoomReadout.addEventListener('click', () => setViewMode('fit'));
setViewMode(localStorage.getItem(VIEWMODE_KEY) ?? 'fit');

/** Seed free view from wherever the frame currently sits on screen so the
 * first wheel tick / pan continues from the current framing (works from
 * Fit, Cover, and 1:1 alike). */
function enterFreeView() {
  if (freeView) return;
  const d = canvasDisplayRect();
  const vr = viewer.getBoundingClientRect();
  freeView = {
    zoom: (d.s / fitScale()) || 1,
    panX: d.left + comp.width * d.s / 2 - (vr.left + vr.width / 2),
    panY: d.top + comp.height * d.s / 2 - (vr.top + vr.height / 2),
  };
  viewer.className = 'size-fit free-view';
  for (const b of document.querySelectorAll('#view-controls .btn[data-mode]'))
    b.classList.remove('active');
  applyViewSizing();
}

/* Keep at least a sliver of the frame reachable — a wild fling can't lose
 * it off-pane entirely. */
function clampPan() {
  const s = fitScale() * freeView.zoom;
  const mx = (viewer.clientWidth + canvas.width * s) / 2 - 24;
  const my = (viewer.clientHeight + canvas.height * s) / 2 - 24;
  freeView.panX = clamp(freeView.panX, -mx, mx);
  freeView.panY = clamp(freeView.panY, -my, my);
}

viewer.addEventListener('wheel', (e) => {
  if (document.fullscreenElement || !document.body.classList.contains('has-media')) return;
  e.preventDefault();
  enterFreeView();
  const vr = viewer.getBoundingClientRect();
  const s0 = fitScale() * freeView.zoom;
  const dy = e.deltaY * (e.deltaMode === 1 ? 40 : 1);   // line-scroll mice
  const zoom = clamp(freeView.zoom * Math.exp(-dy * 0.0015), ZOOM_MIN, ZOOM_MAX);
  const s1 = fitScale() * zoom;
  // Anchor the comp point under the cursor while the scale changes.
  const cx = e.clientX - (vr.left + vr.width / 2);
  const cy = e.clientY - (vr.top + vr.height / 2);
  freeView.panX = cx - (cx - freeView.panX) * (s1 / s0);
  freeView.panY = cy - (cy - freeView.panY) * (s1 / s0);
  freeView.zoom = zoom;
  clampPan();
  applyViewSizing();
}, { passive: false });

let panState = null;
viewer.addEventListener('pointerdown', (e) => {
  if (e.target.closest('.btn')) return;
  if (viewer.classList.contains('size-actual')) {
    if (maskEdit) return;
    panState = { kind: 'scroll', x: e.clientX, y: e.clientY, sl: viewer.scrollLeft, st: viewer.scrollTop };
  } else {
    // Free-view pan: middle-drag anywhere, left-drag on the empty space
    // around the frame.
    if (document.fullscreenElement || !document.body.classList.contains('has-media')) return;
    const emptySpace = e.target === viewer || e.target === canvasStack;
    if (!(e.button === 1 || (e.button === 0 && emptySpace && !maskEdit))) return;
    e.preventDefault();                     // middle-click autoscroll
    enterFreeView();
    panState = { kind: 'free', x: e.clientX, y: e.clientY, px: freeView.panX, py: freeView.panY };
  }
  viewer.classList.add('panning');
  try { viewer.setPointerCapture(e.pointerId); } catch {}
});
viewer.addEventListener('pointermove', (e) => {
  if (!panState) return;
  if (panState.kind === 'scroll') {
    viewer.scrollLeft = panState.sl - (e.clientX - panState.x);
    viewer.scrollTop = panState.st - (e.clientY - panState.y);
  } else {
    freeView.panX = panState.px + (e.clientX - panState.x);
    freeView.panY = panState.py + (e.clientY - panState.y);
    clampPan();
    applyViewSizing();
  }
});
viewer.addEventListener('pointerup', () => { panState = null; viewer.classList.remove('panning'); });
viewer.addEventListener('pointercancel', () => { panState = null; viewer.classList.remove('panning'); });

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else canvasStack.requestFullscreen().catch(() => {});
}

$('btn-fullscreen').addEventListener('click', toggleFullscreen);
canvasStack.addEventListener('dblclick', () => { if (!maskEdit) toggleFullscreen(); });

/* =====================================================================
 * Timeline panel resize
 * =================================================================== */

const TL_HEIGHT_KEY = 'lowkey-studio.tl-height';
const timelineEl = $('timeline');
timelineEl.style.height = `${clamp(parseInt(localStorage.getItem(TL_HEIGHT_KEY) ?? '240', 10) || 240, 120, 600)}px`;

$('tl-resize').addEventListener('pointerdown', (e) => {
  e.preventDefault();
  const startY = e.clientY;
  const startH = timelineEl.clientHeight;
  const onMove = (ev) => {
    const h = clamp(startH + (startY - ev.clientY), 120, Math.max(140, innerHeight - 220));
    timelineEl.style.height = `${h}px`;
  };
  const onUp = () => {
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', onUp);
    try { localStorage.setItem(TL_HEIGHT_KEY, String(timelineEl.clientHeight)); } catch {}
    timeline?.render();
  };
  window.addEventListener('pointermove', onMove);
  window.addEventListener('pointerup', onUp);
});

/* =====================================================================
 * Comp settings modal
 * =================================================================== */

/* Common comp sizes shown as clickable device cards in the settings modal.
 * Each card's silhouette is drawn at the true aspect ratio. */
const SIZE_PRESETS = [
  { name: 'HD 1080p', w: 1920, h: 1080, kind: 'tv', ratio: '16:9' },
  { name: '4K UHD', w: 3840, h: 2160, kind: 'tv', ratio: '16:9' },
  { name: 'HD 720p', w: 1280, h: 720, kind: 'monitor', ratio: '16:9' },
  { name: 'Ultrawide', w: 2560, h: 1080, kind: 'monitor', ratio: '21:9' },
  { name: 'Square', w: 1080, h: 1080, kind: 'square', ratio: '1:1' },
  { name: 'Phone', w: 1080, h: 1920, kind: 'phone', ratio: '9:16' },
];

/** A width/height ratio as "16:9" when it reduces to something a human
 * recognises, and as "2.37:1" when it doesn't. */
function ratioLabel(r) {
  if (!(r > 0) || !Number.isFinite(r)) return '';
  for (let b = 1; b <= 40; b++) {
    const a = r * b;
    if (Math.abs(a - Math.round(a)) < 0.004 && Math.round(a) <= 40)
      return `${Math.round(a)}:${b}`;
  }
  return `${r.toFixed(2)}:1`;
}

$('btn-settings').addEventListener('click', () => {
  const old = document.querySelector('.modal-wrap');
  if (old) { old.remove(); return; }
  const wrap = document.createElement('div');
  wrap.className = 'modal-wrap';
  const presetCards = SIZE_PRESETS.map((p) => {
    const scale = Math.min(60 / p.w, 38 / p.h);
    const bw = Math.max(10, Math.round(p.w * scale));
    const bh = Math.max(10, Math.round(p.h * scale));
    return `<button type="button" class="size-preset" data-w="${p.w}" data-h="${p.h}">
      <span class="sp-slot"><span class="sp-device ${p.kind}" style="width:${bw}px;height:${bh}px"></span></span>
      <span class="sp-name">${p.name}</span>
      <span class="sp-dims">${p.w}×${p.h} · ${p.ratio}</span>
    </button>`;
  }).join('');
  wrap.innerHTML = `
    <div class="modal">
      <h3>Composition settings</h3>
      <div class="size-presets">${presetCards}</div>
      <label>Width <input id="cs-w" type="number" min="16" max="7680" step="2" value="${comp.width}"></label>
      <label>Height <input id="cs-h" type="number" min="16" max="4320" step="2" value="${comp.height}"></label>
      <label class="cs-lock" title="hold the frame's shape — typing one side rescales the other">
        <span>🔗 Lock aspect ratio <b id="cs-ratio"></b></span>
        <input id="cs-link" type="checkbox" checked>
      </label>
      <label>Frame rate <select id="cs-fps">
        ${[24, 25, 30, 48, 50, 60].map((f) => `<option value="${f}" ${f === comp.fps ? 'selected' : ''}>${f} fps</option>`).join('')}
      </select></label>
      <label>Duration (s) <input id="cs-dur" type="number" min="0.5" max="7200" step="0.5" value="${comp.dur}"></label>
      <div class="modal-actions">
        <button class="btn" id="cs-match">Match first media</button>
        <button class="btn" id="cs-fit" title="resize the frame to the bounding box of what's on screen at the playhead">Fit to contents</button>
        <span style="flex:1"></span>
        <button class="btn" id="cs-cancel">Cancel</button>
        <button class="btn" id="cs-apply">Apply</button>
      </div>
    </div>`;
  document.body.appendChild(wrap);
  wrap.addEventListener('pointerdown', (e) => { if (e.target === wrap) wrap.remove(); });
  wrap.querySelector('#cs-cancel').addEventListener('click', () => wrap.remove());

  const wInput = wrap.querySelector('#cs-w');
  const hInput = wrap.querySelector('#cs-h');
  const linkBox = wrap.querySelector('#cs-link');
  const ratioEl = wrap.querySelector('#cs-ratio');
  const syncActivePreset = () => {
    for (const card of wrap.querySelectorAll('.size-preset'))
      card.classList.toggle('active',
        card.dataset.w === wInput.value && card.dataset.h === hInput.value);
  };
  /* Aspect lock. The ratio is CAPTURED (when the dialog opens, when the box
   * is ticked, or when a preset / Match sets both sides) rather than
   * recomputed from the fields each keystroke: the partner side rounds to an
   * even number — encoders reject odd dimensions — and re-deriving from a
   * rounded value would let the shape creep as you scrub the spinner. */
  let ratio = comp.width / comp.height;
  const evenDim = (v, max) => clamp(Math.round(v / 2) * 2, 16, max);
  const showRatio = () => {
    ratioEl.textContent = linkBox.checked
      ? ratioLabel(ratio)
      : ratioLabel((parseFloat(wInput.value) || 0) / (parseFloat(hInput.value) || 1));
  };
  /** Both sides at once (presets, Match): the new shape becomes the lock. */
  const setSize = (w, h) => {
    wInput.value = String(w);
    hInput.value = String(h);
    ratio = w / h;
    syncActivePreset();
    showRatio();
  };
  const linkFrom = (src, dst, max, toDst) => {
    const v = parseFloat(src.value);
    if (linkBox.checked && v > 0) dst.value = String(evenDim(toDst(v), max));
    syncActivePreset();
    showRatio();
  };
  for (const card of wrap.querySelectorAll('.size-preset'))
    card.addEventListener('click', () => setSize(+card.dataset.w, +card.dataset.h));
  wInput.addEventListener('input', () => linkFrom(wInput, hInput, 4320, (w) => w / ratio));
  hInput.addEventListener('input', () => linkFrom(hInput, wInput, 7680, (h) => h * ratio));
  linkBox.addEventListener('change', () => {
    // Ticking the box adopts whatever shape is on screen right now.
    const w = parseFloat(wInput.value), h = parseFloat(hInput.value);
    if (linkBox.checked && w > 0 && h > 0) ratio = w / h;
    showRatio();
  });
  syncActivePreset();
  showRatio();
  wrap.querySelector('#cs-match').addEventListener('click', () => {
    const first = [...assets.values()].find((a) => a.ready);
    if (!first) return;
    setSize(first.w, first.h);
  });
  // Fit to contents applies immediately: besides resizing, every media
  // clip shifts so the box lands centered — Apply can't express that.
  const fitBtn = wrap.querySelector('#cs-fit');
  fitBtn.disabled = !contentBounds(tCur);
  fitBtn.addEventListener('click', async () => {
    const b = contentBounds(tCur);
    if (!b) return;
    wrap.remove();
    await fitCompToBounds(b, 'contents');
  });
  wrap.querySelector('#cs-apply').addEventListener('click', async () => {
    const w = clamp(parseInt(wrap.querySelector('#cs-w').value, 10) || comp.width, 16, 7680);
    const h = clamp(parseInt(wrap.querySelector('#cs-h').value, 10) || comp.height, 16, 4320);
    const fps = parseInt(wrap.querySelector('#cs-fps').value, 10) || comp.fps;
    const dur = clamp(parseFloat(wrap.querySelector('#cs-dur').value) || comp.dur, 0.5, 7200);
    wrap.remove();
    const sizeChanged = w !== comp.width || h !== comp.height;
    history.record(comp, () => {
      comp.width = w; comp.height = h; comp.fps = fps; comp.dur = dur;
      comp._autoSize = false;
      ensureDur(comp);
    });
    if (sizeChanged) await applyCompSize();
    setTime(tCur);
    onModelChange({ structural: true });
    setStatus(`comp: ${w}×${h} @ ${fps} fps, ${comp.dur}s`);
  });
});

/* ---- retime ----------------------------------------------------------
 * Stretch or compress clips in time. Speed and duration are two views of
 * the same edit — the clip keeps the footage it plays and the span it
 * plays over changes — so the dialog keeps both fields in sync and applies
 * whichever one was touched last. That distinction only bites on a
 * multi-selection: a speed applies proportionally to each clip, a duration
 * sets every clip to the same length. */
const RETIME_PRESETS = [
  ['¼×', 0.25], ['½×', 0.5], ['1×', 1], ['2×', 2], ['4×', 4],
];

function openRetimeDialog(clips) {
  const list = clips.filter(Boolean);
  if (!list.length) return;
  document.querySelector('.modal-wrap')?.remove();
  const primary = list[0];
  const minDur = 1 / comp.fps;
  // A time-remapped clip has no single speed: its "source span" for the
  // dialog is its own length, so 200% means the curve plays twice as fast.
  const remapped = !!clipTimeRemap(primary);
  const baseSpan = (clip) => (clipTimeRemap(clip) ? clip.dur : clipSourceSpan(clip));
  const span = baseSpan(primary);
  const many = list.length > 1;

  const wrap = document.createElement('div');
  wrap.className = 'modal-wrap';
  wrap.innerHTML = `
    <div class="modal">
      <h3>Retime ${many ? `${list.length} clips` : primary.name}</h3>
      <div class="retime-presets">${RETIME_PRESETS.map(([label, r]) =>
    `<button type="button" class="btn retime-preset" data-rate="${r}">${label}</button>`).join('')}</div>
      <label>Speed <span class="retime-field"><input id="rt-speed" type="number" min="1" max="10000" step="1"> %</span></label>
      <label>Duration <span class="retime-field"><input id="rt-dur" type="number" min="${minDur.toFixed(4)}" max="7200" step="0.05"> s</span></label>
      <p class="retime-hint"></p>
      ${list.some((c) => hasSource(c) && !clipTimeRemap(c)) ? `
      <label class="retime-check"><span>Play in reverse</span>
        <input id="rt-rev" type="checkbox"${clipReversed(primary) ? ' checked' : ''}></label>` : ''}
      <label class="retime-check"><span>Stretch keyframes &amp; oscillators</span>
        <input id="rt-anim" type="checkbox" checked></label>
      <div class="modal-actions">
        <span style="flex:1"></span>
        <button class="btn" id="rt-cancel">Cancel</button>
        <button class="btn" id="rt-apply">Apply</button>
      </div>
    </div>`;
  document.body.appendChild(wrap);

  const speedInput = wrap.querySelector('#rt-speed');
  const durInput = wrap.querySelector('#rt-dur');
  const revInput = wrap.querySelector('#rt-rev');
  const hint = wrap.querySelector('.retime-hint');
  let mode = 'speed';

  const readSpeed = () => clamp(parseFloat(speedInput.value) / 100 || 1, 0.01, 100);
  const readDur = () => Math.max(minDur, parseFloat(durInput.value) || minDur);
  /** The length `clip` ends up with under the current field values. */
  const targetDur = (clip) => (mode === 'speed'
    ? Math.max(minDur, quantize(baseSpan(clip) / readSpeed(), comp.fps))
    : Math.max(minDur, quantize(readDur(), comp.fps)));

  const refreshHint = () => {
    const dur = targetDur(primary);
    const parts = [`${many ? 'first clip: ' : ''}${fmtTimecode(dur, comp.fps)}`];
    if (remapped) parts.push('time-remapped — the speed curve stretches with the clip');
    else if (hasSource(primary)) parts.push(clipLoopSpan(primary)
      ? `${clipPingPong(primary) ? 'forward & backward over' : 'cycles a'} ${clipLoopSpan(primary).toFixed(2)}s${clipPingPong(primary) ? '' : ' loop'}`
      : `plays ${span.toFixed(2)}s of source`);
    if (revInput?.checked) parts.push('reversed — audio audible in export only');
    if (clipEnd(primary) - primary.dur + dur > comp.dur) parts.push('extends the comp');
    hint.textContent = parts.join(' · ');
  };
  const setFields = (speed, dur) => {
    speedInput.value = String(+(speed * 100).toFixed(2));
    durInput.value = String(+dur.toFixed(3));
    refreshHint();
  };
  setFields(clipRate(primary), primary.dur);

  speedInput.addEventListener('input', () => {
    mode = 'speed';
    durInput.value = String(+(span / readSpeed()).toFixed(3));
    refreshHint();
  });
  durInput.addEventListener('input', () => {
    mode = 'dur';
    speedInput.value = String(+((span / readDur()) * 100).toFixed(2));
    refreshHint();
  });
  revInput?.addEventListener('change', refreshHint);
  for (const btn of wrap.querySelectorAll('.retime-preset'))
    btn.addEventListener('click', () => {
      mode = 'speed';
      setFields(+btn.dataset.rate, span / +btn.dataset.rate);
    });

  const close = () => { wrap.remove(); document.removeEventListener('keydown', onKey); };
  const apply = () => {
    const scaleAnim = wrap.querySelector('#rt-anim').checked;
    const rev = revInput?.checked ?? null;
    const durs = list.map(targetDur);
    close();
    history.record(comp, () => {
      list.forEach((clip, i) => {
        retimeClip(clip, durs[i], { scaleAnim });
        // Direction is speed's sibling edit; absent stays absent so older
        // projects' clips don't all sprout a `reversed: false`.
        if (rev != null && hasSource(clip) && !clipTimeRemap(clip)) {
          if (rev) clip.reversed = true;
          else delete clip.reversed;
        }
      });
      ensureDur(comp);
    });
    setTime(Math.min(tCur, lastFrame(comp)));
    onModelChange({ structural: true });
    setStatus(many
      ? `retimed ${list.length} clips`
      : remapped ? `${primary.name}: time curve now spans ${fmtTimecode(primary.dur, comp.fps)}`
        : `${primary.name}: ${fmtSpeed(clipRate(primary))}${clipReversed(primary) ? ' reversed' : ''} speed · ${fmtTimecode(primary.dur, comp.fps)}`);
  };
  const onKey = (e) => {
    if (e.key !== 'Escape' && e.key !== 'Enter') return;
    e.stopPropagation();
    if (e.key === 'Escape') close();
    else apply();
  };
  document.addEventListener('keydown', onKey);
  wrap.addEventListener('pointerdown', (e) => { if (e.target === wrap) close(); });
  wrap.querySelector('#rt-cancel').addEventListener('click', close);
  wrap.querySelector('#rt-apply').addEventListener('click', apply);
  speedInput.focus();
  speedInput.select();
}

/* =====================================================================
 * Cut to the beat — re-edit every track onto the snap track's grid.
 *
 * beat-edit.js plans each track (which clip, where, how long); this part
 * finds the tracks, says how much footage each clip has, and applies the
 * plan as ONE undo step. Picture tracks only: the snap track's own track,
 * sound, adjustment layers and tracker nulls are left alone. Clips are
 * trimmed (never retimed), keep their order, effects, masks and keys.
 * =================================================================== */

const BEAT_EDIT_KEY = 'slangfx.beatEdit';

/** The last settings used (per browser — a convenience, not project data). */
function beatEditSettings() {
  let s = {};
  try { s = JSON.parse(localStorage.getItem(BEAT_EDIT_KEY) || '{}') || {}; } catch { s = {}; }
  const lengths = Array.isArray(s.lengths) ? s.lengths.filter((id) => EDIT_LENGTHS.some((l) => l.id === id)) : [];
  return {
    lengths: lengths.length ? lengths : [...DEFAULT_LENGTHS],
    strategy: EDIT_STRATEGIES.some((x) => x.id === s.strategy) ? s.strategy : DEFAULT_STRATEGY,
    pull: s.pull ?? true,
    fill: s.fill ?? false,
    start: s.start === 'song' ? 'song' : 'clip',
    // Import gives every clip a track of its own, so by default the whole
    // edit is ONE sequence: every picture clip, in timeline order, on one
    // track. Off: each picture track is cut on its own (layered edits).
    combine: s.combine ?? true,
  };
}
function saveBeatEditSettings(s) {
  try { localStorage.setItem(BEAT_EDIT_KEY, JSON.stringify(s)); } catch { /* private window: just don't remember */ }
}

/** What a re-edit works from: the grid's clock and kick/snare hits (comp
 * time), the picture tracks it would cut, and the ones it leaves alone. */
function beatEditContext() {
  const g = comp.grid;
  const found = g && findClip(comp, g.clipId);
  if (!found) return { error: 'cut to the beat needs a snap track — right-click the music → Use as snap track' };
  const snap = found.clip;
  const clock = beatClock(g, snap);
  if (!clock) return { error: 'the snap track has no tempo yet — re-analyze it' };
  const min = Number.isFinite(g.hitMin) ? g.hitMin : DEFAULT_HIT_MIN;
  const songEnd = clipEnd(snap);
  const hits = (g.hits ?? [])
    .filter((h) => h[2] <= 1 && h[1] >= min)          // kicks and snares
    .map((h) => clock.toComp(h[0]))
    .filter((t) => t >= snap.start - 1e-6 && t <= songEnd + 1e-6)
    .sort((a, b) => a - b);
  const why = { audio: 'sound', fx: 'adjustment layer', track: 'tracker' };
  const tracks = [], skipped = [];
  for (const track of comp.tracks) {
    if (!track.clips.length) continue;
    if (track.clips.includes(snap)) { skipped.push(`${track.name} (snap track)`); continue; }
    const other = track.clips.find((c) => c.kind !== 'media');
    if (other) { skipped.push(`${track.name} (${why[other.kind] ?? other.kind})`); continue; }
    tracks.push(track);
  }
  return { snap, clock, hits, tracks, skipped, songEnd };
}

/** Comp seconds of footage a clip can show from its current trim:
 * unlimited for stills, GIFs, loop-cycled and time-remapped clips. */
function footageAvail(clip) {
  if (!hasSource(clip) || clipTimeRemap(clip) || clipLoopSpan(clip)) return Infinity;
  const asset = assets.get(clip.assetId);
  if (asset?.kind !== 'video' || !(asset.duration > 0)) return Infinity;
  return Math.max(0, asset.duration - (clip.in ?? 0)) / clipRate(clip);
}

/** Plan the re-edit without touching the model. One group per sequence:
 * with `combine`, every picture clip in timeline order (ties: top track
 * first) going onto the top picture track; otherwise one group per track.
 * Each group: { track (where the cut lands), sources (tracks it empties),
 * orig, avail, plan }. */
function beatEditGroups(ctx, s) {
  return s.combine && ctx.tracks.length
    ? [{
      track: ctx.tracks[0],
      sources: ctx.tracks,
      clips: ctx.tracks.flatMap((t, ti) => t.clips.map((c) => ({ c, ti })))
        .sort((a, b) => a.c.start - b.c.start || a.ti - b.ti).map(({ c }) => c),
    }]
    : ctx.tracks.map((track) => ({
      track, sources: [track], clips: [...track.clips].sort((a, b) => a.start - b.start),
    }));
}

/** Plan one group (see beatEditGroups). */
function planBeatEditGroup(ctx, s, { track, sources, clips }, gi, seed) {
  const { clock, hits } = ctx;
  const bpb = clock.bpb;
  const orig = clips;
  let startBeat = s.start === 'song'
    ? Math.ceil(clock.beatAt(ctx.snap.start) / bpb - 1e-6) * bpb
    : Math.round(clock.beatAt(orig[0].start) / bpb) * bpb;
  for (let i = 0; i < 64 && clock.timeAt(startBeat) < -1e-6; i++) startBeat += bpb;
  const avail = orig.map(footageAvail);
  const plan = planBeatEdit({
    clock, lengths: lengthsInBeats(s.lengths, bpb), strategy: s.strategy, startBeat, hits,
    clips: orig.map((c, i) => ({ dur: c.dur, avail: avail[i] })),
    endTime: s.fill ? ctx.songEnd : null,
    pull: s.pull && hits.length > 0,
    seed: seed + gi * 7919,
    minDur: 1 / comp.fps,
  });
  return { track, sources, orig, avail, plan };
}

function planBeatEditTracks(ctx, s, seed) {
  return beatEditGroups(ctx, s).map((g, gi) => planBeatEditGroup(ctx, s, g, gi, seed));
}

/**
 * A blocking progress panel for work that runs in steps: a title, the steps
 * finished so far (✓), the current one with a bar (indeterminate while its
 * fraction is unknown) and a detail line, and the elapsed time. It fades in
 * after a beat (CSS), so a run that finishes quickly never flashes it.
 * The work must yield (`paint()`) between steps for the panel to update.
 * @returns {{step(key:string, label:string, frac?:number|null, detail?:string):void,
 *            action(label:string, fn:()=>void):void, close():void, closed:boolean}}
 */
function progressOverlay(title) {
  document.querySelector('.modal-wrap.busy-wrap')?.remove();
  const wrap = document.createElement('div');
  wrap.className = 'modal-wrap busy-wrap';
  wrap.innerHTML = `
    <div class="modal busy-modal" role="progressbar" aria-busy="true">
      <h3><span class="busy-spin"></span><span class="busy-title"></span></h3>
      <ol class="busy-steps"></ol>
      <div class="busy-bar indeterminate"><div class="busy-fill"></div></div>
      <div class="busy-foot"><span class="busy-detail"></span><span class="busy-time"></span></div>
      <div class="modal-actions busy-actions" hidden></div>
    </div>`;
  wrap.querySelector('.busy-title').textContent = title;
  document.body.appendChild(wrap);
  const $w = (sel) => wrap.querySelector(sel);
  const t0 = performance.now();
  const timer = setInterval(() => { $w('.busy-time').textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s`; }, 100);
  let cur = null;
  const ui = {
    closed: false,
    step(key, label, frac = null, detail = '') {
      if (ui.closed) return;
      if (cur?.dataset.key !== key) {
        cur?.classList.replace('now', 'done');
        cur = document.createElement('li');
        cur.dataset.key = key;
        cur.className = 'now';
        $w('.busy-steps').appendChild(cur);
      }
      cur.textContent = label;
      $w('.busy-bar').classList.toggle('indeterminate', frac == null);
      if (frac != null) $w('.busy-fill').style.width = `${(clamp(frac, 0, 1) * 100).toFixed(1)}%`;
      $w('.busy-detail').textContent = detail;
    },
    action(label, fn) {
      const b = document.createElement('button');
      b.className = 'btn';
      b.textContent = label;
      b.addEventListener('click', fn);
      $w('.busy-actions').hidden = false;
      $w('.busy-actions').appendChild(b);
    },
    close() {
      if (ui.closed) return;
      ui.closed = true;
      clearInterval(timer);
      wrap.remove();
    },
  };
  return ui;
}

/** Let the browser paint before the next step: a frame, or — in a
 * background tab, where frames stop — a timer. */
function paint() {
  return new Promise((resolve) => {
    let done = false;
    const go = () => { if (!done) { done = true; resolve(); } };
    requestAnimationFrame(() => setTimeout(go, 0));
    setTimeout(go, 60);
  });
}

let beatEditBusy = false;

/** Re-edit every picture track with settings `s`, behind a progress panel.
 * Resolves to whether it ran. */
async function applyBeatEdit(s) {
  if (beatEditBusy) { setStatus('cut to the beat is already running'); return false; }
  const ctx = beatEditContext();
  if (ctx.error) { setStatus(ctx.error); return false; }
  if (!lengthsInBeats(s.lengths, ctx.clock.bpb).length) { setStatus('cut to the beat: tick at least one length'); return false; }
  if (!ctx.tracks.length) {
    setStatus(`cut to the beat: no picture tracks to re-edit${ctx.skipped.length ? ` (left alone: ${ctx.skipped.join(', ')})` : ''}`);
    return false;
  }
  beatEditBusy = true;
  const ui = progressOverlay('Cutting to the beat');
  try {
    return await runBeatEdit(ctx, s, ui);
  } catch (e) {
    console.error('slangfx: cut to the beat failed:', e);
    setStatus(`cut to the beat failed — ${e?.message ?? e}`);
    return false;
  } finally {
    ui.close();
    beatEditBusy = false;
  }
}

async function runBeatEdit(ctx, s, ui) {
  const grid = comp.grid;
  ui.step('grid', 'Reading the beat grid', 0.02,
    `${ctx.snap.name} · ${gridSummary(grid)} · ${ctx.hits.length} kick/snare hits`);
  await paint();

  const seed = (Math.random() * 2 ** 31) >>> 0;
  const groups = beatEditGroups(ctx, s);
  const nClips = groups.reduce((n, g) => n + g.clips.length, 0);
  const plans = [];
  for (let gi = 0; gi < groups.length; gi++) {
    ui.step('plan', groups.length > 1 ? `Planning cuts — track ${gi + 1} of ${groups.length}` : 'Planning cuts',
      0.05 + 0.25 * (gi / groups.length),
      `${groups[gi].clips.length} clip${groups[gi].clips.length === 1 ? '' : 's'}${groups.length === 1 && ctx.tracks.length > 1 ? ` from ${ctx.tracks.length} tracks` : ''}`);
    await paint();
    plans.push(planBeatEditGroup(ctx, s, groups[gi], gi, seed));
  }

  const planned = plans.reduce((n, p) => n + p.plan.length, 0);
  ui.step('apply', `Cutting ${planned} shots`, 0.32, `${nClips} clips in`);
  await paint();
  let shots = 0, repeats = 0, dropped = 0, loops = 0, merged = 0;
  history.record(comp, () => {
    for (const { track, sources, orig, avail, plan } of plans) {
      if (!plan.length) continue;
      // The sequence lands on `track`; the other tracks it drew clips from
      // are emptied (and then removed with the other empty tracks).
      for (const t of sources) if (t !== track) { t.clips = []; merged++; }
      // A track holding the whole combined edit isn't its first clip's track.
      if (sources.length > 1) track.name = 'beat edit';
      const ins = orig.map((c) => c.in ?? 0);
      const used = new Set();
      track.clips = plan.map((e) => {
        let c = orig[e.clip];
        if (used.has(e.clip)) {
          // A repeat in "fill" is its own clip: new id, independent effects.
          c = structuredClone(c);
          c.id = uid('clip');
          reidEffects(c);
          repeats++;
        }
        used.add(e.clip);
        c.start = e.start;
        c.dur = e.dur;
        if (hasSource(c) && !clipTimeRemap(c) && !clipLoopSpan(c)) c.in = ins[e.clip] + e.offset * clipRate(c);
        if (e.dur > avail[e.clip] - e.offset + 1e-3) loops++;
        return c;
      });
      dropped += orig.length - used.size;
      shots += plan.length;
    }
    if (merged) removeEmptyTracks(comp);
    ensureDur(comp);
  });
  saveBeatEditSettings(s);

  ui.step('rebuild', 'Rebuilding the timeline', 0.45, `${shots} clips`);
  await paint();
  const jobBefore = audioDriveJob;
  setTime(Math.min(tCur, lastFrame(comp)));
  onModelChange({ structural: true });

  // Audio-reactive effects listen to the mix, and re-cut video clips carry
  // their own sound: when the edit changed it, the drivers re-analyze it —
  // the one step here that takes real time. It runs on its own either way;
  // the panel can let go of it and leave the readout to the status line.
  if (audioDriveJob && audioDriveJob !== jobBefore) {
    ui.action('Continue in background', () => ui.close());
    const show = () => {
      const p = audioDrive.progress;
      ui.step('audio', 'Re-analyzing audio for audio-reactive effects',
        0.6 + 0.4 * (p?.frac ?? 0), p?.text ?? 'the edit changed the sound the drivers hear');
    };
    show();
    const poll = setInterval(show, 100);
    try { await audioDriveJob; } finally { clearInterval(poll); }
  }
  ui.step('done', 'Done', 1);
  await paint();

  const strat = EDIT_STRATEGIES.find((x) => x.id === s.strategy)?.label ?? s.strategy;
  const notes = [
    merged && `${merged + 1} tracks combined into one`,
    repeats && `${repeats} repeats to fill the song`,
    dropped && `${dropped} clips past the song’s end removed`,
    loops && `${loops} shots longer than their footage (they loop)`,
    ctx.skipped.length && `left alone: ${ctx.skipped.join(', ')}`,
  ].filter(Boolean);
  const nTracks = plans.filter((p) => p.plan.length).length;
  setStatus(`cut to the beat: ${shots} shots on ${nTracks} track${nTracks === 1 ? '' : 's'} · ${strat}` +
    `${notes.length ? ` · ${notes.join(' · ')}` : ''} · Ctrl+Z undoes it`);
  return true;
}

/** The toolbar's ♩✂: the dialog, or (`again`) straight to the last settings. */
function beatEditAction({ again = false } = {}) {
  if (beatEditBusy) { setStatus('cut to the beat is already running'); return; }
  if (again) { applyBeatEdit(beatEditSettings()); return; }
  openBeatEditDialog();
}

function openBeatEditDialog() {
  const ctx = beatEditContext();
  if (ctx.error) { setStatus(ctx.error); return; }
  document.querySelector('.modal-wrap')?.remove();
  const s = beatEditSettings();
  const hasHits = ctx.hits.length > 0;
  if (!hasHits && s.strategy === 'music') s.strategy = DEFAULT_STRATEGY;

  const wrap = document.createElement('div');
  wrap.className = 'modal-wrap';
  wrap.innerHTML = `
    <div class="modal beat-edit">
      <h3>Cut to the beat</h3>
      <p class="retime-hint be-source"></p>
      <div class="be-label">Allowed lengths</div>
      <div class="be-lengths">${EDIT_LENGTHS.map((l) =>
    `<button type="button" class="btn be-len" data-id="${l.id}">${l.label}</button>`).join('')}</div>
      <div class="be-label">How each clip gets its length</div>
      <div class="be-strategies">${EDIT_STRATEGIES.map((x) => `
        <label class="retime-check be-strat${x.id === 'music' && !hasHits ? ' disabled' : ''}">
          <input type="radio" name="be-strat" value="${x.id}"${x.id === 'music' && !hasHits ? ' disabled' : ''}>
          <span><b>${x.label}</b><small>${x.id === 'music' && !hasHits ? 'needs drum hits — re-analyze the snap track' : x.hint}</small></span>
        </label>`).join('')}</div>
      <label class="retime-check"><input id="be-pull" type="checkbox"${hasHits ? '' : ' disabled'}>
        <span>Land cuts on kick &amp; snare hits${hasHits ? '' : ' (re-analyze for drum hits)'}</span></label>
      <label class="retime-check"><input id="be-combine" type="checkbox">
        <span>Combine into one sequence — every picture clip on one track, in timeline order</span></label>
      <label class="retime-check"><input id="be-fill" type="checkbox">
        <span>Fill the song — repeat the clips until the music ends</span></label>
      <label>Start at <select id="be-start">
        <option value="clip">each track’s first clip (nearest bar)</option>
        <option value="song">the song’s first bar</option>
      </select></label>
      <p class="retime-hint be-summary"></p>
      <div class="modal-actions">
        <span style="flex:1"></span>
        <button class="btn" id="be-cancel">Cancel</button>
        <button class="btn" id="be-apply">Cut to beat</button>
      </div>
    </div>`;
  document.body.appendChild(wrap);
  wrap.querySelector('.be-source').textContent = `${ctx.snap.name} · ${gridSummary(comp.grid)}`;

  const lenBtns = [...wrap.querySelectorAll('.be-len')];
  const pull = wrap.querySelector('#be-pull');
  const fill = wrap.querySelector('#be-fill');
  const combine = wrap.querySelector('#be-combine');
  const start = wrap.querySelector('#be-start');
  const summary = wrap.querySelector('.be-summary');
  const applyBtn = wrap.querySelector('#be-apply');
  const read = () => ({
    lengths: lenBtns.filter((b) => b.classList.contains('active')).map((b) => b.dataset.id),
    strategy: wrap.querySelector('input[name=be-strat]:checked')?.value ?? DEFAULT_STRATEGY,
    pull: pull.checked,
    fill: fill.checked,
    combine: combine.checked,
    start: start.value,
  });
  const refresh = () => {
    const cur = read();
    applyBtn.disabled = !cur.lengths.length || !ctx.tracks.length;
    const nClips = ctx.tracks.reduce((n, t) => n + t.clips.length, 0);
    const parts = [];
    if (!ctx.tracks.length) parts.push('no picture tracks to re-edit');
    else if (!cur.lengths.length) parts.push('tick at least one length');
    else {
      // A dry run (a fixed seed: a shuffle's count changes from run to run).
      const plans = planBeatEditTracks(ctx, cur, 1);
      const shots = plans.reduce((n, p) => n + p.plan.length, 0);
      const end = Math.max(...plans.map((p) => (p.plan.length ? p.plan.at(-1).start + p.plan.at(-1).dur : 0)));
      const nt = ctx.tracks.length;
      parts.push(`${nClips} clip${nClips === 1 ? '' : 's'} on ${nt} track${nt === 1 ? '' : 's'} → ${cur.strategy === 'random' ? '~' : ''}${shots} shots` +
        `${cur.combine && nt > 1 ? ' on one track' : ''}, ending ${fmtTimecode(end, comp.fps)}`);
    }
    if (ctx.skipped.length) parts.push(`left alone: ${ctx.skipped.join(', ')}`);
    summary.textContent = parts.join(' · ');
  };

  for (const b of lenBtns) {
    b.classList.toggle('active', s.lengths.includes(b.dataset.id));
    b.addEventListener('click', () => { b.classList.toggle('active'); refresh(); });
  }
  const radio = wrap.querySelector(`input[name=be-strat][value="${s.strategy}"]`);
  if (radio) radio.checked = true;
  pull.checked = s.pull && hasHits;
  fill.checked = s.fill;
  combine.checked = s.combine;
  start.value = s.start;
  wrap.addEventListener('change', refresh);
  start.addEventListener('keydown', (e) => e.stopPropagation());
  refresh();

  const close = () => { wrap.remove(); document.removeEventListener('keydown', onKey); };
  const apply = () => {
    const cur = read();
    if (!cur.lengths.length || !ctx.tracks.length) return;
    close();
    applyBeatEdit(cur);
  };
  const onKey = (e) => {
    if (e.key !== 'Escape' && e.key !== 'Enter') return;
    e.stopPropagation();
    if (e.key === 'Escape') close();
    else apply();
  };
  document.addEventListener('keydown', onKey);
  wrap.addEventListener('pointerdown', (e) => { if (e.target === wrap) close(); });
  wrap.querySelector('#be-cancel').addEventListener('click', close);
  applyBtn.addEventListener('click', apply);
  applyBtn.focus();
}

/* =====================================================================
 * Seamless-loop finder — the human editor's loop trick, automated.
 *
 * An editor loops a shot by hunting for two moments where both the
 * PICTURE and the MOTION match, cutting between them, and letting the
 * cut cycle. This does the same: frames become tiny RGB thumbnails, and
 * every candidate seam (i, j) is scored by how different the pair is
 * PLUS how different their successors are — the successor term is what
 * carries motion across the cut instead of just matching a pose. Scores
 * read against the clip's own median frame-to-frame change, so 1.00× is
 * literally "as smooth as ordinary playback". Scoring, choice and the seam
 * blend live in loop-seams.js. Applying sets clip.in + clip.loopSpan; the
 * clip then cycles that region for however long it is stretched, preview
 * and export alike. With "Blend the seam" on, Use bakes the loop into a
 * new video instead (bakeSeamlessLoop): the last frames crossfade into the
 * footage's own run-up to the first, and the audio does the same, so even
 * an imperfect seam (a generated clip's exposure drift) wraps cleanly.
 * =================================================================== */

const LOOP_FEAT_W = 32;          // thumbnail size: enough for composition,
const LOOP_FEAT_H = 18;          // blind to compression noise
const LOOP_MAX_SAMPLES = 300;    // coarse cap — ≤10s clips are frame-exact
const LOOP_MIN_SRC = 0.4;        // shortest loop worth offering (source s)
const LOOP_BLEND_SEC = 0.33;     // seam crossfade baked by "Blend the seam"

let loopJob = null;   // { cancel } while a finder walk owns the seeks

function seekElExact(el, t) {
  return new Promise((resolve) => {
    const guard = setTimeout(done, 1000);   // stuck-seek guard
    function done() { clearTimeout(guard); el.removeEventListener('seeked', done); resolve(); }
    el.addEventListener('seeked', done);
    el.currentTime = t;
  });
}

/** The element the finder samples: the all-intra scrub proxy when it can
 * be had (seeks land in milliseconds — a 300-frame walk takes seconds,
 * not minutes, on long-GOP sources), else the asset's own element. */
async function loopAnalysisElement(asset) {
  if (proxiesEnabled) {
    ensureScrubProxy(asset);
    await proxyQueue.catch(() => {});
    const p = asset.proxyEl;
    if (p) {
      if (p.readyState < 1) await new Promise((res) => {
        const timer = setTimeout(res, 3000);
        p.addEventListener('loadedmetadata', () => { clearTimeout(timer); res(); }, { once: true });
      });
      if (p.readyState >= 1) return p;
    }
  }
  return asset.el;
}

/** Downsampled RGB per source time; null when the job is cancelled. */
/** `job` is the finder walk this sampling belongs to: closing the finder
 * nulls the global loopJob, so a check against it would never see the
 * cancel and the walk would keep seeking under the restarted preview. */
async function sampleLoopFeatures(asset, times, onProgress, job = loopJob) {
  const canvas = new OffscreenCanvas(LOOP_FEAT_W, LOOP_FEAT_H);
  const c2d = canvas.getContext('2d', { willReadFrequently: true });
  let el = null;
  if (asset.kind === 'video') {
    el = await loopAnalysisElement(asset);
    if (!el.paused) el.pause();
  }
  const out = new Array(times.length);
  for (let k = 0; k < times.length; k++) {
    if (!job || job.cancel) return null;
    let handle;
    if (asset.kind === 'gif') {
      const local = loopSrc(times[k], asset.duration || 1);
      let idx = asset.frames.findIndex((f) => local < f.start + f.dur);
      if (idx < 0) idx = asset.frames.length - 1;
      handle = asset.frames[idx].bitmap;
    } else {
      const dur = Number.isFinite(el.duration) ? el.duration : (asset.duration ?? 0);
      const t = clamp(times[k], 0, Math.max(0, dur - 1 / 60));
      if (Math.abs(el.currentTime - t) > 1e-4 || el.readyState < 2) await seekElExact(el, t);
      handle = el;
    }
    try {
      c2d.drawImage(handle, 0, 0, LOOP_FEAT_W, LOOP_FEAT_H);
    } catch { /* frame not ready — keep the previous canvas contents */ }
    const d = c2d.getImageData(0, 0, LOOP_FEAT_W, LOOP_FEAT_H).data;
    const f = new Uint8Array(LOOP_FEAT_W * LOOP_FEAT_H * 3);
    for (let p = 0, q = 0; q < f.length; p += 4) { f[q++] = d[p]; f[q++] = d[p + 1]; f[q++] = d[p + 2]; }
    out[k] = f;
    onProgress?.(k + 1, times.length);
    if ((k & 7) === 7) await nextTask();   // keep the modal painting
  }
  return out;
}

/** Re-search a coarse candidate at frame granularity: fine grids around
 * both ends, best pair wins. Returns { ta, tb, r } or null on cancel. */
async function refineLoopSeam(asset, cand, step, base, range, minLoopSrc, onProgress, job = loopJob) {
  const fine = Math.max(1 / comp.fps, (2 * step) / 24);
  // ±step around the coarse cut, plus the seam window's two frames either
  // side (the motion terms) — clamped to the source, not the clip.
  const srcLen = asset.duration || range[1];
  const grid = (t0) => {
    const ts = [];
    for (let t = t0 - step - 2 * fine; t <= t0 + step + 2 * fine + 1e-9; t += fine)
      if (t >= 0 && t <= srcLen - 1 / 60) ts.push(t);
    return ts;
  };
  const gridA = grid(cand.ta);
  const gridB = grid(cand.tb);
  const total = gridA.length + gridB.length;
  const A = await sampleLoopFeatures(asset, gridA, (d) => onProgress?.(d, total), job);
  if (!A) return null;
  const B = await sampleLoopFeatures(asset, gridB, (d) => onProgress?.(gridA.length + d, total), job);
  if (!B) return null;
  let best = null;
  for (let u = 0; u < A.length; u++)
    for (let v = 0; v < B.length; v++) {
      if (gridB[v] - gridA[u] < minLoopSrc) continue;
      if (gridA[u] < range[0] - 1e-6 || gridB[v] > range[1] + 1e-6) continue;
      const r = seamScore(A, u, B, v, base);
      if (r !== null && (!best || r < best.r)) best = { ta: gridA[u], tb: gridB[v], r };
    }
  return best ?? cand;
}

/**
 * Bake the loop [ta, tb) of a video asset into a new video asset whose
 * wrap is blended (see loop-seams.js): frames are re-sampled at the comp's
 * fps over the loop, the seam crossfades over LOOP_BLEND_SEC into the
 * footage just outside the loop, and the audio gets the matching
 * equal-power crossfade. Returns { asset, span, blend } or null on cancel.
 */
/** The source's own frame rate, measured from presented frames during a
 * short muted play (rVFC mediaTime deltas, median, snapped to a standard
 * rate). Baking at the comp's rate instead would duplicate or drop source
 * frames — a judder every few frames. null when it can't be measured. */
async function measureVideoFps(el, from) {
  if (!('requestVideoFrameCallback' in HTMLVideoElement.prototype) || document.hidden) return null;
  const wasMuted = el.muted;
  el.muted = true;
  await seekElExact(el, from);
  const times = [];
  try {
    await new Promise((resolve) => {
      const guard = setTimeout(resolve, 2000);
      const onFrame = (_now, meta) => {
        times.push(meta.mediaTime);
        if (times.length >= 25) { clearTimeout(guard); resolve(); return; }
        el.requestVideoFrameCallback(onFrame);
      };
      el.requestVideoFrameCallback(onFrame);
      el.play().catch(() => { clearTimeout(guard); resolve(); });
    });
  } finally {
    el.pause();
    el.muted = wasMuted;
  }
  const d = [];
  for (let k = 1; k < times.length; k++) if (times[k] > times[k - 1]) d.push(times[k] - times[k - 1]);
  if (d.length < 4) return null;
  d.sort((a, b) => a - b);
  // Mean of the undropped deltas: mediaTime is often rounded to the ms, so
  // one delta can't tell 24 from 23.976, the average of many can.
  const med = d[d.length >> 1];
  const kept = d.filter((x) => x < med * 1.5);
  const fps = kept.length / kept.reduce((a, b) => a + b, 0);
  const std = [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60];
  const snap = std.reduce((best, s) => (Math.abs(s - fps) < Math.abs(best - fps) ? s : best));
  if (Math.abs(snap - fps) / snap < 0.015) return snap;
  return fps > 5 && fps < 241 ? Math.round(fps * 1000) / 1000 : null;
}

async function bakeSeamlessLoop(asset, ta, tb, job, prog) {
  const el = asset.el;
  if (!el.paused) el.pause();
  prog('measuring the frame rate…');
  const fps = (await measureVideoFps(el, ta)) ?? comp.fps;
  const srcLen = asset.duration || el.duration;
  const n = Math.max(2, Math.round((tb - ta) * fps));
  const dt = (tb - ta) / n;
  const pre = Math.floor(ta / dt + 1e-6);
  const post = Math.floor((srcLen - 1 / 60 - tb) / dt);
  const plan = blendPlan(n, Math.round(LOOP_BLEND_SEC / dt), pre, Math.max(0, post));
  const W = el.videoWidth || asset.w;
  const H = el.videoHeight || asset.h;
  // MP4 (H.264) wants even sizes; anything it can't take goes to WebM.
  let fmt = VIDEO_FORMATS.mp4;
  let codec = W % 2 || H % 2 ? null : await supportedCodec(fmt, W, H, fps);
  if (!codec) {
    fmt = VIDEO_FORMATS.webm;
    codec = await supportedCodec(fmt, W, H, fps);
  }
  if (!codec) throw new Error(`this browser cannot encode ${W}×${H} video`);

  // A hair past each sample time, so a seek never lands on the frame before.
  const at = (k) => clamp(ta + k * dt + 1e-3, 0, srcLen - 1 / 60);
  const grab = async (t) => {
    if (Math.abs(el.currentTime - t) > 1e-4 || el.readyState < 2) await seekElExact(el, t);
  };

  // Audio first (the muxer takes it before video, as the export does).
  let audioBuf = null;
  if (typeof AudioEncoder !== 'undefined') {
    prog('blending the sound…');
    const src = await decodeAssetAudio(asset).catch(() => null);
    if (src) {
      const sr = src.sampleRate;
      const a = Math.round(ta * sr);
      const len = Math.round(n * dt * sr);
      const b = a + len;
      const F = Math.round(plan.K * dt * sr);
      const side = plan.side === 'pre' && a - F >= 0 ? 'pre'
        : plan.side === 'post' && b + F <= src.length ? 'post' : null;
      if (b <= src.length) {
        audioBuf = new AudioBuffer({ length: len, numberOfChannels: src.numberOfChannels, sampleRate: sr });
        for (let c = 0; c < src.numberOfChannels; c++)
          audioBuf.copyToChannel(loopChannel(src.getChannelData(c), a, b, side ? F : 0, side), c);
      }
    }
  }

  const muxer = fmt.makeMuxer(
    { codec, width: W, height: H, fps: fmt === VIDEO_FORMATS.mp4 && !Number.isInteger(fps) ? undefined : fps },
    audioBuf && { channels: audioBuf.numberOfChannels, sampleRate: audioBuf.sampleRate },
  );
  if (audioBuf) {
    await encodeAudioTrack(muxer, audioBuf, job, fmt.audio);
    if (job.error) throw job.error;
  }

  // The footage mixed in at the seam, decoded up front (only K frames).
  const cnv = new OffscreenCanvas(W, H);
  const c2 = cnv.getContext('2d');
  const others = new Map();
  try {
    for (let k = 0; k < n; k++) {
      const { other, w } = blendWeight(k, n, plan);
      if (!w) continue;
      if (job.cancel) return null;
      await grab(at(k + other));
      others.set(k, await createImageBitmap(el));
    }
    const encoder = new VideoEncoder({
      output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
      error: (e) => { job.error = e; job.cancel = true; },
    });
    try {
      encoder.configure({ codec, width: W, height: H, bitrate: EXPORT_BITRATE, framerate: fps, ...(fmt.encoderExtra ?? {}) });
      const frameUs = 1e6 / fps;
      for (let k = 0; k < n; k++) {
        if (job.cancel) return null;
        await grab(at(k));
        c2.globalAlpha = 1;
        c2.drawImage(el, 0, 0, W, H);
        const o = others.get(k);
        if (o) {
          c2.globalAlpha = blendWeight(k, n, plan).w;
          c2.drawImage(o, 0, 0, W, H);
        }
        const frame = new VideoFrame(cnv, { timestamp: Math.round(k * frameUs), duration: Math.round(frameUs) });
        try { encoder.encode(frame, { keyFrame: k % Math.round(2 * fps) === 0 }); } finally { frame.close(); }
        while (encoder.encodeQueueSize > 8)
          await new Promise((r) => encoder.addEventListener('dequeue', r, { once: true }));
        if ((k & 3) === 3) prog(`baking the loop: frame ${k + 1}/${n}…`);
      }
      if (job.error) throw job.error;
      await encoder.flush();
    } finally {
      if (encoder.state !== 'closed') try { encoder.close(); } catch {}
    }
  } finally {
    for (const b of others.values()) b.close();
  }
  muxer.finalize();

  const stem = asset.name.replace(/\.[^.]+$/, '');
  const file = new File([muxer.target.buffer], `${stem} (loop).${fmt.ext}`, { type: fmt.mime });
  prog('adding the loop to the media bin…');
  const looped = await createAsset(file);
  idbSet(`asset:${looped.id}`, file)
    .catch((e) => setStatus(`⚠ could not store ${file.name}: it will be missing after a reload (${e?.message ?? e})`));
  ensureScrubProxy(looped);
  renderMediaBin();
  scheduleSave();
  const blend = plan.side
    ? `${plan.K}-frame crossfade into the footage ${plan.side === 'pre' ? 'before the start' : 'after the end'}`
    : 'no room to blend';
  return { asset: looped, span: n / fps, blend };
}

const loopSeamWord = (r) => (r <= LOOP_GOOD ? 'invisible' : r <= 2.5 ? 'subtle' : 'visible');

async function openLoopFinder(clip, mode = null) {
  if (rotoJob || offlineJob || loopJob) {
    setStatus('another job is running — finish or cancel it first');
    return;
  }
  const asset = assets.get(clip.assetId);
  if (!asset?.ready || (asset.kind !== 'video' && asset.kind !== 'gif')) {
    setStatus('loop finder: needs a video or gif clip');
    return;
  }
  const srcLen = asset.duration || 0;
  const rate = clipRate(clip);
  if (!Number.isFinite(srcLen) || srcLen <= 0.02) {
    setStatus('loop: source duration is unavailable or too short');
    return;
  }
  if (!mode) {
    pause();
    document.querySelector('.modal-wrap')?.remove();
    const wrap = document.createElement('div');
    wrap.className = 'modal-wrap';
    wrap.innerHTML = `
      <div class="modal loop-modal">
        <h3>Loop video</h3>
        <p class="retime-hint">Choose how this clip repeats.</p>
        <div class="loop-cands">
          <button class="btn" id="lf-seamless">Find seamless loop…</button>
          <button class="btn" id="lf-pingpong">Forward &amp; backward</button>
        </div>
        <p class="retime-hint">Forward &amp; backward plays the whole source from beginning to end, then back again. Extend the clip to repeat more.</p>
        <div class="modal-actions"><button class="btn" id="lf-cancel">Cancel</button></div>
      </div>`;
    const close = () => {
      wrap.remove();
      document.removeEventListener('keydown', onKey);
    };
    const onKey = (e) => {
      if (e.key === 'Escape') { e.stopPropagation(); close(); }
    };
    document.addEventListener('keydown', onKey);
    wrap.addEventListener('pointerdown', (e) => { if (e.target === wrap) close(); });
    wrap.querySelector('#lf-cancel').onclick = close;
    wrap.querySelector('#lf-seamless').onclick = () => { close(); openLoopFinder(clip, 'seamless'); };
    wrap.querySelector('#lf-pingpong').onclick = () => {
      const cycle = 2 * srcLen / rate;
      const cycles = Math.max(1, Math.round(clip.dur / cycle));
      history.record(comp, () => {
        clip.in = 0;
        clip.loopSpan = srcLen;
        clip.loopMode = 'pingpong';
        delete clip.loopPhase;
        clip.reversed = false;
        clip.dur = cycles * cycle;
        ensureDur(comp);
      });
      close();
      onModelChange({ structural: true });
      setTime(clamp(clip.start, 0, lastFrame(comp)));
      setStatus(`${clip.name}: forward & backward — stretch the clip to repeat more`);
    };
    document.body.appendChild(wrap);
    return;
  }
  const range = [clamp(clip.in, 0, srcLen), clamp(clip.in + clipSourceSpan(clip), 0, srcLen)];
  if (range[1] - range[0] < LOOP_MIN_SRC * 3) {
    setStatus('loop finder: clip is too short to loop');
    return;
  }
  pause();
  document.querySelector('.modal-wrap')?.remove();

  const wrap = document.createElement('div');
  wrap.className = 'modal-wrap';
  wrap.innerHTML = `
    <div class="modal loop-modal">
      <h3>Find seamless loop — ${clip.name}</h3>
      <p class="retime-hint" id="lf-status">analyzing…</p>
      <div class="loop-cands" id="lf-cands"></div>
      ${asset.kind === 'video' ? `<label class="retime-hint loop-blend" title="Bakes the loop into a new video in the media bin: the last frames crossfade into the footage just before the loop's start, and the sound crossfades too, so the wrap is seamless even when the cut isn't perfect. Off: the clip cycles the original footage with a hard cut.">
        <input type="checkbox" id="lf-blend" checked> Blend the seam: bakes a new loop video with a ${Math.round(LOOP_BLEND_SEC * 1000)} ms crossfade (picture and sound)
      </label>` : ''}
      <div class="modal-actions">
        <span class="retime-hint" id="lf-note" style="flex:1"></span>
        <button class="btn" id="lf-cancel">Cancel</button>
      </div>
    </div>`;
  document.body.appendChild(wrap);
  const statusEl = wrap.querySelector('#lf-status');
  const candsEl = wrap.querySelector('#lf-cands');
  const prog = (text) => { statusEl.textContent = text; };

  const job = (loopJob = { cancel: false });
  let snapshot = null;       // preview restore
  let touched = false;       // model was mutated (preview or apply)

  const restorePreview = () => {
    if (!snapshot) return;
    pause();
    clip.in = snapshot.in;
    if (snapshot.loopSpan === undefined) delete clip.loopSpan;
    else clip.loopSpan = snapshot.loopSpan;
    if (snapshot.loopMode === undefined) delete clip.loopMode;
    else clip.loopMode = snapshot.loopMode;
    if (snapshot.loopPhase === undefined) delete clip.loopPhase;
    else clip.loopPhase = snapshot.loopPhase;
    clip.dur = snapshot.dur;
    comp.dur = snapshot.compDur;
    setTime(Math.min(snapshot.t, lastFrame(comp)));
    snapshot = null;
  };
  const close = () => {
    job.cancel = true;
    loopJob = null;
    restorePreview();
    wrap.remove();
    document.removeEventListener('keydown', onKey);
    if (touched) onModelChange({ structural: true });
  };
  const onKey = (e) => {
    if (e.key !== 'Escape') return;
    e.stopPropagation();
    close();
  };
  document.addEventListener('keydown', onKey);
  wrap.addEventListener('pointerdown', (e) => { if (e.target === wrap) close(); });
  wrap.querySelector('#lf-cancel').addEventListener('click', close);

  /** Audition a candidate in place: cycle the clip and drop the playhead
   * just ahead of the seam so it crosses within a second. */
  const preview = (ta, tb) => {
    snapshot ??= { in: clip.in, loopSpan: clip.loopSpan, loopMode: clip.loopMode, loopPhase: clip.loopPhase, dur: clip.dur, compDur: comp.dur, t: tCur };
    touched = true;
    clip.in = ta;
    clip.loopSpan = tb - ta;
    delete clip.loopMode;
    delete clip.loopPhase;
    const cycle = (tb - ta) / rate;
    // Long enough to cross the seam a couple of times, whatever dur was.
    clip.dur = Math.max(snapshot.dur, Math.min(cycle * 2.5, 7200));
    ensureDur(comp);
    onModelChange({ structural: false, transient: true });
    timeline.render();
    const seam = clipReversed(clip)
      ? clip.start + (((clip.dur * rate) % (tb - ta)) || (tb - ta)) / rate
      : clip.start + cycle;
    setTime(clamp(seam - Math.min(0.8, cycle / 2), clip.start, lastFrame(comp)));
    play();
  };

  const apply = async (cand, step, base, minLoopSrc, btn) => {
    restorePreview();
    let final = cand;
    if (asset.kind === 'video' && step > 1.05 / comp.fps) {
      btn.disabled = true;
      job.busy = true;
      const fine = await refineLoopSeam(asset, cand, step, base, range, minLoopSrc,
        (d, t) => prog(`refining the cut to frame precision — ${d}/${t}…`), job)
        .finally(() => { job.busy = false; });
      if (job.cancel) return;
      if (fine) final = fine;
    }
    let baked = null;
    if (wrap.querySelector('#lf-blend')?.checked) {
      btn.disabled = true;
      job.busy = true;   // the bake owns the element's seeks too
      try {
        baked = await bakeSeamlessLoop(asset, final.ta, final.tb, job, prog);
      } catch (e) {
        console.error('loop bake failed:', e);
        prog(`blending failed (${e.message}); untick "Blend the seam" to use a plain cut`);
        btn.disabled = false;
        return;
      } finally {
        job.busy = false;
      }
      if (!baked || job.cancel) return;
    }
    touched = true;
    const span = baked ? baked.span : final.tb - final.ta;
    // End the clip exactly on a cycle boundary: whole loops read as
    // seamless, a partial tail ends mid-motion. Nearest multiple of the
    // clip's current length, never less than one full cycle.
    const cycle = span / rate;
    const cycles = Math.max(1, Math.round(clip.dur / cycle));
    history.record(comp, () => {
      if (baked) {
        clip.assetId = baked.asset.id;
        clip.in = 0;
      } else {
        clip.in = final.ta;
      }
      clip.loopSpan = span;
      delete clip.loopMode;
      delete clip.loopPhase;
      clip.dur = cycles * cycle;
      ensureDur(comp);
    });
    close();
    setTime(clamp(clip.start, 0, lastFrame(comp)));
    setStatus(`${clip.name}: cycles a ${span.toFixed(2)}s loop (seam ${loopSeamWord(final.r)}, `
      + `${final.r.toFixed(2)}×${baked ? `, ${baked.blend}` : ''}) — sized to ${cycles} ${cycles === 1 ? 'cycle' : 'cycles'}, `
      + `stretch the clip to repeat more`);
  };

  try {
    // Coarse pass over the footage the clip can reach, capped for speed.
    const N = Math.min(LOOP_MAX_SAMPLES,
      Math.max(24, Math.round((range[1] - range[0]) * comp.fps) + 1));
    const step = (range[1] - range[0]) / (N - 1);
    const times = Array.from({ length: N }, (_, k) => range[0] + k * step);
    job.busy = true;   // parks tick() — syncMedia must not fight the walk's seeks
    const feats = await sampleLoopFeatures(asset, times,
      (d, t) => prog(`sampling frames ${d}/${t}…`), job)
      .finally(() => { job.busy = false; });
    if (!feats || job.cancel) return;
    const minLoopSrc = Math.max(LOOP_MIN_SRC, 3 * step);
    prog('scoring seams…');
    const { picked, base } = await scoreLoopSeams(feats, Math.max(2, Math.round(minLoopSrc / step)),
      async (d, t) => {
        if ((d & 15) !== 15) return;
        prog(`scoring seams ${d}/${t}…`);
        await nextTask();
      });
    if (job.cancel) return;
    if (!picked.length) {
      prog('no workable seam — the footage never revisits itself');
      return;
    }

    prog('best seams found — 1.00× = as smooth as normal playback');
    wrap.querySelector('#lf-note').textContent =
      asset.kind === 'video' && step > 1.05 / comp.fps
        ? 'the chosen cut is refined to frame precision on use' : '';
    for (const p of picked) {
      const ta = times[p.i];
      const tb = times[p.j];
      const row = document.createElement('div');
      row.className = 'loop-cand';
      row.innerHTML = `
        <span class="loop-cand-main">${fmtTimecode((tb - ta) / rate, comp.fps)} loop
          <em>· seam ${loopSeamWord(p.r)} (${p.r.toFixed(2)}×) · from ${fmtTimecode(ta, comp.fps)}</em></span>
        <button class="btn" data-act="preview">Preview</button>
        <button class="btn" data-act="use">Use</button>`;
      row.querySelector('[data-act="preview"]').addEventListener('click', () => preview(ta, tb));
      row.querySelector('[data-act="use"]').addEventListener('click', (e) =>
        apply({ ta, tb, r: p.r }, step, base, minLoopSrc, e.currentTarget));
      candsEl.appendChild(row);
    }
  } catch (e) {
    console.error('loop finder failed:', e);
    prog(`analysis failed — ${e.message}`);
  }
}

/* =====================================================================
 * Project persistence — the autosave, named projects and media blobs all
 * live in IndexedDB. (The autosave used to be localStorage, whose ~5 MB
 * quota a couple of painted masks could exhaust — after which every save
 * failed silently.) The legacy localStorage slot is still read on boot.
 * =================================================================== */

/* One shared connection (opening one per call piled up connections and
 * made every write wait on an async open — fatal for the unload flush,
 * which must start its transaction synchronously). */
let idbPromise = null;
let idbHandle = null;   // the open connection, once it is

function idbOpen() {
  idbPromise ??= new Promise((resolve, reject) => {
    const r = indexedDB.open('lowkey-studio', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('media');
    r.onsuccess = () => {
      const db = r.result;
      // Another tab deleting or upgrading the database: let it, and
      // reconnect on the next call.
      db.onversionchange = () => { db.close(); idbPromise = idbHandle = null; };
      idbHandle = db;
      resolve(db);
    };
    r.onerror = () => { idbPromise = null; reject(r.error); };
  });
  return idbPromise;
}

async function idbSet(key, val) {
  const db = await idbOpen();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('media', 'readwrite');
    tx.objectStore('media').put(val, key);
    tx.oncomplete = resolve;
    tx.onerror = () => reject(tx.error);
  });
}

async function idbGet(key) {
  const db = await idbOpen();
  return new Promise((resolve, reject) => {
    const rq = db.transaction('media', 'readonly').objectStore('media').get(key);
    rq.onsuccess = () => resolve(rq.result);
    rq.onerror = () => reject(rq.error);
  });
}

async function idbDelete(key) {
  const db = await idbOpen();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('media', 'readwrite');
    tx.objectStore('media').delete(key);
    tx.oncomplete = resolve;
    tx.onerror = () => reject(tx.error);
  });
}

const AUTOSAVE_KEY = 'autosave';   // idb key of the current session
let saveTimer = null;
let saveChain = Promise.resolve();  // saves land in the order they were taken
let saveError = null;               // last autosave failure, shown until one succeeds
let restoring = false;              // applyProjectData in flight: the comp is half-built
let saveAfterRestore = false;
let legacyAutosaveCleared = false;

function scheduleSave() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveProject, 700);
}

// Closing or reloading inside the debounce window must not drop the edit.
// Chrome aborts IndexedDB writes issued while the page is being torn down
// (verified: even an explicitly committed put from pagehide is lost on
// reload), so the final save goes to a localStorage journal — synchronous,
// it survives teardown. Boot restores whichever of journal and autosave is
// newer; the next IndexedDB save clears the journal. A payload too big for
// localStorage (several large painted masks) falls back to a best-effort
// IndexedDB write — at worst the last 700 ms of edits.
const UNLOAD_JOURNAL_KEY = 'lowkey-studio.unload-journal';
function flushSaveNow() {
  if (!saveTimer || restoring) return;
  clearTimeout(saveTimer);
  saveTimer = null;
  let json;
  try {
    json = projectJSON({ savedAt: Date.now() });
  } catch (e) {
    console.error('slangfx: final autosave failed:', e);
    return;
  }
  try {
    localStorage.setItem(UNLOAD_JOURNAL_KEY, json);
    return;
  } catch {
    // Over quota: fall through to IndexedDB.
  }
  try {
    idbHandle?.transaction('media', 'readwrite').objectStore('media').put(json, AUTOSAVE_KEY);
  } catch (e) {
    console.error('slangfx: final autosave failed:', e);
  }
}
addEventListener('pagehide', flushSaveNow);
document.addEventListener('visibilitychange', () => { if (document.hidden) flushSaveNow(); });

function reportSaveError(e) {
  saveError = e;
  console.error('slangfx: autosave failed:', e);
  setStatus(`⚠ autosave failed — ${e?.message ?? e}. Your latest changes are not stored yet.`);
  updateProjectButton();
}

/** The current session's saved payload: the newer of the IndexedDB
 * autosave and the unload journal, else the legacy localStorage slot
 * (projects saved before the move). */
async function readAutosave() {
  let saved = null;
  try {
    const raw = await idbGet(AUTOSAVE_KEY);
    if (raw) saved = typeof raw === 'string' ? JSON.parse(raw) : raw;
  } catch (e) {
    console.warn('slangfx: could not read autosave:', e);
  }
  let journal = null;
  try { journal = JSON.parse(localStorage.getItem(UNLOAD_JOURNAL_KEY)); } catch {}
  if (journal?.comp && (journal.savedAt ?? 0) > (saved?.savedAt ?? 0)) return journal;
  if (saved) return saved;
  try { return JSON.parse(localStorage.getItem(PROJECT_KEY)); } catch { return null; }
}

function serializeMaskState(m) {
  if (!m?.nodes?.length) return null;
  return {
    opacity: m.opacity ?? 1,
    invert: !!m.invert,
    expand: m.expand ?? 0,
    feather: m.feather ?? 0,
    nodes: m.nodes.map((n) => {
      const out = {
        id: n.id, kind: n.kind, enabled: n.enabled !== false,
        blend: n.blend, invert: !!n.invert, strength: n.strength ?? 1,
      };
      if (n.kind === 'paint') {
        out.dataURL = n.source.toDataURL('image/png');
      } else if (n.kind === 'key') {
        out.keyColor = n.keyColor;
        out.similarity = n.similarity;
        out.smoothness = n.smoothness;
        out.sourceClipId = n.sourceClipId ?? null;
      } else if (n.kind === 'layer') {
        out.sourceClipId = n.sourceClipId ?? null;
        out.channel = n.channel;
      } else if (n.kind === 'roto') {
        out.sourceClipId = n.sourceClipId ?? null;
        out.engine = n.engine ?? 'auto';
        out.region = n.region ? [...n.region] : null;
        out.query = n.query ?? null;
        out.prompts = (n.prompts ?? []).map((g) => ({ t: g.t, points: g.points.map((p) => ({ ...p })) }));
        out.seq = n.seq ? { ...n.seq } : null;
        out.track = n.track
          ? { ...n.track, samples: n.track.samples.map((s) => (s ? [...s] : null)) }
          : null;
        out.trackClipId = n.trackClipId ?? null;
        out.trackOnly = !!n.trackOnly;
      }
      return out;
    }),
  };
}

/** Rebuild runtime mask nodes from a persisted clip.mask (legacy single
 * painted mask included). Async: paint dataURLs decode through <img>. */
async function loadMaskNodes(maskModel) {
  const saved = maskModel.nodes
    ?? (maskModel.dataURL
      ? [{ id: uid(), kind: 'paint', enabled: true, blend: 'add', invert: false, strength: 1, dataURL: maskModel.dataURL }]
      : []);
  const nodes = [];
  for (const n of saved) {
    const node = { ...n };
    delete node.dataURL;
    if (n.kind === 'paint') {
      node.source = makeMaskCanvas();
      if (n.dataURL) {
        const img = new Image();
        await new Promise((res) => { img.onload = res; img.onerror = res; img.src = n.dataURL; });
        if (img.width) {
          const ctx2d = node.source.getContext('2d');
          ctx2d.clearRect(0, 0, node.source.width, node.source.height);
          ctx2d.drawImage(img, 0, 0, node.source.width, node.source.height);
        }
      }
    }
    prepareMaskNode(node);
    nodes.push(node);
  }
  return nodes;
}

/** Hydrate every clip's persisted mask into the live clipMasks registry.
 * Both kinds load up front: an fx clip's group mask must exist before the
 * chain builds, or the engine would compile the stack without it. */
async function loadClipMasks() {
  for (const track of comp.tracks)
    for (const clip of track.clips) {
      if (!clip.mask) continue;
      // Legacy single painted mask → a one-node stack (white base + painted
      // canvas added over black composes to the identical result).
      const nodes = await loadMaskNodes(clip.mask);
      if (!nodes.length) continue;
      clipMasks.set(clip.id, {
        opacity: clip.mask.opacity ?? 1, invert: !!clip.mask.invert,
        expand: clip.mask.expand ?? 0, feather: clip.mask.feather ?? 0,
        nodes,
      });
      if (clip.kind === 'media') buildMediaMaskGpu(clip.id);
    }
  // Hydrated: clipMasks is the truth from here on (projectJSON serializes
  // it into every save). The persisted copies leave the live comp, or every
  // undo snapshot — a JSON copy of the comp — would carry each painted
  // mask's PNG again.
  for (const track of comp.tracks)
    for (const clip of track.clips) if (clip.mask) clip.mask = null;
  masksLoaded = true;
  chainDirty = true;
}

function projectPayload() {
  const assetMeta = [...assets.values()].map((a) => ({ id: a.id, name: a.name, kind: a.kind }));
  // Media that failed to restore stays in the project: its blob may load
  // next time, and dropping it would orphan its clips for good.
  for (const meta of offlineAssets.values())
    if (!assets.has(meta.id)) assetMeta.push(meta);
  return { comp, assets: assetMeta, t: tCur, name: projectName };
}

/** The project as JSON. Live mask state (painted canvases + node params)
 * is serialized straight into the output — clipMasks is authoritative for
 * every clip touched this session; one missing from it keeps what it loaded
 * with. It used to be written into the live comp first, so every undo
 * snapshot (a JSON copy of the comp, up to 100 kept) carried every painted
 * mask's PNG. */
function projectJSON(extra = {}) {
  const clips = new Set(comp.tracks.flatMap((tr) => tr.clips));
  return JSON.stringify({ ...projectPayload(), ...extra }, (key, value) => {
    if (!clips.has(value)) return value;
    const m = clipMasks.get(value.id);
    if (m) return { ...value, mask: serializeMaskState(m) };
    return masksLoaded ? { ...value, mask: null } : value;
  });
}

/** Write the autosave. The payload is taken NOW (synchronously); the
 * IndexedDB write queues behind any earlier one, so saves can't land out
 * of order. Returns the queued write. */
function saveProject() {
  clearTimeout(saveTimer);
  saveTimer = null;
  if (restoring) { saveAfterRestore = true; return saveChain; }
  let json;
  try {
    json = projectJSON({ savedAt: Date.now() });
  } catch (e) {
    reportSaveError(e);
    return saveChain;
  }
  saveChain = saveChain.then(() => idbSet(AUTOSAVE_KEY, json)).then(() => {
    // Newer than any unload journal now.
    try { localStorage.removeItem(UNLOAD_JOURNAL_KEY); } catch {}
    if (saveError) {
      saveError = null;
      updateProjectButton();
      setStatus('autosave is working again');
    }
    if (!legacyAutosaveCleared) {
      legacyAutosaveCleared = true;
      try { localStorage.removeItem(PROJECT_KEY); } catch {}
    }
  }, reportSaveError);
  return saveChain;
}

/** Media the project references whose blob didn't load (id -> meta). */
const offlineAssets = new Map();
const rehydrateTried = new Set();   // asset ids already retried this project

/** Clips can come back pointing at an asset that is no longer loaded —
 * undo of "remove media", or an offline asset. Reload each from its blob
 * (once per project; a blob that fails stays offline). */
function rehydrateMissingAssets() {
  for (const track of comp.tracks)
    for (const clip of track.clips) {
      const id = clip.assetId;
      if (!id || assets.has(id) || rehydrateTried.has(id) || /^(shape|depth):/.test(String(id))) continue;
      rehydrateTried.add(id);
      idbGet(`asset:${id}`)
        .then((file) => (file ? createAsset(file, id) : null))
        .then((asset) => {
          if (!asset) return;
          offlineAssets.delete(id);
          timeline.render();
          renderInspector();
          renderMediaBin();
          scheduleSave();
        })
        .catch((e) => console.warn('slangfx: could not reload media', id, e));
    }
}

/** Give a split half or a duplicate its own copy of the source clip's mask
 * stack. Masks live in clipMasks keyed by clip id, so a new id started
 * unmasked — and the next save wrote its mask away. Nodes get fresh ids
 * (they key GPU state and roto storage); a node sourced from the clip
 * itself (a key or roto on its own pixels) follows to the new clip. */
function cloneClipMask(fromId, toId) {
  const m = clipMasks.get(fromId);
  if (!m?.nodes?.length || clipMasks.has(toId)) return;
  const nodes = m.nodes.map((n) => {
    const node = {};
    for (const [k, v] of Object.entries(n)) {
      if (k.startsWith('_') || k === 'source' || k === 'view' || k === 'active') continue;
      node[k] = (v && typeof v === 'object') ? structuredClone(v) : v;
    }
    node.id = uid();
    if (node.sourceClipId === fromId) node.sourceClipId = toId;
    if (n.kind === 'paint') {
      node.source = makeMaskCanvas();
      node.source.getContext('2d').drawImage(n.source, 0, 0);
    }
    if (n.kind === 'roto' && n.seq) {
      // The analyzed frames are keyed by source time, so both halves can
      // use the same matte sequence — copy the stored record.
      node._rotoLoad = idbGet(rotoStoreKey(n))
        .then((rec) => (rec ? idbSet(rotoStoreKey(node), rec).then(() => rec) : null))
        .then((rec) => (node._rotoBlobs = rec?.blobs ?? null))
        .catch(() => null);
    }
    prepareMaskNode(node);
    return node;
  });
  clipMasks.set(toId, {
    opacity: m.opacity ?? 1, invert: !!m.invert,
    expand: m.expand ?? 0, feather: m.feather ?? 0, nodes,
  });
  if (findClip(comp, toId)?.clip.kind === 'media') buildMediaMaskGpu(toId);
  else markChainDirty();
}

/** Release one asset's runtime handles (element, proxy, bitmaps, texture). */
function disposeAsset(a) {
  if (a.el) { a.el.pause(); a.el.remove(); }
  for (const inst of a.instances?.values() ?? []) disposeMediaInstance(inst);
  a.instances?.clear();
  if (a.proxyEl) {
    a.proxyEl.pause();
    try { URL.revokeObjectURL(a.proxyEl.src); } catch {}
    a.proxyEl.remove();
  }
  for (const f of a.frames ?? []) f.bitmap.close();
  a.texture?.destroy();
  if (a.kind === 'splat') {
    for (const [clipId, r] of splatRenderers)
      if (r.assetId === a.id) { r.destroy(); splatRenderers.delete(clipId); }
    a.gpu?.destroy();
  }
  try { URL.revokeObjectURL(a.url); } catch {}
}

/** Drop every runtime handle for the current project's media assets. */
function unloadAssets() {
  for (const a of assets.values()) disposeAsset(a);
  assets.clear();
}

/** Make `data` ({comp, assets, t, name}) the current project. */
async function applyProjectData(data) {
  // No autosave while the comp is half-built: a pending save firing mid-
  // restore would store the new comp with only the assets loaded so far.
  clearTimeout(saveTimer);
  saveTimer = null;
  restoring = true;
  try {
    await applyProjectDataInner(data);
  } finally {
    restoring = false;
    if (saveAfterRestore) { saveAfterRestore = false; scheduleSave(); }
  }
}

async function applyProjectDataInner(data) {
  stopSplatNav();
  for (const r of splatRenderers.values()) r.destroy();
  splatRenderers.clear();
  for (const id of [...depthRenderers.keys()]) destroyDepthRenderer(id);
  depthStores.clear();
  stopMaskEdit();
  stopRotoEdit();
  if (rotoJob) rotoJob.cancel = true;   // the clips it reads are going away
  document.getElementById('demo-card')?.remove();
  unloadAssets();
  offlineAssets.clear();
  rehydrateTried.clear();
  for (const clipId of [...mediaChains.keys()]) destroyMediaChain(clipId);
  for (const clipId of [...audioChains.keys()]) destroyAudioChain(clipId);
  fxSpecs.clear();
  paramMetaCache.clear();
  masksLoaded = false;
  for (const clipId of [...clipMasks.keys()]) destroyClipMask(clipId);
  parkedMasks.clear();
  for (const [id, t] of matteTargets) { t.tex.destroy(); matteTargets.delete(id); }
  comp = migrateComp(data.comp);
  removeEmptyTracks(comp);
  projectName = data.name ?? null;
  tCur = clamp(data.t ?? 0, 0, lastFrame(comp));
  history.reset();
  chainKey = '';
  chainDirty = true;
  fx.layers = [];

  await loadClipMasks();

  // Shape clips regenerate their textures from the model — no stored blobs.
  reconcileShapeAssets();
  reconcileDepthAssets();

  // Restore assets in parallel; a missing or unloadable one must not block
  // the app — its clips simply render as offline until re-imported. Every
  // asset the project carries comes back, clips or not: the media bin
  // holds imports that haven't been placed yet.
  await Promise.allSettled((data.assets ?? [])
    .filter((meta) => meta.kind !== 'shape' && meta.kind !== 'depth')
    .map(async (meta) => {
      try {
        const file = await idbGet(`asset:${meta.id}`);
        if (!file) throw new Error(`missing media blob for ${meta.name}`);
        await createAsset(file, meta.id);
      } catch (e) {
        offlineAssets.set(meta.id, { id: meta.id, name: meta.name, kind: meta.kind, offline: true });
        throw e;
      }
    })).then((results) => {
      const failed = results.filter((r) => r.status === 'rejected');
      for (const f of failed) console.warn('slangfx: asset restore failed:', f.reason);
      if (failed.length) setStatus(`${failed.length} media item(s) could not be restored — re-import them`);
    });

  await applyCompSize();
  setTime(tCur);
  syncAudioDrive();   // restored projects may carry audio drivers
  refreshDropHint();
  updateProjectButton();
  timeline?.zoomFit();
  timeline?.render();
  renderInspector();
  renderMediaBin();
}

async function restoreProject() {
  const data = await readAutosave();
  if (data?.comp) {
    setStatus('restoring project…');
    await applyProjectData(data);
  } else {
    await loadDemoProject();
    masksLoaded = true;   // built in memory, nothing persisted to hydrate
  }
  if (comp._demo) showDemoCard();
}

/* =====================================================================
 * External launch — a host app can open the studio with media already
 * imported via ?import=<JSON [{url, name, type?, saveUrl?}]>; each url is
 * fetched against this origin and fed through the normal import pipeline.
 * An entry with saveUrl enables edit-and-save: the offline render is PUT
 * back to that url, overwriting the original file. (The Electron viewer
 * uses this: it serves the studio over studio:// and points entries at
 * local-file routes on the same origin.)
 * =================================================================== */

/** Fit an auto-sized comp's duration to its content (never below one frame).
 * Used by the edit-and-save flow so a 2s source doesn't render as the 12s
 * default comp with trailing black — and so trimming a clip shorter also
 * shortens the saved file. A manually-set duration (⚙ Comp) is respected. */
function fitDurToContent() {
  if (!comp._autoSize || comp.autoDuration === false) return;
  let end = 0;
  for (const track of comp.tracks)
    for (const clip of track.clips) end = Math.max(end, clipEnd(clip));
  if (end > 0) comp.dur = Math.max(1 / comp.fps, Math.round(end * comp.fps) / comp.fps);
}

async function collectLaunchImports(given = null) {
  let entries = given;
  if (!entries) {
    try { entries = JSON.parse(new URLSearchParams(location.search).get('import')); } catch {}
  }
  if (!Array.isArray(entries)) return { files: [], saveBack: null };
  const files = [];
  let saveBack = null;
  for (const entry of entries) {
    if (!entry?.url || !entry?.name) continue;
    try {
      setStatus(`fetching ${entry.name}…`);
      const res = await fetch(entry.url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      files.push(new File([blob], entry.name, { type: entry.type || blob.type }));
      // saveName covers targets that differ from the import (an image saves
      // as a video alongside the original: photo.jpg → photo.mp4).
      if (entry.saveUrl && !saveBack)
        saveBack = { url: entry.saveUrl, name: entry.saveName ?? entry.name };
    } catch (e) {
      console.warn('slangfx: launch import failed:', entry.url, e);
    }
  }
  return { files, saveBack };
}

/** Boot-time counterpart of stashCurrent(): a launch import is about to
 * replace the autosave slot, but the previous session only exists in
 * storage (nothing is loaded yet), so stash the raw payload straight into
 * the named-project store. Media blobs already live in IndexedDB keyed by
 * asset id, shared across projects — only the JSON needs copying. */
async function stashAutosavedProject() {
  const data = await readAutosave();
  if (!data?.comp || data.comp._demo) return;
  if (!data.comp.tracks?.some((t) => t.clips?.length)) return;
  const name = data.name ?? `Untitled ${new Date().toLocaleString()}`;
  try {
    await idbSet(`project:${name}`, JSON.stringify(data));
    const idx = projectIndex().filter((p) => p.name !== name);
    idx.unshift({ name, savedAt: Date.now() });
    localStorage.setItem(PROJECT_INDEX_KEY, JSON.stringify(idx));
  } catch (e) {
    console.warn('slangfx: could not stash previous session:', e);
  }
}

/* =====================================================================
 * Onboarding — first boot (no saved project) lands in a live demo comp:
 * an image clip with a keyframed slow zoom and a CRT effect over it, so
 * the first thing a new user sees is media + effects + keyframes already
 * working. A card offers the jump to a fresh project.
 * =================================================================== */

const DEMO_IMAGE = 'demo/seagull.jpg';   // bundled, pre-sized to 1280×720

async function loadDemoProject() {
  let asset;
  try {
    const res = await fetch(DEMO_IMAGE);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const file = new File([await res.blob()], 'seagull.jpg', { type: 'image/jpeg' });
    asset = await createAsset(file);
    idbSet(`asset:${asset.id}`, file).catch(() => {});
  } catch (e) {
    // No demo asset (or it failed to decode) — boot into the empty comp.
    console.warn('slangfx: demo project unavailable:', e);
    return;
  }
  setStatus('loading demo project…');
  comp.width = asset.w;
  comp.height = asset.h;
  comp.dur = 12;

  const media = newMediaClip(comp, asset, 0, comp.dur);
  // Slow push-in — keyframes visible on the timeline out of the box.
  for (const k of ['scaleX', 'scaleY']) {
    upsertKey(media.props[k], 0, 100);
    upsertKey(media.props[k], comp.dur, 108);
  }
  const mediaTrack = newTrack(media.name);
  mediaTrack.clips.push(media);

  const fxClip = newFxClip(
    { fxKind: 'preset', path: 'shaders/crt/crt-tv/crt-tv.slangp', label: 'crt-tv' },
    0, comp.dur);
  const fxTrack = newTrack(fxClip.name);
  fxTrack.clips.push(fxClip);

  comp.tracks = [fxTrack, mediaTrack];   // fx above the media it styles
  comp._demo = true;
  scheduleSave();
}

function showDemoCard() {
  if (document.getElementById('demo-card')) return;
  const card = document.createElement('div');
  card.id = 'demo-card';
  card.innerHTML = `
    <h3>👋 Welcome to Lowkey Studio</h3>
    <p>This demo comp is live: an image clip with a slow keyframed zoom and
    a CRT effect layered over it. Press <b>Space</b> to play, click a clip
    to tweak it in the inspector — or start clean.</p>
    <div class="demo-actions">
      <button class="btn primary" id="demo-new">Start a new project</button>
      <button class="btn" id="demo-keep">Explore the demo</button>
    </div>`;
  $('preview-wrap').appendChild(card);
  card.querySelector('#demo-new').addEventListener('click', async () => {
    card.remove();
    await newProject();
  });
  card.querySelector('#demo-keep').addEventListener('click', () => {
    delete comp._demo;      // card stays dismissed on future reloads
    scheduleSave();
    card.remove();
  });
}

/* =====================================================================
 * Project management — named projects live in IndexedDB (media blobs are
 * already there, shared across projects by asset id); a recents index
 * lives in localStorage. The autosave slot keeps working as the "current
 * session" and restores on reload.
 * =================================================================== */

const PROJECT_INDEX_KEY = 'lowkey-studio.projects.index';

function projectIndex() {
  try { return JSON.parse(localStorage.getItem(PROJECT_INDEX_KEY)) ?? []; }
  catch { return []; }
}

function updateProjectButton() {
  const btn = $('btn-project');
  btn.textContent = `☰ ${projectName ?? 'untitled'}${saveError ? ' ⚠' : ''}`;
  btn.title = saveError ? `Autosave failed: ${saveError?.message ?? saveError}` : '';
  document.title = `${projectName ?? 'untitled'} — Lowkey Studio`;
  updateSaveBackButton();
}

/** Edit-and-save: visible only when the current comp was launched by a host
 * app with a writable original (comp._saveBack rides in the project data). */
function updateSaveBackButton() {
  const btn = $('btn-save-back');
  const target = comp._saveBack;
  btn.hidden = !target;
  if (target)
    btn.title = `Render the comp and save it to ${target.name}, replacing that file if it exists`;
}

function relTimeLabel(ts) {
  const d = Date.now() - ts;
  if (d < 60_000) return 'just now';
  if (d < 3_600_000) return `${Math.round(d / 60_000)}m ago`;
  if (d < 86_400_000) return `${Math.round(d / 3_600_000)}h ago`;
  return new Date(ts).toLocaleDateString();
}

async function saveNamedProject(name, { silent = false } = {}) {
  if (comp._demo) {          // explicitly saved → it's the user's project now
    delete comp._demo;
    document.getElementById('demo-card')?.remove();
  }
  projectName = name;
  saveProject();                       // autosave slot follows the name too
  await idbSet(`project:${name}`, projectJSON());
  const idx = projectIndex().filter((p) => p.name !== name);
  idx.unshift({ name, savedAt: Date.now() });
  try { localStorage.setItem(PROJECT_INDEX_KEY, JSON.stringify(idx)); } catch {}
  updateProjectButton();
  if (!silent) setStatus(`saved project '${name}'`);
}

/** Never lose work: before switching away, silently save the current comp
 * (auto-naming it if it was never saved). The onboarding demo is not the
 * user's work — leaving it must not clutter the projects list. */
async function stashCurrent() {
  if (comp._demo) return;
  if (!comp.tracks.some((t) => t.clips.length)) return;
  const name = projectName ?? `Untitled ${new Date().toLocaleString()}`;
  await saveNamedProject(name, { silent: true });
}

/** Project switches run one at a time: two interleaved restores would mix
 * both projects' assets and could stash a half-loaded comp. */
let projectBusy = false;
async function projectSwitch(fn) {
  if (projectBusy) { setStatus('still switching projects — one moment'); return; }
  projectBusy = true;
  try { await fn(); } finally { projectBusy = false; }
}

async function openProject(name) {
  return projectSwitch(() => openProjectNow(name));
}

async function openProjectNow(name) {
  const raw = await idbGet(`project:${name}`);
  if (!raw) { setStatus(`project '${name}' not found`); return; }
  await stashCurrent();
  setStatus(`opening '${name}'…`);
  const data = typeof raw === 'string' ? JSON.parse(raw) : raw;
  data.name = name;
  await applyProjectData(data);
  scheduleSave();
  setStatus(`opened '${name}'`);
}

async function newProject() {
  return projectSwitch(newProjectNow);
}

async function newProjectNow() {
  await stashCurrent();
  const fresh = newComp({ width: 1280, height: 720, fps: 30, dur: 12 });
  fresh._autoSize = true;
  await applyProjectData({ comp: fresh, assets: [], t: 0, name: null });
  scheduleSave();
  setStatus('new project');
}

/** Small name dialog (no window.prompt — it blocks the page). */
function promptName(defaultVal = '') {
  return new Promise((resolve) => {
    const wrap = document.createElement('div');
    wrap.className = 'modal-wrap';
    wrap.innerHTML = `
      <div class="modal">
        <h3>Save project</h3>
        <label>Name <input id="pn-name" type="text" spellcheck="false"></label>
        <div class="modal-actions">
          <span style="flex:1"></span>
          <button class="btn" id="pn-cancel">Cancel</button>
          <button class="btn" id="pn-save">Save</button>
        </div>
      </div>`;
    document.body.appendChild(wrap);
    const input = wrap.querySelector('#pn-name');
    input.value = defaultVal;
    const done = (v) => { wrap.remove(); resolve(v); };
    wrap.addEventListener('pointerdown', (e) => { if (e.target === wrap) done(null); });
    wrap.querySelector('#pn-cancel').addEventListener('click', () => done(null));
    wrap.querySelector('#pn-save').addEventListener('click', () => done(input.value.trim() || null));
    input.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter') done(input.value.trim() || null);
      if (e.key === 'Escape') done(null);
    });
    input.focus();
    input.select();
  });
}

/** In-app confirmation dialog (window.confirm blocks the page). */
function confirmDialog({ title = 'Are you sure?', message = '', confirmLabel = 'Delete' } = {}) {
  return new Promise((resolve) => {
    const wrap = document.createElement('div');
    wrap.className = 'modal-wrap';
    wrap.innerHTML = `
      <div class="modal">
        <h3></h3>
        <p class="confirm-msg"></p>
        <div class="modal-actions">
          <span style="flex:1"></span>
          <button class="btn" data-a="cancel">Cancel</button>
          <button class="btn btn-danger" data-a="ok"></button>
        </div>
      </div>`;
    wrap.querySelector('h3').textContent = title;
    wrap.querySelector('.confirm-msg').textContent = message;
    wrap.querySelector('[data-a=ok]').textContent = confirmLabel;
    const done = (v) => {
      wrap.remove();
      document.removeEventListener('keydown', onKey);
      resolve(v);
    };
    const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); done(false); } };
    document.addEventListener('keydown', onKey);
    wrap.addEventListener('pointerdown', (e) => { if (e.target === wrap) done(false); });
    wrap.querySelector('[data-a=cancel]').addEventListener('click', () => done(false));
    wrap.querySelector('[data-a=ok]').addEventListener('click', () => done(true));
    document.body.appendChild(wrap);
  });
}

async function deleteProject(name) {
  if (projectBusy) { setStatus('still switching projects — one moment'); return; }
  const isOpen = name === projectName;
  const ok = await confirmDialog({
    title: `Delete project '${name}'?`,
    message: 'The saved comp (clips, keyframes, masks, custom shaders) is removed from this browser permanently. Imported media files stay cached for other projects.'
      + (isOpen ? ' This project is open right now — deleting it starts a fresh empty project.' : ''),
    confirmLabel: 'Delete project',
  });
  if (!ok) return;
  try { await idbDelete(`project:${name}`); } catch {}
  const idx = projectIndex().filter((p) => p.name !== name);
  try { localStorage.setItem(PROJECT_INDEX_KEY, JSON.stringify(idx)); } catch {}
  if (isOpen) {
    // Reset without newProject(): its stashCurrent() would re-save the
    // project we just deleted.
    const fresh = newComp({ width: 1280, height: 720, fps: 30, dur: 12 });
    fresh._autoSize = true;
    await projectSwitch(() => applyProjectData({ comp: fresh, assets: [], t: 0, name: null }));
    scheduleSave();
    setStatus(`deleted project '${name}' — new empty project`);
  } else {
    setStatus(`deleted project '${name}'`);
  }
}

async function saveFlow(alwaysAsk) {
  let name = projectName;
  if (alwaysAsk || !name) name = await promptName(name ?? '');
  if (!name) return;
  await saveNamedProject(name);
}

/* Simple filled folder — crisp and parseable at menu size, unlike emoji. */
const FOLDER_ICON =
  '<svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">'
  + '<path d="M1.5 3A1.5 1.5 0 0 1 3 1.5h3l1.5 2H13A1.5 1.5 0 0 1 14.5 5v7a1.5 1.5 0 0 1-1.5 1.5H3A1.5 1.5 0 0 1 1.5 12V3z"/></svg>';

$('btn-project').addEventListener('click', (e) => {
  const r = e.currentTarget.getBoundingClientRect();
  const items = [
    { label: '✚ New project', action: () => newProject() },
    { label: projectName ? `Save '${projectName}'` : 'Save…', action: () => saveFlow(false) },
    { label: 'Save as…', action: () => saveFlow(true) },
    '-',
    {
      label: '⚡ Scrub proxies',
      checked: proxiesEnabled,
      action: () => setProxiesEnabled(!proxiesEnabled),
    },
  ];
  const idx = projectIndex();
  const projectItem = (p) => ({
    label: `${p.name}${p.savedAt ? ` · ${relTimeLabel(p.savedAt)}` : ''}`,
    icon: FOLDER_ICON,
    checked: p.name === projectName,
    action: () => openProject(p.name),
    trailing: { label: '✕', title: 'delete project', danger: true, action: () => deleteProject(p.name) },
  });
  if (idx.length) {
    items.push('-');
    for (const p of idx.slice(0, 8)) items.push(projectItem(p));
    // Every saved project stays reachable (the list used to stop at 8, and
    // the index dropped anything past 20 for good).
    if (idx.length > 8)
      items.push({ label: `All projects (${idx.length})…`, action: () => showMenu(r.left, r.bottom + 4, idx.map(projectItem)) });
  }
  showMenu(r.left, r.bottom + 4, items);
});

/* =====================================================================
 * Mask painting (per fx clip) — ported from the live demo.
 * =================================================================== */

const maskOverlay = $('mask-overlay');
const brush = { size: 60, soft: 0.5, mode: 'hide', tool: 'brush', showOverlay: true };
/* ---- mask node stack -------------------------------------------------
 * A layer's mask is an ordered stack of nodes composited on the GPU every
 * frame (engine MaskComposer): paint canvases, chroma keys, and other
 * layers used as mattes. Everything reduces to "a texture per frame", so a
 * future AI-roto node is just one more source that swaps its view between
 * frames — no pipeline changes needed. */

const matteTargets = new Map();   // mask node id -> { tex, view, w, h }

function newMaskNode(kind) {
  const base = { id: uid(), kind, enabled: true, blend: 'add', invert: false, strength: 1 };
  if (kind === 'paint') return { ...base, source: makeMaskCanvas() };
  // Keys default inverted: mask = everything EXCEPT the key color, so
  // adding one reads as "remove this color" (green screen) rather than
  // blanking the layer until a color is picked.
  if (kind === 'key') return { ...base, invert: true, keyColor: '#00b140', similarity: 0.18, smoothness: 0.1, sourceClipId: null };
  // AI roto: engine = 'auto' (BiRefNet — no prompts; region = optional
  // normalized [x0, y0, x1, y1] subject box that frames ONE subject and
  // buys small subjects full model res) or 'sam' (MobileSAM — pick a
  // SPECIFIC object: prompts = [{ t: srcTime sec, points: [{x, y, label}]
  // }] in source-pixel space, query = optional text description re-detected
  // per frame). seq = analyzed matte sequence metadata (frames in idb),
  // identical for both engines.
  if (kind === 'roto') return { ...base, sourceClipId: null, channel: 'alpha', engine: 'auto', region: null, query: null, prompts: [], seq: null };
  return { ...base, sourceClipId: null, channel: 'alpha' };   // 'layer'
}

function hexToRgb01(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex ?? '');
  const v = parseInt(m ? m[1] : '00b140', 16);
  return [(v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255];
}

/** Comp-sized render target for a node whose source is another layer,
 * recreated on comp resize. The node's `view` feeds the engine bind group. */
function ensureMatteTarget(node) {
  let t = matteTargets.get(node.id);
  if (!t || t.w !== comp.width || t.h !== comp.height) {
    t?.tex.destroy();
    const tex = fx.device.createTexture({
      label: 'slangfx matte target',
      size: [comp.width, comp.height],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    t = { tex, view: tex.createView(), w: comp.width, h: comp.height };
    matteTargets.set(node.id, t);
  }
  node.view = t.view;
  return t;
}

/** Normalize a node's runtime fields after load or an edit. */
function prepareMaskNode(node) {
  if (node.kind === 'key') node.keyRGB = hexToRgb01(node.keyColor);
  node.useInput = node.kind === 'key' && !node.sourceClipId;
  if (node.sourceClipId) ensureMatteTarget(node);
  else node.view = null;
  if ((node.kind === 'layer' || node.kind === 'roto') && !node.channel) node.channel = 'alpha';
  if (node.kind === 'roto') {
    // Pre-engine-split projects: SAM-era nodes carry prompts/query, the
    // BiRefNet interregnum carries region — infer the engine they used.
    node.engine ??= (node.prompts?.length || node.query) ? 'sam' : 'auto';
    node.prompts ??= [];
  }
}

/* ---- media clip masks ------------------------------------------------
 * Media clips share the same node stack model (clipMasks) as fx clips, but
 * the result multiplies the clip's ALPHA when it composites (true
 * green-screen: keyed pixels go transparent and lower tracks show
 * through). The engine owns the GPU state for an fx clip's group mask;
 * media mask GPU state is owned here. */

const mediaMaskTargets = new Map();   // media clipId -> { tex, view, w, h }

function ensureMediaMaskTarget(clipId) {
  let entry = mediaMaskTargets.get(clipId);
  if (!entry) {
    entry = { tex: null, view: null, w: 0, h: 0 };
    mediaMaskTargets.set(clipId, entry);
  }
  ensureMediaMaskTex(entry);
  return entry;
}

function ensureMediaMaskTex(entry) {
  if (!entry.tex || entry.w !== comp.width || entry.h !== comp.height) {
    entry.tex?.destroy();
    entry.tex = fx.device.createTexture({
      label: 'slangfx media mask',
      size: [comp.width, comp.height],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    entry.view = entry.tex.createView();
    entry.w = comp.width;
    entry.h = comp.height;
  }
}

/** (Re)create GPU state for a media clip's mask nodes — the app-side twin
 * of the engine's _buildLayerMask. */
function buildMediaMaskGpu(clipId) {
  const maskState = clipMasks.get(clipId);
  if (!maskState || !fx?.device) return;
  ensureMediaMaskTarget(clipId);
  for (const node of maskState.nodes) {
    node._optsBuf?.destroy();
    node._tex?.destroy();
    node._optsBuf = fx.device.createBuffer({
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    node._tex = null;
    if (node.source) {
      node._tex = fx.device.createTexture({
        label: 'slangfx mask node source',
        size: [comp.width, comp.height],
        format: 'rgba8unorm',
        // RENDER_ATTACHMENT: required by copyExternalImageToTexture's
        // GPU-canvas blit path.
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      fx.device.queue.copyExternalImageToTexture(
        { source: node.source }, { texture: node._tex }, [comp.width, comp.height]);
    }
    const view = node._tex?.createView() ?? node.view ?? compositor.whiteView;
    node._bindGroup = fx.maskComposer.bindGroup(view, fx.inputSampler, node._optsBuf);
  }
}

function destroyMaskNodeGpu(node) {
  node._optsBuf?.destroy();
  node._tex?.destroy();
  node._optsBuf = node._tex = node._bindGroup = null;
  const t = matteTargets.get(node.id);
  if (t) { t.tex.destroy(); matteTargets.delete(node.id); }
  if (node.kind === 'roto') resetRotoRuntime(node);
}

/* Masks of DELETED clips are parked: their GPU state (mask targets, node
 * textures, matte targets, roto runtime) is freed and the stack leaves
 * clipMasks — so the export's matte and roto walks stop visiting it — but
 * the CPU side (paint canvases, roto settings) is kept, because undo can
 * bring the clip back. Parked stacks return, with fresh GPU state, when
 * their clip reappears. The oldest beyond PARKED_MAX are dropped. */
const parkedMasks = new Map();   // clipId -> mask state
const PARKED_MAX = 24;

function gcClipMasks() {
  for (const clipId of [...clipMasks.keys()]) {
    if (findClip(comp, clipId)) continue;
    const st = clipMasks.get(clipId);
    for (const node of st?.nodes ?? []) destroyMaskNodeGpu(node);
    if (st) fx?.maskComposer?.destroyPost(st);
    const target = mediaMaskTargets.get(clipId);
    if (target) { target.tex?.destroy(); mediaMaskTargets.delete(clipId); }
    clipMasks.delete(clipId);
    parkedMasks.delete(clipId);
    parkedMasks.set(clipId, st);
    while (parkedMasks.size > PARKED_MAX) parkedMasks.delete(parkedMasks.keys().next().value);
  }
  for (const [clipId, st] of [...parkedMasks]) {
    const hit = findClip(comp, clipId);
    if (!hit || clipMasks.has(clipId)) continue;
    parkedMasks.delete(clipId);
    for (const node of st.nodes) prepareMaskNode(node);
    clipMasks.set(clipId, st);
    if (hit.clip.kind === 'media') buildMediaMaskGpu(clipId);
    else markChainDirty();
  }
}

/** Drop a clip's mask entirely: node GPU state (whoever owns it), the
 * media compose target, and the live stack. */
function destroyClipMask(clipId) {
  const maskState = clipMasks.get(clipId);
  for (const node of maskState?.nodes ?? []) destroyMaskNodeGpu(node);
  if (maskState) fx?.maskComposer?.destroyPost(maskState);
  clipMasks.delete(clipId);
  const target = mediaMaskTargets.get(clipId);
  if (target) { target.tex?.destroy(); mediaMaskTargets.delete(clipId); }
}

/** Clip entries for every layer-sourced mask node active at t (fed to the
 * offline exporter's exact seek alongside the visible media). */
function matteSourceClips(t) {
  const out = [];
  for (const maskState of clipMasks.values())
    for (const node of maskState?.nodes ?? []) {
      if (!node.sourceClipId || node.enabled === false) continue;
      const hit = findClip(comp, node.sourceClipId);
      if (hit && t >= hit.clip.start && t < clipEnd(hit.clip)) out.push({ clip: hit.clip });
    }
  // Depth layers read their source clip's frame (the refine guide and the
  // transform): it must be seeked and uploaded even when hidden.
  for (const { clip } of depthClipsAt(t)) {
    const src = clip.depth.sourceClipId ? findClip(comp, clip.depth.sourceClipId)?.clip : null;
    if (src && t >= src.start && t < clipEnd(src)) out.push({ clip: src });
  }
  return out;
}

/* Resolve which layer-sourced nodes are live at t and render each source
 * clip (with its transform, no mask of its own — mattes are raw content)
 * into its matte target. Matte sources render even when their track is
 * hidden — a hidden track is the natural home for matte-only footage. */
function prepareNodeSources(nodes, t, getEncoder) {
  for (const node of nodes) {
    // Roto nodes draw their analyzed mask frame (not the source clip's
    // pixels) into the matte target — handled by their own preparer.
    if (node.kind === 'roto') { prepareRotoNode(node, t, getEncoder); continue; }
    if (!node.sourceClipId) { node.active = true; continue; }
    const hit = findClip(comp, node.sourceClipId);
    const clip = hit?.clip;
    const asset = clip && assets.get(clip.assetId);
    if (!clip || !asset?.ready || t < clip.start || t >= clipEnd(clip)) {
      node.active = false;
      continue;
    }
    // A video source's frames are already in its slot: syncMedia drives
    // every live clip, hidden tracks included, and the exporter seeks and
    // uploads matte sources exactly. Seeking here too fought syncMedia's
    // drift tolerance (a playing source re-seeked every frame) and, with
    // copies of a file on separate slots, drove another clip's element.
    if (asset.kind === 'gif') syncGifFrame(asset, clip, t, clipSlot(clip, asset));
    const d = drawForClip(clip, t);
    if (!d) { node.active = false; continue; }
    node.active = true;
    const tgt = ensureMatteTarget(node);
    // ':matte' keys a separate compositor item so the raw matte draw does
    // not fight the clip's on-screen draw over one uniform buffer. Mattes
    // are raw content — the clip's blend mode does not apply.
    compositor.composite(getEncoder(), tgt.view, comp.width, comp.height,
      [{ ...d, clipId: d.clipId + ':matte', maskView: null, blend: 'normal' }], { transparent: true });
  }
}

/** Per-frame mask prep for every clip carrying a mask. Media stacks
 * compose here (before compositeFrame samples them); an fx clip's group
 * mask composes inside fx.render(), so it only needs its node sources. */
function prepareMasks(t) {
  let encoder = null;
  const getEncoder = () => (encoder ??= fx.device.createCommandEncoder());
  for (const [clipId, maskState] of clipMasks) {
    const nodes = maskState?.nodes;
    if (!nodes?.length) continue;
    const clip = findClip(comp, clipId)?.clip;
    if (!clip || t < clip.start || t >= clipEnd(clip)) continue;
    prepareNodeSources(nodes, t, getEncoder);
    if (clip.kind !== 'media') continue;
    const entry = ensureMediaMaskTarget(clipId);
    fx.maskComposer.encode(getEncoder(),
      { maskState, maskView: entry.view, maskW: entry.w, maskH: entry.h });
  }
  if (encoder) fx.device.queue.submit([encoder.finish()]);
}

/* ---- AI roto nodes ---------------------------------------------------
 * A roto node is an analyzed MASK SEQUENCE: per comp frame, a soft alpha
 * matte of a subject in a media clip, stored as PNG blobs in IndexedDB
 * under roto:<nodeId>. Two engines produce that sequence and the user
 * switches per node: 'auto' (BiRefNet, roto.js) mattes the most SALIENT
 * subject with no prompts; 'sam' (MobileSAM + OWL-ViT, roto-sam.js)
 * segments the SPECIFIC object picked with clicks/strokes or a text query
 * and tracks it. Everything downstream of analysis — storage, playback
 * lookup, compositing, export — is engine-agnostic.
 * Masks live in SOURCE space and are keyed by SOURCE time, so trims, moves
 * and speed changes after analysis still find the right frame; each tick
 * the frame's mask is drawn through the compositor with the source clip's
 * live transform into the node's comp-space matte target — the same
 * contract layer-matte nodes use, so the engine needs no changes. */

const ROTO_STORE_LONG = 1024;   // stored mask resolution cap (long side)
const ROTO_CACHE_MAX = 48;      // decoded ImageBitmaps kept per node
const ROTO_PREFETCH = 8;        // decode-ahead during playback — a missed
                                // decode shows the PREVIOUS frame's mask for
                                // a tick (visible trailing), so err generous

let rotoJob = null;      // { cancel, nodeId } while an analysis runs
let rotoEdit = null;     // { clipId, nodeId } while framing the subject
let rotoOverlayT = -1;   // last t the subject overlay was drawn for
let rotoScratch = null;  // shared model-input canvas (ROTO_SIZE square)
let rotoScratchCtx = null;
let rotoPreviewCache = null; // { key, stage } — last preview matte (store dims)

function rotoStoreKey(node) { return `roto:${node.id}`; }

/** Drop every runtime handle (GPU texture, bitmap cache, blob refs). The
 * persisted idb record survives — deletion is explicit (UI delete paths). */
function resetRotoRuntime(node) {
  node._rotoTex?.destroy();
  node._rotoTex = node._rotoView = null;
  node._rotoIdx = null;
  for (const bm of node._rotoCache?.values() ?? []) bm.close();
  node._rotoCache = node._rotoPending = null;
  node._rotoBlobs = node._rotoLoad = null;
}

function deleteRotoStorage(node) {
  resetRotoRuntime(node);
  idbDelete(rotoStoreKey(node)).catch(() => {});
}

async function rotoBlobsFor(node) {
  if (node._rotoBlobs) return node._rotoBlobs;
  node._rotoLoad ??= idbGet(rotoStoreKey(node))
    .then((rec) => (node._rotoBlobs = rec?.blobs ?? null))
    .catch(() => null);
  return node._rotoLoad;
}

/** The frames an analysis walks and the grid the masks are stored on.
 * Masks are keyed by SOURCE time: ordinarily the comp frames of the clip
 * map onto a uniform source grid (one slot per comp frame, `srcStep`
 * signed for a reversed clip). Under a time remap that no longer holds —
 * a hold shows one source frame for many comp frames, a 4× burst skips
 * three in four — so the grid becomes the source's own frame step over
 * the span the curve reaches, each slot visited once at the first comp
 * frame that lands on it. Slots nothing lands on stay empty; lookups
 * (rotoFrameIndex) round to the same slots, so every comp frame finds
 * the mask of the picture it shows.
 * @returns {{still, f0, total, src0, srcStep, frames:[{fi,t}], tAt(fi)}} */
function rotoWalkPlan(clip, asset) {
  const fps = comp.fps;
  const t0 = clip.start;
  const t1 = Math.min(clipEnd(clip), comp.dur);
  const f0 = Math.max(0, Math.ceil(t0 * fps - 1e-6));
  const fN = Math.max(f0, Math.ceil(t1 * fps - 1e-6) - 1);
  const still = asset.kind !== 'video' && asset.kind !== 'gif';
  if (still) {
    const t = f0 / fps;
    return { still, f0, total: 1, src0: 0, srcStep: 0, frames: [{ fi: 0, t }], tAt: (fi) => (fi === 0 ? t : null) };
  }
  // The linear grid needs source time to move steadily with comp time. A
  // loop-cycled clip wraps (and a reversed one enters its region mid-cycle,
  // so the first step can straddle the seam): it takes the source-frame
  // grid below, like a remap — each source frame analyzed once, however
  // many cycles show it.
  if (!clipTimeRemap(clip) && !clipLoopSpan(clip)) {
    const total = fN - f0 + 1;
    // Signed: a reversed clip's walk descends through the source.
    const srcStep = srcTime(clip, (f0 + 1) / fps) - srcTime(clip, f0 / fps);
    const src0 = srcTime(clip, f0 / fps);
    const frames = [];
    for (let fi = 0; fi < total; fi++) frames.push({ fi, t: (f0 + fi) / fps });
    return { still, f0, total, src0, srcStep, frames, tAt: (fi) => (fi >= 0 && fi < total ? (f0 + fi) / fps : null) };
  }
  const srcStep = 1 / fps;
  const srcs = [];
  let lo = Infinity;
  let hi = -Infinity;
  for (let f = f0; f <= fN; f++) {
    const s = srcTime(clip, f / fps);
    srcs.push(s);
    lo = Math.min(lo, s);
    hi = Math.max(hi, s);
  }
  const src0 = lo;
  const total = Math.max(1, Math.round((hi - lo) / srcStep) + 1);
  const first = new Map();
  srcs.forEach((s, i) => {
    const fi = clamp(Math.round((s - src0) / srcStep), 0, total - 1);
    if (!first.has(fi)) first.set(fi, (f0 + i) / fps);
  });
  const frames = [...first.entries()].sort((a, b) => a[0] - b[0]).map(([fi, t]) => ({ fi, t }));
  return { still, f0, total, src0, srcStep, frames, tAt: (fi) => first.get(fi) ?? null };
}

/** Which stored mask covers comp time t. Keyed by source time — see the
 * section comment. -1 = no sequence. */
function rotoFrameIndex(node, clip, t) {
  const seq = node.seq;
  if (!seq?.count) return -1;
  if (seq.count === 1 || !(Math.abs(seq.srcStep) > 1e-9)) return 0;
  return clamp(Math.round((srcTime(clip, t) - seq.src0) / seq.srcStep), 0, seq.count - 1);
}

/* The media time of the frame the element is ACTUALLY presenting, tracked
 * through requestVideoFrameCallback (the app already requires it). This is
 * NOT el.currentTime: currentTime is the playback clock and runs ahead of
 * the presented frame by a variable fraction of a frame — keying the matte
 * off it made the index jitter ±1, flickering at every frame boundary.
 * The rVFC loop re-arms itself and survives element swaps (latest element
 * wins; a stale loop sees the mismatch and stops). */
function rotoPresentedTime(slot) {
  const el = slot.el;
  if (slot._rotoRvfcEl !== el && el?.requestVideoFrameCallback) {
    slot._rotoRvfcEl = el;
    const loop = (_, meta) => {
      if (slot._rotoRvfcEl !== el) return;   // element was replaced
      slot._rotoPresented = meta.mediaTime;
      el.requestVideoFrameCallback(loop);
    };
    el.requestVideoFrameCallback(loop);
  }
  return slot._rotoPresented ?? null;
}

/** Playback-time mask index: keyed to the frame the element is PRESENTING,
 * not the comp clock. During playback the element runs free and syncMedia
 * only re-seeks it past 150 ms of drift — but the mask must match the
 * pixels on screen, or it visibly trails the subject by those frames.
 * Paused, offline and export paths seek exactly, so the clock index is
 * already right there (and the exporter must NOT read element time — it
 * seeks, then renders). */
function rotoFrameIndexLive(node, clip, asset, t) {
  const idx = rotoFrameIndex(node, clip, t);
  const seq = node.seq;
  // A reversed clip never free-runs — playback chases it with exact seeks —
  // so the clock index already matches the presented frame.
  if (!playing || idx < 0 || asset.kind !== 'video' || clipPlayingBackward(clip, t)
    || !(seq.srcStep > 1e-9)) return idx;
  // The element whose frames this clip is showing (a copy of a file may
  // play on its own instance).
  const slot = clipSlot(clip, asset);
  const el = slot.el;
  if (!el || el.readyState < 2) return idx;
  // Fall back to the clock-position only until the first presentation lands.
  const pt = rotoPresentedTime(slot) ?? el.currentTime;
  const len = asset.duration ?? 0;
  const src = srcTime(clip, t);
  const desired = len > 0.02 ? ((src % len) + len) % len : 0;
  // Shortest signed offset, measured around the loop seam like syncMedia's
  // drift check — both times live in wrapped source seconds.
  let d = pt - desired;
  if (len > 0.02) d = ((d + len / 2) % len + len) % len - len / 2;
  // src + d = the presented frame's time on the grid's unwrapped axis — a
  // constant while that frame is on screen, so the index CANNOT jitter
  // within a presented frame. The half step cancels PTS floor bias
  // (analysis sampled grid times; decode lands on the frame whose PTS
  // floors them).
  return clamp(Math.round((src + d + seq.srcStep / 2 - seq.src0) / seq.srcStep),
    0, seq.count - 1);
}

async function ensureRotoBitmap(node, idx) {
  const cache = (node._rotoCache ??= new Map());
  if (cache.has(idx)) return cache.get(idx);
  const pending = (node._rotoPending ??= new Map());
  if (pending.has(idx)) return pending.get(idx);
  const p = (async () => {
    const blob = (await rotoBlobsFor(node))?.[idx];
    if (!blob) return null;
    const bm = await createImageBitmap(blob);
    cache.set(idx, bm);
    noteActivity();   // a mask frame landed: render it
    while (cache.size > ROTO_CACHE_MAX) {
      const [k, v] = cache.entries().next().value;
      cache.delete(k);
      v.close();
    }
    return bm;
  })().finally(() => pending.delete(idx));
  pending.set(idx, p);
  return p;
}

/** Cache-only lookup; a miss kicks async decode (+ read-ahead) and returns
 * null — the node keeps showing its last uploaded frame for a beat. */
function rotoBitmapSync(node, idx) {
  const cache = (node._rotoCache ??= new Map());
  const hit = cache.get(idx);
  if (hit) {   // LRU touch
    cache.delete(idx);
    cache.set(idx, hit);
    return hit;
  }
  ensureRotoBitmap(node, idx).catch(() => {});
  for (let k = 1; k <= ROTO_PREFETCH; k++)
    if (idx + k < (node.seq?.count ?? 0)) ensureRotoBitmap(node, idx + k).catch(() => {});
  return null;
}

function ensureRotoTex(node, seq) {
  if (node._rotoTex && node._rotoW === seq.w && node._rotoH === seq.h) return;
  node._rotoTex?.destroy();
  node._rotoTex = fx.device.createTexture({
    label: 'slangfx roto mask frame',
    size: [seq.w, seq.h],
    format: 'rgba8unorm',
    // RENDER_ATTACHMENT: required by copyExternalImageToTexture.
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  node._rotoView = node._rotoTex.createView();
  node._rotoW = seq.w;
  node._rotoH = seq.h;
  node._rotoIdx = null;
}

/** Per-frame prep (called from prepareNodeSources): upload the frame's
 * mask bitmap and draw it into the comp-space matte target with the source
 * clip's live transform. */
function prepareRotoNode(node, t, getEncoder) {
  // Motion-track-only nodes exist for their samples, never as a matte:
  // inactive means the mask stack ignores them and the clip stays uncut.
  if (node.trackOnly) { node.active = false; return; }
  const hit = node.sourceClipId ? findClip(comp, node.sourceClipId) : null;
  const clip = hit?.clip;
  const asset = clip && assets.get(clip.assetId);
  const seq = node.seq;
  if (!clip || !asset?.ready || !seq?.count || t < clip.start || t >= clipEnd(clip)) {
    node.active = false;
    return;
  }
  const idx = rotoFrameIndexLive(node, clip, asset, t);
  ensureRotoTex(node, seq);
  const bm = rotoBitmapSync(node, idx);
  if (bm && node._rotoIdx !== idx) {
    fx.device.queue.copyExternalImageToTexture(
      { source: bm }, { texture: node._rotoTex }, [seq.w, seq.h]);
    node._rotoIdx = idx;
  }
  if (node._rotoIdx == null) { node.active = false; return; }   // first frame still decoding
  const d = drawForClip(clip, t);
  if (!d) { node.active = false; return; }
  node.active = true;
  const tgt = ensureMatteTarget(node);
  // The mask is geometry only: the source clip's opacity, blend mode and
  // own mask must not shape it.
  compositor.composite(getEncoder(), tgt.view, comp.width, comp.height, [{
    clipId: node.id + ':roto',
    view: node._rotoView,
    w: asset.w, h: asset.h,
    x: d.x, y: d.y, scaleX: d.scaleX, scaleY: d.scaleY, rot: d.rot,
    opacity: 1, blend: 'normal', maskView: null,
  }], { transparent: true });
}

/** Every enabled, analyzed roto node whose source clip is live at t. */
function rotoNodesAt(t) {
  const out = [];
  for (const maskState of clipMasks.values())
    for (const node of maskState?.nodes ?? []) {
      if (node.kind !== 'roto' || node.trackOnly || node.enabled === false || !node.seq?.count || !node.sourceClipId) continue;
      const hit = findClip(comp, node.sourceClipId);
      if (hit && t >= hit.clip.start && t < clipEnd(hit.clip)) out.push({ node, clip: hit.clip });
    }
  return out;
}

/** Offline-export helper: awaited between seekMediaExact and prepareMasks
 * so every roto node has its EXACT frame decoded (the preview tolerates a
 * stale frame; the exporter must not). */
async function prepareRotoFramesExact(t) {
  const jobs = [];
  for (const { node, clip } of rotoNodesAt(t)) {
    const idx = rotoFrameIndex(node, clip, t);
    if (idx >= 0 && !node._rotoCache?.has(idx)) jobs.push(ensureRotoBitmap(node, idx));
  }
  if (jobs.length) await Promise.all(jobs);
}

/* ---- roto analysis ---------------------------------------------------- */

/** Stored matte resolution: source aspect, long side capped. */
function rotoStoreDims(asset) {
  const ss = Math.min(1, ROTO_STORE_LONG / Math.max(asset.w, asset.h));
  return {
    sw: Math.max(1, Math.round(asset.w * ss)),
    sh: Math.max(1, Math.round(asset.h * ss)),
  };
}

/** Normalized subject box → clamped source-pixel rect. Whole frame when
 * the box is null or degenerate (a sliver would starve the model). */
function rotoRegionRect(asset, region) {
  if (!region) return { rx: 0, ry: 0, rw: asset.w, rh: asset.h };
  const x0 = clamp(Math.min(region[0], region[2]), 0, 1) * asset.w;
  const y0 = clamp(Math.min(region[1], region[3]), 0, 1) * asset.h;
  const x1 = clamp(Math.max(region[0], region[2]), 0, 1) * asset.w;
  const y1 = clamp(Math.max(region[1], region[3]), 0, 1) * asset.h;
  if (x1 - x0 < 16 || y1 - y0 < 16) return { rx: 0, ry: 0, rw: asset.w, rh: asset.h };
  return { rx: x0, ry: y0, rw: x1 - x0, rh: y1 - y0 };
}

/* The subject box FOLLOWS the matte between frames: bbox of the confident
 * matte, padded, eased toward — so a moving subject stays framed without
 * any tracker, and one odd frame can only nudge the box, not teleport it.
 * An empty matte holds the box (the subject may come back). */
const ROTO_ROI_PAD = 0.15;    // padding, fraction of the matte bbox
const ROTO_ROI_EASE = 0.5;    // per-frame ease toward the new box
const ROTO_ROI_MIN = 0.05;    // box never collapses below 5% of the frame

function rotoNextRoi(roi, rect, probs, asset) {
  const { box, area } = roto.matteBbox(probs, roto.ROTO_SIZE, roto.ROTO_SIZE);
  if (!box || area < 64) return roi;
  const kx = rect.rw / roto.ROTO_SIZE;
  const ky = rect.rh / roto.ROTO_SIZE;
  const padX = Math.max((box[2] - box[0]) * kx * ROTO_ROI_PAD, asset.w * 0.02);
  const padY = Math.max((box[3] - box[1]) * ky * ROTO_ROI_PAD, asset.h * 0.02);
  const want = [
    (rect.rx + box[0] * kx - padX) / asset.w,
    (rect.ry + box[1] * ky - padY) / asset.h,
    (rect.rx + box[2] * kx + padX) / asset.w,
    (rect.ry + box[3] * ky + padY) / asset.h,
  ];
  const out = roi.map((v, i) => clamp(v + (want[i] - v) * ROTO_ROI_EASE, 0, 1));
  for (const [a, b] of [[0, 2], [1, 3]])
    if (out[b] - out[a] < ROTO_ROI_MIN) {
      const c = (out[a] + out[b]) / 2;
      out[a] = clamp(c - ROTO_ROI_MIN / 2, 0, 1 - ROTO_ROI_MIN);
      out[b] = out[a] + ROTO_ROI_MIN;
    }
  return out;
}

/** Exact paused seek of one video asset (single-asset seekMediaExact). */
async function rotoSeekSource(asset, clip, t) {
  if (asset.kind !== 'video') return;
  const el = asset.el;
  if (!el.paused) el.pause();
  const desired = wrappedSrcTime(clip, t, asset.duration ?? 0);
  if (Math.abs(el.currentTime - desired) < 1e-4 && el.readyState >= 2) return;
  await new Promise((resolve) => {
    // The timeout is a stuck-seek guard, same as seekMediaExact's.
    const guard = setTimeout(() => done(), 1000);
    const done = () => {
      el.removeEventListener('seeked', done);
      clearTimeout(guard);
      resolve();
    };
    el.addEventListener('seeked', done);
    el.currentTime = desired;
  });
}

/** The drawable for a source clip's frame at t (video element, gif frame
 * bitmap, or still). Videos must already be seeked. */
function rotoSourceHandle(asset, clip, t) {
  if (asset.kind === 'gif') {
    const local = wrappedSrcTime(clip, t, asset.duration || 1);
    let idx = asset.frames.findIndex((f) => local < f.start + f.dur);
    if (idx < 0) idx = asset.frames.length - 1;
    return asset.frames[idx].bitmap;
  }
  if (asset.kind === 'video') return asset.el;
  return asset.bitmap ?? asset.el;
}

/** Squish-resize the source rect into the model's square input and read
 * it back (RAW pixels — no transform, no effects). Cropping straight from
 * the source is what buys a small subject full model resolution. */
function rotoDrawRegion(asset, clip, t, rect) {
  const N = roto.ROTO_SIZE;
  rotoScratch ??= new OffscreenCanvas(N, N);
  rotoScratchCtx ??= rotoScratch.getContext('2d', { willReadFrequently: true });
  rotoScratchCtx.drawImage(rotoSourceHandle(asset, clip, t),
    rect.rx, rect.ry, rect.rw, rect.rh, 0, 0, N, N);
  return rotoScratchCtx.getImageData(0, 0, N, N);
}

/* One inference at a time, EVER. onnxruntime-web sessions do not tolerate
 * concurrent run() — hitting Analyze while the subject preview was still
 * inferring re-entered the threaded wasm and deadlocked the main thread
 * (frozen app). Every model call (BOTH engines — BiRefNet, SAM enc/dec,
 * the text detector) chains through this gate, so the second caller just
 * waits out the first (<1 s) instead of racing it. */
let rotoRunChain = Promise.resolve();

function rotoRun(fn) {
  const run = rotoRunChain.then(fn);
  rotoRunChain = run.catch(() => {});   // a failed run must not jam the gate
  return run;
}

function rotoSegment(rt, img) {
  return rotoRun(() => roto.segmentFrame(rt, img));
}

/** Live monitor painted into the mask overlay while an analysis runs: the
 * frame just matted, the matte tinted green, and the subject box — so a
 * matte going wrong is visible immediately and Cancel (which keeps
 * finished frames) becomes cheap. Aspect-fit in SOURCE space; the real
 * preview is frozen behind it while the job owns the media. */
let rotoTint = null;   // reused matte-tint scratch

function rotoTintCanvas(stage, color) {
  if (!rotoTint || rotoTint.width !== stage.width || rotoTint.height !== stage.height)
    rotoTint = new OffscreenCanvas(stage.width, stage.height);
  const tctx = rotoTint.getContext('2d');
  tctx.globalCompositeOperation = 'source-over';
  tctx.clearRect(0, 0, rotoTint.width, rotoTint.height);
  tctx.drawImage(stage, 0, 0);
  tctx.globalCompositeOperation = 'source-in';
  tctx.fillStyle = color;
  tctx.fillRect(0, 0, rotoTint.width, rotoTint.height);
  return rotoTint;
}

function drawRotoAnalysisMonitor(asset, clip, t, stage, roi) {
  maskOverlay.width = comp.width;
  maskOverlay.height = comp.height;
  const octx = maskOverlay.getContext('2d');
  const k = Math.min(comp.width / asset.w, comp.height / asset.h);
  const dw = asset.w * k;
  const dh = asset.h * k;
  const dx = (comp.width - dw) / 2;
  const dy = (comp.height - dh) / 2;
  octx.fillStyle = '#000';
  octx.fillRect(0, 0, comp.width, comp.height);
  octx.drawImage(rotoSourceHandle(asset, clip, t), dx, dy, dw, dh);
  if (stage) {
    octx.globalAlpha = 0.45;
    octx.drawImage(rotoTintCanvas(stage, '#37d67a'), dx, dy, dw, dh);
    octx.globalAlpha = 1;
  }
  if (roi) {
    octx.lineWidth = 2;
    octx.strokeStyle = '#ffd24a';
    octx.strokeRect(dx + roi[0] * asset.w * k, dy + roi[1] * asset.h * k,
      (roi[2] - roi[0]) * asset.w * k, (roi[3] - roi[1]) * asset.h * k);
  }
}

/** Which engine a roto node runs on ('auto' = BiRefNet unless set). */
function rotoEngine(node) {
  return node.engine === 'sam' ? 'sam' : 'auto';
}

async function analyzeRotoNode(ownerClip, ctx, node) {
  if (rotoEngine(node) === 'sam') return analyzeRotoSamNode(ownerClip, ctx, node);
  return analyzeRotoAutoNode(ownerClip, ctx, node);
}

/**
 * Auto engine: matte the subject across the source clip. Walks comp
 * frames over the clip's extent front to back; every frame is an
 * INDEPENDENT BiRefNet pass on the subject box's crop (whole frame when
 * no box), and the box then follows the matte — the only temporal state,
 * and it only frames the model's view, so one odd frame can't poison the
 * chain.
 */
async function analyzeRotoAutoNode(ownerClip, ctx, node) {
  if (rotoJob?.nodeId === node.id) { rotoJob.cancel = true; return; }
  if (rotoJob || offlineJob || loopJob) { setStatus('another job is running — finish or cancel it first'); return; }
  const hit = node.sourceClipId ? findClip(comp, node.sourceClipId) : null;
  const clip = hit?.clip;
  const asset = clip && assets.get(clip.assetId);
  if (!clip || !asset?.ready) { setStatus('roto: choose a source layer first'); return; }
  pause();
  stopRotoEdit();
  const tRestore = tCur;
  const job = (rotoJob = { cancel: false, nodeId: node.id });
  renderInspector();   // swap the row's Analyze button to Cancel
  document.body.classList.add('roto-analyzing');   // shows the monitor overlay
  // Immediate feedback: if a preview inference is still in the gate, the
  // first frame waits ≤1 s behind it — this must not read as a hang.
  setStatus('roto: matting…', 0);
  try {
    const rt = await roto.loadRoto(setStatus);
    const { sw, sh } = rotoStoreDims(asset);
    const plan = rotoWalkPlan(clip, asset);
    const { still, total, src0, srcStep } = plan;
    const walkTotal = plan.frames.length;
    const blobs = new Array(total).fill(null);
    // The subject box starts where the user framed it and follows the
    // matte from there; node.region itself is never mutated by analysis.
    let roi = node.region ? [...node.region] : null;
    const stage = new OffscreenCanvas(sw, sh);
    const sctx = stage.getContext('2d');
    const kw = sw / asset.w;
    const kh = sh / asset.h;
    let done = 0;
    for (const { fi, t } of plan.frames) {
      if (job.cancel) break;
      // The playhead follows the walk so the timeline shows where the
      // analysis is. tick() is parked while rotoJob is set, so nothing
      // fights over tCur.
      tCur = t;
      timeline.updatePlayhead();
      if (!still) await rotoSeekSource(asset, clip, t);
      const rect = rotoRegionRect(asset, roi);
      const probs = await rotoSegment(rt, rotoDrawRegion(asset, clip, t, rect));
      // Compose the crop's matte into a full-frame store-space matte —
      // outside the box is transparent (background) by construction.
      sctx.clearRect(0, 0, sw, sh);
      sctx.drawImage(roto.matteToCanvas(probs, roto.ROTO_SIZE, roto.ROTO_SIZE),
        rect.rx * kw, rect.ry * kh, rect.rw * kw, rect.rh * kh);
      blobs[fi] = await stage.convertToBlob({ type: 'image/png' });
      if (roi) roi = rotoNextRoi(roi, rect, probs, asset);
      drawRotoAnalysisMonitor(asset, clip, t, stage, roi);
      done++;
      setStatus(`roto: matting ${done}/${walkTotal}`, Math.min(1, done / walkTotal));
      await nextTask();   // let the UI paint the monitor (never setTimeout)
    }

    const doneCount = blobs.filter(Boolean).length;
    let mergedOld = false;
    if (doneCount) {
      const newSeq = { src0, srcStep: still ? 0 : srcStep, count: total, w: sw, h: sh };
      // A cancelled re-analysis must not discard the previous pass: where
      // the timing grid still matches, every frame the new walk didn't
      // reach keeps its old mask. Only a COMPLETED re-analysis (or Clear)
      // replaces the whole sequence.
      let out = blobs;
      const old = node.seq;
      if (job.cancel && old
          && old.count === newSeq.count && old.w === newSeq.w && old.h === newSeq.h
          && Math.abs(old.src0 - newSeq.src0) <= (Math.abs(newSeq.srcStep) || 1e-3) / 2
          && Math.abs((old.srcStep ?? 0) - newSeq.srcStep) < 1e-9) {
        const oldBlobs = await rotoBlobsFor(node).catch(() => null);
        if (oldBlobs) {
          out = blobs.map((b, i) => b ?? oldBlobs[i] ?? null);
          mergedOld = true;
        }
      }
      node.seq = newSeq;
      resetRotoRuntime(node);
      node._rotoBlobs = out;
      await idbSet(rotoStoreKey(node), { v: 1, ...newSeq, blobs: out })
        .catch((e) => console.warn('roto: idb save failed:', e));
      ctx.structure();
      scheduleSave();
    }
    setStatus(job.cancel
      ? (mergedOld
        ? `roto: cancelled — ${doneCount} redone frame${doneCount === 1 ? '' : 's'} kept, previous pass preserved for the rest`
        : `roto: cancelled — ${doneCount} of ${total} frames kept`)
      : `roto: done — ${doneCount} frames matted`);
  } catch (e) {
    console.error('roto analysis failed:', e);
    setStatus(`roto: failed — ${e.message}`);
  } finally {
    rotoJob = null;
    document.body.classList.remove('roto-analyzing');
    maskOverlay.getContext('2d').clearRect(0, 0, maskOverlay.width, maskOverlay.height);
    // Completed: back to where the user was parked. Cancelled: stay on the
    // frame that made them cancel — that's where the cleanup starts.
    if (!job.cancel) setTime(tRestore);
    else timeline.updatePlayhead();
    renderInspector();
  }
}

/* ---- framing the roto subject (region mode) --------------------------- */

function rotoEditContext() {
  if (!rotoEdit) return null;
  const node = clipMasks.get(rotoEdit.clipId)?.nodes?.find((n) => n.id === rotoEdit.nodeId);
  const hit = node?.sourceClipId ? findClip(comp, node.sourceClipId) : null;
  const clip = hit?.clip;
  const asset = clip && assets.get(clip.assetId);
  if (!node || !clip || !asset?.ready) return null;
  return { node, clip, asset };
}

/** Invert the source clip's transform at t: comp px → source px. */
function compToSource(clip, t, cx, cy) {
  const asset = assets.get(clip.assetId);
  const tc = t - clip.start;
  const x = drivenEval(clip.props.x, tc, t);
  const y = drivenEval(clip.props.y, tc, t);
  const sx = drivenEval(clip.props.scaleX, tc, t) / 100 || 1e-6;
  const sy = drivenEval(clip.props.scaleY, tc, t) / 100 || 1e-6;
  const th = drivenEval(clip.props.rot, tc, t) * Math.PI / 180;
  const c = Math.cos(th);
  const sn = Math.sin(th);
  const px = cx - x;
  const py = cy - y;
  // Inverse of the compositor's rotation (see COMPOSITE_WGSL vs).
  const lx = (c * px + sn * py) / sx;
  const ly = (-sn * px + c * py) / sy;
  return [lx + asset.w / 2, ly + asset.h / 2];
}

function startRotoEdit(clip, node) {
  if (!node.sourceClipId) { setStatus('roto: choose a source layer first'); return; }
  const hit = findClip(comp, node.sourceClipId);
  const sclip = hit?.clip;
  if (!sclip || tCur < sclip.start || tCur >= clipEnd(sclip)) {
    setStatus('move the playhead over the source clip to frame the subject');
    return;
  }
  stopMaskEdit();
  rotoEdit = { clipId: clip.id, nodeId: node.id };
  rotoOverlayT = tCur;
  if (viewer.classList.contains('size-cover')) setViewMode('fit');   // cover crops the frame
  document.body.classList.add('roto-editing');
  setStatus(rotoEngine(node) === 'sam'
    ? 'roto: click or paint over the object — Alt / right button paints background, Esc when done'
    : 'roto: previewing the matte — drag a box to frame ONE subject (optional), Esc when done');
  renderInspector();
  updateRotoOverlay();
}

function stopRotoEdit() {
  if (!rotoEdit) return;
  rotoEdit = null;
  document.body.classList.remove('roto-editing');
  maskOverlay.getContext('2d').clearRect(0, 0, maskOverlay.width, maskOverlay.height);
  renderInspector();
}

/** Subject box, drawn in source space through the clip's live transform. */
function drawRotoRegionBox(octx, d, asset, region) {
  if (!region) return;
  octx.save();
  octx.translate(d.x, d.y);
  octx.rotate(d.rot * Math.PI / 180);
  octx.scale(d.scaleX, d.scaleY);
  octx.beginPath();
  octx.rect(Math.min(region[0], region[2]) * asset.w - asset.w / 2,
    Math.min(region[1], region[3]) * asset.h - asset.h / 2,
    Math.abs(region[2] - region[0]) * asset.w,
    Math.abs(region[3] - region[1]) * asset.h);
  octx.restore();
  octx.lineWidth = 2;
  octx.strokeStyle = '#ffd24a';
  octx.setLineDash([6, 4]);
  octx.stroke();
  octx.setLineDash([]);
}

/** The preview matte, drawn through the clip's live transform. */
function drawRotoMatteTint(octx, d, asset, stage) {
  octx.save();
  octx.translate(d.x, d.y);
  octx.rotate(d.rot * Math.PI / 180);
  octx.scale(d.scaleX, d.scaleY);
  octx.drawImage(rotoTintCanvas(stage, '#37d67a'), -asset.w / 2, -asset.h / 2, asset.w, asset.h);
  octx.restore();
}

let rotoPreviewBusy = false;
let rotoPreviewQueued = false;
let rotoCommitPending = null;   // { nodeId, t } — a finished box drag wants its frame rebaked

/** Exact (unclamped) sequence index for t — -1 when t falls outside the
 * analyzed range, so touch-ups can't overwrite the nearest edge frame. */
function rotoSeqIndexExact(node, clip, t) {
  const seq = node.seq;
  if (!seq?.count) return -1;
  if (seq.count === 1 || !(Math.abs(seq.srcStep) > 1e-9)) return 0;
  const idx = Math.round((srcTime(clip, t) - seq.src0) / seq.srcStep);
  return idx >= 0 && idx < seq.count ? idx : -1;
}

let rotoStoreTimers = new Map();   // nodeId -> debounce timer for idb writes

function scheduleRotoStore(node) {
  clearTimeout(rotoStoreTimers.get(node.id));
  rotoStoreTimers.set(node.id, setTimeout(() => {
    rotoStoreTimers.delete(node.id);
    rotoBlobsFor(node).then((blobs) => {
      if (blobs && node.seq)
        idbSet(rotoStoreKey(node), { v: 1, ...node.seq, blobs })
          .catch((e) => console.warn('roto: touch-up save failed:', e));
    });
  }, 1000));
}

/** Bake a re-matted frame into the cached sequence (blob array + idb),
 * and drop its decoded bitmap so the composite picks it up immediately. */
async function commitRotoFrame(info, t, stage, sw, sh) {
  const { node, clip } = info;
  const seq = node.seq;
  if (!seq?.count || seq.w !== sw || seq.h !== sh) return;
  const idx = rotoSeqIndexExact(node, clip, t);
  if (idx < 0) return;
  const blobs = await rotoBlobsFor(node);
  if (!blobs) return;
  blobs[idx] = await stage.convertToBlob({ type: 'image/png' });
  const bm = node._rotoCache?.get(idx);
  if (bm) {
    bm.close();
    node._rotoCache.delete(idx);
  }
  node._rotoIdx = null;   // force re-upload of this frame's texture
  scheduleRotoStore(node);
  setStatus(`roto: re-matted frame ${idx + 1}/${seq.count} — saved into the analyzed track`);
}

function rotoPreviewKey(info, t) {
  const r = info.node.region;
  return `${info.asset.id}:${srcTime(info.clip, t).toFixed(4)}:${r ? r.map((v) => v.toFixed(3)).join(',') : 'full'}`;
}

/** Redraw the pick/subject overlay for whichever engine the node runs. */
async function updateRotoOverlay() {
  const info = rotoEditContext();
  if (!info) return;
  if (rotoEngine(info.node) === 'sam') return updateRotoSamOverlay();
  return updateRotoAutoOverlay();
}

/** Auto engine: the box immediately, then the model's live matte preview,
 * green-tinted. BiRefNet needs no prompt, so the preview ALWAYS runs —
 * entering the mode shows the auto matte right away; the last matte is
 * cached per (frame, box) so redraws are instant. */
async function updateRotoAutoOverlay() {
  const info = rotoEditContext();
  if (!info) return;
  const t = tCur;
  const d = drawForClip(info.clip, t);
  maskOverlay.width = comp.width;
  maskOverlay.height = comp.height;
  const octx = maskOverlay.getContext('2d');
  octx.clearRect(0, 0, comp.width, comp.height);
  if (!d) return;
  const key = rotoPreviewKey(info, t);
  const cached = rotoPreviewCache?.key === key ? rotoPreviewCache.stage : null;
  if (cached) drawRotoMatteTint(octx, d, info.asset, cached);
  drawRotoRegionBox(octx, d, info.asset, rotoBoxDrag?.region ?? info.node.region);
  if (rotoBoxDrag) return;   // box chrome only mid-drag — no model runs
  if (cached) { rotoCommitPending = null; return; }
  if (rotoPreviewBusy) { rotoPreviewQueued = true; return; }
  rotoPreviewBusy = true;
  try {
    const rt = await roto.loadRoto(setStatus);
    const { sw, sh } = rotoStoreDims(info.asset);
    await rotoSeekSource(info.asset, info.clip, t);
    const rect = rotoRegionRect(info.asset, info.node.region);
    const probs = await rotoSegment(rt, rotoDrawRegion(info.asset, info.clip, t, rect));
    const { area } = roto.matteBbox(probs, roto.ROTO_SIZE, roto.ROTO_SIZE);
    const stage = new OffscreenCanvas(sw, sh);
    stage.getContext('2d').drawImage(
      roto.matteToCanvas(probs, roto.ROTO_SIZE, roto.ROTO_SIZE),
      rect.rx * sw / info.asset.w, rect.ry * sh / info.asset.h,
      rect.rw * sw / info.asset.w, rect.rh * sh / info.asset.h);
    rotoPreviewCache = { key, stage };
    if (!rotoEdit) return;
    octx.clearRect(0, 0, comp.width, comp.height);
    drawRotoMatteTint(octx, d, info.asset, stage);
    drawRotoRegionBox(octx, d, info.asset, info.node.region);
    setStatus(area < 64
      ? 'roto: nothing salient found here — box the subject, or scrub to a clearer frame'
      : `roto: subject matted (${(area / (roto.ROTO_SIZE * roto.ROTO_SIZE) * 100).toFixed(0)}% of the ${info.node.region ? 'box' : 'frame'}) — Analyze to matte the whole clip`);
    // A finished box drag on an analyzed frame bakes the repair into the
    // cached sequence (its own status message wins).
    if (rotoCommitPending?.nodeId === info.node.id && Math.abs(rotoCommitPending.t - t) < 1e-6)
      await commitRotoFrame(info, t, stage, sw, sh);
    rotoCommitPending = null;
  } catch (e) {
    console.error('roto preview failed:', e);
    setStatus(`roto: preview failed — ${e.message}`);
  } finally {
    rotoPreviewBusy = false;
    if (rotoPreviewQueued) {
      rotoPreviewQueued = false;
      updateRotoOverlay();
    }
  }
}

/* Pointer interaction in pick mode, per engine. Auto: drag a box around
 * the subject (source space, through the clip's live transform); a
 * sub-8-px drag is a click — ignored, so a stray click never nukes the
 * box. Sam: a click drops one labeled point, a drag paints a stroke of
 * them (positive by default, Alt/right-button = negative) with the live
 * mask preview chasing the brush. Capture phase so the pick wins over the
 * gizmo / pan, like the eyedropper above. */
let rotoBoxDrag = null;   // { info, start: [sx, sy], region } during a box drag (auto)
let rotoStroke = null;    // { info, group, label, last: [sx, sy], added } during a paint drag (sam)

function rotoPickSource(e, info, { clampToMedia = true } = {}) {
  const rect = canvas.getBoundingClientRect();
  const cx = (e.clientX - rect.left) / rect.width * comp.width;
  const cy = (e.clientY - rect.top) / rect.height * comp.height;
  const [sxp, syp] = compToSource(info.clip, tCur, cx, cy);
  // Box mode clamps — a box may start or end past the media edge. Point
  // prompts reject instead: a point off the media means nothing to SAM.
  if (clampToMedia) return [clamp(sxp, 0, info.asset.w), clamp(syp, 0, info.asset.h)];
  return (sxp < 0 || syp < 0 || sxp >= info.asset.w || syp >= info.asset.h) ? null : [sxp, syp];
}

canvasStack.addEventListener('pointerdown', (e) => {
  if (!rotoEdit || pickState) return;
  const info = rotoEditContext();
  if (!info) return;
  if (rotoEngine(info.node) === 'sam') {
    if (e.button !== 0 && e.button !== 2) return;
    e.stopPropagation();
    e.preventDefault();
    const p = rotoPickSource(e, info, { clampToMedia: false });
    if (!p) return;
    const g = rotoPromptGroupAt(info, tCur, true);
    if (g.points.length >= ROTO_GROUP_CAP) {
      setStatus('roto: this frame is full of guidance — Clear frame first');
      return;
    }
    const label = (e.button === 2 || e.altKey) ? 0 : 1;
    // A double-click or click jitter must not stack duplicate prompts on
    // the same spot — repeats add nothing and bias the decoder. The click
    // still opens a stroke, so a drag from an existing point paints on.
    const dupR = rotoStrokeStep(info.asset) / 2;
    if (g.points.some((q) => q.label === label
        && (q.x - p[0]) ** 2 + (q.y - p[1]) ** 2 < dupR * dupR)) {
      rotoStroke = { info, group: g, label, last: p, added: 0 };
      try { canvasStack.setPointerCapture(e.pointerId); } catch {}
      return;
    }
    g.points.push({ x: Math.round(p[0]), y: Math.round(p[1]), label });
    rotoStroke = { info, group: g, label, last: p, added: 1 };
    try { canvasStack.setPointerCapture(e.pointerId); } catch {}
    scheduleSave();
    renderInspector();   // the first point enables Analyze/Clear — buttons must recompute
    updateRotoOverlay();
    return;
  }
  if (e.button !== 0) return;
  e.stopPropagation();
  e.preventDefault();
  rotoBoxDrag = { info, start: rotoPickSource(e, info), region: null };
  try { canvasStack.setPointerCapture(e.pointerId); } catch {}
}, true);

canvasStack.addEventListener('pointermove', (e) => {
  if (!rotoEdit) return;
  if (rotoStroke) {
    e.stopPropagation();
    const { info, group, label } = rotoStroke;
    if (rotoStroke.added >= ROTO_STROKE_CAP || group.points.length >= ROTO_GROUP_CAP) return;
    const p = rotoPickSource(e, info, { clampToMedia: false });
    if (!p) return;
    const step = rotoStrokeStep(info.asset);
    const [lx, ly] = rotoStroke.last;
    if ((p[0] - lx) ** 2 + (p[1] - ly) ** 2 < step * step) return;
    group.points.push({ x: Math.round(p[0]), y: Math.round(p[1]), label });
    rotoStroke.added++;
    rotoStroke.last = p;
    updateRotoOverlay();   // serialized inside — the preview chases the brush, latest wins
    return;
  }
  if (!rotoBoxDrag) return;
  e.stopPropagation();
  const { info, start } = rotoBoxDrag;
  const p = rotoPickSource(e, info);
  rotoBoxDrag.region = [
    Math.min(start[0], p[0]) / info.asset.w,
    Math.min(start[1], p[1]) / info.asset.h,
    Math.max(start[0], p[0]) / info.asset.w,
    Math.max(start[1], p[1]) / info.asset.h,
  ];
  updateRotoOverlay();   // box chrome only — the model waits for the release
}, true);

const endRotoStroke = (e) => {
  if (rotoStroke) {
    const { info } = rotoStroke;
    rotoStroke = null;
    e.stopPropagation();
    // Painting on an already-analyzed frame repairs it IN PLACE — the
    // release bakes this frame's refined mask back into the sequence.
    if (info.node.seq?.count) rotoCommitPending = { nodeId: info.node.id, t: tCur };
    scheduleSave();
    renderInspector();
    updateRotoOverlay();
    return;
  }
  if (!rotoBoxDrag) return;
  const { info, region } = rotoBoxDrag;
  rotoBoxDrag = null;
  e.stopPropagation();
  if (region && (region[2] - region[0]) * info.asset.w > 8
      && (region[3] - region[1]) * info.asset.h > 8) {
    info.node.region = region;
    rotoPreviewCache = null;
    // A new box on an already-analyzed frame re-mattes it IN PLACE — the
    // preview bakes this frame back into the sequence.
    if (info.node.seq?.count) rotoCommitPending = { nodeId: info.node.id, t: tCur };
    scheduleSave();
    renderInspector();   // the box enables Full frame / Clear — buttons must recompute
  }
  updateRotoOverlay();
};
canvasStack.addEventListener('pointerup', endRotoStroke, true);
canvasStack.addEventListener('pointercancel', endRotoStroke, true);

canvasStack.addEventListener('contextmenu', (e) => {
  if (rotoEdit || rotoJob) e.preventDefault();
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && rotoEdit) stopRotoEdit();
});

/** In-place refresh of every visible roto row's status line (a full
 * renderInspector would blow away focus mid-interaction). */
function refreshRotoRows(node) {
  for (const el of document.querySelectorAll(`.mn-roto-status[data-node="${node.id}"]`))
    el.textContent = rotoStatusText(node);
}

function rotoStatusText(node) {
  if (!node.sourceClipId) return 'choose a source layer';
  if (rotoJob?.nodeId === node.id) return rotoEngine(node) === 'sam' ? 'analyzing…' : 'matting…';
  if (rotoEngine(node) === 'sam') {
    const groups = (node.prompts ?? []).filter((g) => g.points.length);
    const nPts = groups.reduce((a, g) => a + g.points.length, 0);
    const query = node.query?.trim();
    const parts = [];
    if (query) parts.push(`“${query}”`);
    if (nPts) parts.push(`${nPts} point${nPts === 1 ? '' : 's'} on ${groups.length} frame${groups.length === 1 ? '' : 's'}`);
    if (!parts.length) parts.push('describe the object, or click it');
    if (node.seq?.count) parts.push(`${node.seq.count} frame${node.seq.count === 1 ? '' : 's'} tracked`);
    return parts.join(' · ');
  }
  const parts = [node.region ? 'subject boxed' : 'whole frame — auto subject'];
  if (node.seq?.count) parts.push(`${node.seq.count} frame${node.seq.count === 1 ? '' : 's'} matted`);
  return parts.join(' · ');
}

/* ---- SAM prompt engine (roto-sam.js) ---------------------------------
 * The 'sam' engine segments a SPECIFIC object instead of the most salient
 * one: guidance is clicks/strokes of labeled points (per source-time
 * prompt group on node.prompts) and/or a text query (node.query) that an
 * open-vocabulary detector re-finds on every frame. Analysis walks the
 * clip forward from the earliest prompt then backward, steering SAM's
 * decoder frame to frame with tracked points + the previous frame's
 * low-res logits, with motion compensation and an area sanity ladder.
 * The output lands in the SAME node.seq / idb PNG contract as the auto
 * engine — everything downstream is shared. */

let rotoEmbCache = null;      // { key, emb, lowRes } — last preview embedding
let rotoSamScratch = null;    // SAM analysis canvas (rw × rh, aspect kept)
let rotoSamScratchCtx = null;

/** SAM works on the aspect-preserved frame, long side 1024 (s = source px
 * → model px); sw/sh are the shared stored-matte dims. */
function rotoAnalysisDims(asset) {
  const s = rotoSam.ROTO_INPUT_LONG / Math.max(asset.w, asset.h);
  const { sw, sh } = rotoStoreDims(asset);
  return {
    s,
    rw: Math.max(1, Math.round(asset.w * s)),
    rh: Math.max(1, Math.round(asset.h * s)),
    sw, sh,
  };
}

/** Draw the RAW source frame (no transform, no effects) at rw×rh and read
 * it back for the model. Videos must already be seeked. */
function rotoDrawSamSource(asset, clip, t, rw, rh) {
  rotoSamScratch ??= new OffscreenCanvas(1, 1);
  if (rotoSamScratch.width !== rw || rotoSamScratch.height !== rh) {
    rotoSamScratch.width = rw;
    rotoSamScratch.height = rh;
    rotoSamScratchCtx = null;
  }
  rotoSamScratchCtx ??= rotoSamScratch.getContext('2d', { willReadFrequently: true });
  rotoSamScratchCtx.drawImage(rotoSourceHandle(asset, clip, t), 0, 0, rw, rh);
  return rotoSamScratchCtx.getImageData(0, 0, rw, rh);
}

/** The prompt group at a SOURCE time (half-frame tolerance). */
function rotoGroupAtSrc(node, src, tol, create) {
  node.prompts ??= [];
  let g = node.prompts.find((p) => Math.abs(p.t - src) <= tol);
  if (!g && create) {
    g = { t: src, points: [] };
    node.prompts.push(g);
    node.prompts.sort((a, b) => a.t - b.t);
  }
  return g ?? null;
}

/** The prompt group at comp time t. Stills collapse to one group. */
function rotoPromptGroupAt(info, t, create) {
  const { node, clip, asset } = info;
  const still = asset.kind !== 'video' && asset.kind !== 'gif';
  const src = still ? 0 : srcTime(clip, t);
  const tol = Math.max(1e-4, clipRate(clip) / comp.fps / 2);
  return rotoGroupAtSrc(node, src, tol, create);
}

// Guidance is painted as strokes of labeled points — a drag samples one
// every few source pixels. Caps keep a scribble from flooding the decoder.
const ROTO_STROKE_CAP = 24;   // points one drag may add
const ROTO_GROUP_CAP = 64;    // points one frame may hold

function rotoStrokeStep(asset) { return Math.max(8, asset.w / 80); }

function drawRotoPoints(octx, d, asset, group) {
  const th = d.rot * Math.PI / 180;
  const c = Math.cos(th);
  const sn = Math.sin(th);
  // Painted strokes carry many points — shrink the dots so they read as a
  // stroke rather than a wall of markers.
  const dense = (group?.points.length ?? 0) > 8;
  const r = Math.max(dense ? 2.5 : 4, comp.width / (dense ? 380 : 220));
  for (const p of group?.points ?? []) {
    const lx = (p.x - asset.w / 2) * d.scaleX;
    const ly = (p.y - asset.h / 2) * d.scaleY;
    const px = d.x + c * lx - sn * ly;
    const py = d.y + sn * lx + c * ly;
    octx.beginPath();
    octx.arc(px, py, r, 0, Math.PI * 2);
    octx.fillStyle = p.label ? '#37d67a' : '#e5484d';
    octx.fill();
    octx.lineWidth = Math.max(1.5, r / 4);
    octx.strokeStyle = '#000';
    octx.stroke();
  }
}

/** Centroid, principal-axis angle and bounding box of one store-space
 * soft mask, in SOURCE pixels/degrees — one motion-track sample
 * [cx, cy, angleDeg, bboxW, bboxH]. Alpha-weighted moments; the angle is
 * the mask's principal axis (defined mod 180° — the bake unwraps it).
 * Null when the mask is near-empty. Store space keeps the source aspect,
 * so one uniform factor maps back and the angle survives unchanged. */
function rotoMaskMoments(mask, w, h, asset) {
  let m00 = 0;
  let mx = 0;
  let my = 0;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const a = mask[y * w + x];
      if (!a) continue;
      m00 += a;
      mx += a * x;
      my += a * y;
      if (a >= 128) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  if (m00 < 255 * 20 || x1 < x0) return null;   // ~20 solid px minimum
  const cx = mx / m00;
  const cy = my / m00;
  let u20 = 0;
  let u02 = 0;
  let u11 = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const a = mask[y * w + x];
      if (!a) continue;
      const dx = x - cx;
      const dy = y - cy;
      u20 += a * dx * dx;
      u02 += a * dy * dy;
      u11 += a * dx * dy;
    }
  const angle = 0.5 * Math.atan2(2 * u11, u20 - u02) * 180 / Math.PI;
  const k = asset.w / w;
  return [cx * k, cy * k, angle, (x1 - x0 + 1) * k, (y1 - y0 + 1) * k];
}

/** SAM analysis monitor: the frame just segmented, its mask tinted green,
 * and the detector's box. Unlike the auto monitor this one is PAINTABLE —
 * brush on it to correct the track mid-flight. */
let rotoMonitorStage = null;

function drawRotoSamMonitor(img, mask, mw, mh, box, fi) {
  maskOverlay.width = comp.width;
  maskOverlay.height = comp.height;
  const octx = maskOverlay.getContext('2d');
  rotoMonitorStage ??= new OffscreenCanvas(1, 1);
  if (rotoMonitorStage.width !== img.width || rotoMonitorStage.height !== img.height) {
    rotoMonitorStage.width = img.width;
    rotoMonitorStage.height = img.height;
  }
  rotoMonitorStage.getContext('2d').putImageData(img, 0, 0);
  const k = Math.min(comp.width / img.width, comp.height / img.height);
  const dw = img.width * k;
  const dh = img.height * k;
  const dx = (comp.width - dw) / 2;
  const dy = (comp.height - dh) / 2;
  octx.fillStyle = '#000';
  octx.fillRect(0, 0, comp.width, comp.height);
  octx.drawImage(rotoMonitorStage, dx, dy, dw, dh);
  if (mask) {
    const tint = rotoSam.maskToCanvas(mask, mw, mh);
    const tctx = tint.getContext('2d');
    tctx.globalCompositeOperation = 'source-in';
    tctx.fillStyle = '#37d67a';
    tctx.fillRect(0, 0, mw, mh);
    octx.globalAlpha = 0.45;
    octx.drawImage(tint, dx, dy, dw, dh);
    octx.globalAlpha = 1;
  }
  if (box) {   // box is in the frame's own (resized) pixel space
    octx.lineWidth = 2;
    octx.strokeStyle = '#ffd24a';
    octx.strokeRect(dx + box[0] * k, dy + box[1] * k, (box[2] - box[0]) * k, (box[3] - box[1]) * k);
  }
  // Where clicks on the monitor land, and which frame they belong to.
  if (rotoJob) rotoJob.monitorFit = { dx, dy, k, iw: img.width, ih: img.height, fi };
}

/* ---- correcting the track WHILE it analyzes --------------------------
 * The SAM monitor is paintable: press and the walk pauses, drag positive
 * (or Alt/right = negative) guidance over the frame on screen, release
 * and the walk rewinds to that frame, re-decodes with the new anchor,
 * and continues — so a mask that grabs a lamp post is fixed the moment
 * it happens, not after a full pass. (Gated on job.ctx, which only the
 * SAM engine sets — the auto monitor is display-only.) */

let rotoMonitorStroke = null;   // { imgPts, label, fi } during a monitor drag

function rotoMonitorImgPoint(e) {
  const fit = rotoJob?.monitorFit;
  if (!fit) return null;
  const rect = maskOverlay.getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width * maskOverlay.width;
  const y = (e.clientY - rect.top) / rect.height * maskOverlay.height;
  const ix = (x - fit.dx) / fit.k;
  const iy = (y - fit.dy) / fit.k;
  return ix >= 0 && iy >= 0 && ix < fit.iw && iy < fit.ih ? [ix, iy] : null;
}

function rotoMonitorDot(p, label) {
  const fit = rotoJob?.monitorFit;
  if (!fit) return;
  const octx = maskOverlay.getContext('2d');
  octx.beginPath();
  octx.arc(fit.dx + p[0] * fit.k, fit.dy + p[1] * fit.k, Math.max(3, maskOverlay.width / 300), 0, Math.PI * 2);
  octx.fillStyle = label ? '#37d67a' : '#e5484d';
  octx.fill();
  octx.lineWidth = 1.5;
  octx.strokeStyle = '#000';
  octx.stroke();
}

maskOverlay.addEventListener('pointerdown', (e) => {
  const job = rotoJob;
  if (!job?.ctx || !job.monitorFit || (e.button !== 0 && e.button !== 2)) return;
  const p = rotoMonitorImgPoint(e);
  if (!p) return;
  e.stopPropagation();
  e.preventDefault();
  job.hold = true;   // frames stop advancing while the brush is down
  rotoMonitorStroke = {
    label: (e.button === 2 || e.altKey) ? 0 : 1,
    imgPts: [p],
    fi: job.monitorFit.fi,
  };
  try { maskOverlay.setPointerCapture(e.pointerId); } catch {}
  rotoMonitorDot(p, rotoMonitorStroke.label);
});

maskOverlay.addEventListener('pointermove', (e) => {
  if (!rotoMonitorStroke || !rotoJob) return;
  const p = rotoMonitorImgPoint(e);
  if (!p) return;
  const pts = rotoMonitorStroke.imgPts;
  if (pts.length >= ROTO_STROKE_CAP) return;
  const [lx, ly] = pts[pts.length - 1];
  if ((p[0] - lx) ** 2 + (p[1] - ly) ** 2 < 100) return;   // ≥10 monitor px apart
  pts.push(p);
  rotoMonitorDot(p, rotoMonitorStroke.label);
});

const endRotoMonitorStroke = () => {
  const job = rotoJob;
  const stroke = rotoMonitorStroke;
  rotoMonitorStroke = null;
  if (!job) return;
  if (stroke && job.ctx) {
    const { node, s, src0, srcStep, still, tol } = job.ctx;
    const src = still ? 0 : src0 + stroke.fi * srcStep;
    const g = rotoGroupAtSrc(node, src, tol, true);
    for (const [ix, iy] of stroke.imgPts) {
      if (g.points.length >= ROTO_GROUP_CAP) break;
      g.points.push({ x: Math.round(ix / s), y: Math.round(iy / s), label: stroke.label });
    }
    job.correction = { fi: stroke.fi, group: g };
    scheduleSave();
    refreshRotoRows(node);
  }
  job.hold = false;
  job.release?.();
  job.release = null;
};
maskOverlay.addEventListener('pointerup', endRotoMonitorStroke);
maskOverlay.addEventListener('pointercancel', endRotoMonitorStroke);

/**
 * SAM engine: track the picked object across the source clip. Walks comp
 * frames over the clip's extent: forward from the earliest prompt frame
 * to the end, then backward to the start. Each frame runs encoder +
 * decoder; between anchors the decoder is steered by points tracked out
 * of the previous frame's mask plus its low-res logits as a prior (SAM's
 * iterative-refine input). Frames carrying user prompts re-anchor the
 * track exactly there.
 */
async function analyzeRotoSamNode(ownerClip, ctx, node, opts = {}) {
  if (rotoJob?.nodeId === node.id) { rotoJob.cancel = true; return; }
  if (rotoJob || offlineJob || loopJob) { setStatus('another job is running — finish or cancel it first'); return; }
  const hit = node.sourceClipId ? findClip(comp, node.sourceClipId) : null;
  const clip = hit?.clip;
  const asset = clip && assets.get(clip.assetId);
  if (!clip || !asset?.ready) { setStatus('roto: choose a source layer first'); return; }
  // Track-from-here: re-walk only [current frame, end] and keep every
  // earlier frame's analyzed mask — the cheap way to clean up a track
  // that lost the subject partway through.
  const fromHere = !!opts.fromHere && !!node.seq?.count;
  const prompts = (node.prompts ?? []).filter((g) => g.points.some((p) => p.label));
  const query = node.query?.trim() || null;
  if (!prompts.length && !query && !fromHere) {
    setStatus('roto: pick the object (✎ Pick) or describe it in the text box first');
    return;
  }
  pause();
  stopRotoEdit();
  const tRestore = tCur;
  const job = (rotoJob = { cancel: false, nodeId: node.id });
  renderInspector();   // swap the row's Analyze button to Cancel
  document.body.classList.add('roto-analyzing');   // shows the monitor overlay
  document.body.classList.add('roto-monitor-paint');   // …and makes it paintable
  try {
    const rt = await rotoSam.loadRoto(setStatus);
    const dt = query ? await rotoSam.loadDetector(setStatus) : null;
    const { s, rw, rh, sw, sh } = rotoAnalysisDims(asset);
    const plan = rotoWalkPlan(clip, asset);
    const { still, total, src0, srcStep } = plan;

    // Snap prompt groups to frame indices; later groups win a collision.
    const anchors = new Map();
    for (const g of prompts) {
      const fi = (still || !(Math.abs(srcStep) > 1e-9)) ? 0
        : clamp(Math.round((g.t - src0) / srcStep), 0, total - 1);
      anchors.set(fi, g);
    }
    // With a text query alone there is no anchor — start at the front.
    const first = anchors.size ? Math.min(...anchors.keys()) : 0;
    const vw = Math.round(rw / 4);   // valid low-res grid extent
    const vh = Math.round(rh / 4);
    // Track-from-here pre-fills the blob array from the stored pass, so
    // frames before fStart survive verbatim (and a cancel keeps the old
    // tail too). Needs the stored grid to still match — a retimed or
    // retrimmed clip must re-analyze in full.
    let fStart = 0;
    let oldPass = null;
    if (fromHere) {
      const old = node.seq;
      const gridOk = old.count === total && old.w === sw && old.h === sh
        && Math.abs(old.src0 - src0) <= (Math.abs(srcStep) || 1e-3) / 2
        && Math.abs((old.srcStep ?? 0) - (still ? 0 : srcStep)) < 1e-9;
      oldPass = gridOk ? await rotoBlobsFor(node).catch(() => null) : null;
      if (!oldPass) {
        setStatus('roto: the clip’s timing changed since analysis — Re-analyze the whole clip');
        return;
      }
      // Same snapping as the prompt anchors, so a group painted on this
      // frame lands exactly on the walk's starting index.
      fStart = (still || !(Math.abs(srcStep) > 1e-9)) ? 0
        : clamp(Math.round((srcTime(clip, opts.fromT ?? tRestore) - src0) / srcStep), 0, total - 1);
    }
    const blobs = oldPass ? oldPass.slice() : new Array(total).fill(null);
    // Motion-track samples ride the same grid as the masks — captured here
    // because the raw mask arrays only exist during the walk. Same
    // prefill/merge story as the blobs.
    const oldTrack = node.track && node.track.count === total
      && Math.abs(node.track.src0 - src0) <= (Math.abs(srcStep) || 1e-3) / 2
      && Math.abs((node.track.srcStep ?? 0) - (still ? 0 : srcStep)) < 1e-9
      ? node.track.samples : null;
    const samples = (fromHere && oldTrack) ? oldTrack.slice() : new Array(total).fill(null);
    const emptyMask = new Uint8ClampedArray(sw * sh);
    // Everything the monitor's correction handlers need to map a painted
    // stroke back into a prompt group on the right frame.
    job.ctx = {
      node, s, src0, srcStep, still,
      tol: Math.max(1e-4, Math.abs(srcStep) / 2 || 1e-4),
    };
    let done = 0;
    let misses = 0;

    const kStore = sw / rw;   // resized-1024 px → stored-mask px
    const seg = async (from, to, dir, init = {}) => {
      let pts = init.pts ?? null;
      let labs = init.labs ?? null;
      let prior = init.prior ?? null;   // previous frame's chosen low-res logits
      let prevBox = null;     // last mask footprint, for detection stickiness
      let prevImg = null;     // last frame's pixels, for motion estimation
      let prevArea = 0;       // last accepted mask area (sanity ladder)
      let prevStore = null;   // last store-res logits (boundary hysteresis)
      for (let fi = from; ; fi += dir) {
        if (job.cancel) return;
        // Brush down on the monitor: wait it out (event-driven, no spin).
        if (job.hold) await new Promise((r) => { job.release = r; });
        if (job.cancel) return;
        // A painted correction re-anchors its frame and rewinds the walk
        // there. The prior is from a frame at most a couple ahead — close
        // enough, and the new anchor points dominate the decode anyway.
        if (job.correction) {
          const { fi: cfi, group } = job.correction;
          job.correction = null;
          anchors.set(cfi, group);
          fi = cfi;
        }
        // A grid slot no comp frame lands on (fast time-remap legs) has
        // nothing to analyze — step over it.
        const t = plan.tAt(fi);
        if (t == null) {
          if (fi === to) return;
          continue;
        }
        // The playhead follows the walk (and rewinds with corrections) so
        // the timeline shows where the analysis is. tick() is parked while
        // rotoJob is set, so nothing fights over tCur.
        tCur = t;
        timeline.updatePlayhead();
        if (!still) await rotoSeekSource(asset, clip, t);
        const img = rotoDrawSamSource(asset, clip, t, rw, rh);

        // Motion compensation: every prompt (points, prior, boxes)
        // describes where the object WAS — measure how far it moved and
        // carry them along, or fast motion walks out from under its own
        // guidance and the track drifts onto the trail.
        let dx = 0;
        let dy = 0;
        if (prevImg && prior) {
          const bb = rotoSam.lowResBbox(prior, vw, vh);
          if (bb) [dx, dy] = rotoSam.estimateShift(prevImg, img, bb);
          if (dx || dy) {
            prior = rotoSam.shiftGrid(prior, Math.round(dx / 4), Math.round(dy / 4));
            if (pts) pts = pts.map(([x, y]) => [x + dx, y + dy]);
            if (prevBox) prevBox = [prevBox[0] + dx, prevBox[1] + dy, prevBox[2] + dx, prevBox[3] + dy];
          }
        }
        const dxs = Math.round(dx * kStore);
        const dys = Math.round(dy * kStore);

        const emb = await rotoRun(() => rotoSam.encodeFrame(rt, img));
        // Text query: re-detect on EVERY frame, preferring the candidate
        // overlapping the previous frame's (motion-shifted) mask so the
        // track stays on the same instance among lookalikes.
        let box = null;
        if (dt) {
          const dets = await rotoRun(() => rotoSam.detectQuery(dt, img, query));
          let bestScore = 0;
          for (const cand of dets) {
            const sc = prevBox ? cand.score * (0.3 + 0.7 * rotoSam.boxIoU(cand.box, prevBox)) : cand.score;
            if (sc > bestScore) { bestScore = sc; box = cand.box; }
          }
          if (!box) misses++;
        }
        const anchor = anchors.get(fi);
        if (anchor) {
          pts = anchor.points.map((p) => [p.x * s, p.y * s]);
          labs = anchor.points.map((p) => p.label);
        }
        // A fresh detection replaces tracked points (the box is the better
        // signal); user anchor points always ride along. Tracked points
        // carry the frames where detection misses.
        const usePts = anchor || !box ? pts : null;
        let res = null;
        if (usePts?.length || box) {
          // prevLow = the shifted prior: the multi-mask candidate most
          // consistent with last frame wins, not the decoder's favourite —
          // that's what stops part/whole flip-flopping.
          const dec = (o) => rotoRun(() => rotoSam.decodeMask(rt, emb,
            { prior, prevLow: prior, outW: sw, outH: sh, ...o }));
          res = await dec({ points: usePts, labels: usePts ? labs : null, box });
          // Sanity ladder, pure-tracking frames only (anchors and
          // detections are authoritative): an implausible area jump is a
          // failed decode, not the object teleporting.
          if (!anchor && !box && prevArea > 300
              && (res.area < prevArea * 0.3 || res.area > prevArea * 3)) {
            const pb = rotoSam.lowResBbox(prior, vw, vh);
            const res2 = pb
              ? await dec({ box: [pb[0] - 8, pb[1] - 8, pb[2] + 8, pb[3] + 8] })
              : null;
            if (res2 && res2.area >= prevArea * 0.3 && res2.area <= prevArea * 3) {
              res = res2;
            } else if (blobs[fi - dir]) {
              // Hold last frame's mask; prompts stay motion-shifted so the
              // track can re-acquire when the scene settles. (prevStore's
              // offset goes slightly stale across a hold — hysteresis is a
              // nicety, holds are rare.)
              blobs[fi] = blobs[fi - dir];
              samples[fi] = samples[fi - dir];
              prevImg = img;
              drawRotoSamMonitor(img, null, sw, sh, null, fi);
              done++;
              setStatus(`roto: analyzing ${Math.min(done, total)}/${total} — paint mistakes on the monitor (Alt = not the object)`,
                Math.min(1, done / total));
              await nextTask();
              if (fi === to) return;
              continue;
            }
          }
          // Steady the boundary against last frame's shifted logits —
          // the mask keeps SAM's soft edge, but its wobble is damped.
          const hy = rotoSam.temporalSoftMask(res.logits, prevStore, sw, sh, dxs, dys);
          res.mask = hy.mask;
          prevArea = res.area;
          prevStore = res.logits;
          prior = res.lowRes;
          prevBox = rotoSam.lowResBbox(res.lowRes, vw, vh) ?? prevBox;
          // Steer the NEXT frame from this mask — unless it re-anchors, or
          // the object vanished (then keep the last good points and prior
          // so it can be picked back up when it reappears).
          if (!anchors.has(fi + dir)) {
            const tracked = rotoSam.trackPoints(res.lowRes, vw, vh);
            if (tracked.length) {
              pts = tracked;
              labs = tracked.map(() => 1);
            }
          }
        }
        prevImg = img;
        blobs[fi] = await rotoSam.maskToCanvas(res ? res.mask : emptyMask, sw, sh).convertToBlob({ type: 'image/png' });
        samples[fi] = res ? rotoMaskMoments(res.mask, sw, sh, asset) : null;
        drawRotoSamMonitor(img, res?.mask ?? null, sw, sh, box, fi);
        done++;
        setStatus(`roto: analyzing ${Math.min(done, total)}/${total} — paint mistakes on the monitor (Alt = not the object)`,
          Math.min(1, done / total));
        await nextTask();   // let the UI paint the monitor (never setTimeout)
        if (fi === to) return;
      }
    };
    if (fromHere) {
      // Seed the walk so it CONTINUES the track instead of restarting
      // blind: an anchor painted on the start frame dominates anyway;
      // otherwise steer from that frame's own stored mask (tracked points
      // + logit prior), exactly as if the original walk were resuming.
      let init = {};
      if (!anchors.has(fStart)) {
        const prior0 = await rotoStoredPriorAt(node, fStart, asset);
        const seedPts = prior0 ? rotoSam.trackPoints(prior0, vw, vh) : [];
        if (seedPts.length) {
          init = { pts: seedPts, labs: seedPts.map(() => 1), prior: prior0 };
        } else if (!query) {
          // Nothing to continue from (empty/missing mask here) and no
          // detector to re-acquire with — an unguided walk would just
          // blank the tail.
          setStatus('roto: no subject on this frame to continue from — paint a point on it first');
          return;
        }
      }
      await seg(fStart, total - 1, +1, init);
    } else {
      await seg(first, total - 1, +1);
      if (!job.cancel && first > 0) await seg(first, 0, -1);   // first is redone — cheap, keeps the code simple
    }
    // A correction painted at (or after) the walk's end still applies:
    // re-walk from it to the tail until the user's brush goes quiet.
    while (!job.cancel && (job.hold || job.correction)) {
      if (job.hold) await new Promise((r) => { job.release = r; });
      if (job.correction && !job.cancel) await seg(job.correction.fi, total - 1, +1);
    }
    if (query && misses && !job.cancel)
      console.warn(`roto: “${query}” not detected on ${misses} of ${total} frames (tracked points carried those)`);

    const doneCount = blobs.filter(Boolean).length;
    let mergedOld = false;
    if (doneCount) {
      const newSeq = { src0, srcStep: still ? 0 : srcStep, count: total, w: sw, h: sh };
      // A cancelled re-analysis must not discard the previous pass: where
      // the timing grid still matches, every frame the new walk didn't
      // reach keeps its old mask. Only a COMPLETED re-analysis (or Clear)
      // replaces the whole sequence.
      let out = blobs;
      const old = node.seq;
      if (job.cancel && old
          && old.count === newSeq.count && old.w === newSeq.w && old.h === newSeq.h
          && Math.abs(old.src0 - newSeq.src0) <= (Math.abs(newSeq.srcStep) || 1e-3) / 2
          && Math.abs((old.srcStep ?? 0) - newSeq.srcStep) < 1e-9) {
        const oldBlobs = await rotoBlobsFor(node).catch(() => null);
        if (oldBlobs) {
          out = blobs.map((b, i) => b ?? oldBlobs[i] ?? null);
          mergedOld = true;
        }
      }
      node.seq = newSeq;
      resetRotoRuntime(node);
      node._rotoBlobs = out;
      // The motion track merges exactly like the blobs: prefilled for
      // Track-from-here, old samples fill the frames a cancelled full
      // walk never reached.
      node.track = {
        v: 1,
        src0,
        srcStep: still ? 0 : srcStep,
        count: total,
        samples: (job.cancel && oldTrack && !fromHere)
          ? samples.map((s, i) => s ?? oldTrack[i] ?? null)
          : samples,
      };
      await idbSet(rotoStoreKey(node), { v: 1, ...newSeq, blobs: out })
        .catch((e) => console.warn('roto: idb save failed:', e));
      ctx.structure();
      scheduleSave();
      // A tracker baked from this node earlier follows re-analysis
      // automatically — the layer's keys refresh in place.
      if (node.trackClipId && findClip(comp, node.trackClipId)?.clip.kind === 'track')
        bakeTrackerLayer(node, { auto: true });
    }
    setStatus(fromHere
      ? (job.cancel
        ? `roto: cancelled — ${done} frame${done === 1 ? '' : 's'} re-tracked, the rest keep the previous pass`
        : `roto: done — re-tracked ${done} frame${done === 1 ? '' : 's'} from frame ${fStart + 1}`)
      : job.cancel
        ? (mergedOld
          ? `roto: cancelled — ${doneCount} redone frame${doneCount === 1 ? '' : 's'} kept, previous pass preserved for the rest`
          : `roto: cancelled — ${doneCount} of ${total} frames kept`)
        : `roto: done — ${doneCount} frames tracked`);
  } catch (e) {
    console.error('roto analysis failed:', e);
    setStatus(`roto: failed — ${e.message}`);
  } finally {
    rotoJob = null;
    document.body.classList.remove('roto-analyzing');
    document.body.classList.remove('roto-monitor-paint');
    maskOverlay.getContext('2d').clearRect(0, 0, maskOverlay.width, maskOverlay.height);
    // Completed: back to where the user was parked. Cancelled: stay on the
    // frame that made them cancel — that's where the cleanup starts.
    if (!job.cancel) setTime(tRestore);
    else timeline.updatePlayhead();
    renderInspector();
  }
}

/** Encoder pass for the pick preview, cached per (asset, source time) so
 * adding points to the same frame only re-runs the (fast) decoder. */
async function rotoPreviewEmb(rt, info, t, rw, rh) {
  const key = `${info.asset.id}:${srcTime(info.clip, t).toFixed(4)}:${rw}`;
  if (rotoEmbCache?.key === key) return rotoEmbCache.emb;
  await rotoSeekSource(info.asset, info.clip, t);
  const img = rotoDrawSamSource(info.asset, info.clip, t, rw, rh);
  const emb = await rotoRun(() => rotoSam.encodeFrame(rt, img));
  rotoEmbCache = { key, emb };
  return emb;
}

/** The STORED mask of sequence frame `idx` as confident logits on the 256
 * grid — the decoder's refinement-prior format. Used to seed touch-ups
 * (refine the analysis instead of restarting from new strokes alone) and
 * Track-from-here (continue the track from a frame's own mask). */
async function rotoStoredPriorAt(node, idx, asset) {
  if (idx < 0) return null;
  const bm = await ensureRotoBitmap(node, idx).catch(() => null);
  if (!bm) return null;
  const { rw, rh } = rotoAnalysisDims(asset);
  const c = new OffscreenCanvas(256, 256);
  const cx = c.getContext('2d', { willReadFrequently: true });
  cx.drawImage(bm, 0, 0, Math.round(rw / 4), Math.round(rh / 4));   // valid region of SAM's padded grid
  const d = cx.getImageData(0, 0, 256, 256).data;
  const out = new Float32Array(256 * 256);
  for (let i = 0; i < out.length; i++) out[i] = d[i * 4 + 3] > 127 ? 6 : -6;
  return out;
}

async function rotoStoredPrior(info, t) {
  return rotoStoredPriorAt(info.node, rotoSeqIndexExact(info.node, info.clip, t), info.asset);
}

/** SAM engine: redraw the pick overlay — prompt dots immediately, then
 * (given a positive point, a query hit, or a stored mask to refine) the
 * model's live mask preview, green-tinted. */
async function updateRotoSamOverlay() {
  const info = rotoEditContext();
  if (!info) return;
  const t = tCur;
  const d = drawForClip(info.clip, t);
  maskOverlay.width = comp.width;
  maskOverlay.height = comp.height;
  const octx = maskOverlay.getContext('2d');
  octx.clearRect(0, 0, comp.width, comp.height);
  if (!d) return;
  const group = rotoPromptGroupAt(info, t, false);
  drawRotoPoints(octx, d, info.asset, group);
  const query = info.node.query?.trim() || null;
  const hasPositive = !!group?.points.some((p) => p.label);
  const hasAny = (group?.points.length ?? 0) > 0;
  if (!hasAny && !query) { rotoCommitPending = null; return; }
  if (rotoPreviewBusy) { rotoPreviewQueued = true; return; }
  rotoPreviewBusy = true;
  try {
    const rt = await rotoSam.loadRoto(setStatus);
    const { s, rw, rh, sw, sh } = rotoAnalysisDims(info.asset);
    const emb = await rotoPreviewEmb(rt, info, t, rw, rh);
    // First touch of an analyzed frame: seed the refinement prior from the
    // STORED mask, so strokes refine the analysis instead of restarting —
    // this is also what lets a negatives-only cleanup stroke work.
    if (rotoEmbCache && rotoEmbCache.lowRes == null && info.node.seq?.count)
      rotoEmbCache.lowRes = await rotoStoredPrior(info, t);
    const prior = rotoEmbCache?.lowRes ?? null;
    // Same frame the encoder just saw — the element is already positioned.
    let box = null;
    let boxScore = 0;
    if (query) {
      const dt = await rotoSam.loadDetector(setStatus);
      const img = rotoDrawSamSource(info.asset, info.clip, t, rw, rh);
      const best = (await rotoRun(() => rotoSam.detectQuery(dt, img, query)))[0];
      if (best) { box = best.box; boxScore = best.score; }
    }
    if (!box && !hasAny) {
      setStatus(`roto: “${query}” not found on this frame — try rewording, or click the object`);
      return;
    }
    if (!box && !hasPositive && !prior) {
      setStatus('roto: negative strokes alone need an analyzed frame — paint the object first');
      return;
    }
    const res = await rotoRun(() => rotoSam.decodeMask(rt, emb, {
      points: hasAny ? group.points.map((p) => [p.x * s, p.y * s]) : null,
      labels: hasAny ? group.points.map((p) => p.label) : null,
      box,
      // SAM's intended refinement loop: each preview's low-res logits seed
      // the next decode of the SAME frame, so successive strokes refine
      // the mask instead of restarting it. Dropped on frame/query change.
      // prevLow keeps the multi-mask head from flipping part/whole between
      // strokes.
      prior,
      prevLow: prior,
      outW: sw, outH: sh,
    }));
    if (rotoEmbCache) rotoEmbCache.lowRes = res.lowRes;
    if (!rotoEdit) return;
    const stage = rotoSam.maskToCanvas(res.mask, sw, sh);
    octx.clearRect(0, 0, comp.width, comp.height);
    drawRotoMatteTint(octx, d, info.asset, stage);
    if (box) {
      // Detection box, path built in source space, stroked in comp px.
      octx.save();
      octx.translate(d.x, d.y);
      octx.rotate(d.rot * Math.PI / 180);
      octx.scale(d.scaleX, d.scaleY);
      octx.beginPath();
      octx.rect(box[0] / s - info.asset.w / 2, box[1] / s - info.asset.h / 2,
        (box[2] - box[0]) / s, (box[3] - box[1]) / s);
      octx.restore();
      octx.lineWidth = 2;
      octx.strokeStyle = '#ffd24a';
      octx.stroke();
    }
    drawRotoPoints(octx, d, info.asset, group);
    setStatus(box
      ? `roto: found “${query}” (${(boxScore * 100).toFixed(0)}%) — refine with clicks, or Analyze`
      : `roto: preview ok (score ${res.score.toFixed(2)}) — add points to refine, or Analyze`);
    // A finished stroke on an analyzed frame bakes the repair into the
    // cached sequence (its own status message wins).
    if (rotoCommitPending?.nodeId === info.node.id && Math.abs(rotoCommitPending.t - t) < 1e-6)
      await commitRotoFrame(info, t, stage, sw, sh);
    rotoCommitPending = null;
  } catch (e) {
    console.error('roto preview failed:', e);
    setStatus(`roto: preview failed — ${e.message}`);
  } finally {
    rotoPreviewBusy = false;
    if (rotoPreviewQueued) {
      rotoPreviewQueued = false;
      updateRotoOverlay();
    }
  }
}

/* ---- motion tracker → null layer -------------------------------------
 * The SAM walk stores one sample per analyzed frame (node.track — mask
 * centroid, principal-axis angle, bbox, in SOURCE space, keyed by source
 * time exactly like the masks). Baking maps each comp frame's sample
 * through the source clip's LIVE transform and writes real keyframes on a
 * tracker-null clip — position absolute, rotation and bbox-scale relative
 * to the track's first frame. Other layers reference the null through a
 * prop driver with source 'track' (see trackSignal). */

function bakeTrackerLayer(node, { auto = false } = {}) {
  const hit = node.sourceClipId ? findClip(comp, node.sourceClipId) : null;
  const clip = hit?.clip;
  const asset = clip && assets.get(clip.assetId);
  const tr = node.track;
  if (!clip || !asset?.ready || !tr?.samples?.some(Boolean)) {
    if (!auto) setStatus('roto: no motion samples yet — Analyze first');
    return;
  }
  const fps = comp.fps;
  const t0 = clip.start;
  const t1 = Math.min(clipEnd(clip), comp.dur);
  const f0 = Math.max(0, Math.ceil(t0 * fps - 1e-6));
  const fN = Math.max(f0, Math.ceil(t1 * fps - 1e-6) - 1);
  // Walk comp frames and look samples up BY SOURCE TIME, so a clip that
  // was moved / trimmed / retimed after analysis still bakes correctly.
  const keys = [];   // [t, x, y, rotRaw, size] in comp space
  for (let f = f0; f <= fN; f++) {
    const t = f / fps;
    const src = srcTime(clip, t);
    const idx = tr.count === 1 || !(Math.abs(tr.srcStep) > 1e-9) ? 0
      : Math.round((src - tr.src0) / tr.srcStep);
    const s = idx >= 0 && idx < tr.count ? tr.samples[idx] : null;
    if (!s) continue;
    const d = drawForClip(clip, t);
    if (!d) continue;
    const th = d.rot * Math.PI / 180;
    const c = Math.cos(th);
    const sn = Math.sin(th);
    const lx = (s[0] - asset.w / 2) * d.scaleX;
    const ly = (s[1] - asset.h / 2) * d.scaleY;
    keys.push([
      t,
      d.x + c * lx - sn * ly,
      d.y + sn * lx + c * ly,
      s[2] + d.rot,
      Math.sqrt(Math.max(1, s[3] * Math.abs(d.scaleX)) * Math.max(1, s[4] * Math.abs(d.scaleY))),
    ]);
  }
  if (!keys.length) {
    if (!auto) setStatus('roto: the analyzed range holds no usable samples — re-analyze');
    return;
  }
  // The principal axis is only defined mod 180° — unwrap to the nearest
  // continuation so rotation is continuous, then zero it at the track's
  // start (an absolute axis angle means nothing to a transform).
  let prev = keys[0][3];
  let acc = 0;
  for (const k of keys) {
    let dl = k[3] - prev;
    while (dl > 90) dl -= 180;
    while (dl < -90) dl += 180;
    prev = k[3];
    acc += dl;
    k[3] = acc;
  }
  const size0 = keys[0][4] || 1;
  history.record(comp, () => {
    let trk = node.trackClipId ? findClip(comp, node.trackClipId)?.clip : null;
    if (trk?.kind !== 'track') trk = null;
    const dur = Math.max(1 / fps, keys.at(-1)[0] - keys[0][0] + 1 / fps);
    if (!trk) {
      trk = newTrackClip(comp, `⌖ ${clip.name}`, keys[0][0], dur);
      const track = newTrack(trk.name);
      track.clips.push(trk);
      comp.tracks.unshift(track);
      node.trackClipId = trk.id;
    } else {
      trk.start = keys[0][0];
      trk.dur = dur;
    }
    for (const [propKey, ki] of [['x', 1], ['y', 2], ['rot', 3]]) {
      const p = trk.props[propKey];
      p.keys = keys.map((k) => ({ t: k[0] - trk.start, v: k[ki], e: 'linear' }));
      p.anim = true;
      p.v = keys[0][ki];
    }
    for (const propKey of ['scaleX', 'scaleY']) {
      const p = trk.props[propKey];
      p.keys = keys.map((k) => ({ t: k[0] - trk.start, v: 100 * k[4] / size0, e: 'linear' }));
      p.anim = true;
      p.v = 100;
    }
    ensureDur(comp);
  });
  onModelChange({ structural: true });
  scheduleSave();
  const trkClip = findClip(comp, node.trackClipId)?.clip;
  if (!auto && trkClip) timeline.selectClip(trkClip.id);
  setStatus(`tracker ${auto ? 'updated' : 'created'} — ${keys.length} keys on “${trkClip?.name ?? 'tracker'}”; drive any transform with a ~ driver, source Tracker`);
}

/* ---- key-color eyedropper -------------------------------------------- */

let pickState = null;   // { node } while waiting for a preview click

function startColorPick(node) {
  pickState = { node };
  canvasStack.style.cursor = 'crosshair';
  setStatus('click the preview to sample the key color (Esc cancels)');
}

function endColorPick() {
  pickState = null;
  canvasStack.style.cursor = '';
}

/* Capture phase on the canvas stack so the pick wins over gizmo / pan. */
canvasStack.addEventListener('pointerdown', async (e) => {
  if (!pickState || e.button !== 0) return;
  e.stopPropagation();
  e.preventDefault();
  const { node } = pickState;
  endColorPick();
  const rect = canvas.getBoundingClientRect();
  const x = clamp(Math.floor((e.clientX - rect.left) / rect.width * comp.width), 0, comp.width - 1);
  const y = clamp(Math.floor((e.clientY - rect.top) / rect.height * comp.height), 0, comp.height - 1);
  // Sample the pre-effect composite — that's what key nodes see.
  const { pixels, width } = await fx.readPixels(fx.inputTexture);
  const i = (y * width + x) * 4;
  node.keyColor = '#' + [pixels[i], pixels[i + 1], pixels[i + 2]]
    .map((v) => v.toString(16).padStart(2, '0')).join('');
  prepareMaskNode(node);
  scheduleSave();
  renderInspector();
  setStatus(`key color ${node.keyColor}`);
}, true);

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && pickState) endColorPick();
});

/* ---- mask painting --------------------------------------------------- */

let maskEdit = null;   // { clipId, nodeId } | null
let gradState = null;

function makeMaskCanvas() {
  const c = document.createElement('canvas');
  c.width = comp.width;
  c.height = comp.height;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, c.width, c.height);
  return c;
}

function rebuildRuby(maskCanvas) {
  maskOverlay.width = maskCanvas.width;
  maskOverlay.height = maskCanvas.height;
  const rctx = maskOverlay.getContext('2d');
  const mctx = maskCanvas.getContext('2d');
  const img = mctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
  const out = rctx.createImageData(img.width, img.height);
  for (let i = 0; i < img.data.length; i += 4) {
    out.data[i] = 255;
    out.data[i + 3] = 255 - img.data[i];
  }
  rctx.putImageData(out, 0, 0);
}

function stampBrush(ctx, x, y, erase) {
  const r = Math.max(brush.size / 2, 1);
  const g = ctx.createRadialGradient(x, y, r * (1 - brush.soft), x, y, r);
  ctx.save();
  if (erase) {
    ctx.globalCompositeOperation = 'destination-out';
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
  } else {
    g.addColorStop(0, ctx._stampColor + '1)');
    g.addColorStop(1, ctx._stampColor + '0)');
  }
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function maskStateFor(clipId) {
  return clipMasks.get(clipId) ?? null;
}

function maskEditNode() {
  if (!maskEdit) return null;
  return maskStateFor(maskEdit.clipId)?.nodes.find((n) => n.id === maskEdit.nodeId) ?? null;
}

/** Push a paint node's canvas to the GPU after a stroke or clear. */
function uploadPaintNode(clipId, node) {
  if (mediaMaskTargets.has(clipId)) {
    if (node?._tex && node.source)
      fx.device.queue.copyExternalImageToTexture(
        { source: node.source }, { texture: node._tex }, [comp.width, comp.height]);
    return;
  }
  fx.updateGroupMask(clipId);   // fx clip: the engine owns the group's mask
}

function pushMaskToGpu() {
  if (maskEdit) uploadPaintNode(maskEdit.clipId, maskEditNode());
}

function maskStroke(x, y) {
  const node = maskEditNode();
  if (!node?.source) return;
  const mctx = node.source.getContext('2d');
  const rctx = maskOverlay.getContext('2d');
  if (brush.tool !== 'eraser' && brush.mode === 'hide') {
    mctx._stampColor = 'rgba(0,0,0,';
    stampBrush(mctx, x, y, false);
    rctx._stampColor = 'rgba(255,0,0,';
    stampBrush(rctx, x, y, false);
  } else {
    // Erasing restores the paint mask's white base and removes its red tint.
    mctx._stampColor = 'rgba(255,255,255,';
    stampBrush(mctx, x, y, false);
    stampBrush(rctx, x, y, true);
  }
  pushMaskToGpu();
}

function applyGradient(from, to) {
  const node = maskEditNode();
  if (!node?.source) return;
  if (Math.hypot(to[0] - from[0], to[1] - from[1]) < 2) return;
  const src = node.source;
  const hide = brush.mode === 'hide';

  const ramp = (ctx, c0, c1) => {
    let g;
    if (brush.tool === 'radial') {
      const r = Math.max(Math.hypot(to[0] - from[0], to[1] - from[1]), 2);
      g = ctx.createRadialGradient(from[0], from[1], 0, from[0], from[1], r);
    } else {
      g = ctx.createLinearGradient(from[0], from[1], to[0], to[1]);
    }
    g.addColorStop(0, c0);
    g.addColorStop(1, c1);
    return g;
  };

  const mctx = src.getContext('2d');
  mctx.save();
  mctx.globalCompositeOperation = 'source-over';
  mctx.fillStyle = ramp(mctx, hide ? '#000' : '#fff', hide ? '#fff' : '#000');
  mctx.fillRect(0, 0, src.width, src.height);
  mctx.restore();

  const rctx = maskOverlay.getContext('2d');
  rctx.save();
  rctx.globalCompositeOperation = 'source-over';
  rctx.clearRect(0, 0, maskOverlay.width, maskOverlay.height);
  rctx.fillStyle = ramp(rctx,
    hide ? 'rgba(255,0,0,1)' : 'rgba(255,0,0,0)',
    hide ? 'rgba(255,0,0,0)' : 'rgba(255,0,0,1)');
  rctx.fillRect(0, 0, maskOverlay.width, maskOverlay.height);
  rctx.restore();

  pushMaskToGpu();
}

function overlayToMedia(e) {
  const rect = maskOverlay.getBoundingClientRect();
  return [
    (e.clientX - rect.left) / rect.width * comp.width,
    (e.clientY - rect.top) / rect.height * comp.height,
  ];
}

/* Brush-size cursor: while the brush or eraser paints, the native cursor is
 * replaced by a circle matching the brush's on-screen diameter, so the
 * stroke footprint is visible before committing it. Gradient tools keep
 * the crosshair. */
const brushCursor = document.createElement('div');
brushCursor.id = 'brush-cursor';
brushCursor.hidden = true;
$('canvas-inner').appendChild(brushCursor);
let brushCursorPos = null;   // last pointer [clientX, clientY] over the overlay

function updateBrushCursor() {
  const active = maskEdit && (brush.tool === 'brush' || brush.tool === 'eraser');
  maskOverlay.style.cursor = active ? 'none' : '';
  if (!active || !brushCursorPos) {
    brushCursor.hidden = true;
    return;
  }
  const rect = maskOverlay.getBoundingClientRect();
  const innerR = $('canvas-inner').getBoundingClientRect();
  const d = brush.size * (rect.width / comp.width);   // comp px → screen px
  brushCursor.style.width = `${d}px`;
  brushCursor.style.height = `${d}px`;
  brushCursor.style.left = `${brushCursorPos[0] - innerR.left - d / 2}px`;
  brushCursor.style.top = `${brushCursorPos[1] - innerR.top - d / 2}px`;
  brushCursor.hidden = false;
}

maskOverlay.addEventListener('pointerleave', () => {
  brushCursorPos = null;
  updateBrushCursor();
});

let painting = false;
let lastPt = null;

maskOverlay.addEventListener('pointerdown', (e) => {
  if (!maskEdit || e.button !== 0) return;
  try { maskOverlay.setPointerCapture(e.pointerId); } catch {}
  if (brush.tool === 'brush' || brush.tool === 'eraser') {
    painting = true;
    lastPt = overlayToMedia(e);
    maskStroke(...lastPt);
  } else {
    gradState = { from: overlayToMedia(e) };
  }
});
maskOverlay.addEventListener('pointermove', (e) => {
  if (!maskEdit) return;
  brushCursorPos = [e.clientX, e.clientY];
  updateBrushCursor();
  if (gradState) {
    applyGradient(gradState.from, overlayToMedia(e));
    return;
  }
  if (!painting) return;
  const pt = overlayToMedia(e);
  const step = Math.max(brush.size / 4, 2);
  const d = Math.hypot(pt[0] - lastPt[0], pt[1] - lastPt[1]);
  const n = Math.max(1, Math.ceil(d / step));
  for (let i = 1; i <= n; i++)
    maskStroke(lastPt[0] + (pt[0] - lastPt[0]) * i / n, lastPt[1] + (pt[1] - lastPt[1]) * i / n);
  lastPt = pt;
});
maskOverlay.addEventListener('pointerup', (e) => {
  if (gradState && maskEdit) applyGradient(gradState.from, overlayToMedia(e));
  painting = false;
  lastPt = null;
  gradState = null;
  scheduleSave();
});

async function startMaskEdit(clip, nodeId) {
  // The brush paints in comp space, so the clip has to be the thing on
  // screen. (An empty or still-compiling stack is fine — the canvas is
  // app-side and the GPU picks it up on the next rebuild.)
  if (tCur < clip.start || tCur >= clipEnd(clip)) {
    setStatus('move the playhead over this clip to edit its mask');
    return;
  }
  stopRotoEdit();   // the two modes share the overlay canvas
  if (viewer.classList.contains('size-cover')) setViewMode('fit');
  const node = maskStateFor(clip.id)?.nodes.find((n) => n.id === nodeId);
  if (!node?.source) return;
  maskEdit = { clipId: clip.id, nodeId };
  rebuildRuby(node.source);
  maskOverlay.classList.toggle('paint-preview-hidden', !brush.showOverlay);
  document.body.classList.add('mask-editing');
  updateBrushCursor();
  setStatus(!brush.showOverlay ? 'painting mask — red overlay hidden' : clip.kind === 'media'
    ? 'painting mask — red = clip hidden'
    : 'painting mask — red = effect hidden');
  renderInspector();
}

function stopMaskEdit() {
  maskEdit = null;
  painting = false;
  document.body.classList.remove('mask-editing');
  updateBrushCursor();
  renderInspector();
}

function rescaleMasks() {
  const rescaleNodes = (nodes) => {
    for (const node of nodes ?? []) {
      const src = node.source;
      if (src && (src.width !== comp.width || src.height !== comp.height)) {
        const scaled = document.createElement('canvas');
        scaled.width = comp.width;
        scaled.height = comp.height;
        scaled.getContext('2d').drawImage(src, 0, 0, scaled.width, scaled.height);
        node.source = scaled;
      }
      if (node.sourceClipId && fx?.device) ensureMatteTarget(node);
    }
  };
  for (const [clipId, maskState] of clipMasks) {
    rescaleNodes(maskState?.nodes);
    // Media mask node textures + compose target track the comp size; fx
    // clip masks are rebuilt by the engine on the next chain rebuild.
    if (findClip(comp, clipId)?.clip.kind === 'media') buildMediaMaskGpu(clipId);
  }
  resizeMediaChains();   // private chains render at comp resolution too
}

/* =====================================================================
 * Transform gizmo — select a media clip, then drag it directly in the
 * player: body = move, edge handles = scale one axis, corner handles =
 * scale both (Shift = uniform). Handles anchor at the opposite edge or
 * corner so only the dragged side moves; Alt scales around the center.
 * Arrow keys nudge the selection one comp px (Shift = 10). Writes
 * keyframes at the playhead when a property is animated (same policy as
 * the sliders).
 * =================================================================== */

const gizmo = document.createElement('div');
gizmo.id = 'gizmo';
gizmo.hidden = true;
for (const h of ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w']) {
  const el = document.createElement('div');
  el.className = `gz-h gz-${h}`;
  el.dataset.h = h;
  gizmo.appendChild(el);
}
$('canvas-inner').appendChild(gizmo);

/* A selected tracker null shows as a crosshair (display only — its motion
 * is baked keyframes, edited in the inspector/timeline, not dragged). */
const trackNullEl = document.createElement('div');
trackNullEl.id = 'track-null';
trackNullEl.hidden = true;
$('canvas-inner').appendChild(trackNullEl);

function updateTrackNull() {
  const clip = timeline?.selectedClip;
  const show = clip && clip.kind === 'track' && !focusIsFallback
    && !trackOf(comp, clip)?.hidden
    && tCur >= clip.start && tCur < clipEnd(clip);
  if (!show) { trackNullEl.hidden = true; return; }
  const tc = tCur - clip.start;
  const d = canvasDisplayRect();
  const innerR = $('canvas-inner').getBoundingClientRect();
  const cx = d.left - innerR.left + evalProp(clip.props.x, tc) * d.s;
  const cy = d.top - innerR.top + evalProp(clip.props.y, tc) * d.s;
  const size = clamp(48 * (Math.abs(evalProp(clip.props.scaleX, tc)) / 100) * d.s, 14, 240);
  trackNullEl.style.left = `${cx - size / 2}px`;
  trackNullEl.style.top = `${cy - size / 2}px`;
  trackNullEl.style.width = `${size}px`;
  trackNullEl.style.height = `${size}px`;
  trackNullEl.style.transform = `rotate(${evalProp(clip.props.rot, tc)}deg)`;
  trackNullEl.hidden = false;
}

/* The inspector always keeps a layer in focus so the effect panel has a
 * target (see ensureFocusedLayer), which means "nothing selected" quietly
 * becomes "topmost layer selected". Handles must not follow that: a fallback
 * focus is not something the user pointed at, so it gets no gizmo. */
let focusIsFallback = false;

// A title is a Stamp in a clip's effect stack. Keep its shader parameters
// as the only source of truth, including for projects saved before handles.
let pickedTitle = null;

function titleTarget(clip, effect) {
  if (effect.path !== STAMP_PRESET_PATH || effect.enabled === false ||
      effect.overlay?.Stamp?.kind !== 'text') return null;
  const spec = fxSpecs.get(effect.id);
  const texture = spec?.textureOverrides?.Stamp;
  const meta = spec?.runtime?.paramMeta ?? paramMetaCache.get(effect.id);
  if (!texture?.width || !Array.isArray(meta) || !meta.some(m => m.name === 'stretch_st')) return null;
  // At 100% the stamp spans the frame width. Its height follows the
  // rendered text canvas (including outline and padding).
  const asset = { w: comp.width, h: comp.width * texture.height / texture.width };
  return { clip, effect, asset, meta };
}

function mediaTarget(clip) {
  const asset = assets.get(clip.assetId);
  return asset?.ready ? { clip, asset } : null;
}

// Both kinds expose a centre in comp pixels, percent scales and degrees.
// Draw and pick at driven values; edit the underlying keys during a drag.
function gizmoTransform({ clip, effect, meta }, driven = true) {
  const tc = tCur - clip.start;
  const read = prop => driven ? drivenEval(prop, tc, tCur) : evalProp(prop, tc);
  if (!effect) {
    const p = clip.props;
    return { x: read(p.x), y: read(p.y), scaleX: read(p.scaleX), scaleY: read(p.scaleY), rot: read(p.rot) };
  }
  const param = name => {
    const m = meta.find(item => item.name === name);
    const prop = effect.params?.[name];
    const v = prop ? read(prop) : m.default;
    return name === 'rot_st' ? v : clamp(v, m.min, m.max);
  };
  const scaleX = param('size_st') * 100;
  return {
    x: param('pos_x') * comp.width, y: param('pos_y') * comp.height,
    scaleX, scaleY: scaleX * param('stretch_st'), rot: param('rot_st'),
  };
}

function setGizmoPosition(target, key, px, time) {
  const { clip, effect } = target;
  if (!effect) return setPropValueLive(clip, key, px, time);
  const value = clamp(px / (key === 'x' ? comp.width : comp.height), 0, 1);
  setPropValueLive(clip, effectPropKey(effect.id, 'pos_' + key), value, time);
}

function gizmoTarget() {
  const clip = timeline?.selectedClip;
  if (focusIsFallback) return null;
  if (!clip || maskEdit) return null;
  // While a shape draw is armed the pointer belongs to the draw, not to the
  // selected layer's handles.
  if (shapeDraw) return null;
  if (splatNav) return null;   // the pointer flies the camera
  if (trackOf(comp, clip)?.hidden) return null;
  if (tCur < clip.start || tCur >= clipEnd(clip)) return null;
  if (clip.kind === 'fx' && clip.enabled === false) return null;
  const picked = pickedTitle && findEffect(clip, pickedTitle);
  const title = picked && titleTarget(clip, picked);
  if (title) return title;
  if (clip.kind === 'media') return mediaTarget(clip);
  if (clip.kind === 'fx') {
    const effects = effectsOf(clip);
    for (let i = effects.length - 1; i >= 0; i--) {
      const target = titleTarget(clip, effects[i]);
      if (target) return target;
    }
  }
  return null;
}

/** Where the comp frame actually lands inside the canvas element.
 * Fit / 1:1 / fullscreen draw object-fit:contain; Cover crops (max). */
function canvasDisplayRect() {
  const r = canvas.getBoundingClientRect();
  const cover = viewer.classList.contains('size-cover') && !document.fullscreenElement;
  const s = (cover
    ? Math.max(r.width / comp.width, r.height / comp.height)
    : Math.min(r.width / comp.width, r.height / comp.height)) || 1;
  const w = comp.width * s;
  const h = comp.height * s;
  return { left: r.left + (r.width - w) / 2, top: r.top + (r.height - h) / 2, s };
}

function updateGizmo() {
  updateTrackNull();
  // Crop owns the viewport while it's open; a transform gizmo on a clip
  // that's about to be re-placed would only be in the way.
  if (crop) { gizmo.hidden = true; return; }
  const tgt = gzDrag?.target ?? gizmoTarget();
  if (!tgt) { gizmo.hidden = true; return; }
  const { asset } = tgt;
  const transform = gizmoTransform(tgt);
  const d = canvasDisplayRect();
  const innerR = $('canvas-inner').getBoundingClientRect();
  // Where the layer IS (drivers included — a layer pinned to a tracker or
  // wobbled by an oscillator), not its base value. Drags still edit the
  // base; the driver's offset rides along.
  const w = asset.w * Math.abs(transform.scaleX) / 100 * d.s;
  const h = asset.h * Math.abs(transform.scaleY) / 100 * d.s;
  const cx = d.left - innerR.left + transform.x * d.s;
  const cy = d.top - innerR.top + transform.y * d.s;
  gizmo.style.left = `${cx - w / 2}px`;
  gizmo.style.top = `${cy - h / 2}px`;
  gizmo.style.width = `${w}px`;
  gizmo.style.height = `${h}px`;
  gizmo.style.transform = `rotate(${transform.rot}deg)`;
  gizmo.hidden = false;
}

let gzDrag = null;

// Capturing a transform press prevents the usual focus change. Commit
// pending text/size edits before measuring or switching the selection.
viewer.addEventListener('pointerdown', () => {
  if (document.activeElement?.closest('.overlay-controls')) document.activeElement.blur();
}, true);

gizmo.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  // A selected background can cover the entire preview. Let an overlay
  // above it take the press, but always honour an explicit resize handle.
  if (!e.target.dataset.h) {
    const hit = targetAtViewportPoint(e.clientX, e.clientY);
    if (hit && (hit.effect || isShapeClip(hit.clip))) selectViewportTarget(hit);
  }
  startGizmoDrag(e);
});

function startGizmoDrag(e) {
  const tgt = gizmoTarget();
  if (!tgt || gzDrag) return;
  e.preventDefault();
  e.stopPropagation();
  try { gizmo.setPointerCapture(e.pointerId); } catch {}
  const { clip } = tgt;
  const tc = tCur - clip.start;
  const d = canvasDisplayRect();
  const start = gizmoTransform(tgt, false);
  const rot = start.rot * Math.PI / 180;
  const { x: startX, y: startY, scaleX: startSX, scaleY: startSY } = start;
  // Pointer offset from the clip center, in unrotated comp pixels.
  const toLocal = (clientX, clientY) => {
    const px = (clientX - d.left) / d.s - startX;
    const py = (clientY - d.top) / d.s - startY;
    return [
      px * Math.cos(-rot) - py * Math.sin(-rot),
      px * Math.sin(-rot) + py * Math.cos(-rot),
    ];
  };
  gzDrag = {
    target: tgt,
    clip,
    d,
    rot,
    handle: e.target.dataset?.h ?? null,
    tFrozen: clamp(quantize(tc, comp.fps), 0, clip.dur),
    startClient: [e.clientX, e.clientY],
    startX,
    startY,
    startSX,
    startSY,
    // Asset dims + start half-size in comp px, for anchored handle scaling.
    aw: tgt.asset.w,
    ah: tgt.asset.h,
    hw0: tgt.asset.w * Math.abs(startSX) / 200,
    hh0: tgt.asset.h * Math.abs(startSY) / 200,
    movedXY: false,
    startLocal: toLocal(e.clientX, e.clientY),
    toLocal,
  };
  history.begin(comp);
}

/* Alignment guides shown while a viewport drag snaps to the frame. */
const guideV = document.createElement('div');
guideV.className = 'gz-guide v';
const guideH = document.createElement('div');
guideH.className = 'gz-guide h';
guideV.hidden = guideH.hidden = true;
$('canvas-inner').append(guideV, guideH);

function hideGuides() { guideV.hidden = guideH.hidden = true; }

/** Snap a dragged clip center per axis to the frame's edges/center using
 * the clip's rotated bounding box. Returns {v, line} or null. */
function snapAxisTargets(v, targets, thresh) {
  let best = null;
  let bestD = thresh;
  for (const t of targets) {
    const d = Math.abs(v - t.v);
    if (d < bestD) { bestD = d; best = t; }
  }
  return best;
}

function applyViewportSnap(g, nx, ny) {
  const w = g.aw * Math.abs(g.startSX) / 100;
  const h = g.ah * Math.abs(g.startSY) / 100;
  const c = Math.abs(Math.cos(g.rot));
  const s = Math.abs(Math.sin(g.rot));
  const hw = (w * c + h * s) / 2;
  const hh = (w * s + h * c) / 2;
  const W = comp.width, H = comp.height;
  const thresh = 8 / g.d.s;                 // ~8 screen px of magnetism

  const xT = [
    { v: W / 2, line: W / 2 },              // center ↔ center
    { v: hw, line: 0 },                     // left edge ↔ frame left
    { v: W - hw, line: W },                 // right edge ↔ frame right
  ];
  const yT = [
    { v: H / 2, line: H / 2 },
    { v: hh, line: 0 },
    { v: H - hh, line: H },
  ];
  // Other visible layers are magnets too: centers align, and either of the
  // dragged box's edges can land flush against either of theirs.
  for (const { track, clip } of activeClips(comp, tCur, 'media')) {
    if (track.hidden || clip === g.clip) continue;
    const b = clipBounds(clip, tCur);
    if (!b) continue;
    const ocx = (b.minX + b.maxX) / 2;
    const ocy = (b.minY + b.maxY) / 2;
    xT.push({ v: ocx, line: ocx });
    yT.push({ v: ocy, line: ocy });
    for (const edge of [b.minX, b.maxX])
      xT.push({ v: edge + hw, line: edge }, { v: edge - hw, line: edge });
    for (const edge of [b.minY, b.maxY])
      yT.push({ v: edge + hh, line: edge }, { v: edge - hh, line: edge });
  }

  const bx = snapAxisTargets(nx, xT, thresh);
  const by = snapAxisTargets(ny, yT, thresh);

  const innerR = $('canvas-inner').getBoundingClientRect();
  if (bx) {
    nx = bx.v;
    guideV.style.left = `${g.d.left - innerR.left + bx.line * g.d.s}px`;
    guideV.style.top = `${g.d.top - innerR.top}px`;
    guideV.style.height = `${H * g.d.s}px`;
    guideV.hidden = false;
  } else {
    guideV.hidden = true;
  }
  if (by) {
    ny = by.v;
    guideH.style.top = `${g.d.top - innerR.top + by.line * g.d.s}px`;
    guideH.style.left = `${g.d.left - innerR.left}px`;
    guideH.style.width = `${W * g.d.s}px`;
    guideH.hidden = false;
  } else {
    guideH.hidden = true;
  }
  return [nx, ny];
}

gizmo.addEventListener('pointermove', (e) => {
  if (!gzDrag) return;
  const g = gzDrag;
  const live = (k, v) => setGizmoPosition(g.target, k, v, g.tFrozen);
  if (!g.handle) {
    let nx = g.startX + (e.clientX - g.startClient[0]) / g.d.s;
    let ny = g.startY + (e.clientY - g.startClient[1]) / g.d.s;
    if (timeline?.snap && !e.ctrlKey && !e.metaKey)
      [nx, ny] = applyViewportSnap(g, nx, ny);
    else
      hideGuides();
    // Keep sub-pixel precision so snapped edges sit exactly flush.
    live('x', Math.round(nx * 100) / 100);
    live('y', Math.round(ny * 100) / 100);
    return;
  }
  const local = g.toLocal(e.clientX, e.clientY);
  const doX = g.handle.includes('e') || g.handle.includes('w');
  const doY = g.handle.includes('n') || g.handle.includes('s');
  // Anchor at the opposite corner/edge so only the dragged handle moves.
  // Alt scales around the center (the old behaviour).
  const ax = e.altKey || !doX ? 0 : (g.handle.includes('e') ? -1 : 1);
  const ay = e.altKey || !doY ? 0 : (g.handle.includes('s') ? -1 : 1);
  const anchor = [ax * g.hw0, ay * g.hh0];
  const factor = (axis) => {
    const from = g.startLocal[axis] - anchor[axis];
    if (Math.abs(from) < 1e-3) return 1;
    return clamp(Math.abs((local[axis] - anchor[axis]) / from), 0.005, 100);
  };
  let fX = doX ? factor(0) : 1;
  let fY = doY ? factor(1) : 1;
  if (e.shiftKey && doX && doY) {
    // Uniform: follow the dominant axis.
    const f = Math.abs(fX - 1) >= Math.abs(fY - 1) ? fX : fY;
    fX = fY = f;
  }
  let sx = Math.round(g.startSX * fX * 100) / 100;
  let sy = Math.round(g.startSY * fY * 100) / 100;
  if (g.target.effect) {
    // Size controls both axes. Counteract the change in height on a
    // horizontal resize, leaving a uniform resize on the Size track alone.
    const set = (name, v) => {
      const m = g.target.meta.find(item => item.name === name);
      const value = clamp(v, m.min, m.max);
      setPropValueLive(g.clip, effectPropKey(g.target.effect.id, name), value, g.tFrozen);
      return value;
    };
    sx = doX ? 100 * set('size_st', sx / 100) : g.startSX;
    if (fX !== fY || g.changedStretch) {
      sy = sx * set('stretch_st', fX === fY ? g.startSY / g.startSX : sy / sx);
      g.changedStretch = true;
    } else sy = sx * g.startSY / g.startSX;
  } else {
    if (doX) setPropValueLive(g.clip, 'scaleX', sx, g.tFrozen);
    if (doY) setPropValueLive(g.clip, 'scaleY', sy, g.tFrozen);
  }
  if (ax || ay) {
    // Keep the anchor point fixed in comp space: as the box resizes, the
    // center slides away from the anchor along the rotated local axes.
    const lx = ax * (g.hw0 - g.aw * Math.abs(sx) / 200);
    const ly = ay * (g.hh0 - g.ah * Math.abs(sy) / 200);
    const c = Math.cos(g.rot), s = Math.sin(g.rot);
    live('x', Math.round((g.startX + lx * c - ly * s) * 100) / 100);
    live('y', Math.round((g.startY + lx * s + ly * c) * 100) / 100);
    g.movedXY = true;
  } else if (g.movedXY) {
    // Alt toggled mid-drag: back to center-anchored, so restore the center.
    live('x', g.startX);
    live('y', g.startY);
  }
});

function gzFinish() {
  hideGuides();
  if (!gzDrag) return;
  gzDrag = null;
  history.commit(comp);
  onModelChange({ structural: false });
}
gizmo.addEventListener('pointerup', gzFinish);
gizmo.addEventListener('pointercancel', gzFinish);
gizmo.addEventListener('lostpointercapture', gzFinish);
gizmo.addEventListener('dblclick', (e) => e.stopPropagation());

/* Arrow keys nudge the selected layer one comp pixel (Shift = 10) while it
 * has viewport handles; with nothing selected they keep stepping frames
 * (timeline.js). Capture phase so the nudge wins over that handler. One
 * undo step per press-and-hold, committed on release. */
let nudging = false;

function commitNudge() {
  if (!nudging) return;
  nudging = false;
  history.commit(comp);
  onModelChange({ structural: false });
}

document.addEventListener('keydown', (e) => {
  const dx = e.key === 'ArrowLeft' ? -1 : e.key === 'ArrowRight' ? 1 : 0;
  const dy = e.key === 'ArrowUp' ? -1 : e.key === 'ArrowDown' ? 1 : 0;
  if ((!dx && !dy) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.matches?.('input, textarea, select, [contenteditable]')) return;
  const tgt = gizmoTarget();
  if (!tgt) return;
  e.preventDefault();
  e.stopPropagation();
  const pos = gizmoTransform(tgt, false);
  const step = e.shiftKey ? 10 : 1;
  if (!nudging) { history.begin(comp); nudging = true; }
  if (dx) setGizmoPosition(tgt, 'x', Math.round((pos.x + dx * step) * 100) / 100);
  if (dy) setGizmoPosition(tgt, 'y', Math.round((pos.y + dy * step) * 100) / 100);
  updateGizmo();
}, true);

document.addEventListener('keyup', (e) => {
  if (e.key.startsWith('Arrow')) commitNudge();
}, true);
window.addEventListener('blur', commitNudge);

/* ---- viewport selection --------------------------------------------- */

/* The player doubles as a selection surface: clicking a media layer picks
 * it (timeline selection + gizmo follow), clicking empty space clears the
 * selection. The gizmo swallows its own pointerdowns, so anything that
 * reaches the canvas is a click outside the current selection. */

function targetAtViewportPoint(clientX, clientY) {
  const d = canvasDisplayRect();
  const px = (clientX - d.left) / d.s;
  const py = (clientY - d.top) / d.s;
  const contains = target => {
    if (!target) return false;
    const { asset } = target;
    const tr = gizmoTransform(target);
    const sx = Math.abs(tr.scaleX) / 100;
    const sy = Math.abs(tr.scaleY) / 100;
    if (sx < 1e-4 || sy < 1e-4) return false;
    const dx = px - tr.x;
    const dy = py - tr.y;
    const r = tr.rot * Math.PI / 180;
    const lx = (dx * Math.cos(r) + dy * Math.sin(r)) / sx;
    const ly = (-dx * Math.sin(r) + dy * Math.cos(r)) / sy;
    return Math.abs(lx) <= asset.w / 2 && Math.abs(ly) <= asset.h / 2;
  };
  for (const { clip, track } of activeClips(comp, tCur).reverse()) {
    if (track.hidden || clip.enabled === false) continue;
    for (const effect of [...effectsOf(clip)].reverse()) {
      const title = titleTarget(clip, effect);
      if (contains(title)) return title;
    }
    if (clip.kind !== 'media') continue;
    const media = mediaTarget(clip);
    if (contains(media)) return media;
  }
  return null;
}

function selectViewportTarget(hit) {
  if (focusIsFallback || timeline.selectedClip !== hit?.clip)
    timeline.selectClip(hit?.clip.id ?? null);
  pickedTitle = hit?.effect?.id ?? null;
  focusIsFallback = !hit;
  updateGizmo();
}

canvas.addEventListener('pointerdown', (e) => {
  if (e.button !== 0 || maskEdit || crop || splatNav) return;
  // The canvas element is bigger than the comp frame — object-fit letterboxes
  // the frame inside it — so a click here can still be "out in the workspace".
  // Anywhere outside the frame drops the selection; inside it, one click
  // switches to whatever layer is under the pointer.
  const d = canvasDisplayRect();
  const inFrame = e.clientX >= d.left && e.clientX <= d.left + comp.width * d.s
    && e.clientY >= d.top && e.clientY <= d.top + comp.height * d.s;
  if (!inFrame) { timeline.selectClip(null); updateGizmo(); return; }
  const hit = targetAtViewportPoint(e.clientX, e.clientY);
  selectViewportTarget(hit);
  if (hit && (hit.effect || isShapeClip(hit.clip))) startGizmoDrag(e);
});

// The workspace around the frame deselects. Anything in the viewer that
// isn't the frame itself counts — viewer, canvas-stack and canvas-inner all
// show through around the comp depending on the view mode, so match by
// exclusion rather than naming the two that used to be reachable.
viewer.addEventListener('pointerdown', (e) => {
  if (e.button !== 0 || maskEdit || crop) return;
  if (e.target === canvas || e.target.closest('#gizmo, .btn, #mask-overlay')) return;
  timeline.selectClip(null);
  updateGizmo();
});

/* ---- viewport context menu ----------------------------------------- */

/** Set several transform values at once as ONE undo step, honoring the
 * per-property animation state (keyframe at playhead vs static). */
function applyTransformValues(clip, values, note = null) {
  history.record(comp, () => {
    for (const [k, v] of Object.entries(values)) setPropValueLive(clip, k, v);
  });
  onModelChange({ structural: false });
  if (note) setStatus(note);
}

/** Move a clip to the very top (front) or bottom (back) of the stack. */
function reorderClip(clip, toFront) {
  history.record(comp, () => {
    const track = trackOf(comp, clip);
    if (!track) return;
    track.clips.splice(track.clips.indexOf(clip), 1);
    const nt = newTrack(clip.name);
    nt.clips.push(clip);
    if (toFront) comp.tracks.unshift(nt);
    else comp.tracks.push(nt);
    removeEmptyTracks(comp);
  });
  onModelChange({ structural: true });
  setStatus(`${clip.name} ${toFront ? 'brought to front' : 'sent to back'}`);
}

/* =====================================================================
 * Crop & straighten
 *
 * The box is axis-aligned ON SCREEN and the contents rotate under it
 * (Lightroom's crop+straighten), so `crop` lives in "rotated space": the
 * comp turned by `angle` about its own centre. cx/cy are the box centre
 * in that space, relative to the comp centre, in comp pixels.
 *
 * Preview rotation is a CSS transform on #canvas-inner — nothing in the
 * render pipeline knows about crop mode, and Cancel is just "throw the
 * state away". Applying bakes the same transform into every media clip.
 * =================================================================== */

let crop = null;        // { cx, cy, w, h, angle } or null when not cropping
let cropBase = null;    // screen geometry captured on entry (see cropMeasure)
let cropDrag = null;

const cropOverlay = $('crop-overlay');
const cropBox = $('crop-box');
const cropBar = $('crop-bar');

/** Rotate (x, y) by `deg` about the origin. Comp space is y-down, so a
 * positive angle reads as clockwise, matching CSS and the compositor. */
function rot2(x, y, deg) {
  const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return [x * c - y * s, x * s + y * c];
}

/** Screen placement of the comp frame, measured with the crop rotation
 * temporarily off: getBoundingClientRect on a rotated element returns the
 * bounding box of the rotation, which is not what we want to map through. */
// Crop mode pulls the comp in a little so the box has somewhere to grow
// into; without the margin the frame fills the pane and "expand" has no
// reachable target.
const CROP_VIEW = 0.74;

function cropMeasure() {
  const inner = $('canvas-inner');
  const prev = inner.style.transform;
  inner.style.transform = '';
  const d = canvasDisplayRect();
  const wrapR = $('preview-wrap').getBoundingClientRect();
  inner.style.transform = prev;
  cropBase = {
    s: d.s * CROP_VIEW,
    ccx: d.left + comp.width * d.s / 2 - wrapR.left,
    ccy: d.top + comp.height * d.s / 2 - wrapR.top,
  };
}

const CROP_MAX_W = 7680, CROP_MAX_H = 4320;   // same ceiling as comp settings

/** Largest box (in rotated space) with NO blank corners — it stays inside
 * the rotated comp. Offered as "Fit inside" rather than enforced, because
 * the crop is also allowed to grow the frame past what the comp had. */
function cropInsetBox(angle) {
  const W = comp.width, H = comp.height;
  const a = Math.abs(angle % 180) * Math.PI / 180;
  const c = Math.abs(Math.cos(a)), s = Math.abs(Math.sin(a));
  const denom = c * c - s * s;
  // Near 45° the inscribed rect degenerates; fall back to a square.
  if (Math.abs(denom) < 1e-6) {
    const side = Math.min(W, H) / Math.SQRT2;
    return { w: side, h: side };
  }
  const w = (W * c - H * s) / denom;
  const h = (H * c - W * s) / denom;
  if (w <= 16 || h <= 16) {
    const side = Math.min(W, H) / Math.SQRT2;
    return { w: side, h: side };
  }
  return { w, h };
}

/** Smallest box (in rotated space) containing the whole rotated comp — so
 * nothing is lost. What a quarter turn and Reset snap to. */
function cropCoverBox(angle) {
  const W = comp.width, H = comp.height;
  const pts = [[-W / 2, -H / 2], [W / 2, -H / 2], [W / 2, H / 2], [-W / 2, H / 2]]
    .map(([x, y]) => rot2(x, y, angle));
  return {
    w: Math.max(...pts.map((p) => Math.abs(p[0]))) * 2,
    h: Math.max(...pts.map((p) => Math.abs(p[1]))) * 2,
  };
}

/* ---- crop snapping ---------------------------------------------------
 * The same magnetism a layer gets in the viewport, on the crop box's own
 * edges. In crop space the origin is the frame centre, so the magnets are
 * the lines that mean something there: the frame itself, and — once the
 * image is straightened — the largest crop with no blank corners and the
 * smallest that loses nothing. At 0° those two are the frame, which is
 * why the common case simply snaps to the edges. */

const cropGuideV = document.createElement('div');
cropGuideV.className = 'gz-guide v cr-guide';
const cropGuideH = document.createElement('div');
cropGuideH.className = 'gz-guide h cr-guide';
cropGuideV.hidden = cropGuideH.hidden = true;
cropOverlay.append(cropGuideV, cropGuideH);

const hideCropGuides = () => { cropGuideV.hidden = cropGuideH.hidden = true; };

function cropSnapLines() {
  const ins = cropInsetBox(crop.angle);
  const cov = cropCoverBox(crop.angle);
  const half = (n) => [n / 2, -n / 2];
  return {
    x: [...new Set([...half(ins.w), ...half(cov.w), 0])],
    y: [...new Set([...half(ins.h), ...half(cov.h), 0])],
  };
}

/** Nearest magnet within `thresh`, or null. */
function nearestLine(v, lines, thresh) {
  let best = null;
  let bestD = thresh;
  for (const t of lines) {
    const d = Math.abs(v - t);
    if (d < bestD) { best = t; bestD = d; }
  }
  return best;
}

/** Draw (or hide) a guide at crop-space coordinate `v`. */
function showCropGuide(axis, v) {
  const el = axis === 'x' ? cropGuideV : cropGuideH;
  if (v == null) { el.hidden = true; return; }
  const { s, ccx, ccy } = cropBase;
  if (axis === 'x') {
    el.style.left = `${ccx + v * s}px`;
    el.style.top = '0';
    el.style.height = '100%';
  } else {
    el.style.top = `${ccy + v * s}px`;
    el.style.left = '0';
    el.style.width = '100%';
  }
  el.hidden = false;
}

function setCropBox(w, h, cx = crop.cx, cy = crop.cy) {
  crop.w = clamp(w, 16, CROP_MAX_W);
  crop.h = clamp(h, 16, CROP_MAX_H);
  // Position is free — the box may sit anywhere, including entirely off the
  // old frame — but keep it findable rather than lost in deep space.
  const reach = Math.max(comp.width, comp.height) * 4;
  crop.cx = clamp(cx, -reach, reach);
  crop.cy = clamp(cy, -reach, reach);
}

function cropRender() {
  if (!crop) return;
  if (!cropBase) cropMeasure();
  const { s, ccx, ccy } = cropBase;
  $('canvas-inner').style.transform = `rotate(${crop.angle}deg) scale(${CROP_VIEW})`;
  cropBox.style.left = `${ccx + (crop.cx - crop.w / 2) * s}px`;
  cropBox.style.top = `${ccy + (crop.cy - crop.h / 2) * s}px`;
  cropBox.style.width = `${crop.w * s}px`;
  cropBox.style.height = `${crop.h * s}px`;
  $('cr-size').textContent =
    `${Math.max(16, Math.round(crop.w))} × ${Math.max(16, Math.round(crop.h))}`;
  const slider = $('cr-slider');
  const num = $('cr-num');
  // The slider only spans ±45; quarter turns live outside it.
  const fine = ((crop.angle % 90) + 135) % 90 - 45;
  if (document.activeElement !== slider) slider.value = String(fine);
  if (document.activeElement !== num) num.value = String(Math.round(crop.angle * 10) / 10);
}

function enterCrop() {
  if (crop) return exitCrop(false);
  cropMeasure();
  crop = { cx: 0, cy: 0, w: comp.width, h: comp.height, angle: 0 };
  cropOverlay.hidden = false;
  cropBar.hidden = false;
  gizmo.hidden = true;
  $('btn-crop').classList.add('active');
  cropRender();
  setStatus('crop — drag the box, drag outside it to straighten, then Apply');
}

function exitCrop(commit) {
  if (!crop) return;
  const state = crop;
  crop = null;
  cropDrag = null;
  hideCropGuides();
  cropOverlay.hidden = true;
  cropBar.hidden = true;
  $('btn-crop').classList.remove('active');
  $('canvas-inner').style.transform = '';
  if (commit) applyCrop(state);
  else setStatus('crop cancelled');
}

/** Rewrite a clip's x/y through an arbitrary point map. A rotation makes
 * x' depend on y and vice versa, so when either track is animated both
 * have to be resampled onto the union of their key times first. Rotation
 * is linear, so this is exact wherever the two tracks share easing. */
function mapClipPosition(clip, fn) {
  const px = clip.props.x, py = clip.props.y;
  if (!px || !py) return;
  const animated = (px.anim && px.keys.length) || (py.anim && py.keys.length);
  if (!animated) {
    const [nx, ny] = fn(px.v, py.v);
    px.v = nx; py.v = ny;
    return;
  }
  const times = [...new Set([
    ...(px.anim ? px.keys.map((k) => k.t) : []),
    ...(py.anim ? py.keys.map((k) => k.t) : []),
  ])].sort((a, b) => a - b);
  const easeOf = (prop, t) => prop.keys.find((k) => Math.abs(k.t - t) < 1e-9)?.e;
  const pts = times.map((t) => {
    const [nx, ny] = fn(evalProp(px, t), evalProp(py, t));
    return { t, nx, ny };
  });
  for (const [prop, pick] of [[px, (p) => p.nx], [py, (p) => p.ny]]) {
    const keys = pts.map((p) => {
      const e = easeOf(prop, p.t);
      return e ? { t: p.t, v: pick(p), e } : { t: p.t, v: pick(p) };
    });
    prop.anim = true;
    prop.keys = keys;
    prop.v = keys.length ? keys[0].v : prop.v;
  }
}

function addToProp(prop, d) {
  if (!prop || !d) return;
  prop.v += d;
  for (const k of prop.keys) k.v += d;
}

async function applyCrop(state) {
  const W = clamp(2 * Math.round(state.w / 2), 16, 7680);
  const H = clamp(2 * Math.round(state.h / 2), 16, 4320);
  const { cx, cy, angle } = state;
  const oldCx = comp.width / 2, oldCy = comp.height / 2;
  // Comp point -> rotated space about the comp centre -> new frame origin.
  const place = (x, y) => {
    const [rx, ry] = rot2(x - oldCx, y - oldCy, angle);
    return [rx - cx + W / 2, ry - cy + H / 2];
  };

  let driven = 0, masked = 0;
  history.record(comp, () => {
    for (const track of comp.tracks)
      for (const c of track.clips) {
        if (c.kind !== 'media') continue;
        if (c.props.x?.driver?.enabled || c.props.y?.driver?.enabled) driven++;
        if (clipMasks.get(c.id)?.nodes?.length) masked++;
        mapClipPosition(c, place);
        addToProp(c.props.rot, angle);
      }
    comp.width = W;
    comp.height = H;
    comp._autoSize = false;
  });
  await applyCompSize();
  setTime(tCur);
  onModelChange({ structural: true });

  // Both caveats are real and neither is silently recoverable, so say so
  // rather than let someone find it later in a render.
  const notes = [];
  if (driven) notes.push(`${driven} clip${driven > 1 ? 's' : ''} with a driver on X/Y kept its own motion`);
  if (masked) notes.push(`${masked} mask${masked > 1 ? 's are' : ' is'} authored in the old frame`);
  setStatus(`cropped to ${W}×${H}${angle ? ` at ${Math.round(angle * 10) / 10}°` : ''}`
    + (notes.length ? ` — ${notes.join('; ')}` : ''));
}

/* ---- crop interaction ------------------------------------------------ */

$('btn-crop').addEventListener('click', enterCrop);
$('cr-cancel').addEventListener('click', () => exitCrop(false));
$('cr-apply').addEventListener('click', () => exitCrop(true));
$('cr-reset').addEventListener('click', () => {
  if (!crop) return;
  crop = { cx: 0, cy: 0, w: comp.width, h: comp.height, angle: 0 };
  cropRender();
});
$('cr-inset').addEventListener('click', () => {
  if (!crop) return;
  const b = cropInsetBox(crop.angle);
  setCropBox(b.w, b.h, 0, 0);
  cropRender();
});
$('cr-cover').addEventListener('click', () => {
  if (!crop) return;
  const b = cropCoverBox(crop.angle);
  setCropBox(b.w, b.h, 0, 0);
  cropRender();
});

function setCropAngle(deg) {
  if (!crop) return;
  crop.angle = deg;
  // The box is deliberately left alone: straightening may now expose blank
  // corners, which is allowed. "Fit inside" trims them in one click.
  cropRender();
}

$('cr-slider').addEventListener('input', () => {
  if (!crop) return;
  const quarter = Math.round(crop.angle / 90) * 90;
  setCropAngle(quarter + parseFloat($('cr-slider').value));
});
$('cr-num').addEventListener('input', () => {
  const v = parseFloat($('cr-num').value);
  if (Number.isFinite(v)) setCropAngle(clamp(v, -180, 180));
});
$('cr-num').addEventListener('keydown', (e) => e.stopPropagation());
$('cr-ccw').addEventListener('click', () => { if (crop) quarterTurn(-90); });
$('cr-cw').addEventListener('click', () => { if (crop) quarterTurn(90); });

/** A quarter turn swaps which way the frame is long. Snap to the cover
 * box so a 90° turn is lossless — nothing falls outside the new frame. */
function quarterTurn(d) {
  const angle = crop.angle + d;
  const box = cropCoverBox(angle);
  crop = { cx: 0, cy: 0, w: box.w, h: box.h, angle };
  cropRender();
}

cropOverlay.addEventListener('pointerdown', (e) => {
  if (!crop || e.button !== 0) return;
  e.preventDefault();
  try { cropOverlay.setPointerCapture(e.pointerId); } catch {}
  const handle = e.target.closest('.cr-h')?.dataset.h ?? null;
  const inBox = !!e.target.closest('#crop-box');
  const wrapR = $('preview-wrap').getBoundingClientRect();
  const px = e.clientX - wrapR.left, py = e.clientY - wrapR.top;
  cropDrag = {
    handle,
    // Outside the box with no handle = straighten instead of reframe.
    mode: handle ? 'resize' : inBox ? 'move' : 'spin',
    x0: px, y0: py,
    start: { ...crop },
    a0: Math.atan2(py - cropBase.ccy, px - cropBase.ccx) * 180 / Math.PI,
  };
});

cropOverlay.addEventListener('pointermove', (e) => {
  if (!cropDrag || !crop) return;
  const wrapR = $('preview-wrap').getBoundingClientRect();
  const px = e.clientX - wrapR.left, py = e.clientY - wrapR.top;
  const s = cropBase.s;
  const dx = (px - cropDrag.x0) / s, dy = (py - cropDrag.y0) / s;
  const st = cropDrag.start;

  if (cropDrag.mode === 'spin') {
    const a = Math.atan2(py - cropBase.ccy, px - cropBase.ccx) * 180 / Math.PI;
    setCropAngle(clamp(st.angle + (a - cropDrag.a0), -180, 180));
    return;
  }
  // Magnetism follows the timeline's 🧲 toggle, and Ctrl suspends it —
  // the same contract as dragging a layer in the viewport.
  const snapOn = timeline?.snap && !e.ctrlKey && !e.metaKey;
  const thresh = 8 / s;
  const lines = snapOn ? cropSnapLines() : null;

  if (cropDrag.mode === 'move') {
    let nx = st.cx + dx;
    let ny = st.cy + dy;
    if (snapOn) {
      // Whichever of the two edges (or the centre) is closest to a magnet
      // pulls the whole box — you aim with the edge you're watching.
      const pull = (c, half, ls) => {
        let best = null;
        for (const [probe, ref] of [[c - half, -half], [c + half, half], [c, 0]]) {
          const m = nearestLine(probe, ls, thresh);
          if (m == null) continue;
          const d = m - probe;
          if (!best || Math.abs(d) < Math.abs(best.d)) best = { d, line: m, ref };
        }
        return best;
      };
      const bx = pull(nx, crop.w / 2, lines.x);
      const by = pull(ny, crop.h / 2, lines.y);
      if (bx) nx += bx.d;
      if (by) ny += by.d;
      showCropGuide('x', bx?.line ?? null);
      showCropGuide('y', by?.line ?? null);
    } else {
      hideCropGuides();
    }
    setCropBox(crop.w, crop.h, nx, ny);
    cropRender();
    return;
  }
  // Resize: move only the edges the grabbed handle owns.
  const h = cropDrag.handle;
  let l = st.cx - st.w / 2, r = st.cx + st.w / 2;
  let t = st.cy - st.h / 2, b = st.cy + st.h / 2;
  if (h.includes('w')) l = Math.min(l + dx, r - 16);
  if (h.includes('e')) r = Math.max(r + dx, l + 16);
  if (h.includes('n')) t = Math.min(t + dy, b - 16);
  if (h.includes('s')) b = Math.max(b + dy, t + 16);
  if (snapOn) {
    // Only the dragged edges are magnetic — the opposite edge stays put.
    const snapEdge = (edge, ls, axis, set) => {
      const m = nearestLine(edge, ls, thresh);
      if (m != null) set(m);
      return m;
    };
    let gx = null;
    let gy = null;
    if (h.includes('w')) gx = snapEdge(l, lines.x, 'x', (m) => { l = Math.min(m, r - 16); });
    if (h.includes('e')) gx = snapEdge(r, lines.x, 'x', (m) => { r = Math.max(m, l + 16); }) ?? gx;
    if (h.includes('n')) gy = snapEdge(t, lines.y, 'y', (m) => { t = Math.min(m, b - 16); });
    if (h.includes('s')) gy = snapEdge(b, lines.y, 'y', (m) => { b = Math.max(m, t + 16); }) ?? gy;
    showCropGuide('x', gx);
    showCropGuide('y', gy);
  } else {
    hideCropGuides();
  }
  // No frame constraint: dragging a handle outward grows the comp.
  setCropBox(r - l, b - t, (l + r) / 2, (t + b) / 2);
  cropRender();
});

const endCropDrag = () => { cropDrag = null; hideCropGuides(); };
cropOverlay.addEventListener('pointerup', endCropDrag);
cropOverlay.addEventListener('pointercancel', endCropDrag);

window.addEventListener('resize', () => { if (crop) { cropMeasure(); cropRender(); } });

// Escape backs out, Enter commits — captured so crop mode wins over the
// timeline's own shortcuts while it owns the viewport.
window.addEventListener('keydown', (e) => {
  if (!crop) return;
  if (e.target.matches?.('input, textarea, select') && e.key !== 'Escape') return;
  if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); exitCrop(false); }
  else if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); exitCrop(true); }
}, true);

gizmo.addEventListener('contextmenu', (e) => {
  e.preventDefault();
  e.stopPropagation();
  const tgt = gizmoTarget();
  if (!tgt) return;
  if (tgt.effect) {
    const key = name => effectPropKey(tgt.effect.id, name);
    showMenu(e.clientX, e.clientY, [
      { label: 'Center title', action: () => applyTransformValues(tgt.clip, { [key('pos_x')]: 0.5, [key('pos_y')]: 0.5 }) },
      { label: 'Restore proportions', action: () => applyTransformValues(tgt.clip, { [key('stretch_st')]: 1 }) },
    ]);
    return;
  }
  const { clip, asset } = tgt;
  const W = comp.width, H = comp.height;
  const r2 = (v) => Math.round(v * 100) / 100;
  const fit = asset.w ? r2(Math.min(W / asset.w, H / asset.h) * 100) : 100;
  const fill = asset.w ? r2(Math.max(W / asset.w, H / asset.h) * 100) : 100;
  const center = { x: W / 2, y: H / 2 };
  showMenu(e.clientX, e.clientY, [
    { label: 'Fit in frame', action: () => applyTransformValues(clip, { ...center, scaleX: fit, scaleY: fit }, `${clip.name} fit inside the frame`) },
    { label: 'Fill frame (crop)', action: () => applyTransformValues(clip, { ...center, scaleX: fill, scaleY: fill }, `${clip.name} fills the frame`) },
    { label: 'Stretch to frame', action: () => applyTransformValues(clip, { ...center, scaleX: asset.w ? r2(W / asset.w * 100) : 100, scaleY: asset.h ? r2(H / asset.h * 100) : 100 }, `${clip.name} stretched to the frame`) },
    { label: 'Center in frame', action: () => applyTransformValues(clip, center) },
    '-',
    {
      // The other way round: leave the layer where it is and cut the comp
      // down (or out) to exactly its bounds.
      label: 'Fit frame to this layer',
      action: () => {
        const b = clipBounds(clip, tCur);
        if (b) fitCompToBounds(b, clip.name);
      },
    },
    '-',
    { label: 'Mirror horizontal', action: () => applyTransformValues(clip, { scaleX: r2(-valueAt(clip, 'scaleX')) }) },
    { label: 'Mirror vertical', action: () => applyTransformValues(clip, { scaleY: r2(-valueAt(clip, 'scaleY')) }) },
    { label: 'Rotate 90° cw', action: () => applyTransformValues(clip, { rot: r2(valueAt(clip, 'rot') + 90) }) },
    '-',
    { label: 'Bring to front', action: () => reorderClip(clip, true) },
    { label: 'Send to back', action: () => reorderClip(clip, false) },
    '-',
    { label: 'Reset transform', action: () => applyTransformValues(clip, { ...center, scaleX: 100, scaleY: 100, rot: 0, opacity: 100 }, `${clip.name} transform reset`) },
    {
      label: 'Delete clip',
      danger: true,
      action: () => {
        timeline.selClips = new Set([clip.id]);
        timeline.deleteSelection();
      },
    },
  ]);
});

/* =====================================================================
 * Motion blur — per layer, from timeline motion (motion-blur.js).
 * clip.motionBlur = { on, shutter (degrees of a 360° frame), samples }.
 * prepareMotionBlur runs after renderSplats and before the isolate pass,
 * in the preview tick and the exporter alike; a blurred layer then
 * composites (or feeds its own effect stack) the averaged picture.
 * =================================================================== */

let motionBlur = null;
const motionBlurViews = new Map();   // clipId -> blurred view, this frame
const MB_DEFAULTS = { shutter: 180, samples: 12 };
const MOTION_KEYS = ['x', 'y', 'scaleX', 'scaleY', 'rot'];

/** Props whose animation moves the picture: the transform, plus a splat's
 * camera (and splat size). */
function motionKeys(clip) {
  return isSplatClip(clip) ? [...MOTION_KEYS, ...SPLAT_CAM_KEYS, 'splatSize'] : MOTION_KEYS;
}

/** Anything on the timeline that could move this layer? */
function clipMoves(clip) {
  return motionKeys(clip).some((k) => {
    const p = clip.props?.[k];
    return p && ((p.anim && p.keys.length > 1) || p.driver?.enabled);
  });
}

function prepareMotionBlur(t, entries) {
  motionBlurViews.clear();
  if (!motionBlur) return;
  for (const { clip } of entries) {
    const mb = clip.motionBlur;
    if (clip.kind !== 'media' || !mb?.on || !clipMoves(clip)) continue;
    const asset = assets.get(clip.assetId);
    if (!asset?.ready) continue;
    const times = shutterTimes(t, comp.fps, mb.shutter ?? MB_DEFAULTS.shutter, mb.samples ?? MB_DEFAULTS.samples);
    const splat = isSplatClip(clip) && asset.kind === 'splat' ? splatRenderers.get(clip.id) : null;
    // Nothing moving across this shutter interval (between keys, say):
    // the plain draw is already exact.
    const sig = (tt) => {
      const d = drawForClip(clip, tt);
      return d && JSON.stringify([d.x, d.y, d.scaleX, d.scaleY, d.rot,
        splat ? splatCameraAt(clip, tt) : 0]);
    };
    const first = sig(times[0]);
    if (!first || first === sig(times[times.length - 1])) continue;
    const opts = splat ? splatRenderOpts(clip, asset) : null;
    const view = motionBlur.render(clip.id, comp.width, comp.height, times.length, (i, enc) => {
      if (splat) splat.render(enc, splatCameraAt(clip, times[i]), opts);
      return drawForClip(clip, times[i]);
    });
    if (splat) {
      // Leave the splat's own texture at the frame time for anything else
      // that samples it (layer-sourced mattes).
      const enc = fx.device.createCommandEncoder();
      splat.render(enc, splatCameraAt(clip, t), opts);
      fx.device.queue.submit([enc.finish()]);
    }
    motionBlurViews.set(clip.id, view);
  }
}

/** The draw a blurred layer composites: the averaged picture as a
 * full-frame quad, keeping the layer's opacity, blend mode and mask. */
function motionDraw(clip, d) {
  const view = motionBlurViews.get(clip.id);
  if (!view) return d;
  return {
    ...d,
    clipId: `${clip.id}:mb`,
    view,
    w: comp.width, h: comp.height,
    x: comp.width / 2, y: comp.height / 2,
    scaleX: 1, scaleY: 1, rot: 0,
  };
}

function gcMotionBlur() {
  if (!motionBlur) return;
  for (const clipId of [...motionBlur.targets.keys()]) {
    const clip = findClip(comp, clipId)?.clip;
    if (!clip?.motionBlur?.on) motionBlur.release(clipId);
  }
}

/** The Motion blur row under Transform: on/off, shutter angle, samples. */
function motionBlurRow(clip) {
  const mb = clip.motionBlur ?? {};
  const row = document.createElement('div');
  row.className = 'param-row sel mb-row';
  const label = document.createElement('label');
  label.textContent = 'Motion blur';
  label.title = 'smear the layer along its keyframed / driven motion, like a camera shutter';
  const box = document.createElement('span');
  box.className = 'mb-controls';
  const on = document.createElement('input');
  on.type = 'checkbox';
  on.checked = !!mb.on;
  on.title = 'motion blur on / off';
  const shutter = document.createElement('input');
  shutter.type = 'number';
  shutter.className = 'val';
  shutter.min = '1';
  shutter.max = '720';
  shutter.step = '15';
  shutter.value = String(mb.shutter ?? MB_DEFAULTS.shutter);
  shutter.title = 'shutter angle — 180° is the film look; 360° blurs across the whole frame';
  const samples = document.createElement('select');
  samples.title = 'samples per frame — more is smoother and slower';
  for (const n of [4, 8, 12, 16, 24, 32]) {
    const o = document.createElement('option');
    o.value = String(n);
    o.textContent = `${n}×`;
    samples.appendChild(o);
  }
  samples.value = String(mb.samples ?? MB_DEFAULTS.samples);
  shutter.disabled = samples.disabled = !mb.on;
  const set = (patch) => {
    history.record(comp, () => {
      clip.motionBlur = { ...MB_DEFAULTS, ...(clip.motionBlur ?? {}), ...patch };
    });
    onModelChange({ structural: false });
  };
  on.addEventListener('change', () => set({ on: on.checked }));
  shutter.addEventListener('keydown', (e) => e.stopPropagation());
  shutter.addEventListener('change', () => {
    const v = clamp(parseFloat(shutter.value) || MB_DEFAULTS.shutter, 1, 720);
    set({ shutter: v });
  });
  samples.addEventListener('change', () => set({ samples: +samples.value }));
  const deg = document.createElement('span');
  deg.className = 'mb-unit';
  deg.textContent = '°';
  box.append(on, shutter, deg, samples);
  if (mb.on && !clipMoves(clip)) {
    box.title = 'nothing on this layer is animated yet — keyframe or drive its transform to see the blur';
    label.classList.add('mb-idle');
  }
  row.append(label, box);
  return row;
}

/* =====================================================================
 * Splat layers — a gaussian-splat scene (.ply / .spz / .splat) is a media
 * asset whose picture depends on a camera. Each splat CLIP renders the
 * scene through its own keyframable camera (clip.props.cam*) into its own
 * texture (splatRenderers, keyed by clip id), and from drawForClip on it
 * is an ordinary 2D layer: transform, masks, its own effect stack and the
 * adjustment layers above it all see that texture like any other media.
 *
 * clip.splat = { upAxis, background: null | '#rrggbb', quality, orbitDist }
 * — static settings, not animated. The scene is parsed + uploaded once per
 * asset (asset.gpu, shared by every clip of it); the renderer re-runs only
 * when the clip's camera or settings change, so a parked camera is free.
 * =================================================================== */

const splatRenderers = new Map();   // clipId -> SplatRenderer (+ .assetId)

async function createSplatAsset(file, id = null) {
  const asset = {
    id: id ?? uid('asset'),
    kind: 'splat',
    name: file.name,
    file,
    url: null,
    ready: false,
    // The render is comp-sized: its "source" is the frame (applyCompSize).
    w: comp.width, h: comp.height,
    duration: null,
    el: null, texture: null, view: null,
  };
  assets.set(asset.id, asset);
  try {
    setStatus(`reading splat ${file.name}…`);
    const scene = await parseSplatFile(file);
    asset.gpu = uploadScene(fx.device, scene);
    asset.splatCount = scene.count;
    asset.shDegree = asset.gpu.shDegree;
    asset.defaultUp = scene.upAxis;
    // Keep positions + colours for framing and thumbnails; the covariances
    // and SH live on the GPU only.
    scene.cov = null;
    scene.sh = null;
    asset.scene = scene;
    asset.bounds = sceneBounds(scene, scene.upAxis);
  } catch (e) {
    assets.delete(asset.id);
    asset.gpu?.destroy();
    throw new Error(`could not load ${file.name}: ${e.message}`);
  }
  asset.ready = true;
  return asset;
}

/** Fresh splat settings + an opening camera: where the capture started
 * when the file records it (server-trained splats), else a framing view. */
function initSplatClip(clip, asset) {
  const up = asset.defaultUp ?? '-y';
  const cam = splatHomeCamera(asset, up);
  clip.splat = { upAxis: up, background: null, quality: 1, orbitDist: cam.dist };
  for (const [key, , def] of SPLAT_PROPS) clip.props[key] = newProp(def(comp));
  clip.props.camX.v = cam.x;
  clip.props.camY.v = cam.y;
  clip.props.camZ.v = cam.z;
  clip.props.camYaw.v = cam.yaw;
  clip.props.camPitch.v = cam.pitch;
  clip.props.camRoll.v = cam.roll;
  clip.props.camFov.v = cam.fov;
}

function splatHomeCamera(asset, up) {
  return captureCamera(asset.scene, up) ?? frameCamera(asset.scene, up);
}

const SPLAT_CAM_KEYS = ['camX', 'camY', 'camZ', 'camYaw', 'camPitch', 'camRoll', 'camFov'];
const CAM_FIELD = { camX: 'x', camY: 'y', camZ: 'z', camYaw: 'yaw', camPitch: 'pitch', camRoll: 'roll', camFov: 'fov' };

/** The clip's camera at COMP time t (drivers included). */
function splatCameraAt(clip, t) {
  const tc = t - clip.start;
  const v = (k) => drivenEval(clip.props[k], tc, t);
  return {
    x: v('camX'), y: v('camY'), z: v('camZ'),
    yaw: v('camYaw'), pitch: v('camPitch'), roll: v('camRoll'),
    fov: clamp(v('camFov'), 1, 170),
    size: Math.max(0, v('splatSize') / 100),
  };
}

/** Render every active splat clip's camera view into its texture. Runs
 * before masks / isolate passes / compositing, in the preview tick and in
 * the offline exporter alike — same function, same time value. */
function renderSplats(t, entries) {
  let encoder = null;
  const seen = new Set();
  for (const { clip } of entries) {
    if (!isSplatClip(clip) || seen.has(clip.id)) continue;
    seen.add(clip.id);
    const asset = assets.get(clip.assetId);
    if (!asset?.ready || asset.kind !== 'splat') continue;
    let r = splatRenderers.get(clip.id);
    if (r && r.assetId !== asset.id) { r.destroy(); r = null; }
    if (!r) {
      try {
        r = new SplatRenderer(fx.device, asset.gpu);
      } catch (e) {
        console.warn('slangfx: splat renderer failed:', e);
        continue;
      }
      r.assetId = asset.id;
      splatRenderers.set(clip.id, r);
    }
    encoder ??= fx.device.createCommandEncoder({ label: 'splats' });
    r.render(encoder, splatCameraAt(clip, t), splatRenderOpts(clip, asset));
  }
  if (encoder) fx.device.queue.submit([encoder.finish()]);
}

function splatRenderOpts(clip, asset) {
  const q = clamp(clip.splat.quality ?? 1, 0.25, 2);
  return {
    upAxis: resolveUp(clip.splat.upAxis ?? '-y', asset.scene),
    background: clip.splat.background ? hexToRgb01(clip.splat.background) : null,
    w: Math.max(2, Math.round(comp.width * q)),
    h: Math.max(2, Math.round(comp.height * q)),
  };
}

function gcSplatRenderers() {
  for (const [clipId, r] of splatRenderers) {
    const clip = findClip(comp, clipId)?.clip;
    if (!clip || !isSplatClip(clip) || clip.assetId !== r.assetId) {
      r.destroy();
      splatRenderers.delete(clipId);
    }
  }
}

/** Camera prop defs, ranged to the scene's scale. */
function splatPropDefs(clip) {
  const asset = assets.get(clip.assetId);
  const b = asset?.bounds ?? { center: [0, 0, 0], radius: 5 };
  // Centred-cubic sliders (sliderScale): a nudge near the middle is a
  // fraction of a percent of the scene, the ends still reach 3 radii out.
  const R = b.radius * 3;
  const step = +(b.radius / 2000).toPrecision(1);
  const pos = (key, label, c) => ({
    key, label, min: c - R, max: c + R, step, unit: 'u', def: c, scale: 'cubic',
  });
  return [
    pos('camX', 'Camera X', b.center[0]),
    pos('camY', 'Camera Y', b.center[1]),
    pos('camZ', 'Camera Z', b.center[2]),
    { key: 'camYaw', label: 'Yaw', min: -180, max: 180, step: 0.01, unit: '°', def: 0, cyclic: true },
    { key: 'camPitch', label: 'Pitch', min: -89, max: 89, step: 0.01, unit: '°', def: 0, scale: 'cubic' },
    { key: 'camRoll', label: 'Roll', min: -180, max: 180, step: 0.01, unit: '°', def: 0, cyclic: true },
    { key: 'camFov', label: 'Field of view', min: 5, max: 140, step: 0.1, unit: '°', def: 50 },
    { key: 'splatSize', label: 'Splat size', min: 0, max: 300, step: 0.1, unit: '%', def: 100 },
  ];
}

/* =====================================================================
 * Depth layers — an AI depth map of another clip, as a layer of its own.
 *
 * "Generate depth map layer" (clip menu, or the Depth section of a media
 * clip) runs Video Depth Anything (depth.js) over the clip and adds a
 * media clip with `clip.depth` on a track above it. That layer is a MATTE
 * generator: it renders the analyzed depth through the source clip's live
 * transform, shaped by its own keyframable controls — Ramp (near→far
 * gradient between a white and a black point), Slice (white between two
 * cuts, soft edges) or Focus (distance from a focal plane: a circle-of-
 * confusion map) — then gamma, invert, output levels, an edge-aware
 * refine against the source picture, and expand / feather. Anything that
 * takes a layer matte can use it (mask → ＋Layer, luma); ＋Depth blur wires
 * the common case in one click: an adjustment layer whose depth-blur
 * effect reads the map as a per-pixel blur radius.
 *
 * Storage mirrors roto: frames live in SOURCE space keyed by SOURCE time
 * (seq.src0 / srcStep), 16-bit, in IndexedDB `depth:<store>`. Each analysis
 * writes a NEW store id (recorded through history), so undo of a
 * re-analysis brings the previous frames back; the boot sweep frees
 * stores nothing references. Normalization is GLOBAL — seq.lo / seq.hi are
 * percentiles over the whole clip, never per frame (a per-frame stretch
 * would make the matte pump as objects enter and leave).
 *
 * Per frame (renderDepths, after syncMedia — it reads the source frame as
 * the refine guide): stored frame → grade pass (source space, capped
 * DEPTH_WORK_LONG) → optional MaskComposer expand/feather (sizes are comp
 * px, converted through the source's scale) → composite into a comp-sized
 * texture with the source clip's transform. drawForClip hands that texture
 * out like any picture, so mattes, effects and the export all see it.
 * =================================================================== */

const DEPTH_WORK_LONG = 1920;   // graded working resolution cap (long side)
const DEPTH_CACHE_MAX = 40;     // decoded frames kept per store
const DEPTH_PREFETCH = 8;       // decode-ahead during playback
const DEPTH_HIST_BINS = 64;     // the inspector's distribution strip
const DEPTH_HEADROOM = 1.5;     // quantization range over the first window's max
const DEPTH_SRC_KINDS = ['video', 'image', 'gif'];

let depthGrader = null;
const depthRenderers = new Map();   // clipId -> { gpu, compTex, compView, post, active }
const depthStores = new Map();      // store id -> { blobs, load, cache, pending }

const depthStoreKey = (store) => `depth:${store}`;

function depthStore(store) {
  let s = depthStores.get(store);
  if (!s) {
    s = { blobs: null, load: null, cache: new Map(), pending: new Map() };
    depthStores.set(store, s);
  }
  return s;
}

async function depthBlobsFor(store) {
  const s = depthStore(store);
  if (s.blobs) return s.blobs;
  s.load ??= idbGet(depthStoreKey(store))
    .then((rec) => (s.blobs = rec?.blobs ?? null))
    .catch(() => null);
  return s.load;
}

async function ensureDepthFrame(store, seq, idx) {
  const s = depthStore(store);
  if (s.cache.has(idx)) return s.cache.get(idx);
  if (s.pending.has(idx)) return s.pending.get(idx);
  const p = (async () => {
    const blob = (await depthBlobsFor(store))?.[idx];
    if (!blob) return null;
    const u16 = await depth.decodeDepthFrame(blob, seq.w, seq.h);
    s.cache.set(idx, u16);
    noteActivity();   // a depth frame landed: render it
    while (s.cache.size > DEPTH_CACHE_MAX) s.cache.delete(s.cache.keys().next().value);
    return u16;
  })().finally(() => s.pending.delete(idx));
  s.pending.set(idx, p);
  return p;
}

/** Cache-only lookup; a miss kicks async decode (+ read-ahead) and returns
 * null — the layer keeps its last uploaded frame for a beat. */
function depthFrameSync(store, seq, idx) {
  const s = depthStore(store);
  const hit = s.cache.get(idx);
  if (hit) {
    s.cache.delete(idx);
    s.cache.set(idx, hit);
    return hit;
  }
  ensureDepthFrame(store, seq, idx).catch(() => {});
  for (let k = 1; k <= DEPTH_PREFETCH; k++)
    if (idx + k < seq.count) ensureDepthFrame(store, seq, idx + k).catch(() => {});
  return null;
}

/** The source clip a depth layer reads, when it's there and loaded. */
function depthSource(clip) {
  const src = clip.depth?.sourceClipId ? findClip(comp, clip.depth.sourceClipId)?.clip : null;
  const asset = src && assets.get(src.assetId);
  return src && asset?.ready ? { src, asset } : null;
}

/** Give a depth clip its synthetic asset (keyed by clip id, comp-sized —
 * the layer renders at the comp's size, like a splat). */
function ensureDepthAsset(clip) {
  const id = `depth:${clip.id}`;
  clip.assetId = id;
  let asset = assets.get(id);
  if (!asset) {
    asset = { id, kind: 'depth', name: '', ready: true, w: comp.width, h: comp.height, duration: null, el: null };
    assets.set(id, asset);
  }
  asset.w = comp.width;
  asset.h = comp.height;
  const src = clip.depth.sourceClipId ? findClip(comp, clip.depth.sourceClipId)?.clip : null;
  asset.name = src ? `${src.name} · depth` : 'depth (source missing)';
  return asset;
}

/* Duplicates / splits / undo can leave depth clips pointing at another
 * clip's asset — re-key each to its own, and free what nothing uses. */
function reconcileDepthAssets() {
  if (!fx?.device) return;
  const live = new Set();
  for (const track of comp.tracks)
    for (const clip of track.clips)
      if (isDepthClip(clip)) { ensureDepthAsset(clip); live.add(clip.assetId); }
  for (const a of [...assets.values()])
    if (a.kind === 'depth' && !live.has(a.id)) assets.delete(a.id);
}

function depthRendererFor(clip) {
  let r = depthRenderers.get(clip.id);
  if (!r) {
    depthGrader ??= new depth.DepthGrader(fx.device);
    r = { gpu: new depth.DepthLayerGpu(depthGrader), compTex: null, compView: null, post: null, active: false };
    depthRenderers.set(clip.id, r);
  }
  if (!r.compTex || r.compTex.width !== comp.width || r.compTex.height !== comp.height) {
    r.compTex?.destroy();
    r.compTex = fx.device.createTexture({
      label: `depth layer ${clip.id}`,
      size: [comp.width, comp.height],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    r.compView = r.compTex.createView();
  }
  return r;
}

/** Expand / feather reuse MaskComposer's post passes: a one-node stack
 * that reads the graded map, rendering into a source-space target. */
function depthPostTarget(r, w, h, srcView) {
  let p = r.post;
  if (p && (p.w !== w || p.h !== h)) { destroyDepthPost(p); p = r.post = null; }
  if (!p) {
    const tex = fx.device.createTexture({
      label: 'depth layer post',
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const node = {
      kind: 'layer', channel: 'r', blend: 'add', strength: 1, invert: false, enabled: true, active: true,
      _optsBuf: fx.device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    };
    p = r.post = { w, h, tex, view: tex.createView(), node, state: { nodes: [node], expand: 0, feather: 0 }, srcView: null };
  }
  if (p.srcView !== srcView) {
    p.node._bindGroup = fx.maskComposer.bindGroup(srcView, fx.inputSampler, p.node._optsBuf);
    p.srcView = srcView;
  }
  return p;
}

function destroyDepthPost(p) {
  p.tex.destroy();
  p.node._optsBuf.destroy();
  fx.maskComposer.destroyPost(p.state);
}

function destroyDepthRenderer(clipId) {
  const r = depthRenderers.get(clipId);
  if (!r) return;
  r.gpu.destroy();
  r.compTex?.destroy();
  if (r.post) destroyDepthPost(r.post);
  depthRenderers.delete(clipId);
}

function gcDepthRenderers() {
  for (const clipId of [...depthRenderers.keys()])
    if (!isDepthClip(findClip(comp, clipId)?.clip)) destroyDepthRenderer(clipId);
}

/** Every grading control of a depth layer at comp time t, normalized. */
function depthParamsAt(clip, t) {
  const tc = t - clip.start;
  const v = (k) => drivenEval(clip.props[k], tc, t);
  const seq = clip.depth.seq;
  return {
    mode: clip.depth.mode ?? 'ramp',
    invert: !!clip.depth.invert,
    lo: seq?.lo ?? 0,
    hi: seq?.hi ?? 1,
    near: v('depthNear') / 100,
    far: v('depthFar') / 100,
    soft: Math.max(0, v('depthSoft')) / 100,
    focus: v('depthFocus') / 100,
    band: Math.max(0, v('depthBand')) / 100,
    range: Math.max(0.001, v('depthRange') / 100),
    gamma: clamp(v('depthGamma'), 0.05, 10),
    outLo: v('depthBlack') / 100,
    outHi: v('depthWhite') / 100,
    refine: clamp(v('depthRefine') / 100, 0, 1),
    expand: v('depthExpand'),
    feather: Math.max(0, v('depthFeather')),
  };
}

/** Render every live depth layer into its comp-sized texture. Runs after
 * syncMedia (the source frame is the refine guide) and before masks /
 * the isolate pass, in both the preview tick and the exporter. A layer
 * whose source isn't under the playhead (or isn't analyzed) is inactive:
 * drawForClip returns null for it, like a clip with no picture. */
function renderDepths(t, entries) {
  let encoder = null;
  const seen = new Set();
  for (const { clip } of entries) {
    if (!isDepthClip(clip) || seen.has(clip.id)) continue;
    seen.add(clip.id);
    const r = depthRendererFor(clip);
    r.active = false;
    const seq = clip.depth.seq;
    const s = depthSource(clip);
    if (!seq?.count || !clip.depth.store || !s || t < s.src.start || t >= clipEnd(s.src)) continue;
    // The presented-frame index during playback (see rotoFrameIndexLive):
    // the matte must sit on the pixels actually on screen.
    const idx = rotoFrameIndexLive({ seq }, s.src, s.asset, t);
    const key = `${clip.depth.store}:${idx}`;
    if (r.gpu.frameKey !== key) {
      const u16 = depthFrameSync(clip.depth.store, seq, idx);
      if (u16) r.gpu.setFrame(u16, seq.w, seq.h, key);
    }
    if (r.gpu.frameKey == null || !String(r.gpu.frameKey).startsWith(`${clip.depth.store}:`)) continue;
    const d = drawForClip(s.src, t);
    if (!d) continue;
    const p = depthParamsAt(clip, t);
    const k = Math.min(1, DEPTH_WORK_LONG / Math.max(s.asset.w, s.asset.h));
    const ww = Math.max(1, Math.round(s.asset.w * k));
    const wh = Math.max(1, Math.round(s.asset.h * k));
    encoder ??= fx.device.createCommandEncoder({ label: 'depth layers' });
    let view = r.gpu.encode(encoder, d.view, ww, wh, p);
    // Expand / feather are comp pixels; the passes run in working pixels.
    const pxScale = k / Math.max(1e-3, (Math.abs(d.scaleX) + Math.abs(d.scaleY)) / 2);
    const expand = Math.round(p.expand * pxScale);
    const feather = Math.round(p.feather * pxScale);
    if (expand || feather) {
      const post = depthPostTarget(r, ww, wh, view);
      post.state.expand = expand;
      post.state.feather = feather;
      fx.maskComposer.encode(encoder, { maskState: post.state, maskView: post.view, maskW: ww, maskH: wh });
      view = post.view;
    }
    // Geometry only: the source's opacity, blend and mask don't shape it.
    compositor.composite(encoder, r.compView, comp.width, comp.height, [{
      clipId: clip.id + ':depth',
      view,
      w: s.asset.w, h: s.asset.h,
      x: d.x, y: d.y, scaleX: d.scaleX, scaleY: d.scaleY, rot: d.rot,
      opacity: 1, blend: 'normal', maskView: null,
    }], { transparent: true });
    r.active = true;
    if (depthHistUi?.clipId === clip.id) drawDepthHist(clip, p);
  }
  if (encoder) fx.device.queue.submit([encoder.finish()]);
}

/** Every depth layer live at t, on any track (hidden ones drive mattes). */
function depthClipsAt(t) {
  const out = [];
  for (const track of comp.tracks)
    for (const clip of track.clips)
      if (isDepthClip(clip) && t >= clip.start && t < clipEnd(clip)) out.push({ track, clip });
  return out;
}

/** Offline-export helper: decode each live depth layer's EXACT frame
 * before rendering (the preview tolerates a stale one; the render must
 * not). */
async function prepareDepthFramesExact(t) {
  const jobs = [];
  for (const { clip } of depthClipsAt(t)) {
    const seq = clip.depth.seq;
    const s = depthSource(clip);
    if (!seq?.count || !clip.depth.store || !s) continue;
    const idx = rotoFrameIndex({ seq }, s.src, t);
    if (idx >= 0 && !depthStore(clip.depth.store).cache.has(idx))
      jobs.push(ensureDepthFrame(clip.depth.store, seq, idx));
  }
  if (jobs.length) await Promise.all(jobs);
}

function depthPropDefs(clip) {
  const mode = clip.depth?.mode ?? 'ramp';
  const pct = (key, label, def, extra = {}) => ({ key, label, min: 0, max: 100, step: 0.1, unit: '%', def, ...extra });
  return [
    pct('depthNear', mode === 'slice' ? 'Near cut' : 'White point (near)', 100),
    pct('depthFar', mode === 'slice' ? 'Far cut' : 'Black point (far)', 0),
    pct('depthSoft', 'Softness', 3, { max: 50 }),
    pct('depthFocus', 'Focus distance', 60),
    pct('depthBand', 'In-focus band', 6),
    pct('depthRange', 'Falloff', 35, { min: 0.5 }),
    { key: 'depthGamma', label: 'Gamma', min: 0.1, max: 5, step: 0.01, unit: '', def: 1, scale: 'cubic' },
    pct('depthBlack', 'Black level', 0),
    pct('depthWhite', 'White level', 100),
    pct('depthRefine', 'Edge refine', 60),
    { key: 'depthExpand', label: 'Expand', min: -64, max: 64, step: 1, unit: 'px', def: 0 },
    { key: 'depthFeather', label: 'Feather', min: 0, max: 250, step: 1, unit: 'px', def: 0 },
  ];
}

/** Which controls a mode uses (the rest stay keyframable, just hidden). */
const DEPTH_MODE_KEYS = {
  ramp: ['depthNear', 'depthFar', 'depthGamma'],
  slice: ['depthNear', 'depthFar', 'depthSoft'],
  focus: ['depthFocus', 'depthBand', 'depthRange', 'depthGamma'],
};
const DEPTH_COMMON_KEYS = ['depthBlack', 'depthWhite', 'depthRefine', 'depthExpand', 'depthFeather'];

/* ---- making a depth layer -------------------------------------------- */

/** Add a depth layer over `src` (a new track right above it) and analyze. */
function makeDepthLayer(src) {
  const asset = assets.get(src.assetId);
  if (src.kind !== 'media' || isDepthClip(src) || !asset?.ready || !DEPTH_SRC_KINDS.includes(asset.kind)) {
    setStatus('depth: pick a video, image or gif layer');
    return null;
  }
  const clip = newMediaClip(comp, { id: '', name: `${src.name} depth` }, src.start, src.dur);
  clip.depth = { sourceClipId: src.id, store: null, mode: 'ramp', invert: false, seq: null };
  for (const [key, , def] of DEPTH_PROPS) clip.props[key] = newProp(def(comp));
  history.record(comp, () => {
    const track = newTrack(clip.name);
    track.clips.push(clip);
    const i = comp.tracks.indexOf(trackOf(comp, src));
    comp.tracks.splice(Math.max(0, i), 0, track);   // index 0 is the top
    ensureDepthAsset(clip);
  });
  timeline.selectClip(clip.id);
  onModelChange({ structural: true });
  analyzeDepthClip(clip);
  return clip;
}

/**
 * Analyze: walk the source's frames (the roto grid — one slot per source
 * frame the clip shows), stream them through Video Depth Anything, and
 * store the aligned, globally-normalized 16-bit sequence. Shares rotoJob
 * with roto analysis: one model job at a time, and the tick stays parked
 * while it owns the source's media element. Cancel discards the walk —
 * a temporal model's partial pass isn't worth keeping — and leaves the
 * previous analysis in place.
 */
async function analyzeDepthClip(clip) {
  if (rotoJob?.depthClipId === clip.id) { rotoJob.cancel = true; return; }
  if (rotoJob || offlineJob || loopJob) { setStatus('another job is running — finish or cancel it first'); return; }
  const s = depthSource(clip);
  if (!s || !DEPTH_SRC_KINDS.includes(s.asset.kind)) { setStatus('depth: the source layer is missing or not a video / image'); return; }
  const { src, asset } = s;
  pause();
  stopRotoEdit();
  const tRestore = tCur;
  const job = (rotoJob = { cancel: false, nodeId: null, depthClipId: clip.id });
  renderInspector();
  document.body.classList.add('roto-analyzing');   // the monitor overlay
  setStatus('depth: starting…', 0);
  try {
    const rt = await depth.loadDepth(setStatus);
    const plan = rotoWalkPlan(src, asset);
    const { still, total, src0, srcStep } = plan;
    const n = plan.frames.length;
    const layout = depth.depthInputLayout(asset.w, asset.h);
    const W = depth.VDA_W;
    const H = depth.VDA_H;
    const cnv = new OffscreenCanvas(W, H);
    const ctx2 = cnv.getContext('2d', { willReadFrequently: true });
    const sw = layout.w;
    const sh = layout.h;
    const blobs = new Array(total).fill(null);
    const hist = new Float64Array(4096);
    let qmax = 0;
    let lastDepth = null;
    const stream = new depth.DepthStream(rt);
    const t0 = performance.now();

    const getInput = async (i) => {
      const { t } = plan.frames[i];
      tCur = t;
      timeline.updatePlayhead();
      if (!still) await rotoSeekSource(asset, src, t);
      ctx2.clearRect(0, 0, W, H);
      depth.drawDepthInput(ctx2, rotoSourceHandle(asset, src, t), asset.w, asset.h, layout);
      drawDepthMonitor(asset, src, t, lastDepth);
      await nextTask();   // let the monitor paint (never setTimeout)
      return depth.toEncoderInput(ctx2.getImageData(0, 0, W, H));
    };
    const onDepth = async (i, d) => {
      // The clip's scale is set by the first window (VDA aligns every later
      // window to it); headroom absorbs nearer objects arriving later.
      if (!qmax) qmax = Math.max(1e-6, stream.refMax * DEPTH_HEADROOM);
      const u16 = new Uint16Array(sw * sh);
      const kq = 65535 / qmax;
      for (let y = 0; y < sh; y++) {
        const row = (layout.y + y) * W + layout.x;
        for (let x = 0; x < sw; x++) {
          const q = Math.min(65535, Math.max(0, Math.round(d[row + x] * kq)));
          u16[y * sw + x] = q;
          if (((x | y) & 3) === 0) hist[q >> 4]++;
        }
      }
      blobs[plan.frames[i].fi] = await depth.encodeDepthFrame(u16, sw, sh);
      lastDepth = { u16, w: sw, h: sh };
    };
    const emitted = await stream.run(n, getInput, onDepth, {
      gate: rotoRun,
      cancelled: () => job.cancel,
      onProgress: (frac) => {
        const sec = (performance.now() - t0) / 1000;
        const eta = frac > 0.05 ? ` · ~${Math.max(1, Math.round(sec / frac - sec))}s left` : '';
        setStatus(`depth: analyzing ${Math.round(frac * n)}/${n} frames${eta}`, frac);
      },
    });
    if (job.cancel || emitted < n) {
      setStatus('depth: cancelled — the previous analysis (if any) is kept');
      return;
    }
    // Slots the walk never reached (a time-remap burst skips source
    // frames) borrow their nearest earlier neighbour.
    for (let i = 1; i < blobs.length; i++) blobs[i] ??= blobs[i - 1];
    for (let i = blobs.length - 2; i >= 0; i--) blobs[i] ??= blobs[i + 1];
    // Global normalization: robust percentiles over the whole clip.
    const sum = hist.reduce((a, b) => a + b, 0);
    const pctl = (p) => {
      let acc = 0;
      for (let b = 0; b < hist.length; b++) {
        acc += hist[b];
        if (acc >= p * sum) return (b + 0.5) * 16 / 65535;
      }
      return 1;
    };
    const lo = pctl(0.005);
    const hi = Math.max(lo + 1e-4, pctl(0.995));
    const bins = new Array(DEPTH_HIST_BINS).fill(0);
    for (let b = 0; b < hist.length; b++) {
      const v = ((b + 0.5) * 16 / 65535 - lo) / (hi - lo);
      if (v >= 0 && v <= 1) bins[Math.min(DEPTH_HIST_BINS - 1, Math.floor(v * DEPTH_HIST_BINS))] += hist[b];
    }
    const peak = Math.max(...bins, 1);
    const seq = {
      src0, srcStep: still ? 0 : srcStep, count: total, w: sw, h: sh,
      lo, hi, hist: bins.map((b) => Math.round((b / peak) * 1000) / 1000),
    };
    const store = uid('dep');
    await idbSet(depthStoreKey(store), { v: 1, ...seq, blobs });
    depthStore(store).blobs = blobs;
    history.record(comp, () => {
      clip.depth.store = store;
      clip.depth.seq = seq;
    });
    onModelChange({ structural: false });
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    setStatus(`depth: done — ${n} frame${n === 1 ? '' : 's'} in ${secs}s (${rt.ep}${rt.gpu ? ', GPU features' : ''})`);
  } catch (e) {
    console.error('depth analysis failed:', e);
    setStatus(`depth: failed — ${e.message}`);
  } finally {
    rotoJob = null;
    document.body.classList.remove('roto-analyzing');
    maskOverlay.getContext('2d').clearRect(0, 0, maskOverlay.width, maskOverlay.height);
    if (!job.cancel) setTime(tRestore);
    else timeline.updatePlayhead();
    renderInspector();
  }
}

/** The analysis monitor: the frame being read beside the newest finished
 * depth frame (depth lags the read head by up to one 32-frame window). */
function drawDepthMonitor(asset, src, t, last) {
  maskOverlay.width = comp.width;
  maskOverlay.height = comp.height;
  const octx = maskOverlay.getContext('2d');
  octx.fillStyle = '#000';
  octx.fillRect(0, 0, comp.width, comp.height);
  const half = comp.width / 2;
  const k = Math.min(half / asset.w, comp.height / asset.h);
  const dw = asset.w * k;
  const dh = asset.h * k;
  const dy = (comp.height - dh) / 2;
  octx.drawImage(rotoSourceHandle(asset, src, t), (half - dw) / 2, dy, dw, dh);
  if (last) {
    const img = new ImageData(last.w, last.h);
    let lo = 65535;
    let hi = 0;
    for (const v of last.u16) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const kk = 255 / Math.max(1, hi - lo);
    for (let i = 0; i < last.u16.length; i++) {
      const g = (last.u16[i] - lo) * kk;
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = g;
      img.data[i * 4 + 3] = 255;
    }
    const c = new OffscreenCanvas(last.w, last.h);
    c.getContext('2d').putImageData(img, 0, 0);
    octx.drawImage(c, half + (half - dw) / 2, dy, dw, dh);
  }
}

/* ---- ＋Depth blur: the depth-of-field rig in one click ------------------
 * An adjustment layer right above the source, spanning it, whose effect
 * is depth-blur and whose mask is a layer matte of the depth layer (luma).
 * depth-blur declares `#pragma mask_control`, so the mask is read as a
 * per-pixel blur radius rather than mixed through. The depth layer goes to
 * Focus mode (if it was a plain ramp) and its track is hidden — a matte
 * layer drives masks from a hidden track, like any matte. */
function addDepthBlur(depthClip) {
  const s = depthSource(depthClip);
  const spec = { fxKind: 'preset', path: 'shaders/blur-bloom/depth-blur/depth-blur.slangp', label: 'depth-blur' };
  const fxClip = newFxClip(spec, depthClip.start, depthClip.dur);
  fxClip.name = 'depth of field';
  fxClip.effects[0].params = defaultParams(fxClip.effects[0]);
  history.record(comp, () => {
    const depthTrack = trackOf(comp, depthClip);
    const srcTrack = s ? trackOf(comp, s.src) : null;
    const idx = Math.min(...[depthTrack, srcTrack].filter(Boolean).map((tr) => comp.tracks.indexOf(tr)));
    const track = newTrack(fxClip.name);
    track.clips.push(fxClip);
    comp.tracks.splice(Math.max(0, idx), 0, track);
    if (depthTrack) depthTrack.hidden = true;
    if ((depthClip.depth.mode ?? 'ramp') === 'ramp') depthClip.depth.mode = 'focus';
    ensureDur(comp);
  });
  const node = { ...newMaskNode('layer'), sourceClipId: depthClip.id, channel: 'luma' };
  prepareMaskNode(node);
  clipMasks.set(fxClip.id, { opacity: 1, invert: false, nodes: [node] });
  markChainDirty();
  timeline.selectClip(fxClip.id);
  onModelChange({ structural: true });
  setStatus('depth of field added — set Focus distance on the depth layer (⌖ Pick focus), blur size on depth-blur');
}

/* ---- ⌖ Pick focus: click the preview, focus lands on that depth ------- */

let depthPick = null;   // { clipId } while waiting for a preview click

function startDepthPick(clip) {
  depthPick = { clipId: clip.id };
  canvasStack.style.cursor = 'crosshair';
  setStatus('click what should be in focus (Esc cancels)');
}

function endDepthPick() {
  depthPick = null;
  canvasStack.style.cursor = '';
}

/** Normalized depth (0 far … 1 near) under comp point (cx, cy), or null. */
async function depthAtComp(clip, t, cx, cy) {
  const s = depthSource(clip);
  const seq = clip.depth.seq;
  if (!s || !seq?.count) return null;
  const [sx, sy] = compToSource(s.src, t, cx, cy);
  if (sx < 0 || sy < 0 || sx >= s.asset.w || sy >= s.asset.h) return null;
  const idx = rotoFrameIndex({ seq }, s.src, t);
  const u16 = await ensureDepthFrame(clip.depth.store, seq, idx);
  if (!u16) return null;
  // Median of a small neighbourhood: one stray texel shouldn't set focus.
  const px = Math.floor(sx / s.asset.w * seq.w);
  const py = Math.floor(sy / s.asset.h * seq.h);
  const vals = [];
  for (let y = py - 2; y <= py + 2; y++)
    for (let x = px - 2; x <= px + 2; x++)
      vals.push(u16[clamp(y, 0, seq.h - 1) * seq.w + clamp(x, 0, seq.w - 1)]);
  vals.sort((a, b) => a - b);
  const raw = vals[vals.length >> 1] / 65535;
  return clamp((raw - seq.lo) / Math.max(1e-6, seq.hi - seq.lo), 0, 1);
}

canvasStack.addEventListener('pointerdown', async (e) => {
  if (!depthPick || e.button !== 0) return;
  e.stopPropagation();
  e.preventDefault();
  const clip = findClip(comp, depthPick.clipId)?.clip;
  endDepthPick();
  if (!clip) return;
  const rect = canvas.getBoundingClientRect();
  const cx = (e.clientX - rect.left) / rect.width * comp.width;
  const cy = (e.clientY - rect.top) / rect.height * comp.height;
  const v = await depthAtComp(clip, tCur, cx, cy);
  if (v == null) { setStatus('depth: that point is outside the analyzed layer'); return; }
  const mode = clip.depth.mode ?? 'ramp';
  history.record(comp, () => {
    if (mode === 'slice') {
      // Centre the slice on the picked depth, keeping its width.
      const w = Math.abs(evalProp(clip.props.depthNear, tCur - clip.start) - evalProp(clip.props.depthFar, tCur - clip.start)) || 10;
      setPropValueLive(clip, 'depthNear', clamp(v * 100 + w / 2, 0, 100));
      setPropValueLive(clip, 'depthFar', clamp(v * 100 - w / 2, 0, 100));
    } else {
      if (mode === 'ramp') clip.depth.mode = 'focus';
      setPropValueLive(clip, 'depthFocus', Math.round(v * 1000) / 10);
    }
  });
  onModelChange({ structural: false });
  setStatus(`focus set to ${(v * 100).toFixed(1)}% depth${mode === 'slice' ? ' (slice centred there)' : ''}`);
}, true);

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && depthPick) endDepthPick();
});

/* ---- inspector ---------------------------------------------------------- */

let depthHistUi = null;   // { clipId, canvas, key } of the open distribution strip

/** The clip's depth distribution with the current mode's cut points over
 * it — what the controls are carving up. Redrawn by renderDepths when a
 * value changes (sliders, keys, drivers). */
function drawDepthHist(clip, p) {
  const ui = depthHistUi;
  const hist = clip.depth.seq?.hist;
  if (!ui?.canvas.isConnected || !hist) return;
  const key = JSON.stringify([p.mode, p.near, p.far, p.soft, p.focus, p.band, p.range, p.gamma, p.invert, p.outLo, p.outHi]);
  if (ui.key === key) return;
  ui.key = key;
  const c = ui.canvas;
  const dpr = devicePixelRatio || 1;
  const W = Math.max(1, Math.round(c.clientWidth * dpr));
  const H = Math.max(1, Math.round(c.clientHeight * dpr));
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const g = c.getContext('2d');
  g.clearRect(0, 0, W, H);
  // Response curve as a backdrop: what grey each depth becomes.
  const curve = (d) => {
    let v;
    if (p.mode === 'slice') {
      const lo = Math.min(p.near, p.far), hi = Math.max(p.near, p.far), s = Math.max(p.soft, 5e-4);
      const ss = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
      v = ss(lo - s, lo + s, d) * (1 - ss(hi - s, hi + s, d));
    } else if (p.mode === 'focus') {
      v = (Math.abs(d - p.focus) - p.band / 2) / p.range;
    } else {
      const span = p.near - p.far;
      v = Math.abs(span) > 1e-5 ? (d - p.far) / span : (d >= p.far ? 1 : 0);
    }
    v = clamp(v, 0, 1) ** (1 / p.gamma);
    if (p.invert) v = 1 - v;
    return p.outLo + (p.outHi - p.outLo) * v;
  };
  // x axis: far (0) on the left, near (100) on the right.
  for (let x = 0; x < W; x++) {
    const v = Math.round(clamp(curve(x / (W - 1)), 0, 1) * 255);
    g.fillStyle = `rgb(${v},${v},${v})`;
    g.fillRect(x, 0, 1, H);
  }
  g.fillStyle = 'rgba(80, 170, 255, 0.75)';
  const bw = W / hist.length;
  hist.forEach((h, i) => {
    const bh = Math.max(h > 0 ? 1 : 0, h * (H - 2));
    g.fillRect(i * bw, H - bh, Math.max(1, bw - (dpr > 1 ? 1 : 0)), bh);
  });
  g.strokeStyle = '#ffb347';
  g.lineWidth = dpr;
  const mark = (v) => { const x = clamp(v, 0, 1) * (W - 1) + 0.5; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); };
  if (p.mode === 'focus') mark(p.focus);
  else { mark(p.near); mark(p.far); }
}

function depthStatusText(clip) {
  if (rotoJob?.depthClipId === clip.id) return 'analyzing…';
  const seq = clip.depth.seq;
  const s = depthSource(clip);
  if (!s) return 'source layer missing — choose one below';
  if (!seq?.count) return 'not analyzed yet — hit Analyze';
  return `${seq.count} frame${seq.count === 1 ? '' : 's'} · ${seq.w}×${seq.h} · Video Depth Anything`;
}

function renderDepthSection(clip) {
  const running = rotoJob?.depthClipId === clip.id;
  const analyzed = !!clip.depth.seq?.count;
  const actions = [
    secBtn(running ? '■ Cancel' : analyzed ? '↻' : '▶ Analyze',
      running ? 'stop the analysis (the previous one is kept)'
        : `${analyzed ? 're-analyze: ' : ''}estimate depth for every frame of the source (temporally stable video model)`,
      () => analyzeDepthClip(clip)),
  ];
  if (analyzed && !running) {
    actions.push(secBtn('⌖ Focus', 'pick focus: click the preview: focus (or the slice) moves to that depth', () => startDepthPick(clip)));
    actions.push(secBtn('＋Depth blur', 'add a depth-of-field adjustment layer driven by this map', () => addDepthBlur(clip)));
  }
  const { sec, body, collapsed } = inspSection('depth', 'Depth map', { actions });
  if (collapsed) { inspectorEl.appendChild(sec); return; }

  const status = document.createElement('div');
  status.className = 'insp-hint';
  status.textContent = depthStatusText(clip);
  body.appendChild(status);

  const setSetting = (fn, structural = false) => {
    history.record(comp, fn);
    onModelChange({ structural });
  };
  const row = (label, title, control) => {
    const r = document.createElement('div');
    r.className = 'param-row sel';
    const l = document.createElement('label');
    l.textContent = label;
    l.title = title;
    r.append(l, control);
    body.appendChild(r);
    return r;
  };
  const select = (options, value, onChange) => {
    const sel = document.createElement('select');
    for (const [v, text] of options) {
      const o = document.createElement('option');
      o.value = v;
      o.textContent = text;
      sel.appendChild(o);
    }
    sel.value = value;
    sel.onchange = () => onChange(sel.value);
    return sel;
  };

  const srcOpts = [];
  for (const tr of comp.tracks)
    for (const c of tr.clips) {
      const a = assets.get(c.assetId);
      if (c.kind === 'media' && !isDepthClip(c) && DEPTH_SRC_KINDS.includes(a?.kind)) srcOpts.push([c.id, c.name]);
    }
  if (!depthSource(clip)) srcOpts.unshift(['', '(choose a layer)']);
  row('Source', 'the layer whose depth this is — changing it needs a re-analysis',
    select(srcOpts, clip.depth.sourceClipId ?? '', (v) => setSetting(() => {
      clip.depth.sourceClipId = v || null;
      clip.depth.seq = null;
      clip.depth.store = null;
      ensureDepthAsset(clip);
    }, true)));

  row('Mode', 'how depth becomes the matte',
    select([
      ['ramp', 'Ramp — near white, far black'],
      ['slice', 'Slice — keep a depth band'],
      ['focus', 'Focus — distance from a focal plane'],
    ], clip.depth.mode ?? 'ramp', (v) => setSetting(() => { clip.depth.mode = v; }, true)));

  const inv = document.createElement('input');
  inv.type = 'checkbox';
  inv.checked = !!clip.depth.invert;
  inv.onchange = () => setSetting(() => { clip.depth.invert = inv.checked; });
  row('Invert', 'swap black and white', inv);

  if (analyzed) {
    const hc = document.createElement('canvas');
    hc.className = 'depth-hist';
    hc.title = 'the clip’s depth distribution (far ← → near) over the matte it makes; orange = cut points';
    body.appendChild(hc);
    depthHistUi = { clipId: clip.id, canvas: hc, key: null };
    requestAnimationFrame(() => drawDepthHist(clip, depthParamsAt(clip, tCur)));
  }

  const mode = clip.depth.mode ?? 'ramp';
  const keys = new Set([...(DEPTH_MODE_KEYS[mode] ?? []), ...DEPTH_COMMON_KEYS]);
  for (const def of depthPropDefs(clip))
    if (keys.has(def.key) || clip.props[def.key]?.anim) addParamRow(body, clip, def);

  const hint = document.createElement('div');
  hint.className = 'insp-hint';
  hint.textContent = {
    ramp: 'a gradient by distance — use as a luma matte (Mask → ＋Layer) to fade any effect with depth',
    slice: 'white between the cuts — isolate a depth band (subject, background, foreground)',
    focus: 'black at the focus distance, whiter with distance — the map ＋Depth blur reads as blur size',
  }[mode];
  body.appendChild(hint);
  inspectorEl.appendChild(sec);
}

/** Media clips: the way in — make a depth layer, or jump to existing ones. */
function renderDepthSourceSection(clip) {
  const asset = assets.get(clip.assetId);
  if (!DEPTH_SRC_KINDS.includes(asset?.kind)) return;
  const made = [];
  for (const tr of comp.tracks)
    for (const c of tr.clips) if (c.depth?.sourceClipId === clip.id) made.push(c);
  const { sec, body, collapsed } = inspSection('depthsrc', 'Depth', {
    count: made.length || null,
    actions: [secBtn('＋Depth layer', 'AI depth map of this clip as a matte layer (Video Depth Anything — stable on video)',
      () => makeDepthLayer(clip))],
  });
  if (collapsed) { inspectorEl.appendChild(sec); return; }
  if (!made.length) {
    const note = document.createElement('div');
    note.className = 'insp-note';
    note.textContent = 'no depth layer — ＋Depth layer estimates depth for every frame and adds it as a matte layer above this one';
    body.appendChild(note);
  }
  for (const c of made) {
    const b = document.createElement('button');
    b.className = 'btn depth-jump';
    b.textContent = `◐ ${c.name} — ${c.depth.seq?.count ? `${c.depth.seq.count} frames` : 'not analyzed'}`;
    b.onclick = () => { timeline.selectClip(c.id); renderInspector(); };
    body.appendChild(b);
  }
  inspectorEl.appendChild(sec);
}

/* ---- camera navigation in the viewport --------------------------------
 * 🎥 Navigate hands the preview to the camera (gizmo off):
 *   drag            orbit around the point orbitDist ahead
 *   Shift+drag /
 *   right-drag      look around (turn the camera in place)
 *   middle / Alt    pan
 *   wheel           dolly toward / away from the orbit point
 *   Ctrl+wheel      field of view
 *   W A S D Q E     fly (Shift = faster)
 *   Esc             done
 * Every move writes the camera props at the playhead — a keyframe where
 * the prop is animated (◆ Key camera), the static value otherwise — and
 * one gesture is one undo step. */

let splatNav = null;   // { clipId } while navigating

function splatNavClip() {
  const clip = splatNav ? findClip(comp, splatNav.clipId)?.clip : null;
  return clip && isSplatClip(clip) ? clip : null;
}

function startSplatNav(clip) {
  splatNav = { clipId: clip.id };
  viewer.classList.add('splat-nav');
  setStatus('camera: drag orbits · Shift/right-drag looks · middle/Alt pans · wheel dollies · WASD QE flies · Esc done');
  renderInspector();
}

function stopSplatNav() {
  if (!splatNav) return;
  splatNav = null;
  flyKeys.clear();
  viewer.classList.remove('splat-nav');
  renderInspector();
}

function camNow(clip) {
  const cam = {};
  for (const k of SPLAT_CAM_KEYS) cam[CAM_FIELD[k]] = valueAt(clip, k);
  return cam;
}

function writeCam(clip, cam) {
  for (const k of SPLAT_CAM_KEYS)
    if (cam[CAM_FIELD[k]] != null) setPropValueLive(clip, k, cam[CAM_FIELD[k]]);
  // No onModelChange here: a camera move changes no structure, and its
  // markChainDirty would rebuild the effect chain on every frame of a
  // drag (measured: 60 → 18 fps). The renderer re-reads the props each
  // tick, the inspector follows via updateInspectorLive, and the gesture's
  // end runs the full fan-out once.
}

function orbitPivot(cam, dist) {
  const { f } = cameraBasis(cam.yaw, cam.pitch, cam.roll);
  return [cam.x + f[0] * dist, cam.y + f[1] * dist, cam.z + f[2] * dist];
}

const clipLiveNow = (clip) => tCur >= clip.start && tCur < clipEnd(clip);

let navDrag = null;
viewer.addEventListener('pointerdown', (e) => {
  const clip = splatNavClip();
  if (!clip) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  if (!clipLiveNow(clip)) {
    setStatus('camera: move the playhead onto the splat clip first');
    return;
  }
  const mode = e.button === 1 || e.altKey ? 'pan'
    : e.button === 2 || e.shiftKey ? 'look' : 'orbit';
  const cam = camNow(clip);
  const dist = Math.max(1e-4, clip.splat.orbitDist ?? 1);
  navDrag = { mode, x: e.clientX, y: e.clientY, cam, dist, pivot: orbitPivot(cam, dist) };
  history.begin(comp);
  viewer.setPointerCapture(e.pointerId);
}, true);

viewer.addEventListener('pointermove', (e) => {
  const clip = splatNavClip();
  if (!clip || !navDrag) return;
  e.stopImmediatePropagation();
  const dx = e.clientX - navDrag.x, dy = e.clientY - navDrag.y;
  const c0 = navDrag.cam;
  if (navDrag.mode === 'orbit' || navDrag.mode === 'look') {
    const yaw = c0.yaw + dx * 0.25;
    const pitch = clamp(c0.pitch - dy * 0.25, -89, 89);
    if (navDrag.mode === 'look') {
      writeCam(clip, { yaw, pitch });
    } else {
      const { f } = cameraBasis(yaw, pitch, c0.roll);
      const p = navDrag.pivot, d = navDrag.dist;
      writeCam(clip, { x: p[0] - f[0] * d, y: p[1] - f[1] * d, z: p[2] - f[2] * d, yaw, pitch });
    }
  } else {
    // Pan: one screen pixel = the world size of a pixel at the orbit point.
    const ds = canvasDisplayRect().s;
    const k = (2 * Math.tan((c0.fov * Math.PI) / 360) * navDrag.dist) / (comp.height * ds);
    const { r, u } = cameraBasis(c0.yaw, c0.pitch, c0.roll);
    writeCam(clip, {
      x: c0.x - (r[0] * dx - u[0] * dy) * k,
      y: c0.y - (r[1] * dx - u[1] * dy) * k,
      z: c0.z - (r[2] * dx - u[2] * dy) * k,
    });
  }
}, true);

function endNavDrag(e) {
  if (!navDrag) return;
  e?.stopImmediatePropagation();
  navDrag = null;
  history.commit(comp);
  onModelChange({ structural: false });
}
viewer.addEventListener('pointerup', endNavDrag, true);
viewer.addEventListener('pointercancel', endNavDrag, true);
viewer.addEventListener('contextmenu', (e) => {
  if (splatNav) { e.preventDefault(); e.stopImmediatePropagation(); }
}, true);

let wheelCommit = 0;
viewer.addEventListener('wheel', (e) => {
  const clip = splatNavClip();
  if (!clip) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  if (!clipLiveNow(clip)) return;
  // A burst of wheel ticks is one undo step.
  if (!wheelCommit) history.begin(comp);
  clearTimeout(wheelCommit);
  wheelCommit = setTimeout(() => {
    wheelCommit = 0;
    history.commit(comp);
    onModelChange({ structural: false });
  }, 400);
  const cam = camNow(clip);
  const step = Math.exp(clamp(e.deltaY, -200, 200) * 0.0015);
  if (e.ctrlKey) { writeCam(clip, { fov: clamp(cam.fov * step, 5, 140) }); return; }
  const d0 = Math.max(1e-4, clip.splat.orbitDist ?? 1);
  const pivot = orbitPivot(cam, d0);
  const d1 = Math.max(d0 * 0.02, d0 * step);
  const { f } = cameraBasis(cam.yaw, cam.pitch, cam.roll);
  clip.splat.orbitDist = d1;
  writeCam(clip, { x: pivot[0] - f[0] * d1, y: pivot[1] - f[1] * d1, z: pivot[2] - f[2] * d1 });
}, { capture: true, passive: false });

/* Fly keys: held keys move the camera every animation frame. */
const flyKeys = new Set();
let flyLast = 0;
const FLY = { KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyA: [-1, 0, 0], KeyD: [1, 0, 0], KeyE: [0, 1, 0], KeyQ: [0, -1, 0] };
const flying = () => [...flyKeys].some((k) => FLY[k]);

function flyStep(now) {
  const clip = splatNavClip();
  if (!clip || !flying()) return;
  const dt = Math.min(0.1, (now - flyLast) / 1000);
  flyLast = now;
  const fast = flyKeys.has('ShiftLeft') || flyKeys.has('ShiftRight');
  const speed = Math.max(1e-4, clip.splat.orbitDist ?? 1) * 0.6 * (fast ? 4 : 1);
  const cam = camNow(clip);
  const { r, u, f } = cameraBasis(cam.yaw, cam.pitch, cam.roll);
  const m = [0, 0, 0];
  for (const k of flyKeys) {
    const v = FLY[k];
    if (!v) continue;
    for (let i = 0; i < 3; i++) m[i] += r[i] * v[0] + u[i] * v[1] + f[i] * v[2];
  }
  writeCam(clip, { x: cam.x + m[0] * speed * dt, y: cam.y + m[1] * speed * dt, z: cam.z + m[2] * speed * dt });
  requestAnimationFrame(flyStep);
}

document.addEventListener('keydown', (e) => {
  if (!splatNav || e.target.closest?.('input, textarea, select, [contenteditable]')) return;
  if (e.code === 'Escape') { e.preventDefault(); stopSplatNav(); setStatus('camera navigation off'); return; }
  if (!FLY[e.code] && !e.code.startsWith('Shift')) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  const clip = splatNavClip();
  if (!clip || !clipLiveNow(clip)) return;
  const wasFlying = flying();
  flyKeys.add(e.code);
  if (!wasFlying && FLY[e.code]) {
    history.begin(comp);
    flyLast = performance.now();
    requestAnimationFrame(flyStep);
  }
}, true);

document.addEventListener('keyup', (e) => {
  if (!flyKeys.has(e.code)) return;
  const wasFlying = flying();
  flyKeys.delete(e.code);
  if (wasFlying && !flying()) {
    history.commit(comp);
    onModelChange({ structural: false });
  }
}, true);

/** ◆ Key camera: a keyframe on every camera prop at the playhead (turning
 * animation on), so the next navigation at another time makes a move. */
function keySplatCamera(clip) {
  history.record(comp, () => {
    const t = relTime(clip);
    for (const k of SPLAT_CAM_KEYS) upsertKey(clip.props[k], t, evalProp(clip.props[k], tCur - clip.start));
  });
  onModelChange({ structural: false });
  setStatus('camera keyed — move the playhead and navigate to add the next key');
}

function frameSplatCamera(clip) {
  const asset = assets.get(clip.assetId);
  if (!asset?.scene) return;
  const cam = splatHomeCamera(asset, clip.splat.upAxis);
  history.record(comp, () => {
    clip.splat.orbitDist = cam.dist;
    writeCam(clip, cam);
  });
  onModelChange({ structural: false });
}

/* ---- splat capture: video / photos → a trained splat, on the server ----
 * Training needs COLMAP + Brush and minutes of GPU, so it runs as the media
 * server's `splat` task (server.js is the client). The flow: upload the
 * capture → queue the job → poll it → download the .ply → import it like any
 * dropped file, which makes the splat layer. Jobs survive a reload: the
 * pending list lives in localStorage and polling resumes at boot. */

const SPLAT_JOBS_KEY = 'lowkey-studio.splat-jobs';
const SPLAT_QUALITIES = [
  ['draft', 'Draft — a few minutes, softer detail'],
  ['standard', 'Standard — ~5–10 minutes'],
  ['high', 'High — slowest, sharpest'],
];

function loadSplatJobs() {
  try { return JSON.parse(localStorage.getItem(SPLAT_JOBS_KEY)) ?? []; } catch { return []; }
}
function saveSplatJobs(list) {
  try { localStorage.setItem(SPLAT_JOBS_KEY, JSON.stringify(list)); } catch {}
}

/** Live job state for the dialog: id -> {name, frac, stage, state, error} */
const splatJobState = new Map();
let splatPollTimer = 0;
let splatDialogRefresh = null;   // set while the dialog is open

function splatJobsSummary() {
  const live = [...splatJobState.values()].filter((j) => j.state === 'running');
  if (!live.length) return null;
  const j = live[0];
  return { text: `training splat “${j.name}” — ${j.stage || 'queued'}${live.length > 1 ? ` (+${live.length - 1} more)` : ''}`, frac: j.frac };
}

/** One poll of every pending job; reschedules itself while any remain. */
async function pollSplatJobs() {
  clearTimeout(splatPollTimer);
  const list = loadSplatJobs();
  if (!list.length) return;
  for (const job of list) {
    const st = splatJobState.get(job.id) ?? { name: job.name, state: 'running', frac: 0, stage: '' };
    splatJobState.set(job.id, st);
    try {
      const s = await server.jobStatus(job.id);
      st.frac = s.progress_total ? s.progress_done / s.progress_total : 0;
      const last = [...(s.log ?? [])].reverse().find((l) => /^splat: /.test(l));
      if (last) st.stage = last.replace(/^splat: /, '');
      if (s.state === 'completed') {
        const ply = (s.output_files ?? []).find((p) => /\.ply$/i.test(p));
        st.state = 'importing';
        st.stage = 'downloading the splat…';
        finishSplatJob(job, ply).catch((e) => {
          st.state = 'error';
          st.error = e.message;
          setStatus(`splat “${job.name}”: ${e.message}`);
        });
        saveSplatJobs(loadSplatJobs().filter((j) => j.id !== job.id));
      } else if (s.state === 'error' || s.state === 'cancelled') {
        st.state = 'error';
        st.error = s.state === 'cancelled' ? 'cancelled' : (st.stage || 'failed — see the job log on the server');
        setStatus(`splat “${job.name}” ${s.state === 'cancelled' ? 'was cancelled' : `failed: ${st.error}`}`);
        saveSplatJobs(loadSplatJobs().filter((j) => j.id !== job.id));
      }
    } catch (e) {
      if (e.status === 404) {   // the server forgot it (cleared / restarted fresh)
        st.state = 'error';
        st.error = 'the server no longer knows this job';
        saveSplatJobs(loadSplatJobs().filter((j) => j.id !== job.id));
      } else {
        st.stage = e.message;   // transient: server down, retry next poll
      }
    }
  }
  const sum = splatJobsSummary();
  if (sum && !offlineJob) setStatus(sum.text, sum.frac);
  splatDialogRefresh?.();
  if (loadSplatJobs().length) splatPollTimer = setTimeout(pollSplatJobs, 2500);
}

async function finishSplatJob(job, plyPath) {
  if (!plyPath) throw new Error('the job finished without a .ply');
  const blob = await server.fetchServerFile(plyPath);
  const name = plyPath.split(/[\\/]/).pop();
  const file = new File([blob], name, { type: 'application/octet-stream' });
  await importFiles([file], { t: tCur });
  const st = splatJobState.get(job.id);
  if (st) { st.state = 'done'; st.frac = 1; st.stage = 'imported'; }
  splatDialogRefresh?.();
  setStatus(`splat “${job.name}” is in — 🎥 Navigate in the Camera section to fly through it`);
}

/** Upload a capture and queue its training job. */
async function startSplatJob(files, quality, onUpload) {
  const name = files[0].name.replace(/\.[^.]+$/, '');
  const paths = await server.uploadFiles(files, onUpload);
  const id = await server.createJob('splat', paths, { quality });
  saveSplatJobs([...loadSplatJobs(), { id, name, at: Date.now() }]);
  splatJobState.set(id, { name, state: 'running', frac: 0, stage: 'queued' });
  pollSplatJobs();
  return id;
}

function openSplatCaptureDialog() {
  document.querySelector('.modal-wrap')?.remove();
  const srv = server.getServer();
  const binMedia = binAssets().filter((a) => (a.kind === 'video' || a.kind === 'image') && a.file);
  const wrap = document.createElement('div');
  wrap.className = 'modal-wrap';
  wrap.innerHTML = `
    <div class="modal splat-capture">
      <h3>3D scene from video or photos</h3>
      <p class="retime-hint">Walk slowly around (or through) the subject keeping it in view —
      one steady video, or 20+ overlapping photos. Your Lowkey Media Server works out the
      camera path and trains a Gaussian splat on its GPU, then it lands here as a layer.</p>
      <label>Video or photos <span class="retime-field">
        <button type="button" class="btn" id="sc-pick">Choose files…</button>
        <input id="sc-files" type="file" accept="video/*,image/*" multiple hidden></span></label>
      ${binMedia.length ? `<label>…or from the media bin <select id="sc-bin">
        <option value="">—</option>
        ${binMedia.map((a) => `<option value="${a.id}">${a.kind === 'video' ? '🎞' : '🖼'} ${a.name.replace(/[<&]/g, '')}</option>`).join('')}
      </select></label>` : ''}
      <p class="retime-hint" id="sc-picked">nothing chosen yet</p>
      <p class="retime-hint">Frames are picked for you from the video's length (about 4 per second, up to 600),
      so keep a capture under ~2½ minutes — split a big space into separate videos.</p>
      <label>Quality <select id="sc-quality">${SPLAT_QUALITIES.map(([v, l]) =>
    `<option value="${v}"${v === 'standard' ? ' selected' : ''}>${l}</option>`).join('')}</select></label>
      <details class="sc-server"${srv.key ? '' : ' open'}>
        <summary>Media server · <span id="sc-conn">${srv.key ? srv.url : 'not connected'}</span></summary>
        <label>Server <input id="sc-url" type="url" value="${srv.url}" spellcheck="false"></label>
        <label>API key <input id="sc-key" type="password" value="${srv.key}" placeholder="lk_…" autocomplete="off" spellcheck="false"></label>
        <p class="retime-hint">Create a key on the server's <a id="sc-keys" href="#" target="_blank" rel="noopener">Config page</a> (API keys).
        <button type="button" class="btn" id="sc-test">Test</button> <span id="sc-test-out"></span></p>
      </details>
      <div class="sc-jobs" id="sc-jobs"></div>
      <div class="modal-actions">
        <span style="flex:1"></span>
        <button class="btn" id="sc-close">Close</button>
        <button class="btn" id="sc-start" disabled>Train splat</button>
      </div>
    </div>`;
  document.body.appendChild(wrap);
  const $w = (sel) => wrap.querySelector(sel);
  let chosen = [];

  const keysLink = () => { $w('#sc-keys').href = `${$w('#sc-url').value.replace(/\/+$/, '')}/config`; };
  keysLink();
  const saveConn = () => {
    server.setServer({ url: $w('#sc-url').value, key: $w('#sc-key').value });
    $w('#sc-conn').textContent = server.serverConfigured() ? server.getServer().url : 'not connected';
    keysLink();
  };
  $w('#sc-url').addEventListener('change', saveConn);
  $w('#sc-key').addEventListener('change', saveConn);
  for (const i of wrap.querySelectorAll('input, select')) i.addEventListener('keydown', (e) => e.stopPropagation());
  $w('#sc-test').addEventListener('click', async () => {
    saveConn();
    const out = $w('#sc-test-out');
    out.textContent = 'checking…';
    try { await server.testConnection(); out.textContent = '✓ connected'; }
    catch (e) { out.textContent = `✕ ${e.message}`; }
  });

  const describe = () => {
    const vids = chosen.filter((f) => f.type.startsWith('video/') || VIDEO_EXTS.test(f.name));
    const imgs = chosen.length - vids.length;
    let msg = 'nothing chosen yet', ok = false;
    if (vids.length === 1 && !imgs) { msg = `video: ${vids[0].name}`; ok = true; }
    else if (vids.length) msg = 'choose ONE video, or photos — not both';
    else if (imgs >= 3) { msg = `${imgs} photos${imgs < 20 ? ' — more (20+) usually works much better' : ''}`; ok = true; }
    else if (imgs) msg = 'at least 3 photos (20+ recommended)';
    $w('#sc-picked').textContent = msg;
    $w('#sc-start').disabled = !ok;
  };
  $w('#sc-pick').addEventListener('click', () => $w('#sc-files').click());
  $w('#sc-files').addEventListener('change', (e) => {
    chosen = [...e.target.files];
    if ($w('#sc-bin')) $w('#sc-bin').value = '';
    describe();
  });
  $w('#sc-bin')?.addEventListener('change', (e) => {
    const a = assets.get(e.target.value);
    chosen = a?.file ? [a.file] : [];
    describe();
  });

  const renderJobs = () => {
    const box = $w('#sc-jobs');
    if (!box) return;
    box.textContent = '';
    for (const [id, j] of splatJobState) {
      const row = document.createElement('div');
      row.className = 'sc-job';
      const pct = Math.round((j.frac ?? 0) * 100);
      row.innerHTML = `<div class="sc-job-head"><b></b><span>${j.state === 'running' ? `${pct}%` : j.state}</span></div>
        <div class="sc-bar"><i style="width:${pct}%"></i></div><div class="sc-job-stage"></div>`;
      row.querySelector('b').textContent = j.name;
      row.querySelector('.sc-job-stage').textContent = j.error ?? j.stage ?? '';
      if (j.state === 'running') {
        const c = document.createElement('button');
        c.className = 'tl-mini';
        c.textContent = '✕';
        c.title = 'cancel this job on the server';
        c.onclick = () => server.cancelJob(id).then(pollSplatJobs).catch((e) => setStatus(e.message));
        row.querySelector('.sc-job-head').appendChild(c);
      }
      box.appendChild(row);
    }
  };
  splatDialogRefresh = renderJobs;
  renderJobs();

  const close = () => { splatDialogRefresh = null; wrap.remove(); };
  $w('#sc-close').addEventListener('click', close);
  wrap.addEventListener('pointerdown', (e) => { if (e.target === wrap) close(); });
  $w('#sc-start').addEventListener('click', async () => {
    saveConn();
    if (!server.serverConfigured()) {
      $w('.sc-server').open = true;
      $w('#sc-test-out').textContent = 'add an API key first';
      return;
    }
    const btn = $w('#sc-start');
    btn.disabled = true;
    try {
      await startSplatJob(chosen, $w('#sc-quality').value, (f) => {
        btn.textContent = `Uploading ${Math.round(f * 100)}%`;
        setStatus(`uploading capture… ${Math.round(f * 100)}%`, f);
      });
      btn.textContent = 'Train splat';
      setStatus('splat job queued — you can close this; it imports itself when done');
      chosen = [];
      $w('#sc-files').value = '';
      describe();
    } catch (e) {
      btn.textContent = 'Train splat';
      btn.disabled = false;
      setStatus(`splat: ${e.message}`);
      $w('#sc-test-out').textContent = `✕ ${e.message}`;
      if (e.status === 401 || /reach/.test(e.message)) $w('.sc-server').open = true;
    }
  });
}

/* -- inspector ---------------------------------------------------------- */

function renderSplatSection(clip) {
  const asset = assets.get(clip.assetId);
  const navOn = splatNav?.clipId === clip.id;
  const nav = secBtn(navOn ? '🎥 Done' : '🎥 Navigate',
    'fly the camera in the preview (Esc when done)',
    () => (navOn ? stopSplatNav() : startSplatNav(clip)));
  nav.classList.toggle('active', navOn);
  const key = secBtn('◆ Key', 'keyframe the whole camera at the playhead', () => keySplatCamera(clip));
  const frame = secBtn('⌖ Frame', asset?.scene?.capture
    ? 'back to where the capture started (its first frame)'
    : 'reset the camera to frame the whole scene', () => frameSplatCamera(clip));
  const { sec, body, collapsed } = inspSection('splat', 'Camera', { actions: [nav, key, frame] });
  if (collapsed) { inspectorEl.appendChild(sec); return; }
  for (const def of splatPropDefs(clip)) addParamRow(body, clip, def);

  const setSetting = (fn) => {
    history.record(comp, fn);
    onModelChange({ structural: false });
  };
  const selRow = (label, title, options, value, onChange, extra = null) => {
    const row = document.createElement('div');
    row.className = 'param-row sel';
    const l = document.createElement('label');
    l.textContent = label;
    l.title = title;
    const sel = document.createElement('select');
    for (const [v, text] of options) {
      const o = document.createElement('option');
      o.value = v;
      o.textContent = text;
      sel.appendChild(o);
    }
    sel.value = value;
    sel.onchange = () => onChange(sel.value);
    row.append(l, sel);
    if (extra) row.appendChild(extra);
    body.appendChild(row);
  };
  selRow('Up axis', 'which way is up in the scene file — COLMAP-trained .ply scenes are usually −Y',
    [...(asset?.scene?.captureUp ? [['capture', 'Capture (level)']] : []),
      ['-y', '−Y (COLMAP)'], ['+y', '+Y'], ['+z', '+Z'], ['-z', '−Z']],
    clip.splat.upAxis ?? '-y', (v) => setSetting(() => { clip.splat.upAxis = v; }));
  selRow('Quality', 'render resolution relative to the comp',
    [['0.5', 'Half'], ['1', 'Full'], ['2', 'Supersampled 2×']],
    String(clip.splat.quality ?? 1), (v) => setSetting(() => { clip.splat.quality = +v; }));
  const col = document.createElement('input');
  col.type = 'color';
  col.value = clip.splat.background ?? '#000000';
  col.hidden = !clip.splat.background;
  col.title = 'background colour';
  col.onchange = () => setSetting(() => { clip.splat.background = col.value; });
  selRow('Background', 'transparent lets the layers below show through empty space',
    [['', 'Transparent'], ['solid', 'Solid colour']],
    clip.splat.background ? 'solid' : '',
    (v) => setSetting(() => { clip.splat.background = v ? col.value : null; }), col);

  if (asset?.ready) {
    const info = document.createElement('div');
    info.className = 'insp-hint';
    info.textContent = `${asset.splatCount.toLocaleString()} splats · SH degree ${asset.shDegree}`
      + ' · 🎥 Navigate, then ◆ Key at each point of the move';
    body.appendChild(info);
  }
  inspectorEl.appendChild(sec);
}

/* =====================================================================
 * Shape layers — media clips whose texture is a canvas-drawn vector
 * shape (preset + fill color), redrawn whenever the settings change.
 * Picked from the Add menu, then drawn onto the viewport as a new layer.
 * They stay kind:'media' so transforms, masks, mattes, the gizmo, and
 * the exporter all treat them like any other still.
 * =================================================================== */

const SHAPE_TEX_SIZE = 1024;

// New shapes reuse whatever fill you picked last, across sessions — drawing
// six shapes in one colour shouldn't mean setting it six times. White until
// you've picked anything, because an empty comp is black and the first
// shape you draw should be something you can see.
const SHAPE_COLOR_KEY = 'lowkey-studio.shape-color';
let lastShapeColor = /^#[0-9a-f]{6}$/i.test(localStorage.getItem(SHAPE_COLOR_KEY) ?? '')
  ? localStorage.getItem(SHAPE_COLOR_KEY)
  : '#ffffff';

function setLastShapeColor(hex) {
  lastShapeColor = hex;
  try { localStorage.setItem(SHAPE_COLOR_KEY, hex); } catch {}
}

/* Each preset appends its outline to the current path inside (x,y,w,h). */
const SHAPE_PRESETS = {
  rect: { label: 'Rectangle', icon: '▮', path: (c, x, y, w, h) => c.rect(x, y, w, h) },
  rounded: {
    label: 'Rounded rectangle', icon: '▢',
    path: (c, x, y, w, h) => c.roundRect(x, y, w, h, Math.min(w, h) * 0.14),
  },
  ellipse: {
    label: 'Ellipse', icon: '⬤',
    path: (c, x, y, w, h) => c.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2),
  },
  triangle: {
    label: 'Triangle', icon: '▲',
    path: (c, x, y, w, h) => {
      c.moveTo(x + w / 2, y);
      c.lineTo(x + w, y + h);
      c.lineTo(x, y + h);
      c.closePath();
    },
  },
  diamond: {
    label: 'Diamond', icon: '◆',
    path: (c, x, y, w, h) => {
      c.moveTo(x + w / 2, y);
      c.lineTo(x + w, y + h / 2);
      c.lineTo(x + w / 2, y + h);
      c.lineTo(x, y + h / 2);
      c.closePath();
    },
  },
  star: {
    label: 'Star', icon: '★',
    path: (c, x, y, w, h) => {
      const cx = x + w / 2, cy = y + h / 2;
      for (let i = 0; i < 10; i++) {
        const r = i % 2 === 0 ? 1 : 0.42;
        const a = -Math.PI / 2 + (i * Math.PI) / 5;
        const px = cx + Math.cos(a) * r * (w / 2);
        const py = cy + Math.sin(a) * r * (h / 2);
        if (i === 0) c.moveTo(px, py);
        else c.lineTo(px, py);
      }
      c.closePath();
    },
  },
  heart: {
    label: 'Heart', icon: '♥',
    path: (c, x, y, w, h) => {
      const cx = x + w / 2;
      const top = h * 0.3;
      c.moveTo(cx, y + top);
      c.bezierCurveTo(cx, y, x, y, x, y + top);
      c.bezierCurveTo(x, y + (h + top) / 2, cx, y + (h + top) / 2, cx, y + h);
      c.bezierCurveTo(cx, y + (h + top) / 2, x + w, y + (h + top) / 2, x + w, y + top);
      c.bezierCurveTo(x + w, y, cx, y, cx, y + top);
    },
  },
  arrow: {
    label: 'Arrow', icon: '➜',
    path: (c, x, y, w, h) => {
      c.moveTo(x, y + h * 0.3);
      c.lineTo(x + w * 0.55, y + h * 0.3);
      c.lineTo(x + w * 0.55, y);
      c.lineTo(x + w, y + h * 0.5);
      c.lineTo(x + w * 0.55, y + h);
      c.lineTo(x + w * 0.55, y + h * 0.7);
      c.lineTo(x, y + h * 0.7);
      c.closePath();
    },
  },
};

/** A shape entry: a preset + fill drawn into `rect` of the layer's texture,
 * in UNIT space (0..1, y down) so it survives the layer being rescaled. */
function newShape(presetId, color, rect = { x: 0, y: 0, w: 1, h: 1 }) {
  return { id: uid('shp'), preset: presetId, color, ...rect };
}

/** True for a shape layer — a media clip whose texture we draw ourselves. */
function isShapeClip(clip) {
  return clip?.kind === 'media' && Array.isArray(clip.shapes) && clip.shapes.length > 0;
}

/** Render every shape of a layer into one texture-sized canvas. Later
 * entries paint over earlier ones, so array order IS z-order. */
function drawShapeCanvas(shapes) {
  const s = SHAPE_TEX_SIZE;
  const c = document.createElement('canvas');
  c.width = c.height = s;
  const ctx2d = c.getContext('2d');
  // Tiny inset so the anti-aliased edge isn't clipped by the texture border.
  // Applied per shape (rather than to the texture) now that a shape can sit
  // anywhere in the square — only ones touching the border need it, and 0.4%
  // is imperceptible on the ones that don't.
  const inset = s * 0.004;
  for (const shape of shapes) {
    const x = shape.x * s + inset;
    const y = shape.y * s + inset;
    const w = Math.max(1, shape.w * s - 2 * inset);
    const h = Math.max(1, shape.h * s - 2 * inset);
    ctx2d.fillStyle = shape.color;
    ctx2d.beginPath();
    (SHAPE_PRESETS[shape.preset] ?? SHAPE_PRESETS.rect).path(ctx2d, x, y, w, h);
    ctx2d.fill();
  }
  return c;
}

/** Give `clip` its own shape asset (keyed by clip id) and redraw the
 * texture when the shapes no longer match what's uploaded. */
function ensureShapeAsset(clip) {
  const id = `shape:${clip.id}`;
  clip.assetId = id;
  let asset = assets.get(id);
  if (!asset) {
    const texture = fx.device.createTexture({
      label: `shape layer ${clip.id}`,
      size: [SHAPE_TEX_SIZE, SHAPE_TEX_SIZE],
      format: 'rgba8unorm',
      // RENDER_ATTACHMENT: required by copyExternalImageToTexture's
      // GPU-canvas blit path.
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    asset = {
      id, kind: 'shape', name: '', ready: false,
      w: SHAPE_TEX_SIZE, h: SHAPE_TEX_SIZE, duration: null,
      el: null, texture, view: texture.createView(),
    };
    assets.set(id, asset);
  }
  const key = clip.shapes
    .map((s) => `${s.preset}|${s.color}|${s.x},${s.y},${s.w},${s.h}`).join(';');
  if (asset._shapeKey !== key) {
    asset._shapeKey = key;
    asset.name = clip.shapes.length === 1
      ? (SHAPE_PRESETS[clip.shapes[0].preset]?.label ?? 'Shape')
      : `${clip.shapes.length} shapes`;
    fx.device.queue.copyExternalImageToTexture(
      { source: drawShapeCanvas(clip.shapes) },
      { texture: asset.texture }, [SHAPE_TEX_SIZE, SHAPE_TEX_SIZE]);
  }
  asset.ready = true;
  return asset;
}

/* Duplicated / split / undo-restored shape clips can reference another
 * clip's asset (structuredClone copies assetId) or carry settings that no
 * longer match the uploaded texture — re-key every shape clip to its own
 * asset and redraw stale ones. Cheap: one string compare per shape clip. */
function reconcileShapeAssets() {
  if (!fx?.device) return;
  const live = new Set();
  for (const track of comp.tracks)
    for (const clip of track.clips)
      if (isShapeClip(clip)) { ensureShapeAsset(clip); live.add(clip.assetId); }
  // A shape asset is regenerated from its clip whenever needed, so one whose
  // clip is gone (deleted, or undone away) just frees its texture.
  for (const a of [...assets.values()])
    if (a.kind === 'shape' && !live.has(a.id)) { disposeAsset(a); assets.delete(a.id); }
}

/* -- layer footprint ---------------------------------------------------
 *
 * A shape layer's texture square IS its footprint: the box the gizmo draws
 * and the transform scales. Shape rects are stored in that square's unit
 * space, so after adding or removing a shape the box no longer hugs the
 * content — and a shape drawn outside it would be clipped away entirely.
 *
 * refitShapeLayer shrink-wraps the square onto the union of the shapes and
 * applies the inverse change to the clip transform, which leaves every shape
 * exactly where it was on screen. Both halves of the compensation are affine
 * (one scale, one offset), so they apply cleanly to keyframe values as well
 * as to the static value.
 */

/** Add `d` to a property's value and to every keyframe on it. */
function offsetProp(prop, d) {
  if (!prop || !d) return;
  prop.v += d;
  for (const k of prop.keys ?? []) k.v += d;
}

/** Multiply a property's value and every keyframe on it by `k`. */
function scaleProp(prop, k) {
  if (!prop || k === 1) return;
  prop.v *= k;
  for (const key of prop.keys ?? []) key.v *= k;
}

function refitShapeLayer(clip) {
  const shapes = clip.shapes;
  if (!shapes?.length) return;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of shapes) {
    x0 = Math.min(x0, s.x); y0 = Math.min(y0, s.y);
    x1 = Math.max(x1, s.x + s.w); y1 = Math.max(y1, s.y + s.h);
  }
  const uw = x1 - x0, uh = y1 - y0;
  if (!(uw > 1e-6 && uh > 1e-6)) return;
  // Already shrink-wrapped (the common single-shape case) — don't churn the
  // transform, and don't drift it by floating-point dust.
  const EPS = 1e-6;
  if (Math.abs(x0) < EPS && Math.abs(y0) < EPS &&
      Math.abs(uw - 1) < EPS && Math.abs(uh - 1) < EPS) return;

  for (const s of shapes) {
    s.x = (s.x - x0) / uw;
    s.w /= uw;
    s.y = (s.y - y0) / uh;
    s.h /= uh;
  }

  // The footprint grows by (uw, uh) about its own centre, which also moves;
  // undo both on the transform. Scale is read at the current time, so with an
  // ANIMATED scale the offset is only exact at the playhead — an acceptable
  // corner (the alternative is refusing to refit animated layers at all).
  const t = tCur - clip.start;
  const sx = evalProp(clip.props.scaleX, t) / 100;
  const sy = evalProp(clip.props.scaleY, t) / 100;
  const rot = evalProp(clip.props.rot, t) * Math.PI / 180;
  const dxLocal = ((x0 + x1) / 2 - 0.5) * SHAPE_TEX_SIZE * sx;
  const dyLocal = ((y0 + y1) / 2 - 0.5) * SHAPE_TEX_SIZE * sy;
  offsetProp(clip.props.x, dxLocal * Math.cos(rot) - dyLocal * Math.sin(rot));
  offsetProp(clip.props.y, dxLocal * Math.sin(rot) + dyLocal * Math.cos(rot));
  scaleProp(clip.props.scaleX, uw);
  scaleProp(clip.props.scaleY, uh);
}

/** Where a shape layer's texture square lands in comp pixels, right now.
 * Signed width/height so a mirrored layer (negative scale) inverts too. */
function shapeLayerFrame(clip) {
  const t = tCur - clip.start;
  return {
    cx: evalProp(clip.props.x, t),
    cy: evalProp(clip.props.y, t),
    w: SHAPE_TEX_SIZE * (evalProp(clip.props.scaleX, t) / 100),
    h: SHAPE_TEX_SIZE * (evalProp(clip.props.scaleY, t) / 100),
    rot: evalProp(clip.props.rot, t) * Math.PI / 180,
  };
}

/** Add a shape to an EXISTING layer from a rect drawn in comp pixels. The
 * rect is pulled back through the layer's transform into unit space, then
 * the footprint is refit so a shape dropped outside the layer's current box
 * grows the box instead of falling off the edge of the texture. */
function addShapeToLayer(clip, presetId, { cx, cy, w, h }) {
  const f = shapeLayerFrame(clip);
  if (!f.w || !f.h) { setStatus('layer is scaled to zero — can’t place a shape'); return; }
  const ddx = cx - f.cx, ddy = cy - f.cy;
  const lx = ddx * Math.cos(-f.rot) - ddy * Math.sin(-f.rot);
  const ly = ddx * Math.sin(-f.rot) + ddy * Math.cos(-f.rot);
  const uw = w / Math.abs(f.w), uh = h / Math.abs(f.h);
  const shape = newShape(presetId, lastShapeColor, {
    x: lx / f.w + 0.5 - uw / 2,
    y: ly / f.h + 0.5 - uh / 2,
    w: uw,
    h: uh,
  });
  history.record(comp, () => {
    clip.shapes.push(shape);
    refitShapeLayer(clip);
  });
  ensureShapeAsset(clip);
  timeline.selectClip(clip.id);
  onModelChange({ structural: false });
  setStatus(`added a ${(SHAPE_PRESETS[presetId]?.label ?? 'shape').toLowerCase()} to ${clip.name}`);
}

/* -- draw-to-create interaction --------------------------------------- */

// { preset, label, targetId } armed; + { start, d } once dragging.
// targetId names an existing shape layer to append to; null = new layer.
let shapeDraw = null;
const shapeRect = document.createElement('div');
shapeRect.id = 'shape-draw-rect';
shapeRect.hidden = true;
$('canvas-inner').appendChild(shapeRect);

function armShapeDraw(presetId, targetId = null) {
  stopMaskEdit();
  const label = SHAPE_PRESETS[presetId]?.label ?? 'shape';
  shapeDraw = { preset: presetId, label, targetId };
  viewer.classList.add('shape-drawing');
  // The gizmo would sit under the pointer while drawing; gizmoTarget() bows
  // out for as long as a draw is armed, so just refresh it.
  updateGizmo();
  const where = targetId
    ? `onto ${findClip(comp, targetId)?.clip.name ?? 'the layer'}`
    : 'as a new layer';
  setStatus(`drag on the preview to draw a ${label.toLowerCase()} ${where} (Shift = square, click = default size) — Esc cancels`);
}

function cancelShapeDraw() {
  if (!shapeDraw) return;
  shapeDraw = null;
  shapeRect.hidden = true;
  viewer.classList.remove('shape-drawing');
  window.removeEventListener('pointermove', shapeDrawMove);
  updateGizmo();   // the selected layer gets its handles back
}

function shapeDragRect(e) {
  let [sx, sy] = shapeDraw.start;
  let ex = e.clientX, ey = e.clientY;
  if (e.shiftKey) {
    const dx = ex - sx, dy = ey - sy;
    const m = Math.max(Math.abs(dx), Math.abs(dy));
    ex = sx + Math.sign(dx || 1) * m;
    ey = sy + Math.sign(dy || 1) * m;
  }
  return { left: Math.min(sx, ex), top: Math.min(sy, ey), w: Math.abs(ex - sx), h: Math.abs(ey - sy) };
}

// Capture phase so an armed draw wins over viewport selection/deselection.
viewer.addEventListener('pointerdown', (e) => {
  if (!shapeDraw || maskEdit || e.button !== 0) return;
  e.preventDefault();
  e.stopPropagation();
  shapeDraw.start = [e.clientX, e.clientY];
  shapeDraw.d = canvasDisplayRect();
  window.addEventListener('pointermove', shapeDrawMove);
  window.addEventListener('pointerup', shapeDrawUp, { once: true });
}, { capture: true });

function shapeDrawMove(e) {
  if (!shapeDraw?.start) return;
  const r = shapeDragRect(e);
  const innerR = $('canvas-inner').getBoundingClientRect();
  shapeRect.style.left = `${r.left - innerR.left}px`;
  shapeRect.style.top = `${r.top - innerR.top}px`;
  shapeRect.style.width = `${r.w}px`;
  shapeRect.style.height = `${r.h}px`;
  shapeRect.hidden = false;
}

function shapeDrawUp(e) {
  const g = shapeDraw;
  if (!g?.start) { cancelShapeDraw(); return; }
  const r = shapeDragRect(e);
  const d = g.d;
  let w = r.w / d.s, h = r.h / d.s;
  let cx = (r.left + r.w / 2 - d.left) / d.s;
  let cy = (r.top + r.h / 2 - d.top) / d.s;
  if (w < 4 || h < 4) {
    // A plain click drops a default-sized shape at the point.
    w = h = Math.min(comp.width, comp.height) * 0.35;
    cx = (e.clientX - d.left) / d.s;
    cy = (e.clientY - d.top) / d.s;
  }
  const preset = g.preset;
  const target = g.targetId ? findClip(comp, g.targetId)?.clip : null;
  cancelShapeDraw();
  if (target && isShapeClip(target)) addShapeToLayer(target, preset, { cx, cy, w, h });
  else createShapeClip(preset, cx, cy, w, h);
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && shapeDraw) {
    cancelShapeDraw();
    setStatus('shape cancelled');
  }
});

/** New shape clip on a new top track, sized/positioned from the drawn
 * rect (comp px). Spans the whole timeline like an imported image. */
function createShapeClip(presetId, cx, cy, w, h) {
  const props = {};
  for (const [key, , def] of MEDIA_PROPS) props[key] = newProp(def(comp));
  const clip = {
    id: uid('clip'),
    kind: 'media',
    name: SHAPE_PRESETS[presetId]?.label ?? 'Shape',
    assetId: null,
    start: 0,
    dur: Math.max(1 / comp.fps, comp.dur),
    in: 0,
    // One shape filling the layer's texture square; more can be drawn into
    // the same layer later, each with its own rect (see addShapeToLayer).
    shapes: [newShape(presetId, lastShapeColor)],
    props,
    effects: [],
    mask: null,
  };
  clip.props.x.v = Math.round(cx);
  clip.props.y.v = Math.round(cy);
  clip.props.scaleX.v = Math.round((w / SHAPE_TEX_SIZE) * 10000) / 100;
  clip.props.scaleY.v = Math.round((h / SHAPE_TEX_SIZE) * 10000) / 100;
  ensureShapeAsset(clip);
  history.record(comp, () => {
    const track = newTrack(clip.name);
    track.clips.push(clip);
    comp.tracks.unshift(track);
    ensureDur(comp);
  });
  timeline.selectClip(clip.id);
  onModelChange({ structural: true });
  setStatus(`added ${clip.name.toLowerCase()} — + Shape in the inspector adds more to this layer`);
}

/* -- inspector section -------------------------------------------------
 * One row per shape (they stack in array order, last on top) plus the
 * + Shape button that arms a draw onto THIS layer. */

function renderShapeSection(clip) {
  const add = secBtn('＋ Shape', 'draw another shape into this layer', () => {
    collapsedSections.delete('shape');
    openShapePicker(add, (pid) => armShapeDraw(pid, clip.id));
  });
  const { sec, body, collapsed } = inspSection('shape', 'Shapes', {
    count: clip.shapes.length,
    actions: [add],
  });
  if (collapsed) { inspectorEl.appendChild(sec); return; }
  const box = body;

  clip.shapes.forEach((shape, i) => {
    const row = document.createElement('div');
    row.className = 'shape-row';

    const sel = document.createElement('select');
    sel.title = 'shape preset';
    for (const [pid, p] of Object.entries(SHAPE_PRESETS)) {
      const o = document.createElement('option');
      o.value = pid;
      o.textContent = `${p.icon} ${p.label}`;
      sel.appendChild(o);
    }
    sel.value = shape.preset;
    sel.onchange = () => {
      history.record(comp, () => {
        const old = SHAPE_PRESETS[shape.preset]?.label;
        shape.preset = sel.value;
        // Auto-rename a single-shape layer, and only if the user hasn't.
        if (clip.shapes.length === 1 && clip.name === old)
          clip.name = SHAPE_PRESETS[sel.value]?.label ?? clip.name;
      });
      ensureShapeAsset(clip);
      onModelChange({ structural: false });
    };

    const colLabel = document.createElement('label');
    colLabel.className = 'shape-color';
    const col = document.createElement('input');
    col.type = 'color';
    col.value = shape.color;
    col.title = 'fill color';
    let editing = false;   // one undo step per picker session
    col.oninput = () => {
      if (!editing) { history.begin(comp); editing = true; }
      shape.color = col.value;
      lastShapeColor = col.value;   // live; persisted once the picker commits
      ensureShapeAsset(clip);
    };
    col.onchange = () => {
      if (editing) { history.commit(comp); editing = false; }
      setLastShapeColor(col.value);
      scheduleSave();
    };
    colLabel.append(col, 'fill');
    row.append(sel, colLabel);

    // Draw order only matters once shapes can overlap.
    if (clip.shapes.length > 1) {
      const move = (dir) => {
        const b = document.createElement('button');
        b.className = 'tl-mini';
        b.textContent = dir < 0 ? '▲' : '▼';
        b.title = dir < 0 ? 'move down the stack' : 'move up the stack';
        b.disabled = i + dir < 0 || i + dir >= clip.shapes.length;
        b.onclick = () => {
          history.record(comp, () => {
            const [s] = clip.shapes.splice(i, 1);
            clip.shapes.splice(i + dir, 0, s);
          });
          ensureShapeAsset(clip);
          onModelChange({ structural: false });
        };
        return b;
      };
      const del = document.createElement('button');
      del.className = 'tl-mini';
      del.textContent = '✕';
      del.title = 'remove this shape';
      del.onclick = () => {
        history.record(comp, () => {
          clip.shapes.splice(i, 1);
          refitShapeLayer(clip);
        });
        ensureShapeAsset(clip);
        onModelChange({ structural: false });
      };
      row.append(move(-1), move(1), del);
    }

    box.appendChild(row);
  });

  inspectorEl.appendChild(sec);
}

/** Where to hang a popover: an element's box, or a bare {x, y} click point
 * when the menu came from a right-click and there's nothing to anchor to. */
function anchorRect(anchor) {
  if (anchor instanceof Element) return anchor.getBoundingClientRect();
  return { left: anchor.x, right: anchor.x, top: anchor.y, bottom: anchor.y, width: 0, height: 0 };
}

/**
 * Position an already-attached popup against its anchor and keep it on
 * screen. `prefer: 'above'` for anything hung off the ＋ Layer button —
 * it sits at the bottom of the window, so a list opening downwards runs
 * straight off the edge with its tail unreachable.
 */
function placePopup(el, anchor, { prefer = 'below', gap = 4 } = {}) {
  const r = anchorRect(anchor);
  const box = el.getBoundingClientRect();
  const below = r.bottom + gap;
  const above = r.top - box.height - gap;
  const fitsBelow = below + box.height <= innerHeight - 6;
  const fitsAbove = above >= 6;
  let top = prefer === 'above'
    ? (fitsAbove || !fitsBelow ? above : below)
    : (fitsBelow || !fitsAbove ? below : above);
  top = clamp(top, 6, Math.max(6, innerHeight - box.height - 6));
  el.style.top = `${top}px`;
  el.style.left = `${clamp(r.left, 6, Math.max(6, innerWidth - box.width - 6))}px`;
}

/** Small popover listing the shape presets. Used by + Shape (adds to a
 * layer) and by + Layer (starts a new one). */
function openShapePicker(anchor, onPick, { prefer = 'below' } = {}) {
  document.querySelector('.shape-picker')?.remove();
  const pop = document.createElement('div');
  pop.className = 'shape-picker menu-pop';
  const list = document.createElement('div');
  list.className = 'add-layer-list open';
  pop.appendChild(list);

  const close = () => { pop.remove(); document.removeEventListener('pointerdown', onDown, true); };
  for (const [pid, p] of Object.entries(SHAPE_PRESETS)) {
    const it = document.createElement('div');
    it.className = 'menu-item shape-item';
    // The icon is the preset's own geometry, drawn by the same path
    // function that builds the layer — no glyph can misrepresent it.
    it.appendChild(shapeIconCanvas(p.path));
    const span = document.createElement('span');
    span.textContent = p.label;
    it.appendChild(span);
    it.onclick = () => { close(); onPick(pid); };
    list.appendChild(it);
  }
  const onDown = (e) => { if (!pop.contains(e.target) && e.target !== anchor) close(); };
  document.addEventListener('pointerdown', onDown, true);

  document.body.appendChild(pop);   // attach first: placement needs a size
  placePopup(pop, anchor, { prefer });
}

/* =====================================================================
 * Overlay textures (stamp images + rendered titles)
 * =================================================================== */

const STAMP_PRESET_PATH = 'shaders/overlay/stamp/stamp.slangp';
const DEFAULT_TITLE = { text: 'TITLE', font: 'Arial', sizePx: 96, color: '#ffffff', outline: true };

function renderTitleCanvas({ text, font, sizePx, color, outline }) {
  const pad = Math.ceil(sizePx * 0.4);
  const c = document.createElement('canvas');
  let ctx = c.getContext('2d');
  ctx.font = `bold ${sizePx}px ${font}`;
  const w = Math.ceil(ctx.measureText(text || ' ').width);
  c.width = Math.max(2, w + pad * 2);
  c.height = Math.ceil(sizePx * 1.35) + pad;
  ctx = c.getContext('2d');
  ctx.font = `bold ${sizePx}px ${font}`;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  if (outline) {
    ctx.lineWidth = Math.max(2, sizePx * 0.09);
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(0,0,0,0.9)';
    ctx.strokeText(text, c.width / 2, c.height / 2);
  }
  ctx.fillStyle = color;
  ctx.fillText(text, c.width / 2, c.height / 2);
  return c;
}

function applyOverlaySource(clip, effect, texName, source, descriptor) {
  const spec = specFor(clip, effect);
  (spec.textureOverrides ??= {})[texName] = source;
  (effect.overlay ??= {})[texName] = descriptor;
  markChainDirty(clip.id);
  scheduleSave();
}

const stampFileInput = $('stamp-file-input');
let stampPickTarget = null;   // { clipId, effectId, texName }

stampFileInput.addEventListener('change', async () => {
  const f = stampFileInput.files[0];
  const target = stampPickTarget;
  stampFileInput.value = '';
  stampPickTarget = null;
  if (!f || !target) return;
  const hit = findClip(comp, target.clipId);
  const effect = hit && findEffect(hit.clip, target.effectId);
  if (!effect) return;
  const bmp = await createImageBitmap(f);
  const c = document.createElement('canvas');
  c.width = bmp.width;
  c.height = bmp.height;
  c.getContext('2d').drawImage(bmp, 0, 0);
  const dataURL = c.toDataURL('image/png');
  applyOverlaySource(hit.clip, effect, target.texName, bmp,
    { kind: 'image', dataURL: dataURL.length > 2_000_000 ? null : dataURL });
  renderInspector();
  setStatus(`${target.texName} texture replaced with ${f.name}`);
});

/* =====================================================================
 * Add-effect menu (search + folders) → fx clips
 * =================================================================== */

const openFolders = new Set();

function closeAddMenu() {
  addLayerList.classList.remove('open');
  addLayerSearch.value = '';
}

function openAddMenu() {
  addLayerList.classList.add('open');
  rebuildAddMenu();
}

addLayerSearch.addEventListener('focus', openAddMenu);

document.addEventListener('pointerdown', (e) => {
  if (addLayerList.classList.contains('open') && !$('add-section').contains(e.target)) closeAddMenu();
});

document.addEventListener('keydown', (e) => {
  if (e.key !== '/' || e.target.matches?.('input, textarea')) return;
  e.preventDefault();
  addLayerSearch.focus();
});

addLayerSearch.addEventListener('input', () => {
  addLayerList.classList.add('open');
  rebuildAddMenu();
});
addLayerSearch.addEventListener('keydown', (e) => {
  e.stopPropagation();
  if (e.key === 'Escape') { closeAddMenu(); addLayerSearch.blur(); }
  else if (e.key === 'Enter') addLayerList.querySelector('.menu-item')?.click();
});

function categoryLabel(id) {
  return (manifest.categories ?? []).find((c) => c.id === id)?.label ?? id;
}

/**
 * Fill `list` with the searchable effect catalogue. Shared by the toolbar's
 * ＋ box and the inspector's + Effect picker — both of which append to a
 * clip's stack; only the target differs (the focused layer vs. the row's own
 * clip). Layers themselves are made with + Layer, so nothing here creates
 * one.
 *
 * Visual and audio effects live in one list but never blur together: each
 * kind sits under its own banner, and a clip that can only take one of them
 * is never offered the other.
 *
 * @param {object} opts {query, onPick, folders:Set, rerender, header:string,
 *                       visual:boolean, audio:boolean}
 */
function renderChoiceList(list, {
  query, onPick, folders, rerender, header = null, visual = true, audio = false,
}) {
  const q = query.trim().toLowerCase();
  list.replaceChildren();
  const savedList = Object.keys(loadSaved()).sort();
  const both = visual && audio;

  if (header) {
    const h = document.createElement('div');
    h.className = 'menu-target';
    h.textContent = header;
    list.appendChild(h);
  }

  /* Only worth banners when the list actually holds both kinds. */
  const group = (label, kind) => {
    if (!both) return;
    const g = document.createElement('div');
    g.className = `menu-group ${kind}`;
    g.textContent = label;
    list.appendChild(g);
  };

  const addItem = (label, choice, note = null) => {
    const it = document.createElement('div');
    it.className = 'menu-item';
    const span = document.createElement('span');
    span.textContent = label;
    it.appendChild(span);
    if (note) {
      const n = document.createElement('span');
      n.className = 'note';
      n.textContent = note;
      it.appendChild(n);
    }
    it.addEventListener('click', () => onPick(choice));
    list.appendChild(it);
  };

  // The note is a short group word, never the effect's full hint: a long
  // note is nowrap and would eat the name it's supposed to annotate.
  const addAudioItem = (def) =>
    addItem(`♪ ${def.label}`, `__audio__:${def.id}`, def.group);

  if (q) {
    if (visual) {
      group('Visual effects', 'visual');
      if ('custom shader write your own'.includes(q))
        addItem('✎ custom shader', '__custom__');
      if ('text title caption overlay'.includes(q))
        addItem('T text / title', '__title__');
      for (const name of savedList)
        if (name.toLowerCase().includes(q))
          addItem(`🗎 ${name}`, `__saved__:${name}`, 'saved');
      for (const eff of manifest.effects) {
        const cat = categoryLabel(eff.category);
        if (eff.name.toLowerCase().includes(q) || cat.toLowerCase().includes(q))
          addItem(eff.name, eff.path, cat);
      }
    }
    if (audio) {
      group('Audio effects', 'audio');
      for (const def of AUDIO_EFFECTS)
        if (def.label.toLowerCase().includes(q) || def.id.includes(q)
          || (def.hint ?? '').toLowerCase().includes(q) || 'audio sound'.includes(q))
          addAudioItem(def);
    }
    if (!list.querySelector('.menu-item')) {
      list.replaceChildren();
      const none = document.createElement('div');
      none.className = 'menu-empty';
      none.textContent = 'no matches';
      list.appendChild(none);
    }
    return;
  }

  if (audio && !visual) {
    for (const def of AUDIO_EFFECTS) addAudioItem(def);
    return;
  }

  group('Visual effects', 'visual');
  addItem('✎ custom shader (write your own)', '__custom__');
  addItem('T text / title', '__title__');

  const folder = (id, label, children) => {
    if (!children.length) return;
    const open = folders.has(id);
    const head = document.createElement('div');
    head.className = 'menu-folder';
    const title = document.createElement('span');
    title.textContent = `${open ? '▾' : '▸'} ${label}`;
    const count = document.createElement('span');
    count.className = 'note';
    count.textContent = String(children.length);
    head.append(title, count);
    head.addEventListener('click', () => {
      if (open) folders.delete(id);
      else folders.add(id);
      rerender();
    });
    list.appendChild(head);
    if (open) for (const c of children) addItem(c.label, c.choice, c.note);
  };

  folder('saved', 'Saved shaders',
    savedList.map((name) => ({ label: `🗎 ${name}`, choice: `__saved__:${name}` })));
  for (const cat of manifest.categories ?? [])
    folder(cat.id, cat.label,
      manifest.effects
        .filter((e) => e.category === cat.id)
        .map((e) => ({ label: e.name, choice: e.path })));

  if (!audio) return;
  // Flat, not foldered: there are a handful of these and they're the ones
  // you reach for by name.
  group('Audio effects', 'audio');
  for (const def of AUDIO_EFFECTS) addAudioItem(def);
}

/* What a clip's stack can hold. An adjustment layer processes the picture
 * below it and has no sound of its own; an audio clip is the mirror image;
 * a video clip is the only thing that takes both. */
function clipTakesVisualFx(clip) {
  return clip?.kind === 'fx' || clip?.kind === 'media';
}

function clipTakesAudioFx(clip) {
  if (clip?.kind === 'audio') return true;
  if (clip?.kind !== 'media' || isShapeClip(clip)) return false;
  const asset = assets.get(clip.assetId);
  // Only a still is definitely silent. An asset that's missing or still
  // loading counts as "might have sound" — hiding the section there would
  // leave a video clip with no way to reach its own audio.
  return !asset || asset.kind === 'video' || asset.kind === 'audio';
}

/* The panel adds to the layer the inspector is focused on. Shapes are not
 * in this list — they are layers, not effects, and live on + Layer (new
 * layer) and the inspector's + Shape (another shape on this one). */
function rebuildAddMenu() {
  const target = timeline?.selectedClip ?? null;
  renderChoiceList(addLayerList, {
    query: addLayerSearch.value,
    folders: openFolders,
    rerender: rebuildAddMenu,
    visual: !target || clipTakesVisualFx(target),
    audio: !!target && clipTakesAudioFx(target),
    header: target
      ? `adding to ${target.name}`
      : 'no layer yet — this will create an adjustment layer',
    onPick: (choice) => { closeAddMenu(); addEffectToFocusedLayer(choice); },
  });
}

/** Append the chosen effect to the focused layer. With nothing to add to
 * (an empty comp) fall back to the old behaviour and make the layer. */
function addEffectToFocusedLayer(choice) {
  const clip = ensureFocusedLayer();
  if (clip) addEffectToClip(clip, choice);
  else addFxLayer(choice);
}

/** Keep the effect box's placeholder honest about where a pick will land. */
function syncAddPlaceholder() {
  if (!addLayerSearch) return;
  const target = timeline?.selectedClip;
  addLayerSearch.placeholder = target
    ? `Add an effect to ${target.name}`
    : 'Add an effect — search or browse';
}

/* ---- + Layer -------------------------------------------------------- */

/** The new-layer menu. Opened by the timeline's ＋ Layer button and by
 * right-clicking empty timeline or preview space, so `anchor` is either
 * that button or a bare {x, y} pointer position. It lives here rather
 * than in the timeline because only the app knows what a layer can be. */
function showAddLayerMenu(anchor) {
  const r = anchorRect(anchor);
  // Opened from the ＋ Layer button, both this menu and the shape list it
  // leads to open UPWARDS: the button sits on the bottom edge of the
  // window, so a downward list has its tail off screen.
  const fromButton = anchor instanceof Element;
  showMenu(r.left, fromButton ? r.top - 4 : r.bottom + 4, [
    {
      icon: LAYER_ICONS.fx,
      label: 'Adjustment layer',
      action: () => addFxLayer(null),
    },
    {
      icon: LAYER_ICONS.shape,
      label: 'Shape layer…',
      action: () => openShapePicker(anchor, (pid) => armShapeDraw(pid),
        { prefer: fromButton ? 'above' : 'below' }),
    },
    {
      icon: LAYER_ICONS.text,
      label: 'Text / title layer',
      action: () => addFxLayer('__title__'),
    },
    {
      icon: LAYER_ICONS.splat,
      label: '3D scene from video / photos…',
      action: () => openSplatCaptureDialog(),
    },
    '-',
    {
      icon: LAYER_ICONS.import,
      label: 'Import media…',
      action: () => $('file-input').click(),
    },
  ], { above: fromButton });
}

// Right-clicking the preview outside any layer adds one too. The gizmo
// stops propagation for its own menu, so this only sees empty space.
$('preview-wrap').addEventListener('contextmenu', (e) => {
  if (e.target.closest('#view-controls')) return;
  e.preventDefault();
  showAddLayerMenu({ x: e.clientX, y: e.clientY });
});

/* ---- + Effect picker (append to the selected clip's stack) ---------- */

const pickerFolders = new Set();

function openEffectPicker(clip, anchor, { visual = null, audio = null } = {}) {
  const wantVisual = visual ?? clipTakesVisualFx(clip);
  const wantAudio = audio ?? clipTakesAudioFx(clip);
  document.querySelector('.fx-picker')?.remove();
  const pop = document.createElement('div');
  pop.className = 'fx-picker menu-pop';
  const search = document.createElement('input');
  search.type = 'search';
  search.placeholder = wantAudio && !wantVisual ? 'search audio effects…' : 'search effects…';
  search.className = 'fx-picker-search';
  const list = document.createElement('div');
  list.className = 'add-layer-list open';
  pop.append(search, list);

  const close = () => { pop.remove(); document.removeEventListener('pointerdown', onDown, true); };
  const draw = () => renderChoiceList(list, {
    query: search.value,
    folders: pickerFolders,
    rerender: draw,
    visual: wantVisual,
    audio: wantAudio,
    onPick: (choice) => { close(); addEffectToClip(clip, choice); },
  });
  search.addEventListener('input', draw);
  search.addEventListener('keydown', (e) => {
    e.stopPropagation();
    if (e.key === 'Escape') close();
    else if (e.key === 'Enter') list.querySelector('.menu-item')?.click();
  });
  const onDown = (e) => { if (!pop.contains(e.target) && e.target !== anchor) close(); };
  document.addEventListener('pointerdown', onDown, true);

  document.body.appendChild(pop);
  draw();
  // Draw first — the list's height decides whether it fits below.
  placePopup(pop, anchor);
  search.focus();
}

/* ---- per-effect user defaults ----------------------------------------
 * "Save as default" (an effect's ⋯ menu) stores its parameter values at
 * the playhead, keyed by what the effect IS — preset path, audio effect id,
 * or a saved custom shader's name — so the next copy of that effect starts
 * from them. Only new effects, "reset to defaults" and the clip reset read
 * them: effects already in a project keep their own values. Values only —
 * keyframes and drivers belong to the clip they were made on. Stored per
 * origin, so the browser and the desktop app keep their own sets. */
const EFFECT_DEFAULTS_KEY = 'lowkey-studio.effect-defaults';

function loadEffectDefaults() {
  try { return JSON.parse(localStorage.getItem(EFFECT_DEFAULTS_KEY)) ?? {}; }
  catch { return {}; }
}

/** What an effect is, for defaults; null when it has no stable identity (an
 * unsaved custom shader). */
function effectDefaultsKey(effect) {
  if (isAudioEffect(effect)) return effect.audioId ? `audio:${effect.audioId}` : null;
  if (effect.fxKind === 'custom') return effect.savedName ? `custom:${effect.savedName}` : null;
  return effect.path ? `preset:${effect.path}` : null;
}

function userDefaultsFor(effect) {
  const key = effectDefaultsKey(effect);
  return key ? loadEffectDefaults()[key] ?? null : null;
}

/** Fresh params for an effect: its saved defaults as static values ({}
 * when none — params are then created on touch from the shader's own). */
function defaultParams(effect) {
  const out = {};
  for (const [name, v] of Object.entries(userDefaultsFor(effect) ?? {}))
    if (Number.isFinite(v)) out[name] = newProp(v);
  return out;
}

function saveEffectDefaults(clip, effect) {
  const key = effectDefaultsKey(effect);
  if (!key) return;
  const defs = effectPropDefs(clip, effect);
  if (!defs.length) { setStatus('parameters are still loading — try again in a moment'); return; }
  const values = {};
  for (const def of defs) values[parsePropKey(def.key).name] = valueAt(clip, def.key);
  try {
    const all = loadEffectDefaults();
    all[key] = values;
    localStorage.setItem(EFFECT_DEFAULTS_KEY, JSON.stringify(all));
  } catch (e) {
    setStatus(`could not save defaults — ${e?.message ?? e}`);
    return;
  }
  renderInspector();
  setStatus(`saved as default — new ${effect.name} effects start with these values`);
}

function clearEffectDefaults(effect) {
  const key = effectDefaultsKey(effect);
  const all = loadEffectDefaults();
  if (!key || !all[key]) return;
  delete all[key];
  try { localStorage.setItem(EFFECT_DEFAULTS_KEY, JSON.stringify(all)); } catch {}
  renderInspector();
  setStatus(`cleared saved defaults — new ${effect.name} effects start from the built-in values`);
}

/** Every parameter back to the saved defaults (or the built-in ones). */
function resetEffectToDefaults(clip, effect) {
  history.record(comp, () => { effect.params = defaultParams(effect); });
  onModelChange({ structural: false });
  setStatus(`reset ${effect.name} to its ${userDefaultsFor(effect) ? 'saved' : 'built-in'} defaults`);
}

function effectDefaultsMenu(clip, effect, anchor) {
  const key = effectDefaultsKey(effect);
  const saved = userDefaultsFor(effect);
  const r = anchor.getBoundingClientRect();
  showMenu(r.left, r.bottom + 4, [
    {
      label: 'Save current values as default',
      detail: key
        ? `New ${effect.name} effects will start with the values at the playhead. Keyframes and drivers stay with this clip.`
        : 'Save this custom shader first — defaults are stored under its saved name.',
      disabled: !key,
      action: () => saveEffectDefaults(clip, effect),
    },
    {
      label: 'Reset to defaults',
      detail: saved
        ? 'Set every parameter back to your saved defaults.'
        : 'Set every parameter back to the effect’s built-in defaults.',
      action: () => resetEffectToDefaults(clip, effect),
    },
    {
      label: 'Clear saved defaults',
      detail: 'New copies start from the built-in defaults again. Effects already in your projects keep their values.',
      disabled: !saved,
      danger: true,
      action: () => clearEffectDefaults(effect),
    },
  ]);
}

/** Resolve a menu choice to an effect spec (null for non-effect choices). */
function effectSpecForChoice(choice) {
  if (choice.startsWith('__audio__:')) {
    const def = audioEffectDef(choice.slice('__audio__:'.length));
    return def ? { spec: { fxKind: 'audio', audioId: def.id, label: def.label } } : null;
  }
  if (choice === '__custom__')
    return { spec: { fxKind: 'custom', source: CUSTOM_BOILERPLATE, label: 'custom shader' } };
  if (choice === '__title__')
    return { spec: { fxKind: 'preset', path: STAMP_PRESET_PATH, label: 'title' }, title: true };
  if (choice.startsWith('__saved__:')) {
    const name = choice.slice('__saved__:'.length);
    const saved = loadSaved()[name];
    if (!saved) return null;
    return { spec: { fxKind: 'custom', source: saved.source, label: name, savedName: name } };
  }
  return { spec: { fxKind: 'preset', path: choice, label: choice.split('/').pop().replace(/\.slangp$/, '') } };
}

/** Append an effect to an existing clip's stack. */
async function addEffectToClip(clip, choice) {
  const resolved = choice && fx && effectSpecForChoice(choice);
  if (!resolved) return;
  const effect = newEffect(resolved.spec);
  effect.params = defaultParams(effect);   // the user's saved starting point, if any
  if (resolved.title) effect.overlay = { Stamp: { kind: 'text', state: { ...DEFAULT_TITLE } } };
  history.record(comp, () => { (clip.effects ??= []).push(effect); });
  if (resolved.title) pickedTitle = effect.id;
  openEffects.add(effect.id);
  onModelChange({ structural: true });
  if (isAudioEffect(effect)) {
    // Nothing to compile — the graph rebuilds on the next frame that
    // plays this clip.
    setStatus(`added ${effect.name} to ${clip.name}`);
    return;
  }
  setStatus(`added ${effect.name} to ${clip.name} — compiling…`);
  try {
    await ensureParamMeta(clip, effect);
    setStatus(`${effect.name} ready`);
  } catch {
    setStatus(`${effect.name} failed to compile — see inspector`);
  }
}

/** New adjustment layer on a new top track. With `choice` it starts with
 * that effect; without one it's an empty layer ready for the effect panel. */
async function addFxLayer(choice) {
  if (!fx) return;
  const resolved = choice ? effectSpecForChoice(choice) : null;
  if (choice && !resolved) return;
  if (resolved?.spec.fxKind === 'audio') {
    // An adjustment layer has no sound to process.
    setStatus('audio effects go on a clip that has audio — select one first');
    return;
  }

  // New adjustment layers cover the whole timeline; trim them when needed.
  const clip = newFxClip(resolved?.spec ?? null, 0, Math.max(1 / comp.fps, comp.dur));
  const effect = clip.effects[0] ?? null;
  if (effect) effect.params = defaultParams(effect);
  if (resolved?.title) effect.overlay = { Stamp: { kind: 'text', state: { ...DEFAULT_TITLE } } };

  history.record(comp, () => {
    const track = newTrack(clip.name);
    track.clips.push(clip);
    comp.tracks.unshift(track);
    ensureDur(comp);
  });
  timeline.selectClip(clip.id);
  timeline.expanded.add(clip.id);
  onModelChange({ structural: true });
  if (!effect) {
    setStatus(`added ${clip.name} — pick an effect above to fill it`);
    addLayerSearch.focus();
    return;
  }
  openEffects.add(effect.id);
  setStatus(`added ${clip.name} — compiling…`);
  const t0 = performance.now();
  try {
    await ensureParamMeta(clip, effect);
    setStatus(`${clip.name} ready in ${Math.round(performance.now() - t0)} ms`);
  } catch (e) {
    setStatus(`${clip.name} failed to compile — see inspector`);
  }
}

/* =====================================================================
 * Custom shader compile
 * =================================================================== */

const editorDrafts = new Map();   // effectId -> unsaved editor text

async function compileCustomEffect(clip, effect, source) {
  history.record(comp, () => { effect.source = source; });
  const spec = specFor(clip, effect);
  virtualFiles.set(spec.dir + 'custom.slang', source);
  fx.invalidateModules(spec.dir);
  paramMetaCache.delete(effect.id);
  markChainDirty(clip.id);
  setStatus('compiling custom shader…');
  const t0 = performance.now();
  try {
    await ensureParamMeta(clip, effect);
    await syncFxChain(tCur);
    const err = fxSpecs.get(effect.id)?.error;
    setStatus(err ? 'custom shader failed — see inspector'
                  : `custom shader compiled in ${Math.round(performance.now() - t0)} ms`);
  } catch {
    setStatus('custom shader failed to compile — see inspector');
  }
  scheduleSave();
  timeline.render();
  renderInspector();
}

/* =====================================================================
 * Inspector — the right panel for the selected clip.
 * =================================================================== */

const inspLive = [];      // [{clip, key, slider, num, scale}] animated bindings
const inspWidgets = [];   // [{redraw, live}] curve widgets on this render

function updateInspectorLive() {
  for (const b of inspLive) {
    if (document.activeElement === b.num || b.dragging) continue;
    const v = valueAt(b.clip, b.key);
    b.slider.value = String(b.scale ? b.scale.toPos(v) : v);
    b.num.value = fmtVal(v);
  }
  // A response curve tracks its parameters, so an animated filter sweep
  // draws itself moving. Static ones are left alone.
  for (const w of inspWidgets) if (w.live) w.redraw();
  // The time-remap header reads the curve's speed at the playhead.
  if (timeRemapHint?.el.isConnected) timeRemapHint.el.textContent = timeRemapHintText(timeRemapHint.clip);
}

/** Redraw every curve widget now (a slider moved under one). */
function refreshInspWidgets() {
  for (const w of inspWidgets) w.redraw();
}

const fmtVal = (v) => (+v).toFixed(3).replace(/\.?0+$/, '') || '0';

/* The inspector always has a layer in focus: it's the target for the effect
 * panel, so "nothing selected" would leave picks with nowhere to go. When a
 * selection would be empty we fall back to the topmost layer that's live at
 * the playhead (else simply the topmost), which is what the eye is on.
 *
 * Modal viewport interactions are the exception — a shape draw deliberately
 * hands the pointer to the canvas, and re-selecting under it would put the
 * gizmo back in the way.
 *
 * @returns {object|null} the focused clip, or null when the comp is empty.
 */
function ensureFocusedLayer() {
  if (!timeline) return null;
  const current = timeline.selectedClip;
  if (current || shapeDraw || maskEdit) return current;

  let fallback = null;
  for (const track of comp.tracks) {
    if (track.hidden) continue;
    for (const clip of track.clips) {
      fallback ??= clip;
      if (tCur >= clip.start && tCur < clipEnd(clip)) {
        timeline.selectClip(clip.id, { quiet: true });
        focusIsFallback = true;
        return clip;
      }
    }
  }
  if (fallback) { timeline.selectClip(fallback.id, { quiet: true }); focusIsFallback = true; }
  return fallback;
}

/* Rebuilding drops the scroll offset along with the old nodes, which snaps
 * the controls the user was working in out of sight — a long effect stack is
 * mostly below the fold. Value edits don't come through here at all any more
 * (see onModelChange), but adding an effect or twirling one open still does,
 * so the offset carries across while the same layer stays in focus; a
 * different layer is a new panel and starts at the top. */
let inspScrollClipId = null;

function renderInspector() {
  if (!timeline) return;
  // The sidebar's other mode: every refresh the inspector gets (selection,
  // edits, undo) refreshes the colour panel instead while it is showing.
  if (sidebarMode === 'color') { renderColorPanel(); return; }
  inspLive.length = 0;
  inspWidgets.length = 0;
  inspRows.clear();
  const clip = ensureFocusedLayer();
  syncAddPlaceholder();
  const keepScroll = clip && clip.id === inspScrollClipId ? inspectorEl.scrollTop : 0;
  inspScrollClipId = clip?.id ?? null;
  inspectorEl.replaceChildren();

  if (!clip) {
    const div = document.createElement('div');
    div.className = 'insp-empty';
    div.innerHTML = `
      <p>Nothing to edit yet — add a layer.</p>
      <p class="hint">· <b>＋ Layer</b> at the top of the timeline makes an adjustment
      layer for effects, a shape you draw straight onto the preview, or a title<br>
      · right-click empty timeline or preview space for the same menu<br>
      · <b>Import media…</b> or drop files to create media clips<br>
      · the <b>＋ search box</b> adds effects to the layer in focus<br>
      · ▸ on a clip twirls out its keyframable properties<br>
      · <b>⏱</b> starts animating a property; change its value at another
      time to add keyframes; right-click a ◆ for easing<br>
      · Ctrl+wheel zooms the timeline down to single frames<br>
      · wheel over the preview zooms the viewport; drag the space around
      the frame (or middle-drag anywhere) to pan</p>`;
    inspectorEl.appendChild(div);
    return;
  }

  const hit = findClip(comp, clip.id);
  const track = hit?.track;
  const asset = hasSource(clip) ? assets.get(clip.assetId) : null;

  /* -- identity: what this layer is, what it's made of, and the two
   *    destructive-ish controls (bypass, delete). Everything below is a
   *    section; this block is the panel's title. -- */
  const head = document.createElement('div');
  head.className = 'insp-head';
  const kind = document.createElement('span');
  kind.className = 'insp-kind ' + clip.kind;
  kind.innerHTML = clipIcon(clip, asset);
  const name = document.createElement('input');
  name.className = 'insp-name';
  name.value = clip.name;
  name.title = 'clip name';
  name.addEventListener('keydown', (e) => e.stopPropagation());
  name.addEventListener('change', () => {
    history.record(comp, () => { clip.name = name.value.trim() || clip.name; });
    onModelChange({ structural: false });
  });
  head.append(kind, name);

  if (clip.kind === 'fx') {
    const en = document.createElement('label');
    en.className = 'insp-enable';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = clip.enabled !== false;
    cb.addEventListener('change', () => {
      history.record(comp, () => { clip.enabled = cb.checked; });
      onModelChange({ structural: true });
    });
    en.append(cb, 'on');
    head.appendChild(en);
  }
  const reset = document.createElement('button');
  reset.className = 'tl-mini insp-reset';
  reset.textContent = '↺';
  reset.title = 'reset every property to its default (clears keyframes and drivers)';
  reset.addEventListener('click', () => resetClipProps([clip]));
  head.appendChild(reset);
  const del = document.createElement('button');
  del.className = 'tl-mini insp-del';
  del.textContent = '✕';
  del.title = 'delete clip';
  del.addEventListener('click', () => {
    timeline.selClips = new Set([clip.id]);
    timeline.deleteSelection();
  });
  head.appendChild(del);
  inspectorEl.appendChild(head);

  /* Source line: the file behind the layer, or why there isn't one. Shape
   * layers draw themselves, so they say what they are instead. */
  const meta = document.createElement('div');
  meta.className = 'insp-src';
  if (isShapeClip(clip)) {
    meta.textContent = `shape layer · ${clip.shapes.length} shape${clip.shapes.length > 1 ? 's' : ''}`;
  } else if (isSplatClip(clip) && asset?.kind === 'splat') {
    meta.textContent = `${asset.name} · gaussian splat · ${asset.splatCount.toLocaleString()} splats`;
  } else if (isDepthClip(clip)) {
    const src = clip.depth.sourceClipId ? findClip(comp, clip.depth.sourceClipId)?.clip : null;
    meta.textContent = `depth layer · ${src ? `of ${src.name}` : 'source missing'} · use as a matte (luma)`;
  } else if (hasSource(clip)) {
    meta.textContent = asset
      ? [asset.name,
        asset.w ? `${asset.w}×${asset.h}` : null,
        asset.duration ? `${asset.duration.toFixed(2)}s` : null,
      ].filter(Boolean).join(' · ') + (asset.ready ? '' : ' (loading…)')
      : `${clip.kind === 'audio' ? 'audio' : 'media'} offline — re-import the file`;
  } else if (clip.kind === 'track') {
    meta.textContent = 'tracker null · baked motion track — reference it from any transform via a ~ driver (source: Tracker)';
  } else {
    meta.textContent = 'adjustment layer · effects apply to everything below';
  }
  inspectorEl.appendChild(meta);

  /* Timing is not in here: start / length / trim-in are all easier to
   * judge against the ruler, so the timeline owns them (drag the clip,
   * drag its edges, split at the playhead). */

  /* -- time remap: the source-time curve, when the clip has one -- */
  if (clipTimeRemap(clip)) renderTimeRemapSection(clip);

  /* -- shape settings (preset + fill color) -- */
  if (isShapeClip(clip)) renderShapeSection(clip);

  /* -- splat camera: the 3D move through the scene -- */
  if (isSplatClip(clip)) renderSplatSection(clip);

  /* -- depth layer: analysis + how depth becomes a matte -- */
  if (isDepthClip(clip)) renderDepthSection(clip);

  /* -- transform: where the layer sits and how it merges down -- */
  if (clip.kind === 'media') {
    const { sec, body } = inspSection('transform', 'Transform', { hint: '⏱ animates' });
    // Volume lives under Sound, not here — it's not a transform.
    for (const def of mediaPropDefs().filter((d) => d.key !== 'volume'))
      addParamRow(body, clip, def);
    body.appendChild(blendRow(clip));
    body.appendChild(motionBlurRow(clip));
    inspectorEl.appendChild(sec);
  } else if (clip.kind === 'track') {
    // The baked track values, editable like any other keyframed props.
    const { sec, body } = inspSection('transform', 'Transform', { hint: '⏱ animates' });
    for (const def of propDefs(clip)) addParamRow(body, clip, def);
    inspectorEl.appendChild(sec);
  }

  /* -- motion tracking: its own workflow, independent of masking -- */
  if (clip.kind === 'media' && !isDepthClip(clip)) renderTrackSection(clip);

  /* -- depth: make a depth-map layer of this clip -- */
  if (clip.kind === 'media' && !isDepthClip(clip) && !isShapeClip(clip) && !isSplatClip(clip)) renderDepthSourceSection(clip);

  /* -- mask (fx: gates the whole stack; media: cuts the clip's alpha) -- */
  if (clip.kind !== 'audio' && clip.kind !== 'track') renderMaskSection(clip);

  /* -- beat grid: this clip as the timeline's snap track -- */
  if (hasSource(clip) && (asset?.kind === 'audio' || asset?.kind === 'video')) inspectorEl.appendChild(snapGridSection(clip));

  /* -- the two effect chains -- */
  if (clip.kind !== 'track') renderEffectStack(clip);

  // Curve widgets can only measure themselves once they're in the document
  // — and rAF can't be trusted to get there (it doesn't run at all while
  // the window is occluded), so paint them synchronously now.
  refreshInspWidgets();

  // Put the view back (the browser clamps to the rebuilt content's height,
  // so a panel that shrank — a section folded, an effect removed — lands as
  // far down as it can rather than jumping).
  inspectorEl.scrollTop = keepScroll;
}

/* =====================================================================
 * Colour panel — the sidebar's second mode: a whole track's grade.
 *
 * Picks a picture track (the focused clip's, or one chosen in the panel),
 * and edits its `track.grade` (color-grade.js): four colour wheels (lift,
 * gamma, gain, offset — dot = colour push on the vectorscope's axes, slider
 * = level), the primaries, and a LUT. Drags edit the model live (the
 * preview reads the grade every frame) inside ONE undo step; the panel
 * re-renders when the gesture ends.
 * =================================================================== */

function setSidebarMode(mode) {
  sidebarMode = mode === 'color' ? 'color' : 'inspect';
  try { localStorage.setItem(SIDEBAR_KEY, sidebarMode); } catch { /* per-browser only */ }
  applySidebarMode();
  renderInspector();
}

function applySidebarMode() {
  const color = sidebarMode === 'color';
  $('add-section').hidden = color;
  inspectorEl.hidden = color;
  colorPanelEl.hidden = !color;
  for (const b of document.querySelectorAll('#panel-tabs .panel-tab')) {
    const on = b.dataset.mode === sidebarMode;
    b.classList.toggle('active', on);
    b.setAttribute('aria-selected', String(on));
  }
}
for (const b of document.querySelectorAll('#panel-tabs .panel-tab'))
  b.addEventListener('click', () => setSidebarMode(b.dataset.mode));
applySidebarMode();

/** Tracks a grade can go on: any track holding a picture (media) clip. */
const pictureTracks = () => comp.tracks.filter((t) => t.clips.some((c) => c.kind === 'media'));

/** The track the panel edits: the one picked in it, else the focused
 * clip's, else the first picture track. */
function colorTarget(tracks) {
  if (colorPick && tracks.includes(colorPick)) return colorPick;
  const focus = ensureFocusedLayer();
  const own = focus && findClip(comp, focus.id)?.track;
  return own && tracks.includes(own) ? own : tracks[0];
}

/** Edit a track's grade inside one undo step: `begin` at pointerdown, live
 * `set`s while dragging, `end` commits and refreshes the panel. Keyboard
 * changes (no pointerdown) open the step on their first `set`. */
function gradeGesture(track) {
  let open = false;
  return {
    begin() { if (!open) { history.begin(comp); open = true; } },
    set(fn) {
      this.begin();
      fn(track.grade ??= newGrade());
      noteActivity();
    },
    end() {
      if (!open) return;
      open = false;
      history.commit(comp);
      onModelChange({ structural: false });
    },
  };
}

/** One undoable grade change, applied at once. */
function editGrade(track, fn, { structural = false } = {}) {
  history.record(comp, () => fn(track.grade ??= newGrade()));
  onModelChange({ structural });
}

function renderColorPanel() {
  const keepScroll = colorPanelEl.scrollTop;
  colorPanelEl.replaceChildren();
  const tracks = pictureTracks();
  if (!tracks.length) {
    const p = document.createElement('div');
    p.className = 'insp-empty';
    p.innerHTML = '<p>No picture tracks to grade yet.</p><p class="hint">Import a video or image — its track gets a grade here, and every clip on that track takes it.</p>';
    colorPanelEl.appendChild(p);
    return;
  }
  const track = colorTarget(tracks);
  const g = track.grade ?? newGrade();
  const nClips = track.clips.filter((c) => c.kind === 'media').length;

  /* -- header: which track, on/off, compare, reset, copy -- */
  const head = document.createElement('div');
  head.className = 'cg-head';
  const sel = document.createElement('select');
  sel.className = 'cg-track';
  sel.title = 'the track to grade — every clip on it takes the grade';
  tracks.forEach((t, i) => {
    const o = document.createElement('option');
    o.value = String(i);
    o.textContent = `${t.name}${trackGrade(t) ? '  ◐' : ''}`;
    sel.appendChild(o);
  });
  sel.value = String(tracks.indexOf(track));
  sel.addEventListener('change', () => { colorPick = tracks[+sel.value]; renderColorPanel(); });
  const on = document.createElement('label');
  on.className = 'insp-enable';
  on.title = 'switch this track’s grade off without losing it';
  const cb = document.createElement('input');
  cb.type = 'checkbox';
  cb.checked = g.enabled !== false;
  cb.addEventListener('change', () => editGrade(track, (gr) => { gr.enabled = cb.checked; }, { structural: true }));
  on.append(cb, 'on');
  const compare = document.createElement('button');
  compare.className = 'btn cg-compare';
  compare.textContent = '◐ compare';
  compare.title = 'hold to see every track ungraded';
  const hold = (v) => () => { gradeCompare = v; compare.classList.toggle('active', v); noteActivity(); };
  compare.addEventListener('pointerdown', hold(true));
  for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) compare.addEventListener(ev, hold(false));
  head.append(sel, on, compare);
  colorPanelEl.appendChild(head);

  const sub = document.createElement('div');
  sub.className = 'insp-src';
  sub.textContent = `${nClips} clip${nClips === 1 ? '' : 's'} on this track · ${trackGrade(track) ? 'graded' : g.enabled === false ? 'grade off' : 'neutral'}`
    + ' · applied before each clip’s own effects';
  colorPanelEl.appendChild(sub);

  const actions = document.createElement('div');
  actions.className = 'cg-actions';
  const reset = secBtn('↺ Reset', 'every control back to neutral (keeps the LUT library)', () =>
    editGrade(track, (gr) => resetGradePart(gr, 'all'), { structural: true }));
  const copy = secBtn('Copy to all tracks', 'give every other picture track this exact grade', () => {
    const others = tracks.filter((t) => t !== track);
    if (!others.length) { setStatus('no other picture tracks'); return; }
    history.record(comp, () => { for (const t of others) t.grade = structuredClone(track.grade ?? newGrade()); });
    onModelChange({ structural: true });
    setStatus(`grade copied to ${others.length} track${others.length === 1 ? '' : 's'}`);
  });
  actions.append(reset, copy);
  colorPanelEl.appendChild(actions);

  /* -- the four wheels -- */
  {
    const { sec, body } = inspSection('cg-wheels', 'Color wheels', { hint: 'drag the dot · double-click resets' });
    const grid = document.createElement('div');
    grid.className = 'cg-wheel-grid';
    for (const w of GRADE_WHEELS) grid.appendChild(colorWheel(track, g, w));
    body.appendChild(grid);
    colorPanelEl.appendChild(sec);
  }

  /* -- primaries -- */
  {
    const { sec, body } = inspSection('cg-primaries', 'Primaries', { hint: 'double-click a name resets it' });
    for (const p of GRADE_PRIMARIES) body.appendChild(gradeSlider(track, g, p));
    colorPanelEl.appendChild(sec);
  }

  /* -- LUT -- */
  colorPanelEl.appendChild(lutSection(track, g));

  colorPanelEl.scrollTop = keepScroll;
}

/**
 * One slider row of the colour panel: name (double-click resets to `def`),
 * range, number, unit. `write(grade, v)` applies a value; slider drags are
 * one undo step (live while dragging), typed numbers one each.
 */
function cgSlider(track, { label, hint, min, max, step, def, unit, value, write }) {
  const row = document.createElement('div');
  row.className = 'cg-row';
  row.title = hint ?? '';
  const name = document.createElement('span');
  name.className = 'cg-name';
  name.textContent = label;
  name.addEventListener('dblclick', () => editGrade(track, (gr) => write(gr, def)));
  const range = document.createElement('input');
  range.type = 'range';
  range.min = String(min); range.max = String(max); range.step = String(step);
  range.value = String(value);
  const num = document.createElement('input');
  num.type = 'number';
  num.className = 'cg-num';
  num.min = range.min; num.max = range.max; num.step = range.step;
  const digits = step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3;
  num.value = (+value).toFixed(digits);
  row.classList.toggle('changed', Math.abs(value - def) > 1e-6);
  const gest = gradeGesture(track);
  range.addEventListener('pointerdown', () => gest.begin());
  range.addEventListener('input', () => {
    const v = parseFloat(range.value);
    gest.set((gr) => write(gr, v));
    num.value = v.toFixed(digits);
  });
  range.addEventListener('change', () => gest.end());
  num.addEventListener('keydown', (e) => e.stopPropagation());
  num.addEventListener('change', () => {
    const v = clamp(parseFloat(num.value), min, max);
    if (Number.isFinite(v)) editGrade(track, (gr) => write(gr, v));
  });
  const u = document.createElement('span');
  u.className = 'cg-unit';
  u.textContent = unit ?? '';
  row.append(name, range, num, u);
  return row;
}

/** A primary's row. */
function gradeSlider(track, g, p) {
  return cgSlider(track, {
    ...p, value: Number.isFinite(g[p.key]) ? g[p.key] : p.def,
    write: (gr, v) => { gr[p.key] = v; },
  });
}

/** A colour wheel: the dot pushes colour (Cb/Cr), the slider the level;
 * the readout is the per-channel value the shader gets. */
function colorWheel(track, g, w) {
  const v = g[w.key] ?? { x: 0, y: 0, m: 0 };
  const box = document.createElement('div');
  box.className = 'cg-wheel';
  box.title = w.hint;
  const label = document.createElement('div');
  label.className = 'cg-wheel-label';
  label.textContent = w.label;
  const cv = document.createElement('canvas');
  const SIZE = 72;
  const dpr = devicePixelRatio || 1;
  cv.width = cv.height = Math.round(SIZE * dpr);
  cv.style.width = cv.style.height = `${SIZE}px`;
  const readout = document.createElement('div');
  readout.className = 'cg-wheel-read';
  const cur = { ...v };

  const draw = () => {
    const c = cv.getContext('2d');
    const R = (SIZE / 2 - 3) * dpr, cx = cv.width / 2, cy = cv.height / 2;
    c.clearRect(0, 0, cv.width, cv.height);
    // the hue ring: each direction painted the colour it pushes toward
    for (let a = 0; a < 360; a += 3) {
      const t0 = (a * Math.PI) / 180, t1 = ((a + 3.5) * Math.PI) / 180;
      c.beginPath();
      c.arc(cx, cy, R, -t1, -t0);   // y up on the wheel, down on canvas
      c.arc(cx, cy, R * 0.86, -t0, -t1, true);
      c.closePath();
      c.fillStyle = wheelHueColor(t0 + 0.03, 0.55);
      c.fill();
    }
    const disk = c.createRadialGradient(cx, cy, 0, cx, cy, R * 0.86);
    disk.addColorStop(0, '#2a2d33');
    disk.addColorStop(1, '#1a1c20');
    c.beginPath(); c.arc(cx, cy, R * 0.86, 0, Math.PI * 2); c.fillStyle = disk; c.fill();
    c.strokeStyle = 'rgba(255,255,255,0.12)';
    c.lineWidth = dpr;
    c.beginPath(); c.moveTo(cx - R * 0.86, cy); c.lineTo(cx + R * 0.86, cy); c.moveTo(cx, cy - R * 0.86); c.lineTo(cx, cy + R * 0.86); c.stroke();
    // the dot
    const px = cx + cur.x * R * 0.86, py = cy - cur.y * R * 0.86;
    const off = Math.hypot(cur.x, cur.y) > 1e-3;
    if (off) { c.strokeStyle = 'rgba(255,255,255,0.35)'; c.beginPath(); c.moveTo(cx, cy); c.lineTo(px, py); c.stroke(); }
    c.beginPath(); c.arc(px, py, 4.5 * dpr, 0, Math.PI * 2);
    c.fillStyle = off ? wheelHueColor(Math.atan2(cur.y, cur.x), 0.7) : '#d8dbe0';
    c.fill();
    c.lineWidth = 1.5 * dpr; c.strokeStyle = '#fff'; c.stroke();
    // readout: what the shader gets for this wheel
    const u = gradeUniforms({ ...g, [w.key]: cur });
    readout.textContent = ['r', 'g', 'b'].map((ch) => u[`${w.key}_${ch}`].toFixed(2)).join('  ');
  };

  const gest = gradeGesture(track);
  let drag = null;
  const toWheel = (e) => {
    const r = cv.getBoundingClientRect();
    const R = (SIZE / 2 - 3) * 0.86;
    return { x: (e.clientX - r.left - SIZE / 2) / R, y: -(e.clientY - r.top - SIZE / 2) / R };
  };
  const clampDisk = (p) => { const d = Math.hypot(p.x, p.y); return d > 1 ? { x: p.x / d, y: p.y / d } : p; };
  cv.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    cv.setPointerCapture(e.pointerId);
    gest.begin();
    // Grab the dot where it is (relative drag): Shift moves it finely.
    drag = { p0: toWheel(e), x0: cur.x, y0: cur.y };
  });
  cv.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const p = toWheel(e);
    const k = e.shiftKey ? 0.2 : 1;
    const q = clampDisk({ x: drag.x0 + (p.x - drag.p0.x) * k, y: drag.y0 + (p.y - drag.p0.y) * k });
    cur.x = q.x; cur.y = q.y;
    gest.set((gr) => { gr[w.key] = { ...(gr[w.key] ?? {}), x: cur.x, y: cur.y, m: cur.m }; });
    draw();
  });
  const up = () => { if (drag) { drag = null; gest.end(); } };
  cv.addEventListener('pointerup', up);
  cv.addEventListener('pointercancel', up);
  cv.addEventListener('dblclick', () => editGrade(track, (gr) => { gr[w.key] = { ...(gr[w.key] ?? {}), x: 0, y: 0, m: gr[w.key]?.m ?? 0 }; }));

  const master = document.createElement('input');
  master.type = 'range';
  master.min = '-1'; master.max = '1'; master.step = '0.005';
  master.value = String(cur.m ?? 0);
  master.className = 'cg-master';
  master.title = `${w.label} level — double-click resets`;
  const mg = gradeGesture(track);
  master.addEventListener('pointerdown', () => mg.begin());
  master.addEventListener('input', () => {
    cur.m = parseFloat(master.value);
    mg.set((gr) => { gr[w.key] = { ...(gr[w.key] ?? {}), x: cur.x, y: cur.y, m: cur.m }; });
    draw();
  });
  master.addEventListener('change', () => mg.end());
  master.addEventListener('dblclick', () => editGrade(track, (gr) => { gr[w.key] = { ...(gr[w.key] ?? {}), m: 0 }; }));

  box.classList.toggle('changed', Math.hypot(cur.x, cur.y) > 1e-3 || Math.abs(cur.m) > 1e-3);
  box.append(label, cv, master, readout);
  draw();
  return box;
}

/** LUT: load a .cube (or pick one already in the project), how much of it,
 * and whether it runs before the grade (an input / log conversion) or
 * after it (a creative look). */
function lutSection(track, g) {
  const luts = comp.luts ?? {};
  const cur = g.lut?.id && luts[g.lut.id] ? g.lut : null;
  const file = document.createElement('input');
  file.type = 'file';
  file.accept = '.cube';
  file.hidden = true;
  file.addEventListener('change', () => {
    if (file.files[0]) loadCubeFile(file.files[0], track);
    file.value = '';
  });
  const { sec, body } = inspSection('cg-lut', 'LUT', {
    hint: cur ? `${luts[cur.id].name} · ${luts[cur.id].size}³` : '.cube — drop one here',
    actions: [secBtn('Load .cube…', 'load a 3D (or 1D) .cube LUT onto this track', () => file.click())],
  });
  body.appendChild(file);

  const pick = document.createElement('select');
  pick.title = 'LUTs in this project — any track can use any of them';
  const none = document.createElement('option');
  none.value = '';
  none.textContent = 'none';
  pick.appendChild(none);
  for (const [id, l] of Object.entries(luts)) {
    const o = document.createElement('option');
    o.value = id;
    o.textContent = `${l.name} (${l.size}³)`;
    pick.appendChild(o);
  }
  pick.value = cur?.id ?? '';
  pick.addEventListener('change', () => editGrade(track, (gr) => {
    gr.lut = pick.value ? { id: pick.value, mix: gr.lut?.mix ?? 1, order: gr.lut?.order ?? 'post' } : null;
  }, { structural: true }));
  const row = document.createElement('div');
  row.className = 'cg-row';
  const nm = document.createElement('span');
  nm.className = 'cg-name';
  nm.textContent = 'LUT';
  row.append(nm, pick);
  if (cur) {
    const del = document.createElement('button');
    del.className = 'tl-mini';
    del.textContent = '✕';
    del.title = 'remove this LUT from the project (every track using it lets go)';
    del.addEventListener('click', () => {
      const id = cur.id;
      history.record(comp, () => {
        delete comp.luts[id];
        for (const t of comp.tracks) if (t.grade?.lut?.id === id) t.grade.lut = null;
      });
      lutBitmaps.delete(id);
      onModelChange({ structural: true });
    });
    row.appendChild(del);
  }
  body.appendChild(row);

  if (cur) {
    body.appendChild(cgSlider(track, {
      label: 'Mix', hint: 'how much of the LUT shows', min: 0, max: 100, step: 1, def: 100, unit: '%',
      value: Math.round((cur.mix ?? 1) * 100),
      write: (gr, v) => { if (gr.lut) gr.lut.mix = clamp(v / 100, 0, 1); },
    }));

    const order = document.createElement('select');
    for (const [v, t] of [['post', 'after the grade — a creative look'], ['pre', 'before the grade — input / log conversion']]) {
      const o = document.createElement('option');
      o.value = v; o.textContent = t;
      order.appendChild(o);
    }
    order.value = cur.order === 'pre' ? 'pre' : 'post';
    order.title = 'a log-to-Rec.709 LUT belongs before the grade; a film look after it';
    order.addEventListener('change', () => editGrade(track, (gr) => { if (gr.lut) gr.lut.order = order.value; }));
    const orow = document.createElement('div');
    orow.className = 'cg-row';
    orow.append(Object.assign(document.createElement('span'), { className: 'cg-name', textContent: 'Apply' }), order);
    body.appendChild(orow);
    if (lutBitmaps.get(cur.id) === 'error') {
      const warn = document.createElement('div');
      warn.className = 'insp-note';
      warn.textContent = 'this LUT’s image failed to decode — load the .cube again';
      body.appendChild(warn);
    }
  }

  // Drop a .cube anywhere on the section.
  sec.addEventListener('dragover', (e) => { e.preventDefault(); e.stopPropagation(); sec.classList.add('drop'); });
  sec.addEventListener('dragleave', () => sec.classList.remove('drop'));
  sec.addEventListener('drop', (e) => {
    e.preventDefault();
    e.stopPropagation();
    sec.classList.remove('drop');
    const f = [...e.dataTransfer.files].find((x) => /\.cube$/i.test(x.name));
    if (f) loadCubeFile(f, track);
    else setStatus('drop a .cube LUT file');
  });
  return sec;
}

/** Read a .cube, turn it into the GPU strip (a PNG in the project, so it
 * saves and undoes with everything else), and put it on the track. */
async function loadCubeFile(file, track) {
  try {
    setStatus(`loading LUT ${file.name}…`);
    const lut = parseCube(await file.text());
    const strip = lutToStrip(lut);
    const cv = document.createElement('canvas');
    cv.width = strip.width;
    cv.height = strip.height;
    cv.getContext('2d').putImageData(new ImageData(strip.rgba, strip.width, strip.height), 0, 0);
    const dataURL = cv.toDataURL('image/png');
    const id = uid('lut');
    const name = lut.title || file.name.replace(/\.cube$/i, '');
    history.record(comp, () => {
      (comp.luts ??= {})[id] = { name, size: strip.size, dataURL };
      const g = (track.grade ??= newGrade());
      g.lut = { id, mix: 1, order: g.lut?.order ?? 'post' };
      g.enabled = true;
    });
    onModelChange({ structural: true });
    setStatus(`LUT ${name} on ${track.name} — ${lut.kind === '1d' ? `1D (${lut.size}) expanded to ${strip.size}³` : `${lut.size}³${strip.size !== lut.size ? ` resampled to ${strip.size}³` : ''}`}`);
  } catch (e) {
    console.warn('slangfx: LUT load failed:', e);
    setStatus(`couldn’t load ${file.name}: ${e?.message ?? e}`);
  }
}

/* ---- inspector sections ----------------------------------------------
 * Every block below the header is one of these: a micro-caps title, an
 * optional count, an optional hint, right-aligned actions, and a body that
 * folds away. One shape for all of them is what keeps a panel this dense
 * readable — the eye finds the boundaries without reading a word. */

const INSP_SECTIONS_KEY = 'lowkey-studio.insp-sections';

const collapsedSections = new Set((() => {
  try { return JSON.parse(localStorage.getItem(INSP_SECTIONS_KEY)) ?? []; }
  catch { return []; }
})());

function toggleSection(key) {
  if (collapsedSections.has(key)) collapsedSections.delete(key);
  else collapsedSections.add(key);
  try { localStorage.setItem(INSP_SECTIONS_KEY, JSON.stringify([...collapsedSections])); } catch {}
  renderInspector();
}

/**
 * @returns {{sec: HTMLElement, body: HTMLElement, collapsed: boolean}}
 */
function inspSection(key, title, { count = null, hint = null, actions = [] } = {}) {
  const collapsed = collapsedSections.has(key);
  const sec = document.createElement('section');
  sec.className = `insp-sec ${key}` + (collapsed ? ' collapsed' : '');

  const head = document.createElement('div');
  head.className = 'insp-sec-head';
  head.addEventListener('click', (e) => {
    if (e.target.closest('button, select, input, label')) return;
    toggleSection(key);
  });

  const tw = document.createElement('span');
  tw.className = 'insp-sec-tw';
  tw.textContent = collapsed ? '▸' : '▾';

  const h = document.createElement('h3');
  h.textContent = title;

  head.append(tw, h);
  if (count) {
    const c = document.createElement('span');
    c.className = 'insp-count';
    c.textContent = String(count);
    head.appendChild(c);
  }
  const hintEl = document.createElement('span');
  hintEl.className = 'insp-sec-hint';
  hintEl.textContent = hint ?? '';
  head.appendChild(hintEl);          // flexes, so actions stay right-aligned
  for (const a of actions) head.appendChild(a);

  const body = document.createElement('div');
  body.className = 'insp-sec-body';
  sec.append(head, body);
  return { sec, body, collapsed };
}

/** A small header button — the section's own action (+ Effect, +Paint…). */
function secBtn(label, title, onClick) {
  const b = document.createElement('button');
  b.className = 'btn insp-sec-btn';
  b.textContent = label;
  b.title = title;
  b.onclick = (e) => { e.stopPropagation(); onClick(e); };
  return b;
}

/** A property row plus its driver panel, appended together (they belong to
 * the same control and must never be separated). */
function addParamRow(parent, clip, def) {
  parent.appendChild(paramRow(clip, def));
  const dp = driverPanel(clip, def);
  if (dp) parent.appendChild(dp);
}

/* ---- time remap section ----------------------------------------------
 * The clip's source-time curve as a property row — the slider scrubs
 * which source frame shows at the playhead, so "this frame, here" is:
 * park the playhead, pick the frame, set a key. The keys themselves are
 * dragged on the timeline lane. Header actions are the two things people
 * reach for: hold this frame, and the way back out. */
let timeRemapHint = null;   // {clip, el} of the open section, for live speed

function timeRemapHintText(clip) {
  const prop = clipTimeRemap(clip);
  if (!prop) return '';
  if (!prop.anim) return 'freeze frame';
  const speed = clipSpeedAt(clip, tCur, 1 / comp.fps);
  if (tCur < clip.start || tCur >= clipEnd(clip)) return `${prop.keys.length} keys`;
  if (Math.abs(speed) < 1e-6) return 'held';
  return `${fmtSpeed(Math.abs(speed))}${speed < 0 ? ' ◀' : ''} at playhead`;
}

function renderTimeRemapSection(clip) {
  const prop = clipTimeRemap(clip);
  const hold = secBtn('hold', 'freeze this frame from here until the next keyframe',
    () => timeRemapAction(clip, 'hold'));
  const off = secBtn('off', 'remove the time curve — the clip keeps the constant speed that fits its first and last keys',
    () => timeRemapAction(clip, 'off'));
  const { sec, body } = inspSection('time', 'Time Remap',
    { hint: timeRemapHintText(clip), actions: [hold, off] });
  timeRemapHint = { clip, el: sec.querySelector('.insp-sec-hint') };
  addParamRow(body, clip, timePropDef(clip));
  const note = document.createElement('div');
  note.className = 'insp-note';
  note.textContent = prop.anim
    ? 'a key pins a source time to the playhead — drag keys on the timeline to compress or stretch; linear = steady, ease = ramp, hold = freeze'
    : 'one frame for the whole clip — ⏱ starts keyframing it';
  body.appendChild(note);
  inspectorEl.appendChild(sec);
}

/** The time-remap commands shared by the inspector and the clip menu:
 * 'on' (keys reproduce the current playback), 'freeze' (whole clip on
 * the playhead's frame), 'hold' (a hold key at the playhead) and 'off'. */
function timeRemapAction(clip, what) {
  if (!hasSource(clip)) return;
  const fps = comp.fps;
  let msg = '';
  history.record(comp, () => {
    if (what === 'on') {
      enableTimeRemap(clip, fps);
      msg = `${clip.name}: time remapping on — drag the Time Remap keys to re-pace it`;
    } else if (what === 'freeze') {
      const prop = freezeClipAt(clip, tCur, fps);
      msg = `${clip.name}: frozen on ${fmtTimecode(prop.v, fps)} of the source`;
    } else if (what === 'hold') {
      const prop = enableTimeRemap(clip, fps);
      const t = relTime(clip);
      upsertKey(prop, t, evalProp(prop, tCur - clip.start), 'hold');
      msg = `${clip.name}: holds ${fmtTimecode(evalProp(prop, t), fps)} from ${fmtTimecode(clip.start + t, fps)}`;
    } else if (what === 'off') {
      disableTimeRemap(clip);
      msg = `${clip.name}: time remapping off — ${fmtSpeed(clipRate(clip))}${clipReversed(clip) ? ' reversed' : ''}`;
    }
  });
  if (what !== 'off') timeline.expanded.add(clip.id);
  onModelChange({ structural: true });
  if (msg) setStatus(msg);
}

/** Blend mode, shaped like a param row so it lines up with Opacity above
 * it — the two answer the same question (how this layer merges down). */
function blendRow(clip) {
  const row = document.createElement('div');
  row.className = 'param-row sel';
  const label = document.createElement('label');
  label.textContent = 'Blend';
  label.title = 'how this layer combines with the layers below it';
  const sel = document.createElement('select');
  for (const [id, label2] of BLEND_MODES) {
    const o = document.createElement('option');
    o.value = id;
    o.textContent = label2;
    sel.appendChild(o);
  }
  sel.value = clip.blend ?? 'normal';
  sel.onchange = () => {
    history.record(comp, () => { clip.blend = sel.value; });
    onModelChange({ structural: false });
  };
  row.append(label, sel);
  return row;
}

/* ---- effect stack UI -------------------------------------------------
 * The heart of the adjustment-layer model: any clip owns an ordered stack.
 * On an fx clip the stack processes everything below it; on a media clip
 * it processes only that clip. Rows twirl open to reveal parameters, the
 * custom-shader editor and overlay textures for that one effect.
 *
 * Visual and audio effects live in the same stack and the same UI, but in
 * separate collapsible sections: they are independent chains (pixels vs.
 * samples), and a video clip carrying both would otherwise read as one
 * confusing pile. Each section keeps its own order — moving an effect
 * up/down steps past its own kind. */

const openEffects = new Set();   // effect ids twirled open in the inspector

/** The picture chain and the sound chain, each its own section. Sound
 * leads with the clip's Volume: level and effects are one mental group,
 * and it's where you'd look for either. */
/* ---- snap track (beat grid) -------------------------------------------
 * One audio-bearing clip is nominated the snap track: its audio is analyzed
 * for tempo + a bar line (beat-grid.js) and the timeline snaps everything
 * else to bars/beats/subdivisions of it. comp.grid names the clip and holds
 * bpm/offset in SOURCE time, so the grid follows the clip when it moves. */

let snapJob = false;

/** analyzeTrack in a worker: its resample, FFT and tempo search over a
 * whole song froze the UI for seconds. Falls back to the main thread if
 * module workers are unavailable. */
function analyzeTrackOffThread(samples, sr, opts) {
  let worker;
  try {
    worker = new Worker(new URL('./beat-grid-worker.js', import.meta.url), { type: 'module' });
  } catch {
    return Promise.resolve(analyzeTrack(samples, sr, opts));
  }
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      worker.terminate();
      if (data.error) reject(new Error(data.error));
      else resolve(data.result);
    };
    worker.onerror = (e) => {
      worker.terminate();
      e.preventDefault?.();
      // A worker that can't start (no module workers): do it here instead.
      try { resolve(analyzeTrack(samples, sr, opts)); } catch (err) { reject(err); }
    };
    worker.postMessage({ samples, sr, opts }, [samples.buffer]);
  });
}

async function setSnapTrack(clip) {
  if (snapJob) { setStatus('beat analysis already running…'); return; }
  const asset = assets.get(clip.assetId);
  if (!asset?.ready || (asset.kind !== 'audio' && asset.kind !== 'video')) {
    setStatus('snap track: needs an audio or video clip');
    return;
  }
  snapJob = true;
  try {
    setStatus(`analyzing beats in ${clip.name}…`);
    const buf = await decodeAssetAudio(asset);
    if (!buf) { setStatus(`${clip.name} has no decodable audio`); return; }
    await nextTask();
    const n = buf.length;
    const mono = new Float32Array(n);
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const d = buf.getChannelData(c);
      for (let i = 0; i < n; i++) mono[i] += d[i] / buf.numberOfChannels;
    }
    const prev = comp.grid?.clipId === clip.id ? comp.grid : null;
    // Drum hits, tracked beats and a steady tempo all come out of the one
    // analysis; the grid keeps all three and `mode` picks which one snaps.
    const found = await analyzeTrackOffThread(mono, buf.sampleRate, { beatsPerBar: prev?.beatsPerBar ?? 4 });
    if (!found) { setStatus(`no beats or drum hits found in ${clip.name}`); return; }
    history.record(comp, () => {
      comp.grid = {
        clipId: clip.id,
        mode: prev?.mode ?? DEFAULT_MODE,
        bpm: +found.bpm.toFixed(3),
        offset: +found.offset.toFixed(4),
        beatsPerBar: prev?.beatsPerBar ?? 4,
        division: prev?.division ?? DEFAULT_DIVISION,
        show: prev?.show ?? true,
        enabled: true,
        confidence: +found.confidence.toFixed(2),
        beats: found.beats.map((t) => +t.toFixed(4)),
        beatPhase: found.beatPhase,
        hits: found.hits,
        hitBand: prev?.hitBand ?? 'all',
        hitMin: prev?.hitMin ?? DEFAULT_HIT_MIN,
      };
    });
    onModelChange({ structural: false });
    setStatus(`snap track: ${clip.name} — ${gridSummary(comp.grid)} · ${found.hits.length} drum hits, ${found.beats.length} beats` +
      (found.confidence < 0.25 ? ' (steady tempo is low confidence — drum hits are still exact)' : ''));
  } catch (e) {
    // A decode or analysis failure used to escape as an unhandled rejection
    // and leave "analyzing beats…" in the status bar.
    console.error('slangfx: beat analysis failed:', e);
    setStatus(`beat analysis failed — ${e?.message ?? e}`);
  } finally {
    snapJob = false;
  }
}

function clearSnapTrack() {
  if (!comp.grid) return;
  history.record(comp, () => { delete comp.grid; });
  onModelChange({ structural: false });
  setStatus('snap track removed');
}

function snapGridSection(clip) {
  const mine = comp.grid?.clipId === clip.id;
  const g = mine ? comp.grid : null;
  const actions = [];
  if (mine) {
    actions.push(secBtn('Cut to beat…', 're-edit every picture track onto this beat grid', () => openBeatEditDialog()));
    actions.push(secBtn('Re-analyze', 'detect tempo and bar line again', () => setSnapTrack(clip)));
    actions.push(secBtn('Remove', 'stop using this clip as the snap track', clearSnapTrack));
  } else {
    actions.push(secBtn('Use as snap track', 'analyze this clip’s audio and snap the timeline to its beat', () => setSnapTrack(clip)));
  }
  const { sec, body, collapsed } = inspSection('snapgrid', 'Snap grid', {
    hint: mine ? gridSummary(g) : 'beat grid for the whole timeline',
    actions,
  });
  if (collapsed) return sec;
  if (!mine) {
    const note = document.createElement('div');
    note.className = 'insp-note';
    note.textContent = comp.grid
      ? 'another clip is the snap track — using this one replaces it'
      : 'analyze this clip’s audio to get a musical grid: clip edges, keyframes and the playhead snap to bars, beats and subdivisions';
    body.appendChild(note);
    return sec;
  }

  const edit = (fn) => {
    history.record(comp, () => fn(comp.grid));
    onModelChange({ structural: false });
  };
  const mode = gridMode(g);
  const field = (label, input, title = '') => {
    const l = document.createElement('label');
    l.title = title;
    l.append(label, input);
    return l;
  };
  const select = (options, value, title, onChange) => {
    const sel = document.createElement('select');
    sel.title = title;
    for (const { id, label, disabled } of options) {
      const o = document.createElement('option');
      o.value = id;
      o.textContent = label;
      o.disabled = !!disabled;
      sel.appendChild(o);
    }
    sel.value = value;
    sel.addEventListener('change', () => onChange(sel.value));
    return sel;
  };
  const num = (key, { step, min, title, digits = 3 }) => {
    const i = document.createElement('input');
    i.type = 'number';
    i.step = String(step);
    if (min != null) i.min = String(min);
    i.value = String(+(+g[key]).toFixed(digits));
    i.title = title;
    i.addEventListener('keydown', (e) => e.stopPropagation());
    i.addEventListener('change', () => {
      const v = parseFloat(i.value);
      if (Number.isFinite(v) && (min == null || v >= min)) edit((gr) => { gr[key] = v; });
      else i.value = String(+(+g[key]).toFixed(digits));
    });
    return i;
  };

  /* -- what the timeline snaps to: hits / beats / steady grid, and the
   *    filter for that mode (band + floor for hits, division otherwise) -- */
  const row = document.createElement('div');
  row.className = 'snapgrid-row';
  const haveHits = !!g.hits?.length;
  const haveBeats = (g.beats?.length ?? 0) >= 2;
  const modeSel = select(GRID_MODES.map((m) => ({
    ...m,
    disabled: (m.id === 'hits' && !haveHits) || (m.id === 'beats' && !haveBeats),
    label: m.id === 'hits' && !haveHits ? `${m.label} (re-analyze)` : m.label,
  })), mode, 'drum hits: every detected onset, exact to the attack · tracked beats: the pulse followed through tempo changes · steady grid: one BPM and a bar line',
  (v) => edit((gr) => { gr.mode = v; }));
  row.appendChild(field('snap to', modeSel));
  if (mode === 'hits') {
    row.appendChild(field('', select(HIT_BANDS, g.hitBand ?? 'all', 'which drums to snap to — kicks are low thumps, snares/claps/toms mid, hats/cymbals high',
      (v) => edit((gr) => { gr.hitBand = v; }))));
    const floor = document.createElement('input');
    floor.type = 'range';
    floor.min = '0';
    floor.max = '0.9';
    floor.step = '0.05';
    floor.value = String(Number.isFinite(g.hitMin) ? g.hitMin : DEFAULT_HIT_MIN);
    floor.title = 'ignore hits softer than this (relative to the hardest hit in the track)';
    const count = document.createElement('span');
    count.className = 'snapgrid-count';
    count.textContent = `${activeHits(g).length.toLocaleString()} hits`;
    floor.addEventListener('input', () => {
      count.textContent = `${activeHits({ ...g, hitMin: parseFloat(floor.value) }).length.toLocaleString()} hits`;
    });
    floor.addEventListener('change', () => edit((gr) => { gr.hitMin = parseFloat(floor.value); }));
    row.appendChild(field('min', floor));
    row.appendChild(count);
  } else {
    const div = select(DIVISIONS, g.division, 'how finely the timeline snaps — 1 bar, 1/2, 1/4 (a beat), 1/8, 1/16…',
      (v) => edit((gr) => { gr.division = v; }));
    row.appendChild(field('division', div));
  }
  body.appendChild(row);

  /* -- tempo: the steady grid's numbers, and the half/double-time fixes
   *    (which re-thin or re-double the tracked beats too) -- */
  const row1 = document.createElement('div');
  row1.className = 'snapgrid-row';
  row1.appendChild(field('BPM', num('bpm', { step: 0.01, min: 20, title: 'tempo of the source audio' })));
  const halve = (gr) => {
    gr.bpm = +(gr.bpm / 2).toFixed(3);
    if (gr.beats?.length) {
      const keep = (gr.beatPhase ?? 0) % 2;
      gr.beats = gr.beats.filter((_, i) => i % 2 === keep);
      gr.beatPhase = Math.floor((gr.beatPhase ?? 0) / 2);
    }
  };
  const double = (gr) => {
    gr.bpm = +(gr.bpm * 2).toFixed(3);
    if (gr.beats?.length >= 2) {
      const out = [];
      gr.beats.forEach((t, i) => {
        out.push(t);
        const next = gr.beats[i + 1] ?? t + (t - gr.beats[i - 1] || 60 / gr.bpm);
        out.push(+((t + next) / 2).toFixed(4));
      });
      gr.beats = out;
      gr.beatPhase = (gr.beatPhase ?? 0) * 2;
    }
  };
  row1.append(
    secBtn('÷2', 'half the tempo (the analysis locked onto double time)', () => edit(halve)),
    secBtn('×2', 'double the tempo (the analysis locked onto half time)', () => edit(double)),
  );
  if (mode !== 'hits') {
    row1.appendChild(field('beats/bar', num('beatsPerBar', { step: 1, min: 1, digits: 0, title: 'time signature numerator — sets where bars fall' })));
  }
  if (mode === 'grid') {
    row1.appendChild(field('bar 1 @', num('offset', { step: 0.001, title: 'a bar line, in seconds of the source audio' })));
  }
  body.appendChild(row1);

  const row2 = document.createElement('div');
  row2.className = 'snapgrid-row';
  if (mode !== 'hits') {
    row2.appendChild(secBtn('Bar line = playhead', 'make the beat under the playhead a bar line', () => {
      const src = srcTime(clip, tCur);
      edit((gr) => {
        if (mode === 'beats') {
          // The tracked beat nearest the playhead becomes beat one.
          let best = 0;
          gr.beats.forEach((t, i) => { if (Math.abs(t - src) < Math.abs(gr.beats[best] - src)) best = i; });
          gr.beatPhase = best % Math.max(1, Math.round(gr.beatsPerBar));
        } else {
          const bar = 60 / gr.bpm * Math.max(1, Math.round(gr.beatsPerBar));
          gr.offset = +(((src % bar) + bar) % bar).toFixed(4);
        }
      });
    }));
  }
  const chk = (label, key, title) => {
    const i = document.createElement('input');
    i.type = 'checkbox';
    i.checked = g[key] !== false;
    i.addEventListener('change', () => edit((gr) => { gr[key] = i.checked; }));
    return field(i, document.createTextNode(label), title);
  };
  row2.appendChild(chk('snap', 'enabled', 'switch grid snapping off without losing the analysis'));
  row2.appendChild(chk('show lines', 'show', 'draw the grid across the timeline lanes'));
  body.appendChild(row2);

  const hint = document.createElement('div');
  hint.className = 'insp-note';
  hint.textContent = mode === 'hits'
    ? 'Snapping follows the 🧲 toggle. Every line is a detected drum hit, placed on its attack: kicks teal, snares amber, hats pale.'
    : mode === 'beats'
      ? 'Snapping follows the 🧲 toggle. Beats are tracked through the track and pulled onto the drum hit they land on; subdivisions interpolate between beats.'
      : 'Snapping follows the 🧲 toggle. Tempo is assumed constant; if it’s off, fix BPM and “Bar line = playhead”.';
  body.appendChild(hint);
  return sec;
}

function renderEffectStack(clip) {
  if (clipTakesVisualFx(clip)) inspectorEl.appendChild(fxSection(clip, 'visual'));
  if (clipTakesAudioFx(clip)) inspectorEl.appendChild(fxSection(clip, 'audio'));

  // No spill toggle any more: a media stack's coverage is measured by the
  // matte pass (see prepareMediaFx), so a blur spreads past the edges on
  // its own and no preset can smear itself over the whole frame. Clip an
  // effect deliberately with a mask, which is the tool for it.
}

/** A drop on + Layer lifts the effects onto a new adjustment immediately
 * above their source. The track insertion and transfer undo together. */
function moveClipEffects(source, effects, target) {
  const from = findClip(comp, source.id);
  if (from?.clip !== source || !effects.length || history.open ||
      effects.some(effect => !effectsOf(source).includes(effect))) return;
  const audio = isAudioEffect(effects[0]);
  if (target) {
    if (target === source || findClip(comp, target.id)?.clip !== target ||
        !(audio ? clipTakesAudioFx(target) : clipTakesVisualFx(target))) return;
  } else if (audio) return;

  const dest = target ?? newFxClip(null, source.start, source.dur);
  history.record(comp, () => {
    if (!target) {
      const track = newTrack(dest.name);
      track.clips.push(dest);
      comp.tracks.splice(comp.tracks.indexOf(from.track), 0, track);
    }
    source.effects = effectsOf(source).filter(effect => !effects.includes(effect));
    (dest.effects ??= []).push(...effects);
    // A full-length adjustment can start before the footage. Preserve
    // timeline sync when lifting onto it or bringing the effects back.
    // Between unrelated clips keep timing relative to the start instead.
    const covers = (a, b) => a.kind === 'fx' && a.start <= b.start && clipEnd(a) >= clipEnd(b);
    const offset = dest.start - source.start;
    if (offset && (covers(dest, source) || covers(source, dest))) {
      for (const effect of effects) for (const prop of Object.values(effect.params ?? {})) {
        for (const key of prop.keys ?? []) key.t -= offset;
        const d = prop.driver;
        if (d && d.source !== 'audio' && d.source !== 'track')
          d.phase = (d.phase ?? 0) + offset * (d.freq ?? 0);
      }
    }
  });
  collapsedSections.delete(audio ? 'audio' : 'visual');
  timeline.selectClip(dest.id);
  onModelChange({ structural: true });
  setStatus(`moved ${effects.length === 1 ? effects[0].name : effects.length + ' effects'} to ${dest.name}`);
}

function effectGrip(clip, effects, badge = '') {
  const audio = isAudioEffect(effects[0]);
  const grip = document.createElement('span');
  grip.className = 'fx-grip' + (badge ? ' fx-badge' : ' fx-stack-grip');
  grip.textContent = badge || 'Move all';
  const what = badge ? effects[0].name : 'all ' + (audio ? 'audio' : 'visual') + ' effects';
  grip.title = audio ? `Drag ${what} to another clip with sound`
    : `Drag ${what} to a timeline clip or ＋ Layer for a new adjustment layer`;
  grip.draggable = true;
  grip.addEventListener('click', e => e.stopPropagation());
  grip.addEventListener('dragstart', e => {
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('application/x-lowkey-effects', JSON.stringify(effects.map(f => f.id)));
    const row = grip.closest('.fx-entry-head');
    if (row) e.dataTransfer.setDragImage(row, e.clientX - row.getBoundingClientRect().left, row.offsetHeight / 2);
    timeline.beginEffectDrag(grip,
      target => target !== clip && (audio ? clipTakesAudioFx(target) : !target || clipTakesVisualFx(target)),
      target => moveClipEffects(clip, effects, target));
  });
  return grip;
}

function fxSection(clip, kind) {
  const audio = kind === 'audio';
  const effects = audio ? audioEffectsOf(clip) : visualEffectsOf(clip);
  const add = secBtn('+ Effect',
    audio ? 'add an audio effect to this clip’s chain'
      : 'add a visual effect to this clip’s stack',
    () => {
      collapsedSections.delete(kind);   // a pick that lands out of sight is a bug report
      openEffectPicker(clip, add, { visual: !audio, audio });
    });

  const { sec, body, collapsed } = inspSection(kind, audio ? 'Sound' : 'Effects', {
    count: effects.length,
    hint: audio
      ? 'level + effects on this clip'
      : (clip.kind === 'fx' ? 'applied to every layer below' : 'this clip only'),
    actions: effects.length > 1 ? [effectGrip(clip, effects), add] : [add],
  });
  if (collapsed) return sec;

  if (audio) {
    // A clip's own level, ahead of the chain it feeds.
    const volDef = clip.kind === 'audio'
      ? audioClipPropDefs()[0]
      : mediaPropDefs().find((d) => d.key === 'volume');
    if (volDef && clip.props?.volume) addParamRow(body, clip, volDef);
  }

  if (!effects.length) {
    const empty = document.createElement('div');
    empty.className = 'insp-note';
    empty.textContent = audio
      ? 'no audio effects yet — reverb, EQ, filters, compression…'
      : (clip.kind === 'fx'
        ? 'empty adjustment layer — add an effect to make it do something'
        : 'no effects on this clip');
    body.appendChild(empty);
  }
  for (const effect of effects) body.appendChild(effectRow(clip, effect));
  return sec;
}

function effectRow(clip, effect) {
  const audio = isAudioEffect(effect);
  const spec = audio ? null : fxSpecs.get(effect.id);
  const err = audio
    ? (audioEffectDef(effect.audioId) ? null : `unknown audio effect '${effect.audioId}'`)
    : (spec?.error || spec?.lastCompileError);
  const open = openEffects.has(effect.id);
  const wrap = document.createElement('div');
  wrap.className = 'fx-entry' + (audio ? ' audio' : '') + (open ? ' open' : '') +
    (effect.enabled === false ? ' off' : '') + (err ? ' err' : '');

  const row = document.createElement('div');
  row.className = 'fx-entry-head';

  const twirl = document.createElement('button');
  twirl.className = 'tl-mini fx-twirl';
  twirl.textContent = open ? '▾' : '▸';
  twirl.title = 'show this effect’s parameters';
  twirl.onclick = () => {
    if (open) openEffects.delete(effect.id);
    else openEffects.add(effect.id);
    renderInspector();
  };

  const on = document.createElement('input');
  on.type = 'checkbox';
  on.className = 'fx-on';
  on.checked = effect.enabled !== false;
  on.title = 'bypass this effect';
  on.onchange = () => {
    history.record(comp, () => { effect.enabled = on.checked; });
    onModelChange({ structural: true });
  };

  const badge = effectGrip(clip, [effect], audio ? '♪' : effect.fxKind === 'custom' ? '✎' : 'ƒx');

  const name = document.createElement('input');
  name.className = 'fx-name';
  name.value = effect.name;
  name.title = 'effect name';
  name.addEventListener('keydown', (e) => e.stopPropagation());
  name.addEventListener('change', () => {
    history.record(comp, () => { effect.name = name.value.trim() || effect.name; });
    onModelChange({ structural: false });
  });

  const move = (dir) => {
    const b = document.createElement('button');
    b.className = 'tl-mini';
    b.textContent = dir < 0 ? '▲' : '▼';
    b.title = dir < 0 ? 'apply earlier' : 'apply later';
    // Order matters within a chain, not across them: an audio effect steps
    // past its audio neighbours and leaves the shaders where they are.
    const list = audio ? audioEffectsOf(clip) : visualEffectsOf(clip);
    const i = list.indexOf(effect);
    b.disabled = i + dir < 0 || i + dir >= list.length;
    b.onclick = () => {
      history.record(comp, () => {
        const arr = clip.effects;
        const a = arr.indexOf(effect);
        const c = arr.indexOf(list[i + dir]);
        [arr[a], arr[c]] = [arr[c], arr[a]];
      });
      onModelChange({ structural: true });
    };
    return b;
  };

  const del = document.createElement('button');
  del.className = 'tl-mini insp-del';
  del.textContent = '✕';
  del.title = 'remove this effect';
  del.onclick = () => removeEffect(clip, effect);

  const more = document.createElement('button');
  const hasDefaults = !!userDefaultsFor(effect);
  more.className = 'tl-mini fx-defaults' + (hasDefaults ? ' has-defaults' : '');
  more.textContent = '⋯';
  more.title = hasDefaults
    ? `defaults — new ${effect.name} effects start from your saved values`
    : 'defaults — save these values as the starting point for new copies of this effect';
  more.onclick = () => effectDefaultsMenu(clip, effect, more);

  row.append(twirl, on, badge, name, move(-1), move(1), more, del);
  wrap.appendChild(row);

  if (!open) return wrap;

  if (err) {
    const e = document.createElement('div');
    e.className = 'layer-error';
    e.textContent = err;
    wrap.appendChild(e);
  }
  const body = document.createElement('div');
  body.className = 'fx-entry-body';
  if (effect.fxKind === 'custom') renderCustomEditor(clip, effect, body);
  // A newly created title can be edited before its first GPU frame.
  const textures = spec?.runtime?.preset?.textures ??
    (effect.path === STAMP_PRESET_PATH ? [{ name: 'Stamp' }] : []);
  if (textures.length) renderOverlayControls(clip, effect, textures, body);
  if (audio) {
    const adef = audioEffectDef(effect.audioId);
    if (adef?.widget) body.appendChild(audioCurveWidget(clip, effect, adef));
  }

  const defs = effectPropDefs(clip, effect);
  if (defs.length) {
    const params = document.createElement('div');
    params.className = 'insp-params';
    for (const def of defs) addParamRow(params, clip, def);
    body.appendChild(params);
  } else if (!err && !audio) {
    const ld = document.createElement('div');
    ld.className = 'insp-note';
    ld.textContent = 'loading parameters…';
    body.appendChild(ld);
  }
  wrap.appendChild(body);
  return wrap;
}

/**
 * The draggable frequency-response plot for a filter or EQ. It reads and
 * writes the very same PropTracks the sliders below it do — so a handle
 * drag lands on a keyframe when the parameter is animated, respects the
 * driver, and undoes as one step.
 */
function audioCurveWidget(clip, effect, adef) {
  const keyOf = (name) => effectPropKey(effect.id, name);
  const metaOf = (name) => adef.params.find((p) => p.name === name) ?? { min: 0, max: 1, step: 0.001 };
  let tFrozen = null;
  const io = {
    get: (name) => valueAt(clip, keyOf(name)),
    meta: metaOf,
    // One undo step per drag, and — like a slider drag — keyframes land at
    // the time the drag started rather than smearing across a moving
    // playhead.
    begin: () => { tFrozen = relTime(clip); history.begin(comp); },
    set: (name, v) => {
      const key = keyOf(name);
      setPropValueLive(clip, key, v, tFrozen);
      syncInspRow(key, v);
    },
    commit: () => {
      tFrozen = null;
      history.commit(comp);
      onModelChange({ structural: false });
    },
  };
  const w = responseWidget(adef.widget, io);
  // Animated or driven parameters make the curve move on its own.
  const live = adef.widget.bands.some((b) => [b.freq, b.q, b.gain]
    .filter(Boolean)
    .some((n) => {
      const p = getProp(clip, keyOf(n));
      return p?.anim || p?.driver?.enabled;
    }));
  inspWidgets.push({ redraw: w.redraw, live });
  return w.el;
}

function removeEffect(clip, effect) {
  history.record(comp, () => {
    clip.effects = effectsOf(clip).filter((e) => e !== effect);
  });
  onModelChange({ structural: true });   // gcEffectState frees the runtime
  setStatus(`removed ${effect.name}`);
}

/* A log slider's travel is the exponent, not the value: 20 Hz–20 kHz on a
 * linear track spends nine tenths of its length above 2 kHz. `toPos` /
 * `fromPos` convert, and everything else (keyframes, the number box, the
 * model) keeps working in real units. */
function sliderScale(def) {
  const lin = { toPos: (v) => v, fromPos: (p) => p, log: false };
  if (def.scale === 'cubic' && def.max > def.min) {
    // Centred cubic: fine control around the middle of the range, the
    // full reach still at the ends (camera props — scene units vary wildly).
    const c = (def.min + def.max) / 2, h = (def.max - def.min) / 2;
    const step = def.step || 0.001;
    return {
      log: true,   // the slider runs in normalized 0..1 positions
      toPos: (v) => 0.5 + 0.5 * Math.cbrt(clamp((v - c) / h, -1, 1)),
      fromPos: (p) => {
        const u = clamp(p, 0, 1) * 2 - 1;
        return clamp(Math.round((c + h * u * u * u) / step) * step, def.min, def.max);
      },
    };
  }
  if (def.scale !== 'log' || !(def.min > 0) || !(def.max > def.min)) return lin;
  const k = Math.log(def.max / def.min);
  return {
    log: true,
    toPos: (v) => Math.log(clamp(v, def.min, def.max) / def.min) / k,
    fromPos: (p) => {
      const v = def.min * Math.exp(clamp(p, 0, 1) * k);
      const step = def.step || 0.001;
      return clamp(Math.round(v / step) * step, def.min, def.max);
    },
  };
}

/* Live handles on the rows of the current render, so a widget dragging a
 * value can move the matching slider without a full re-render. */
const inspRows = new Map();   // propKey -> {clip, slider, num, scale, keyBtn}

function syncInspRow(key, v) {
  const r = inspRows.get(key);
  if (!r) return;
  r.slider.value = String(r.scale.toPos(v));
  if (document.activeElement !== r.num) r.num.value = fmtVal(v);
}

/* One property's value changed — the panel's structure didn't, so bring the
 * row itself up to date instead of rebuilding around it. Nothing else in the
 * inspector reads a value: only the row's own slider, number box, and the ◆
 * that says whether the playhead sits on a keyframe. */
function syncInspProp(key) {
  const r = inspRows.get(key);
  if (!r) return;   // edited from the timeline, on a layer that isn't in focus
  syncInspRow(key, valueAt(r.clip, key));
  const prop = getProp(r.clip, key);
  r.keyBtn.classList.toggle('at-key',
    !!(prop?.anim && keyNear(prop, relTime(r.clip), 0.5 / comp.fps)));
  refreshInspWidgets();
}

function paramRow(clip, def) {
  const prop = getProp(clip, def.key);
  const anim = !!prop?.anim;
  const row = document.createElement('div');
  row.className = 'param-row kf';

  const label = document.createElement('label');
  label.textContent = def.label;
  // The tooltip carries what the shader author actually wrote, prefix and
  // all, for the rare case the trimmed name is ambiguous.
  label.title = `${def.fullLabel ?? def.label}${def.unit ? ` (${def.unit})` : ''}`;

  const scale = sliderScale(def);
  const slider = document.createElement('input');
  slider.type = 'range';
  if (scale.log) {
    slider.min = '0';
    slider.max = '1';
    slider.step = '0.0005';
  } else {
    slider.min = String(def.min);
    slider.max = String(def.max);
    slider.step = String(def.step || 0.001);
  }

  const num = document.createElement('input');
  num.type = 'number';
  num.className = 'val';
  num.step = String(def.step || 0.001);

  const v0 = valueAt(clip, def.key);
  slider.value = String(scale.toPos(v0));
  num.value = fmtVal(v0);

  const binding = { clip, key: def.key, slider, num, scale, dragging: false };
  if (anim) inspLive.push(binding);
  // Angles: a dial (see angleDial) replaces the plain slider, and the turn
  // count reads under the name.
  const dial = def.cyclic ? angleDial(clip, def, binding) : null;
  const sliderCell = dial ? dial.cell : slider;
  if (dial) row.classList.add('angle-row');

  slider.addEventListener('pointerdown', () => {
    binding.dragging = true;
    binding.tFrozen = relTime(clip);
    history.begin(comp);
  });
  slider.addEventListener('input', () => {
    // Param-only change — applied every frame by applyParams, no rebuild.
    const v = scale.fromPos(parseFloat(slider.value));
    // Not a pointer drag: arrow/Page/Home keys on the focused slider. Each
    // step is its own undoable, saved edit (it used to change the model
    // with no undo entry and no autosave).
    if (!binding.dragging) setPropValue(clip, def.key, v);
    else setPropValueLive(clip, def.key, v, binding.tFrozen);
    num.value = fmtVal(v);
    refreshInspWidgets();
  });
  const commitSlider = () => {
    if (!binding.dragging) return;
    binding.dragging = false;
    history.commit(comp);
    onModelChange({ structural: false, propKey: def.key });
  };
  slider.addEventListener('pointerup', commitSlider);
  slider.addEventListener('pointercancel', commitSlider);

  num.addEventListener('keydown', (e) => e.stopPropagation());
  num.addEventListener('change', () => {
    const v = parseFloat(num.value);
    if (Number.isNaN(v)) return;
    setPropValue(clip, def.key, v);
  });

  const sw = document.createElement('button');
  sw.className = 'tl-stopwatch' + (anim ? ' on' : '');
  sw.textContent = '⏱';
  sw.title = anim ? 'animating — click to freeze' : 'animate this property';
  sw.addEventListener('click', () => toggleAnim(clip, def.key));

  const keyBtn = document.createElement('button');
  keyBtn.className = 'tl-mini tl-kf-toggle';
  const atKey = anim && prop && keyNear(prop, relTime(clip), 0.5 / comp.fps);
  keyBtn.textContent = '◆';
  keyBtn.classList.toggle('at-key', !!atKey);
  keyBtn.title = 'add / remove keyframe at playhead';
  keyBtn.addEventListener('click', () => toggleKey(clip, def.key));

  inspRows.set(def.key, { clip, slider, num, scale: binding.scale, keyBtn });

  const drv = document.createElement('button');
  drv.className = 'tl-mini drv-toggle' + (prop?.driver?.enabled ? ' on' : '');
  drv.textContent = '∿';
  drv.title = prop?.driver
    ? 'driver settings'
    : 'drive this value with an oscillator or audio (beats, levels)';
  drv.addEventListener('click', () => toggleDriver(clip, def));

  let labelCell = label;
  if (dial) {
    labelCell = document.createElement('div');
    labelCell.className = 'angle-label';
    labelCell.append(label, dial.sub);
  }
  row.append(sw, labelCell, sliderCell, num, keyBtn);
  if (!def.noDriver) row.appendChild(drv);
  return row;
}

/* ---- angles ------------------------------------------------------------
 * Rotation-like properties are unbounded degrees: 720 is two full turns,
 * and keyframing 0 → 720 spins twice. A bounded slider can't say that, so
 * a cyclic row gets a dial: 0° at the top, clockwise positive (like the
 * canvas), the arc showing the angle within the current turn and the
 * number of whole turns in the middle. Dragging around it keeps counting
 * past a full circle (Shift: a tenth of the speed); a press away from the
 * handle lands on that angle within the current turn. Wheel / arrow keys
 * step 1° (Shift 15°); double-click resets. The number box keeps the total
 * in degrees and the line under the name spells it out: "2 turns + 45°". */
const wrap180 = (v) => ((((v + 180) % 360) + 360) % 360) - 180;

/** v → whole turns (toward zero) and the remainder, e.g. 765 → {2, 45}, -400 → {-1, -40}. */
function splitTurns(v) {
  const turns = Math.trunc(v / 360);
  let rest = +(v - turns * 360).toFixed(2);
  if (Math.abs(rest) >= 360) rest = 0;
  return { turns, rest };
}

function fmtTurns(v) {
  const { turns, rest } = splitTurns(v);
  const deg = `${+Math.abs(rest).toFixed(1)}°`;
  if (!turns) return `${rest < 0 ? '−' : ''}${deg}`;
  const n = Math.abs(turns);
  const sign = turns < 0 ? '−' : '';
  return `${sign}${n} turn${n > 1 ? 's' : ''}${rest ? ` ${rest < 0 ? '−' : '+'} ${deg}` : ''}`;
}

const SVG_NS = 'http://www.w3.org/2000/svg';
const DIAL = 44, DIAL_R = 17;   // px: the face, and the ring radius

function angleDial(clip, def, binding) {
  const { slider, num } = binding;
  slider.hidden = true;   // kept as the binding's live target; the dial draws

  const cell = document.createElement('div');
  cell.className = 'angle-dial';
  cell.tabIndex = 0;
  cell.setAttribute('role', 'slider');
  cell.setAttribute('aria-label', def.label);
  cell.title = 'drag around to rotate — keeps counting past a full turn · Shift: fine · double-click: reset';

  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', `${-DIAL / 2} ${-DIAL / 2} ${DIAL} ${DIAL}`);
  svg.setAttribute('width', DIAL);
  svg.setAttribute('height', DIAL);
  const el = (tag, attrs) => {
    const n = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    svg.append(n);
    return n;
  };
  el('circle', { r: DIAL_R, class: 'ad-track' });
  for (let i = 0; i < 4; i++) {   // quarter ticks; the top one marks 0°
    const t = (i * Math.PI) / 2;
    const inner = DIAL_R - (i ? 3 : 5);
    el('line', {
      x1: Math.sin(t) * inner, y1: -Math.cos(t) * inner,
      x2: Math.sin(t) * (DIAL_R + 1), y2: -Math.cos(t) * (DIAL_R + 1),
      class: i ? 'ad-tick' : 'ad-tick zero',
    });
  }
  const arc = el('path', { class: 'ad-arc' });
  const hub = el('circle', { r: 1.75, class: 'ad-hub' });   // the centre, while no turn count sits there
  const knob = el('circle', { r: 3.5, class: 'ad-knob' });
  const count = el('text', { x: 0, y: 0, class: 'ad-count', 'text-anchor': 'middle', 'dominant-baseline': 'central' });
  cell.append(svg, slider);

  const sub = document.createElement('span');
  sub.className = 'angle-sub';

  const pt = (deg, r) => [Math.sin((deg * Math.PI) / 180) * r, -Math.cos((deg * Math.PI) / 180) * r];
  const show = (v) => {
    const { turns, rest } = splitTurns(v);
    // The arc runs from 0° to the angle within this turn, the way it went.
    const [x, y] = pt(rest, DIAL_R);
    if (Math.abs(rest) < 0.05) arc.setAttribute('d', '');
    else {
      const large = Math.abs(rest) > 180 ? 1 : 0;
      arc.setAttribute('d', `M 0 ${-DIAL_R} A ${DIAL_R} ${DIAL_R} 0 ${large} ${rest > 0 ? 1 : 0} ${x} ${y}`);
    }
    hub.style.display = turns ? 'none' : '';
    knob.setAttribute('cx', x);
    knob.setAttribute('cy', y);
    count.textContent = turns ? `${turns < 0 ? '−' : ''}${Math.abs(turns)}×` : '';
    sub.textContent = turns ? fmtTurns(v) : '';
    cell.setAttribute('aria-valuenow', String(v));
    cell.setAttribute('aria-valuetext', fmtTurns(v));
  };
  // Live updates (playback, undo, driver) go through the binding's scale.
  binding.scale = { toPos: (v) => { show(v); return wrap180(v); }, fromPos: (p) => p, log: false };
  show(valueAt(clip, def.key));

  const commit = (v) => {
    setPropValue(clip, def.key, v);
    num.value = fmtVal(v);
    show(v);
  };
  const centre = () => {
    const r = svg.getBoundingClientRect();
    return [r.left + r.width / 2, r.top + r.height / 2];
  };
  // Pointer angle around the dial's centre, degrees clockwise from the top.
  const angleOf = (e) => {
    const [cx, cy] = centre();
    const dx = e.clientX - cx, dy = e.clientY - cy;
    return { a: (Math.atan2(dx, -dy) * 180) / Math.PI, d: Math.hypot(dx, dy) };
  };

  let drag = null;
  cell.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    cell.focus();
    cell.setPointerCapture(e.pointerId);
    const v0 = valueAt(clip, def.key);
    const { a, d } = angleOf(e);
    // On the handle: drag from the current value. Elsewhere on the face:
    // land on that angle within this turn (the nearer way round).
    const [cx, cy] = centre();
    const [kx, ky] = pt(splitTurns(v0).rest, DIAL_R);
    const onKnob = Math.hypot(e.clientX - (cx + kx), e.clientY - (cy + ky)) <= 7;
    const start = !onKnob && d > 6 ? +(v0 + wrap180(a - v0)).toFixed(2) : v0;
    drag = { last: a, v: start, t: relTime(clip) };
    binding.dragging = true;
    binding.tFrozen = drag.t;
    history.begin(comp);
    setPropValueLive(clip, def.key, start, drag.t);
    num.value = fmtVal(start);
    show(start);
    cell.classList.add('dragging');
  });
  cell.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const { a, d } = angleOf(e);
    if (d < 4) return;   // too near the centre: the angle is noise
    // Unwrapped step since the last move, so circling keeps adding turns.
    const step = wrap180(a - drag.last) * (e.shiftKey ? 0.1 : 1);
    drag.last = a;
    drag.v = +(drag.v + step).toFixed(2);
    setPropValueLive(clip, def.key, drag.v, drag.t);
    num.value = fmtVal(drag.v);
    show(drag.v);
    refreshInspWidgets();
  });
  const end = () => {
    if (!drag) return;
    drag = null;
    binding.dragging = false;
    cell.classList.remove('dragging');
    history.commit(comp);
    onModelChange({ structural: false, propKey: def.key });
  };
  cell.addEventListener('pointerup', end);
  cell.addEventListener('pointercancel', end);
  cell.addEventListener('dblclick', () => commit(def.def ?? 0));
  cell.addEventListener('wheel', (e) => {
    e.preventDefault();
    const v0 = valueAt(clip, def.key);
    commit(+(v0 + (e.deltaY < 0 ? 1 : -1) * (e.shiftKey ? 15 : 1)).toFixed(2));
  }, { passive: false });
  cell.addEventListener('keydown', (e) => {
    const dir = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[e.key];
    if (!dir) return;
    e.preventDefault();
    e.stopPropagation();
    commit(+(valueAt(clip, def.key) + dir * (e.shiftKey ? 15 : 1)).toFixed(2));
  });
  num.addEventListener('change', () => {
    const v = parseFloat(num.value);
    if (!Number.isNaN(v)) show(v);
  });
  return { cell, sub };
}

/* ---- driver editor --------------------------------------------------- */

const openDrivers = new Set();   // `${clipId}:${propKey}` panels twirled open

function toggleDriver(clip, def) {
  const id = `${clip.id}:${def.key}`;
  const prop = getOrCreateProp(clip, def.key);
  if (!prop) return;
  if (!prop.driver) {
    history.record(comp, () => { prop.driver = newDriver(def); });
    openDrivers.add(id);
    scheduleSave();
  } else if (openDrivers.has(id)) {
    openDrivers.delete(id);
  } else {
    openDrivers.add(id);
  }
  renderInspector();
}

/** The twirled-open editor under a driven property's row. */
function driverPanel(clip, def) {
  const id = `${clip.id}:${def.key}`;
  if (!openDrivers.has(id)) return null;
  const prop = getProp(clip, def.key);
  const d = prop?.driver;
  if (!d) return null;

  const panel = document.createElement('div');
  panel.className = 'driver-panel';

  // One labeled control. `set` mutates the driver inside one undo step;
  // pass rerender for edits that change which fields are visible.
  const field = (labelText, input) => {
    const l = document.createElement('label');
    l.append(labelText, input);
    return l;
  };
  const numF = (labelText, key, step, title = '') => {
    const inp = document.createElement('input');
    inp.type = 'number';
    inp.step = String(step);
    inp.value = fmtVal(d[key] ?? 0);
    inp.title = title;
    inp.addEventListener('keydown', (e) => e.stopPropagation());
    inp.addEventListener('change', () => {
      const v = parseFloat(inp.value);
      if (Number.isNaN(v)) return;
      history.record(comp, () => { d[key] = v; });
      scheduleSave();
    });
    return field(labelText, inp);
  };
  const selF = (labelText, key, options, { rerender = false, title = '' } = {}) => {
    const sel = document.createElement('select');
    for (const [val, lab] of options) {
      const o = document.createElement('option');
      o.value = val;
      o.textContent = lab;
      sel.appendChild(o);
    }
    sel.value = d[key];
    sel.title = title;
    sel.addEventListener('change', () => {
      history.record(comp, () => { d[key] = sel.value; });
      scheduleSave();
      syncAudioDrive();
      if (rerender) renderInspector();
    });
    return field(labelText, sel);
  };

  /* row 1: enable / source / combine mode / remove */
  const top = document.createElement('div');
  top.className = 'drv-row';
  const en = document.createElement('input');
  en.type = 'checkbox';
  en.checked = d.enabled !== false;
  en.addEventListener('change', () => {
    history.record(comp, () => { d.enabled = en.checked; });
    scheduleSave();
    syncAudioDrive();
    renderInspector();
  });
  top.appendChild(field(en, ' on'));
  // Source select seeds track defaults on first switch: the headline use
  // is "pin this prop to the tracked object", which is replace + absolute
  // at 1:1 — the osc-sized amount default would scale coordinates.
  const srcSel = document.createElement('select');
  for (const [val, lab] of [['osc', 'Oscillator'], ['audio', 'Audio'], ['track', 'Tracker']]) {
    const o = document.createElement('option');
    o.value = val;
    o.textContent = lab;
    srcSel.appendChild(o);
  }
  srcSel.value = d.source;
  srcSel.addEventListener('change', () => {
    history.record(comp, () => {
      d.source = srcSel.value;
      if (d.source === 'track' && d.channel == null) {
        d.trackClipId ??= allClipsBottomUp(comp, 'track').at(-1)?.id ?? null;
        d.channel = ['x', 'y', 'rot'].includes(def.key) ? def.key
          : def.key.startsWith('scale') ? 'scale' : 'x';
        d.trackRef = 'abs';
        d.mode = 'replace';
        d.amount = 1;
        d.offset = 0;
      }
    });
    scheduleSave();
    syncAudioDrive();
    renderInspector();
  });
  top.appendChild(field('src', srcSel));
  top.appendChild(selF('mode', 'mode', DRIVER_MODES,
    { title: 'add: base + delta (property units)\nmultiply: base × (1 + delta %)\nreplace: ignore keyframes' }));
  const del = document.createElement('button');
  del.className = 'mn-del';
  del.textContent = '✕';
  del.title = 'remove this driver';
  del.addEventListener('click', () => {
    history.record(comp, () => { delete prop.driver; });
    openDrivers.delete(id);
    scheduleSave();
    renderInspector();
  });
  top.appendChild(del);
  panel.appendChild(top);

  /* row 2: the source's own params */
  const srcRow = document.createElement('div');
  srcRow.className = 'drv-row';
  if (d.source === 'track') {
    const trackers = allClipsBottomUp(comp, 'track');
    const trkSel = document.createElement('select');
    for (const c of trackers) {
      const o = document.createElement('option');
      o.value = c.id;
      o.textContent = c.name;
      trkSel.appendChild(o);
    }
    if (!trackers.some((c) => c.id === d.trackClipId)) {
      const o = document.createElement('option');
      o.value = '';
      o.textContent = trackers.length ? '— choose —' : '(no trackers)';
      trkSel.prepend(o);
      trkSel.value = '';
    } else {
      trkSel.value = d.trackClipId;
    }
    trkSel.title = 'the tracker-null layer to read (SAM roto → ＋Tracker creates one)';
    trkSel.addEventListener('change', () => {
      history.record(comp, () => { d.trackClipId = trkSel.value || null; });
      scheduleSave();
    });
    srcRow.appendChild(field('layer', trkSel));
    srcRow.appendChild(selF('chan', 'channel', DRIVER_TRACK_CHANNELS,
      { title: 'which tracked channel drives this property' }));
    srcRow.appendChild(selF('ref', 'trackRef', DRIVER_TRACK_REFS, {
      title: 'absolute: the tracker’s value itself (pin with replace)\n'
        + 'motion: change since the track’s start (ride along with add)',
    }));
  } else if (d.source === 'audio') {
    srcRow.appendChild(selF('band', 'band', DRIVER_BANDS));
    srcRow.appendChild(selF('follow', 'follow', DRIVER_FOLLOWS, {
      rerender: true,
      title: 'level: track the band’s loudness\nbeat: pulse on detected onsets',
    }));
    if (d.follow === 'beat') {
      srcRow.appendChild(numF('sense', 'sensitivity', 0.1,
        'onset threshold vs. the running average — higher = fewer, stronger beats'));
      srcRow.appendChild(numF('decay', 'decay', 0.05, 'pulse fade-out (seconds)'));
    } else {
      srcRow.appendChild(numF('release', 'release', 0.05,
        'how long the value hangs after a loud moment (seconds)'));
    }
  } else {
    srcRow.appendChild(selF('wave', 'wave', DRIVER_WAVES, { rerender: true }));
    srcRow.appendChild(numF('freq', 'freq', 0.1, 'cycles per second'));
    srcRow.appendChild(numF('phase', 'phase', 0.05, 'cycle offset (1 = one full cycle)'));
    if (['square', 'pulse', 'flicker', 'sparks'].includes(d.wave))
      srcRow.appendChild(numF('width', 'width', 0.05,
        d.wave === 'flicker' ? 'chance each cycle is on (0..1)'
          : d.wave === 'sparks' ? 'chance a spark fires each cycle (0..1)'
            : 'duty cycle 0..1'));
  }
  panel.appendChild(srcRow);

  /* row 3: mapping */
  const mapRow = document.createElement('div');
  mapRow.className = 'drv-row';
  mapRow.appendChild(numF('amount', 'amount', def.step || 1,
    d.source === 'track' ? 'multiplier on the tracked channel (1 = as tracked)'
      : d.mode === 'multiply' ? 'signal swing in percent of the base value'
        : `signal swing in ${def.unit || 'property units'}`));
  mapRow.appendChild(numF('offset', 'offset', def.step || 1, 'constant added to the swing'));
  panel.appendChild(mapRow);

  if (d.source === 'audio') {
    const hint = document.createElement('div');
    hint.className = 'drv-hint';
    hint.textContent = driverHintText();
    panel.appendChild(hint);
  } else if (d.source === 'track') {
    const hint = document.createElement('div');
    hint.className = 'drv-hint';
    hint.textContent = allClipsBottomUp(comp, 'track').length
      ? 'replace + absolute pins this prop to the tracker; add + motion rides its movement on top of your own keyframes'
      : 'no tracker layers yet — SAM roto (Pick object) → Analyze → ＋Tracker creates one';
    panel.appendChild(hint);
  }

  return panel;
}

function renderCustomEditor(clip, effect, parent) {
  const editor = document.createElement('div');
  editor.className = 'layer-editor';

  const sed = makeShaderEditor({
    value: editorDrafts.get(effect.id) ?? effect.source ?? '',
    onInput: (text) => editorDrafts.set(effect.id, text),
  });
  sed.el.classList.add('sed-inspector');

  const row = document.createElement('div');
  row.className = 'editor-actions';
  const compile = document.createElement('button');
  compile.className = 'btn';
  compile.textContent = 'Compile';
  compile.onclick = () => {
    editorDrafts.delete(effect.id);
    compileCustomEffect(clip, effect, sed.getValue());
  };
  const revert = document.createElement('button');
  revert.className = 'btn';
  revert.textContent = 'Revert';
  revert.title = 'discard edits since last compile';
  revert.onclick = () => {
    editorDrafts.delete(effect.id);
    sed.setValue(effect.source ?? '');
  };
  const expand = document.createElement('button');
  expand.className = 'btn';
  expand.textContent = '⛶';
  expand.title = 'open the full-screen editor (with cheat sheet)';
  expand.onclick = () => openShaderModal(clip, effect);

  const nameInput = document.createElement('input');
  nameInput.type = 'text';
  nameInput.className = 'save-name';
  nameInput.placeholder = 'name…';
  nameInput.value = effect.savedName ?? '';
  nameInput.addEventListener('keydown', (e) => e.stopPropagation());

  const save = document.createElement('button');
  save.className = 'btn';
  save.textContent = 'Save';
  save.title = 'save this shader to the browser; it appears under "saved shaders" in the add menu';
  save.onclick = () => {
    const name = nameInput.value.trim();
    if (!name) { setStatus('give the shader a name to save it'); nameInput.focus(); return; }
    const saves = loadSaved();
    saves[name] = { source: sed.getValue(), savedAt: new Date().toISOString() };
    storeSaved(saves);
    effect.savedName = name;
    scheduleSave();
    setStatus(`saved '${name}' to this browser`);
  };

  const forget = document.createElement('button');
  forget.className = 'btn';
  forget.textContent = 'Forget';
  forget.title = 'delete this saved shader from localStorage (the effect keeps running)';
  forget.hidden = !effect.savedName;
  forget.onclick = async () => {
    if (!effect.savedName) return;
    const ok = await confirmDialog({
      title: `Delete saved shader '${effect.savedName}'?`,
      message: 'It disappears from the add-effect menu in this browser. Clips already using it keep their own copy of the code.',
      confirmLabel: 'Delete shader',
    });
    if (!ok) return;
    const saves = loadSaved();
    delete saves[effect.savedName];
    storeSaved(saves);
    setStatus(`forgot saved shader '${effect.savedName}'`);
    effect.savedName = null;
    renderInspector();
  };

  row.append(compile, revert, expand, nameInput, save, forget);
  editor.append(sed.el, row);
  (parent ?? inspectorEl).appendChild(editor);
}

/** Full-screen shader editor modal with the slang cheat sheet. */
function openShaderModal(clip, effect) {
  document.querySelector('.sed-modal')?.remove();
  const wrap = document.createElement('div');
  wrap.className = 'modal-wrap sed-modal';
  wrap.innerHTML = `
    <div class="sed-frame">
      <div class="sed-head">
        <span class="sed-title"></span>
        <span class="sed-status"></span>
        <button class="btn" data-a="compile">Compile</button>
        <button class="btn" data-a="cheat">? Cheat sheet</button>
        <button class="btn" data-a="close">✕ Close</button>
      </div>
      <div class="sed-main">
        <div class="sed-slot"></div>
        <aside class="sed-cheat">${CHEAT_HTML}</aside>
      </div>
    </div>`;
  const statusEl2 = wrap.querySelector('.sed-status');
  wrap.querySelector('.sed-title').textContent = `✎ ${clip.name} › ${effect.name}`;
  const sed = makeShaderEditor({
    value: editorDrafts.get(effect.id) ?? effect.source ?? '',
    onInput: (text) => editorDrafts.set(effect.id, text),
  });
  sed.el.classList.add('sed-full');
  wrap.querySelector('.sed-slot').appendChild(sed.el);

  const close = () => {
    wrap.remove();
    document.removeEventListener('keydown', onKey);
    renderInspector();          // inspector editor picks up the draft
  };
  const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); close(); } };
  document.addEventListener('keydown', onKey);

  wrap.querySelector('[data-a=close]').addEventListener('click', close);
  wrap.querySelector('[data-a=cheat]').addEventListener('click', () => {
    wrap.querySelector('.sed-cheat').classList.toggle('hidden');
  });
  wrap.querySelector('[data-a=compile]').addEventListener('click', async () => {
    statusEl2.textContent = 'compiling…';
    editorDrafts.delete(effect.id);
    await compileCustomEffect(clip, effect, sed.getValue());
    const spec = fxSpecs.get(effect.id);
    const err = spec?.error || spec?.lastCompileError;
    statusEl2.textContent = err ? `✗ ${err.split('\n')[0].slice(0, 120)}` : '✓ compiled';
    statusEl2.classList.toggle('err', !!err);
  });
  document.body.appendChild(wrap);
  sed.textarea.focus();
}

function renderOverlayControls(clip, effect, textures, parent) {
  for (const tex of textures) {
    const texName = tex.name;
    const oc = document.createElement('div');
    oc.className = 'overlay-controls';
    const state = effect.overlay?.[texName]?.kind === 'text'
      ? effect.overlay[texName].state
      : { ...DEFAULT_TITLE, text: '' };

    const imgBtn = document.createElement('button');
    imgBtn.className = 'btn';
    imgBtn.textContent = 'Image…';
    imgBtn.title = `use an image as the ${texName} texture`;
    imgBtn.onclick = () => {
      stampPickTarget = { clipId: clip.id, effectId: effect.id, texName };
      stampFileInput.click();
    };

    const textInput = document.createElement('input');
    textInput.type = 'text';
    textInput.className = 'overlay-text';
    textInput.placeholder = 'type a title…';
    textInput.value = state.text ?? '';
    textInput.addEventListener('keydown', (e) => e.stopPropagation());

    const sizeInput = document.createElement('input');
    sizeInput.type = 'number';
    sizeInput.className = 'overlay-size';
    sizeInput.min = '12'; sizeInput.max = '400'; sizeInput.step = '4';
    sizeInput.value = String(state.sizePx);
    sizeInput.title = 'font size (px)';
    sizeInput.addEventListener('keydown', (e) => e.stopPropagation());

    const colorInput = document.createElement('input');
    colorInput.type = 'color';
    colorInput.value = state.color;
    colorInput.title = 'text color';

    const fontSel = document.createElement('select');
    for (const f of ['Arial', 'Georgia', 'Impact', 'Courier New', 'Trebuchet MS']) {
      const o = document.createElement('option');
      o.value = f; o.textContent = f;
      if (f === state.font) o.selected = true;
      fontSel.appendChild(o);
    }

    const outlineLabel = document.createElement('label');
    const outline = document.createElement('input');
    outline.type = 'checkbox';
    outline.checked = state.outline;
    outlineLabel.append(outline, 'outline');

    const applyText = () => {
      const s = {
        text: textInput.value,
        font: fontSel.value,
        sizePx: Math.max(12, parseFloat(sizeInput.value) || 96),
        color: colorInput.value,
        outline: outline.checked,
      };
      if (!s.text.trim()) return;
      applyOverlaySource(clip, effect, texName, renderTitleCanvas(s), { kind: 'text', state: s });
    };
    textInput.addEventListener('change', applyText);
    sizeInput.addEventListener('change', applyText);
    colorInput.addEventListener('change', applyText);
    fontSel.addEventListener('change', applyText);
    outline.addEventListener('change', applyText);

    oc.append(imgBtn, textInput, sizeInput, colorInput, fontSel, outlineLabel);
    (parent ?? inspectorEl).appendChild(oc);
  }
}

const MASK_BLEND_MODES = ['add', 'subtract', 'multiply', 'max', 'min'];
const MASK_KIND_LABEL = { paint: 'Paint', key: 'Color key', layer: 'Layer matte', roto: 'AI roto' };

/** Uniform access to a clip's mask stack. Both kinds keep the live stack in
 * clipMasks; what differs is who owns the GPU state and what the mask
 * means — an fx clip's mask gates its whole effect group (engine-owned,
 * built on the group head), a media clip's cuts its alpha (app-owned). */
function maskContextFor(clip) {
  const common = {
    state: () => clipMasks.get(clip.id) ?? null,
    ensure() {
      let st = clipMasks.get(clip.id);
      if (!st) {
        st = { opacity: 1, invert: false, nodes: [] };
        clipMasks.set(clip.id, st);
      }
      return st;
    },
    clear() {
      destroyClipMask(clip.id);
      clip.mask = null;
      markChainDirty(clip.id);
    },
  };
  if (clip.kind === 'fx') {
    return {
      ...common,
      structure() { chainDirty = true; },
      setOpts(o) { fx.setGroupMaskOptions(clip.id, o); },
      keySelfDefault: null,      // key nodes sample the group's input
    };
  }
  return {
    ...common,
    structure() { buildMediaMaskGpu(clip.id); },
    setOpts() {},                // compositor reads the live maskState each frame
    keySelfDefault: clip.id,     // key nodes key the clip's own pixels
  };
}

function maskSourceOptions(selfId) {
  const out = [];
  for (const tr of comp.tracks)
    for (const c of tr.clips)
      if (c.kind === 'media')
        out.push({ id: c.id, label: c.id === selfId ? 'this clip' : (c.name ?? 'clip') });
  return out;
}

/** The SAM engine's working controls, shared by the mask-section roto row
 * and the standalone Track section (same node machinery, two workflows). */
function samRotoControls(clip, ctx, node) {
  const editing = rotoEdit?.nodeId === node.id;
  const running = rotoJob?.nodeId === node.id;

  // Text guidance: re-detected on every analyzed frame, so it holds the
  // object across the whole clip; clicks refine it where it drifts.
  const q = document.createElement('input');
  q.type = 'text';
  q.className = 'mn-roto-query';
  q.placeholder = 'find by text — “the girl in the red dress”';
  q.value = node.query ?? '';
  q.disabled = running;
  q.title = 'describe the object; found again on every frame during Analyze. Enter previews on this frame.';
  const commitQuery = () => {
    const v = q.value.trim() || null;
    if (v !== (node.query ?? null)) {
      node.query = v;
      if (rotoEmbCache) rotoEmbCache.lowRes = null;   // stale steering from the old query
      scheduleSave();
      return true;
    }
    return false;
  };
  q.addEventListener('keydown', (e) => {
    e.stopPropagation();   // space/arrow app shortcuts must not fire while typing
    if (e.key === 'Enter') {
      commitQuery();
      if (rotoEdit?.nodeId === node.id) updateRotoOverlay();
      else startRotoEdit(clip, node);   // shows the overlay + runs the preview
    }
  });
  q.onchange = () => { if (commitQuery()) renderInspector(); };

  const pickBtn = document.createElement('button');
  pickBtn.className = 'btn' + (editing ? ' active' : '');
  pickBtn.textContent = editing ? 'Done' : '✎ Pick';
  pickBtn.title = node.seq
    ? 'touch up the analyzed track — scrub anywhere and paint corrections (Alt = background); each frame saves in place'
    : 'click or paint the object in the preview (Alt = background); repeat on other frames to correct drift';
  pickBtn.disabled = running || !node.sourceClipId;
  pickBtn.onclick = () => (editing ? stopRotoEdit() : startRotoEdit(clip, node));

  const anBtn = document.createElement('button');
  anBtn.className = 'btn' + (running ? ' recording' : '');
  anBtn.textContent = running ? '■ Cancel' : (node.seq ? 'Re-analyze' : 'Analyze');
  anBtn.title = 'track the object across the whole clip';
  anBtn.disabled = !running && !node.query?.trim()
    && !(node.prompts ?? []).some((g) => g.points.some((p) => p.label));
  anBtn.onclick = () => analyzeRotoNode(clip, ctx, node);

  // The cheap drift fix: when the track loses the subject partway, scrub
  // there, paint a corrective point (any frame's points become an
  // anchor), and re-track just the tail.
  const fromBtn = document.createElement('button');
  fromBtn.className = 'btn';
  fromBtn.textContent = 'Track from here ▸';
  fromBtn.title = 'redo the track from the current frame to the END of the clip — frames before it '
    + 'keep their analyzed masks. Scrub to where the track went wrong, paint corrective points '
    + '(they anchor the walk), then hit this. Cancel keeps both the re-tracked frames and the old tail.';
  fromBtn.disabled = running || !node.seq?.count;
  fromBtn.onclick = () => analyzeRotoSamNode(clip, ctx, node, { fromHere: true, fromT: tCur });

  // Motion tracking: bake the analyzed motion into a tracker-null layer
  // other layers can reference from their transform drivers.
  const hasTrkLayer = node.trackClipId
    && findClip(comp, node.trackClipId)?.clip.kind === 'track';
  const trkBtn = document.createElement('button');
  trkBtn.className = 'btn';
  trkBtn.textContent = hasTrkLayer ? '⌖ Update tracker' : '⌖ Tracker';
  trkBtn.title = 'bake the tracked motion (position, rotation, bounding-box scale) into a tracker-null '
    + 'layer. Reference it from any layer: open a transform property’s ~ driver, source: Tracker. '
    + 'Re-analyzing auto-updates an existing tracker.';
  trkBtn.disabled = running || !node.track?.samples?.some(Boolean);
  trkBtn.onclick = () => bakeTrackerLayer(node);

  const clearBtn = document.createElement('button');
  clearBtn.className = 'btn';
  clearBtn.textContent = 'Clear';
  clearBtn.title = 'forget the painted guidance, the analyzed frames, and the motion samples';
  clearBtn.disabled = running || (!(node.prompts ?? []).length && !node.seq);
  clearBtn.onclick = () => {
    stopRotoEdit();
    node.prompts = [];
    node.seq = null;
    node.track = null;
    if (rotoEmbCache) rotoEmbCache.lowRes = null;
    deleteRotoStorage(node);
    ctx.structure();
    scheduleSave();
    renderInspector();
  };

  // While picking: clear just the current frame's painted guidance.
  let clrFrame = null;
  if (editing) {
    const hitS = node.sourceClipId ? findClip(comp, node.sourceClipId) : null;
    const assetS = hitS && assets.get(hitS.clip.assetId);
    const info = hitS && assetS?.ready ? { node, clip: hitS.clip, asset: assetS } : null;
    const g = info ? rotoPromptGroupAt(info, tCur, false) : null;
    clrFrame = document.createElement('button');
    clrFrame.className = 'btn';
    clrFrame.textContent = 'Clear frame';
    clrFrame.title = 'remove the painted guidance on this frame only';
    clrFrame.disabled = !g?.points.length;
    clrFrame.onclick = () => {
      node.prompts = (node.prompts ?? []).filter((p) => p !== g);
      if (rotoEmbCache) rotoEmbCache.lowRes = null;
      scheduleSave();
      renderInspector();
      updateRotoOverlay();
    };
  }

  return { q, pickBtn, anBtn, fromBtn, trkBtn, clearBtn, clrFrame };
}

/* ---- motion-track section --------------------------------------------
 * Motion tracking is its OWN workflow, not a mask. The section drives a
 * hidden SAM roto node (trackOnly — never composes a matte, filtered out
 * of the Mask section) purely to produce node.track samples and the baked
 * tracker-null layer. */

function trackNodeFor(clip) {
  return clipMasks.get(clip.id)?.nodes?.find((n) => n.kind === 'roto' && n.trackOnly) ?? null;
}

function renderTrackSection(clip) {
  const ctx = maskContextFor(clip);
  const node = trackNodeFor(clip);
  const actions = [];
  if (!node) {
    actions.push(secBtn('＋Track motion',
      'pick an object with SAM and track its position, rotation and size across the clip '
      + '(pure tracking — the clip is not masked)', () => {
      collapsedSections.delete('trackmo');
      const st = ctx.ensure();
      const n = { ...newMaskNode('roto'), engine: 'sam', trackOnly: true, sourceClipId: clip.id };
      prepareMaskNode(n);
      st.nodes.push(n);
      ctx.structure();
      scheduleSave();
      renderInspector();
      startRotoEdit(clip, n);
    }));
  }
  const tracked = node?.track?.samples?.filter(Boolean).length ?? 0;
  const { sec, body, collapsed } = inspSection('trackmo', 'Track', {
    count: tracked, actions,
  });
  if (collapsed) { inspectorEl.appendChild(sec); return; }

  if (!node) {
    const note = document.createElement('div');
    note.className = 'insp-note';
    note.textContent = 'no motion track — ＋Track motion picks an object and follows it; '
      + '⌖ Tracker then bakes a null layer any transform can reference';
    body.appendChild(note);
  } else {
    const running = rotoJob?.nodeId === node.id;
    const c = samRotoControls(clip, ctx, node);
    const del = document.createElement('button');
    del.className = 'mn-del';
    del.textContent = '✕';
    del.title = 'remove the motion track (a baked tracker layer stays)';
    del.disabled = running;
    del.onclick = () => {
      if (rotoEdit?.nodeId === node.id) stopRotoEdit();
      if (rotoJob?.nodeId === node.id) rotoJob.cancel = true;
      deleteRotoStorage(node);
      const st = ctx.state();
      if (st) st.nodes = st.nodes.filter((n) => n !== node);
      ctx.structure();
      scheduleSave();
      renderInspector();
    };
    body.append(c.pickBtn, c.anBtn, c.fromBtn, c.trkBtn, c.clearBtn);
    if (c.clrFrame) body.appendChild(c.clrFrame);
    const status = document.createElement('div');
    status.className = 'mn-roto-status';
    status.dataset.node = node.id;
    status.textContent = rotoStatusText(node);
    body.append(c.q, status, del);
  }
  inspectorEl.appendChild(sec);
}

function renderMaskSection(clip) {
  const ctx = maskContextFor(clip);
  const state = ctx.state();
  const addNode = (kind, label, tip) => secBtn(label, tip, () => {
    collapsedSections.delete('mask');
    const st = ctx.ensure();
    const node = newMaskNode(kind);
    if (kind === 'key' || kind === 'roto') node.sourceClipId = ctx.keySelfDefault;
    prepareMaskNode(node);
    st.nodes.push(node);
    ctx.structure();
    scheduleSave();
    renderInspector();
    if (kind === 'paint') startMaskEdit(clip, node.id);
    // Straight into the workflow: pick the object, then Analyze.
    if (kind === 'roto' && node.sourceClipId) startRotoEdit(clip, node);
  });

  // Motion-track-only nodes live in the same stack but belong to the
  // Track section — the Mask section pretends they don't exist.
  const maskNodes = (state?.nodes ?? []).filter((n) => !n.trackOnly);

  // No hint in the header: three buttons already crowd it, and the
  // explanation reads better as a line in the empty body.
  const { sec, body, collapsed } = inspSection('mask', 'Mask', {
    count: maskNodes.length,
    actions: [
      addNode('paint', '＋Paint', 'paint a mask by hand'),
      addNode('key', '＋Key', clip.kind === 'media'
        ? 'green screen — key a color out of this clip'
        : 'chroma key — build the mask from a color'),
      addNode('layer', '＋Matte', "use another layer's alpha or luma as the mask"),
      addNode('roto', '＋Roto', clip.kind === 'media'
        ? 'AI matte — cut a subject out of this clip: automatic (BiRefNet) or pick a specific object (SAM)'
        : 'AI matte — cut a subject out of a media clip; these effects follow it'),
    ],
  });
  if (collapsed) { inspectorEl.appendChild(sec); return; }

  const mc = body;
  if (!maskNodes.length) {
    const note = document.createElement('div');
    note.className = 'insp-note';
    note.textContent = clip.kind === 'fx'
      ? 'no mask — these effects cover the whole frame'
      : 'no mask — paint, key a colour, or use another layer';
    mc.appendChild(note);
  }
  for (const node of maskNodes)
    mc.appendChild(maskNodeRow(clip, ctx, node));

  if (maskNodes.length) {
    // Edge post passes — composed on the GPU each frame, so the sliders
    // just write the live maskState (no rebuild needed).
    const edge = document.createElement('div');
    edge.className = 'mask-foot';
    edge.append(
      maskRange('expand', -64, 64, 1, () => state.expand ?? 0, (v) => {
        state.expand = v;
        scheduleSave();
      }),
      // 250 must match MASK_FEATHER_MAX in engine/blit.js.
      maskRange('feather', 0, 250, 1, () => state.feather ?? 0, (v) => {
        state.feather = v;
        scheduleSave();
      }));
    mc.appendChild(edge);

    const foot = document.createElement('div');
    foot.className = 'mask-foot';
    const rng = maskRange('opacity', 0, 1, 0.01, () => state.opacity ?? 1, (v) => {
      state.opacity = v;
      ctx.setOpts({ opacity: v });
      scheduleSave();
    });
    const invLabel = document.createElement('label');
    const inv = document.createElement('input');
    inv.type = 'checkbox';
    inv.checked = !!state.invert;
    inv.onchange = () => {
      state.invert = inv.checked;
      ctx.setOpts({ invert: inv.checked });
      scheduleSave();
    };
    invLabel.append(inv, 'invert');
    const removeAll = document.createElement('button');
    removeAll.className = 'btn';
    removeAll.textContent = 'Remove mask';
    removeAll.onclick = () => {
      stopMaskEdit();
      stopRotoEdit();
      for (const n of ctx.state()?.nodes ?? [])
        if (n.kind === 'roto') {
          if (rotoJob?.nodeId === n.id) rotoJob.cancel = true;
          deleteRotoStorage(n);
        }
      ctx.clear();
      scheduleSave();
      renderInspector();
    };
    foot.append(rng, invLabel, removeAll);
    mc.appendChild(foot);
  }
  inspectorEl.appendChild(sec);
}

function maskRange(label, min, max, step, get, set, disabled = false) {
  const l = document.createElement('label');
  l.textContent = label;
  const r = document.createElement('input');
  r.type = 'range';
  r.min = String(min); r.max = String(max); r.step = String(step);
  r.value = String(get());
  r.disabled = disabled;
  r.oninput = () => set(parseFloat(r.value));
  l.appendChild(r);
  return l;
}

function maskNodeRow(clip, ctx, node) {
  const row = document.createElement('div');
  row.className = 'mask-node';

  const top = document.createElement('div');
  top.className = 'mn-top';
  const en = document.createElement('input');
  en.type = 'checkbox';
  en.checked = node.enabled !== false;
  en.title = 'enable / bypass this node';
  en.onchange = () => { node.enabled = en.checked; scheduleSave(); };
  const name = document.createElement('span');
  name.className = 'mn-name';
  name.textContent = MASK_KIND_LABEL[node.kind] ?? node.kind;
  const blendSel = document.createElement('select');
  blendSel.title = 'how this node combines with the stack above it';
  for (const m of MASK_BLEND_MODES) {
    const o = document.createElement('option');
    o.value = m;
    o.textContent = m;
    blendSel.appendChild(o);
  }
  blendSel.value = node.blend ?? 'add';
  blendSel.onchange = () => { node.blend = blendSel.value; scheduleSave(); };
  const invLabel = document.createElement('label');
  invLabel.className = 'mn-inv';
  const inv = document.createElement('input');
  inv.type = 'checkbox';
  inv.checked = !!node.invert;
  inv.onchange = () => { node.invert = inv.checked; scheduleSave(); };
  invLabel.append(inv, 'inv');
  const del = document.createElement('button');
  del.className = 'mn-del';
  del.textContent = '✕';
  del.title = 'delete this mask node';
  del.onclick = () => {
    if (maskEdit?.nodeId === node.id) stopMaskEdit();
    if (rotoEdit?.nodeId === node.id) stopRotoEdit();
    if (node.kind === 'roto') {
      if (rotoJob?.nodeId === node.id) rotoJob.cancel = true;
      deleteRotoStorage(node);
    }
    const st = ctx.state();
    st.nodes = st.nodes.filter((n) => n !== node);
    destroyMaskNodeGpu(node);
    if (st.nodes.length) ctx.structure();
    else ctx.clear();
    scheduleSave();
    renderInspector();
  };
  top.append(en, name, blendSel, invLabel, del);
  row.appendChild(top);

  const body = document.createElement('div');
  body.className = 'mn-body';

  if (node.kind === 'paint') {
    const editing = maskEdit?.nodeId === node.id;
    const editBtn = document.createElement('button');
    editBtn.className = 'btn' + (editing ? ' active' : '');
    editBtn.textContent = editing ? 'Done' : 'Edit';
    editBtn.onclick = () => (editing ? stopMaskEdit() : startMaskEdit(clip, node.id));
    const clearBtn = document.createElement('button');
    clearBtn.className = 'btn';
    clearBtn.textContent = 'Clear';
    clearBtn.onclick = () => {
      const ctx2 = node.source.getContext('2d');
      ctx2.globalCompositeOperation = 'source-over';
      ctx2.fillStyle = '#fff';
      ctx2.fillRect(0, 0, node.source.width, node.source.height);
      if (editing)
        maskOverlay.getContext('2d').clearRect(0, 0, maskOverlay.width, maskOverlay.height);
      uploadPaintNode(clip.id, node);
      scheduleSave();
    };
    body.append(editBtn, clearBtn);
    if (editing) {
      const overlayBtn = document.createElement('button');
      overlayBtn.className = 'btn' + (brush.showOverlay ? ' active' : '');
      overlayBtn.textContent = 'Red overlay';
      overlayBtn.title = 'show / hide the red mask preview while painting';
      overlayBtn.setAttribute('aria-pressed', String(brush.showOverlay));
      overlayBtn.onclick = () => {
        brush.showOverlay = !brush.showOverlay;
        maskOverlay.classList.toggle('paint-preview-hidden', !brush.showOverlay);
        setStatus(`painting mask — red overlay ${brush.showOverlay ? 'visible' : 'hidden'}`);
        renderInspector();
      };
      body.appendChild(overlayBtn);
      const toolBtn = (tool, icon, tip) => {
        const b = document.createElement('button');
        b.className = 'btn' + (brush.tool === tool ? ' active' : '');
        b.setAttribute('aria-pressed', String(brush.tool === tool));
        b.textContent = icon;
        b.title = tip;
        b.onclick = () => { brush.tool = tool; updateBrushCursor(); renderInspector(); };
        return b;
      };
      const modeBtn = (mode, label) => {
        const b = document.createElement('button');
        b.className = 'btn' + (brush.mode === mode ? ' active' : '');
        b.textContent = label;
        b.disabled = brush.tool === 'eraser';
        b.onclick = () => { brush.mode = mode; renderInspector(); };
        return b;
      };
      const isBrush = brush.tool === 'brush' || brush.tool === 'eraser';
      body.append(
        toolBtn('brush', '🖌', 'brush'),
        toolBtn('eraser', 'Erase', 'erase painted masking to restore the clip or effect'),
        toolBtn('linear', '▤', 'linear gradient — drag across the preview'),
        toolBtn('radial', '◎', 'radial gradient — drag outward from the center'),
        modeBtn('hide', 'Hide'), modeBtn('show', 'Show'),
        maskRange('size', 8, 300, 1, () => brush.size, (v) => { brush.size = v; updateBrushCursor(); }, !isBrush),
        maskRange('soft', 0, 0.9, 0.05, () => brush.soft, (v) => { brush.soft = v; }, !isBrush),
      );
    }
  } else if (node.kind === 'key') {
    const colorWrap = document.createElement('span');
    colorWrap.className = 'mn-colorwrap';
    const color = document.createElement('input');
    color.type = 'color';
    color.value = node.keyColor ?? '#00b140';
    color.oninput = () => {
      node.keyColor = color.value;
      prepareMaskNode(node);
      scheduleSave();
    };
    const pick = document.createElement('button');
    pick.className = 'btn';
    pick.textContent = '⌖';
    pick.title = 'pick the key color from the preview';
    pick.onclick = () => startColorPick(node);
    colorWrap.append(color, pick);
    body.append(
      colorWrap,
      maskRange('similar', 0.005, 0.6, 0.005, () => node.similarity ?? 0.18, (v) => {
        node.similarity = v;
        scheduleSave();
      }),
      maskRange('soften', 0, 0.5, 0.005, () => node.smoothness ?? 0.1, (v) => {
        node.smoothness = v;
        scheduleSave();
      }),
      maskSourceSelect(clip, ctx, node, { allowInput: clip.kind === 'fx' }),
    );
  } else if (node.kind === 'roto') {
    const editing = rotoEdit?.nodeId === node.id;
    const running = rotoJob?.nodeId === node.id;
    const sam = rotoEngine(node) === 'sam';

    // Changing the source invalidates everything derived from the old one.
    const src = maskSourceSelect(clip, ctx, node, { allowInput: false });
    const srcChanged = src.onchange;
    src.onchange = () => {
      stopRotoEdit();
      node.region = null;
      node.prompts = [];
      node.seq = null;
      rotoPreviewCache = null;
      rotoEmbCache = null;
      deleteRotoStorage(node);
      srcChanged();
      renderInspector();
    };
    src.disabled = running;

    // Engine switch: BiRefNet auto matte vs SAM prompt-and-track. The
    // analyzed sequence survives a switch (both engines write the same
    // stored contract) — Re-analyze replaces it with the new engine's
    // output; each engine's guidance (box vs prompts/query) is kept too.
    const engSel = document.createElement('select');
    for (const [v, l] of [['auto', 'Auto subject'], ['sam', 'Pick object']]) {
      const o = document.createElement('option');
      o.value = v;
      o.textContent = l;
      engSel.appendChild(o);
    }
    engSel.value = sam ? 'sam' : 'auto';
    engSel.title = 'Auto subject (BiRefNet): mattes the most salient thing, no prompts — box optional. '
      + 'Pick object (SAM): cut out the SPECIFIC object you click, paint, or describe in text.';
    engSel.disabled = running;
    engSel.onchange = () => {
      node.engine = engSel.value;
      stopRotoEdit();
      rotoPreviewCache = null;
      rotoEmbCache = null;
      scheduleSave();
      renderInspector();
    };

    const status = document.createElement('div');
    status.className = 'mn-roto-status';
    status.dataset.node = node.id;
    status.textContent = rotoStatusText(node);

    if (sam) {
      const c = samRotoControls(clip, ctx, node);
      body.append(src, engSel, c.pickBtn, c.anBtn, c.fromBtn, c.trkBtn, c.clearBtn);
      if (c.clrFrame) body.appendChild(c.clrFrame);
      body.append(c.q, status);
    } else {
      const subjBtn = document.createElement('button');
      subjBtn.className = 'btn' + (editing ? ' active' : '');
      subjBtn.textContent = editing ? 'Done' : '▢ Subject';
      subjBtn.title = 'preview the matte on this frame — drag a box to frame ONE subject '
        + '(optional: the model mattes the most salient thing it sees, and the box follows the subject during Analyze)';
      subjBtn.disabled = running || !node.sourceClipId;
      subjBtn.onclick = () => (editing ? stopRotoEdit() : startRotoEdit(clip, node));

      const anBtn = document.createElement('button');
      anBtn.className = 'btn' + (running ? ' recording' : '');
      anBtn.textContent = running ? '■ Cancel' : (node.seq ? 'Re-analyze' : 'Analyze');
      anBtn.title = 'matte the subject on every frame of the clip';
      anBtn.disabled = !running && !node.sourceClipId;
      anBtn.onclick = () => analyzeRotoNode(clip, ctx, node);

      const fullBtn = document.createElement('button');
      fullBtn.className = 'btn';
      fullBtn.textContent = 'Full frame';
      fullBtn.title = 'forget the subject box — matte whatever is most salient in the whole frame';
      fullBtn.disabled = running || !node.region;
      fullBtn.onclick = () => {
        node.region = null;
        rotoPreviewCache = null;
        scheduleSave();
        renderInspector();
        if (rotoEdit?.nodeId === node.id) updateRotoOverlay();
      };

      const clearBtn = document.createElement('button');
      clearBtn.className = 'btn';
      clearBtn.textContent = 'Clear';
      clearBtn.title = 'forget the subject box and the analyzed mattes';
      clearBtn.disabled = running || (!node.region && !node.seq);
      clearBtn.onclick = () => {
        stopRotoEdit();
        node.region = null;
        node.seq = null;
        rotoPreviewCache = null;
        deleteRotoStorage(node);
        ctx.structure();
        scheduleSave();
        renderInspector();
      };

      body.append(src, engSel, subjBtn, anBtn, fullBtn, clearBtn, status);
    }
  } else {   // layer matte
    const chanSel = document.createElement('select');
    for (const [v, l] of [['alpha', 'alpha'], ['luma', 'luma']]) {
      const o = document.createElement('option');
      o.value = v;
      o.textContent = l;
      chanSel.appendChild(o);
    }
    chanSel.value = node.channel ?? 'alpha';
    chanSel.onchange = () => { node.channel = chanSel.value; scheduleSave(); };
    body.append(maskSourceSelect(clip, ctx, node, { allowInput: false }), chanSel);
  }
  row.appendChild(body);
  return row;
}

function maskSourceSelect(clip, ctx, node, { allowInput }) {
  const sel = document.createElement('select');
  sel.title = 'mask source';
  const opts = maskSourceOptions(clip.id);
  if (allowInput) {
    const o = document.createElement('option');
    o.value = '';
    o.textContent = 'layer input';
    sel.appendChild(o);
  } else if (!node.sourceClipId) {
    const o = document.createElement('option');
    o.value = '';
    o.textContent = opts.length ? '(choose a layer)' : '(no media clips)';
    sel.appendChild(o);
  }
  for (const { id, label } of opts) {
    const o = document.createElement('option');
    o.value = id;
    o.textContent = label;
    sel.appendChild(o);
  }
  sel.value = node.sourceClipId ?? '';
  sel.onchange = () => {
    node.sourceClipId = sel.value || null;
    // A depth layer is a greyscale map, opaque over its source: its matte
    // is its luma, never its alpha.
    const depthSrc = node.kind === 'layer' && isDepthClip(findClip(comp, node.sourceClipId)?.clip);
    if (depthSrc) node.channel = 'luma';
    prepareMaskNode(node);
    ctx.structure();
    scheduleSave();
    if (depthSrc) renderInspector();
  };
  return sel;
}

/* =====================================================================
 * Export — current frame as PNG, or the whole comp as MP4 / WebM.
 *
 * Two capture modes, both kept on purpose:
 *   Record — plays the comp once in real time via MediaRecorder,
 *            capturing the live audio mix (good for perf-y captures).
 *   Render — offline loop: seeks every source frame-exactly, renders as
 *            fast as the GPU/encoder allow via WebCodecs, so it can beat
 *            real time and never drops or stutters. The audio mix is
 *            rendered offline too and muxed in.
 *
 * Container and codecs live in VIDEO_FORMATS further down; the render loop
 * itself does not care which one it is feeding.
 * =================================================================== */

function saveBlob(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  // Holding the URL would pin the whole export in memory for the session;
  // revoking at once can cancel the download in some browsers, so give it
  // a minute. (Outside any render loop — a timer here is fine.)
  setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
}

/* ---- export file names ----------------------------------------------
 * Exports are named after the comp's bottom-most media layer (the shot
 * you are working on), falling back to the project name and finally to a
 * random human-readable slug — anything but one fixed name every time. */

const SLUG_ADJ = [
  'amber', 'bold', 'brisk', 'calm', 'chrome', 'crisp', 'dusky', 'eager',
  'electric', 'fuzzy', 'gentle', 'glassy', 'golden', 'hazy', 'ivory', 'lucid',
  'mellow', 'neon', 'nimble', 'plush', 'quiet', 'rapid', 'rusty', 'silent',
  'silver', 'solar', 'stark', 'sunlit', 'velvet', 'wild',
];
const SLUG_NOUN = [
  'anchor', 'atlas', 'beacon', 'cascade', 'cinder', 'comet', 'delta', 'drift',
  'ember', 'falcon', 'harbor', 'lantern', 'meadow', 'mirage', 'monsoon',
  'orbit', 'otter', 'prism', 'quartz', 'ripple', 'shutter', 'signal', 'summit',
  'tempest', 'thicket', 'tundra', 'vertex', 'willow', 'zenith', 'zephyr',
];

/** e.g. "neon-otter-4f2" — readable, and unique enough to not collide. */
function humanSlug() {
  const pick = (a) => a[Math.floor(Math.random() * a.length)];
  const tail = Math.floor(Math.random() * 4096).toString(16).padStart(3, '0');
  return `${pick(SLUG_ADJ)}-${pick(SLUG_NOUN)}-${tail}`;
}

/** Strip the bits a download name can't (or shouldn't) carry. */
function safeFileBase(s) {
  return (s ?? '')
    .replace(/\.[^.\\/]+$/, '')            // drop the extension
    .replace(/[\\/:*?"<>|]+/g, '_')        // path / reserved characters
    .replace(/\s+/g, '_')
    .replace(/^[._]+|[._]+$/g, '')
    .slice(0, 72);
}

function exportBaseName() {
  for (const clip of allClipsBottomUp(comp, 'media')) {
    const asset = assets.get(clip.assetId);
    // Shape layers carry a synthetic asset with no real filename.
    if (!asset || asset.kind === 'shape' || asset.kind === 'depth') continue;
    const base = safeFileBase(asset.name);
    if (base) return base;
  }
  return safeFileBase(projectName) || humanSlug();
}

/* ---- the export menu -------------------------------------------------
 * Screenshot / Render / Record / Audio are all exports, so one button owns
 * them all. While a capture is running that same button is its stop — the
 * menu can't be opened until the job ends, which also keeps the exports
 * from being started on top of each other. */

const exportBtn = $('btn-export');
const EXPORT_LABEL = '⤓ Export ▾';

/** @param {string|null} label  busy label, or null for "idle, opens the menu" */
function setExportBusy(label) {
  exportBtn.textContent = label ?? EXPORT_LABEL;
  exportBtn.classList.toggle('recording', !!label);
}

exportBtn.addEventListener('click', async (e) => {
  if (recorder) { finishExport(); pause(); return; }
  if (offlineJob) { offlineJob.cancel = true; return; }
  // Before any await — the event's currentTarget is gone by the time the
  // codec probes resolve.
  const r = e.currentTarget.getBoundingClientRect();
  const ready = !!fx?.inputTexture;
  const { width, height, fps } = comp;
  /* Ask the browser what it can actually encode at this comp size rather
   * than offering a format and failing halfway through a render. */
  const [mp4, webm] = await Promise.all([
    supportedCodec(VIDEO_FORMATS.mp4, width, height, fps),
    supportedCodec(VIDEO_FORMATS.webm, width, height, fps),
  ]);
  const noCodecs = 'Needs WebCodecs — use Chrome or Edge. Record works here instead.';
  showMenu(r.left, r.bottom + 4, [
    {
      label: 'Screenshot · PNG',
      detail: 'The frame under the playhead. Uncovered and masked-out areas stay transparent.',
      disabled: !ready,
      action: exportFrame,
    },
    '-',
    {
      label: 'Render video · MP4',
      detail: mp4
        ? 'H.264 + AAC, rendered offline and frame-exact. The one to hand to an editor, a phone or an upload.'
        : `This browser will not encode H.264 at ${width}×${height} — render WebM instead.`,
      disabled: !ready || !mp4,
      action: () => runOfflineRender({ format: 'mp4' }),
    },
    {
      label: 'Render video · WebM',
      detail: webm
        ? 'VP9 + Opus, rendered offline and frame-exact. Smaller files, but not every editor opens them.'
        : noCodecs,
      disabled: !ready || !webm,
      action: () => runOfflineRender({ format: 'webm' }),
    },
    '-',
    {
      label: `Record video · ${recordMime(true).fmt.label}`,
      detail: 'Plays the comp and captures it live with its audio. Works in any browser, but can drop frames.',
      disabled: !ready,
      action: startRecording,
    },
    '-',
    {
      label: 'Audio only · WAV',
      detail: 'The mix on its own, no picture — the same offline mix the render uses.',
      disabled: audioExporting,
      action: exportAudio,
    },
  ]);
});

async function exportFrame() {
  // Colour from the processed frame, transparency from the pre-chain
  // composite: slang presets routinely write a=1, so the chain's own alpha
  // says nothing about coverage — the composite's does (compositeFrame
  // clears its base transparent for exactly this readback).
  const finP = fx.readPixels();   // submits its copy before the scribble below
  // Media stacked ABOVE an adjustment layer lands on that layer's output
  // (fx.onAfterLayer), so its coverage is missing from the chain input —
  // union it in before reading alpha. Scratch write only: every tick
  // recomposites the input from scratch anyway. All three submissions
  // happen in this one JS turn, so the render loop can't interleave.
  const overlays = [...fxOverlays.values()].flat();
  if (overlays.length) {
    const enc = fx.device.createCommandEncoder();
    compositor.composite(enc, fx.inputView, comp.width, comp.height, overlays, { over: true });
    fx.device.queue.submit([enc.finish()]);
  }
  const covP = fx.readPixels(fx.inputTexture);
  const fin = await finP;
  const cov = await covP;
  const px = fin.pixels;
  for (let i = 0; i < px.length; i += 4) {
    const a = cov.pixels[i + 3];
    if (a < 255) {
      // The composite laid semi-covered pixels down over transparent black,
      // so their rgb is premultiplied — a straight-alpha PNG must undo that
      // or every soft roto/feather edge re-darkens when composited.
      const k = a ? 255 / a : 0;
      px[i] = Math.min(255, px[i] * k);
      px[i + 1] = Math.min(255, px[i + 1] * k);
      px[i + 2] = Math.min(255, px[i + 2] * k);
    }
    px[i + 3] = a;
  }
  const c = new OffscreenCanvas(fin.width, fin.height);
  c.getContext('2d').putImageData(new ImageData(px, fin.width, fin.height), 0, 0);
  const blob = await c.convertToBlob({ type: 'image/png' });
  const frame = String(Math.round(tCur * comp.fps)).padStart(5, '0');
  saveBlob(blob, `${exportBaseName()}-${frame}.png`);
  setStatus('frame exported');
}

/* MediaRecorder picks the container itself, so ask for the same H.264/AAC
 * MP4 the render writes and fall back through to VP9/WebM. Only the first
 * supported entry is used; `recordMime` reports which, for the file name. */
function recordMime(withAudio) {
  const candidates = withAudio
    ? ['video/mp4;codecs=avc1.640028,mp4a.40.2', 'video/mp4', 'video/webm;codecs=vp9,opus', 'video/webm']
    : ['video/mp4;codecs=avc1.640028', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'];
  const mime = candidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? '';
  const fmt = mime.startsWith('video/mp4') ? VIDEO_FORMATS.mp4 : VIDEO_FORMATS.webm;
  return { mime, fmt };
}

function startRecording() {
  ensureAudio();
  const stream = canvas.captureStream(comp.fps);
  if (recordDest)
    for (const t of recordDest.stream.getAudioTracks()) stream.addTrack(t);

  const { mime, fmt } = recordMime(stream.getAudioTracks().length > 0);
  recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: EXPORT_BITRATE });
  const chunks = [];
  // Named from the comp as it stands now, not as it stands when you stop.
  const outName = `${exportBaseName()}.${fmt.ext}`;
  recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  recorder.onstop = () => {
    saveBlob(new Blob(chunks, { type: fmt.mime }), outName);
    setStatus(`recording saved as ${outName}`);
  };
  exportMode = true;
  pause();
  setTime(0);
  recorder.start();
  play();
  setExportBusy('■ Stop recording');
  setStatus(`recording comp to ${fmt.label}…`);
}

function finishExport() {
  exportMode = false;
  if (recorder) {
    recorder.stop();
    recorder = null;
  }
  setExportBusy(null);
}

/* ---- audio-only export ----------------------------------------------
 * The same offline mix a video render muxes in, written out on its own.
 * WAV rather than Opus: it needs no encoder support, and an audio-only
 * export exists to be dropped into something else. */

function audioBufferToWav(buf) {
  const ch = buf.numberOfChannels;
  const bytes = buf.length * ch * 2;   // interleaved 16-bit PCM
  const out = new ArrayBuffer(44 + bytes);
  const view = new DataView(out);
  const str = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  str(0, 'RIFF');
  view.setUint32(4, 36 + bytes, true);
  str(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);                        // fmt chunk size
  view.setUint16(20, 1, true);                         // PCM
  view.setUint16(22, ch, true);
  view.setUint32(24, buf.sampleRate, true);
  view.setUint32(28, buf.sampleRate * ch * 2, true);   // byte rate
  view.setUint16(32, ch * 2, true);                    // block align
  view.setUint16(34, 16, true);                        // bits per sample
  str(36, 'data');
  view.setUint32(40, bytes, true);
  const chans = Array.from({ length: ch }, (_, c) => buf.getChannelData(c));
  let off = 44;
  for (let i = 0; i < buf.length; i++)
    for (let c = 0; c < ch; c++) {
      const v = clamp(chans[c][i], -1, 1);
      view.setInt16(off, v < 0 ? v * 0x8000 : v * 0x7fff, true);
      off += 2;
    }
  return new Blob([out], { type: 'audio/wav' });
}

let audioExporting = false;   // the mix runs off-button; guard re-entry

async function exportAudio() {
  if (audioExporting) return;
  audioExporting = true;
  setStatus('mixing audio…');
  const started = performance.now();
  try {
    // Driven volumes are sampled from the analysis data, same as the
    // video export — without this a fresh audio driver bakes as flat.
    await syncAudioDrive();
    const buf = await renderCompAudio({ onStage: mixStageStatus('mixing audio') });
    if (!buf) {
      setStatus('nothing to export — the comp has no audible audio');
      return;
    }
    const outName = `${exportBaseName()}.wav`;
    saveBlob(audioBufferToWav(buf), outName);
    const secs = ((performance.now() - started) / 1000).toFixed(1);
    setStatus(`saved ${outName} — ${comp.dur}s of audio in ${secs}s`);
  } catch (e) {
    console.error('slangfx: audio export failed:', e);
    setStatus(`audio export failed: ${e.message ?? e}`);
  } finally {
    audioExporting = false;
  }
}

/* ---- offline (faster-than-real-time) render ------------------------- */

let offlineJob = null;   // { cancel, error } while an offline render runs

/* Edit-and-save: offline render, then PUT the result back to the host's
 * save url (which overwrites the original file, transcoding as needed). */
const saveBackBtn = $('btn-save-back');
saveBackBtn.addEventListener('click', () => {
  if (offlineJob) { offlineJob.cancel = true; return; }
  if (!comp._saveBack || !fx?.inputTexture || recorder) return;
  if (typeof VideoEncoder === 'undefined') {
    setStatus('save needs WebCodecs (Chrome/Edge)');
    return;
  }
  fitDurToContent();
  timeline.render();
  runOfflineRender({ saveBack: comp._saveBack });
});

async function runOfflineRender({ saveBack = null, format = 'webm' } = {}) {
  if (offlineJob) { setStatus('a render is already running'); return null; }
  if (rotoJob) { setStatus('finish or cancel the roto analysis first'); return null; }
  if (loopJob) { setStatus('close the loop finder first'); return null; }
  pause();
  stopRotoEdit();
  // Claimed before the first await: the audio analysis below can take
  // seconds, and a second Export click in that window started a parallel
  // render that fought this one over tCur, the media and the GPU.
  const job = (offlineJob = { cancel: false, error: null });
  document.body.classList.add('offline-rendering');
  const tRestore = tCur;
  // Whichever button started it becomes its cancel.
  if (saveBack) {
    saveBackBtn.textContent = '■ Cancel';
    saveBackBtn.classList.add('recording');
  } else {
    setExportBusy('■ Cancel render');
  }
  const started = performance.now();
  try {
    // Audio drivers must have their envelopes before frames render — the
    // export samples the same precomputed data as the preview.
    await syncAudioDrive();
    const blob = job.cancel ? null : await renderCompOffline(job, format);
    if (!blob) {
      setStatus('render cancelled');
    } else if (saveBack) {
      setStatus(`saving to ${saveBack.name}…`);
      const res = await fetch(saveBack.url, { method: 'PUT', body: blob });
      const out = await res.json().catch(() => ({}));
      if (!res.ok || !out.ok) throw new Error(out.error ?? `HTTP ${res.status}`);
      const secs = ((performance.now() - started) / 1000).toFixed(1);
      setStatus(`saved to ${saveBack.name} — ${comp.dur}s comp in ${secs}s`
        + (job.hasAudio ? '' : ' (comp has no audio)'));
    } else {
      const outName = `${exportBaseName()}.${(VIDEO_FORMATS[format] ?? VIDEO_FORMATS.webm).ext}`;
      saveBlob(blob, outName);
      const secs = ((performance.now() - started) / 1000).toFixed(1);
      setStatus(`saved ${outName} — ${comp.dur}s comp in ${secs}s`
        + (job.hasAudio ? '' : ' (comp has no audio)'));
    }
  } catch (e) {
    console.error('slangfx: offline render failed:', e);
    setStatus(`${saveBack ? 'save' : 'render'} failed: ${e.message ?? e}`);
  } finally {
    offlineJob = null;
    document.body.classList.remove('offline-rendering');
    setExportBusy(null);
    saveBackBtn.textContent = '💾 Save';
    saveBackBtn.classList.remove('recording');
    setTime(tRestore);
  }
}

/* While an offline render runs the comp must hold still: an edit, undo or
 * comp resize mid-render captured a half-edited state (or resized the
 * canvas under the encoder), and deleting a clip disposed media the render
 * was seeking. Input is swallowed except on the buttons that are now
 * Cancel; Escape cancels. */
function holdStillDuringRender(e) {
  if (!offlineJob) return;
  if (e.type === 'keydown') {
    if (e.key === 'Escape') offlineJob.cancel = true;
  } else if (e.target?.closest?.('#btn-export, #btn-save-back')) {
    return;
  }
  e.preventDefault();
  e.stopImmediatePropagation();
}
for (const ev of ['pointerdown', 'mousedown', 'click', 'dblclick', 'contextmenu', 'keydown', 'drop', 'dragover'])
  document.addEventListener(ev, holdStillDuringRender, true);

/* Throttling-proof macrotask yield (setTimeout is clamped to ~1s in
 * occluded windows; MessageChannel messages are not). */
function nextTask() {
  return new Promise((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => { ch.port1.close(); resolve(); };
    ch.port2.postMessage(0);
  });
}

/* Pause every active video and seek it frame-exactly to the comp time,
 * resolving when the browser has the frame ready (the preview clock's
 * drift-tolerant sync in syncMedia is what causes recording stutter). */
function seekMediaExact(t, activeMedia) {
  const waits = [];
  assignMediaSlots(activeMedia);
  for (const { clip } of activeMedia) {
    const asset = assets.get(clip.assetId);
    if (!asset?.ready || asset.kind !== 'video') continue;
    const el = clipSlot(clip, asset).el;
    if (!el.paused) el.pause();
    const desired = wrappedSrcTime(clip, t, asset.duration ?? 0);
    const loading = el.readyState < 2;
    if (!loading && Math.abs(el.currentTime - desired) < 1e-4) continue;
    waits.push(new Promise((resolve) => {
      // Stuck-seek guard so one bad source can't stall the whole render —
      // longer for an element still opening (a copy's fresh instance).
      const timer = setTimeout(done, loading ? 5000 : 1000);
      function done() {
        clearTimeout(timer);
        el.removeEventListener('seeked', done);
        el.removeEventListener('loadeddata', done);
        resolve();
      }
      el.addEventListener('seeked', done);
      // An element with no data yet takes currentTime as its start position:
      // landing on the time it already holds fires no 'seeked', only
      // 'loadeddata' once the first frame decodes.
      if (loading) el.addEventListener('loadeddata', done);
      el.currentTime = desired;
    }));
  }
  return Promise.all(waits);
}

function uploadMediaFrames(t, activeMedia) {
  for (const { clip } of activeMedia) {
    const asset = assets.get(clip.assetId);
    if (!asset?.ready) continue;
    if (asset.kind === 'gif') syncGifFrame(asset, clip, t, clipSlot(clip, asset));
    else if (asset.kind === 'video') {
      const slot = clipSlot(clip, asset);
      if (slot.el.readyState >= 2) uploadVideoFrame(slot);
    }
  }
}

/* syncFxChain returns early while a rebuild is in flight, which can mask a
 * rebuild this frame needs — re-run until the chain matches the frame. */
async function syncFxChainSettled(t) {
  for (let i = 0; i < 10; i++) {
    await syncFxChain(t);
    const key = activeFxEntries(t).map((e) => stackKey(e.clip)).join('|');
    if (!chainBuilding && !chainDirty && key === chainKey) return;
  }
}

/* Same for the per-clip chains: prepareMediaFx kicks off creation and
 * rebuilds asynchronously, so the exporter waits for them and re-runs the
 * isolate pass once every stack is live. */
async function prepareMediaFxSettled(t, activeMedia) {
  for (let i = 0; i < 10; i++) {
    prepareMediaFx(t, activeMedia);
    // Only stacks live at t: an off-screen clip's chain stays dirty until it
    // is next on screen, so counting it spun all ten rounds every frame.
    const live = new Set(activeMedia.map(({ clip }) => clip.id));
    const pending = [...mediaChains.entries()]
      .filter(([id, e]) => live.has(id) && (e.building || e.dirty)).map(([, e]) => e);
    if (!pending.length) return;
    await Promise.allSettled(pending.map((e) => e.promise));
  }
}

const AUDIO_SR = 48000;   // Opus native rate

/** Decode an asset's audio (null = no decodable audio stream).
 * decodeAudioData demuxes the audio straight out of the video container; a
 * video with no audio track simply rejects.
 *
 * Decoded PCM is big (48 kHz stereo float ≈ 23 MB a minute), so it is not
 * kept for the session: concurrent callers share one in-flight decode, and
 * the buffer (plus any reversed copy) is dropped once nothing has used it
 * for AUDIO_KEEP_MS. A failure to READ the file is not cached — only "this
 * file has no audio" is. */
const AUDIO_KEEP_MS = 60_000;
function decodeAssetAudio(asset) {
  touchAssetAudio(asset);
  if (asset._audioBuf !== undefined) return Promise.resolve(asset._audioBuf);
  asset._audioDecode ??= (async () => {
    let file;
    try {
      file = asset.file ?? await idbGet(`asset:${asset.id}`);
    } catch (e) {
      console.warn(`slangfx: could not read '${asset.name}':`, e);
      return null;   // transient: the next call tries again
    }
    if (!file) return null;
    try {
      const decodeCtx = new OfflineAudioContext(2, 1, AUDIO_SR);
      asset._audioBuf = await decodeCtx.decodeAudioData(await file.arrayBuffer());
    } catch (e) {
      console.warn(`slangfx: no audio for '${asset.name}':`, e);
      asset._audioBuf = null;
    }
    touchAssetAudio(asset);
    return asset._audioBuf;
  })().finally(() => { asset._audioDecode = null; });
  return asset._audioDecode;
}

/** Note a use of an asset's decoded audio; it is released AUDIO_KEEP_MS
 * after the last one. (A timer outside any render loop — fine here.) */
function touchAssetAudio(asset) {
  asset._audioUsedAt = performance.now();
  if (asset._audioTimer) return;
  const check = () => {
    const idle = performance.now() - asset._audioUsedAt;
    if (idle < AUDIO_KEEP_MS) { asset._audioTimer = setTimeout(check, AUDIO_KEEP_MS - idle + 50); return; }
    asset._audioTimer = null;
    if (asset._audioBuf) delete asset._audioBuf;   // re-decoded on demand
    asset._audioBufRev = null;
  };
  asset._audioTimer = setTimeout(check, AUDIO_KEEP_MS + 50);
}

/** Sample-reversed copy of an asset's decoded audio, built once. Media
 * elements can't play backwards, so a reversed clip is silent in the live
 * preview — this buffer is how the offline mix makes it real. */
function reversedAudioBuf(asset, buf = asset._audioBuf) {
  touchAssetAudio(asset);
  if (asset._audioBufRev) return asset._audioBufRev;
  const out = new AudioBuffer({
    numberOfChannels: buf.numberOfChannels,
    length: buf.length,
    sampleRate: buf.sampleRate,
  });
  for (let c = 0; c < buf.numberOfChannels; c++)
    out.getChannelData(c).set(buf.getChannelData(c).slice().reverse());
  return (asset._audioBufRev = out);
}

/* Mix clip audio offline: each entry becomes a buffer source in an
 * OfflineAudioContext, with clip trim/looping matching syncMedia, the
 * clip's audio effect chain rebuilt node-for-node from the same catalogue
 * the preview uses, and every animated value baked as per-frame ramps.
 * Shared by the export path (audible clips, driven values) and the driver
 * analysis (every clip, BASE values — a driver must never feed back into
 * the signal it listens to). Returns null when no entry has decodable
 * audio. */
async function mixCompAudio(sampleRate, entries, channels, { driven = true, onStage = null } = {}) {
  if (!entries.length) return null;
  // One decode per asset however many clips use it — and the slow part of
  // the whole mix the first time a song is touched, so it is worth naming.
  const sources = [...new Set(entries.map((e) => e.asset))];
  // Hold the decoded buffers locally for the whole mix: the asset's cached
  // copy can be released by its idle timer while a long mix runs.
  const bufs = new Map();
  for (let i = 0; i < sources.length; i++) {
    onStage?.({ phase: 'decode', done: i, total: sources.length, name: sources[i].name });
    bufs.set(sources[i], await decodeAssetAudio(sources[i]));
  }
  onStage?.({ phase: 'mix', done: sources.length, total: sources.length });
  if (![...bufs.values()].some(Boolean)) return null;

  const ctx = new OfflineAudioContext(channels, Math.max(1, Math.ceil(comp.dur * sampleRate)), sampleRate);
  const step = 1 / comp.fps;

  for (const { clip, asset } of entries) {
    const buf = bufs.get(asset);
    if (!buf) continue;
    const rev = clipReversed(clip);
    const pingpong = clipPingPong(clip);
    const remap = clipTimeRemap(clip);
    const src = ctx.createBufferSource();
    src.buffer = rev ? reversedAudioBuf(asset, buf) : buf;
    if (remap) {
      // A time curve is baked straight into a buffer the length of the
      // clip: holds, ramps and backward legs all fall out of the one
      // mapping, resampled (pitch and all) like the element does live.
      src.buffer = remappedAudioBuf(ctx, buf, clip, Math.min(clipEnd(clip), comp.dur) - clip.start);
    } else if (pingpong) {
      // Bake one complete out-and-back cycle, including reversed clips'
      // phase, then let the buffer source repeat it at the clip's rate.
      const cycle = ctx.createBuffer(buf.numberOfChannels,
        Math.max(1, Math.round(2 * clipLoopSpan(clip) * buf.sampleRate)), buf.sampleRate);
      for (let ch = 0; ch < buf.numberOfChannels; ch++) {
        const input = buf.getChannelData(ch);
        const output = cycle.getChannelData(ch);
        for (let i = 0; i < output.length; i++) {
          const time = srcTime(clip, clip.start + i / buf.sampleRate / clipRate(clip));
          output[i] = input[clamp(Math.floor(time * buf.sampleRate), 0, input.length - 1)];
        }
      }
      src.buffer = cycle;
    }
    src.loop = !remap;   // clips longer than their source wrap, like syncMedia
    // Retiming resamples, pitch and all — the same thing the preview's
    // element playbackRate does, so the export matches what was auditioned.
    src.playbackRate.value = remap ? 1 : clipRate(clip);
    const gain = ctx.createGain();
    const start = clip.start;
    const len = Math.min(clipEnd(clip), comp.dur) - start;
    if (len <= 0) continue;

    /** A property's value at clip-relative tc, drivers included or not. */
    const at = (prop, tc, fallback) => {
      if (!prop) return fallback;
      return driven ? drivenEval(prop, tc, start + tc) : evalProp(prop, tc);
    };
    /** Schedule one AudioParam over the clip: a value at the start, plus
     * per-frame ramps when the property actually moves. */
    const bake = (param, prop, fallback, map) => {
      const val = (tc) => {
        const v = at(prop, tc, fallback);
        return map ? map(v) : v;
      };
      param.setValueAtTime(val(0), start);
      if (!(prop?.anim && prop.keys.length) && !prop?.driver?.enabled) return;
      for (let tc = step; tc <= len + 1e-9; tc += step)
        param.linearRampToValueAtTime(val(tc), start + tc);
    };

    // source → effects → volume fader → out, exactly as syncMedia wires it.
    let cur = src;
    for (const effect of liveAudioEffects(clip)) {
      const def = audioEffectDef(effect.audioId);
      if (!def) continue;
      let unit;
      try {
        unit = def.build(ctx);
      } catch (e) {
        console.warn(`slangfx: offline audio effect '${effect.audioId}' failed:`, e);
        continue;
      }
      for (const p of def.params) {
        const prop = effect.params?.[p.name];
        for (const c of controlTargets(unit, p.name)) bake(c.param, prop, p.def, c.map);
      }
      cur.connect(unit.input);
      cur = unit.output;
    }
    cur.connect(gain).connect(ctx.destination);
    bake(gain.gain, clip.props.volume, 100, (v) => clamp(v / 100, 0, 1));

    // Where in the buffer comp-time `start` lands: the trim offset — mapped
    // onto the flipped axis when the samples were reversed, so the clip
    // opens on the far end of its footage just like the picture does.
    const at0 = rev ? buf.duration - clip.in - clipSourceSpan(clip) : clip.in;
    let offset = buf.duration > 0.02
      ? ((at0 % buf.duration) + buf.duration) % buf.duration : 0;
    // A loop-cycled clip repeats its region, not the whole file — exactly
    // what loopStart/loopEnd express (they're buffer time, so playbackRate
    // doesn't move them). Reversed clips enter their region mid-cycle,
    // matching srcTime's phase anchor at the clip end.
    const lspan = clipLoopSpan(clip);
    if (!pingpong && lspan && buf.duration > 0.02) {
      const region0 = clamp(rev ? buf.duration - clip.in - lspan : clip.in,
        0, buf.duration);
      const region1 = clamp(region0 + lspan, 0, buf.duration);
      if (region1 - region0 > 0.01) { src.loopStart = region0; src.loopEnd = region1; }
      const phase = clipLoopPhase(clip);
      const o0 = rev ? loopSrc(clip.dur * clipRate(clip) + phase, lspan, true) : loopSrc(phase, lspan);
      offset = clamp(region0 + (rev ? lspan - o0 : o0), 0, Math.max(0, buf.duration - 1e-4));
    }
    src.start(start, pingpong || remap ? 0 : offset);
    // Reverb and delay tails are part of the clip's sound: the source
    // stops, the graph keeps ringing until the render ends.
    src.stop(start + len);
  }
  return ctx.startRendering();
}

/** The clip's audio under its time curve, one output sample per comp
 * sample: the source position is read off srcTime per 32-sample block
 * and interpolated inside it (the curve is smooth at that scale), then
 * the source is linearly interpolated at that position. Wraps into the
 * file like every other path. */
function remappedAudioBuf(ctx, buf, clip, len) {
  const sr = buf.sampleRate;
  const n = Math.max(1, Math.ceil(len * sr));
  const out = ctx.createBuffer(buf.numberOfChannels, n, sr);
  const dur = buf.duration;
  const BLOCK = 32;
  const pos = new Float64Array(n);
  let p0 = loopSrc(srcTime(clip, clip.start), dur) * sr;
  for (let b = 0; b < n; b += BLOCK) {
    const b1 = Math.min(n, b + BLOCK);
    const p1 = loopSrc(srcTime(clip, clip.start + b1 / sr), dur) * sr;
    // A wrap or a key inside the block: fall back to exact samples.
    const straight = Math.abs(p1 - p0) <= BLOCK * 16;
    for (let i = b; i < b1; i++) {
      pos[i] = straight
        ? p0 + (p1 - p0) * (i - b) / (b1 - b)
        : loopSrc(srcTime(clip, clip.start + i / sr), dur) * sr;
    }
    p0 = p1;
  }
  for (let ch = 0; ch < buf.numberOfChannels; ch++) {
    const input = buf.getChannelData(ch);
    const output = out.getChannelData(ch);
    const last = input.length - 1;
    for (let i = 0; i < n; i++) {
      const j = Math.floor(pos[i]);
      const f = pos[i] - j;
      const a = input[clamp(j, 0, last)];
      const c = input[clamp(j + 1, 0, last)];
      output[i] = a + (c - a) * f;
    }
  }
  return out;
}

/* The export mix: audible clips only, driven volume included. Preview-only
 * master volume/mute is deliberately NOT baked — a muted preview should
 * not produce a silent export. */
async function renderCompAudio({ onStage = null } = {}) {
  return mixCompAudio(AUDIO_SR, audioEntries(false), 2, { driven: true, onStage });
}

/** Shared decode/mix readout for the export paths, which hit the same
 * first-touch decode as the driver analysis. */
function mixStageStatus(what) {
  return (s) => setStatus(s.phase === 'decode'
    ? `${what} — decoding ${s.name} (${s.done + 1}/${s.total})`
    : `${what}…`);
}

/* ---- output formats --------------------------------------------------
 * H.264/AAC in MP4 is what editors, phones and every social upload accept;
 * VP9/Opus in WebM is smaller and native to the browser. Both run through
 * the same render loop — only the muxer and the codec strings differ. */

const EXPORT_BITRATE = 12_000_000;

/** Lowest H.264 level that covers this frame size and rate. The level is
 * computed rather than fixed because configure() rejects an under-spec one
 * outright instead of clamping: baseline 3.1 cannot do 1080p at all. */
function avcCodec(w, h, fps) {
  const mbs = Math.ceil(w / 16) * Math.ceil(h / 16);
  const mbps = mbs * Math.max(1, fps);
  // [level_idc, MaxFS (macroblocks), MaxMBPS (macroblocks/s)] — Annex A.
  const LEVELS = [
    [0x1e, 1620, 40500], [0x1f, 3600, 108000], [0x20, 5120, 216000],
    [0x28, 8192, 245760], [0x2a, 8704, 522240], [0x32, 22080, 589824],
    [0x33, 36864, 983040], [0x34, 36864, 2073600],
    [0x3c, 139264, 4177920], [0x3d, 139264, 8355840], [0x3e, 139264, 16711680],
  ];
  const level = LEVELS.find(([, maxFs, maxMbps]) => mbs <= maxFs && mbps <= maxMbps);
  // High profile (0x64), no constraint flags set.
  return `avc1.6400${(level ? level[0] : 0x3e).toString(16)}`;
}

const VIDEO_FORMATS = {
  mp4: {
    label: 'MP4', ext: 'mp4', mime: 'video/mp4',
    codec: (w, h, fps) => avcCodec(w, h, fps),
    // The WebCodecs default is already AVCC, which is what the muxer wants
    // (annex-b chunks would be written straight through and unplayable).
    encoderExtra: { avc: { format: 'avc' } },
    audio: { codec: 'mp4a.40.2', bitrate: 192_000, track: 'aac' },
    makeMuxer: (video, audio) => new MP4Muxer({
      target: new MP4Target(),
      // Metadata at the front: some players will not scrub a file whose
      // moov sits at the end, and the whole render is in memory anyway.
      fastStart: 'in-memory',
      video: { codec: 'avc', width: video.width, height: video.height, frameRate: video.fps },
      ...(audio ? { audio: { codec: 'aac', numberOfChannels: audio.channels, sampleRate: audio.sampleRate } } : {}),
    }),
  },
  webm: {
    label: 'WebM', ext: 'webm', mime: 'video/webm',
    codec: () => 'vp09.00.10.08',   // VP9 profile 0 level 1.0 8-bit
    fallbackCodec: 'vp8',
    audio: { codec: 'opus', bitrate: 128_000, track: 'A_OPUS' },
    makeMuxer: (video, audio) => new WebMMuxer({
      target: new ArrayBufferTarget(),
      video: { codec: video.codec === 'vp8' ? 'V_VP8' : 'V_VP9', width: video.width, height: video.height, frameRate: video.fps },
      ...(audio ? { audio: { codec: 'A_OPUS', numberOfChannels: audio.channels, sampleRate: audio.sampleRate } } : {}),
    }),
  },
};

/** The video codec this format will actually use here, or null if the
 * browser cannot encode it at this size — checked before the menu offers
 * it, so a format is never handed over and then refused mid-render. */
async function supportedCodec(fmt, width, height, fps) {
  if (typeof VideoEncoder === 'undefined') return null;
  const config = { width, height, bitrate: EXPORT_BITRATE, framerate: fps };
  for (const codec of [fmt.codec(width, height, fps), fmt.fallbackCodec].filter(Boolean)) {
    try {
      if ((await VideoEncoder.isConfigSupported({ codec, ...config })).supported) return codec;
    } catch { /* malformed codec string for this browser — try the next */ }
  }
  return null;
}

/** Encode a rendered AudioBuffer straight into the muxer, in whichever
 * codec the container wants. */
async function encodeAudioTrack(muxer, buf, job, audioFmt) {
  const enc = new AudioEncoder({
    output: (chunk, meta) => muxer.addAudioChunk(chunk, meta),
    error: (e) => { job.error = e; job.cancel = true; },
  });
  enc.configure({
    codec: audioFmt.codec,
    sampleRate: buf.sampleRate,
    numberOfChannels: buf.numberOfChannels,
    bitrate: audioFmt.bitrate,
  });
  const CH = buf.numberOfChannels;
  const CHUNK = 9600;   // 200ms at 48k
  try {
  for (let off = 0; off < buf.length && !job.cancel; off += CHUNK) {
    const n = Math.min(CHUNK, buf.length - off);
    const data = new Float32Array(n * CH);
    for (let c = 0; c < CH; c++)
      data.set(buf.getChannelData(c).subarray(off, off + n), c * n);
    const ad = new AudioData({
      format: 'f32-planar',
      sampleRate: buf.sampleRate,
      numberOfFrames: n,
      numberOfChannels: CH,
      timestamp: Math.round(off / buf.sampleRate * 1e6),
      data,
    });
    try { enc.encode(ad); } finally { ad.close(); }
    while (enc.encodeQueueSize > 16)
      await new Promise((r) => enc.addEventListener('dequeue', r, { once: true }));
  }
  if (!job.cancel) await enc.flush();
  } catch (e) {
    job.error ??= e;
  } finally {
    if (enc.state !== 'closed') try { enc.close(); } catch {}
  }
}

async function renderCompOffline(job, formatId = 'webm') {
  const { width, height, fps } = comp;
  const fmt = VIDEO_FORMATS[formatId] ?? VIDEO_FORMATS.webm;
  const totalFrames = Math.max(1, Math.round(comp.dur * fps));
  const frameUs = 1e6 / fps;

  const codec = await supportedCodec(fmt, width, height, fps);
  if (!codec) throw new Error(`this browser cannot encode ${fmt.label} at ${width}×${height}`);

  setStatus('rendering audio…');
  let audioBuf = null;
  if (typeof AudioEncoder !== 'undefined') {
    try {
      audioBuf = await renderCompAudio({ onStage: mixStageStatus('rendering audio') });
    } catch (e) {
      console.warn('slangfx: offline audio mix failed, rendering video only:', e);
    }
  }

  const muxer = fmt.makeMuxer(
    { codec, width, height, fps },
    audioBuf && { channels: audioBuf.numberOfChannels, sampleRate: audioBuf.sampleRate },
  );
  if (audioBuf) {
    await encodeAudioTrack(muxer, audioBuf, job, fmt.audio);
    if (job.error) throw job.error;
  }
  const encoder = new VideoEncoder({
    output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
    error: (e) => { job.error = e; job.cancel = true; },
  });
  // Every exit closes the encoder (hardware sessions are scarce, and an
  // errored one used to leak along with the frame in flight), and a codec
  // error wins over the InvalidStateError it causes on the next encode().
  try {
  encoder.configure({
    codec, width, height, bitrate: EXPORT_BITRATE, framerate: fps, ...(fmt.encoderExtra ?? {}),
  });
  job.hasAudio = !!audioBuf;

  for (let f = 0; f < totalFrames && !job.cancel; f++) {
    const t = f / fps;
    tCur = t;
    const activeMedia = activeClips(comp, t, 'media').filter(({ track }) => !track.hidden);
    await seekMediaExact(t, [...activeMedia, ...matteSourceClips(t)]);
    await prepareRotoFramesExact(t);   // exact roto mask frames (preview tolerates staleness; this must not)
    await prepareDepthFramesExact(t);  // …and depth layer frames
    uploadMediaFrames(t, [...activeMedia, ...matteSourceClips(t)]);
    renderSplats(t, [...activeMedia, ...matteSourceClips(t)]);
    renderDepths(t, [...activeMedia, ...matteSourceClips(t)]);
    prepareMotionBlur(t, activeMedia);
    prepareMasks(t);   // media masks must compose before compositeFrame samples them
    await prepareMediaFxSettled(t, activeMedia);
    compositeFrame(t);
    await syncFxChainSettled(t);
    applyParams(t);
    fx.render(null, t, f);
    // Snapshot synchronously after render() — the WebGPU canvas only holds
    // this frame until the current task yields.
    if (job.error) break;
    const frame = new VideoFrame(canvas, {
      timestamp: Math.round(f * frameUs),
      duration: Math.round(frameUs),
    });
    try {
      encoder.encode(frame, { keyFrame: f % (2 * fps) === 0 });
    } finally {
      frame.close();
    }
    // No setTimeout anywhere in this loop: Chrome throttles timers to ~1/s
    // in occluded/background windows, which turns a 4s render into minutes.
    // Event- and message-based waits are exempt, so an offline render keeps
    // full speed even with the tab in the background.
    while (encoder.encodeQueueSize > 8)
      await new Promise((r) => encoder.addEventListener('dequeue', r, { once: true }));
    if (f % 8 === 0) {
      setStatus(`rendering ${fmt.label} — frame ${f + 1}/${totalFrames}…`, (f + 1) / totalFrames);
      timeline.updatePlayhead();
      await nextTask();   // let the UI paint
    }
  }

  if (job.error) throw job.error;
  if (job.cancel) return null;
  await encoder.flush();
  muxer.finalize();
  return new Blob([muxer.target.buffer], { type: fmt.mime });
  } catch (e) {
    throw job.error ?? e;
  } finally {
    if (encoder.state !== 'closed') try { encoder.close(); } catch {}
  }
}

// Splat training jobs outlive a reload: pick up polling once the GPU is up.
boot().then(() => pollSplatJobs());
