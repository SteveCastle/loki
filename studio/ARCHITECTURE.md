# Lowkey Studio — how it works

A technical tour of `studio/`: what each module owns, what happens in a
frame, and why the parts that look strange are shaped the way they are.

Studio is a keyframe compositor that runs entirely in the browser on
WebGPU. There is no server and no upload: media stays in the tab, shaders
compile in the tab, and the exported file is muxed in the tab. It ships two
ways — as the *Studio* tab of the docs site (`docs/studio/`, published from
this directory), and embedded in the Lowkey viewer, which opens it with
`?app=1` and hands it media to edit.

---

## 1. The one-paragraph model

**The comp is plain JSON. The frame is re-derived from it every tick.**
Nothing is baked, cached to disk, or accumulated across edits — no undo
buffer of pixels, no flattened layers. A clip's position, a shader's
`radius`, a mask's opacity are all just numbers in a JSON tree, and every
frame walks that tree and rebuilds the picture on the GPU. That is why
undo is a structural snapshot, why scrubbing backwards is exact, and why
the offline exporter can produce byte-identical output to the preview: both
call the same functions with the same time value.

The only two exceptions — the two places state survives a frame — are GPU
feedback buffers (a shader reading its own last output) and video decoder
position. Both are called out where they appear.

---

## 2. Module map

| File | Lines | Owns |
| --- | --- | --- |
| `comp.js` | 551 | The data model: tracks, clips, property tracks, keyframes, easing, undo history. UI-free, `JSON.stringify`-able. |
| `app.js` | 7.7k | Everything wiring the model to the GPU and the DOM: playback clock, media sync, chain management, inspector, masks, import/export, persistence. |
| `compositor.js` | 288 | Draws media clips into the frame with their 2D transform and blend mode. |
| `timeline.js` | 1.6k | The zoomable timeline: tracks, clips, keyframe lanes, all direct manipulation of the model. |
| `driver.js` | 123 | Property drivers — oscillators and audio-reactive modulation. Pure functions. |
| `audio-analysis.js` | 207 | Offline band-envelope + beat analysis feeding audio drivers. |
| `beat-edit.js` | 220 | *Cut to the beat*: plans a track's re-edit onto the beat grid (allowed musical lengths × strategy, cuts pulled onto drum hits). Pure. |
| `color-grade.js` | 260 | Track colour grading: the grade model, wheel → RGB maths, shader uniforms, `.cube` parsing and the LUT → GPU strip. Pure. |
| `audio-fx.js` | 427 | The Web Audio effect catalogue (reverb, EQ, filters, …). |
| `audio-widgets.js` | 323 | Draggable response-curve widgets for audio effects. |
| `shader-editor.js` | 155 | Zero-dependency slang code editor (textarea over a highlighted `<pre>`). |
| `roto.js` | 250 | AI rotoscoping, auto engine: BiRefNet (dichotomous segmentation / matting) via onnxruntime-web, loaded from CDN on demand and cached. Stateless per call; the temporal story lives in app.js. |
| `roto-sam.js` | 530 | AI rotoscoping, prompt engine: MobileSAM encoder/decoder + OWL-ViT text detection via onnxruntime-web / transformers.js, for cutting out a SPECIFIC object with clicks, strokes, or a text query. Same on-demand CDN + Cache API story. |
| `depth.js` | 630 | AI depth maps: Video Depth Anything Small (encoder + 32-frame temporal head) via onnxruntime-web, the windowed keyframe-aligned walk that keeps long clips flicker-free, 16-bit delta+deflate frame storage, and the GPU grade pass (edge-aware upsample + ramp / slice / focus curves). |
| `splat.js` | 1.0k | Gaussian splat layers: `.ply` / `.splat` / `.spz` parsing, scene framing, and the WebGPU renderer (compute projection + SH colour, bitonic depth sort, indirect instanced draw, straight-alpha resolve). UI-free; app.js owns the clips and the camera UI. |
| `motion-blur.js` | 250 | Per-layer motion blur: N sub-frame draws across the shutter, averaged in float, resolved to straight alpha. |
| `server.js` | 130 | The Lowkey Media Server client: connection settings (URL + API key in localStorage), header-auth fetches, uploads with progress, job polling, file download. Used for work a tab can't do — splat training. |
| `engine/` | 2.4k | **slangfx-web** — the WebGPU multi-pass shader engine. Vendored from the [slangfx](https://github.com/SteveCastle/slangfx) repo. |
| `shaders/` | — | The bundled `.slangp` presets, one directory per effect. Also vendored. |
| `effects.json` | — | The manifest the add-effect picker reads: categories + preset paths. |

`engine/` and `shaders/` are snapshots of the upstream slangfx repo. Fixes
that belong to the engine or to a shipped preset should land there and be
re-copied; everything else is native to this directory.

---

## 3. The data model

### Comp → tracks → clips

```js
comp = {
  width, height, fps, dur,
  tracks: [ { name, hidden, muted, clips: [ … ] }, … ],   // top-to-bottom
}
```

Tracks are ordered like After Effects: **index 0 is the top track**.
Rendering walks bottom-up, so a higher track composites over a lower one
and an adjustment layer on a higher track applies later in the chain.

There are three clip kinds:

| kind | has picture | has sound | what its effect stack processes |
| --- | --- | --- | --- |
| `media` | ✔ (video / image / gif) | if the file has audio | **that clip alone**, before it composites |
| `audio` | ✘ | ✔ | that clip's sound only |
| `fx` | ✘ (adjustment layer) | ✘ | **everything composited below it** |

Every kind carries one ordered `clip.effects` array. An entry is either a
*visual* effect (a shader preset path, or hand-written slang) or an *audio*
effect (`fxKind: 'audio'`, named by `audioId`). They share one list, one id
namespace and one UI, but they are two independent chains — `visualEffectsOf`
and `audioEffectsOf` split them, and nothing ever mixes them.

A **shape layer** is a media clip with `clip.shapes` and a synthetic
`shape:<clipId>` asset: a 1024² canvas regenerated from the model on load,
never stored in IndexedDB.

A **splat layer** is a media clip with `clip.splat` (`{upAxis, background,
quality, orbitDist}`) whose asset has kind `'splat'` — a 3D gaussian scene
parsed once and uploaded to the GPU (`asset.gpu`), stored in IndexedDB like
any import. Each splat clip renders the scene through its OWN camera
(`clip.props.camX/Y/Z`, `camYaw/Pitch/Roll`, `camFov`, `splatSize` — ordinary
keyframable, driveable PropTracks) into its own comp-sized texture
(`splatRenderers`, keyed by clip id). `renderSplats(t)` runs before masks
and the isolate pass in both the preview tick and the exporter, and
`drawForClip` hands that texture to everything downstream — so the 2D
transform, masks, the clip's own effects and the adjustment layers above it
treat a splat exactly like footage. A renderer skips the GPU work when its
camera and settings haven't changed. 🎥 Navigate (orbit / look / pan /
dolly / WASD fly) writes the camera props at the playhead; camera writes
deliberately skip `onModelChange` per move and fan out once at the
gesture's end.

**Making a splat** (+ Layer → *3D scene from video / photos…*) is the one
thing Studio hands off: training needs COLMAP + Brush and minutes of GPU,
so it runs as the media server's `splat` task. The dialog uploads the
capture (`/api/upload`, no library ingest), queues `splat "<paths>"` on
`/create`, polls `/api/job/{id}`, then downloads the `.ply` from
`/media/file` and imports it like a dropped file. Pending jobs live in
localStorage, so polling resumes after a reload. Server-trained files carry
`comment lowkey_capture_camera` / `lowkey_capture_up` header lines: the
layer opens on the capture's first frame, and the *Capture (level)* up axis
rotates the scene so the capture's mean camera-up is world +Y. The server
answers Studio origins with header-credential CORS only (no cookies).

### Property tracks

Every animatable number is a `PropTrack`:

```js
{ v: 100, anim: false, keys: [ { t, v, e }, … ], driver?: { … } }
```

* `t` is **clip-relative seconds** — moving a clip carries its animation
  with it, which is the whole reason it isn't comp time.
* `e` names the easing applied *leaving* that key (`linear`, `inout`,
  `back`, `elastic`, `bounce`, `hold`, …).
* `evalProp` binary-searches the keys and interpolates; a static prop just
  returns `v`.

Transform props live at `clip.props.{x,y,scaleX,scaleY,rot,opacity,volume}`.
Shader parameters live at `effect.params[name]` and are addressed from the
UI by a composite key, `` `${effectId}:${name}` `` (`effectPropKey` /
`parsePropKey`) — that's what lets one flat property list drive both the
inspector rows and the timeline lanes.

### Time, rate, and trims

```js
clipRate(clip)          // playback speed: source seconds per comp second
clipReversed(clip)      // direction flag — rate stays a positive magnitude
clipLoopSpan(clip)      // loop region: source seconds cycled from clip.in
srcTime(clip, t)        // clip.in + (t - clip.start) * rate, anchored on
                        // the far end when reversed, folded into the loop
                        // region when one is set
loopSrc(src, len)       // wrap into the asset; an exact landing on `len`
                        // (a reversed full-source clip's first frame) is
                        // the last sample, not a wrap to frame 0
```

`srcTime` is the **one** trim×speed×direction×loop mapping. Every path
that touches source media — preview sync, export seeking, splitting,
trimming, waveforms — goes through it. Retiming a clip (`retimeClip`)
rescales keyframe times so animation stretches with the clip; reversing
flips only the source direction (animation stays in comp time). Because no
browser plays media backwards, a reversed clip is chase-seeked during
playback (through the scrub proxy when available) and its audio is silent
live — the offline mix plays a sample-reversed buffer, so exports carry it.

`clip.loopSpan` makes a clip cycle a source region instead of running on
through the whole file: stretch the clip and the region repeats, in
preview (free-run + drift reseek at the seam — invisible when the seam is
good, which is the point) and in the export mix (`loopStart`/`loopEnd` on
the buffer source). It is written by the **seamless-loop finder**
(right-click a video/gif clip → *Loop video…* → *Find seamless loop…*): frames are
downsampled to tiny RGB thumbnails and every candidate seam `(i, j)` is
scored by SAD(i, j) + SAD(i+1, j+1) — the successor term carries MOTION
across the cut, not just the pose — normalized against the clip's median
frame-to-frame change (1.00× = as smooth as ordinary playback). Among
invisible seams the longest loop wins; the chosen cut is re-searched at
frame granularity before it is applied. Cycles anchor on `clip.start`
(the clip end, reversed); `clip.loopPhase` (source seconds, `clipLoopPhase`)
records where in the cycle that anchor sits, so a split or trim moves the
anchor and adjusts the phase instead — the picture under the playhead never
jumps. Trims never move `in` on a looped clip.

The same dialog offers **Forward & backward** (`clip.loopMode = 'pingpong'`).
This skips analysis, resets `in` to zero, sets `loopSpan` to the full asset
duration, and sizes the clip to whole out-and-back cycles at its current
speed. `srcTime` reflects time at each end; `clipPlayingBackward` chooses
free-running playback or reverse seeks for the current leg. Reverse audio
is silent in preview, as with reversed clips; the offline mix bakes one
forward/backward audio cycle and repeats it. Clearing the loop removes
both fields; applying a detected seamless loop removes `loopMode`.

### Time remapping

The After Effects model, on top of the same `srcTime`: `clip.props.time`
is a PropTrack whose **value is a source time**. A key says "this source
frame shows here"; the easing between two keys is the speed curve
(`linear` = constant speed, `hold` = freeze frame, an ease = speed ramp,
descending keys = backward). While the track exists it *is* the mapping —
`srcTime` returns `evalProp(time, t − start)` and nothing else — and a
static (un-animated) track is a whole-clip freeze frame.

```js
clipTimeRemap(clip)        // the time track, or null
enableTimeRemap(clip, fps) // bakeTimeKeys: keys that reproduce the current
                           // playback frame for frame (two ends for a plain
                           // clip; per-frame slope changes for a loop /
                           // ping-pong), then rate=1, no reversed/loopSpan
freezeClipAt(clip, t, fps) // static track = the frame shown at t
disableTimeRemap(clip)     // constant speed fitted through first/last keys
clipSpeedAt(clip, t, dt)   // signed source-sec per comp-sec: ±rate, or the
                           // curve's forward slope (0 across a hold)
```

Right-click a source clip → *Enable time remapping* / *Freeze frame at
playhead*; remapped clips get *Hold frame at playhead* and *Disable*. The
**Time Remap** inspector section's slider scrubs which source frame shows
at the playhead (set a key, move the playhead, set another); keys are
dragged on the timeline lane like any other, and new keys default to
linear (`prop.ease`, read by `upsertKey`). What the rest of the app does
with it: `syncMedia` sets `playbackRate` to the local slope and chase-seeks
(like reversed) wherever the slope is negative or below the browser's
0.0625 floor, so holds and crawls are seeks, not throws; the export mix
bakes a buffer the length of the clip by resampling the source along the
curve (`remappedAudioBuf`); `splitClip` pins a key at the cut so both
halves keep the curve; trims never touch `in` and shift the keys like any
other property (the curve holds beyond its ends); `retimeClip` always
stretches the time keys, even with "stretch keyframes" off, because the
curve *is* the speed; roto analysis walks a source-frame grid
(`rotoWalkPlan`) — one slot per distinct source frame the curve reaches —
since comp frames no longer map one-to-one onto source frames.
### Angles, resets, motion blur

Rotation-like props (`cyclic: true` on the def: Rotation, a splat's Yaw/Roll,
shader params whose name says angle/rotation/hue… and span ≥ 180) are
unbounded degrees — 720 is two turns and keyframing 0 → 720 spins twice.
Their inspector row (`angleSlider`) drives the value itself: 1°/px drags
(Shift 0.1°) that wrap past ±180°, a thumb showing the angle within the turn
and an `N×+D°` readout; `applyParamsFor` wraps (not clamps) angle shader
params. ↺ in the inspector header / *Reset properties* in the clip menu
(`resetClipProps`) returns every prop to its default (scale to the
fit-to-frame size, a splat camera to its home view, effect params to the
shader defaults) and drops keys and drivers, one undo step.
`clip.motionBlur = {on, shutter, samples}` blurs a layer along its
timeline motion (transform keys/drivers, a splat's camera): `prepareMotionBlur`
runs after `renderSplats`, and `motionDraw` swaps the averaged picture in for
the composite draw and the isolate (own-effects) input.

### Snap track and the beat grid

One audio-bearing clip can be the **snap track** (right-click → *Use as snap
track*, or the inspector's *Snap grid* section). `analyzeTrack` in
`beat-grid.js` runs one analysis and the grid keeps all of its outputs in
`comp.grid` (SOURCE time, so the grid follows the clip through moves, trims
and retimes): `hits` (every drum onset as `[time, strength, band]`, band 0
kick / 1 snare / 2 hat), `beats` (the tracked beat pulse) and the steady
`bpm` + `offset`. `grid.mode` picks what the timeline snaps to:

* **hits** — drum transcription, band by band, placed on the attack to the
  millisecond. SuperFlux (log-magnitude rise over the previous frames'
  neighbouring-bin max) is pooled in three bands — kick 30–150 Hz (mean,
  from a 93 ms window on the decimated low band: 46 ms is two cycles of a
  40 Hz bass), snare 150 Hz–5 kHz and hat 5–11 kHz (median across the
  band, so a note's partials don't count, only a broadband rise). Each band
  is peak-picked on its own against an adaptive threshold (local mean +
  0.2 × the band's moving max over ±1.5 s), so a hat line can't hide a kick
  and a quiet verse keeps its hits. Each candidate is timed on its own band
  of the signal (kick < 150 Hz peak-hold, snare wires > 2 kHz, hat > 5 kHz)
  and then judged on the spectrum that *arrived* at that attack
  (`makeArrival`): a kick is a low rise that decays (a bass note holds); a
  snare/clap is noise covering the 1–5 kHz bins (chords, leads and a kick's
  leak cover few) and not as top-heavy as a hat; a hat is energy above
  5 kHz. Drums landing together are separate hits (a snare on a kick stays
  a snare); `activeHits` merges them back into one instant for "all hits".
  Strength is relative to the band's local level. The inspector filters by
  band and a strength floor.
* **beats** — a port of librosa's dynamic-programming beat tracker on the
  band onset functions (each over its local scale, hats at half weight)
  plus the kick band again (so hats can't claim the phase), each beat
  pulled onto the hit it lands on. Follows tempo drift; divisions
  interpolate between consecutive beats; bars come from `beatPhase` (a kick
  vote).
* **grid** — the steady model from one bpm and a bar line, which is also
  what older projects have.

`gridLines` / `nearestGridLine` / `nextGridLine` dispatch on the mode so the
timeline, the magnet snap and *Stagger* never care which one is live.
`grid.show` only hides the lines (snapping still follows the grid); the
timeline toolbar's ▥ toggles it through the same undoable edit as the Snap
grid section's *show lines* box.

**Cut to the beat** (timeline toolbar ♩✂, or *Cut to beat…* in the Snap
grid section; Shift+click ♩✂ re-runs the last settings) re-edits every
picture track onto the grid in one undo step. `beatClock(grid, clip)` turns
the grid into comp time ↔ beats from the bar anchor (tracked beats when
there are any, so a bar follows tempo drift). `beat-edit.js` (UI-free,
`planBeatEdit`) lays a track's clips back to back in their order, each cut
to an allowed musical length (4 bars … 1/16) picked by a strategy —
*Keep the edit's rhythm* (nearest to the clip's current length), *Repeat a
pattern* (lengths take turns), *Shuffle* (seeded), *Follow the drums* (bar
-ahead kick/snare density ranked across the song: busy → short) — never
choosing a length longer than the clip's remaining footage when a shorter
one fits. Each cut is then pulled onto a kick/snare hit within 1/8 beat.
*Fill the song* repeats the clips (repeats carry on through their footage,
new ids via `reidEffects`) until the snap clip ends, cutting the last one
there. Clips are trimmed, never retimed. Tracks holding the snap clip,
sound, adjustment layers or tracker nulls are left alone; settings persist
per browser in `localStorage['slangfx.beatEdit']`. *Combine into one
sequence* (the default — import gives every clip its own track) plans ALL
picture clips as one sequence in timeline order (ties: top track first),
puts it on the top picture track (renamed "beat edit") and removes the
tracks it emptied; off, each picture track is cut on its own. A run is
async behind `progressOverlay` (steps ✓, bar, elapsed; fades in late so a
quick run never flashes it), yielding with `paint()` between grid, planning
(per group), cutting and the timeline rebuild — and, when the new cut
changed the mix audio drivers hear, awaiting their re-analysis
(`audioDriveJob`, mirrored from `audioDrive.progress`), which the panel can
leave running in the background. `beatEditBusy` refuses a second run.

### Undo

`History` (in `comp.js`) keeps **deep JSON snapshots of the whole comp**.
`history.record(comp, fn)` snapshots, runs the mutation, and pushes; drags
use `history.begin` / `history.commit` so one gesture is one step. Undo
replaces the comp object wholesale, which is why `afterModelReplace()` has
to resync everything derived from it (custom shader sources, shape assets,
GPU chains).

---

## 4. A frame

`tick()` runs on `requestAnimationFrame` and does this, in this order:

```mermaid
flowchart TD
    A["tick()"] --> B["advance the clock<br/>tCur = clock.t + elapsed"]
    B --> C["syncMedia — seek/upload video, image<br/>and gif frames; set audio gains"]
    C --> D["prepareMasks — composite each clip's<br/>mask node stack into its mask texture"]
    D --> E["prepareMediaFx — media clips with their own<br/>stacks render in isolation (colour + matte)"]
    E --> F["compositeFrame — draw media into the<br/>engine input texture, bottom track first"]
    F --> G["syncFxChain — rebuild the engine layer<br/>list if the active set changed"]
    G --> H["applyParams — push every shader param<br/>from its PropTrack for this exact time"]
    H --> I["fx.render(null, t) — run all layers,<br/>blit to the canvas"]
    I --> J["updatePlayhead · updateInspectorLive · updateGizmo"]
```

Order matters at three points, and each is a rule worth keeping:

1. **Masks before compositing.** A media clip's mask multiplies its alpha as
   it composites, so the mask texture must already exist when
   `compositeFrame` samples it.
2. **Isolated media effects before compositing.** A media clip that carries
   its own stack doesn't composite its raw frame — it composites the
   *output* of its private chain, so that has to run first.
3. **`syncFxChain` before `applyParams`.** Params are written into live
   runtimes; a runtime that hasn't been built yet has nowhere to put them.

**Chains rebuild by identity, not on every edit.** `syncFxChain` /
`syncMediaChain` compare a stack key (which effects, in which order, under
which clip) every frame and rebuild only when it changes; parameters are
live uniforms. Changes the key can't see — overlay textures, custom shader
source, an fx clip's mask structure, comp size, undo/redo — call
`markChainDirty` themselves. `onModelChange` deliberately does not: a
blanket rebuild on every edit (drag ticks included) blinked effects off
while the async rebuild ran.

**Idle frames.** Paused with nothing happening, `idleFrame()` skips
everything from `syncMedia` on. Input events, landed seeks / frame uploads,
finished chain builds and decoded roto frames call `noteActivity()`, which
keeps full-rate rendering for 600 ms; otherwise the pipeline runs at 4 fps
as a keep-alive that also heals any change no hook reports. A paused video
whose texture already holds its current frame isn't re-uploaded.

### Where the picture actually comes from

`compositeFrame` splits the active media draws into two buckets:

* **`base`** — everything below the lowest working adjustment layer. These
  draw straight into `fx.inputView`, the engine's input texture.
* **`fxOverlays`** — media that sits *above* an adjustment layer in the
  track stack. That media must not be processed by the effect below it, so
  it can't go into the input texture.

The overlay bucket is composited later, through an engine hook:

```js
fx.onAfterLayer = (encoder, layer) => {
  if (layer.maskGroup && layer.maskGroup.tail !== layer) return;  // once per clip
  const draws = fxOverlays.get(layer.clipId);
  if (!draws?.length) return;
  const view = layer.blendView ?? layer.runtime.finalPass.fboView;
  compositor.composite(encoder, view, comp.width, comp.height, draws, { over: true });
};
```

So the layer stack and the track stack stay consistent: an effect only ever
sees what is genuinely below it.

One more subtlety in `compositeFrame`: an fx clip only counts as a barrier
if `clipHasLiveLayers(clip.id)` — an adjustment layer whose shader is still
compiling, or failed, is transparent to this logic, so media above it
merges down instead of hanging in limbo.

---

## 5. The engine (`engine/`)

`SlangFx` owns one GPU device, one input texture, and an ordered list of
**layers**. A layer is one effect: a `.slangp` preset expanded into a
`PresetRuntime` with a framebuffer per pass.

### Compiling a shader

Presets are libretro-format `.slangp` files; the shaders are GLSL 450 with
libretro's slang conventions. The browser path is:

```
.slang source
  → flattenIncludes()          resolve #include
  → preprocessSlang()          the WebGPU rewrites (below)
  → glslang.wasm               GLSL 450 → SPIR-V
  → reflectSpirv()             our own SPIR-V walk → uniform offsets, bindings
  → twgsl.wasm (tint)          SPIR-V → WGSL
  → GPURenderPipeline
```

Reflection is ours rather than tint's because the per-frame uniform writes
need authoritative *byte offsets* for every member of the push-constant
block.

`preprocessSlang` performs three rewrites WebGPU requires:

| Rewrite | Why |
| --- | --- |
| `layout(push_constant) uniform Push {…}` → `layout(std140, set=1, binding=0)` | WebGPU has no push constants. A dedicated bind group avoids colliding with the shader's own resources. |
| `uniform sampler2D X` → `texture2D X_tex` + `sampler X_smp` (samplers in bind group 2, declaration order) | tint's SPIR-V reader rejects combined image-samplers. A `#define` keeps every use site compiling unchanged. |
| `//@param name "Label" default min max step` → a `#pragma parameter`, a `float` member in the push block, and a `#define` | One-line tunables for hand-written shaders. |

Two failure modes are handled specially. glslang reports its useful
line-numbered diagnostics through `console.error`, not the thrown
exception, so the compiler captures them for the editor UI. And when
Chrome's uniformity analysis rejects a `texture()` call in non-uniform
control flow, `rebuild()` retries the whole layer with
`#define texture(s,uv) textureLod(s,uv,0.0)` — safe and identical for the
single-mip textures these effects sample.

### What a shader can bind

`resolveSampler` implements the libretro semantics:

| Name | Resolves to |
| --- | --- |
| `Source` | the previous pass's output (for pass 0: the layer's input) |
| `Original` / `OriginalHistoryN` | the layer's input — the picture entering this effect |
| `PassN` | output of pass N, **earlier passes only** |
| `PassFeedbackN` | pass N's output from the *previous frame* |
| `<alias>` / `<alias>Feedback` | same, by `aliasN =` name |
| `Mask` | the group's composited mask (white when there is none) |
| anything in `textures =` | an external image, or a runtime override (title text, stamp image) |

Per-frame uniforms are written by name at reflected offsets: `MVP`,
`SourceSize`, `OriginalSize`, `OutputSize`, `FinalViewportSize`,
`FrameCount` (honouring `frame_count_modN`; the comp frame index —
`render(src, t, frameIndex)` — so grain and feedback advance per comp frame,
hold while paused, and match the export; feedback copies only advance when
the frame does), `FrameDirection`, `Rotation`,
`Time`, any `<TexName>Size`, and then every `#pragma parameter` value.

**`Time` is comp time, not wall time.** `app.js` calls
`fx.render(null, t)`. That single decision is what makes generative motion
deterministic: scrub to 3.5 s in the preview and render frame 3.5 s
offline, and you get the same picture.

### Layers, groups, and masks

A clip's effect stack becomes several consecutive engine layers sharing one
`groupId` (the clip id). `SlangFx.rebuild()` treats each maximal run of
same-group layers as **one masked group**:

```mermaid
flowchart LR
    IN["group input<br/>(view entering the clip's stack)"] --> H["head layer<br/>owns the mask texture"]
    H --> M["…middle layers…"]
    M --> T["tail layer"]
    T --> B["MaskBlender<br/>blend stack output over group input"]
    IN --> B
    B --> OUT["group output → next group's input"]
    H -. "Mask sampler shared with every member" .-> M
```

Masking the *group* once, rather than each effect against its own input, is
what makes a mask mean "where this whole stack applies". The head builds the
mask against the view entering the group; the tail blends the result back
over that same view with the mask's opacity and inversion.

A mask is itself a stack — `MaskComposer` renders it fresh every frame from
ordered nodes, each blending in with `add` / `subtract` / `multiply` /
`max` / `min`:

* **paint** — a canvas you brush on
* **key** — a chroma key over the layer's input or another clip
* **layer** — another clip's alpha or luma used as a matte
* **roto** — an AI subject matte, one stored frame per comp frame

Everything reduces to "a texture per frame", which is the contract that
let the roto node land without pipeline changes.

### The roto node

A roto node runs on one of **two switchable engines** (per-node
`engine` field, a select in the inspector). Both produce the identical
stored artifact — a per-frame PNG matte sequence in source space — so
storage, playback, compositing and export are engine-agnostic, and the
analyzed sequence even survives an engine switch (Re-analyze replaces it
with the new engine's output).

* **Auto subject** (`'auto'`, BiRefNet, `roto.js`) — no prompts; mattes
  the most *salient* subject, optionally framed by a box. The default.
* **Pick object** (`'sam'`, MobileSAM + OWL-ViT, `roto-sam.js`) — cuts
  out the *specific* object you click/paint or describe in text, and
  tracks it across frames.

#### Auto engine (BiRefNet)

The model takes NO prompts — feed it a frame and it returns a soft alpha
matte of the most *salient* subject. The UI is designed around that:
`＋Roto` enters a subject-framing mode that immediately previews the auto
matte on the current frame, green-tinted. If the auto pick is right (it
usually is for a clear subject), just hit **Analyze**. If the frame holds
several candidates — or the subject is small — drag a **box** around it:
the model then runs on that crop, which both *selects* the subject
(whatever dominates the box is what's salient) and buys a small subject
the model's full 1024² resolution.

**Analyze** walks the clip front to back, one independent BiRefNet pass
per frame. The only temporal state is the box itself: each frame the box
eases toward the padded bbox of the matte it just produced, so it follows
a moving subject with no tracker — and because the box only frames the
model's *view*, one odd frame can nudge it but never poison the chain the
way prompt-propagation could. An empty matte holds the box in place until
the subject comes back. `node.region` (the authored box) is never mutated;
the follow is analysis-local.

The analyzed sequence is a durable draft, not a one-shot: in Subject mode
you can scrub to a frame the matte got wrong, drag a corrective box there,
and that frame is re-matted and baked back into the sequence in place
(IndexedDB write debounced). Only Clear, a source change, or a *completed*
re-analysis discards mattes; a cancelled re-analysis merges — frames the
new walk reached are replaced, the rest keep the previous pass.

While Analyze runs, the mask overlay becomes an opaque monitor showing
each frame as it's matted (green matte tint, yellow subject box). Cancel
keeps the frames already finished — reframe and re-analyze from there.

#### Prompt engine (SAM)

BiRefNet cannot be told *which* subject — its graph has one image input
and no prompt encoder; the crop box is the only steer it supports. When
the shot needs a specific object among several (the second dancer, one
car in traffic), switch the node to **Pick object**. Guidance is either
painted — a click drops a labeled point, a drag paints a stroke of them
(Alt / right button = background), stored as per-source-time prompt
groups on `node.prompts` — or a **text query** (`node.query`, OWL-ViT
zero-shot detection) that is re-found on every analyzed frame, or both.
The pick preview runs SAM's decoder live as you paint, seeding each
decode with the previous one's low-res logits (SAM's intended
iterative-refine loop).

**Analyze** here is a *tracked* walk, not independent frames: forward
from the earliest prompt frame then backward to the start. Between
anchor frames the decoder is steered by points tracked out of the
previous frame's mask plus its low-res logits as a prior, with
SAD-based motion compensation, a mask-area sanity ladder (an implausible
jump retries with a box prompt, then holds the last mask), multi-mask
candidate selection by IoU against the previous frame, and boundary
hysteresis. The analysis monitor is **paintable**: brush a correction on
the frame on screen and the walk rewinds there, re-anchors, and
continues. Touch-ups after analysis work like the auto engine's — paint
on an analyzed frame and it re-bakes in place.

When an analyzed track loses the subject partway through, **Track from
here** re-walks only `[current frame, end]`: the blob array is pre-filled
from the stored pass so every earlier frame survives verbatim (a cancel
keeps the old tail too, since untouched slots already hold old masks).
The walk is seeded to *continue* the track — an anchor painted on the
start frame dominates; otherwise the frame's own stored mask supplies
tracked points + the logit prior, as if the original walk were resuming.
It refuses when the stored grid no longer matches (retimed/retrimmed
clip → full Re-analyze). The intended loop: scrub to the bad frame,
paint corrective points (any frame's points are an anchor, not just the
first), Track from here.

#### Motion tracking (tracker nulls)

The SAM walk doubles as a **motion tracker**: every analyzed frame also
yields one sample — the mask's alpha-weighted centroid, principal-axis
angle (image second moments) and bounding box, in SOURCE space, keyed by
source time exactly like the masks (`node.track`, persisted with the
node). **⌖ Tracker** bakes those samples into a `kind: 'track'` clip — a
**tracker null**: a layer that renders nothing and exists only to carry a
transform. Baking walks comp frames, looks samples up by source time
(so a moved/trimmed/retimed clip still bakes correctly), maps each
through the source clip's live transform, and writes plain keyframes:
x/y absolute comp px, rotation = the principal axis unwrapped mod 180°
and zeroed at the track's start, scaleX/scaleY = uniform bounding-box
scale (100% = first frame). Re-analyzing auto-rebakes an existing
tracker (`node.trackClipId`).

Tracking is **its own workflow, not a mask**: the inspector's **Track**
section on media clips creates a `trackOnly` SAM roto node — same
machinery (pick, Analyze, Track from here, text query), but the node
never composes a matte (`prepareRotoNode` bails, the Mask section
filters it out), so the clip's pixels are untouched. The mask-section
roto row *also* offers ⌖ Tracker, so a clip you matted gives you its
motion for free.

Other layers reference a tracker through the **driver system**: any
property's `~` driver with `source: 'track'` reads one channel (X / Y /
Rotation / Scale) of the null's baked keyframes at comp time —
`replace` + absolute pins a layer onto the tracked object; `add` +
motion (Δ from track start) makes a layer ride the movement on top of
its own keyframes. The lookup is `evalProp` on the null's props — base
keyframes only, never the null's own driver — which is what makes
reference cycles impossible. Deleting the null makes its drivers read 0,
like audio drivers with no audio.

Mechanics worth knowing:

* **One inference at a time, ever**: every model call from either engine
  (BiRefNet, SAM encoder/decoder, the text detector) chains through app.js's
  `rotoRun` promise gate — onnxruntime-web sessions deadlock the main
  thread on concurrent `run()`.
* **Auto model layer** (`roto.js`): the onnx-community BiRefNet_lite export —
  input `[1, 3, 1024, 1024]` float32, squish-resized (aspect NOT
  preserved; that matches training), ImageNet mean/std; output logits →
  sigmoid → per-pixel alpha. fp16 weights on the WebGPU EP (wasm
  fallback), float32 graph I/O; `segmentFrame` self-corrects once if an
  export demands half-float tensors. The `.onnx` loads from a HF URL on
  first use and lands in the Cache API; override URL/tensor names via
  `localStorage['lowkey-studio.roto-config']` — BiRefNet general / HR /
  matting exports share the same contract, so swapping variants is just a
  URL. The matte is genuinely soft: treat probabilities as alpha, never
  threshold them for display.
* **Prompt model layer** (`roto-sam.js`): MobileSAM in samexporter's
  encoder/decoder split (encoder: long side 1024, HWC float32 RGB 0-255 →
  `[1, 256, 64, 64]` embedding; multi-mask decoder: points/box prompts +
  a 256² low-res logit prior). Point coords live in resized-image space;
  prompts persist in *source-pixel* space and scale at decode. OWL-ViT
  (base-patch32 via transformers.js, fp16 WebGPU) turns a text query into
  a box prompt per frame. All URLs override via
  `localStorage['lowkey-studio.roto-sam-config']` (its own key — the two
  engines need different ort-web builds, so they must not share `ortUrl`).
* **Masks live in SOURCE space, keyed by SOURCE time** (`seq.src0` +
  `seq.srcStep`), so trims, moves and retimes after analysis still find
  the right frame. Each tick the frame's PNG (IndexedDB `roto:<nodeId>`,
  LRU-decoded to ImageBitmaps) is drawn through the compositor with the
  source clip's live transform into the node's comp-space matte target —
  exactly the layer-matte contract, so the engine is untouched.
* **An all-inactive stack must not cut the clip.** An empty mask compose
  is black; before a roto node has its analysis (or when its source clip
  is gone) it reports `active: false` and `drawForClip` ignores the mask
  entirely rather than blanking the clip.
* The offline exporter awaits `prepareRotoFramesExact(t)` right after
  `seekMediaExact` — the preview tolerates a one-frame-stale mask while
  bitmaps decode; the render must not.
* Deleting the node (or the whole mask) deletes its IndexedDB record;
  deleting the clip leaks it until the next project load, same as the
  rest of the mask stack's GPU state. Expand and
feather run as GPU post-passes inside `MaskComposer.encode` (caps: 64 px
expand, 250 px feather).

Media clips use the same node stack, but the result **multiplies the clip's
alpha at composite time** instead of gating a group — that's what makes a
chroma key on a media clip behave like a real green-screen cut.

---

### Depth layers

A **depth layer** is a media clip with `clip.depth` and a synthetic
`depth:<clipId>` asset (comp-sized, like a splat). It shows an analyzed
depth map of ANOTHER clip, drawn through that clip's live transform, and
exists to be a matte: Mask → ＋Layer (luma) on any clip or adjustment layer.

* **Model** (`depth.js`): Video Depth Anything Small, Apache-2.0, fp16, run
  as two graphs split at the ViT tokens (encoder `[1,3,518,910]` → 4 ×
  `[1,2405,384]`; temporal head 4 × `[32,2405,384]` → `[32,1,518,910]`
  disparity, near = bigger). Picked because it is a VIDEO model: the head
  sees 32 frames at once, so depth doesn't flicker, which is what a matte
  needs. `DepthStream` follows the reference `infer_video_depth`: windows
  advance 22 frames, the first 10 slots of each are keyframes carried from
  the previous window (slot 0 = frame 0, the global anchor; slot 12; the
  last 8), each window is least-squares scale/shift-aligned to the last
  through the two keyframe slots, and the 8 overlap frames cross-fade. The
  window's features stay on the GPU (encoder outputs `copyBufferToBuffer`
  into the head's input buffers on ORT's device); `gpuFeatures: false` in
  `localStorage['lowkey-studio.depth-config']` round-trips through JS
  instead. Model calls go through `rotoRun`, and the job holds `rotoJob`, so
  roto and depth never run concurrently.
* **Storage**: like roto, SOURCE space keyed by SOURCE time (the
  `rotoWalkPlan` grid), in IndexedDB `depth:<store>`. Frames are 16-bit (8
  bits steps visibly once a tight slice stretches the range), delta-coded
  per row and deflated. Normalization is **global** (`seq.lo/hi` =
  0.5/99.5 percentiles over the whole clip). A per-frame stretch would make
  the matte pump. Each analysis writes a new store id through history, so
  undo of a re-analysis brings the old frames back, and the boot sweep frees
  stores nothing references.
* **Per frame** (`renderDepths`, right after `renderSplats`, in the tick and
  the exporter): stored frame (r16uint) → grade pass in source space (joint
  bilateral upsample guided by the source frame = *Edge refine*; mode curve:
  Ramp / Slice / Focus; gamma, invert, output levels) → optional expand /
  feather via `MaskComposer`'s post passes (comp px converted through the
  source's scale) → composite into the layer's comp-sized texture with the
  source's transform. Playback keys off the presented frame
  (`rotoFrameIndexLive`), and the exporter awaits `prepareDepthFramesExact`.
  `matteSourceClips` adds each depth layer's source so a hidden source is
  still seeked.
* **Depth of field**: ＋Depth blur adds an adjustment layer with
  `depth-blur` whose mask is the depth layer, switches the depth layer to
  Focus (a circle-of-confusion map) and hides its track. depth-blur declares
  `#pragma mask_control`: the engine then skips that group's MaskBlender mix
  (`group.control`), because the shader reads `Mask` as a per-pixel blur
  radius (gather-as-scatter: a sample counts only if its own circle reaches
  the pixel, so sharp subjects neither smear outward nor get background
  gathered over them). Mixing through the mask again would apply it twice.

## 6. The trick worth understanding: isolated media effects

Effects on a media clip must touch that clip and nothing else, so they
cannot live in the shared adjustment chain. Each such clip gets a **private
headless `SlangFx`** on the same device, sharing `moduleCache` so a preset
used twice still compiles once.

That much is straightforward. Coverage is the hard part.

A slang preset is written for an opaque framebuffer and signs off with
`FragColor = vec4(rgb, 1.0)`, so the alpha coming out of a chain says
nothing about where the effect actually landed. Both guesses are wrong:
assume the clip's original silhouette and a blur has nothing to soften
into; trust the shader's alpha and every effect covers the whole comp.

So studio doesn't guess. **Every effected media clip runs its stack twice**
— once for colour, once over a white silhouette of the clip on a
transparent background. Whatever the stack does to those white pixels *is*
what it did to the coverage: a blur blurs it, a warp warps it, a colour
grade leaves it alone. That second output is the matte, and it's why
`mediaChainFor` builds two engines rather than two passes of one (a
preset's feedback buffers must not interleave colour and matte frames).

```js
mediaFxViews.set(clip.id, {
  view:    chain.finalView,   // the processed picture
  covView: matte.finalView,   // where the effect actually reached
});
```

The processed result then composites as a full-frame quad wearing the
clip's opacity, blend mode and mask — the transform already happened inside
the isolate pass.

**Track colour grade.** `track.grade` (see `color-grade.js`) rides this same
path: `chainEffects(clip)` puts a synthetic `grade:<clipId>` entry
(`shaders/color/grade/`) FIRST in every media clip's chain on a graded
track, so footage is corrected before its creative effects, and a clip
dropped onto the track is graded with no further step. It never joins the
matte chain (colour can't move coverage; a grade-only clip's matte chain is
empty, i.e. its silhouette). `applyParamsFor` fills its uniforms from the
track (`gradeUniforms`), not from effect params; a neutral or disabled grade
isn't in the chain at all. LUTs live once per project in `comp.luts`
(`{name, size, dataURL}` — the 8-bit strip PNG: N tiles of N×N, sampled
trilinearly by the shader) and tracks reference them by id; `lutBitmaps`
decodes each once (no colour management), and `stackKey` includes whether
it has, so a chain rebuilds with the LUT bound the moment it decodes. The
sidebar's **◐ Color** mode (`renderColorPanel`; `renderInspector` routes to
it while shown) edits the grade: four wheels (dot = Cb/Cr push on the
vectorscope's axes, slider = level), the primaries, LUT load / mix / order
(before the grade for log conversion, after it for a look), on/off, hold
to compare, reset, copy to all tracks. Drags are one undo step each
(`gradeGesture`).

---

## 7. Parameters, keyframes, drivers

Per frame, for every live layer:

```js
const tc = t - hit.clip.start;                    // clip-relative
for (const meta of rt.paramMeta) {
  const prop = effect.params?.[meta.name];
  let v = prop ? drivenEval(prop, tc, t) : meta.default;
  if (meta.max > meta.min) v = clamp(v, meta.min, meta.max);
  rt.paramValues.set(meta.name, v);
}
```

`drivenEval` is `evalProp` plus an optional **driver** — a JSON object at
`prop.driver` that modulates the keyframed base:

| source | signal |
| --- | --- |
| `osc` | sin / triangle / saw / square / pulse / bounce / value-noise of **clip-relative** time, so a moved clip carries its motion |
| `audio` | a per-frame envelope of a frequency band (`level` / `bass` / `mid` / `treble`), followed directly (`level`, with a release tail) or turned into decaying pulses at onsets (`beat`) |

combined by `mode`: `add` (property units), `multiply` (percent), or
`replace` (ignore keyframes entirely).

**Audio drivers read precomputed data, never a live AnalyserNode.**
`audio-analysis.js` decodes a mono mixdown at 22.05 kHz, splits bands with
RBJ biquads in plain JS, and produces one envelope value per comp frame
plus onset times. That is what makes scrubbing backwards, realtime
playback, and the offline exporter agree. Two consequences worth knowing:

* the mixdown includes **muted and hidden tracks**, so a silent "beat
  track" can drive visuals without being audible;
* the analysis is keyed on an arrangement fingerprint (`audioDriveKey`) and
  recomputed in the background when it drifts — until it lands, audio
  drivers read 0 and the driver panel says so.

Transform props are evaluated the same way, in `drawForClip`, so position
and opacity can be driven by the bass exactly like a shader parameter can.

---

## 8. Sound

Playback: each clip with audio gets a Web Audio chain —
`source → its audio effects → its volume fader → master gain` — rebuilt
only when its stack changes, and re-driven from the same keyframe/driver
machinery every frame (`applyAudioChain` pushes values with
`setTargetAtTime`, so a dragged slider glides instead of clicking).

Every parameter in `audio-fx.js` is deliberately an **AudioParam**. That
single constraint is what lets one `build()` serve both the live
`AudioContext` and the offline export mix — the exporter rebuilds the
identical graph in an `OfflineAudioContext` with the same curves baked as
scheduled ramps.

---

## 9. Persistence

| What | Where |
| --- | --- |
| Comp JSON, project name, playhead, serialized masks (autosave) | IndexedDB `lowkey-studio` / `media`, key `autosave` (legacy `localStorage['lowkey-studio.project.v2']` is read once, then cleared) |
| Media blobs | IndexedDB `lowkey-studio` / `media`, keyed `asset:<id>` |
| Saved custom shaders | `localStorage['lowkey-studio.saved-shaders']` |
| Inspector section collapse state | `localStorage['lowkey-studio.insp-sections']` |

Saves are debounced 700 ms (`scheduleSave`), flushed on `pagehide` /
hidden, and queued so they land in order; a failed save shows ⚠ on the
project button until one succeeds. Painted mask canvases serialize as PNG
data URLs. Shape-layer assets are regenerated from the model rather than
stored. Media that fails to restore stays in the project as an offline
entry (never silently dropped), and removing media keeps its blob so undo
can bring it back (`rehydrateMissingAssets`).

Masks are serialized only into saved JSON (`projectJSON`), never into the
live comp, so undo snapshots stay small. Re-imported media is matched to an
existing blob by content (size + SHA-256 of the first/last 2 MB, the
`asset-index` record); a boot-time `sweepStorage` deletes `asset:`,
`proxy:` and `roto:` records that neither the autosave nor any saved project
references. Decoded audio is shared per in-flight decode and released after a
minute unused. Deleted clips park their masks (GPU freed, CPU kept) until
undo brings them back.

Two guards worth knowing about, because both fix real data-loss bugs:
`masksLoaded` stays false until `loadClipMasks` has hydrated the project,
so a save racing the restore can't blank out masks it hasn't read yet
(`restoring` likewise holds every autosave until `applyProjectData` ends); and
when a host app launches studio with media to import, `stashAutosavedProject`
preserves the previous session before the fresh comp clobbers it.

---

## 10. Export

Two paths, deliberately different:

**Record** — plays the comp once in real time, `canvas.captureStream(fps)`
into a `MediaRecorder` with the master audio mixed in. Simple, works
everywhere, and only as accurate as realtime playback.

**Render** — offline, roughly 4× realtime, and the accurate one:

```js
for (let f = 0; f < totalFrames && !job.cancel; f++) {
  const t = f / fps;
  await seekMediaExact(t, …);        // frame-exact video seeks, not clock sync
  uploadMediaFrames(t, activeMedia);
  prepareMasks(t);
  await prepareMediaFxSettled(t, activeMedia);
  compositeFrame(t);
  await syncFxChainSettled(t);
  applyParams(t);
  fx.render(null, t);
  const frame = new VideoFrame(canvas, { timestamp: … });   // sync: the canvas
  encoder.encode(frame, { keyFrame: f % (2 * fps) === 0 }); // only holds this frame
  frame.close();
  while (encoder.encodeQueueSize > 8)
    await new Promise((r) => encoder.addEventListener('dequeue', r, { once: true }));
}
```

Audio is rendered first through `OfflineAudioContext` and muxed as a track;
video goes through WebCodecs `VideoEncoder` into a webm or mp4 muxer.

**Never put `setTimeout` in this loop.** Chrome throttles timers to ~1/s in
occluded or background windows, which turns a 4-second render into minutes.
Event- and message-based waits are exempt — hence the `dequeue` listener
above and `nextTask()`'s `MessageChannel` hop for UI yields.

The same path powers *edit-and-save*: when a host app launches studio with
a `saveUrl`, the rendered blob is `PUT` back to it.

---

## 11. The UI layer

**Timeline** (`timeline.js`) owns presentation and interaction state — zoom,
scroll, selection, expansion — and mutates the comp directly, but defers all
policy to a `host` interface provided by `app.js` (`propList`, `setPropValue`,
`toggleAnim`, `onModelChange`, …). If you need the timeline to do something
new to a property, the host contract is the seam.

Selecting many: a drag from empty lane space draws a **marquee**
(`_marqueeStart`) kept in content coordinates, selecting every clip and
keyframe it touches live (Shift/Ctrl/⌘ add to the prior selection); near
or past an edge of the lanes a per-frame loop scrolls that way, faster the
further out, so the box reaches the whole comp. A press that never moves is
still the old "click empty space clears". A **track head** click that never
becomes a reorder drag selects by track (`selectTrackClips`): plain = that
track's clips, Ctrl/⌘ = toggle the track in or out, Shift = every track from
the last clicked head (anchored on the track object, so a reorder between
clicks still ranges right). Heads whose clips are all selected get `.sel`.

Edge drags come in three kinds, picked at pointerdown in `_clipPointerDown`:
an edge that butts against a neighbour **rolls** the cut (both clips change,
nothing else moves), Shift **ripples** (later clips on the track follow the
clip's end), and Alt — or an edge with no neighbour — trims the one clip
alone. All three go through `_setLeftEdge` / `_setRightEdge`, bounded by
`_leftLimit` / `_rightLimit`. The **split tool** (`setTool('razor')`, toolbar
🔪 or C) turns a press on the lanes into `cutAt`, and `_updateCutLine` draws
the hover line at the time `_cutTarget` says that press would cut.

**Inspector** (`app.js`, `renderInspector`) is rebuilt from the focused clip:
identity header, source line, then sections (transform, mask, effect stacks).
The panel always keeps a layer in focus — with no selection it falls back to
the topmost layer live at the playhead, so the `+ Effect` picker always has
somewhere to put things.

There is one rule about rebuilding it. A **value** commit — a slider let go
of, a number typed — cannot restructure the panel, so it doesn't rebuild it:

```js
onModelChange({ structural: false, propKey: def.key })
  → syncInspProp(key)      // update that row in place
  → (no renderInspector)
```

A rebuild replaces every node, which costs the panel's scroll position and
the user's keyboard focus — deep in an effect stack that snaps the control
you're adjusting out of sight. Structural changes (adding an effect,
twirling one open, undo) still rebuild, and carry the scroll offset across
while the same layer stays in focus.

**Add-effect picker** reads `effects.json` — categories plus preset paths —
and is also where saved custom shaders appear.

---

## 12. Writing an effect

A bundled effect is a directory under `shaders/<category>/<name>/`:

```ini
# name.slangp
shaders = 1
shader0        = name.slang
filter_linear0 = true
scale_type0    = source
scale0         = 1.0
wrap_mode0     = clamp_to_edge

parameters = "amount;radius"
amount = 1.0
radius = 4.0
```

```glsl
#version 450

layout(push_constant) uniform Push
{
    vec4  SourceSize;
    vec4  OriginalSize;
    vec4  OutputSize;
    uint  FrameCount;
    float Time;
    float amount;
    float radius;
} params;

#pragma parameter amount "Name: mix"          1.0 0.0 1.0  0.01
#pragma parameter radius "Name: radius (px)"  4.0 0.0 32.0 0.1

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

void main() { FragColor = vec4(texture(Source, vTexCoord).rgb, 1.0); }
```

Then add it to `effects.json`:

```json
{ "name": "name", "path": "shaders/category/name/name.slangp", "category": "category" }
```

House conventions the bundled shaders follow:

* The `#pragma parameter` description is prefixed with the effect's own name
  (`"Blur: radius"`); the inspector strips the prefix when something readable
  is left, and the timeline lane keeps the full string.
* Output `vec4(rgb, 1.0)`. Coverage is handled by the matte pass (§6), not by
  the shader's alpha.
* Work in **height-normalised space** (`asp = OutputSize.x * OutputSize.w`)
  so an effect means the same thing at any aspect ratio.
* Anything with a feedback buffer moves **per frame**, not per second — say
  so in the parameter label (`"trail life"`, `"flow (% per frame)"`).
* Drive amplitude, not position, from automation: an audio-driven parameter
  should change how hard something is hit, not teleport it.

Multi-pass presets add passes and read `Original` for the clean picture —
see `shaders/music/echo-tunnel/` for a feedback accumulator split across two
passes, which is the pattern to copy when a buffer must not be re-printed
every frame.

**Custom shaders** (the `✎ custom shader` entry) skip all of this: the effect
carries its `source` in the comp JSON, and `app.js` serves it to the engine
through a virtual filesystem under `custom/<n>/`. Compiling swaps the virtual
file, calls `fx.invalidateModules(dir)` — the module cache is keyed by path
and would otherwise stay stale — and rebuilds.

---

## 13. Invariants and gotchas

* **`node studio/publish.mjs` after every change.** The dev server serves
  `docs/studio/`, not `studio/`. Nothing you edit appears until you publish.
  New *runtime* files must also be added to `publish.mjs`'s `FILES` list
  (`DIRS` covers `engine/`, `vendor/`, `shaders/`, `demo/` wholesale).
* **An occluded window has no `requestAnimationFrame`.** Screenshots go
  stale and remote-driven sessions look frozen. This is also why the export
  loop is event-driven.
* **`copyExternalImageToTexture` needs `RENDER_ATTACHMENT`** on the
  destination, or it fails silently.
* **Firefox rejects `HTMLVideoElement`/`VideoFrame`** in
  `copyExternalImageToTexture` (TypeError → a silent black frame); video
  frames route through an `OffscreenCanvas` hop.
* **Undo replaces the comp object.** Anything holding a clip or effect
  reference across an undo is holding a corpse — go back through
  `findClip` / `findEffect`.
* **`gcEffectState` nulls `runtime` rather than deleting layers**, which is
  what makes it safe mid-frame: the engine skips layers without a runtime
  instead of sampling freed textures.
* **`window.studio`** is the console/test handle: `{ timeline, assets,
  onModelChange, importFiles, addAssetAt, setBinOpen, renderCompAudio,
  mixCompAudio, audioEntries, audioChains }`, plus `window.comp()` and
  `window.fx`. A mixdown has no picture to eyeball, so `renderCompAudio()`
  is the only way to see what the audio path did.

---

## 14. Dev loop

```bash
node studio/publish.mjs      # studio/ → docs/studio/
node studio/serve.mjs        # http://localhost:8790/studio/
```

Chrome/Edge 113+ (WebGPU required). Commit `studio/` and `docs/studio/`
together — the published copy is what GitHub Pages serves at
`lowkeyviewer.com/studio/`.
