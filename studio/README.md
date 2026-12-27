# Lowkey Studio

A keyframe compositor for layering media and GPU shader effects, running
entirely in the browser on **WebGPU** — After-Effects-style timeline, clip
editing, per-property keyframes with easing, mask painting, and a live
shader editor. No install, no upload: media stays on your machine.

This directory is the **source of truth** for the studio app in the loki
monorepo. The published copy lives at `docs/studio/` (served by GitHub
Pages as the *Studio* tab of the docs site).

**[ARCHITECTURE.md](ARCHITECTURE.md)** is the technical tour: what each
module owns, what happens in a frame, how the shader engine and the mask,
driver and export paths fit together.

## Effects, layers, and scope

Every clip — media or fx — owns an ordered **effect stack** (`clip.effects`).
Where the stack runs is the only difference between the two clip kinds:

| stack lives on   | what it processes                                    |
| ---------------- | ---------------------------------------------------- |
| a **media** clip | that clip alone, before it composites into the frame |
| an **fx** clip   | every layer below it — an *adjustment layer*         |

A clip's mask gates its whole stack as one group (on an fx clip) or cuts the
clip's alpha (on a media clip), so masking a group of effects means masking
one clip.

**Layers vs. effects in the UI.** `+ Layer` makes layers — an empty
adjustment layer, a title, or a shape layer you draw onto the preview. The
`＋` search box and the inspector's `+ Effect` only ever *stack onto a clip*:
the search box targets whichever layer the inspector has in focus (there is
always one — the inspector falls back to the topmost layer live at the
playhead rather than showing nothing), and `+ Effect` targets its own row's
clip.

**Move effects between layers** by dragging the dotted grip next to an
effect in the inspector onto a timeline clip. You can also drop on a
track name when it holds one clip. Drag **Move all** in the Effects or
Sound heading to move that whole section in order. The destination keeps
its existing effects first.

Drop visual effects on **＋ Layer** to create an adjustment layer directly
above the source with the same start and duration. Sound and clip masks
stay on the source. For an existing adjustment that spans the source,
keyframes keep their timeline positions. Between separate media clips
they stay relative to the clip start. Undo reverses the whole drop.

**Move and resize titles and shapes** directly in the preview. Drag the
layer to move it, an edge to resize one axis, or a corner to resize both.
Hold **Shift** while dragging a corner to keep the proportions, or **Alt**
to scale from the centre. Arrow keys nudge by one pixel, or ten with Shift.
For a stretched title, right-click its box and choose **Restore proportions**.

**Shape layers** hold a *list* of shapes (`clip.shapes`), each with a preset,
a fill and a rect in the layer's unit texture space; array order is z-order.
`+ Shape` in the inspector draws another one into the same layer. The
texture square is the layer's footprint, so adding or removing a shape
shrink-wraps it onto the union of the shapes and applies the inverse change
to the clip transform (values *and* keyframes) — the box the gizmo drags
always hugs the shapes, and nothing moves on screen when it refits.

Implementation: an engine layer is one *effect*, and the layers a clip
contributes share that clip's id as their `groupId` — `SlangFx.rebuild()`
then builds the group's mask once on the head layer and blends the stack's
output back over the group's input at the tail. A media clip's stack can't
live in that shared chain (it must not see other layers), so those clips get
a private headless `SlangFx` fed a transparent frame holding the clip alone;
the processed result composites as a full-frame quad, gated back to the
clip's own alpha unless *let effects spill outside the media* is on.

## Glitch & analog

Search for these names in **+ Effect**. Use an adjustment layer to glitch
the whole picture, or apply an effect directly to a clip to isolate it.

| Preset | What it does | Try this |
| --- | --- | --- |
| `block-shift` | Cuts the picture into shifting strips with green/magenta and yellow/cyan fringes. | For a still title set **changes/sec** to 0. For scattered tiles try 12 columns, 0.35 density and 3% Y shift. |
| `jpeg-crush` | Quantizes 8×8 DCT coefficients and reduces colour detail. A corrupted DC value shifts the brightness or colour of consecutive blocks. | Try quality 5 and DC corruption 0.4. Increase the restart interval for longer runs of damaged blocks. |
| `composite-crawl` | Encodes colour onto a carrier, then separates it from brightness. Fine textures turn into rainbows and saturated edges crawl. | Reduce dot crawl and raise the line comb filter to clean up vertical edges. Increase phase drift for rolling hue changes. |
| `bit-slip` | Loses bit alignment in a stream of packed RGB pixels. | Set offset to 8, drift and stuck bit chance to 0 for a clean channel swap. Add drift to make the colours break up along a line. |
| `broadcast-breakup` | Freezes macroblocks and corrupts colour during digital TV dropouts. | Increase dropout chance for a weaker signal. |
| `datamosh` | Drags old pixels along with motion in the current frame. | Cut between moving shots under one adjustment layer. |
| `datamosh_skin` | Concentrates motion smearing around skin tones. | Narrow the skin tolerance to protect the background. |
| `rf-ghost` | Adds delayed reflections, rolling hum bars, interference and snow. | Spread the ghosts apart for a double image. |
| `chroma-shift` | Separates RGB channels towards the edges of the frame. | Increase falloff to keep the centre sharp. |
| `dead-panel` | Simulates cracked LCD glass, pooled liquid crystal and pressure fringes. | Move the impact point over the subject. |
| `feedback-echo` | Feeds a transformed copy of the previous frame back into the picture. | Combine a slight zoom with rotation for spiral trails. |
| `magnet-warp` | Bends the picture and shifts colour around a simulated magnet on a CRT. | Animate the magnet across a title. |
| `pixelsort` | Stretches selected brightness ranges into streaks. | Lower the threshold to catch more of the picture. |
| `slice-glitch` | Combines sideways jumps, waves and bursts of inverted blocks. | Increase bursts/sec for rapid interruptions. |

For tape tracking and sync loss, see `vhs-bootleg` and `scrambled-crt`
under **CRT & retro displays**. For hits on the beat, see `beat-glitch`
under **Tempo-synced**.

## Retro CG

Search **VDP2** in **+ Effect** or open **Retro CG**. These
post-processing effects use the current frame as their texture. Apply one
to a clip, or put it on an adjustment layer to process the whole scene.
The mesh effects estimate relief from brightness, so bright areas appear
raised even if they are distant in the original shot.

| Preset | What it does | Try this |
| --- | --- | --- |
| `vdp2-affine` | Warps texture coordinates across small triangles and interpolates colour between their corners. | Lower **facets per height** for larger polygons. Set **texture warp** and **vertex colour** to zero for a simple pixel and palette treatment. |
| `vdp2-chrome` | Reflects the input across angular facets with a banded blue tint. | Mask it to a subject. Set **spin** to zero and keyframe **angle** to steer the reflections. |
| `vdp2-gouraud` | Moves a lamp across the image, interpolating highlights between vertices and casting short shadows. | Raise **remove texture** to isolate the lighting. Use **orbit** to change direction or stop the lamp. |
| `vdp2-water` | Refracts the picture under moving blue ripples and a network of bright caustics. | Increase **perspective** for a receding surface. Set **blue tint** to zero to retain more of the source colour. |

The default raster is 352 × 224. Try **columns** at 176 for wider pixels.
**Levels per channel** controls colour banding, and **ordered dither**
softens the steps. **Mix** at zero restores the full-resolution input.

## CRT tubes

For a close-up of individual phosphors, search **+ Effect** for these
presets under **CRT & retro displays**. View the result at 100% zoom.

| Preset | Pixel shape | Starting point |
| --- | --- | --- |
| `crt-wizard` | Tall, slightly tapered marks with hot centres, dark gaps and colour bleeding along each scanline. | Try saturated artwork on black. The default 8.8 px **pixel pitch** and 2.44 **row spacing** put rows about 21.5 px apart. Lower pitch to 5 px for finer detail. |
| `crt-honeycomb` | Interlocking rows of hexagonal phosphors. | Keep **row spacing** near 0.87 for regular hexagons. Lower **mark width** for darker seams. |
| `crt-chevron` | Folded strokes that form zigzag columns. | Raise **mark height** to join the strokes or increase **RGB separation** for coloured edges. |

**Pixel pitch** sets the horizontal distance between centres in output
pixels. **Row spacing** multiplies that distance. **Spot growth** lets
bright marks fill more of the gap. **Glass glow** spreads their light
onto nearby marks. **Grain** stays fixed to the screen during playback.

### Tube simulations

In **CRT & retro displays**, these three presets simulate the video input,
electron beam and faceplate in separate passes. Try them on an adjustment
layer over the finished picture. They also work on a single clip, where
the original alpha limits the visible result.

| Preset | Display model | Starting point |
| --- | --- | --- |
| `crt-delta` | Spherical tube with triangular clusters of red, green and blue dots. | Warm 480-line interlaced TV with softer colour detail. Put `composite-crawl` before it for a noisy feed. |
| `crt-arcade` | Curved cabinet monitor with staggered slots in the shadow mask. | Progressive 240-line RGB. Raise **spot growth** to fill the gaps between scanlines in bright areas. |
| `crt-aperture` | Cylindrical tube with continuous vertical phosphors and two damper wires. | Progressive 480-line monitor. Increase **damper wire shadow** to bring out the support wires. |

**Beam current** controls brightness. **Voltage sag** makes the raster
expand and dim under a bright load. **Gun offset** separates colours
towards the corners. **Phosphor diffusion** softens the mask locally,
while **glass halation** scatters light farther into the shadows.

**Interlace** holds alternate lines for one composition frame. Set it to
zero for progressive playback. **Half-life** controls phosphor trails in
composition frames, so the same value lasts longer at lower frame rates.
The raster is limited to the smaller of 768 lines and the composition
height. Check the mask at 100% zoom. If scaling causes moiré, lower
**mask contrast** or adjust **triad pitch** in output pixels.

## Layout

```
studio/
├── index.html, app.js, comp.js, compositor.js,
│   timeline.js, shader-editor.js, style.css     the app
├── effects.json         generated shader-preset manifest
├── engine/              slangfx-web runtime (WebGPU multi-pass engine +
│                        wasm-toolchain glue) — vendored from the slangfx repo
├── vendor/              glslang.wasm (GLSL→SPIR-V) + twgsl.wasm (SPIR-V→WGSL)
├── shaders/             the bundled .slangp effect presets
├── publish.mjs          copy runtime files → ../docs/studio
└── serve.mjs            dev server for the docs tree (port 8790)
```

## Develop

```bash
node studio/publish.mjs      # sync studio/ → docs/studio/
node studio/serve.mjs        # http://localhost:8790/studio/
```

Open in Chrome/Edge 113+ (WebGPU required).

## Upstream

The shader **engine, compiler toolchain glue, presets, and CLI** live in
the [slangfx](https://github.com/SteveCastle/slangfx) repo — that's where core library
changes happen. `engine/`, `vendor/`, and `shaders/` here are vendored
snapshots; re-copy from slangfx (`web/src`, `web/vendor`, `shaders/`) to
pick up upstream changes, then re-run `publish.mjs`.
