# loki-reshoot

**AI video with sound from reference images, videos and audio**, from the command line. A single self-contained binary running
MiniMax **H3 reference-to-video** (`ref2va`): give it a photo, a clip, a voice or a song and a prompt, get an **mp4 with native
generated audio** back. No ComfyUI, no Python, no PyTorch: the whole engine (int8 tensor-core GEMMs, Sage-style int8/fp8 attention,
NVFP4 text encoder, 3-D video VAE, BigVGAN audio VAE) is CUDA written from scratch and driven from Rust. Runtime dependencies: the
NVIDIA driver and `ffmpeg` (auto-downloaded on Windows when missing).

```
loki-reshoot --animate photo.jpg --describe "a woman taking a mirror selfie in a sunlit room" -d 5   # living photo
loki-reshoot -i hero.png -a theme.mp3 -d 6 -P prompt.txt -o hero.mp4                                # image + music
loki-reshoot -i face.png -v dance.mp4@2,4 -P prompt.txt                                              # motion transfer
```

It reproduces the ComfyUI `video_minimax_h3_r2v` workflow (`MiniMaxH3ReferenceToVideo` → `BasicGuider` (cfg 1, one DiT pass
per step) → `SamplerCustomAdvanced` `res_multistep` / `simple` schedule / 20 steps → video + audio VAE decode → mp4), and
every component was validated against ComfyUI's implementation (see *Validation*).

## Part of the loki- toolkit

`loki-reshoot` is one of a family of small, composable media tools that share one set of conventions, so they chain with each other
and with ordinary Unix tools, and are easy for agents to drive:

| tool | does | engine |
|---|---|---|
| [loki-retouch](../loki-retouch) | image editing, upscaling, restoration, compositing | Qwen Image 2.1 |
| **loki-reshoot** (this repo) | reference images / videos / audio -> video with sound | MiniMax H3 |

- **Inputs** are files, or `-` for stdin (any one of `-i -`, `--animate -`, `-v -`, `-a -`, `-P -`); the **result** is a file whose path is
  printed on stdout (`--json` prints a JSON object instead), or the mp4 itself on stdout with `-o -` (fragmented mp4).
- **Progress and diagnostics go to stderr only**; `-q` silences them. Exit status: 0 ok, 1 error, 2 usage error.
- Every mp4 written carries a `loki` generation record in its `comment` tag: the prompt, seed, steps, size, length, references and
  command line as JSON (the Lowkey Media Viewer shows it in its Generation panel; see `../CONVENTIONS.md`, "Provenance").
- `-p/--prompt`, `-P/--prompt-file`, `--seed`, `--steps`, `--show-prompt` mean the same thing in every tool; models are found next to the
  binary, in `./models` and in `$LOKI_MODELS` (see `../CONVENTIONS.md`).
- `lokictl` (the Lowkey Media Server client) is separate: these tools never talk to a server.

```
loki-retouch --preset restore -o - old.jpg | loki-reshoot --animate - -d 5 -o alive.mp4
loki-retouch -p "make it night" -o - photo.jpg | loki-reshoot --animate - --json -o night.mp4
```

Agent skills for both tools live in `.claude/skills/` (Claude Code and OpenCode read that folder).

## Usage

```
loki-reshoot --prompt TEXT [OPTIONS]

  -p, --prompt TEXT / -P, --prompt-file F   prompt (- = stdin); address references with <Picture 1>, <Video 1>, <Audio 1> tags
  -i, --ref-image PATH|-                reference image            (repeatable, up to 9)
  -v, --ref-video FILE[@START[,DUR]]    reference video, seconds   (repeatable, up to 3)
  -a, --ref-audio FILE[@START[,DUR]]    reference audio            (repeatable, up to 3)
      --no-video-audio                  ignore the soundtracks of reference videos
  -o, --out PATH|-                      output mp4, or - for the mp4 on stdout (default reshoot_<seed>.mp4)
  -d, --duration SECONDS                default 5 (snapped up to the model's 17k+5 frame grid @ 24 fps)
      --frames N                        exact frame count instead of --duration
      --chunk-seconds S  --context-frames 5|22|39  --chunk-prompt TEXT...   long videos (past 15 s), see "Long videos"
      --size WxH | --aspect W:H --megapixels F    output size (default: first reference's aspect at 0.4 MP)
      --model h3|fast                   h3 = MiniMax H3 (default, best quality); fast = FastH3 Omni (8 steps + sparse attention)
      --dense-attention                 fast: full attention instead of VSA
      --passes 2|1                      2 = two-pass, best quality (default); 1 = one pass at the output size
      --first-pass-mp F (0.5)  --refine-steps N (3 fast / 6 h3)  --refine-denoise F (0.3)  --upscaler PATH|NAME
      --sampler euler|res-multistep|er-sde  --scheduler simple|sgm-uniform   (defaults: er-sde + sgm-uniform for two passes)
      --steps N (20 h3 / 8 fast)  --seed N  --ref-image-size match|max  --no-audio  --crf N (18)  -q  --json  --show-prompt  --prompt-guide  --meta JSON|--meta-file FILE
      --dit / --text-encoder / --video-vae / --audio-vae PATH|NAME   model files (a bare NAME is looked up in the model folders)
      --ffmpeg PATH
```

Reference tags are numbered per type in command-line order: `<Picture i>` for `--ref-image`, `<Video k>` for `--ref-video`, and
`<Audio j>` for the soundtracks of the reference videos first (in video order) and then the `--ref-audio` clips. They are printed
at start-up. The model is very sensitive to prompt wording: say explicitly which reference drives which part of the shot, e.g.

```
loki-reshoot -i hero.png -a theme.mp3 -d 6 -p "Animate <Picture 1> as one continuous shot: she dances to the music of <Audio 1>. Audio: loud rhythmic club music from <Audio 1>."
loki-reshoot -i face.png -v dance.mp4@2,4 -p "The woman of <Picture 1> performs the motion of <Video 1>, keeping the voice and sound of <Audio 1>."
```

## Quick mode: living photos

```
loki-reshoot --animate photo.jpg --describe "the woman in a black swimsuit taking a mirror selfie in a sunlit room" -d 5
```

`--animate IMAGE` gives natural ambient life, subtle resting movement and a subtle camera shake (`--shake none|subtle|handheld`) with
ambient sound, keeping the photo's identity and framing. It implies `--native`: the model works best at five canvases (1:1 768×768,
4:3 1024×768, 3:4 768×1024, 16:9 1344×768, 9:16 768×1344); the first image is snapped to the nearest ratio and fitted with
`--fit auto|crop|pad|stretch` (default `auto`: centre-crop when the ratio is within ~12%, else pad; padded black bars are kept by the model, not filled). Without an audio reference the model generates near-silent ambience; add `-a` for audible sound.

`--loop` (with `--animate`) asks for a seamless loop: the shot also ends on the photo, every movement is a cycle that settles back, the
camera drifts back to its start and the ambience stays even, so the last frame flows into the first. Short clips (3-5 s) loop best.

## What the model can do (limits enforced by the CLI)

| | |
|---|---|
| **length** | trained range ≈ 5.2–15 s = 124–362 frames @ 24 fps per run; shorter clips run (a note is printed); longer videos (up to 5 min) are chained runs, see "Long videos". Frame counts snap **up** to `17k+5` (5, 22, 39, …, 124, …, 362); audio is 40 latent frames/s. |
| **size** | multiples of 32, up to ≈2K: ComfyUI's template table tops out at 1920×1088 (2.0 MP); the hard cap is 2048×1152. Default is 0.4 MP (e.g. 864×480); the node's own default is 1344×768 (0.98 MP). |
| **references** | up to 9 images (scaled down only, aspect kept, to the generation's pixel area with `match`, or up to a 2048 px short edge with `max`), 3 videos (≥5 frames, resampled to 24 fps, canvas ≤ 768×1344 pixels, at most the output length), 3 audio clips (≤30 s here). Reference tokens ride along in every sampling step, so each one costs time. |
| **output** | H.264 + AAC mp4, 24 fps, 32 kHz stereo audio generated jointly with the video. |

Cost grows with tokens `latent_t × (H/32) × (W/32)`: doubling both sides is 4× tokens (16× attention); doubling the length is 2×.
Length is much cheaper than resolution for the same added value.

## Long videos

Past one run's 15 s (or past `--chunk-seconds` when given) the video is made of chained chunks, the technique of the ComfyUI
H3 Continuum / H3 Extender nodes on the core guide path (`MiniMaxH3AddGuide`):

- the chunks are as few as `--chunk-seconds` (default 10, at most 15) allows, all about the same length;
- chunk 1 is the plain run of its length with the seed (so it matches one);
- every later chunk takes the clean latent of the last `--context-frames` (22 = ~0.9 s; 5 or 39) of video **and sound** made
  so far as a guide on its first frames (never denoised, on the target's own timeline), re-generates those frames around it
  and continues. The tail is cut straight from the latent (a whole number of VAE latent cycles, no decode/re-encode);
- the kept latents form one valid latent of the whole video, decoded once: there is no seam in the pixels (the soundtrack is
  decoded in overlapping, cross-faded windows);
- `--chunk-prompt TEXT` (repeatable) is the prompt of chunk 2, 3, …; the last one repeats. Write each as a full prompt that keeps
  the subject description and says what happens next. References apply to every chunk, which keeps identities from drifting.

Long videos run one pass for now (`--passes 2` falls back with a note). Cost is about one run per chunk plus the context frames.

```
loki-reshoot -i her.jpg -d 30 -p "<Picture 1> ... walks to the railing" --chunk-prompt "<Picture 1> ... turns to the river"
```

## Upscaling a finished video (`--upscale`)

`loki-reshoot --upscale clip.mp4` re-makes a finished video at a larger size, 4K by default, keeping what it shows.
It is the SyncTile technique ([alaintural/synctile-h3](https://github.com/alaintural/synctile-h3), MIT):

1. the clip is VAE-encoded at its own size (up to ~2K) and the learned latent upscaler enlarges that latent straight
   to the output size (3840x2160 is a 240 x 135 latent);
2. the latent is noised a little (`--upscale-sigma 0.45`) from one noise field for the whole picture;
3. the video model denoises it again in overlapping tiles (`--tile 1472x896`: 3 x 3 at 4K, at least 256 px shared
   with each neighbour), and the tiles are blended back into one latent after every step with a linear ramp across
   each overlap, so neighbours agree on the detail they add and no seam shows;
4. clips longer than `--window-frames` (124) are also cut into overlapping time windows, blended the same way;
5. the whole latent is decoded once and the clip's own sound is muxed back unchanged.

```
loki-reshoot --upscale clip.mp4                                  # -> clip_4k.mp4 (fitted into 3840x2160)
loki-reshoot --upscale clip.mp4 --upscale-size 1080p -o big.mp4  # 4k | 2k | 1080p | WxH
loki-reshoot --upscale clip.mp4 --model fast --upscale-sigma 0.35
```

- The prompt is read back from the file's generation record (this tool's own results carry it; reference tags are
  replaced, since no references are given). `-p` / `-P` override it; any other video gets a neutral prompt.
- `--model` / `--dit` choose the model that re-draws the detail, `--seed` the noise.
- Higher `--upscale-sigma` re-draws more and drifts further from the source (faces and fine texture can change);
  lower keeps closer and adds less. `--upscale-steps` (1) spreads it over more steps, each costing all the tiles again.
- Cost: one model run per tile and time window, so a 5 s clip at 4K is nine runs of about a 1.3 MP generation step
  each, plus a 4K decode. Peak VRAM is one tile.
- A portrait clip gets portrait tiles and a 2160x3840 box. The output is the clip's own frame count at 24 fps.

## Faces and eyes of a finished video (`--refine-regions`)

`loki-reshoot --refine-regions clip.mp4 --regions faces.json -i her.jpg` re-draws square regions of a finished video
and pastes them back. It is the face / eye pass of SyncTile Studio
([alaintural/synctile-h3](https://github.com/alaintural/synctile-h3), MIT): a small face covers only a few cells of the
model's latent and comes out smeared; cropped and enlarged, the same model draws it properly.

1. each region is cropped for its stretch of frames and enlarged to `--region-size` (1024 px);
2. its latent is noised to a partial-denoise sigma (`--region-denoise 0.2` of a `simple` schedule, sigma ~0.75) and
   denoised again in `--region-steps` (8), with the `-i` pictures as identity references;
3. the result is scaled back to the region and pasted over the video through a feathered edge (a 16th of the
   region), keeping the video's own colour and light: only the detail (what a blur of a 32nd of the region removes)
   comes from the new picture;
4. stretches of one face that follow each other share a few frames (`fade_out`) and cross-fade.

The regions file is JSON, in pixels of the video and frames at 24 fps:

```json
{"regions": [
  {"kind": "face", "x": 520, "y": 160, "size": 108, "start": 0,   "frames": 124, "fade_out": 8},
  {"kind": "face", "x": 524, "y": 158, "size": 110, "start": 116, "frames": 124},
  {"kind": "eyes", "x": 900, "y": 300, "size": 420, "start": 0,   "frames": 124}
]}
```

`kind` chooses the built-in prompt (`face` or `eyes`; `-p` replaces it). Finding the faces is the caller's job: the
media server's Fix Faces task does it with its face detector. Everything outside the regions, and the sound, is the
video's own, and the output has the video's size and frame count. Higher `--region-denoise` repairs more and drifts
further (from about 0.35 the eyes start to move). Cost: one 8-step run at 1024x1024 per region.

## Models

Two diffusion models share one text encoder and the VAEs, chosen with `--model`:

- **`h3`** (default): MiniMax H3 ref2va, 20 steps of `res_multistep`. The best quality.
- **`fast`**: [FastH3 Omni](https://huggingface.co/collections/FastVideo/fasth3-omni), FastVideo's 8-step distilled finetune of the
  same model (DMD + progressive "PDD" output heads). Same inputs, prompts, sizes and limits; 8 plain Euler steps instead of 20, so a
  clip samples in about 40% of the time (5 s at 1024x768 on a 4090: 72 s vs 196 s sampling, 129 s vs 234 s
  end to end; FastVideo's own 8-11x figure also counts its sparse VSA attention, which this engine does not implement). Quality can be a little lower. It is the INT8 ConvRot file from
  [FastVideo/FastH3-Omni-Comfy](https://huggingface.co/FastVideo/FastH3-Omni-Comfy), the right pick for an RTX 4090. The NVFP4 variants
  need Blackwell, and FastVideo's FP8 one uses per-channel scales this engine doesn't implement. Run it with its schedule (8 steps).
  Each step blends the 32 PDD heads its sigma interval covers, as ComfyUI does.
  `fast` runs **Video Sparse Attention** (VSA) by default, as ComfyUI's `BlockSparseAttention` node does in `vsa` mode. The
  sequence is cut into 64-token tiles: text, reference and audio rows stay exact, and the video goes in 4x4x4 latent cubes. Each
  video tile attends exactly its 10% best-scoring cubes, plus its neighbours and all text/reference/audio tiles. A coarse
  branch of tile means, gated by the model's `to_gate_compress` layers, covers the rest. Measured on a 4090 against
  `--dense-attention`: attention is 2.5-3.5x faster, a whole step 1.3x at 1024x768 / 5 s and 1.9x at 1344x768 / 10 s. The
  gain grows with clip length and size. Against `h3` (20 dense steps), sampling is ~4.3x faster at 1024x768 / 5 s and ~4.8x
  at 1344x768 / 10 s. End to end it is ~2.5x faster at 5 s; the text encoder and VAE decode cost the same for both models.
  The gate weights (1.9 GB) stay in pinned host memory and are streamed per layer. Runs under 12288 tokens stay dense.
  `LOKI_VSA_SIGMA=s` keeps steps above sigma `s` dense; ComfyUI's default `start_percent` 0.2 is about 0.98.

**Swapping the diffusion model.** Any finetune with the same H3 architecture (the same tensor names and shapes) can stand
in: `--dit FILE`, or `LOKI_RESHOOT_DIT=FILE` (with `--model h3`) / `LOKI_RESHOOT_FAST_DIT=FILE` (with `--model fast`) for
every run on the machine. `--model` still picks the recipe: `h3` = 20 `res_multistep` steps for a base-style model,
`fast` = 8 Euler steps for a few-step (turbo) finetune; PDD heads and VSA gates are used when the file has them, and a
fast finetune without gates runs dense attention. int8 ConvRot files work, including "HQ" builds that keep some blocks
in bf16/fp16 (those are quantized to int8 ConvRot as they load, as the block GEMMs are int8 only), and bf16 adaLN tables
are converted to fp16. A bare file name is looked up in the model folders; the file name is recorded as `dit` in the
generation record. The media server offers the files in its `reshootModels` config list (each with its recipe) as a per-job
choice in the Transform flow, passed as `--dit`.

**Two passes (`--passes 2`, the default).** The ErosMax "two-pass optimized" ComfyUI workflow, natively. Pass 1 samples at
`--first-pass-mp` (0.5 MP of 1024², the output's aspect, multiples of 32) with `er_sde` on an `sgm_uniform` schedule. The
[MiniMax H3 latent upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) (3D conv, Apache-2.0, 0.7 GB,
`src/upscaler.rs`) enlarges the video latent to the output size. Pass 2 re-noises it with BasicScheduler's partial-denoise
rule (`simple`, `--refine-denoise` 0.3, which is sigma ~0.84 under shift 12) and refines it in `--refine-steps` er_sde steps
(3 for fast, 6 for h3). The soundtrack is pass 1's: pass 2 sees a re-noised copy, but its audio output is discarded, as in
the workflow. The references are sized for the first-pass canvas, as the workflow's `MiniMaxH3ReferenceToVideo` is. The result
has sharper detail and steadier backgrounds. At 1344x768 / 5 s on a 4090 a turbo finetune takes ~120 s end to end in two
passes against ~140 s in one pass (8 steps at 0.5 MP plus 3 at full size); a base-style model (20 + 6 steps) takes ~200 s.
The upscaler runs the node's 32-frame temporal chunks and sees a *doubly* normalized latent: a ComfyUI H3 LATENT is
already normalized, and the node normalizes it again. `tests/upscaler.rs` checks the port against the node's own network
(`ref/ref_upscaler.py`, rel L2 < 1e-3). `LOKI_TWO_PASS_SKIP_REFINE=1` decodes the upscaled pass-1 latent without pass 2
(diagnostics). The workflow's RTX Video Super Resolution and film grain post-processing are not included.

Looked up next to the binary, in `./models`, and in `$LOKI_MODELS` (a path list); any that are missing are downloaded (resumable)
from Hugging Face into `models/` next to the binary (~42 GB for `h3`; `fast` adds 22 GB).

| flag | file | size |
|---|---|---|
| `--dit` (`--model h3`) | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` ([Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)) | 21.0 GB |
| `--dit` (`--model fast`) | `fasth3_omniref_8step_pruned_int8_convrot.safetensors` ([FastVideo/FastH3-Omni-Comfy](https://huggingface.co/FastVideo/FastH3-Omni-Comfy)) | 22.2 GB |
| `--text-encoder` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.7 GB |
| `--video-vae` | `minimax_h3_video_vae_fp16.safetensors` | 5.2 GB |
| `--audio-vae` | `minimax_h3_audio_vae_fp32.safetensors` | 0.6 GB |
| `--upscaler` (`--passes 2`) | `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` ([LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) | 0.7 GB |

Models are loaded in phases so everything fits a 24 GB card: text encoder (evicted) → VAE encode of the references (evicted)
→ DiT sampling (evicted) → VAE decode streamed straight into ffmpeg.

## Building

Rust (stable, MSVC), CUDA Toolkit 12.x (`nvcc`), Visual Studio 2022 C++ tools. `cargo build --release` → `target/release/loki-reshoot.exe`
(`build.rs` compiles `kernels/*.cu` to sm_89 fatbins embedded in the binary; `cudarc` loads the driver dynamically).

See `docs/NOTES.md` for the reference-code map, and `ref/` for the ComfyUI reference-dump scripts used to validate each component.

## The H3 Image engine (used by loki-dream and loki-retouch)

The crate is also the H3 family's engine library: `src/h3image.rs` runs **MiniMax H3 Image** (text to image and editing
with up to 16 pictures, 6 PDD steps at CFG 1, native 4-16 MP) on the same DiT (`dit_h3`, `Dit::forward_image`: no audio
stream, the checkpoint's own `pdd_sigmas` grid), the same Qwen3-VL-32B encoder (`te_h3`, `encode_image`: pictures labelled
`Picture i: `) and the image VAE (`vae_image`: this crate's 3D encoder on one frame + a 2D ViT decoder). loki-dream
(`--arch h3`) and loki-retouch (`--model h3`) link it as a path dependency and pass their worker cache in as a
`h3image::Host`. Checks against ComfyUI 0.45 (`ref/ref_ivae.py`, `ref_dit_image.py`, `ref_e2e_image.py`; run from a ComfyUI
>= 0.45 root with `LOKI_PYLIB` pointing at comfy-kitchen >= 0.2.41 when the embedded one is older):

```
cargo run --release --bin ivae_check -- ref_out/ivae                 # image VAE: decode 58.6 dB, encoder latents 0.3 % rel
cargo run --release --bin dit_image_check -- ref_out/dit_image_hp    # DiT vs the high-precision reference (as close as ComfyUI's int8)
cargo run --release --bin h3image_check -- --prompt "..." --width 1024 --height 1024 --seed 7 --out ours.png --compare comfy.png
```
