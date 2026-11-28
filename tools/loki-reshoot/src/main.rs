//! loki-reshoot: MiniMax H3 reference-to-video (images / videos / audio -> video with sound) on a standalone CUDA engine.
use anyhow::{bail, ensure, Context, Result};
use clap::{CommandFactory, Parser, ValueEnum};
use loki_reshoot::worker;
use loki_reshoot::genmeta;
use loki_reshoot::media::{Ffmpeg, FPS};
use loki_reshoot::models;
use loki_reshoot::extend::{self, Extend};
use loki_reshoot::fit::{self, Fit};
use loki_reshoot::pipeline::{self, MediaSpec, Paths, RefImageSize, Request, SamplerKind, TwoPass};
use loki_reshoot::sampler::Scheduler;
use loki_reshoot::presets::{self, Shake};
use loki_reshoot::regions;
use loki_reshoot::upscale;
use std::path::{Path, PathBuf};

#[derive(Copy, Clone, Debug, ValueEnum)]
enum RefSize {
    Match,
    Max,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum ShakeArg {
    None,
    Subtle,
    Handheld,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum ModelArg {
    /// MiniMax H3 ref2va: the original model, best quality (20 steps, res_multistep)
    H3,
    /// FastH3 Omni: FastVideo's 8-step distilled finetune of H3 with sparse attention, ~4-5x faster sampling, may lose some quality
    Fast,
}

impl ModelArg {
    fn default_steps(self) -> usize {
        match self {
            ModelArg::H3 => 20,
            ModelArg::Fast => 8,
        }
    }
    fn name(self) -> &'static str {
        match self {
            ModelArg::H3 => "MiniMax H3",
            ModelArg::Fast => "FastH3 Omni",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum SamplerArg {
    Euler,
    ResMultistep,
    ErSde,
}

impl SamplerArg {
    fn kind(self) -> SamplerKind {
        match self {
            SamplerArg::Euler => SamplerKind::Euler,
            SamplerArg::ResMultistep => SamplerKind::ResMultistep,
            SamplerArg::ErSde => SamplerKind::ErSde,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum SchedulerArg {
    Simple,
    SgmUniform,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum FitArg {
    Auto,
    Pad,
    Crop,
    Stretch,
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "loki-reshoot",
    version,
    about = "loki-reshoot: AI video with sound from reference images, videos and audio (MiniMax H3) on a standalone CUDA engine. Part of the loki- toolkit (see also loki-retouch, image editing).",
    after_help = concat!(
        "REFERENCE TAGS
  In the prompt, point at references by tag, in the order given on the command line:
  <Picture 1>.. (--ref-image), <Video 1>.. (--motion-track first, then --ref-video), <Audio 1>.. (soundtracks of the reference videos first, then --audio-track, then --ref-audio).
  The tags are printed at start-up.

LIMITS
  length  : 5.2-15 s trained (124-362 frames @ 24 fps) per run; shorter runs; longer = a long video (below), up to 5 min
  size    : multiples of 32, up to ~2K (2048x1152); ComfyUI's table tops out at 1920x1088
  refs    : up to 9 images, 3 videos (each 5+ frames, ~0.2-15 s), 3 audio clips

COMPOSING (loki- toolkit conventions, shared with loki-retouch)
  `-` as a reference path reads that one input (image, video or audio) from stdin; `-o -` writes the mp4 itself to stdout
  (fragmented mp4); otherwise the path of the written file is printed on stdout (`--json`: one JSON object instead).
  Progress goes to stderr only (`-q` silences it); exit status 0 = ok, 1 = error, 2 = usage error.
    loki-retouch --preset restore -o - old.jpg | loki-reshoot --animate - -d 5 -o - | ffmpeg -i - -vf scale=720:-2 small.mp4

MODELS
  --model h3 (default): MiniMax H3, 20 steps. --model fast: FastH3 Omni, an 8-step distilled finetune run with Video Sparse
  Attention: ~4-5x faster sampling, ~2.5x end to end at 1024x768 / 5 s (quality may be a little lower; --dense-attention). Both share the text encoder and VAEs; fast only adds its own diffusion model (22 GB).
  Looked up next to the binary, in ./models, $LOKI_MODELS (a path list); missing ones are downloaded from Hugging Face
  (~42 GB for h3, +22 GB for fast).
  Swapping the diffusion model: --dit FILE runs any same-architecture H3 finetune (int8 ConvRot, bf16 linears are
  quantized as they load) with --model's recipe: h3 = 20 res_multistep steps, fast = 8 Euler steps for few-step (turbo)
  finetunes. $LOKI_RESHOOT_DIT / $LOKI_RESHOOT_FAST_DIT set a machine default per model. A bare NAME is looked up in the
  model folders.

QUALITY (--passes)
  2 (default, best quality; the ErosMax two-pass workflow): pass 1 samples at --first-pass-mp (0.5 MP) with er_sde /
  sgm_uniform, a learned latent upscaler (MiniMax H3 latent upscaler 3D, 0.7 GB, downloaded on first use) enlarges the latent
  to the output size, and pass 2 re-noises it to --refine-denoise (0.3) and refines it in --refine-steps (3 for fast models,
  6 for h3) er_sde steps. Sharper detail and less flicker at large sizes, at about the cost of one full-size pass.
  The soundtrack comes from pass 1.
  1 (fast): one pass at the output size with --model's recipe (the behaviour before two-pass existed).

UPSCALE (--upscale VIDEO)
  Re-makes a finished video at a larger size, 4K by default, keeping what it shows (the SyncTile technique): its latent
  is enlarged by the learned latent upscaler, noised a little (--upscale-sigma 0.45) and denoised again by the video
  model in overlapping tiles (--tile 1472x896, 3 x 3 at 4K) that share one noise field and are blended after every step,
  so no seam shows; long clips are also split into overlapping --window-frames (124). Decoded once, with the video's own
  sound. Works on any video, best on this tool's own results (their prompt is read back from the file; -p overrides).
  Higher sigma re-draws more detail and drifts further from the source; a 5 s clip is nine model runs.
    loki-reshoot --upscale clip.mp4                        # -> clip_4k.mp4, fitted into 3840x2160
    loki-reshoot --upscale clip.mp4 --upscale-size 1080p --model fast -o big.mp4

FACES AND EYES (--refine-regions VIDEO --regions FILE)
  Re-draws square regions of a finished video and pastes them back (the face / eye pass of SyncTile Studio): each region
  is cropped for its frames, enlarged to --region-size (1024), partly noised (--region-denoise 0.2) and denoised again in
  --region-steps (8), with -i pictures as identity references, then scaled back and pasted through a feathered edge,
  keeping the video's own colour and light. FILE is JSON: {\"regions\":[{\"kind\":\"face\"|\"eyes\",\"x\":..,\"y\":..,\"size\":..,
  \"start\":FRAME,\"frames\":N,\"fade_out\":N}]} in pixels and 24 fps frames; finding the faces is the caller's job (the
  media server's Fix Faces task does it). Everything else, and the sound, is the video's own.
    loki-reshoot --refine-regions clip.mp4 --regions faces.json -i her.jpg --model fast -o clip_faces.mp4

LONG VIDEOS (-d past 15 s, or --chunk-seconds)
  Made of chained chunks of about --chunk-seconds (10): each chunk continues the clean latent of the last --context-frames
  (22, ~0.9 s) of video and sound made so far, as a guide on its first frames, and the whole video is decoded in one go
  (no seams in the pixels). The first chunk is the plain run of its length with the same seed. --chunk-prompt gives
  chunks 2, 3, ... their own prompt (repeatable, the last one repeats): describe what happens NEXT, keeping the subject
  description. References apply to every chunk, which keeps identities from drifting. One pass only for now.
    loki-reshoot -i her.jpg -d 30 -p \"<Picture 1> ... walks to the railing\" --chunk-prompt \"... turns to the river\"

",
        include_str!("../docs/PROMPT_CHEATSHEET.txt")
    )
)]
struct Cli {
    /// Prompt text (use <Picture 1>, <Video 1>, <Audio 1> tags to address the references). Long prompts: --prompt-file.
    /// Read the PROMPT WRITING section below (or `--prompt-guide`) before writing one: this model needs a detailed, structured prompt.
    #[arg(short, long)]
    prompt: Option<String>,
    /// QUICK MODE "living photo": animate IMAGE with natural ambient life, subtle resting movement and (by default) a subtle
    /// camera shake, keeping the photo's identity and framing. Adds the image as <Picture 1>, uses --native size and 5 s unless
    /// overridden. Describe the subject with --describe for best results; --prompt adds extra direction.
    #[arg(long, value_name = "IMAGE")]
    animate: Option<PathBuf>,
    /// With --animate: one sentence naming the subject and setting (e.g. "the young woman in a black swimsuit taking a mirror
    /// selfie in a sunlit room"). Anchors identity and what may move.
    #[arg(long)]
    describe: Option<String>,
    /// With --animate: camera behaviour.
    #[arg(long, value_enum, default_value_t = ShakeArg::Subtle)]
    shake: ShakeArg,
    /// With --animate: make the clip a seamless loop. The shot also ends on the photo, every motion is a cycle that settles
    /// back, the camera drifts back to its start and the ambience stays even, so the last frame flows into the first.
    #[arg(long = "loop")]
    looped: bool,
    /// Use the model's native canvas: snap the first reference's aspect to the nearest supported ratio (1:1 768x768, 4:3 1024x768,
    /// 3:4 768x1024, 16:9 1344x768, 9:16 768x1344) and fit the first image to it (see --fit). Overridden by --size.
    #[arg(long)]
    native: bool,
    /// With --native: how the first reference image is fitted to the canvas when its ratio is not exactly the supported one:
    /// `auto` (default: centre-crop when the ratios are within ~12%, else pad), `crop`, `pad` (black bars; the model tends to KEEP
    /// them, so use it only for large mismatches you want to letterbox) or `stretch`.
    #[arg(long, value_enum, default_value_t = FitArg::Auto)]
    fit: FitArg,
    /// Print the final prompt (after --animate expansion) and exit without generating.
    #[arg(long)]
    show_prompt: bool,
    /// Silence progress/diagnostics on stderr (errors still print).
    #[arg(short, long)]
    quiet: bool,
    /// Print one JSON object describing the result on stdout instead of the bare output path.
    #[arg(long)]
    json: bool,
    /// Your own JSON object, stored verbatim as the `meta` field of the generation record stamped into the result (e.g. an
    /// app's recipe for the run). Left out of the record's `args`.
    #[arg(long, value_name = "JSON")]
    meta: Option<String>,
    /// Read --meta from a file.
    #[arg(long, value_name = "FILE")]
    meta_file: Option<String>,
    /// Print MiniMax's full reference-mode prompt-writing guide and exit.
    #[arg(long)]
    prompt_guide: bool,
    /// Read the prompt from a text file (`-` = stdin).
    #[arg(short = 'P', long, value_name = "FILE")]
    prompt_file: Option<PathBuf>,
    /// Reference image (repeatable, up to 9). Any format the `image` crate or ffmpeg can read.
    #[arg(short = 'i', long = "ref-image")]
    ref_image: Vec<PathBuf>,
    /// Reference video FILE[@START[,DURATION]] (repeatable, up to 3). Seconds; resampled to 24 fps; its soundtrack is used too.
    #[arg(short = 'v', long = "ref-video")]
    ref_video: Vec<String>,
    /// Reference audio FILE[@START[,DURATION]] (repeatable, up to 3), e.g. music or a voice to clone.
    #[arg(short = 'a', long = "ref-audio")]
    ref_audio: Vec<String>,
    /// Reference audio on the video's own timeline, FILE[@START] (repeatable; counted among the 3 audio clips, before
    /// --ref-audio): frame 0 hears START, and each chunk of a long video gets the part of the track under its own frames,
    /// so music stays on the beat and speech stays lip-synced all the way through.
    #[arg(long = "audio-track")]
    audio_track: Vec<String>,
    /// Reference video on the video's own timeline, FILE[@START] (repeatable; counted among the 3 videos, before
    /// --ref-video): only its motion is used (never its sound), and each chunk of a long video sees the frames under its
    /// own, so movement stays in step all the way through. Framed on the output's shape, see --motion-fit.
    #[arg(long = "motion-track")]
    motion_track: Vec<String>,
    /// How a motion track fills the output's shape: crop (default, fill it), pad (fit it, black bars) or stretch.
    #[arg(long = "motion-fit", value_enum, default_value = "crop")]
    motion_fit: FitArg,
    /// Do not use the soundtracks of the reference videos.
    #[arg(long)]
    no_video_audio: bool,
    /// Output mp4, or `-` for the mp4 on stdout (default: reshoot_<seed>.mp4 in the current directory).
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Duration in seconds (snapped up to the model's 17k+5 frame grid at 24 fps). Default 5.
    #[arg(short, long, conflicts_with = "frames")]
    duration: Option<f64>,
    /// Exact frame count instead of --duration (snapped up to 17k+5: 5, 22, 39, ... 124, ... 362).
    #[arg(long)]
    frames: Option<usize>,
    /// Long videos: the longest chunk, seconds (5.2-15, default 10). Videos past 15 s are always made in chunks; giving
    /// this makes any video longer than one chunk a long one. See LONG VIDEOS.
    #[arg(long)]
    chunk_seconds: Option<f64>,
    /// Long videos: frames of the previous chunk each one continues from: 5, 22 (default) or 39.
    #[arg(long, default_value_t = extend::DEFAULT_CONTEXT_FRAMES)]
    context_frames: usize,
    /// Long videos: the prompt of chunk 2, 3, ... (repeatable; the last one repeats for later chunks).
    #[arg(long)]
    chunk_prompt: Vec<String>,
    /// Long videos: the chunk prompts from a file, a JSON array of strings (for prompts too long for a command line).
    #[arg(long, conflicts_with = "chunk_prompt")]
    chunk_prompts_file: Option<PathBuf>,
    /// Output size WxH (multiples of 32). Default: the first reference's aspect at --megapixels.
    #[arg(long)]
    size: Option<String>,
    /// Aspect ratio W:H for the default size (e.g. 16:9). Default: from the first reference image/video, else 16:9.
    #[arg(long)]
    aspect: Option<String>,
    /// Pixel budget for the default size, in megapixels.
    #[arg(long, default_value_t = 0.4)]
    megapixels: f64,
    /// Which diffusion model generates: `h3` (original, best quality) or `fast` (FastH3 Omni, 8 steps + sparse attention, ~4-5x faster sampling).
    #[arg(long, value_enum, default_value_t = ModelArg::H3)]
    model: ModelArg,
    /// With --model fast: full attention instead of Video Sparse Attention (VSA, the default for FastH3: each query attends
    /// its 10% most relevant video cubes plus all text/reference/audio tokens, ~1.5-2x faster per step).
    #[arg(long)]
    dense_attention: bool,
    /// Sampling steps (`simple` schedule, shift 12). Default 20 for h3 (res_multistep), 8 for fast (Euler; it is distilled
    /// for exactly 8).
    #[arg(long)]
    steps: Option<usize>,
    /// 2 = two-pass (best quality): a low-resolution pass, the learned latent upscale, then a short refine at the output
    /// size. 1 = one pass at the output size (fast). See QUALITY below.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u8).range(1..=2))]
    passes: u8,
    /// Two-pass: size of the first pass, in megapixels of 1024x1024 (the workflow's resolution selector), at the output's
    /// aspect, multiples of 32. 0.3-0.5 is typical; more = more first-pass detail, slower.
    #[arg(long, default_value_t = 0.5)]
    first_pass_mp: f64,
    /// Two-pass: refine steps of pass 2. Default 3 for few-step (fast) models, 6 for h3 (--steps x --refine-denoise).
    #[arg(long)]
    refine_steps: Option<usize>,
    /// Two-pass: how much of the upscaled latent pass 2 re-generates (ComfyUI denoise of a `simple` schedule; 0.3 starts
    /// the refine at sigma ~0.84 under the model's shift 12). Lower keeps more of pass 1, higher adds more new detail.
    #[arg(long, default_value_t = 0.3)]
    refine_denoise: f64,
    /// Sampler: `euler`, `res-multistep` or `er-sde` (stochastic). Default: er-sde for two-pass runs, else the recipe's
    /// (res_multistep for h3, euler for fast).
    #[arg(long, value_enum)]
    sampler: Option<SamplerArg>,
    /// Sigma schedule of the (first) pass: `simple` or `sgm-uniform`. Default: sgm-uniform for two-pass runs, else simple.
    #[arg(long, value_enum)]
    scheduler: Option<SchedulerArg>,
    /// Latent upscaler file for --passes 2 (default: auto-discovered MiniMax H3 latent upscaler 3D, downloaded if missing).
    #[arg(long)]
    upscaler: Option<PathBuf>,
    /// Noise seed (default: random, printed).
    #[arg(long)]
    seed: Option<u64>,
    /// Reference image sizing: `match` scales each down to the generation's pixel area, `max` keeps up to 2048 px short edge
    /// (better identity fidelity, several times slower).
    #[arg(long, value_enum, default_value_t = RefSize::Match)]
    ref_image_size: RefSize,
    /// Do not generate/mux audio.
    #[arg(long)]
    no_audio: bool,
    /// x264 CRF of the output.
    #[arg(long, default_value_t = 18)]
    crf: u32,
    /// Diffusion model file or bare file name (looked up in the model folders): any same-architecture H3 finetune, sampled
    /// with --model's recipe (a FastH3 file is recognised as such). Default: $LOKI_RESHOOT_DIT (h3) /
    /// $LOKI_RESHOOT_FAST_DIT (fast), else --model's own file, auto-discovered (or downloaded).
    #[arg(long)]
    dit: Option<PathBuf>,
    /// Qwen3-VL text encoder file.
    #[arg(long)]
    text_encoder: Option<PathBuf>,
    /// Video VAE file.
    #[arg(long)]
    video_vae: Option<PathBuf>,
    /// Audio VAE file.
    #[arg(long)]
    audio_vae: Option<PathBuf>,
    /// ffmpeg executable (ffprobe next to it). Default: next to the binary, PATH, or auto-download on Windows.
    #[arg(long)]
    ffmpeg: Option<PathBuf>,
    /// Upscale a finished VIDEO instead of generating one (see UPSCALE below). -p / -P replace the prompt read back from
    /// the file; --model / --dit choose the model that re-draws the detail; --seed, --crf, --no-audio and -o apply.
    #[arg(long, value_name = "VIDEO", conflicts_with_all = ["animate", "ref_image", "ref_video", "ref_audio", "audio_track", "motion_track", "duration", "frames"])]
    upscale: Option<PathBuf>,
    /// --upscale: the output size: `4k` (fitted into 3840x2160, or 2160x3840 for a portrait video), `2k` (2560x1440),
    /// `1080p`, or WxH (even numbers).
    #[arg(long, default_value = "4k")]
    upscale_size: String,
    /// --upscale: how much of the picture is re-made, as the noise level the refinement starts from (0-1). 0.45 adds
    /// fine detail and keeps the content; higher re-draws more and drifts further from the source.
    #[arg(long, default_value_t = upscale::DEFAULT_SIGMA)]
    upscale_sigma: f64,
    /// --upscale: refinement steps from --upscale-sigma down to 0 (the tiles are blended after each).
    #[arg(long, default_value_t = 1)]
    upscale_steps: usize,
    /// --upscale: tile size WxH in pixels (multiples of 32) for a landscape output; turned for a portrait one. Smaller
    /// tiles need less VRAM and add more model runs.
    #[arg(long, default_value = "1472x896")]
    tile: String,
    /// --upscale: frames per time window of a long clip (0 = never window: the whole clip in every tile).
    #[arg(long, default_value_t = upscale::DEFAULT_WINDOW_FRAMES)]
    window_frames: usize,
    /// --upscale: frames two neighbouring time windows share.
    #[arg(long, default_value_t = upscale::DEFAULT_WINDOW_OVERLAP)]
    window_overlap: usize,
    /// Re-draw regions (faces, eyes) of a finished VIDEO and paste them back (see FACES AND EYES below); needs --regions.
    /// -i pictures are identity references; -p / -P replace the built-in prompt; --model / --dit, --seed, --crf,
    /// --no-audio and -o apply.
    #[arg(long, value_name = "VIDEO", requires = "regions", conflicts_with_all = ["animate", "upscale", "ref_video", "ref_audio", "audio_track", "motion_track", "duration", "frames"])]
    refine_regions: Option<PathBuf>,
    /// --refine-regions: the JSON file of regions.
    #[arg(long, value_name = "FILE")]
    regions: Option<PathBuf>,
    /// --refine-regions: the size a region is re-drawn at, pixels (multiple of 32).
    #[arg(long, default_value_t = regions::DEFAULT_SIZE)]
    region_size: usize,
    /// --refine-regions: how much of a region is re-made (ComfyUI denoise of a `simple` schedule; 0.2 starts at sigma
    /// ~0.75). Higher repairs more and drifts further: about 0.35 starts to move the eyes.
    #[arg(long, default_value_t = regions::DEFAULT_DENOISE)]
    region_denoise: f64,
    /// --refine-regions: sampling steps of a region.
    #[arg(long, default_value_t = regions::DEFAULT_STEPS)]
    region_steps: usize,
    /// Run as a resident worker: read one request per line on stdin (a JSON object whose "args" are a command line for
    /// this tool), keep the models on the GPU between requests, answer with JSON events on stdout. For supervisors such
    /// as loki-worker; see CONVENTIONS.md, "Worker mode".
    #[arg(long)]
    worker: bool,
}

/// `FILE[@START[,DURATION]]`; the `@` suffix is only taken when it parses as numbers (paths may contain '@').
fn parse_media(s: &str) -> Result<MediaSpec> {
    if let Some((path, spec)) = s.rsplit_once('@') {
        let mut it = spec.splitn(2, ',');
        let start = it.next().and_then(|a| a.trim().parse::<f64>().ok());
        let dur = it.next().map(|b| b.trim().parse::<f64>());
        match (start, dur) {
            (Some(st), None) => return Ok(MediaSpec { path: PathBuf::from(path), start: st, dur: None, sync: false, fit: None }),
            (Some(st), Some(Ok(d))) => return Ok(MediaSpec { path: PathBuf::from(path), start: st, dur: Some(d), sync: false, fit: None }),
            _ => {}
        }
    }
    Ok(MediaSpec { path: PathBuf::from(s), start: 0.0, dur: None, sync: false, fit: None })
}

fn parse_size(s: &str) -> Result<(usize, usize)> {
    let (a, b) = s.split_once(['x', 'X']).context("--size must look like WIDTHxHEIGHT")?;
    Ok((a.trim().parse().context("bad width")?, b.trim().parse().context("bad height")?))
}

fn parse_aspect(s: &str) -> Result<f64> {
    let (a, b) = s.split_once([':', '/']).context("--aspect must look like W:H")?;
    let (a, b): (f64, f64) = (a.trim().parse()?, b.trim().parse()?);
    ensure!(a > 0.0 && b > 0.0, "bad aspect");
    Ok(a / b)
}

/// Size for `ratio` (w/h) at about `mp` megapixels, rounded to multiples of 32.
fn size_for(ratio: f64, mp: f64) -> (usize, usize) {
    let area = mp * 1e6;
    let w = (area * ratio).sqrt();
    let h = area / w;
    let r = |x: f64| ((x / 32.0).round() as usize * 32).max(64);
    (r(w), r(h))
}

fn main() {
    if let Err(e) = run(std::env::args().collect()) {
        let msg = format!("{e:#}");
        eprintln!("error: {msg}");
        if msg.contains("allocating") || msg.contains("OUT_OF_MEMORY") {
            eprintln!("hint: the GPU ran out of memory. Close other GPU applications (a running ComfyUI holds its models in VRAM) or lower --size / --duration / --ref-image-size.");
        }
        std::process::exit(1);
    }
}

/// The diffusion model: --dit, else the machine-wide swap for --model ($LOKI_RESHOOT_DIT / $LOKI_RESHOOT_FAST_DIT: a
/// same-architecture finetune), else --model's own file.
fn dit_choice(cli: &Cli) -> Option<PathBuf> {
    let var = if cli.model == ModelArg::Fast { "LOKI_RESHOOT_FAST_DIT" } else { "LOKI_RESHOOT_DIT" };
    cli.dit.clone().or_else(|| std::env::var_os(var).filter(|v| !v.is_empty()).map(PathBuf::from))
}

fn model_paths(cli: &Cli) -> Result<Paths> {
    Ok(Paths {
        dit: models::resolve(dit_choice(cli), if cli.model == ModelArg::Fast { &models::FAST_DIT } else { &models::DIT })?,
        text_encoder: models::resolve(cli.text_encoder.clone(), &models::TEXT_ENCODER)?,
        video_vae: models::resolve(cli.video_vae.clone(), &models::VIDEO_VAE)?,
        audio_vae: models::resolve(cli.audio_vae.clone(), &models::AUDIO_VAE)?,
        upscaler: if cli.passes == 2 { Some(models::resolve(cli.upscaler.clone(), &models::UPSCALER)?) } else { None },
    })
}

/// The two-pass plan for an output canvas: pass 1 at `mp` megapixels (of 1024^2) at the output's aspect, multiples of
/// 32 (the workflow's ResolutionSelector). None when that is not smaller than the output (nothing to upscale).
fn first_pass_size(width: usize, height: usize, mp: f64) -> Option<(usize, usize)> {
    let ar = width as f64 / height as f64;
    let area = mp * 1024.0 * 1024.0;
    let r = |x: f64| ((x / 32.0).round() as usize * 32).max(64);
    let (w, h) = (r((area * ar).sqrt()), r((area / ar).sqrt()));
    (w < width && h < height).then_some((w, h))
}

fn run(argv: Vec<String>) -> Result<()> {
    let Some(cli) = worker::parse_args::<Cli>(Cli::command(), argv)? else { return Ok(()) };
    if cli.worker {
        ensure!(!worker::active(), "--worker inside a worker request");
        loki_reshoot::log::set_quiet(cli.quiet);
        return worker::serve(&worker::Tool {
            name: "loki-reshoot",
            version: env!("CARGO_PKG_VERSION"),
            model: "MiniMax H3",
            run: &|argv| run(argv),
            // {"cmd": "warm", "model": "fast"} warms FastH3's diffusion model instead of H3's
            warm: &|req| {
                let mut base = cli.clone();
                if req.get("model").and_then(|m| m.as_str()) == Some("fast") {
                    base.model = ModelArg::Fast;
                }
                pipeline::warm(&worker::device()?, &model_paths(&base)?, base.model == ModelArg::Fast)
            },
            custom: None,
        });
    }
    if cli.prompt_guide {
        worker::out_line(include_str!("../docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md"));
        return Ok(());
    }
    let mut cli = cli;
    loki_reshoot::log::set_quiet(cli.quiet);
    let meta = genmeta::read_meta(cli.meta.as_deref(), cli.meta_file.as_deref()).map_err(anyhow::Error::msg)?;
    let _stdin_tmp = TempFile(resolve_stdin(&mut cli)?);
    if let Some(img) = cli.animate.clone() {
        cli.ref_image.insert(0, img);
        if cli.size.is_none() && cli.aspect.is_none() {
            cli.native = true;
        }
    }
    let ff = Ffmpeg::discover(cli.ffmpeg.as_deref())?;
    if let Some(src) = cli.upscale.clone() {
        return run_upscale(&cli, &src, &ff, meta);
    }
    if let Some(src) = cli.refine_regions.clone() {
        return run_regions(&cli, &src, &ff, meta);
    }
    // motion tracks first: they are <Video N> before the plain reference clips
    let mut ref_videos: Vec<MediaSpec> = Vec::new();
    for s in &cli.motion_track {
        let m = parse_media(s)?;
        ensure!(m.dur.is_none(), "--motion-track takes FILE[@START]: it runs as long as the video ({s})");
        let fit = match cli.motion_fit {
            FitArg::Pad => Fit::Pad,
            FitArg::Stretch => Fit::Stretch,
            _ => Fit::Crop,
        };
        ref_videos.push(MediaSpec { sync: true, fit: Some(fit), ..m });
    }
    for s in &cli.ref_video {
        ref_videos.push(parse_media(s)?);
    }
    // tracks first: they are <Audio N> before the plain reference clips
    let mut ref_audios: Vec<MediaSpec> = Vec::new();
    for s in &cli.audio_track {
        let m = parse_media(s)?;
        ensure!(m.dur.is_none(), "--audio-track takes FILE[@START]: it runs as long as the video ({s})");
        ref_audios.push(MediaSpec { sync: true, ..m });
    }
    for s in &cli.ref_audio {
        ref_audios.push(parse_media(s)?);
    }
    for p in cli.ref_image.iter().chain(ref_videos.iter().map(|m| &m.path)).chain(ref_audios.iter().map(|m| &m.path)) {
        ensure!(Path::new(p).is_file(), "reference file {} not found", p.display());
    }

    let frames = match (cli.frames, cli.duration) {
        (Some(f), _) => f,
        (None, Some(d)) => {
            ensure!(d > 0.0, "--duration must be positive");
            ((d * FPS as f64).round() as usize).max(5)
        }
        (None, None) => 5 * FPS,
    };
    // output size
    let (width, height) = if let Some(s) = &cli.size {
        parse_size(s)?
    } else {
        let ratio = if let Some(a) = &cli.aspect {
            parse_aspect(a)?
        } else if let Some(p) = cli.ref_image.first() {
            let i = image_dims(&ff, p)?;
            i.0 as f64 / i.1 as f64
        } else if let Some(v) = ref_videos.first() {
            let i = ff.probe(&v.path)?;
            i.width as f64 / i.height.max(1) as f64
        } else {
            16.0 / 9.0
        };
        if cli.native {
            // the canvas rule ComfyUI uses for reference videos: 768 short edge, area cap 768*1344
            let (bw, bh) = if let Some(p) = cli.ref_image.first() {
                image_dims(&ff, p)?
            } else if let Some(v) = ref_videos.first() {
                let i = ff.probe(&v.path)?;
                (i.width, i.height)
            } else {
                (1920, 1080)
            };
            let ratio = match &cli.aspect {
                Some(a) => parse_aspect(a)?,
                None => bw as f64 / bh as f64,
            };
            let (label, r) = fit::best_ratio((ratio * 10000.0) as usize, 10000);
            let (w, h) = fit::canvas_for_ratio(r);
            eprintln!("native canvas: nearest supported ratio {label} -> {w}x{h}");
            (w, h)
        } else {
            size_for(ratio, cli.megapixels)
        }
    };
    // resolve --fit auto against the first image: crop when the mismatch is small, else pad
    let fit_resolved = match cli.fit {
        FitArg::Pad => Fit::Pad,
        FitArg::Crop => Fit::Crop,
        FitArg::Stretch => Fit::Stretch,
        FitArg::Auto => match cli.ref_image.first() {
            Some(p) => {
                let (ow, oh) = image_dims(&ff, p)?;
                if ((ow as f64 / oh as f64) / (width as f64 / height as f64)).ln().abs() <= 0.12 {
                    Fit::Crop
                } else {
                    Fit::Pad
                }
            }
            None => Fit::Crop,
        },
    };
    // is the first reference going to be padded with black bars on the canvas?
    let padded_first = cli.native
        && fit_resolved == Fit::Pad
        && match cli.ref_image.first() {
            Some(p) => {
                let (ow, oh) = image_dims(&ff, p)?;
                fit::pad_extent(ow, oh, width, height) != (width, height)
            }
            None => false,
        };
    let prompt = match (&cli.prompt, &cli.prompt_file) {
        _ if cli.animate.is_some() => {
            let extra = match (&cli.prompt, &cli.prompt_file) {
                (Some(p), _) => Some(p.clone()),
                (None, Some(f)) => Some(std::fs::read_to_string(f)?),
                _ => None,
            };
            let shake = match cli.shake {
                ShakeArg::None => Shake::None,
                ShakeArg::Subtle => Shake::Subtle,
                ShakeArg::Handheld => Shake::Handheld,
            };
            presets::animate_prompt(cli.describe.as_deref(), shake, extra.as_deref(), padded_first, cli.looped)
        }
        (Some(p), _) => p.clone(),
        (None, Some(f)) => std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?,
        (None, None) => bail!("give a prompt with --prompt or --prompt-file"),
    };
    if cli.show_prompt {
        worker::out_line(&prompt);
        return Ok(());
    }
    let seed = cli.seed.unwrap_or_else(|| {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        (t as u64) & 0xFFFF_FFFF
    });
    let out = cli.out.clone().unwrap_or_else(|| PathBuf::from(format!("reshoot_{seed}.mp4")));
    let to_stdout = out == Path::new("-");
    if to_stdout {
        use std::io::IsTerminal;
        ensure!(!worker::active(), "-o - (mp4 on stdout) is not available in --worker mode; give a file");
        ensure!(!std::io::stdout().is_terminal(), "refusing to write a video to the terminal: pipe stdout (| ffmpeg -i - ...) or use -o FILE");
    }
    let steps = cli.steps.unwrap_or(cli.model.default_steps());
    ensure!(steps >= 1, "--steps must be at least 1");
    let chunk_prompts: Vec<String> = match &cli.chunk_prompts_file {
        Some(f) => {
            let text = std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?;
            serde_json::from_str(&text).with_context(|| format!("{}: not a JSON array of prompts", f.display()))?
        }
        None => cli.chunk_prompt.clone(),
    };
    // a long video: past one run's ~15 s, or past --chunk-seconds when that is given
    let extend = {
        let (fc, _, _) = pipeline::temporal_shape(frames);
        let e = Extend::new(cli.chunk_seconds.unwrap_or(extend::DEFAULT_CHUNK_SECONDS), cli.context_frames, chunk_prompts.clone())?;
        (fc > pipeline::MAX_FRAMES || (cli.chunk_seconds.is_some() && fc > e.chunk_frames)).then_some(e)
    };
    if extend.is_none() && !chunk_prompts.is_empty() {
        eprintln!("note: --chunk-prompt is for long videos (past 15 s or --chunk-seconds); ignored");
    }
    let two_pass = if extend.is_some() && cli.passes == 2 {
        eprintln!("note: long videos run one pass for now");
        None
    } else if cli.passes == 2 {
        ensure!(cli.refine_denoise > 0.0 && cli.refine_denoise < 1.0, "--refine-denoise must be between 0 and 1");
        ensure!(cli.first_pass_mp > 0.05, "--first-pass-mp is too small");
        match first_pass_size(width, height, cli.first_pass_mp) {
            Some((fw, fh)) => Some(TwoPass {
                first_width: fw,
                first_height: fh,
                refine_steps: cli.refine_steps.unwrap_or(((steps as f64 * cli.refine_denoise).round() as usize).max(3)),
                refine_denoise: cli.refine_denoise,
                refine_sampler: cli.sampler.map(SamplerArg::kind).unwrap_or(SamplerKind::ErSde),
            }),
            None => {
                eprintln!("note: the output ({width}x{height}) is not larger than the first pass at {} MP; running one pass", cli.first_pass_mp);
                None
            }
        }
    } else {
        None
    };
    if let Some(tp) = &two_pass {
        ensure!(tp.refine_steps >= 1, "--refine-steps must be at least 1");
    }
    let req = Request {
        prompt,
        ref_images: cli.ref_image.clone(),
        ref_videos,
        ref_audios,
        width,
        height,
        frames,
        steps,
        seed,
        ref_image_size: match cli.ref_image_size {
            RefSize::Match => RefImageSize::Match,
            RefSize::Max => RefImageSize::Max,
        },
        fit_first: if cli.native { Some(fit_resolved) } else { None },
        video_audio: !cli.no_video_audio,
        no_audio: cli.no_audio,
        sparse: !cli.dense_attention,
        distilled: cli.model == ModelArg::Fast,
        sampler: cli.sampler.map(SamplerArg::kind).or(two_pass.as_ref().map(|_| SamplerKind::ErSde)),
        scheduler: match cli.scheduler {
            Some(SchedulerArg::Simple) => Scheduler::Simple,
            Some(SchedulerArg::SgmUniform) => Scheduler::SgmUniform,
            None if two_pass.is_some() => Scheduler::SgmUniform,
            None => Scheduler::Simple,
        },
        two_pass,
        extend,
        crf: cli.crf,
        out,
    };
    // fail on bad geometry before touching models
    let (fc, _, _) = pipeline::temporal_shape(req.frames);
    let chunks = pipeline::chunk_plan(&req)?;
    pipeline::check_limits(req.width, req.height, *chunks.iter().max().unwrap())?;
    let paths = model_paths(&cli)?;
    let mut record = generation_record(&cli, &req, &paths.dit, fc, fit_resolved, &ff, _stdin_tmp.0.as_deref());
    if let Some(e) = &req.extend {
        record
            .set("chunks", chunks.clone())
            .set("context_frames", e.context_frames)
            .set("chunk_prompts", if e.prompts.is_empty() { None } else { Some(e.prompts.clone()) });
    }
    record.set("meta", meta);
    record.set("dit", paths.dit.file_name().map(|f| f.to_string_lossy().into_owned()));
    // VSA needs the model's coarse gates: a fast finetune without them runs dense
    if record.get("attention").and_then(|a| a.as_str()) == Some("vsa") {
        let gated = loki_reshoot::safetensors::SafeTensors::open(&paths.dit).map(|st| st.has("blocks.0.attn.to_gate_compress.weight")).unwrap_or(true);
        if !gated {
            record.set("attention", "dense");
        }
    }
    eprintln!("  dit: {}\n  text encoder: {}\n  video vae: {}\n  audio vae: {}", paths.dit.display(), paths.text_encoder.display(), paths.video_vae.display(), paths.audio_vae.display());
    let dev = worker::device()?;
    eprintln!("  gpu: {} MB free of {} MB", dev.free_mem()? >> 20, dev.total_mem >> 20);
    let out_path = req.out.clone();
    pipeline::run(dev, &req, &paths, &ff, Some(&record.to_json()))?;
    if !to_stdout {
        if cli.json {
            let j = serde_json::json!({
                "output": out_path.display().to_string(), "width": req.width, "height": req.height, "frames": fc, "fps": FPS,
                "seconds": fc as f64 / FPS as f64, "seed": req.seed, "steps": req.steps, "audio": !req.no_audio,
                "generation": record.to_value(),
            });
            worker::out_line(&j.to_string());
        } else {
            worker::out_line(&out_path.display().to_string());
        }
    }
    Ok(())
}

/// `--refine-regions VIDEO`: see `regions`.
fn run_regions(cli: &Cli, src: &Path, ff: &Ffmpeg, meta: Option<serde_json::Value>) -> Result<()> {
    ensure!(src.is_file(), "video {} not found", src.display());
    let file = cli.regions.clone().context("--refine-regions needs --regions FILE")?;
    let text = std::fs::read_to_string(&file).with_context(|| format!("reading {}", file.display()))?;
    let parsed: regions::RegionFile = serde_json::from_str(&text).with_context(|| format!("{} is not a regions file", file.display()))?;
    ensure!(!parsed.regions.is_empty(), "{} lists no regions", file.display());
    for p in &cli.ref_image {
        ensure!(p.is_file(), "reference file {} not found", p.display());
    }
    let prompt = match (&cli.prompt, &cli.prompt_file) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(f)) => Some(std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?),
        _ => None,
    }
    .filter(|p| !p.trim().is_empty());
    if cli.show_prompt {
        worker::out_line(&prompt.clone().unwrap_or_else(|| regions::default_prompt("face", cli.ref_image.len())));
        return Ok(());
    }
    let seed = cli.seed.unwrap_or_else(|| {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        (t as u64) & 0xFFFF_FFFF
    });
    let out = cli.out.clone().unwrap_or_else(|| {
        let stem = src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
        src.with_file_name(format!("{stem}_faces.mp4"))
    });
    ensure!(out != Path::new("-"), "--refine-regions writes a file: give -o FILE");
    ensure!(out != src, "the output would overwrite the video being refined: give another -o");
    let req = regions::Request {
        input: src.to_path_buf(),
        regions: parsed.regions,
        ref_images: cli.ref_image.clone(),
        prompt,
        size: cli.region_size,
        steps: cli.region_steps,
        denoise: cli.region_denoise,
        sampler: cli.sampler.map(SamplerArg::kind),
        distilled: cli.model == ModelArg::Fast,
        sparse: !cli.dense_attention,
        seed,
        no_audio: cli.no_audio,
        crf: cli.crf,
        out: out.clone(),
    };
    let paths = Paths {
        dit: models::resolve(dit_choice(cli), if cli.model == ModelArg::Fast { &models::FAST_DIT } else { &models::DIT })?,
        text_encoder: models::resolve(cli.text_encoder.clone(), &models::TEXT_ENCODER)?,
        video_vae: models::resolve(cli.video_vae.clone(), &models::VIDEO_VAE)?,
        audio_vae: models::resolve(cli.audio_vae.clone(), &models::AUDIO_VAE)?,
        upscaler: None,
    };
    let source_record = ff.format_tag(src, "comment").ok().flatten().and_then(|c| serde_json::from_str::<serde_json::Value>(&c).ok());
    let swapped = swapped_model_name(cli.model, &paths.dit);
    let mut record = genmeta::Record::new("loki-reshoot", env!("CARGO_PKG_VERSION"), swapped.as_deref().unwrap_or(cli.model.name()));
    record
        .set("model_id", format!("{:?}", cli.model).to_lowercase())
        .set("dit", paths.dit.file_name().map(|f| f.to_string_lossy().into_owned()))
        // the prompt of the video itself stays the record's prompt, so the result still reads as that generation
        .set("prompt", source_record.as_ref().and_then(|v| v.get("prompt").and_then(|p| p.as_str()).map(|p| p.to_string())))
        .set("seed", req.seed)
        .set("fps", FPS)
        .set("crf", req.crf)
        .set(
            "refine_regions",
            serde_json::json!({
                "source": src.display().to_string(), "size": req.size, "steps": req.steps, "denoise": req.denoise,
                "references": req.ref_images.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                "regions": req.regions.iter().map(|r| serde_json::json!({"kind": r.kind, "x": r.x, "y": r.y, "size": r.size, "start": r.start, "frames": r.frames})).collect::<Vec<_>>(),
                "source_record": source_record,
            }),
        );
    record.set("meta", meta);
    eprintln!("  dit: {}\n  text encoder: {}\n  video vae: {}\n  audio vae: {}", paths.dit.display(), paths.text_encoder.display(), paths.video_vae.display(), paths.audio_vae.display());
    let dev = worker::device()?;
    eprintln!("  gpu: {} MB free of {} MB", dev.free_mem()? >> 20, dev.total_mem >> 20);
    let done = regions::run(dev, &req, &paths, ff, Some(&record.to_json()))?;
    if cli.json {
        let j = serde_json::json!({
            "output": out.display().to_string(), "width": done.width, "height": done.height, "frames": done.frames, "fps": FPS,
            "seconds": done.frames as f64 / FPS as f64, "seed": req.seed, "audio": done.audio, "regions": done.regions,
            "generation": record.to_value(),
        });
        worker::out_line(&j.to_string());
    } else {
        worker::out_line(&out.display().to_string());
    }
    Ok(())
}

/// `--upscale VIDEO`: see `upscale`.
fn run_upscale(cli: &Cli, src: &Path, ff: &Ffmpeg, meta: Option<serde_json::Value>) -> Result<()> {
    ensure!(src.is_file(), "video {} not found", src.display());
    let info = ff.probe(src)?;
    ensure!(info.has_video && info.width > 0 && info.height > 0, "{} has no video stream", src.display());
    let (width, height) = match upscale::size_box(&cli.upscale_size) {
        Some(b) => upscale::fit_box(info.width, info.height, b),
        None => parse_size(&cli.upscale_size).context("--upscale-size is 4k, 2k, 1080p or WIDTHxHEIGHT")?,
    };
    let (tile_width, tile_height) = parse_size(&cli.tile).context("--tile")?;
    ensure!(cli.upscale_sigma > 0.0 && cli.upscale_sigma < 1.0, "--upscale-sigma must be between 0 and 1");
    ensure!(cli.upscale_steps >= 1 && cli.upscale_steps <= 8, "--upscale-steps must be 1 to 8");
    // evenly spaced from the starting sigma to 0 (rounded as the reference does: 0.45 in f32 is 0.44999999)
    let n = cli.upscale_steps;
    let sigmas: Vec<f64> = (0..=n).map(|i| ((cli.upscale_sigma * (n - i) as f64 / n as f64) * 1e6).round() / 1e6).collect();
    // the clip's own prompt (this tool's results carry it), unless one is given
    let source_record = ff.format_tag(src, "comment").ok().flatten();
    let given = match (&cli.prompt, &cli.prompt_file) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(f)) => Some(std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?),
        _ => None,
    };
    let (prompt, prompt_from) = match given.filter(|p| !p.trim().is_empty()) {
        Some(p) => (p, "given"),
        None => match source_record.as_deref().and_then(upscale::prompt_of_record) {
            Some(p) => (p, "source"),
            None => (upscale::DEFAULT_PROMPT.to_string(), "default"),
        },
    };
    if cli.show_prompt {
        worker::out_line(&prompt);
        return Ok(());
    }
    let seed = cli.seed.unwrap_or_else(|| {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        (t as u64) & 0xFFFF_FFFF
    });
    let out = cli.out.clone().unwrap_or_else(|| {
        let stem = src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
        let tag = if upscale::size_box(&cli.upscale_size).is_some() { cli.upscale_size.to_lowercase() } else { format!("{width}x{height}") };
        src.with_file_name(format!("{stem}_{tag}.mp4"))
    });
    ensure!(out != Path::new("-"), "--upscale writes a file: give -o FILE");
    ensure!(out != src, "the output would overwrite the video being upscaled: give another -o");
    let req = upscale::Request {
        input: src.to_path_buf(),
        prompt,
        width,
        height,
        tile_width,
        tile_height,
        sigmas,
        window_frames: cli.window_frames,
        window_overlap: cli.window_overlap,
        seed,
        sparse: !cli.dense_attention,
        no_audio: cli.no_audio,
        crf: cli.crf,
        out: out.clone(),
    };
    let paths = Paths {
        dit: models::resolve(dit_choice(cli), if cli.model == ModelArg::Fast { &models::FAST_DIT } else { &models::DIT })?,
        text_encoder: models::resolve(cli.text_encoder.clone(), &models::TEXT_ENCODER)?,
        video_vae: models::resolve(cli.video_vae.clone(), &models::VIDEO_VAE)?,
        audio_vae: models::resolve(cli.audio_vae.clone(), &models::AUDIO_VAE)?,
        upscaler: Some(models::resolve(cli.upscaler.clone(), &models::UPSCALER)?),
    };
    let swapped = swapped_model_name(cli.model, &paths.dit);
    let mut record = genmeta::Record::new("loki-reshoot", env!("CARGO_PKG_VERSION"), swapped.as_deref().unwrap_or(cli.model.name()));
    record
        .set("model_id", format!("{:?}", cli.model).to_lowercase())
        .set("dit", paths.dit.file_name().map(|f| f.to_string_lossy().into_owned()))
        .set("prompt", req.prompt.clone())
        .set("seed", req.seed)
        .set("width", req.width)
        .set("height", req.height)
        .set("fps", FPS)
        .set("crf", req.crf)
        .set(
            "upscale",
            serde_json::json!({
                "source": src.display().to_string(), "from_width": info.width, "from_height": info.height, "size": cli.upscale_size,
                "sigmas": req.sigmas, "tile": format!("{tile_width}x{tile_height}"), "window_frames": req.window_frames,
                "window_overlap": req.window_overlap, "prompt_from": prompt_from,
                // what made the clip in the first place, so the result still says where it came from
                "source_record": source_record.as_deref().and_then(|c| serde_json::from_str::<serde_json::Value>(c).ok()),
            }),
        );
    record.set("meta", meta);
    eprintln!("  dit: {}\n  text encoder: {}\n  video vae: {}\n  audio vae: {}", paths.dit.display(), paths.text_encoder.display(), paths.video_vae.display(), paths.audio_vae.display());
    let dev = worker::device()?;
    eprintln!("  gpu: {} MB free of {} MB", dev.free_mem()? >> 20, dev.total_mem >> 20);
    let done = upscale::run(dev, &req, &paths, ff, Some(&record.to_json()))?;
    if cli.json {
        let j = serde_json::json!({
            "output": out.display().to_string(), "width": done.width, "height": done.height, "frames": done.frames, "fps": FPS,
            "seconds": done.frames as f64 / FPS as f64, "seed": req.seed, "audio": done.audio,
            "from_width": done.from_width, "from_height": done.from_height, "tiles": done.tiles, "windows": done.windows,
            "generation": record.to_value(),
        });
        worker::out_line(&j.to_string());
    } else {
        worker::out_line(&out.display().to_string());
    }
    Ok(())
}

/// The generation record stamped into the output's `comment` tag (see `genmeta`): the final prompt, every setting that
/// shaped the result, and the references by prompt tag. `stdin_tmp` is the temp file a `-` reference was spooled to; it is
/// reported as `-` since the temp path means nothing later.
fn generation_record(cli: &Cli, req: &Request, dit: &Path, frame_count: usize, fit: Fit, ff: &Ffmpeg, stdin_tmp: Option<&Path>) -> genmeta::Record {
    use serde_json::{json, Value};
    let show = |p: &Path| -> String {
        if stdin_tmp == Some(p) { "-".to_string() } else { p.display().to_string() }
    };
    let mut inputs: Vec<Value> = Vec::new();
    for (i, p) in req.ref_images.iter().enumerate() {
        let mut v = json!({ "tag": format!("<Picture {}>", i + 1), "path": show(p) });
        if let Ok((w, h)) = image_dims(ff, p) {
            v["width"] = w.into();
            v["height"] = h.into();
        }
        inputs.push(v);
    }
    let mut audio_n = 0;
    for (i, m) in req.ref_videos.iter().enumerate() {
        let mut v = json!({ "tag": format!("<Video {}>", i + 1), "path": show(&m.path), "start": m.start });
        if let Some(d) = m.dur {
            v["duration"] = d.into();
        }
        if m.sync {
            v["track"] = true.into();
        } else if req.video_audio && ff.probe(&m.path).map(|i| i.has_audio).unwrap_or(false) {
            audio_n += 1;
            v["audio_tag"] = format!("<Audio {audio_n}>").into();
        }
        inputs.push(v);
    }
    for m in &req.ref_audios {
        audio_n += 1;
        let mut v = json!({ "tag": format!("<Audio {audio_n}>"), "path": show(&m.path), "start": m.start });
        if let Some(d) = m.dur {
            v["duration"] = d.into();
        }
        if m.sync {
            v["track"] = true.into();
        }
        inputs.push(v);
    }
    let swapped = swapped_model_name(cli.model, dit);
    let mut rec = genmeta::Record::new("loki-reshoot", env!("CARGO_PKG_VERSION"), swapped.as_deref().unwrap_or(cli.model.name()));
    // model_id stays --model's id: it is the sampling recipe, which a re-run needs (the file is `dit`)
    rec.set("model_id", format!("{:?}", cli.model).to_lowercase())
        .set("recipe", swapped.as_ref().map(|_| cli.model.name()))
        .set("attention", if cli.model == ModelArg::Fast { Some(if req.sparse { "vsa" } else { "dense" }) } else { None })
        .set("prompt", req.prompt.clone())
        .set("seed", req.seed)
        .set("steps", req.steps)
        .set("passes", if req.two_pass.is_some() { 2 } else { 1 })
        .set("sampler", req.sampler.map(|k| match k {
            SamplerKind::Euler => "euler",
            SamplerKind::ResMultistep => "res_multistep",
            SamplerKind::ErSde => "er_sde",
        }))
        .set("scheduler", match req.scheduler { Scheduler::Simple => "simple", Scheduler::SgmUniform => "sgm_uniform" })
        .set("first_pass", req.two_pass.as_ref().map(|tp| json!({ "width": tp.first_width, "height": tp.first_height, "megapixels": cli.first_pass_mp })))
        .set("refine_steps", req.two_pass.as_ref().map(|tp| tp.refine_steps))
        .set("refine_denoise", req.two_pass.as_ref().map(|tp| tp.refine_denoise))
        .set("width", req.width)
        .set("height", req.height)
        .set("frames", frame_count)
        .set("fps", FPS)
        .set("seconds", (frame_count as f64 / FPS as f64 * 1000.0).round() / 1000.0)
        .set("audio", !req.no_audio)
        .set("crf", req.crf)
        .set("ref_image_size", match req.ref_image_size { RefImageSize::Match => "match", RefImageSize::Max => "max" })
        .set("native", if cli.native { Some(true) } else { None })
        .set("fit", if cli.native { Some(format!("{fit:?}").to_lowercase()) } else { None })
        .set("animate", if cli.animate.is_some() { Some(true) } else { None })
        .set("describe", if cli.animate.is_some() { cli.describe.clone() } else { None })
        .set("shake", if cli.animate.is_some() { Some(format!("{:?}", cli.shake).to_lowercase()) } else { None })
        .set("loop", if cli.animate.is_some() && cli.looped { Some(true) } else { None })
        .set("inputs", inputs);
    rec
}

/// The name to stamp as the record's `model` when `dit` is not `model`'s own file (a finetune swapped in with --dit or
/// $LOKI_RESHOOT_DIT / $LOKI_RESHOOT_FAST_DIT): the file's name without `.safetensors`, since `model` then only chose the
/// sampling recipe. None when the run used the model's own file.
fn swapped_model_name(model: ModelArg, dit: &Path) -> Option<String> {
    let own = if model == ModelArg::Fast { &models::FAST_DIT } else { &models::DIT };
    if models::is_spec_file(own, dit) {
        return None;
    }
    let name = dit.file_name()?.to_string_lossy();
    let stem = name.strip_suffix(".safetensors").unwrap_or(&name);
    Some(stem.to_string())
}

/// `-` as a reference (or prompt file) means stdin; at most one such input per run. The bytes go to a temp file so ffmpeg and
/// the image decoder can sniff the format from the content.
/// Removes the stdin temp file when dropped.
struct TempFile(Option<PathBuf>);
impl Drop for TempFile {
    fn drop(&mut self) {
        if let Some(p) = &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn resolve_stdin(cli: &mut Cli) -> Result<Option<PathBuf>> {
    use std::io::Read;
    let mut uses = 0usize;
    let is_dash = |p: &Path| p == Path::new("-");
    let strip = |s: &str| -> bool { s == "-" || s.starts_with("-@") };
    uses += cli.ref_image.iter().filter(|p| is_dash(p)).count() + cli.animate.iter().filter(|p| is_dash(p)).count();
    uses += cli.ref_video.iter().filter(|s| strip(s)).count() + cli.ref_audio.iter().filter(|s| strip(s)).count();
    uses += cli.audio_track.iter().filter(|s| strip(s)).count() + cli.motion_track.iter().filter(|s| strip(s)).count();
    uses += cli.prompt_file.iter().filter(|p| is_dash(p)).count();
    ensure!(uses <= 1, "stdin (`-`) can carry only one input per run");
    if uses == 0 {
        return Ok(None);
    }
    worker::forbid_stdin()?;
    let mut bytes = Vec::new();
    std::io::stdin().lock().read_to_end(&mut bytes).context("reading stdin")?;
    ensure!(!bytes.is_empty(), "no data on stdin");
    if cli.prompt_file.as_deref().map_or(false, |p| is_dash(p)) {
        cli.prompt = Some(String::from_utf8(bytes).context("prompt on stdin is not UTF-8")?);
        cli.prompt_file = None;
        return Ok(None);
    }
    let tmp = std::env::temp_dir().join(format!("loki-reshoot-stdin-{}", std::process::id()));
    std::fs::write(&tmp, &bytes)?;
    for p in cli.ref_image.iter_mut().chain(cli.animate.iter_mut()) {
        if is_dash(p) {
            *p = tmp.clone();
        }
    }
    for s in cli.ref_video.iter_mut().chain(cli.ref_audio.iter_mut()).chain(cli.audio_track.iter_mut()).chain(cli.motion_track.iter_mut()) {
        if s == "-" {
            *s = tmp.display().to_string();
        } else if let Some(rest) = s.strip_prefix("-@") {
            *s = format!("{}@{rest}", tmp.display());
        }
    }
    Ok(Some(tmp))
}

fn image_dims(ff: &Ffmpeg, p: &Path) -> Result<(usize, usize)> {
    if let Ok((w, h)) = image::image_dimensions(p) {
        return Ok((w as usize, h as usize));
    }
    let i = ff.probe(p)?;
    ensure!(i.width > 0, "cannot read the size of {}", p.display());
    Ok((i.width, i.height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swapped_model_name_names_finetunes_only() {
        let own_h3 = Path::new("C:/models/minimax_h3_ref2va_pruned_int8_convrot.safetensors");
        let own_fast = Path::new("/m/fasth3_omniref_8step_pruned_int8_convrot.safetensors");
        let finetune = Path::new("C:/models/10Eros_beta7_int8.safetensors");
        assert_eq!(swapped_model_name(ModelArg::H3, own_h3), None);
        assert_eq!(swapped_model_name(ModelArg::Fast, own_fast), None);
        assert_eq!(swapped_model_name(ModelArg::Fast, finetune).as_deref(), Some("10Eros_beta7_int8"));
        // the other recipe's own file is a swap too: name it, not the recipe
        assert_eq!(swapped_model_name(ModelArg::H3, own_fast).as_deref(), Some("fasth3_omniref_8step_pruned_int8_convrot"));
    }
}
