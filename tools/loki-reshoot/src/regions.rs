//! `--refine-regions VIDEO --regions FILE`: square regions of a finished video (faces, eyes) re-drawn by the video
//! model and pasted back. The face / eye pass of SyncTile Studio (alaintural/synctile-h3, MIT):
//!
//! each region is cropped out for its stretch of frames, enlarged to the working size (1024 px), VAE-encoded, noised
//! to a partial-denoise sigma (denoise 0.2 of a `simple` schedule) and denoised again in a few steps, with the
//! reference pictures attached so a face stays the person's own. The result is scaled back to the region and pasted
//! over the video through a feathered mask, keeping the video's own colour and light: only the detail (what a blur of
//! a 32nd of the region removes) is taken from the new picture.
//!
//! A region may follow its subject: `keys` give the square's corner at some frames (linear in between, to a
//! fraction of a pixel), so a face that moves across the picture stays centred in its crop and keeps the full
//! enlargement, instead of sitting somewhere in a square large enough for its whole path.
//!
//! Who decides the regions is the caller (the media server finds faces and eyes with its detector); this module
//! only needs boxes. Everything outside the boxes, and the sound, is the source's own.
use crate::cuda::Device;
use crate::dit_h3::{DitInputs, RefBlock, RefKind};
use crate::image::Rgb8;
use crate::media::{Ffmpeg, VideoWriter, AUDIO_SR, FPS};
use crate::pipeline::{self, Paths, RefImageSize, SamplerKind, AUDIO_SHIFT_SCALE};
use crate::sampler;
use crate::te_h3::RefItem;
use crate::tensor::Tensor;
use anyhow::{ensure, Context, Result};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;

pub const DEFAULT_SIZE: usize = 1024;
pub const DEFAULT_DENOISE: f64 = 0.2;
pub const DEFAULT_STEPS: usize = 8;
/// The feather at a region's edge, as a fraction of its side.
const FEATHER: f64 = 1.0 / 16.0;
/// The blur that splits colour and light (kept from the video) from detail (taken from the new picture).
const DETAIL_BLUR: f64 = 1.0 / 32.0;
/// A region is one model run: at most one run of the model's length.
pub const MAX_REGION_FRAMES: usize = pipeline::MAX_FRAMES;
const PROGRESS_UNITS: usize = 1000;

/// One square of the video, for a stretch of its frames (at 24 fps).
#[derive(Clone, Debug, Deserialize)]
pub struct Region {
    /// "face" or "eyes": chooses the prompt.
    #[serde(default)]
    pub kind: String,
    pub x: usize,
    pub y: usize,
    pub size: usize,
    /// first frame and frame count
    pub start: usize,
    pub frames: usize,
    /// over its last `fade_out` frames the region fades to what is under it (the next stretch of the same face)
    #[serde(default)]
    pub fade_out: usize,
    /// a square that moves: `[frame, x, y]` corners at some frames of the video, ascending (empty = it stays at x, y)
    #[serde(default)]
    pub keys: Vec<[f64; 3]>,
}

impl Region {
    /// The square's corner on frame `f`, kept inside a `w` x `h` picture.
    pub fn corner(&self, f: usize, w: usize, h: usize) -> (f64, f64) {
        let (mut x, mut y) = (self.x as f64, self.y as f64);
        if let (Some(first), Some(last)) = (self.keys.first(), self.keys.last()) {
            let t = f as f64;
            if t <= first[0] {
                (x, y) = (first[1], first[2]);
            } else if t >= last[0] {
                (x, y) = (last[1], last[2]);
            } else {
                for k in self.keys.windows(2) {
                    if t >= k[0][0] && t <= k[1][0] {
                        let a = if k[1][0] > k[0][0] { (t - k[0][0]) / (k[1][0] - k[0][0]) } else { 0.0 };
                        (x, y) = (k[0][1] + (k[1][1] - k[0][1]) * a, k[0][2] + (k[1][2] - k[0][2]) * a);
                        break;
                    }
                }
            }
        }
        (x.clamp(0.0, (w - self.size) as f64), y.clamp(0.0, (h - self.size) as f64))
    }
}

/// `s` x `s` RGB8 cut out of a `w`-wide picture at the fractional corner (x, y), bilinear. The square must lie inside
/// the picture (`Region::corner` sees to that).
pub fn cut(frame: &[u8], w: usize, h: usize, x: f64, y: f64, s: usize) -> Vec<u8> {
    let mut out = vec![0u8; s * s * 3];
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    for r in 0..s {
        let (ya, yb) = ((y0 + r).min(h - 1), (y0 + r + 1).min(h - 1));
        for q in 0..s {
            let (xa, xb) = ((x0 + q).min(w - 1), (x0 + q + 1).min(w - 1));
            for c in 0..3 {
                let p = |yy: usize, xx: usize| frame[(yy * w + xx) * 3 + c] as f32;
                let top = p(ya, xa) * (1.0 - fx) + p(ya, xb) * fx;
                let bot = p(yb, xa) * (1.0 - fx) + p(yb, xb) * fx;
                out[(r * s + q) * 3 + c] = (top * (1.0 - fy) + bot * fy).round() as u8;
            }
        }
    }
    out
}

/// The square `patch` (cut at the fractional corner (x, y)) as it lies on the whole pixels from
/// (round(x), round(y)): shifted by the fraction left over, bilinear.
pub fn settle(patch: &[u8], s: usize, x: f64, y: f64) -> (Vec<u8>, usize, usize) {
    let (bx, by) = (x.round(), y.round());
    let (dx, dy) = (bx - x, by - y); // pixel (i, j) of the result is the patch at (i + dx, j + dy)
    if dx.abs() < 1e-3 && dy.abs() < 1e-3 {
        return (patch.to_vec(), bx as usize, by as usize);
    }
    let mut out = vec![0u8; s * s * 3];
    for r in 0..s {
        let v = (r as f64 + dy).clamp(0.0, (s - 1) as f64);
        let (ya, fy) = (v.floor() as usize, (v - v.floor()) as f32);
        let yb = (ya + 1).min(s - 1);
        for q in 0..s {
            let u = (q as f64 + dx).clamp(0.0, (s - 1) as f64);
            let (xa, fx) = (u.floor() as usize, (u - u.floor()) as f32);
            let xb = (xa + 1).min(s - 1);
            for c in 0..3 {
                let p = |yy: usize, xx: usize| patch[(yy * s + xx) * 3 + c] as f32;
                let top = p(ya, xa) * (1.0 - fx) + p(ya, xb) * fx;
                let bot = p(yb, xa) * (1.0 - fx) + p(yb, xb) * fx;
                out[(r * s + q) * 3 + c] = (top * (1.0 - fy) + bot * fy).round() as u8;
            }
        }
    }
    (out, bx as usize, by as usize)
}

#[derive(Clone, Debug, Deserialize)]
pub struct RegionFile {
    pub regions: Vec<Region>,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub input: PathBuf,
    pub regions: Vec<Region>,
    /// identity references (<Picture 1>, ...); may be empty
    pub ref_images: Vec<PathBuf>,
    /// replaces the built-in prompt of every region
    pub prompt: Option<String>,
    /// working size of a region in pixels (multiple of 32)
    pub size: usize,
    pub steps: usize,
    pub denoise: f64,
    /// None = the recipe's (Euler for few-step models, else res_multistep)
    pub sampler: Option<SamplerKind>,
    pub distilled: bool,
    pub sparse: bool,
    pub seed: u64,
    pub no_audio: bool,
    pub crf: u32,
    pub out: PathBuf,
}

#[derive(Clone, Debug)]
pub struct Done {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub regions: usize,
    pub audio: bool,
}

/// The built-in prompt of a region kind, in the model's structured form (after SyncTile Studio's). With references
/// the subject is the person in them; the wording asks for the video's own look, whatever its style.
pub fn default_prompt(kind: &str, refs: usize) -> String {
    let subject = match refs {
        0 => "<Subject 1> is the person in the video.".to_string(),
        1 => "<Subject 1> is the person in <Picture 1>.".to_string(),
        n => format!("<Subject 1> is the person in {}.", (1..=n).map(|i| format!("<Picture {i}>")).collect::<Vec<_>>().join(", ")),
    };
    let (summary, detail) = if kind == "eyes" {
        (
            "Extreme close-up of the eyes of the person, the eyes fill the frame.",
            "clear, well-formed eyes with detailed irises, pupils and lashes, sharp focus on the eyes, in the same visual style as the video.",
        )
    } else {
        (
            "Close-up of the face of the person, the head fills the frame, soft light on the face.",
            "clean, well-formed facial features, natural detailed eyes, fine texture, sharp focus on the face, in the same visual style as the video.",
        )
    };
    format!(
        "subject_definitions:\n{subject}\n\nsummary:\n[reference generation] {summary}\n\ndetailed_description:\n{detail}\n[Shot 1] <Subject 1> keeps the same face, eyes, gaze and expression exactly as in the video, with the same motion. Hair, colors and background stay exactly as in the video. Camera stays the same.\n\noverall_soundscape:\nLight room tone.\n\nnon_diegetic_music:\nN/A"
    )
}

// ---- pasting back (no GPU) ----------------------------------------------------------------------------------------

/// Edge feather of a square of `s` pixels along one axis: 0 at the border, 1 from `s * FEATHER` pixels in.
pub fn feather(s: usize) -> Vec<f32> {
    let ramp = (s as f64 * FEATHER).max(1.0);
    (0..s).map(|i| ((i.min(s - 1 - i) as f64) / ramp).clamp(0.0, 1.0) as f32).collect()
}

/// Three box blurs along one axis of an interleaved RGB f32 picture (a close Gaussian of `sigma`), in place.
fn blur_axis(px: &mut [f32], w: usize, h: usize, sigma: f64, horizontal: bool) {
    // three boxes of radius r have a variance of r(r+1): match sigma^2
    let r = ((0.25 + sigma * sigma).sqrt() - 0.5).round().max(0.0) as usize;
    if r == 0 {
        return;
    }
    let (n, lines, step, line_step) = if horizontal { (w, h, 3, w * 3) } else { (h, w, w * 3, 3) };
    let mut tmp = vec![0f32; n];
    for line in 0..lines {
        for c in 0..3 {
            let base = line * line_step + c;
            for _ in 0..3 {
                // running sum with the edge pixels repeated
                let at = |i: isize| px[base + (i.clamp(0, n as isize - 1) as usize) * step];
                let mut sum: f32 = (-(r as isize)..=r as isize).map(at).sum();
                for i in 0..n {
                    tmp[i] = sum / (2 * r + 1) as f32;
                    sum += at(i as isize + r as isize + 1) - at(i as isize - r as isize);
                }
                for i in 0..n {
                    px[base + i * step] = tmp[i];
                }
            }
        }
    }
}

fn blur(px: &[f32], s: usize, sigma: f64) -> Vec<f32> {
    let mut out = px.to_vec();
    blur_axis(&mut out, s, s, sigma, true);
    blur_axis(&mut out, s, s, sigma, false);
    out
}

/// Paste the re-drawn square `new` (RGB8, `s` x `s`) over `frame` at (x, y) with strength `alpha`: the frame's own
/// colour and light (its blur) plus the new picture's detail, through the feathered mask.
pub fn paste(frame: &mut [u8], fw: usize, x: usize, y: usize, s: usize, new: &[u8], alpha: f32) {
    if alpha <= 0.0 {
        return;
    }
    let sigma = s as f64 * DETAIL_BLUR;
    let mut orig = vec![0f32; s * s * 3];
    for r in 0..s {
        let src = ((y + r) * fw + x) * 3;
        for (o, &v) in orig[r * s * 3..(r + 1) * s * 3].iter_mut().zip(&frame[src..src + s * 3]) {
            *o = v as f32;
        }
    }
    let newf: Vec<f32> = new.iter().map(|&v| v as f32).collect();
    let (orig_low, new_low) = (blur(&orig, s, sigma), blur(&newf, s, sigma));
    let m = feather(s);
    for r in 0..s {
        let dst = ((y + r) * fw + x) * 3;
        for q in 0..s {
            let a = m[r] * m[q] * alpha;
            if a <= 0.0 {
                continue;
            }
            for c in 0..3 {
                let i = (r * s + q) * 3 + c;
                let v = orig_low[i] + newf[i] - new_low[i];
                frame[dst + q * 3 + c] = (orig[i] + (v - orig[i]) * a).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// How strongly a region shows on frame `f` (0 outside its frames; fading over its last `fade_out`).
pub fn alpha_at(r: &Region, f: usize) -> f32 {
    if f < r.start || f >= r.start + r.frames {
        return 0.0;
    }
    let left = r.start + r.frames - f; // frames left, this one included
    if r.fade_out > 0 && left <= r.fade_out {
        left as f32 / (r.fade_out + 1) as f32
    } else {
        1.0
    }
}

/// The order regions are pasted on a frame: a later stretch first, so the earlier one fades out over it (a true
/// cross-fade between the two), and eyes over faces.
pub fn paste_order(regions: &[Region]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..regions.len()).collect();
    idx.sort_by(|&a, &b| {
        let (ra, rb) = (&regions[a], &regions[b]);
        (ra.kind == "eyes").cmp(&(rb.kind == "eyes")).then(rb.start.cmp(&ra.start)).then(a.cmp(&b))
    });
    idx
}

fn randn_host(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    (0..n).map(|_| StandardNormal.sample(&mut rng)).collect()
}

/// Checks the regions against the video (`w` x `h`, `n` frames) and drops what cannot be done, with a note.
pub fn usable_regions(regions: &[Region], w: usize, h: usize, n: usize) -> Vec<Region> {
    let mut out = Vec::new();
    for (i, r) in regions.iter().enumerate() {
        let mut r = r.clone();
        if r.start >= n || r.frames == 0 {
            crate::info!("region {}: starts past the video's {n} frames, skipped", i + 1);
            continue;
        }
        r.frames = r.frames.min(n - r.start).min(MAX_REGION_FRAMES);
        r.fade_out = r.fade_out.min(r.frames.saturating_sub(1));
        r.size = r.size.min(w).min(h) / 2 * 2;
        if r.size < 16 {
            crate::info!("region {}: {} px is too small, skipped", i + 1, r.size);
            continue;
        }
        r.x = r.x.min(w - r.size);
        r.y = r.y.min(h - r.size);
        out.push(r);
    }
    out
}

// ---- the run ------------------------------------------------------------------------------------------------------

struct Work {
    region: Region,
    /// frames the model sees (17k+5: the last one held), and its latent / audio lengths
    n_pad: usize,
    t: usize,
    at: usize,
    /// clean video latent [24, t, sl, sl] and carried audio latent [32, 2, at], on the host between phases
    latent: Vec<f32>,
    audio: Vec<f32>,
    /// the re-drawn square per frame, RGB8 at the region's own size
    out: Vec<u8>,
}

/// `record` is the generation record stamped into the output's `comment` tag.
pub fn run(dev: Arc<Device>, req: &Request, paths: &Paths, ff: &Ffmpeg, record: Option<&str>) -> Result<Done> {
    let t_all = std::time::Instant::now();
    ensure!(req.size % 32 == 0 && req.size >= 256 && req.size <= 1536, "the working size must be a multiple of 32 between 256 and 1536, got {}", req.size);
    ensure!(req.denoise > 0.0 && req.denoise < 1.0, "the denoise must be between 0 and 1");
    ensure!(req.steps >= 1 && req.steps <= 40, "the steps must be 1 to 40");
    ensure!(req.ref_images.len() <= pipeline::MAX_REF_IMAGES, "at most {} reference images", pipeline::MAX_REF_IMAGES);
    let info = ff.probe(&req.input).with_context(|| format!("{}", req.input.display()))?;
    ensure!(info.has_video && info.width > 0 && info.height > 0, "{} has no video stream", req.input.display());
    let (w, h) = (info.width / 2 * 2, info.height / 2 * 2);
    let n_src = ff.count_frames(&req.input)?;
    ensure!(n_src >= 2, "{} has only {n_src} frame(s)", req.input.display());
    let regions = usable_regions(&req.regions, w, h, n_src);
    ensure!(!regions.is_empty(), "no region to refine");
    let (side, sl) = (req.size, req.size / 16);
    let sigmas = sampler::schedule(sampler::Scheduler::Simple, req.steps, req.denoise, sampler::SHIFT_VIDEO);
    let s0 = sigmas[0] as f32;
    crate::info!(
        "refine: {} region(s) of {w}x{h}, {n_src} frames, each at {side}x{side}, {} steps from sigma {:.3} (denoise {}), {} reference(s), seed {}",
        regions.len(), req.steps, sigmas[0], req.denoise, req.ref_images.len(), req.seed
    );
    for (i, r) in regions.iter().enumerate() {
        crate::info!(
            "  region {}: {} {}x{} at {},{} frames {}..{}{}",
            i + 1, if r.kind.is_empty() { "face" } else { &r.kind }, r.size, r.size, r.x, r.y, r.start, r.start + r.frames,
            if r.keys.len() > 1 { ", following its subject" } else { "" }
        );
    }
    // "step N/1000" over the whole run for callers that capture stderr: encoding 15%, the model 55%, decode + paste 30%
    let show_bar = std::io::IsTerminal::is_terminal(&std::io::stderr()) && !crate::log::quiet();
    let report = |units: usize| {
        if !show_bar {
            crate::info!("step {}/{PROGRESS_UNITS}", units.min(PROGRESS_UNITS));
        }
    };

    // ---- 1. references (CPU) --------------------------------------------------------------------------------------
    let mut images: Vec<Rgb8> = Vec::new();
    for p in &req.ref_images {
        let img = Rgb8::load(p).or_else(|e| ff.decode_image(p).map(|(data, w, h)| Rgb8 { w, h, data }).map_err(|_| e)).with_context(|| format!("reference image {}", p.display()))?;
        let (tw, th) = pipeline::ref_image_dims(img.w, img.h, side, side, RefImageSize::Match);
        images.push(img.resize_lanczos(tw, th));
    }

    // the squares as the video has them: one pass over its frames, each region following its subject
    let t0 = std::time::Instant::now();
    let mut crops: Vec<Vec<u8>> = regions.iter().map(|r| Vec::with_capacity(r.frames * r.size * r.size * 3)).collect();
    {
        let mut reader = ff.read_frames(&req.input, w, h)?;
        let mut frame = vec![0u8; w * h * 3];
        let last = regions.iter().map(|r| r.start + r.frames).max().unwrap_or(0);
        let mut f = 0usize;
        while f < last && reader.next(&mut frame)? {
            for (r, crop) in regions.iter().zip(crops.iter_mut()) {
                if f >= r.start && f < r.start + r.frames {
                    let (x, y) = r.corner(f, w, h);
                    crop.extend_from_slice(&cut(&frame, w, h, x, y, r.size));
                }
            }
            f += 1;
        }
        reader.finish();
    }
    crate::info!("cut {} region(s) out of the video in {:.1}s", regions.len(), t0.elapsed().as_secs_f64());

    // ---- 2. conditioning (text encoder, evicted afterwards): one per region kind ------------------------------------
    let t0 = std::time::Instant::now();
    let mut kinds: Vec<String> = Vec::new();
    for r in &regions {
        let k = if r.kind == "eyes" { "eyes" } else { "face" }.to_string();
        if !kinds.contains(&k) {
            kinds.push(k);
        }
    }
    let conds = {
        let te = pipeline::load_text_encoder(&dev, &paths.text_encoder)?;
        let items: Vec<RefItem> = images.iter().map(|im| RefItem::Image { w: im.w, h: im.h, rgb: im.data.clone() }).collect();
        let mut cs = Vec::new();
        for k in &kinds {
            let prompt = req.prompt.clone().unwrap_or_else(|| default_prompt(k, images.len()));
            let c = te.encode(&prompt, &items).context("text encoding")?;
            dev.sync()?;
            cs.push(c);
        }
        cs
    };
    dev.sync()?;
    crate::info!("text encoder: {} prompt(s) in {:.1}s", conds.len(), t0.elapsed().as_secs_f64());
    report(40);

    // ---- 3. latents (VAEs, evicted afterwards) ------------------------------------------------------------------------
    let t0 = std::time::Instant::now();
    let mut work: Vec<Work> = Vec::new();
    let mut refs: Vec<RefBlock> = Vec::new();
    {
        let vvae = pipeline::load_video_vae(&dev, &paths.video_vae)?;
        let avae = pipeline::load_audio_vae(&dev, &paths.audio_vae)?;
        for im in &images {
            let z = vvae.encode(&im.data, 1, im.h, im.w).context("encoding a reference image")?;
            refs.push(RefBlock { kind: RefKind::Image, latent_t: 1, latent_h: im.h / 16, latent_w: im.w / 16, ref_audio_t: 0, video: Some(z), audio: None });
        }
        for (i, r) in regions.iter().enumerate() {
            let n_pad = pipeline::align_frame_count(r.frames.max(5));
            let (_, t, at) = pipeline::temporal_shape(n_pad);
            // the region's own frames, enlarged to the working size
            let ssz = r.size * r.size * 3;
            let src = std::mem::take(&mut crops[i]);
            let got = src.len() / ssz;
            ensure!(got >= 1, "region {}: no frames from frame {}", i + 1, r.start);
            let fsz = side * side * 3;
            let mut rgb: Vec<u8> = Vec::with_capacity(n_pad * fsz);
            for k in 0..got {
                let small = Rgb8 { w: r.size, h: r.size, data: src[k * ssz..(k + 1) * ssz].to_vec() };
                rgb.extend_from_slice(&small.resize_lanczos(side, side).data);
            }
            let last = rgb[(got - 1) * fsz..got * fsz].to_vec();
            for _ in got..n_pad {
                rgb.extend_from_slice(&last);
            }
            dev.sync()?;
            let z = vvae.encode(&rgb, n_pad, side, side).context("encoding a region")?;
            ensure!(z.shape[1] == t, "region latent has {} frames, expected {t}", z.shape[1]);
            let latent = z.to_f32_vec(&dev)?;
            drop(z);
            // the stretch of the video's sound under the region keeps the joint model company (silence without one)
            let want = at * crate::vae_audio::HOP;
            let wav = if info.has_audio {
                ff.decode_audio(&req.input, r.start as f64 / FPS as f64, Some(want as f64 / AUDIO_SR as f64), Some(want))?.0
            } else {
                vec![0f32; 2 * want]
            };
            dev.sync()?;
            let a = avae.encode(&wav, want).context("encoding the sound")?;
            ensure!(a.numel() == 64 * at, "audio latent has {} values, expected {}", a.numel(), 64 * at);
            let audio: Vec<f32> = a.to_f32_vec(&dev)?.iter().map(|x| x * AUDIO_SHIFT_SCALE).collect();
            work.push(Work { region: r.clone(), n_pad, t, at, latent, audio, out: Vec::new() });
            report(40 + 110 * (i + 1) / regions.len());
        }
        dev.sync()?;
    } // VAEs dropped
    dev.sync()?;
    crate::info!("latents: {} region(s) in {:.1}s", work.len(), t0.elapsed().as_secs_f64());

    // ---- 4. the model: each region re-drawn from its partly noised latent ---------------------------------------------
    {
        let t0 = std::time::Instant::now();
        let dit = pipeline::load_dit(&dev, &paths.dit, req.sparse)?;
        let distilled = req.distilled || dit.pdd_heads() > 1;
        let kind = req.sampler.unwrap_or(if distilled { SamplerKind::Euler } else { SamplerKind::ResMultistep });
        let total = work.len() * req.steps;
        let bar = if show_bar { indicatif::ProgressBar::new(total as u64) } else { indicatif::ProgressBar::hidden() };
        bar.set_style(indicatif::ProgressStyle::with_template("  refining {bar:40} {pos}/{len} steps  {elapsed_precise} eta {eta_precise}").unwrap());
        for (i, wk) in work.iter_mut().enumerate() {
            let seed = req.seed.wrapping_add(i as u64);
            let nv = randn_host(wk.latent.len(), seed);
            let na = randn_host(wk.audio.len(), seed ^ 0x9E37_79B9_7F4A_7C15);
            let xv: Vec<f32> = wk.latent.iter().zip(&nv).map(|(x, n)| (1.0 - s0) * x + s0 * n).collect();
            let xa: Vec<f32> = wk.audio.iter().zip(&na).map(|(x, n)| (1.0 - s0) * x + s0 * n).collect();
            drop((nv, na));
            // (uploads are synchronous: the stream must be idle, see upscaler.rs)
            dev.sync()?;
            let xv = Tensor::from_f32(&dev, &xv, &[24, wk.t, sl, sl])?;
            let xa = Tensor::from_f32(&dev, &xa, &[32, 2, wk.at])?;
            let cond = &conds[kinds.iter().position(|k| (k == "eyes") == (wk.region.kind == "eyes")).unwrap_or(0)];
            let inp = DitInputs {
                text: &cond.context,
                text_tags: &cond.tags,
                guides: &[],
                refs: &refs,
                latent_t: wk.t,
                latent_h: sl,
                latent_w: sl,
                audio_t: wk.at,
                seed,
                cond_noise_aug: None,
            };
            let mut run = dit.prepare(&inp).context("preparing the model run")?;
            run.sigmas = if kind == SamplerKind::ErSde { sampler::er_sde_sigmas(&sigmas) } else { sigmas.clone() };
            let mut model = |v: &Tensor, a: &Tensor, sigma: f32, ov: &Tensor, oa: &Tensor| -> Result<()> {
                crate::worker::check_cancel()?;
                dit.forward(&mut run, v, a, sigma, ov, oa)
            };
            let done = i * req.steps;
            let progress = |k: usize, _n: usize| {
                bar.set_position((done + k) as u64);
                report(150 + 550 * (done + k) / total);
            };
            match kind {
                SamplerKind::Euler => sampler::euler(&dev, &sigmas, &xv, &xa, &mut model, &progress),
                SamplerKind::ResMultistep => sampler::res_multistep(&dev, &sigmas, &xv, &xa, &mut model, &progress),
                SamplerKind::ErSde => sampler::er_sde(&dev, &sigmas, &xv, &xa, seed, &mut model, &progress),
            }?;
            dev.sync()?;
            wk.latent = xv.to_f32_vec(&dev)?;
            wk.audio = Vec::new();
        }
        bar.finish_and_clear();
        crate::info!("refined {} region(s) in {:.1}s", work.len(), t0.elapsed().as_secs_f64());
        dit.prof.report();
    } // DiT dropped
    drop(refs);
    drop(conds);
    dev.sync()?;

    // ---- 5. decode each region back to its own size --------------------------------------------------------------------
    let t0 = std::time::Instant::now();
    {
        let vvae = pipeline::load_video_vae(&dev, &paths.video_vae)?;
        let n_work = work.len();
        for (i, wk) in work.iter_mut().enumerate() {
            dev.sync()?;
            let z = Tensor::from_f32(&dev, &wk.latent, &[24, wk.t, sl, sl])?;
            let (s, keep) = (wk.region.size, wk.region.frames);
            let mut out: Vec<u8> = Vec::with_capacity(keep * s * s * 3);
            let mut seen = 0usize;
            let total = vvae
                .decode(&z, wk.t, sl, sl, &mut |rgb, n| {
                    for f in 0..n {
                        if seen < keep {
                            let big = Rgb8 { w: side, h: side, data: rgb[f * side * side * 3..(f + 1) * side * side * 3].to_vec() };
                            out.extend_from_slice(&big.resize_lanczos(s, s).data);
                        }
                        seen += 1;
                    }
                    Ok(())
                })
                .context("decoding a region")?;
            ensure!(total == wk.n_pad, "decoder produced {total} frames, expected {}", wk.n_pad);
            wk.out = out;
            wk.latent = Vec::new();
            report(700 + 150 * (i + 1) / n_work);
        }
    }
    dev.sync()?;
    crate::info!("decoded {} region(s) in {:.1}s", work.len(), t0.elapsed().as_secs_f64());

    // ---- 6. paste over the video, frame by frame -----------------------------------------------------------------------
    let t0 = std::time::Instant::now();
    if let Some(d) = req.out.parent() {
        if !d.as_os_str().is_empty() {
            std::fs::create_dir_all(d)?;
        }
    }
    let use_audio = info.has_audio && !req.no_audio;
    let done_regions: Vec<Region> = work.iter().map(|w| w.region.clone()).collect();
    let order = paste_order(&done_regions);
    let mut reader = ff.read_frames(&req.input, w, h)?;
    let mut writer = VideoWriter::with_audio_of(ff, &req.out, w, h, use_audio.then_some(req.input.as_path()), n_src, req.crf, record)?;
    let mut frame = vec![0u8; w * h * 3];
    let mut f = 0usize;
    while f < n_src && reader.next(&mut frame)? {
        for &i in &order {
            let r = &work[i].region;
            let a = alpha_at(r, f);
            if a > 0.0 {
                let k = f - r.start;
                let sz = r.size * r.size * 3;
                if (k + 1) * sz <= work[i].out.len() {
                    let (x, y) = r.corner(f, w, h);
                    let (patch, bx, by) = settle(&work[i].out[k * sz..(k + 1) * sz], r.size, x, y);
                    paste(&mut frame, w, bx.min(w - r.size), by.min(h - r.size), r.size, &patch, a);
                }
            }
        }
        writer.write(&frame)?;
        f += 1;
        if f % 24 == 0 || f == n_src {
            report(850 + 150 * f / n_src);
        }
    }
    reader.finish();
    ensure!(f >= 2, "no frames were read back from {}", req.input.display());
    writer.finish()?;
    crate::info!("pasted + encoded {f} frames in {:.1}s", t0.elapsed().as_secs_f64());
    crate::info!("wrote {} (total {:.1}s)", req.out.display(), t_all.elapsed().as_secs_f64());
    Ok(Done { width: w, height: h, frames: f, regions: work.len(), audio: use_audio })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(kind: &str, start: usize, frames: usize, fade_out: usize) -> Region {
        Region { kind: kind.into(), x: 0, y: 0, size: 64, start, frames, fade_out, keys: vec![] }
    }

    #[test]
    fn feather_is_zero_at_the_edge_and_one_inside() {
        let m = feather(64); // a 4 px ramp
        assert_eq!(&m[..5], &[0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(m[63], 0.0);
        assert_eq!(m[32], 1.0);
        assert!(feather(8).iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn paste_keeps_the_videos_colour_and_takes_the_new_detail() {
        let s = 64;
        // the video: flat mid grey. the new picture: brighter overall, with a fine checker on top
        let mut frame = vec![100u8; s * s * 3];
        let mut new = vec![0u8; s * s * 3];
        for r in 0..s {
            for q in 0..s {
                let v = if (r + q) % 2 == 0 { 190 } else { 170 };
                new[(r * s + q) * 3..(r * s + q) * 3 + 3].copy_from_slice(&[v, v, v]);
            }
        }
        paste(&mut frame, s, 0, 0, s, &new, 1.0);
        // the border is untouched (feathered to nothing)
        assert_eq!(frame[0], 100);
        // inside: the checker is there (+-10 around the level) but the level is the video's 100, not the new 180
        let at = |r: usize, q: usize| frame[(r * s + q) * 3] as i32;
        let (a, b) = (at(32, 32), at(32, 33));
        assert!((a - b).abs() >= 16, "detail lost: {a} vs {b}");
        assert!(((a + b) / 2 - 100).abs() <= 3, "the level moved to {}", (a + b) / 2);
        // strength 0 changes nothing
        let mut untouched = vec![100u8; s * s * 3];
        paste(&mut untouched, s, 0, 0, s, &new, 0.0);
        assert!(untouched.iter().all(|&v| v == 100));
    }

    #[test]
    fn paste_lands_at_the_region_only() {
        let (fw, fh, s) = (96usize, 80usize, 32usize);
        let mut frame = vec![50u8; fw * fh * 3];
        let mut new = vec![50u8; s * s * 3];
        for (i, v) in new.iter_mut().enumerate() {
            *v = if (i / 3) % 2 == 0 { 90 } else { 10 };
        }
        paste(&mut frame, fw, 40, 30, s, &new, 1.0);
        for r in 0..fh {
            for q in 0..fw {
                let inside = (30..62).contains(&r) && (40..72).contains(&q);
                if !inside {
                    assert_eq!(frame[(r * fw + q) * 3], 50, "pixel {q},{r} outside the region changed");
                }
            }
        }
        assert_ne!(frame[((46) * fw + 56) * 3], 50);
    }

    #[test]
    fn stretches_cross_fade() {
        // two stretches of one face sharing 4 frames: the first fades out over the second
        let (a, b) = (region("face", 0, 20, 4), region("face", 16, 20, 0));
        assert_eq!(alpha_at(&a, 15), 1.0);
        assert_eq!((alpha_at(&a, 16), alpha_at(&a, 19)), (0.8, 0.2));
        assert_eq!(alpha_at(&a, 20), 0.0);
        assert_eq!((alpha_at(&b, 15), alpha_at(&b, 16), alpha_at(&b, 35), alpha_at(&b, 36)), (0.0, 1.0, 1.0, 0.0));
        // the later stretch goes down first, eyes after faces
        let all = vec![a, b, region("eyes", 0, 20, 0)];
        assert_eq!(paste_order(&all), vec![1, 0, 2]);
    }

    #[test]
    fn regions_are_fitted_to_the_video() {
        let rs = vec![
            Region { kind: "face".into(), x: 600, y: 10, size: 101, start: 0, frames: 500, fade_out: 9, keys: vec![] },
            Region { kind: "face".into(), x: 0, y: 0, size: 8, start: 0, frames: 10, fade_out: 0, keys: vec![] },
            Region { kind: "face".into(), x: 0, y: 0, size: 64, start: 300, frames: 10, fade_out: 0, keys: vec![] },
        ];
        let out = usable_regions(&rs, 640, 360, 124);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].x, out[0].y, out[0].size, out[0].frames), (540, 10, 100, 124));
    }

    #[test]
    fn a_region_follows_its_keys() {
        let mut r = region("face", 10, 40, 0);
        r.size = 20;
        r.keys = vec![[10.0, 100.0, 50.0], [20.0, 110.0, 50.0], [50.0, 110.0, 80.0]];
        assert_eq!(r.corner(0, 640, 360), (100.0, 50.0)); // before the first key: held
        assert_eq!(r.corner(15, 640, 360), (105.0, 50.0));
        assert_eq!(r.corner(35, 640, 360), (110.0, 65.0));
        assert_eq!(r.corner(99, 640, 360), (110.0, 80.0));
        // never outside the picture
        r.keys = vec![[0.0, 630.0, -5.0]];
        assert_eq!(r.corner(0, 640, 360), (620.0, 0.0));
        // without keys it stays where it is
        r.keys.clear();
        r.x = 7;
        assert_eq!(r.corner(30, 640, 360), (7.0, 0.0));
    }

    #[test]
    fn cut_and_settle_are_inverse_to_a_fraction_of_a_level() {
        // a smooth picture: cutting at a fractional corner and settling back on whole pixels gives the picture again
        let (w, h, s) = (64usize, 48usize, 16usize);
        let mut frame = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    frame[(y * w + x) * 3 + c] = (40.0 + 2.0 * x as f32 + 1.5 * y as f32 + 10.0 * c as f32) as u8;
                }
            }
        }
        // on whole pixels a cut is a copy
        let exact = cut(&frame, w, h, 10.0, 8.0, s);
        assert_eq!(exact[0], frame[(8 * w + 10) * 3]);
        assert_eq!(settle(&exact, s, 10.0, 8.0), (exact.clone(), 10, 8));
        for (x, y) in [(10.3, 8.7), (20.5, 4.25), (0.0, 31.9)] {
            let patch = cut(&frame, w, h, x, y, s);
            let (back, bx, by) = settle(&patch, s, x, y);
            assert_eq!((bx, by), (x.round() as usize, y.round() as usize));
            for r in 1..s - 1 {
                for q in 1..s - 1 {
                    let want = frame[((by + r) * w + bx + q) * 3] as i32;
                    let got = back[(r * s + q) * 3] as i32;
                    assert!((want - got).abs() <= 2, "at {x},{y} pixel {q},{r}: {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn prompts() {
        let p = default_prompt("face", 2);
        assert!(p.contains("<Subject 1> is the person in <Picture 1>, <Picture 2>.") && p.contains("Close-up of the face"));
        assert!(default_prompt("eyes", 0).contains("the person in the video") && default_prompt("eyes", 0).contains("close-up of the eyes"));
        assert!(!default_prompt("face", 0).contains("<Picture"));
    }
}
