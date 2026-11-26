//! `--upscale VIDEO`: a finished video re-made at a larger size (4K by default), keeping what it shows.
//!
//! The technique is SyncTile (alaintural/synctile-h3, MIT): the clip's VAE latent is enlarged by the learned latent
//! upscaler straight to the output size, noised a little (sigma 0.45), and denoised again by the video model in
//! overlapping spatial tiles (1472x896, 3 x 3 at 4K) and, for long clips, overlapping time windows (124 frames). All
//! tiles start from one shared noise field and are blended back into one latent after every step (a linear ramp over
//! each overlap, a partition of unity), so neighbours agree on the detail they add and no seam shows. The assembled
//! latent is decoded once. The sound is the clip's own: its latent only keeps the joint model company during the
//! refinement, and the original track is muxed back unchanged.
//!
//! Peak VRAM is one tile's forward pass, the same as a ~1.3 MP generation of one window.
use crate::cuda::Device;
use crate::dit_h3::DitInputs;
use crate::media::{Ffmpeg, VideoWriter, AUDIO_SR, FPS};
use crate::pipeline::{self, Paths, AUDIO_SHIFT_SCALE};
use crate::sampler;
use crate::tensor::Tensor;
use crate::upscaler::Upscaler;
use anyhow::{bail, ensure, Context, Result};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use std::path::PathBuf;
use std::sync::Arc;

/// Latent cells per pixel edge.
const LAT: usize = 16;
/// The least overlap of two neighbouring tiles, in latent cells (256 px).
const LEAST_OVERLAP: usize = 16;
/// The clip is encoded at its own size up to this area (the model's ~2K), smaller sources as they are.
const BASE_MAX_PIXELS: usize = 1920 * 1088;
/// Host memory budget for the decoded source frames.
const MAX_SOURCE_BYTES: usize = 12 << 30;

/// Machine-readable progress: units of a whole run, and where the tiles and the decode start.
const PROGRESS_UNITS: usize = 1000;
const PROGRESS_REFINE_FROM: usize = 150;
const PROGRESS_DECODE_FROM: usize = 700;

pub const DEFAULT_SIGMA: f64 = 0.45;
pub const DEFAULT_TILE: (usize, usize) = (1472, 896);
pub const DEFAULT_WINDOW_FRAMES: usize = 124;
pub const DEFAULT_WINDOW_OVERLAP: usize = 39;
/// What the refinement is told when the clip carries no prompt of its own.
pub const DEFAULT_PROMPT: &str = "A sharp, clean, highly detailed video with natural textures, fine detail and stable, consistent motion.";

#[derive(Clone, Debug)]
pub struct Request {
    pub input: PathBuf,
    pub prompt: String,
    /// output size in pixels (even numbers)
    pub width: usize,
    pub height: usize,
    /// tile size in pixels (multiples of 32), for a landscape output; swapped for a portrait one
    pub tile_width: usize,
    pub tile_height: usize,
    /// the sigmas of the refinement, descending to 0: the first is how much is re-made (one Euler step per pair)
    pub sigmas: Vec<f64>,
    /// long clips: frames per time window (17k+5) and the frames two windows share; 0 = never window
    pub window_frames: usize,
    pub window_overlap: usize,
    pub seed: u64,
    pub sparse: bool,
    pub no_audio: bool,
    pub crf: u32,
    pub out: PathBuf,
}

/// What a run did, for the caller's report.
#[derive(Clone, Debug)]
pub struct Done {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub from_width: usize,
    pub from_height: usize,
    pub tiles: usize,
    pub windows: usize,
    pub audio: bool,
}

// ---- planning (no GPU) ------------------------------------------------------------------------------------------

fn round_half_even(x: f64) -> i64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        (r - x.signum()) as i64
    } else {
        r as i64
    }
}

/// Origins of tiles of `t` cells covering `len` cells, each overlapping the next by at least `least`: as few as that
/// allows, evenly spread (SyncTile's `positions`, Python `round` included).
pub fn positions(len: usize, t: usize, least: usize) -> Vec<usize> {
    if t >= len {
        return vec![0];
    }
    let n = (((len - least) as f64) / ((t - least) as f64)).ceil().max(1.0) as usize;
    if n <= 1 {
        return vec![0];
    }
    (0..n).map(|i| round_half_even(i as f64 * (len - t) as f64 / (n - 1) as f64) as usize).collect()
}

/// Blend weight along one axis of the tile at `p` among the tiles at `pos` (all `t` cells long): 1, ramping linearly
/// to 0 across the overlap with each neighbour (the two ramps of an overlap sum to 1).
pub fn ramp(p: usize, t: usize, pos: &[usize]) -> Vec<f32> {
    let mut w = vec![1f32; t];
    if let Some(&before) = pos.iter().filter(|&&q| q < p).last() {
        let o = (before + t).saturating_sub(p).min(t);
        for (k, v) in w.iter_mut().take(o).enumerate() {
            *v = (k + 1) as f32 / (o + 1) as f32;
        }
    }
    if let Some(&after) = pos.iter().find(|&&q| q > p) {
        let o = (p + t).saturating_sub(after).min(t);
        for k in 0..o {
            let v = 1.0 - (k + 1) as f32 / (o + 1) as f32;
            let i = t - o + k;
            w[i] = w[i].min(v);
        }
    }
    w
}

/// Latent frames of `frames` video frames (17k+5).
pub fn latent_frames(frames: usize) -> usize {
    pipeline::video_latent_t(frames)
}

/// Video frames of `t` latent frames (5k+2).
fn frames_of_latent(t: usize) -> usize {
    17 * ((t - 2) / 5) + 5
}

/// Starts (latent frames, multiples of 5) of the time windows of `l` latent frames covering `t`, two neighbours
/// sharing at least `o`. One window when the clip is no longer than a window.
pub fn windows(t: usize, l: usize, o: usize) -> Vec<usize> {
    if l >= t {
        return vec![0];
    }
    let stride = (l - o.min(l - 5)).max(5) / 5 * 5;
    let mut out = Vec::new();
    let mut s = 0;
    while s + l < t {
        out.push(s);
        s += stride;
    }
    out.push(t - l); // (t and l are both 5k+2: a multiple of 5)
    out
}

/// The time plan of a clip of `t` latent frames: (window length, starts).
pub fn window_plan(t: usize, window_frames: usize, window_overlap: usize) -> (usize, Vec<usize>) {
    if window_frames == 0 {
        return (t, vec![0]);
    }
    let l = latent_frames(pipeline::align_frame_count(window_frames.max(5))).min(t);
    let o = 2 + 5 * (round_half_even((window_overlap.max(5) as f64 - 5.0) / 17.0).max(0) as usize);
    (l, windows(t, l, o))
}

/// A named output size: the box the clip is fitted into, for a landscape clip.
pub fn size_box(name: &str) -> Option<(usize, usize)> {
    match name.to_ascii_lowercase().as_str() {
        "4k" | "uhd" | "2160p" => Some((3840, 2160)),
        "2k" | "qhd" | "1440p" => Some((2560, 1440)),
        "1080p" | "fhd" | "hd" => Some((1920, 1080)),
        _ => None,
    }
}

/// The output size (even) of a `w` x `h` clip fitted into `bx` (turned upright for a portrait clip), aspect kept.
pub fn fit_box(w: usize, h: usize, bx: (usize, usize)) -> (usize, usize) {
    let (bw, bh) = if h > w { (bx.1.min(bx.0), bx.0.max(bx.1)) } else { (bx.0.max(bx.1), bx.1.min(bx.0)) };
    let s = (bw as f64 / w as f64).min(bh as f64 / h as f64);
    let even = |x: f64| (((x / 2.0).round() as usize) * 2).max(2);
    (even(w as f64 * s).min(bw), even(h as f64 * s).min(bh))
}

fn ceil16(x: usize) -> usize {
    (x + LAT - 1) / LAT * LAT
}
fn round16(x: f64) -> usize {
    (((x / LAT as f64).round() as usize) * LAT).max(LAT)
}

/// The size the source is encoded at: its own (to the latent grid), scaled down to the model's ~2K when larger.
pub fn base_size(w: usize, h: usize) -> (usize, usize) {
    let s = ((BASE_MAX_PIXELS as f64) / ((w * h) as f64)).sqrt().min(1.0);
    (round16(w as f64 * s), round16(h as f64 * s))
}

/// Tile size in latent cells for a canvas of `wl` x `hl` cells: the requested one, turned for a portrait canvas, never
/// larger than the canvas, and even (the model works on 2 x 2 patches).
pub fn tile_cells(wl: usize, hl: usize, tile_w: usize, tile_h: usize) -> (usize, usize) {
    let (mut tw, mut th) = (tile_w / LAT, tile_h / LAT);
    if (hl > wl) != (th > tw) {
        std::mem::swap(&mut tw, &mut th);
    }
    let even = |x: usize| (x / 2 * 2).max(2);
    (even(tw.min(wl)), even(th.min(hl)))
}

/// The prompt a finished clip carries in its generation record (`comment` tag), without reference tags: the
/// refinement is given no references, so `<Picture 1>` would point at nothing.
pub fn prompt_of_record(comment: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(comment).ok()?;
    let p = v.get("prompt")?.as_str()?;
    let mut out = String::with_capacity(p.len());
    let mut rest = p;
    while let Some(i) = rest.find('<') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let tag = tail.find('>').map(|j| &tail[..=j]);
        match tag {
            Some(t) if ["<Picture ", "<Video ", "<Audio "].iter().any(|k| t.starts_with(k)) && t.len() <= 12 => {
                out.push_str(match &t[1..2] {
                    "P" => "the subject",
                    "V" => "the clip",
                    _ => "the sound",
                });
                rest = &tail[t.len()..];
            }
            _ => {
                out.push('<');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    let out = out.trim().to_string();
    (!out.is_empty()).then_some(out)
}

fn randn_host(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    (0..n).map(|_| StandardNormal.sample(&mut rng)).collect()
}

// ---- the run ------------------------------------------------------------------------------------------------------

/// `record` is the generation record stamped into the output's `comment` tag.
pub fn run(dev: Arc<Device>, req: &Request, paths: &Paths, ff: &Ffmpeg, record: Option<&str>) -> Result<Done> {
    let t_all = std::time::Instant::now();
    ensure!(req.sigmas.len() >= 2 && req.sigmas.windows(2).all(|p| p[0] > p[1]) && *req.sigmas.last().unwrap() == 0.0, "the refine sigmas must descend to 0");
    ensure!(req.sigmas[0] > 0.0 && req.sigmas[0] < 1.0, "the first refine sigma must be between 0 and 1");
    ensure!(req.width % 2 == 0 && req.height % 2 == 0 && req.width >= 64 && req.height >= 64, "the output size must be even numbers, got {}x{}", req.width, req.height);
    ensure!(req.tile_width % 32 == 0 && req.tile_height % 32 == 0 && req.tile_width >= 256 && req.tile_height >= 256, "the tile size must be multiples of 32, at least 256");
    let info = ff.probe(&req.input).with_context(|| format!("{}", req.input.display()))?;
    ensure!(info.has_video && info.width > 0 && info.height > 0, "{} has no video stream", req.input.display());

    // ---- geometry ---------------------------------------------------------------------------------------------
    let (cw, ch) = (ceil16(req.width), ceil16(req.height)); // the latent canvas; the output is its centre
    let (wl, hl) = (cw / LAT, ch / LAT);
    let (bw, bh) = base_size(info.width, info.height);
    ensure!(
        bw < cw && bh < ch,
        "{} is {}x{}: not smaller than the {}x{} asked for, there is nothing to upscale",
        req.input.display(), info.width, info.height, req.width, req.height
    );
    let (tw, th) = tile_cells(wl, hl, req.tile_width, req.tile_height);
    let xs = positions(wl, tw, LEAST_OVERLAP.min(tw / 2));
    let ys = positions(hl, th, LEAST_OVERLAP.min(th / 2));

    // ---- 1. the source frames (CPU) ---------------------------------------------------------------------------
    let est = (info.duration.max(0.0) * FPS as f64).ceil() as usize + 2;
    ensure!(
        est * bw * bh * 3 <= MAX_SOURCE_BYTES,
        "{} is {:.0} s at {bw}x{bh}: too long to upscale in one go (about {:.0} s fit); cut it into shorter pieces",
        req.input.display(), info.duration, MAX_SOURCE_BYTES as f64 / (bw * bh * 3) as f64 / FPS as f64
    );
    let (mut rgb, n_src) = ff.decode_video(&req.input, 0.0, None, bw, bh, est + FPS)?;
    ensure!(n_src >= 2, "{} has only {n_src} frame(s)", req.input.display());
    // the model's frame grid is 17k+5: the last frame is held to the next one, and the extra frames are not written
    let n_pad = pipeline::align_frame_count(n_src.max(5));
    let fsz = bw * bh * 3;
    let last = rgb[(n_src - 1) * fsz..n_src * fsz].to_vec();
    for _ in n_src..n_pad {
        rgb.extend_from_slice(&last);
    }
    let t = latent_frames(n_pad);
    let (l, starts) = window_plan(t, req.window_frames, req.window_overlap);
    let win_frames = frames_of_latent(l);
    let (_, _, win_at) = pipeline::temporal_shape(win_frames);
    let evals = starts.len() * ys.len() * xs.len() * (req.sigmas.len() - 1);
    crate::info!(
        "upscale: {}x{} -> {}x{} ({} frames, {:.2} s), encoded at {bw}x{bh}, latent {wl}x{hl}x{t}",
        info.width, info.height, req.width, req.height, n_src, n_src as f64 / FPS as f64
    );
    crate::info!(
        "refine: sigma {} in {} step(s), {} x {} tiles of {}x{} px{}, {evals} model runs, seed {}",
        req.sigmas[0], req.sigmas.len() - 1, xs.len(), ys.len(), tw * LAT, th * LAT,
        if starts.len() > 1 { format!(", {} time windows of {win_frames} frames", starts.len()) } else { String::new() },
        req.seed
    );

    // Progress for callers that capture stderr (the media server's job bar): "step N/1000" over the whole run, the
    // phases weighted by the time they take (loading and encoding 15%, the tiles 55%, the decode 30%).
    let show_bar = std::io::IsTerminal::is_terminal(&std::io::stderr()) && !crate::log::quiet();
    let report = |units: usize| {
        if !show_bar {
            crate::info!("step {}/{PROGRESS_UNITS}", units.min(PROGRESS_UNITS));
        }
    };

    // ---- 2. conditioning (text encoder, evicted afterwards) -----------------------------------------------------
    let t0 = std::time::Instant::now();
    let cond = {
        let te = pipeline::load_text_encoder(&dev, &paths.text_encoder)?;
        let c = te.encode(&req.prompt, &[]).context("text encoding")?;
        dev.sync()?;
        c
    };
    dev.sync()?;
    crate::info!("text encoder: {} tokens in {:.1}s", cond.tags.len(), t0.elapsed().as_secs_f64());
    report(60);

    // ---- 3. latents (VAEs, evicted afterwards) --------------------------------------------------------------------
    let t0 = std::time::Instant::now();
    let use_audio = info.has_audio && !req.no_audio;
    // each window's own stretch of the sound as the carried audio latent [32, 2, win_at] (silence without a track)
    let mut win_audio: Vec<Vec<f32>> = Vec::new();
    let z = {
        let vvae = pipeline::load_video_vae(&dev, &paths.video_vae)?;
        let z = vvae.encode(&rgb, n_pad, bh, bw).context("encoding the video")?;
        ensure!(z.shape[1] == t, "video latent has {} frames, expected {t}", z.shape[1]);
        dev.sync()?;
        let avae = pipeline::load_audio_vae(&dev, &paths.audio_vae)?;
        let want = win_at * crate::vae_audio::HOP;
        let mut silence: Option<Vec<f32>> = None;
        for &s in &starts {
            let from = (17 * (s / 5)) as f64 / FPS as f64;
            let wav = if info.has_audio { Some(ff.decode_audio(&req.input, from, Some(want as f64 / AUDIO_SR as f64), Some(want))?.0) } else { None };
            let a = match (&wav, &silence) {
                (None, Some(a)) => a.clone(),
                _ => {
                    let w = wav.unwrap_or_else(|| vec![0f32; 2 * want]);
                    dev.sync()?;
                    let a = avae.encode(&w, want).context("encoding the sound")?;
                    ensure!(a.numel() == 64 * win_at, "audio latent has {} values, expected {}", a.numel(), 64 * win_at);
                    let v: Vec<f32> = a.to_f32_vec(&dev)?.iter().map(|x| x * AUDIO_SHIFT_SCALE).collect();
                    if !info.has_audio {
                        silence = Some(v.clone());
                    }
                    v
                }
            };
            win_audio.push(a);
        }
        dev.sync()?;
        z
    }; // VAEs dropped
    drop(rgb);
    dev.sync()?;
    crate::info!("latents: video {}x{}x{t} + {} audio window(s) in {:.1}s", bw / LAT, bh / LAT, win_audio.len(), t0.elapsed().as_secs_f64());
    report(120);

    // ---- 4. latent upscale -----------------------------------------------------------------------------------------
    let t0 = std::time::Instant::now();
    let up_path = paths.upscaler.as_ref().context("upscaling needs the latent upscaler")?;
    let mut x: Vec<f32> = {
        let up = Upscaler::load(dev.clone(), up_path).context("loading the latent upscaler")?;
        let big = up.upscale(&z, hl, wl).context("latent upscale")?;
        dev.sync()?;
        big.to_f32_vec(&dev)?
    };
    drop(z);
    dev.sync()?;
    crate::info!("latent upscale {}x{} -> {wl}x{hl} in {:.1}s", bw / LAT, bh / LAT, t0.elapsed().as_secs_f64());
    report(PROGRESS_REFINE_FROM);

    // ---- 5. synchronized tiled refinement ----------------------------------------------------------------------------
    let plane = hl * wl;
    let s0 = req.sigmas[0] as f32;
    // one noise field for the whole canvas: every tile sees its own part of the same noise
    {
        let noise = randn_host(x.len(), req.seed);
        for (v, n) in x.iter_mut().zip(&noise) {
            *v = (1.0 - s0) * *v + s0 * n;
        }
    }
    // each tile keeps its own audio through the steps (the sound is not what is being made)
    let n_tiles = ys.len() * xs.len();
    let mut tile_audio: Vec<Vec<f32>> = Vec::with_capacity(starts.len() * n_tiles);
    for (wi, a) in win_audio.iter().enumerate() {
        let noise = randn_host(a.len(), req.seed.wrapping_add(7 + wi as u64));
        let noisy: Vec<f32> = a.iter().zip(&noise).map(|(y, n)| (1.0 - s0) * y + s0 * n).collect();
        for _ in 0..n_tiles {
            tile_audio.push(noisy.clone());
        }
    }
    drop(win_audio);
    let wt: Vec<Vec<f32>> = starts.iter().map(|&s| ramp(s, l, &starts)).collect();
    let wy: Vec<Vec<f32>> = ys.iter().map(|&p| ramp(p, th, &ys)).collect();
    let wx: Vec<Vec<f32>> = xs.iter().map(|&p| ramp(p, tw, &xs)).collect();
    {
        let t0 = std::time::Instant::now();
        let dit = pipeline::load_dit(&dev, &paths.dit, req.sparse)?;
        let bar = if show_bar { indicatif::ProgressBar::new(evals as u64) } else { indicatif::ProgressBar::hidden() };
        bar.set_style(indicatif::ProgressStyle::with_template("  refining {bar:40} {pos}/{len} tiles  {elapsed_precise} eta {eta_precise}").unwrap());
        let mut done = 0usize;
        let mut tile = vec![0f32; 24 * l * th * tw];
        for step in 0..req.sigmas.len() - 1 {
            let pair = [req.sigmas[step], req.sigmas[step + 1]];
            let mut acc = vec![0f32; x.len()];
            let mut total = vec![0f32; t * plane];
            for (wi, &ts) in starts.iter().enumerate() {
                for (yi, &py) in ys.iter().enumerate() {
                    for (xi, &px) in xs.iter().enumerate() {
                        // this tile of the shared latent
                        for c in 0..24 {
                            for f in 0..l {
                                for r in 0..th {
                                    let src = ((c * t + ts + f) * hl + py + r) * wl + px;
                                    let dst = ((c * l + f) * th + r) * tw;
                                    tile[dst..dst + tw].copy_from_slice(&x[src..src + tw]);
                                }
                            }
                        }
                        let ai = wi * n_tiles + yi * xs.len() + xi;
                        // (uploads are synchronous: the stream must be idle, see upscaler.rs)
                        dev.sync()?;
                        let xv = Tensor::from_f32(&dev, &tile, &[24, l, th, tw])?;
                        let xa = Tensor::from_f32(&dev, &tile_audio[ai], &[32, 2, win_at])?;
                        let inp = DitInputs {
                            text: &cond.context,
                            text_tags: &cond.tags,
                            guides: &[],
                            refs: &[],
                            latent_t: l,
                            latent_h: th,
                            latent_w: tw,
                            audio_t: win_at,
                            seed: req.seed,
                            cond_noise_aug: None,
                        };
                        let mut run = dit.prepare(&inp).context("preparing the model run")?;
                        // (few-step models pick their output head from the whole schedule)
                        run.sigmas = req.sigmas.clone();
                        let mut model = |v: &Tensor, a: &Tensor, sigma: f32, ov: &Tensor, oa: &Tensor| -> Result<()> {
                            crate::worker::check_cancel()?;
                            dit.forward(&mut run, v, a, sigma, ov, oa)
                        };
                        sampler::euler(&dev, &pair, &xv, &xa, &mut model, &|_, _| {})?;
                        dev.sync()?;
                        let hv = xv.to_f32_vec(&dev)?;
                        tile_audio[ai] = xa.to_f32_vec(&dev)?;
                        drop((xv, xa));
                        // blended back by overlap weight
                        for f in 0..l {
                            for r in 0..th {
                                let wrow = wt[wi][f] * wy[yi][r];
                                let trow = ((ts + f) * hl + py + r) * wl + px;
                                for q in 0..tw {
                                    total[trow + q] += wrow * wx[xi][q];
                                }
                                for c in 0..24 {
                                    let dst = ((c * t + ts + f) * hl + py + r) * wl + px;
                                    let src = ((c * l + f) * th + r) * tw;
                                    for q in 0..tw {
                                        acc[dst + q] += wrow * wx[xi][q] * hv[src + q];
                                    }
                                }
                            }
                        }
                        done += 1;
                        bar.set_position(done as u64);
                        report(PROGRESS_REFINE_FROM + (PROGRESS_DECODE_FROM - PROGRESS_REFINE_FROM) * done / evals);
                    }
                }
            }
            for c in 0..24 {
                for i in 0..t * plane {
                    x[c * t * plane + i] = acc[c * t * plane + i] / total[i].max(1e-6);
                }
            }
        }
        bar.finish_and_clear();
        crate::info!("refined {evals} tiles in {:.1}s", t0.elapsed().as_secs_f64());
        dit.prof.report();
    } // DiT dropped
    drop(tile_audio);
    dev.sync()?;

    // ---- 6. decode + mux ---------------------------------------------------------------------------------------------
    let t0 = std::time::Instant::now();
    if let Some(d) = req.out.parent() {
        if !d.as_os_str().is_empty() {
            std::fs::create_dir_all(d)?;
        }
    }
    let mut writer = VideoWriter::with_audio_of(ff, &req.out, req.width, req.height, use_audio.then_some(req.input.as_path()), n_src, req.crf, record)?;
    // the output is the centre of the latent canvas (a 2160-row picture is 135 latent rows: nothing to cut; 1080 is cut from 1088)
    let (ox, oy) = ((cw - req.width) / 2, (ch - req.height) / 2);
    let mut written = 0usize;
    {
        let xd = Tensor::from_f32(&dev, &x, &[24, t, hl, wl])?;
        drop(x);
        let vvae = pipeline::load_video_vae(&dev, &paths.video_vae)?;
        let mut row = vec![0u8; req.width * req.height * 3];
        let total = vvae
            .decode(&xd, t, hl, wl, &mut |rgb, n| {
                for f in 0..n {
                    if written == n_src {
                        break;
                    }
                    if (ox, oy) == (0, 0) && cw == req.width && ch == req.height {
                        writer.write(&rgb[f * cw * ch * 3..(f + 1) * cw * ch * 3])?;
                    } else {
                        for r in 0..req.height {
                            let src = ((f * ch + oy + r) * cw + ox) * 3;
                            row[r * req.width * 3..(r + 1) * req.width * 3].copy_from_slice(&rgb[src..src + req.width * 3]);
                        }
                        writer.write(&row)?;
                    }
                    written += 1;
                }
                report(PROGRESS_DECODE_FROM + (PROGRESS_UNITS - PROGRESS_DECODE_FROM) * written / n_src);
                Ok(())
            })
            .context("decoding video")?;
        ensure!(total == n_pad, "decoder produced {total} frames, expected {n_pad}");
    }
    if written != n_src {
        bail!("wrote {written} of {n_src} frames");
    }
    writer.finish()?;
    crate::info!("decoded + encoded in {:.1}s", t0.elapsed().as_secs_f64());
    crate::info!("wrote {} (total {:.1}s)", req.out.display(), t_all.elapsed().as_secs_f64());
    Ok(Done { width: req.width, height: req.height, frames: n_src, from_width: info.width, from_height: info.height, tiles: n_tiles, windows: starts.len(), audio: use_audio })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_origins_match_the_reference() {
        // SyncTile's tables: a 240 x 135 latent (3840x2160) in 92 x 56 tiles
        assert_eq!(positions(240, 92, 16), vec![0, 74, 148]);
        assert_eq!(positions(135, 56, 16), vec![0, 40, 79]); // 39.5 rounds to the even 40
        assert_eq!(positions(120, 92, 16), vec![0, 28]);
        assert_eq!(positions(68, 56, 16), vec![0, 12]);
        assert_eq!(positions(160, 92, 16), vec![0, 68]);
        assert_eq!(positions(90, 56, 16), vec![0, 34]);
        // a canvas no larger than a tile is one tile
        assert_eq!(positions(56, 56, 16), vec![0]);
        assert_eq!(positions(40, 56, 16), vec![0]);
    }

    #[test]
    fn overlap_weights_are_a_partition_of_unity() {
        for (len, t) in [(240usize, 92usize), (135, 56), (120, 92), (107, 37), (212, 37)] {
            let pos = if len == 107 || len == 212 { windows(len, t, 12) } else { positions(len, t, 16) };
            let mut sum = vec![0f32; len];
            for &p in &pos {
                assert!(p + t <= len, "tile at {p} leaves the canvas of {len}");
                for (k, w) in ramp(p, t, &pos).iter().enumerate() {
                    assert!(*w > 0.0 && *w <= 1.0);
                    sum[p + k] += w;
                }
            }
            for (i, s) in sum.iter().enumerate() {
                assert!((s - 1.0).abs() < 1e-5, "cell {i} of {len} has weight {s} ({pos:?})");
            }
        }
        // the ramp leaves out 0 and 1: an overlap of 3 cells is 1/4, 2/4, 3/4
        assert_eq!(&ramp(5, 8, &[0, 5])[..4], &[0.25, 0.5, 0.75, 1.0]);
        assert_eq!(&ramp(0, 8, &[0, 5])[4..], &[1.0, 0.75, 0.5, 0.25]);
    }

    #[test]
    fn time_windows() {
        // a 5 s clip is never windowed
        assert_eq!(window_plan(37, 124, 39), (37, vec![0]));
        // 719 frames (212 latent) in 124-frame windows sharing 12 latent frames: SyncTile's eight windows
        assert_eq!(window_plan(212, 124, 39), (37, vec![0, 25, 50, 75, 100, 125, 150, 175]));
        // 15 s: the last window is pulled back to end with the clip
        assert_eq!(window_plan(107, 124, 39), (37, vec![0, 25, 50, 70]));
        assert_eq!(window_plan(107, 0, 39), (107, vec![0]));
        for s in window_plan(427, 124, 39).1 {
            assert_eq!(s % 5, 0);
        }
        assert_eq!(frames_of_latent(37), 124);
        assert_eq!(frames_of_latent(2), 5);
    }

    #[test]
    fn sizes() {
        assert_eq!(fit_box(1344, 768, size_box("4k").unwrap()), (3780, 2160));
        assert_eq!(fit_box(1920, 1080, size_box("4K").unwrap()), (3840, 2160));
        assert_eq!(fit_box(768, 1344, size_box("4k").unwrap()), (2160, 3780));
        assert_eq!(fit_box(1024, 1024, size_box("4k").unwrap()), (2160, 2160));
        assert_eq!(fit_box(1280, 720, size_box("1080p").unwrap()), (1920, 1080));
        assert!(size_box("8k").is_none());
        assert_eq!(base_size(1344, 768), (1344, 768));
        assert_eq!(base_size(1920, 1080), (1920, 1088));
        assert_eq!(base_size(3840, 2160).0 * base_size(3840, 2160).1 <= BASE_MAX_PIXELS + 64 * 1920, true);
        // tiles turn with the canvas and never exceed it
        assert_eq!(tile_cells(240, 135, 1472, 896), (92, 56));
        assert_eq!(tile_cells(135, 240, 1472, 896), (56, 92));
        assert_eq!(tile_cells(63, 135, 1472, 896), (56, 92));
        assert_eq!(tile_cells(80, 45, 1472, 896), (80, 44));
    }

    #[test]
    fn prompt_from_a_record() {
        let rec = r#"{"tool":"loki-reshoot","prompt":"<Picture 1> walks to the door while <Audio 1> plays. <d>Hello</d>"}"#;
        assert_eq!(prompt_of_record(rec).as_deref(), Some("the subject walks to the door while the sound plays. <d>Hello</d>"));
        assert_eq!(prompt_of_record("not json"), None);
        assert_eq!(prompt_of_record(r#"{"prompt":"  "}"#), None);
    }
}
