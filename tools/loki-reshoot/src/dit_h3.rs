//! MiniMax H3 audio-video DiT (ref2va): 50 single-stream blocks, hidden 5376, 56 heads x 128, int8 ConvRot
//! linears, adaLN-curve time conditioning, bf16 token refiner for the Qwen text states, Sage-style int8/fp8
//! bidirectional attention over the packed [text | refs | audio | video] sequence.
//!
//! Port of ComfyUI `comfy/ldm/minimax/model.py` (MiniMaxH3Model.forward incl. the audio-carry conversion).
//! Also runs FastH3 Omni (FastVideo's 8-step distilled finetune): same blocks, an int8 token refiner, a PDD bank of
//! output heads (see `PddHeads`) and Video Sparse Attention (`crate::vsa`, with its `to_gate_compress` coarse gates).
//! And MiniMax-H3-Image (`MiniMaxH3ImageModel`): the same stack without the audio stream ([text | reference images |
//! target image], one latent frame), with a 6-head PDD bank distilled on the checkpoint's own sigma grid (`pdd_sigmas`
//! in its metadata); see `forward_image`.
//!
//! Per block and forward:
//!   phase 1 (row chunks of `chunk` rows): RMSNorm+adaLN+ConvRot int8 quant -> K|V int8 GEMM -> fused k RMSNorm +
//!            partial rope + H128 rotation + int8 quant (K8, whole sequence) and V -> fp8 (transposed, whole sequence)
//!   phase 2 (query batches of `abatch` rows): Q GEMM + fused norm/rope/rotate/int8 -> ping-pong int8-QK/fp8-PV
//!            attention -> per chunk: quant -> out-proj (gated residual epilogue) -> norm2+adaLN+quant -> fc1 with fused
//!            SwiGLU epilogue -> quant -> fc2 (gated residual epilogue)
//! Resident per run: x (bf16), K8, V8 (+ scales) for the whole sequence plus small scratch; for very long runs the
//! fc1 weights of a few layers are evicted to host memory and streamed per layer.
//!
//! Environment knobs: LOKI_PROFILE=1 (per-kernel GPU time breakdown, synchronizing), LOKI_ATTN=g3|fp16 (alternative
//! attention kernels; fp16 = fp16 V/PV, more accurate audio, ~25% slower attention), LOKI_QK_ROT=0 (disable the q/k
//! Hadamard rotation), LOKI_CHUNK / LOKI_ABATCH (scratch sizes), LOKI_DEBUG_MEM=1.
use crate::cuda::{Arg, Device, Profiler};
use crate::ops::{self, AttnArgs, AttnView, Epi, QuantAct};
use crate::safetensors::SafeTensors;
use crate::tensor::{bf16_bits, DType, Tensor};
use crate::vsa::{self, VsaRun};
use crate::weights::{Loader, QLinear};
use anyhow::{ensure, Context, Result};
use cudarc::driver::PushKernelArg;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const HIDDEN: usize = 5376;
pub const HEADS: usize = 56;
pub const HEAD_DIM: usize = 128;
pub const INNER: usize = HEADS * HEAD_DIM; // 7168
pub const FFN: usize = 14336;
pub const LAYERS: usize = 50;
pub const TEXT_DIM: usize = 5120;
pub const T_DIM: usize = 8;
pub const EPS: f32 = 1e-5;
pub const SHIFT_VIDEO: f32 = 12.0;
pub const SHIFT_AUDIO: f32 = 3.0;
pub const VISUAL_COND_TIMESTEP: f64 = 0.999;
pub const AUDIO_COND_TIMESTEP: f64 = 1.0;
const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const FRAME_RESCALE: f64 = 5.0 / 3.0;
const MOD_ROWS: usize = 12; // 4 timestep classes x 3 modality tags
/// timestep classes: 0 = video/text (t_v), 1 = target audio (t_a), 2 = visual refs, 3 = audio refs
const CLS_V: i32 = 0;
const CLS_A: i32 = 1;
const CLS_REF_V: i32 = 2;
const CLS_REF_A: i32 = 3;
/// modality tags (ComfyUI seg_tag): video 0, text 1, audio 2
const TAG_VIDEO: i32 = 0;
const TAG_AUDIO: i32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefKind {
    Image,
    Audio,
    Video,
    VideoAudio,
}

/// One reference block of the ref2va payload (order = ComfyUI's ref_blocks order).
#[derive(Clone)]
pub struct RefBlock {
    pub kind: RefKind,
    /// video latent frames (1 for images)
    pub latent_t: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    /// audio latent frames (Audio / VideoAudio)
    pub ref_audio_t: usize,
    /// f32 [24, t, h, w] normalized VAE latent (Image / Video / VideoAudio)
    pub video: Option<Tensor>,
    /// f32 [32, 2, rt] (Audio / VideoAudio)
    pub audio: Option<Tensor>,
}

/// A guide (ComfyUI fl2va keyframe / `MiniMaxH3AddGuide`): clean latents anchored at a pixel frame of the target, packed
/// right after the text on the target's own grid and timeline (never denoised). The previous chunk's tail of a long
/// video is one.
pub struct Guide {
    /// pixel frame of the target the guide starts at
    pub frame: usize,
    /// f32 [24, t, latent_h, latent_w] normalized VAE latent on the target canvas (t = 1 or 5k+2)
    pub video: Option<Tensor>,
    /// f32 [32, 2, rt] audio latent starting at the same frame
    pub audio: Option<Tensor>,
    /// where the audio starts relative to `frame`, in audio latent frames (0 in ComfyUI; a long video's carried
    /// soundtrack sits up to a tick off its video frames)
    pub audio_offset: f64,
}

pub struct DitInputs<'a> {
    /// raw Qwen states [L, 5120] (bf16 or f32)
    pub text: &'a Tensor,
    /// per text token: 0 = vision block, 1 = text
    pub text_tags: &'a [u8],
    /// guides (packed before the references, in this order); empty for a plain run
    pub guides: &'a [Guide],
    pub refs: &'a [RefBlock],
    pub latent_t: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    pub audio_t: usize,
    pub seed: u64,
    /// visual condition noise augmentation; None => 0.999 (model default), Some(1.0) => no noise
    pub cond_noise_aug: Option<f32>,
}

struct Block {
    q: QLinear,  // rows [0, 7168) of qkv_proj
    kv: QLinear, // rows [7168, 21504) of qkv_proj
    out: QLinear,
    fc1_scale: Tensor, // fc1 per-row scales (gate/up interleaved); the weight lives in Dit::fc1w (evictable)
    fc2: QLinear,
    norm1: Tensor,
    norm2: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
}

pub struct Dit {
    dev: Arc<Device>,
    pub prof: Profiler,
    st: SafeTensors,
    blocks: Vec<Block>,
    /// fc1 weights [28672, 5376] int8 (gate/up interleaved), per layer on the device or evicted to host memory
    /// when a very long run needs the VRAM (streamed through Run::fc1_stage then)
    fc1w: std::sync::Mutex<Vec<Fc1W>>,
    adaln_w: Tensor, // f16 raw [L, 96768, 8]
    adaln_b: Tensor, // f16 raw [L, 96768]
    fin_adaln_w: Tensor,
    fin_adaln_b: Tensor,
    fin_norm: Tensor,
    vout_w: Tensor,
    vout_b: Tensor,
    /// audio output head (f32 [32, 5376] + bias); None for the image model
    aout: Option<(Tensor, Tensor)>,
    /// FastH3 PDD head bank; vout_*/aout_* then hold the per-step blend
    pdd: Option<PddHeads>,
    /// VSA enabled (gates loaded): steps at sigma <= this run sparse
    vsa_max_sigma: Option<f32>,
    /// VSA coarse-branch gates (to_gate_compress), streamed per layer
    gates: Option<GateStream>,
    vproj_wt: Tensor, // f32 [96, 5376] (transposed)
    vproj_b: Tensor,
    /// audio patch embedding f32 [32, 5376] + bias; None for the image model (no audio stream)
    aproj: Option<(Tensor, Tensor)>,
    t_table: Vec<f32>, // [1025, 8]
    inv_freq: Vec<f32>,
    pub path: PathBuf,
}

/// FastH3 PDD output heads (host f32): `n` stacked heads per stream, block 0 a full head and blocks 1.. offsets from it.
/// A step uses the dt-weighted mean of the heads its sigma interval spans (ComfyUI `FinalLayer.forward` / `_pdd_head`).
struct PddHeads {
    n: usize,
    video_w: Vec<f32>,
    video_b: Vec<f32>,
    audio_w: Vec<f32>,
    audio_b: Vec<f32>,
    /// the decreasing sigma grid (n + 1 points) the heads were distilled on, when the checkpoint declares one
    /// (MiniMax-H3-Image `pdd_sigmas`); else the shifted uniform grid of the video models
    grid: Option<Vec<f64>>,
}

/// Head interval [start, stop) on an explicit decreasing `grid` (n + 1 points) for the step at `sigma` of `sigmas`: the
/// grid points nearest to the step's sigma and to the next one (ComfyUI `FinalLayer.forward`).
pub fn pdd_span_grid(grid: &[f64], sigmas: &[f64], sigma: f64) -> (usize, usize) {
    let n = grid.len() - 1;
    let i = (0..sigmas.len()).min_by(|&a, &b| (sigmas[a] - sigma).abs().total_cmp(&(sigmas[b] - sigma).abs())).unwrap_or(0);
    let next = sigmas[(i + 1).min(sigmas.len() - 1)];
    let at = |s: f64| (0..=n).min_by(|&a, &b| (grid[a] - s).abs().total_cmp(&(grid[b] - s).abs())).unwrap_or(0);
    let start = at(sigma).min(n - 1);
    (start, at(next).max(start + 1))
}

/// Blend weights of heads start..stop on an explicit grid: their dt, normalized.
pub fn pdd_weights_grid(grid: &[f64], start: usize, stop: usize) -> Vec<f64> {
    let dt: Vec<f64> = (start..stop).map(|k| grid[k] - grid[k + 1]).collect();
    let sum: f64 = dt.iter().sum();
    dt.iter().map(|d| d / sum).collect()
}

/// Head interval [start, stop) of an `n`-head PDD bank for the step at `sigma` of the schedule `sigmas`: the step's sigma
/// interval mapped back to the unshifted [1, 0] grid.
pub fn pdd_span(n: usize, sigmas: &[f64], sigma: f64, shift: f64) -> (usize, usize) {
    let i = (0..sigmas.len()).min_by(|&a, &b| (sigmas[a] - sigma).abs().total_cmp(&(sigmas[b] - sigma).abs())).unwrap_or(0);
    let next = sigmas[(i + 1).min(sigmas.len() - 1)];
    let at = |s: f64| ((1.0 - s / (shift + s * (1.0 - shift))) * n as f64).round_ties_even() as usize;
    let start = at(sigma).min(n - 1);
    (start, at(next).max(start + 1))
}

/// Blend weights of heads start..stop: their dt on the `flow_shift`-shifted grid, normalized.
pub fn pdd_weights(n: usize, start: usize, stop: usize, flow_shift: f64) -> Vec<f64> {
    let sig = |k: usize| {
        let g = 1.0 - k as f64 / n as f64;
        1.0 - flow_shift * g / (1.0 + (flow_shift - 1.0) * g)
    };
    let dt: Vec<f64> = (start..stop).map(|k| sig(k + 1) - sig(k)).collect();
    let sum: f64 = dt.iter().sum();
    dt.iter().map(|d| d / sum).collect()
}

/// head0 + sum_j w_j * offset_j over the interval (offset_0 is zero) for one stream: rows x k weight and rows bias.
fn pdd_blend(w: &[f32], b: &[f32], rows: usize, k: usize, start: usize, wts: &[f64]) -> (Vec<f32>, Vec<f32>) {
    let (mut ow, mut ob) = (w[..rows * k].to_vec(), b[..rows].to_vec());
    for (j, &c) in (start..start + wts.len()).zip(wts) {
        if j == 0 {
            continue;
        }
        let c = c as f32;
        for (o, x) in ow.iter_mut().zip(&w[j * rows * k..(j + 1) * rows * k]) {
            *o += c * x;
        }
        for (o, x) in ob.iter_mut().zip(&b[j * rows..(j + 1) * rows]) {
            *o += c * x;
        }
    }
    (ow, ob)
}

/// FastH3's VSA gates (to_gate_compress, int8 7168 x 5376 = 38.5 MB per layer, 1.9 GB in all) stay in pinned host memory
/// and are copied into one of two device slots on a separate stream while the layer's first phase runs, keeping the
/// VRAM for the run (otherwise fc1 layers get evicted and the GEMM chunks halve).
struct GateStream {
    host: usize, // pinned, LAYERS x INNER x HIDDEN int8
    scales: Vec<Tensor>,
    slots: [Tensor; 2],
    copy: Arc<cudarc::driver::CudaStream>,
    ready: [usize; 2], // CUevent
    free: [usize; 2],
}

impl GateStream {
    const BYTES: usize = INNER * HIDDEN;

    fn new(dev: &Arc<Device>, st: &SafeTensors) -> Result<GateStream> {
        use cudarc::driver::sys;
        let mut scales = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let m: serde_json::Value = serde_json::from_slice(st.bytes(&format!("blocks.{i}.attn.to_gate_compress.comfy_quant"))?)?;
            ensure!(m["format"] == "int8_tensorwise" && m["convrot"] == true && m["convrot_groupsize"] == 256, "blocks.{i}.attn.to_gate_compress: unsupported quant format {m}");
            ensure!(st.bytes(&format!("blocks.{i}.attn.to_gate_compress.weight"))?.len() == Self::BYTES, "blocks.{i}.attn.to_gate_compress: unexpected size");
            scales.push(Tensor::from_buf(dev.upload(st.bytes(&format!("blocks.{i}.attn.to_gate_compress.weight_scale"))?)?, DType::F32, &[INNER]));
        }
        let mut host: *mut std::ffi::c_void = std::ptr::null_mut();
        unsafe {
            let r = sys::cuMemHostAlloc(&mut host, LAYERS * Self::BYTES, sys::CU_MEMHOSTALLOC_WRITECOMBINED);
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "allocating {} MB of pinned host memory for the VSA gates: {r:?}", (LAYERS * Self::BYTES) >> 20);
        }
        for i in 0..LAYERS {
            let src = st.bytes(&format!("blocks.{i}.attn.to_gate_compress.weight"))?;
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), (host as *mut u8).add(i * Self::BYTES), Self::BYTES) };
        }
        let mk_event = || -> Result<usize> {
            let mut e: sys::CUevent = std::ptr::null_mut();
            let r = unsafe { sys::cuEventCreate(&mut e, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventCreate: {r:?}");
            Ok(e as usize)
        };
        Ok(GateStream {
            host: host as usize,
            scales,
            slots: [Tensor::new(dev, DType::I8, &[INNER, HIDDEN])?, Tensor::new(dev, DType::I8, &[INNER, HIDDEN])?],
            copy: dev.ctx.new_stream()?,
            ready: [mk_event()?, mk_event()?],
            free: [mk_event()?, mk_event()?],
        })
    }

    /// Queue the copy of layer `li`'s gate into its slot, after the main stream is done with the slot's previous layer.
    fn fetch(&self, li: usize) -> Result<()> {
        use cudarc::driver::sys;
        let s = li % 2;
        let cs = self.copy.cu_stream();
        unsafe {
            let r = sys::cuStreamWaitEvent(cs, self.free[s] as sys::CUevent, 0);
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent: {r:?}");
            let r = sys::cuMemcpyHtoDAsync_v2(self.slots[s].ptr, (self.host as *const u8).add(li * Self::BYTES) as *const _, Self::BYTES, cs);
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyHtoDAsync: {r:?}");
            let r = sys::cuEventRecord(self.ready[s] as sys::CUevent, cs);
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventRecord: {r:?}");
        }
        Ok(())
    }

    /// Make the main stream wait for layer `li`'s gate and return it as a linear.
    fn acquire(&self, li: usize) -> Result<QLinear> {
        use cudarc::driver::sys;
        let s = li % 2;
        let r = unsafe { sys::cuStreamWaitEvent(std::ptr::null_mut(), self.ready[s] as sys::CUevent, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent: {r:?}");
        Ok(QLinear { w: self.slots[s].clone(), scale: self.scales[li].clone(), n: INNER, k: HIDDEN })
    }

    /// The main stream's last use of layer `li`'s slot has been queued.
    fn release(&self, li: usize) -> Result<()> {
        use cudarc::driver::sys;
        let r = unsafe { sys::cuEventRecord(self.free[li % 2] as sys::CUevent, std::ptr::null_mut()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventRecord: {r:?}");
        Ok(())
    }
}

impl Drop for GateStream {
    fn drop(&mut self) {
        use cudarc::driver::sys;
        unsafe {
            let _ = self.copy.synchronize();
            for e in self.ready.iter().chain(&self.free) {
                sys::cuEventDestroy_v2(*e as sys::CUevent);
            }
            sys::cuMemFreeHost(self.host as *mut std::ffi::c_void);
        }
    }
}

enum Fc1W {
    Dev(Tensor),
    Host(Vec<u8>),
}
const FC1_BYTES: usize = 2 * FFN * HIDDEN;

/// A block linear as int8 ConvRot weight bytes [n, k] + per-row f32 scale bytes [n]: as stored, or quantized here from a
/// float (bf16/fp16) weight. Finetunes are published either way, and some int8 builds keep their first and last blocks
/// in bf16 ("HQ" edges). Those are quantized like the rest, since the engine's block GEMMs are int8 only.
fn int8_linear<'a>(st: &'a SafeTensors, prefix: &str, n: usize, k: usize) -> Result<(std::borrow::Cow<'a, [u8]>, std::borrow::Cow<'a, [u8]>)> {
    use std::borrow::Cow;
    let name = format!("{prefix}.weight");
    let info = st.info(&name)?;
    ensure!(info.shape.iter().product::<usize>() == n * k, "{name}: shape {:?}, expected [{n}, {k}]", info.shape);
    match info.dtype.as_str() {
        "I8" => {
            let m: serde_json::Value = serde_json::from_slice(st.bytes(&format!("{prefix}.comfy_quant"))?)?;
            ensure!(m["format"] == "int8_tensorwise" && m["convrot"] == true && m["convrot_groupsize"] == 256, "{prefix}: unsupported quant format {m}");
            let scale = st.bytes(&format!("{prefix}.weight_scale"))?;
            ensure!(scale.len() == n * 4, "{prefix}.weight_scale: {} bytes, expected {}", scale.len(), n * 4);
            Ok((Cow::Borrowed(st.bytes(&name)?), Cow::Borrowed(scale)))
        }
        "BF16" | "F16" => {
            let (w, s) = quantize_convrot(st.bytes(&name)?, info.dtype == "BF16", n, k);
            Ok((Cow::Owned(w), Cow::Owned(s)))
        }
        other => anyhow::bail!("{name}: unsupported dtype {other}"),
    }
}

/// `int8_linear` with the LoRA parts of `prefix.weight` added: dequantized on the GPU, patched, quantized again.
fn int8_linear_merged<'a>(dev: &Device, st: &'a SafeTensors, prefix: &str, n: usize, k: usize, lora: Option<&crate::lora_merge::Merges>) -> Result<(std::borrow::Cow<'a, [u8]>, std::borrow::Cow<'a, [u8]>)> {
    let (wb, sb) = int8_linear(st, prefix, n, k)?;
    let wname = format!("{prefix}.weight");
    let Some(m) = lora.filter(|m| m.targets(&wname)) else { return Ok((wb, sb)) };
    let q = QLinear { w: Tensor::from_buf(dev.upload(&wb[..])?, DType::I8, &[n, k]), scale: Tensor::from_buf(dev.upload(&sb[..])?, DType::F32, &[n]), n, k };
    let w = crate::weights::dequantize(dev, &q)?;
    drop(q);
    crate::weights::merge_bf16(dev, m, &wname, &w)?;
    let bits: Vec<u8> = dev.dtoh_at::<u8>(w.ptr, n * k * 2)?;
    let (qw, qs) = quantize_convrot(&bits, true, n, k);
    Ok((std::borrow::Cow::Owned(qw), std::borrow::Cow::Owned(qs)))
}

/// Float rows [n, k] (bf16 or fp16 bytes) -> int8 ConvRot: each 256-group rotated by the normalized Hadamard matrix
/// (the activations' rotation in `hadamard_quant_row`, so the int8 GEMM sees (xH)(WH)^T = xW^T), then per-row absmax.
fn quantize_convrot(src: &[u8], bf16: bool, n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let (mut w, mut s) = (vec![0u8; n * k], vec![0u8; n * 4]);
    let threads = std::thread::available_parallelism().map(|t| t.get()).unwrap_or(4).min(16);
    let rows = n.div_ceil(threads);
    std::thread::scope(|sc| {
        for ((src, w), s) in src.chunks(rows * k * 2).zip(w.chunks_mut(rows * k)).zip(s.chunks_mut(rows * 4)) {
            sc.spawn(move || {
                let mut row = vec![0f32; k];
                for ((r, q), sc) in src.chunks_exact(k * 2).zip(w.chunks_exact_mut(k)).zip(s.chunks_exact_mut(4)) {
                    for (v, b) in row.iter_mut().zip(r.chunks_exact(2)) {
                        let bits = u16::from_le_bytes([b[0], b[1]]);
                        *v = if bf16 { half::bf16::from_bits(bits).to_f32() } else { half::f16::from_bits(bits).to_f32() };
                    }
                    for g in row.chunks_exact_mut(256) {
                        let mut st = 1;
                        while st < 256 {
                            for j in 0..64 {
                                let base = (j / st) * st * 4 + j % st;
                                let (x0, x1, x2, x3) = (g[base], g[base + st], g[base + 2 * st], g[base + 3 * st]);
                                g[base] = x0 + x1 + x2 - x3;
                                g[base + st] = x0 + x1 - x2 + x3;
                                g[base + 2 * st] = x0 - x1 + x2 + x3;
                                g[base + 3 * st] = -x0 + x1 + x2 + x3;
                            }
                            st <<= 2;
                        }
                    }
                    let amax = row.iter().fold(0f32, |a, v| a.max(v.abs())) * 0.0625;
                    let scale = amax / 127.0;
                    let inv = if scale > 0.0 { 0.0625 / scale } else { 0.0 };
                    for (o, v) in q.iter_mut().zip(&row) {
                        *o = ((v * inv).round_ties_even().clamp(-128.0, 127.0) as i8) as u8;
                    }
                    sc.copy_from_slice(&(if scale > 0.0 { scale } else { f32::MIN_POSITIVE }).to_le_bytes());
                }
            });
        }
    });
    (w, s)
}

/// A small float tensor's bytes as fp16 (what the adaLN kernels read): as stored, or converted from bf16/f32.
fn f16_bytes<'a>(st: &'a SafeTensors, name: &str) -> Result<std::borrow::Cow<'a, [u8]>> {
    if st.info(name)?.dtype == "F16" {
        return Ok(std::borrow::Cow::Borrowed(st.bytes(name)?));
    }
    Ok(std::borrow::Cow::Owned(st.f32s(name)?.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect()))
}

/// Prepared per-run state (layout, tables, refined text, buffers).
pub struct Run {
    pub seq: usize,
    pub s_pad: usize,
    pub text_len: usize,
    /// rows before the target audio (text + references)
    pub prefix: usize,
    pub a0: usize,
    pub audio_t: usize,
    pub v0: usize,
    pub lt: usize,
    pub lh: usize,
    pub lw: usize,
    pub chunk: usize,
    /// attention query batch rows (multiple of chunk)
    pub abatch: usize,
    prefix_x: Tensor,
    modrow: Tensor, // i32 [S]
    rope: Tensor,   // bf16 [S, 48, 2]
    x: Tensor,
    /// per attention batch: Q int8 [A, H, 128] + scales [A, H], attention output bf16 [A, 7168]
    q8: Tensor,
    sq: Tensor,
    attn_out: Tensor,
    /// whole sequence: K int8 [S_pad, H, 128] + scales, V fp16 [S_pad, H, 128] + per-64-key scales [S_pad/64, H]
    k8: Tensor,
    sk: Tensor,
    vbuf: Tensor,
    sv: Tensor,
    mean_k: Tensor,
    mean_v: Tensor,
    big: Tensor,
    xq: Tensor,
    xs: Tensor,
    modtab: Tensor,
    fmod: Tensor,
    /// staging buffer for evicted fc1 weights (only when some layers are evicted)
    fc1_stage: Option<Tensor>,
    /// debug: copy x to the host after these blocks (index, data)
    pub snap_layers: Vec<usize>,
    pub snapshots: Vec<(usize, Vec<f32>)>,
    /// the sampler's sigma schedule (needed by PDD heads to know each step's interval)
    pub sigmas: Vec<f64>,
    /// target video rows (lt x lh/2 x lw/2)
    pub n_video: usize,
    /// VSA tiling + scratch: x rows are then in tile order (video rows through `vmap`, pad rows zero)
    pub vsa: Option<VsaRun>,
    /// PDD head interval currently blended into the output heads
    head_span: Option<(usize, usize)>,
}

impl Run {
    /// Refined text states + embedded references (rows [0, prefix)) as f32 (debug).
    pub fn prefix_states(&self, dev: &Device) -> Result<Vec<f32>> {
        self.prefix_x.to_f32_vec(dev)
    }
    pub fn x_states(&self, dev: &Device) -> Result<Vec<f32>> {
        self.x.to_f32_vec(dev)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TEmbRaw {
    v: [[f32; 8]; 4],
}
unsafe impl cudarc::driver::DeviceRepr for TEmbRaw {}

#[repr(C)]
#[derive(Clone, Copy)]
struct EpiRaw {
    bias: u64,
    mode: i32,
    _p: i32,
    res: u64,
    gate: u64,
    modrow: u64,
    gstride: i64,
}
unsafe impl cudarc::driver::DeviceRepr for EpiRaw {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnRaw {
    q: u64,
    sq: u64,
    k: u64,
    sk: u64,
    v: u64,
    sv: u64,
    mv: u64,
    o: u64,
    o_ts: i64,
    nq: i32,
    nk: i32,
    h: i32,
    scale_log2: f32,
}
unsafe impl cudarc::driver::DeviceRepr for AttnRaw {}

/// Hadamard-rotate q/k heads before the int8 attention quantization (LOKI_QK_ROT=0 disables)
fn qk_rotate() -> bool {
    std::env::var("LOKI_QK_ROT").map(|v| v != "0").unwrap_or(true)
}
/// PV precision of the attention kernel: fp8 V (default; half the L2->SM traffic, which bounds this kernel)
/// or fp16 V (LOKI_ATTN=fp16).
fn attn_fp16() -> bool {
    std::env::var("LOKI_ATTN").map(|v| v == "fp16").unwrap_or(false)
}
const ATTN_V4_SMEM: u32 = (128 * 128 + 3 * (64 * 144 + 64 * 272 + 64 * 4)) as u32;
const ATTN_V6_SMEM: u32 = (256 * 128 + 3 * (64 * 144 + 128 * 80 + 64 * 4)) as u32;
const ATTN_V5G3_SMEM: u32 = (192 * 128 + 3 * (64 * 144 + 128 * 80 + 64 * 4)) as u32;
/// (kernel, dynamic smem, queries per block, threads per block)
/// default: k_h3_attn_v6 (fp8 PV, 32 query rows per warp, 256 per block); LOKI_ATTN=g3: k_h3_attn_v5g3 (3 warp groups of
/// 16-row warps); LOKI_ATTN=fp16: k_h3_attn_v4 (fp16 V/PV: more accurate PV, ~25% slower)
fn attn_kernel() -> (&'static str, u32, usize, u32) {
    if attn_fp16() {
        ("k_h3_attn_v4", ATTN_V4_SMEM, 128, 256)
    } else if std::env::var("LOKI_ATTN").map(|v| v == "g3").unwrap_or(false) {
        ("k_h3_attn_v5g3", ATTN_V5G3_SMEM, 192, 384)
    } else {
        ("k_h3_attn_v6", ATTN_V6_SMEM, 256, 256)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Attn8Raw {
    q: u64,
    sq: u64,
    k: u64,
    sk: u64,
    vt: u64,
    s_pad: i64,
    sv: u64,
    mv: u64,
    o: u64,
    o_ts: i64,
    nq: i32,
    nk: i32,
    h: i32,
    scale_log2: f32,
}
unsafe impl cudarc::driver::DeviceRepr for Attn8Raw {}

/// Attention launch: q8/sq for nq queries, K8/sk, V (fp16 [nk_pad][H][128] or fp8 [H][128][nk_pad]) + per-256-key
/// scales, mean_v; out bf16 [nq, 7168].
#[allow(clippy::too_many_arguments)]
fn launch_attention(dev: &Device, q: u64, sq: u64, nq: usize, k: u64, sk: u64, v: u64, s_pad: usize, sv: u64, mv: u64, nk: usize, out: u64) -> Result<()> {
    let scale_log2 = (1.0 / (HEAD_DIM as f32).sqrt()) * std::f32::consts::LOG2_E;
    let (name, smem, bq, threads) = attn_kernel();
    let f = dev.func(name)?;
    let cfg = cudarc::driver::LaunchConfig { grid_dim: (((nq + bq - 1) / bq) as u32, HEADS as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: smem };
    let mut b = dev.stream.launch_builder(&f);
    let p16 = AttnRaw { q, sq, k, sk, v, sv, mv, o: out, o_ts: INNER as i64, nq: nq as i32, nk: nk as i32, h: HEADS as i32, scale_log2 };
    let p8 = Attn8Raw { q, sq, k, sk, vt: v, s_pad: s_pad as i64, sv, mv, o: out, o_ts: INNER as i64, nq: nq as i32, nk: nk as i32, h: HEADS as i32, scale_log2 };
    if attn_fp16() {
        b.arg(&p16);
    } else {
        b.arg(&p8);
    }
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// Stand-alone attention micro-benchmark on random data (no weights): seconds per call for `nq` queries
/// against `nk` keys (56 heads).
pub fn attention_bench(dev: &Device, nq: usize, nk: usize, iters: usize) -> Result<f64> {
    let (name, smem, _, _) = attn_kernel();
    dev.set_max_smem(name, smem)?;
    let nk_pad = (nk + 255) / 256 * 256;
    let mut seed = 12345u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let q8: Vec<i8> = (0..nq * INNER).map(|_| (rnd() % 255) as i32 as i8).collect();
    let k8: Vec<i8> = (0..nk_pad * INNER).map(|_| (rnd() % 255) as i32 as i8).collect();
    let q8 = Tensor::from_i8(dev, &q8, &[nq * INNER])?;
    let k8 = Tensor::from_i8(dev, &k8, &[nk_pad * INNER])?;
    let v = if attn_fp16() {
        let v16: Vec<u16> = (0..nk_pad * INNER).map(|_| half::f16::from_f32((rnd() % 1000) as f32 / 10.0 - 50.0).to_bits()).collect();
        Tensor::from_bf16(dev, &v16, &[nk_pad * INNER])?
    } else {
        let v8: Vec<i8> = (0..nk_pad * INNER).map(|_| ((rnd() % 100) as i32 + 0x20) as i8).collect();
        Tensor::from_i8(dev, &v8, &[nk_pad * INNER])?
    };
    let sq = Tensor::from_f32(dev, &vec![0.002f32; nq * HEADS], &[nq * HEADS])?;
    let sk = Tensor::from_f32(dev, &vec![0.002f32; nk_pad * HEADS], &[nk_pad * HEADS])?;
    let sv = Tensor::from_f32(dev, &vec![0.5f32; nk_pad / 256 * HEADS], &[nk_pad / 256 * HEADS])?;
    let mv = Tensor::zeros(dev, DType::F32, &[INNER])?;
    let out = Tensor::new(dev, DType::BF16, &[nq, INNER])?;
    launch_attention(dev, q8.ptr, sq.ptr, nq, k8.ptr, sk.ptr, v.ptr, nk_pad, sv.ptr, mv.ptr, nk, out.ptr)?;
    dev.sync()?;
    let t = std::time::Instant::now();
    for _ in 0..iters {
        launch_attention(dev, q8.ptr, sq.ptr, nq, k8.ptr, sk.ptr, v.ptr, nk_pad, sv.ptr, mv.ptr, nk, out.ptr)?;
    }
    dev.sync()?;
    let o = out.to_f32_vec(dev)?;
    if !o.iter().all(|x| x.is_finite()) {
        crate::info!("warning: attention bench produced non-finite output");
    }
    Ok(t.elapsed().as_secs_f64() / iters as f64)
}

/// Stand-alone int8 GEMM micro-benchmark (random data): seconds per call of [m,k] x [n,k]^T with epilogue `mode`.
pub fn gemm_bench(dev: &Arc<Device>, m: usize, n: usize, k: usize, mode: i32, iters: usize) -> Result<f64> {
    ops::gemm_init(dev)?;
    dev.set_max_smem("k_h3_gemm_i8", ops::GEMM_SMEM)?;
    dev.set_max_smem("k_h3_gemm_i8_w", ops::GEMM_SMEM_W)?;
    let mut seed = 777u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let av: Vec<i8> = (0..m * k).map(|_| (rnd() >> 8) as u8 as i8).collect();
    let wv: Vec<i8> = (0..n * k).map(|_| (rnd() >> 8) as u8 as i8).collect();
    let a = Tensor::from_i8(dev, &av, &[m, k])?;
    let w = QLinear { w: Tensor::from_i8(dev, &wv, &[n, k])?, scale: Tensor::zeros(dev, DType::F32, &[n])?, n, k };
    let sa = Tensor::zeros(dev, DType::F32, &[m])?;
    let out = Tensor::zeros(dev, DType::BF16, &[m, n])?;
    let gate = Tensor::zeros(dev, DType::F32, &[12 * 6 * HIDDEN.max(n)])?;
    let mr = Tensor::zeros(dev, DType::F32, &[m])?;
    let run = |_: ()| -> Result<()> {
        Dit::gemm_raw(dev, a.ptr, sa.ptr, m, &w, mode, out.ptr, gate.ptr, mr.ptr, out.ptr)
    };
    run(())?;
    dev.sync()?;
    let t = std::time::Instant::now();
    for _ in 0..iters {
        run(())?;
    }
    dev.sync()?;
    Ok(t.elapsed().as_secs_f64() / iters as f64)
}

/// Hand the CUDA default memory pool's cached free blocks back to the driver (the engine keeps freed memory in
/// the pool; after the refiner weights are dropped this makes ~1.5 GB visible to the scratch sizing again).
fn trim_mem_pool(dev: &Device) -> Result<()> {
    use cudarc::driver::sys;
    dev.sync()?;
    unsafe {
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        let mut d: sys::CUdevice = 0;
        if sys::cuCtxGetDevice(&mut d) == sys::CUresult::CUDA_SUCCESS && sys::cuDeviceGetDefaultMemPool(&mut pool, d) == sys::CUresult::CUDA_SUCCESS {
            let _ = sys::cuMemPoolTrimTo(pool, 0);
        }
    }
    Ok(())
}

fn view(t: &Tensor, off_bytes: usize, dtype: DType, shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    assert!(off_bytes + n * dtype.size() <= t.buf.len, "view out of range");
    Tensor { buf: t.buf.clone(), ptr: t.buf.ptr() + off_bytes as u64, dtype, shape: shape.to_vec() }
}

fn time_shift_sigma(sigma: f32, from: f32, to: f32) -> f32 {
    let base = sigma / (from + sigma * (1.0 - from));
    to * base / (1.0 + (to - 1.0) * base)
}

/// ComfyUI _axis_from_sqrt_area
fn axis_from_sqrt_area(dim: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let n = dim / 2;
    (0..n).map(|i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) / 2.0) * 32.0).collect()
}
/// (h, w) coordinates of one latent frame's 2x2 patch rows, and the w axis
fn frame_grid(h: usize, w: usize) -> (Vec<[f64; 2]>, Vec<f64>) {
    let area = ((h * w) as f64).sqrt();
    let ha = axis_from_sqrt_area(h, area);
    let wa = axis_from_sqrt_area(w, area);
    let mut g = Vec::with_capacity(ha.len() * wa.len());
    for &y in &ha {
        for &x in &wa {
            g.push([y, x]);
        }
    }
    (g, wa)
}
fn video_t_spans(n: usize) -> Vec<f64> {
    (0..n).map(|k| FRAME_RESCALE * FRAME_PER_TOKEN[k % 5]).collect()
}
fn video_t_grid(n: usize, origin: f64) -> Vec<f64> {
    let spans = video_t_spans(n);
    let mut out = Vec::with_capacity(n);
    let mut c = 0.0f64;
    for k in 0..n {
        out.push(origin + c);
        c += spans[k];
    }
    out
}
fn span_sum(n: usize) -> f64 {
    video_t_spans(n).iter().fold(0.0, |a, b| a + b)
}
fn audio_grid(pos: &mut Vec<[f64; 3]>, cursor: f64, t: usize, w_low: f64, w_high: f64) {
    for ch in 0..2 {
        for i in 0..t {
            pos.push([cursor + i as f64, 0.0, if ch == 0 { w_low } else { w_high }]);
        }
    }
}
fn video_grid(pos: &mut Vec<[f64; 3]>, vt: usize, frame: &[[f64; 2]], cursor: f64) {
    for t in video_t_grid(vt, cursor) {
        for f in frame {
            pos.push([t, f[0], f[1]]);
        }
    }
}

impl Dit {
    pub fn load(dev: Arc<Device>, path: &Path) -> Result<Dit> {
        Dit::load_opts(dev, path, None)
    }

    /// `vsa`: run Video Sparse Attention at steps with sigma <= this (needs a FastH3 model, which ships the gates; other
    /// models ignore it).
    pub fn load_opts(dev: Arc<Device>, path: &Path, vsa: Option<f32>) -> Result<Dit> {
        Dit::load_merged(dev, path, vsa, None)
    }

    /// `lora`: LoRAs merged into the block linears as they load (int8 ConvRot weights are dequantized, patched and
    /// quantized again with the same rotation; see lora_merge.rs).
    pub fn load_merged(dev: Arc<Device>, path: &Path, vsa: Option<f32>, lora: Option<&crate::lora_merge::Merges>) -> Result<Dit> {
        let st = SafeTensors::open(path)?;
        let vsa = vsa.filter(|_| st.has("blocks.0.attn.to_gate_compress.weight"));
        if vsa.is_some() && attn_kernel().0 != "k_h3_attn_v6" {
            crate::info!("  dit: VSA needs the default attention kernel; LOKI_ATTN is set, running dense");
        }
        let vsa = vsa.filter(|_| attn_kernel().0 == "k_h3_attn_v6");
        let t0 = std::time::Instant::now();
        ops::gemm_init(&dev)?;
        ops::attn_init(&dev)?;
        ops::sage_init(&dev)?;
        dev.set_max_smem("k_h3_gemm_i8", ops::GEMM_SMEM)?;
        dev.set_max_smem("k_h3_gemm_i8_w", ops::GEMM_SMEM_W)?;
            dev.set_max_smem("k_h3_norm_mod_quant", (HIDDEN * 4) as u32)?;
        let (an, asm, _, _) = attn_kernel();
        dev.set_max_smem(an, asm)?;
        if vsa.is_some() {
            dev.set_max_smem("k_h3_attn_v6_sparse", ATTN_V6_SMEM)?;
            dev.set_max_smem("k_vsa_select", 88 * 1024)?;
        }
        dev.set_max_smem("k_h3_quant_v8", 64 * 129 * 4)?;
        // All block weights live in one exact-size allocation (the stream-ordered pool otherwise over-reserves
        // ~1.7 GB while growing, which matters at ~110k tokens).
        let mut fc1_list: Vec<Fc1W> = Vec::with_capacity(LAYERS);
        let (blocks, adaln_w, adaln_b, uploaded) = {
            let no = 18 * HIDDEN;
            let names = |i: usize| -> Vec<(String, usize)> {
                let p = format!("blocks.{i}");
                vec![
                    (format!("{p}.norm1.weight"), HIDDEN * 2),
                    (format!("{p}.norm2.weight"), HIDDEN * 2),
                    (format!("{p}.attn.q_norm.weight"), HEAD_DIM * 2),
                    (format!("{p}.attn.k_norm.weight"), HEAD_DIM * 2),
                ]
            };
            let align = |x: usize| (x + 255) / 256 * 256;
            // block linears (int8 + per-row scale; fc1's int8 weight lives outside the arena, see Fc1W)
            let linears = [("attn.qkv_proj", 3 * INNER, HIDDEN), ("attn.out_proj", HIDDEN, INNER), ("mlp.fc1", 2 * FFN, HIDDEN), ("mlp.fc2", HIDDEN, FFN)];
            let mut total = align(LAYERS * no * T_DIM * 2) + align(LAYERS * no * 2);
            let mut float_blocks = Vec::new();
            for i in 0..LAYERS {
                for (name, bytes) in names(i) {
                    let have = st.bytes(&name)?.len();
                    ensure!(have == bytes, "{name}: {have} bytes, expected {bytes}");
                    total += align(bytes);
                }
                for (q, n, k) in linears {
                    let (name, info) = (format!("blocks.{i}.{q}.weight"), st.info(&format!("blocks.{i}.{q}.weight"))?);
                    ensure!(info.shape.iter().product::<usize>() == n * k, "{name}: shape {:?}, expected [{n}, {k}]", info.shape);
                    match info.dtype.as_str() {
                        "I8" => {
                            let m: serde_json::Value = serde_json::from_slice(st.bytes(&format!("blocks.{i}.{q}.comfy_quant"))?)?;
                            ensure!(m["format"] == "int8_tensorwise" && m["convrot"] == true && m["convrot_groupsize"] == 256, "blocks.{i}.{q}: unsupported quant format {m}");
                        }
                        "BF16" | "F16" => {
                            if !float_blocks.contains(&i) {
                                float_blocks.push(i);
                            }
                        }
                        other => anyhow::bail!("{name}: unsupported dtype {other}"),
                    }
                    total += align(n * 4) + if q == "mlp.fc1" { 0 } else { align(n * k) };
                }
                if vsa.is_some() {
                    let m: serde_json::Value = serde_json::from_slice(st.bytes(&format!("blocks.{i}.attn.to_gate_compress.comfy_quant"))?)?;
                    ensure!(m["format"] == "int8_tensorwise" && m["convrot"] == true && m["convrot_groupsize"] == 256, "blocks.{i}.attn.to_gate_compress: unsupported quant format {m}");
                }
            }
            if !float_blocks.is_empty() {
                crate::info!("  dit: blocks {float_blocks:?} are stored in bf16/fp16; quantizing them to int8 ConvRot as they load");
            }
            let arena = Arc::new(dev.alloc(total)?);
            let mut off = 0usize;
            let mut uploaded = 0usize;
            let mut take = |dtype: DType, shape: &[usize], data: Option<&[u8]>| -> Result<Tensor> {
                let n: usize = shape.iter().product::<usize>() * dtype.size();
                let t = Tensor { buf: arena.clone(), ptr: arena.ptr() + off as u64, dtype, shape: shape.to_vec() };
                if let Some(d) = data {
                    ensure!(d.len() == n, "arena upload size mismatch");
                    dev.htod_at(t.ptr, d)?;
                    uploaded += d.len();
                }
                off += align(n);
                Ok(t)
            };
            let adaln_w = take(DType::U8, &[LAYERS * no * T_DIM * 2], None)?;
            let adaln_b = take(DType::U8, &[LAYERS * no * 2], None)?;
            let mut blocks = Vec::with_capacity(LAYERS);
            let mut adaln_bytes = 0usize;
            for i in 0..LAYERS {
                let p = format!("blocks.{i}");
                let qlin = |take: &mut dyn FnMut(DType, &[usize], Option<&[u8]>) -> Result<Tensor>, q: &str, n: usize, k: usize| -> Result<QLinear> {
                    let (wb, sb) = int8_linear_merged(&dev, &st, &format!("{p}.{q}"), n, k, lora)?;
                    let w = take(DType::I8, &[n, k], Some(&wb))?;
                    let scale = take(DType::F32, &[n], Some(&sb))?;
                    Ok(QLinear { w, scale, n, k })
                };
                let qkv = qlin(&mut take, "attn.qkv_proj", 3 * INNER, HIDDEN)?;
                let out = qlin(&mut take, "attn.out_proj", HIDDEN, INNER)?;
                // fc1: [gate | up] rows interleaved (gate_j, up_j) on the host for the fused SwiGLU epilogue
                let (fc1_scale, fc1_w) = {
                    let (n, k) = (2 * FFN, HIDDEN);
                    let (wb, sb) = int8_linear_merged(&dev, &st, &format!("{p}.mlp.fc1"), n, k, lora)?;
                    let mut wi = vec![0u8; n * k];
                    let mut si = vec![0u8; n * 4];
                    for r in 0..n {
                        let src = if r % 2 == 0 { r / 2 } else { FFN + r / 2 };
                        wi[r * k..(r + 1) * k].copy_from_slice(&wb[src * k..(src + 1) * k]);
                        si[r * 4..(r + 1) * 4].copy_from_slice(&sb[src * 4..(src + 1) * 4]);
                    }
                    let w = Tensor::new(&dev, DType::I8, &[n, k])?;
                    dev.htod_at(w.ptr, &wi)?;
                    let scale = take(DType::F32, &[n], Some(&si))?;
                    (scale, w)
                };
                fc1_list.push(Fc1W::Dev(fc1_w));
                let fc2 = qlin(&mut take, "mlp.fc2", HIDDEN, FFN)?;
                let norm1 = take(DType::BF16, &[HIDDEN], Some(st.bytes(&format!("{p}.norm1.weight"))?))?;
                let norm2 = take(DType::BF16, &[HIDDEN], Some(st.bytes(&format!("{p}.norm2.weight"))?))?;
                let q_norm = take(DType::BF16, &[HEAD_DIM], Some(st.bytes(&format!("{p}.attn.q_norm.weight"))?))?;
                let k_norm = take(DType::BF16, &[HEAD_DIM], Some(st.bytes(&format!("{p}.attn.k_norm.weight"))?))?;
                let sub = |r0: usize, n: usize| QLinear {
                    w: Tensor { buf: qkv.w.buf.clone(), ptr: qkv.w.ptr + (r0 * HIDDEN) as u64, dtype: DType::I8, shape: vec![n, HIDDEN] },
                    scale: Tensor { buf: qkv.scale.buf.clone(), ptr: qkv.scale.ptr + (r0 * 4) as u64, dtype: DType::F32, shape: vec![n] },
                    n,
                    k: HIDDEN,
                };
                blocks.push(Block { q: sub(0, INNER), kv: sub(INNER, 2 * INNER), out, fc1_scale, fc2, norm1, norm2, q_norm, k_norm });
                // adaLN tables: fp16 as H3 ships them (some finetunes store bf16: converted)
                let wi = st.info(&format!("{p}.adaln_proj.linear.weight"))?;
                ensure!(wi.shape == vec![no, T_DIM], "unexpected adaln weight {:?} {:?}", wi.dtype, wi.shape);
                let wb = f16_bytes(&st, &format!("{p}.adaln_proj.linear.weight"))?;
                dev.htod_at(adaln_w.ptr + (i * no * T_DIM * 2) as u64, &wb)?;
                let bb = f16_bytes(&st, &format!("{p}.adaln_proj.linear.bias"))?;
                ensure!(bb.len() == no * 2, "unexpected adaln bias size");
                dev.htod_at(adaln_b.ptr + (i * no * 2) as u64, &bb)?;
                adaln_bytes += wb.len() + bb.len();
            }
            drop(take);
            (blocks, adaln_w, adaln_b, uploaded + adaln_bytes + LAYERS * FC1_BYTES)
        };
        let mut l = Loader::new(&st, dev.clone());
        let (fw, fb) = (f16_bytes(&st, "final_layer.adaln_proj.linear.weight")?, f16_bytes(&st, "final_layer.adaln_proj.linear.bias")?);
        ensure!(fw.len() == 2 * HIDDEN * T_DIM * 2 && fb.len() == 2 * HIDDEN * 2, "unexpected final adaln size");
        let fin_adaln_w = Tensor::from_buf(dev.upload(&fw[..])?, DType::U8, &[2 * HIDDEN * T_DIM * 2]);
        let fin_adaln_b = Tensor::from_buf(dev.upload(&fb[..])?, DType::U8, &[2 * HIDDEN * 2]);
        let fin_norm = l.bf16("final_layer.norm.weight")?;
        let heads = st.info("final_layer.video_out.weight")?.shape[0];
        ensure!(heads % 96 == 0, "unexpected final_layer.video_out rows {heads}");
        // the image model has no audio stream
        let audio = st.has("audio_patch_proj.weight");
        // a checkpoint's own PDD grid (MiniMax-H3-Image: {"transformer": {"pdd_steps", "pdd_sigmas"}} in the metadata)
        let grid: Option<Vec<f64>> = st
            .metadata
            .get("config")
            .and_then(|c| serde_json::from_str::<serde_json::Value>(c).ok())
            .and_then(|c| c["transformer"]["pdd_sigmas"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).collect()));
        let (vout_w, vout_b, aout, pdd) = if heads == 96 {
            let aout = if audio { Some((l.f32("final_layer.audio_out.weight")?, l.f32("final_layer.audio_out.bias")?)) } else { None };
            (l.f32("final_layer.video_out.weight")?, l.f32("final_layer.video_out.bias")?, aout, None)
        } else {
            let (audio_w, audio_b) = if audio { (st.f32s("final_layer.audio_out.weight")?, st.f32s("final_layer.audio_out.bias")?) } else { (Vec::new(), Vec::new()) };
            let p = PddHeads { n: heads / 96, video_w: st.f32s("final_layer.video_out.weight")?, video_b: st.f32s("final_layer.video_out.bias")?, audio_w, audio_b, grid };
            ensure!(!audio || (p.audio_w.len() == p.n * 32 * HIDDEN && p.audio_b.len() == p.n * 32), "PDD audio heads do not match the video heads");
            if let Some(g) = &p.grid {
                ensure!(g.len() == p.n + 1 && g.windows(2).all(|w| w[0] > w[1]), "pdd_sigmas: expected {} decreasing values, got {g:?}", p.n + 1);
            }
            crate::info!("  dit: PDD output heads x{}{}", p.n, if p.grid.is_some() { " (own sigma grid)" } else { "" });
            let aout = if audio { Some((Tensor::new(&dev, DType::F32, &[32, HIDDEN])?, Tensor::new(&dev, DType::F32, &[32])?)) } else { None };
            (Tensor::new(&dev, DType::F32, &[96, HIDDEN])?, Tensor::new(&dev, DType::F32, &[96])?, aout, Some(p))
        };
        let transpose = |name: &str, k: usize| -> Result<Tensor> {
            let w = st.f32s(name)?; // [N, k]
            let n = w.len() / k;
            let mut t = vec![0f32; w.len()];
            for i in 0..n {
                for j in 0..k {
                    t[j * n + i] = w[i * k + j];
                }
            }
            Tensor::from_f32(&dev, &t, &[k, n])
        };
        let vproj_wt = transpose("video_patch_proj.weight", 96)?;
        let vproj_b = l.f32("video_patch_proj.bias")?;
        let aproj = if audio { Some((transpose("audio_patch_proj.weight", 32)?, l.f32("audio_patch_proj.bias")?)) } else { None };
        let t_table = st.f32s("adaln_t_table")?;
        ensure!(t_table.len() == 1025 * T_DIM, "unexpected adaln_t_table size");
        let inv_freq = st.f32s("rope.inv_freq")?;
        ensure!(inv_freq.len() == 16);
        trim_mem_pool(&dev)?;
        let gates = match vsa {
            Some(_) => Some(GateStream::new(&dev, &st).context("loading the VSA gates")?),
            None => None,
        };
        if vsa.is_some() {
            crate::info!("  dit: video sparse attention (VSA, {:.0}% of key tiles)", vsa::KEEP * 100.0);
        }
        crate::info!("  dit: {:.2} GB uploaded in {:.1}s, {} MB free", (uploaded + l.uploaded) as f64 / 1e9, t0.elapsed().as_secs_f64(), dev.free_mem()? >> 20);
        if let Some(m) = lora {
            crate::lora_merge::warn_unapplied(m, "");
        }
        Ok(Dit {
            dev,
            prof: Profiler::new(),
            st,
            blocks,
            fc1w: std::sync::Mutex::new(fc1_list),
            adaln_w,
            adaln_b,
            fin_adaln_w,
            fin_adaln_b,
            fin_norm,
            vout_w,
            vout_b,
            aout,
            pdd,
            vsa_max_sigma: vsa,
            gates,
            vproj_wt,
            vproj_b,
            aproj,
            t_table,
            inv_freq,
            path: path.to_path_buf(),
        })
    }

    /// Number of PDD output heads (1 for a plain model): a PDD model is a few-step distilled one.
    pub fn pdd_heads(&self) -> usize {
        self.pdd.as_ref().map_or(1, |p| p.n)
    }

    /// The image model (MiniMax-H3-Image): no audio stream, one latent frame, run with `forward_image`.
    pub fn is_image(&self) -> bool {
        self.aproj.is_none()
    }

    /// The decreasing sigma grid the PDD heads were distilled on, when the checkpoint declares one (the image model).
    pub fn pdd_grid(&self) -> Option<&[f64]> {
        self.pdd.as_ref().and_then(|p| p.grid.as_deref())
    }

    /// Blend the PDD heads for the step at `sigma` into the output head tensors (once per step interval).
    fn set_pdd_heads(&self, run: &mut Run, sigma: f32) -> Result<()> {
        let Some(p) = &self.pdd else { return Ok(()) };
        ensure!(run.sigmas.len() >= 2, "PDD output heads need the sampler's sigma schedule (Run::sigmas)");
        let span = match &p.grid {
            Some(g) => pdd_span_grid(g, &run.sigmas, sigma as f64),
            None => pdd_span(p.n, &run.sigmas, sigma as f64, SHIFT_VIDEO as f64),
        };
        if run.head_span == Some(span) {
            return Ok(());
        }
        let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let mut streams = vec![(&p.video_w, &p.video_b, 96, SHIFT_VIDEO, &self.vout_w, &self.vout_b)];
        if let Some((aw, ab)) = &self.aout {
            streams.push((&p.audio_w, &p.audio_b, 32, SHIFT_AUDIO, aw, ab));
        }
        for (w, b, rows, shift, tw, tb) in streams {
            let wts = match &p.grid {
                Some(g) => pdd_weights_grid(g, span.0, span.1),
                None => pdd_weights(p.n, span.0, span.1, shift as f64),
            };
            let (hw, hb) = pdd_blend(w, b, rows, HIDDEN, span.0, &wts);
            self.dev.htod_at(tw.ptr, &as_bytes(&hw))?;
            self.dev.htod_at(tb.ptr, &as_bytes(&hb))?;
        }
        run.head_span = Some(span);
        Ok(())
    }

    // ------------------------------------------------------------------ kernels
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, aq: u64, sa: u64, m: usize, w: &QLinear, mode: i32, res: u64, gate: u64, modrow: u64, out: u64) -> Result<()> {
        Dit::gemm_raw(&self.dev, aq, sa, m, w, mode, res, gate, modrow, out)
    }
    #[allow(clippy::too_many_arguments)]
    fn gemm_raw(dev: &Device, aq: u64, sa: u64, m: usize, w: &QLinear, mode: i32, res: u64, gate: u64, modrow: u64, out: u64) -> Result<()> {
        let n = w.n;
        let k = w.k;
        ensure!(k % 64 == 0, "gemm: K % 64");
        let wide = ops::gemm_i8_wide(m, n);
        let (kname, bn, smem) = if wide { ("k_h3_gemm_i8_w", 256, ops::GEMM_SMEM_W) } else { ("k_h3_gemm_i8", 128, ops::GEMM_SMEM) };
        let grid = (((n + bn - 1) / bn) * ((m + 127) / 128)) as u32;
        let ep = EpiRaw { bias: 0, mode, _p: 0, res, gate, modrow, gstride: (6 * HIDDEN) as i64 };
        let f = dev.func(kname)?;
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let mut b = dev.stream.launch_builder(&f);
        b.arg(&aq).arg(&w.w.ptr).arg(&out).arg(&mi).arg(&ni).arg(&ki).arg(&sa).arg(&w.scale.ptr).arg(&ep);
        unsafe { b.launch(cfg) }.with_context(|| format!("{kname} m={m} n={n} k={k}"))?;
        Ok(())
    }

    fn launch_temb(&self, name: &str, grid: u32, args: &[u64], ints: &[i32], te: &TEmbRaw, out: u64) -> Result<()> {
        let f = self.dev.func(name)?;
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.dev.stream.launch_builder(&f);
        for a in args {
            b.arg(a);
        }
        for i in ints {
            b.arg(i);
        }
        b.arg(te).arg(&out);
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    /// Patch-embed rows from a channel-first latent into bf16 rows at `out`.
    #[allow(clippy::too_many_arguments)]
    fn embed(&self, src: &Tensor, video: bool, t: usize, h: usize, w: usize, nrows: usize, in_scale: f32, out: u64) -> Result<()> {
        self.embed_map(src, video, t, h, w, nrows, in_scale, out, 0)
    }

    /// `embed` with row `r` written to row `rowmap[r]` of `out` (rowmap = 0: in order).
    #[allow(clippy::too_many_arguments)]
    fn embed_map(&self, src: &Tensor, video: bool, t: usize, h: usize, w: usize, nrows: usize, in_scale: f32, out: u64, rowmap: u64) -> Result<()> {
        ensure!(src.dtype == DType::F32, "embed: latent must be f32");
        let (wt, b, kf) = if video {
            (&self.vproj_wt, &self.vproj_b, 96)
        } else {
            let (w, b) = self.aproj.as_ref().context("audio embedding on a model without an audio stream")?;
            (w, b, 32)
        };
        if nrows == 0 {
            return Ok(());
        }
        self.dev.launch(
            "k_h3_embed",
            (((nrows + 7) / 8) as u32, 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(src.ptr),
                Arg::I32(if video { 0 } else { 1 }),
                Arg::I32(t as i32),
                Arg::I32(h as i32),
                Arg::I32(w as i32),
                Arg::I32(nrows as i32),
                Arg::F32(in_scale),
                Arg::Ptr(wt.ptr),
                Arg::Ptr(b.ptr),
                Arg::I32(kf),
                Arg::I32(HIDDEN as i32),
                Arg::Ptr(out),
                Arg::Ptr(rowmap),
            ],
        )
    }

    /// q and k (k at column INNER) per-head RMSNorm (+ rope when `rope` != 0), in place
    fn qk_norm_rope(&self, qkv: u64, ts: usize, m: usize, wq: &Tensor, wk: &Tensor, rope: u64) -> Result<()> {
        self.dev.launch_n(
            "k_h3_qk_norm_rope",
            m * HEADS * 2 * 32,
            &[Arg::Ptr(qkv), Arg::I64(ts as i64), Arg::I32(m as i32), Arg::I32(HEADS as i32), Arg::I32(INNER as i32), Arg::Ptr(wq.ptr), Arg::Ptr(wk.ptr), Arg::F32(EPS), Arg::Ptr(rope), Arg::I32(2), Arg::I32(0)],
        )
    }
    /// one [m, H, 128] tensor (token stride ts): per-head RMSNorm + partial rope, in place
    fn head_norm_rope(&self, x: u64, ts: usize, m: usize, w: &Tensor, rope: u64) -> Result<()> {
        self.dev.launch_n(
            "k_h3_qk_norm_rope",
            m * HEADS * 32,
            &[Arg::Ptr(x), Arg::I64(ts as i64), Arg::I32(m as i32), Arg::I32(HEADS as i32), Arg::I32(0), Arg::Ptr(w.ptr), Arg::Ptr(w.ptr), Arg::F32(EPS), Arg::Ptr(rope), Arg::I32(1), Arg::I32(qk_rotate() as i32)],
        )
    }

    /// Fused per-head RMSNorm + rope + H128 rotation (- mean) + int8 quantization of [m, H, 128] (token stride ts)
    #[allow(clippy::too_many_arguments)]
    fn head_nrq(&self, x: u64, ts: usize, m: usize, w: &Tensor, rope: u64, mean: u64, q8: u64, scale: u64) -> Result<()> {
        self.dev.launch_n(
            "k_h3_head_nrq",
            m * HEADS * 32,
            &[Arg::Ptr(x), Arg::I64(ts as i64), Arg::I32(m as i32), Arg::I32(HEADS as i32), Arg::Ptr(w.ptr), Arg::F32(EPS), Arg::Ptr(rope), Arg::Ptr(mean), Arg::Ptr(q8), Arg::Ptr(scale)],
        )
    }

    /// Kernel parameters of the default (fp8 PV) attention for the current batch's queries.
    fn attn_params(&self, run: &Run, n: usize, out: u64) -> Attn8Raw {
        let scale_log2 = (1.0 / (HEAD_DIM as f32).sqrt()) * std::f32::consts::LOG2_E;
        Attn8Raw { q: run.q8.ptr, sq: run.sq.ptr, k: run.k8.ptr, sk: run.sk.ptr, vt: run.vbuf.ptr, s_pad: run.s_pad as i64, sv: run.sv.ptr, mv: run.mean_v.ptr, o: out, o_ts: INNER as i64, nq: n as i32, nk: run.seq as i32, h: HEADS as i32, scale_log2 }
    }

    /// Attention of the current chunk's queries (run.q8 / run.sq, n rows) against the whole sequence.
    fn attention(&self, run: &Run, n: usize, out: u64) -> Result<()> {
        launch_attention(&self.dev, run.q8.ptr, run.sq.ptr, n, run.k8.ptr, run.sk.ptr, run.vbuf.ptr, run.s_pad, run.sv.ptr, run.mean_v.ptr, run.seq, out)
    }

    // ------------------------------------------------------------------ token refiner
    fn refine_text(&self, text: &Tensor) -> Result<Tensor> {
        let dev = &self.dev;
        let l = text.shape[0];
        ensure!(text.numel() == l * TEXT_DIM, "text states must be [L, {TEXT_DIM}], got {:?}", text.shape);
        let tb = if text.dtype == DType::BF16 {
            text.reshape(&[l, TEXT_DIM])
        } else {
            let t = Tensor::new(dev, DType::BF16, &[l, TEXT_DIM])?;
            ops::to_bf16(dev, text, &t)?;
            t
        };
        let x = Tensor::new(dev, DType::BF16, &[l, HIDDEN])?;
        {
            // condition_proj + refiner weights are only needed here: loaded per prepare, freed afterwards
            let mut ld = Loader::new(&self.st, dev.clone());
            let cond_w = ld.bf16("condition_proj.weight")?;
            let cond_b = ld.f32("condition_proj.bias")?;
            ops::gemm_bf16(dev, &tb, &cond_w, Some(&cond_b), ops::Act::None, Epi::Store, &x)?;
            dev.sync()?;
        }
        let n = Tensor::new(dev, DType::BF16, &[l, HIDDEN])?;
        let qkv = Tensor::new(dev, DType::BF16, &[l, 3 * INNER])?;
        let attn = Tensor::new(dev, DType::BF16, &[l, INNER])?;
        let h = Tensor::new(dev, DType::BF16, &[l, 2 * FFN])?;
        let s = Tensor::new(dev, DType::BF16, &[l, FFN])?;
        let mut ld = Loader::new(&self.st, dev.clone());
        for i in 0..2 {
            let p = format!("token_refiner.blocks.{i}");
            let norm1 = ld.bf16(&format!("{p}.norm1.weight"))?;
            let norm2 = ld.bf16(&format!("{p}.norm2.weight"))?;
            let qn = ld.bf16(&format!("{p}.attn.q_norm.weight"))?;
            let kn = ld.bf16(&format!("{p}.attn.k_norm.weight"))?;
            {
                let wqkv = ld.dense_bf16(&format!("{p}.attn.qkv_proj"))?;
                ops::rmsnorm(dev, &x, Some(&norm1), false, EPS, &n)?;
                ops::gemm_bf16(dev, &n, &wqkv, None, ops::Act::None, Epi::Store, &qkv)?;
            }
            self.qk_norm_rope(qkv.ptr, 3 * INNER, l, &qn, &kn, 0)?;
            ops::flash_attn(
                dev,
                &AttnArgs {
                    q: AttnView { ptr: qkv.ptr, tok_stride: 3 * INNER, head_stride: HEAD_DIM, len: l },
                    k1: AttnView { ptr: qkv.ptr + (INNER * 2) as u64, tok_stride: 3 * INNER, head_stride: HEAD_DIM, len: l },
                    v1: AttnView { ptr: qkv.ptr + (2 * INNER * 2) as u64, tok_stride: 3 * INNER, head_stride: HEAD_DIM, len: l },
                    k2: AttnView::empty(),
                    v2: AttnView::empty(),
                    out: AttnView::contiguous(&attn, HEADS, HEAD_DIM),
                    hq: HEADS,
                    hk: HEADS,
                    d: HEAD_DIM,
                    kv_limit: None,
                    causal: false,
                    causal_off: 0,
                },
            )?;
            {
                let wo = ld.dense_bf16(&format!("{p}.attn.out_proj"))?;
                ops::gemm_bf16(dev, &attn, &wo, None, ops::Act::None, Epi::AddRes(&x), &x)?;
            }
            ops::rmsnorm(dev, &x, Some(&norm2), false, EPS, &n)?;
            {
                let w1 = ld.dense_bf16(&format!("{p}.mlp.fc1"))?;
                ops::gemm_bf16(dev, &n, &w1, None, ops::Act::None, Epi::Store, &h)?;
            }
            ops::swiglu(dev, &h, &s)?;
            {
                let w2 = ld.dense_bf16(&format!("{p}.mlp.fc2"))?;
                ops::gemm_bf16(dev, &s, &w2, None, ops::Act::None, Epi::AddRes(&x), &x)?;
            }
            dev.sync()?; // release this block's weights before loading the next
        }
        let fnorm = ld.bf16("token_refiner.final_norm.weight")?;
        let out = Tensor::new(dev, DType::BF16, &[l, HIDDEN])?;
        ops::rmsnorm(dev, &x, Some(&fnorm), false, EPS, &out)?;
        Ok(out)
    }

    // ------------------------------------------------------------------ prepare
    pub fn prepare(&self, inp: &DitInputs) -> Result<Run> {
        let dev = &self.dev;
        let l = inp.text.shape[0];
        ensure!(inp.text_tags.len() == l, "text_tags length {} != text length {l}", inp.text_tags.len());
        let (lt, lh, lw, ta) = (inp.latent_t, inp.latent_h, inp.latent_w, inp.audio_t);
        ensure!(lh % 2 == 0 && lw % 2 == 0, "latent h/w must be even (got {lh}x{lw})");
        if self.is_image() {
            ensure!(lt == 1 && ta == 0, "the image model denoises one latent frame without audio (got {lt} frames, {ta} audio)");
        } else {
            ensure!(lt > 0 && ta > 0, "empty target");
        }

        // ---------------- layout (PackedLayout)
        let (frame, w_grid) = frame_grid(lh, lw);
        let target_w = (w_grid[0], *w_grid.last().unwrap());
        let mut pos: Vec<[f64; 3]> = Vec::new();
        let mut modrow: Vec<i32> = Vec::new();
        for i in 0..l {
            pos.push([i as f64, 0.0, 0.0]);
            ensure!(inp.text_tags[i] <= 1, "text tag must be 0 or 1");
            modrow.push(CLS_V * 3 + inp.text_tags[i] as i32);
        }
        let mut cursor = l as f64;
        for r in inp.refs {
            cursor += match r.kind {
                RefKind::Image => 1.0,
                RefKind::Audio => r.ref_audio_t as f64,
                RefKind::Video | RefKind::VideoAudio => (r.ref_audio_t as f64).max(span_sum(r.latent_t)),
            };
        }
        let target_cursor = cursor;
        // (kind is_video, row start, rows, ref index)
        enum Emb {
            Video { r: usize, row: usize },
            Audio { r: usize, row: usize },
            GuideVideo { g: usize, row: usize },
            GuideAudio { g: usize, row: usize },
        }
        let mut embeds = Vec::new();
        ensure!(inp.guides.is_empty() || !self.is_image(), "the image model takes no guides");
        // guides: right after the text, on the target grid; anchors count from the target timeline origin
        for (gi, g) in inp.guides.iter().enumerate() {
            let cond_t = target_cursor + FRAME_RESCALE * g.frame as f64;
            if let Some(v) = &g.video {
                ensure!(v.shape.len() == 4 && v.shape[0] == 24 && v.shape[2] == lh && v.shape[3] == lw, "guide latent {:?} is not on the target grid [24, t, {lh}, {lw}]", v.shape);
                embeds.push(Emb::GuideVideo { g: gi, row: pos.len() });
                let n0 = pos.len();
                video_grid(&mut pos, v.shape[1], &frame, cond_t);
                modrow.extend(std::iter::repeat(CLS_REF_V * 3 + TAG_VIDEO).take(pos.len() - n0));
            }
            if let Some(a) = &g.audio {
                ensure!(a.shape.len() == 3 && a.shape[0] == 32 && a.shape[1] == 2, "guide audio latent {:?} is not [32, 2, t]", a.shape);
                let rt = a.shape[2];
                embeds.push(Emb::GuideAudio { g: gi, row: pos.len() });
                audio_grid(&mut pos, cond_t + g.audio_offset, rt, target_w.0, target_w.1);
                modrow.extend(std::iter::repeat(CLS_REF_A * 3 + TAG_AUDIO).take(2 * rt));
            }
        }
        let mut c = l as f64;
        for (ri, r) in inp.refs.iter().enumerate() {
            match r.kind {
                RefKind::Image => {
                    ensure!(r.latent_h % 2 == 0 && r.latent_w % 2 == 0, "ref image latent dims must be even");
                    let (rf, _) = frame_grid(r.latent_h, r.latent_w);
                    embeds.push(Emb::Video { r: ri, row: pos.len() });
                    for f in &rf {
                        pos.push([c, f[0], f[1]]);
                        modrow.push(CLS_REF_V * 3 + TAG_VIDEO);
                    }
                    c += 1.0;
                }
                RefKind::Audio => {
                    let rt = r.ref_audio_t;
                    if rt > 0 {
                        embeds.push(Emb::Audio { r: ri, row: pos.len() });
                        audio_grid(&mut pos, c, rt, target_w.0, target_w.1);
                        modrow.extend(std::iter::repeat(CLS_REF_A * 3 + TAG_AUDIO).take(2 * rt));
                    }
                    c += rt as f64;
                }
                RefKind::Video | RefKind::VideoAudio => {
                    ensure!(r.latent_h % 2 == 0 && r.latent_w % 2 == 0, "ref video latent dims must be even");
                    let rt = r.ref_audio_t;
                    let vt = r.latent_t;
                    let (rf, rw) = frame_grid(r.latent_h, r.latent_w);
                    if rt > 0 {
                        embeds.push(Emb::Audio { r: ri, row: pos.len() });
                        audio_grid(&mut pos, c, rt, rw[0], *rw.last().unwrap());
                        modrow.extend(std::iter::repeat(CLS_REF_A * 3 + TAG_AUDIO).take(2 * rt));
                    }
                    embeds.push(Emb::Video { r: ri, row: pos.len() });
                    let n0 = pos.len();
                    video_grid(&mut pos, vt, &rf, c);
                    modrow.extend(std::iter::repeat(CLS_REF_V * 3 + TAG_VIDEO).take(pos.len() - n0));
                    c += (rt as f64).max(span_sum(vt));
                }
            }
        }
        let prefix = pos.len();
        let a0 = prefix;
        audio_grid(&mut pos, target_cursor, ta, target_w.0, target_w.1);
        modrow.extend(std::iter::repeat(CLS_A * 3 + TAG_AUDIO).take(2 * ta));
        let v0 = pos.len();
        video_grid(&mut pos, lt, &frame, target_cursor);
        modrow.extend(std::iter::repeat(CLS_V * 3 + TAG_VIDEO).take(pos.len() - v0));
        let n_video = pos.len() - v0;

        // ---------------- VSA: rows in tile order for the whole run (segments padded to 64-row tiles, video in cubes)
        let plan = match self.vsa_max_sigma {
            Some(_) if pos.len() >= vsa::MIN_TOKENS => {
                let mut cuts: Vec<usize> = std::iter::once(0)
                    .chain(embeds.iter().map(|e| match *e {
                        Emb::Video { row, .. } | Emb::Audio { row, .. } | Emb::GuideVideo { row, .. } | Emb::GuideAudio { row, .. } => row,
                    }))
                    .chain([prefix, v0])
                    .collect();
                cuts.dedup();
                let segs: Vec<usize> = cuts.windows(2).map(|w| w[1] - w[0]).collect();
                Some(vsa::Plan::new(&segs, lt, lh / 2, lw / 2))
            }
            _ => None,
        };
        // (rows copied from prefix_x, target audio start, target video start) in run rows
        let (prefix_rows, a0, v0_run) = match &plan {
            Some(p) => {
                let dummy = CLS_V * 3 + TAG_VIDEO;
                pos = p.src.iter().map(|&r| if r >= 0 { pos[r as usize] } else { [0.0; 3] }).collect();
                modrow = p.src.iter().map(|&r| if r >= 0 { modrow[r as usize] } else { dummy }).collect();
                (p.inv[a0] as usize, p.inv[a0] as usize, p.sink_tiles * vsa::TILE)
            }
            None => (prefix, a0, v0),
        };
        let seq = pos.len();
        let s_pad = (seq + 255) / 256 * 256;

        // ---------------- rope table: bf16 (cos, sin) of pos_f32 * inv_freq for 48 pairs (t,h,w x 16)
        let mut rope = vec![0u16; seq * 96];
        for (i, p) in pos.iter().enumerate() {
            for a in 0..3 {
                let pf = p[a] as f32;
                for f in 0..16 {
                    let ang = pf * self.inv_freq[f];
                    let j = a * 16 + f;
                    rope[(i * 48 + j) * 2] = bf16_bits((ang as f64).cos() as f32);
                    rope[(i * 48 + j) * 2 + 1] = bf16_bits((ang as f64).sin() as f32);
                }
            }
        }
        let rope = Tensor::from_bf16(dev, &rope, &[seq, 48, 2])?;
        let modrow_t = Tensor::from_buf(dev.upload(&modrow)?, DType::F32, &[seq]);

        // ---------------- prefix rows: refined text + reference embeddings
        let mut prefix_x = Tensor::new(dev, DType::BF16, &[prefix.max(1), HIDDEN])?;
        let text_states = self.refine_text(inp.text).context("token refiner")?;
        dev.dtod(prefix_x.ptr, text_states.ptr, l * HIDDEN * 2)?;
        drop(text_states);
        trim_mem_pool(dev)?;
        if std::env::var("LOKI_DEBUG_MEM").is_ok() {
            crate::info!("  dit prepare: free after refiner {} MB", dev.free_mem()? >> 20);
        }
        let aug = inp.cond_noise_aug.unwrap_or(VISUAL_COND_TIMESTEP as f32);
        // visual condition noise augmentation; every condition restarts the same RNG stream (as ComfyUI does)
        let augmented = |lat: &Tensor| -> Result<Tensor> {
            if aug >= 1.0 {
                return Ok(lat.clone());
            }
            use rand::SeedableRng;
            use rand_distr::Distribution;
            let mut rng = rand::rngs::StdRng::seed_from_u64(inp.seed);
            let mut v = lat.to_f32_vec(dev)?;
            for x in v.iter_mut() {
                let nz: f32 = rand_distr::StandardNormal.sample(&mut rng);
                *x = aug * *x + (1.0 - aug) * nz;
            }
            Tensor::from_f32(dev, &v, &lat.shape)
        };
        for e in &embeds {
            match *e {
                Emb::Video { r, row } => {
                    let rb = &inp.refs[r];
                    let lat = rb.video.as_ref().context("reference block without video latent")?;
                    let (vt, h, w) = (if rb.kind == RefKind::Image { 1 } else { rb.latent_t }, rb.latent_h, rb.latent_w);
                    ensure!(lat.numel() == 24 * vt * h * w, "ref video latent shape {:?} != [24,{vt},{h},{w}]", lat.shape);
                    self.embed(&augmented(lat)?, true, vt, h, w, vt * (h / 2) * (w / 2), 1.0, prefix_x.ptr + (row * HIDDEN * 2) as u64)?;
                }
                Emb::GuideVideo { g, row } => {
                    let lat = inp.guides[g].video.as_ref().unwrap();
                    let vt = lat.shape[1];
                    self.embed(&augmented(lat)?, true, vt, lh, lw, vt * (lh / 2) * (lw / 2), 1.0, prefix_x.ptr + (row * HIDDEN * 2) as u64)?;
                }
                Emb::GuideAudio { g, row } => {
                    let lat = inp.guides[g].audio.as_ref().unwrap();
                    let rt = lat.shape[2];
                    self.embed(lat, false, rt, 0, 0, 2 * rt, 1.0, prefix_x.ptr + (row * HIDDEN * 2) as u64)?;
                }
                Emb::Audio { r, row } => {
                    let rb = &inp.refs[r];
                    let lat = rb.audio.as_ref().context("reference block without audio latent")?;
                    let rt = rb.ref_audio_t;
                    ensure!(lat.numel() == 64 * rt, "ref audio latent shape {:?} != [32,2,{rt}]", lat.shape);
                    self.embed(lat, false, rt, 0, 0, 2 * rt, 1.0, prefix_x.ptr + (row * HIDDEN * 2) as u64)?;
                }
            }
        }
        if let Some(p) = &plan {
            // into tile order, pad rows zero
            let tiled = Tensor::zeros(dev, DType::BF16, &[prefix_rows.max(1), HIDDEN])?;
            if prefix > 0 {
                let map = Tensor::from_buf(dev.upload(&p.inv[..prefix])?, DType::F32, &[prefix]);
                dev.launch_n("k_vsa_scatter_rows_bf16", prefix * HIDDEN / 8, &[Arg::Ptr(prefix_x.ptr), Arg::I32(prefix as i32), Arg::I32(HIDDEN as i32), Arg::Ptr(map.ptr), Arg::Ptr(tiled.ptr)])?;
                dev.sync()?;
            }
            prefix_x = tiled;
        }

        // ---------------- buffers
        let x = Tensor::new(dev, DType::BF16, &[seq, HIDDEN])?;
        let k8 = Tensor::zeros(dev, DType::I8, &[s_pad, HEADS, HEAD_DIM])?;
        let sk = Tensor::zeros(dev, DType::F32, &[s_pad, HEADS])?;
        // V: fp16 [S_pad, H, 128] (LOKI_ATTN=fp16) or fp8 e4m3 transposed [H, 128, S_pad]
        let vbuf = if attn_fp16() { Tensor::zeros(dev, DType::BF16, &[s_pad, HEADS, HEAD_DIM])? } else { Tensor::zeros(dev, DType::U8, &[HEADS, HEAD_DIM, s_pad])? };
        let sv = Tensor::zeros(dev, DType::F32, &[s_pad / 256, HEADS])?;
        let mean_k = Tensor::zeros(dev, DType::F32, &[INNER])?;
        let mean_v = Tensor::zeros(dev, DType::F32, &[INNER])?;
        let modtab = Tensor::new(dev, DType::F32, &[MOD_ROWS * 6 * HIDDEN])?; // built per layer
        let fmod = Tensor::new(dev, DType::F32, &[4 * 2 * HIDDEN])?;
        dev.sync()?;
        // Scratch sizes from the free memory: GEMM/MLP chunk rows `chunk` (big + xq: ~43 KB/row) and the attention
        // query batch `abatch` (Q8 + scales + bf16 output: ~22 KB/row), abatch a multiple of chunk, both multiples of 256.
        let per_c = 2 * INNER * 2 + FFN + 4;
        // VSA adds the gate rows (bf16) to the attention batch, and per-tile means / tile lists
        let per_a = INNER + 4 * HEADS + INNER * 2 + if plan.is_some() { INNER * 2 + 2 * INNER * 4 / 64 } else { 0 };
        // VRAM left free for the driver and other applications: with less, Windows silently backs device memory with
        // system RAM (sysmem fallback) and attention runs 1.5-3x slower; evicting a few more fc1 layers costs ms per step.
        let headroom = std::env::var("LOKI_VRAM_MARGIN_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(640) << 20;
        let margin = headroom + plan.as_ref().map_or(0, |p| p.tiles() * INNER * 8 + 32 * HEADS * p.tiles() * 4);
        let fc1_stage = self.balance_fc1(8192 * per_a + 4096 * per_c + margin)?;
        trim_mem_pool(dev)?;
        let free = dev.free_mem()?;
        if std::env::var("LOKI_DEBUG_MEM").is_ok() {
            crate::info!("  dit prepare: seq {seq}, free before scratch {} MB", free >> 20);
        }
        let budget = free.saturating_sub(margin);
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        let (mut abatch, mut chunk) = (8192usize, 8192usize);
        let cands = [(8192usize, 8192usize), (8192, 4096), (8192, 2048), (4096, 2048), (4096, 1024), (2048, 1024), (2048, 512), (1024, 512), (512, 256)];
        for (a, c) in cands {
            abatch = a;
            chunk = c;
            if a * per_a + c * per_c <= budget {
                break;
            }
        }
        if let Some(c) = env("LOKI_CHUNK") {
            chunk = c;
            abatch = abatch.max(c);
        }
        if let Some(a) = env("LOKI_ABATCH") {
            abatch = a;
        }
        chunk = ((chunk / 256).max(1) * 256).min(s_pad);
        abatch = ((abatch / chunk).max(1) * chunk).min(s_pad.div_ceil(chunk) * chunk);
        let big = Tensor::new(dev, DType::BF16, &[chunk, 2 * INNER])?;
        let q8 = Tensor::new(dev, DType::I8, &[abatch, HEADS, HEAD_DIM])?;
        let sq = Tensor::new(dev, DType::F32, &[abatch, HEADS])?;
        let attn_out = Tensor::new(dev, DType::BF16, &[abatch, INNER])?;
        let xq = Tensor::new(dev, DType::I8, &[chunk, FFN])?;
        let xs = Tensor::new(dev, DType::F32, &[chunk])?;
        let vsa = match &plan {
            Some(p) => {
                let v = VsaRun::new(dev, p, v0, n_video, abatch, HEADS, self.vsa_max_sigma.unwrap_or(f32::INFINITY))?;
                crate::info!("  vsa: {} tiles ({} sink), {} key tiles per query tile, {} pad rows", v.tiles, v.sink_tiles, v.kk, v.n_dead);
                Some(v)
            }
            None => {
                if self.vsa_max_sigma.is_some() {
                    crate::info!("  vsa: {seq} tokens < {}, dense attention", vsa::MIN_TOKENS);
                }
                None
            }
        };
        Ok(Run {
            seq,
            s_pad,
            text_len: l,
            prefix: prefix_rows,
            a0,
            audio_t: ta,
            v0: v0_run,
            lt,
            lh,
            lw,
            chunk,
            abatch,
            prefix_x,
            modrow: modrow_t,
            rope,
            x,
            q8,
            sq,
            attn_out,
            k8,
            sk,
            vbuf,
            sv,
            mean_k,
            mean_v,
            big,
            xq,
            xs,
            modtab,
            fmod,
            fc1_stage,
            snap_layers: Vec::new(),
            snapshots: Vec::new(),
            sigmas: Vec::new(),
            head_span: None,
            n_video,
            vsa,
        })
    }

    /// Make `want` bytes of device memory available for run scratch by evicting fc1 weights of the last layers
    /// to host memory (or restore evicted layers when memory allows). Returns the staging buffer if any layer
    /// stays evicted.
    fn balance_fc1(&self, want: usize) -> Result<Option<Tensor>> {
        let dev = &self.dev;
        let mut slots = self.fc1w.lock().unwrap();
        trim_mem_pool(dev)?;
        let free = dev.free_mem()?;
        let evicted = slots.iter().filter(|s| matches!(s, Fc1W::Host(_))).count();
        if free < want {
            // each evicted layer frees FC1_BYTES; one staging buffer (FC1_BYTES) is needed once anything is evicted
            let need = want - free + if evicted == 0 { FC1_BYTES } else { 0 };
            let k = need.div_ceil(FC1_BYTES).min(LAYERS);
            let mut done = 0;
            for li in (0..LAYERS).rev() {
                if done == k {
                    break;
                }
                if let Fc1W::Dev(t) = &slots[li] {
                    let mut host = vec![0u8; FC1_BYTES];
                    let v: Vec<u8> = dev.dtoh_at(t.ptr, FC1_BYTES)?;
                    host.copy_from_slice(&v);
                    slots[li] = Fc1W::Host(host);
                    done += 1;
                }
            }
            crate::info!("  dit: evicted fc1 of {done} more layer(s) to host memory ({} total) to fit the run", evicted + done);
        } else if evicted > 0 {
            // restore layers while memory allows (keeping `want` free)
            let mut avail = free - want;
            for li in 0..LAYERS {
                if let Fc1W::Host(bytes) = &slots[li] {
                    // the last restored layer also releases the staging buffer
                    if avail < FC1_BYTES {
                        break;
                    }
                    let t = Tensor::new(dev, DType::I8, &[2 * FFN, HIDDEN])?;
                    dev.htod_at(t.ptr, bytes)?;
                    slots[li] = Fc1W::Dev(t);
                    avail -= FC1_BYTES;
                }
            }
        }
        trim_mem_pool(dev)?;
        let still = slots.iter().filter(|s| matches!(s, Fc1W::Host(_))).count();
        Ok(if still > 0 { Some(Tensor::new(dev, DType::I8, &[2 * FFN, HIDDEN])?) } else { None })
    }

    fn lerp_temb(&self, t: f32) -> [f32; 8] {
        let pos = t.clamp(0.0, 1.0) * 1024.0;
        let i0 = (pos.floor() as usize).min(1023);
        let w = pos - i0 as f32;
        let mut out = [0f32; 8];
        for k in 0..8 {
            let a = self.t_table[i0 * 8 + k];
            let b = self.t_table[(i0 + 1) * 8 + k];
            out[k] = if w.abs() < 0.5 { w.mul_add(b - a, a) } else { (-(b - a)).mul_add(1.0 - w, b) };
        }
        out
    }

    // ------------------------------------------------------------------ forward
    /// ComfyUI MiniMaxH3Model.forward(x=[video, carried audio], timestep=sigma*1000): writes the (negated)
    /// velocity for the video and for the carried audio variable.
    pub fn forward(&self, run: &mut Run, x_video: &Tensor, x_audio: &Tensor, sigma: f32, out_video: &Tensor, out_audio: &Tensor) -> Result<()> {
        ensure!(!self.is_image(), "the image model runs with forward_image");
        self.forward_av(run, x_video, Some((x_audio, out_audio)), sigma, out_video)
    }

    /// MiniMaxH3ImageModel.forward(x=[24, 1, h, w], timestep=sigma*1000): writes the (negated) velocity of the image
    /// latent. Text and target follow t = 1 - sigma, reference images max(t, 0.999).
    pub fn forward_image(&self, run: &mut Run, x: &Tensor, sigma: f32, out: &Tensor) -> Result<()> {
        ensure!(self.is_image(), "forward_image needs the image model (this checkpoint has an audio stream)");
        self.forward_av(run, x, None, sigma, out)
    }

    fn forward_av(&self, run: &mut Run, x_video: &Tensor, audio: Option<(&Tensor, &Tensor)>, sigma: f32, out_video: &Tensor) -> Result<()> {
        let dev = &self.dev;
        let pr = &self.prof;
        let (lt, lh, lw, ta) = (run.lt, run.lh, run.lw, run.audio_t);
        ensure!(x_video.numel() == 24 * lt * lh * lw && x_video.dtype == DType::F32, "x_video must be f32 [24,{lt},{lh},{lw}]");
        ensure!(out_video.numel() == x_video.numel() && out_video.dtype == DType::F32, "out_video shape");
        if let Some((x_audio, out_audio)) = audio {
            ensure!(x_audio.numel() == 64 * ta && x_audio.dtype == DType::F32, "x_audio must be f32 [32,2,{ta}]");
            ensure!(out_audio.numel() == x_audio.numel() && out_audio.dtype == DType::F32, "out_audio shape");
        }
        let seq = run.seq;

        // ---- timesteps (f32 like torch) and adaLN tables
        let s_v = sigma.max(1e-6);
        let s_a = time_shift_sigma(s_v, SHIFT_VIDEO, SHIFT_AUDIO);
        let t_v = 1.0 - s_v;
        let t_a = 1.0 - s_a;
        let cls = [t_v, t_a, (t_v as f64).max(VISUAL_COND_TIMESTEP) as f32, (t_a as f64).max(AUDIO_COND_TIMESTEP) as f32];
        let te = TEmbRaw { v: [self.lerp_temb(cls[0]), self.lerp_temb(cls[1]), self.lerp_temb(cls[2]), self.lerp_temb(cls[3])] };
        pr.time(dev, "adaln tables", || self.launch_temb("k_h3_mod_final", ((2 * HIDDEN + 255) / 256) as u32, &[self.fin_adaln_w.ptr, self.fin_adaln_b.ptr], &[HIDDEN as i32], &te, run.fmod.ptr))?;
        let audio_scale = SHIFT_VIDEO / SHIFT_AUDIO;
        let carry = s_a / s_v;

        // ---- embed
        pr.time(dev, "embed", || {
            dev.dtod(run.x.ptr, run.prefix_x.ptr, run.prefix * HIDDEN * 2)?;
            if let Some((x_audio, _)) = audio {
                self.embed(x_audio, false, ta, 0, 0, 2 * ta, carry, run.x.ptr + (run.a0 * HIDDEN * 2) as u64)?;
            }
            match &run.vsa {
                Some(v) => {
                    self.embed_map(x_video, true, lt, lh, lw, run.n_video, 1.0, run.x.ptr, v.vmap.ptr)?;
                    v.zero_dead(dev, run.x.ptr, HIDDEN)
                }
                None => self.embed(x_video, true, lt, lh, lw, run.n_video, 1.0, run.x.ptr + (run.v0 * HIDDEN * 2) as u64),
            }
        })?;
        // this step's attention: VSA (fine + gated coarse branch) or dense
        let sparse = run.vsa.as_ref().filter(|v| s_v <= v.max_sigma);
        let attn_scale = 1.0 / (HEAD_DIM as f32).sqrt();
        if run.snap_layers.contains(&usize::MAX) {
            let v = run.x.to_f32_vec(dev)?;
            run.snapshots.push((usize::MAX, v));
        }

        // ---- blocks
        let c = run.chunk;
        let nchunks = (seq + c - 1) / c;
        let order: Vec<usize> = if nchunks >= 2 { std::iter::once(nchunks - 2).chain(std::iter::once(nchunks - 1)).chain(0..nchunks - 2).collect() } else { vec![0] };
        let row_bytes = HIDDEN * 2;
        let ts_kv = 2 * INNER;
        for (li, b) in self.blocks.iter().enumerate() {
            // fc1 weight (device resident, or streamed from host into the staging buffer once per layer)
            let fc1 = {
                let slots = self.fc1w.lock().unwrap();
                let w = match &slots[li] {
                    Fc1W::Dev(t) => t.clone(),
                    Fc1W::Host(bytes) => {
                        let stage = run.fc1_stage.as_ref().context("evicted fc1 weights but no staging buffer")?;
                        pr.time(dev, "fc1 upload", || {
                            dev.sync()?; // the previous user of the staging buffer must be done
                            dev.htod_at(stage.ptr, bytes)
                        })?;
                        stage.clone()
                    }
                };
                QLinear { w, scale: b.fc1_scale.clone(), n: 2 * FFN, k: HIDDEN }
            };
            // VSA gate weights of this layer: copied in while phase 1 runs
            let gate = match (sparse, &self.gates) {
                (Some(_), Some(g)) => {
                    g.fetch(li)?;
                    Some(g)
                }
                _ => None,
            };
            let mut gate_w: Option<QLinear> = None;
            // this layer's adaLN rows: 4 timestep classes x 3 modality tags x (shift, scale, gate) x 2
            let modtab = run.modtab.ptr;
            pr.time(dev, "adaln tables", || {
                let no = 18 * HIDDEN;
                self.launch_temb(
                    "k_h3_mod_table",
                    ((no + 255) / 256) as u32,
                    &[self.adaln_w.ptr + (li * no * T_DIM * 2) as u64, self.adaln_b.ptr + (li * no * 2) as u64],
                    &[1, HIDDEN as i32],
                    &te,
                    modtab,
                )
            })?;
            let norm_quant = |r0: usize, n: usize, w: &Tensor, k_shift: i32, k_scale: i32| -> Result<()> {
                pr.time(dev, "norm+mod+quant", || {
                    dev.launch(
                        "k_h3_norm_mod_quant",
                        (n as u32, 1, 1),
                        (256, 1, 1),
                        (HIDDEN * 4) as u32,
                        &[
                            Arg::Ptr(run.x.ptr + (r0 * row_bytes) as u64),
                            Arg::I32(n as i32),
                            Arg::I32(HIDDEN as i32),
                            Arg::Ptr(w.ptr),
                            Arg::F32(EPS),
                            Arg::Ptr(run.modrow.ptr + (r0 * 4) as u64),
                            Arg::Ptr(modtab),
                            Arg::I32(k_shift),
                            Arg::I32(k_scale),
                            Arg::Ptr(run.xq.ptr),
                            Arg::Ptr(run.xs.ptr),
                        ],
                    )
                })
            };
            // phase 1 (all chunks): norm1 + modulation + quant -> K|V projection -> k norm + rope -> K8 / V16
            for (oi, &ci) in order.iter().enumerate() {
                let r0 = ci * c;
                let n = c.min(seq - r0);
                norm_quant(r0, n, &b.norm1, 0, 1)?;
                pr.time(dev, "gemm kv", || self.gemm(run.xq.ptr, run.xs.ptr, n, &b.kv, 0, 0, 0, 0, run.big.ptr))?;
                let kp = run.big.ptr;
                let vp = run.big.ptr + (INNER * 2) as u64;
                let rope_r = run.rope.ptr + (r0 * 96 * 2) as u64;
                let tok = (r0 * HEADS) as u64;
                pr.time(dev, "qk norm+rope+quant", || {
                    if oi == 0 {
                        // smoothing means from the first processed (full) chunk: any per-channel vector keeps the
                        // single-segment softmax exact (K) / is restored in the output (V)
                        self.head_norm_rope(kp, ts_kv, n, &b.k_norm, rope_r)?;
                        ops::col_mean(dev, kp, ts_kv, n, INNER, &run.mean_k)?;
                        ops::col_mean(dev, vp, ts_kv, n, INNER, &run.mean_v)?;
                        dev.launch_n("k_quant_qk_int8", n * HEADS * 32, &[Arg::Ptr(kp), Arg::I64(ts_kv as i64), Arg::I32(n as i32), Arg::I32(HEADS as i32), Arg::Ptr(run.mean_k.ptr), Arg::Ptr(run.k8.ptr + tok * 128), Arg::Ptr(run.sk.ptr + tok * 4)])
                    } else {
                        self.head_nrq(kp, ts_kv, n, &b.k_norm, rope_r, run.mean_k.ptr, run.k8.ptr + tok * 128, run.sk.ptr + tok * 4)
                    }
                })?;
                pr.time(dev, "attn quantize", || {
                    if attn_fp16() {
                        dev.launch(
                            "k_h3_quant_v16",
                            (((n + 255) / 256) as u32, HEADS as u32, 1),
                            (256, 1, 1),
                            0,
                            &[Arg::Ptr(vp), Arg::I64(ts_kv as i64), Arg::I32(n as i32), Arg::I32(HEADS as i32), Arg::Ptr(run.mean_v.ptr), Arg::Ptr(run.vbuf.ptr), Arg::I32(r0 as i32), Arg::Ptr(run.sv.ptr)],
                        )
                    } else {
                        dev.launch(
                            "k_h3_quant_v8",
                            (((n + 255) / 256) as u32, HEADS as u32, 1),
                            (256, 1, 1),
                            64 * 129 * 4,
                            &[Arg::Ptr(vp), Arg::I64(ts_kv as i64), Arg::I32(n as i32), Arg::I32(HEADS as i32), Arg::Ptr(run.mean_v.ptr), Arg::Ptr(run.vbuf.ptr), Arg::I64(run.s_pad as i64), Arg::I32(r0 as i32), Arg::Ptr(run.sv.ptr)],
                        )
                    }
                })?;
                if let Some(v) = sparse {
                    pr.time(dev, "vsa means", || v.v_means(dev, vp, ts_kv, r0, n, HEADS))?;
                }
            }
            if let Some(v) = sparse {
                pr.time(dev, "vsa means", || v.k_means(dev, run.k8.ptr, run.sk.ptr, seq, HEADS))?;
            }
            // phase 2, per attention batch of `abatch` rows (sub-chunks of `chunk` rows):
            //   norm1 -> Q projection -> q norm + rope + rotate + int8 -> attention over the whole sequence ->
            //   per sub-chunk: quant -> out-proj (gated residual) -> norm2 + mod + quant -> fc1 (SwiGLU) -> quant -> fc2 (gated residual)
            let ab = run.abatch;
            for b0 in (0..seq).step_by(ab) {
                let bn = ab.min(seq - b0);
                for r0 in (b0..b0 + bn).step_by(c) {
                    let n = c.min(b0 + bn - r0);
                    norm_quant(r0, n, &b.norm1, 0, 1)?;
                    pr.time(dev, "gemm q", || self.gemm(run.xq.ptr, run.xs.ptr, n, &b.q, 0, 0, 0, 0, run.big.ptr))?;
                    let qo = ((r0 - b0) * HEADS) as u64;
                    pr.time(dev, "qk norm+rope+quant", || self.head_nrq(run.big.ptr, INNER, n, &b.q_norm, run.rope.ptr + (r0 * 96 * 2) as u64, 0, run.q8.ptr + qo * 128, run.sq.ptr + qo * 4))?;
                    if let (Some(v), Some(g)) = (sparse, gate) {
                        if gate_w.is_none() {
                            gate_w = Some(g.acquire(li)?);
                        }
                        let w = gate_w.as_ref().unwrap();
                        pr.time(dev, "gemm gate", || self.gemm(run.xq.ptr, run.xs.ptr, n, w, 0, 0, 0, 0, v.gate_rows(r0 - b0, INNER)))?;
                    }
                }
                match sparse {
                    Some(v) => {
                        pr.time(dev, "vsa select", || v.select(dev, run.q8.ptr, run.sq.ptr, b0, bn, HEADS, attn_scale))?;
                        if std::env::var("LOKI_VSA_STATS").is_ok() && li % 10 == 0 {
                            let (list, cnt) = v.lists(dev)?;
                            let nb = bn.div_ceil(256);
                            let (mut uni, mut per) = (0usize, 0usize);
                            for i in 0..nb * HEADS {
                                let n = cnt[i] as usize;
                                uni += n;
                                per += list[i * v.tiles..i * v.tiles + n].iter().map(|e| ((*e as u32) >> 24).count_ones() as usize).sum::<usize>();
                            }
                            crate::info!("  vsa stats layer {li} rows {b0}+{bn}: union {:.1} tiles/block, per query tile {:.1} of {}", uni as f64 / (nb * HEADS) as f64, per as f64 / (4 * nb * HEADS) as f64, v.tiles);
                        }
                        pr.time(dev, "attention", || v.attention(dev, &self.attn_params(run, bn, run.attn_out.ptr), bn, HEADS, ATTN_V6_SMEM))?;
                        pr.time(dev, "vsa coarse", || v.add_coarse(dev, run.attn_out.ptr, bn, INNER))?;
                    }
                    None => pr.time(dev, "attention", || self.attention(run, bn, run.attn_out.ptr))?,
                }
                for r0 in (b0..b0 + bn).step_by(c) {
                    let n = c.min(b0 + bn - r0);
                    let xr = run.x.ptr + (r0 * row_bytes) as u64;
                    let mr = run.modrow.ptr + (r0 * 4) as u64;
                    let attn = view(&run.attn_out, (r0 - b0) * INNER * 2, DType::BF16, &[n, INNER]);
                    let xq_a = view(&run.xq, 0, DType::I8, &[n, INNER]);
                    pr.time(dev, "quant", || ops::quant_rows(dev, &attn, QuantAct::None, None, 0.0, &xq_a, &run.xs))?;
                    pr.time(dev, "gemm out", || self.gemm(run.xq.ptr, run.xs.ptr, n, &b.out, 4, xr, modtab + (2 * HIDDEN * 4) as u64, mr, xr))?;
                    norm_quant(r0, n, &b.norm2, 3, 4)?;
                    pr.time(dev, "gemm fc1", || self.gemm(run.xq.ptr, run.xs.ptr, n, &fc1, 3, 0, 0, 0, run.big.ptr))?;
                    let h = view(&run.big, 0, DType::BF16, &[n, FFN]);
                    let xq_h = view(&run.xq, 0, DType::I8, &[n, FFN]);
                    pr.time(dev, "quant", || ops::quant_rows(dev, &h, QuantAct::None, None, 0.0, &xq_h, &run.xs))?;
                    pr.time(dev, "gemm fc2", || self.gemm(run.xq.ptr, run.xs.ptr, n, &b.fc2, 4, xr, modtab + (5 * HIDDEN * 4) as u64, mr, xr))?;
                }
            }
            if let Some(g) = gate {
                g.release(li)?;
            }
            if run.snap_layers.contains(&li) {
                let v = run.x.to_f32_vec(dev)?;
                run.snapshots.push((li, v));
            }
            if std::env::var_os("LOKI_DEBUG_LAYERS").is_some() && !DEBUG_LAYERS_DONE.load(std::sync::atomic::Ordering::Relaxed) {
                // diagnostics: mean |x| of the text rows and of each target video frame's rows, first forward only
                dev.sync()?;
                let v = run.x.to_f32_vec(dev)?;
                let mag = |r0: usize, r1: usize| v[r0 * HIDDEN..r1 * HIDDEN].iter().map(|x| x.abs() as f64).sum::<f64>() / ((r1 - r0) * HIDDEN).max(1) as f64;
                let per = (seq - run.v0) / run.lt.max(1);
                let mut s = format!("layer {li}: text {:.2} | video", mag(0, run.text_len));
                for f in 0..run.lt {
                    s += &format!(" {:.2}", mag(run.v0 + f * per, run.v0 + (f + 1) * per));
                }
                crate::info!("{s}");
                if li + 1 == self.blocks.len() {
                    DEBUG_LAYERS_DONE.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }

        // ---- final layer (video rows, then audio rows), chunked through `big` as f32 scratch
        self.set_pdd_heads(run, s_v)?;
        let coef = 1.0 + (audio_scale - 1.0) * s_a;
        pr.time(dev, "final", || {
            let vmap = run.vsa.as_ref().map_or(0, |v| v.vmap.ptr);
            let mut streams = vec![(run.v0, run.n_video, true)];
            if audio.is_some() {
                streams.push((run.a0, 2 * ta, false));
            }
            for (start, rows, video) in streams {
                let cls_i = if video { 0 } else { 1 };
                let shift = run.fmod.ptr + ((cls_i * 2) * HIDDEN * 4) as u64;
                let scale = run.fmod.ptr + ((cls_i * 2 + 1) * HIDDEN * 4) as u64;
                // f32 rows that fit in `big` ([chunk, 2 * INNER] bf16: 4/3 of `chunk` rows). This was 2 * chunk, which
                // wrote half a buffer past `big`'s end: harmless while the next allocations were spent scratch, but
                // depending on the pool's layout (free VRAM -> chunk size, prompt length) it hit live run tensors and
                // whole runs of latent frames came back undenoised (colored noise).
                let fc = (run.big.bytes() / (HIDDEN * 4)).max(1);
                let mut r = 0;
                while r < rows {
                    let n = fc.min(rows - r);
                    // video rows in tile order are gathered back through the map
                    let (src, map) = if video && vmap != 0 { (run.x.ptr, vmap + (r * 4) as u64) } else { (run.x.ptr + ((start + r) * row_bytes) as u64, 0) };
                    dev.launch(
                        "k_h3_final_mod",
                        (n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &[Arg::Ptr(src), Arg::I32(n as i32), Arg::I32(HIDDEN as i32), Arg::Ptr(self.fin_norm.ptr), Arg::F32(EPS), Arg::Ptr(shift), Arg::Ptr(scale), Arg::Ptr(run.big.ptr), Arg::Ptr(map)],
                    )?;
                    let (w, bias, no, kind, t) = match (video, &self.aout) {
                        (false, Some((aw, ab))) => (aw, ab, 32, 1, ta),
                        _ => (&self.vout_w, &self.vout_b, 96, 0, lt),
                    };
                    let (yp, alpha, beta, out) = match (video, audio) {
                        (false, Some((x_audio, out_audio))) => (x_audio.ptr, 1.0 - audio_scale, coef, out_audio),
                        _ => (0u64, 0.0f32, 1.0f32, out_video),
                    };
                    dev.launch(
                        "k_h3_head",
                        (((n + 63) / 64) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &[Arg::Ptr(run.big.ptr), Arg::I32(n as i32), Arg::I32(HIDDEN as i32), Arg::Ptr(w.ptr), Arg::Ptr(bias.ptr), Arg::I32(no), Arg::I32(kind), Arg::I32(t as i32), Arg::I32(lh as i32), Arg::I32(lw as i32), Arg::I32(r as i32), Arg::Ptr(yp), Arg::F32(carry), Arg::F32(alpha), Arg::F32(beta), Arg::Ptr(out.ptr)],
                    )?;
                    r += n;
                }
            }
            Ok(())
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_linears_quantize_like_convrot() {
        // bf16 rows -> the reference H256 rotation + per-row absmax int8 (what ComfyUI's ConvRot files hold)
        let (n, k) = (37, 512);
        let x: Vec<f32> = (0..n * k).map(|i| half::bf16::from_f32(((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * (1.0 + (i / k) as f32)).to_f32()).collect();
        let src: Vec<u8> = x.iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes()).collect();
        let (w, s) = quantize_convrot(&src, true, n, k);
        let (wq, ws) = crate::reference::quant_rows_i8(&crate::reference::hadamard256_rows(&x, k), k);
        let scales: Vec<f32> = s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        for r in 0..n {
            assert!((scales[r] - ws[r]).abs() <= ws[r] * 1e-5, "row {r} scale {} vs {}", scales[r], ws[r]);
        }
        let off = w.iter().zip(&wq).filter(|(a, b)| (**a as i8 as i32 - **b as i32).abs() > 1).count();
        assert_eq!(off, 0, "int8 values off by more than one step");
        // and dequantized, un-rotated rows come back close to the input
        let deq: Vec<f32> = (0..n * k).map(|i| w[i] as i8 as f32 * scales[i / k]).collect();
        let back = crate::reference::hadamard256_rows(&deq, k);
        for r in 0..n {
            let (a, b) = (&x[r * k..(r + 1) * k], &back[r * k..(r + 1) * k]);
            let dot: f32 = a.iter().zip(b).map(|(p, q)| p * q).sum();
            let cos = dot / (a.iter().map(|v| v * v).sum::<f32>().sqrt() * b.iter().map(|v| v * v).sum::<f32>().sqrt());
            assert!(cos > 0.999, "row {r}: cos {cos}");
        }
    }

    #[test]
    fn pdd_span_follows_the_step_grid() {
        // FastH3: 32 heads, 8 steps on the shift-12 `simple` schedule -> each step owns 4 heads
        let sig = crate::sampler::simple_sigmas(8, 12.0);
        for i in 0..8 {
            assert_eq!(pdd_span(32, &sig, sig[i], 12.0), (4 * i, 4 * i + 4), "step {i}");
        }
        // other step counts still tile the bank
        let sig = crate::sampler::simple_sigmas(4, 12.0);
        assert_eq!(pdd_span(32, &sig, sig[3], 12.0), (24, 32));
        let sig = crate::sampler::simple_sigmas(64, 12.0);
        let (a, b) = pdd_span(32, &sig, sig[1], 12.0);
        assert!(b == a + 1 && a <= 1);
    }

    #[test]
    fn pdd_weights_are_normalized_dt() {
        let w = pdd_weights(32, 4, 8, 12.0);
        assert_eq!(w.len(), 4);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // dt grows towards sigma 0 on a shift-12 grid at the high-noise end
        assert!(w.windows(2).all(|p| p[0] < p[1]));
        let w = pdd_weights(32, 0, 4, 1.0);
        assert!(w.iter().all(|x| (x - 0.25).abs() < 1e-12), "unshifted grid = uniform weights");
    }

    #[test]
    fn pdd_blend_adds_weighted_offsets_to_head0() {
        // 3 heads of 1 row x 2: head0 = [1, 2], offsets [10, 20], [100, 200]
        let w = [1.0, 2.0, 10.0, 20.0, 100.0, 200.0];
        let b = [0.5, 1.0, 2.0];
        let (hw, hb) = pdd_blend(&w, &b, 1, 2, 0, &[0.5, 0.5]); // heads 0..2: offset0 is zero
        assert_eq!((hw, hb), (vec![6.0, 12.0], vec![1.0]));
        let (hw, hb) = pdd_blend(&w, &b, 1, 2, 1, &[0.25, 0.75]); // heads 1..3
        assert_eq!((hw, hb), (vec![1.0 + 2.5 + 75.0, 2.0 + 5.0 + 150.0], vec![0.5 + 0.25 + 1.5]));
    }
}

/// LOKI_DEBUG_LAYERS: the per-layer magnitudes are printed for the first forward only.
static DEBUG_LAYERS_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
