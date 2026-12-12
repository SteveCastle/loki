//! P3b: optimizer kernels (ports of loki-tune's): AdamW with decoupled weight decay and bias correction on f32
//! parameters, and the sum of squares for gradient-norm clipping. The bf16 casts of the LoRA weights are
//! `bwd_lora::LoraSet::cast` (k_lora_cast).
use anyhow::Result;
use loki_scribe::cuda::{Arg, Device};
use loki_scribe::tensor::{DType, Tensor};

/// Sum of squares of `n` f32 values at `x` (f64 sum of per-block f32 partials).
pub fn sumsq(dev: &Device, x: u64, n: usize) -> Result<f64> {
    let blocks = n.div_ceil(256).clamp(1, 4096);
    let partial = Tensor::new(dev, DType::F32, &[blocks])?;
    dev.launch("k_opt_sumsq", (blocks as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(x), Arg::Ptr(partial.ptr), Arg::I64(n as i64)])?;
    Ok(partial.to_f32_vec(dev)?.iter().map(|&x| x as f64).sum())
}

/// One AdamW step over `n` parameters: g *= gscale (then cleared), m = b1 m + (1-b1) g, v = b2 v + (1-b2) g^2,
/// p = p (1 - lr wd) - lr (m / (1 - b1^step)) / (sqrt(v / (1 - b2^step)) + eps). `step` counts from 1.
#[allow(clippy::too_many_arguments)]
pub fn adamw(dev: &Device, p: u64, g: u64, m: u64, v: u64, n: usize, lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, step: usize, gscale: f32) -> Result<()> {
    let bc1 = 1.0 - b1.powi(step.max(1) as i32);
    let bc2 = 1.0 - b2.powi(step.max(1) as i32);
    dev.launch_n("k_opt_adamw", n, &[Arg::Ptr(p), Arg::Ptr(g), Arg::Ptr(m), Arg::Ptr(v), Arg::I64(n as i64), Arg::F32(lr), Arg::F32(b1), Arg::F32(b2), Arg::F32(eps), Arg::F32(wd), Arg::F32(bc1), Arg::F32(bc2), Arg::F32(gscale)])
}

/// y += x over `n` f32 values.
pub fn add_f32(dev: &Device, y: u64, x: u64, n: usize) -> Result<()> {
    dev.launch_n("k_bwd_add_f32", n, &[Arg::Ptr(y), Arg::Ptr(x), Arg::I64(n as i64)])
}
