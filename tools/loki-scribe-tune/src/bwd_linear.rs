//! P3b: the backward context (`Bwd`: device, dimensions, bounded scratch) and input gradients through frozen
//! linears.
//!
//! A frozen linear y = x W^T (x bf16 [M, K], W [N, K] quantized or bf16, f32 accumulation) has dx = dy W. The
//! tensor-core GEMM computes C = A B^T, so `dx_frozen` dequantizes W **transposed** (k_dequant_t_*: W^T [K, N] bf16,
//! the same bf16 values the forward's k_dequant_* produces) into the `wt` scratch and runs dx = dy (W^T)^T with
//! dy rounded to bf16 (f32 accumulation, optional add-to-dx epilogue). `dequant_t` also handles row ranges (an expert's
//! rows of a stacked [n_expert * N, K] tensor, `bf16_rows`' counterpart) and side-by-side placement (gate | up).
//!
//! Scratch is bounded and allocated once (`Bwd::new`): `wt` / `wn` hold one dequantized weight (transposed / as stored)
//! of at most max(widest trunk linear, 16384 vocab rows x E) values, `dyb` one bf16 dY of [max_rows, widest N], and
//! one arena for the per-op intermediates (reused by every op: the ops run one after another on the stream).
use crate::fwd::{MAX_ROWS, VOCAB_CHUNK};
use anyhow::{ensure, Result};
use loki_scribe::cuda::{Arg, Device};
use loki_scribe::ops::{self, view, view_at, Epi};
use loki_scribe::quant::{Kind, Linear};
use loki_scribe::qwen4::Config;
use loki_scribe::tensor::{DType, Tensor};
use std::sync::Arc;

/// Largest LoRA rank the backward's t / dt scratch takes (the trainer uses 16).
pub const MAX_LORA_RANK: usize = 256;

pub struct Bwd {
    pub dev: Arc<Device>,
    pub c: Config,
    pub max_rows: usize,
    /// bf16 W^T of one frozen linear (dx GEMM operand)
    pub(crate) wt: Tensor,
    /// bf16 W as stored, for the recomputes inside the ops (hc mixer, experts, LM-head chunks)
    pub(crate) wn: Tensor,
    /// bf16 dY operand [max_rows, widest N]
    pub(crate) dyb: Tensor,
    /// per-op intermediates (see `Carve`)
    arena: Tensor,
    /// LoRA t = x A^T and dt (bf16 [max_rows, MAX_LORA_RANK] each)
    pub(crate) lt: Tensor,
    pub(crate) ldt: Tensor,
}

/// Sequential carving of the arena into typed views (256-byte aligned).
pub(crate) struct Carve<'a> {
    arena: &'a Tensor,
    off: usize,
}

impl<'a> Carve<'a> {
    /// Carve views out of `arena` (U8) from offset 0.
    pub fn new(arena: &'a Tensor) -> Carve<'a> {
        Carve { arena, off: 0 }
    }
    pub fn t(&mut self, dtype: DType, shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        let bytes = (n * dtype.size() + 255) / 256 * 256;
        assert!(self.off + bytes <= self.arena.bytes(), "P3b arena too small ({} + {} > {})", self.off, bytes, self.arena.bytes());
        let t = view_at(self.arena, self.off, dtype, shape);
        self.off += bytes;
        t
    }
    pub fn f32(&mut self, shape: &[usize]) -> Tensor {
        self.t(DType::F32, shape)
    }
    pub fn bf16(&mut self, shape: &[usize]) -> Tensor {
        self.t(DType::BF16, shape)
    }
    pub fn i32(&mut self, shape: &[usize]) -> Tensor {
        self.t(DType::I32, shape)
    }
}

pub(crate) fn kind_tag(k: Kind) -> &'static str {
    match k {
        Kind::Q4K => "q4k",
        Kind::Q5K => "q5k",
        Kind::Q6K => "q6k",
        Kind::Q80 => "q80",
        Kind::IQ3S => "iq3s",
        Kind::IQ4XS => "iq4xs",
        Kind::Bf16 => "bf16",
    }
}

/// Bytes of one weight row of `l` on the GPU.
fn row_bytes(l: &Linear) -> usize {
    if l.kind == Kind::Bf16 {
        l.k * 2
    } else {
        l.row_bytes()
    }
}

/// W^T of rows row0 .. row0+rows of `l` into `out` (bf16): out[k * ldo + col0 + j] = W[row0 + j, k].
pub fn dequant_t(dev: &Device, l: &Linear, row0: usize, rows: usize, out: &Tensor, ldo: usize, col0: usize) -> Result<()> {
    ensure!(row0 + rows <= l.n && rows > 0, "dequant_t: rows {row0}+{rows} of {}", l.n);
    ensure!(l.k % 128 == 0, "dequant_t: K = {} is not a multiple of 128", l.k);
    ensure!(col0 + rows <= ldo && out.dtype == DType::BF16, "dequant_t: placement");
    ensure!((l.k - 1) * ldo + col0 + rows <= out.buf.len / 2 - ((out.ptr - out.buf.ptr()) / 2) as usize, "dequant_t: output buffer too small");
    let name = format!("k_dequant_t_{}", kind_tag(l.kind));
    let w = l.w.ptr + (row0 * row_bytes(l)) as u64;
    dev.launch(
        &name,
        ((l.k / 128) as u32, rows.div_ceil(64) as u32, 1),
        (256, 1, 1),
        0,
        &[Arg::Ptr(w), Arg::I32(rows as i32), Arg::I32(l.k as i32), Arg::Ptr(out.ptr + (col0 * 2) as u64), Arg::I64(ldo as i64)],
    )
}

/// Widest dequantized weight any op needs at once (values).
fn widest(c: &Config) -> usize {
    let e = c.n_embd;
    let h256 = c.n_head * c.head_dim;
    [(c.conv_ch() + c.d_inner) * e, 2 * h256 * e, c.d_inner * e, h256 * e, c.hcw() * (c.hc_lr + 8), 2 * c.ff_exp * e, c.ff_sh * e, VOCAB_CHUNK * e].into_iter().max().unwrap()
}

impl Bwd {
    /// Backward scratch for sequences of up to `max_rows` (<= MAX_ROWS) tokens.
    pub fn new(dev: &Arc<Device>, c: &Config, max_rows: usize) -> Result<Bwd> {
        ensure!(max_rows >= 1 && max_rows <= MAX_ROWS, "backward: {max_rows} rows (1..={MAX_ROWS})");
        let arena = Tensor::new(dev, DType::U8, &[Self::arena_bytes(c, max_rows)])?;
        Self::with_arena(dev, c, max_rows, arena)
    }

    /// `new` with the per-op arena supplied by the caller (U8, >= `arena_bytes(c, max_rows)`; P4 shares one region
    /// between it and the sequence-mixer backward's scratch, which never run at the same time).
    pub fn with_arena(dev: &Arc<Device>, c: &Config, max_rows: usize, arena: Tensor) -> Result<Bwd> {
        ensure!(max_rows >= 1 && max_rows <= MAX_ROWS, "backward: {max_rows} rows (1..={MAX_ROWS})");
        ensure!(arena.dtype == DType::U8 && arena.bytes() >= Self::arena_bytes(c, max_rows), "backward arena too small");
        let r = max_rows;
        let d = &**dev;
        let w = widest(c);
        let h256 = c.n_head * c.head_dim;
        let max_n = [c.conv_ch() + c.d_inner, 2 * h256, c.hcw(), c.n_embd, c.d_inner].into_iter().max().unwrap();
        Ok(Bwd {
            dev: dev.clone(),
            c: c.clone(),
            max_rows: r,
            wt: Tensor::new(d, DType::BF16, &[w])?,
            wn: Tensor::new(d, DType::BF16, &[w])?,
            dyb: Tensor::new(d, DType::BF16, &[r * max_n])?,
            arena,
            lt: Tensor::new(d, DType::BF16, &[r * MAX_LORA_RANK])?,
            ldt: Tensor::new(d, DType::BF16, &[r * MAX_LORA_RANK])?,
        })
    }

    /// Arena bytes for `r` rows: the largest op (hc mixer / LM head) plus alignment slack.
    pub fn arena_bytes(c: &Config, r: usize) -> usize {
        let (e, hcw, lr) = (c.n_embd, c.hcw(), c.hc_lr);
        let dn = (lr + c.hc + 7) / 8 * 8;
        let hc = r * (3 * hcw * 4 + hcw * 2 + dn * 4 + lr * 4 + lr * 2 + lr * 4 + dn * 2 + c.hc * 4);
        let head = r * (e * 2 + VOCAB_CHUNK * 4 + VOCAB_CHUNK * 2 + e * 4 + 6 * 4);
        let (f, fs) = (c.ff_exp, c.ff_sh);
        let moe = r * (e * 2 + 3 * fs * 4 + 2 * fs * 2 + fs * 4 + e * 4 + e * 2 + e * 2 + e * 2 + 2 * f * 2 + f * 4 + 2 * f * 2 + e * 4 + 4 * c.n_used * 4 + 3 * 4);
        hc.max(head).max(moe) + 64 * 256
    }

    /// Device bytes of this context's own scratch (without the arena).
    pub fn fixed_bytes(&self) -> usize {
        [&self.wt, &self.wn, &self.dyb, &self.lt, &self.ldt].iter().map(|t| t.bytes()).sum()
    }

    /// Device bytes of this context's scratch.
    pub fn scratch_bytes(&self) -> usize {
        [&self.wt, &self.wn, &self.dyb, &self.arena, &self.lt, &self.ldt].iter().map(|t| t.bytes()).sum()
    }

    pub(crate) fn carve(&self) -> Carve<'_> {
        Carve { arena: &self.arena, off: 0 }
    }

    /// dx (f32 [M, K]) = dy (bf16 [M, N]) . W (`acc`: dx += ...). W's own rows only (a padded linear's dy has its
    /// padding columns, which meet zero weight rows). The LoRA of `l`, if any, is not included (see `lora_bwd`).
    pub fn dx_frozen(&self, l: &Linear, dy: &Tensor, m: usize, dx: &Tensor, acc: bool) -> Result<()> {
        ensure!(dy.dtype == DType::BF16 && dy.numel() >= m * l.n, "dx_frozen: dy must be bf16 [{m}, {}]", l.n);
        ensure!(dx.dtype == DType::F32 && dx.numel() >= m * l.k, "dx_frozen: dx must be f32 [{m}, {}]", l.k);
        ensure!(l.n * l.k <= self.wt.numel(), "dx_frozen: weight {}x{} exceeds the W^T scratch", l.n, l.k);
        let wt = view(&self.wt, DType::BF16, &[l.k, l.n]);
        dequant_t(&self.dev, l, 0, l.n, &wt, l.n, 0)?;
        let a = view(dy, DType::BF16, &[m, l.n]);
        let o = view(dx, DType::F32, &[m, l.k]);
        ops::gemm_bf16(&self.dev, &a, &wt, None, ops::Act::None, if acc { Epi::AddRes(&o) } else { Epi::Store }, &o)
    }

    /// `dx_frozen` from an f32 dy (rounded to bf16 into the `dyb` scratch first).
    pub fn dx_frozen_f32(&self, l: &Linear, dy: &Tensor, m: usize, dx: &Tensor, acc: bool) -> Result<()> {
        let b = self.to_bf16(dy, m * l.n, &self.dyb)?;
        self.dx_frozen(l, &b, m, dx, acc)
    }

    /// bf16 copy of the first n values of an f32 tensor into `dst` (returned as a flat view).
    pub(crate) fn to_bf16(&self, src: &Tensor, n: usize, dst: &Tensor) -> Result<Tensor> {
        ensure!(src.dtype == DType::F32 && src.numel() >= n && dst.numel() >= n);
        let s = view(src, DType::F32, &[n]);
        let d = view(dst, DType::BF16, &[n]);
        ops::to_bf16(&self.dev, &s, &d)?;
        Ok(d)
    }

    /// out [m, N] f32 = x (bf16 [m, K]) . W^T, the forward's own dequantize + GEMM (no LoRA), into `wn`.
    pub(crate) fn lin_fwd(&self, l: &Linear, x: &Tensor, m: usize, out: &Tensor) -> Result<()> {
        ensure!(l.lora.borrow().is_none(), "P3b: this linear carries a LoRA, which its backward does not cover (LoRAs are supported on the mixer targets only)");
        let w = l.bf16(&self.dev, &self.wn)?;
        let a = view(x, DType::BF16, &[m, l.k]);
        let o = view(out, DType::F32, &[m, l.n]);
        ops::gemm_bf16(&self.dev, &a, &w, None, ops::Act::None, Epi::Store, &o)
    }
}
