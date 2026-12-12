//! Backward of the Gated DeltaNet sequence mixer (30 of Qwen4's 40 layers), kernels in `kernels/gdn_bwd.cu`.
//!
//! Scope: from the grad of the gated-RMSNorm output `y` (= the `ssm_out` linear's input; dX through `ssm_out` and
//! its LoRA grads are P3b's) back to the grads of the two projections' outputs: `qkvz` (the `attn_qkv_gate` output,
//! conv input | z) and `ba` (the `ssm_beta_alpha` output). Frozen here: conv weight, dt_bias, A, the norm weight.
//!
//! # What the backward needs from the forward (P4 recomputes the block from its saved input)
//!
//! | input | shape | where the forward has it (fwd.rs `Mixer::Gdn`) |
//! |---|---|---|
//! | `qkvz` | f32 [T, 12288] | `qz` (sc.big), the `attn_qkv_gate` output: conv input (cols 0..8192) and z (8192..) |
//! | `ba`   | f32 [T, 64]    | `bab` (sc.ab), the raw `ssm_beta_alpha` output (beta_raw 32, alpha_raw 32) |
//! | `cv`   | f32 [T, 8192]  | `cv` after `k_l2norm_heads`: q, k L2-normalized, v (the input of `k_gdn`) |
//! | `g`    | f32 [T, 32]    | `al` after `k_gdn_gates` (log decay) |
//! | `beta` | f32 [T, 32]    | `be` after `k_gdn_gates` (sigmoid'ed) |
//! | `o`    | f32 [T, 4096]  | `o`, the `k_gdn` output (gated-norm input) |
//!
//! Nothing else is saved: the conv + SiLU pre-norm values are recomputed from `qkvz` (4 FMAs per element), the
//! recurrent state from `cv`, `g`, `beta` (the backward kernel reruns the forward scan, see below). Note fwd.rs
//! reuses `sc.cv` for `y` after the scan, so P4 must keep `cv` (or rerun conv + L2 norm) before calling this.
//!
//! # The recurrence backward (`k_gdn_bwd`)
//!
//! Strategy: reverse-time scan with state checkpoints, recompute within chunks; exact reverse-mode of the
//! sequential recurrence `k_gdn` runs (same f32 `__expf`/`fmaf` forms), rather than HF/FLA's chunked WY/UT
//! formulation. Why: (1) every value column j of the 128 x 128 state evolves independently (kv_j, delta_j and S[:, j]
//! only involve column j), so the scan parallelizes over (v-head, column group) with no cross-block traffic, and
//! one 256-thread block per (head, 64 columns) keeps its slice of S and dS in registers; (2) it is the gradient of
//! exactly the function the forward computes (no triangular solves, no exp(cumsum) differences that can overflow);
//! (3) the per-layer cost (~5 ms at T = 2048 on a 4090, ~2x the forward scan, see `bwd_check_mix bench`) is small
//! next to the MoE.
//! Phase 1 reruns the forward scan and stores each block's state slice at every chunk start (GDN_CH = 16 tokens);
//! phase 2 walks the chunks backwards: reload the checkpoint, recompute the chunk's 16 states into a per-block
//! scratch (512 KB per block, 32 MB total: stays in L2), then step backwards through the chunk. (CH = 32 halves the
//! checkpoints but its 64 MB scratch spills out of L2: 6.9 ms instead of 4.9 ms per layer.) Per-step sums
//! over a block's columns (dq, dk, dg, dbeta) go to fixed partial slots, reduced in a fixed order by
//! `k_gdn_bwd_reduce` (deterministic, no atomics).
//!
//! VRAM at T = 2048 (`GdnBwd::new(2048)`): checkpoints 256 MiB + chunk scratch 32 MiB + partials 129 MiB + do / dcv /
//! dg / dbeta 97 MiB = 513.5 MiB (scales linearly with T except the 32 MiB scratch).
use anyhow::{ensure, Result};
use loki_scribe::cuda::{Arg, Device};
use loki_scribe::ops::view;
use loki_scribe::qwen4::Config;
use loki_scribe::tensor::{DType, Tensor};

/// tokens per checkpoint chunk (GDN_CH in gdn_bwd.cu)
pub const CH: usize = 16;
/// column groups (blocks) per v-head (GDN_NCG)
pub const NCG: usize = 2;
/// dynamic shared memory of k_gdn_bwd: q, k [CH][144] + v, do, kv, delta [CH][64] + a, beta [CH] + 2x8x256 + 2x8x2
/// (CH = 16: 52,864 bytes)
pub const GDN_BWD_SMEM: u32 = ((2 * CH * 144 + 4 * CH * 64 + 2 * CH + 2 * 8 * 256 + 2 * 8 * 2) * 4) as u32;

/// The DeltaNet dimensions (Qwen4-35B-A3B: 32 v-heads, 16 k-heads, head dim 128).
#[derive(Clone, Copy, Debug)]
pub struct GdnDims {
    /// v-heads (32)
    pub hv: usize,
    /// q/k heads (16); v-head h reads q/k head h % nk
    pub nk: usize,
    pub eps: f32,
}

impl GdnDims {
    pub fn from_config(c: &Config) -> GdnDims {
        assert_eq!(c.d_state, 128, "the DeltaNet kernels assume head dim 128");
        assert_eq!(c.d_inner, c.n_vhead * 128);
        GdnDims { hv: c.n_vhead, nk: c.n_kgroup, eps: c.eps }
    }
    pub fn qwen4() -> GdnDims {
        GdnDims { hv: 32, nk: 16, eps: 1e-6 }
    }
    /// conv channels q | k | v (8192)
    pub fn conv_ch(&self) -> usize {
        2 * self.nk * 128 + self.hv * 128
    }
    /// value width = z width = gated-norm width (4096)
    pub fn d_inner(&self) -> usize {
        self.hv * 128
    }
    /// row stride of the qkvz projection output (12288)
    pub fn ld_qkvz(&self) -> usize {
        self.conv_ch() + self.d_inner()
    }
}

/// The frozen per-layer weights the backward reads (all f32, from `Mixer::Gdn`).
pub struct GdnWeights<'a> {
    /// [conv_ch, 4] (`conv`)
    pub conv: &'a Tensor,
    /// [hv] (`dt`)
    pub dt_bias: &'a Tensor,
    /// [hv] (`a`, = -exp(A_log))
    pub a: &'a Tensor,
    /// [128] (`norm`)
    pub norm: &'a Tensor,
}

/// The forward intermediates (see the module doc), all f32 device tensors with T rows.
pub struct GdnSaved<'a> {
    pub qkvz: &'a Tensor,
    pub ba: &'a Tensor,
    pub cv: &'a Tensor,
    pub g: &'a Tensor,
    pub beta: &'a Tensor,
    pub o: &'a Tensor,
}

/// Scratch for sequences of up to `max_rows` rows.
pub struct GdnBwd {
    pub dims: GdnDims,
    pub max_rows: usize,
    /// grad of the recurrence output o [T, d_inner]
    pub dout: Tensor,
    /// grad of the conv output (q, k after L2 backward; v) [T, conv_ch]
    pub dcv: Tensor,
    /// [T, hv] each
    pub dg: Tensor,
    pub dbeta: Tensor,
    pqk: Tensor,
    pgb: Tensor,
    ckpt: Tensor,
    scr: Tensor,
}

impl GdnBwd {
    pub fn init(dev: &Device) -> Result<()> {
        dev.set_max_smem("k_gdn_bwd", GDN_BWD_SMEM)
    }

    /// Scratch bytes for `max_rows` rows when carved from an arena (`in_arena`).
    pub fn arena_bytes(dims: GdnDims, max_rows: usize) -> usize {
        let r = max_rows.max(1);
        let al = |n: usize| (n * 4 + 255) / 256 * 256;
        let nch = (r + CH - 1) / CH;
        let blocks = dims.hv * NCG;
        al(r * dims.d_inner()) + al(r * dims.conv_ch()) + 2 * al(r * dims.hv) + al(NCG * r * dims.hv * 256) + al(NCG * r * dims.hv * 2) + al(blocks * nch * 32 * 256) + al(blocks * CH * 32 * 256)
    }

    /// The scratch as views into `arena` (U8, >= `arena_bytes`), e.g. a region shared with other backward scratch.
    pub fn in_arena(dims: GdnDims, max_rows: usize, arena: &Tensor) -> Result<GdnBwd> {
        let r = max_rows.max(1);
        ensure!(arena.dtype == DType::U8 && arena.bytes() >= Self::arena_bytes(dims, r), "GDN backward: arena too small");
        let nch = (r + CH - 1) / CH;
        let blocks = dims.hv * NCG;
        let mut a = crate::bwd_linear::Carve::new(arena);
        Ok(GdnBwd {
            dims,
            max_rows: r,
            dout: a.f32(&[r * dims.d_inner()]),
            dcv: a.f32(&[r * dims.conv_ch()]),
            dg: a.f32(&[r * dims.hv]),
            dbeta: a.f32(&[r * dims.hv]),
            pqk: a.f32(&[NCG * r * dims.hv * 256]),
            pgb: a.f32(&[NCG * r * dims.hv * 2]),
            ckpt: a.f32(&[blocks * nch * 32 * 256]),
            scr: a.f32(&[blocks * CH * 32 * 256]),
        })
    }

    pub fn new(dev: &Device, dims: GdnDims, max_rows: usize) -> Result<GdnBwd> {
        let r = max_rows.max(1);
        let f = |n: usize| Tensor::new(dev, DType::F32, &[n]);
        let nch = (r + CH - 1) / CH;
        let blocks = dims.hv * NCG;
        Ok(GdnBwd {
            dims,
            max_rows: r,
            dout: f(r * dims.d_inner())?,
            dcv: f(r * dims.conv_ch())?,
            dg: f(r * dims.hv)?,
            dbeta: f(r * dims.hv)?,
            pqk: f(NCG * r * dims.hv * 256)?,
            pgb: f(NCG * r * dims.hv * 2)?,
            ckpt: f(blocks * nch * 32 * 256)?,
            scr: f(blocks * CH * 32 * 256)?,
        })
    }

    pub fn bytes(&self) -> usize {
        [&self.dout, &self.dcv, &self.dg, &self.dbeta, &self.pqk, &self.pgb, &self.ckpt, &self.scr].iter().map(|t| t.bytes()).sum()
    }

    /// The whole DeltaNet mixer backward for one sequence of `t` rows:
    /// `dy` f32 [t, d_inner] (grad of the gated-RMSNorm output) ->
    /// `dqkvz` f32 [t, ld_qkvz] (grad of the attn_qkv_gate output; fully overwritten) and
    /// `dba` f32 [t, 2*hv] (grad of the ssm_beta_alpha output, beta_raw | alpha_raw; fully overwritten).
    /// Also leaves dg, dbeta, dout, dcv in the scratch (for checks).
    pub fn backward(&self, dev: &Device, w: &GdnWeights, s: &GdnSaved, dy: &Tensor, t: usize, dqkvz: &Tensor, dba: &Tensor) -> Result<()> {
        let d = &self.dims;
        ensure!(t >= 1 && t <= self.max_rows, "GDN backward: {t} rows, scratch for {}", self.max_rows);
        let (cc, di, ld, hv) = (d.conv_ch(), d.d_inner(), d.ld_qkvz(), d.hv);
        for (x, n, name) in [(s.qkvz, t * ld, "qkvz"), (s.ba, t * 2 * hv, "ba"), (s.cv, t * cc, "cv"), (s.g, t * hv, "g"), (s.beta, t * hv, "beta"), (s.o, t * di, "o"), (dy, t * di, "dy"), (dqkvz, t * ld, "dqkvz"), (dba, t * 2 * hv, "dba")] {
            ensure!(x.dtype == DType::F32 && x.numel() >= n, "GDN backward: {name} must be f32 with >= {n} elements");
        }
        self.gated_norm_bwd(dev, w, s, dy, t, dqkvz)?;
        self.recurrence_bwd(dev, s.cv, s.g, s.beta, t)?;
        self.gates_bwd(dev, w, s.ba, t, dba)?;
        self.l2_conv_bwd(dev, w, s.qkvz, t, dqkvz)
    }

    /// 1. gated RMSNorm: dy -> self.dout (grad of o) and dz into dqkvz cols conv_ch..
    pub fn gated_norm_bwd(&self, dev: &Device, w: &GdnWeights, s: &GdnSaved, dy: &Tensor, t: usize, dqkvz: &Tensor) -> Result<()> {
        let d = &self.dims;
        let (cc, ld, hv) = (d.conv_ch(), d.ld_qkvz(), d.hv);
        dev.launch_n(
            "k_gated_rmsnorm_sig_bwd",
            t * hv * 32,
            &[Arg::Ptr(s.o.ptr), Arg::Ptr(s.qkvz.ptr + (cc * 4) as u64), Arg::I32(ld as i32), Arg::Ptr(w.norm.ptr), Arg::Ptr(dy.ptr), Arg::Ptr(self.dout.ptr), Arg::Ptr(dqkvz.ptr + (cc * 4) as u64), Arg::I32(ld as i32), Arg::I32(t as i32), Arg::I32(hv as i32), Arg::F32(d.eps)],
        )
    }

    /// 2. the recurrence: self.dout -> self.dcv (dq, dk, dv; q / k grads w.r.t. the L2-normalized values), self.dg,
    /// self.dbeta. `cv` [t, conv_ch], `g`, `beta` [t, hv] as the forward left them.
    pub fn recurrence_bwd(&self, dev: &Device, cv: &Tensor, g: &Tensor, beta: &Tensor, t: usize) -> Result<()> {
        let d = &self.dims;
        let (cc, hv) = (d.conv_ch(), d.hv);
        let scale = 1.0 / (128f32).sqrt();
        dev.launch(
            "k_gdn_bwd",
            (hv as u32, NCG as u32, 1),
            (256, 1, 1),
            GDN_BWD_SMEM,
            &[Arg::Ptr(cv.ptr), Arg::I32(cc as i32), Arg::Ptr(g.ptr), Arg::Ptr(beta.ptr), Arg::Ptr(self.dout.ptr), Arg::Ptr(self.dcv.ptr), Arg::Ptr(self.pqk.ptr), Arg::Ptr(self.pgb.ptr), Arg::Ptr(self.ckpt.ptr), Arg::Ptr(self.scr.ptr), Arg::I32(t as i32), Arg::I32(hv as i32), Arg::I32(d.nk as i32), Arg::F32(scale)],
        )?;
        dev.launch_n(
            "k_gdn_bwd_reduce",
            t * d.nk * 256,
            &[Arg::Ptr(self.pqk.ptr), Arg::Ptr(self.pgb.ptr), Arg::Ptr(self.dcv.ptr), Arg::I32(cc as i32), Arg::Ptr(self.dg.ptr), Arg::Ptr(self.dbeta.ptr), Arg::I32(t as i32), Arg::I32(hv as i32), Arg::I32(d.nk as i32)],
        )
    }

    /// 3. gates: self.dg, self.dbeta -> dba [t, 2*hv] (beta_raw | alpha_raw). `ba` = the raw projection output.
    pub fn gates_bwd(&self, dev: &Device, w: &GdnWeights, ba: &Tensor, t: usize, dba: &Tensor) -> Result<()> {
        let hv = self.dims.hv;
        dev.launch_n("k_gdn_gates_bwd", t * hv, &[Arg::Ptr(ba.ptr), Arg::Ptr(w.dt_bias.ptr), Arg::Ptr(w.a.ptr), Arg::Ptr(self.dg.ptr), Arg::Ptr(self.dbeta.ptr), Arg::Ptr(dba.ptr), Arg::I32(t as i32), Arg::I32(hv as i32)])
    }

    /// 4. + 5. L2 norm of q, k (in place on self.dcv), then conv + SiLU: self.dcv -> dqkvz cols 0..conv_ch.
    pub fn l2_conv_bwd(&self, dev: &Device, w: &GdnWeights, qkvz: &Tensor, t: usize, dqkvz: &Tensor) -> Result<()> {
        let d = &self.dims;
        let (cc, ld) = (d.conv_ch(), d.ld_qkvz());
        dev.launch_n("k_gdn_l2_bwd", t * 2 * d.nk * 32, &[Arg::Ptr(qkvz.ptr), Arg::I32(ld as i32), Arg::Ptr(w.conv.ptr), Arg::Ptr(self.dcv.ptr), Arg::I32(cc as i32), Arg::I32(t as i32), Arg::I32((2 * d.nk) as i32), Arg::F32(d.eps)])?;
        dev.launch(
            "k_conv_silu_bwd",
            (((cc + 255) / 256) as u32, ((t + 63) / 64) as u32, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(qkvz.ptr), Arg::I32(ld as i32), Arg::Ptr(w.conv.ptr), Arg::Ptr(self.dcv.ptr), Arg::I32(cc as i32), Arg::Ptr(dqkvz.ptr), Arg::I32(ld as i32), Arg::I32(t as i32), Arg::I32(cc as i32)],
        )
    }

    /// The f32 [t, cols] views of the scratch outputs (checks).
    pub fn dcv_view(&self, t: usize) -> Tensor {
        view(&self.dcv, DType::F32, &[t, self.dims.conv_ch()])
    }
}
