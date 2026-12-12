//! P3b: hyper-connection backward (the mixers before each block and the head's `output_hc` mix, and the combine
//! after each block). See kernels/hc_bwd.cu for the forward being differentiated.
//!
//! `hc_mix_bwd` recomputes the mixer's forward from its input streams (grouped RMSNorm, the down GEMM, k_hc_lo, the
//! up GEMM: bitwise the forward's ops, two small GEMMs) and differentiates it; the only saved input is the streams.
//! The down / up weights are frozen: their input gradients go through `dx_frozen`.
use crate::bwd_linear::Bwd;
use anyhow::{ensure, Result};
use loki_scribe::cuda::Arg;
use loki_scribe::ops::{self, view};
use loki_scribe::qwen4::HcMix;
use loki_scribe::tensor::{DType, Tensor};

impl Bwd {
    /// The mixer's forward on `res` (f32 [m, hc*E], the mixer's input streams), as `Fwd::hc_mix` computes it:
    /// mix (f32 [m, E]) and, for a mixer with inject rows, the pre-sigmoid inject weights inj (f32 [m, hc]).
    /// For P4's recompute (the block output's combine needs inj).
    pub fn hc_mix_fwd(&self, mx: &HcMix, res: &Tensor, m: usize, mix: &Tensor, inj: Option<&Tensor>) -> Result<()> {
        let c = &self.c;
        let dev = &*self.dev;
        let (e, hcw, lr) = (c.n_embd, c.hcw(), c.hc_lr);
        let mut a = self.carve();
        let xn = a.f32(&[m, hcw]);
        let xb = a.bf16(&[m, hcw]);
        let pd = a.f32(&[m, mx.down.n]);
        let lo = a.f32(&[m, lr]);
        let lob = a.bf16(&[m, lr]);
        let gate = a.f32(&[m, hcw]);
        let injt = a.f32(&[m, c.hc]);
        dev.launch("k_group_rmsnorm", ((m * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(res.ptr), Arg::Ptr(mx.norm.ptr), Arg::Ptr(xn.ptr), Arg::Ptr(xb.ptr), Arg::I32(m as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
        self.lin_fwd(&mx.down, &xb, m, &pd)?;
        let iptr = if mx.inject { inj.map(|t| t.ptr).unwrap_or(injt.ptr) } else { 0 };
        dev.launch_n("k_hc_lo", m * (lr + if mx.inject { c.hc } else { 0 }), &[Arg::Ptr(pd.ptr), Arg::I32(mx.down.n as i32), Arg::I32(lr as i32), Arg::I32(c.hc as i32), Arg::Ptr(lo.ptr), Arg::Ptr(iptr), Arg::I32(m as i32)])?;
        ops::to_bf16(dev, &lo, &lob)?;
        self.lin_fwd(&mx.up, &lob, m, &gate)?;
        dev.launch_n("k_hc_mix", m * e, &[Arg::Ptr(xn.ptr), Arg::Ptr(gate.ptr), Arg::Ptr(mix.ptr), Arg::I32(m as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])
    }

    /// Backward of a mixer: res = its input streams (f32 [m, hc*E]), dmix = gradient of its output (f32 [m, E]),
    /// dinj = gradient of its pre-sigmoid inject weights (f32 [m, hc], from `hc_combine_bwd`; None for the head
    /// mixer). Adds the streams' gradient to dres (f32 [m, hc*E]).
    pub fn hc_mix_bwd(&self, mx: &HcMix, res: &Tensor, dmix: &Tensor, dinj: Option<&Tensor>, m: usize, dres: &Tensor) -> Result<()> {
        let c = &self.c;
        let dev = &*self.dev;
        let (e, hcw, lr) = (c.n_embd, c.hcw(), c.hc_lr);
        ensure!(m <= self.max_rows, "hc_mix_bwd: {m} rows");
        ensure!(dinj.is_none() || mx.inject, "hc_mix_bwd: dinj for a mixer without inject rows");
        let dn = mx.down.n;
        let mut a = self.carve();
        let xn = a.f32(&[m, hcw]);
        let xb = a.bf16(&[m, hcw]); // the normed streams (bf16), later dgate
        let pd = a.f32(&[m, dn]);
        let lo = a.f32(&[m, lr]);
        let lob = a.bf16(&[m, lr]);
        let gate = a.f32(&[m, hcw]);
        let injt = a.f32(&[m, c.hc]);
        let dxn = a.f32(&[m, hcw]);
        let dlo = a.f32(&[m, lr]);
        let dpd = a.bf16(&[m, dn]);
        // forward recompute
        dev.launch("k_group_rmsnorm", ((m * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(res.ptr), Arg::Ptr(mx.norm.ptr), Arg::Ptr(xn.ptr), Arg::Ptr(xb.ptr), Arg::I32(m as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
        self.lin_fwd(&mx.down, &xb, m, &pd)?;
        dev.launch_n("k_hc_lo", m * (lr + if mx.inject { c.hc } else { 0 }), &[Arg::Ptr(pd.ptr), Arg::I32(dn as i32), Arg::I32(lr as i32), Arg::I32(c.hc as i32), Arg::Ptr(lo.ptr), Arg::Ptr(if mx.inject { injt.ptr } else { 0 }), Arg::I32(m as i32)])?;
        ops::to_bf16(dev, &lo, &lob)?;
        self.lin_fwd(&mx.up, &lob, m, &gate)?;
        // mix = mean_s xn sigmoid(gate)
        let dgate = &xb;
        dev.launch_n("k_hc_mix_bwd", m * hcw, &[Arg::Ptr(xn.ptr), Arg::Ptr(gate.ptr), Arg::Ptr(dmix.ptr), Arg::Ptr(dxn.ptr), Arg::Ptr(dgate.ptr), Arg::I32(m as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])?;
        // gate = lo W_up^T
        self.dx_frozen(&mx.up, dgate, m, &dlo, false)?;
        // lo = silu(pd / hc), inj = pd / hc
        dev.launch_n("k_hc_lo_bwd", m * dn, &[Arg::Ptr(pd.ptr), Arg::I32(dn as i32), Arg::I32(lr as i32), Arg::I32(c.hc as i32), Arg::Ptr(dlo.ptr), Arg::Ptr(dinj.map(|t| t.ptr).unwrap_or(0)), Arg::Ptr(dpd.ptr), Arg::I32(m as i32)])?;
        // pd = xn W_down^T
        self.dx_frozen(&mx.down, &dpd, m, &dxn, true)?;
        // xn = grouped_rmsnorm(res) w
        dev.launch("k_group_rmsnorm_bwd", ((m * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(res.ptr), Arg::Ptr(mx.norm.ptr), Arg::Ptr(dxn.ptr), Arg::Ptr(dres.ptr), Arg::I32(m as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps), Arg::I32(1)])
    }

    /// Backward of `res' = res + 2 sigmoid(inj) blk` given dres' (f32 [m, hc*E]; the res path is the identity, so
    /// dres' is also res's gradient and stays as it is): writes dblk (f32 [m, E]) and dinj (f32 [m, hc]).
    pub fn hc_combine_bwd(&self, dres: &Tensor, blk: &Tensor, inj: &Tensor, m: usize, dblk: &Tensor, dinj: &Tensor) -> Result<()> {
        let c = &self.c;
        ensure!(c.hc <= 8, "hc_combine_bwd: hc = {} > 8", c.hc);
        self.dev.launch("k_hc_combine_bwd", (m as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(dres.ptr), Arg::Ptr(blk.ptr), Arg::Ptr(inj.ptr), Arg::Ptr(dblk.ptr), Arg::Ptr(dinj.ptr), Arg::I32(m as i32), Arg::I32(c.hc as i32), Arg::I32(c.n_embd as i32)])
    }
}

/// View helper for callers: rows [m, w] f32 of a buffer.
pub fn rows_f32(t: &Tensor, m: usize, w: usize) -> Tensor {
    view(t, DType::F32, &[m, w])
}
