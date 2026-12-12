//! P3b: PLE n-gram block backward (layer 1; see kernels/misc_bwd.cu). The n-gram table, its key / value projections and
//! the conv weight are frozen and the table rows depend only on the token ids, so the only gradient is the one into the
//! residual streams: through the gate's query (rmsnorm(res)) and the identity (res += ...).
//!
//! Needs: the block's input streams `res` (= the layer's saved input), and key (f32 [m, hc*E]) / value (f32 [m, E]),
//! the projections of the table rows (`ple_project` recomputes them from the host rows, as `Fwd::block` does).
//! Recomputed inside: gated (k_ple_gate), the conv input (k_group_rmsnorm), the conv output.
use crate::bwd_linear::Bwd;
use anyhow::{ensure, Result};
use loki_scribe::cuda::Arg;
use loki_scribe::model::bytes_of;
use loki_scribe::ops::{self, view};
use loki_scribe::qwen4::Ple;
use loki_scribe::tensor::{DType, Tensor};

impl Bwd {
    /// key = rows Wk^T, value = rows Wv^T from the host table rows `pe` (f32 [m, ple width], `Qwen4Model::ple_rows_of`),
    /// rounded to bf16 first, as the forward does.
    pub fn ple_project(&self, p: &Ple, pe: &[f32], m: usize, key: &Tensor, value: &Tensor) -> Result<()> {
        let w = p.key.k;
        ensure!(pe.len() == m * w, "ple_project: {} values for {m} rows of {w}", pe.len());
        let mut a = self.carve();
        let pin = a.f32(&[m, w]);
        let pb = a.bf16(&[m, w]);
        self.dev.htod_at(pin.ptr, bytes_of(pe))?;
        ops::to_bf16(&self.dev, &pin, &pb)?;
        self.lin_fwd(&p.key, &pb, m, key)?;
        self.lin_fwd(&p.value, &pb, m, value)
    }

    /// PLE backward: res = the block's input streams (f32 [m, hc*E], before the PLE add), key / value as above; dres
    /// (f32 [m, hc*E]) holds the gradient of the PLE's output streams on entry and that of its input on return.
    /// `dsc` (optional, f32 [m*hc]) receives the gate scores' gradients (for checks).
    pub fn ple_bwd(&self, p: &Ple, res: &Tensor, key: &Tensor, value: &Tensor, m: usize, dres: &Tensor, dsc: Option<&Tensor>) -> Result<()> {
        let c = &self.c;
        let dev = &*self.dev;
        let (e, hcw) = (c.n_embd, c.hcw());
        ensure!(m <= self.max_rows, "ple_bwd: {m} rows");
        let mut a = self.carve();
        let gated = a.f32(&[m, hcw]);
        let xn = a.f32(&[m, hcw]);
        let dxn = a.f32(&[m, hcw]);
        dev.launch("k_ple_gate", ((m * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(key.ptr), Arg::Ptr(res.ptr), Arg::Ptr(p.norm_key.ptr), Arg::Ptr(p.norm_query.ptr), Arg::Ptr(value.ptr), Arg::Ptr(gated.ptr), Arg::I32(m as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
        dev.launch("k_group_rmsnorm", ((m * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(gated.ptr), Arg::Ptr(p.norm_conv.ptr), Arg::Ptr(xn.ptr), Arg::Ptr(0), Arg::I32(m as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
        dev.launch_n("k_ple_conv_bwd", hcw, &[Arg::Ptr(xn.ptr), Arg::Ptr(dres.ptr), Arg::Ptr(p.conv.ptr), Arg::Ptr(dxn.ptr), Arg::I32(m as i32), Arg::I32(hcw as i32)])?;
        dev.launch(
            "k_ple_gate_bwd",
            ((m * c.hc) as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(key.ptr), Arg::Ptr(res.ptr), Arg::Ptr(p.norm_key.ptr), Arg::Ptr(p.norm_query.ptr), Arg::Ptr(value.ptr), Arg::Ptr(gated.ptr), Arg::Ptr(p.norm_conv.ptr), Arg::Ptr(dxn.ptr), Arg::Ptr(dres.ptr), Arg::Ptr(dsc.map(|t| t.ptr).unwrap_or(0)), Arg::I32(m as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)],
        )
    }
}

/// [m, w] f32 view.
pub fn rows(t: &Tensor, m: usize, w: usize) -> Tensor {
    view(t, DType::F32, &[m, w])
}
