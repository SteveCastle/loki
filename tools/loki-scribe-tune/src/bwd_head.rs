//! P3b: the LM head's backward, fused with the masked cross-entropy, chunked over the vocab so [T, 248320] logits never
//! exist (the forward's kernels/ce.cu path, run twice).
//!
//! Loss (voice-lora/ref/README.md): L = Σ_i Σ_t m_i[t+1] CE(logits_i[t], x_i[t+1]) / N with N the batch's trained-token
//! count, so per example dL/dz[t] = (softmax(z[t]) - onehot(x[t+1])) · m[t+1] / N. `head_bwd` takes the head mixer's
//! output (the LM head's input) and returns its gradient:
//!   pass 1: per 16384-row vocab chunk: dequantize, logits = bf16(x) W_c^T, fold into the running log-sum-exp (k_ce_chunk)
//!           -> lse, CE (bitwise the forward's numbers: same operand, same GEMM, same kernels)
//!   pass 2: per chunk: logits again, g = bf16((softmax - onehot) / N) (k_ce_grad), W_c^T (k_dequant_t),
//!           dx += g W_c (f32 accumulation over the chunks)
//! Only the trained rows (m[t+1] = 1) go through the head; the other rows' gradient is 0.
use crate::bwd_linear::{dequant_t, Bwd};
use crate::fwd::VOCAB_CHUNK;
use crate::st::Example;
use anyhow::{ensure, Result};
use loki_scribe::cuda::Arg;
use loki_scribe::model::bytes_of;
use loki_scribe::ops::{self, view, Epi};
use loki_scribe::quant::Linear;
use loki_scribe::tensor::{DType, Tensor};

pub struct HeadBwdOut {
    /// Σ_t m[t+1] CE[t] (f64), the example's loss sum
    pub loss_sum: f64,
    /// trained rows
    pub n: usize,
    /// CE per trained row, in row order
    pub ce: Vec<f32>,
}

impl Bwd {
    /// Head backward for one example: x = the head mixer's output (f32 [T, E], all rows), `out` = the LM head weight,
    /// scale = 1 / N (the batch's trained-token count). Writes dx (f32 [T, E], zero on untrained rows).
    pub fn head_bwd(&self, out: &Linear, x: &Tensor, ex: &Example, scale: f32, dx: &Tensor) -> Result<HeadBwdOut> {
        self.head_pass(out, x, ex, Some((scale, dx)))
    }

    /// Pass 1 only: the example's CE of the trained rows (bitwise `head_bwd`'s loss), no gradient. The loss
    /// evaluations of P4's directional-derivative check.
    pub fn head_loss(&self, out: &Linear, x: &Tensor, ex: &Example) -> Result<HeadBwdOut> {
        self.head_pass(out, x, ex, None)
    }

    fn head_pass(&self, out: &Linear, x: &Tensor, ex: &Example, grad: Option<(f32, &Tensor)>) -> Result<HeadBwdOut> {
        let c = &self.c;
        let dev = &*self.dev;
        let e = c.n_embd;
        let t = ex.ids.len();
        ensure!(t >= 2 && t <= self.max_rows && ex.mask.len() == t, "head_bwd: {t} rows");
        ensure!(out.k == e, "head_bwd: LM head K = {}", out.k);
        if let Some((_, dx)) = grad {
            dev.memset_at(dx.ptr, t * e * 4)?;
        }
        let sel: Vec<usize> = (0..t - 1).filter(|&r| ex.mask[r + 1] != 0).collect();
        let n = sel.len();
        if n == 0 {
            return Ok(HeadBwdOut { loss_sum: 0.0, n: 0, ce: Vec::new() });
        }
        let mut a = self.carve();
        let hidx = a.i32(&[n]);
        let tgt = a.i32(&[n]);
        let lm = a.f32(&[n]);
        let ls = a.f32(&[n]);
        let lz = a.f32(&[n]);
        let lce = a.f32(&[n]);
        let hx = a.bf16(&[n, e]);
        let dhx = a.f32(&[n, e]);
        let lg = a.f32(&[n, VOCAB_CHUNK]);
        let g = a.bf16(&[n, VOCAB_CHUNK]);
        let idx: Vec<i32> = sel.iter().map(|&r| r as i32).collect();
        let tg: Vec<i32> = sel.iter().map(|&r| ex.ids[r + 1] as i32).collect();
        dev.htod_at(hidx.ptr, bytes_of(&idx))?;
        dev.htod_at(tgt.ptr, bytes_of(&tg))?;
        // bf16 head input of the trained rows (= the forward's operand rounding, then gather)
        dev.launch_n("k_gather_rows_f2b", n * e, &[Arg::Ptr(x.ptr), Arg::Ptr(hidx.ptr), Arg::Ptr(hx.ptr), Arg::I32(n as i32), Arg::I32(e as i32), Arg::F32(1.0)])?;
        let vocab = out.n;
        // pass 1: log-sum-exp
        let mut v0 = 0;
        while v0 < vocab {
            let cn = VOCAB_CHUNK.min(vocab - v0);
            let w = out.bf16_rows(dev, &self.wn, v0, cn)?;
            let lgv = view(&lg, DType::F32, &[n, cn]);
            ops::gemm_bf16(dev, &hx, &w, None, ops::Act::None, Epi::Store, &lgv)?;
            dev.launch("k_ce_chunk", (n as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(lgv.ptr), Arg::I32(n as i32), Arg::I32(cn as i32), Arg::I32(v0 as i32), Arg::Ptr(lm.ptr), Arg::Ptr(ls.ptr), Arg::Ptr(tgt.ptr), Arg::Ptr(lz.ptr), Arg::I32((v0 == 0) as i32)])?;
            v0 += cn;
        }
        dev.launch_n("k_ce_final", n, &[Arg::Ptr(lm.ptr), Arg::Ptr(ls.ptr), Arg::Ptr(lz.ptr), Arg::Ptr(lce.ptr), Arg::I32(n as i32)])?;
        let Some((scale, dx)) = grad else {
            let ce: Vec<f32> = dev.dtoh_at(lce.ptr, n)?;
            let loss_sum = ce.iter().map(|&x| x as f64).sum();
            return Ok(HeadBwdOut { loss_sum, n, ce });
        };
        // pass 2: gradient
        let mut v0 = 0;
        while v0 < vocab {
            let cn = VOCAB_CHUNK.min(vocab - v0);
            let w = out.bf16_rows(dev, &self.wn, v0, cn)?;
            let lgv = view(&lg, DType::F32, &[n, cn]);
            ops::gemm_bf16(dev, &hx, &w, None, ops::Act::None, Epi::Store, &lgv)?;
            let gv = view(&g, DType::BF16, &[n, cn]);
            dev.launch("k_ce_grad", (n as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(lgv.ptr), Arg::I32(n as i32), Arg::I32(cn as i32), Arg::I32(v0 as i32), Arg::Ptr(lm.ptr), Arg::Ptr(tgt.ptr), Arg::F32(scale), Arg::Ptr(gv.ptr)])?;
            let wt = view(&self.wt, DType::BF16, &[e, cn]);
            dequant_t(dev, out, v0, cn, &wt, cn, 0)?;
            ops::gemm_bf16(dev, &gv, &wt, None, ops::Act::None, if v0 == 0 { Epi::Store } else { Epi::AddRes(&dhx) }, &dhx)?;
            v0 += cn;
        }
        dev.launch_n("k_scatter_add_f32", n * e, &[Arg::Ptr(dhx.ptr), Arg::Ptr(hidx.ptr), Arg::Ptr(dx.ptr), Arg::I32(n as i32), Arg::I32(e as i32)])?;
        let ce: Vec<f32> = dev.dtoh_at(lce.ptr, n)?;
        let loss_sum = ce.iter().map(|&x| x as f64).sum();
        Ok(HeadBwdOut { loss_sum, n, ce })
    }
}
