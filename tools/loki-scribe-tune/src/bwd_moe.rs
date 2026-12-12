//! P3b: MoE backward (router, routed experts, gated shared expert). See kernels/moe_bwd.cu for the forward.
//!
//! `moe_bwd` needs only the MoE input (`mix`, f32 [m, E]) and its output gradient: it recomputes the router
//! (k_router: the same ids / weights / shared gate as the forward), the shared expert and, per expert, the gate|up
//! GEMM, all bitwise as `Fwd::moe`. Rows are grouped by expert on the host exactly like the forward. Per used expert:
//!   gather x rows (bf16) and dout rows (bf16); gu = x Wgu^T (dequant gate|up rows, bf16 GEMM output)
//!   u = bf16(dout) Wd (W_down^T via k_dequant_t)        dw = <u, h>, dgu (k_moe_expert_bwd; h recomputed from gu)
//!   dx_rows = dgu Wgu (W_gu^T via k_dequant_t)          dmix[rows] += dx_rows
//! (`dw = <dout, y>` is evaluated as `<dout Wd, h>`, which avoids recomputing y = h Wd^T.) Then the router's backward
//! (softmax + renormalization, the top-8 choice held fixed) and the shared gate's add their f32 input gradients.
use crate::bwd_linear::{dequant_t, Bwd};
use anyhow::{ensure, Result};
use loki_scribe::cuda::Arg;
use loki_scribe::ops::{self, view, view_at, Epi};
use loki_scribe::qwen4::Moe;
use loki_scribe::tensor::{DType, Tensor};

/// Rows of one expert in the backward's host-side grouping.
struct Group {
    expert: usize,
    n: usize,
    /// byte offsets in the uploaded list buffer: rows i32 [n], weights f32 [n], slots i32 [n]
    rows: u64,
    wts: u64,
    slots: u64,
}

impl Bwd {
    /// Backward of the MoE block: mix = its input (f32 [m, E]), dout = its output's gradient (f32 [m, E]); adds the
    /// input's gradient to dmix (f32 [m, E]). Returns the number of experts used.
    pub fn moe_bwd(&self, mo: &Moe, mix: &Tensor, dout: &Tensor, m: usize, dmix: &Tensor) -> Result<usize> {
        let c = &self.c;
        let dev = &*self.dev;
        let (e, k, f, fs, ne) = (c.n_embd, c.n_used, c.ff_exp, c.ff_sh, c.n_expert);
        ensure!(m <= self.max_rows, "moe_bwd: {m} rows");
        ensure!(ne == 256, "moe_bwd: the router kernels assume 256 experts (got {ne})");
        let mut a = self.carve();
        let ids = a.i32(&[m, k]);
        let wts = a.f32(&[m, k]);
        let shg = a.f32(&[m]);
        let dsl = a.f32(&[m]);
        let dw = a.f32(&[m, k]);
        let xb = a.bf16(&[m, e]);
        let sg = a.f32(&[m, fs]);
        let su = a.f32(&[m, fs]);
        let hs = a.f32(&[m, fs]);
        let hsb = a.bf16(&[m, fs]);
        let sh = a.f32(&[m, e]);
        let dsh = a.bf16(&[m, e]);
        let dhs = a.f32(&[m, fs]);
        let dsg = a.bf16(&[m, fs]);
        let dsu = a.bf16(&[m, fs]);
        let gx = a.bf16(&[m, e]);
        let gdo = a.bf16(&[m, e]);
        let gu = a.bf16(&[m, 2 * f]);
        let u = a.f32(&[m, f]);
        let dgu = a.bf16(&[m, 2 * f]);
        let dgx = a.f32(&[m, e]);
        // ---- recompute: router, bf16 input, shared expert
        dev.launch("k_router", (m as u32, 1, 1), (256, 1, 1), (e * 4) as u32, &[Arg::Ptr(mix.ptr), Arg::Ptr(mo.router_t.ptr), Arg::Ptr(mo.sh_gate.ptr), Arg::Ptr(ids.ptr), Arg::Ptr(wts.ptr), Arg::Ptr(shg.ptr), Arg::I32(e as i32), Arg::I32(ne as i32), Arg::I32(k as i32)])?;
        ops::to_bf16(dev, &view(mix, DType::F32, &[m * e]), &view(&xb, DType::BF16, &[m * e]))?;
        self.lin_fwd(&mo.sg, &xb, m, &sg)?;
        self.lin_fwd(&mo.su, &xb, m, &su)?;
        ops::silu_mul_f32(dev, &sg, &su, &hs, m * fs)?;
        ops::to_bf16(dev, &hs, &hsb)?;
        self.lin_fwd(&mo.sd, &hsb, m, &sh)?;
        // ---- shared expert: out += shg * sh
        dev.launch("k_shgate_bwd", (m as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(dout.ptr), Arg::Ptr(sh.ptr), Arg::Ptr(shg.ptr), Arg::Ptr(dsl.ptr), Arg::Ptr(dsh.ptr), Arg::I32(m as i32), Arg::I32(e as i32)])?;
        self.dx_frozen(&mo.sd, &dsh, m, &dhs, false)?;
        dev.launch_n("k_silu_mul_bwd", m * fs, &[Arg::Ptr(sg.ptr), Arg::Ptr(su.ptr), Arg::Ptr(dhs.ptr), Arg::Ptr(dsg.ptr), Arg::Ptr(dsu.ptr), Arg::I64((m * fs) as i64)])?;
        self.dx_frozen(&mo.sg, &dsg, m, dmix, true)?;
        self.dx_frozen(&mo.su, &dsu, m, dmix, true)?;
        // ---- routed experts, grouped by expert on the host (as the forward)
        let idv: Vec<i32> = dev.dtoh_at(ids.ptr, m * k)?;
        let wv: Vec<f32> = dev.dtoh_at(wts.ptr, m * k)?;
        let mut by: Vec<Vec<(i32, f32, i32)>> = vec![Vec::new(); ne];
        for r in 0..m {
            for j in 0..k {
                by[idv[r * k + j] as usize].push((r as i32, wv[r * k + j], (r * k + j) as i32));
            }
        }
        let mut lists: Vec<u8> = Vec::new();
        let mut groups: Vec<Group> = Vec::new();
        let pad = |l: &mut Vec<u8>| {
            while l.len() % 16 != 0 {
                l.push(0);
            }
        };
        for (ex, l) in by.iter().enumerate() {
            if l.is_empty() {
                continue;
            }
            pad(&mut lists);
            let rows = lists.len() as u64;
            lists.extend(l.iter().flat_map(|x| x.0.to_le_bytes()));
            pad(&mut lists);
            let wts = lists.len() as u64;
            lists.extend(l.iter().flat_map(|x| x.1.to_le_bytes()));
            pad(&mut lists);
            let slots = lists.len() as u64;
            lists.extend(l.iter().flat_map(|x| x.2.to_le_bytes()));
            groups.push(Group { expert: ex, n: l.len(), rows, wts, slots });
        }
        let lbuf = dev.upload(&lists)?;
        let lp = lbuf.ptr();
        let wgu = view(&self.wn, DType::BF16, &[2 * f, e]);
        for g in &groups {
            let n = g.n;
            let gxv = view(&gx, DType::BF16, &[n, e]);
            let gdov = view(&gdo, DType::BF16, &[n, e]);
            dev.launch_n("k_gather_rows_bf16", n * e / 8, &[Arg::Ptr(xb.ptr), Arg::Ptr(lp + g.rows), Arg::Ptr(gxv.ptr), Arg::I32(n as i32), Arg::I32(e as i32)])?;
            dev.launch_n("k_gather_rows_f2b", n * e, &[Arg::Ptr(dout.ptr), Arg::Ptr(lp + g.rows), Arg::Ptr(gdov.ptr), Arg::I32(n as i32), Arg::I32(e as i32), Arg::F32(1.0)])?;
            // gu = x Wgu^T (the forward's joint gate|up GEMM)
            mo.gate.bf16_rows(dev, &view(&self.wn, DType::BF16, &[f * e]), g.expert * f, f)?;
            mo.up.bf16_rows(dev, &view_at(&self.wn, f * e, DType::BF16, &[f * e]), g.expert * f, f)?;
            let guv = view(&gu, DType::BF16, &[n, 2 * f]);
            ops::gemm_bf16(dev, &gxv, &wgu, None, ops::Act::None, Epi::Store, &guv)?;
            // u = bf16(dout) Wd: W_down^T [F, E] of this expert's rows e*E .. (e+1)*E (K = F)
            let wdt = view(&self.wt, DType::BF16, &[f, e]);
            dequant_t(dev, &mo.down, g.expert * e, e, &wdt, e, 0)?;
            let uv = view(&u, DType::F32, &[n, f]);
            ops::gemm_bf16(dev, &gdov, &wdt, None, ops::Act::None, Epi::Store, &uv)?;
            let dguv = view(&dgu, DType::BF16, &[n, 2 * f]);
            dev.launch("k_moe_expert_bwd", (n as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(guv.ptr), Arg::Ptr(uv.ptr), Arg::Ptr(lp + g.wts), Arg::Ptr(lp + g.slots), Arg::Ptr(dw.ptr), Arg::Ptr(dguv.ptr), Arg::I32(n as i32), Arg::I32(f as i32)])?;
            // dx = dgu Wgu: W_gu^T [E, 2F] (gate rows -> columns 0..F, up rows -> F..2F)
            let wgut = view(&self.wt, DType::BF16, &[e, 2 * f]);
            dequant_t(dev, &mo.gate, g.expert * f, f, &wgut, 2 * f, 0)?;
            dequant_t(dev, &mo.up, g.expert * f, f, &wgut, 2 * f, f)?;
            let dgxv = view(&dgx, DType::F32, &[n, e]);
            ops::gemm_bf16(dev, &dguv, &wgut, None, ops::Act::None, Epi::Store, &dgxv)?;
            dev.launch_n("k_scatter_add_f32", n * e, &[Arg::Ptr(dgxv.ptr), Arg::Ptr(lp + g.rows), Arg::Ptr(dmix.ptr), Arg::I32(n as i32), Arg::I32(e as i32)])?;
        }
        // ---- router (softmax, top-k renormalization) and the shared gate's logit
        dev.launch("k_router_bwd", (m as u32, 1, 1), (256, 1, 1), (e * 4) as u32, &[Arg::Ptr(mix.ptr), Arg::Ptr(mo.router_t.ptr), Arg::Ptr(ids.ptr), Arg::Ptr(dw.ptr), Arg::Ptr(dsl.ptr), Arg::Ptr(mo.sh_gate.ptr), Arg::Ptr(dmix.ptr), Arg::I32(e as i32), Arg::I32(ne as i32), Arg::I32(k as i32)])?;
        drop(lbuf);
        Ok(groups.len())
    }
}
