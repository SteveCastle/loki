//! P4: the full training step for one example (forward over all layers, fused masked CE, backward with block
//! recompute), and gradient accumulation over a batch.
//!
//! # Step order (`Trainer::step`)
//!
//! 1. Forward (`Fwd::trunk`): embeddings, then each layer l in order. Before layer l its input (the 4 hyper-connection
//!    streams [T, 4*2048] f32) goes to pinned host memory (`TrainStore::inputs`, slot l), after it its MoE output
//!    (the FFN branch before the combine, [T, 2048] f32) too (`TrainStore::moe`, slot l). The trunk output stays on
//!    the device (and is stored as slot K).
//! 2. Head: the `output_hc` mixer (`Bwd::hc_mix_fwd`), then `Bwd::head_bwd`: the chunked LM head + masked CE (the
//!    loss: pass 1) and its gradient (pass 2) with the batch normalisation 1/N, N = the batch's trained tokens; then
//!    the head mixer's backward -> dres = the gradient of the trunk output. (No separate forward head: `head_bwd`'s
//!    pass 1 is the loss.)
//! 3. Layers K-1 .. 0: restore the layer's input from the host store, `Fwd::recompute` it (PLE, hc_attn mixer, the
//!    sequence mixer, combine, hc_ffn mixer: exactly the forward's ops and bits; the MoE is not rerun, its output
//!    comes from the store), then differentiate it in reverse:
//!    hc_combine_bwd (FFN side) -> moe_bwd -> hc_mix_bwd(hc_ffn, res_mid) -> hc_combine_bwd (mixer side) ->
//!    the output projection (`linear_bwd`, LoRA grads) -> `GdnBwd` / `AttnBwd` -> the input projections
//!    (`linear_bwd`, LoRA grads) -> hc_mix_bwd(hc_attn, res_after_ple) -> (PLE layer) ple_bwd.
//!    LoRA gradients accumulate into the `LoraSet` (call `zero_grads` before a batch).
//!
//! # Saved vs recomputed
//!
//! Saved per example (pinned host): every block input (K+1 x T x 8192 f32) and every MoE output (K x T x 2048 f32;
//! 2.56 + 0.64 GiB at T = 2048, K = 40). Everything else is recomputed one block at a time: the recompute leaves the
//! mixer intermediates in the forward's own scratch (see `Fwd::recompute`) plus a few copies in `Keep` (DeltaNet conv
//! output, the pre-gate attention output, the projections' bf16 inputs, the mixer output and its inject weights). The
//! PLE layer reruns its PLE block once more (from the restored input, after the mixer backward) for res_after_ple, and
//! recomputes the n-gram key / value projections with `Bwd::ple_project` (the forward's PLE overwrites its key buffer). The MoE backward recomputes its router / experts internally from the MoE input (P3b).
//!
//! # Memory
//!
//! Everything is allocated once in `Trainer::new` for `max_rows` (no per-step allocation except the MoE's small
//! row-list uploads): the trunk-only forward scratch (`Fwd::with_head(.., 0)`: no LM-head logit buffer), P3b's fixed
//! dequant / dY scratch, ONE shared region for P3b's per-op arena and the sequence-mixer backward scratch (AttnBwd /
//! GdnBwd; these never run at the same time), `Keep`, and the gradient buffers below. See `Trainer::vram`.
//!
//! Deterministic: every kernel is atomics-free and the host-side MoE grouping is ordered, so two runs give bitwise
//! identical losses and gradients.
use crate::bwd_attn::{self, AttnBwd, AttnDims, AttnSaved};
use crate::bwd_gdn::{GdnBwd, GdnDims, GdnSaved, GdnWeights};
use crate::bwd_linear::Bwd;
use crate::bwd_lora::{target_linear, LoraSet};
use crate::fwd::{AttnImpl, BlockSink, Fwd, HostStore, Keep, MAX_ROWS};
use crate::gpu::Pinned;
use crate::st::Example;
use anyhow::{ensure, Context, Result};
use loki_scribe::cuda::{Arg, Device};
use loki_scribe::ops::{view, view_at};
use loki_scribe::qwen4::{Mixer, Qwen4Model};
use loki_scribe::tensor::{DType, Tensor};
use std::sync::Arc;
use std::time::Instant;

// (Keep::cv is [rows, max(conv_ch, n_head*256)] = [rows, 8192] = [rows, hc*E] on Qwen4-35B-A3B; checked in new.)

/// The forward's saved state in pinned host memory: block inputs (slot l = layer l's input, slot K = trunk output)
/// and MoE outputs (slot l = layer l's).
pub struct TrainStore {
    pub inputs: HostStore,
    pub moe: Pinned,
    layers: usize,
    max_rows: usize,
    e: usize,
}

impl TrainStore {
    pub fn new(dev: &Arc<Device>, layers: usize, max_rows: usize, hcw: usize, e: usize) -> Result<TrainStore> {
        Ok(TrainStore { inputs: HostStore::new(dev, layers + 1, max_rows, hcw)?, moe: Pinned::new(dev, layers.max(1) * max_rows * e * 4)?, layers, max_rows, e })
    }
    pub fn bytes(&self) -> usize {
        self.inputs.bytes() + self.moe.len
    }
    fn moe_off(&self, l: usize) -> usize {
        l * self.max_rows * self.e * 4
    }
}

impl BlockSink for TrainStore {
    fn block_input(&mut self, layer: usize, res: &Tensor, rows: usize) -> Result<()> {
        self.inputs.block_input(layer, res, rows)
    }
    fn block_output(&mut self, layer: usize, blk: &Tensor, rows: usize) -> Result<()> {
        ensure!(layer < self.layers && rows <= self.max_rows, "MoE output store: slot {layer} / {rows} rows out of range");
        let off = self.moe_off(layer);
        self.moe.dtoh_async(off, blk.ptr, rows * self.e * 4)
    }
}

/// Wall time per phase (seconds; the device is synchronized at each phase boundary).
#[derive(Clone, Debug, Default)]
pub struct Times {
    /// the forward over all layers (block inputs / MoE outputs to the host store)
    pub fwd: f64,
    /// head mixer + LM head / CE forward and backward + head mixer backward
    pub head: f64,
    /// block recomputes (incl. restoring the inputs from the host store)
    pub recompute: f64,
    /// layer backwards
    pub bwd: f64,
}

impl Times {
    pub fn total(&self) -> f64 {
        self.fwd + self.head + self.recompute + self.bwd
    }
    pub fn add(&mut self, o: &Times) {
        self.fwd += o.fwd;
        self.head += o.head;
        self.recompute += o.recompute;
        self.bwd += o.bwd;
    }
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"fwd": self.fwd, "head": self.head, "recompute": self.recompute, "bwd": self.bwd, "total": self.total()})
    }
}

pub struct ExampleOut {
    /// Σ_t m[t+1] CE[t]
    pub loss_sum: f64,
    /// trained tokens (Σ_{t>=1} m[t])
    pub ntok: usize,
    /// CE of the trained rows in row order
    pub ce: Vec<f32>,
    pub times: Times,
}

pub struct BatchOut {
    /// Σ loss_sum / N (the reference's loss)
    pub loss: f64,
    /// N, the batch's trained tokens
    pub n_tok: usize,
    pub loss_sum: Vec<f64>,
    pub ntok: Vec<usize>,
    pub examples: Vec<ExampleOut>,
    pub times: Times,
}

/// Device bytes of the trainer's parts.
#[derive(Clone, Debug)]
pub struct Vram {
    pub fwd_scratch: usize,
    pub bwd_fixed: usize,
    pub shared_arena: usize,
    pub keep: usize,
    pub grads: usize,
}

impl Vram {
    pub fn total(&self) -> usize {
        self.fwd_scratch + self.bwd_fixed + self.shared_arena + self.keep + self.grads
    }
}

pub fn trained_tokens(ex: &Example) -> usize {
    ex.mask.iter().skip(1).filter(|&&m| m != 0).count()
}

pub struct Trainer<'m> {
    pub f: Fwd<'m>,
    pub bwd: Bwd,
    attn: AttnBwd,
    gdn: GdnBwd,
    pub store: TrainStore,
    keep: Keep,
    shared: Tensor,
    /// the layer's input (the recompute works on the forward's residual in place)
    res_in: Tensor,
    /// the layer's MoE output, from the store
    blk_moe: Tensor,
    /// gradient of the current block's output streams / of res_mid / of the input [T, hc*E]
    dres: Tensor,
    /// gradient of a branch output (MoE, mixer, head mixer) [T, E]
    dblk: Tensor,
    /// gradient of the pre-sigmoid inject weights [T, hc]
    dinj: Tensor,
    /// gradient of a mixer output (MoE input, mixer input; the head mixer output holds the head input in step 2) [T, E]
    dmix: Tensor,
    /// gradient of the output projection's input [T, max(d_inner, n_head*256)]
    dy: Tensor,
    /// gradient of the input projections' outputs: DeltaNet qkvz | ba, attention qg | k | v
    dproj: Tensor,
    /// decoder layers run (the first `layers`, then the head)
    pub layers: usize,
    pub max_rows: usize,
    /// check every recompute against the forward: res_mid + 2 sigmoid(inj) MoE output must equal the next block's
    /// saved input bitwise (slow: one host copy per layer; for verification)
    pub verify_recompute: bool,
    /// layers whose recompute was not bitwise the forward (with `verify_recompute`)
    pub recompute_mismatches: Vec<(usize, usize)>,
}

fn lap(dev: &Device, t0: &mut Instant) -> Result<f64> {
    dev.sync()?;
    let s = t0.elapsed().as_secs_f64();
    *t0 = Instant::now();
    Ok(s)
}

impl<'m> Trainer<'m> {
    /// A trainer for examples of up to `max_rows` (<= 2048) tokens over the first `layers` decoder layers + head.
    pub fn new(m: &'m Qwen4Model, max_rows: usize, layers: usize, attn_impl: AttnImpl) -> Result<Trainer<'m>> {
        ensure!(max_rows >= 2 && max_rows <= MAX_ROWS, "training sequences: 2..={MAX_ROWS} tokens");
        ensure!(layers >= 1 && layers <= m.cfg.n_layer, "layers {layers} (1..={})", m.cfg.n_layer);
        let dev = m.dev.clone();
        let d = &*dev;
        bwd_attn::init(d)?;
        GdnBwd::init(d)?;
        let c = m.cfg.clone();
        let r = max_rows;
        let mut f = Fwd::with_head(m, r, 0)?;
        f.attn_impl = attn_impl;
        let (ad, gd) = (AttnDims::from_config(&c), GdnDims::from_config(&c));
        let shared_bytes = Bwd::arena_bytes(&c, r).max(AttnBwd::arena_bytes(ad, r)).max(GdnBwd::arena_bytes(gd, r));
        let shared = Tensor::new(d, DType::U8, &[shared_bytes])?;
        let bwd = Bwd::with_arena(&dev, &c, r, shared.clone())?;
        let attn = AttnBwd::in_arena(ad, r, &shared)?;
        let gdn = GdnBwd::in_arena(gd, r, &shared)?;
        let (e, hcw) = (c.n_embd, c.hcw());
        let h256 = c.n_head * c.head_dim;
        let kvh = c.n_head_kv * c.head_dim;
        let fl = |n: usize| Tensor::new(d, DType::F32, &[n]);
        let keep = Keep::new(d, &c, r)?;
        ensure!(keep.cv.numel() >= r * hcw, "Keep::cv must hold the PLE key [rows, hc*E]");
        let store = TrainStore::new(&dev, layers, r, hcw, e)?;
        Ok(Trainer {
            res_in: fl(r * hcw)?,
            blk_moe: fl(r * e)?,
            dres: fl(r * hcw)?,
            dblk: fl(r * e)?,
            dinj: fl(r * c.hc)?,
            dmix: fl(r * e)?,
            dy: fl(r * c.d_inner.max(h256))?,
            dproj: fl(r * (c.conv_ch() + c.d_inner + 2 * c.n_vhead).max(2 * h256 + 2 * kvh).max(hcw))?,
            f,
            bwd,
            attn,
            gdn,
            store,
            keep,
            shared,
            layers,
            max_rows: r,
            verify_recompute: false,
            recompute_mismatches: Vec::new(),
        })
    }

    pub fn vram(&self) -> Vram {
        Vram {
            fwd_scratch: self.f.scratch_bytes(),
            bwd_fixed: self.bwd.fixed_bytes(),
            shared_arena: self.shared.bytes(),
            keep: self.keep.bytes(),
            grads: [&self.res_in, &self.blk_moe, &self.dres, &self.dblk, &self.dinj, &self.dmix, &self.dy, &self.dproj].iter().map(|t| t.bytes()).sum(),
        }
    }

    /// The set must be the one installed on the model's targets (`LoraSet::install`), and every LoRA found on a mixer
    /// projection of the trained layers must belong to it (its input gradient would be missing otherwise).
    pub fn check_set(&self, set: &LoraSet) -> Result<()> {
        let m = self.f.m;
        for l in 0..self.layers {
            let names: &[&str] = if m.cfg.is_attn(l) { &["attn_q", "attn_k", "attn_v", "attn_output"] } else { &["attn_qkv_gate", "ssm_beta_alpha", "ssm_out"] };
            for &name in names {
                let lin = target_linear(m, l, name)?;
                let lw = lin.lora.borrow();
                match (lw.as_ref(), set.find(l, name)) {
                    (Some(lw), Some(i)) => ensure!(lw.a.ptr == set.mats[i].a.ptr && lw.b.ptr == set.mats[i].b.ptr, "blk.{l}.{name}: the model carries a LoRA that is not this set's (call LoraSet::install)"),
                    (Some(_), None) => anyhow::bail!("blk.{l}.{name}: the model carries a LoRA the trained set does not contain"),
                    (None, Some(_)) => anyhow::bail!("blk.{l}.{name}: the set's LoRA is not installed on the model (call LoraSet::install)"),
                    (None, None) => {}
                }
            }
        }
        Ok(())
    }

    /// One example: loss and LoRA gradients, accumulated into `set.g`, with the batch normalisation `inv_n` = 1 / N
    /// (N = the batch's trained tokens). `set` must be installed on the model (`check_set`).
    pub fn step(&mut self, set: &LoraSet, ex: &Example, inv_n: f32) -> Result<ExampleOut> {
        self.step_from(set, ex, inv_n, None)
    }

    /// `step` starting the forward at layer l0 from given streams [T, hc*E] (layer l0's input, e.g. a reference's
    /// hidden state: bisection of gradient differences); only layers >= l0 get gradients.
    pub fn step_from(&mut self, set: &LoraSet, ex: &Example, inv_n: f32, start: Option<(usize, &[f32])>) -> Result<ExampleOut> {
        let l0 = start.map(|s| s.0).unwrap_or(0);
        let dev = self.f.dev.clone();
        let m = self.f.m;
        let (e, hcw) = (m.cfg.n_embd, m.cfg.hcw());
        let t = ex.ids.len();
        ensure!(t >= 2 && t <= self.max_rows, "example of {t} tokens (this trainer: 2..={})", self.max_rows);
        let ntok = trained_tokens(ex);
        let mut tm = Times::default();
        if ntok == 0 {
            return Ok(ExampleOut { loss_sum: 0.0, ntok: 0, ce: Vec::new(), times: tm });
        }
        dev.sync()?;
        let mut t0 = Instant::now();
        // 1. forward
        self.f.trunk_from(ex, self.layers, start, Some(&mut self.store))?;
        tm.fwd = lap(&dev, &mut t0)?;
        // 2. head: loss and the gradient of the trunk output
        let res = self.f.residual(t);
        let mixh = view(&self.dmix, DType::F32, &[t, e]);
        let dfin = view(&self.dblk, DType::F32, &[t, e]);
        let dres = view(&self.dres, DType::F32, &[t, hcw]);
        self.bwd.hc_mix_fwd(&m.head, &res, t, &mixh, None)?;
        let ho = self.bwd.head_bwd(&m.output, &mixh, ex, inv_n, &dfin)?;
        ensure!(ho.n == ntok, "head: {} trained rows, mask says {ntok}", ho.n);
        ensure!(ho.loss_sum.is_finite(), "non-finite loss");
        dev.memset_at(dres.ptr, t * hcw * 4)?;
        self.bwd.hc_mix_bwd(&m.head, &res, &dfin, None, t, &dres)?;
        tm.head = lap(&dev, &mut t0)?;
        // 3. layers in reverse
        for l in (l0..self.layers).rev() {
            self.restore(l, t)?;
            self.f.recompute(l, &ex.ids, &self.keep)?;
            if self.verify_recompute {
                self.check_recompute(l, t)?;
            }
            tm.recompute += lap(&dev, &mut t0)?;
            self.layer_bwd(set, l, &ex.ids).with_context(|| format!("backward of layer {l}"))?;
            tm.bwd += lap(&dev, &mut t0)?;
        }
        Ok(ExampleOut { loss_sum: ho.loss_sum, ntok, ce: ho.ce, times: tm })
    }

    /// A batch: the sum of the examples' steps (gradient accumulation; the loss is normalised by the batch's trained
    /// tokens, so the accumulated gradient is exactly dL/dθ of the batch loss). Does not zero the gradients and does not
    /// step the optimizer.
    pub fn step_batch(&mut self, set: &LoraSet, exs: &[Example]) -> Result<BatchOut> {
        self.check_set(set)?;
        let n_tok: usize = exs.iter().map(trained_tokens).sum();
        ensure!(n_tok > 0, "the batch has no trained tokens");
        let inv = 1.0 / n_tok as f32;
        let mut out = BatchOut { loss: 0.0, n_tok, loss_sum: Vec::new(), ntok: Vec::new(), examples: Vec::new(), times: Times::default() };
        for ex in exs {
            let r = self.step(set, ex, inv)?;
            out.loss_sum.push(r.loss_sum);
            out.ntok.push(r.ntok);
            out.times.add(&r.times);
            out.examples.push(r);
        }
        out.loss = out.loss_sum.iter().sum::<f64>() / n_tok as f64;
        Ok(out)
    }

    /// The batch loss without gradients (forward + head CE, bitwise the step's loss): (loss, per-example loss sums).
    pub fn loss_batch(&mut self, exs: &[Example]) -> Result<(f64, Vec<f64>)> {
        let m = self.f.m;
        let e = m.cfg.n_embd;
        let n_tok: usize = exs.iter().map(trained_tokens).sum();
        ensure!(n_tok > 0, "the batch has no trained tokens");
        let mut sums = Vec::with_capacity(exs.len());
        for ex in exs {
            let t = ex.ids.len();
            ensure!(t >= 2 && t <= self.max_rows, "example of {t} tokens");
            self.f.trunk(ex, self.layers, None)?;
            let mixh = view(&self.dmix, DType::F32, &[t, e]);
            self.bwd.hc_mix_fwd(&m.head, &self.f.residual(t), t, &mixh, None)?;
            sums.push(self.bwd.head_loss(&m.output, &mixh, ex)?.loss_sum);
        }
        Ok((sums.iter().sum::<f64>() / n_tok as f64, sums))
    }

    /// Layer l's input from the host store into res_in and the forward's residual, its MoE output into blk_moe.
    fn restore(&self, l: usize, t: usize) -> Result<()> {
        let dev = &*self.f.dev;
        let st = &self.store;
        let hcw = st.inputs.hcw;
        st.inputs.buf.htod_async(l * st.inputs.max_rows * hcw * 4, self.res_in.ptr, t * hcw * 4)?;
        dev.dtod(self.f.sc.res.ptr, self.res_in.ptr, t * hcw * 4)?;
        st.moe.htod_async(st.moe_off(l), self.blk_moe.ptr, t * st.e * 4)
    }

    /// res_mid + 2 sigmoid(inj_ffn) blk_moe (the forward's last combine) vs the saved input of layer l+1, bitwise.
    fn check_recompute(&mut self, l: usize, t: usize) -> Result<()> {
        let dev = &*self.f.dev;
        let c = &self.f.c;
        let (e, hcw) = (c.n_embd, c.hcw());
        let tmp = &self.dproj;
        dev.dtod(tmp.ptr, self.f.sc.res.ptr, t * hcw * 4)?;
        dev.launch_n("k_hc_combine", t * hcw, &[Arg::Ptr(tmp.ptr), Arg::Ptr(self.blk_moe.ptr), Arg::Ptr(self.f.sc.inj.ptr), Arg::I32(t as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])?;
        let got: Vec<f32> = dev.dtoh_at(tmp.ptr, t * hcw)?;
        dev.sync()?;
        let want = self.store.inputs.get(l + 1);
        let bad = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if bad > 0 {
            self.recompute_mismatches.push((l, bad));
        }
        Ok(())
    }

    fn lora<'s>(set: &'s LoraSet, l: usize, name: &str) -> Option<(&'s LoraSet, usize)> {
        set.find(l, name).map(|i| (set, i))
    }

    /// The backward of layer l after its recompute; dres: the gradient of the layer's output streams on entry, of its
    /// input on return.
    fn layer_bwd(&self, set: &LoraSet, l: usize, toks: &[u32]) -> Result<()> {
        let f = &self.f;
        let m = f.m;
        let c = &f.c;
        let dev = &*f.dev;
        let bw = &self.bwd;
        let sc = &f.sc;
        let kp = &self.keep;
        let t = toks.len();
        let (e, hcw, hc) = (c.n_embd, c.hcw(), c.hc);
        let layer = &m.layers[l];
        let f32v = |x: &Tensor, w: usize| view(x, DType::F32, &[t, w]);
        let res_in = f32v(&self.res_in, hcw);
        let res_mid = f.residual(t);
        let dres = f32v(&self.dres, hcw);
        let dblk = f32v(&self.dblk, e);
        let dinj = f32v(&self.dinj, hc);
        let dmix = f32v(&self.dmix, e);
        // FFN side: combine, MoE, hc_ffn mixer
        bw.hc_combine_bwd(&dres, &f32v(&self.blk_moe, e), &f32v(&sc.inj, hc), t, &dblk, &dinj)?;
        dev.memset_at(dmix.ptr, t * e * 4)?;
        bw.moe_bwd(&layer.moe, &f32v(&sc.mix, e), &dblk, t, &dmix)?;
        bw.hc_mix_bwd(&layer.hc_ffn, &res_mid, &dmix, Some(&dinj), t, &dres)?;
        // mixer side: combine, output projection, sequence mixer, input projections (dmix = grad of the mixer input)
        bw.hc_combine_bwd(&dres, &f32v(&kp.blk, e), &f32v(&kp.inj, hc), t, &dblk, &dinj)?;
        let xa = view(&kp.xa, DType::BF16, &[t, e]);
        match &layer.mixer {
            Mixer::Gdn { qkvz, ba, conv, dt, a, norm, out, .. } => {
                let (cc, di, hv) = (c.conv_ch(), c.d_inner, c.n_vhead);
                let ld = cc + di;
                let yb = view(&kp.y, DType::BF16, &[t, di]);
                let dy = f32v(&self.dy, di);
                let db = bw.to_bf16(&dblk, t * e, &bw.dyb)?;
                bw.linear_bwd(out, Self::lora(set, l, "ssm_out"), Some(&yb), &db, t, &dy, false)?;
                let w = GdnWeights { conv, dt_bias: dt, a, norm };
                let s = GdnSaved {
                    qkvz: &f32v(&sc.big, ld),
                    ba: &f32v(&sc.ab, 2 * hv),
                    cv: &f32v(&kp.cv, cc),
                    g: &view_at(&sc.ab, 3 * t * hv, DType::F32, &[t, hv]),
                    beta: &view_at(&sc.ab, 2 * t * hv, DType::F32, &[t, hv]),
                    o: &f32v(&sc.o, di),
                };
                let dq = f32v(&self.dproj, ld);
                let dba = view_at(&self.dproj, t * ld, DType::F32, &[t, 2 * hv]);
                self.gdn.backward(dev, &w, &s, &dy, t, &dq, &dba)?;
                let b = bw.to_bf16(&dq, t * ld, &bw.dyb)?;
                bw.linear_bwd(qkvz, Self::lora(set, l, "attn_qkv_gate"), Some(&xa), &b, t, &dmix, false)?;
                let b = bw.to_bf16(&dba, t * 2 * hv, &bw.dyb)?;
                bw.linear_bwd(ba, Self::lora(set, l, "ssm_beta_alpha"), Some(&xa), &b, t, &dmix, true)?;
            }
            Mixer::Attn { q, k, v, o, q_norm, k_norm, .. } => {
                let h256 = c.n_head * c.head_dim;
                let kvh = c.n_head_kv * c.head_dim;
                let yb = view(&kp.y, DType::BF16, &[t, h256]);
                let dy = f32v(&self.dy, h256);
                let db = bw.to_bf16(&dblk, t * e, &bw.dyb)?;
                bw.linear_bwd(o, Self::lora(set, l, "attn_output"), Some(&yb), &db, t, &dy, false)?;
                let s = AttnSaved {
                    qg: &f32v(&sc.big, 2 * h256),
                    k: &f32v(&sc.kk, kvh),
                    q: &f32v(&sc.cv, h256),
                    kc: &view(&sc.kc, DType::BF16, &[t, kvh]),
                    vc: &view(&sc.vc, DType::BF16, &[t, kvh]),
                    o: &f32v(&kp.cv, h256),
                    lse2: &view(&sc.lse, DType::F32, &[c.n_head * t]),
                    rope: &sc.rope,
                    wq: q_norm,
                    wk: k_norm,
                };
                let dqg = f32v(&self.dproj, 2 * h256);
                let dk = view_at(&self.dproj, t * 2 * h256, DType::F32, &[t, kvh]);
                let dv = view_at(&self.dproj, t * (2 * h256 + kvh), DType::F32, &[t, kvh]);
                self.attn.backward(dev, &s, &dy, t, &dqg, &dk, &dv)?;
                let b = bw.to_bf16(&dqg, t * 2 * h256, &bw.dyb)?;
                bw.linear_bwd(q, Self::lora(set, l, "attn_q"), Some(&xa), &b, t, &dmix, false)?;
                let b = bw.to_bf16(&dk, t * kvh, &bw.dyb)?;
                bw.linear_bwd(k, Self::lora(set, l, "attn_k"), Some(&xa), &b, t, &dmix, true)?;
                let b = bw.to_bf16(&dv, t * kvh, &bw.dyb)?;
                bw.linear_bwd(v, Self::lora(set, l, "attn_v"), Some(&xa), &b, t, &dmix, true)?;
            }
        }
        // hc_attn mixer (its input: res_after_ple on the PLE layer, else the layer input), then the PLE block
        match &layer.ple {
            Some(p) => {
                // rerun the PLE block from the input for res_after_ple (in the residual; res_mid is no longer needed)
                dev.dtod(sc.res.ptr, res_in.ptr, t * hcw * 4)?;
                f.ple(l, toks)?;
                bw.hc_mix_bwd(&layer.hc_attn, &f.residual(t), &dmix, Some(&dinj), t, &dres)?;
                // key / value of the n-gram rows (the forward's PLE overwrites its key buffer with the conv input),
                // into Keep buffers that are free by now (cv: [T, hc*E] f32 fits, blk: [T, E])
                let w = p.key.k;
                let mut pe = vec![0f32; t * w];
                m.ple_rows_of(toks, t, &mut pe)?;
                let key = f32v(&kp.cv, hcw);
                let value = f32v(&kp.blk, e);
                bw.ple_project(p, &pe, t, &key, &value)?;
                bw.ple_bwd(p, &res_in, &key, &value, t, &dres, None)?;
            }
            None => bw.hc_mix_bwd(&layer.hc_attn, &res_in, &dmix, Some(&dinj), t, &dres)?,
        }
        Ok(())
    }
}
