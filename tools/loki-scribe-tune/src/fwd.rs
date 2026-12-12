//! The stateless, full-sequence training forward of Qwen4 (GGUF "qwen4exp") with a fused, chunked, masked
//! cross-entropy.
//!
//! One example at a time: all of its T <= 2048 rows go through each decoder layer in one pass (layer by layer, not
//! chunk by chunk), always through the dequantize -> bf16 tensor-core GEMM path (never the q8 GEMV path), with fresh
//! recurrent state (DeltaNet conv / SSM state, PLE conv history) zeroed before each layer and a per-layer K/V buffer
//! of exactly T rows. Below 2052 tokens QSA attention is plain causal attention, so the dense prefill kernel runs
//! and the indexer (indexer.q_proj / k_proj, its cache and pooling) is skipped: it cannot change the output.
//!
//! The ops, their order and every rounding point are loki-scribe's prefill path (qwen4.rs `forward`, `hc_mix`,
//! `attn_mixer`, `moe`, `lin`), on the same kernels and the same weights, with the LoRA applied through
//! loki-scribe's own loader and `LoraW::gemm` (`Qwen4Model::set_loras`). Activations stay f32 between ops; every
//! linear rounds its input to bf16 and dequantizes its weight to bf16 (f32 accumulation); the residual streams are f32.
//!
//! Block inputs: before layer l runs, the 4 hyper-connection streams [T, 4*2048] f32 (layer l's input, = layer
//! l-1's output; slot `layers` is the trunk output, the head's input) go to a `BlockSink` (`HostStore`: pinned host
//! memory, copied asynchronously on the stream). P4's backward restores a block's input from there with
//! `set_residual` and recomputes it with `block`.
//!
//! The head: the `output_hc_*` mixer over all rows, then the LM head (`output`, Q6_K [248320 x 2048]) only on the
//! rows that carry loss (or all rows, for comparisons), in vocab chunks of 16384: dequantize the chunk's rows to bf16,
//! one GEMM to f32 logits [rows, chunk], fold them into a running log-sum-exp per row (kernels/ce.cu). [T, 248320]
//! logits are never materialized. Loss = Σ_t mask[t+1] · CE(logits[t], ids[t+1]) (the reference's definition,
//! voice-lora/ref/README.md; dividing by the batch's trained-token count is the caller's job).
use crate::gpu::Pinned;
use crate::st::Example;
use anyhow::{ensure, Context, Result};
use loki_scribe::cuda::{Arg, Device};
use loki_scribe::model::{bytes_of, PROF};
use loki_scribe::ops::{self, view, view_at, Epi};
use loki_scribe::quant::Linear;
use loki_scribe::qwen4::{Config, HcMix, Mixer, Moe, Qwen4Model};
use loki_scribe::tensor::{DType, Tensor};
use std::sync::Arc;

/// Longest training sequence: past 2051 tokens QSA sparse attention (and its indexer) would take over.
pub const MAX_ROWS: usize = 2048;
/// Vocab rows per LM-head chunk (multiple of 8; 248,320 = 15 x 16384 + 2560).
pub const VOCAB_CHUNK: usize = 16384;

/// Receives each block's input (the residual streams [rows, hc*E] f32 on the device) before the block runs;
/// `layer` = the number of layers run is the trunk output (the head mixer's input).
pub trait BlockSink {
    fn block_input(&mut self, layer: usize, res: &Tensor, rows: usize) -> Result<()>;
    /// After block `layer` ran: its MoE output `blk` [rows, E] f32 (the FFN branch before the hyper-connection combine;
    /// P4 keeps it so the recompute can skip the MoE forward). Default: ignored.
    fn block_output(&mut self, _layer: usize, _blk: &Tensor, _rows: usize) -> Result<()> {
        Ok(())
    }
}

/// Block inputs in pinned host memory: slot l = layer l's input, [max_rows, hc*E] f32 each.
pub struct HostStore {
    pub buf: Pinned,
    pub slots: usize,
    pub max_rows: usize,
    pub hcw: usize,
    pub rows: usize,
}

impl HostStore {
    pub fn new(dev: &Arc<Device>, slots: usize, max_rows: usize, hcw: usize) -> Result<HostStore> {
        Ok(HostStore { buf: Pinned::new(dev, slots * max_rows * hcw * 4)?, slots, max_rows, hcw, rows: 0 })
    }
    pub fn bytes(&self) -> usize {
        self.buf.len
    }
    /// Slot `l` ([rows, hc*E]); the device must have been synced since the forward.
    pub fn get(&self, l: usize) -> &[f32] {
        self.buf.f32s(l * self.max_rows * self.hcw, self.rows * self.hcw)
    }
}

impl BlockSink for HostStore {
    fn block_input(&mut self, layer: usize, res: &Tensor, rows: usize) -> Result<()> {
        ensure!(layer < self.slots && rows <= self.max_rows, "block store: slot {layer} / {rows} rows out of range");
        self.rows = rows;
        self.buf.dtoh_async(layer * self.max_rows * self.hcw * 4, res.ptr, rows * self.hcw * 4)
    }
}

/// Which rows get logits and a CE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadRows {
    /// rows t whose target ids[t+1] is trained (mask[t+1] = 1): what training needs
    Trained,
    /// every row t < T-1 (per-position CE everywhere, for comparisons)
    All,
}

pub struct Opts {
    /// decoder layers to run (the first K, then the head), <= n_layer
    pub layers: usize,
    pub head_rows: HeadRows,
    /// rows whose full logit row [vocab] is returned (they get a CE too)
    pub logit_rows: Vec<usize>,
    /// return the head mixer's output (the LM head's input) for every row
    pub want_final: bool,
}

pub struct FwdOut {
    /// [T-1]: CE(logits[t], ids[t+1]); NaN where not computed
    pub ce: Vec<f32>,
    /// Σ_t mask[t+1] · ce[t] (f64)
    pub loss_sum: f64,
    /// Σ_{t>=1} mask[t]
    pub ntok: usize,
    /// full logit rows for `Opts::logit_rows`, in that order
    pub logits: Vec<Vec<f32>>,
    /// [T, E] the head mixer's output (empty unless `want_final`)
    pub final_mix: Vec<f32>,
    /// the token embeddings [T, E] (the trunk input, repeated into the streams)
    pub emb: Vec<f32>,
}

/// Activation scratch for up to `rows` rows (the shapes of loki-scribe's prefill scratch). P4's step reads the
/// intermediates a recompute leaves here (see `Fwd::recompute`).
pub(crate) struct Scratch {
    pub(crate) rows: usize,
    pub(crate) res: Tensor,
    pub(crate) xn: Tensor,
    pub(crate) gate: Tensor,
    pub(crate) big: Tensor,
    pub(crate) cv: Tensor,
    pub(crate) o: Tensor,
    pub(crate) mix: Tensor,
    pub(crate) blk: Tensor,
    pub(crate) sh: Tensor,
    pub(crate) lo: Tensor,
    pub(crate) inj: Tensor,
    pub(crate) kk: Tensor,
    pub(crate) ab: Tensor,
    pub(crate) fg: Tensor,
    pub(crate) fu: Tensor,
    pub(crate) ple_in: Tensor,
    pub(crate) rope: Tensor,
    pub(crate) opb: Tensor,
    pub(crate) deq: Tensor,
    pub(crate) ids: Tensor,
    pub(crate) wts: Tensor,
    pub(crate) shg: Tensor,
    pub(crate) ey: Tensor,
    pub(crate) egx: Tensor,
    pub(crate) egu: Tensor,
    pub(crate) eh: Tensor,
    pub(crate) lora_t: Tensor,
    // one sequence's fresh state, zeroed before every layer that uses it
    pub(crate) kc: Tensor,
    pub(crate) vc: Tensor,
    pub(crate) conv_st: Tensor,
    pub(crate) ssm_st: Tensor,
    pub(crate) ple_st: Tensor,
    /// device tables: pointer tables (one sequence) and per-row sequence / position
    pub(crate) tabs: Tensor,
    // head
    pub(crate) hx: Tensor,
    pub(crate) hidx: Tensor,
    pub(crate) tgt: Tensor,
    pub(crate) lg: Tensor,
    pub(crate) lm: Tensor,
    pub(crate) ls: Tensor,
    pub(crate) lz: Tensor,
    pub(crate) lce: Tensor,
    /// attention softmax LSE (log2 domain) [n_head, rows], written by the LSE attention variants
    pub(crate) lse: Tensor,
}

// byte offsets in Scratch::tabs
const T_CONV: u64 = 0;
const T_SSM: u64 = 8;
const T_K: u64 = 16;
const T_V: u64 = 24;
const T_PLE: u64 = 32;
const T_RSEQ: u64 = 256;

/// Which attention kernel the full-attention layers run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnImpl {
    /// loki-scribe's `k_attn_prefill` (f32 CUDA cores); a recompute runs `k_attn_prefill_lse`, bit-identical + LSE
    Exact,
    /// `bwd_attn::attn_fwd_lse_tc` (bf16 tensor cores, ~20x faster, bf16-level differences) in forward and recompute
    TensorCore,
}

/// The MoE expert choice: free (top-8 of the router, as always), recorded (free, and every MoE call's ids kept in call
/// order), or replayed (the recorded ids in call order, weights renormalized over them: `k_router_fixed`). Replay makes
/// the loss a smooth function of the LoRA for P4's directional-derivative check (the top-8 choice is piecewise constant;
/// the gradient treats it as fixed).
pub enum Route {
    Free,
    Record(Vec<Vec<i32>>),
    Replay(Vec<Vec<i32>>, usize),
}

/// What a recompute (`Fwd::recompute`) copies out of the scratch because the forward overwrites it later in the block
/// (P4's backward reads it). Allocated once for `rows` rows.
pub struct Keep {
    /// DeltaNet: the conv output after the L2 norm (`k_gdn`'s input, [T, conv_ch]); attention: the attention output
    /// before the gate ([T, n_head*256])
    pub cv: Tensor,
    /// the mixer projections' bf16 input (the hc_attn mixer output rounded) [T, E]
    pub xa: Tensor,
    /// the output projection's bf16 input (gated-norm output / gated attention output) [T, d_inner or n_head*256]
    pub y: Tensor,
    /// the mixer output (before the combine) [T, E] f32
    pub blk: Tensor,
    /// the hc_attn mixer's pre-sigmoid inject weights [T, hc] f32
    pub inj: Tensor,
}

impl Keep {
    pub fn new(dev: &Device, c: &Config, rows: usize) -> Result<Keep> {
        let h256 = c.n_head * c.head_dim;
        Ok(Keep {
            cv: Tensor::new(dev, DType::F32, &[rows * c.conv_ch().max(h256)])?,
            xa: Tensor::new(dev, DType::BF16, &[rows * c.n_embd])?,
            y: Tensor::new(dev, DType::BF16, &[rows * c.d_inner.max(h256)])?,
            blk: Tensor::new(dev, DType::F32, &[rows * c.n_embd])?,
            inj: Tensor::new(dev, DType::F32, &[rows * c.hc])?,
        })
    }
    pub fn bytes(&self) -> usize {
        [&self.cv, &self.xa, &self.y, &self.blk, &self.inj].iter().map(|t| t.bytes()).sum()
    }
}

pub struct Fwd<'m> {
    pub m: &'m Qwen4Model,
    pub dev: Arc<Device>,
    pub c: Config,
    pub(crate) sc: Scratch,
    t_rpos: u64,
    /// rows the LM head of `forward` can take (0 for a trunk-only forward: P4 runs the head through `Bwd`)
    head_cap: usize,
    /// the attention kernel (default `Exact`); P4 must use the same in forward and recompute
    pub attn_impl: AttnImpl,
    /// the MoE expert choice (default free; see `Route`)
    pub route: std::cell::RefCell<Route>,
}

fn widest(m: &Qwen4Model, head: bool) -> usize {
    let c = &m.cfg;
    let mut w = 2 * c.ff_exp * c.n_embd;
    let mut see = |l: &Linear| w = w.max(l.n * l.k);
    for l in &m.layers {
        for h in [&l.hc_attn, &l.hc_ffn] {
            see(&h.down);
            see(&h.up);
        }
        see(&l.moe.sg);
        see(&l.moe.su);
        see(&l.moe.sd);
        match &l.mixer {
            Mixer::Attn { q, k, v, o, .. } => [q, k, v, o].into_iter().for_each(&mut see),
            Mixer::Gdn { qkvz, ba, out, .. } => [qkvz, ba, out].into_iter().for_each(&mut see),
        }
        if let Some(p) = &l.ple {
            see(&p.key);
            see(&p.value);
        }
    }
    see(&m.head.down);
    see(&m.head.up);
    if head {
        w = w.max(VOCAB_CHUNK * c.n_embd);
    }
    w
}

impl<'m> Fwd<'m> {
    /// Scratch for sequences of up to `max_rows` tokens (<= MAX_ROWS).
    pub fn new(m: &'m Qwen4Model, max_rows: usize) -> Result<Fwd<'m>> {
        Self::with_head(m, max_rows, max_rows)
    }

    /// `new` with an LM head for at most `head_rows` rows (0: trunk only, `forward` refuses to run the head; saves the
    /// [rows, 16384] logit chunk and the vocab-sized dequant scratch).
    pub fn with_head(m: &'m Qwen4Model, max_rows: usize, head_rows: usize) -> Result<Fwd<'m>> {
        ensure!(max_rows >= 1 && max_rows <= MAX_ROWS, "training sequences are limited to {MAX_ROWS} tokens (QSA sparse attention past that)");
        let c = m.cfg.clone();
        let dev = m.dev.clone();
        let d = &*dev;
        let r = max_rows;
        let (e, hcw) = (c.n_embd, c.hcw());
        let h256 = c.n_head * c.head_dim;
        let k = c.n_used;
        let wide = hcw.max(c.conv_ch() + c.d_inner).max(2 * h256);
        let kvh = c.n_head_kv * c.head_dim;
        let f = |n: usize| Tensor::new(d, DType::F32, &[n]);
        let hr = head_rows.clamp(1, r);
        let sc = Scratch {
            rows: r,
            res: f(r * hcw)?,
            xn: f(r * hcw)?,
            gate: f(r * hcw)?,
            big: f(r * (c.conv_ch() + c.d_inner).max(2 * h256))?,
            cv: f(r * c.conv_ch().max(h256))?,
            o: f(r * c.d_inner.max(h256))?,
            mix: f(r * e)?,
            blk: f(r * e)?,
            sh: f(r * e)?,
            lo: f(r * (c.hc_lr + 8))?,
            inj: f(r * c.hc)?,
            kk: f(r * 2 * kvh)?,
            ab: f(4 * r * c.n_vhead)?,
            fg: f(r * c.ff_sh)?,
            fu: f(r * c.ff_sh)?,
            ple_in: f(r * e)?,
            rope: f(r * 64)?,
            opb: Tensor::new(d, DType::BF16, &[r * wide])?,
            deq: Tensor::new(d, DType::BF16, &[widest(m, head_rows > 0)])?,
            ids: Tensor::new(d, DType::I32, &[r * k])?,
            wts: f(r * k)?,
            shg: f(r)?,
            ey: f(r * e)?,
            egx: Tensor::new(d, DType::BF16, &[r * e])?,
            egu: Tensor::new(d, DType::BF16, &[r * 2 * c.ff_exp])?,
            eh: Tensor::new(d, DType::BF16, &[r * c.ff_exp])?,
            lora_t: Tensor::new(d, DType::BF16, &[r * loki_scribe::lora::MAX_RANK])?,
            kc: Tensor::new(d, DType::BF16, &[r * kvh])?,
            vc: Tensor::new(d, DType::BF16, &[r * kvh])?,
            conv_st: f(3 * c.conv_ch())?,
            ssm_st: f(c.n_vhead * 128 * 128)?,
            ple_st: f(9 * hcw)?,
            tabs: Tensor::new(d, DType::U8, &[T_RSEQ as usize + 2 * r * 4])?,
            hx: Tensor::new(d, DType::BF16, &[hr * e])?,
            hidx: Tensor::new(d, DType::I32, &[hr])?,
            tgt: Tensor::new(d, DType::I32, &[hr])?,
            lg: f(hr * VOCAB_CHUNK)?,
            lm: f(hr)?,
            ls: f(hr)?,
            lz: f(hr)?,
            lce: f(hr)?,
            lse: f(c.n_head * r)?,
        };
        // constant tables: one sequence (row_seq 0), row positions 0..r, the state pointers; rope of positions 0..r
        let mut blob = vec![0u8; T_RSEQ as usize];
        for (o, p) in [(T_CONV, sc.conv_st.ptr), (T_SSM, sc.ssm_st.ptr), (T_K, sc.kc.ptr), (T_V, sc.vc.ptr), (T_PLE, sc.ple_st.ptr)] {
            blob[o as usize..o as usize + 8].copy_from_slice(&p.to_le_bytes());
        }
        blob.extend(std::iter::repeat(0u8).take(r * 4));
        blob.extend((0..r as i32).flat_map(|p| p.to_le_bytes()));
        dev.htod_at(sc.tabs.ptr, &blob)?;
        let mut rope = vec![0f32; r * 64];
        for p in 0..r {
            m.rope_row([p as i64; 3], &mut rope[p * 64..p * 64 + 64]);
        }
        dev.htod_at(sc.rope.ptr, bytes_of(&rope))?;
        let t_rpos = sc.tabs.ptr + T_RSEQ + (r * 4) as u64;
        Ok(Fwd { m, dev, c, sc, t_rpos, head_cap: head_rows.min(r), attn_impl: AttnImpl::Exact, route: std::cell::RefCell::new(Route::Free) })
    }

    /// Device bytes of this forward's scratch.
    pub fn scratch_bytes(&self) -> usize {
        let s = &self.sc;
        [&s.res, &s.xn, &s.gate, &s.big, &s.cv, &s.o, &s.mix, &s.blk, &s.sh, &s.lo, &s.inj, &s.kk, &s.ab, &s.fg, &s.fu, &s.ple_in, &s.rope, &s.opb, &s.deq, &s.ids, &s.wts, &s.shg, &s.ey, &s.egx, &s.egu, &s.eh, &s.lora_t, &s.kc, &s.vc, &s.conv_st, &s.ssm_st, &s.ple_st, &s.tabs, &s.hx, &s.hidx, &s.tgt, &s.lg, &s.lm, &s.ls, &s.lz, &s.lce, &s.lse]
            .iter()
            .map(|t| t.bytes())
            .sum()
    }

    pub fn max_rows(&self) -> usize {
        self.sc.rows
    }

    /// The residual streams [rows, hc*E] (the current block's input, or after the last block the trunk output).
    pub fn residual(&self, rows: usize) -> Tensor {
        view(&self.sc.res, DType::F32, &[rows, self.c.hcw()])
    }

    /// Load a saved block input (slot `l` of `store`) as the residual, to recompute block l (P4).
    pub fn set_residual(&self, store: &HostStore, l: usize) -> Result<()> {
        store.buf.htod_async(l * store.max_rows * store.hcw * 4, self.sc.res.ptr, store.rows * store.hcw * 4)
    }

    /// The forward of one example: the first `opts.layers` layers, the head, the CE of the selected rows.
    pub fn forward(&self, ex: &Example, opts: &Opts, sink: Option<&mut dyn BlockSink>) -> Result<FwdOut> {
        self.forward_from(ex, opts, None, sink)
    }

    /// `forward`, optionally starting at layer `l0` from given residual streams [T, hc*E] (layer l0's input, e.g. a
    /// reference's saved hidden state: layer-by-layer bisection) instead of the embeddings at layer 0.
    pub fn forward_from(&self, ex: &Example, opts: &Opts, start: Option<(usize, &[f32])>, sink: Option<&mut dyn BlockSink>) -> Result<FwdOut> {
        let emb = self.trunk_from(ex, opts.layers, start, sink)?;
        let mut out = PROF.time_val(&self.dev, "head", || self.head(ex, opts))?;
        out.emb = emb;
        Ok(out)
    }

    /// The trunk only (embeddings, the first `layers` layers; no head): leaves the trunk output in the residual
    /// (`residual(T)`). Returns the token embeddings [T, E]. P4's training forward.
    pub fn trunk(&self, ex: &Example, layers: usize, sink: Option<&mut dyn BlockSink>) -> Result<Vec<f32>> {
        self.trunk_from(ex, layers, None, sink)
    }

    /// `trunk` starting at layer l0 from given streams (layer l0's input) instead of the embeddings.
    pub fn trunk_from(&self, ex: &Example, layers: usize, start: Option<(usize, &[f32])>, mut sink: Option<&mut dyn BlockSink>) -> Result<Vec<f32>> {
        let c = &self.c;
        let dev = &*self.dev;
        let (e, hcw) = (c.n_embd, c.hcw());
        let t = ex.ids.len();
        ensure!(t >= 2 && ex.mask.len() == t, "an example needs >= 2 tokens and a mask of the same length");
        ensure!(t <= self.sc.rows, "example of {t} tokens exceeds this forward's {} rows (max {MAX_ROWS})", self.sc.rows);
        ensure!(layers <= c.n_layer, "--layers {} exceeds the model's {} layers", layers, c.n_layer);
        // embeddings, repeated into the hc streams
        let mut emb = vec![0f32; t * e];
        for (i, &tk) in ex.ids.iter().enumerate() {
            self.m.embed(tk, &mut emb[i * e..(i + 1) * e])?;
        }
        let l0 = match start {
            None => {
                dev.htod_at(self.sc.blk.ptr, bytes_of(&emb))?;
                dev.launch_n("k_hc_init", t * hcw, &[Arg::Ptr(self.sc.blk.ptr), Arg::Ptr(self.sc.res.ptr), Arg::I32(t as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])?;
                0
            }
            Some((l0, res)) => {
                ensure!(l0 <= layers && res.len() == t * hcw, "start at layer {l0}: residual of {} values (want {})", res.len(), t * hcw);
                dev.htod_at(self.sc.res.ptr, bytes_of(res))?;
                l0
            }
        };
        for l in l0..layers {
            if let Some(s) = sink.as_mut() {
                s.block_input(l, &self.residual(t), t)?;
            }
            self.block(l, &ex.ids)?;
            if let Some(s) = sink.as_mut() {
                s.block_output(l, &view(&self.sc.blk, DType::F32, &[t, e]), t)?;
            }
        }
        if let Some(s) = sink.as_mut() {
            s.block_input(layers, &self.residual(t), t)?;
        }
        Ok(emb)
    }

    /// Decoder layer `l` on the current residual (all rows of the sequence `toks`), in place. On return sc.blk holds
    /// the MoE output and sc.inj the hc_ffn inject weights (the final combine reads them and leaves them).
    pub fn block(&self, l: usize, toks: &[u32]) -> Result<()> {
        let c = &self.c;
        let dev = &*self.dev;
        let sc = &self.sc;
        let rows = toks.len();
        let (e, hcw) = (c.n_embd, c.hcw());
        let layer = &self.m.layers[l];
        let res = self.residual(rows);
        self.ple(l, toks)?;
        self.mixer_half(l, rows, None)?;
        // ---------------- mixture of experts
        self.hc_mix(&layer.hc_ffn, rows)?;
        PROF.time(dev, "moe", || self.moe(&layer.moe, rows))?;
        dev.launch_n("k_hc_combine", rows * hcw, &[Arg::Ptr(res.ptr), Arg::Ptr(sc.blk.ptr), Arg::Ptr(sc.inj.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])
    }

    /// P4's block recompute: layer `l` from its input (the residual) up to the MoE input, with exactly `block`'s ops
    /// (attention through the LSE-writing variant of the configured kernel, same output bits), copying into `keep`
    /// what the block overwrites later. On return: residual = the streams after the mixer combine (`res_mid`, the
    /// hc_ffn mixer's input), sc.mix = the MoE input, sc.inj = the hc_ffn inject weights; DeltaNet: sc.big = the qkvz
    /// projection output, sc.ab = the raw beta|alpha projection [T, 2*hv], beta (sigmoid'ed) at 2*T*hv and g at
    /// 3*T*hv ([T, hv] each), sc.o = the scan output; attention: sc.big = the attn_q output (per head q | gate),
    /// sc.kk = the attn_k output, sc.cv = q after norm + RoPE, sc.kc / sc.vc = K / V (bf16), sc.lse = the LSE; plus
    /// `keep` (see `Keep`). The MoE is not run (P4 keeps its output from the forward, `BlockSink::block_output`).
    pub fn recompute(&self, l: usize, toks: &[u32], keep: &Keep) -> Result<()> {
        let rows = toks.len();
        self.ple(l, toks)?;
        self.mixer_half(l, rows, Some(keep))?;
        self.hc_mix(&self.m.layers[l].hc_ffn, rows)
    }

    /// The PLE n-gram block of layer `l` (before the mixer's hyper-connection), if the layer has one, on the residual
    /// in place. Returns whether it has one.
    pub fn ple(&self, l: usize, toks: &[u32]) -> Result<bool> {
        let c = &self.c;
        let dev = &*self.dev;
        let sc = &self.sc;
        let rows = toks.len();
        let (e, hcw) = (c.n_embd, c.hcw());
        let layer = &self.m.layers[l];
        let res = self.residual(rows);
        let Some(p) = &layer.ple else { return Ok(false) };
        {
            let pc = c.ple.as_ref().unwrap();
            let w = pc.heads * pc.head_dim;
            let mut pe = vec![0f32; rows * w];
            self.m.ple_rows_of(toks, rows, &mut pe)?;
            dev.htod_at(sc.ple_in.ptr, bytes_of(&pe))?;
            let pin = view(&sc.ple_in, DType::F32, &[rows, w]);
            let src = self.operand(&pin, rows, w)?;
            let key = view(&sc.gate, DType::F32, &[rows, hcw]);
            let value = view(&sc.sh, DType::F32, &[rows, e]);
            self.lin(&p.key, &src, rows, &key)?;
            self.lin(&p.value, &src, rows, &value)?;
            let gated = view(&sc.xn, DType::F32, &[rows, hcw]);
            dev.launch("k_ple_gate", ((rows * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(key.ptr), Arg::Ptr(res.ptr), Arg::Ptr(p.norm_key.ptr), Arg::Ptr(p.norm_query.ptr), Arg::Ptr(value.ptr), Arg::Ptr(gated.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
            dev.launch("k_group_rmsnorm", ((rows * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(gated.ptr), Arg::Ptr(p.norm_conv.ptr), Arg::Ptr(key.ptr), Arg::Ptr(0), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
            dev.memset_at(sc.ple_st.ptr, sc.ple_st.bytes())?;
            dev.launch_n("k_ple_conv", hcw, &[Arg::Ptr(key.ptr), Arg::Ptr(gated.ptr), Arg::Ptr(res.ptr), Arg::Ptr(sc.tabs.ptr + T_PLE), Arg::Ptr(p.conv.ptr), Arg::I32(1), Arg::I32(rows as i32), Arg::I32(hcw as i32), Arg::Ptr(0), Arg::I64(0)])?;
        }
        Ok(true)
    }

    /// The token-mixer half of layer `l`: hc_attn mixer, sequence mixer, combine. `keep`: the recompute (copies into
    /// `keep`, the LSE attention variant).
    fn mixer_half(&self, l: usize, rows: usize, keep: Option<&Keep>) -> Result<()> {
        let c = &self.c;
        let dev = &*self.dev;
        let sc = &self.sc;
        let (e, hcw) = (c.n_embd, c.hcw());
        let layer = &self.m.layers[l];
        let res = self.residual(rows);
        self.hc_mix(&layer.hc_attn, rows)?;
        let mix = view(&sc.mix, DType::F32, &[rows, e]);
        let blk = view(&sc.blk, DType::F32, &[rows, e]);
        let a = self.operand(&mix, rows, e)?;
        if let Some(k) = keep {
            dev.dtod(k.xa.ptr, a.ptr, rows * e * 2)?;
        }
        match &layer.mixer {
            Mixer::Gdn { qkvz, ba, conv, dt, a: aa, norm, out, .. } => {
                let cc = c.conv_ch();
                let hv = c.n_vhead;
                let ld = cc + c.d_inner;
                let qz = view(&sc.big, DType::F32, &[rows, ld]);
                let bab = view(&sc.ab, DType::F32, &[rows, 2 * hv]);
                self.lin(qkvz, &a, rows, &qz)?;
                self.lin(ba, &a, rows, &bab)?;
                let be = view_at(&sc.ab, 2 * rows * hv, DType::F32, &[rows, hv]);
                let al = view_at(&sc.ab, 3 * rows * hv, DType::F32, &[rows, hv]);
                dev.launch_n("k_split_ba", rows * hv, &[Arg::Ptr(bab.ptr), Arg::Ptr(be.ptr), Arg::Ptr(al.ptr), Arg::I32(rows as i32), Arg::I32(hv as i32)])?;
                let cv = view(&sc.cv, DType::F32, &[rows, cc]);
                dev.memset_at(sc.conv_st.ptr, sc.conv_st.bytes())?;
                dev.launch_n("k_conv_silu", cc, &[Arg::Ptr(qz.ptr), Arg::I32(ld as i32), Arg::Ptr(conv.ptr), Arg::Ptr(sc.tabs.ptr + T_CONV), Arg::Ptr(cv.ptr), Arg::I32(1), Arg::I32(rows as i32), Arg::I32(cc as i32), Arg::Ptr(0), Arg::I64(0)])?;
                let qk_heads = 2 * c.n_kgroup;
                dev.launch_n("k_l2norm_heads", rows * qk_heads * 32, &[Arg::Ptr(cv.ptr), Arg::I32(cc as i32), Arg::I32(rows as i32), Arg::I32(qk_heads as i32), Arg::F32(c.eps)])?;
                dev.launch_n("k_gdn_gates", rows * hv, &[Arg::Ptr(al.ptr), Arg::Ptr(be.ptr), Arg::Ptr(dt.ptr), Arg::Ptr(aa.ptr), Arg::I32(rows as i32), Arg::I32(hv as i32)])?;
                let o = view(&sc.o, DType::F32, &[rows, c.d_inner]);
                dev.memset_at(sc.ssm_st.ptr, sc.ssm_st.bytes())?;
                PROF.time(dev, "gdn_scan", || dev.launch(
                    "k_gdn",
                    (hv as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &[Arg::Ptr(cv.ptr), Arg::I32(cc as i32), Arg::Ptr(al.ptr), Arg::Ptr(be.ptr), Arg::Ptr(sc.tabs.ptr + T_SSM), Arg::Ptr(o.ptr), Arg::I32(rows as i32), Arg::I32(hv as i32), Arg::I32(c.n_kgroup as i32), Arg::F32(1.0 / (c.d_state as f32).sqrt()), Arg::Ptr(0), Arg::I64(0)],
                ))?;
                let y = view(&sc.cv, DType::F32, &[rows, c.d_inner]);
                if let Some(k) = keep {
                    // y overwrites cv below; the backward needs k_gdn's input
                    dev.dtod(k.cv.ptr, cv.ptr, rows * cc * 4)?;
                }
                dev.launch_n("k_gated_rmsnorm_sig", rows * hv * 32, &[Arg::Ptr(o.ptr), Arg::Ptr(qz.ptr + (cc * 4) as u64), Arg::I32(ld as i32), Arg::Ptr(norm.ptr), Arg::Ptr(y.ptr), Arg::I32(rows as i32), Arg::I32(hv as i32), Arg::F32(c.eps)])?;
                let ya = self.operand(&y, rows, c.d_inner)?;
                if let Some(k) = keep {
                    dev.dtod(k.y.ptr, ya.ptr, rows * c.d_inner * 2)?;
                }
                self.lin(out, &ya, rows, &blk)?;
            }
            Mixer::Attn { q, k, v, o, q_norm, k_norm, .. } => {
                let (hq, hk, hd) = (c.n_head, c.n_head_kv, c.head_dim);
                let qg = view(&sc.big, DType::F32, &[rows, 2 * hq * hd]);
                let kk = view(&sc.kk, DType::F32, &[rows, hk * hd]);
                let vv = view_at(&sc.kk, rows * hk * hd, DType::F32, &[rows, hk * hd]);
                self.lin(q, &a, rows, &qg)?;
                self.lin(k, &a, rows, &kk)?;
                self.lin(v, &a, rows, &vv)?;
                let qf = view(&sc.cv, DType::F32, &[rows, hq * hd]);
                let rseq = sc.tabs.ptr + T_RSEQ;
                dev.launch_n(
                    "k_qk_norm_rope",
                    rows * (hq + hk) * 32,
                    &[Arg::Ptr(qg.ptr), Arg::Ptr(kk.ptr), Arg::Ptr(vv.ptr), Arg::Ptr(q_norm.ptr), Arg::Ptr(k_norm.ptr), Arg::Ptr(sc.rope.ptr), Arg::Ptr(qf.ptr), Arg::Ptr(sc.tabs.ptr + T_K), Arg::Ptr(sc.tabs.ptr + T_V), Arg::Ptr(rseq), Arg::Ptr(self.t_rpos), Arg::I32(rows as i32), Arg::I32(hq as i32), Arg::I32(hk as i32), Arg::F32(c.eps)],
                )?;
                let ao = view(&sc.o, DType::F32, &[rows, hq * hd]);
                let scale_log2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                let kc = view(&sc.kc, DType::BF16, &[rows, hk * hd]);
                let vc = view(&sc.vc, DType::BF16, &[rows, hk * hd]);
                let ad = crate::bwd_attn::AttnDims::from_config(c);
                match (self.attn_impl, keep.is_some()) {
                    (AttnImpl::Exact, false) => PROF.time(dev, "attn_core", || dev.launch(
                        "k_attn_prefill",
                        (((rows + 31) / 32) as u32, hq as u32, 1),
                        (256, 1, 1),
                        ops::ATTN_PREFILL_SMEM,
                        &[Arg::Ptr(qf.ptr), Arg::Ptr(sc.kc.ptr), Arg::Ptr(sc.vc.ptr), Arg::Ptr(ao.ptr), Arg::I32(rows as i32), Arg::I32(0), Arg::I32(hq as i32), Arg::I32(hk as i32), Arg::F32(scale_log2)],
                    ))?,
                    // the same code as k_attn_prefill (bit-identical output) that also writes the LSE
                    (AttnImpl::Exact, true) => PROF.time(dev, "attn_core", || crate::bwd_attn::attn_fwd_lse(dev, &ad, &qf, &kc, &vc, &ao, &sc.lse, rows))?,
                    (AttnImpl::TensorCore, _) => PROF.time(dev, "attn_core", || crate::bwd_attn::attn_fwd_lse_tc(dev, &ad, &qf, &kc, &vc, &ao, &sc.lse, rows))?,
                }
                if let Some(k) = keep {
                    // the gate is applied in place: the backward needs the attention output before it
                    dev.dtod(k.cv.ptr, ao.ptr, rows * hq * hd * 4)?;
                }
                dev.launch_n("k_attn_gate", rows * hq * hd, &[Arg::Ptr(ao.ptr), Arg::Ptr(qg.ptr), Arg::I32(rows as i32), Arg::I32(hq as i32)])?;
                let y = self.operand(&ao, rows, hq * hd)?;
                if let Some(k) = keep {
                    dev.dtod(k.y.ptr, y.ptr, rows * hq * hd * 2)?;
                }
                self.lin(o, &y, rows, &blk)?;
            }
        }
        dev.launch_n("k_hc_combine", rows * hcw, &[Arg::Ptr(res.ptr), Arg::Ptr(blk.ptr), Arg::Ptr(sc.inj.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])?;
        if let Some(k) = keep {
            dev.dtod(k.blk.ptr, blk.ptr, rows * e * 4)?;
            dev.dtod(k.inj.ptr, sc.inj.ptr, rows * c.hc * 4)?;
        }
        Ok(())
    }

    /// The head on the current residual: output_hc mixer over all rows, then the chunked LM head + CE on the
    /// selected rows.
    fn head(&self, ex: &Example, opts: &Opts) -> Result<FwdOut> {
        let c = &self.c;
        let dev = &*self.dev;
        let sc = &self.sc;
        let e = c.n_embd;
        let t = ex.ids.len();
        self.hc_mix(&self.m.head, t)?;
        let final_mix = if opts.want_final { dev.dtoh_at::<f32>(sc.mix.ptr, t * e)? } else { Vec::new() };
        let mut sel: Vec<usize> = match opts.head_rows {
            HeadRows::Trained => (0..t - 1).filter(|&r| ex.mask[r + 1] != 0).collect(),
            HeadRows::All => (0..t - 1).collect(),
        };
        for &r in &opts.logit_rows {
            ensure!(r < t - 1, "logit row {r} has no target (T = {t})");
            if !sel.contains(&r) {
                sel.push(r);
            }
        }
        sel.sort_unstable();
        let n = sel.len();
        ensure!(n <= self.head_cap, "this forward's LM head takes {} rows ({n} selected): built with Fwd::with_head", self.head_cap);
        let mut ce = vec![f32::NAN; t - 1];
        let mut logits: Vec<Vec<f32>> = opts.logit_rows.iter().map(|_| vec![0f32; self.m.output.n]).collect();
        if n > 0 {
            // bf16 head input of the selected rows (the same rounding as every other linear's operand)
            let all = self.operand(&view(&sc.mix, DType::F32, &[t, e]), t, e)?;
            let idx: Vec<i32> = sel.iter().map(|&r| r as i32).collect();
            let tgt: Vec<i32> = sel.iter().map(|&r| ex.ids[r + 1] as i32).collect();
            dev.htod_at(sc.hidx.ptr, bytes_of(&idx))?;
            dev.htod_at(sc.tgt.ptr, bytes_of(&tgt))?;
            let hx = view(&sc.hx, DType::BF16, &[n, e]);
            dev.launch_n("k_gather_rows_bf16", n * e / 8, &[Arg::Ptr(all.ptr), Arg::Ptr(sc.hidx.ptr), Arg::Ptr(hx.ptr), Arg::I32(n as i32), Arg::I32(e as i32)])?;
            let out = &self.m.output;
            let vocab = out.n;
            let mut v0 = 0;
            while v0 < vocab {
                let cn = VOCAB_CHUNK.min(vocab - v0);
                let w = out.bf16_rows(dev, &sc.deq, v0, cn)?;
                let lg = view(&sc.lg, DType::F32, &[n, cn]);
                ops::gemm_bf16(dev, &hx, &w, None, ops::Act::None, Epi::Store, &lg)?;
                dev.launch("k_ce_chunk", (n as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(lg.ptr), Arg::I32(n as i32), Arg::I32(cn as i32), Arg::I32(v0 as i32), Arg::Ptr(sc.lm.ptr), Arg::Ptr(sc.ls.ptr), Arg::Ptr(sc.tgt.ptr), Arg::Ptr(sc.lz.ptr), Arg::I32((v0 == 0) as i32)])?;
                for (li, &r) in opts.logit_rows.iter().enumerate() {
                    let j = sel.binary_search(&r).unwrap();
                    let row: Vec<f32> = dev.dtoh_at(lg.ptr + (j * cn * 4) as u64, cn)?;
                    logits[li][v0..v0 + cn].copy_from_slice(&row);
                }
                v0 += cn;
            }
            dev.launch_n("k_ce_final", n, &[Arg::Ptr(sc.lm.ptr), Arg::Ptr(sc.ls.ptr), Arg::Ptr(sc.lz.ptr), Arg::Ptr(sc.lce.ptr), Arg::I32(n as i32)])?;
            let cev: Vec<f32> = dev.dtoh_at(sc.lce.ptr, n)?;
            for (j, &r) in sel.iter().enumerate() {
                ce[r] = cev[j];
            }
        }
        let mut loss_sum = 0f64;
        let mut ntok = 0;
        for r in 0..t - 1 {
            if ex.mask[r + 1] != 0 {
                ntok += 1;
                loss_sum += ce[r] as f64;
            }
        }
        ensure!(loss_sum.is_finite() || ntok == 0, "non-finite loss");
        Ok(FwdOut { ce, loss_sum, ntok, logits, final_mix, emb: Vec::new() })
    }

    /// A hyper-connection mixer over the residual (GEMM path of loki-scribe's `hc_mix`): sc.mix = the block input,
    /// sc.inj = the per-stream inject weights (when the mixer has them).
    fn hc_mix(&self, m: &HcMix, rows: usize) -> Result<()> {
        let c = &self.c;
        let dev = &*self.dev;
        let sc = &self.sc;
        let (e, hcw) = (c.n_embd, c.hcw());
        let res = self.residual(rows);
        let xn = view(&sc.xn, DType::F32, &[rows, hcw]);
        dev.launch("k_group_rmsnorm", ((rows * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(res.ptr), Arg::Ptr(m.norm.ptr), Arg::Ptr(xn.ptr), Arg::Ptr(sc.opb.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
        let src = view(&sc.opb, DType::BF16, &[rows, hcw]);
        let pd = view(&sc.blk, DType::F32, &[rows, m.down.n]);
        self.lin(&m.down, &src, rows, &pd)?;
        let lo = view(&sc.lo, DType::F32, &[rows, c.hc_lr]);
        let w = c.hc_lr + if m.inject { c.hc } else { 0 };
        dev.launch_n("k_hc_lo", rows * w, &[Arg::Ptr(pd.ptr), Arg::I32(m.down.n as i32), Arg::I32(c.hc_lr as i32), Arg::I32(c.hc as i32), Arg::Ptr(lo.ptr), Arg::Ptr(if m.inject { sc.inj.ptr } else { 0 }), Arg::I32(rows as i32)])?;
        let la = self.operand(&lo, rows, c.hc_lr)?;
        let gate = view(&sc.gate, DType::F32, &[rows, hcw]);
        self.lin(&m.up, &la, rows, &gate)?;
        dev.launch_n("k_hc_mix", rows * e, &[Arg::Ptr(xn.ptr), Arg::Ptr(gate.ptr), Arg::Ptr(sc.mix.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])
    }

    /// The FFN on sc.mix into sc.blk (loki-scribe's prefill MoE: rows grouped by expert on the host, one gather and
    /// two GEMMs per used expert, scatter-add; then the gated shared expert).
    fn moe(&self, m: &Moe, rows: usize) -> Result<()> {
        let c = &self.c;
        let dev = &*self.dev;
        let sc = &self.sc;
        let (e, k, fe, fs) = (c.n_embd, c.n_used, c.ff_exp, c.ff_sh);
        let mix = view(&sc.mix, DType::F32, &[rows, e]);
        let blk = view(&sc.blk, DType::F32, &[rows, e]);
        dev.launch("k_router", (rows as u32, 1, 1), (256, 1, 1), (e * 4) as u32, &[Arg::Ptr(mix.ptr), Arg::Ptr(m.router_t.ptr), Arg::Ptr(m.sh_gate.ptr), Arg::Ptr(sc.ids.ptr), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sc.shg.ptr), Arg::I32(e as i32), Arg::I32(c.n_expert as i32), Arg::I32(k as i32)])?;
        let xb = self.operand(&mix, rows, e)?;
        let sg = view(&sc.fg, DType::F32, &[rows, fs]);
        let su = view(&sc.fu, DType::F32, &[rows, fs]);
        self.lin(&m.sg, &xb, rows, &sg)?;
        self.lin(&m.su, &xb, rows, &su)?;
        let sh = view(&sc.sh, DType::F32, &[rows, e]);
        let mut ids: Vec<i32> = dev.dtoh_at(sc.ids.ptr, rows * k)?;
        match &mut *self.route.borrow_mut() {
            Route::Free => {}
            Route::Record(v) => v.push(ids.clone()),
            Route::Replay(v, i) => {
                let rec = v.get(*i).context("routing replay: more MoE calls than recorded")?;
                ensure!(rec.len() == ids.len(), "routing replay: call {i} has {} rows x k, recorded {}", ids.len(), rec.len());
                *i += 1;
                ids = rec.clone();
                dev.htod_at(sc.ids.ptr, bytes_of(&ids))?;
                dev.launch("k_router_fixed", (rows as u32, 1, 1), (256, 1, 1), (e * 4) as u32, &[Arg::Ptr(mix.ptr), Arg::Ptr(m.router_t.ptr), Arg::Ptr(m.sh_gate.ptr), Arg::Ptr(sc.ids.ptr), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sc.shg.ptr), Arg::I32(e as i32), Arg::I32(c.n_expert as i32), Arg::I32(k as i32)])?;
            }
        }
        let wts: Vec<f32> = dev.dtoh_at(sc.wts.ptr, rows * k)?;
        let mut by: Vec<Vec<(i32, f32)>> = vec![Vec::new(); c.n_expert];
        for r in 0..rows {
            for j in 0..k {
                by[ids[r * k + j] as usize].push((r as i32, wts[r * k + j]));
            }
        }
        let mut lists: Vec<u8> = Vec::new();
        let mut at: Vec<(usize, u64, u64)> = Vec::new();
        for (ex, l) in by.iter().enumerate() {
            if l.is_empty() {
                continue;
            }
            while lists.len() % 16 != 0 {
                lists.push(0);
            }
            let ro = lists.len() as u64;
            lists.extend(l.iter().flat_map(|(r, _)| r.to_le_bytes()));
            while lists.len() % 16 != 0 {
                lists.push(0);
            }
            let wo = lists.len() as u64;
            lists.extend(l.iter().flat_map(|(_, w)| w.to_le_bytes()));
            at.push((ex, ro, wo));
        }
        let lbuf = dev.upload(&lists)?;
        let lptr = lbuf.ptr();
        dev.memset_at(blk.ptr, rows * e * 4)?;
        for (ex, ro, wo) in at {
            let n = by[ex].len();
            let gx = view(&sc.egx, DType::BF16, &[n, e]);
            dev.launch_n("k_gather_rows_bf16", n * e / 8, &[Arg::Ptr(xb.ptr), Arg::Ptr(lptr + ro), Arg::Ptr(gx.ptr), Arg::I32(n as i32), Arg::I32(e as i32)])?;
            let wgu = view(&sc.deq, DType::BF16, &[2 * fe, e]);
            let wg = view(&sc.deq, DType::BF16, &[fe * e]);
            let wu = view_at(&sc.deq, fe * e, DType::BF16, &[fe * e]);
            m.gate.bf16_rows(dev, &wg, ex * fe, fe)?;
            m.up.bf16_rows(dev, &wu, ex * fe, fe)?;
            let gu = view(&sc.egu, DType::BF16, &[n, 2 * fe]);
            ops::gemm_bf16(dev, &gx, &wgu, None, ops::Act::None, Epi::Store, &gu)?;
            let h = view(&sc.eh, DType::BF16, &[n, fe]);
            dev.launch_n("k_silu_mul_split_bf16", n * fe, &[Arg::Ptr(gu.ptr), Arg::Ptr(h.ptr), Arg::I32(n as i32), Arg::I32(fe as i32)])?;
            let wd = m.down.bf16_rows(dev, &sc.deq, ex * e, e)?;
            let y = view(&sc.ey, DType::F32, &[n, e]);
            ops::gemm_bf16(dev, &h, &wd, None, ops::Act::None, Epi::Store, &y)?;
            dev.launch_n("k_scatter_add_rows", n * e, &[Arg::Ptr(y.ptr), Arg::Ptr(lptr + ro), Arg::Ptr(lptr + wo), Arg::Ptr(blk.ptr), Arg::I32(n as i32), Arg::I32(e as i32)])?;
        }
        let h = view(&sc.o, DType::F32, &[rows, fs]);
        ops::silu_mul_f32(dev, &sg, &su, &h, rows * fs)?;
        let ha = self.operand(&h, rows, fs)?;
        self.lin(&m.sd, &ha, rows, &sh)?;
        dev.launch_n("k_moe_combine", rows * e, &[Arg::Ptr(0), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sh.ptr), Arg::Ptr(sc.shg.ptr), Arg::Ptr(blk.ptr), Arg::I32(rows as i32), Arg::I32(k as i32), Arg::I32(e as i32), Arg::I32(1)])?;
        drop(lbuf);
        Ok(())
    }

    /// A linear's bf16 operand from f32 rows [rows, n]: rounded into the shared operand buffer.
    fn operand(&self, src: &Tensor, rows: usize, n: usize) -> Result<Tensor> {
        let ob = view(&self.sc.opb, DType::BF16, &[rows, n]);
        ops::to_bf16(&self.dev, &view(src, DType::F32, &[rows * n]), &view(&self.sc.opb, DType::BF16, &[rows * n]))?;
        Ok(ob)
    }

    /// out [rows, N] f32 = x . W^T (+ the LoRA's B (A x), unmerged), x bf16 [rows, K].
    fn lin(&self, l: &Linear, x: &Tensor, rows: usize, out: &Tensor) -> Result<()> {
        let a = view(x, DType::BF16, &[rows, l.k]);
        let o = view(out, DType::F32, &[rows, l.n]);
        let w = PROF.time_val(&self.dev, "dequant", || l.bf16(&self.dev, &self.sc.deq))?;
        PROF.time(&self.dev, "gemm", || ops::gemm_bf16(&self.dev, &a, &w, None, ops::Act::None, Epi::Store, &o))?;
        let lw = l.lora.borrow();
        if let Some(lw) = lw.as_ref() {
            PROF.time(&self.dev, "lora", || lw.gemm(&self.dev, &a, rows, out, &self.sc.lora_t)).context("LoRA")?;
        }
        Ok(())
    }
}
