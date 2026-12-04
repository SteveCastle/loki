//! The Qwen4 text decoder (GGUF architecture "qwen4exp", e.g. Qwen4-35B-A3B), after llama.cpp
//! src/models/qwen4exp.cpp. Shares the Qwen3.5 Gated DeltaNet and gated full attention (kernels in llm.cu) and adds:
//!   * hyper-connections: the residual is `hc` parallel streams [rows, hc, E]; every block reads a gated mix of
//!     them (`HcMix`, which also replaces the layer norms) and its output is added back to each stream with its own
//!     weight; a last mix (the output norm) feeds the LM head;
//!   * a mixture-of-experts FFN: 256 experts, the top 8 of a softmax router (renormalized) plus a gated shared expert;
//!   * PLE n-gram embeddings on one layer: every token gathers `ple_heads` rows of a large table (kept in the
//!     memory-mapped file, read on the CPU) by hashing the token with its one or two predecessors;
//!   * QSA sparse attention on the full-attention layers: an indexer scores blocks of 4 cache cells (pooled keys) and
//!     a query attends to its top 512 visible blocks plus its own incomplete block. Until a query sees more than 512
//!     blocks (2048 + 3 tokens) that is plain causal attention, which is what runs then.
//! Phases as in model.rs: prefill = one sequence, up to `PREFILL_CHUNK` rows through dequantized bf16 GEMMs;
//! decode = up to 8 sequences, one row each, through the q8 GEMV kernels.
use crate::cuda::{Arg, Device};
use crate::gguf::{GgmlType, Gguf};
use crate::model::{bytes_of, MAX_BATCH, PROF};
use crate::ops::{self, view, view_at, Epi};
use crate::quant::{self, Act, Linear};
use crate::tensor::{DType, Tensor};
use anyhow::{bail, ensure, Context, Result};
use std::sync::Arc;

/// Rows of the largest prefill chunk (the hyper-connection streams make every row 4x wider than in Qwen3.5).
pub const PREFILL_CHUNK: usize = 1024;
/// Query rows per pass of the sparse (QSA) attention in prefill.
const SPARSE_ROWS: usize = 128;

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub sections: [usize; 3],
    pub eps: f32,
    pub d_state: usize,
    pub n_kgroup: usize,
    pub n_vhead: usize,
    pub d_inner: usize,
    pub recurrent: Vec<bool>,
    pub n_expert: usize,
    pub n_used: usize,
    pub ff_exp: usize,
    pub ff_sh: usize,
    pub kpool: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    /// blocks a query attends to (indexer top_k / kpool)
    pub top_blocks: usize,
    pub ple: Option<PleConfig>,
    pub vocab: usize,
    pub ctx_train: usize,
}

#[derive(Clone, Debug)]
pub struct PleConfig {
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub eos: u32,
    pub image: u32,
    pub mult: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocab: Vec<u64>,
}

fn arr_u64(g: &Gguf, key: &str) -> Result<Vec<u64>> {
    g.get(key).and_then(|v| v.as_arr()).map(|a| a.iter().filter_map(|v| v.as_u64()).collect()).with_context(|| format!("{}: missing {key}", g.path.display()))
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        let k = |s: &str| format!("qwen4exp.{s}");
        let sections = arr_u64(g, &k("rope.dimension_sections"))?;
        ensure!(sections.len() >= 3, "missing rope.dimension_sections");
        let n_layer = g.u(&k("block_count"))? - g.u(&k("nextn_predict_layers")).unwrap_or(0);
        let recurrent: Vec<bool> = match g.get(&k("attention.recurrent_layers")).and_then(|v| v.as_arr()) {
            Some(a) => a.iter().take(n_layer).map(|v| matches!(v, crate::gguf::Value::Bool(true))).collect(),
            None => {
                let iv = g.u(&k("full_attention_interval")).unwrap_or(4);
                (0..n_layer).map(|l| (l + 1) % iv != 0).collect()
            }
        };
        ensure!(recurrent.len() == n_layer, "attention.recurrent_layers has {} entries for {n_layer} layers", recurrent.len());
        let ratios = arr_u64(g, &k("attention.compress_ratios")).unwrap_or_default();
        let mut kpool = 0;
        for (l, r) in ratios.iter().take(n_layer).enumerate() {
            if *r == 0 {
                continue;
            }
            ensure!(!recurrent[l], "layer {l}: a compress ratio on a linear-attention layer");
            ensure!(kpool == 0 || kpool == *r as usize, "QSA layers with different compress ratios");
            kpool = *r as usize;
        }
        let top_k = g.u(&k("attention.indexer.top_k"))?;
        ensure!(kpool > 1 && top_k % kpool == 0, "QSA: compress ratio {kpool} / indexer top_k {top_k} unsupported");
        let ple = match g.get(&k("ple.layers")).and_then(|v| v.as_arr()) {
            Some(layers) if !layers.is_empty() => {
                ensure!(layers.len() == 1, "only one PLE layer is supported");
                let layer = layers[0].as_u64().context("ple.layers")? as usize;
                let ngram = g.u(&k("ple.ngram_size"))?;
                let heads_per_ngram = g.u(&k("ple.heads_per_ngram"))?;
                let heads = (ngram - 1) * heads_per_ngram;
                let eos = g.u(&k("ple.eos_token_id"))? as u32;
                let p = PleConfig {
                    layer,
                    ngram,
                    heads_per_ngram,
                    heads,
                    head_dim: g.u(&k("embedding_length_per_layer_input"))?,
                    eos,
                    image: g.u(&k("ple.image_token_id")).map(|v| v as u32).unwrap_or(eos),
                    mult: arr_u64(g, &k("ple.layer_multipliers"))?,
                    offsets: arr_u64(g, &k("ple.head_offsets"))?,
                    vocab: arr_u64(g, &k("ple.head_vocab_sizes"))?,
                };
                ensure!((2..=3).contains(&ngram) && p.mult.len() >= ngram && p.offsets.len() >= heads && p.vocab.len() >= heads, "PLE hash constants incomplete");
                ensure!(recurrent.get(layer) == Some(&true), "PLE layer {layer} is not a linear-attention layer");
                Some(p)
            }
            _ => None,
        };
        let c = Config {
            n_layer,
            n_embd: g.u(&k("embedding_length"))?,
            hc: g.u(&k("hyper_connection.count"))?,
            hc_lr: g.u(&k("hyper_connection.low_rank"))?,
            n_head: g.u(&k("attention.head_count"))?,
            n_head_kv: g.u(&k("attention.head_count_kv"))?,
            head_dim: g.u(&k("attention.key_length"))?,
            rope_dims: g.u(&k("rope.dimension_count"))?,
            rope_base: g.f(&k("rope.freq_base"))? as f32,
            sections: [sections[0] as usize, sections[1] as usize, sections[2] as usize],
            eps: g.f(&k("attention.layer_norm_rms_epsilon"))? as f32,
            d_state: g.u(&k("ssm.state_size"))?,
            n_kgroup: g.u(&k("ssm.group_count"))?,
            n_vhead: g.u(&k("ssm.time_step_rank"))?,
            d_inner: g.u(&k("ssm.inner_size"))?,
            recurrent,
            n_expert: g.u(&k("expert_count"))?,
            n_used: g.u(&k("expert_used_count"))?,
            ff_exp: g.u(&k("expert_feed_forward_length"))?,
            ff_sh: g.u(&k("expert_shared_feed_forward_length"))?,
            kpool,
            idx_heads: g.u(&k("attention.indexer.head_count"))?,
            idx_dim: g.u(&k("attention.indexer.key_length"))?,
            top_blocks: top_k / kpool,
            ple,
            vocab: g.tensor("token_embd.weight")?.dims[1],
            ctx_train: g.u(&k("context_length")).unwrap_or(262144),
        };
        // the kernels are written for these shapes
        ensure!(c.head_dim == 256 && c.rope_dims == 64, "attention head dim {} / rope dims {} unsupported (want 256 / 64)", c.head_dim, c.rope_dims);
        ensure!(c.d_state == 128 && c.d_inner == c.n_vhead * 128 && c.n_vhead % c.n_kgroup == 0, "DeltaNet shape unsupported");
        ensure!(g.u(&k("ssm.conv_kernel"))? == 4, "conv kernel unsupported");
        ensure!(c.n_head % c.n_head_kv == 0 && c.n_head / c.n_head_kv <= 8, "GQA group {} unsupported", c.n_head / c.n_head_kv);
        ensure!(c.n_expert == 256 && c.n_used <= 8, "{} experts / {} used unsupported (want 256 / <= 8)", c.n_expert, c.n_used);
        ensure!(c.idx_dim == 128 && c.kpool == 4, "indexer dim {} / block {} unsupported (want 128 / 4)", c.idx_dim, c.kpool);
        ensure!(c.n_embd % 256 == 0 && c.ff_exp % 256 == 0 && c.ff_sh % 256 == 0 && c.hc_lr % 32 == 0, "hidden sizes must be multiples of 256");
        if let Some(p) = &c.ple {
            ensure!(p.heads * p.head_dim == c.n_embd && p.ngram == 3 && g.u(&k("ple.conv_kernel"))? == 4, "PLE shape unsupported");
        }
        Ok(c)
    }
    fn hcw(&self) -> usize {
        self.hc * self.n_embd
    }
    pub fn is_attn(&self, l: usize) -> bool {
        !self.recurrent[l]
    }
    pub fn conv_ch(&self) -> usize {
        2 * self.n_kgroup * self.d_state + self.d_inner
    }
    fn n_attn(&self) -> usize {
        (0..self.n_layer).filter(|&l| self.is_attn(l)).count()
    }
    fn n_gdn(&self) -> usize {
        self.n_layer - self.n_attn()
    }
    /// Cells a sparse query reads at most: the top blocks plus its tail.
    fn max_sel(&self) -> usize {
        self.top_blocks * self.kpool + self.kpool - 1
    }
}

/// One hyper-connection mixer: grouped RMSNorm, low-rank gate (and per-stream inject weights), mean of the gated
/// streams.
struct HcMix {
    norm: Tensor,
    /// [hc_lr (+ hc inject rows), padded to a multiple of 8] x hc*E
    down: Linear,
    /// hc*E x hc_lr
    up: Linear,
    inject: bool,
}

enum Mixer {
    Attn { q: Linear, k: Linear, v: Linear, o: Linear, q_norm: Tensor, k_norm: Tensor, iq: Linear, ik: Linear, iq_norm: Tensor, ik_norm: Tensor, idx: usize },
    Gdn { qkvz: Linear, ba: Linear, conv: Tensor, dt: Tensor, a: Tensor, norm: Tensor, out: Linear, idx: usize },
}

struct Moe {
    /// router, transposed: f32 [E, n_expert]
    router_t: Tensor,
    sh_gate: Tensor,
    gate: Linear,
    up: Linear,
    down: Linear,
    sg: Linear,
    su: Linear,
    sd: Linear,
}

struct Ple {
    key: Linear,
    value: Linear,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv: Tensor,
}

struct Layer {
    hc_attn: HcMix,
    hc_ffn: HcMix,
    mixer: Mixer,
    moe: Moe,
    ple: Option<Ple>,
}

/// One sequence's decoder state.
pub struct SeqState {
    conv: Tensor,  // f32 [n_gdn][3][C]
    ssm: Tensor,   // f32 [n_gdn][H][128][128]
    kv: Tensor,    // bf16 [n_attn][2][cap][HK][256]
    iraw: Tensor,  // f32 [n_attn][cap][128] raw indexer keys
    ipool: Tensor, // f32 [n_attn][cap/4 + 1][128] pooled indexer keys
    ple: Tensor,   // f32 [9][hc*E] PLE conv history
    /// every row so far: its token (image rows: the PLE image token) and M-RoPE position
    toks: Vec<u32>,
    pos: Vec<[i64; 3]>,
    pub cap: usize,
    pub len: usize,
}

impl SeqState {
    pub fn new(dev: &Device, c: &Config, cap: usize) -> Result<SeqState> {
        let na = c.n_attn();
        Ok(SeqState {
            conv: Tensor::zeros(dev, DType::F32, &[c.n_gdn() * 3 * c.conv_ch()])?,
            ssm: Tensor::zeros(dev, DType::F32, &[c.n_gdn() * c.n_vhead * 128 * 128])?,
            kv: Tensor::new(dev, DType::BF16, &[na * 2 * cap * c.n_head_kv * c.head_dim])?,
            iraw: Tensor::new(dev, DType::F32, &[na * cap * 128])?,
            ipool: Tensor::new(dev, DType::F32, &[na * (cap / 4 + 1) * 128])?,
            ple: Tensor::zeros(dev, DType::F32, &[9 * c.hcw()])?,
            toks: Vec::with_capacity(cap),
            pos: Vec::with_capacity(cap),
            cap,
            len: 0,
        })
    }
    fn conv_ptr(&self, c: &Config, i: usize) -> u64 {
        self.conv.ptr + (i * 3 * c.conv_ch() * 4) as u64
    }
    fn ssm_ptr(&self, c: &Config, i: usize) -> u64 {
        self.ssm.ptr + (i * c.n_vhead * 128 * 128 * 4) as u64
    }
    fn kv_ptr(&self, c: &Config, i: usize, which: usize) -> u64 {
        let per = self.cap * c.n_head_kv * c.head_dim;
        self.kv.ptr + (((i * 2 + which) * per) * 2) as u64
    }
    fn raw_ptr(&self, i: usize) -> u64 {
        self.iraw.ptr + (i * self.cap * 128 * 4) as u64
    }
    fn pool_ptr(&self, i: usize) -> u64 {
        self.ipool.ptr + (i * (self.cap / 4 + 1) * 128 * 4) as u64
    }
}

/// Scratch, sized for `rows` rows.
struct Scratch {
    rows: usize,
    res: Tensor,  // f32 [R, hc*E] the residual streams
    xn: Tensor,   // f32 [R, hc*E] normalized streams / PLE gated value
    gate: Tensor, // f32 [R, hc*E] mixer gate / PLE key
    big: Tensor,  // f32 [R, max(conv_ch + d_inner, 2*H*256)]
    cv: Tensor,   // f32 [R, max(conv_ch, H*256)]
    o: Tensor,    // f32 [R, max(d_inner, H*256)]
    mix: Tensor,  // f32 [R, E] block input
    blk: Tensor,  // f32 [R, E] block output
    sh: Tensor,   // f32 [R, E] shared expert output / PLE value
    lo: Tensor,   // f32 [R, hc_lr + 8]
    inj: Tensor,  // f32 [R, hc]
    kk: Tensor,   // f32 [R, 2 * HK*256]
    iq: Tensor,   // f32 [R, idx_heads*128]
    ik: Tensor,   // f32 [R, 128]
    ab: Tensor,   // f32 [3, R, n_vhead]
    fg: Tensor,   // f32 [max(R*ff_sh, 8*K*ff_exp)]
    fu: Tensor,   // f32 [same]
    ple_in: Tensor, // f32 [R, E]
    rope: Tensor, // f32 [R, 64]
    opb: Tensor,  // bf16 [R, max width] GEMM operand
    deq: Tensor,  // bf16 dequantized weight
    // mixture of experts
    ids: Tensor,  // i32 [R, K]
    wts: Tensor,  // f32 [R, K]
    shg: Tensor,  // f32 [R]
    ey: Tensor,   // f32 [max(8*K, R), E] expert outputs
    egx: Tensor,  // bf16 [R, E] an expert's gathered rows
    egu: Tensor,  // bf16 [R, 2*ff_exp]
    eh: Tensor,   // bf16 [R, ff_exp]
    // q8 activations (decode)
    xq: Tensor,
    xd: Tensor,
    lg: Tensor,   // f32 [8, vocab]
    // attention partials and QSA selection
    pm: Tensor,
    pl: Tensor,
    po: Tensor,
    nsplit: usize,
    score: Tensor, // f32 [SPARSE_ROWS, max pools]
    sel: Tensor,   // i32 [SPARSE_ROWS, max_sel]
    nsel: Tensor,  // i32 [SPARSE_ROWS]
    blob: Tensor,
}

pub struct Qwen4Model {
    pub dev: Arc<Device>,
    pub cfg: Config,
    g: Arc<Gguf>,
    layers: Vec<Layer>,
    head: HcMix,
    output: Linear,
    embd_ty: GgmlType,
    ple_ty: GgmlType,
    sc: std::cell::RefCell<Option<Scratch>>,
    pub max_ctx: usize,
    pub vram_bytes: usize,
}

fn f32_tensor(dev: &Device, g: &Gguf, name: &str) -> Result<Tensor> {
    let v = g.f32(name)?;
    let n = v.len();
    Tensor::from_f32(dev, &v, &[n])
}

enum Src<'a> {
    Gemv(Act<'a>),
    Gemm(Tensor),
}

fn lin_bytes(l: &Linear) -> usize {
    l.bytes()
}

impl HcMix {
    fn load(dev: &Device, g: &Gguf, c: &Config, norm: &str, down: &str, up: &str, inject: bool) -> Result<HcMix> {
        let down_l = Linear::load(dev, g, down).with_context(|| format!("loading {down}"))?;
        let want = c.hc_lr + if inject { c.hc } else { 0 };
        ensure!(down_l.n == want && down_l.k == c.hcw(), "{down}: shape {}x{} (want {want}x{})", down_l.n, down_l.k, c.hcw());
        let padded = (want + 7) / 8 * 8;
        Ok(HcMix { norm: f32_tensor(dev, g, norm)?, down: down_l.pad_rows(dev, padded)?, up: Linear::load(dev, g, up).with_context(|| format!("loading {up}"))?, inject })
    }
    fn bytes(&self) -> usize {
        self.down.bytes() + self.up.bytes()
    }
}

impl Qwen4Model {
    pub fn load(dev: Arc<Device>, g: Arc<Gguf>, max_ctx: usize, progress: &dyn Fn(usize, usize)) -> Result<Qwen4Model> {
        let cfg = Config::from_gguf(&g)?;
        let c = &cfg;
        let mut layers = Vec::with_capacity(c.n_layer);
        let (mut ai, mut gi) = (0, 0);
        for l in 0..c.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let lin = |s: &str| Linear::load(&dev, &g, &p(s)).with_context(|| format!("loading blk.{l}.{s}"));
            let f32t = |s: &str| f32_tensor(&dev, &g, &p(s));
            let mixer = if c.is_attn(l) {
                let m = Mixer::Attn {
                    q: lin("attn_q.weight")?,
                    k: lin("attn_k.weight")?,
                    v: lin("attn_v.weight")?,
                    o: lin("attn_output.weight")?,
                    q_norm: f32t("attn_q_norm.weight")?,
                    k_norm: f32t("attn_k_norm.weight")?,
                    iq: lin("indexer.q_proj.weight")?,
                    ik: lin("indexer.k_proj.weight")?,
                    iq_norm: f32t("indexer.q_norm.weight")?,
                    ik_norm: f32t("indexer.k_norm.weight")?,
                    idx: ai,
                };
                ai += 1;
                m
            } else {
                if !g.has(&p("attn_qkv_gate.weight")) || !g.has(&p("ssm_beta_alpha.weight")) {
                    bail!("{}: blk.{l} needs the joint attn_qkv_gate / ssm_beta_alpha projections of llama.cpp's Qwen4 converter", g.path.display());
                }
                let m = Mixer::Gdn {
                    qkvz: lin("attn_qkv_gate.weight")?,
                    ba: lin("ssm_beta_alpha.weight")?,
                    conv: f32t("ssm_conv1d.weight")?,
                    dt: f32t("ssm_dt.bias")?,
                    a: f32t("ssm_a")?,
                    norm: f32t("ssm_norm.weight")?,
                    out: lin("ssm_out.weight")?,
                    idx: gi,
                };
                gi += 1;
                m
            };
            // the router stays f32 (expert choice is sensitive to rounding), transposed for coalesced reads
            let router = g.f32(&p("ffn_gate_inp.weight"))?;
            ensure!(router.len() == c.n_expert * c.n_embd, "blk.{l}.ffn_gate_inp.weight shape");
            let mut rt = vec![0f32; router.len()];
            for e in 0..c.n_expert {
                for k in 0..c.n_embd {
                    rt[k * c.n_expert + e] = router[e * c.n_embd + k];
                }
            }
            let moe = Moe {
                router_t: Tensor::from_f32(&dev, &rt, &[c.n_embd, c.n_expert])?,
                sh_gate: f32t("ffn_gate_inp_shexp.weight")?,
                gate: lin("ffn_gate_exps.weight")?,
                up: lin("ffn_up_exps.weight")?,
                down: lin("ffn_down_exps.weight")?,
                sg: lin("ffn_gate_shexp.weight")?,
                su: lin("ffn_up_shexp.weight")?,
                sd: lin("ffn_down_shexp.weight")?,
            };
            ensure!(moe.gate.n == c.n_expert * c.ff_exp && moe.down.n == c.n_expert * c.n_embd, "blk.{l}: expert tensor shapes");
            let ple = match &c.ple {
                Some(pc) if pc.layer == l => Some(Ple {
                    key: lin("ple_key.weight")?,
                    value: lin("ple_value.weight")?,
                    norm_key: f32t("ple_norm_key.weight")?,
                    norm_query: f32t("ple_norm_query.weight")?,
                    norm_conv: f32t("ple_norm_conv.weight")?,
                    conv: f32t("ple_conv1d.weight")?,
                }),
                _ => None,
            };
            layers.push(Layer {
                hc_attn: HcMix::load(&dev, &g, c, &p("hc_attn_norm.weight"), &p("hc_attn_down_inject.weight"), &p("hc_attn_up.weight"), true)?,
                hc_ffn: HcMix::load(&dev, &g, c, &p("hc_ffn_norm.weight"), &p("hc_ffn_down_inject.weight"), &p("hc_ffn_up.weight"), true)?,
                mixer,
                moe,
                ple,
            });
            progress(l + 1, c.n_layer);
        }
        let head = HcMix::load(&dev, &g, c, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false)?;
        let output = if g.has("output.weight") { Linear::load(&dev, &g, "output.weight")? } else { Linear::load(&dev, &g, "token_embd.weight")? };
        let embd_ty = g.tensor("token_embd.weight")?.ty;
        embd_ty.block()?;
        let ple_ty = match &c.ple {
            Some(p) => {
                let t = g.tensor("per_layer_token_embd.weight").context("the PLE n-gram table (per_layer_token_embd.weight) is missing: a split model needs all its parts")?;
                ensure!(t.dims[0] == p.head_dim, "per_layer_token_embd.weight row width {}", t.dims[0]);
                let rows_needed = (0..p.heads).map(|h| p.offsets[h] + p.vocab[h]).max().unwrap_or(0) as usize;
                ensure!(t.dims[1] >= rows_needed, "per_layer_token_embd.weight has {} rows, the hash needs {rows_needed}", t.dims[1]);
                t.ty.block()?;
                t.ty
            }
            None => GgmlType::F32,
        };
        let mut vram = output.bytes() + head.bytes();
        for l in &layers {
            vram += l.hc_attn.bytes() + l.hc_ffn.bytes();
            let m = &l.moe;
            vram += m.router_t.bytes() + m.gate.bytes() + m.up.bytes() + m.down.bytes() + m.sg.bytes() + m.su.bytes() + m.sd.bytes();
            vram += match &l.mixer {
                Mixer::Attn { q, k, v, o, iq, ik, .. } => [q, k, v, o, iq, ik].iter().map(|x| lin_bytes(x)).sum::<usize>(),
                Mixer::Gdn { qkvz, ba, out, .. } => qkvz.bytes() + ba.bytes() + out.bytes(),
            };
            if let Some(p) = &l.ple {
                vram += p.key.bytes() + p.value.bytes();
            }
        }
        let max_ctx = max_ctx.min(cfg.ctx_train).max(256);
        Ok(Qwen4Model { dev, cfg, g, layers, head, output, embd_ty, ple_ty, sc: std::cell::RefCell::new(None), max_ctx, vram_bytes: vram })
    }

    fn widest_linear(&self) -> usize {
        let mut w = 0;
        let mut see = |l: &Linear| w = w.max(l.n * l.k);
        for l in &self.layers {
            for h in [&l.hc_attn, &l.hc_ffn] {
                see(&h.down);
                see(&h.up);
            }
            see(&l.moe.sg);
            see(&l.moe.su);
            see(&l.moe.sd);
            match &l.mixer {
                Mixer::Attn { q, k, v, o, iq, ik, .. } => [q, k, v, o, iq, ik].into_iter().for_each(&mut see),
                Mixer::Gdn { qkvz, ba, out, .. } => [qkvz, ba, out].into_iter().for_each(&mut see),
            }
        }
        see(&self.head.down);
        see(&self.head.up);
        // one expert's joint gate|up, or its down
        w.max(2 * self.cfg.ff_exp * self.cfg.n_embd)
    }

    fn scratch(&self) -> Result<std::cell::RefMut<'_, Scratch>> {
        let mut sc = self.sc.borrow_mut();
        if sc.is_none() {
            let c = &self.cfg;
            let d = &self.dev;
            let r = PREFILL_CHUNK;
            let (e, hcw) = (c.n_embd, c.hcw());
            let h256 = c.n_head * c.head_dim;
            let k = c.n_used;
            let wide = hcw.max(c.conv_ch() + c.d_inner).max(2 * h256);
            let nsplit = ((self.max_ctx + 255) / 256).max((c.max_sel() + 255) / 256);
            let prow = (MAX_BATCH * ((self.max_ctx + 255) / 256)).max(SPARSE_ROWS * ((c.max_sel() + 255) / 256));
            let ffw = (r * c.ff_sh).max(MAX_BATCH * k * c.ff_exp);
            let act = (MAX_BATCH * hcw).max(MAX_BATCH * k * c.ff_exp).max(MAX_BATCH * c.d_inner.max(h256));
            *sc = Some(Scratch {
                rows: r,
                res: Tensor::new(d, DType::F32, &[r * hcw])?,
                xn: Tensor::new(d, DType::F32, &[r * hcw])?,
                gate: Tensor::new(d, DType::F32, &[r * hcw])?,
                big: Tensor::new(d, DType::F32, &[r * (c.conv_ch() + c.d_inner).max(2 * h256)])?,
                cv: Tensor::new(d, DType::F32, &[r * c.conv_ch().max(h256)])?,
                o: Tensor::new(d, DType::F32, &[r * c.d_inner.max(h256)])?,
                mix: Tensor::new(d, DType::F32, &[r * e])?,
                blk: Tensor::new(d, DType::F32, &[r * e])?,
                sh: Tensor::new(d, DType::F32, &[r * e])?,
                lo: Tensor::new(d, DType::F32, &[r * (c.hc_lr + 8)])?,
                inj: Tensor::new(d, DType::F32, &[r * c.hc])?,
                kk: Tensor::new(d, DType::F32, &[r * 2 * c.n_head_kv * c.head_dim])?,
                iq: Tensor::new(d, DType::F32, &[r * c.idx_heads * 128])?,
                ik: Tensor::new(d, DType::F32, &[r * 128])?,
                ab: Tensor::new(d, DType::F32, &[4 * r * c.n_vhead])?,
                fg: Tensor::new(d, DType::F32, &[ffw])?,
                fu: Tensor::new(d, DType::F32, &[ffw])?,
                ple_in: Tensor::new(d, DType::F32, &[r * e])?,
                rope: Tensor::new(d, DType::F32, &[r * 64])?,
                opb: Tensor::new(d, DType::BF16, &[r * wide])?,
                deq: Tensor::new(d, DType::BF16, &[self.widest_linear()])?,
                ids: Tensor::new(d, DType::I32, &[r * k])?,
                wts: Tensor::new(d, DType::F32, &[r * k])?,
                shg: Tensor::new(d, DType::F32, &[r])?,
                ey: Tensor::new(d, DType::F32, &[(MAX_BATCH * k).max(r) * e])?,
                egx: Tensor::new(d, DType::BF16, &[r * e])?,
                egu: Tensor::new(d, DType::BF16, &[r * 2 * c.ff_exp])?,
                eh: Tensor::new(d, DType::BF16, &[r * c.ff_exp])?,
                xq: Tensor::new(d, DType::I8, &[act])?,
                xd: Tensor::new(d, DType::F32, &[act / 32])?,
                lg: Tensor::new(d, DType::F32, &[MAX_BATCH * self.output.n])?,
                pm: Tensor::new(d, DType::F32, &[prow * c.n_head])?,
                pl: Tensor::new(d, DType::F32, &[prow * c.n_head])?,
                po: Tensor::new(d, DType::F32, &[prow * c.n_head * 256])?,
                nsplit,
                score: Tensor::new(d, DType::F32, &[SPARSE_ROWS * (self.max_ctx / c.kpool + 1)])?,
                sel: Tensor::new(d, DType::I32, &[SPARSE_ROWS * c.max_sel()])?,
                nsel: Tensor::new(d, DType::I32, &[SPARSE_ROWS])?,
                blob: Tensor::new(d, DType::U8, &[1 << 20])?,
            });
        }
        Ok(std::cell::RefMut::map(sc, |s| s.as_mut().unwrap()))
    }

    pub fn drop_scratch(&self) {
        *self.sc.borrow_mut() = None;
    }

    /// Bytes of scratch the first forward allocates (an estimate for planning).
    pub fn scratch_bytes(&self) -> usize {
        let c = &self.cfg;
        let r = PREFILL_CHUNK;
        r * (c.hcw() * 4 * 3 + (c.conv_ch() + c.d_inner) * 4 + c.conv_ch() * 4 * 2 + c.n_embd * 4 * 6 + c.ff_sh * 8 + c.hcw() * 2) + self.widest_linear() * 2
    }

    /// The embedding row of a token (f32 [n_embd]).
    pub fn embed(&self, tok: u32, out: &mut [f32]) -> Result<()> {
        let t = self.g.tensor("token_embd.weight")?;
        let row = quant::dequant_row(self.embd_ty, self.g.data(t), tok as usize, self.cfg.n_embd)?;
        out.copy_from_slice(&row);
        Ok(())
    }

    /// The token a row stands for in the PLE hash: its own, or the image token for image rows.
    pub fn row_token(&self, tok: Option<u32>) -> u32 {
        match (tok, &self.cfg.ple) {
            (Some(t), _) => t,
            (None, Some(p)) => p.image,
            (None, None) => 0,
        }
    }

    /// Interleaved M-RoPE (cos, sin) for 32 frequency pairs of one position (t, h, w).
    fn rope_row(&self, p: [i64; 3], out: &mut [f32]) {
        let c = &self.cfg;
        let half = c.rope_dims / 2;
        let [s0, s1, s2] = c.sections;
        for f in 0..half {
            let axis = if f % 3 == 1 && f < 3 * s1 {
                1
            } else if f % 3 == 2 && f < 3 * s2 {
                2
            } else if f % 3 == 0 && f < 3 * s0 {
                0
            } else {
                3
            };
            let pos = if axis == 3 { 0.0 } else { p[axis] as f32 };
            let inv = c.rope_base.powf(-2.0 * f as f32 / c.rope_dims as f32);
            let a = pos * inv;
            out[f * 2] = a.cos();
            out[f * 2 + 1] = a.sin();
        }
    }

    /// PLE input rows for the new rows of one sequence: f32 [rows, heads*head_dim], gathered from the table by the
    /// n-gram hash (an EOS, or the start of the sequence, cuts the n-gram; the row's own EOS does not).
    fn ple_rows(&self, s: &SeqState, n_new: usize, out: &mut [f32]) -> Result<()> {
        let p = self.cfg.ple.as_ref().unwrap();
        let t = self.g.tensor("per_layer_token_embd.weight")?;
        let data = self.g.data(t);
        let hd = p.head_dim;
        let base = s.toks.len() - n_new;
        let mut ctx = vec![0u64; p.ngram];
        for i in 0..n_new {
            let at = base + i;
            ctx[0] = s.toks[at] as u64;
            let mut cut = false;
            for back in 1..p.ngram {
                let tk = if cut || at < back { None } else { Some(s.toks[at - back]) };
                cut = cut || tk.is_none() || tk == Some(p.eos);
                ctx[back] = if cut { p.eos as u64 } else { tk.unwrap() as u64 };
            }
            for n in 2..=p.ngram {
                let mut mixed = ctx[0].wrapping_mul(p.mult[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(p.mult[j]);
                }
                for gi in 0..p.heads_per_ngram {
                    let h = (n - 2) * p.heads_per_ngram + gi;
                    let row = (mixed % p.vocab[h] + p.offsets[h]) as usize;
                    let v = quant::dequant_row(self.ple_ty, data, row, hd)?;
                    out[i * p.heads * hd + h * hd..i * p.heads * hd + (h + 1) * hd].copy_from_slice(&v);
                }
            }
        }
        Ok(())
    }

    /// Run rows through the decoder (see model.rs `forward`); `toks` holds each row's token (None for image rows).
    pub fn forward(&self, x_host: &[f32], toks: &[Option<u32>], pos: &[[i64; 3]], seqs: &mut [&mut SeqState], prefill: bool, want_logits: bool) -> Result<Option<Vec<f32>>> {
        let c = self.cfg.clone();
        let dev = &*self.dev;
        let e = c.n_embd;
        let hcw = c.hcw();
        let rows = x_host.len() / e;
        let s_n = seqs.len();
        ensure!(rows > 0 && pos.len() == rows && toks.len() == rows);
        let t_n = if prefill { rows } else { 1 };
        if prefill {
            ensure!(s_n == 1, "prefill takes one sequence");
        } else {
            ensure!(rows == s_n && s_n <= MAX_BATCH, "decode takes one row per sequence (<= {MAX_BATCH})");
        }
        for s in seqs.iter() {
            ensure!(s.len + t_n <= s.cap, "sequence exceeds its context ({} + {t_n} > {})", s.len, s.cap);
        }
        let sc = self.scratch()?;
        ensure!(rows <= sc.rows, "chunk of {rows} rows exceeds {}", sc.rows);
        let gemv = rows <= MAX_BATCH;
        let row_seq_of = |r: usize| if prefill { 0 } else { r };
        let len0: Vec<usize> = seqs.iter().map(|s| s.len).collect();
        let row_pos_of = |r: usize| if prefill { len0[0] + r } else { len0[r] };

        // host-side history: tokens and positions of the new rows
        for r in 0..rows {
            let s = row_seq_of(r);
            let tk = self.row_token(toks[r]);
            seqs[s].toks.push(tk);
            seqs[s].pos.push(pos[r]);
        }

        // ---- per-step tables, one upload
        let mut blob: Vec<u8> = Vec::new();
        let sect = |blob: &mut Vec<u8>, bytes: &[u8]| -> u64 {
            while blob.len() % 256 != 0 {
                blob.push(0);
            }
            let off = blob.len();
            blob.extend_from_slice(bytes);
            off as u64
        };
        let b64 = |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|p| p.to_le_bytes()).collect() };
        let b32 = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|p| p.to_le_bytes()).collect() };
        let bf = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|p| p.to_le_bytes()).collect() };
        let (n_attn, n_gdn) = (c.n_attn(), c.n_gdn());
        let per_seq = |f: &dyn Fn(&SeqState, usize) -> u64, n: usize| -> Vec<u64> {
            let mut v = Vec::with_capacity(n * s_n);
            for i in 0..n {
                for s in seqs.iter() {
                    v.push(f(s, i));
                }
            }
            v
        };
        let o_conv = sect(&mut blob, &b64(&per_seq(&|s, i| s.conv_ptr(&c, i), n_gdn)));
        let o_ssm = sect(&mut blob, &b64(&per_seq(&|s, i| s.ssm_ptr(&c, i), n_gdn)));
        let o_k = sect(&mut blob, &b64(&per_seq(&|s, i| s.kv_ptr(&c, i, 0), n_attn)));
        let o_v = sect(&mut blob, &b64(&per_seq(&|s, i| s.kv_ptr(&c, i, 1), n_attn)));
        let o_raw = sect(&mut blob, &b64(&per_seq(&|s, i| s.raw_ptr(i), n_attn)));
        let o_pool = sect(&mut blob, &b64(&per_seq(&|s, i| s.pool_ptr(i), n_attn)));
        let o_ple = sect(&mut blob, &b64(&seqs.iter().map(|s| s.ple.ptr).collect::<Vec<_>>()));
        let row_seq: Vec<i32> = (0..rows).map(|r| row_seq_of(r) as i32).collect();
        let row_pos: Vec<i32> = (0..rows).map(|r| row_pos_of(r) as i32).collect();
        let gather: Vec<i32> = if prefill { vec![(rows - 1) as i32] } else { (0..rows as i32).collect() };
        let o_rseq = sect(&mut blob, &b32(&row_seq));
        let o_rpos = sect(&mut blob, &b32(&row_pos));
        let o_gat = sect(&mut blob, &b32(&gather));
        // MoE decode pairs: pair p = (row p / K, expert slot p % K)
        let pairs = rows * c.n_used;
        let o_prow = sect(&mut blob, &b32(&(0..pairs).map(|p| (p / c.n_used) as i32).collect::<Vec<_>>()));
        let o_pid = sect(&mut blob, &b32(&(0..pairs as i32).collect::<Vec<_>>()));
        // QSA: per row the visible blocks, tail cells and own cell; new blocks to pool
        let nv: Vec<i32> = row_pos.iter().map(|&p| ((p as usize + 1) / c.kpool) as i32).collect();
        let ntail: Vec<i32> = row_pos.iter().map(|&p| ((p as usize + 1) % c.kpool) as i32).collect();
        let sparse = nv.iter().any(|&v| v as usize > c.top_blocks);
        let mut jobs: Vec<i32> = Vec::new();
        let mut jrope: Vec<f32> = Vec::new();
        for (si, s) in seqs.iter().enumerate() {
            let (b0, b1) = (s.len / c.kpool, (s.len + t_n) / c.kpool);
            for b in b0..b1 {
                jobs.extend_from_slice(&[si as i32, b as i32]);
                let mut rr = [0f32; 64];
                self.rope_row(s.pos[b * c.kpool], &mut rr);
                jrope.extend_from_slice(&rr);
            }
        }
        let n_jobs = jobs.len() / 2;
        let o_nv = sect(&mut blob, &b32(&nv));
        let o_ntail = sect(&mut blob, &b32(&ntail));
        let o_jobs = sect(&mut blob, &b32(&jobs));
        let o_jrope = sect(&mut blob, &bf(&jrope));
        ensure!(blob.len() <= sc.blob.numel(), "step tables too large");
        dev.htod_at(sc.blob.ptr, &blob)?;
        let bp = |o: u64| sc.blob.ptr + o;
        // rope of every row
        let mut rope = vec![0f32; rows * 64];
        for (r, p) in pos.iter().enumerate() {
            self.rope_row(*p, &mut rope[r * 64..r * 64 + 64]);
        }
        // the residual: hc copies of the embedding (x staged in blk)
        dev.htod_at(sc.blk.ptr, bytes_of(x_host))?;
        dev.launch_n("k_hc_init", rows * hcw, &[Arg::Ptr(sc.blk.ptr), Arg::Ptr(sc.res.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])?;
        let res = view(&sc.res, DType::F32, &[rows, hcw]);
        let rope_buf = view(&sc.rope, DType::F32, &[rows * 64]);
        dev.htod_at(rope_buf.ptr, bytes_of(&rope))?;

        for layer in &self.layers {
            // ---------------- PLE n-gram block (before the mixer's hyper-connection)
            if let Some(p) = &layer.ple {
                let pc = c.ple.as_ref().unwrap();
                let w = pc.heads * pc.head_dim;
                let mut emb = vec![0f32; rows * w];
                if prefill {
                    self.ple_rows(seqs[0], rows, &mut emb)?;
                } else {
                    for (r, s) in seqs.iter().enumerate() {
                        self.ple_rows(s, 1, &mut emb[r * w..(r + 1) * w])?;
                    }
                }
                dev.htod_at(sc.ple_in.ptr, bytes_of(&emb))?;
                let pin = view(&sc.ple_in, DType::F32, &[rows, w]);
                let src = self.operand(&sc, &pin, rows, w, gemv)?;
                let key = view(&sc.gate, DType::F32, &[rows, hcw]);
                let value = view(&sc.sh, DType::F32, &[rows, e]);
                self.lin(&sc, &p.key, &src, rows, &key)?;
                self.lin(&sc, &p.value, &src, rows, &value)?;
                let gated = view(&sc.xn, DType::F32, &[rows, hcw]);
                dev.launch("k_ple_gate", ((rows * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(key.ptr), Arg::Ptr(res.ptr), Arg::Ptr(p.norm_key.ptr), Arg::Ptr(p.norm_query.ptr), Arg::Ptr(value.ptr), Arg::Ptr(gated.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
                // the normalized gated value is the conv input (the key buffer is free again)
                dev.launch("k_group_rmsnorm", ((rows * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(gated.ptr), Arg::Ptr(p.norm_conv.ptr), Arg::Ptr(key.ptr), Arg::Ptr(0), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
                dev.launch_n("k_ple_conv", s_n * hcw, &[Arg::Ptr(key.ptr), Arg::Ptr(gated.ptr), Arg::Ptr(res.ptr), Arg::Ptr(bp(o_ple)), Arg::Ptr(p.conv.ptr), Arg::I32(s_n as i32), Arg::I32(t_n as i32), Arg::I32(hcw as i32)])?;
            }

            // ---------------- token mixer
            self.hc_mix(&sc, &layer.hc_attn, &res, rows, gemv)?;
            let mix = view(&sc.mix, DType::F32, &[rows, e]);
            let blk = view(&sc.blk, DType::F32, &[rows, e]);
            let a = self.operand(&sc, &mix, rows, e, gemv)?;
            match &layer.mixer {
                Mixer::Gdn { qkvz, ba, conv, dt, a: aa, norm, out, idx } => {
                    let cc = c.conv_ch();
                    let hv = c.n_vhead;
                    let ld = cc + c.d_inner;
                    let qz = view(&sc.big, DType::F32, &[rows, ld]);
                    let bab = view(&sc.ab, DType::F32, &[rows, 2 * hv]);
                    self.lin(&sc, qkvz, &a, rows, &qz)?;
                    self.lin(&sc, ba, &a, rows, &bab)?;
                    // ab: the joint [beta|alpha] rows, then beta and alpha split out of them
                    let be = view_at(&sc.ab, 2 * rows * hv, DType::F32, &[rows, hv]);
                    let al = view_at(&sc.ab, 3 * rows * hv, DType::F32, &[rows, hv]);
                    dev.launch_n("k_split_ba", rows * hv, &[Arg::Ptr(bab.ptr), Arg::Ptr(be.ptr), Arg::Ptr(al.ptr), Arg::I32(rows as i32), Arg::I32(hv as i32)])?;
                    let cv = view(&sc.cv, DType::F32, &[rows, cc]);
                    let states_conv = bp(o_conv) + (idx * s_n * 8) as u64;
                    dev.launch_n("k_conv_silu", s_n * cc, &[Arg::Ptr(qz.ptr), Arg::I32(ld as i32), Arg::Ptr(conv.ptr), Arg::Ptr(states_conv), Arg::Ptr(cv.ptr), Arg::I32(s_n as i32), Arg::I32(t_n as i32), Arg::I32(cc as i32)])?;
                    let qk_heads = 2 * c.n_kgroup;
                    dev.launch_n("k_l2norm_heads", rows * qk_heads * 32, &[Arg::Ptr(cv.ptr), Arg::I32(cc as i32), Arg::I32(rows as i32), Arg::I32(qk_heads as i32), Arg::F32(c.eps)])?;
                    dev.launch_n("k_gdn_gates", rows * hv, &[Arg::Ptr(al.ptr), Arg::Ptr(be.ptr), Arg::Ptr(dt.ptr), Arg::Ptr(aa.ptr), Arg::I32(rows as i32), Arg::I32(hv as i32)])?;
                    let o = view(&sc.o, DType::F32, &[rows, c.d_inner]);
                    let states_ssm = bp(o_ssm) + (idx * s_n * 8) as u64;
                    PROF.time(dev, "gdn", || {
                        dev.launch(
                            "k_gdn",
                            (hv as u32, s_n as u32, 1),
                            (128, 1, 1),
                            0,
                            &[Arg::Ptr(cv.ptr), Arg::I32(cc as i32), Arg::Ptr(al.ptr), Arg::Ptr(be.ptr), Arg::Ptr(states_ssm), Arg::Ptr(o.ptr), Arg::I32(t_n as i32), Arg::I32(hv as i32), Arg::I32(c.n_kgroup as i32), Arg::F32(1.0 / (c.d_state as f32).sqrt())],
                        )
                    })?;
                    let y = view(&sc.cv, DType::F32, &[rows, c.d_inner]);
                    dev.launch_n("k_gated_rmsnorm_sig", rows * hv * 32, &[Arg::Ptr(o.ptr), Arg::Ptr(qz.ptr + (cc * 4) as u64), Arg::I32(ld as i32), Arg::Ptr(norm.ptr), Arg::Ptr(y.ptr), Arg::I32(rows as i32), Arg::I32(hv as i32), Arg::F32(c.eps)])?;
                    let ya = self.operand(&sc, &y, rows, c.d_inner, gemv)?;
                    self.lin(&sc, out, &ya, rows, &blk)?;
                }
                Mixer::Attn { q, k, v, o, q_norm, k_norm, iq, ik, iq_norm, ik_norm, idx } => {
                    let (hq, hk, hd) = (c.n_head, c.n_head_kv, c.head_dim);
                    let qg = view(&sc.big, DType::F32, &[rows, 2 * hq * hd]);
                    let kk = view(&sc.kk, DType::F32, &[rows, hk * hd]);
                    let vv = view_at(&sc.kk, rows * hk * hd, DType::F32, &[rows, hk * hd]);
                    let iqv = view(&sc.iq, DType::F32, &[rows, c.idx_heads * 128]);
                    let ikv = view(&sc.ik, DType::F32, &[rows, 128]);
                    self.lin(&sc, q, &a, rows, &qg)?;
                    self.lin(&sc, k, &a, rows, &kk)?;
                    self.lin(&sc, v, &a, rows, &vv)?;
                    self.lin(&sc, iq, &a, rows, &iqv)?;
                    self.lin(&sc, ik, &a, rows, &ikv)?;
                    let kps = bp(o_k) + (idx * s_n * 8) as u64;
                    let vps = bp(o_v) + (idx * s_n * 8) as u64;
                    let qf = view(&sc.cv, DType::F32, &[rows, hq * hd]);
                    dev.launch_n(
                        "k_qk_norm_rope",
                        rows * (hq + hk) * 32,
                        &[Arg::Ptr(qg.ptr), Arg::Ptr(kk.ptr), Arg::Ptr(vv.ptr), Arg::Ptr(q_norm.ptr), Arg::Ptr(k_norm.ptr), Arg::Ptr(rope_buf.ptr), Arg::Ptr(qf.ptr), Arg::Ptr(kps), Arg::Ptr(vps), Arg::Ptr(bp(o_rseq)), Arg::Ptr(bp(o_rpos)), Arg::I32(rows as i32), Arg::I32(hq as i32), Arg::I32(hk as i32), Arg::F32(c.eps)],
                    )?;
                    // indexer: store raw keys, pool completed blocks, rotate the queries
                    let raws = bp(o_raw) + (idx * s_n * 8) as u64;
                    let pools = bp(o_pool) + (idx * s_n * 8) as u64;
                    dev.launch_n("k_idx_store", rows * 128, &[Arg::Ptr(ikv.ptr), Arg::Ptr(raws), Arg::Ptr(bp(o_rseq)), Arg::Ptr(bp(o_rpos)), Arg::I32(rows as i32)])?;
                    if n_jobs > 0 {
                        dev.launch_n("k_idx_pool", n_jobs * 32, &[Arg::Ptr(raws), Arg::Ptr(pools), Arg::Ptr(bp(o_jobs)), Arg::Ptr(bp(o_jrope)), Arg::Ptr(ik_norm.ptr), Arg::I32(n_jobs as i32), Arg::F32(c.eps)])?;
                    }
                    let ao = view(&sc.o, DType::F32, &[rows, hq * hd]);
                    let scale_log2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                    if sparse {
                        dev.launch_n("k_idx_q", rows * c.idx_heads * 32, &[Arg::Ptr(iqv.ptr), Arg::Ptr(iq_norm.ptr), Arg::Ptr(rope_buf.ptr), Arg::I32(rows as i32), Arg::I32(c.idx_heads as i32), Arg::F32(c.eps)])?;
                        PROF.time(dev, "qsa", || self.attn_sparse(&sc, &qf, &iqv, &ao, rows, kps, vps, pools, bp(o_rseq), bp(o_nv), bp(o_ntail), bp(o_rpos), scale_log2))?;
                    } else if prefill && !gemv {
                        let s = &seqs[0];
                        dev.launch(
                            "k_attn_prefill",
                            (((rows + 31) / 32) as u32, hq as u32, 1),
                            (256, 1, 1),
                            ops::ATTN_PREFILL_SMEM,
                            &[Arg::Ptr(qf.ptr), Arg::Ptr(s.kv_ptr(&c, *idx, 0)), Arg::Ptr(s.kv_ptr(&c, *idx, 1)), Arg::Ptr(ao.ptr), Arg::I32(rows as i32), Arg::I32(s.len as i32), Arg::I32(hq as i32), Arg::I32(hk as i32), Arg::F32(scale_log2)],
                        )?;
                    } else {
                        // a few rows (decode, or a short prefill chunk): one split-K pass per row over its causal cells
                        let rl: Vec<i32> = (0..rows).map(|r| row_pos[r] + 1).collect();
                        let maxlen = *rl.iter().max().unwrap() as usize;
                        let ns = (maxlen + 255) / 256;
                        ensure!(ns <= sc.nsplit, "context {maxlen} exceeds the attention split buffers");
                        let lenb = view(&sc.nsel, DType::I32, &[rows]);
                        dev.htod_at(lenb.ptr, &b32(&rl))?;
                        self.attn_rows(&sc, &qf, &ao, rows, kps, vps, bp(o_rseq), lenb.ptr, 0, 0, ns, scale_log2)?;
                    }
                    dev.launch_n("k_attn_gate", rows * hq * hd, &[Arg::Ptr(ao.ptr), Arg::Ptr(qg.ptr), Arg::I32(rows as i32), Arg::I32(hq as i32)])?;
                    let y = self.operand(&sc, &ao, rows, hq * hd, gemv)?;
                    self.lin(&sc, o, &y, rows, &blk)?;
                }
            }
            dev.launch_n("k_hc_combine", rows * hcw, &[Arg::Ptr(res.ptr), Arg::Ptr(blk.ptr), Arg::Ptr(sc.inj.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])?;

            // ---------------- mixture of experts
            self.hc_mix(&sc, &layer.hc_ffn, &res, rows, gemv)?;
            PROF.time(dev, "moe", || self.moe(&sc, &layer.moe, rows, gemv, bp(o_prow), bp(o_pid)))?;
            dev.launch_n("k_hc_combine", rows * hcw, &[Arg::Ptr(res.ptr), Arg::Ptr(blk.ptr), Arg::Ptr(sc.inj.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])?;
        }
        for s in seqs.iter_mut() {
            s.len += t_n;
        }
        if !want_logits {
            return Ok(None);
        }
        // ---- the head mixer (the output norm) and the LM head on the last row of each sequence
        let nl = gather.len();
        let last = view(&sc.gate, DType::F32, &[nl, hcw]);
        dev.launch_n("k_gather_rows", nl * hcw, &[Arg::Ptr(res.ptr), Arg::Ptr(bp(o_gat)), Arg::Ptr(last.ptr), Arg::I32(nl as i32), Arg::I32(hcw as i32)])?;
        let lastc = view(&sc.res, DType::F32, &[nl, hcw]);
        dev.dtod(lastc.ptr, last.ptr, nl * hcw * 4)?;
        self.hc_mix(&sc, &self.head, &lastc, nl, true)?;
        let hm = view(&sc.mix, DType::F32, &[nl, e]);
        let a = self.operand(&sc, &hm, nl, e, true)?;
        let lg = view(&sc.lg, DType::F32, &[nl, self.output.n]);
        self.lin(&sc, &self.output, &a, nl, &lg)?;
        Ok(Some(dev.dtoh_at::<f32>(lg.ptr, nl * self.output.n)?))
    }

    /// A hyper-connection mixer over the streams `res` [rows, hc*E]: sc.mix = the block input, sc.inj = the
    /// per-stream inject weights (when the mixer has them).
    fn hc_mix(&self, sc: &Scratch, m: &HcMix, res: &Tensor, rows: usize, gemv: bool) -> Result<()> {
        let c = &self.cfg;
        let dev = &*self.dev;
        let (e, hcw) = (c.n_embd, c.hcw());
        let xn = view(&sc.xn, DType::F32, &[rows, hcw]);
        // the normalized streams, f32 for the gate and as the down projection's operand
        let yb = if gemv { 0 } else { sc.opb.ptr };
        dev.launch("k_group_rmsnorm", ((rows * c.hc) as u32, 1, 1), (256, 1, 1), 0, &[Arg::Ptr(res.ptr), Arg::Ptr(m.norm.ptr), Arg::Ptr(xn.ptr), Arg::Ptr(yb), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32), Arg::F32(c.eps)])?;
        let src = if gemv {
            quant::quant_q8(dev, &xn, rows, hcw, &sc.xq, &sc.xd)?;
            Src::Gemv(Act { x: &xn, xq: &sc.xq, xd: &sc.xd })
        } else {
            Src::Gemm(view(&sc.opb, DType::BF16, &[rows, hcw]))
        };
        let pd = view(&sc.blk, DType::F32, &[rows, m.down.n]);
        self.lin(sc, &m.down, &src, rows, &pd)?;
        let lo = view(&sc.lo, DType::F32, &[rows, c.hc_lr]);
        let w = c.hc_lr + if m.inject { c.hc } else { 0 };
        dev.launch_n("k_hc_lo", rows * w, &[Arg::Ptr(pd.ptr), Arg::I32(m.down.n as i32), Arg::I32(c.hc_lr as i32), Arg::I32(c.hc as i32), Arg::Ptr(lo.ptr), Arg::Ptr(if m.inject { sc.inj.ptr } else { 0 }), Arg::I32(rows as i32)])?;
        let la = self.operand(sc, &lo, rows, c.hc_lr, gemv)?;
        let gate = view(&sc.gate, DType::F32, &[rows, hcw]);
        self.lin(sc, &m.up, &la, rows, &gate)?;
        dev.launch_n("k_hc_mix", rows * e, &[Arg::Ptr(xn.ptr), Arg::Ptr(gate.ptr), Arg::Ptr(sc.mix.ptr), Arg::I32(rows as i32), Arg::I32(c.hc as i32), Arg::I32(e as i32)])
    }

    /// The FFN on sc.mix into sc.blk.
    fn moe(&self, sc: &Scratch, m: &Moe, rows: usize, gemv: bool, prow: u64, pid: u64) -> Result<()> {
        let c = &self.cfg;
        let dev = &*self.dev;
        let (e, k, fe, fs) = (c.n_embd, c.n_used, c.ff_exp, c.ff_sh);
        let mix = view(&sc.mix, DType::F32, &[rows, e]);
        let blk = view(&sc.blk, DType::F32, &[rows, e]);
        dev.launch("k_router", (rows as u32, 1, 1), (256, 1, 1), (e * 4) as u32, &[Arg::Ptr(mix.ptr), Arg::Ptr(m.router_t.ptr), Arg::Ptr(m.sh_gate.ptr), Arg::Ptr(sc.ids.ptr), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sc.shg.ptr), Arg::I32(e as i32), Arg::I32(c.n_expert as i32), Arg::I32(k as i32)])?;
        let a = self.operand(sc, &mix, rows, e, gemv)?;
        // shared expert gate / up (read the same operand as the experts)
        let sg = view(&sc.fg, DType::F32, &[rows, fs]);
        let su = view(&sc.fu, DType::F32, &[rows, fs]);
        self.lin(sc, &m.sg, &a, rows, &sg)?;
        self.lin(sc, &m.su, &a, rows, &su)?;
        let sh = view(&sc.sh, DType::F32, &[rows, e]);
        if gemv {
            let Src::Gemv(act) = &a else { unreachable!() };
            let p = rows * k;
            // routed experts: the shared expert's g/u occupy fg/fu[.. rows*fs]; experts use the space after it
            let off = rows * fs;
            let g = view_at(&sc.fg, off, DType::F32, &[p, fe]);
            let u = view_at(&sc.fu, off, DType::F32, &[p, fe]);
            PROF.time(dev, "gemv_ids", || {
                m.gate.gemv_ids(dev, act, fe, p, sc.ids.ptr, prow, &g)?;
                m.up.gemv_ids(dev, act, fe, p, sc.ids.ptr, prow, &u)
            })?;
            // shared expert down
            let h = view(&sc.o, DType::F32, &[rows, fs]);
            ops::silu_mul_f32(dev, &sg, &su, &h, rows * fs)?;
            let ha = self.operand(sc, &h, rows, fs, true)?;
            self.lin(sc, &m.sd, &ha, rows, &sh)?;
            // routed down
            let hx = view(&sc.o, DType::F32, &[p, fe]);
            ops::silu_mul_f32(dev, &g, &u, &hx, p * fe)?;
            quant::quant_q8(dev, &hx, p, fe, &sc.xq, &sc.xd)?;
            let act2 = Act { x: &hx, xq: &sc.xq, xd: &sc.xd };
            let y = view(&sc.ey, DType::F32, &[p, e]);
            PROF.time(dev, "gemv_ids", || m.down.gemv_ids(dev, &act2, e, p, sc.ids.ptr, pid, &y))?;
            dev.launch_n("k_moe_combine", rows * e, &[Arg::Ptr(y.ptr), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sh.ptr), Arg::Ptr(sc.shg.ptr), Arg::Ptr(blk.ptr), Arg::I32(rows as i32), Arg::I32(k as i32), Arg::I32(e as i32), Arg::I32(0)])?;
            return Ok(());
        }
        // prefill: group the rows by expert (host), one gather + two GEMMs per used expert
        let Src::Gemm(xb) = &a else { unreachable!() };
        let ids: Vec<i32> = dev.dtoh_at(sc.ids.ptr, rows * k)?;
        let wts: Vec<f32> = dev.dtoh_at(sc.wts.ptr, rows * k)?;
        let mut by: Vec<Vec<(i32, f32)>> = vec![Vec::new(); c.n_expert];
        for r in 0..rows {
            for j in 0..k {
                by[ids[r * k + j] as usize].push((r as i32, wts[r * k + j]));
            }
        }
        // one upload of every expert's row list and weights
        let mut lists: Vec<u8> = Vec::new();
        let mut at: Vec<(usize, u64, u64)> = Vec::new(); // (expert, rows offset, weights offset)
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
        // freed in stream order after the kernels that read it
        let lbuf = self.dev.upload(&lists)?;
        let lptr = lbuf.ptr();
        dev.memset_at(blk.ptr, rows * e * 4)?;
        for (ex, ro, wo) in at {
            let n = by[ex].len();
            let gx = view(&sc.egx, DType::BF16, &[n, e]);
            dev.launch_n("k_gather_rows_bf16", n * e / 8, &[Arg::Ptr(xb.ptr), Arg::Ptr(lptr + ro), Arg::Ptr(gx.ptr), Arg::I32(n as i32), Arg::I32(e as i32)])?;
            // gate and up rows of this expert, dequantized back to back: one GEMM for both
            let wgu = view(&sc.deq, DType::BF16, &[2 * fe, e]);
            let wg = view(&sc.deq, DType::BF16, &[fe * e]);
            let wu = view_at(&sc.deq, fe * e, DType::BF16, &[fe * e]);
            PROF.time(dev, "dequant", || {
                m.gate.bf16_rows(dev, &wg, ex * fe, fe)?;
                m.up.bf16_rows(dev, &wu, ex * fe, fe)?;
                Ok(())
            })?;
            let gu = view(&sc.egu, DType::BF16, &[n, 2 * fe]);
            PROF.time(dev, "gemm_mma", || ops::gemm_bf16(dev, &gx, &wgu, None, ops::Act::None, Epi::Store, &gu))?;
            let h = view(&sc.eh, DType::BF16, &[n, fe]);
            dev.launch_n("k_silu_mul_split_bf16", n * fe, &[Arg::Ptr(gu.ptr), Arg::Ptr(h.ptr), Arg::I32(n as i32), Arg::I32(fe as i32)])?;
            let wd = PROF.time_val(dev, "dequant", || m.down.bf16_rows(dev, &sc.deq, ex * e, e))?;
            let y = view(&sc.ey, DType::F32, &[n, e]);
            PROF.time(dev, "gemm_mma", || ops::gemm_bf16(dev, &h, &wd, None, ops::Act::None, Epi::Store, &y))?;
            dev.launch_n("k_scatter_add_rows", n * e, &[Arg::Ptr(y.ptr), Arg::Ptr(lptr + ro), Arg::Ptr(lptr + wo), Arg::Ptr(blk.ptr), Arg::I32(n as i32), Arg::I32(e as i32)])?;
        }
        // shared expert (its operand reuses opb, free now)
        let h = view(&sc.o, DType::F32, &[rows, fs]);
        ops::silu_mul_f32(dev, &sg, &su, &h, rows * fs)?;
        let ha = self.operand(sc, &h, rows, fs, false)?;
        self.lin(sc, &m.sd, &ha, rows, &sh)?;
        dev.launch_n("k_moe_combine", rows * e, &[Arg::Ptr(0), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sh.ptr), Arg::Ptr(sc.shg.ptr), Arg::Ptr(blk.ptr), Arg::I32(rows as i32), Arg::I32(k as i32), Arg::I32(e as i32), Arg::I32(1)])?;
        drop(lbuf);
        Ok(())
    }

    /// Split-K attention of `rows` query rows (qf [rows, HQ, 256]) over their first len[r] cells, or the cells listed
    /// in sel [rows, ldsel], into ao [rows, HQ*256].
    #[allow(clippy::too_many_arguments)]
    fn attn_rows(&self, sc: &Scratch, qf: &Tensor, ao: &Tensor, rows: usize, kps: u64, vps: u64, row_seq: u64, len: u64, sel: u64, ldsel: usize, ns: usize, scale_log2: f32) -> Result<()> {
        let c = &self.cfg;
        let dev = &*self.dev;
        let (hq, hk) = (c.n_head, c.n_head_kv);
        ensure!(rows * ns * hq <= sc.pm.numel(), "attention partials too small");
        dev.launch(
            "k_attn_rows",
            (ns as u32, hk as u32, rows as u32),
            (128, 1, 1),
            0,
            &[Arg::Ptr(qf.ptr), Arg::Ptr(kps), Arg::Ptr(vps), Arg::Ptr(row_seq), Arg::Ptr(len), Arg::Ptr(sel), Arg::I32(ldsel as i32), Arg::Ptr(sc.pm.ptr), Arg::Ptr(sc.pl.ptr), Arg::Ptr(sc.po.ptr), Arg::I32(ns as i32), Arg::I32(hq as i32), Arg::I32(hk as i32), Arg::F32(scale_log2)],
        )?;
        dev.launch("k_attn_decode_combine", (hq as u32, rows as u32, 1), (256, 1, 1), 0, &[Arg::Ptr(sc.pm.ptr), Arg::Ptr(sc.pl.ptr), Arg::Ptr(sc.po.ptr), Arg::Ptr(len), Arg::Ptr(ao.ptr), Arg::I32(ns as i32), Arg::I32(hq as i32)])
    }

    /// QSA: score the visible blocks with the indexer, keep each row's top blocks plus its tail, attend to those.
    #[allow(clippy::too_many_arguments)]
    fn attn_sparse(&self, sc: &Scratch, qf: &Tensor, iq: &Tensor, ao: &Tensor, rows: usize, kps: u64, vps: u64, pools: u64, row_seq: u64, nv: u64, ntail: u64, rpos: u64, scale_log2: f32) -> Result<()> {
        let c = &self.cfg;
        let dev = &*self.dev;
        let hq = c.n_head;
        let ld = sc.score.numel() / SPARSE_ROWS;
        let ldsel = c.max_sel();
        let ns = (ldsel + 255) / 256;
        let mut r0 = 0;
        while r0 < rows {
            let n = (rows - r0).min(SPARSE_ROWS);
            let o4 = (r0 * 4) as u64;
            let maxnv = ld; // blocks a row may see are < ld by construction (max_ctx / 4 + 1)
            let tiles = ((maxnv + 7) / 8) as u32;
            dev.launch("k_idx_score", (tiles, n as u32, 1), (256, 1, 1), 0, &[Arg::Ptr(iq.ptr + (r0 * c.idx_heads * 128 * 4) as u64), Arg::Ptr(pools), Arg::Ptr(row_seq + o4), Arg::Ptr(nv + o4), Arg::Ptr(sc.score.ptr), Arg::I32(ld as i32), Arg::I32(c.idx_heads as i32)])?;
            dev.launch("k_qsa_select", (n as u32, 1, 1), (1024, 1, 1), 0, &[Arg::Ptr(sc.score.ptr), Arg::I32(ld as i32), Arg::Ptr(nv + o4), Arg::Ptr(ntail + o4), Arg::Ptr(rpos + o4), Arg::I32(c.top_blocks as i32), Arg::Ptr(sc.sel.ptr), Arg::I32(ldsel as i32), Arg::Ptr(sc.nsel.ptr)])?;
            let q0 = view_at(qf, r0 * hq * 256, DType::F32, &[n, hq * 256]);
            let a0 = view_at(ao, r0 * hq * 256, DType::F32, &[n, hq * 256]);
            self.attn_rows(sc, &q0, &a0, n, kps, vps, row_seq + o4, sc.nsel.ptr, sc.sel.ptr, ldsel, ns, scale_log2)?;
            r0 += n;
        }
        Ok(())
    }

    /// The operand a linear takes from an f32 [rows, n] buffer: q8 rows (decode) or bf16 rows in opb (prefill).
    fn operand<'a>(&self, sc: &'a Scratch, src: &'a Tensor, rows: usize, n: usize, gemv: bool) -> Result<Src<'a>> {
        if gemv {
            quant::quant_q8(&self.dev, src, rows, n, &sc.xq, &sc.xd)?;
            Ok(Src::Gemv(Act { x: src, xq: &sc.xq, xd: &sc.xd }))
        } else {
            let ob = view(&sc.opb, DType::BF16, &[rows, n]);
            ops::to_bf16(&self.dev, &view(src, DType::F32, &[rows * n]), &view(&sc.opb, DType::BF16, &[rows * n]))?;
            Ok(Src::Gemm(ob))
        }
    }

    fn lin(&self, sc: &Scratch, l: &Linear, src: &Src, rows: usize, out: &Tensor) -> Result<()> {
        let cat = match (src, l.n) {
            (Src::Gemv(_), n) if n == self.cfg.vocab => "lm_head",
            (Src::Gemv(_), _) => "gemv",
            (Src::Gemm(_), _) => "gemm",
        };
        PROF.time(&self.dev, cat, || match src {
            Src::Gemv(a) => l.gemv(&self.dev, a, rows, out, false),
            Src::Gemm(xb) => {
                let a = view(xb, DType::BF16, &[rows, l.k]);
                let o = view(out, DType::F32, &[rows, l.n]);
                let w = PROF.time_val(&self.dev, "dequant", || l.bf16(&self.dev, &sc.deq))?;
                PROF.time(&self.dev, "gemm_mma", || ops::gemm_bf16(&self.dev, &a, &w, None, ops::Act::None, Epi::Store, &o))
            }
        })
    }
}
