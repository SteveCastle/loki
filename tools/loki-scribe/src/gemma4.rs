//! Native dense Gemma 4 decoder. Layer shapes come from the GGUF, including
//! the alternating local/global heads and optional shared K/V projection.
use crate::cuda::{Arg, Device};
use crate::gguf::Gguf;
use crate::model::{bytes_of, MAX_BATCH, PROF};
use crate::ops::{self, view, Epi};
use crate::quant::{self, Act, Kind, Linear};
use crate::tensor::{DType::*, Tensor};
use anyhow::{ensure, Context, Result};
use std::cell::RefCell;
use std::sync::Arc;

pub const PREFILL_CHUNK: usize = 512;
const SPLITS: usize = 128;

pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub ctx_train: usize,
    pub vocab: usize,
    heads: usize,
    ff: usize,
    window: usize,
    eps: f32,
    softcap: f32,
    shapes: Vec<Heads>,
}

#[derive(Clone, Copy)]
struct Heads {
    dim: usize,
    kv: usize,
    local: bool,
}

impl Config {
    pub fn read(g: &Gguf) -> Result<Self> {
        let u = |k: &str| g.u(&format!("gemma4.{k}"));
        ensure!(
            u("embedding_length_per_layer_input").unwrap_or(0) == 0
                && u("attention.shared_kv_layers").unwrap_or(0) == 0
                && !g.has("blk.0.ffn_gate_inp.weight"),
            "Gemma 4 requires the dense model without per-layer embeddings or shared KV layers"
        );
        let n_layer = u("block_count")?;
        let heads = u("attention.head_count")?;
        let kvs = g.get("gemma4.attention.head_count_kv").context("missing KV head counts")?;
        let pattern = g.get("gemma4.attention.sliding_window_pattern").and_then(|v| v.as_arr()).context("missing attention pattern")?;
        ensure!(pattern.len() == n_layer && n_layer > 0 && heads > 0, "invalid Gemma 4 layer count");
        let mut shapes = Vec::new();
        for (i, flag) in pattern.iter().enumerate() {
            let local = matches!(flag, crate::gguf::Value::Bool(true)) || flag.as_u64() == Some(1);
            let suffix = if local { "_swa" } else { "" };
            let dim = u(&format!("attention.key_length{suffix}"))?;
            let kv = kvs.as_arr().and_then(|a| a.get(i)).unwrap_or(kvs).as_u64().context("missing KV head count")? as usize;
            ensure!(
                [256, 512].contains(&dim) && u(&format!("attention.value_length{suffix}"))? == dim && kv > 0 && heads % kv == 0,
                "unsupported Gemma 4 head shape at layer {i}"
            );
            shapes.push(Heads { dim, kv, local });
        }
        let n_embd = u("embedding_length")?;
        let ff = u("feed_forward_length")?;
        let window = u("attention.sliding_window")?;
        ensure!(n_embd > 0 && ff > 0 && n_embd % 256 == 0 && ff % 256 == 0 && window > 0, "invalid Gemma dimensions");
        Ok(Self {
            n_layer,
            heads,
            n_embd,
            ff,
            shapes,
            window,
            ctx_train: u("context_length")?,
            vocab: *g.tensor("token_embd.weight")?.dims.get(1).context("invalid embedding table")?,
            eps: g.f("gemma4.attention.layer_norm_rms_epsilon")? as f32,
            softcap: g.f("gemma4.final_logit_softcapping").unwrap_or(0.) as f32,
        })
    }

    // [cell, KV head, {K,V}, D] plus one f32 scale per group of 32.
    fn layout(&self, cap: usize) -> (Vec<(usize, usize)>, usize) {
        let mut bytes = 0;
        let mut offsets = Vec::new();
        for h in &self.shapes {
            let cells = if h.local { cap.min(self.window + PREFILL_CHUNK - 1) } else { cap };
            offsets.push((bytes, cells));
            bytes += cells * h.kv * 2 * (h.dim + h.dim / 32 * 4);
        }
        (offsets, bytes)
    }
}

pub struct SeqState {
    pub len: usize,
    pub cap: usize,
    // Shortening a prompt cannot restore evicted keys from an earlier turn.
    high_water: usize,
    cache: Tensor,
    layout: Vec<(usize, usize)>,
}

impl SeqState {
    pub fn rewind(&mut self, cfg: &Config, prev: &[u32], next: &[u32]) {
        debug_assert_eq!(self.len, prev.len());
        let cells = self.cap.min(cfg.window + PREFILL_CHUNK - 1);
        self.high_water = self.high_water.max(self.len);
        self.len = reusable(prev, next, self.high_water.saturating_sub(cells), cfg.window);
        if self.len == 0 {
            self.high_water = 0;
        }
    }

    pub fn new(dev: &Device, cfg: &Config, cap: usize) -> Result<Self> {
        let (layout, bytes) = cfg.layout(cap);
        Ok(Self { len: 0, high_water: 0, cap, layout, cache: Tensor::new(dev, U8, &[bytes])? })
    }
}

// Always re-evaluate at least the final row to obtain logits. A sliding
// layer needs the preceding window-1 keys, some of which a later suffix
// may already have overwritten. In that case restart from zero.
fn reusable(prev: &[u32], next: &[u32], oldest: usize, window: usize) -> usize {
    let prefix = prev.iter().zip(next).take_while(|(a, b)| a == b).count().min(next.len().saturating_sub(1));
    if oldest > prefix.saturating_sub(window - 1) {
        0
    } else {
        prefix
    }
}

#[test]
fn prefix_reuse_requires_the_entire_sliding_window() {
    let ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    assert_eq!(reusable(&ids, &ids, 4, 4), 9);
    assert_eq!(reusable(&ids, &ids[..8], 4, 4), 7);
    // Another edit after shortening. Cells 0..4 are still gone.
    assert_eq!(reusable(&ids[..8], &ids[..7], 4, 4), 0);
    assert_eq!(reusable(&ids, &[0, 1, 9], 0, 4), 2);
    assert_eq!(reusable(&ids, &[4, 1, 2], 0, 4), 0);
    assert_eq!(reusable(&ids[..4], &ids, 0, 4), 4);
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Option<Linear>,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    pre: Tensor,
    post: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    ffn: Tensor,
    ffn_post: Tensor,
    scale: f32,
}

pub struct Model {
    pub dev: Arc<Device>,
    pub cfg: Config,
    pub max_ctx: usize,
    pub vram_bytes: usize,
    layers: Vec<Layer>,
    local_inv: Tensor,
    global_inv: Tensor,
    embedding: Linear,
    output: Option<Linear>,
    norm: Tensor,
    scratch: RefCell<Option<Scratch>>,
}

struct Scratch {
    x: Tensor,
    y: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    up: Tensor,
    operand: Tensor,
    bf: Tensor,
    xq: Tensor,
    xd: Tensor,
    deq: Tensor,
    partial: Tensor,
    logits: Tensor,
    table: Tensor,
}

impl Model {
    pub fn load(dev: Arc<Device>, g: &Gguf, ctx: usize, progress: &dyn Fn(usize, usize)) -> Result<Self> {
        let cfg = Config::read(g)?;
        let (e, f) = (cfg.n_embd, cfg.ff);
        let norm = |name: &str, n| -> Result<Tensor> {
            let data = g.f32(name)?;
            ensure!(data.len() == n, "{name}: expected {n} entries");
            Tensor::from_f32(&dev, &data, &[n])
        };
        let mut vram = 0;
        let mut lin = |name: &str, k, n| -> Result<Linear> {
            ensure!(g.tensor(name)?.dims == [k, n], "{name}: expected {k} x {n}");
            let l = Linear::load(&dev, g, name)?;
            vram += l.bytes();
            Ok(l)
        };
        let embedding = lin("token_embd.weight", e, cfg.vocab)?;
        let output = if g.has("output.weight") { Some(lin("output.weight", e, cfg.vocab)?) } else { None };
        let out_norm = norm("output_norm.weight", e)?;
        let inverse = |local: bool| -> Result<Tensor> {
            let suffix = if local { "_swa" } else { "" };
            let base = g.f(&format!("gemma4.rope.freq_base{suffix}"))? as f32;
            let dim = g.u(&format!("gemma4.attention.key_length{suffix}"))?;
            let mut freq = if local { vec![1.0; dim / 2] } else { g.f32("rope_freqs.weight")? };
            ensure!(freq.len() == dim / 2, "invalid proportional RoPE factors");
            for (j, v) in freq.iter_mut().enumerate() {
                *v = base.powf(-2. * j as f32 / dim as f32) / *v;
            }
            Tensor::from_f32(&dev, &freq, &[dim / 2])
        };
        let (local_inv, global_inv) = (inverse(true)?, inverse(false)?);
        let mut layers = Vec::new();
        for (i, h) in cfg.shapes.iter().enumerate() {
            let p = |s: &str| format!("blk.{i}.{s}.weight");
            let (qd, kd) = (cfg.heads * h.dim, h.kv * h.dim);
            let scale =
                if g.has(&p("layer_output_scale")) { *g.f32(&p("layer_output_scale"))?.first().context("missing layer scale")? } else { 1.0 };
            layers.push(Layer {
                q: lin(&p("attn_q"), e, qd)?,
                k: lin(&p("attn_k"), e, kd)?,
                v: if g.has(&p("attn_v")) { Some(lin(&p("attn_v"), e, kd)?) } else { None },
                o: lin(&p("attn_output"), qd, e)?,
                gate: lin(&p("ffn_gate"), e, f)?,
                up: lin(&p("ffn_up"), e, f)?,
                down: lin(&p("ffn_down"), f, e)?,
                pre: norm(&p("attn_norm"), e)?,
                post: norm(&p("post_attention_norm"), e)?,
                q_norm: norm(&p("attn_q_norm"), h.dim)?,
                k_norm: norm(&p("attn_k_norm"), h.dim)?,
                ffn: norm(&p("ffn_norm"), e)?,
                ffn_post: norm(&p("post_ffw_norm"), e)?,
                scale,
            });
            progress(i + 1, cfg.n_layer);
        }
        let max_ctx = ctx.max(256).min(cfg.ctx_train);
        Ok(Self {
            dev,
            cfg,
            max_ctx,
            layers,
            norm: out_norm,
            embedding,
            output,
            local_inv,
            global_inv,
            vram_bytes: vram,
            scratch: Default::default(),
        })
    }

    pub fn drop_scratch(&self) {
        *self.scratch.borrow_mut() = None;
    }

    fn buffers(&self, mut alloc: impl FnMut(crate::tensor::DType, usize) -> Result<Tensor>) -> Result<Scratch> {
        let c = &self.cfg;
        let (e, f, r) = (c.n_embd, c.ff, PREFILL_CHUNK);
        let q = c.heads * 512;
        let k = c.shapes.iter().map(|s| s.kv * s.dim).max().unwrap();
        let width = e.max(f).max(q);
        Ok(Scratch {
            x: alloc(F32, r * e)?,
            y: alloc(F32, r * e)?,
            q: alloc(F32, r * q)?,
            k: alloc(F32, r * k)?,
            v: alloc(F32, r * k)?,
            gate: alloc(F32, r * f)?,
            up: alloc(F32, r * f)?,
            operand: alloc(F32, r * width)?,
            bf: alloc(BF16, r * width)?,
            xq: alloc(I8, MAX_BATCH * width)?,
            xd: alloc(F32, MAX_BATCH * width / 32)?,
            deq: alloc(BF16, width * e)?,
            partial: alloc(F32, MAX_BATCH * c.heads * SPLITS * (512 + 4))?,
            logits: alloc(F32, MAX_BATCH * c.vocab)?,
            table: alloc(U8, 16 * MAX_BATCH * c.n_layer + 8 * r)?,
        })
    }

    pub fn scratch_bytes(&self) -> usize {
        let mut bytes = 0;
        let _ = self.buffers(|dtype, n| {
            bytes += dtype.size() * n;
            Ok(self.norm.clone())
        });
        bytes
    }

    fn gather(&self, ids: u64, out: u64, m: usize) -> Result<()> {
        let emb = &self.embedding;
        let e = self.cfg.n_embd;
        self.dev.launch_n(
            &format!("k_embed_{}", emb.kind.tag()),
            m * e / if emb.kind == Kind::Bf16 { 1 } else { 8 },
            &[emb.w.ptr.into(), ids.into(), out.into(), m.into(), e.into(), Arg::F32((e as f32).sqrt())],
        )
    }

    /// Single-row API for decoder clients. Generation gathers the batch on device.
    pub fn embed(&self, tok: u32, out: &mut [f32]) -> Result<()> {
        ensure!((tok as usize) < self.cfg.vocab && out.len() == self.cfg.n_embd, "bad Gemma embedding");
        let id = self.dev.upload(&[tok])?;
        let row = Tensor::new(&self.dev, F32, &[out.len()])?;
        self.gather(id.ptr(), row.ptr, 1)?;
        out.copy_from_slice(&row.to_f32_vec(&self.dev)?);
        Ok(())
    }

    pub fn forward(
        &self,
        x: &[f32],
        toks: &[Option<u32>],
        states: &mut [&mut SeqState],
        prefill: bool,
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let d = &*self.dev;
        let c = &self.cfg;
        let (m, n, e) = (toks.len(), states.len(), c.n_embd);
        let step = if prefill { m } else { 1 };
        ensure!(
            (1..=PREFILL_CHUNK).contains(&m)
                && (1..=MAX_BATCH).contains(&n)
                && (x.len() == m * e || (x.is_empty() && !toks.contains(&None)))
                && (if prefill { n == 1 } else { n == m })
                && states.iter().all(|s| s.len + step <= s.cap),
            "bad Gemma 4 batch"
        );
        let mut borrow = self.scratch.borrow_mut();
        if borrow.is_none() {
            *borrow = Some(self.buffers(|ty, num| Tensor::new(d, ty, &[num]))?);
        }
        let sc = borrow.as_ref().unwrap();
        let mut tables = Vec::<u64>::with_capacity(c.n_layer * n * 2);
        for i in 0..c.n_layer {
            for s in states.iter() {
                let (off, cap) = s.layout[i];
                tables.extend([s.cache.ptr + off as u64, cap as u64 | ((s.len as u64) << 32)]);
            }
        }
        d.htod_at(sc.table.ptr, bytes_of(&tables))?;
        let ids = sc.table.ptr + (tables.len() * 8) as u64;
        let mut token_ids = Vec::with_capacity(m);
        for t in toks {
            ensure!(t.is_none_or(|v| (v as usize) < c.vocab), "invalid token id");
            token_ids.push(t.map_or(-1, |v| v as i32));
        }
        d.htod_at(ids, bytes_of(&token_ids))?;
        let mut image_end = 0u64;
        if toks.contains(&None) {
            d.htod_at(sc.x.ptr, bytes_of(x))?;
            let mut ends = vec![0i32; m];
            for i in (0..m).rev() {
                if toks[i].is_none() {
                    ends[i] = if i + 1 < m && toks[i + 1].is_none() { ends[i + 1] } else { (states[0].len + i + 1) as i32 };
                }
            }
            image_end = ids + (m * 4) as u64;
            d.htod_at(image_end, bytes_of(&ends))?;
        }
        self.gather(ids, sc.x.ptr, m)?;

        let mv = m <= MAX_BATCH;
        let project = |l: &Linear, out: &Tensor| -> Result<()> {
            if mv {
                PROF.time(d, "gemv", || l.gemv(d, &sc.act(), m, out, false))
            } else {
                let a = view(&sc.bf, BF16, &[m, l.k]);
                let o = view(out, F32, &[m, l.n]);
                PROF.time(d, "gemm", || l.gemm(d, &a, &o, Epi::Store, &sc.deq))
            }
        };
        let norm = |w: &Tensor| -> Result<()> {
            ops::rmsnorm(d, &sc.x, m, e, w, c.eps, mv.then_some(&sc.operand), (!mv).then_some(&sc.bf))?;
            sc.ready(d, m, e)
        };
        let post = |w: &Tensor, scale: f32| {
            d.launch(
                "k_g4_post",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &[sc.x.ptr.into(), sc.y.ptr.into(), w.ptr.into(), e.into(), c.eps.into(), scale.into()],
            )
        };
        let length = states.iter().map(|s| s.len + step).max().unwrap();
        for (i, l) in self.layers.iter().enumerate() {
            let h = c.shapes[i];
            norm(&l.pre)?;
            project(&l.q, &sc.q)?;
            project(&l.k, &sc.k)?;
            let v = if let Some(v) = &l.v {
                project(v, &sc.v)?;
                sc.v.ptr
            } else {
                sc.k.ptr
            };
            let table = sc.table.ptr + (16 * i * n) as u64;
            let inv = if h.local { &self.local_inv } else { &self.global_inv };
            let (qkv, attn) = if h.dim == 256 { ("k_g4_qkv_256", "k_g4_attn_256") } else { ("k_g4_qkv_512", "k_g4_attn_512") };
            d.launch_n(
                qkv,
                m * (c.heads + h.kv) * 32,
                &[
                    sc.q.ptr.into(),
                    sc.k.ptr.into(),
                    v.into(),
                    l.q_norm.ptr.into(),
                    l.k_norm.ptr.into(),
                    inv.ptr.into(),
                    table.into(),
                    m.into(),
                    c.heads.into(),
                    h.kv.into(),
                    (prefill as i32).into(),
                    c.eps.into(),
                ],
            )?;
            let window = if h.local { c.window } else { 0 };
            let keys = if h.local { length.min(window) } else { length };
            let ns = if m > MAX_BATCH { 1 } else { keys.div_ceil(32).min(SPLITS / m) };
            PROF.time(d, "attention", || {
                d.launch_n(
                    attn,
                    m * c.heads * ns * 32,
                    &[
                        sc.q.ptr.into(),
                        table.into(),
                        sc.operand.ptr.into(),
                        sc.partial.ptr.into(),
                        m.into(),
                        c.heads.into(),
                        h.kv.into(),
                        window.into(),
                        (prefill as i32).into(),
                        ns.into(),
                        image_end.into(),
                    ],
                )?;
                if ns > 1 {
                    d.launch(
                        "k_g4_combine",
                        ((m * c.heads) as u32, 1, 1),
                        (h.dim as u32, 1, 1),
                        0,
                        &[sc.partial.ptr.into(), sc.operand.ptr.into(), ns.into(), h.dim.into()],
                    )?;
                }
                Ok(())
            })?;
            if !mv {
                ops::to_bf16(d, &view(&sc.operand, F32, &[m * l.o.k]), &sc.bf)?;
            }
            sc.ready(d, m, l.o.k)?;
            project(&l.o, &sc.y)?;
            post(&l.post, 1.)?;
            norm(&l.ffn)?;
            project(&l.gate, &sc.gate)?;
            project(&l.up, &sc.up)?;
            d.launch_n(
                "k_g4_geglu",
                m * c.ff,
                &[sc.gate.ptr.into(), sc.up.ptr.into(), sc.operand.ptr.into(), Arg::Ptr(if mv { 0 } else { sc.bf.ptr }), (m * c.ff).into()],
            )?;
            sc.ready(d, m, c.ff)?;
            project(&l.down, &sc.y)?;
            post(&l.ffn_post, l.scale)?;
        }
        for s in states {
            s.len += step;
        }
        if !logits {
            return Ok(None);
        }
        let last = ops::view_at(&sc.x, (m - n) * e, F32, &[n, e]);
        ops::rmsnorm(d, &last, n, e, &self.norm, c.eps, Some(&sc.operand), None)?;
        sc.ready(d, n, e)?;
        let output = self.output.as_ref().unwrap_or(&self.embedding);
        PROF.time(d, "lm_head", || output.gemv(d, &sc.act(), n, &sc.logits, false))?;
        if c.softcap > 0. {
            d.launch_n("k_g4_softcap", n * c.vocab, &[sc.logits.ptr.into(), c.softcap.into(), (n * c.vocab).into()])?;
        }
        Ok(Some(d.dtoh_at(sc.logits.ptr, n * c.vocab)?))
    }
}

impl Scratch {
    fn act(&self) -> Act<'_> {
        Act { x: &self.operand, xq: &self.xq, xd: &self.xd }
    }
    fn ready(&self, d: &Device, rows: usize, cols: usize) -> Result<()> {
        if rows <= MAX_BATCH {
            quant::quant_q8(d, &self.operand, rows, cols, &self.xq, &self.xd)?;
        }
        Ok(())
    }
}
