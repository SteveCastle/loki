//! FLUX.1 transformer (dev / schnell and same-architecture fine-tunes: dim 3072, 19 double + 38 single blocks), from
//! the BFL / ComfyUI single files (`double_blocks.N.img_attn.qkv`, `single_blocks.N.linear1`, ...). Follows ComfyUI's
//! `comfy/ldm/flux/model.py` + `layers.py`:
//!   - text: T5-XXL final hidden states [T, 4096] -> `txt_in`; image tokens are 2x2 patches of the 16-channel FLUX.1 VAE
//!     latent (64 channels) -> `img_in`. Sequence [text, image].
//!   - vec = time_in(sinusoid(256) of sigma * 1000) + guidance_in(sinusoid of guidance * 1000) (dev only) +
//!     vector_in(CLIP-L pooled [768]); each MLP embedder is Linear-SiLU-Linear.
//!   - every block has its own modulation `Linear(silu(vec))`: double blocks 2 x (shift, scale, gate) per stream,
//!     single blocks one (shift, scale, gate); LayerNorm without affine (eps 1e-6) then `(1 + scale) * x + shift`.
//!   - double block: per-stream qkv (bias), q/k RMSNorm, joint attention over [text, image], per-stream proj and a
//!     GELU (tanh) MLP 3072 -> 12288 -> 3072.
//!   - single block: parallel attention + MLP (`linear1` -> [q k v | mlp], `linear2` on [attention | gelu(mlp)]).
//!   - rope: 3 axes (16, 56, 56 dims), theta 10000, interleaved pairs; text tokens at (0, 0, 0), image token at
//!     (0, row, col).
//!   - output: final LayerNorm modulated by `adaLN_modulation(silu(vec))` = (shift, scale) -> Linear(3072 -> 64).
//!   - every linear has a bias.
use crate::cuda::Device;
use crate::linear::{self, Lin};
use crate::model::{self, Dense};
use crate::ops::{self, Act, AttnView, Epi, ModNorm, QkNorm, Rope};
use crate::safetensors::SafeTensors;
use crate::tensor::{DType, Tensor};
use crate::weights::Loader;
use anyhow::{ensure, Context, Result};
use std::path::Path;
use std::sync::Arc;

/// 16 latent channels x 2 x 2
pub const LATENT: usize = 64;
const EPS: f32 = 1e-6;
const HD: usize = 128;
/// The CLIP-L pooled width `vector_in` takes.
pub const POOLED: usize = 768;
/// The guidance a guidance-distilled (dev) model gets by default (ComfyUI's FluxGuidance default).
pub const DEFAULT_GUIDANCE: f32 = 3.5;

/// A linear layer with its bias.
struct Lb {
    w: Lin,
    b: Option<Tensor>,
}
impl Lb {
    fn load(l: &mut Loader, prefix: &str, w: linear::Want) -> Result<Lb> {
        Ok(Lb { w: linear::lin(l, prefix, w)?, b: linear::bias(l, prefix)? })
    }
    fn forward(&self, dev: &Device, x: &Tensor, out: &Tensor) -> Result<()> {
        self.w.forward(dev, x, self.b.as_ref(), Epi::Store, out)
    }
}

struct Stream {
    qkv: Lb,
    qn: Tensor,
    kn: Tensor,
    proj: Lb,
    mlp_in: Lb,
    mlp_out: Lb,
    modu: Lb,
}
struct Double {
    img: Stream,
    txt: Stream,
}
struct Single {
    lin1: Lb,
    lin2: Lb,
    qn: Tensor,
    kn: Tensor,
    modu: Lb,
}

pub struct Flux1 {
    dev: Arc<Device>,
    pub int8: bool,
    pub dim: usize,
    pub heads: usize,
    pub mlp: usize,
    /// a guidance-distilled model (FLUX.1 dev): takes the guidance scale as an input
    pub guidance_embed: bool,
    img_in: Tensor,
    img_in_b: Option<Tensor>,
    txt_in: Lb,
    t1: Dense,
    t2: Dense,
    g: Option<(Dense, Dense)>,
    v1: Dense,
    v2: Dense,
    final_mod: Dense,
    final_linear: Tensor,
    final_b: Option<Tensor>,
    doubles: Vec<Double>,
    singles: Vec<Single>,
}

pub struct Run {
    /// text tokens after `txt_in` [T, dim] bf16
    txt: Tensor,
    /// guidance_in(guidance) (dev) and vector_in(pooled) [1, dim] bf16: the prompt's parts of `vec`
    gemb: Option<Tensor>,
    vemb: Tensor,
    /// rope [T + N, 64, 2]
    rope: Tensor,
    pub t_len: usize,
    pub h: usize,
    pub w: usize,
}

/// time_in(sigma) [1, dim] bf16
pub struct Mod {
    temb: Tensor,
}

impl Flux1 {
    /// `lora`: LoRAs merged into the weights as they load (see lora.rs).
    pub fn load_with(dev: Arc<Device>, path: &Path, int8: bool, lora: Option<Arc<crate::lora::Merges>>) -> Result<Flux1> {
        let st = SafeTensors::open(path)?;
        let p = crate::arch::prefix_of(&st, "double_blocks.0.img_mod.lin.weight").with_context(|| format!("{} is not a FLUX.1 model", path.display()))?;
        let mut l = Loader::new(&st, dev.clone()).with_lora(lora.clone());
        let t0 = std::time::Instant::now();
        let n = |s: &str| format!("{p}{s}");
        let img_in = linear::weight_bf16(&mut l, &n("img_in"))?;
        let img_in_b = linear::bias(&mut l, &n("img_in"))?;
        let dim = img_in.shape[0];
        ensure!(img_in.shape[1] == LATENT, "FLUX.1: expected {LATENT} latent channels, got {} (inpainting / control variants are not supported)", img_in.shape[1]);
        let w = model::want(int8);
        let txt_in = Lb::load(&mut l, &n("txt_in"), w)?;
        let mut doubles = Vec::new();
        while st.has(&n(&format!("double_blocks.{}.img_mod.lin.weight", doubles.len()))) {
            let i = doubles.len();
            let stream = |l: &mut Loader, s: &str| -> Result<Stream> {
                let b = n(&format!("double_blocks.{i}.{s}"));
                Ok(Stream {
                    qkv: Lb::load(l, &format!("{b}_attn.qkv"), w)?,
                    qn: linear::small_bf16(l, &format!("{b}_attn.norm.query_norm.scale"))?,
                    kn: linear::small_bf16(l, &format!("{b}_attn.norm.key_norm.scale"))?,
                    proj: Lb::load(l, &format!("{b}_attn.proj"), w)?,
                    mlp_in: Lb::load(l, &format!("{b}_mlp.0"), w)?,
                    mlp_out: Lb::load(l, &format!("{b}_mlp.2"), w)?,
                    modu: Lb::load(l, &format!("{b}_mod.lin"), w)?,
                })
            };
            doubles.push(Double { img: stream(&mut l, "img")?, txt: stream(&mut l, "txt")? });
        }
        let mut singles = Vec::new();
        while st.has(&n(&format!("single_blocks.{}.linear1.weight", singles.len()))) {
            let b = n(&format!("single_blocks.{}", singles.len()));
            singles.push(Single {
                lin1: Lb::load(&mut l, &format!("{b}.linear1"), w)?,
                lin2: Lb::load(&mut l, &format!("{b}.linear2"), w)?,
                qn: linear::small_bf16(&mut l, &format!("{b}.norm.query_norm.scale"))?,
                kn: linear::small_bf16(&mut l, &format!("{b}.norm.key_norm.scale"))?,
                modu: Lb::load(&mut l, &format!("{b}.modulation.lin"), w)?,
            });
        }
        ensure!(!doubles.is_empty() && !singles.is_empty(), "FLUX.1: no transformer blocks found");
        let mlp = doubles[0].img.mlp_in.w.n();
        ensure!(singles[0].lin1.w.n() == 3 * dim + mlp, "FLUX.1: single block linear1 is {} wide, expected {}", singles[0].lin1.w.n(), 3 * dim + mlp);
        let g = if st.has(&n("guidance_in.in_layer.weight")) { Some((Dense::load(&mut l, &n("guidance_in.in_layer"))?, Dense::load(&mut l, &n("guidance_in.out_layer"))?)) } else { None };
        let v1 = Dense::load(&mut l, &n("vector_in.in_layer"))?;
        ensure!(v1.w.shape[1] == POOLED, "FLUX.1: vector_in takes {} values, expected the CLIP-L pooled {POOLED}", v1.w.shape[1]);
        let f = Flux1 {
            int8,
            dim,
            heads: dim / HD,
            mlp,
            guidance_embed: g.is_some(),
            img_in,
            img_in_b,
            txt_in,
            t1: Dense::load(&mut l, &n("time_in.in_layer"))?,
            t2: Dense::load(&mut l, &n("time_in.out_layer"))?,
            g,
            v1,
            v2: Dense::load(&mut l, &n("vector_in.out_layer"))?,
            final_mod: Dense::load(&mut l, &n("final_layer.adaLN_modulation.1"))?,
            final_linear: linear::weight_bf16(&mut l, &n("final_layer.linear"))?,
            final_b: linear::bias(&mut l, &n("final_layer.linear"))?,
            doubles,
            singles,
            dev,
        };
        crate::info!(
            "  dit: FLUX.1 {}, dim {}, {} double + {} single blocks, {} {:.1} GB uploaded in {:.1}s",
            if f.guidance_embed { "dev (guidance-distilled)" } else { "schnell" },
            f.dim,
            f.doubles.len(),
            f.singles.len(),
            if int8 { "int8" } else { "bf16" },
            l.uploaded as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        drop(l);
        if let Some(m) = &lora {
            loki_reshoot::lora_merge::warn_unapplied(m, "");
        }
        st.drop_in_background();
        Ok(f)
    }

    /// `ctx` [T, 4096] bf16 (T5 hidden states), `pooled` the CLIP-L pooled output [768], `guidance` the distilled
    /// guidance scale (ignored by schnell).
    pub fn prepare(&self, ctx: &Tensor, pooled: &[f32], guidance: f32, h: usize, w: usize) -> Result<Run> {
        let dev = &self.dev;
        let t = ctx.shape[0];
        ensure!(ctx.shape[1] == self.txt_in.w.k(), "FLUX.1: text features {} wide, the model wants {}", ctx.shape[1], self.txt_in.w.k());
        ensure!(pooled.len() == POOLED, "FLUX.1: pooled text vector of {} values, expected {POOLED}", pooled.len());
        let txt = Tensor::new(dev, DType::BF16, &[t, self.dim])?;
        self.txt_in.forward(dev, ctx, &txt)?;
        // vector_in takes the pooled vector in the model's dtype (bf16)
        let pv: Vec<u16> = pooled.iter().map(|&x| crate::tensor::bf16_bits(x)).collect();
        let p = Tensor::from_bf16(dev, &pv, &[1, POOLED])?;
        let vemb = self.v2.apply(dev, &self.v1.apply(dev, &p, Act::Silu)?, Act::None)?;
        let gemb = match &self.g {
            Some((g1, g2)) => {
                let e = model::sinusoid_bf16(dev, guidance * 1000.0, 256)?;
                Some(g2.apply(dev, &g1.apply(dev, &e, Act::Silu)?, Act::None)?)
            }
            None => None,
        };
        // rope axes (16, 56, 56) dims = (8, 28, 28) pairs, theta 10000
        const AXES: [(usize, usize); 3] = [(0, 8), (8, 28), (36, 28)];
        let rope = model::rope_table(dev, t + h * w, |tok, f| {
            let pos = if tok < t {
                [0.0, 0.0, 0.0]
            } else {
                let i = tok - t;
                [0.0, (i / w) as f64, (i % w) as f64]
            };
            let axis = AXES.iter().rposition(|&(start, _)| f >= start).unwrap();
            let (start, pairs) = AXES[axis];
            let k = f - start;
            let omega = 1.0 / 10000f64.powf((2 * k) as f64 / (2 * pairs) as f64);
            // the positions are f32 in the reference; integers here, exact either way
            pos[axis] * omega
        })?;
        Ok(Run { txt, gemb, vemb, rope, t_len: t, h, w })
    }

    /// `l.forward(silu(vec))` as an f32 [parts, dim] (shift, scale, gate ...).
    fn modulate(&self, l: &Lb, sv: &Tensor, parts: usize) -> Result<Tensor> {
        let out = Tensor::new(&self.dev, DType::F32, &[1, parts * self.dim])?;
        l.forward(&self.dev, sv, &out)?;
        Ok(out.reshape(&[parts, self.dim]))
    }
}

/// Row `i` of an f32 [parts, d] modulation as a [d] vector.
fn part(m: &Tensor, i: usize) -> Tensor {
    let d = m.shape[1];
    m.rows(i, 1).reshape(&[d])
}

impl model::Model for Flux1 {
    type Run = Run;
    type Mod = Mod;
    fn channels(&self) -> usize {
        LATENT
    }

    fn modulation(&self, sigma: f32) -> Result<Mod> {
        let dev = &self.dev;
        // ComfyUI: timestep = sigma; timestep_embedding(t * 1000) in f32, cast to bf16
        let e = model::sinusoid_bf16(dev, sigma * 1000.0, 256)?;
        Ok(Mod { temb: self.t2.apply(dev, &self.t1.apply(dev, &e, Act::Silu)?, Act::None)? })
    }

    fn forward(&self, run: &Run, x: &Tensor, m: &Mod, out: &Tensor) -> Result<()> {
        let dev = &self.dev;
        let (t, ni) = (run.t_len, run.h * run.w);
        let s = t + ni;
        let (d, nh, mlp) = (self.dim, self.heads, self.mlp);
        ensure!(x.shape[0] == ni, "latent tokens {} != {}", x.shape[0], ni);
        // vec = time + guidance + pooled (bf16 adds in the reference's order); every modulation reads silu(vec)
        let sv = Tensor::new(dev, DType::BF16, &[1, d])?;
        dev.dtod(sv.ptr, m.temb.ptr, m.temb.bytes())?;
        if let Some(g) = &run.gemb {
            ops::add_inplace(dev, &sv, g)?;
        }
        ops::add_inplace(dev, &sv, &run.vemb)?;
        ops::act_inplace(dev, &sv, Act::Silu)?;
        let h = Tensor::new(dev, DType::BF16, &[s, d])?;
        dev.dtod(h.ptr, run.txt.ptr, run.txt.bytes())?;
        ops::gemm_bf16(dev, x, &self.img_in, self.img_in_b.as_ref(), Act::None, Epi::Store, &h.rows(t, ni))?;
        let n = Tensor::new(dev, DType::BF16, &[s, d])?;
        let a = Tensor::new(dev, DType::BF16, &[s, d])?;
        let o = Tensor::new(dev, DType::BF16, &[s, d])?;
        // ---- double blocks: [shift, scale, gate] x [attention, mlp] per stream
        {
            let qkv = Tensor::new(dev, DType::BF16, &[s, 3 * d])?;
            let ff = Tensor::new(dev, DType::BF16, &[s, mlp])?;
            for b in &self.doubles {
                let mi = self.modulate(&b.img.modu, &sv, 6)?;
                let mt = self.modulate(&b.txt.modu, &sv, 6)?;
                let (mi, mt): (Vec<Tensor>, Vec<Tensor>) = ((0..6).map(|k| part(&mi, k)).collect(), (0..6).map(|k| part(&mt, k)).collect());
                ops::norm_mod(dev, &h, ModNorm::Layer, EPS, t, (&mt[1], &mt[0]), (&mi[1], &mi[0]), &n)?;
                for (st, r0, rn) in [(&b.txt, 0, t), (&b.img, t, ni)] {
                    st.qkv.forward(dev, &n.rows(r0, rn), &qkv.rows(r0, rn))?;
                    let q = qkv.rows(r0, rn);
                    ops::qk_norm_rope(dev, q.ptr, 3 * d, 0, d, rn, nh, nh, Some(&st.qn), Some(&st.kn), EPS, QkNorm::Hf, Rope::Pairs32, Some(&run.rope.rows(r0, rn)))?;
                }
                let view = |off: usize| AttnView { ptr: qkv.ptr + (off * 2) as u64, tok_stride: 3 * d, head_stride: HD, len: s };
                ops::attention(dev, view(0), view(d), view(2 * d), AttnView::contiguous(&a, nh, HD), nh, nh, HD, false, None)?;
                for (st, r0, rn, mm) in [(&b.txt, 0, t, &mt), (&b.img, t, ni, &mi)] {
                    st.proj.forward(dev, &a.rows(r0, rn), &o.rows(r0, rn))?;
                    ops::gated_add(dev, &h.rows(r0, rn), &o.rows(r0, rn), &mm[2])?;
                }
                ops::norm_mod(dev, &h, ModNorm::Layer, EPS, t, (&mt[4], &mt[3]), (&mi[4], &mi[3]), &n)?;
                for (st, r0, rn, mm) in [(&b.txt, 0, t, &mt), (&b.img, t, ni, &mi)] {
                    st.mlp_in.forward(dev, &n.rows(r0, rn), &ff.rows(r0, rn))?;
                    ops::act_inplace(dev, &ff.rows(r0, rn), Act::GeluTanh)?;
                    st.mlp_out.forward(dev, &ff.rows(r0, rn), &o.rows(r0, rn))?;
                    ops::gated_add(dev, &h.rows(r0, rn), &o.rows(r0, rn), &mm[5])?;
                }
            }
        }
        // ---- single blocks: one modulation (shift, scale, gate) each
        {
            let w1 = 3 * d + mlp;
            let p = Tensor::new(dev, DType::BF16, &[s, w1])?;
            let c = Tensor::new(dev, DType::BF16, &[s, d + mlp])?;
            for b in &self.singles {
                let ms = self.modulate(&b.modu, &sv, 3)?;
                let ms: Vec<Tensor> = (0..3).map(|k| part(&ms, k)).collect();
                ops::norm_mod(dev, &h, ModNorm::Layer, EPS, s, (&ms[1], &ms[0]), (&ms[1], &ms[0]), &n)?;
                b.lin1.forward(dev, &n, &p)?;
                ops::qk_norm_rope(dev, p.ptr, w1, 0, d, s, nh, nh, Some(&b.qn), Some(&b.kn), EPS, QkNorm::Hf, Rope::Pairs32, Some(&run.rope))?;
                let view = |off: usize| AttnView { ptr: p.ptr + (off * 2) as u64, tok_stride: w1, head_stride: HD, len: s };
                ops::attention(dev, view(0), view(d), view(2 * d), AttnView { ptr: c.ptr, tok_stride: d + mlp, head_stride: HD, len: s }, nh, nh, HD, false, None)?;
                ops::gelu_strided(dev, p.ptr, w1, 3 * d, c.ptr + (d * 2) as u64, d + mlp, s, mlp)?;
                b.lin2.forward(dev, &c, &o)?;
                ops::gated_add(dev, &h, &o, &ms[2])?;
            }
        }
        // ---- output: adaLN_modulation(silu(vec)) = (shift, scale)
        let fin = self.final_mod.apply(dev, &sv, Act::None)?;
        let fin = model::split_row(dev, &fin, 2)?;
        let xo = h.rows(t, ni);
        let y = n.rows(0, ni);
        ops::norm_mod(dev, &xo, ModNorm::Layer, EPS, ni, (&fin[1], &fin[0]), (&fin[1], &fin[0]), &y)?;
        ops::gemm_bf16(dev, &y, &self.final_linear, self.final_b.as_ref(), Act::None, Epi::Store, out)?;
        Ok(())
    }
}
