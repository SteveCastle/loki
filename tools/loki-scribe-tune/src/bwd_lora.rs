//! P3b: the trained LoRA (flat f32 `LoraSet`, port of loki-tune's) and the LoRA part of a LoRA'd linear's backward.
//!
//! Targets: the plan's attention-only recipe in GGUF names, `attn_q/k/v/output` on the full-attention layers and
//! `attn_qkv_gate / ssm_beta_alpha / ssm_out` on the DeltaNet layers (130 tensors on Qwen4-35B-A3B), or any subset
//! (e.g. the targets of a reference LoRA file).
//!
//! Parameters live in one flat f32 buffer on the GPU with the gradients and both Adam moments beside it (one optimizer
//! kernel over everything). Per target: A [r, K] then B [N, r] (the file layout). The forward uses loki-scribe's own
//! LoRA path: `install` puts a `LoraW` on each target `Linear` whose bf16 tensors are this set's `a` / `b` copies
//! (A, and B pre-scaled by alpha / r), refreshed in place by `cast` after every optimizer step, so `Fwd` (P2) runs the
//! current weights with no reload. The backward additionally uses A^T [K, r] and (s B)^T [r, N].
//!
//! LoRA'd linear y = W x + s B (A x), s = alpha / r, forward t = bf16(x A^T) [M, r], y += t (s B)^T. Backward with
//! dy (bf16 [M, N]) and the linear's bf16 input x [M, K] (`lora_bwd`):
//!   gB += s dy^T t       dt = bf16(dy (s B))       gA += dt^T x       dx += dt A
//! (t is recomputed: one tiny GEMM, bitwise the forward's.) The frozen part of dx comes from `Bwd::dx_frozen`.
use crate::bwd_linear::{Bwd, MAX_LORA_RANK};
use crate::optim;
use crate::st;
use anyhow::{bail, ensure, Context, Result};
use loki_scribe::cuda::{Arg, Device};
use loki_scribe::gguf::Gguf;
use loki_scribe::lora::LoraW;
use loki_scribe::ops::{self, view, Epi};
use loki_scribe::quant::Linear;
use loki_scribe::qwen4::{Config, Mixer, Qwen4Model};
use loki_scribe::tensor::{DType, Tensor};
use std::collections::BTreeMap;
use std::path::Path;

/// One LoRA'd linear's parameters in the flat buffers (offsets in f32 elements).
#[derive(Clone, Debug)]
pub struct Target {
    pub layer: usize,
    /// GGUF weight name without `blk.{L}.` and `.weight`, e.g. `attn_qkv_gate`
    pub name: String,
    pub k: usize,
    /// the base weight's rows
    pub n: usize,
    pub off_a: usize,
    pub off_b: usize,
}

/// The bf16 copies the forward / backward GEMMs use.
pub struct Mat {
    /// A [r, K]
    pub a: Tensor,
    /// s B [n, r]
    pub b: Tensor,
    /// A^T [K, r]
    pub at: Tensor,
    /// (s B)^T [r, n]
    pub bt: Tensor,
}

pub struct LoraSet {
    pub rank: usize,
    pub alpha: f32,
    pub targets: Vec<Target>,
    pub n_params: usize,
    /// params, grads, Adam m, Adam v: f32 [n_params] each
    pub p: Tensor,
    pub g: Tensor,
    pub m: Tensor,
    pub v: Tensor,
    pub mats: Vec<Mat>,
}

/// splitmix64 (loki-tune's): the deterministic stream the LoRA init draws from.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in [0, 1)
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// The plan's targets (attention-only recipe) for the first `layers` layers: (layer, name).
pub fn default_targets(c: &Config, layers: usize) -> Vec<(usize, String)> {
    let mut v = Vec::new();
    for l in 0..layers.min(c.n_layer) {
        let names: &[&str] = if c.is_attn(l) { &["attn_q", "attn_k", "attn_v", "attn_output"] } else { &["attn_qkv_gate", "ssm_beta_alpha", "ssm_out"] };
        v.extend(names.iter().map(|n| (l, n.to_string())));
    }
    v
}

/// The target `Linear` of the model (`blk.{layer}.{name}`; only the mixer projections).
pub fn target_linear<'m>(m: &'m Qwen4Model, layer: usize, name: &str) -> Result<&'m Linear> {
    let lay = m.layers.get(layer).with_context(|| format!("LoRA target blk.{layer}.{name}: no such layer"))?;
    Ok(match (name, &lay.mixer) {
        ("attn_q", Mixer::Attn { q, .. }) => q,
        ("attn_k", Mixer::Attn { k, .. }) => k,
        ("attn_v", Mixer::Attn { v, .. }) => v,
        ("attn_output", Mixer::Attn { o, .. }) => o,
        ("attn_qkv_gate", Mixer::Gdn { qkvz, .. }) => qkvz,
        ("ssm_beta_alpha", Mixer::Gdn { ba, .. }) => ba,
        ("ssm_out", Mixer::Gdn { out, .. }) => out,
        _ => bail!("blk.{layer}.{name}: not a trainable LoRA target (attention: attn_q/k/v/output; DeltaNet: attn_qkv_gate, ssm_beta_alpha, ssm_out)"),
    })
}

fn layout(g: &Gguf, rank: usize, list: &[(usize, String)]) -> Result<(Vec<Target>, usize)> {
    let mut out = Vec::with_capacity(list.len());
    let mut off = 0usize;
    for (layer, name) in list {
        let t = g.tensor(&format!("blk.{layer}.{name}.weight")).with_context(|| format!("LoRA target blk.{layer}.{name}"))?;
        let (n, k) = t.rows_cols();
        ensure!(k % 8 == 0 && n % 8 == 0, "blk.{layer}.{name}: {n}x{k} (LoRA GEMMs need multiples of 8)");
        let off_a = off;
        off += rank * k;
        let off_b = off;
        off += n * rank;
        out.push(Target { layer: *layer, name: name.clone(), k, n, off_a, off_b });
    }
    Ok((out, off))
}

fn fptr(t: &Tensor, off: usize) -> u64 {
    t.ptr + (off * 4) as u64
}

/// out = bf16(src * s) as [R, C] or its transpose [C, R] (row stride ldo).
fn cast(dev: &Device, src: u64, out: &Tensor, r: usize, c: usize, s: f32, transpose: bool, ldo: usize) -> Result<()> {
    dev.launch_n("k_lora_cast", r * c, &[Arg::Ptr(src), Arg::Ptr(out.ptr), Arg::I32(r as i32), Arg::I32(c as i32), Arg::F32(s), Arg::I32(transpose as i32), Arg::I32(ldo as i32)])
}

/// C[P, Q] (f32 at `c`, row stride ldc) += alpha U^T V; U bf16 rows of stride ldu (first P columns), V likewise.
#[allow(clippy::too_many_arguments)]
pub fn gemm_tn(dev: &Device, u: u64, ldu: usize, v: u64, ldv: usize, c: u64, ldc: usize, m: usize, p: usize, q: usize, alpha: f32) -> Result<()> {
    let grid = (q.div_ceil(64) as u32, p.div_ceil(64) as u32, 1);
    dev.launch("k_lora_gemm_tn", grid, (128, 1, 1), 0, &[Arg::Ptr(u), Arg::I64(ldu as i64), Arg::Ptr(v), Arg::I64(ldv as i64), Arg::Ptr(c), Arg::I64(ldc as i64), Arg::I32(m as i32), Arg::I32(p as i32), Arg::I32(q as i32), Arg::F32(alpha)])
}

impl LoraSet {
    /// Fresh LoRA on `list`: A ~ U(-1/sqrt(K), 1/sqrt(K)) (PEFT's kaiming-uniform with a = sqrt(5)), B = 0, so
    /// training starts at the base model.
    pub fn new(dev: &Device, g: &Gguf, list: &[(usize, String)], rank: usize, alpha: f32, seed: u64) -> Result<LoraSet> {
        ensure!(rank >= 8 && rank % 8 == 0 && rank <= MAX_LORA_RANK, "LoRA rank must be a multiple of 8 between 8 and {MAX_LORA_RANK}");
        let (targets, n) = layout(g, rank, list)?;
        let mut host = vec![0f32; n];
        let mut rng = Rng::new(seed.wrapping_add(0x4c6f_5241));
        for t in &targets {
            let bound = 1.0 / (t.k as f64).sqrt();
            for x in &mut host[t.off_a..t.off_a + rank * t.k] {
                *x = ((rng.uniform() * 2.0 - 1.0) * bound) as f32;
            }
        }
        Self::from_host(dev, targets, rank, alpha, &host, None)
    }

    /// A LoRA file of the plan's format (any targets of `default_targets`' kinds, one rank, f32/bf16/f16) as the
    /// starting point (e.g. the reference's `lora_seed1_full.safetensors`).
    pub fn from_file(dev: &Device, g: &Gguf, path: &Path) -> Result<LoraSet> {
        let f = loki_scribe::lora::read(path)?;
        let rank = f.pairs[0].r;
        ensure!(f.pairs.iter().all(|p| p.r == rank), "{}: mixed ranks", path.display());
        ensure!(rank % 8 == 0 && rank <= MAX_LORA_RANK, "{}: rank {rank} (need a multiple of 8 <= {MAX_LORA_RANK})", path.display());
        let alpha = f.alpha.unwrap_or(rank as f32);
        let list: Vec<(usize, String)> = f.pairs.iter().map(|p| (p.layer, p.name.clone())).collect();
        let (targets, n) = layout(g, rank, &list)?;
        let mut host = vec![0f32; n];
        for (t, p) in targets.iter().zip(&f.pairs) {
            ensure!(p.k == t.k && p.n == t.n, "{}: blk.{}.{} is [{}x{}] x [{}x{}], the base weight is {}x{}", path.display(), t.layer, t.name, p.n, p.r, p.r, p.k, t.n, t.k);
            host[t.off_a..t.off_a + rank * t.k].copy_from_slice(&p.a);
            host[t.off_b..t.off_b + t.n * rank].copy_from_slice(&p.b);
        }
        Self::from_host(dev, targets, rank, alpha, &host, None)
    }

    fn from_host(dev: &Device, targets: Vec<Target>, rank: usize, alpha: f32, p: &[f32], mv: Option<(&[f32], &[f32])>) -> Result<LoraSet> {
        let n = p.len();
        let pt = Tensor::from_f32(dev, p, &[n])?;
        let g = Tensor::zeros(dev, DType::F32, &[n])?;
        let (m, v) = match mv {
            Some((m, v)) => (Tensor::from_f32(dev, m, &[n])?, Tensor::from_f32(dev, v, &[n])?),
            None => (Tensor::zeros(dev, DType::F32, &[n])?, Tensor::zeros(dev, DType::F32, &[n])?),
        };
        let mut mats = Vec::with_capacity(targets.len());
        for t in &targets {
            mats.push(Mat {
                a: Tensor::new(dev, DType::BF16, &[rank, t.k])?,
                b: Tensor::new(dev, DType::BF16, &[t.n, rank])?,
                at: Tensor::new(dev, DType::BF16, &[t.k, rank])?,
                bt: Tensor::new(dev, DType::BF16, &[rank, t.n])?,
            });
        }
        let set = LoraSet { rank, alpha, targets, n_params: n, p: pt, g, m, v, mats };
        set.cast(dev)?;
        Ok(set)
    }

    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    pub fn find(&self, layer: usize, name: &str) -> Option<usize> {
        self.targets.iter().position(|t| t.layer == layer && t.name == name)
    }

    /// (A, B) gradient addresses of target i.
    pub fn grad_ptrs(&self, i: usize) -> (u64, u64) {
        let t = &self.targets[i];
        (fptr(&self.g, t.off_a), fptr(&self.g, t.off_b))
    }

    /// Refresh the bf16 copies from the f32 parameters (after every optimizer step).
    pub fn cast(&self, dev: &Device) -> Result<()> {
        let (r, s) = (self.rank, self.scale());
        for (t, m) in self.targets.iter().zip(&self.mats) {
            cast(dev, fptr(&self.p, t.off_a), &m.a, r, t.k, 1.0, false, t.k)?;
            cast(dev, fptr(&self.p, t.off_a), &m.at, r, t.k, 1.0, true, r)?;
            cast(dev, fptr(&self.p, t.off_b), &m.b, t.n, r, s, false, r)?;
            cast(dev, fptr(&self.p, t.off_b), &m.bt, t.n, r, s, true, t.n)?;
        }
        Ok(())
    }

    /// Put this set on the model's target linears (loki-scribe's forward LoRA path, `LoraW` on `Linear::lora`), replacing
    /// whatever LoRA they had; every other trunk linear keeps its own. The forward then uses `a` and `b` (refreshed in place
    /// by `cast`). Also checks each target's shape against the loaded weights.
    pub fn install(&self, m: &Qwen4Model) -> Result<()> {
        for (t, mat) in self.targets.iter().zip(&self.mats) {
            let lin = target_linear(m, t.layer, &t.name)?;
            ensure!(lin.k == t.k && lin.n == t.n, "blk.{}.{}: loaded linear is {}x{}, the LoRA target {}x{}", t.layer, t.name, lin.n, lin.k, t.n, t.k);
            *lin.lora.borrow_mut() = Some(LoraW { a: mat.a.clone(), b: mat.b.clone(), r: self.rank });
        }
        Ok(())
    }

    /// Global L2 norm of the accumulated gradients.
    pub fn grad_norm(&self, dev: &Device) -> Result<f64> {
        Ok(optim::sumsq(dev, self.g.ptr, self.n_params)?.sqrt())
    }

    pub fn zero_grads(&self, dev: &Device) -> Result<()> {
        dev.memset_at(self.g.ptr, self.n_params * 4)
    }

    /// One AdamW step (b1 0.9, b2 0.999, eps 1e-8; `gscale` multiplies the gradients: accumulation average x
    /// clipping; `step` counts from 1), clears the gradients, recasts.
    pub fn step(&self, dev: &Device, lr: f32, wd: f32, step: usize, gscale: f32) -> Result<()> {
        optim::adamw(dev, self.p.ptr, self.g.ptr, self.m.ptr, self.v.ptr, self.n_params, lr, 0.9, 0.999, 1e-8, wd, step, gscale)?;
        self.cast(dev)
    }

    /// The parameters (or a buffer laid out like them, e.g. `g`) in the plan's LoRA file format: `blk.{L}.{name}.lora_a`
    /// [r, K], `.lora_b` [N, r] (f32 or bf16), metadata `lora_alpha`, `rank`, `loki` (+ `meta`).
    pub fn save(&self, dev: &Device, buf: &Tensor, bf16: bool, path: &Path, meta: &BTreeMap<String, String>) -> Result<()> {
        let p = buf.to_f32_vec(dev)?;
        ensure!(p.len() >= self.n_params, "save: buffer of {} values (want {})", p.len(), self.n_params);
        let r = self.rank;
        let mut out = st::Out::default();
        let enc = |v: &[f32]| -> (&'static str, Vec<u8>) {
            if bf16 {
                ("BF16", v.iter().flat_map(|x| half::bf16::from_f32(*x).to_bits().to_le_bytes()).collect())
            } else {
                ("F32", v.iter().flat_map(|x| x.to_le_bytes()).collect())
            }
        };
        for t in &self.targets {
            let (dt, a) = enc(&p[t.off_a..t.off_a + r * t.k]);
            out.add(&format!("blk.{}.{}.lora_a", t.layer, t.name), dt, &[r, t.k], a);
            let (dt, b) = enc(&p[t.off_b..t.off_b + t.n * r]);
            out.add(&format!("blk.{}.{}.lora_b", t.layer, t.name), dt, &[t.n, r], b);
        }
        let mut md = meta.clone();
        md.insert("lora_alpha".into(), format!("{}", self.alpha));
        md.insert("rank".into(), format!("{r}"));
        md.entry("loki".into()).or_insert_with(|| serde_json::json!({"tool": "loki-scribe-tune", "format": "gguf-layout lora"}).to_string());
        st::write(path, &out, &md)
    }

    /// Optimizer state (f32 params + Adam moments) for resuming; `load_state` reads it back onto a set with the same
    /// targets.
    pub fn save_state(&self, dev: &Device, path: &Path, meta: &BTreeMap<String, String>) -> Result<()> {
        let n = self.n_params;
        let mut out = st::Out::default();
        for (name, t) in [("params", &self.p), ("adam_m", &self.m), ("adam_v", &self.v)] {
            out.f32(name, &[n], &t.to_f32_vec(dev)?);
        }
        st::write(path, &out, meta)
    }

    pub fn load_state(dev: &Device, g: &Gguf, list: &[(usize, String)], rank: usize, alpha: f32, path: &Path) -> Result<LoraSet> {
        let (targets, n) = layout(g, rank, list)?;
        let (t, _) = st::read(path)?;
        let get = |k: &str| -> Result<Vec<f32>> { t.get(k).with_context(|| format!("{}: no {k}", path.display()))?.f32s() };
        let (p, m, v) = (get("params")?, get("adam_m")?, get("adam_v")?);
        ensure!(p.len() == n && m.len() == n && v.len() == n, "{}: {} parameters, these targets need {n}", path.display(), p.len());
        Self::from_host(dev, targets, rank, alpha, &p, Some((&m, &v)))
    }
}

impl Bwd {
    /// The LoRA part of target `ti`'s backward: x = the linear's bf16 input [m, K] (as the forward used it),
    /// dy = bf16 [m, N]. Accumulates gA, gB into `set.g` and adds the LoRA's input gradient to dx (f32 [m, K]).
    pub fn lora_bwd(&self, set: &LoraSet, ti: usize, x: &Tensor, dy: &Tensor, m: usize, dx: &Tensor) -> Result<()> {
        let dev = &*self.dev;
        let t = &set.targets[ti];
        let mat = &set.mats[ti];
        let r = set.rank;
        ensure!(m <= self.max_rows && x.dtype == DType::BF16 && dy.dtype == DType::BF16 && x.numel() >= m * t.k && dy.numel() >= m * t.n, "lora_bwd: shapes");
        let xv = view(x, DType::BF16, &[m, t.k]);
        let dyv = view(dy, DType::BF16, &[m, t.n]);
        let tt = view(&self.lt, DType::BF16, &[m, r]);
        let dt = view(&self.ldt, DType::BF16, &[m, r]);
        ops::gemm_bf16(dev, &xv, &mat.a, None, ops::Act::None, Epi::Store, &tt)?;
        let (ga, gb) = set.grad_ptrs(ti);
        gemm_tn(dev, dyv.ptr, t.n, tt.ptr, r, gb, r, m, t.n, r, set.scale())?;
        ops::gemm_bf16(dev, &dyv, &mat.bt, None, ops::Act::None, Epi::Store, &dt)?;
        gemm_tn(dev, dt.ptr, r, xv.ptr, t.k, ga, t.k, m, r, t.k, 1.0)?;
        let o = view(dx, DType::F32, &[m, t.k]);
        ops::gemm_bf16(dev, &dt, &mat.at, None, ops::Act::None, Epi::AddRes(&o), &o)
    }

    /// A (possibly LoRA'd) linear's whole input gradient: dx (=|+=) dy W, plus the LoRA part (and its weight
    /// gradients) when `lora` = Some((set, target index)). x is the linear's bf16 input (needed only with a LoRA).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bwd(&self, l: &Linear, lora: Option<(&LoraSet, usize)>, x: Option<&Tensor>, dy: &Tensor, m: usize, dx: &Tensor, acc: bool) -> Result<()> {
        self.dx_frozen(l, dy, m, dx, acc)?;
        if let Some((set, ti)) = lora {
            self.lora_bwd(set, ti, x.context("linear_bwd: a LoRA'd linear needs its input x")?, dy, m, dx)?;
        }
        Ok(())
    }
}
