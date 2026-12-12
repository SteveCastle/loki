//! Op checks for the sequence-mixer backward kernels (phase P3a): gated full attention (`bwd_attn`) and Gated
//! DeltaNet (`bwd_gdn`), on Qwen4's real head counts / head dims, against f64 CPU references; the references
//! themselves are validated by central differences of their f64 forwards, and the f64 forwards against
//! loki-scribe's forward kernels (so the gradients are of the function the training forward computes).
//!
//!   bwd_check_mix [all|attn|gdn|bench] [--lock]
//!
//! No model is loaded (random inputs with realistic scales); peak VRAM < 1.5 GB, so the GPU lock is only taken with
//! --lock. Exit code 1 if any check fails.
use anyhow::{ensure, Result};
use loki_scribe::cuda::{Arg, Device};
use loki_scribe::ops;
use loki_scribe::tensor::{bf16_bits, DType, Tensor};
use loki_scribe_tune::bwd_attn::{self, AttnBwd, AttnDims, AttnSaved};
use loki_scribe_tune::bwd_gdn::{GdnBwd, GdnDims, GdnSaved, GdnWeights};
use loki_scribe_tune::gpu::{self, GpuLock};
use std::time::Instant;

const LOCK: &str = r"D:\llm-training\gpu.lock";

// ------------------------------------------------------------------------------------------------ helpers
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn uni(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u = self.uni().max(1e-300);
        let v = self.uni();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
    fn vec(&mut self, n: usize, s: f64) -> Vec<f32> {
        (0..n).map(|_| (self.normal() * s) as f32).collect()
    }
}

fn up(dev: &Device, v: &[f32]) -> Result<Tensor> {
    Tensor::from_f32(dev, v, &[v.len()])
}
fn zeros(dev: &Device, n: usize) -> Result<Tensor> {
    Tensor::zeros(dev, DType::F32, &[n])
}
fn down(dev: &Device, t: &Tensor, n: usize) -> Result<Vec<f32>> {
    dev.dtoh_at::<f32>(t.ptr, n)
}
fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}
/// relative L2 error of a against the reference b
fn rel(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum::<f64>().max(1e-300);
    (num / den).sqrt()
}
/// relative L2 error with the denominator floored at `floor` (for references that are ~0, e.g. dq, dk at T = 1)
fn rel_floor(a: &[f32], b: &[f64], floor: f64) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum::<f64>();
    num.sqrt() / den.sqrt().max(floor)
}
fn norm64(b: &[f64]) -> f64 {
    b.iter().map(|y| y * y).sum::<f64>().sqrt()
}
fn rel64(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum::<f64>().max(1e-300);
    (num / den).sqrt()
}
fn sigm(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

struct Report {
    fails: usize,
    n: usize,
}
impl Report {
    fn check(&mut self, name: &str, err: f64, tol: f64) {
        self.n += 1;
        let ok = err <= tol && err.is_finite();
        if !ok {
            self.fails += 1;
        }
        println!("  {:<58} {:>10.3e}  (tol {:.0e})  {}", name, err, tol, if ok { "ok" } else { "FAIL" });
    }
}

/// map over 0..n on all cores
fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8).min(n.max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let slots = std::sync::Mutex::new(&mut out);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let v = f(i);
                slots.lock().unwrap()[i] = Some(v);
            });
        }
    });
    out.into_iter().map(|x| x.unwrap()).collect()
}

/// central-difference directional derivative of f along d
fn fd_dir(x: &[f64], d: &[f64], eps: f64, f: &dyn Fn(&[f64]) -> f64) -> f64 {
    let xp: Vec<f64> = x.iter().zip(d).map(|(a, b)| a + eps * b).collect();
    let xm: Vec<f64> = x.iter().zip(d).map(|(a, b)| a - eps * b).collect();
    (f(&xp) - f(&xm)) / (2.0 * eps)
}
/// central differences at a few coordinates; returns the relative L2 error of grad at those coordinates
fn fd_coords(x: &[f64], grad: &[f64], idx: &[usize], f: &dyn Fn(&[f64]) -> f64) -> f64 {
    let mut xs = x.to_vec();
    let mut num = Vec::new();
    let mut ana = Vec::new();
    for &i in idx {
        let e = 1e-5 * x[i].abs().max(1.0);
        xs[i] = x[i] + e;
        let a = f(&xs);
        xs[i] = x[i] - e;
        let b = f(&xs);
        xs[i] = x[i];
        num.push((a - b) / (2.0 * e));
        ana.push(grad[i]);
    }
    rel64(&ana, &num)
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn time_ms(dev: &Device, reps: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    f()?;
    dev.sync()?;
    let t0 = Instant::now();
    for _ in 0..reps {
        f()?;
    }
    dev.sync()?;
    Ok(t0.elapsed().as_secs_f64() * 1e3 / reps as f64)
}

/// a device array holding one device pointer (the forward kernels' per-sequence state / cache tables)
fn ptr_table(dev: &Device, p: u64) -> Result<Tensor> {
    let t = Tensor::new(dev, DType::U8, &[8])?;
    dev.htod_at(t.ptr, &p.to_le_bytes())?;
    Ok(t)
}

// ================================================================================================ attention refs
const HD: usize = 256;

/// rope table [t, 32, 2] (cos, sin) for text positions 0..t (all three M-RoPE sections = the position), as
/// loki-scribe's rope_row: base 1e7, 64 rope dims, f32 math
fn rope_table(t: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * 64];
    for p in 0..t {
        for f in 0..32 {
            let inv = 1e7f32.powf(-2.0 * f as f32 / 64.0);
            let a = p as f32 * inv;
            out[p * 64 + f * 2] = a.cos();
            out[p * 64 + f * 2 + 1] = a.sin();
        }
    }
    out
}

/// per-head RMSNorm (weight) + RoPE (pairs i, i+32, i < 32) of one 256-vector
fn norm_rope_fwd(x: &[f64], w: &[f32], rope: &[f32], eps: f64) -> Vec<f64> {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / 256.0 + eps).sqrt();
    let mut n: Vec<f64> = (0..256).map(|i| x[i] * r * w[i] as f64).collect();
    for i in 0..32 {
        let (c, s) = (rope[i * 2] as f64, rope[i * 2 + 1] as f64);
        let (a, b) = (n[i], n[i + 32]);
        n[i] = a * c - b * s;
        n[i + 32] = b * c + a * s;
    }
    n
}
fn norm_rope_bwd(x: &[f64], w: &[f32], rope: &[f32], eps: f64, g: &[f64]) -> Vec<f64> {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / 256.0 + eps).sqrt();
    let mut dn = g.to_vec();
    for i in 0..32 {
        let (c, s) = (rope[i * 2] as f64, rope[i * 2 + 1] as f64);
        let (ga, gb) = (g[i], g[i + 32]);
        dn[i] = ga * c + gb * s;
        dn[i + 32] = gb * c - ga * s;
    }
    let u: Vec<f64> = (0..256).map(|i| dn[i] * w[i] as f64).collect();
    let su: f64 = (0..256).map(|i| u[i] * x[i]).sum();
    (0..256).map(|i| r * u[i] - x[i] * r * r * r * su / 256.0).collect()
}

/// causal attention for q head h: q [t, hq, 256], k, v [t, hk, 256] -> o_h [t, 256], lse2_h [t] and, with dout
/// [t, hq, 256], dq_h [t, 256] and this head's contributions to dk, dv of its kv head [t, 256]
struct HeadOut {
    o: Vec<f64>,
    lse2: Vec<f64>,
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
}
fn attn_head(q: &[f64], k: &[f64], v: &[f64], dout: Option<&[f64]>, t: usize, hq: usize, hk: usize, h: usize) -> HeadOut {
    let kh = h / (hq / hk);
    let scale = 1.0 / 16.0;
    let qr = |i: usize| &q[(i * hq + h) * HD..(i * hq + h) * HD + HD];
    let kr = |j: usize| &k[(j * hk + kh) * HD..(j * hk + kh) * HD + HD];
    let vr = |j: usize| &v[(j * hk + kh) * HD..(j * hk + kh) * HD + HD];
    let mut out = HeadOut { o: vec![0.0; t * HD], lse2: vec![0.0; t], dq: vec![0.0; t * HD], dk: vec![0.0; t * HD], dv: vec![0.0; t * HD] };
    let mut p = vec![0f64; t];
    for i in 0..t {
        let qi = qr(i);
        let mut mx = f64::MIN;
        for j in 0..=i {
            p[j] = dot(qi, kr(j)) * scale;
            mx = mx.max(p[j]);
        }
        let mut sum = 0.0;
        for j in 0..=i {
            p[j] = (p[j] - mx).exp();
            sum += p[j];
        }
        out.lse2[i] = (mx + sum.ln()) * std::f64::consts::LOG2_E;
        let oi = &mut out.o[i * HD..i * HD + HD];
        for j in 0..=i {
            p[j] /= sum;
            let vj = vr(j);
            for d in 0..HD {
                oi[d] += p[j] * vj[d];
            }
        }
        if let Some(dout) = dout {
            let di = &dout[(i * hq + h) * HD..(i * hq + h) * HD + HD];
            let dsum = dot(di, &out.o[i * HD..i * HD + HD]);
            for j in 0..=i {
                let dp = dot(di, vr(j));
                let ds = p[j] * (dp - dsum) * scale;
                let kj = kr(j);
                for d in 0..HD {
                    out.dq[i * HD + d] += ds * kj[d];
                    out.dk[j * HD + d] += ds * qi[d];
                    out.dv[j * HD + d] += p[j] * di[d];
                }
            }
        }
    }
    out
}

struct AttnRefAll {
    o: Vec<f64>,    // [t, hq, 256]
    lse2: Vec<f64>, // [hq, t]
    dq: Vec<f64>,   // [t, hq, 256]
    dk: Vec<f64>,   // [t, hk, 256]
    dv: Vec<f64>,
}
/// the reference over the q heads in `heads` (dk / dv only complete for kv heads whose q heads are all included)
fn attn_ref(q: &[f64], k: &[f64], v: &[f64], dout: Option<&[f64]>, t: usize, hq: usize, hk: usize, heads: &[usize]) -> AttnRefAll {
    let res = par_map(heads.len(), |i| attn_head(q, k, v, dout, t, hq, hk, heads[i]));
    let mut a = AttnRefAll { o: vec![0.0; t * hq * HD], lse2: vec![0.0; hq * t], dq: vec![0.0; t * hq * HD], dk: vec![0.0; t * hk * HD], dv: vec![0.0; t * hk * HD] };
    for (&h, r) in heads.iter().zip(res) {
        let kh = h / (hq / hk);
        for i in 0..t {
            for d in 0..HD {
                a.o[(i * hq + h) * HD + d] = r.o[i * HD + d];
                a.dq[(i * hq + h) * HD + d] = r.dq[i * HD + d];
                a.dk[(i * hk + kh) * HD + d] += r.dk[i * HD + d];
                a.dv[(i * hk + kh) * HD + d] += r.dv[i * HD + d];
            }
            a.lse2[h * t + i] = r.lse2[i];
        }
    }
    a
}

/// gather the [t, heads(sel), 256] sub-array of x [t, nh, 256]
fn pick(x: &[f32], t: usize, nh: usize, sel: &[usize]) -> Vec<f32> {
    let mut o = Vec::with_capacity(t * sel.len() * HD);
    for i in 0..t {
        for &h in sel {
            o.extend_from_slice(&x[(i * nh + h) * HD..(i * nh + h) * HD + HD]);
        }
    }
    o
}
fn pick64(x: &[f64], t: usize, nh: usize, sel: &[usize]) -> Vec<f64> {
    let mut o = Vec::with_capacity(t * sel.len() * HD);
    for i in 0..t {
        for &h in sel {
            o.extend_from_slice(&x[(i * nh + h) * HD..(i * nh + h) * HD + HD]);
        }
    }
    o
}

/// The attention mixer's inputs (projection outputs) and frozen weights.
struct AttnCase {
    t: usize,
    qg: Vec<f32>,  // [t, hq*512]
    kin: Vec<f32>, // [t, hk*256]
    vin: Vec<f32>, // [t, hk*256]
    wq: Vec<f32>,
    wk: Vec<f32>,
    rope: Vec<f32>,
    dy: Vec<f32>, // [t, hq*256]
}
fn attn_case(t: usize, seed: u64) -> AttnCase {
    let d = AttnDims::qwen4();
    let mut r = Rng(seed);
    // norm weights ~1.6: scores q.k/16 with std ~2.5 (peaked, as trained models are)
    AttnCase {
        t,
        qg: r.vec(t * d.hq * 512, 1.0),
        kin: r.vec(t * d.hk * 256, 1.0),
        vin: r.vec(t * d.hk * 256, 1.0),
        wq: (0..256).map(|_| (1.6 + 0.3 * r.normal()) as f32).collect(),
        wk: (0..256).map(|_| (1.6 + 0.3 * r.normal()) as f32).collect(),
        rope: rope_table(t),
        dy: r.vec(t * d.hq * 256, 1.0),
    }
}

/// f64 forward of the attention mixer: (qg, kin, vin) -> y [t, hq*256] (no bf16 rounding anywhere)
fn attn_mixer_fwd64(c: &AttnCase, qg: &[f64], kin: &[f64], vin: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, AttnRefAll) {
    let d = AttnDims::qwen4();
    let (t, hq, hk) = (c.t, d.hq, d.hk);
    let mut q = vec![0f64; t * hq * HD];
    let mut k = vec![0f64; t * hk * HD];
    for i in 0..t {
        for h in 0..hq {
            let n = norm_rope_fwd(&qg[i * hq * 512 + h * 512..i * hq * 512 + h * 512 + 256], &c.wq, &c.rope[i * 64..i * 64 + 64], 1e-6);
            q[(i * hq + h) * HD..(i * hq + h) * HD + HD].copy_from_slice(&n);
        }
        for h in 0..hk {
            let n = norm_rope_fwd(&kin[(i * hk + h) * HD..(i * hk + h) * HD + HD], &c.wk, &c.rope[i * 64..i * 64 + 64], 1e-6);
            k[(i * hk + h) * HD..(i * hk + h) * HD + HD].copy_from_slice(&n);
        }
    }
    let all: Vec<usize> = (0..hq).collect();
    let a = attn_ref(&q, &k, vin, None, t, hq, hk, &all);
    let mut y = vec![0f64; t * hq * HD];
    for i in 0..t {
        for h in 0..hq {
            for e in 0..HD {
                y[(i * hq + h) * HD + e] = a.o[(i * hq + h) * HD + e] * sigm(qg[i * hq * 512 + h * 512 + 256 + e]);
            }
        }
    }
    (y, q, k, a)
}

/// f64 backward of the attention mixer: dy -> (dqg, dkin, dvin)
fn attn_mixer_bwd64(c: &AttnCase, qg: &[f64], kin: &[f64], vin: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let d = AttnDims::qwen4();
    let (t, hq, hk) = (c.t, d.hq, d.hk);
    let (_, q, k, a) = attn_mixer_fwd64(c, qg, kin, vin);
    let mut dqg = vec![0f64; t * hq * 512];
    let mut dout = vec![0f64; t * hq * HD];
    for i in 0..t {
        for h in 0..hq {
            for e in 0..HD {
                let gt = qg[i * hq * 512 + h * 512 + 256 + e];
                let s = sigm(gt);
                let dyv = c.dy[(i * hq + h) * HD + e] as f64;
                let o = a.o[(i * hq + h) * HD + e];
                dout[(i * hq + h) * HD + e] = dyv * s;
                dqg[i * hq * 512 + h * 512 + 256 + e] = dyv * o * s * (1.0 - s);
            }
        }
    }
    let all: Vec<usize> = (0..hq).collect();
    let g = attn_ref(&q, &k, vin, Some(&dout), t, hq, hk, &all);
    let mut dkin = vec![0f64; t * hk * HD];
    for i in 0..t {
        for h in 0..hq {
            let dx = norm_rope_bwd(&qg[i * hq * 512 + h * 512..i * hq * 512 + h * 512 + 256], &c.wq, &c.rope[i * 64..i * 64 + 64], 1e-6, &g.dq[(i * hq + h) * HD..(i * hq + h) * HD + HD]);
            dqg[i * hq * 512 + h * 512..i * hq * 512 + h * 512 + 256].copy_from_slice(&dx);
        }
        for h in 0..hk {
            let dx = norm_rope_bwd(&kin[(i * hk + h) * HD..(i * hk + h) * HD + HD], &c.wk, &c.rope[i * 64..i * 64 + 64], 1e-6, &g.dk[(i * hk + h) * HD..(i * hk + h) * HD + HD]);
            dkin[(i * hk + h) * HD..(i * hk + h) * HD + HD].copy_from_slice(&dx);
        }
    }
    (dqg, dkin, g.dv)
}

/// GPU buffers of one attention case after the forward (as P4 would have them)
struct AttnGpu {
    qg: Tensor,
    kin: Tensor,
    vin: Tensor,
    wq: Tensor,
    wk: Tensor,
    rope: Tensor,
    q: Tensor,
    kc: Tensor,
    vc: Tensor,
    o: Tensor,
    o_ref: Tensor,
    lse2: Tensor,
    dy: Tensor,
    _tabs: Vec<Tensor>,
}
fn attn_gpu_fwd(dev: &Device, c: &AttnCase) -> Result<AttnGpu> {
    let d = AttnDims::qwen4();
    let (t, hq, hk) = (c.t, d.hq, d.hk);
    let kc = Tensor::new(dev, DType::BF16, &[t * hk * HD])?;
    let vc = Tensor::new(dev, DType::BF16, &[t * hk * HD])?;
    let tk = ptr_table(dev, kc.ptr)?;
    let tv = ptr_table(dev, vc.ptr)?;
    let rseq = Tensor::from_buf(dev.upload(&vec![0i32; t])?, DType::I32, &[t]);
    let rpos = Tensor::from_buf(dev.upload(&(0..t as i32).collect::<Vec<_>>())?, DType::I32, &[t]);
    let g = AttnGpu {
        qg: up(dev, &c.qg)?,
        kin: up(dev, &c.kin)?,
        vin: up(dev, &c.vin)?,
        wq: up(dev, &c.wq)?,
        wk: up(dev, &c.wk)?,
        rope: up(dev, &c.rope)?,
        q: zeros(dev, t * hq * HD)?,
        kc,
        vc,
        o: zeros(dev, t * hq * HD)?,
        o_ref: zeros(dev, t * hq * HD)?,
        lse2: zeros(dev, hq * t)?,
        dy: up(dev, &c.dy)?,
        _tabs: vec![],
    };
    dev.launch_n(
        "k_qk_norm_rope",
        t * (hq + hk) * 32,
        &[Arg::Ptr(g.qg.ptr), Arg::Ptr(g.kin.ptr), Arg::Ptr(g.vin.ptr), Arg::Ptr(g.wq.ptr), Arg::Ptr(g.wk.ptr), Arg::Ptr(g.rope.ptr), Arg::Ptr(g.q.ptr), Arg::Ptr(tk.ptr), Arg::Ptr(tv.ptr), Arg::Ptr(rseq.ptr), Arg::Ptr(rpos.ptr), Arg::I32(t as i32), Arg::I32(hq as i32), Arg::I32(hk as i32), Arg::F32(d.eps)],
    )?;
    dev.launch("k_attn_prefill", (((t + 31) / 32) as u32, hq as u32, 1), (256, 1, 1), ops::ATTN_PREFILL_SMEM, &[Arg::Ptr(g.q.ptr), Arg::Ptr(g.kc.ptr), Arg::Ptr(g.vc.ptr), Arg::Ptr(g.o_ref.ptr), Arg::I32(t as i32), Arg::I32(0), Arg::I32(hq as i32), Arg::I32(hk as i32), Arg::F32(d.scale_log2())])?;
    bwd_attn::attn_fwd_lse(dev, &d, &g.q, &g.kc, &g.vc, &g.o, &g.lse2, t)?;
    dev.sync()?;
    Ok(AttnGpu { _tabs: vec![tk, tv, rseq, rpos], ..g })
}

fn check_attn(dev: &Device, rep: &mut Report) -> Result<()> {
    let d = AttnDims::qwen4();
    let (hq, hk) = (d.hq, d.hk);
    println!("== gated attention (16 q heads, 2 kv heads, head dim 256, causal)");

    // ---- f64 references vs central differences (validates the references)
    {
        let c = attn_case(5, 11);
        let x = f64s(&c.qg[0..256]);
        let g64 = f64s(&c.dy[0..256]);
        let f = |xx: &[f64]| dot(&norm_rope_fwd(xx, &c.wq, &c.rope[3 * 64..4 * 64], 1e-6), &g64);
        let grad = norm_rope_bwd(&x, &c.wq, &c.rope[3 * 64..4 * 64], 1e-6, &g64);
        let idx: Vec<usize> = (0..256).collect();
        rep.check("ref: q/k norm+rope bwd vs central differences", fd_coords(&x, &grad, &idx, &f), 1e-7);
        // the whole mixer (f64): directional derivative along random directions
        let c = attn_case(9, 12);
        let (qg, kin, vin) = (f64s(&c.qg), f64s(&c.kin), f64s(&c.vin));
        let (dqg, dkin, dvin) = attn_mixer_bwd64(&c, &qg, &kin, &vin);
        let mut r = Rng(13);
        let (n1, n2) = (qg.len(), kin.len());
        let x: Vec<f64> = qg.iter().chain(&kin).chain(&vin).copied().collect();
        let grad: Vec<f64> = dqg.iter().chain(&dkin).chain(&dvin).copied().collect();
        let dy64 = f64s(&c.dy);
        let f = |xx: &[f64]| dot(&attn_mixer_fwd64(&c, &xx[..n1], &xx[n1..n1 + n2], &xx[n1 + n2..]).0, &dy64);
        let mut worst = 0f64;
        for _ in 0..3 {
            let dir: Vec<f64> = (0..x.len()).map(|_| r.normal()).collect();
            let num = fd_dir(&x, &dir, 1e-5, &f);
            worst = worst.max((dot(&grad, &dir) - num).abs() / num.abs().max(1e-12));
        }
        rep.check("ref: attention mixer bwd, directional central diff", worst, 1e-6);
    }

    // ---- forward with LSE: bit-identical to k_attn_prefill; vs the f64 reference
    for &t in &[1usize, 17, 300, 2048] {
        let c = attn_case(t, 100 + t as u64);
        let g = attn_gpu_fwd(dev, &c)?;
        let (o, oref) = (down(dev, &g.o, t * hq * HD)?, down(dev, &g.o_ref, t * hq * HD)?);
        let maxd = o.iter().zip(&oref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        rep.check(&format!("fwd T={t}: k_attn_prefill_lse vs k_attn_prefill max|diff|"), maxd as f64, 0.0);
        if t <= 300 || t == 2048 {
            // f64 reference on the kernel's own inputs (f32 q, bf16 K/V); T=2048: q heads 0..7 (kv head 0)
            let heads: Vec<usize> = if t == 2048 { (0..8).collect() } else { (0..hq).collect() };
            let q = f64s(&down(dev, &g.q, t * hq * HD)?);
            let kc = f64s(&g.kc.to_f32_vec(dev)?);
            let vc = f64s(&g.vc.to_f32_vec(dev)?);
            let a = attn_ref(&q, &kc, &vc, None, t, hq, hk, &heads);
            let lse = down(dev, &g.lse2, hq * t)?;
            let sel_l: Vec<f32> = heads.iter().flat_map(|&h| lse[h * t..h * t + t].to_vec()).collect();
            let sel_lr: Vec<f64> = heads.iter().flat_map(|&h| a.lse2[h * t..h * t + t].to_vec()).collect();
            rep.check(&format!("fwd T={t}: out vs f64 ({} heads)", heads.len()), rel(&pick(&o, t, hq, &heads), &pick64(&a.o, t, hq, &heads)), 1e-5);
            rep.check(&format!("fwd T={t}: lse2 vs f64"), rel(&sel_l, &sel_lr), 1e-6);
            // the tensor-core variant
            let (otc, ltc) = (zeros(dev, t * hq * HD)?, zeros(dev, hq * t)?);
            bwd_attn::attn_fwd_lse_tc(dev, &d, &g.q, &g.kc, &g.vc, &otc, &ltc, t)?;
            let (o2, l2) = (down(dev, &otc, t * hq * HD)?, down(dev, &ltc, hq * t)?);
            rep.check(&format!("fwd T={t}: tensor-core variant out vs k_attn_prefill"), rel(&o2, &f64s(&o)), 5e-3);
            let sel_l2: Vec<f32> = heads.iter().flat_map(|&h| l2[h * t..h * t + t].to_vec()).collect();
            rep.check(&format!("fwd T={t}: tensor-core variant out vs f64"), rel(&pick(&o2, t, hq, &heads), &pick64(&a.o, t, hq, &heads)), 5e-3);
            // lse2 enters P = exp2(s - lse2): its absolute error (log2 units) is P's relative error / ln 2
            let maxabs = |a: &[f32], b: &[f64]| a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0f64, f64::max);
            rep.check(&format!("fwd T={t}: lse2 vs f64, max abs (log2 units)"), maxabs(&sel_l, &sel_lr), 1e-5);
            rep.check(&format!("fwd T={t}: tensor-core variant lse2 vs f64, max abs"), maxabs(&sel_l2, &sel_lr), 1e-4);
        }
    }

    // ---- backward of the attention core (dq, dk, dv) on the kernel's own inputs, vs f64
    for &t in &[1usize, 17, 64, 300, 2048] {
        let c = attn_case(t, 200 + t as u64);
        let g = attn_gpu_fwd(dev, &c)?;
        let bw = AttnBwd::new(dev, d, t)?;
        let mut r = Rng(300 + t as u64);
        let dout = r.vec(t * hq * HD, 1.0);
        // feed dO directly (gate bwd skipped): dob = bf16(dout), dsum = rowsum(dout * o) from the GPU's o
        let o = down(dev, &g.o, t * hq * HD)?;
        let mut dsum = vec![0f32; hq * t];
        for i in 0..t {
            for h in 0..hq {
                dsum[h * t + i] = (0..HD).map(|e| dout[(i * hq + h) * HD + e] as f64 * o[(i * hq + h) * HD + e] as f64).sum::<f64>() as f32;
            }
        }
        let q = down(dev, &g.q, t * hq * HD)?;
        let qb: Vec<u16> = q.iter().map(|x| bf16_bits(*x)).collect();
        let db: Vec<u16> = dout.iter().map(|x| bf16_bits(*x)).collect();
        dev.htod_at(bw.qb.ptr, bytemuck_u16(&qb))?;
        dev.htod_at(bw.dob.ptr, bytemuck_u16(&db))?;
        dev.htod_at(bw.dsum.ptr, bytemuck_f32(&dsum))?;
        let dv = zeros(dev, t * hk * HD)?;
        bw.core_bwd(dev, &g.kc, &g.vc, &g.lse2, t, &dv)?;
        let (gdq, gdk, gdv) = (down(dev, &bw.dq, t * hq * HD)?, down(dev, &bw.dk, t * hk * HD)?, down(dev, &dv, t * hk * HD)?);
        // determinism: run again, compare bitwise
        bw.core_bwd(dev, &g.kc, &g.vc, &g.lse2, t, &dv)?;
        let same = down(dev, &bw.dq, t * hq * HD)? == gdq && down(dev, &bw.dk, t * hk * HD)? == gdk && down(dev, &dv, t * hk * HD)? == gdv;
        let heads: Vec<usize> = if t == 2048 { (0..8).collect() } else { (0..hq).collect() };
        let kvs: Vec<usize> = if t == 2048 { vec![0] } else { (0..hk).collect() };
        let (q64, kc, vc) = (f64s(&q), f64s(&g.kc.to_f32_vec(dev)?), f64s(&g.vc.to_f32_vec(dev)?));
        let a = attn_ref(&q64, &kc, &vc, Some(&f64s(&dout)), t, hq, hk, &heads);
        let tag = if t == 2048 { " (kv head 0)" } else if t == 1 { " (exact 0: err / |dv|)" } else { "" };
        // T = 1: one key, softmax = 1, dq = dk = 0 exactly; measure against the scale of dv
        let floor = if t == 1 { norm64(&a.dv) } else { 0.0 };
        rep.check(&format!("bwd core T={t}: dq vs f64{tag}"), rel_floor(&pick(&gdq, t, hq, &heads), &pick64(&a.dq, t, hq, &heads), floor), 1.5e-2);
        rep.check(&format!("bwd core T={t}: dk vs f64{tag}"), rel_floor(&pick(&gdk, t, hk, &kvs), &pick64(&a.dk, t, hk, &kvs), floor), 1.5e-2);
        let tag = if t == 2048 { " (kv head 0)" } else { "" };
        rep.check(&format!("bwd core T={t}: dv vs f64{tag}"), rel(&pick(&gdv, t, hk, &kvs), &pick64(&a.dv, t, hk, &kvs)), 1.5e-2);
        rep.check(&format!("bwd core T={t}: rerun bitwise identical (1 = no)"), if same { 0.0 } else { 1.0 }, 0.0);
    }

    // ---- the whole mixer backward (gate, core, norm+rope) vs the f64 mixer backward
    for &t in &[1usize, 33, 300] {
        let c = attn_case(t, 400 + t as u64);
        let g = attn_gpu_fwd(dev, &c)?;
        let bw = AttnBwd::new(dev, d, t)?;
        let (dqg, dkin, dvin) = (zeros(dev, t * hq * 512)?, zeros(dev, t * hk * HD)?, zeros(dev, t * hk * HD)?);
        let s = AttnSaved { qg: &g.qg, k: &g.kin, q: &g.q, kc: &g.kc, vc: &g.vc, o: &g.o, lse2: &g.lse2, rope: &g.rope, wq: &g.wq, wk: &g.wk };
        bw.backward(dev, &s, &g.dy, t, &dqg, &dkin, &dvin)?;
        let (gq, gk, gv) = (down(dev, &dqg, t * hq * 512)?, down(dev, &dkin, t * hk * HD)?, down(dev, &dvin, t * hk * HD)?);
        let (rq, rk, rv) = attn_mixer_bwd64(&c, &f64s(&c.qg), &f64s(&c.kin), &f64s(&c.vin));
        // split dqg into the q half and the gate half
        let (mut gqa, mut gga, mut rqa, mut rga) = (vec![], vec![], vec![], vec![]);
        for i in 0..t * hq {
            gqa.extend_from_slice(&gq[i * 512..i * 512 + 256]);
            gga.extend_from_slice(&gq[i * 512 + 256..i * 512 + 512]);
            rqa.extend_from_slice(&rq[i * 512..i * 512 + 256]);
            rga.extend_from_slice(&rq[i * 512 + 256..i * 512 + 512]);
        }
        // tolerance: the GPU forward rounds K / V to bf16 (the f64 mixer does not), the backward uses bf16 operands
        let floor = if t == 1 { norm64(&rv) } else { 0.0 };
        let tag = if t == 1 { " (exact 0: err / |dv|)" } else { "" };
        rep.check(&format!("mixer bwd T={t}: d q-proj (q half) vs f64 mixer{tag}"), rel_floor(&gqa, &rqa, floor), 3e-2);
        rep.check(&format!("mixer bwd T={t}: d q-proj (gate half) vs f64 mixer"), rel(&gga, &rga), 1e-2);
        rep.check(&format!("mixer bwd T={t}: d k-proj vs f64 mixer{tag}"), rel_floor(&gk, &rk, floor), 3e-2);
        rep.check(&format!("mixer bwd T={t}: d v-proj vs f64 mixer"), rel(&gv, &rv), 3e-2);
        if t == 33 {
            // directional derivative of the f64 mixer forward vs <GPU grad, d>
            let (qg, kin, vin) = (f64s(&c.qg), f64s(&c.kin), f64s(&c.vin));
            let (n1, n2) = (qg.len(), kin.len());
            let x: Vec<f64> = qg.iter().chain(&kin).chain(&vin).copied().collect();
            let grad: Vec<f64> = gq.iter().chain(&gk).chain(&gv).map(|&v| v as f64).collect();
            let dy64 = f64s(&c.dy);
            let f = |xx: &[f64]| dot(&attn_mixer_fwd64(&c, &xx[..n1], &xx[n1..n1 + n2], &xx[n1 + n2..]).0, &dy64);
            // along the GPU gradient itself (a random direction's projection is too noisy a yardstick)
            let num = fd_dir(&x, &grad, 1e-4 / norm64(&grad).max(1e-12) * (x.len() as f64).sqrt(), &f);
            let ana = dot(&grad, &grad);
            rep.check("mixer bwd T=33: |g|^2 vs central diff of f64 fwd along g", (ana - num).abs() / num.abs(), 2e-2);
        }
    }
    Ok(())
}

fn bytemuck_u16(v: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
}
fn bytemuck_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

// ================================================================================================ DeltaNet refs
const DK: usize = 128;

struct GdnCase {
    dims: GdnDims,
    t: usize,
    qkvz: Vec<f32>, // [t, ld]
    ba: Vec<f32>,   // [t, 2hv]
    conv: Vec<f32>, // [cc, 4]
    dt: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    dy: Vec<f32>, // [t, d_inner]
}
fn gdn_case(dims: GdnDims, t: usize, seed: u64) -> GdnCase {
    let mut r = Rng(seed);
    let (cc, ld, hv) = (dims.conv_ch(), dims.ld_qkvz(), dims.hv);
    GdnCase {
        dims,
        t,
        qkvz: r.vec(t * ld, 1.0),
        ba: r.vec(t * 2 * hv, 1.0),
        conv: r.vec(cc * 4, 0.5),
        dt: r.vec(hv, 1.0),
        // A = -exp(A_log), A_log ~ N(0, 0.5): decays g in about [-6, 0]
        a: (0..hv).map(|_| -((0.5 * r.normal()).exp()) as f32).collect(),
        norm: (0..128).map(|_| (1.0 + 0.2 * r.normal()) as f32).collect(),
        dy: r.vec(t * dims.d_inner(), 1.0),
    }
}

/// conv + SiLU (f64): x [t, ldx] cols 0..cc -> (pre, out) [t, cc]
fn conv_fwd(x: &[f64], ldx: usize, w: &[f32], t: usize, cc: usize) -> (Vec<f64>, Vec<f64>) {
    let mut pre = vec![0f64; t * cc];
    let mut out = vec![0f64; t * cc];
    for i in 0..t {
        for c in 0..cc {
            let mut p = 0.0;
            for k in 0..4 {
                let tt = i as isize - 3 + k as isize;
                if tt >= 0 {
                    p += w[c * 4 + k] as f64 * x[tt as usize * ldx + c];
                }
            }
            pre[i * cc + c] = p;
            out[i * cc + c] = p * sigm(p);
        }
    }
    (pre, out)
}
fn conv_bwd(pre: &[f64], w: &[f32], dout: &[f64], t: usize, cc: usize) -> Vec<f64> {
    let dpre: Vec<f64> = pre.iter().zip(dout).map(|(&p, &d)| {
        let s = sigm(p);
        d * s * (1.0 + p * (1.0 - s))
    }).collect();
    let mut dx = vec![0f64; t * cc];
    for i in 0..t {
        for c in 0..cc {
            let mut s = 0.0;
            for k in 0..4 {
                let tt = i + 3 - k;
                if tt < t {
                    s += w[c * 4 + k] as f64 * dpre[tt * cc + c];
                }
            }
            dx[i * cc + c] = s;
        }
    }
    dx
}
/// in-place L2 norm of the first `heads` 128-heads of each row (row stride ld)
fn l2_fwd(u: &mut [f64], ld: usize, t: usize, heads: usize, eps: f64) {
    for i in 0..t {
        for h in 0..heads {
            let s = &mut u[i * ld + h * DK..i * ld + h * DK + DK];
            let n = (s.iter().map(|v| v * v).sum::<f64>() + eps).sqrt();
            s.iter_mut().for_each(|v| *v /= n);
        }
    }
}
fn l2_bwd(u: &[f64], dy: &mut [f64], ld: usize, t: usize, heads: usize, eps: f64) {
    for i in 0..t {
        for h in 0..heads {
            let o = i * ld + h * DK;
            let n = (u[o..o + DK].iter().map(|v| v * v).sum::<f64>() + eps).sqrt();
            let yd: f64 = (0..DK).map(|e| u[o + e] / n * dy[o + e]).sum();
            for e in 0..DK {
                dy[o + e] = (dy[o + e] - u[o + e] / n * yd) / n;
            }
        }
    }
}
/// gates (f64): ba [t, 2hv] -> (g, beta) [t, hv]
fn gates_fwd(ba: &[f64], dt: &[f32], a: &[f32], t: usize, hv: usize) -> (Vec<f64>, Vec<f64>) {
    let mut g = vec![0f64; t * hv];
    let mut b = vec![0f64; t * hv];
    for i in 0..t {
        for h in 0..hv {
            b[i * hv + h] = sigm(ba[i * 2 * hv + h]);
            g[i * hv + h] = softplus(ba[i * 2 * hv + hv + h] + dt[h] as f64) * a[h] as f64;
        }
    }
    (g, b)
}
fn gates_bwd(ba: &[f64], dt: &[f32], a: &[f32], dg: &[f64], db: &[f64], t: usize, hv: usize) -> Vec<f64> {
    let mut d = vec![0f64; t * 2 * hv];
    for i in 0..t {
        for h in 0..hv {
            let s = sigm(ba[i * 2 * hv + h]);
            d[i * 2 * hv + h] = db[i * hv + h] * s * (1.0 - s);
            d[i * 2 * hv + hv + h] = dg[i * hv + h] * a[h] as f64 * sigm(ba[i * 2 * hv + hv + h] + dt[h] as f64);
        }
    }
    d
}

/// the recurrence of one v-head (f64). cv [t, cc] (q at 0, k at nk*128, v at 2*nk*128), g, beta [t, hv].
/// Returns o_h [t, 128] and, with dout, (dq_h, dk_h, dv_h [t, 128], dg_h, dbeta_h [t]).
struct RecOut {
    o: Vec<f64>,
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
    dg: Vec<f64>,
    db: Vec<f64>,
}
fn rec_head(cv: &[f64], g: &[f64], beta: &[f64], dout: Option<&[f64]>, t: usize, dims: GdnDims, h: usize) -> RecOut {
    let (cc, hv, nk) = (dims.conv_ch(), dims.hv, dims.nk);
    let kh = h % nk;
    let scale = 1.0 / (DK as f64).sqrt();
    let q = |i: usize| &cv[i * cc + kh * DK..i * cc + kh * DK + DK];
    let k = |i: usize| &cv[i * cc + nk * DK + kh * DK..i * cc + nk * DK + kh * DK + DK];
    let v = |i: usize| &cv[i * cc + 2 * nk * DK + h * DK..i * cc + 2 * nk * DK + h * DK + DK];
    let ss = DK * DK;
    // states S_0 .. S_t (S[i*128 + j]); kv_t, delta_t
    let mut st = vec![0f64; (t + 1) * ss];
    let mut kvs = vec![0f64; t * DK];
    let mut des = vec![0f64; t * DK];
    let mut o = vec![0f64; t * DK];
    for i in 0..t {
        let a = g[i * hv + h].exp();
        let b = beta[i * hv + h];
        let (prev, next) = st.split_at_mut((i + 1) * ss);
        let s0 = &prev[i * ss..];
        let s1 = &mut next[..ss];
        let (ki, qi, vi) = (k(i), q(i), v(i));
        for j in 0..DK {
            let kv: f64 = (0..DK).map(|r| s0[r * DK + j] * ki[r]).sum();
            let de = (vi[j] - a * kv) * b;
            kvs[i * DK + j] = kv;
            des[i * DK + j] = de;
            for r in 0..DK {
                s1[r * DK + j] = a * s0[r * DK + j] + ki[r] * de;
            }
            o[i * DK + j] = scale * (0..DK).map(|r| s1[r * DK + j] * qi[r]).sum::<f64>();
        }
    }
    let mut out = RecOut { o, dq: vec![0.0; t * DK], dk: vec![0.0; t * DK], dv: vec![0.0; t * DK], dg: vec![0.0; t], db: vec![0.0; t] };
    let Some(dout) = dout else { return out };
    let mut ds = vec![0f64; ss];
    for i in (0..t).rev() {
        let a = g[i * hv + h].exp();
        let b = beta[i * hv + h];
        let (ki, qi, vi) = (k(i), q(i), v(i));
        let doi = &dout[i * hv * DK + h * DK..i * hv * DK + h * DK + DK];
        let s0 = &st[i * ss..(i + 1) * ss];
        let s1 = &st[(i + 1) * ss..(i + 2) * ss];
        for r in 0..DK {
            for j in 0..DK {
                ds[r * DK + j] += scale * qi[r] * doi[j];
            }
            out.dq[i * DK + r] = scale * (0..DK).map(|j| s1[r * DK + j] * doi[j]).sum::<f64>();
        }
        let mut da = 0.0;
        let mut dkv = vec![0f64; DK];
        for j in 0..DK {
            let dd: f64 = (0..DK).map(|r| ds[r * DK + j] * ki[r]).sum();
            out.dv[i * DK + j] = b * dd;
            out.db[i] += dd * (vi[j] - a * kvs[i * DK + j]);
            dkv[j] = -a * b * dd;
            da -= b * dd * kvs[i * DK + j];
        }
        for r in 0..DK {
            let mut s = 0.0;
            for j in 0..DK {
                s += ds[r * DK + j] * des[i * DK + j] + s0[r * DK + j] * dkv[j];
                da += ds[r * DK + j] * s0[r * DK + j];
            }
            out.dk[i * DK + r] = s;
        }
        for r in 0..DK {
            for j in 0..DK {
                ds[r * DK + j] = a * ds[r * DK + j] + ki[r] * dkv[j];
            }
        }
        out.dg[i] = a * da;
    }
    out
}

struct RecAll {
    o: Vec<f64>,   // [t, hv*128]
    dcv: Vec<f64>, // [t, cc]
    dg: Vec<f64>,  // [t, hv]
    db: Vec<f64>,
}
fn rec_ref(cv: &[f64], g: &[f64], beta: &[f64], dout: Option<&[f64]>, t: usize, dims: GdnDims, heads: &[usize]) -> RecAll {
    let (cc, hv, nk) = (dims.conv_ch(), dims.hv, dims.nk);
    let res = par_map(heads.len(), |i| rec_head(cv, g, beta, dout, t, dims, heads[i]));
    let mut a = RecAll { o: vec![0.0; t * hv * DK], dcv: vec![0.0; t * cc], dg: vec![0.0; t * hv], db: vec![0.0; t * hv] };
    for (&h, r) in heads.iter().zip(res) {
        let kh = h % nk;
        for i in 0..t {
            for e in 0..DK {
                a.o[i * hv * DK + h * DK + e] = r.o[i * DK + e];
                a.dcv[i * cc + kh * DK + e] += r.dq[i * DK + e];
                a.dcv[i * cc + nk * DK + kh * DK + e] += r.dk[i * DK + e];
                a.dcv[i * cc + 2 * nk * DK + h * DK + e] = r.dv[i * DK + e];
            }
            a.dg[i * hv + h] = r.dg[i];
            a.db[i * hv + h] = r.db[i];
        }
    }
    a
}

/// gated RMSNorm with sigmoid (f64): o [t, hv*128], z (row stride ldz) -> y
fn gnorm_fwd(o: &[f64], z: &[f64], ldz: usize, w: &[f32], t: usize, hv: usize, eps: f64) -> Vec<f64> {
    let mut y = vec![0f64; t * hv * DK];
    for i in 0..t {
        for h in 0..hv {
            let ob = i * hv * DK + h * DK;
            let r = 1.0 / (o[ob..ob + DK].iter().map(|v| v * v).sum::<f64>() / DK as f64 + eps).sqrt();
            for e in 0..DK {
                y[ob + e] = o[ob + e] * r * w[e] as f64 * sigm(z[i * ldz + h * DK + e]);
            }
        }
    }
    y
}
/// -> (do [t, hv*128], dz [t, hv*128])
fn gnorm_bwd(o: &[f64], z: &[f64], ldz: usize, w: &[f32], dy: &[f64], t: usize, hv: usize, eps: f64) -> (Vec<f64>, Vec<f64>) {
    let mut dob = vec![0f64; t * hv * DK];
    let mut dz = vec![0f64; t * hv * DK];
    for i in 0..t {
        for h in 0..hv {
            let ob = i * hv * DK + h * DK;
            let r = 1.0 / (o[ob..ob + DK].iter().map(|v| v * v).sum::<f64>() / DK as f64 + eps).sqrt();
            let mut u = [0f64; DK];
            let mut su = 0.0;
            for e in 0..DK {
                let s = sigm(z[i * ldz + h * DK + e]);
                dz[ob + e] = dy[ob + e] * o[ob + e] * r * w[e] as f64 * s * (1.0 - s);
                u[e] = dy[ob + e] * w[e] as f64 * s;
                su += u[e] * o[ob + e];
            }
            for e in 0..DK {
                dob[ob + e] = r * u[e] - o[ob + e] * r * r * r * su / DK as f64;
            }
        }
    }
    (dob, dz)
}

/// f64 forward of the whole DeltaNet mixer: (qkvz, ba) -> (y, cv (post L2), o, g, beta)
fn gdn_mixer_fwd64(c: &GdnCase, qkvz: &[f64], ba: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let d = c.dims;
    let (t, cc, ld, hv) = (c.t, d.conv_ch(), d.ld_qkvz(), d.hv);
    let (_, mut cv) = conv_fwd(qkvz, ld, &c.conv, t, cc);
    l2_fwd(&mut cv, cc, t, 2 * d.nk, d.eps as f64);
    let (g, b) = gates_fwd(ba, &c.dt, &c.a, t, hv);
    let all: Vec<usize> = (0..hv).collect();
    let r = rec_ref(&cv, &g, &b, None, t, d, &all);
    let y = gnorm_fwd(&r.o, &qkvz[cc..], ld, &c.norm, t, hv, d.eps as f64);
    (y, cv, r.o, g, b)
}
/// f64 backward of the whole mixer: dy -> (dqkvz [t, ld], dba [t, 2hv])
fn gdn_mixer_bwd64(c: &GdnCase, qkvz: &[f64], ba: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let d = c.dims;
    let (t, cc, ld, hv) = (c.t, d.conv_ch(), d.ld_qkvz(), d.hv);
    let (pre, u) = conv_fwd(qkvz, ld, &c.conv, t, cc);
    let mut cv = u.clone();
    l2_fwd(&mut cv, cc, t, 2 * d.nk, d.eps as f64);
    let (g, b) = gates_fwd(ba, &c.dt, &c.a, t, hv);
    let all: Vec<usize> = (0..hv).collect();
    let o = rec_ref(&cv, &g, &b, None, t, d, &all).o;
    let (dob, dz) = gnorm_bwd(&o, &qkvz[cc..], ld, &c.norm, &f64s(&c.dy), t, hv, d.eps as f64);
    let r = rec_ref(&cv, &g, &b, Some(&dob), t, d, &all);
    let dba = gates_bwd(ba, &c.dt, &c.a, &r.dg, &r.db, t, hv);
    let mut dcv = r.dcv;
    l2_bwd(&u, &mut dcv, cc, t, 2 * d.nk, d.eps as f64);
    let dx = conv_bwd(&pre, &c.conv, &dcv, t, cc);
    let mut dqkvz = vec![0f64; t * ld];
    for i in 0..t {
        dqkvz[i * ld..i * ld + cc].copy_from_slice(&dx[i * cc..i * cc + cc]);
        dqkvz[i * ld + cc..i * ld + ld].copy_from_slice(&dz[i * hv * DK..i * hv * DK + hv * DK]);
    }
    (dqkvz, dba)
}

/// GPU forward of one DeltaNet case with loki-scribe's kernels, keeping what the backward needs
struct GdnGpu {
    qkvz: Tensor,
    ba: Tensor,
    conv: Tensor,
    dt: Tensor,
    a: Tensor,
    norm: Tensor,
    cv: Tensor,
    g: Tensor,
    beta: Tensor,
    o: Tensor,
    y: Tensor,
    dy: Tensor,
}
fn gdn_gpu_fwd(dev: &Device, c: &GdnCase) -> Result<GdnGpu> {
    let d = c.dims;
    let (t, cc, ld, hv) = (c.t, d.conv_ch(), d.ld_qkvz(), d.hv);
    let g = GdnGpu {
        qkvz: up(dev, &c.qkvz)?,
        ba: up(dev, &c.ba)?,
        conv: up(dev, &c.conv)?,
        dt: up(dev, &c.dt)?,
        a: up(dev, &c.a)?,
        norm: up(dev, &c.norm)?,
        cv: zeros(dev, t * cc)?,
        g: zeros(dev, t * hv)?,
        beta: zeros(dev, t * hv)?,
        o: zeros(dev, t * hv * DK)?,
        y: zeros(dev, t * hv * DK)?,
        dy: up(dev, &c.dy)?,
    };
    let conv_st = zeros(dev, 3 * cc)?;
    let ssm_st = zeros(dev, hv * DK * DK)?;
    let tc = ptr_table(dev, conv_st.ptr)?;
    let ts = ptr_table(dev, ssm_st.ptr)?;
    dev.launch_n("k_split_ba", t * hv, &[Arg::Ptr(g.ba.ptr), Arg::Ptr(g.beta.ptr), Arg::Ptr(g.g.ptr), Arg::I32(t as i32), Arg::I32(hv as i32)])?;
    dev.launch_n("k_conv_silu", cc, &[Arg::Ptr(g.qkvz.ptr), Arg::I32(ld as i32), Arg::Ptr(g.conv.ptr), Arg::Ptr(tc.ptr), Arg::Ptr(g.cv.ptr), Arg::I32(1), Arg::I32(t as i32), Arg::I32(cc as i32), Arg::Ptr(0), Arg::I64(0)])?;
    dev.launch_n("k_l2norm_heads", t * 2 * d.nk * 32, &[Arg::Ptr(g.cv.ptr), Arg::I32(cc as i32), Arg::I32(t as i32), Arg::I32((2 * d.nk) as i32), Arg::F32(d.eps)])?;
    dev.launch_n("k_gdn_gates", t * hv, &[Arg::Ptr(g.g.ptr), Arg::Ptr(g.beta.ptr), Arg::Ptr(g.dt.ptr), Arg::Ptr(g.a.ptr), Arg::I32(t as i32), Arg::I32(hv as i32)])?;
    dev.launch("k_gdn", (hv as u32, 1, 1), (128, 1, 1), 0, &[Arg::Ptr(g.cv.ptr), Arg::I32(cc as i32), Arg::Ptr(g.g.ptr), Arg::Ptr(g.beta.ptr), Arg::Ptr(ts.ptr), Arg::Ptr(g.o.ptr), Arg::I32(t as i32), Arg::I32(hv as i32), Arg::I32(d.nk as i32), Arg::F32(1.0 / (DK as f32).sqrt()), Arg::Ptr(0), Arg::I64(0)])?;
    dev.launch_n("k_gated_rmsnorm_sig", t * hv * 32, &[Arg::Ptr(g.o.ptr), Arg::Ptr(g.qkvz.ptr + (cc * 4) as u64), Arg::I32(ld as i32), Arg::Ptr(g.norm.ptr), Arg::Ptr(g.y.ptr), Arg::I32(t as i32), Arg::I32(hv as i32), Arg::F32(d.eps)])?;
    dev.sync()?;
    Ok(g)
}
fn gdn_weights(g: &GdnGpu) -> GdnWeights<'_> {
    GdnWeights { conv: &g.conv, dt_bias: &g.dt, a: &g.a, norm: &g.norm }
}
fn gdn_saved(g: &GdnGpu) -> GdnSaved<'_> {
    GdnSaved { qkvz: &g.qkvz, ba: &g.ba, cv: &g.cv, g: &g.g, beta: &g.beta, o: &g.o }
}

/// a random recurrence input: cv with unit-norm q, k heads, v ~ N(0,1); g = softplus(N + dt) * A in about [-6, 0];
/// beta = sigmoid(N); dout ~ N(0,1)
fn rec_inputs(dims: GdnDims, t: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut r = Rng(seed);
    let (cc, hv) = (dims.conv_ch(), dims.hv);
    let mut cv = r.vec(t * cc, 1.0);
    for i in 0..t {
        for h in 0..2 * dims.nk {
            let s = &mut cv[i * cc + h * DK..i * cc + h * DK + DK];
            let n = s.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt() as f32;
            s.iter_mut().for_each(|v| *v /= n);
        }
    }
    let a: Vec<f64> = (0..hv).map(|_| -((0.5 * r.normal()).exp())).collect();
    let g: Vec<f32> = (0..t * hv).map(|i| (softplus(r.normal() + 0.5) * a[i % hv]) as f32).collect();
    let beta: Vec<f32> = (0..t * hv).map(|_| sigm(r.normal()) as f32).collect();
    let dout = r.vec(t * hv * DK, 1.0);
    (cv, g, beta, dout)
}

fn check_gdn(dev: &Device, rep: &mut Report) -> Result<()> {
    let dq = GdnDims::qwen4();
    println!("== Gated DeltaNet (32 v-heads, 16 k-heads, head dim 128; checkpoint chunk {} tokens)", loki_scribe_tune::bwd_gdn::CH);

    // ---- f64 references vs central differences (small head counts, full head dim)
    {
        let ds = GdnDims { hv: 2, nk: 1, eps: 1e-6 };
        let t = 6;
        let (cv, g, beta, dout) = rec_inputs(ds, t, 21);
        let (cv, g, beta, dout) = (f64s(&cv), f64s(&g), f64s(&beta), f64s(&dout));
        let all = [0usize, 1];
        let r = rec_ref(&cv, &g, &beta, Some(&dout), t, ds, &all);
        let n1 = cv.len();
        let n2 = g.len();
        let x: Vec<f64> = cv.iter().chain(&g).chain(&beta).copied().collect();
        let grad: Vec<f64> = r.dcv.iter().chain(&r.dg).chain(&r.db).copied().collect();
        let f = |xx: &[f64]| dot(&rec_ref(&xx[..n1], &xx[n1..n1 + n2], &xx[n1 + n2..], None, t, ds, &all).o, &dout);
        let mut rr = Rng(22);
        let idx: Vec<usize> = (0..60).map(|_| (rr.next() as usize) % n1).chain(n1..x.len()).collect();
        rep.check("ref: recurrence bwd (q,k,v,g,beta) vs central differences", fd_coords(&x, &grad, &idx, &f), 1e-6);

        let c = gdn_case(ds, 7, 23);
        let (cc, ld, hv) = (ds.conv_ch(), ds.ld_qkvz(), ds.hv);
        let x = f64s(&c.qkvz);
        let (pre, u) = conv_fwd(&x, ld, &c.conv, c.t, cc);
        let dcv0 = f64s(&Rng(24).vec(c.t * cc, 1.0));
        let mut dcv = dcv0.clone();
        l2_bwd(&u, &mut dcv, cc, c.t, 2 * ds.nk, 1e-6);
        let dx = conv_bwd(&pre, &c.conv, &dcv, c.t, cc);
        let mut grad = vec![0f64; x.len()];
        for i in 0..c.t {
            grad[i * ld..i * ld + cc].copy_from_slice(&dx[i * cc..i * cc + cc]);
        }
        let f = |xx: &[f64]| {
            let (_, mut u) = conv_fwd(xx, ld, &c.conv, c.t, cc);
            l2_fwd(&mut u, cc, c.t, 2 * ds.nk, 1e-6);
            dot(&u, &dcv0)
        };
        let idx: Vec<usize> = (0..120).map(|_| { let i = rr.next() as usize % c.t; i * ld + rr.next() as usize % cc }).collect();
        rep.check("ref: conv+SiLU+L2 bwd vs central differences", fd_coords(&x, &grad, &idx, &f), 1e-6);

        let o = f64s(&Rng(25).vec(c.t * hv * DK, 1.0));
        let (dob, dz) = gnorm_bwd(&o, &x[cc..], ld, &c.norm, &f64s(&c.dy), c.t, hv, 1e-6);
        let dy64 = f64s(&c.dy);
        let fo = |oo: &[f64]| dot(&gnorm_fwd(oo, &x[cc..], ld, &c.norm, c.t, hv, 1e-6), &dy64);
        let idx: Vec<usize> = (0..80).map(|_| rr.next() as usize % o.len()).collect();
        rep.check("ref: gated RMSNorm bwd (d o) vs central differences", fd_coords(&o, &dob, &idx, &fo), 1e-6);
        let fz = |xx: &[f64]| dot(&gnorm_fwd(&o, &xx[cc..], ld, &c.norm, c.t, hv, 1e-6), &dy64);
        let mut gz = vec![0f64; x.len()];
        for i in 0..c.t {
            gz[i * ld + cc..i * ld + ld].copy_from_slice(&dz[i * hv * DK..(i + 1) * hv * DK]);
        }
        let idx: Vec<usize> = (0..80).map(|_| { let i = rr.next() as usize % c.t; i * ld + cc + rr.next() as usize % (hv * DK) }).collect();
        rep.check("ref: gated RMSNorm bwd (d z) vs central differences", fd_coords(&x, &gz, &idx, &fz), 1e-6);

        let ba = f64s(&c.ba);
        let dg0 = f64s(&Rng(26).vec(c.t * hv, 1.0));
        let db0 = f64s(&Rng(27).vec(c.t * hv, 1.0));
        let gb = gates_bwd(&ba, &c.dt, &c.a, &dg0, &db0, c.t, hv);
        let fg = |bb: &[f64]| {
            let (g, b) = gates_fwd(bb, &c.dt, &c.a, c.t, hv);
            dot(&g, &dg0) + dot(&b, &db0)
        };
        let idx: Vec<usize> = (0..ba.len()).collect();
        rep.check("ref: gates bwd vs central differences", fd_coords(&ba, &gb, &idx, &fg), 1e-6);

        // the whole mixer (f64), full dims, short sequence: directional derivatives
        let c = gdn_case(dq, 9, 28);
        let (x, ba) = (f64s(&c.qkvz), f64s(&c.ba));
        let (gx, gba) = gdn_mixer_bwd64(&c, &x, &ba);
        let n1 = x.len();
        let xa: Vec<f64> = x.iter().chain(&ba).copied().collect();
        let grad: Vec<f64> = gx.iter().chain(&gba).copied().collect();
        let dy64 = f64s(&c.dy);
        let f = |xx: &[f64]| dot(&gdn_mixer_fwd64(&c, &xx[..n1], &xx[n1..]).0, &dy64);
        let mut worst = 0f64;
        for _ in 0..3 {
            let dir: Vec<f64> = (0..xa.len()).map(|_| rr.normal()).collect();
            let num = fd_dir(&xa, &dir, 1e-5, &f);
            worst = worst.max((dot(&grad, &dir) - num).abs() / num.abs().max(1e-12));
        }
        rep.check("ref: DeltaNet mixer bwd, directional central diff", worst, 1e-6);
    }

    // ---- the f64 forward matches loki-scribe's forward kernels (so the references differentiate the right function)
    {
        let c = gdn_case(dq, 70, 31);
        let g = gdn_gpu_fwd(dev, &c)?;
        let (y, cv, o, gg, bb) = gdn_mixer_fwd64(&c, &f64s(&c.qkvz), &f64s(&c.ba));
        let t = c.t;
        rep.check("fwd T=70: conv+L2 (k_conv_silu, k_l2norm_heads) vs f64", rel(&down(dev, &g.cv, t * dq.conv_ch())?, &cv), 1e-5);
        rep.check("fwd T=70: gates (k_split_ba, k_gdn_gates) vs f64", rel(&down(dev, &g.g, t * dq.hv)?, &gg).max(rel(&down(dev, &g.beta, t * dq.hv)?, &bb)), 1e-5);
        rep.check("fwd T=70: recurrence (k_gdn) vs f64", rel(&down(dev, &g.o, t * dq.d_inner())?, &o), 1e-5);
        rep.check("fwd T=70: gated RMSNorm (k_gated_rmsnorm_sig) vs f64", rel(&down(dev, &g.y, t * dq.d_inner())?, &y), 1e-5);
    }

    // ---- the recurrence backward vs f64: chunk-boundary cases (CH = 32) and T = 2048
    for &t in &[1usize, 5, 15, 16, 17, 33, 100, 2047, 2048] {
        let (cv, g, beta, dout) = rec_inputs(dq, t, 500 + t as u64);
        let bw = GdnBwd::new(dev, dq, t)?;
        let (cvt, gt, bt) = (up(dev, &cv)?, up(dev, &g)?, up(dev, &beta)?);
        dev.htod_at(bw.dout.ptr, bytemuck_f32(&dout))?;
        bw.recurrence_bwd(dev, &cvt, &gt, &bt, t)?;
        let cc = dq.conv_ch();
        let gdcv = down(dev, &bw.dcv, t * cc)?;
        let (gdg, gdb) = (down(dev, &bw.dg, t * dq.hv)?, down(dev, &bw.dbeta, t * dq.hv)?);
        bw.recurrence_bwd(dev, &cvt, &gt, &bt, t)?;
        let same = down(dev, &bw.dcv, t * cc)? == gdcv && down(dev, &bw.dg, t * dq.hv)? == gdg;
        // T = 2048: v-heads 0, 16 (k-head 0) and 5, 21 (k-head 5); else all
        let heads: Vec<usize> = if t >= 2047 { vec![0, 16, 5, 21] } else { (0..dq.hv).collect() };
        let khs: Vec<usize> = if t >= 2047 { vec![0, 5] } else { (0..dq.nk).collect() };
        let r = rec_ref(&f64s(&cv), &f64s(&g), &f64s(&beta), Some(&f64s(&dout)), t, dq, &heads);
        let sel = |x: &[f32], off: usize, hs: &[usize]| -> Vec<f32> { (0..t).flat_map(|i| hs.iter().flat_map(move |&h| x[i * cc + off + h * DK..i * cc + off + h * DK + DK].to_vec())).collect() };
        let sel64 = |x: &[f64], off: usize, hs: &[usize]| -> Vec<f64> { (0..t).flat_map(|i| hs.iter().flat_map(move |&h| x[i * cc + off + h * DK..i * cc + off + h * DK + DK].to_vec())).collect() };
        let selh = |x: &[f32]| -> Vec<f32> { (0..t).flat_map(|i| heads.iter().map(move |&h| x[i * dq.hv + h])).collect() };
        let selh64 = |x: &[f64]| -> Vec<f64> { (0..t).flat_map(|i| heads.iter().map(move |&h| x[i * dq.hv + h])).collect() };
        let nk = dq.nk;
        let tag = if t >= 2047 { " (4 heads)" } else { "" };
        let e_q = rel(&sel(&gdcv, 0, &khs), &sel64(&r.dcv, 0, &khs));
        let e_k = rel(&sel(&gdcv, nk * DK, &khs), &sel64(&r.dcv, nk * DK, &khs));
        let e_v = rel(&sel(&gdcv, 2 * nk * DK, &heads), &sel64(&r.dcv, 2 * nk * DK, &heads));
        let e_g = rel(&selh(&gdg), &selh64(&r.dg));
        let e_b = rel(&selh(&gdb), &selh64(&r.db));
        println!("    T={t:<4}{tag}: dq {e_q:.2e}  dk {e_k:.2e}  dv {e_v:.2e}  dg {e_g:.2e}  dbeta {e_b:.2e}");
        let tol = if t >= 2047 { 1e-4 } else { 2e-5 };
        rep.check(&format!("recurrence bwd T={t}: worst of dq/dk/dv/dg/dbeta vs f64{tag}"), e_q.max(e_k).max(e_v).max(e_g).max(e_b), tol);
        rep.check(&format!("recurrence bwd T={t}: rerun bitwise identical (1 = no)"), if same { 0.0 } else { 1.0 }, 0.0);
    }

    // ---- the individual pieces on the GPU vs f64 (T = 100, inputs from the GPU forward)
    {
        let c = gdn_case(dq, 100, 41);
        let g = gdn_gpu_fwd(dev, &c)?;
        let (t, cc, ld, hv) = (c.t, dq.conv_ch(), dq.ld_qkvz(), dq.hv);
        let bw = GdnBwd::new(dev, dq, t)?;
        let w = gdn_weights(&g);
        let s = gdn_saved(&g);
        let dqkvz = zeros(dev, t * ld)?;
        let dba = zeros(dev, t * 2 * hv)?;
        bw.gated_norm_bwd(dev, &w, &s, &g.dy, t, &dqkvz)?;
        let o = f64s(&down(dev, &g.o, t * hv * DK)?);
        let x = f64s(&c.qkvz);
        let (rdo, rdz) = gnorm_bwd(&o, &x[cc..], ld, &c.norm, &f64s(&c.dy), t, hv, 1e-6);
        rep.check("gated RMSNorm bwd T=100: d o vs f64", rel(&down(dev, &bw.dout, t * hv * DK)?, &rdo), 1e-5);
        let gq = down(dev, &dqkvz, t * ld)?;
        let gz: Vec<f32> = (0..t).flat_map(|i| gq[i * ld + cc..i * ld + ld].to_vec()).collect();
        rep.check("gated RMSNorm bwd T=100: d z vs f64", rel(&gz, &rdz), 1e-5);
        // gates: random dg, dbeta into the scratch
        let dg0 = Rng(42).vec(t * hv, 1.0);
        let db0 = Rng(43).vec(t * hv, 1.0);
        dev.htod_at(bw.dg.ptr, bytemuck_f32(&dg0))?;
        dev.htod_at(bw.dbeta.ptr, bytemuck_f32(&db0))?;
        bw.gates_bwd(dev, &w, &g.ba, t, &dba)?;
        let rg = gates_bwd(&f64s(&c.ba), &c.dt, &c.a, &f64s(&dg0), &f64s(&db0), t, hv);
        rep.check("gates bwd T=100: d ba vs f64", rel(&down(dev, &dba, t * 2 * hv)?, &rg), 1e-5);
        // L2 + conv: random dcv
        let dcv0 = Rng(44).vec(t * cc, 1.0);
        dev.htod_at(bw.dcv.ptr, bytemuck_f32(&dcv0))?;
        bw.l2_conv_bwd(dev, &w, &g.qkvz, t, &dqkvz)?;
        let (pre, u) = conv_fwd(&x, ld, &c.conv, t, cc);
        let mut dcv = f64s(&dcv0);
        l2_bwd(&u, &mut dcv, cc, t, 2 * dq.nk, 1e-6);
        let rdx = conv_bwd(&pre, &c.conv, &dcv, t, cc);
        let gq = down(dev, &dqkvz, t * ld)?;
        let gx: Vec<f32> = (0..t).flat_map(|i| gq[i * ld..i * ld + cc].to_vec()).collect();
        rep.check("conv+SiLU+L2 bwd T=100: d conv input vs f64", rel(&gx, &rdx), 1e-5);
    }

    // ---- the whole mixer backward vs the f64 mixer backward; directional derivative
    for &t in &[1usize, 40, 100] {
        let c = gdn_case(dq, t, 600 + t as u64);
        let g = gdn_gpu_fwd(dev, &c)?;
        let (ld, hv) = (dq.ld_qkvz(), dq.hv);
        let bw = GdnBwd::new(dev, dq, t)?;
        let dqkvz = zeros(dev, t * ld)?;
        let dba = zeros(dev, t * 2 * hv)?;
        bw.backward(dev, &gdn_weights(&g), &gdn_saved(&g), &g.dy, t, &dqkvz, &dba)?;
        let (gx, gb) = (down(dev, &dqkvz, t * ld)?, down(dev, &dba, t * 2 * hv)?);
        let (x, ba) = (f64s(&c.qkvz), f64s(&c.ba));
        let (rx, rba) = gdn_mixer_bwd64(&c, &x, &ba);
        rep.check(&format!("mixer bwd T={t}: d qkvz vs f64 mixer"), rel(&gx, &rx), 2e-5);
        rep.check(&format!("mixer bwd T={t}: d ba vs f64 mixer"), rel(&gb, &rba), 2e-5);
        if t == 40 {
            let n1 = x.len();
            let xa: Vec<f64> = x.iter().chain(&ba).copied().collect();
            let grad: Vec<f64> = gx.iter().chain(&gb).map(|&v| v as f64).collect();
            let dy64 = f64s(&c.dy);
            let f = |xx: &[f64]| dot(&gdn_mixer_fwd64(&c, &xx[..n1], &xx[n1..]).0, &dy64);
            let num = fd_dir(&xa, &grad, 1e-5 / norm64(&grad).max(1e-12) * (xa.len() as f64).sqrt(), &f);
            let ana = dot(&grad, &grad);
            rep.check("mixer bwd T=40: |g|^2 vs central diff of f64 fwd along g", (ana - num).abs() / num.abs(), 1e-4);
            let mut r = Rng(45);
            let mut worst = 0f64;
            for _ in 0..3 {
                let dir: Vec<f64> = (0..xa.len()).map(|_| r.normal()).collect();
                let num = fd_dir(&xa, &dir, 1e-5, &f);
                worst = worst.max((dot(&grad, &dir) - num).abs() / num.abs().max(1e-12));
            }
            rep.check("mixer bwd T=40: GPU grad . d (3 random d) vs central diff", worst, 1e-3);
        }
    }
    Ok(())
}

// ================================================================================================ bench
fn bench(dev: &Device) -> Result<()> {
    let t = 2048usize;
    println!("== timings at T = {t} (per layer, mean of 10 runs after a warm-up; RTX 4090)");
    gpu::pool_reset_high(dev);
    let (base, _) = gpu::pool_used(dev);
    // ---- attention
    {
        let d = AttnDims::qwen4();
        let c = attn_case(t, 900);
        let g = attn_gpu_fwd(dev, &c)?;
        let bw = AttnBwd::new(dev, d, t)?;
        let (dqg, dkin, dvin) = (zeros(dev, t * d.hq * 512)?, zeros(dev, t * d.hk * HD)?, zeros(dev, t * d.hk * HD)?);
        let s = AttnSaved { qg: &g.qg, k: &g.kin, q: &g.q, kc: &g.kc, vc: &g.vc, o: &g.o, lse2: &g.lse2, rope: &g.rope, wq: &g.wq, wk: &g.wk };
        let fwd_ref = time_ms(dev, 10, || dev.launch("k_attn_prefill", (((t + 31) / 32) as u32, d.hq as u32, 1), (256, 1, 1), ops::ATTN_PREFILL_SMEM, &[Arg::Ptr(g.q.ptr), Arg::Ptr(g.kc.ptr), Arg::Ptr(g.vc.ptr), Arg::Ptr(g.o_ref.ptr), Arg::I32(t as i32), Arg::I32(0), Arg::I32(d.hq as i32), Arg::I32(d.hk as i32), Arg::F32(d.scale_log2())]))?;
        let fwd = time_ms(dev, 10, || bwd_attn::attn_fwd_lse(dev, &d, &g.q, &g.kc, &g.vc, &g.o, &g.lse2, t))?;
        let total = time_ms(dev, 10, || bw.backward(dev, &s, &g.dy, t, &dqg, &dkin, &dvin))?;
        let gate = time_ms(dev, 10, || bw.gate_bwd(dev, &s, &g.dy, t, &dqg))?;
        let core = time_ms(dev, 10, || bw.core_bwd(dev, &g.kc, &g.vc, &g.lse2, t, &dvin))?;
        let nr = time_ms(dev, 10, || bw.norm_rope_bwd(dev, &s, t, &dqg, &dkin))?;
        let fwd_tc = time_ms(dev, 10, || bwd_attn::attn_fwd_lse_tc(dev, &d, &g.q, &g.kc, &g.vc, &g.o_ref, &g.lse2, t))?;
        bwd_attn::attn_fwd_lse(dev, &d, &g.q, &g.kc, &g.vc, &g.o, &g.lse2, t)?;
        let flops = 2.0 * (t * t) as f64 / 2.0 * HD as f64 * d.hq as f64 * 5.0; // 5 matmuls over the causal half
        println!("  attention forward: k_attn_prefill {fwd_ref:.2} ms, k_attn_prefill_lse {fwd:.2} ms, k_attn_fwd_lse_tc {fwd_tc:.2} ms");
        println!("  attention backward total {total:.2} ms = gate+prep {gate:.2} + core (dK/dV, reduce, dQ) {core:.2} + norm/rope {nr:.2}");
        println!("    core: {:.1} TFLOP/s on the 5 FlashAttention-2 matmuls ({:.0} GFLOP)", flops / core / 1e9, flops / 1e9);
        println!("  attention backward scratch: {:.1} MiB", bw.bytes() as f64 / (1 << 20) as f64);
    }
    // ---- DeltaNet
    {
        let dq = GdnDims::qwen4();
        let c = gdn_case(dq, t, 901);
        let g = gdn_gpu_fwd(dev, &c)?;
        let bw = GdnBwd::new(dev, dq, t)?;
        let (dqkvz, dba) = (zeros(dev, t * dq.ld_qkvz())?, zeros(dev, t * 2 * dq.hv)?);
        let (w, s) = (gdn_weights(&g), gdn_saved(&g));
        let fwd_scan = time_ms(dev, 10, || {
            let ssm = zeros(dev, dq.hv * DK * DK)?;
            let ts = ptr_table(dev, ssm.ptr)?;
            dev.launch("k_gdn", (dq.hv as u32, 1, 1), (128, 1, 1), 0, &[Arg::Ptr(g.cv.ptr), Arg::I32(dq.conv_ch() as i32), Arg::Ptr(g.g.ptr), Arg::Ptr(g.beta.ptr), Arg::Ptr(ts.ptr), Arg::Ptr(g.o.ptr), Arg::I32(t as i32), Arg::I32(dq.hv as i32), Arg::I32(dq.nk as i32), Arg::F32(1.0 / (DK as f32).sqrt()), Arg::Ptr(0), Arg::I64(0)])
        })?;
        let total = time_ms(dev, 10, || bw.backward(dev, &w, &s, &g.dy, t, &dqkvz, &dba))?;
        let gn = time_ms(dev, 10, || bw.gated_norm_bwd(dev, &w, &s, &g.dy, t, &dqkvz))?;
        let rec = time_ms(dev, 10, || bw.recurrence_bwd(dev, &g.cv, &g.g, &g.beta, t))?;
        let gates = time_ms(dev, 10, || bw.gates_bwd(dev, &w, &g.ba, t, &dba))?;
        let l2c = time_ms(dev, 10, || bw.l2_conv_bwd(dev, &w, &g.qkvz, t, &dqkvz))?;
        println!("  DeltaNet forward scan k_gdn: {fwd_scan:.2} ms");
        println!("  DeltaNet backward total {total:.2} ms = gated norm {gn:.2} + recurrence (scan + reduce) {rec:.2} + gates {gates:.3} + L2/conv {l2c:.2}");
        println!("  DeltaNet backward scratch: {:.1} MiB", bw.bytes() as f64 / (1 << 20) as f64);
    }
    let (_, high) = gpu::pool_used(dev);
    println!("  peak pool use of the whole bench (inputs, forward buffers, both scratches): {:.0} MiB", (high.saturating_sub(base)) as f64 / (1 << 20) as f64);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let what = args.iter().find(|a| !a.starts_with("--")).cloned().unwrap_or_else(|| "all".into());
    ensure!(["all", "attn", "gdn", "bench"].contains(&what.as_str()), "usage: bwd_check_mix [all|attn|gdn|bench] [--lock]");
    let _lock = if args.iter().any(|a| a == "--lock") { Some(GpuLock::take(std::path::Path::new(LOCK), "P3a bwd_check_mix")?) } else { None };
    let dev = gpu::device()?;
    bwd_attn::init(&dev)?;
    GdnBwd::init(&dev)?;
    let mut rep = Report { fails: 0, n: 0 };
    let t0 = Instant::now();
    if what == "all" || what == "attn" {
        check_attn(&dev, &mut rep)?;
    }
    if what == "all" || what == "gdn" {
        check_gdn(&dev, &mut rep)?;
    }
    if what == "all" || what == "bench" {
        bench(&dev)?;
    }
    println!("{} checks, {} failed ({:.0} s)", rep.n, rep.fails, t0.elapsed().as_secs_f64());
    if rep.fails > 0 {
        std::process::exit(1);
    }
    Ok(())
}
