//! P3b op checks: every backward op of loki-scribe-tune except the sequence mixers, on real weight tensors of the
//! model (loaded one by one; the whole model is never loaded unless asked), against f64 CPU references (weights
//! dequantized on the CPU, rounded to bf16 like the GPU's) and, for the nonlinear ops, central differences of the f64
//! forward (which validate the reference's analytic gradient).
//!
//!   bwd_check_ops all     --model GGUF [--no-lock]      every check below except bench / export --full
//!   bwd_check_ops types   --model GGUF                  weight types of the tensors the checks use
//!   bwd_check_ops quant-t | dx | lora | export | hc | moe | ple | ce | optim  --model GGUF
//!   bwd_check_ops export  --model GGUF --full           also load the whole model (GPU lock) and apply the exported
//!                                                       LoRA with Qwen4Model::set_loras, comparing the installed deltas
//!   bwd_check_ops bench   --model GGUF [--len 2048]     timings of every op at T rows (GPU lock), VRAM
//!
//! Exit status 1 when a check fails its tolerance.
use anyhow::{bail, ensure, Context, Result};
use loki_scribe::cuda::{Arg, Device};
use loki_scribe::gguf::Gguf;
use loki_scribe::lora::{LoraSpec, LoraW};
use loki_scribe::model::bytes_of;
use loki_scribe::ops::{self, view, Epi};
use loki_scribe::quant::{self, Linear};
use loki_scribe::qwen4::{Config, HcMix, Moe, Ple, Qwen4Model};
use loki_scribe::tensor::{bf16_bits, bf16_to_f32, DType, Tensor};
use loki_scribe_tune::bwd_linear::{dequant_t, Bwd};
use loki_scribe_tune::bwd_lora::{default_targets, LoraSet, Rng};
use loki_scribe_tune::gpu::{self, GpuLock};
use loki_scribe_tune::optim;
use loki_scribe_tune::st::Example;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const LOCK: &str = r"D:\llm-training\gpu.lock";

// ------------------------------------------------------------------------------------------------ helpers
fn rb(x: f64) -> f32 {
    bf16_to_f32(bf16_bits(x as f32))
}
fn randv(rng: &mut Rng, n: usize, s: f64) -> Vec<f32> {
    (0..n).map(|_| rb(rng.normal() * s)).collect()
}
fn up_bf16(dev: &Device, v: &[f32], shape: &[usize]) -> Result<Tensor> {
    let bits: Vec<u16> = v.iter().map(|x| bf16_bits(*x)).collect();
    Tensor::from_bf16(dev, &bits, shape)
}
fn up_f32(dev: &Device, v: &[f32], shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32(dev, v, shape)
}
fn rel(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum::<f64>().max(1e-300);
    (num / den).sqrt()
}
fn cos(a: &[f32], b: &[f64]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * y).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
    d / (na * nb).max(1e-300)
}
/// |a - b| / (|g| |d|): a directional-derivative mismatch relative to the gradient and direction norms (robust to a
/// small <g, d> from cancellation).
fn dd_err(a: f64, b: f64, g: &[f64], d: &[f64]) -> f64 {
    let ng = g.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nd = d.iter().map(|x| x * x).sum::<f64>().sqrt();
    (a - b).abs() / (ng * nd).max(1e-300)
}
fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f64) -> f64 {
    x * sig(x)
}
fn dsilu(x: f64) -> f64 {
    let s = sig(x);
    s * (1.0 + x * (1.0 - s))
}

struct Report {
    fails: usize,
    lines: Vec<String>,
}
impl Report {
    fn check(&mut self, name: &str, e: f64, tol: f64) {
        let ok = e <= tol && e.is_finite();
        if !ok {
            self.fails += 1;
        }
        let l = format!("  {:<58} {:>10.3e}  (tol {:.0e})  {}", name, e, tol, if ok { "ok" } else { "FAIL" });
        println!("{l}");
        self.lines.push(l);
    }
    fn info(&mut self, s: String) {
        println!("  {s}");
    }
}

/// Parallel map over 0..n (std threads).
fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8).min(32).max(1);
    let chunk = n.div_ceil(threads).max(1);
    let f = &f;
    let mut parts: Vec<Vec<T>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n).step_by(chunk).map(|a| s.spawn(move || (a..(a + chunk).min(n)).map(f).collect::<Vec<T>>())).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(n);
    for p in parts.iter_mut() {
        out.append(p);
    }
    out
}

/// Rows row0..row0+rows of a GGUF weight, dequantized on the CPU and rounded to bf16 (the GPU's operand values).
fn cpu_rows(g: &Gguf, name: &str, row0: usize, rows: usize) -> Result<(usize, Vec<f32>)> {
    let t = g.tensor(name)?;
    let (_, k) = t.rows_cols();
    let data = g.data(t);
    let mut out = Vec::with_capacity(rows * k);
    for r in row0..row0 + rows {
        out.extend(quant::dequant_row(t.ty, data, r, k)?.into_iter().map(|x| rb(x as f64)));
    }
    Ok((k, out))
}
fn cpu_w(g: &Gguf, name: &str) -> Result<(usize, usize, Vec<f32>)> {
    let t = g.tensor(name)?;
    let (n, k) = t.rows_cols();
    let v = quant::dequant_cpu(t.ty, g.data(t), n * k)?;
    Ok((n, k, par_map(v.len(), |i| rb(v[i] as f64))))
}

/// y[m, n] = x[m, k] . w[n, k]^T (f64)
fn mm_t(x: &[f64], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f64> {
    let cols: Vec<Vec<f64>> = par_map(n, |j| {
        let wr = &w[j * k..(j + 1) * k];
        (0..m).map(|i| x[i * k..(i + 1) * k].iter().zip(wr).map(|(a, b)| a * *b as f64).sum()).collect()
    });
    let mut y = vec![0f64; m * n];
    for j in 0..n {
        for i in 0..m {
            y[i * n + j] = cols[j][i];
        }
    }
    y
}
/// dx[m, k] = dy[m, n] . w[n, k] (f64)
fn mm_n(dy: &[f64], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f64> {
    let rows: Vec<Vec<f64>> = par_map(m, |i| {
        let mut acc = vec![0f64; k];
        for j in 0..n {
            let d = dy[i * n + j];
            if d != 0.0 {
                for (a, b) in acc.iter_mut().zip(&w[j * k..(j + 1) * k]) {
                    *a += d * *b as f64;
                }
            }
        }
        acc
    });
    rows.concat()
}
fn f64v(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}
fn dl(dev: &Device, t: &Tensor, n: usize) -> Result<Vec<f32>> {
    dev.dtoh_at::<f32>(t.ptr, n)
}

struct Ctx {
    dev: Arc<Device>,
    g: Arc<Gguf>,
    c: Config,
}

fn f32t(dev: &Device, g: &Gguf, name: &str) -> Result<Tensor> {
    let v = g.f32(name)?;
    let n = v.len();
    Tensor::from_f32(dev, &v, &[n])
}
fn lin(ctx: &Ctx, name: &str) -> Result<Linear> {
    Linear::load(&ctx.dev, &ctx.g, name).with_context(|| format!("loading {name}"))
}
fn hcmix(ctx: &Ctx, pre: &str, inject: bool) -> Result<HcMix> {
    let c = &ctx.c;
    let down_name = if pre == "output_hc" { "output_hc_down.weight".to_string() } else { format!("{pre}_down_inject.weight") };
    let down = lin(ctx, &down_name)?;
    let padded = (down.n + 7) / 8 * 8;
    Ok(HcMix { norm: f32t(&ctx.dev, &ctx.g, &format!("{pre}_norm.weight"))?, down: down.pad_rows(&ctx.dev, padded)?, up: lin(ctx, &format!("{pre}_up.weight"))?, inject: inject && c.hc > 0 })
}
fn moe(ctx: &Ctx, l: usize) -> Result<Moe> {
    let c = &ctx.c;
    let p = |s: &str| format!("blk.{l}.{s}");
    let router = ctx.g.f32(&p("ffn_gate_inp.weight"))?;
    let mut rt = vec![0f32; router.len()];
    for e in 0..c.n_expert {
        for k in 0..c.n_embd {
            rt[k * c.n_expert + e] = router[e * c.n_embd + k];
        }
    }
    Ok(Moe {
        router_t: Tensor::from_f32(&ctx.dev, &rt, &[c.n_embd, c.n_expert])?,
        sh_gate: f32t(&ctx.dev, &ctx.g, &p("ffn_gate_inp_shexp.weight"))?,
        gate: lin(ctx, &p("ffn_gate_exps.weight"))?,
        up: lin(ctx, &p("ffn_up_exps.weight"))?,
        down: lin(ctx, &p("ffn_down_exps.weight"))?,
        sg: lin(ctx, &p("ffn_gate_shexp.weight"))?,
        su: lin(ctx, &p("ffn_up_shexp.weight"))?,
        sd: lin(ctx, &p("ffn_down_shexp.weight"))?,
    })
}
fn ple(ctx: &Ctx, l: usize) -> Result<Ple> {
    let p = |s: &str| format!("blk.{l}.{s}");
    Ok(Ple {
        key: lin(ctx, &p("ple_key.weight"))?,
        value: lin(ctx, &p("ple_value.weight"))?,
        norm_key: f32t(&ctx.dev, &ctx.g, &p("ple_norm_key.weight"))?,
        norm_query: f32t(&ctx.dev, &ctx.g, &p("ple_norm_query.weight"))?,
        norm_conv: f32t(&ctx.dev, &ctx.g, &p("ple_norm_conv.weight"))?,
        conv: f32t(&ctx.dev, &ctx.g, &p("ple_conv1d.weight"))?,
    })
}

/// A full-attention and a DeltaNet layer index.
fn layer_ids(c: &Config) -> (usize, usize) {
    let a = (0..c.n_layer).find(|&l| c.is_attn(l)).unwrap();
    let d = (0..c.n_layer).find(|&l| !c.is_attn(l)).unwrap();
    (a, d)
}

// ------------------------------------------------------------------------------------------------ checks
fn check_types(ctx: &Ctx) -> Result<()> {
    let (la, ld) = layer_ids(&ctx.c);
    let pl = ctx.c.ple.as_ref().map(|p| p.layer).unwrap_or(1);
    let names = [
        format!("blk.{ld}.attn_qkv_gate.weight"),
        format!("blk.{ld}.ssm_beta_alpha.weight"),
        format!("blk.{ld}.ssm_out.weight"),
        format!("blk.{la}.attn_q.weight"),
        format!("blk.{la}.attn_k.weight"),
        format!("blk.{la}.attn_v.weight"),
        format!("blk.{la}.attn_output.weight"),
        format!("blk.{la}.indexer.q_proj.weight"),
        "blk.0.hc_attn_down_inject.weight".into(),
        "blk.0.hc_attn_up.weight".into(),
        "blk.0.ffn_gate_exps.weight".into(),
        "blk.0.ffn_up_exps.weight".into(),
        "blk.0.ffn_down_exps.weight".into(),
        "blk.0.ffn_gate_shexp.weight".into(),
        "blk.0.ffn_down_shexp.weight".into(),
        "blk.0.ffn_gate_inp.weight".into(),
        format!("blk.{pl}.ple_key.weight"),
        format!("blk.{pl}.ple_value.weight"),
        "output_hc_down.weight".into(),
        "output_hc_up.weight".into(),
        "output.weight".into(),
    ];
    for n in names {
        let t = ctx.g.tensor(&n)?;
        println!("  {:<40} {:<8} {:?}", n, t.ty.name(), t.dims);
    }
    Ok(())
}

/// Transposed dequantization == CPU dequantization (bf16-rounded), bitwise, and == the forward's k_dequant_* transposed.
fn check_quant_t(ctx: &Ctx, rep: &mut Report) -> Result<()> {
    println!("quant-t: k_dequant_t_* vs CPU dequant (bf16) and vs the forward's k_dequant_*, bitwise");
    let dev = &*ctx.dev;
    let (la, ld) = layer_ids(&ctx.c);
    // (tensor, row0, rows)
    let cases: Vec<(String, usize, usize)> = vec![
        (format!("blk.{ld}.attn_qkv_gate.weight"), 0, 12288),
        (format!("blk.{la}.attn_v.weight"), 0, 512),
        (format!("blk.{ld}.ssm_out.weight"), 0, 2048),
        (format!("blk.{la}.attn_q.weight"), 0, 8192),
        (format!("blk.{la}.indexer.q_proj.weight"), 0, 0),
        ("blk.0.ffn_down_exps.weight".into(), 37 * 2048, 2048),
        ("blk.0.ffn_gate_exps.weight".into(), 201 * 512, 512),
        ("blk.0.hc_attn_up.weight".into(), 0, 0),
        ("output.weight".into(), 15 * 16384, 2560),
    ];
    for (name, row0, rows0) in cases {
        let l = lin(ctx, &name)?;
        let rows = if rows0 == 0 { l.n } else { rows0 };
        let (k, w) = cpu_rows(&ctx.g, &name, row0, rows)?;
        let out = Tensor::new(dev, DType::BF16, &[k * rows])?;
        dequant_t(dev, &l, row0, rows, &out, rows, 0)?;
        let got: Vec<u16> = dev.dtoh_at(out.ptr, k * rows)?;
        let mut bad = 0usize;
        for j in 0..rows {
            for kk in 0..k {
                if got[kk * rows + j] != bf16_bits(w[j * k + kk]) {
                    bad += 1;
                }
            }
        }
        // the forward's dequant of the same rows
        let fw = Tensor::new(dev, DType::BF16, &[k * rows])?;
        let fwv = l.bf16_rows(dev, &fw, row0, rows)?;
        let fv: Vec<u16> = dev.dtoh_at(fwv.ptr, k * rows)?;
        let mut bad2 = 0usize;
        for j in 0..rows {
            for kk in 0..k {
                if got[kk * rows + j] != fv[j * k + kk] {
                    bad2 += 1;
                }
            }
        }
        let ty = ctx.g.tensor(&name)?.ty.name();
        rep.check(&format!("{name} [{ty}] rows {row0}+{rows}: mismatches vs CPU"), bad as f64, 0.0);
        rep.check(&format!("{name} [{ty}]: mismatches vs forward dequant"), bad2 as f64, 0.0);
    }
    // placement: two row ranges side by side (an expert's gate | up)
    let gl = lin(ctx, "blk.0.ffn_gate_exps.weight")?;
    let ul = lin(ctx, "blk.0.ffn_up_exps.weight")?;
    let (f, e) = (ctx.c.ff_exp, ctx.c.n_embd);
    let out = Tensor::new(dev, DType::BF16, &[e * 2 * f])?;
    dequant_t(dev, &gl, 9 * f, f, &out, 2 * f, 0)?;
    dequant_t(dev, &ul, 9 * f, f, &out, 2 * f, f)?;
    let got: Vec<u16> = dev.dtoh_at(out.ptr, e * 2 * f)?;
    let (_, wg) = cpu_rows(&ctx.g, "blk.0.ffn_gate_exps.weight", 9 * f, f)?;
    let (_, wu) = cpu_rows(&ctx.g, "blk.0.ffn_up_exps.weight", 9 * f, f)?;
    let mut bad = 0;
    for kk in 0..e {
        for j in 0..f {
            bad += (got[kk * 2 * f + j] != bf16_bits(wg[j * e + kk])) as usize;
            bad += (got[kk * 2 * f + f + j] != bf16_bits(wu[j * e + kk])) as usize;
        }
    }
    rep.check("expert 9 gate|up side by side (ldo 2F): mismatches", bad as f64, 0.0);
    Ok(())
}

/// dx = dy W through real frozen weights vs f64.
fn check_dx(ctx: &Ctx, bwd: &Bwd, rep: &mut Report) -> Result<()> {
    println!("dx: frozen-linear input gradient dx = dy W (dy bf16, f32 accumulate) vs f64");
    let dev = &*ctx.dev;
    let (la, ld) = layer_ids(&ctx.c);
    let m = 40;
    let mut rng = Rng::new(11);
    for name in [
        format!("blk.{ld}.attn_qkv_gate.weight"),
        format!("blk.{ld}.ssm_beta_alpha.weight"),
        format!("blk.{ld}.ssm_out.weight"),
        format!("blk.{la}.attn_q.weight"),
        format!("blk.{la}.attn_k.weight"),
        format!("blk.{la}.attn_output.weight"),
        format!("blk.{la}.indexer.q_proj.weight"),
        "blk.0.ffn_down_shexp.weight".into(),
        "blk.0.hc_attn_up.weight".into(),
    ] {
        let l = lin(ctx, &name)?;
        let (n, k, w) = cpu_w(&ctx.g, &name)?;
        let dy = randv(&mut rng, m * n, 1.0);
        let dyt = up_bf16(dev, &dy, &[m, n])?;
        let dx = Tensor::new(dev, DType::F32, &[m, k])?;
        let base = randv(&mut rng, m * k, 1.0);
        dev.htod_at(dx.ptr, bytes_of(&base))?;
        bwd.dx_frozen(&l, &dyt, m, &dx, true)?;
        let got = dl(dev, &dx, m * k)?;
        let r = mm_n(&f64v(&dy), &w, m, n, k);
        let want: Vec<f64> = r.iter().zip(&base).map(|(a, b)| a + *b as f64).collect();
        let ty = ctx.g.tensor(&name)?.ty.name();
        rep.check(&format!("{name} [{ty}] {n}x{k}, acc: rel err"), rel(&got, &want), 5e-5);
    }
    Ok(())
}

/// LoRA'd linear end to end (forward through loki-scribe's LoraW path, backward: dx, gA, gB) vs f64.
fn check_lora(ctx: &Ctx, bwd: &Bwd, rep: &mut Report) -> Result<()> {
    println!("lora: LoRA'd linear y = W x + s B (A x): forward (loki-scribe's path) and backward vs f64");
    let dev = &*ctx.dev;
    let (la, ld) = layer_ids(&ctx.c);
    let list = vec![(ld, "attn_qkv_gate".to_string()), (la, "attn_output".to_string()), (ld, "ssm_beta_alpha".to_string())];
    let r = 16;
    let alpha = 24.0f32;
    let set = LoraSet::new(dev, &ctx.g, &list, r, alpha, 3)?;
    let s = set.scale() as f64;
    // B nonzero
    let mut p = set.p.to_f32_vec(dev)?;
    let mut rng = Rng::new(5);
    for t in &set.targets {
        for x in &mut p[t.off_b..t.off_b + t.n * r] {
            *x = (rng.normal() * 0.02) as f32;
        }
    }
    dev.htod_at(set.p.ptr, bytes_of(&p))?;
    set.cast(dev)?;
    let m = 48;
    let lt = Tensor::new(dev, DType::BF16, &[m * 1024])?;
    let deq = Tensor::new(dev, DType::BF16, &[12288 * 2048])?;
    for (ti, t) in set.targets.iter().enumerate() {
        let name = format!("blk.{}.{}.weight", t.layer, t.name);
        let l = lin(ctx, &name)?;
        let mat = &set.mats[ti];
        *l.lora.borrow_mut() = Some(LoraW { a: mat.a.clone(), b: mat.b.clone(), r });
        let (n, k, w) = cpu_w(&ctx.g, &name)?;
        let x = randv(&mut rng, m * k, 1.0);
        let dy = randv(&mut rng, m * n, 1.0);
        let xt = up_bf16(dev, &x, &[m, k])?;
        let dyt = up_bf16(dev, &dy, &[m, n])?;
        // forward: Fwd::lin's sequence
        let y = Tensor::new(dev, DType::F32, &[m, n])?;
        let wb = l.bf16(dev, &deq)?;
        ops::gemm_bf16(dev, &xt, &wb, None, ops::Act::None, Epi::Store, &y)?;
        l.lora.borrow().as_ref().unwrap().gemm(dev, &xt, m, &y, &lt)?;
        // backward
        set.zero_grads(dev)?;
        let dx = Tensor::new(dev, DType::F32, &[m, k])?;
        bwd.linear_bwd(&l, Some((&set, ti)), Some(&xt), &dyt, m, &dx, false)?;
        let yg = dl(dev, &y, m * n)?;
        let dxg = dl(dev, &dx, m * k)?;
        let g = set.g.to_f32_vec(dev)?;
        let ga = &g[t.off_a..t.off_a + r * k];
        let gb = &g[t.off_b..t.off_b + n * r];
        // f64 reference with the GPU's bf16 weights (A, s B)
        let a_b: Vec<f32> = p[t.off_a..t.off_a + r * k].iter().map(|&v| rb(v as f64)).collect();
        let sb_b: Vec<f32> = p[t.off_b..t.off_b + n * r].iter().map(|&v| rb((v * set.scale()) as f64)).collect();
        let x64 = f64v(&x);
        let dy64 = f64v(&dy);
        let tt = mm_t(&x64, &a_b, m, r, k); // [m, r]
        let base = mm_t(&x64, &w, m, n, k);
        let lo = mm_t(&tt, &sb_b, m, n, r);
        let yref: Vec<f64> = base.iter().zip(&lo).map(|(a, b)| a + b).collect();
        let delta: Vec<f32> = yg.iter().zip(&base).map(|(a, b)| (*a as f64 - b) as f32).collect();
        let dt = mm_n(&dy64, &sb_b, m, n, r); // dy (sB) [m, r]
        let dx_ref: Vec<f64> = mm_n(&dy64, &w, m, n, k).iter().zip(mm_n(&dt, &a_b, m, r, k)).map(|(a, b)| a + b).collect();
        // gB = s dy^T t ; gA = dt^T x
        let mut gb_ref = vec![0f64; n * r];
        for i in 0..m {
            for j in 0..n {
                let d = dy64[i * n + j] * s;
                for q in 0..r {
                    gb_ref[j * r + q] += d * tt[i * r + q];
                }
            }
        }
        let mut ga_ref = vec![0f64; r * k];
        for i in 0..m {
            for q in 0..r {
                let d = dt[i * r + q];
                for j in 0..k {
                    ga_ref[q * k + j] += d * x64[i * k + j];
                }
            }
        }
        let tag = format!("blk.{}.{} {}x{} r{r}", t.layer, t.name, n, k);
        rep.check(&format!("{tag} fwd y: rel err"), rel(&yg, &yref), 1e-3);
        rep.check(&format!("{tag} fwd LoRA delta y - Wx: rel err"), rel(&delta, &lo), 1e-2);
        rep.check(&format!("{tag} dx: rel err"), rel(&dxg, &dx_ref), 1e-3);
        rep.check(&format!("{tag} dA: rel err"), rel(ga, &ga_ref), 1e-2);
        rep.check(&format!("{tag} dB: rel err"), rel(gb, &gb_ref), 1e-2);
    }
    Ok(())
}

/// Export -> loki-scribe's loader (lora::read + LoraW::build, as set_loras) gives the same tensors and deltas.
fn check_export(ctx: &Ctx, rep: &mut Report, full: Option<&str>) -> Result<()> {
    println!("export: LoraSet::save -> loki-scribe's LoRA loader (lora::read + LoraW::build, set_loras' path)");
    let dev = &*ctx.dev;
    let c = &ctx.c;
    let list = default_targets(c, c.n_layer);
    let r = 16;
    let alpha = 24.0;
    let set = LoraSet::new(dev, &ctx.g, &list, r, alpha, 7)?;
    rep.info(format!("{} targets, {} parameters ({:.1} MB f32), rank {r}, alpha {alpha}", set.targets.len(), set.n_params, set.n_params as f64 * 4e-6));
    let mut p = set.p.to_f32_vec(dev)?;
    let mut rng = Rng::new(9);
    for t in &set.targets {
        for x in &mut p[t.off_b..t.off_b + t.n * r] {
            *x = (rng.normal() * 0.01) as f32;
        }
    }
    dev.htod_at(set.p.ptr, bytes_of(&p))?;
    set.cast(dev)?;
    let dir = std::env::temp_dir().join("loki-scribe-tune-p3b");
    std::fs::create_dir_all(&dir)?;
    // the reference's starting LoRA (P0) through LoraSet::from_file, saved again: identical values
    let refp = Path::new(r"D:\llm-training\ref\lora_seed1_full.safetensors");
    if refp.exists() {
        let rs = LoraSet::from_file(dev, &ctx.g, refp)?;
        let rp = dir.join("ref_roundtrip.safetensors");
        rs.save(dev, &rs.p, false, &rp, &BTreeMap::new())?;
        let (a, b) = (loki_scribe::lora::read(refp)?, loki_scribe::lora::read(&rp)?);
        let mut bad = (a.pairs.len() != b.pairs.len()) as usize + (a.alpha != b.alpha) as usize;
        for (x, y) in a.pairs.iter().zip(&b.pairs) {
            bad += (x.layer != y.layer || x.name != y.name) as usize;
            bad += x.a.iter().zip(&y.a).filter(|(u, v)| u.to_bits() != v.to_bits()).count() + x.b.iter().zip(&y.b).filter(|(u, v)| u.to_bits() != v.to_bits()).count();
        }
        rep.info(format!("reference LoRA: {} targets, rank {}, alpha {}", rs.targets.len(), rs.rank, rs.alpha));
        rep.check("lora_seed1_full: from_file -> save -> read, mismatches", bad as f64, 0.0);
    }
    for bf in [false, true] {
        let path = dir.join(if bf { "export_bf16.safetensors" } else { "export_f32.safetensors" });
        set.save(dev, &set.p, bf, &path, &BTreeMap::new())?;
        let mut f = loki_scribe::lora::read(&path)?;
        ensure!(f.pairs.len() == set.targets.len(), "pair count");
        // the loader sorts by (layer, name); line its pairs up with the set's targets
        let order: Vec<usize> = set.targets.iter().map(|t| f.pairs.iter().position(|p| p.layer == t.layer && p.name == t.name).context("target missing in the file")).collect::<Result<_>>()?;
        let mut taken: Vec<Option<loki_scribe::lora::LoraPair>> = f.pairs.drain(..).map(Some).collect();
        f.pairs = order.iter().map(|&i| taken[i].take().unwrap()).collect();
        let mut bad_vals = 0usize;
        let mut bad_shape = 0usize;
        for (pr, t) in f.pairs.iter().zip(&set.targets) {
            let (gn, gk) = ctx.g.tensor(&format!("blk.{}.{}.weight", pr.layer, pr.name))?.rows_cols();
            bad_shape += (pr.layer != t.layer || pr.name != t.name || pr.k != gk || pr.n != gn || pr.r != r) as usize;
            let q = |v: f32| if bf { rb(v as f64) } else { v };
            bad_vals += pr.a.iter().zip(&p[t.off_a..t.off_a + r * t.k]).filter(|(a, b)| a.to_bits() != q(**b).to_bits()).count();
            bad_vals += pr.b.iter().zip(&p[t.off_b..t.off_b + t.n * r]).filter(|(a, b)| a.to_bits() != q(**b).to_bits()).count();
        }
        let tag = if bf { "bf16" } else { "f32" };
        rep.check(&format!("{tag} file: names/shapes vs base GGUF mismatches"), bad_shape as f64, 0.0);
        rep.check(&format!("{tag} file: values != (rounded) params"), bad_vals as f64, 0.0);
        rep.check(&format!("{tag} file: alpha read back - {alpha}"), (f.alpha.unwrap_or(0.0) - alpha).abs() as f64, 0.0);
        if !bf {
            // LoraW::build (set_loras' construction, scale 1) == our installed bf16 copies, bitwise, for every target
            let mut bad = 0usize;
            for (ti, (pr, t)) in f.pairs.iter().zip(&set.targets).enumerate() {
                let w = LoraW::build(dev, &[(&pr.a[..], &pr.b[..], pr.r, 1.0 * f.ratio(pr))], t.k, t.n, t.n)?;
                let (a1, b1): (Vec<u16>, Vec<u16>) = (dev.dtoh_at(w.a.ptr, r * t.k)?, dev.dtoh_at(w.b.ptr, t.n * r)?);
                let (a2, b2): (Vec<u16>, Vec<u16>) = (dev.dtoh_at(set.mats[ti].a.ptr, r * t.k)?, dev.dtoh_at(set.mats[ti].b.ptr, t.n * r)?);
                bad += a1.iter().zip(&a2).filter(|(x, y)| x != y).count() + b1.iter().zip(&b2).filter(|(x, y)| x != y).count();
            }
            rep.check("LoraW::build(file) vs trainer's bf16 A / sB (all targets): mismatches", bad as f64, 0.0);
            // the effective delta s B A of a few targets, f64 from the file vs from the parameters
            for ti in [0usize, 3, set.targets.len() - 1] {
                let t = &set.targets[ti];
                let pr = &f.pairs[ti];
                let rows = t.n.min(64);
                let mut num = 0f64;
                let mut den = 0f64;
                for i in 0..rows {
                    for j in (0..t.k).step_by(7) {
                        let d1: f64 = (0..r).map(|q| pr.b[i * r + q] as f64 * pr.a[q * t.k + j] as f64).sum::<f64>() * f.ratio(pr) as f64;
                        let d2: f64 = (0..r).map(|q| p[t.off_b + i * r + q] as f64 * p[t.off_a + q * t.k + j] as f64).sum::<f64>() * set.scale() as f64;
                        num += (d1 - d2).powi(2);
                        den += d2 * d2;
                    }
                }
                rep.check(&format!("delta s B A of blk.{}.{}: rel diff file vs params", t.layer, t.name), (num / den.max(1e-300)).sqrt(), 0.0);
            }
            if let Some(model) = full {
                drop(set);
                return check_export_full(ctx, model, &path, &p, &list, r, alpha, rep);
            }
        }
    }
    Ok(())
}

/// Load the whole model (GPU lock) and apply the exported file with Qwen4Model::set_loras; the installed LoraW must
/// equal the trainer's bf16 copies.
#[allow(clippy::too_many_arguments)]
fn check_export_full(ctx: &Ctx, model: &str, path: &Path, p: &[f32], list: &[(usize, String)], r: usize, alpha: f32, rep: &mut Report) -> Result<()> {
    let _lock = GpuLock::take(Path::new(LOCK), "P3b bwd_check_ops export --full")?;
    let dev = ctx.dev.clone();
    let t0 = Instant::now();
    let m = Qwen4Model::load(dev.clone(), ctx.g.clone(), 4096, &|_, _| {})?;
    rep.info(format!("model loaded in {:.1}s ({})", t0.elapsed().as_secs_f64(), model));
    m.set_loras(&[LoraSpec::parse(&path.display().to_string())?])?;
    // the trainer's set, rebuilt from the same parameters
    let set = LoraSet::new(&dev, &ctx.g, list, r, alpha, 7)?;
    dev.htod_at(set.p.ptr, bytes_of(p))?;
    set.cast(&dev)?;
    let mut bad = 0usize;
    for (ti, t) in set.targets.iter().enumerate() {
        let l = loki_scribe_tune::bwd_lora::target_linear(&m, t.layer, &t.name)?;
        let lw = l.lora.borrow();
        let lw = lw.as_ref().context("set_loras left a target without LoRA")?;
        ensure!(lw.r == r, "installed rank {}", lw.r);
        let (a1, b1): (Vec<u16>, Vec<u16>) = (dev.dtoh_at(lw.a.ptr, r * t.k)?, dev.dtoh_at(lw.b.ptr, t.n * r)?);
        let (a2, b2): (Vec<u16>, Vec<u16>) = (dev.dtoh_at(set.mats[ti].a.ptr, r * t.k)?, dev.dtoh_at(set.mats[ti].b.ptr, t.n * r)?);
        bad += a1.iter().zip(&a2).filter(|(x, y)| x != y).count() + b1.iter().zip(&b2).filter(|(x, y)| x != y).count();
    }
    rep.check("full model: set_loras(exported file) vs trainer copies, mismatches", bad as f64, 0.0);
    // and install() puts exactly the same tensors on the linears
    set.install(&m)?;
    rep.info("LoraSet::install on the loaded model: ok".into());
    Ok(())
}

// ---------------------------------------------------------------------------------------------- hyper-connections
struct HcCpu {
    e: usize,
    hc: usize,
    lr: usize,
    dn: usize,
    norm: Vec<f32>,
    wd: Vec<f32>, // [dn_real, hcw]
    wu: Vec<f32>, // [hcw, lr]
    inject: bool,
    eps: f64,
}
struct HcFwd {
    xn: Vec<f64>,
    rr: Vec<f64>,
    pd: Vec<f64>,
    lo: Vec<f64>,
    inj: Vec<f64>,
    gate: Vec<f64>,
    mix: Vec<f64>,
}
impl HcCpu {
    fn load(ctx: &Ctx, pre: &str, inject: bool) -> Result<HcCpu> {
        let c = &ctx.c;
        let down_name = if pre == "output_hc" { "output_hc_down.weight".to_string() } else { format!("{pre}_down_inject.weight") };
        let (dn, _, wd) = cpu_w(&ctx.g, &down_name)?;
        let (_, _, wu) = cpu_w(&ctx.g, &format!("{pre}_up.weight"))?;
        Ok(HcCpu { e: c.n_embd, hc: c.hc, lr: c.hc_lr, dn, norm: ctx.g.f32(&format!("{pre}_norm.weight"))?, wd, wu, inject, eps: c.eps as f64 })
    }
    fn fwd(&self, res: &[f64], m: usize) -> HcFwd {
        let (e, hc, lr) = (self.e, self.hc, self.lr);
        let hcw = e * hc;
        let mut xn = vec![0f64; m * hcw];
        let mut rr = vec![0f64; m * hc];
        for r in 0..m {
            for s in 0..hc {
                let o = r * hcw + s * e;
                let ss: f64 = res[o..o + e].iter().map(|x| x * x).sum::<f64>() / e as f64;
                let q = 1.0 / (ss + self.eps).sqrt();
                rr[r * hc + s] = q;
                for i in 0..e {
                    xn[o + i] = res[o + i] * q * self.norm[s * e + i] as f64;
                }
            }
        }
        let pd = mm_t(&xn, &self.wd, m, self.dn, hcw);
        let mut lo = vec![0f64; m * lr];
        let mut inj = vec![0f64; m * hc];
        for r in 0..m {
            for j in 0..lr {
                lo[r * lr + j] = silu(pd[r * self.dn + j] / hc as f64);
            }
            if self.inject {
                for s in 0..hc {
                    inj[r * hc + s] = pd[r * self.dn + lr + s] / hc as f64;
                }
            }
        }
        let gate = mm_t(&lo, &self.wu, m, hcw, lr);
        let mut mix = vec![0f64; m * e];
        for r in 0..m {
            for i in 0..e {
                let mut a = 0.0;
                for s in 0..hc {
                    let o = r * hcw + s * e + i;
                    a += xn[o] * sig(gate[o]);
                }
                mix[r * e + i] = a / hc as f64;
            }
        }
        HcFwd { xn, rr, pd, lo, inj, gate, mix }
    }
    fn bwd(&self, res: &[f64], f: &HcFwd, dmix: &[f64], dinj: Option<&[f64]>, m: usize) -> Vec<f64> {
        let (e, hc, lr) = (self.e, self.hc, self.lr);
        let hcw = e * hc;
        let mut dxn = vec![0f64; m * hcw];
        let mut dgate = vec![0f64; m * hcw];
        for r in 0..m {
            for s in 0..hc {
                for i in 0..e {
                    let o = r * hcw + s * e + i;
                    let sg = sig(f.gate[o]);
                    let dm = dmix[r * e + i] / hc as f64;
                    dxn[o] = dm * sg;
                    dgate[o] = dm * f.xn[o] * sg * (1.0 - sg);
                }
            }
        }
        let dlo = mm_n(&dgate, &self.wu, m, hcw, lr);
        let mut dpd = vec![0f64; m * self.dn];
        for r in 0..m {
            for j in 0..lr {
                dpd[r * self.dn + j] = dlo[r * lr + j] * dsilu(f.pd[r * self.dn + j] / hc as f64) / hc as f64;
            }
            if let Some(di) = dinj {
                for s in 0..hc {
                    dpd[r * self.dn + lr + s] = di[r * hc + s] / hc as f64;
                }
            }
        }
        let d2 = mm_n(&dpd, &self.wd, m, self.dn, hcw);
        let mut dres = vec![0f64; m * hcw];
        for r in 0..m {
            for s in 0..hc {
                let o = r * hcw + s * e;
                let q = f.rr[r * hc + s];
                let mut dot = 0.0;
                for i in 0..e {
                    dot += res[o + i] * self.norm[s * e + i] as f64 * (dxn[o + i] + d2[o + i]);
                }
                for i in 0..e {
                    let w = self.norm[s * e + i] as f64;
                    dres[o + i] = q * w * (dxn[o + i] + d2[o + i]) - res[o + i] * q * q * q * dot / e as f64;
                }
            }
        }
        dres
    }
}

fn check_hc(ctx: &Ctx, bwd: &Bwd, rep: &mut Report) -> Result<()> {
    println!("hc: hyper-connection mixer / combine backward (blk.0.hc_attn, output_hc) vs f64, + central differences");
    let dev = &*ctx.dev;
    let c = &ctx.c;
    let (e, hc) = (c.n_embd, c.hc);
    let hcw = c.hcw();
    let m = 6;
    let mut rng = Rng::new(21);
    for (pre, inject) in [("blk.0.hc_attn", true), ("blk.20.hc_ffn", true), ("output_hc", false)] {
        let mx = hcmix(ctx, pre, inject)?;
        let cpu = HcCpu::load(ctx, pre, inject)?;
        let res: Vec<f32> = (0..m * hcw).map(|i| (rng.normal() * (0.3 + (i % 7) as f64 * 0.2)) as f32).collect();
        let dmix = randv(&mut rng, m * e, 1.0);
        let dinj = randv(&mut rng, m * hc, 1.0);
        let res_t = up_f32(dev, &res, &[m, hcw])?;
        let dmix_t = up_f32(dev, &dmix, &[m, e])?;
        let dinj_t = up_f32(dev, &dinj, &[m, hc])?;
        let dres_t = Tensor::zeros(dev, DType::F32, &[m, hcw])?;
        bwd.hc_mix_bwd(&mx, &res_t, &dmix_t, if inject { Some(&dinj_t) } else { None }, m, &dres_t)?;
        let got = dl(dev, &dres_t, m * hcw)?;
        let res64 = f64v(&res);
        let f = cpu.fwd(&res64, m);
        let dinj64 = f64v(&dinj);
        let want = cpu.bwd(&res64, &f, &f64v(&dmix), if inject { Some(&dinj64[..]) } else { None }, m);
        rep.check(&format!("{pre} mix bwd dres: rel err"), rel(&got, &want), 2e-2);
        rep.check(&format!("{pre} mix bwd dres: 1 - cos"), 1.0 - cos(&got, &want), 1e-4);
        // forward recompute (hc_mix_fwd) vs f64
        let mix_t = Tensor::new(dev, DType::F32, &[m, e])?;
        let inj_t = Tensor::new(dev, DType::F32, &[m, hc])?;
        bwd.hc_mix_fwd(&mx, &res_t, m, &mix_t, if inject { Some(&inj_t) } else { None })?;
        rep.check(&format!("{pre} mix fwd (recompute) vs f64: rel err"), rel(&dl(dev, &mix_t, m * e)?, &f.mix), 2e-2);
        if inject {
            rep.check(&format!("{pre} inject fwd vs f64: rel err"), rel(&dl(dev, &inj_t, m * hc)?, &f.inj), 2e-2);
        }
        // central differences of the f64 forward: L = <dmix, mix> + <dinj, inj> along a random direction
        let d: Vec<f64> = (0..m * hcw).map(|_| rng.normal()).collect();
        let lval = |x: &[f64]| -> f64 {
            let ff = cpu.fwd(x, m);
            let mut l: f64 = ff.mix.iter().zip(&dmix).map(|(a, b)| a * *b as f64).sum();
            if inject {
                l += ff.inj.iter().zip(&dinj).map(|(a, b)| a * *b as f64).sum::<f64>();
            }
            l
        };
        let h = 1e-4;
        let xp: Vec<f64> = res64.iter().zip(&d).map(|(a, b)| a + h * b).collect();
        let xm: Vec<f64> = res64.iter().zip(&d).map(|(a, b)| a - h * b).collect();
        let fd = (lval(&xp) - lval(&xm)) / (2.0 * h);
        let an: f64 = want.iter().zip(&d).map(|(a, b)| a * b).sum();
        rep.check(&format!("{pre} f64 analytic vs central difference (|.|/(|g||d|))"), dd_err(fd, an, &want, &d), 1e-7);
        let gd: f64 = got.iter().zip(&d).map(|(a, b)| *a as f64 * b).sum();
        rep.check(&format!("{pre} GPU <dres, d> vs central difference (|.|/(|g||d|))"), dd_err(fd, gd, &want, &d), 1e-2);
        let _ = &f.lo;
    }
    // combine: res' = res + 2 sigmoid(inj) blk
    let dres = randv(&mut rng, m * hcw, 1.0);
    let blk = randv(&mut rng, m * e, 1.0);
    let inj = randv(&mut rng, m * hc, 1.0);
    let (dr_t, b_t, i_t) = (up_f32(dev, &dres, &[m, hcw])?, up_f32(dev, &blk, &[m, e])?, up_f32(dev, &inj, &[m, hc])?);
    let dblk_t = Tensor::new(dev, DType::F32, &[m, e])?;
    let dinj_t = Tensor::new(dev, DType::F32, &[m, hc])?;
    bwd.hc_combine_bwd(&dr_t, &b_t, &i_t, m, &dblk_t, &dinj_t)?;
    let mut dblk = vec![0f64; m * e];
    let mut dinj = vec![0f64; m * hc];
    for r in 0..m {
        for s in 0..hc {
            let sg = sig(inj[r * hc + s] as f64);
            let mut acc = 0.0;
            for i in 0..e {
                let g = dres[r * hcw + s * e + i] as f64;
                dblk[r * e + i] += 2.0 * sg * g;
                acc += g * blk[r * e + i] as f64;
            }
            dinj[r * hc + s] = 2.0 * sg * (1.0 - sg) * acc;
        }
    }
    rep.check("combine bwd dblk: rel err", rel(&dl(dev, &dblk_t, m * e)?, &dblk), 1e-5);
    rep.check("combine bwd dinj: rel err", rel(&dl(dev, &dinj_t, m * hc)?, &dinj), 1e-4);
    Ok(())
}

// ------------------------------------------------------------------------------------------------ MoE
struct MoeCpu {
    e: usize,
    f: usize,
    fs: usize,
    ne: usize,
    k: usize,
    router: Vec<f32>, // [ne, e]
    wsh: Vec<f32>,
    sg: Vec<f32>,
    su: Vec<f32>,
    sd: Vec<f32>,
    experts: BTreeMap<usize, (Vec<f32>, Vec<f32>)>, // expert -> (Wgu [2F, E], Wd [E, F])
}

struct MoeFwd {
    p: Vec<f64>,
}

impl MoeCpu {
    fn fwd(&self, x: &[f64], ids: &[i32], m: usize, keep: bool) -> (MoeFwd, Vec<f64>) {
        let (e, f, fs, ne, k) = (self.e, self.f, self.fs, self.ne, self.k);
        let mut p = vec![0f64; m * ne];
        let mut out = vec![0f64; m * e];
        for r in 0..m {
            let xr = &x[r * e..(r + 1) * e];
            let lg: Vec<f64> = (0..ne).map(|i| (0..e).map(|j| xr[j] * self.router[i * e + j] as f64).sum()).collect();
            let mx = lg.iter().cloned().fold(f64::MIN, f64::max);
            let z: f64 = lg.iter().map(|v| (v - mx).exp()).sum();
            for i in 0..ne {
                p[r * ne + i] = (lg[i] - mx).exp() / z;
            }
            let sel: Vec<usize> = (0..k).map(|q| ids[r * k + q] as usize).collect();
            let ssum: f64 = sel.iter().map(|&i| p[r * ne + i]).sum();
            for &ex in &sel {
                let w = p[r * ne + ex] / ssum;
                let (wgu, wd) = &self.experts[&ex];
                let gu: Vec<f64> = (0..2 * f).map(|j| (0..e).map(|q| xr[q] * wgu[j * e + q] as f64).sum()).collect();
                let h: Vec<f64> = (0..f).map(|j| silu(gu[j]) * gu[f + j]).collect();
                for i in 0..e {
                    out[r * e + i] += w * (0..f).map(|j| h[j] * wd[i * f + j] as f64).sum::<f64>();
                }
            }
            let sgv: Vec<f64> = (0..fs).map(|j| (0..e).map(|q| xr[q] * self.sg[j * e + q] as f64).sum()).collect();
            let suv: Vec<f64> = (0..fs).map(|j| (0..e).map(|q| xr[q] * self.su[j * e + q] as f64).sum()).collect();
            let hs: Vec<f64> = (0..fs).map(|j| silu(sgv[j]) * suv[j]).collect();
            let shg = sig((0..e).map(|q| xr[q] * self.wsh[q] as f64).sum());
            for i in 0..e {
                out[r * e + i] += shg * (0..fs).map(|j| hs[j] * self.sd[i * fs + j] as f64).sum::<f64>();
            }
        }
        let _ = keep;
        (MoeFwd { p }, out)
    }
    fn bwd(&self, x: &[f64], ids: &[i32], dout: &[f64], m: usize) -> Vec<f64> {
        let (e, f, fs, ne, k) = (self.e, self.f, self.fs, self.ne, self.k);
        let (fw, _) = self.fwd(x, ids, m, true);
        let rows: Vec<Vec<f64>> = par_map(m, |r| {
            let xr = &x[r * e..(r + 1) * e];
            let dr = &dout[r * e..(r + 1) * e];
            let mut dx = vec![0f64; e];
            let p = &fw.p[r * ne..(r + 1) * ne];
            let sel: Vec<usize> = (0..k).map(|q| ids[r * k + q] as usize).collect();
            let ssum: f64 = sel.iter().map(|&i| p[i]).sum();
            let mut dw = vec![0f64; k];
            for (q, &ex) in sel.iter().enumerate() {
                let w = p[ex] / ssum;
                let (wgu, wd) = &self.experts[&ex];
                let gu: Vec<f64> = (0..2 * f).map(|j| (0..e).map(|qq| xr[qq] * wgu[j * e + qq] as f64).sum()).collect();
                let h: Vec<f64> = (0..f).map(|j| silu(gu[j]) * gu[f + j]).collect();
                let y: Vec<f64> = (0..e).map(|i| (0..f).map(|j| h[j] * wd[i * f + j] as f64).sum()).collect();
                dw[q] = dr.iter().zip(&y).map(|(a, b)| a * b).sum();
                let dh: Vec<f64> = (0..f).map(|j| w * (0..e).map(|i| dr[i] * wd[i * f + j] as f64).sum::<f64>()).collect();
                let mut dgu = vec![0f64; 2 * f];
                for j in 0..f {
                    dgu[j] = dh[j] * gu[f + j] * dsilu(gu[j]);
                    dgu[f + j] = dh[j] * silu(gu[j]);
                }
                for j in 0..2 * f {
                    if dgu[j] != 0.0 {
                        for qq in 0..e {
                            dx[qq] += dgu[j] * wgu[j * e + qq] as f64;
                        }
                    }
                }
            }
            // router
            let wv: Vec<f64> = sel.iter().map(|&i| p[i] / ssum).collect();
            let sdw: f64 = (0..k).map(|q| dw[q] * wv[q]).sum();
            let mut dp = vec![0f64; ne];
            for (q, &ex) in sel.iter().enumerate() {
                dp[ex] = (dw[q] - sdw) / ssum;
            }
            let spd: f64 = (0..ne).map(|i| p[i] * dp[i]).sum();
            for i in 0..ne {
                let dlg = p[i] * (dp[i] - spd);
                if dlg != 0.0 {
                    for qq in 0..e {
                        dx[qq] += dlg * self.router[i * e + qq] as f64;
                    }
                }
            }
            // shared expert
            let sgv: Vec<f64> = (0..fs).map(|j| (0..e).map(|q| xr[q] * self.sg[j * e + q] as f64).sum()).collect();
            let suv: Vec<f64> = (0..fs).map(|j| (0..e).map(|q| xr[q] * self.su[j * e + q] as f64).sum()).collect();
            let hs: Vec<f64> = (0..fs).map(|j| silu(sgv[j]) * suv[j]).collect();
            let shg = sig((0..e).map(|q| xr[q] * self.wsh[q] as f64).sum());
            let sh: Vec<f64> = (0..e).map(|i| (0..fs).map(|j| hs[j] * self.sd[i * fs + j] as f64).sum()).collect();
            let dsl = dr.iter().zip(&sh).map(|(a, b)| a * b).sum::<f64>() * shg * (1.0 - shg);
            for q in 0..e {
                dx[q] += dsl * self.wsh[q] as f64;
            }
            let dhs: Vec<f64> = (0..fs).map(|j| shg * (0..e).map(|i| dr[i] * self.sd[i * fs + j] as f64).sum::<f64>()).collect();
            for j in 0..fs {
                let dg = dhs[j] * suv[j] * dsilu(sgv[j]);
                let du = dhs[j] * silu(sgv[j]);
                for q in 0..e {
                    dx[q] += dg * self.sg[j * e + q] as f64 + du * self.su[j * e + q] as f64;
                }
            }
            dx
        });
        rows.concat()
    }
}

fn check_moe(ctx: &Ctx, bwd: &Bwd, rep: &mut Report) -> Result<()> {
    println!("moe: MoE backward (router softmax/top-8 renorm, experts, shared expert + gate) on blk.0 vs f64");
    let dev = &*ctx.dev;
    let c = &ctx.c;
    let (e, k, ne) = (c.n_embd, c.n_used, c.n_expert);
    let l = 0;
    let mo = moe(ctx, l)?;
    let m = 12;
    let mut rng = Rng::new(31);
    let x: Vec<f32> = (0..m * e).map(|_| (rng.normal() * 0.7) as f32).collect();
    let dout = randv(&mut rng, m * e, 1.0);
    let x_t = up_f32(dev, &x, &[m, e])?;
    let dout_t = up_f32(dev, &dout, &[m, e])?;
    let dmix_t = Tensor::zeros(dev, DType::F32, &[m, e])?;
    let used = bwd.moe_bwd(&mo, &x_t, &dout_t, m, &dmix_t)?;
    let got = dl(dev, &dmix_t, m * e)?;
    // the GPU's routing (k_router)
    let ids_t = Tensor::new(dev, DType::I32, &[m * k])?;
    let wts_t = Tensor::new(dev, DType::F32, &[m * k])?;
    let shg_t = Tensor::new(dev, DType::F32, &[m])?;
    dev.launch("k_router", (m as u32, 1, 1), (256, 1, 1), (e * 4) as u32, &[Arg::Ptr(x_t.ptr), Arg::Ptr(mo.router_t.ptr), Arg::Ptr(mo.sh_gate.ptr), Arg::Ptr(ids_t.ptr), Arg::Ptr(wts_t.ptr), Arg::Ptr(shg_t.ptr), Arg::I32(e as i32), Arg::I32(ne as i32), Arg::I32(k as i32)])?;
    let ids: Vec<i32> = dev.dtoh_at(ids_t.ptr, m * k)?;
    // CPU weights: router, shared, the used experts' rows
    let p = |s: &str| format!("blk.{l}.{s}");
    let f = c.ff_exp;
    let mut experts = BTreeMap::new();
    for &ex in &ids {
        let ex = ex as usize;
        if experts.contains_key(&ex) {
            continue;
        }
        let (_, wg) = cpu_rows(&ctx.g, &p("ffn_gate_exps.weight"), ex * f, f)?;
        let (_, wu) = cpu_rows(&ctx.g, &p("ffn_up_exps.weight"), ex * f, f)?;
        let (_, wd) = cpu_rows(&ctx.g, &p("ffn_down_exps.weight"), ex * e, e)?;
        experts.insert(ex, ([wg, wu].concat(), wd));
    }
    let cpu = MoeCpu {
        e,
        f,
        fs: c.ff_sh,
        ne,
        k,
        router: ctx.g.f32(&p("ffn_gate_inp.weight"))?,
        wsh: ctx.g.f32(&p("ffn_gate_inp_shexp.weight"))?,
        sg: cpu_w(&ctx.g, &p("ffn_gate_shexp.weight"))?.2,
        su: cpu_w(&ctx.g, &p("ffn_up_shexp.weight"))?.2,
        sd: cpu_w(&ctx.g, &p("ffn_down_shexp.weight"))?.2,
        experts,
    };
    rep.info(format!("{m} rows, {used} experts used"));
    // routing agreement (CPU f64 top-8 vs GPU)
    let x64 = f64v(&x);
    let (fw, _) = cpu.fwd(&x64, &ids, m, false);
    let mut flips = 0;
    for r in 0..m {
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| fw.p[r * ne + b].partial_cmp(&fw.p[r * ne + a]).unwrap());
        let mut top: Vec<i32> = order[..k].iter().map(|&i| i as i32).collect();
        let mut g: Vec<i32> = ids[r * k..(r + 1) * k].to_vec();
        top.sort();
        g.sort();
        flips += (top != g) as usize;
    }
    rep.info(format!("rows whose f64 top-8 differs from the GPU's: {flips} (the reference uses the GPU's choice)"));
    let want = cpu.bwd(&x64, &ids, &f64v(&dout), m);
    rep.check("moe bwd dmix (all paths): rel err", rel(&got, &want), 2e-2);
    rep.check("moe bwd dmix: 1 - cos", 1.0 - cos(&got, &want), 2e-4);
    // central differences of the f64 forward (routing held fixed)
    let d: Vec<f64> = (0..m * e).map(|_| rng.normal()).collect();
    let lval = |xx: &[f64]| -> f64 { cpu.fwd(xx, &ids, m, false).1.iter().zip(&dout).map(|(a, b)| a * *b as f64).sum() };
    let h = 1e-4;
    let xp: Vec<f64> = x64.iter().zip(&d).map(|(a, b)| a + h * b).collect();
    let xm: Vec<f64> = x64.iter().zip(&d).map(|(a, b)| a - h * b).collect();
    let fd = (lval(&xp) - lval(&xm)) / (2.0 * h);
    let an: f64 = want.iter().zip(&d).map(|(a, b)| a * b).sum();
    rep.check("moe f64 analytic vs central difference (|.|/(|g||d|))", dd_err(fd, an, &want, &d), 1e-7);
    let gd: f64 = got.iter().zip(&d).map(|(a, b)| *a as f64 * b).sum();
    rep.check("moe GPU <dmix, d> vs central difference (|.|/(|g||d|))", dd_err(fd, gd, &want, &d), 1e-2);
    // the router backward alone (f32 path): random dw, dsl
    let dw = randv(&mut rng, m * k, 1.0);
    let dsl = randv(&mut rng, m, 1.0);
    let (dw_t, dsl_t) = (up_f32(dev, &dw, &[m * k])?, up_f32(dev, &dsl, &[m])?);
    let dx_t = Tensor::zeros(dev, DType::F32, &[m, e])?;
    dev.launch("k_router_bwd", (m as u32, 1, 1), (256, 1, 1), (e * 4) as u32, &[Arg::Ptr(x_t.ptr), Arg::Ptr(mo.router_t.ptr), Arg::Ptr(ids_t.ptr), Arg::Ptr(dw_t.ptr), Arg::Ptr(dsl_t.ptr), Arg::Ptr(mo.sh_gate.ptr), Arg::Ptr(dx_t.ptr), Arg::I32(e as i32), Arg::I32(ne as i32), Arg::I32(k as i32)])?;
    let mut want_r = vec![0f64; m * e];
    for r in 0..m {
        let pr = &fw.p[r * ne..(r + 1) * ne];
        let sel: Vec<usize> = (0..k).map(|q| ids[r * k + q] as usize).collect();
        let ssum: f64 = sel.iter().map(|&i| pr[i]).sum();
        let sdw: f64 = (0..k).map(|q| dw[r * k + q] as f64 * pr[sel[q]] / ssum).sum();
        let mut dp = vec![0f64; ne];
        for (q, &ex) in sel.iter().enumerate() {
            dp[ex] = (dw[r * k + q] as f64 - sdw) / ssum;
        }
        let spd: f64 = (0..ne).map(|i| pr[i] * dp[i]).sum();
        for i in 0..ne {
            let dlg = pr[i] * (dp[i] - spd);
            for q in 0..e {
                want_r[r * e + q] += dlg * cpu.router[i * e + q] as f64;
            }
        }
        for q in 0..e {
            want_r[r * e + q] += dsl[r] as f64 * cpu.wsh[q] as f64;
        }
    }
    rep.check("router bwd alone (softmax + renorm + shared gate logit): rel err", rel(&dl(dev, &dx_t, m * e)?, &want_r), 1e-4);
    Ok(())
}

// ------------------------------------------------------------------------------------------------ PLE
struct PleCpu {
    e: usize,
    hc: usize,
    eps: f64,
    wk: Vec<f32>,
    wq: Vec<f32>,
    wc: Vec<f32>,
    conv: Vec<f32>,
}
impl PleCpu {
    fn rms(&self, x: &[f64]) -> f64 {
        1.0 / (x.iter().map(|v| v * v).sum::<f64>() / self.e as f64 + self.eps).sqrt()
    }
    /// out = res + gated + silu(conv(rmsnorm(gated)))  ; also returns per (r,s) sc
    fn fwd(&self, key: &[f64], val: &[f64], res: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
        let (e, hc) = (self.e, self.hc);
        let hcw = e * hc;
        let mut gated = vec![0f64; m * hcw];
        let mut xn = vec![0f64; m * hcw];
        let mut scs = vec![0f64; m * hc];
        for r in 0..m {
            for s in 0..hc {
                let o = r * hcw + s * e;
                let rk = self.rms(&key[o..o + e]);
                let rq = self.rms(&res[o..o + e]);
                let sc: f64 = (0..e).map(|i| key[o + i] * rk * self.wk[s * e + i] as f64 * res[o + i] * rq * self.wq[s * e + i] as f64).sum::<f64>() / (e as f64).sqrt();
                scs[r * hc + s] = sc;
                let z = sc.signum() * sc.abs().max(1e-6).sqrt() * if sc == 0.0 { 0.0 } else { 1.0 };
                let gt = sig(z);
                for i in 0..e {
                    gated[o + i] = val[r * e + i] * gt;
                }
                let rg = self.rms(&gated[o..o + e]);
                for i in 0..e {
                    xn[o + i] = gated[o + i] * rg * self.wc[s * e + i] as f64;
                }
            }
        }
        let mut out = res.to_vec();
        for t in 0..m {
            for ch in 0..hcw {
                let x = |tt: isize| if tt >= 0 { xn[tt as usize * hcw + ch] } else { 0.0 };
                let w = &self.conv[ch * 4..ch * 4 + 4];
                let ti = t as isize;
                let o = w[0] as f64 * x(ti - 9) + w[1] as f64 * x(ti - 6) + w[2] as f64 * x(ti - 3) + w[3] as f64 * x(ti);
                out[t * hcw + ch] += gated[t * hcw + ch] + silu(o);
            }
        }
        (out, scs)
    }
    fn bwd(&self, key: &[f64], val: &[f64], res: &[f64], dout: &[f64], m: usize) -> Vec<f64> {
        let (e, hc) = (self.e, self.hc);
        let hcw = e * hc;
        // recompute
        let mut gated = vec![0f64; m * hcw];
        let mut xn = vec![0f64; m * hcw];
        let mut sv = vec![(0f64, 0f64, 0f64, 0f64); m * hc]; // (rk, rq, sc, gate)
        for r in 0..m {
            for s in 0..hc {
                let o = r * hcw + s * e;
                let rk = self.rms(&key[o..o + e]);
                let rq = self.rms(&res[o..o + e]);
                let sc: f64 = (0..e).map(|i| key[o + i] * rk * self.wk[s * e + i] as f64 * res[o + i] * rq * self.wq[s * e + i] as f64).sum::<f64>() / (e as f64).sqrt();
                let z = if sc == 0.0 { 0.0 } else { sc.signum() * sc.abs().max(1e-6).sqrt() };
                let gt = sig(z);
                sv[r * hc + s] = (rk, rq, sc, gt);
                for i in 0..e {
                    gated[o + i] = val[r * e + i] * gt;
                }
                let rg = self.rms(&gated[o..o + e]);
                for i in 0..e {
                    xn[o + i] = gated[o + i] * rg * self.wc[s * e + i] as f64;
                }
            }
        }
        let mut dxn = vec![0f64; m * hcw];
        for ch in 0..hcw {
            let w = &self.conv[ch * 4..ch * 4 + 4];
            let mut dov = vec![0f64; m];
            for t in 0..m {
                let x = |tt: isize| if tt >= 0 { xn[tt as usize * hcw + ch] } else { 0.0 };
                let ti = t as isize;
                let o = w[0] as f64 * x(ti - 9) + w[1] as f64 * x(ti - 6) + w[2] as f64 * x(ti - 3) + w[3] as f64 * x(ti);
                dov[t] = dout[t * hcw + ch] * dsilu(o);
            }
            for t in 0..m {
                let d = |tt: usize| if tt < m { dov[tt] } else { 0.0 };
                dxn[t * hcw + ch] = w[3] as f64 * d(t) + w[2] as f64 * d(t + 3) + w[1] as f64 * d(t + 6) + w[0] as f64 * d(t + 9);
            }
        }
        let mut dres = dout.to_vec();
        for r in 0..m {
            for s in 0..hc {
                let o = r * hcw + s * e;
                let (rk, rq, sc, gt) = sv[r * hc + s];
                let rg = self.rms(&gated[o..o + e]);
                let dot: f64 = (0..e).map(|i| gated[o + i] * self.wc[s * e + i] as f64 * dxn[o + i]).sum();
                let dgate: f64 = (0..e).map(|i| (dout[o + i] + rg * self.wc[s * e + i] as f64 * dxn[o + i] - gated[o + i] * rg.powi(3) * dot / e as f64) * val[r * e + i]).sum();
                let dz = dgate * gt * (1.0 - gt);
                let dsc = if sc.abs() > 1e-6 { dz * 0.5 / sc.abs().sqrt() } else { 0.0 };
                let a: Vec<f64> = (0..e).map(|i| self.wq[s * e + i] as f64 * dsc * key[o + i] * rk * self.wk[s * e + i] as f64 / (e as f64).sqrt()).collect();
                let ra: f64 = (0..e).map(|i| res[o + i] * a[i]).sum();
                for i in 0..e {
                    dres[o + i] += rq * a[i] - res[o + i] * rq.powi(3) * ra / e as f64;
                }
            }
        }
        dres
    }
}

fn check_ple(ctx: &Ctx, bwd: &Bwd, rep: &mut Report) -> Result<()> {
    let c = &ctx.c;
    let Some(pc) = c.ple.as_ref() else {
        println!("ple: the model has no PLE block");
        return Ok(());
    };
    println!("ple: PLE block backward (gate, conv-norm, dilated conv) on blk.{} vs f64, + central differences", pc.layer);
    let dev = &*ctx.dev;
    let (e, hc) = (c.n_embd, c.hc);
    let hcw = c.hcw();
    let p = ple(ctx, pc.layer)?;
    let w = p.key.k;
    let m = 24;
    let mut rng = Rng::new(41);
    // table rows of the right scale: real rows of the first tokens' n-gram hashes are not needed for an op check
    let pe: Vec<f32> = (0..m * w).map(|_| (rng.normal() * 0.05) as f32).collect();
    let key_t = Tensor::new(dev, DType::F32, &[m, hcw])?;
    let val_t = Tensor::new(dev, DType::F32, &[m, e])?;
    bwd.ple_project(&p, &pe, m, &key_t, &val_t)?;
    let key = dl(dev, &key_t, m * hcw)?;
    let val = dl(dev, &val_t, m * e)?;
    let res: Vec<f32> = (0..m * hcw).map(|_| (rng.normal() * 0.8) as f32).collect();
    let dout = randv(&mut rng, m * hcw, 1.0);
    let res_t = up_f32(dev, &res, &[m, hcw])?;
    let dres_t = up_f32(dev, &dout, &[m, hcw])?;
    let dsc_t = Tensor::new(dev, DType::F32, &[m * hc])?;
    bwd.ple_bwd(&p, &res_t, &key_t, &val_t, m, &dres_t, Some(&dsc_t))?;
    let got = dl(dev, &dres_t, m * hcw)?;
    let cpu = PleCpu { e, hc, eps: c.eps as f64, wk: ctx.g.f32(&format!("blk.{}.ple_norm_key.weight", pc.layer))?, wq: ctx.g.f32(&format!("blk.{}.ple_norm_query.weight", pc.layer))?, wc: ctx.g.f32(&format!("blk.{}.ple_norm_conv.weight", pc.layer))?, conv: ctx.g.f32(&format!("blk.{}.ple_conv1d.weight", pc.layer))? };
    let (k64, v64, r64, d64) = (f64v(&key), f64v(&val), f64v(&res), f64v(&dout));
    let want = cpu.bwd(&k64, &v64, &r64, &d64, m);
    rep.check("ple bwd dres (total): rel err", rel(&got, &want), 1e-4);
    // the query-path part alone (dres_in - dres_out), the part that is not the identity
    let gq: Vec<f32> = got.iter().zip(&dout).map(|(a, b)| a - b).collect();
    let wq: Vec<f64> = want.iter().zip(&d64).map(|(a, b)| a - b).collect();
    rep.check("ple bwd query-path part (dres_in - dres_out): rel err", rel(&gq, &wq), 1e-3);
    let (_, scs) = cpu.fwd(&k64, &v64, &r64, m);
    let small = scs.iter().filter(|s| s.abs() < 1e-3).count();
    rep.info(format!("gate scores |sc| range {:.2e} .. {:.2e} ({small} below 1e-3)", scs.iter().fold(f64::MAX, |a, b| a.min(b.abs())), scs.iter().fold(0f64, |a, b| a.max(b.abs()))));
    // central differences
    let d: Vec<f64> = (0..m * hcw).map(|_| rng.normal()).collect();
    let lval = |x: &[f64]| -> f64 { cpu.fwd(&k64, &v64, x, m).0.iter().zip(&d64).map(|(a, b)| a * b).sum() };
    let h = 1e-5;
    let xp: Vec<f64> = r64.iter().zip(&d).map(|(a, b)| a + h * b).collect();
    let xm: Vec<f64> = r64.iter().zip(&d).map(|(a, b)| a - h * b).collect();
    let fd = (lval(&xp) - lval(&xm)) / (2.0 * h);
    let an: f64 = want.iter().zip(&d).map(|(a, b)| a * b).sum();
    rep.check("ple f64 analytic vs central difference (|.|/(|g||d|))", dd_err(fd, an, &want, &d), 1e-7);
    // the near-zero gate region: a stream whose key is orthogonal to its query (sc = 0) gets no gate gradient
    let mut res2 = res.clone();
    {
        // row 0 stream 0: make res orthogonal to kn * wq (sc == 0 up to rounding) -> |sc| tiny
        let o = 0;
        let rk = cpu.rms(&k64[o..o + e]);
        let u: Vec<f64> = (0..e).map(|i| k64[o + i] * rk * cpu.wk[i] as f64 * cpu.wq[i] as f64).collect();
        let uu: f64 = u.iter().map(|x| x * x).sum();
        let ru: f64 = (0..e).map(|i| res2[o + i] as f64 * u[i]).sum();
        for i in 0..e {
            res2[o + i] = (res2[o + i] as f64 - ru / uu * u[i]) as f32;
        }
    }
    let res2_t = up_f32(dev, &res2, &[m, hcw])?;
    let dres2_t = up_f32(dev, &dout, &[m, hcw])?;
    bwd.ple_bwd(&p, &res2_t, &key_t, &val_t, m, &dres2_t, Some(&dsc_t))?;
    let dsc: Vec<f32> = dl(dev, &dsc_t, m * hc)?;
    let (_, scs2) = cpu.fwd(&k64, &v64, &f64v(&res2), m);
    let got2 = dl(dev, &dres2_t, m * hcw)?;
    let want2 = cpu.bwd(&k64, &v64, &f64v(&res2), &d64, m);
    rep.info(format!("near-zero case: f64 sc[0,0] = {:.2e}, GPU dsc[0,0] = {:.3e} (0 inside the 1e-6 clamp)", scs2[0], dsc[0]));
    rep.check("ple near-zero gate: dres rel err (other streams unaffected)", rel(&got2, &want2), 1e-3);
    Ok(())
}

// ------------------------------------------------------------------------------------------------ CE head
fn check_ce(ctx: &Ctx, bwd: &Bwd, rep: &mut Report) -> Result<()> {
    println!("ce: fused chunked LM head + masked CE backward (output.weight) vs f64 over the full vocab");
    let dev = &*ctx.dev;
    let c = &ctx.c;
    let e = c.n_embd;
    let out = lin(ctx, "output.weight")?;
    let vocab = out.n;
    let t = 12;
    let mut rng = Rng::new(51);
    let ids: Vec<u32> = (0..t).map(|_| (rng.next_u64() % vocab as u64) as u32).collect();
    let mask: Vec<u8> = (0..t).map(|i| (i >= 5 && i != 8) as u8).collect();
    let ex = Example { ids: ids.clone(), mask: mask.clone() };
    let x: Vec<f32> = (0..t * e).map(|_| (rng.normal() * 1.5) as f32).collect();
    let x_t = up_f32(dev, &x, &[t, e])?;
    let dx_t = Tensor::new(dev, DType::F32, &[t, e])?;
    let ntok_batch = 40.0f32;
    let ho = bwd.head_bwd(&out, &x_t, &ex, 1.0 / ntok_batch, &dx_t)?;
    let got = dl(dev, &dx_t, t * e)?;
    // f64 reference: logits of the trained rows over every vocab row (dequantized on the fly)
    let sel: Vec<usize> = (0..t - 1).filter(|&r| mask[r + 1] != 0).collect();
    let n = sel.len();
    let hx: Vec<Vec<f64>> = sel.iter().map(|&r| x[r * e..(r + 1) * e].iter().map(|&v| rb(v as f64) as f64).collect()).collect();
    let ti = ctx.g.tensor("output.weight")?;
    let data = ctx.g.data(ti);
    let ty = ti.ty;
    let logits: Vec<Vec<f64>> = par_map(vocab, |v| {
        let w: Vec<f64> = quant::dequant_row(ty, data, v, e).unwrap().into_iter().map(|q| rb(q as f64) as f64).collect();
        hx.iter().map(|h| h.iter().zip(&w).map(|(a, b)| a * b).sum()).collect()
    });
    let mut lse = vec![0f64; n];
    let mut ce = vec![0f64; n];
    for j in 0..n {
        let mx = (0..vocab).map(|v| logits[v][j]).fold(f64::MIN, f64::max);
        let s: f64 = (0..vocab).map(|v| (logits[v][j] - mx).exp()).sum();
        lse[j] = mx + s.ln();
        ce[j] = lse[j] - logits[ids[sel[j] + 1] as usize][j];
    }
    let scale = 1.0 / ntok_batch as f64;
    // dx[j] = sum_v g[j][v] w_v
    let parts: Vec<Vec<f64>> = par_map(64, |p| {
        let mut acc = vec![0f64; n * e];
        let (a, b) = (p * vocab / 64, (p + 1) * vocab / 64);
        for v in a..b {
            let w: Vec<f64> = quant::dequant_row(ty, data, v, e).unwrap().into_iter().map(|q| rb(q as f64) as f64).collect();
            for j in 0..n {
                let g = scale * ((logits[v][j] - lse[j]).exp() - if ids[sel[j] + 1] as usize == v { 1.0 } else { 0.0 });
                for (o, wv) in acc[j * e..(j + 1) * e].iter_mut().zip(&w) {
                    *o += g * wv;
                }
            }
        }
        acc
    });
    let mut want = vec![0f64; t * e];
    for pt in &parts {
        for j in 0..n {
            for i in 0..e {
                want[sel[j] * e + i] += pt[j * e + i];
            }
        }
    }
    rep.check("ce per trained row vs f64: rel err", rel(&ho.ce, &ce), 1e-5);
    rep.check("ce loss_sum vs f64: rel err", ((ho.loss_sum - ce.iter().sum::<f64>()) / ce.iter().sum::<f64>()).abs(), 1e-5);
    rep.check("head dx (masked, / N) vs f64: rel err", rel(&got, &want), 1e-2);
    rep.check("head dx: 1 - cos", 1.0 - cos(&got, &want), 1e-4);
    let untrained: f32 = (0..t).filter(|&r| r == t - 1 || mask[r + 1] == 0).map(|r| got[r * e..(r + 1) * e].iter().map(|v| v.abs()).sum::<f32>()).sum();
    rep.check("head dx on untrained rows (sum |.|)", untrained as f64, 0.0);
    // directional derivative of the f64 loss vs GPU gradient: L(x) = sum ce / N
    let d: Vec<f64> = (0..t * e).map(|_| rng.normal()).collect();
    let an: f64 = want.iter().zip(&d).map(|(a, b)| a * b).sum();
    let gd: f64 = got.iter().zip(&d).map(|(a, b)| *a as f64 * b).sum();
    rep.check("head <dx, d> GPU vs f64 analytic", ((gd - an) / an.abs()).abs(), 1e-2);
    Ok(())
}

// ------------------------------------------------------------------------------------------------ optimizer
fn check_optim(ctx: &Ctx, rep: &mut Report) -> Result<()> {
    println!("optim: AdamW, sum of squares, LoRA bf16 casts vs f64");
    let dev = &*ctx.dev;
    let n = 100_003;
    let mut rng = Rng::new(61);
    let p0: Vec<f32> = (0..n).map(|_| rng.normal() as f32 * 0.1).collect();
    let p_t = up_f32(dev, &p0, &[n])?;
    let g_t = Tensor::new(dev, DType::F32, &[n])?;
    let m_t = Tensor::zeros(dev, DType::F32, &[n])?;
    let v_t = Tensor::zeros(dev, DType::F32, &[n])?;
    let (mut p, mut m, mut v) = (f64v(&p0), vec![0f64; n], vec![0f64; n]);
    let (lr, wd, b1, b2, eps, gs) = (2e-4f32, 0.01f32, 0.9f32, 0.999f32, 1e-8f32, 0.5f32);
    for step in 1..=4 {
        let g: Vec<f32> = (0..n).map(|_| rng.normal() as f32 * 0.01).collect();
        dev.htod_at(g_t.ptr, bytes_of(&g))?;
        if step == 1 {
            let ss = optim::sumsq(dev, g_t.ptr, n)?;
            let want: f64 = g.iter().map(|&x| x as f64 * x as f64).sum();
            rep.check("sumsq vs f64: rel err", ((ss - want) / want).abs(), 1e-5);
        }
        optim::adamw(dev, p_t.ptr, g_t.ptr, m_t.ptr, v_t.ptr, n, lr, b1, b2, eps, wd, step, gs)?;
        let bc1 = 1.0 - (b1 as f64).powi(step as i32);
        let bc2 = 1.0 - (b2 as f64).powi(step as i32);
        for i in 0..n {
            let gi = g[i] as f64 * gs as f64;
            m[i] = b1 as f64 * m[i] + (1.0 - b1 as f64) * gi;
            v[i] = b2 as f64 * v[i] + (1.0 - b2 as f64) * gi * gi;
            p[i] = p[i] * (1.0 - lr as f64 * wd as f64) - lr as f64 * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps as f64);
        }
    }
    let gp = dl(dev, &p_t, n)?;
    let upd: Vec<f64> = p.iter().zip(&p0).map(|(a, b)| a - *b as f64).collect();
    let gupd: Vec<f32> = gp.iter().zip(&p0).map(|(a, b)| a - b).collect();
    rep.check("AdamW 4 steps: update rel err", rel(&gupd, &upd), 1e-4);
    rep.check("AdamW clears the gradient (sum |g|)", dl(dev, &g_t, n)?.iter().map(|x| x.abs() as f64).sum(), 0.0);
    // casts: A, A^T, sB, (sB)^T bitwise
    let (_, ld) = layer_ids(&ctx.c);
    let set = LoraSet::new(dev, &ctx.g, &[(ld, "ssm_beta_alpha".to_string())], 16, 40.0, 1)?;
    let mut pv = set.p.to_f32_vec(dev)?;
    for x in pv.iter_mut() {
        *x = rng.normal() as f32;
    }
    dev.htod_at(set.p.ptr, bytes_of(&pv))?;
    set.cast(dev)?;
    let t = &set.targets[0];
    let r = 16;
    let s = set.scale();
    let mt = &set.mats[0];
    let (a, at, b, bt): (Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>) = (dev.dtoh_at(mt.a.ptr, r * t.k)?, dev.dtoh_at(mt.at.ptr, r * t.k)?, dev.dtoh_at(mt.b.ptr, r * t.n)?, dev.dtoh_at(mt.bt.ptr, r * t.n)?);
    let mut bad = 0;
    for q in 0..r {
        for j in 0..t.k {
            let want = bf16_bits(pv[t.off_a + q * t.k + j]);
            bad += (a[q * t.k + j] != want) as usize + (at[j * r + q] != want) as usize;
        }
    }
    for i in 0..t.n {
        for q in 0..r {
            let want = bf16_bits(pv[t.off_b + i * r + q] * s);
            bad += (b[i * r + q] != want) as usize + (bt[q * t.n + i] != want) as usize;
        }
    }
    rep.check("LoRA casts A, A^T, sB, (sB)^T: mismatches", bad as f64, 0.0);
    Ok(())
}

// ------------------------------------------------------------------------------------------------ bench
fn time_ms<F: FnMut() -> Result<()>>(dev: &Device, reps: usize, mut f: F) -> Result<f64> {
    f()?;
    dev.sync()?;
    let t0 = Instant::now();
    for _ in 0..reps {
        f()?;
    }
    dev.sync()?;
    Ok(t0.elapsed().as_secs_f64() * 1e3 / reps as f64)
}

fn bench(ctx: &Ctx, t: usize) -> Result<()> {
    let _lock = GpuLock::take(Path::new(LOCK), "P3b bwd_check_ops bench")?;
    let dev = &*ctx.dev;
    let c = &ctx.c;
    let (e, hc, hcw) = (c.n_embd, c.hc, c.hcw());
    let (la, ld) = layer_ids(c);
    gpu::pool_reset_high(dev);
    let base = gpu::pool_used(dev).0;
    let bwd = Bwd::new(&ctx.dev, c, t)?;
    println!("bench at T = {t}: backward scratch {:.0} MiB", bwd.scratch_bytes() as f64 / 1048576.0);
    let mut rng = Rng::new(71);
    let reps = 5;
    let mut rows: Vec<(String, f64)> = Vec::new();
    // frozen dX, every trunk linear type at real shapes
    let names = [
        format!("blk.{ld}.attn_qkv_gate.weight"),
        format!("blk.{ld}.ssm_beta_alpha.weight"),
        format!("blk.{ld}.ssm_out.weight"),
        format!("blk.{la}.attn_q.weight"),
        format!("blk.{la}.attn_k.weight"),
        format!("blk.{la}.attn_v.weight"),
        format!("blk.{la}.attn_output.weight"),
        "blk.0.ffn_gate_shexp.weight".into(),
        "blk.0.ffn_down_shexp.weight".into(),
        "blk.0.hc_attn_up.weight".into(),
    ];
    let big_dy = Tensor::new(dev, DType::BF16, &[t * 12288])?;
    dev.memset_at(big_dy.ptr, big_dy.bytes())?;
    let big_dx = Tensor::new(dev, DType::F32, &[t * 8192])?;
    let deq = Tensor::new(dev, DType::BF16, &[12288 * 2048])?;
    let wts = Tensor::new(dev, DType::BF16, &[12288 * 2048])?;
    for name in &names {
        let l = lin(ctx, name)?;
        let ty = ctx.g.tensor(name)?.ty.name();
        let ms = time_ms(dev, reps, || bwd.dx_frozen(&l, &big_dy, t, &big_dx, true))?;
        let mt = time_ms(dev, reps, || dequant_t(dev, &l, 0, l.n, &view(&wts, DType::BF16, &[l.k, l.n]), l.n, 0))?;
        // forward GEMM of the same linear for comparison
        let fx = view(&big_dy, DType::BF16, &[t, l.k]);
        let fo = view(&big_dx, DType::F32, &[t, l.n.min(8192)]);
        let mf = if l.n <= 8192 { time_ms(dev, reps, || { let w = l.bf16(dev, &deq)?; ops::gemm_bf16(dev, &fx, &w, None, ops::Act::None, Epi::Store, &fo) })? } else { f64::NAN };
        rows.push((format!("dx_frozen {name} [{ty}] {}x{} (of which dequant_t {:.3} ms; forward dequant+GEMM {:.3} ms)", l.n, l.k, mt, mf), ms));
    }
    drop(deq);
    drop(wts);
    // LoRA backward on the widest target
    let set = LoraSet::new(dev, &ctx.g, &[(ld, "attn_qkv_gate".to_string()), (la, "attn_q".to_string())], 16, 16.0, 1)?;
    let lx = view(&big_dy, DType::BF16, &[t, 2048]);
    for ti in 0..2 {
        let tg = &set.targets[ti];
        let ms = time_ms(dev, reps, || bwd.lora_bwd(&set, ti, &lx, &big_dy, t, &big_dx))?;
        rows.push((format!("lora_bwd blk.{}.{} r16 (dB, dA, dx)", tg.layer, tg.name), ms));
    }
    // hc
    let mx = hcmix(ctx, "blk.0.hc_attn", true)?;
    let res: Vec<f32> = (0..t * hcw).map(|_| rng.normal() as f32).collect();
    let res_t = up_f32(dev, &res, &[t, hcw])?;
    let dmix = Tensor::new(dev, DType::F32, &[t, e])?;
    dev.htod_at(dmix.ptr, bytes_of(&randv(&mut rng, t * e, 1.0)))?;
    let dinj = Tensor::zeros(dev, DType::F32, &[t, hc])?;
    let dres = Tensor::zeros(dev, DType::F32, &[t, hcw])?;
    rows.push(("hc_mix_bwd (recompute + backward, one mixer)".into(), time_ms(dev, reps, || bwd.hc_mix_bwd(&mx, &res_t, &dmix, Some(&dinj), t, &dres))?));
    let mixo = Tensor::new(dev, DType::F32, &[t, e])?;
    let injo = Tensor::new(dev, DType::F32, &[t, hc])?;
    rows.push(("hc_mix_fwd (recompute only)".into(), time_ms(dev, reps, || bwd.hc_mix_fwd(&mx, &res_t, t, &mixo, Some(&injo)))?));
    let dblk = Tensor::new(dev, DType::F32, &[t, e])?;
    rows.push(("hc_combine_bwd".into(), time_ms(dev, reps, || bwd.hc_combine_bwd(&res_t, &dmix, &injo, t, &dblk, &dinj))?));
    drop(mx);
    // MoE, two layers
    for l in [0usize, 20] {
        let mo = moe(ctx, l)?;
        let x: Vec<f32> = (0..t * e).map(|_| (rng.normal() * 0.7) as f32).collect();
        let x_t = up_f32(dev, &x, &[t, e])?;
        let dm = Tensor::zeros(dev, DType::F32, &[t, e])?;
        let mut used = 0;
        let ms = time_ms(dev, 3, || {
            used = bwd.moe_bwd(&mo, &x_t, &dmix, t, &dm)?;
            Ok(())
        })?;
        rows.push((format!("moe_bwd blk.{l} ({used} experts used)"), ms));
    }
    // PLE
    if let Some(pc) = c.ple.as_ref() {
        let p = ple(ctx, pc.layer)?;
        let w = p.key.k;
        let pe: Vec<f32> = (0..t * w).map(|_| (rng.normal() * 0.05) as f32).collect();
        let key = Tensor::new(dev, DType::F32, &[t, hcw])?;
        let val = Tensor::new(dev, DType::F32, &[t, e])?;
        rows.push(("ple_project (key/value recompute from host rows)".into(), time_ms(dev, reps, || bwd.ple_project(&p, &pe, t, &key, &val))?));
        rows.push(("ple_bwd".into(), time_ms(dev, reps, || bwd.ple_bwd(&p, &res_t, &key, &val, t, &dres, None))?));
    }
    // head
    let out = lin(ctx, "output.weight")?;
    let ids: Vec<u32> = (0..t).map(|_| (rng.next_u64() % out.n as u64) as u32).collect();
    let mask: Vec<u8> = vec![1; t];
    let ex = Example { ids, mask };
    let hx = Tensor::new(dev, DType::F32, &[t, e])?;
    dev.htod_at(hx.ptr, bytes_of(&randv(&mut rng, t * e, 1.0)))?;
    let hdx = Tensor::new(dev, DType::F32, &[t, e])?;
    rows.push((format!("head_bwd ({} trained rows: 2 vocab passes)", t - 1), time_ms(dev, 3, || bwd.head_bwd(&out, &hx, &ex, 1.0 / t as f32, &hdx).map(|_| ()))?));
    let (_, high) = gpu::pool_used(dev);
    for (n, ms) in &rows {
        println!("  {:>9.3} ms  {n}", ms);
    }
    println!("VRAM: backward scratch {:.0} MiB; peak of this process's allocations during the bench {:.0} MiB (weights loaded for the bench included, base {:.0} MiB)", bwd.scratch_bytes() as f64 / 1048576.0, high as f64 / 1048576.0, base as f64 / 1048576.0);
    Ok(())
}

// ------------------------------------------------------------------------------------------------ main
fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let cmd = a.get(1).cloned().unwrap_or_default();
    let mut model: Option<String> = None;
    let mut len = 2048usize;
    let mut full = false;
    let mut no_lock = false;
    let mut i = 2;
    while i < a.len() {
        match a[i].as_str() {
            "--model" => {
                model = a.get(i + 1).cloned();
                i += 2;
            }
            "--len" => {
                len = a.get(i + 1).context("--len N")?.parse()?;
                i += 2;
            }
            "--full" => {
                full = true;
                i += 1;
            }
            "--no-lock" => {
                no_lock = true;
                i += 1;
            }
            o => bail!("unexpected argument {o:?}"),
        }
    }
    let model = model.unwrap_or_else(|| r"C:\Users\steph\bin\models\MouseWurX\Qwen4-35B-A3B-Uncensored-GGUF\Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf".to_string());
    let _ = no_lock;
    let dev = gpu::device()?;
    let g = Arc::new(Gguf::open(&PathBuf::from(&model))?);
    let c = Config::from_gguf(&g)?;
    let ctx = Ctx { dev: dev.clone(), g, c: c.clone() };
    let mut rep = Report { fails: 0, lines: Vec::new() };
    let t0 = Instant::now();
    let small = || Bwd::new(&dev, &c, 64);
    match cmd.as_str() {
        "types" => check_types(&ctx)?,
        "quant-t" => check_quant_t(&ctx, &mut rep)?,
        "dx" => check_dx(&ctx, &small()?, &mut rep)?,
        "lora" => check_lora(&ctx, &small()?, &mut rep)?,
        "export" => check_export(&ctx, &mut rep, if full { Some(&model) } else { None })?,
        "hc" => check_hc(&ctx, &small()?, &mut rep)?,
        "moe" => check_moe(&ctx, &small()?, &mut rep)?,
        "ple" => check_ple(&ctx, &small()?, &mut rep)?,
        "ce" => check_ce(&ctx, &small()?, &mut rep)?,
        "optim" => check_optim(&ctx, &mut rep)?,
        "all" => {
            let b = small()?;
            check_quant_t(&ctx, &mut rep)?;
            check_dx(&ctx, &b, &mut rep)?;
            check_lora(&ctx, &b, &mut rep)?;
            check_export(&ctx, &mut rep, None)?;
            check_hc(&ctx, &b, &mut rep)?;
            check_moe(&ctx, &b, &mut rep)?;
            check_ple(&ctx, &b, &mut rep)?;
            check_ce(&ctx, &b, &mut rep)?;
            check_optim(&ctx, &mut rep)?;
        }
        "bench" => bench(&ctx, len)?,
        _ => bail!("usage: bwd_check_ops all|types|quant-t|dx|lora|export|hc|moe|ple|ce|optim|bench --model GGUF (see the source header)"),
    }
    let (_, high) = gpu::pool_used(&dev);
    println!("{} checks failed; {:.1}s; peak device allocations {:.0} MiB", rep.fails, t0.elapsed().as_secs_f64(), high as f64 / 1048576.0);
    if rep.fails > 0 {
        std::process::exit(1);
    }
    Ok(())
}
