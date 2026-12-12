//! Developer checks for loki-scribe (not shipped): tokenizer ids, quantized GEMV/dequant kernels against the CPU
//! reference, and per-layer hidden-state dumps for comparison with an independent implementation.
//!   scribe_check tokenize MODEL.gguf TEXT
//!   scribe_check quant MODEL.gguf TENSOR [M]
//!   scribe_check logits MODEL.gguf TOKEN_IDS(comma separated) [TOPK]
//!   scribe_check lora-op MODEL.gguf LORA[:SCALE]...      LoRA'd projections (GEMM + GEMV) vs an f64 CPU reference
//!   scribe_check lora MODEL.gguf LORA ZERO_B_LORA         model-level LoRA checks (bit-identity, paths, MTP)
//!   (test LoRAs: ref/make_test_lora.py)
use anyhow::{bail, Context, Result};
use loki_scribe::cuda::Device;
use loki_scribe::gguf::Gguf;
use loki_scribe::quant::{self, Act, Linear};
use loki_scribe::tensor::{DType, Tensor};
use loki_scribe::tokenizer::Tokenizer;
use std::path::Path;
use std::sync::Arc;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("tokenize") => {
            let g = Gguf::open(Path::new(&a[2]))?;
            let t = Tokenizer::from_gguf(&g)?;
            let text = a[3].replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r");
            let ids = t.encode(&text);
            println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
            Ok(())
        }
        Some("quant") => quant_check(&a[2], &a[3], a.get(4).and_then(|m| m.parse().ok()).unwrap_or(3)),
        Some("bench") => bench(&a[2], &a[3..]),
        Some("logits") => logits(&a[2], &a[3], a.get(4).and_then(|m| m.parse().ok()).unwrap_or(10)),
        Some("lora-op") => lora_op(&a[2], &a[3..]),
        Some("lora") => lora_model(&a[2], &a[3], &a[4]),
        _ => bail!("usage: scribe_check tokenize|quant|bench|logits|lora-op|lora ..."),
    }
}

/// GEMV (q8 activations) and dequant+bf16 GEMM of one weight against an f64 CPU reference.
fn quant_check(model: &str, name: &str, m: usize) -> Result<()> {
    let dev = Device::new(0)?;
    loki_scribe::ops::init(&dev)?;
    let g = Gguf::open(Path::new(model))?;
    let t = g.tensor(name)?;
    let (n, k) = t.rows_cols();
    println!("{name}: {} [{n} x {k}]", t.ty.name());
    let w = quant::dequant_cpu(t.ty, g.data(t), n * k)?;
    let lin = Linear::load(&dev, &g, name)?;
    let mut x = vec![0f32; m * k];
    let mut s = 12345u64;
    for v in x.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
    }
    let nn = n.min(4096);
    let mut refv = vec![0f64; m * nn];
    for mi in 0..m {
        for r in 0..nn {
            let mut acc = 0f64;
            for c in 0..k {
                acc += x[mi * k + c] as f64 * w[r * k + c] as f64;
            }
            refv[mi * nn + r] = acc;
        }
    }
    let report = |what: &str, got: &[f32], ld: usize| {
        let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
        for mi in 0..m {
            for r in 0..nn {
                let d = got[mi * ld + r] as f64 - refv[mi * nn + r];
                num += d * d;
                den += refv[mi * nn + r] * refv[mi * nn + r];
                mx = mx.max(d.abs());
            }
        }
        println!("  {what:<8} rel_rms {:.2e}  max_abs {:.3e}", (num / den).sqrt(), mx);
    };
    let xt = Tensor::from_f32(&dev, &x, &[m, k])?;
    let xq = Tensor::new(&dev, DType::I8, &[m * k])?;
    let xd = Tensor::new(&dev, DType::F32, &[m * k / 32])?;
    quant::quant_q8(&dev, &xt, m, k, &xq, &xd)?;
    let out = Tensor::new(&dev, DType::F32, &[m, n])?;
    lin.gemv(&dev, &Act { x: &xt, xq: &xq, xd: &xd }, m, &out, false)?;
    report("gemv", &out.to_f32_vec(&dev)?, n);
    let deq = Tensor::new(&dev, DType::BF16, &[n * k])?;
    let wb = lin.bf16(&dev, &deq)?;
    let wv = wb.to_f32_vec(&dev)?;
    let mut werr = 0f64;
    for i in 0..(nn * k) {
        werr = werr.max(((wv[i] - w[i]) / (w[i].abs() + 1e-3)).abs() as f64);
    }
    println!("  dequant  max rel {:.2e} (bf16 rounding ~4e-3)", werr);
    let xb_v: Vec<u16> = x.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect();
    let xb = Tensor::from_bf16(&dev, &xb_v, &[m, k])?;
    lin.gemm(&dev, &xb, &out, loki_scribe::ops::Epi::Store, &deq)?;
    report("gemm", &out.to_f32_vec(&dev)?, n);
    Ok(())
}

/// Run a token sequence through the model (prefill) and print the top logits of the last position, then
/// greedy-continue a few tokens through the decode path. TOKEN_IDS is a comma list or @FILE (ids separated by commas
/// or whitespace). SCRIBE_CHUNK=N prefills in chunks of N rows (default: the model's chunk; <= 8 = the GEMV path),
/// SCRIBE_CTX sets the context (default 8192).
fn logits(model: &str, ids: &str, topk: usize) -> Result<()> {
    let dev = Device::new(0)?;
    loki_scribe::ops::init(&dev)?;
    let g = Arc::new(Gguf::open(Path::new(model))?);
    let tok = Tokenizer::from_gguf(&g)?;
    let ctx: usize = std::env::var("SCRIBE_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
    let m = loki_scribe::decoder::Decoder::load(dev.clone(), g.clone(), ctx, &|_, _| {})?;
    let text = match ids.strip_prefix('@') {
        Some(f) => std::fs::read_to_string(f).with_context(|| format!("reading {f}"))?,
        None => ids.to_string(),
    };
    let ids: Vec<u32> = text.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.trim().parse().context("token id")).collect::<Result<_>>()?;
    let e = m.n_embd();
    let mut st = m.new_state(ids.len() + 64)?;
    let mut x = vec![0f32; ids.len() * e];
    for (i, t) in ids.iter().enumerate() {
        m.embed(*t, &mut x[i * e..(i + 1) * e])?;
    }
    let pos: Vec<[i64; 3]> = (0..ids.len() as i64).map(|p| [p, p, p]).collect();
    let toks: Vec<Option<u32>> = ids.iter().map(|t| Some(*t)).collect();
    let chunk: usize = std::env::var("SCRIBE_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(m.prefill_chunk());
    let t0 = std::time::Instant::now();
    let mut lg = Vec::new();
    let mut r0 = 0;
    while r0 < ids.len() {
        let r1 = (r0 + chunk).min(ids.len());
        if let Some(l) = m.forward(&x[r0 * e..r1 * e], &toks[r0..r1], &pos[r0..r1], &mut [&mut st], true, r1 == ids.len(), false)? {
            lg = l;
        }
        r0 = r1;
    }
    dev.sync()?;
    println!("prefill {} tokens: {:.3}s", ids.len(), t0.elapsed().as_secs_f64());
    let show = |lg: &[f32]| {
        let mut idx: Vec<usize> = (0..lg.len()).collect();
        idx.sort_by(|a, b| lg[*b].partial_cmp(&lg[*a]).unwrap());
        let mx = lg[idx[0]];
        let z: f64 = lg.iter().map(|v| ((v - mx) as f64).exp()).sum();
        for &i in idx.iter().take(topk) {
            println!("  {:>7} {:>9.4}  p={:.4}  {:?}", i, lg[i], ((lg[i] - mx) as f64).exp() / z, tok.decode(&[i as u32]));
        }
        idx[0] as u32
    };
    let mut next = show(&lg);
    let mut out = vec![next];
    let mut p = ids.len() as i64;
    let t1 = std::time::Instant::now();
    for _ in 0..16 {
        let mut x = vec![0f32; e];
        m.embed(next, &mut x)?;
        let lg = m.forward(&x, &[Some(next)], &[[p, p, p]], &mut [&mut st], false, true, false)?.unwrap();
        p += 1;
        let mut best = 0;
        for i in 0..lg.len() {
            if lg[i] > lg[best] {
                best = i;
            }
        }
        next = best as u32;
        out.push(next);
    }
    dev.sync()?;
    println!("decode 16 tokens: {:.1} ms/token", t1.elapsed().as_secs_f64() * 1000.0 / 16.0);
    println!("greedy: {:?}", tok.decode(&out));
    println!("ids: {:?}", out);
    Ok(())
}

/// GEMV bandwidth per weight and batch size.
fn bench(model: &str, names: &[String]) -> Result<()> {
    let dev = Device::new(0)?;
    loki_scribe::ops::init(&dev)?;
    let g = Gguf::open(Path::new(model))?;
    for name in names {
        let lin = Linear::load(&dev, &g, name)?;
        let (n, k) = (lin.n, lin.k);
        let xt = Tensor::zeros(&dev, DType::F32, &[8, k])?;
        let xq = Tensor::zeros(&dev, DType::I8, &[8 * k])?;
        let xd = Tensor::zeros(&dev, DType::F32, &[8 * k / 32])?;
        let out = Tensor::new(&dev, DType::F32, &[8, n])?;
        let mut line = format!("{name:<28} {:?} {n}x{k} {:.1} MB:", lin.kind, lin.bytes() as f64 / 1e6);
        for m in [1usize, 2, 4, 8] {
            let a = Act { x: &xt, xq: &xq, xd: &xd };
            lin.gemv(&dev, &a, m, &out, false)?;
            dev.sync()?;
            let reps = 50;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                lin.gemv(&dev, &a, m, &out, false)?;
            }
            dev.sync()?;
            let s = t.elapsed().as_secs_f64() / reps as f64;
            line += &format!("  M{m} {:.0}us {:.0}GB/s", s * 1e6, lin.bytes() as f64 / s / 1e9);
        }
        println!("{line}");
    }
    Ok(())
}

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// rel_rms and max_abs of got - want over the given elements.
fn err(got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let d = *g as f64 - w;
        num += d * d;
        den += w * w;
        mx = mx.max(d.abs());
    }
    ((num / den.max(1e-300)).sqrt(), mx)
}

/// For each tensor kind in the LoRA files (its first layer), the LoRA'd projection on the prefill GEMM path and the
/// decode GEMV path against x (W_deq + sum_f scale_f (alpha_f / r_f) B_f A_f)^T in f64 (W dequantized on the CPU).
/// Several files stack (their ranks are concatenated, as `--lora` does).
fn lora_op(model: &str, specs: &[String]) -> Result<()> {
    use loki_scribe::lora::{self, LoraSpec, LoraW};
    const TOL_GEMM: f64 = 1e-2;
    const TOL_GEMV: f64 = 3e-2;
    const TOL_DELTA: f64 = 1e-2;
    let dev = Device::new(0)?;
    loki_scribe::ops::init(&dev)?;
    let g = Gguf::open(Path::new(model))?;
    let specs: Vec<LoraSpec> = specs.iter().map(|s| LoraSpec::parse(s)).collect::<Result<_>>()?;
    let files: Vec<lora::LoraFile> = specs.iter().map(|s| lora::read(&s.path)).collect::<Result<_>>()?;
    // first layer of each kind in the first file
    let mut kinds: Vec<(usize, String)> = Vec::new();
    for p in &files[0].pairs {
        if !kinds.iter().any(|(_, n)| *n == p.name) {
            kinds.push((p.layer, p.name.clone()));
        }
    }
    let mut fails = 0;
    for (layer, name) in kinds {
        let wname = format!("blk.{layer}.{name}.weight");
        let t = g.tensor(&wname)?;
        let (n, k) = t.rows_cols();
        let w = quant::dequant_cpu(t.ty, g.data(t), n * k)?;
        // padded to N % 8 == 0 as the model keeps it (hc down projections have 260 rows)
        let lin = Linear::load(&dev, &g, &wname)?.pad_rows(&dev, (n + 7) / 8 * 8)?;
        let pieces: Vec<(&[f32], &[f32], usize, f32)> = files
            .iter()
            .zip(&specs)
            .filter_map(|(f, s)| f.pairs.iter().find(|p| p.layer == layer && p.name == name).map(|p| (&p.a[..], &p.b[..], p.r, s.scale * f.ratio(p))))
            .collect();
        let lw = LoraW::build(&dev, &pieces, k, n, lin.n)?;
        let rsum: usize = pieces.iter().map(|p| p.2).sum();
        // outputs checked: all, or the first and last 1024
        let cols: Vec<usize> = if n <= 2048 { (0..n).collect() } else { (0..1024).chain(n - 1024..n).collect() };
        let refs = |x: &[f32], m: usize| -> (Vec<f64>, Vec<f64>) {
            let (mut base, mut delta) = (Vec::with_capacity(m * cols.len()), Vec::with_capacity(m * cols.len()));
            for mi in 0..m {
                let xr = &x[mi * k..(mi + 1) * k];
                // t_f = A_f x per piece
                let ts: Vec<Vec<f64>> = pieces.iter().map(|(a, _, r, _)| (0..*r).map(|i| (0..k).map(|c| a[i * k + c] as f64 * xr[c] as f64).sum()).collect()).collect();
                for &j in &cols {
                    base.push((0..k).map(|c| w[j * k + c] as f64 * xr[c] as f64).sum());
                    let mut d = 0f64;
                    for ((_, b, r, f), t) in pieces.iter().zip(&ts) {
                        d += *f as f64 * (0..*r).map(|i| b[j * r + i] as f64 * t[i]).sum::<f64>();
                    }
                    delta.push(d);
                }
            }
            (base, delta)
        };
        let ln = lin.n;
        let pick = |v: &[f32], m: usize| -> Vec<f32> { (0..m).flat_map(|mi| cols.iter().map(move |&j| v[mi * ln + j])).collect() };
        println!("{wname}: {} [{n} x {k}], LoRA rank {rsum} (padded {})", t.ty.name(), lw.r);
        // ---- prefill GEMM path (rows across a 128-row tile)
        let m = 160;
        let x = rand_vec(m * k, 7 + layer as u64);
        let (rb, rd) = refs(&x, m);
        let xb_v: Vec<u16> = x.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect();
        let xb = Tensor::from_bf16(&dev, &xb_v, &[m, k])?;
        let deq = Tensor::new(&dev, DType::BF16, &[lin.n * k])?;
        let out = Tensor::new(&dev, DType::F32, &[m, lin.n])?;
        let tb = Tensor::new(&dev, DType::BF16, &[m * lw.r])?;
        lin.gemm(&dev, &xb, &out, loki_scribe::ops::Epi::Store, &deq)?;
        let base = pick(&out.to_f32_vec(&dev)?, m);
        lw.gemm(&dev, &xb, m, &out, &tb)?;
        let full = pick(&out.to_f32_vec(&dev)?, m);
        let want: Vec<f64> = rb.iter().zip(&rd).map(|(a, b)| a + b).collect();
        let gd: Vec<f32> = full.iter().zip(&base).map(|(a, b)| a - b).collect();
        let (e_full, mx_full) = err(&full, &want);
        let (e_d, mx_d) = err(&gd, &rd);
        let dn = (rd.iter().map(|v| v * v).sum::<f64>() / rb.iter().map(|v| v * v).sum::<f64>()).sqrt();
        let ok = e_full <= TOL_GEMM && e_d <= TOL_DELTA;
        fails += !ok as usize;
        println!("  gemm M={m}: W'x rel_rms {e_full:.2e} (max_abs {mx_full:.2e}, tol {TOL_GEMM:.0e})  LoRA delta rel_rms {e_d:.2e} (max_abs {mx_d:.2e}, tol {TOL_DELTA:.0e})  |delta|/|Wx| {dn:.3}  {}", if ok { "ok" } else { "FAIL" });
        // ---- decode GEMV path
        for m in [1usize, 5, 8] {
            let x = rand_vec(m * k, 99 + m as u64 + layer as u64);
            let (rb, rd) = refs(&x, m);
            let xt = Tensor::from_f32(&dev, &x, &[m, k])?;
            let xq = Tensor::new(&dev, DType::I8, &[m * k])?;
            let xd = Tensor::new(&dev, DType::F32, &[m * k / 32])?;
            quant::quant_q8(&dev, &xt, m, k, &xq, &xd)?;
            let out = Tensor::new(&dev, DType::F32, &[m, lin.n])?;
            let act = Act { x: &xt, xq: &xq, xd: &xd };
            lin.gemv(&dev, &act, m, &out, false)?;
            let base = pick(&out.to_f32_vec(&dev)?, m);
            lw.gemv(&dev, &xt, m, &out)?;
            let full = pick(&out.to_f32_vec(&dev)?, m);
            let want: Vec<f64> = rb.iter().zip(&rd).map(|(a, b)| a + b).collect();
            let gd: Vec<f32> = full.iter().zip(&base).map(|(a, b)| a - b).collect();
            let (e_full, mx_full) = err(&full, &want);
            let (e_d, mx_d) = err(&gd, &rd);
            let ok = e_full <= TOL_GEMV && e_d <= TOL_DELTA;
            fails += !ok as usize;
            println!("  gemv M={m}:   W'x rel_rms {e_full:.2e} (max_abs {mx_full:.2e}, tol {TOL_GEMV:.0e})  LoRA delta rel_rms {e_d:.2e} (max_abs {mx_d:.2e}, tol {TOL_DELTA:.0e})  {}", if ok { "ok" } else { "FAIL" });
        }
    }
    // decode: projections of one layer that share an input in one launch (as attn_q/k/v, attn_qkv_gate/ssm_beta_alpha
    // run) == each on its own
    let mut groups: std::collections::BTreeMap<(usize, usize), Vec<&lora::LoraPair>> = Default::default();
    for p in &files[0].pairs {
        groups.entry((p.layer, p.k)).or_default().push(p);
    }
    if let Some(((layer, k), ps)) = groups.into_iter().find(|(_, ps)| ps.len() > 1) {
        let ws: Vec<LoraW> = ps.iter().map(|p| LoraW::build(&dev, &[(&p.a[..], &p.b[..], p.r, specs[0].scale * files[0].ratio(p))], k, p.n, (p.n + 7) / 8 * 8)).collect::<Result<_>>()?;
        for m in [1usize, 8] {
            let x = Tensor::from_f32(&dev, &rand_vec(m * k, 5 + m as u64), &[m, k])?;
            let one: Vec<Tensor> = ws.iter().map(|w| Tensor::zeros(&dev, DType::F32, &[m, w.b.shape[0]])).collect::<Result<_>>()?;
            let many: Vec<Tensor> = ws.iter().map(|w| Tensor::zeros(&dev, DType::F32, &[m, w.b.shape[0]])).collect::<Result<_>>()?;
            for (w, o) in ws.iter().zip(&one) {
                w.gemv(&dev, &x, m, o)?;
            }
            let items: Vec<(&LoraW, &Tensor)> = ws.iter().zip(&many).collect();
            for g in items.chunks(lora::MAX_GROUP) {
                lora::gemv_many(&dev, &x, m, g)?;
            }
            let mut nd = 0;
            for (a, b) in one.iter().zip(&many) {
                let (a, b) = (a.to_f32_vec(&dev)?, b.to_f32_vec(&dev)?);
                nd += a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            }
            fails += (nd != 0) as usize;
            println!("blk.{layer}: {} projections in one decode launch, M={m}: {nd} outputs differ from separate launches (tol 0)  {}", ws.len(), if nd == 0 { "ok" } else { "FAIL" });
        }
    }
    if fails > 0 {
        bail!("{fails} check(s) out of tolerance");
    }
    println!("lora-op: all within tolerance");
    Ok(())
}

/// Model-level LoRA checks on one loaded model (with its MTP head):
///   zero-B LoRA and scale-0 LoRA: logits bit-identical to no LoRA (prefill GEMM path and GEMV path);
///   prefill (GEMM) vs GEMV-path next-token probabilities, without and with the LoRA;
///   greedy generation with MTP drafting (--draft 3) vs plain decoding (--draft 0), with the LoRA, 1 and 2 requests.
fn lora_model(model: &str, lora_file: &str, zero_file: &str) -> Result<()> {
    use loki_scribe::chat::Think;
    use loki_scribe::engine::{Engine, Job, Params, Sampling};
    use loki_scribe::lora::LoraSpec;
    let model = Path::new(model);
    let mtp = loki_scribe::models::resolve_mtp(None, model)?;
    let eng = Engine::load(model, None, &mtp, 4096)?;
    let m = &eng.model;
    let e = m.n_embd();
    let spec = |s: &str| LoraSpec::parse(s);
    let none: Vec<LoraSpec> = Vec::new();
    let lora = vec![spec(lora_file)?];
    let zero = vec![spec(zero_file)?];
    let scale0 = vec![spec(&format!("{lora_file}:0"))?];
    // the same LoRA at scale 1.01 (a 1% change of the LoRA delta, ~0.05% of the projections' outputs): how far a tiny
    // perturbation moves the probabilities (MoE
    // routing and the hyper-connection gates make the model chaotic at that level)
    let nudged = vec![spec(&format!("{lora_file}:1.01"))?];
    let prompts = [
        "The old lighthouse keeper climbed the spiral stairs every evening, counting the steps as his father had taught him. Tonight the sea was restless, and far out beyond the reef a single light blinked where no ship should be. He reached the lamp room, wiped the salt from the glass, and",
        "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number using an iterative loop.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n",
        "Photosynthesis converts light energy into chemical energy. In the light-dependent reactions, water molecules are split, releasing oxygen, while the energy captured by chlorophyll is used to",
        "Dear Ms. Alvarez,\n\nThank you for your letter of March 3rd regarding the delayed shipment. I have looked into the matter and",
        "The three most important causes of the French Revolution were",
        "User: Can you recommend a good book for a long flight?\nAssistant: Sure! If you like mysteries, I would suggest",
        "In 1969, the Apollo 11 mission landed the first humans on the Moon. Neil Armstrong stepped onto the surface and said",
        "To make a classic Italian risotto, start by heating the stock in a separate pan. Then, in a heavy-bottomed pot,",
    ];
    // last-row logits of a token sequence, prefilled in chunks of `chunk` rows (<= 8: the GEMV path)
    let run = |ids: &[u32], chunk: usize| -> Result<Vec<f32>> {
        let mut st = m.new_state(ids.len() + 8)?;
        let mut x = vec![0f32; ids.len() * e];
        for (i, t) in ids.iter().enumerate() {
            m.embed(*t, &mut x[i * e..(i + 1) * e])?;
        }
        let pos: Vec<[i64; 3]> = (0..ids.len() as i64).map(|p| [p, p, p]).collect();
        let toks: Vec<Option<u32>> = ids.iter().map(|t| Some(*t)).collect();
        let mut lg = Vec::new();
        let mut r0 = 0;
        while r0 < ids.len() {
            let r1 = (r0 + chunk).min(ids.len());
            if let Some(l) = m.forward(&x[r0 * e..r1 * e], &toks[r0..r1], &pos[r0..r1], &mut [&mut st], true, r1 == ids.len(), false)? {
                lg = l;
            }
            r0 = r1;
        }
        Ok(lg)
    };
    let probs = |lg: &[f32]| -> Vec<f64> {
        let mx = lg.iter().cloned().fold(f32::MIN, f32::max);
        let z: f64 = lg.iter().map(|v| ((v - mx) as f64).exp()).sum();
        lg.iter().map(|v| ((v - mx) as f64).exp() / z).collect()
    };
    let argmax = |p: &[f64]| (0..p.len()).max_by(|a, b| p[*a].partial_cmp(&p[*b]).unwrap()).unwrap();
    let maxdiff = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f64, f64::max);
    let kl = |p: &[f64], q: &[f64]| p.iter().zip(q).map(|(a, b)| if *a > 0.0 { a * (a / b.max(1e-300)).ln() } else { 0.0 }).sum::<f64>();
    let mut fails = 0;
    let (mut worst_base, mut worst_lora, mut sum_base, mut sum_lora, mut sum_nudge) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (pi, text) in prompts.iter().enumerate() {
        let ids = eng.tok.encode(text);
        println!("prompt {pi}: {} tokens", ids.len());
        let mut lg: std::collections::HashMap<(&str, &str), Vec<f32>> = Default::default();
        for (name, set) in [("none", &none), ("zero_b", &zero), ("scale0", &scale0), ("lora", &lora), ("nudged", &nudged)] {
            m.set_loras(set)?;
            for (path, chunk) in [("gemm", loki_scribe::qwen4::PREFILL_CHUNK), ("gemv", 8)] {
                lg.insert((name, path), run(&ids, chunk)?);
            }
        }
        m.set_loras(&none)?;
        // 2 / 4: bit-identity
        for name in ["zero_b", "scale0"] {
            for path in ["gemm", "gemv"] {
                let (a, b) = (&lg[&("none", path)], &lg[&(name, path)]);
                let nd = a.iter().zip(b.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                fails += (nd != 0) as usize;
                println!("  {name:<6} vs none, {path}: {nd} of {} logits differ in any bit (tol 0)  {}", a.len(), if nd == 0 { "ok" } else { "FAIL" });
            }
        }
        // 3: prefill vs GEMV path, without and with the LoRA
        let pb = (probs(&lg[&("none", "gemm")]), probs(&lg[&("none", "gemv")]));
        let pl = (probs(&lg[&("lora", "gemm")]), probs(&lg[&("lora", "gemv")]));
        let (db, dl) = (maxdiff(&pb.0, &pb.1), maxdiff(&pl.0, &pl.1));
        worst_base = worst_base.max(db);
        worst_lora = worst_lora.max(dl);
        let dn = maxdiff(&pl.1, &probs(&lg[&("nudged", "gemv")]));
        sum_base += db;
        sum_lora += dl;
        sum_nudge += dn;
        let (tb, tl) = (argmax(&pb.0), argmax(&pl.0));
        println!(
            "  gemm vs gemv max |dp|: none {db:.4} (top {tb} {:?} p={:.4}/{:.4}, same top: {}), lora {dl:.4} (top {tl} {:?} p={:.4}/{:.4}, same top: {})",
            eng.tok.decode(&[tb as u32]),
            pb.0[tb],
            pb.1[tb],
            tb == argmax(&pb.1),
            eng.tok.decode(&[tl as u32]),
            pl.0[tl],
            pl.1[tl],
            tl == argmax(&pl.1)
        );
        println!("  the LoRA's effect (gemm): KL(none || lora) {:.4}, max |dp| {:.4}; gemv, LoRA scale 1 vs 1.01: max |dp| {dn:.4}", kl(&pb.0, &pl.0), maxdiff(&pb.0, &pl.0));
    }
    let np = prompts.len() as f64;
    let (mb, ml) = (sum_base / np, sum_lora / np);
    let tol = 2.0 * mb + 0.005;
    let ok = ml <= tol;
    fails += !ok as usize;
    println!("gemm vs gemv max |dp| over {} prompts: none mean {mb:.4} worst {worst_base:.4}, lora mean {ml:.4} worst {worst_lora:.4} (tol: lora mean <= 2 x none mean + 0.005 = {tol:.4})  {}", prompts.len(), if ok { "ok" } else { "FAIL" });
    println!("  (for scale: LoRA scale 1 vs 1.01 on the gemv path moves max |dp| by {:.4} on average)", sum_nudge / np);

    // MTP drafting vs plain decoding, greedy, with the LoRA
    if m.mtp_model().is_none() {
        println!("no MTP head found: the speculative-decoding check is skipped");
    } else {
        let params = Params {
            max_tokens: 96,
            think: Think::Off,
            sampling: Sampling { temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0, dry_multiplier: 0.0, dry_base: 1.75, dry_allowed_length: 2, dry_range: 0, dry_breakers: Vec::new(), seed: 0 },
            min_image_tokens: 16,
            max_image_tokens: 2048,
        };
        let job = |i: usize, p: &str| Job { index: i, id: None, system: None, prompt: p.to_string(), images: Vec::new(), input: None, params: params.clone(), error: None };
        let asks = ["Write a short poem about a lighthouse keeper.", "Explain in three sentences why the sky is blue."];
        for (lname, set) in [("none", &none), ("lora", &lora)] {
            m.set_loras(set)?;
            for parallel in [1usize, 2] {
                let mut texts: Vec<Vec<String>> = Vec::new();
                for draft in [3usize, 0] {
                    eng.draft.set(draft);
                    let jobs: Vec<Job> = asks.iter().enumerate().map(|(i, p)| job(i, p)).collect();
                    let mut out: Vec<(usize, String)> = Vec::new();
                    eng.run(Box::new(jobs.into_iter()), parallel, &mut |o| {
                        out.push((o.index, o.text.clone()));
                        Ok(())
                    })?;
                    out.sort();
                    texts.push(out.into_iter().map(|(_, t)| t).collect());
                }
                let same = texts[0] == texts[1];
                // MTP on/off must match with the LoRA (and does without)
                fails += !same as usize;
                println!("{lname}, {parallel} request(s) at once: greedy text with --draft 3 {} --draft 0  {}", if same { "==" } else { "!=" }, if same { "ok" } else { "FAIL" });
                if !same || parallel == 1 {
                    for (a, b) in texts[0].iter().zip(&texts[1]) {
                        println!("    draft 3: {:?}\n    draft 0: {:?}", a.chars().take(160).collect::<String>(), b.chars().take(160).collect::<String>());
                    }
                }
            }
        }
        m.set_loras(&none)?;
    }
    if fails > 0 {
        bail!("{fails} check(s) failed");
    }
    println!("lora: all checks passed");
    Ok(())
}
