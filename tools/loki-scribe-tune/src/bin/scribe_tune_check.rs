//! Checks of loki-scribe-tune's training forward against the PyTorch reference (voice-lora/ref, P0).
//!
//!   scribe_tune_check dump --model GGUF --batch batch4.safetensors --lora FILE[:SCALE] --out DUMP.safetensors
//!                          [--layers K] [--hidden all|none|0,3,39] [--rows all|trained] [--reps N] [--no-lock]
//!       one forward per example (the first K layers, then the head) -> a dump with the reference's keys
//!       (loss, loss_f64, loss_sum, ntok, ce.{i}, logits.{i}, logit_pos.{i}, hidden.{i}.emb/.{L}/.final), for
//!       `python ref\compare.py DUMP REF`; prints per-example losses, time and VRAM. --start-from REF:L starts
//!       every example at layer L+1 from REF's hidden.{i}.{L} (layer-by-layer bisection against the reference)
//!   scribe_tune_check bench --model GGUF --lora FILE[:SCALE] [--len 2048] [--layers K] [--reps N] [--no-lock]
//!       a synthetic sequence of --len tokens (random ids, last half trained): time per forward, VRAM, host store
//!   scribe_tune_check probe --model GGUF --batch batch4.safetensors --lora FILE --ref REF.safetensors --out DUMP
//!       one layer at a time: hidden.{i}.{L} = our layer L applied to REF's hidden.{i}.{L-1} (layer 0: to the
//!       embeddings), for every L REF has; compare the per-layer updates (out - in) with REF's
//!   scribe_tune_check tokens --model GGUF --batch-json batch4.json [--jsonl train.jsonl] [--ids-out FILE]
//!       render each example's chat messages with loki-scribe's own template + tokenizer (Qwen4, thinking off,
//!       exactly as loki-scribe prompts the model) + the reply, and compare token for token with the batch's ids
//!       (Qwen's reference tokenizer); --ids-out writes loki-scribe's ids/mask for every line of --jsonl
//!
//!
//! P4 (the training step, src/step.rs; --lora is a LoRA file trained from, e.g. the reference's initial LoRA):
//!   scribe_tune_check grads --model GGUF --batch batch4.safetensors --lora FILE --out DUMP.safetensors [--layers K]
//!                           [--attn exact|tc] [--reps N] [--verify-recompute] [--start-from REF:L]
//!                           [--perturb EPS [--seed S]] [--save-lora FILE]
//!       one training step over the batch (gradient accumulation, loss / N_batch) -> a dump in the reference's
//!       format (loss, loss_f64, loss_sum, ntok, grad.blk.{L}.{tensor}.lora_a/_b in GGUF layout) for compare.py;
//!       times per phase, VRAM, bitwise determinism across --reps (default 2); --verify-recompute checks every block
//!       recompute against the forward bitwise; --start-from REF:L starts every example at layer L+1 from REF's
//!       hidden.{i}.{L} (only layers > L get gradients); --perturb multiplies every LoRA parameter by 1 + EPS N(0,1)
//!       first (sensitivity of the gradient), --save-lora writes the LoRA used (e.g. for ref_step.py --lora)
//!   scribe_tune_check dd --model GGUF --batch batch4.safetensors --lora FILE [--layers K] [--attn exact|tc]
//!                        [--routing frozen|free] [--range 0.08] [--points 8] [--tol 0.05] [--json OUT]
//!       directional-derivative check of the step's gradient g along d = g, g restricted to each target kind / to A
//!       or B / to single layers, and random directions: the loss at p + k e0 d, k = -K..K (K = --points, e0 such
//!       that the outer points move the loss by --range by <g,d>), a cubic least-squares fit; its slope at 0 vs
//!       <g, d>, passing within max(--tol, 3 standard errors of the fitted slope) (the MoE's routing flips make the
//!       loss piecewise smooth; the residuals measure the jumps); also the two-point central differences.
//!       --routing frozen (default) replays the step's expert choice in every loss evaluation (smooth loss; the
//!       gradient is that of the frozen choice), free uses the router's own top-8 (informational on the full model)
//!   scribe_tune_check step-bench --model GGUF --lora FILE [--len 2048] [--layers K] [--attn exact|tc] [--reps N]
//!       a synthetic --len token example (random ids, last half trained): step time per phase, VRAM, determinism
//!
//! P5 (the training loop, src/cli.rs):
//!   scribe_tune_check loop-check --run RUN --grads DIR
//!       RUN = a loki-scribe-tune run trained with --save-every 1 --dump-grads DIR for at least one step: redo its first
//!       optimizer step by calling the library directly (same data, seed init, batch selection, Trainer::step_batch,
//!       grad_norm / clipping / AdamW) and compare bitwise: the loss with log.jsonl, the gradients with
//!       DIR/grads-step-000001.safetensors, parameters and Adam moments with checkpoints/step-000001/state.safetensors
//!
//! GPU subcommands take the GPU lock `D:\llm-training\gpu.lock` (wait while held, delete at the end) unless --no-lock.
use anyhow::{bail, ensure, Context, Result};
use loki_scribe::chat::{self, Piece, Style, Think};
use loki_scribe::gguf::Gguf;
use loki_scribe::lora::LoraSpec;
use loki_scribe::qwen4::Qwen4Model;
use loki_scribe::tokenizer::Tokenizer;
use loki_scribe_tune::bwd_lora::{LoraSet, Rng};
use loki_scribe_tune::fwd::{AttnImpl, Fwd, HeadRows, HostStore, Opts, Route};
use loki_scribe_tune::step::{trained_tokens, BatchOut, Trainer};
use loki_scribe_tune::gpu::{self, GpuLock};
use loki_scribe_tune::st::{self, Example};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const LOCK: &str = r"D:\llm-training\gpu.lock";
const GIB: f64 = (1u64 << 30) as f64;

struct Args {
    flags: BTreeMap<String, String>,
}

impl Args {
    fn parse(a: &[String]) -> Result<Args> {
        let mut flags = BTreeMap::new();
        let mut i = 0;
        while i < a.len() {
            let k = a[i].strip_prefix("--").with_context(|| format!("unexpected argument {:?}", a[i]))?;
            if k == "no-lock" || k == "verify-recompute" {
                flags.insert(k.to_string(), "1".to_string());
                i += 1;
                continue;
            }
            let v = a.get(i + 1).with_context(|| format!("--{k} needs a value"))?;
            flags.insert(k.to_string(), v.clone());
            i += 2;
        }
        Ok(Args { flags })
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.flags.get(k).map(String::as_str)
    }
    fn req(&self, k: &str) -> Result<&str> {
        self.get(k).with_context(|| format!("--{k} is required"))
    }
    fn num(&self, k: &str, d: usize) -> Result<usize> {
        self.get(k).map(|v| v.parse().with_context(|| format!("--{k} {v}"))).unwrap_or(Ok(d))
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let args = Args::parse(&a[2.min(a.len())..])?;
    match a.get(1).map(String::as_str) {
        Some("dump") => dump(&args),
        Some("bench") => bench(&args),
        Some("tokens") => tokens(&args),
        Some("probe") => probe(&args),
        Some("grads") => grads(&args),
        Some("dd") => dd(&args),
        Some("step-bench") => step_bench(&args),
        Some("loop-check") => loop_check(&args),
        _ => bail!("usage: scribe_tune_check dump|bench|tokens ... (see the source header)"),
    }
}

fn lock(args: &Args) -> Result<Option<GpuLock>> {
    if args.get("no-lock").is_some() {
        return Ok(None);
    }
    Ok(Some(GpuLock::take(Path::new(LOCK), "scribe_tune_check (P2/P4)")?))
}

/// Load the model (all layers; `--layers` only truncates the forward) and apply the LoRA.
fn load(args: &Args) -> Result<(Arc<loki_scribe::cuda::Device>, Qwen4Model, f64, BTreeMap<&'static str, usize>)> {
    let dev = gpu::device()?;
    let mut mem = BTreeMap::new();
    mem.insert("card_before_load", gpu::used_bytes(&dev));
    let t0 = Instant::now();
    let g = Arc::new(Gguf::open(Path::new(args.req("model")?))?);
    let m = Qwen4Model::load(dev.clone(), g, 4096, &|_, _| {})?;
    if let Some(l) = args.get("lora") {
        m.set_loras(&[LoraSpec::parse(l)?])?;
    }
    dev.sync()?;
    mem.insert("card_after_load", gpu::used_bytes(&dev));
    // this process's allocations: the model (+ LoRA); from here on the pool's high-water mark is the forward's peak
    mem.insert("model", gpu::pool_used(&dev).0);
    gpu::pool_reset_high(&dev);
    Ok((dev, m, t0.elapsed().as_secs_f64(), mem))
}

/// Reference logit positions: the first 3 trained positions and the last (t predicts t+1).
fn auto_positions(mask: &[u8]) -> Vec<usize> {
    let tpos: Vec<usize> = (0..mask.len() - 1).filter(|&t| mask[t + 1] != 0).collect();
    let mut p: Vec<usize> = tpos.iter().take(3).copied().collect();
    if let Some(&l) = tpos.last() {
        p.push(l);
    }
    p.sort_unstable();
    p.dedup();
    p
}

fn dump(args: &Args) -> Result<()> {
    let batch = st::read_batch(Path::new(args.req("batch")?))?;
    let out_path = PathBuf::from(args.req("out")?);
    let _lock = lock(args)?;
    let (dev, m, t_load, mut mem) = load(args)?;
    let nl = m.cfg.n_layer;
    let layers = args.num("layers", nl)?;
    let rows = match args.get("rows").unwrap_or("all") {
        "all" => HeadRows::All,
        "trained" => HeadRows::Trained,
        o => bail!("--rows {o}: all or trained"),
    };
    let hidden: Vec<usize> = match args.get("hidden").unwrap_or(if layers < nl { "all" } else { "0,1,2,3,7,19,38,39" }) {
        "all" => (0..layers).collect(),
        "none" => vec![],
        s => s.split(',').map(|x| x.trim().parse::<usize>().context("--hidden")).collect::<Result<Vec<_>>>()?.into_iter().filter(|&l| l < layers).collect(),
    };
    let reps = args.num("reps", 2)?.max(1);
    // --start-from REF.safetensors:L : every example starts at layer L+1 from the reference's hidden.{i}.{L}
    let start: Option<(usize, BTreeMap<String, st::StTensor>)> = match args.get("start-from") {
        Some(s) => {
            let (p, l) = s.rsplit_once(':').context("--start-from FILE:LAYER")?;
            let l: usize = l.parse().context("--start-from layer")?;
            Some((l + 1, st::read(Path::new(p))?.0))
        }
        None => None,
    };
    let tmax = batch.iter().map(|e| e.ids.len()).max().unwrap();
    let f = Fwd::new(&m, tmax)?;
    let mut store = HostStore::new(&dev, layers + 1, tmax, m.cfg.hcw())?;
    dev.sync()?;
    mem.insert("with_scratch", gpu::pool_used(&dev).0);
    eprintln!("model loaded in {t_load:.1}s; {} layers of {nl}; scratch {:.2} GiB for {tmax} rows; host store {:.2} GiB", layers, f.scratch_bytes() as f64 / GIB, store.bytes() as f64 / GIB);

    let mut out = st::Out::default();
    let n_tok: usize = batch.iter().map(|e| e.mask[1..].iter().filter(|&&x| x != 0).count()).sum();
    let mut per_loss = vec![0f64; batch.len()];
    let mut per_ntok = vec![0usize; batch.len()];
    let mut times = vec![vec![0f64; batch.len()]; reps];
    let mut first_ce: Vec<Vec<f32>> = Vec::new();
    let mut deterministic = true;
    for rep in 0..reps {
        let last = rep + 1 == reps;
        for (i, ex) in batch.iter().enumerate() {
            let pos = auto_positions(&ex.mask);
            let opts = Opts { layers, head_rows: rows, logit_rows: if last { pos.clone() } else { vec![] }, want_final: last };
            dev.sync()?;
            let t0 = Instant::now();
            let init: Option<Vec<f32>> = match &start {
                Some((l0, refd)) => Some(refd.get(&format!("hidden.{i}.{}", l0 - 1)).with_context(|| format!("--start-from: no hidden.{i}.{}", l0 - 1))?.f32s()?),
                None => None,
            };
            let r = f.forward_from(ex, &opts, start.as_ref().map(|(l0, _)| (*l0, &init.as_ref().unwrap()[..])), Some(&mut store))?;
            dev.sync()?;
            times[rep][i] = t0.elapsed().as_secs_f64();
            if rep == 0 {
                first_ce.push(r.ce.clone());
            } else {
                deterministic &= first_ce[i].iter().zip(&r.ce).all(|(a, b)| a.to_bits() == b.to_bits());
            }
            if !last {
                continue;
            }
            per_loss[i] = r.loss_sum;
            per_ntok[i] = r.ntok;
            let t = ex.ids.len();
            let e = m.cfg.n_embd;
            eprintln!("  example {i}: T={t} trained={} loss_sum={:.4} mean CE {:.4}  {:.3}s", r.ntok, r.loss_sum, r.loss_sum / r.ntok.max(1) as f64, times[rep][i]);
            out.f32(&format!("ce.{i}"), &[t - 1], &r.ce);
            let lg: Vec<f32> = r.logits.concat();
            out.f32(&format!("logits.{i}"), &[pos.len(), m.output.n], &lg);
            out.i32(&format!("logit_pos.{i}"), &[pos.len()], &pos.iter().map(|&p| p as i32).collect::<Vec<_>>());
            out.f32(&format!("hidden.{i}.emb"), &[t, e], &r.emb);
            out.f32(&format!("hidden.{i}.final"), &[t, e], &r.final_mix);
            for &l in hidden.iter().filter(|&&l| start.as_ref().map(|(l0, _)| l >= *l0).unwrap_or(true)) {
                out.f32(&format!("hidden.{i}.{l}"), &[t, m.cfg.hc, e], store.get(l + 1));
            }
        }
    }
    mem.insert("peak", gpu::pool_used(&dev).1.max(mem["with_scratch"]));
    mem.insert("card_after_forward", gpu::used_bytes(&dev));
    let loss = per_loss.iter().sum::<f64>() / n_tok as f64;
    ensure!(per_ntok.iter().sum::<usize>() == n_tok);
    out.f32("loss", &[1], &[loss as f32]);
    out.f64("loss_f64", &[1], &[loss]);
    out.f64("loss_sum", &[batch.len()], &per_loss);
    out.i32("ntok", &[batch.len()], &per_ntok.iter().map(|&x| x as i32).collect::<Vec<_>>());
    let warm: f64 = times.last().unwrap().iter().sum();
    let extra = mem["peak"].saturating_sub(mem["model"]);
    let meta = serde_json::json!({
        "tool": "loki-scribe-tune scribe_tune_check dump",
        "device": "cuda (RTX 4090)", "dtype": "bf16 GEMM operands / f32 activations and residual",
        "layers": layers, "lora": args.get("lora"), "gguf": args.get("model"), "batch": args.get("batch"),
        "loss": loss, "loss_sum": per_loss, "ntok": per_ntok, "head_rows": format!("{rows:?}"),
        "time_step_s": warm, "time_per_example_s": times, "load_s": t_load,
        "deterministic_across_reps": deterministic,
        "peak_vram_alloc_gib": extra as f64 / GIB,
        "vram_used_gib": mem.iter().map(|(k, v)| (k.to_string(), *v as f64 / GIB)).collect::<BTreeMap<_, _>>(),
        "scratch_gib": f.scratch_bytes() as f64 / GIB, "host_store_gib": store.bytes() as f64 / GIB,
        "hidden_layers": hidden,
        "hidden_layout": "hidden.{ex}.{L} = output of decoder layer L [T, 4, 2048] (loki-scribe stream s = cols s*2048..); emb [T,2048]; final = output_hc mixer output [T,2048]",
        "argv": std::env::args().collect::<Vec<_>>(),
    });
    let mut md = BTreeMap::new();
    md.insert("ref".to_string(), meta.to_string());
    st::write(&out_path, &out, &md)?;
    std::fs::write(out_path.with_extension("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    eprintln!("loss {loss:.7} over {n_tok} tokens; per example {:?}", per_loss.iter().zip(&per_ntok).map(|(s, n)| format!("{:.4}", s / *n as f64)).collect::<Vec<_>>());
    eprintln!("warm batch {warm:.3}s; forwards bitwise identical across {reps} reps: {deterministic}");
    eprintln!("VRAM (GiB; model/with_scratch/peak = this process's pool, card_* = whole card): {}", mem.iter().map(|(k, v)| format!("{k} {:.3}", *v as f64 / GIB)).collect::<Vec<_>>().join(", "));
    eprintln!("VRAM on top of the loaded model (pool peak - model): {:.3} GiB (scratch {:.3})", extra as f64 / GIB, f.scratch_bytes() as f64 / GIB);
    println!("{}", out_path.display());
    Ok(())
}

fn probe(args: &Args) -> Result<()> {
    let batch = st::read_batch(Path::new(args.req("batch")?))?;
    let (refd, _) = st::read(Path::new(args.req("ref")?))?;
    let out_path = PathBuf::from(args.req("out")?);
    let _lock = lock(args)?;
    let (dev, m, _, _) = load(args)?;
    let nl = m.cfg.n_layer;
    let tmax = batch.iter().map(|e| e.ids.len()).max().unwrap();
    let f = Fwd::new(&m, tmax)?;
    let mut store = HostStore::new(&dev, nl + 1, tmax, m.cfg.hcw())?;
    let mut out = st::Out::default();
    for (i, ex) in batch.iter().enumerate() {
        let (t, e) = (ex.ids.len(), m.cfg.n_embd);
        for l in 0..nl {
            let init = if l == 0 {
                None
            } else {
                match refd.get(&format!("hidden.{i}.{}", l - 1)) {
                    Some(h) => Some(h.f32s()?),
                    None => continue,
                }
            };
            if !refd.contains_key(&format!("hidden.{i}.{l}")) {
                continue;
            }
            let opts = Opts { layers: l + 1, head_rows: HeadRows::Trained, logit_rows: vec![], want_final: false };
            f.forward_from(ex, &opts, init.as_ref().map(|v| (l, &v[..])), Some(&mut store))?;
            dev.sync()?;
            out.f32(&format!("hidden.{i}.{l}"), &[t, m.cfg.hc, e], store.get(l + 1));
        }
        eprintln!("  example {i}: {t} tokens probed");
    }
    st::write(&out_path, &out, &BTreeMap::new())?;
    println!("{}", out_path.display());
    Ok(())
}

fn bench(args: &Args) -> Result<()> {
    let len = args.num("len", 2048)?;
    let reps = args.num("reps", 3)?.max(1);
    let _lock = lock(args)?;
    let (dev, m, t_load, mut mem) = load(args)?;
    let layers = args.num("layers", m.cfg.n_layer)?;
    // random token ids (a fixed LCG), the last half trained
    let mut s: u64 = 0x9E3779B97F4A7C15;
    let ids: Vec<u32> = (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % 200_000) as u32 + 1000
        })
        .collect();
    let mask: Vec<u8> = (0..len).map(|i| (i >= len / 2) as u8).collect();
    let ex = Example { ids, mask };
    let f = Fwd::new(&m, len)?;
    let mut store = HostStore::new(&dev, layers + 1, len, m.cfg.hcw())?;
    dev.sync()?;
    mem.insert("with_scratch", gpu::pool_used(&dev).0);
    eprintln!("model loaded in {t_load:.1}s; {len} tokens, {layers} layers; scratch {:.2} GiB; host store {:.2} GiB pinned", f.scratch_bytes() as f64 / GIB, store.bytes() as f64 / GIB);
    for (name, rows) in [("trained rows", HeadRows::Trained), ("all rows", HeadRows::All)] {
        for rep in 0..reps {
            let opts = Opts { layers, head_rows: rows, logit_rows: vec![], want_final: false };
            dev.sync()?;
            let t0 = Instant::now();
            let r = f.forward(&ex, &opts, Some(&mut store))?;
            dev.sync()?;
            eprintln!("  forward ({name}) rep {rep}: {:.3}s  loss {:.4} over {} tokens", t0.elapsed().as_secs_f64(), r.loss_sum / r.ntok as f64, r.ntok);
        }
    }
    mem.insert("peak", gpu::pool_used(&dev).1.max(mem["with_scratch"]));
    mem.insert("card_after_forward", gpu::used_bytes(&dev));
    loki_scribe::model::PROF.report();
    eprintln!("VRAM (GiB; model/with_scratch/peak = this process's pool, card_* = whole card): {}", mem.iter().map(|(k, v)| format!("{k} {:.3}", *v as f64 / GIB)).collect::<Vec<_>>().join(", "));
    eprintln!("VRAM on top of the loaded model (pool peak - model): {:.3} GiB (scratch {:.3})", mem["peak"].saturating_sub(mem["model"]) as f64 / GIB, f.scratch_bytes() as f64 / GIB);
    Ok(())
}

/// loki-scribe's rendering of a [system, user, assistant] conversation for training: the inference prompt
/// (chat::prompt, Qwen4 style, thinking off) + the reply + <|im_end|> + "\n"; mask 1 on the reply and <|im_end|>.
fn render(tok: &Tokenizer, msgs: &[serde_json::Value]) -> Result<(Vec<u32>, Vec<u8>)> {
    let get = |role: &str| msgs.iter().filter(|m| m["role"] == role).map(|m| m["content"].as_str().unwrap_or("")).collect::<Vec<_>>();
    let (sys, user, asst) = (get("system"), get("user"), get("assistant"));
    ensure!(sys.len() <= 1 && user.len() == 1 && asst.len() == 1 && msgs.last().map(|m| m["role"] == "assistant").unwrap_or(false), "want [system,] user, assistant messages");
    let pieces = chat::prompt(tok, Style::Qwen4, sys.first().copied(), 0, user[0], Think::Off)?;
    let mut ids: Vec<u32> = pieces.iter().map(|p| match p { Piece::Tok(t) => *t, Piece::Image(_) => 0 }).collect();
    let np = ids.len();
    ids.extend(tok.encode(asst[0]));
    ids.push(tok.special("<|im_end|>")?);
    let nr = ids.len();
    ids.extend(tok.encode("\n"));
    let mask = (0..ids.len()).map(|i| (i >= np && i < nr) as u8).collect();
    Ok((ids, mask))
}

/// The reference template's text (thinking off) back into messages:
/// <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n[<|im_start|>system\nSYS<|im_end|>\n]
/// <|im_start|>user\nUSER<|im_end|>\n<|im_start|>assistant\n<think></think>REPLY<|im_end|>\n
fn parse_text(t: &str) -> Option<Vec<serde_json::Value>> {
    let rest = t.strip_prefix("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")?;
    let mut out = Vec::new();
    let rest = match rest.strip_prefix("<|im_start|>system\n") {
        Some(r) => {
            let (sys, r) = r.split_once("<|im_end|>\n")?;
            out.push(serde_json::json!({"role": "system", "content": sys}));
            r
        }
        None => rest,
    };
    let r = rest.strip_prefix("<|im_start|>user\n")?;
    let (user, r) = r.split_once("<|im_end|>\n<|im_start|>assistant\n<think></think>")?;
    let reply = r.strip_suffix("<|im_end|>\n")?;
    out.push(serde_json::json!({"role": "user", "content": user}));
    out.push(serde_json::json!({"role": "assistant", "content": reply}));
    Some(out)
}

fn strip_specials(t: &str) -> String {
    let mut s = t.to_string();
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
        s = s.replace(sp, "");
    }
    s
}

fn tokens(args: &Args) -> Result<()> {
    let g = Gguf::open(Path::new(args.req("model")?))?;
    let tok = Tokenizer::from_gguf(&g)?;
    let bj: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(args.req("batch-json")?)?)?;
    let jsonl = args.get("jsonl").map(str::to_string).or_else(|| bj["source"].as_str().map(str::to_string)).context("--jsonl")?;
    let lines: Vec<String> = std::fs::read_to_string(&jsonl)?.lines().map(str::to_string).collect();
    let show = |ids: &[u32]| -> String {
        let rev: BTreeMap<u32, &str> = tok.specials.iter().map(|(k, v)| (*v, k.as_str())).collect();
        ids.iter().map(|t| rev.get(t).map(|s| s.to_string()).unwrap_or_else(|| format!("{:?}", tok.decode(&[*t])))).collect::<Vec<_>>().join(" ")
    };
    let mut all_same = true;
    for (i, ex) in bj["examples"].as_array().context("examples")?.iter().enumerate() {
        let line = ex["line"].as_u64().context("line")? as usize;
        let want: Vec<u32> = ex["input_ids"].as_array().context("input_ids")?.iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let wmask: Vec<u8> = ex["mask"].as_array().context("mask")?.iter().map(|v| v.as_u64().unwrap() as u8).collect();
        // the conversation: batch4.json keeps only the rendered text, and the jsonl may have been rebuilt since, so
        // parse the text (reference template, thinking off) and look the conversation up in the jsonl by content
        let text_ref = ex["text"].as_str().unwrap_or("");
        let parsed = parse_text(text_ref).with_context(|| format!("example {i}: unexpected reference text layout"))?;
        let found = lines.iter().position(|l| serde_json::from_str::<serde_json::Value>(l).ok().and_then(|v| v["messages"].as_array().cloned()).map(|m| m == parsed).unwrap_or(false));
        let src = match found {
            Some(li) => format!("found as line {li} of {jsonl}"),
            None if lines.get(line).and_then(|l| serde_json::from_str::<serde_json::Value>(l).ok()).map(|v| v["messages"].as_array() == Some(&parsed)).unwrap_or(false) => format!("line {line}"),
            None => "not in the jsonl (rebuilt?): messages parsed from batch4.json's text".to_string(),
        };
        println!("example {i}: conversation {src}");
        let msgs = &parsed;
        let (got, gmask) = render(&tok, msgs)?;
        let text_dec = tok.decode(&want);
        let same = got == want && gmask == wmask;
        all_same &= same;
        println!("example {i} (line {line}): reference {} tokens ({} trained), loki-scribe {} tokens ({} trained): {}", want.len(), wmask.iter().filter(|&&m| m != 0).count(), got.len(), gmask.iter().filter(|&&m| m != 0).count(), if same { "IDENTICAL ids and mask" } else { "DIFFERENT" });
        if !same {
            let d = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            println!("  first difference at token {d}");
            println!("    reference : {}", show(&want[d.saturating_sub(4)..(d + 8).min(want.len())]));
            println!("    loki-scribe: {}", show(&got[d.saturating_sub(4)..(d + 8).min(got.len())]));
            if got == want {
                println!("  ids identical, masks differ: ref {:?} vs {:?}", wmask, gmask);
            }
        }
        if i == 0 {
            println!("  prompt as loki-scribe renders it: {}", show(&got[..gmask.iter().position(|&m| m != 0).unwrap_or(got.len())]));
        }
        ensure!(strip_specials(&text_dec) == strip_specials(text_ref), "example {i}: batch4.json text does not decode from its ids");
    }
    // whole file: whitespace the template's trim() would change
    let mut untrimmed = [0usize; 3];
    for l in &lines {
        let v: serde_json::Value = serde_json::from_str(l)?;
        for m in v["messages"].as_array().into_iter().flatten() {
            let c = m["content"].as_str().unwrap_or("");
            let k = match m["role"].as_str() {
                Some("system") => 0,
                Some("user") => 1,
                _ => 2,
            };
            untrimmed[k] += (c != c.trim()) as usize;
        }
    }
    println!("{} lines in {jsonl}: messages with leading/trailing whitespace: system {}, user {}, assistant {}", lines.len(), untrimmed[0], untrimmed[1], untrimmed[2]);
    if let Some(p) = args.get("ids-out") {
        let mut s = String::new();
        for (li, l) in lines.iter().enumerate() {
            let v: serde_json::Value = serde_json::from_str(l)?;
            let (ids, mask) = render(&tok, v["messages"].as_array().context("messages")?)?;
            s.push_str(&serde_json::json!({"line": li, "input_ids": ids, "mask": mask}).to_string());
            s.push('\n');
        }
        std::fs::write(p, s)?;
        println!("loki-scribe ids for every line -> {p}");
    }
    println!("{}", if all_same { "tokens: all examples identical" } else { "tokens: DIFFERENCES (see above)" });
    Ok(())
}

// ------------------------------------------------------------------------------------------------ P4: the step

/// Load the model and the LoRA to train from (`--lora FILE`) as a `LoraSet` installed on its targets.
fn load_train(args: &Args) -> Result<(Arc<loki_scribe::cuda::Device>, Qwen4Model, LoraSet, f64, BTreeMap<&'static str, usize>)> {
    let dev = gpu::device()?;
    let mut mem = BTreeMap::new();
    mem.insert("card_before_load", gpu::used_bytes(&dev));
    let t0 = Instant::now();
    let g = Arc::new(Gguf::open(Path::new(args.req("model")?))?);
    let m = Qwen4Model::load(dev.clone(), g.clone(), 4096, &|_, _| {})?;
    let set = LoraSet::from_file(&dev, &g, Path::new(args.req("lora")?))?;
    set.install(&m)?;
    dev.sync()?;
    mem.insert("card_after_load", gpu::used_bytes(&dev));
    mem.insert("model_and_lora", gpu::pool_used(&dev).0);
    gpu::pool_reset_high(&dev);
    Ok((dev, m, set, t0.elapsed().as_secs_f64(), mem))
}

fn attn_impl(args: &Args) -> Result<AttnImpl> {
    Ok(match args.get("attn").unwrap_or("exact") {
        "exact" => AttnImpl::Exact,
        "tc" => AttnImpl::TensorCore,
        o => bail!("--attn {o}: exact or tc"),
    })
}

fn gib(b: usize) -> f64 {
    b as f64 / GIB
}

fn vram_json(tr: &Trainer) -> serde_json::Value {
    let v = tr.vram();
    serde_json::json!({"fwd_scratch": gib(v.fwd_scratch), "bwd_fixed": gib(v.bwd_fixed), "shared_arena": gib(v.shared_arena), "keep": gib(v.keep), "grads_and_buffers": gib(v.grads), "total": gib(v.total())})
}

fn print_batch(o: &BatchOut) {
    for (i, ex) in o.examples.iter().enumerate() {
        let tm = &ex.times;
        eprintln!(
            "  example {i}: trained {:>4}  loss_sum {:>10.4}  mean CE {:.4}   fwd {:.3}s head {:.3}s recompute {:.3}s bwd {:.3}s = {:.3}s",
            ex.ntok,
            ex.loss_sum,
            ex.loss_sum / ex.ntok.max(1) as f64,
            tm.fwd,
            tm.head,
            tm.recompute,
            tm.bwd,
            tm.total()
        );
    }
    let tm = &o.times;
    eprintln!("  batch: loss {:.7} over {} tokens; fwd {:.3}s head {:.3}s recompute {:.3}s bwd {:.3}s = {:.3}s", o.loss, o.n_tok, tm.fwd, tm.head, tm.recompute, tm.bwd, tm.total());
}

fn grads(args: &Args) -> Result<()> {
    let batch = st::read_batch(Path::new(args.req("batch")?))?;
    let out_path = PathBuf::from(args.req("out")?);
    let reps = args.num("reps", 2)?.max(1);
    let _lock = lock(args)?;
    let (dev, m, set, t_load, mut mem) = load_train(args)?;
    let nl = m.cfg.n_layer;
    let layers = args.num("layers", nl)?;
    let tmax = batch.iter().map(|e| e.ids.len()).max().unwrap();
    let mut tr = Trainer::new(&m, tmax, layers, attn_impl(args)?)?;
    tr.verify_recompute = args.get("verify-recompute").is_some();
    if let Some(eps) = args.get("perturb") {
        let eps: f64 = eps.parse().context("--perturb")?;
        let mut rng = Rng::new(args.num("seed", 777)? as u64);
        let p: Vec<f32> = set.p.to_f32_vec(&dev)?.iter().map(|x| (*x as f64 * (1.0 + eps * rng.normal())) as f32).collect();
        dev.htod_at(set.p.ptr, loki_scribe::model::bytes_of(&p))?;
        set.cast(&dev)?;
    }
    if let Some(p) = args.get("save-lora") {
        set.save(&dev, &set.p, false, Path::new(p), &BTreeMap::new())?;
    }
    let start: Option<(usize, BTreeMap<String, st::StTensor>)> = match args.get("start-from") {
        Some(s) => {
            let (p, l) = s.rsplit_once(':').context("--start-from FILE:LAYER")?;
            let l: usize = l.parse().context("--start-from layer")?;
            Some((l + 1, st::read(Path::new(p))?.0))
        }
        None => None,
    };
    let starts: Option<(usize, Vec<Vec<f32>>)> = match &start {
        Some((l0, refd)) => Some((*l0, (0..batch.len()).map(|i| refd.get(&format!("hidden.{i}.{}", l0 - 1)).with_context(|| format!("--start-from: no hidden.{i}.{}", l0 - 1))?.f32s()).collect::<Result<Vec<_>>>()?)),
        None => None,
    };
    dev.sync()?;
    mem.insert("with_trainer", gpu::pool_used(&dev).0);
    eprintln!("model loaded in {t_load:.1}s; {layers} of {nl} layers; LoRA {} targets, {} params; trainer scratch {:.3} GiB for {tmax} rows; host store {:.2} GiB", set.targets.len(), set.n_params, gib(tr.vram().total()), gib(tr.store.bytes()));
    let mut first: Option<(Vec<f32>, Vec<f64>)> = None;
    let mut deterministic = true;
    let mut last: Option<BatchOut> = None;
    let mut all_times = Vec::new();
    let mut g = Vec::new();
    for rep in 0..reps {
        set.zero_grads(&dev)?;
        let o = match &starts {
            None => tr.step_batch(&set, &batch)?,
            Some((l0, hs)) => {
                tr.check_set(&set)?;
                let n_tok: usize = batch.iter().map(trained_tokens).sum();
                let mut o = BatchOut { loss: 0.0, n_tok, loss_sum: vec![], ntok: vec![], examples: vec![], times: Default::default() };
                for (ex, h) in batch.iter().zip(hs) {
                    let r = tr.step_from(&set, ex, 1.0 / n_tok as f32, Some((*l0, h)))?;
                    o.loss_sum.push(r.loss_sum);
                    o.ntok.push(r.ntok);
                    o.times.add(&r.times);
                    o.examples.push(r);
                }
                o.loss = o.loss_sum.iter().sum::<f64>() / n_tok as f64;
                o
            }
        };
        g = set.g.to_f32_vec(&dev)?;
        eprintln!("rep {rep}:");
        print_batch(&o);
        all_times.push(o.examples.iter().map(|e| e.times.json()).collect::<Vec<_>>());
        match &first {
            None => first = Some((g.clone(), o.loss_sum.clone())),
            Some((g0, l0)) => {
                let same = g0.iter().zip(&g).all(|(a, b)| a.to_bits() == b.to_bits()) && l0.iter().zip(&o.loss_sum).all(|(a, b)| a.to_bits() == b.to_bits());
                deterministic &= same;
            }
        }
        last = Some(o);
    }
    let o = last.unwrap();
    mem.insert("peak", gpu::pool_used(&dev).1);
    mem.insert("card_after_step", gpu::used_bytes(&dev));
    let mut out = st::Out::default();
    let r = set.rank;
    for t in &set.targets {
        out.f32(&format!("grad.blk.{}.{}.lora_a", t.layer, t.name), &[r, t.k], &g[t.off_a..t.off_a + r * t.k]);
        out.f32(&format!("grad.blk.{}.{}.lora_b", t.layer, t.name), &[t.n, r], &g[t.off_b..t.off_b + t.n * r]);
    }
    out.f32("loss", &[1], &[o.loss as f32]);
    out.f64("loss_f64", &[1], &[o.loss]);
    out.f64("loss_sum", &[batch.len()], &o.loss_sum);
    out.i32("ntok", &[batch.len()], &o.ntok.iter().map(|&x| x as i32).collect::<Vec<_>>());
    for (i, ex) in o.examples.iter().enumerate() {
        out.f32(&format!("ce_trained.{i}"), &[ex.ce.len()], &ex.ce);
    }
    let gnorm = g.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let extra = mem["peak"].saturating_sub(mem["model_and_lora"]);
    let meta = serde_json::json!({
        "tool": "loki-scribe-tune scribe_tune_check grads (P4 step)",
        "device": "cuda (RTX 4090)", "dtype": "bf16 GEMM operands / f32 activations, residual, grads",
        "layers": layers, "lora": args.get("lora"), "gguf": args.get("model"), "batch": args.get("batch"),
        "attn": format!("{:?}", tr.f.attn_impl),
        "loss": o.loss, "loss_sum": o.loss_sum, "ntok": o.ntok, "grad_norm": gnorm,
        "time_step_s": o.times.total(), "times_batch": o.times.json(), "times_per_example": all_times, "load_s": t_load,
        "deterministic_across_reps": deterministic, "reps": reps,
        "verify_recompute": tr.verify_recompute, "recompute_mismatches": tr.recompute_mismatches,
        "peak_vram_alloc_gib": gib(extra), "trainer_vram_gib": vram_json(&tr),
        "vram_used_gib": mem.iter().map(|(k, v)| (k.to_string(), gib(*v))).collect::<BTreeMap<_, _>>(),
        "host_store_gib": gib(tr.store.bytes()),
        "argv": std::env::args().collect::<Vec<_>>(),
    });
    let mut md = BTreeMap::new();
    md.insert("ref".to_string(), meta.to_string());
    st::write(&out_path, &out, &md)?;
    std::fs::write(out_path.with_extension("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    eprintln!("loss {:.7}; grad norm {gnorm:.6e}; per example {:?}", o.loss, o.loss_sum.iter().zip(&o.ntok).map(|(s, n)| format!("{:.4}", s / *n as f64)).collect::<Vec<_>>());
    eprintln!("steps bitwise identical across {reps} reps: {deterministic}");
    if tr.verify_recompute {
        eprintln!("recompute vs forward: {}", if tr.recompute_mismatches.is_empty() { "bitwise identical for every layer".to_string() } else { format!("MISMATCH {:?}", tr.recompute_mismatches) });
    }
    eprintln!("VRAM (GiB): {}", mem.iter().map(|(k, v)| format!("{k} {:.3}", gib(*v))).collect::<Vec<_>>().join(", "));
    eprintln!("VRAM on top of model + LoRA (pool peak - before): {:.3} GiB; trainer buffers {}", gib(extra), vram_json(&tr));
    println!("{}", out_path.display());
    Ok(())
}

fn dd(args: &Args) -> Result<()> {
    let batch = st::read_batch(Path::new(args.req("batch")?))?;
    let range: f64 = args.get("range").unwrap_or("0.08").parse().context("--range")?;
    let kpts = args.num("points", 8)?.max(2);
    let tol: f64 = args.get("tol").unwrap_or("0.05").parse().context("--tol")?;
    let _lock = lock(args)?;
    let (dev, m, set, _, _) = load_train(args)?;
    let nl = m.cfg.n_layer;
    let layers = args.num("layers", nl)?;
    let tmax = batch.iter().map(|e| e.ids.len()).max().unwrap();
    let mut tr = Trainer::new(&m, tmax, layers, attn_impl(args)?)?;
    set.zero_grads(&dev)?;
    let o = tr.step_batch(&set, &batch)?;
    let g = set.g.to_f32_vec(&dev)?;
    let p0 = set.p.to_f32_vec(&dev)?;
    let (l0, _) = tr.loss_batch(&batch)?;
    eprintln!("step loss {:.7}, loss-only forward {:.7} ({})", o.loss, l0, if l0.to_bits() == o.loss.to_bits() { "bitwise equal" } else { "DIFFERENT" });
    // --routing frozen (default): every loss evaluation replays the expert choice of the step at p0, so the loss is
    // smooth along d (the gradient is that of the frozen choice); free: the router's own top-8 (piecewise smooth)
    let frozen = match args.get("routing").unwrap_or("frozen") {
        "frozen" => true,
        "free" => false,
        o => bail!("--routing {o}: frozen or free"),
    };
    if frozen {
        *tr.f.route.borrow_mut() = Route::Record(Vec::new());
        let lr = tr.loss_batch(&batch)?.0;
        ensure!(lr.to_bits() == l0.to_bits(), "recording the routing changed the loss");
        let rec = match std::mem::replace(&mut *tr.f.route.borrow_mut(), Route::Free) {
            Route::Record(v) => v,
            _ => unreachable!(),
        };
        *tr.f.route.borrow_mut() = Route::Replay(rec, 0);
    }
    let rewind = |tr: &Trainer| {
        if let Route::Replay(_, i) = &mut *tr.f.route.borrow_mut() {
            *i = 0;
        }
    };
    rewind(&tr);
    let lrep = tr.loss_batch(&batch)?.0;
    ensure!(lrep.to_bits() == l0.to_bits(), "the replayed routing does not reproduce the loss at p0 ({lrep} vs {l0})");
    let set_p = |v: &[f32]| -> Result<()> {
        dev.htod_at(set.p.ptr, loki_scribe::model::bytes_of(v))?;
        set.cast(&dev)
    };
    let gnorm2: f64 = g.iter().map(|x| (*x as f64).powi(2)).sum();
    // ---- directions
    let n = g.len();
    let mask = |pick: &dyn Fn(&loki_scribe_tune::bwd_lora::Target, bool) -> bool| -> Vec<f32> {
        let mut d = vec![0f32; n];
        for t in &set.targets {
            let r = set.rank;
            if pick(t, true) {
                d[t.off_a..t.off_a + r * t.k].copy_from_slice(&g[t.off_a..t.off_a + r * t.k]);
            }
            if pick(t, false) {
                d[t.off_b..t.off_b + t.n * r].copy_from_slice(&g[t.off_b..t.off_b + t.n * r]);
            }
        }
        d
    };
    let mut dirs: Vec<(String, Vec<f32>)> = vec![("all (gradient direction)".into(), g.clone())];
    let kinds: Vec<String> = {
        let mut k: Vec<String> = set.targets.iter().filter(|t| t.layer < layers).map(|t| t.name.clone()).collect();
        k.sort();
        k.dedup();
        k
    };
    for kind in &kinds {
        dirs.push((format!("{kind} only"), mask(&|t, _| &t.name == kind)));
    }
    dirs.push(("lora_a only".into(), mask(&|_, a| a)));
    dirs.push(("lora_b only".into(), mask(&|_, a| !a)));
    let mid = layers / 2;
    let mid_gdn = (mid..layers).chain(0..mid).find(|&l| !m.cfg.is_attn(l));
    let mid_attn = (mid..layers).chain(0..mid).find(|&l| m.cfg.is_attn(l));
    let mut single: Vec<(usize, &str)> = vec![(0, "first")];
    if let Some(l) = mid_gdn {
        single.push((l, "middle DeltaNet"));
    }
    if let Some(l) = mid_attn {
        single.push((l, "middle attention"));
    }
    single.push((layers - 1, "last"));
    let mut seen = Vec::new();
    for (l, what) in single {
        if seen.contains(&l) {
            continue;
        }
        seen.push(l);
        dirs.push((format!("layer {l} only ({what})"), mask(&|t, _| t.layer == l)));
    }
    // random directions: g with every coordinate reweighted by 1 + N(0,1) (cos(d, g) ~ 0.7), a random half of the
    // coordinates, and a pure Gaussian direction (per tensor scaled to the gradient's rms; <g, d> ~ |g|^2 / sqrt(n))
    let mut rng = Rng::new(12345);
    dirs.push(("random: g * (1 + N(0,1))".into(), g.iter().map(|x| x * (1.0 + rng.normal() as f32)).collect()));
    dirs.push(("random: half of the coordinates of g".into(), g.iter().map(|x| if rng.uniform() < 0.5 { *x } else { 0.0 }).collect()));
    {
        let mut d = vec![0f32; n];
        for t in &set.targets {
            for (o0, len) in [(t.off_a, set.rank * t.k), (t.off_b, t.n * set.rank)] {
                let rms = (g[o0..o0 + len].iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / len as f64).sqrt();
                for x in &mut d[o0..o0 + len] {
                    *x = (rng.normal() * rms) as f32;
                }
            }
        }
        dirs.push(("random: pure Gaussian (informational)".into(), d));
    }
    let mut fails = 0;
    let mut res_json = Vec::new();
    println!("directional derivatives (loss {:.6}, |g| {:.4e}, tol {tol}):", o.loss, gnorm2.sqrt());
    for (name, d) in &dirs {
        let gd: f64 = g.iter().zip(d).map(|(a, b)| *a as f64 * *b as f64).sum();
        let dn: f64 = d.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        if gd == 0.0 {
            println!("  {name:<44} zero <g,d>, skipped");
            continue;
        }
        // the loss along d at eps_k = k * eps0, k = -K..K, eps0 so that the outermost point moves the loss by
        // --range along the gradient's prediction; the slope at 0 from a cubic least-squares fit, its standard error
        // from the fit residuals (routing-flip jumps make the loss piecewise smooth: the residuals measure them)
        let eps0 = range / gd.abs() / kpts as f64;
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut at = std::collections::BTreeMap::new();
        for k in -(kpts as i64)..=(kpts as i64) {
            let y = if k == 0 {
                l0
            } else {
                let eps = k as f64 * eps0;
                let pv: Vec<f32> = p0.iter().zip(d).map(|(a, b)| (*a as f64 + eps * *b as f64) as f32).collect();
                set_p(&pv)?;
                rewind(&tr);
                tr.loss_batch(&batch)?.0
            };
            at.insert(k, y);
            xs.push(k as f64 / kpts as f64);
            ys.push(y);
        }
        set_p(&p0)?;
        let (c, se) = cubic_fit(&xs, &ys);
        let scale = kpts as f64 * eps0;
        let slope = c[1] / scale;
        let se_slope = se[1] / scale;
        let err = (slope - gd).abs() / gd.abs();
        let se_rel = se_slope / gd.abs();
        // two-point central differences (tune_check style) at k = K/3 and K
        let cd = |k: i64| (at[&k] - at[&-k]) / (2.0 * k as f64 * eps0);
        let (k1, k2) = ((kpts as i64 / 3).max(1), kpts as i64);
        let fds = vec![cd(k1), cd(k2)];
        let errs: Vec<f64> = fds.iter().map(|f| (f - gd).abs() / gd.abs()).collect();
        let lim = tol.max(3.0 * se_rel);
        let info = name.contains("informational");
        let ok = err <= lim;
        if !ok && !info {
            fails += 1;
        }
        let cosgd = gd / (gnorm2.sqrt() * dn);
        println!(
            "  {name:<40} <g,d> {gd:+.4e}  fit {slope:+.4e} +- {se_slope:.1e}  err {err:.2e} (lim {lim:.2e}) {}  | cd(dL={:.3}/{:.3}) {:.2e}/{:.2e}  cos(g,d) {cosgd:.3}",
            if info { "(info)" } else if ok { "ok  " } else { "FAIL" },
            range * k1 as f64 / kpts as f64,
            range,
            errs[0],
            errs[1]
        );
        res_json.push(serde_json::json!({"direction": name, "gd": gd, "fit_slope": slope, "fit_se": se_slope, "err": err, "se_rel": se_rel, "limit": lim, "cd": fds, "cd_relerr": errs, "cd_dl": [range * k1 as f64 / kpts as f64, range], "losses": ys, "eps0": eps0, "cos_g_d": cosgd, "ok": ok || info}));
    }
    rewind(&tr);
    let l_back = tr.loss_batch(&batch)?.0;
    ensure!(l_back.to_bits() == l0.to_bits(), "restoring the parameters did not restore the loss ({l_back} vs {l0})");
    println!("{} directions, {fails} outside max(tol {tol}, 3 x the fit's standard error)", res_json.len());
    if let Some(p) = args.get("json") {
        std::fs::write(p, serde_json::to_string_pretty(&serde_json::json!({"layers": layers, "loss": o.loss, "routing": if frozen { "frozen" } else { "free" }, "range": range, "points": kpts, "tol": tol, "attn": format!("{:?}", tr.f.attn_impl), "results": res_json}))?)?;
    }
    Ok(())
}

fn step_bench(args: &Args) -> Result<()> {
    let len = args.num("len", 2048)?;
    let reps = args.num("reps", 2)?.max(1);
    let _lock = lock(args)?;
    let (dev, m, set, t_load, mut mem) = load_train(args)?;
    let layers = args.num("layers", m.cfg.n_layer)?;
    let mut s: u64 = 0x9E3779B97F4A7C15;
    let ids: Vec<u32> = (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % 200_000) as u32 + 1000
        })
        .collect();
    let mask: Vec<u8> = (0..len).map(|i| (i >= len / 2) as u8).collect();
    let ex = Example { ids, mask };
    let mut tr = Trainer::new(&m, len, layers, attn_impl(args)?)?;
    dev.sync()?;
    mem.insert("with_trainer", gpu::pool_used(&dev).0);
    eprintln!("model loaded in {t_load:.1}s; {len} tokens ({} trained), {layers} layers; trainer scratch {}; host store {:.2} GiB pinned", trained_tokens(&ex), vram_json(&tr), gib(tr.store.bytes()));
    let mut g0: Option<Vec<f32>> = None;
    let mut deterministic = true;
    for rep in 0..reps {
        set.zero_grads(&dev)?;
        let o = tr.step_batch(&set, std::slice::from_ref(&ex))?;
        let g = set.g.to_f32_vec(&dev)?;
        eprintln!("rep {rep}:");
        print_batch(&o);
        match &g0 {
            None => g0 = Some(g),
            Some(a) => deterministic &= a.iter().zip(&g).all(|(x, y)| x.to_bits() == y.to_bits()),
        }
    }
    mem.insert("peak", gpu::pool_used(&dev).1);
    mem.insert("card_after_step", gpu::used_bytes(&dev));
    loki_scribe::model::PROF.report();
    eprintln!("gradients bitwise identical across {reps} reps: {deterministic}");
    eprintln!("VRAM (GiB): {}", mem.iter().map(|(k, v)| format!("{k} {:.3}", gib(*v))).collect::<Vec<_>>().join(", "));
    eprintln!("VRAM on top of model + LoRA (pool peak - before): {:.3} GiB", gib(mem["peak"].saturating_sub(mem["model_and_lora"])));
    Ok(())
}

/// Least-squares cubic y = c0 + c1 x + c2 x^2 + c3 x^3: (coefficients, their standard errors from the residuals).
fn cubic_fit(x: &[f64], y: &[f64]) -> ([f64; 4], [f64; 4]) {
    let n = x.len();
    let mut a = [[0f64; 4]; 4];
    let mut b = [0f64; 4];
    for (xi, yi) in x.iter().zip(y) {
        let p = [1.0, *xi, xi * xi, xi * xi * xi];
        for i in 0..4 {
            b[i] += p[i] * yi;
            for j in 0..4 {
                a[i][j] += p[i] * p[j];
            }
        }
    }
    // inverse of the 4x4 normal matrix (Gauss-Jordan)
    let mut m = [[0f64; 8]; 4];
    for i in 0..4 {
        m[i][..4].copy_from_slice(&a[i]);
        m[i][4 + i] = 1.0;
    }
    for col in 0..4 {
        let piv = (col..4).max_by(|&p, &q| m[p][col].abs().partial_cmp(&m[q][col].abs()).unwrap()).unwrap();
        m.swap(col, piv);
        let d = m[col][col];
        for v in m[col].iter_mut() {
            *v /= d;
        }
        for r in 0..4 {
            if r != col {
                let f = m[r][col];
                for k in 0..8 {
                    m[r][k] -= f * m[col][k];
                }
            }
        }
    }
    let inv: Vec<[f64; 4]> = (0..4).map(|i| [m[i][4], m[i][5], m[i][6], m[i][7]]).collect();
    let mut c = [0f64; 4];
    for i in 0..4 {
        c[i] = (0..4).map(|j| inv[i][j] * b[j]).sum();
    }
    let rss: f64 = x.iter().zip(y).map(|(xi, yi)| (yi - (c[0] + c[1] * xi + c[2] * xi * xi + c[3] * xi * xi * xi)).powi(2)).sum();
    let s2 = rss / (n.saturating_sub(4)).max(1) as f64;
    let mut se = [0f64; 4];
    for i in 0..4 {
        se[i] = (s2 * inv[i][i]).sqrt();
    }
    (c, se)
}

// ------------------------------------------------------------------------------------------------ P5: the loop

fn cmp_bits(name: &str, a: &[f32], b: &[f32]) -> bool {
    let n = a.len().min(b.len());
    let bad = (0..n).filter(|&i| a[i].to_bits() != b[i].to_bits()).count();
    let maxd = (0..n).map(|i| (a[i] - b[i]).abs()).fold(0f32, f32::max);
    let ok = a.len() == b.len() && bad == 0;
    println!("  {name}: {} values, {bad} differ (max |diff| {maxd:e}){}", a.len(), if a.len() != b.len() { format!(", LENGTHS {} vs {}", a.len(), b.len()) } else { String::new() });
    ok
}

fn loop_check(args: &Args) -> Result<()> {
    use loki_scribe_tune::{cli, data, plan};
    let run = PathBuf::from(args.req("run")?);
    let gdir = PathBuf::from(args.req("grads")?);
    let cfg = cli::read_config(&run)?;
    let g = Arc::new(Gguf::open(&cfg.model)?);
    let tok = Tokenizer::from_gguf(&g)?;
    let read = |f: &str| -> Result<Vec<String>> { Ok(std::fs::read_to_string(run.join(f))?.lines().filter(|l| !l.trim().is_empty()).map(str::to_string).collect()) };
    let (train, _) = data::tokenize(&tok, &read(&cfg.train.file)?, cfg.max_tokens)?;
    let val = match &cfg.val {
        Some(v) => data::tokenize(&tok, &read(&v.file)?, cfg.max_tokens)?.0,
        None => Vec::new(),
    };
    let n = train.len();
    // the first batch: the first cfg.batch entries of epoch 0's permutation
    let idx: Vec<usize> = plan::perm(cfg.seed, 0, n)[..cfg.batch].to_vec();
    ensure!(idx == plan::batch(cfg.seed, 0, cfg.batch, n), "plan::batch disagrees with epoch 0's permutation");
    let exs: Vec<Example> = idx.iter().map(|&i| train[i].ex.clone()).collect();
    println!("run {}: {} examples, batch {} = lines {:?}", run.display(), n, cfg.batch, idx.iter().map(|&i| train[i].line + 1).collect::<Vec<_>>());
    let _l = lock(args)?;
    let dev = gpu::device()?;
    let m = Qwen4Model::load(dev.clone(), g.clone(), 4096, &|_, _| {})?;
    let list = cli::target_list(&m.cfg, &cfg.targets);
    let set = LoraSet::new(&dev, &g, &list, cfg.rank, cfg.alpha, cfg.seed)?;
    set.install(&m)?;
    let max_rows = train.iter().chain(val.iter()).map(|i| i.ex.ids.len()).max().unwrap_or(2).max(2);
    let attn = match cfg.attn {
        cli::Attn::Exact => AttnImpl::Exact,
        cli::Attn::Tc => AttnImpl::TensorCore,
    };
    let mut tr = Trainer::new(&m, max_rows, m.cfg.n_layer, attn)?;
    set.zero_grads(&dev)?;
    let o = tr.step_batch(&set, &exs)?;
    let gn = set.grad_norm(&dev)?;
    let log = std::fs::read_to_string(run.join("log.jsonl"))?;
    let l1: serde_json::Value = log.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).find(|v| v["step"] == 1 && v.get("loss").is_some()).context("log.jsonl has no step 1")?;
    let (cl, cg) = (l1["loss"].as_f64().unwrap_or(f64::NAN), l1["grad_norm"].as_f64().unwrap_or(f64::NAN));
    println!("step 1: direct loss {:.10} ({} trained tokens), CLI {:.10}: {}", o.loss, o.n_tok, cl, if o.loss.to_bits() == cl.to_bits() { "bitwise equal" } else { "DIFFERENT" });
    println!("        direct grad norm {gn:.10}, CLI {cg:.10}: {}", if gn.to_bits() == cg.to_bits() { "bitwise equal" } else { "DIFFERENT" });
    let mut ok = o.loss.to_bits() == cl.to_bits() && gn.to_bits() == cg.to_bits();
    // gradients vs the CLI's dump (file layout: per target lora_a then lora_b)
    let gp = gdir.join(format!("grads-{}.safetensors", cli::ckpt_name(1)));
    let (gt, _) = st::read(&gp)?;
    let mine = set.g.to_f32_vec(&dev)?;
    let mut theirs = vec![0f32; set.n_params];
    for t in &set.targets {
        let a = gt.get(&format!("blk.{}.{}.lora_a", t.layer, t.name)).context("grad lora_a missing")?.f32s()?;
        let b = gt.get(&format!("blk.{}.{}.lora_b", t.layer, t.name)).context("grad lora_b missing")?.f32s()?;
        theirs[t.off_a..t.off_a + a.len()].copy_from_slice(&a);
        theirs[t.off_b..t.off_b + b.len()].copy_from_slice(&b);
    }
    println!("gradients vs {}:", gp.display());
    ok &= cmp_bits("LoRA gradients", &mine, &theirs);
    let gnorm_ref = mine.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    println!("  |g| from the host copy (f64 sum): {gnorm_ref:.10}");
    // optimizer step as the CLI does it
    let clip = if cfg.grad_clip > 0.0 && gn > cfg.grad_clip as f64 { cfg.grad_clip as f64 / gn } else { 1.0 };
    let lr = plan::lr(cfg.lr, 0, cfg.steps, cfg.warmup, cfg.schedule, cfg.min_lr);
    println!("optimizer: lr {lr:e} (log {}), clip factor {clip:.6}, wd {}", l1["lr"], cfg.weight_decay);
    set.step(&dev, lr, cfg.weight_decay, 1, clip as f32)?;
    let sp = run.join("checkpoints").join(cli::ckpt_name(1)).join("state.safetensors");
    let (stt, _) = st::read(&sp)?;
    println!("state vs {}:", sp.display());
    for (name, t) in [("params", &set.p), ("adam_m", &set.m), ("adam_v", &set.v)] {
        ok &= cmp_bits(name, &t.to_f32_vec(&dev)?, &stt.get(name).context("state")?.f32s()?);
    }
    println!("{}", if ok { "loop-check: the CLI's first step is bitwise the direct library calls" } else { "loop-check: DIFFERENCES (see above)" });
    Ok(())
}
