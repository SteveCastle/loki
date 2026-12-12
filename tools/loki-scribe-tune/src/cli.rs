//! The loki-scribe-tune command line: a run folder per LoRA, from chat JSONL to a trained, checkpointed Qwen4 LoRA
//! (loki-tune's design: run.json, checkpoints/, samples/, log.jsonl, NAME.safetensors, resume / branch, STOP file).
use crate::bwd_lora::{default_targets, target_linear, LoraSet};
use crate::data::{self, Item, SetInfo};
use crate::fwd::AttnImpl;
use crate::gpu::{self, GpuLock};
use crate::plan::{self, Schedule};
use crate::step::{trained_tokens, Trainer};
use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, ValueEnum};
use loki_scribe::chat::Think;
use loki_scribe::decoder::Decoder;
use loki_scribe::engine::{Engine, Job, Output, Params, Sampling};
use loki_scribe::gguf::Gguf;
use loki_scribe::lora::LoraSpec;
use loki_scribe::models::{self, MtpSource};
use loki_scribe::qwen4::Qwen4Model;
use loki_scribe::tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const PROG: &str = "loki-scribe-tune";

/// The plan's LoRA targets (attention-only recipe, GGUF names).
pub const KINDS: [&str; 7] = ["attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv_gate", "ssm_beta_alpha", "ssm_out"];

const AFTER_HELP: &str = r#"INPUTS
  Chat JSONL files (- = one of them on stdin): one {"messages": [system, user, assistant]} per line (the system
  message is optional; one turn). Each line is rendered with loki-scribe's own Qwen4 chat template and tokenizer,
  exactly the prompt loki-scribe builds at inference (thinking off), then the reply, <|im_end|> and a newline. The
  loss covers the reply and <|im_end|> only. Examples longer than --max-tokens (default and maximum 2048, where
  Qwen4's dense attention ends) are dropped and counted, never truncated. --val FILE: a held-out set (same format)
  for validation loss and previews. The lines are copied into the run folder, so a run resumes on its own data.

TRAINING (defaults)
  rank 16, alpha 16, AdamW lr 1e-4 (wd 0, betas 0.9/0.999), 3% linear warmup then cosine to 0, gradient clipping 1.0,
  --batch 8 examples per optimizer step (gradient accumulation; the loss is the mean over the batch's reply tokens),
  1 epoch (--epochs F or --steps N), shuffled epochs from --seed. Targets: all 130 attention projections of the
  plan (full attention: attn_q, attn_k, attn_v, attn_output; DeltaNet: attn_qkv_gate, ssm_beta_alpha, ssm_out;
  --targets takes a comma list of these). The base model stays quantized and frozen (experts, router, n-gram table).
  --attn tc uses the tensor-core attention kernel (7% faster, within bf16 noise of the default exact kernel).

RUN FOLDER (-o DIR, default ./NAME)
  run.json                          settings, data summary (counts, dropped, token stats), time estimate
  data/train.jsonl, data/val.jsonl  the lines trained / validated on (resume reads these)
  checkpoints/step-000100/          NAME-step000100.safetensors (the LoRA at that step) + state.safetensors
                                    (f32 parameters + Adam moments: exact resume)
  samples/step-000100.md            previews: greedy (DRY 0.8) replies to fixed --val prompts with the LoRA at that step
                                    (step-000000 = the base model), next to the reference reply
  log.jsonl                         per step {step, loss, avg, lr, grad_norm, secs, tokens, trained}; validation
                                    lines {step, val_loss, val_examples, val_tokens, secs}
  NAME.safetensors                  the final LoRA (NAME.gguf too with --gguf)

CHECKPOINTS AND RESUMING
  A checkpoint is written every --save-every steps (default 100), at the end, and when the run is stopped:
  Ctrl-C once finishes the step, saves and exits 130 (twice: exits at once), or create a file named STOP in the
  run folder. --resume DIR continues from the run's latest checkpoint, --resume DIR/checkpoints/step-000300 from
  that one: resuming an earlier checkpoint branches into DIR-from300 (or -o) and leaves the original untouched.
  Resumes are exact (bitwise the uninterrupted run). --steps/--epochs, --lr, --warmup, --schedule, --min-lr,
  --save-every, --val-every, --val-max, --previews, --preview-tokens, --weight-decay, --grad-clip and --attn may
  change on resume; the data, model, rank, alpha, targets, batch, seed and --max-tokens belong to the run.
  --dry-run tokenizes and plans (run.json, counts, token stats, time estimate) without the GPU; start it with
  --resume DIR.

OUTPUT
  stdout: the path of the final LoRA (the last checkpoint's when stopped; run.json's with --dry-run); --json one
  object {"lora", "run", "steps", "stopped", "checkpoints", "samples", "loss", "val_loss", "secs_per_step",
  "tokens_per_s", "vram_peak_gib", "pinned_gib", "gguf"}.
  stderr: progress, one parseable line per step:
    step 12/787 loss 2.3125 avg 2.4410 lr 4.8e-5 grad 0.412 17.31s/step eta 3h44m 512 tok/s
  Exit status: 0 done, 1 error, 2 usage error, 130 stopped (Ctrl-C / STOP) with a checkpoint saved.
  The LoRA is safetensors in the GGUF tensor layout (blk.N.NAME.lora_a [r, K], blk.N.NAME.lora_b [N, r], bf16,
  metadata lora_alpha, rank and the loki record: base model, rank, alpha, steps, data summary, loss, val loss,
  the training system prompt). It loads in loki-scribe --lora FILE[:SCALE]; pass the training system prompt with
  --system at inference. --gguf also writes a llama.cpp LoRA adapter (NAME.gguf); --to-gguf FILE converts one.

GPU
  One RTX 4090 class GPU (24 GB) for the whole run, nothing else on it. Qwen4-35B-A3B IQ4_XS: ~19.4 GB pool,
  up to 3.2 GB pinned host RAM per 2048-token example. --gpu-lock FILE (or $LOKI_GPU_LOCK) waits for FILE to
  vanish, holds it for the run and deletes it after.

EXAMPLES
  loki-scribe-tune train.jsonl --val val.jsonl --model Qwen4-35B-A3B-Uncensored-IQ4_XS --name voice-v1
  loki-scribe-tune --dry-run train.jsonl --val val.jsonl -m model.gguf -o runs/voice-v1   # counts + estimate
  loki-scribe-tune --resume runs/voice-v1                          # start a dry run / continue a stopped run
  loki-scribe-tune --resume runs/voice-v1 --epochs 2               # extend a finished run to 2 epochs
  loki-scribe-tune --resume runs/voice-v1/checkpoints/step-000300  # branch from an earlier checkpoint
  loki-scribe-tune --to-gguf runs/voice-v1/voice-v1.safetensors -m model.gguf   # llama.cpp adapter
  loki-scribe --model model.gguf --lora runs/voice-v1/voice-v1.safetensors --system "You are writing as ..." -p "..."
"#;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Attn {
    /// loki-scribe's attention kernel (the verified forward)
    Exact,
    /// tensor-core attention (faster, bf16-level differences)
    Tc,
}

#[derive(Parser, Debug)]
#[command(name = "loki-scribe-tune", version, about = "Train LoRAs for Qwen4 GGUF models (e.g. Qwen4-35B-A3B) on chat JSONL, directly on the quantized file (standalone CUDA trainer on loki-scribe's engine)", after_help = AFTER_HELP)]
pub struct Cli {
    /// Chat JSONL files ({"messages": [system, user, assistant]} per line); - = stdin
    pub inputs: Vec<String>,
    /// Validation set (chat JSONL; - = stdin): validation loss at each checkpoint, preview prompts
    #[arg(long)]
    pub val: Option<String>,
    /// Run folder (default ./NAME)
    #[arg(short, long)]
    pub out: Option<PathBuf>,
    /// LoRA name (file names); default: the first input's file name
    #[arg(long)]
    pub name: Option<String>,
    /// Base model (qwen4exp GGUF): a path, a name in the model folders, or Hugging Face publisher/repo:QUANT
    /// (default: $LOKI_SCRIBE_TUNE_MODEL)
    #[arg(short, long)]
    pub model: Option<String>,
    /// LoRA rank (multiple of 8) [default: 16]
    #[arg(long)]
    pub rank: Option<usize>,
    /// LoRA alpha [default: the rank]
    #[arg(long)]
    pub alpha: Option<f32>,
    /// Comma list of target projections (attn_q, attn_k, attn_v, attn_output, attn_qkv_gate, ssm_beta_alpha,
    /// ssm_out) or "all" [default: all]
    #[arg(long)]
    pub targets: Option<String>,
    /// Peak learning rate [default: 1e-4]
    #[arg(long)]
    pub lr: Option<f32>,
    /// Learning-rate schedule after warmup [default: cosine]
    #[arg(long, value_enum)]
    pub schedule: Option<Schedule>,
    /// Final learning rate as a fraction of --lr (cosine / linear) [default: 0]
    #[arg(long)]
    pub min_lr: Option<f32>,
    /// Warmup steps [default: 3% of the steps]
    #[arg(long)]
    pub warmup: Option<usize>,
    /// Examples per optimizer step (gradient accumulation) [default: 8]
    #[arg(long)]
    pub batch: Option<usize>,
    /// Passes over the training set [default: 1]
    #[arg(long)]
    pub epochs: Option<f64>,
    /// Optimizer steps (overrides --epochs)
    #[arg(long)]
    pub steps: Option<usize>,
    /// AdamW weight decay [default: 0]
    #[arg(long)]
    pub weight_decay: Option<f32>,
    /// Gradient clipping (global norm; 0 = off) [default: 1]
    #[arg(long)]
    pub grad_clip: Option<f32>,
    /// Longest example in tokens; longer ones are dropped (max 2048) [default: 2048]
    #[arg(long)]
    pub max_tokens: Option<usize>,
    /// Attention kernel [default: exact]
    #[arg(long, value_enum)]
    pub attn: Option<Attn>,
    /// Checkpoint every N steps [default: 100]
    #[arg(long)]
    pub save_every: Option<usize>,
    /// Validation loss every N steps (and at step 0) [default: --save-every]
    #[arg(long)]
    pub val_every: Option<usize>,
    /// Validate on N evenly spaced validation examples (0 = all) [default: 0]
    #[arg(long)]
    pub val_max: Option<usize>,
    /// Preview replies per checkpoint (fixed validation prompts; 0 = none) [default: 3]
    #[arg(long)]
    pub previews: Option<usize>,
    /// Most tokens per preview reply [default: 300]
    #[arg(long)]
    pub preview_tokens: Option<usize>,
    /// Seed for the LoRA init and the data order [default: 0]
    #[arg(long)]
    pub seed: Option<u64>,
    /// Continue a run (its folder: latest checkpoint) or branch from a checkpoint folder
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Tokenize and plan the run (RUN/run.json), print the summary and exit; start it with --resume RUN
    #[arg(long)]
    pub dry_run: bool,
    /// Also write the final LoRA as a llama.cpp GGUF adapter (NAME.gguf)
    #[arg(long)]
    pub gguf: bool,
    /// Convert this LoRA (.safetensors) to a llama.cpp GGUF adapter and exit (-o: the .gguf path)
    #[arg(long, value_name = "LORA")]
    pub to_gguf: Option<PathBuf>,
    /// Wait for this lock file to vanish, hold it while training (default: $LOKI_GPU_LOCK)
    #[arg(long)]
    pub gpu_lock: Option<PathBuf>,
    /// Caller's JSON object, stored verbatim in the LoRA's loki record (`meta`)
    #[arg(long)]
    pub meta: Option<String>,
    /// Write each step's accumulated gradients (before clipping) to DIR (verification)
    #[arg(long, hide = true)]
    pub dump_grads: Option<PathBuf>,
    /// No progress on stderr
    #[arg(short, long)]
    pub quiet: bool,
    /// One JSON object on stdout
    #[arg(long)]
    pub json: bool,
}

/// Everything a run is, saved as run.json.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub loki_scribe_tune: u32,
    pub version: String,
    pub name: String,
    pub model: PathBuf,
    pub model_bytes: u64,
    pub arch: String,
    pub rank: usize,
    pub alpha: f32,
    pub targets: Vec<String>,
    pub n_targets: usize,
    pub n_params: usize,
    pub lr: f32,
    pub schedule: Schedule,
    pub min_lr: f32,
    pub warmup: usize,
    pub batch: usize,
    /// --epochs as given (steps follow from it unless --steps was given)
    pub epochs: f64,
    pub steps_given: Option<usize>,
    pub steps: usize,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
    pub max_tokens: usize,
    pub attn: Attn,
    pub save_every: usize,
    pub val_every: usize,
    pub val_max: usize,
    pub previews: usize,
    pub preview_tokens: usize,
    pub gguf: bool,
    #[serde(default)]
    pub meta: Option<serde_json::Value>,
    pub train: SetInfo,
    pub val: Option<SetInfo>,
    /// the dry-run style time estimate (seconds) at the measured RTX 4090 speed
    #[serde(default)]
    pub estimate: Option<serde_json::Value>,
}

static STOP: AtomicUsize = AtomicUsize::new(0);
static LOCK_PATH: OnceLock<PathBuf> = OnceLock::new();

/// A usage error (exit status 2).
#[derive(Debug)]
struct Usage(String);
impl std::fmt::Display for Usage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Usage {}

macro_rules! usage {
    ($($t:tt)*) => { return Err(anyhow::Error::new(Usage(format!($($t)*)))) };
}
macro_rules! info {
    ($($t:tt)*) => { if !loki_scribe::log::quiet() { eprintln!($($t)*); } };
}

fn sanitize(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' }).collect();
    let s = s.trim_matches(['_', '.']).to_string();
    if s.is_empty() {
        "lora".into()
    } else {
        s
    }
}

pub fn ckpt_name(step: usize) -> String {
    format!("step-{step:06}")
}

pub fn hms(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

/// Checkpoints of a run, sorted by step.
pub fn checkpoints(run: &Path) -> Vec<(usize, PathBuf)> {
    let mut v: Vec<(usize, PathBuf)> = std::fs::read_dir(run.join("checkpoints"))
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| {
                    let p = e.path();
                    let step = p.file_name()?.to_str()?.strip_prefix("step-")?.parse().ok()?;
                    p.join("state.safetensors").is_file().then_some((step, p))
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

pub fn read_config(run: &Path) -> Result<Config> {
    let p = run.join("run.json");
    let s = std::fs::read_to_string(&p).with_context(|| format!("{} is not a loki-scribe-tune run (no run.json)", run.display()))?;
    serde_json::from_str(&s).with_context(|| format!("reading {}", p.display()))
}

fn write_config(run: &Path, c: &Config) -> Result<()> {
    let p = run.join("run.json");
    let tmp = run.join("run.json.part");
    std::fs::write(&tmp, serde_json::to_string_pretty(c)?)?;
    std::fs::rename(&tmp, &p).with_context(|| format!("writing {}", p.display()))
}

/// A safetensors file's metadata without reading its tensors.
pub fn st_meta(path: &Path) -> Result<BTreeMap<String, String>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let hl = u64::from_le_bytes(n) as usize;
    ensure!(hl < 100 << 20, "{}: not a safetensors file", path.display());
    let mut h = vec![0u8; hl];
    f.read_exact(&mut h)?;
    let v: serde_json::Value = serde_json::from_slice(&h).with_context(|| format!("{}: bad header", path.display()))?;
    Ok(v.get("__metadata__").and_then(|m| m.as_object()).map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))).collect()).unwrap_or_default())
}

fn state_record(path: &Path) -> Result<serde_json::Value> {
    let m = st_meta(path)?;
    let s = m.get("loki_scribe_tune").with_context(|| format!("{}: not a loki-scribe-tune checkpoint", path.display()))?;
    Ok(serde_json::from_str(s)?)
}

/// The (layer, name) targets of a run.
pub fn target_list(c: &loki_scribe::qwen4::Config, kinds: &[String]) -> Vec<(usize, String)> {
    default_targets(c, c.n_layer).into_iter().filter(|(_, n)| kinds.iter().any(|k| k == n)).collect()
}

fn parse_targets(s: Option<&str>) -> Result<Vec<String>> {
    let s = s.unwrap_or("all").trim();
    if s.is_empty() || s == "all" {
        return Ok(KINDS.iter().map(|k| k.to_string()).collect());
    }
    let mut v = Vec::new();
    for t in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        if !KINDS.contains(&t) {
            usage!("--targets: {t:?} is not a target (want a comma list of {} or all)", KINDS.join(", "));
        }
        if !v.iter().any(|x: &String| x == t) {
            v.push(t.to_string());
        }
    }
    // keep the canonical order
    Ok(KINDS.iter().filter(|k| v.iter().any(|x| x == *k)).map(|k| k.to_string()).collect())
}

// ------------------------------------------------------------------------------------------------ time estimate

/// Seconds per training example of T tokens on an RTX 4090 (forward + recompute + backward, exact attention), from
/// the measured P4/P5 step times; piecewise linear in T.
pub fn est_train_secs(t: usize) -> f64 {
    interp(&[(64.0, 1.60), (111.0, 1.90), (269.0, 2.44), (2048.0, 3.79)], t as f64)
}

/// Seconds per validation (forward-only) example of T tokens.
pub fn est_val_secs(t: usize) -> f64 {
    interp(&[(64.0, 0.55), (111.0, 0.61), (269.0, 0.79), (2048.0, 1.30)], t as f64)
}

fn interp(pts: &[(f64, f64)], x: f64) -> f64 {
    if x <= pts[0].0 {
        return pts[0].1;
    }
    for w in pts.windows(2) {
        if x <= w[1].0 {
            return w[0].1 + (w[1].1 - w[0].1) * (x - w[0].0) / (w[1].0 - w[0].0);
        }
    }
    pts[pts.len() - 1].1
}

fn estimate(c: &Config, train: &[Item], val: &[Item]) -> serde_json::Value {
    let n = train.len().max(1);
    let per_epoch: f64 = train.iter().map(|i| est_train_secs(i.ex.ids.len())).sum();
    let examples = c.steps * c.batch;
    let train_s = per_epoch * examples as f64 / n as f64;
    let vsub = plan::spread(val.len(), c.val_max);
    let val_once: f64 = 0.0 + vsub.iter().map(|&i| est_val_secs(val[i].ex.ids.len())).sum::<f64>();
    let n_val = if val.is_empty() || c.val_every == 0 { 0 } else { c.steps / c.val_every + 1 + (c.steps % c.val_every != 0) as usize };
    let n_ckpt = c.steps / c.save_every + (c.steps % c.save_every != 0) as usize;
    // a preview: ~3 s of prefill + decode per reply, ~6 s to rebuild the trainer
    let prev = if c.previews > 0 { (n_ckpt + 1) as f64 * (6.0 + c.previews as f64 * (2.0 + c.preview_tokens as f64 / 60.0)) } else { 0.0 };
    let total = train_s + val_once * n_val as f64 + prev + 90.0;
    serde_json::json!({
        "secs_per_step": train_s / c.steps.max(1) as f64,
        "train_secs": train_s,
        "epoch_secs": per_epoch,
        "val_secs_each": val_once,
        "val_runs": n_val,
        "preview_secs": prev,
        "total_secs": total,
        "basis": "RTX 4090, Qwen4-35B-A3B IQ4_XS, exact attention (measured step times by sequence length)",
    })
}

// ------------------------------------------------------------------------------------------------ run setup

struct Start {
    run: PathBuf,
    cfg: Config,
    /// (step, checkpoint folder) to continue from
    from: Option<(usize, PathBuf)>,
    new: bool,
}

/// Settings that may change on resume.
fn overrides(cli: &Cli, c: &mut Config) -> Result<()> {
    if let Some(v) = cli.epochs {
        c.epochs = v;
        c.steps_given = None;
    }
    if let Some(v) = cli.steps {
        c.steps_given = Some(v);
    }
    if let Some(v) = cli.lr {
        c.lr = v;
    }
    if let Some(v) = cli.warmup {
        c.warmup = v;
    }
    if let Some(v) = cli.schedule {
        c.schedule = v;
    }
    if let Some(v) = cli.min_lr {
        c.min_lr = v;
    }
    if let Some(v) = cli.save_every {
        if c.val_every == c.save_every && cli.val_every.is_none() {
            c.val_every = v.max(1);
        }
        c.save_every = v.max(1);
    }
    if let Some(v) = cli.val_every {
        c.val_every = v;
    }
    if let Some(v) = cli.val_max {
        c.val_max = v;
    }
    if let Some(v) = cli.previews {
        c.previews = v.min(8);
    }
    if let Some(v) = cli.preview_tokens {
        c.preview_tokens = v.max(1);
    }
    if let Some(v) = cli.weight_decay {
        c.weight_decay = v;
    }
    if let Some(v) = cli.grad_clip {
        c.grad_clip = v;
    }
    if let Some(v) = cli.attn {
        c.attn = v;
    }
    if cli.gguf {
        c.gguf = true;
    }
    Ok(())
}

fn resume(cli: &Cli, at: &Path) -> Result<Start> {
    if !cli.inputs.is_empty() || cli.val.is_some() {
        usage!("--resume continues a run on its own data; give no inputs / --val");
    }
    for (set, flag) in [(cli.rank.is_some(), "--rank"), (cli.alpha.is_some(), "--alpha"), (cli.model.is_some(), "--model"), (cli.targets.is_some(), "--targets"), (cli.batch.is_some(), "--batch"), (cli.seed.is_some(), "--seed"), (cli.max_tokens.is_some(), "--max-tokens"), (cli.name.is_some(), "--name")] {
        if set {
            usage!("{flag} is fixed by the run being resumed");
        }
    }
    let (run, chosen) = if at.join("run.json").is_file() {
        let last = checkpoints(at).pop();
        (at.to_path_buf(), last)
    } else if at.join("state.safetensors").is_file() {
        let run = at.parent().and_then(Path::parent).context("a checkpoint folder lives in RUN/checkpoints/")?.to_path_buf();
        let step = state_record(&at.join("state.safetensors"))?["step"].as_u64().context("checkpoint without a step")? as usize;
        (run, Some((step, at.to_path_buf())))
    } else {
        usage!("{}: neither a run folder (run.json) nor a checkpoint folder (state.safetensors)", at.display());
    };
    let mut cfg = read_config(&run)?;
    overrides(cli, &mut cfg)?;
    let latest = checkpoints(&run).last().map(|c| c.0);
    let Some((step, ck)) = chosen else {
        // a dry run, or a run stopped before its first checkpoint: start it in place
        return Ok(Start { run, cfg, from: None, new: false });
    };
    let branch = cli.out.clone().filter(|o| o != &run).or_else(|| (Some(step) != latest).then(|| PathBuf::from(format!("{}-from{step}", run.display()))));
    match branch {
        None => Ok(Start { run, cfg, from: Some((step, ck)), new: false }),
        Some(dir) => {
            ensure!(!dir.join("run.json").exists(), "{} already holds a run; --resume it, or choose another -o", dir.display());
            let dst = dir.join("checkpoints").join(ckpt_name(step));
            std::fs::create_dir_all(&dst)?;
            for e in std::fs::read_dir(&ck)? {
                let p = e?.path();
                if p.is_file() {
                    std::fs::copy(&p, dst.join(p.file_name().unwrap()))?;
                }
            }
            std::fs::create_dir_all(dir.join("data"))?;
            for f in [&cfg.train.file].into_iter().chain(cfg.val.as_ref().map(|v| &v.file)) {
                std::fs::copy(run.join(f), dir.join(f)).with_context(|| format!("copying {f}"))?;
            }
            // the log up to the branch point
            if let Ok(s) = std::fs::read_to_string(run.join("log.jsonl")) {
                let kept: String = s.lines().filter(|l| serde_json::from_str::<serde_json::Value>(l).ok().and_then(|v| v["step"].as_u64()).map(|s| s as usize <= step).unwrap_or(false)).map(|l| format!("{l}\n")).collect();
                std::fs::write(dir.join("log.jsonl"), kept)?;
            }
            write_config(&dir, &cfg)?;
            info!("{PROG}: branching from {} at step {step} into {}", run.display(), dir.display());
            Ok(Start { run: dir, cfg, from: Some((step, dst)), new: false })
        }
    }
}

fn new_run(cli: &Cli) -> Result<Start> {
    if cli.inputs.is_empty() {
        usage!("no training data: give chat JSONL files (or - for stdin; see --help)");
    }
    if cli.val.as_deref() == Some("-") && cli.inputs.iter().any(|i| i == "-") {
        usage!("stdin (-) can be read only once");
    }
    let spec = cli.model.clone().or_else(|| std::env::var("LOKI_SCRIBE_TUNE_MODEL").ok().filter(|s| !s.trim().is_empty()));
    let Some(spec) = spec else {
        usage!("no base model: give --model (a qwen4exp GGUF: path, name in the model folders, or publisher/repo:QUANT) or set LOKI_SCRIBE_TUNE_MODEL");
    };
    let model = models::resolve_model(Some(&spec))?;
    let model = std::path::absolute(&model).unwrap_or(model);
    let g = Gguf::open(&model)?;
    let arch = g.s("general.architecture").unwrap_or("").to_string();
    ensure!(arch == "qwen4exp", "{}: architecture {arch:?}; loki-scribe-tune trains Qwen4 (qwen4exp) models", model.display());
    let name = sanitize(&cli.name.clone().unwrap_or_else(|| {
        let first = &cli.inputs[0];
        if first == "-" {
            "lora".into()
        } else {
            Path::new(first).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "lora".into())
        }
    }));
    let run = cli.out.clone().unwrap_or_else(|| PathBuf::from(&name));
    ensure!(!run.join("run.json").exists(), "{} already holds a run: continue it with --resume {}, or choose another -o", run.display(), run.display());
    let rank = cli.rank.unwrap_or(16);
    if !(rank % 8 == 0 && (8..=crate::bwd_linear::MAX_LORA_RANK).contains(&rank)) {
        usage!("--rank must be a multiple of 8 between 8 and {}", crate::bwd_linear::MAX_LORA_RANK);
    }
    let max_tokens = cli.max_tokens.unwrap_or(crate::fwd::MAX_ROWS);
    if !(2..=crate::fwd::MAX_ROWS).contains(&max_tokens) {
        usage!("--max-tokens {max_tokens}: 2..={} (past 2048 tokens Qwen4 switches to sparse attention)", crate::fwd::MAX_ROWS);
    }
    let batch = cli.batch.unwrap_or(8);
    if batch == 0 {
        usage!("--batch must be at least 1");
    }
    let meta = match &cli.meta {
        Some(m) => {
            let v: serde_json::Value = serde_json::from_str(m).map_err(|e| Usage(format!("--meta is not valid JSON: {e}")))?;
            if !v.is_object() {
                usage!("--meta must be a JSON object");
            }
            Some(v)
        }
        None => None,
    };
    // the data, copied into the run folder
    let (lines, per) = data::read_inputs(&cli.inputs)?;
    ensure!(!lines.is_empty(), "the training data has no lines");
    std::fs::create_dir_all(run.join("data")).with_context(|| format!("creating {}", run.display()))?;
    let write_set = |file: &str, lines: &[String], inputs: Vec<(String, usize)>| -> Result<SetInfo> {
        let mut body = lines.join("\n");
        body.push('\n');
        std::fs::write(run.join(file), &body)?;
        Ok(SetInfo { inputs, file: file.into(), fnv64: data::fnv64(body.as_bytes()), lines: lines.len(), ..Default::default() })
    };
    let train = write_set("data/train.jsonl", &lines, per)?;
    let val = match &cli.val {
        Some(v) => {
            let (vl, vp) = data::read_inputs(std::slice::from_ref(v))?;
            ensure!(!vl.is_empty(), "the validation set has no lines");
            Some(write_set("data/val.jsonl", &vl, vp)?)
        }
        None => None,
    };
    let save_every = cli.save_every.unwrap_or(100).max(1);
    let mut cfg = Config {
        loki_scribe_tune: 1,
        version: env!("CARGO_PKG_VERSION").into(),
        name,
        model_bytes: std::fs::metadata(&model).map(|m| m.len()).unwrap_or(0),
        model,
        arch,
        rank,
        alpha: cli.alpha.unwrap_or(rank as f32),
        targets: parse_targets(cli.targets.as_deref())?,
        n_targets: 0,
        n_params: 0,
        lr: 1e-4,
        schedule: Schedule::Cosine,
        min_lr: 0.0,
        warmup: 0,
        batch,
        epochs: 1.0,
        steps_given: None,
        steps: 0,
        weight_decay: 0.0,
        grad_clip: 1.0,
        seed: cli.seed.unwrap_or(0),
        max_tokens,
        attn: Attn::Exact,
        save_every,
        val_every: save_every,
        val_max: 0,
        previews: 3,
        preview_tokens: 300,
        gguf: false,
        meta,
        train,
        val,
        estimate: None,
    };
    // warmup: 3% unless given (fixed once the step count is known)
    overrides(cli, &mut cfg)?;
    ensure!(cfg.alpha > 0.0 && cfg.alpha.is_finite(), "--alpha must be positive");
    Ok(Start { run, cfg, from: None, new: true })
}

/// Read and tokenize a set from the run folder (checking it is the copy run.json describes).
fn load_set(run: &Path, info: &mut SetInfo, tok: &Tokenizer, max_tokens: usize) -> Result<(Vec<String>, Vec<Item>)> {
    let p = run.join(&info.file);
    let body = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    let h = data::fnv64(&body);
    ensure!(info.fnv64.is_empty() || info.fnv64 == h, "{} changed since the run was planned (hash {h}, run.json says {})", p.display(), info.fnv64);
    let text = String::from_utf8(body).with_context(|| format!("{}: not UTF-8", p.display()))?;
    let lines: Vec<String> = text.lines().filter(|l| !l.trim().is_empty()).map(str::to_string).collect();
    let (items, mut got) = data::tokenize(tok, &lines, max_tokens).with_context(|| format!("{}", p.display()))?;
    got.inputs = std::mem::take(&mut info.inputs);
    got.file = std::mem::take(&mut info.file);
    got.fnv64 = h;
    *info = got;
    Ok((lines, items))
}

fn print_plan(run: &Path, c: &Config, from: usize, n_val_used: usize) {
    eprintln!("{PROG}: {} -> {}", c.name, run.display());
    eprintln!("  base model: {} ({:.1} GB)", c.model.display(), c.model_bytes as f64 / 1e9);
    let t = &c.train;
    eprintln!("  train: {} lines, {} kept, {} over {} tokens dropped{}", t.lines, t.kept, t.dropped_long, c.max_tokens, if t.dropped_long > 0 { format!(" (longest {}, lines {:?}{})", t.longest_dropped, &t.dropped_lines[..t.dropped_lines.len().min(10)], if t.dropped_lines.len() > 10 { " ..." } else { "" }) } else { String::new() });
    eprintln!("    tokens per example: min {} median {} mean {:.0} p90 {} p99 {} max {}; {} tokens, {} trained (reply) tokens", t.tokens.min, t.tokens.median, t.tokens.mean, t.tokens.p90, t.tokens.p99, t.tokens.max, t.tokens.sum, t.trained.sum);
    if let Some(s) = &t.system_prompt {
        eprintln!("    system prompt ({:.0}% of examples): {s}", t.system_prompt_share * 100.0);
    }
    if let Some(v) = &c.val {
        eprintln!("  val: {} lines, {} kept, {} dropped; {} used for the loss; median {} tokens, {} trained tokens", v.lines, v.kept, v.dropped_long, n_val_used, v.tokens.median, v.trained.sum);
    }
    eprintln!("  lora: rank {} alpha {}, {} targets ({}), {:.2}M parameters", c.rank, c.alpha, c.n_targets, if c.targets.len() == KINDS.len() { "all attention projections".to_string() } else { c.targets.join(",") }, c.n_params as f64 / 1e6);
    let ep = (c.steps * c.batch) as f64 / t.kept.max(1) as f64;
    eprintln!("  {} steps x {} examples ({ep:.2} epochs), lr {:.1e} {:?} (warmup {}, min {}), wd {}, clip {}, seed {}, attention {:?}{}", c.steps, c.batch, c.lr, c.schedule, c.warmup, c.min_lr, c.weight_decay, c.grad_clip, c.seed, c.attn, if from > 0 { format!(", from step {from}") } else { String::new() });
    eprintln!("  checkpoints every {} steps; validation every {} steps; {} preview(s) of up to {} tokens per checkpoint", c.save_every, c.val_every, c.previews, c.preview_tokens);
    if let Some(e) = &c.estimate {
        let g = |k: &str| e[k].as_f64().unwrap_or(0.0);
        eprintln!("  estimate (RTX 4090): {:.1} s/step, {} training, one epoch {}; validation {} x {}; total ~{}", g("secs_per_step"), hms(g("train_secs")), hms(g("epoch_secs") * 1.0), e["val_runs"], hms(g("val_secs_each")), hms(g("total_secs")));
    }
}

// ------------------------------------------------------------------------------------------------ checkpoints

fn record(c: &Config, step: usize, loss: Option<f64>, val_loss: Option<f64>) -> String {
    let mut m = serde_json::Map::new();
    let mut set = |k: &str, v: serde_json::Value| {
        if !v.is_null() {
            m.insert(k.into(), v);
        }
    };
    // insertion order is kept by building the string by hand below
    let created = iso8601_now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut args_clean = Vec::new();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
        } else if a == "--meta" {
            skip = true;
        } else if !a.starts_with("--meta=") {
            args_clean.push(a);
        }
    }
    let epochs = (step * c.batch) as f64 / c.train.kept.max(1) as f64;
    use serde_json::json;
    set("loki", json!(1));
    set("tool", json!(PROG));
    set("version", json!(env!("CARGO_PKG_VERSION")));
    set("model", json!("Qwen4 LoRA"));
    set("created", json!(created));
    set("args", json!(args_clean));
    set("format", json!("gguf-layout lora"));
    set("base_model", json!(c.model.file_name().map(|f| f.to_string_lossy().into_owned())));
    set("base_model_path", json!(c.model.display().to_string()));
    set("base_model_bytes", json!(c.model_bytes));
    set("arch", json!(c.arch));
    set("name", json!(c.name));
    set("rank", json!(c.rank));
    set("alpha", json!(c.alpha));
    set("targets", json!(c.targets));
    set("n_targets", json!(c.n_targets));
    set("lr", json!(c.lr));
    set("schedule", json!(c.schedule));
    set("warmup", json!(c.warmup));
    set("batch", json!(c.batch));
    set("step", json!(step));
    set("steps", json!(c.steps));
    set("epochs", json!((epochs * 1000.0).round() / 1000.0));
    set("seed", json!(c.seed));
    set("max_tokens", json!(c.max_tokens));
    set("examples", json!(c.train.kept));
    set("dropped_long", json!(c.train.dropped_long));
    set("train_tokens", json!(c.train.tokens.sum));
    set("trained_tokens", json!(c.train.trained.sum));
    set("data", json!(c.train.inputs.iter().map(|(p, _)| p).collect::<Vec<_>>()));
    set("val_examples", json!(c.val.as_ref().map(|v| v.kept)));
    set("loss", json!(loss));
    set("val_loss", json!(val_loss));
    set("system_prompt", json!(c.train.system_prompt));
    set("chat_template", json!("loki-scribe Qwen4, thinking off"));
    set("meta", c.meta.clone().unwrap_or(serde_json::Value::Null));
    // keep the conventional order: markers first
    let order = ["loki", "tool", "version", "model", "created", "args"];
    let mut s = String::from("{");
    let mut first = true;
    let mut push = |k: &str, v: &serde_json::Value, s: &mut String| {
        if !first {
            s.push(',');
        }
        first = false;
        s.push_str(&serde_json::Value::String(k.into()).to_string());
        s.push(':');
        s.push_str(&v.to_string());
    };
    for k in order {
        if let Some(v) = m.get(k) {
            push(k, v, &mut s);
        }
    }
    for (k, v) in &m {
        if !order.contains(&k.as_str()) {
            push(k, v, &mut s);
        }
    }
    s.push('}');
    s
}

fn lora_meta(c: &Config, step: usize, loss: Option<f64>, val_loss: Option<f64>) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    m.insert("loki".into(), record(c, step, loss, val_loss));
    m
}

/// `YYYY-MM-DDTHH:MM:SSZ` (Howard Hinnant's civil_from_days, as loki-dream's genmeta).
fn iso8601_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, (rem % 3600) / 60, rem % 60)
}

pub fn lora_file(run: &Path, c: &Config, step: usize) -> PathBuf {
    run.join("checkpoints").join(ckpt_name(step)).join(format!("{}-step{step:06}.safetensors", c.name))
}

#[allow(clippy::too_many_arguments)]
fn save_checkpoint(dev: &loki_scribe::cuda::Device, run: &Path, c: &Config, set: &LoraSet, step: usize, avg: Option<f64>, loss: Option<f64>, val_loss: Option<f64>) -> Result<PathBuf> {
    let dir = run.join("checkpoints").join(ckpt_name(step));
    std::fs::create_dir_all(&dir)?;
    let lora = lora_file(run, c, step);
    set.save(dev, &set.p, true, &lora, &lora_meta(c, step, avg, val_loss))?;
    let mut meta = BTreeMap::new();
    meta.insert("loki_scribe_tune".into(), serde_json::json!({"step": step, "rank": c.rank, "alpha": c.alpha, "targets": c.targets, "avg": avg, "loss": loss, "val_loss": val_loss}).to_string());
    set.save_state(dev, &dir.join("state.safetensors"), &meta)?;
    Ok(lora)
}

// ------------------------------------------------------------------------------------------------ previews

/// Fixed preview prompts: (data line, conversation).
fn preview_prompts(c: &Config, val: &(Vec<String>, Vec<Item>), train: &(Vec<String>, Vec<Item>)) -> Result<Vec<(usize, data::Conv)>> {
    if c.previews == 0 {
        return Ok(Vec::new());
    }
    let (lines, items) = if val.1.is_empty() { train } else { val };
    plan::spread(items.len(), c.previews).into_iter().map(|i| Ok((items[i].line + 1, data::conv_of(lines, &items[i])?))).collect()
}

/// Remove the set's LoRA from the model's targets (base-model previews).
fn uninstall(set: &LoraSet, m: &Qwen4Model) -> Result<()> {
    for t in &set.targets {
        *target_linear(m, t.layer, &t.name)?.lora.borrow_mut() = None;
    }
    Ok(())
}

/// Greedy replies to the preview prompts with `lora` (a checkpoint file, loaded through loki-scribe's own loader as
/// `loki-scribe --lora` would) or the base model, written to samples/step-NNNNNN.md. The trainer must be dropped (its
/// memory is the preview's); the set is installed again afterwards.
#[allow(clippy::too_many_arguments)]
fn previews(eng: &Engine, m: &Qwen4Model, set: &LoraSet, c: &Config, prompts: &[(usize, data::Conv)], lora: Option<&Path>, step: usize, run: &Path) -> Result<PathBuf> {
    let dev = m.dev.clone();
    let quiet = loki_scribe::log::quiet();
    loki_scribe::log::set_quiet(true);
    let res = (|| -> Result<Vec<Output>> {
        match lora {
            Some(f) => eng.model.set_loras(&[LoraSpec { path: f.to_path_buf(), scale: 1.0 }])?,
            None => uninstall(set, m)?,
        }
        let params = Params {
            max_tokens: c.preview_tokens,
            think: Think::Off,
            sampling: Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0, dry_multiplier: 0.8, dry_base: 1.75, dry_allowed_length: 2, dry_range: 0, dry_breakers: Vec::new(), seed: 0 },
            min_image_tokens: 16,
            max_image_tokens: 2048,
        };
        let jobs: Vec<Job> = prompts.iter().enumerate().map(|(i, (_, cv))| Job { index: i, id: None, system: cv.system.clone(), prompt: cv.user.clone(), images: Vec::new(), input: None, params: params.clone(), error: None }).collect();
        let mut outs: Vec<Output> = Vec::new();
        eng.run(Box::new(jobs.into_iter()), prompts.len().clamp(1, 8), &mut |o| {
            outs.push(o);
            Ok(())
        })?;
        outs.sort_by_key(|o| o.index);
        Ok(outs)
    })();
    // back to training: the set on the targets, the engine's scratch freed
    let restore = (|| -> Result<()> {
        if lora.is_some() {
            eng.model.set_loras(&[])?;
        }
        eng.model.drop_scratch();
        set.install(m)?;
        dev.trim_pool();
        Ok(())
    })();
    loki_scribe::log::set_quiet(quiet);
    let outs = res?;
    restore?;
    let dir = run.join("samples");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{}.md", ckpt_name(step)));
    let mut s = String::new();
    let what = match lora {
        Some(f) => format!("LoRA {}", f.strip_prefix(run).unwrap_or(f).display()),
        None => "the base model (no LoRA)".into(),
    };
    s.push_str(&format!("# {} - step {step}\n\n{what}; greedy with the DRY loop guard (0.8), up to {} tokens, thinking off.\n\n", c.name, c.preview_tokens));
    for ((line, cv), o) in prompts.iter().zip(&outs) {
        s.push_str(&format!("## {} line {line}\n\n", if c.val.is_some() { "val" } else { "train" }));
        if let Some(sys) = &cv.system {
            s.push_str(&format!("**System:** {sys}\n\n"));
        }
        s.push_str(&format!("**Prompt:**\n\n```text\n{}\n```\n\n**Reference reply:**\n\n{}\n\n", cv.user.trim(), cv.reply.trim()));
        match &o.error {
            Some(e) => s.push_str(&format!("**Generated:** error: {e}\n\n")),
            None => s.push_str(&format!("**Generated** ({} tokens, {}, {:.1}s):\n\n{}\n\n", o.tokens, o.finish, o.secs, o.text.trim())),
        }
    }
    std::fs::write(&path, s)?;
    Ok(path)
}

// ------------------------------------------------------------------------------------------------ main

pub fn main() {
    let cli = Cli::parse();
    loki_scribe::log::set_quiet(cli.quiet);
    let code = match run(&cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("{PROG}: error: {e:#}");
            if e.downcast_ref::<Usage>().is_some() {
                2
            } else {
                let msg = format!("{e:#}");
                if msg.contains("OUT_OF_MEMORY") || msg.contains("allocating") {
                    eprintln!("hint: the GPU ran out of memory: close other GPU applications (LM Studio, Ollama, a resident loki-scribe), lower --max-tokens");
                }
                1
            }
        }
    };
    std::process::exit(code);
}

struct Val {
    examples: Vec<crate::st::Example>,
    tokens: usize,
}

fn validate(tr: &mut Trainer, v: &Val) -> Result<(f64, f64)> {
    let t0 = Instant::now();
    let (loss, _) = tr.loss_batch(&v.examples)?;
    Ok((loss, t0.elapsed().as_secs_f64()))
}

fn run(cli: &Cli) -> Result<i32> {
    if let Some(src) = &cli.to_gguf {
        let dst = cli.out.clone().unwrap_or_else(|| src.with_extension("gguf"));
        let arch = match &cli.model {
            Some(spec) => Gguf::open(&models::resolve_model(Some(spec))?)?.s("general.architecture").unwrap_or("qwen4exp").to_string(),
            None => "qwen4exp".into(),
        };
        let name = src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let n = crate::gguf_out::export(src, &dst, &arch, &name)?;
        info!("{PROG}: {n} LoRA pairs -> {} (llama.cpp adapter, arch {arch})", dst.display());
        if cli.json {
            println!("{}", serde_json::json!({"gguf": dst, "pairs": n}));
        } else {
            println!("{}", dst.display());
        }
        return Ok(0);
    }
    let Start { run, mut cfg, from, new } = match &cli.resume {
        Some(at) => resume(cli, at)?,
        None => new_run(cli)?,
    };
    let start_step = from.as_ref().map(|f| f.0).unwrap_or(0);

    // ---- data
    let t0 = Instant::now();
    let g = Arc::new(Gguf::open(&cfg.model).with_context(|| format!("opening the base model {}", cfg.model.display()))?);
    let tok = Tokenizer::from_gguf(&g)?;
    let train = load_set(&run, &mut cfg.train, &tok, cfg.max_tokens)?;
    let val = match cfg.val.as_mut() {
        Some(v) => load_set(&run, v, &tok, cfg.max_tokens)?,
        None => (Vec::new(), Vec::new()),
    };
    ensure!(!train.1.is_empty(), "no training example fits in {} tokens", cfg.max_tokens);
    info!("{PROG}: tokenized {} + {} lines in {:.1}s", cfg.train.lines, cfg.val.as_ref().map(|v| v.lines).unwrap_or(0), t0.elapsed().as_secs_f64());
    cfg.steps = match cfg.steps_given {
        Some(s) => s,
        None => plan::steps_for(cfg.epochs, train.1.len(), cfg.batch),
    };
    if cfg.steps == 0 {
        usage!("--steps must be at least 1");
    }
    if new && cli.warmup.is_none() {
        cfg.warmup = ((cfg.steps as f64) * 0.03).ceil() as usize;
    }
    let mcfg = loki_scribe::qwen4::Config::from_gguf(&g)?;
    let list = target_list(&mcfg, &cfg.targets);
    ensure!(!list.is_empty(), "no LoRA targets on this model");
    cfg.n_targets = list.len();
    cfg.n_params = list
        .iter()
        .map(|(l, n)| g.tensor(&format!("blk.{l}.{n}.weight")).map(|t| {
            let (n, k) = t.rows_cols();
            cfg.rank * (n + k)
        }))
        .sum::<Result<usize>>()?;
    let vsub: Vec<usize> = plan::spread(val.1.len(), cfg.val_max);
    cfg.estimate = Some(estimate(&cfg, &train.1, &val.1));
    ensure!(start_step < cfg.steps || cli.dry_run, "the checkpoint is at step {start_step} of {}; give a larger --steps / --epochs to continue", cfg.steps);
    write_config(&run, &cfg)?;
    let _ = std::fs::remove_file(run.join("STOP"));
    if !cli.quiet {
        print_plan(&run, &cfg, start_step, vsub.len());
    }
    if cli.dry_run {
        info!("{PROG}: planned; start with: {PROG} --resume {}", run.display());
        if cli.json {
            println!("{}", serde_json::json!({"run": run, "run_json": run.join("run.json"), "steps": cfg.steps, "train": cfg.train, "val": cfg.val, "estimate": cfg.estimate}));
        } else {
            println!("{}", run.join("run.json").display());
        }
        return Ok(0);
    }

    // ---- GPU
    let lock_path = cli.gpu_lock.clone().or_else(|| std::env::var_os("LOKI_GPU_LOCK").filter(|s| !s.is_empty()).map(PathBuf::from));
    let _lock = match &lock_path {
        Some(p) => {
            let l = GpuLock::take(p, &format!("{PROG} {}", run.display()))?;
            let _ = LOCK_PATH.set(p.clone());
            Some(l)
        }
        None => None,
    };
    ctrlc::set_handler(|| {
        if STOP.fetch_add(1, Ordering::SeqCst) == 0 {
            eprintln!("\n{PROG}: stopping after this step (a checkpoint will be saved); Ctrl-C again to quit now");
        } else {
            if let Some(p) = LOCK_PATH.get() {
                let _ = std::fs::remove_file(p);
            }
            std::process::exit(130);
        }
    })
    .ok();
    let t_all = Instant::now();
    let dev = gpu::device()?;
    info!("  gpu: {} MB free of {} MB", dev.free_mem()? >> 20, dev.total_mem >> 20);
    let t0 = Instant::now();
    let ctx = (cfg.max_tokens + cfg.preview_tokens + 64).max(4096);
    let eng = Engine::load_on(dev.clone(), &cfg.model, None, &MtpSource::Off, ctx).with_context(|| format!("loading {}", cfg.model.display()))?;
    eng.draft.set(0);
    let m: &Qwen4Model = match &eng.model {
        Decoder::Qwen4(m) => m,
        _ => bail!("{}: not a Qwen4 model", cfg.model.display()),
    };
    let set = match &from {
        Some((_, ck)) => LoraSet::load_state(&dev, &g, &list, cfg.rank, cfg.alpha, &ck.join("state.safetensors"))?,
        None => LoraSet::new(&dev, &g, &list, cfg.rank, cfg.alpha, cfg.seed)?,
    };
    ensure!(set.n_params == cfg.n_params, "LoRA set of {} parameters, run.json says {}", set.n_params, cfg.n_params);
    set.install(m)?;
    dev.sync()?;
    let model_pool = gpu::pool_used(&dev).0;
    info!("  model + LoRA loaded in {:.1}s ({:.2} GiB on the GPU); LoRA {} targets, {:.2}M parameters", t0.elapsed().as_secs_f64(), model_pool as f64 / GIB, set.targets.len(), set.n_params as f64 / 1e6);
    let max_rows = train.1.iter().chain(val.1.iter()).map(|i| i.ex.ids.len()).max().unwrap_or(2).max(2);
    let attn = match cfg.attn {
        Attn::Exact => AttnImpl::Exact,
        Attn::Tc => AttnImpl::TensorCore,
    };
    let n_layer = m.cfg.n_layer;
    let new_trainer = || -> Result<Trainer> { Trainer::new(m, max_rows, n_layer, attn) };
    let mut tr = Some(new_trainer()?);
    let pinned = tr.as_ref().unwrap().store.bytes();
    gpu::pool_reset_high(&dev);
    info!("  trainer: {:.2} GiB GPU scratch for {max_rows} tokens, {:.2} GiB pinned host memory", tr.as_ref().unwrap().vram().total() as f64 / GIB, pinned as f64 / GIB);
    let val_set = Val { examples: vsub.iter().map(|&i| val.1[i].ex.clone()).collect(), tokens: vsub.iter().map(|&i| val.1[i].trained).sum() };
    let prompts = preview_prompts(&cfg, &val, &train)?;
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(run.join("log.jsonl"))?;
    let mut samples: Vec<PathBuf> = Vec::new();
    let mut ckpts: Vec<PathBuf> = Vec::new();
    let mut last_val: Option<f64> = None;
    let mut card_peak = gpu::used_bytes(&dev);

    // ---- step 0: validation and base-model previews
    if start_step == 0 {
        if !val_set.examples.is_empty() && cfg.val_every > 0 {
            let (l, s) = validate(tr.as_mut().unwrap(), &val_set)?;
            info!("val step 0: loss {l:.4} ({} examples, {} tokens, {s:.1}s)", val_set.examples.len(), val_set.tokens);
            writeln!(log, "{}", serde_json::json!({"step": 0, "val_loss": l, "val_examples": val_set.examples.len(), "val_tokens": val_set.tokens, "secs": s}))?;
            last_val = Some(l);
        }
        if !prompts.is_empty() {
            let t = Instant::now();
            drop(tr.take());
            samples.push(previews(&eng, m, &set, &cfg, &prompts, None, 0, &run)?);
            card_peak = card_peak.max(gpu::used_bytes(&dev));
            tr = Some(new_trainer()?);
            info!("  previews (base model): {:.1}s -> {}", t.elapsed().as_secs_f64(), samples.last().unwrap().display());
        }
    }

    // ---- the loop
    let n = train.1.len();
    let mut avg: Option<f64> = match &from {
        Some((_, ck)) => state_record(&ck.join("state.safetensors"))?["avg"].as_f64(),
        None => None,
    };
    let mut step = start_step;
    let t_loop = Instant::now();
    let mut train_secs = 0.0f64;
    let mut train_tokens = 0usize;
    let mut stopped = false;
    let mut skipped_run = 0usize;
    let mut last_loss: Option<f64> = None;
    while step < cfg.steps {
        let ts = Instant::now();
        let idx = plan::batch(cfg.seed, step, cfg.batch, n);
        let exs: Vec<crate::st::Example> = idx.iter().map(|&i| train.1[i].ex.clone()).collect();
        let tokens: usize = exs.iter().map(|e| e.ids.len()).sum();
        let trained: usize = exs.iter().map(trained_tokens).sum();
        let lr = plan::lr(cfg.lr, step, cfg.steps, cfg.warmup, cfg.schedule, cfg.min_lr);
        set.zero_grads(&dev)?;
        let t = tr.as_mut().unwrap();
        let out = t.step_batch(&set, &exs);
        let (loss, gnorm, skip) = match out {
            Ok(o) => {
                let gn = set.grad_norm(&dev)?;
                (o.loss, gn, if !o.loss.is_finite() || !gn.is_finite() { Some("non-finite gradient") } else { None })
            }
            Err(e) if format!("{e:#}").contains("non-finite") => (f64::NAN, f64::NAN, Some("non-finite loss")),
            Err(e) => return Err(e.context(format!("step {}", step + 1))),
        };
        if let Some(dir) = &cli.dump_grads {
            std::fs::create_dir_all(dir)?;
            let mut meta = BTreeMap::new();
            meta.insert("loss".into(), format!("{loss:e}"));
            meta.insert("grad_norm".into(), format!("{gnorm:e}"));
            meta.insert("examples".into(), serde_json::to_string(&idx)?);
            set.save(&dev, &set.g, false, &dir.join(format!("grads-{}.safetensors", ckpt_name(step + 1))), &meta)?;
        }
        let clip = if cfg.grad_clip > 0.0 && gnorm > cfg.grad_clip as f64 { cfg.grad_clip as f64 / gnorm } else { 1.0 };
        match skip {
            None => {
                set.step(&dev, lr, cfg.weight_decay, step + 1, clip as f32)?;
                skipped_run = 0;
            }
            Some(why) => {
                set.zero_grads(&dev)?;
                skipped_run += 1;
                info!("step {}: {why}; update skipped ({skipped_run} in a row)", step + 1);
                ensure!(skipped_run < 5, "{skipped_run} steps in a row with a non-finite loss or gradient; lower --lr or resume from an earlier checkpoint");
            }
        }
        dev.sync()?;
        step += 1;
        let secs = ts.elapsed().as_secs_f64();
        train_secs += secs;
        train_tokens += tokens;
        if skip.is_none() {
            avg = Some(match avg {
                Some(a) => a * 0.95 + loss * 0.05,
                None => loss,
            });
            last_loss = Some(loss);
        }
        card_peak = card_peak.max(gpu::used_bytes(&dev));
        let done = (step - start_step) as f64;
        let rate = t_loop.elapsed().as_secs_f64() / done;
        info!("step {step}/{} loss {loss:.4} avg {:.4} lr {lr:.1e} grad {gnorm:.3} {secs:.2}s/step eta {} {:.0} tok/s", cfg.steps, avg.unwrap_or(f64::NAN), hms(rate * (cfg.steps - step) as f64), tokens as f64 / secs);
        let mut line = serde_json::json!({"step": step, "loss": loss, "avg": avg, "lr": lr, "grad_norm": gnorm, "secs": secs, "tokens": tokens, "trained": trained});
        if skip.is_some() {
            line["skipped"] = serde_json::json!(true);
        }
        writeln!(log, "{line}")?;
        // Ctrl-C, or a STOP file in the run folder
        let stop_file = run.join("STOP");
        let stop_now = STOP.load(Ordering::SeqCst) > 0 || stop_file.exists();
        if stop_now {
            let _ = std::fs::remove_file(&stop_file);
        }
        let last = step == cfg.steps;
        let do_save = step % cfg.save_every == 0 || last || stop_now;
        let do_val = !stop_now && !val_set.examples.is_empty() && cfg.val_every > 0 && (step % cfg.val_every == 0 || last);
        let mut val_now = None;
        if do_val {
            let (l, s) = validate(tr.as_mut().unwrap(), &val_set)?;
            info!("val step {step}: loss {l:.4} ({} examples, {} tokens, {s:.1}s)", val_set.examples.len(), val_set.tokens);
            writeln!(log, "{}", serde_json::json!({"step": step, "val_loss": l, "val_examples": val_set.examples.len(), "val_tokens": val_set.tokens, "secs": s}))?;
            last_val = Some(l);
            val_now = Some(l);
        }
        if do_save {
            let lora = save_checkpoint(&dev, &run, &cfg, &set, step, avg, last_loss, val_now.or(last_val))?;
            info!("  checkpoint {}", lora.display());
            ckpts.push(lora.clone());
            if !stop_now && !prompts.is_empty() && (step % cfg.save_every == 0 || last) {
                let t = Instant::now();
                drop(tr.take());
                samples.push(previews(&eng, m, &set, &cfg, &prompts, Some(&lora), step, &run)?);
                card_peak = card_peak.max(gpu::used_bytes(&dev));
                tr = Some(new_trainer()?);
                info!("  previews: {:.1}s -> {}", t.elapsed().as_secs_f64(), samples.last().unwrap().display());
            }
        }
        if stop_now {
            stopped = true;
            break;
        }
    }
    let (_, pool_peak) = gpu::pool_used(&dev);
    drop(tr);
    // ---- result
    let last = ckpts.last().cloned().or_else(|| checkpoints(&run).last().map(|(s, _)| lora_file(&run, &cfg, *s)));
    let mut gguf: Option<PathBuf> = None;
    let result = if !stopped && step >= cfg.steps {
        let final_path = run.join(format!("{}.safetensors", cfg.name));
        if let Some(l) = &last {
            std::fs::copy(l, &final_path).with_context(|| format!("writing {}", final_path.display()))?;
        }
        if cfg.gguf {
            let p = run.join(format!("{}.gguf", cfg.name));
            crate::gguf_out::export(&final_path, &p, &cfg.arch, &cfg.name)?;
            info!("  llama.cpp adapter {}", p.display());
            gguf = Some(p);
        }
        info!("{PROG}: done, {} steps in {}", step - start_step, hms(t_all.elapsed().as_secs_f64()));
        Some(final_path)
    } else {
        info!("{PROG}: stopped at step {step}; continue with: {PROG} --resume {}", run.display());
        last
    };
    let steps_done = step - start_step;
    let sps = if steps_done > 0 { train_secs / steps_done as f64 } else { 0.0 };
    let tps = if train_secs > 0.0 { train_tokens as f64 / train_secs } else { 0.0 };
    info!("  {sps:.2} s/step, {tps:.0} tokens/s; GPU pool peak {:.2} GiB (model + LoRA {:.2}), card peak {:.2} GiB; pinned host {:.2} GiB", pool_peak.max(model_pool) as f64 / GIB, model_pool as f64 / GIB, card_peak as f64 / GIB, pinned as f64 / GIB);
    if cli.json {
        let v = serde_json::json!({"lora": result, "run": run, "steps": step, "stopped": stopped, "checkpoints": ckpts, "samples": samples, "loss": avg, "val_loss": last_val,
            "secs_per_step": sps, "tokens_per_s": tps, "vram_peak_gib": pool_peak.max(model_pool) as f64 / GIB, "card_peak_gib": card_peak as f64 / GIB, "pinned_gib": pinned as f64 / GIB, "gguf": gguf});
        println!("{v}");
    } else if let Some(p) = &result {
        println!("{}", p.display());
    }
    Ok(if stopped { 130 } else { 0 })
}

const GIB: f64 = (1u64 << 30) as f64;
