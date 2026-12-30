//! loki-scribe: image -> text and text -> text with Qwen and dense Gemma 4 GGUF models on a standalone CUDA engine.
use anyhow::{bail, ensure, Context, Result};
use clap::{CommandFactory, Parser};
use loki_scribe::chat::{self, Think};
use loki_scribe::engine::{self, Engine, Job, Output, Params, Sampling};
use loki_scribe::lora::LoraSpec;
use loki_scribe::{models, worker};
use serde_json::json;
use std::io::{BufRead, Read};
use std::path::{Path, PathBuf};

mod server;

const AFTER_HELP: &str = "\
INPUTS
  Each image is its own request (a batch: the model loads once and up to --parallel requests decode together).
  A text file's contents are appended to the prompt (text -> text). No inputs: one request from the prompt alone.
  --together puts every image into one request instead (compare, combine, read a multi-page document).
  --batch FILE reads one JSON request per line (`-` = stdin, read as it arrives, so a caller can keep queueing):
    {\"id\": \"a1\", \"prompt\": \"...\", \"images\": [\"x.jpg\"], \"system\": \"...\", \"max_tokens\": 300, \"think\": \"off\",
     \"temperature\": 0.7, \"seed\": 1}   (missing fields take the command-line values; \"text\" is appended to the prompt)
    Sampling fields too: top_k, top_p, min_p, presence_penalty, repeat_penalty, dry_multiplier, dry_base,
    dry_allowed_length, dry_range, dry_breakers.

REPETITION
  Long answers can fall into loops. --dry-multiplier 0.8 (DRY, as in llama.cpp) penalises a token that would
  extend a repeat of the answer's own text past --dry-allowed-length tokens, growing with the repeat, while
  short recurring pieces (names, labels, list markers) stay free below the allowed length. --dry-breakers
  '[\"\\n\", \":\", \"\\\"\", \"*\"]' (llama.cpp's chat set) stops repeats at those characters, but also lets a line
  repeated over and over through, so it is off by default. --dry-range N also matches the last N prompt tokens: use it
  when the prompt carries the model's own earlier writing (a section after the previous one's ending); leave
  it at 0 when the answer should reuse the prompt's wording (rewrites, summaries, OCR). Recommended for long
  writing: --temp 0.8 --dry-multiplier 0.8, plus --dry-range covering just the carried-over text (e.g. 200 for the
  previous section's ending), so the outline or instructions in the prompt are not penalised.

OUTPUT
  stdout: the answer text. Several results print as `### <input>` sections; with --json one JSON object per result:
    {\"index\": 0, \"id\": null, \"input\": \"cat.jpg\", \"text\": \"...\", \"finish\": \"stop\", \"prompt_tokens\": 812,
     \"tokens\": 96, \"secs\": 3.1, \"model\": \"...\"}     (+ \"thinking\" with --show-thinking, \"error\" when it failed)
  Positional inputs are reported in input order, --batch requests as they finish.
  -o DIR writes <input stem>.txt per result into DIR and prints the paths; -o FILE writes everything to FILE.
  stderr: progress. Exit status 0 ok, 1 a request failed (with --json failures are reported in their objects instead).

MODELS
  --model takes a .gguf path (a split model: its -00001-of-N part), a Hugging Face publisher/repo[/file.gguf] or
  publisher/repo:QUANT (LM Studio's folder layout; downloaded when missing, every part of a split model), or a name
  matched against the model folders (binary dir, models/, $LOKI_MODELS, ~/.lmstudio/models).
  Default: $LOKI_SCRIBE_MODEL, else lmstudio-community/Qwen3.8-27B-GGUF (Q4_K_M, ~17 GB). The vision projector is
  the mmproj*.gguf beside the model (or in the folder above a quant folder) unless --mmproj says otherwise.
  Architectures: qwen35 (Qwen3.5 / Qwen3.8 dense) and qwen4exp (Qwen4 MoE, e.g. Qwen4-35B-A3B; its n-gram table
  stays in system RAM), plus gemma4 (dense Gemma 4 31B with optional gemma4v vision).
  Weights Q4_K, Q5_K, Q6_K, Q8_0, IQ3_S, IQ4_XS, F16, BF16 (IQ4_NL for Qwen embeddings).
  Needs an NVIDIA GPU with room for the weights (24 GB for 27B Q4_K_M or Qwen4-35B-A3B UD-Q3_K_XL).
  --think takes off / low / medium / high / xhigh (Qwen4 distinguishes high and xhigh; medium = high there).
  Qwen4 decodes speculatively with its MTP head (one or two requests at a time): --draft tokens are drafted and
  checked by the full model in one pass, so the text is the same as without it. The head is an mtp-*.gguf beside
  the model or in an MTP folder there or one up (unsloth's MTP/ folder: the updated head, Q8_0 preferred), else the
  model's own; --mtp FILE / own / none picks it, --draft 0 turns drafting off.

LORAS
  --lora FILE[:SCALE] (repeatable; Qwen4 only) applies a LoRA to the trunk without merging it: y = W x + SCALE *
  (alpha / r) * B (A x), SCALE default 1. The file is safetensors in the GGUF tensor layout: blk.N.NAME.lora_a [r, K]
  and blk.N.NAME.lora_b [N, r] (BF16/F16/F32), NAME = the base weight without .weight (attn_q, attn_k, attn_v,
  attn_output, attn_qkv_gate, ssm_beta_alpha, ssm_out; also indexer.q_proj/k_proj, ffn_*_shexp, hc_*_down_inject/up,
  ple_key/value), metadata lora_alpha (default: the rank). Every tensor is checked against the model; routed experts
  (ffn_*_exps) and the MTP block are refused. Several LoRAs stack. The MTP draft head stays base, and the verified
  text is the same as with --draft 0. A worker keeps the model loaded and swaps LoRAs per request.

EXAMPLES
  loki-scribe --serve --port 8080                              local OpenAI-compatible provider for ModelPad
  loki-scribe --serve --model gembrain                         serve a locally installed Gembrain GGUF
  loki-scribe photo.jpg                                       describe a picture
  loki-scribe -p \"Transcribe all text in the image.\" --json *.png     a batch, one JSON line each
  loki-scribe -p \"Summarize in 3 bullet points.\" notes.txt          text -> text
  loki-scribe -p \"What changed between these?\" --together a.jpg b.jpg
  loki-scribe --think high -p \"Is this chart misleading? Why?\" chart.png
  generate-requests | loki-scribe --batch - --json > results.jsonl     a long-running queue
  loki-scribe --model JonathanColetti/Qwen3.8-27B-Uncensored-GGUF -p hi   another qwen35 GGUF (downloaded if missing)
  loki-scribe --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q3_K_XL photo.jpg    Qwen4 (the quant that fits 24 GB)
  loki-scribe --model qwen4-35b --lora voice.safetensors:0.8 -p \"Write a reply.\"   a Qwen4 LoRA at 0.8";

#[derive(Parser, Clone, Debug)]
#[command(name = "loki-scribe", version, about = "Image -> text and text -> text with Qwen3.5/3.8, Qwen4 and dense Gemma 4 GGUFs (standalone CUDA engine)", after_help = AFTER_HELP)]
struct Cli {
    /// Images (one request each) or text files (appended to the prompt); `-` reads one input from stdin
    inputs: Vec<String>,
    /// The instruction
    #[arg(short = 'p', long)]
    prompt: Option<String>,
    /// Read the instruction from a file (`-` = stdin)
    #[arg(short = 'P', long)]
    prompt_file: Option<String>,
    /// System message
    #[arg(short = 's', long)]
    system: Option<String>,
    /// Read the system message from a file
    #[arg(long)]
    system_file: Option<PathBuf>,
    /// All images in one request instead of one request each
    #[arg(long)]
    together: bool,
    /// JSON-lines requests (`-` = stdin, consumed as they arrive)
    #[arg(long)]
    batch: Option<String>,
    /// Output: `-` (stdout, default), a directory (one .txt per input) or a file
    #[arg(short = 'o', long)]
    out: Option<String>,
    /// One JSON object per result on stdout
    #[arg(long)]
    json: bool,
    /// Maximum tokens to generate per request
    #[arg(long, default_value_t = 1024)]
    max_tokens: usize,
    /// Think before answering: off, low, medium, high
    #[arg(long, default_value = "off")]
    think: String,
    /// Include the thinking in the result (text output: before the answer, between <think> tags)
    #[arg(long)]
    show_thinking: bool,
    /// Sampling temperature (0 = greedy). Default 0.7, or 1.0 when thinking
    #[arg(long)]
    temp: Option<f32>,
    /// Top-k (0 = off)
    #[arg(long, default_value_t = 20)]
    top_k: usize,
    /// Top-p. Default 0.8, or 0.95 when thinking
    #[arg(long)]
    top_p: Option<f32>,
    /// Min-p
    #[arg(long, default_value_t = 0.0)]
    min_p: f32,
    /// Presence penalty (subtracted from the logit of every token already generated)
    #[arg(long, default_value_t = 0.0)]
    presence_penalty: f32,
    /// Repetition penalty (1 = off)
    #[arg(long, default_value_t = 1.0)]
    repeat_penalty: f32,
    /// DRY loop guard: penalty scale for a token that would extend a repeat of the answer's
    /// own earlier text (0 = off; 0.8 is typical, recommended for long-form writing). Leaves short
    /// recurring pieces alone
    #[arg(long, default_value_t = 0.0)]
    dry_multiplier: f32,
    /// DRY: growth of the penalty per token of repeat past the allowed length
    #[arg(long, default_value_t = 1.75)]
    dry_base: f32,
    /// DRY: repeats up to this many tokens are free
    #[arg(long, default_value_t = 2)]
    dry_allowed_length: usize,
    /// DRY: also match the last N prompt tokens (0 = the answer only). For long-form writing fed
    /// its own earlier text (a section after the previous one's ending, a continuation), e.g. 4096;
    /// leave 0 for rewrites, summaries and transcriptions, which should reuse the source's wording
    #[arg(long, default_value_t = 0)]
    dry_range: usize,
    /// DRY sequence breakers, a JSON array of strings: a repeat never extends across a token
    /// containing one (or a special token or image). Default none, so a line repeated over and over
    /// is still caught; llama.cpp's chat set is '["\n", ":", "\"", "*"]'
    #[arg(long, default_value = "[]")]
    dry_breakers: String,
    /// Random seed
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Requests decoded together (1-8); fewer when GPU memory runs short
    #[arg(long, default_value_t = 8)]
    parallel: usize,
    /// Most vision tokens per image (32x32 pixels for Qwen, 48x48 for Gemma with a 512-token cap)
    #[arg(long, default_value_t = 2048)]
    max_image_tokens: usize,
    /// Fewest vision tokens per image (smaller images are scaled up)
    #[arg(long, default_value_t = 16)]
    min_image_tokens: usize,
    /// Model: .gguf path, Hugging Face publisher/repo[/file.gguf], or a name in the model folders
    #[arg(long)]
    model: Option<String>,
    /// Vision projector (.gguf); `none` for text only
    #[arg(long)]
    mmproj: Option<String>,
    /// Qwen4 MTP draft head for speculative decoding: an mtp-*.gguf, `own` (the model file's), or `none`.
    /// Default: an mtp-*.gguf beside the model or in an MTP folder there or one up, else the model's own
    #[arg(long)]
    mtp: Option<String>,
    /// Tokens the MTP head drafts per step (0 = plain decoding; used with 1 or 2 requests decoding at once)
    #[arg(long, default_value_t = 3)]
    draft: usize,
    /// Apply a LoRA (repeatable, stacked): FILE or FILE:SCALE. Qwen4 only; safetensors with
    /// blk.N.NAME.lora_a [r, K] / .lora_b [N, r] named after the GGUF weights (see LORAS below)
    #[arg(long = "lora", value_name = "FILE[:SCALE]")]
    loras: Vec<String>,
    /// Context limit per request (prompt + answer). Defaults to 32768 in server mode.
    #[arg(long, default_value_t = 16384, default_value_if("serve", "true", "32768"))]
    ctx: usize,
    /// Print the final prompt (images as their token counts) and exit
    #[arg(long)]
    show_prompt: bool,
    /// Serve JSON-lines requests on stdin, keeping the model loaded (see CONVENTIONS.md)
    #[arg(long)]
    worker: bool,
    /// Serve OpenAI-compatible HTTP chat and text completions (one resident model)
    #[arg(long, alias = "server", conflicts_with_all = ["worker", "batch", "inputs", "prompt", "prompt_file", "show_prompt", "out", "json", "together"])]
    serve: bool,
    /// HTTP listen address (loopback by default)
    #[arg(long, requires = "serve", default_value = "127.0.0.1")]
    host: std::net::IpAddr,
    /// HTTP listen port
    #[arg(long, requires = "serve", default_value_t = 8080)]
    port: u16,
    /// No progress on stderr
    #[arg(short = 'q', long)]
    quiet: bool,
}

const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif"];

fn is_image(p: &str) -> bool {
    Path::new(p).extension().map(|e| IMAGE_EXTS.contains(&e.to_string_lossy().to_lowercase().as_str())).unwrap_or(false)
}

fn read_text(spec: &str) -> Result<String> {
    if spec == "-" {
        worker::forbid_stdin()?;
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        return Ok(s);
    }
    std::fs::read_to_string(spec).with_context(|| format!("reading {spec}"))
}

fn params(cli: &Cli) -> Result<Params> {
    let think = Think::parse(&cli.think).with_context(|| format!("--think {}: want off, low, medium or high", cli.think))?;
    let thinking = think != Think::Off;
    ensure!(cli.max_tokens >= 1, "--max-tokens must be at least 1");
    ensure!(cli.max_image_tokens >= cli.min_image_tokens.max(4), "--max-image-tokens must be >= --min-image-tokens");
    Ok(Params {
        max_tokens: cli.max_tokens,
        think,
        sampling: Sampling {
            temperature: cli.temp.unwrap_or(if thinking { 1.0 } else { 0.7 }),
            top_k: cli.top_k,
            top_p: cli.top_p.unwrap_or(if thinking { 0.95 } else { 0.8 }),
            min_p: cli.min_p,
            presence_penalty: cli.presence_penalty,
            repeat_penalty: cli.repeat_penalty,
            dry_multiplier: cli.dry_multiplier,
            dry_base: cli.dry_base,
            dry_allowed_length: cli.dry_allowed_length.max(1),
            dry_range: cli.dry_range,
            dry_breakers: parse_breakers(&cli.dry_breakers).context("--dry-breakers")?,
            seed: cli.seed,
        },
        min_image_tokens: cli.min_image_tokens,
        max_image_tokens: cli.max_image_tokens,
    })
}

/// A --batch line -> Job (missing fields from the command line).
fn batch_job(line: &str, index: usize, base: &Job) -> Result<Job> {
    let v: serde_json::Value = serde_json::from_str(line).with_context(|| format!("batch line {}: not JSON", index + 1))?;
    let mut j = base.clone();
    j.index = index;
    j.id = v.get("id").map(|x| x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string()));
    if let Some(p) = v.get("prompt").and_then(|x| x.as_str()) {
        j.prompt = p.to_string();
    }
    if let Some(t) = v.get("text").and_then(|x| x.as_str()) {
        j.prompt = format!("{}\n\n{}", j.prompt.trim(), t);
    }
    if let Some(s) = v.get("system").and_then(|x| x.as_str()) {
        j.system = Some(s.to_string());
    }
    let mut imgs: Vec<PathBuf> = Vec::new();
    if let Some(i) = v.get("image").and_then(|x| x.as_str()) {
        imgs.push(PathBuf::from(i));
    }
    if let Some(a) = v.get("images").and_then(|x| x.as_array()) {
        imgs.extend(a.iter().filter_map(|x| x.as_str()).map(PathBuf::from));
    }
    j.input = imgs.first().map(|p| p.display().to_string());
    j.images = imgs;
    if let Some(n) = v.get("max_tokens").and_then(|x| x.as_u64()) {
        j.params.max_tokens = n.max(1) as usize;
    }
    if let Some(t) = v.get("think").and_then(|x| x.as_str()) {
        j.params.think = Think::parse(t).with_context(|| format!("batch line {}: think {t:?}", index + 1))?;
    }
    if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
        j.params.sampling.temperature = t as f32;
    }
    if let Some(s) = v.get("seed").and_then(|x| x.as_u64()) {
        j.params.sampling.seed = s;
    }
    let sp = &mut j.params.sampling;
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32);
    let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
    if let Some(x) = u("top_k") { sp.top_k = x; }
    if let Some(x) = f("top_p") { sp.top_p = x; }
    if let Some(x) = f("min_p") { sp.min_p = x; }
    if let Some(x) = f("presence_penalty") { sp.presence_penalty = x; }
    if let Some(x) = f("repeat_penalty") { sp.repeat_penalty = x; }
    if let Some(x) = f("dry_multiplier") { sp.dry_multiplier = x; }
    if let Some(x) = f("dry_base") { sp.dry_base = x; }
    if let Some(x) = u("dry_allowed_length") { sp.dry_allowed_length = x.max(1); }
    if let Some(x) = u("dry_range") { sp.dry_range = x; }
    if let Some(a) = v.get("dry_breakers") {
        sp.dry_breakers = serde_json::from_value(a.clone()).with_context(|| format!("batch line {}: dry_breakers must be an array of strings", index + 1))?;
    }
    ensure!(!j.prompt.trim().is_empty() || !j.images.is_empty(), "batch line {}: no prompt and no images", index + 1);
    if j.prompt.trim().is_empty() {
        j.prompt = DEFAULT_IMAGE_PROMPT.to_string();
    }
    Ok(j)
}

/// --dry-breakers: a JSON array of strings.
fn parse_breakers(s: &str) -> Result<Vec<String>> {
    serde_json::from_str(s).with_context(|| format!("want a JSON array of strings, got {s:?}"))
}

const DEFAULT_IMAGE_PROMPT: &str = "Describe this image in detail.";

fn main() {
    if let Err(e) = run(std::env::args().collect()) {
        let msg = format!("{e:#}");
        eprintln!("loki-scribe: error: {msg}");
        if msg.contains("allocating") || msg.contains("OUT_OF_MEMORY") {
            eprintln!("hint: the GPU ran out of memory. Close other GPU applications (LM Studio or Ollama keep models in VRAM), or lower --parallel / --max-image-tokens / --ctx.");
        }
        std::process::exit(1);
    }
}

/// --lora values -> specs (the files must exist).
fn lora_specs(args: &[String]) -> Result<Vec<LoraSpec>> {
    let specs: Vec<LoraSpec> = args.iter().map(|s| LoraSpec::parse(s)).collect::<Result<_>>()?;
    for s in &specs {
        ensure!(s.path.is_file(), "LoRA {} not found", s.path.display());
    }
    Ok(specs)
}

fn model_key(model: &Path, mmproj: Option<&Path>, mtp: &models::MtpSource, ctx: usize) -> String {
    format!("scribe:{}|{}|{}|{ctx}", model.display(), mmproj.map(|p| p.display().to_string()).unwrap_or_default(), mtp.key())
}

fn run(argv: Vec<String>) -> Result<()> {
    let Some(cli) = worker::parse_args::<Cli>(Cli::command(), argv)? else { return Ok(()) };
    ensure!(!cli.serve || !worker::active(), "--serve inside a worker request");
    if cli.worker {
        ensure!(!worker::active(), "--worker inside a worker request");
        loki_scribe::log::set_quiet(cli.quiet);
        let base = cli.clone();
        return worker::serve(&worker::Tool {
            name: "loki-scribe",
            version: env!("CARGO_PKG_VERSION"),
            model: "Qwen3.8",
            run: &|argv| run(argv),
            // {"cmd": "warm", "model": NAME} loads a model (default: the command line's)
            warm: &|req| {
                let spec = req.get("model").and_then(|m| m.as_str()).map(str::to_string).or(base.model.clone());
                let model = models::resolve_model(spec.as_deref())?;
                let mmproj = models::resolve_mmproj(base.mmproj.as_deref(), &model)?;
                let mtp = models::resolve_mtp(base.mtp.as_deref(), &model)?;
                let key = model_key(&model, mmproj.as_deref(), &mtp, base.ctx);
                let eng = worker::load(&key, &model, || Engine::load(&model, mmproj.as_deref(), &mtp, base.ctx))?;
                // {"cmd": "warm", "lora": ["FILE[:SCALE]", ...]} also applies LoRAs (default: the command line's)
                let loras: Vec<String> = match req.get("lora").and_then(|l| l.as_array()) {
                    Some(a) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
                    None => base.loras.clone(),
                };
                eng.model.set_loras(&lora_specs(&loras)?)
            },
            custom: None,
        });
    }
    if !worker::active() {
        loki_scribe::log::set_quiet(cli.quiet);
    }
    let params = params(&cli)?;
    let mut prompt = match (&cli.prompt, &cli.prompt_file) {
        (Some(_), Some(_)) => bail!("give --prompt or --prompt-file, not both"),
        (Some(p), None) => p.clone(),
        (None, Some(f)) => read_text(f)?,
        (None, None) => String::new(),
    };
    let system = match (&cli.system, &cli.system_file) {
        (Some(s), _) => Some(s.clone()),
        (None, Some(f)) => Some(std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?),
        _ => None,
    };
    // inputs: images, text files
    let mut images: Vec<String> = Vec::new();
    for inp in &cli.inputs {
        if inp != "-" && is_image(inp) {
            ensure!(Path::new(inp).is_file(), "{inp}: no such file");
            images.push(inp.clone());
        } else if inp == "-" {
            worker::forbid_stdin()?;
            let mut b = Vec::new();
            std::io::stdin().read_to_end(&mut b)?;
            if image::guess_format(&b).is_ok() {
                let tmp = std::env::temp_dir().join(format!("loki-scribe-stdin-{}.img", std::process::id()));
                std::fs::write(&tmp, &b)?;
                images.push(tmp.display().to_string());
            } else {
                prompt = format!("{}\n\n{}", prompt.trim(), String::from_utf8_lossy(&b));
            }
        } else {
            prompt = format!("{}\n\n{}", prompt.trim(), read_text(inp)?);
        }
    }
    if !cli.serve && prompt.trim().is_empty() {
        ensure!(!images.is_empty() || cli.batch.is_some(), "nothing to do: give a prompt (-p), inputs or --batch (see --help)");
        if !images.is_empty() {
            prompt = DEFAULT_IMAGE_PROMPT.to_string();
        }
    }
    let base = Job { index: 0, id: None, system: system.clone(), prompt: prompt.trim().to_string(), images: Vec::new(), input: None, params: params.clone(), error: None };
    let model = models::resolve_model(cli.model.as_deref())?;
    let mmproj = models::resolve_mmproj(cli.mmproj.as_deref(), &model)?;
    let mtp = models::resolve_mtp(cli.mtp.as_deref(), &model)?;
    let loras = lora_specs(&cli.loras)?;

    // the jobs
    let positional = cli.batch.is_none();
    let jobs: Box<dyn Iterator<Item = Job> + Send> = if let Some(b) = &cli.batch {
        ensure!(cli.inputs.is_empty(), "--batch takes no positional inputs");
        let reader: Box<dyn BufRead + Send> = if b == "-" {
            worker::forbid_stdin()?;
            Box::new(std::io::BufReader::new(std::io::stdin()))
        } else {
            Box::new(std::io::BufReader::new(std::fs::File::open(b).with_context(|| format!("opening {b}"))?))
        };
        let base = base.clone();
        let mut idx = 0usize;
        Box::new(reader.lines().map_while(|l| l.ok()).filter(|l| !l.trim().is_empty()).map(move |l| {
            let i = idx;
            idx += 1;
            batch_job(&l, i, &base).unwrap_or_else(|e| {
                let mut j = base.clone();
                j.index = i;
                j.id = Some(format!("line {}", i + 1));
                j.error = Some(format!("{e:#}"));
                j
            })
        }))
    } else if cli.together || images.is_empty() {
        let mut j = base.clone();
        j.images = images.iter().map(PathBuf::from).collect();
        j.input = if images.len() == 1 { Some(images[0].clone()) } else { None };
        Box::new(std::iter::once(j))
    } else {
        let list: Vec<Job> = images
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut j = base.clone();
                j.index = i;
                j.images = vec![PathBuf::from(p)];
                j.input = Some(p.clone());
                j
            })
            .collect();
        Box::new(list.into_iter())
    };
    let n_known = if positional { if cli.together || images.is_empty() { 1 } else { images.len() } } else { usize::MAX };

    if cli.show_prompt {
        let g = loki_scribe::gguf::Gguf::open(&model)?;
        let tok = loki_scribe::tokenizer::Tokenizer::from_gguf(&g)?;
        let style = match g.s("general.architecture") { Some("gemma4") => chat::Style::Gemma4, Some("qwen4exp") => chat::Style::Qwen4, _ => chat::Style::Qwen35 };
        for j in jobs {
            let imgs = j.images.iter().map(|p| engine::load_image_for(p, &j.params, style)).collect::<Result<Vec<_>>>()?;
            let counts: Vec<usize> = imgs.iter().map(|i| i.tokens()).collect();
            let pieces = chat::prompt(&tok, style, j.system.as_deref(), imgs.len(), &j.prompt, j.params.think)?;
            worker::out_line(&chat::render(&tok, &pieces, &counts));
        }
        return Ok(());
    }

    let key = model_key(&model, mmproj.as_deref(), &mtp, cli.ctx);
    let eng = worker::load(&key, &model, || Engine::load(&model, mmproj.as_deref(), &mtp, cli.ctx))?;
    eng.draft.set(cli.draft);
    // always set: a resident model (worker) still carries the previous request's LoRAs
    eng.model.set_loras(&loras)?;
    let model_name = if eng.name.is_empty() { model.file_stem().unwrap_or_default().to_string_lossy().into_owned() } else { eng.name.clone() };

    if cli.serve {
        return server::serve(&eng, &model_name, &params, system.as_deref(), (cli.host, cli.port).into());
    }

    // output
    let out_dir = cli.out.as_deref().filter(|o| *o != "-").map(PathBuf::from).filter(|p| p.is_dir() || (p.extension().is_none() && n_known > 1));
    let mut out_file = match cli.out.as_deref() {
        Some(o) if o != "-" && out_dir.is_none() => Some(std::fs::File::create(o).with_context(|| format!("creating {o}"))?),
        _ => None,
    };
    if let Some(d) = &out_dir {
        std::fs::create_dir_all(d)?;
    }
    let multi = n_known > 1;
    let mut failed = 0usize;
    let mut buffered: std::collections::BTreeMap<usize, Output> = Default::default();
    let mut next = 0usize;
    let show_thinking = cli.show_thinking;
    let json_out = cli.json;
    let json_line = |o: &Output| -> String {
        let mut v = json!({"index": o.index, "id": o.id, "input": o.input, "text": o.text, "finish": o.finish, "prompt_tokens": o.prompt_tokens, "tokens": o.tokens, "secs": (o.secs * 100.0).round() / 100.0, "model": model_name});
        if show_thinking {
            v["thinking"] = json!(o.thinking);
        }
        if let Some(e) = &o.error {
            v["error"] = json!(e);
        }
        v.to_string()
    };
    let mut emit = |o: Output, out_file: &mut Option<std::fs::File>| -> Result<()> {
        use std::io::Write;
        if o.error.is_some() {
            failed += 1;
        }
        let text = if show_thinking && o.thinking.is_some() { format!("<think>\n{}\n</think>\n\n{}", o.thinking.as_deref().unwrap_or(""), o.text) } else { o.text.clone() };
        if let Some(d) = &out_dir {
            let stem = o.input.as_deref().map(|i| Path::new(i).file_stem().unwrap_or_default().to_string_lossy().into_owned()).or(o.id.clone()).unwrap_or_else(|| format!("result-{}", o.index));
            let p = d.join(format!("{stem}.txt"));
            if let Some(e) = &o.error {
                eprintln!("loki-scribe: error: {}: {e}", o.input.as_deref().unwrap_or("request"));
                return Ok(());
            }
            std::fs::write(&p, &text)?;
            worker::out_line(&p.display().to_string());
            return Ok(());
        }
        let line = if json_out {
            json_line(&o)
        } else {
            if let Some(e) = &o.error {
                eprintln!("loki-scribe: error: {}: {e}", o.input.as_deref().or(o.id.as_deref()).unwrap_or("request"));
                return Ok(());
            }
            if multi {
                format!("### {}\n{}\n", o.input.as_deref().or(o.id.as_deref()).unwrap_or("result"), text)
            } else {
                text
            }
        };
        match out_file {
            Some(f) => writeln!(f, "{line}")?,
            None => worker::out_line(&line),
        }
        Ok(())
    };
    // A worker supervisor gets each --json result as soon as its sequence ends (batched sequences finish at different
    // times); the ordered lines below still follow at the end of the run.
    let stream_partials = json_out && out_dir.is_none() && out_file.is_none() && worker::active();
    let res = eng.run(jobs, cli.parallel, &mut |o: Output| {
        if stream_partials {
            worker::partial_line(&json_line(&o));
        }
        if positional {
            buffered.insert(o.index, o);
            while let Some(o) = buffered.remove(&next) {
                emit(o, &mut out_file)?;
                next += 1;
            }
            Ok(())
        } else {
            emit(o, &mut out_file)
        }
    });
    for (_, o) in std::mem::take(&mut buffered) {
        emit(o, &mut out_file)?;
    }
    eng.model.dev().trim_pool();
    res?;
    if failed > 0 && !cli.json {
        bail!("{failed} request(s) failed");
    }
    Ok(())
}
