//! Request scheduling: continuous batching over the resident model.
//!
//! Requests arrive from an iterator (positional inputs, a JSONL batch, a worker request); a prefetch thread decodes
//! and resizes their images on the CPU while the GPU works. Up to `parallel` sequences are active at once: a new one
//! is admitted (vision encode + chunked prefill) whenever a slot is free, then every active sequence advances by one
//! token per decode step, all in one batched forward. Each finishes on its own (stop token or token limit) and is
//! reported through `on_done` at once.
//!
//! Speculative decoding (Qwen4 with an MTP head, one or two active sequences): the MTP block drafts `k` tokens, the
//! trunk verifies the last token and the drafts in one forward, and the sampler walks the verify rows in order,
//! sampling each as plain decoding would and stopping at the first that differs from its draft. Every token is still
//! sampled from the trunk's own distribution with the same random draws, so the output is what plain decoding gives;
//! rejected rows are rolled back (recurrent state snapshots). The MTP block keeps its own attention cache, fed with
//! every (token, trunk residual one cell back) pair as the trunk accepts them.
use crate::decoder::q4_states;
use crate::chat::{self, Piece, Think};
use crate::decoder::{Decoder, State};
use crate::gguf::Gguf;
use crate::model::{TextModel, MAX_BATCH};
use crate::models::MtpSource;
use crate::tokenizer::Tokenizer;
use crate::vision::{self, Prepared, Projector};
use anyhow::{bail, Context, Result};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Prompts up to this many rows prefill through the GEMV path (8 rows at a time).
const SMALL_PROMPT: usize = 40;
/// A "[input] N tokens so far" line every this many generated tokens (callers turn it into progress).
const PROGRESS_EVERY: usize = 32;

#[derive(Clone, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repeat_penalty: f32,
    /// DRY ("don't repeat yourself"): a token that would extend a repeat of
    /// the answer's own earlier text by `len` >= dry_allowed_length tokens
    /// loses dry_multiplier * dry_base^(len - dry_allowed_length) logits.
    /// Unlike the penalties above it leaves recurring short pieces (names,
    /// labels, punctuation) alone and stops loops. 0 = off.
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    /// DRY also matches against the last `dry_range` tokens of the prompt (0 = the answer only).
    /// Off by default: a rewrite or summary should be free to reuse its source's wording.
    pub dry_range: usize,
    /// DRY sequence breakers: a repeat never extends across a token containing one of these
    /// (nor across special tokens or images). Empty by default: a breaker such as a newline would
    /// also stop DRY from catching a line repeated over and over (the usual transcription loop).
    /// `default_dry_breakers()` is llama.cpp's chat set, for dialogue with recurring labels.
    pub dry_breakers: Vec<String>,
    pub seed: u64,
}

/// llama.cpp's DRY sequence breakers (opt-in here; see `Sampling::dry_breakers`).
pub fn default_dry_breakers() -> Vec<String> {
    ["\n", ":", "\"", "*"].iter().map(|s| s.to_string()).collect()
}

/// Per-request DRY state: the prompt tail it matches against and the breaker tokens.
#[derive(Clone, Default)]
pub struct DryState {
    pub ctx: Vec<u32>,
    pub breaks: Arc<std::collections::HashSet<u32>>,
}

/// Image rows in the DRY context: never equal to a token, and a breaker.
const DRY_GAP: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct Params {
    pub max_tokens: usize,
    pub think: Think,
    pub sampling: Sampling,
    pub min_image_tokens: usize,
    pub max_image_tokens: usize,
}

/// One request as given.
#[derive(Clone, Debug)]
pub struct Job {
    pub index: usize,
    pub id: Option<String>,
    pub system: Option<String>,
    pub prompt: String,
    pub images: Vec<PathBuf>,
    /// the input the result is reported against (a file name), if any
    pub input: Option<String>,
    pub params: Params,
    /// a request that could not be read (reported as a failed result)
    pub error: Option<String>,
}

/// A finished request.
#[derive(Clone, Debug)]
pub struct Output {
    pub index: usize,
    pub id: Option<String>,
    pub input: Option<String>,
    pub text: String,
    pub thinking: Option<String>,
    pub prompt_tokens: usize,
    pub tokens: usize,
    /// "stop" | "length" | "error"
    pub finish: &'static str,
    pub error: Option<String>,
    pub secs: f64,
}

struct Ready {
    job: Job,
    images: Result<Vec<Prepared>>,
}

struct Active {
    job: Job,
    state: State,
    next_pos: i64,
    last: u32,
    generated: Vec<u32>,
    seen: std::collections::HashSet<u32>,
    dry: DryState,
    prompt_tokens: usize,
    rng: u64,
    started: Instant,
    mtp: MtpTrack,
}

/// The first token comes from prefill. A speculative step can append several
/// verified tokens, all of which must be delivered before the next step.
pub struct Generation<'a> {
    engine: &'a Engine,
    active: Active,
    emitted: usize,
    prompt: Option<Vec<u32>>,
}

impl Generation<'_> {
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.engine.tok
    }

    pub fn think(&self) -> Think {
        self.active.job.params.think
    }

    pub fn next_token(&mut self) -> Result<Option<u32>> {
        if self.emitted == self.active.generated.len() {
            if self.engine.is_done(&self.active) {
                return Ok(None);
            }
            self.engine.step(std::slice::from_mut(&mut self.active))?;
        }
        let token = self.active.generated[self.emitted];
        self.emitted += 1;
        Ok((!self.engine.stops.contains(&token)).then_some(token))
    }

    pub fn usage(&self) -> (usize, usize) {
        (self.active.prompt_tokens, self.emitted)
    }

    pub fn stopped(&self) -> bool {
        self.engine.stops.contains(&self.active.last)
    }

    /// Preserve a single successful text sequence, including only generated
    /// tokens actually forwarded through the decoder. Never reuse image rows.
    pub fn cache_prefix(self) {
        if let (Some(mut ids), State::Gemma4(state)) = (self.prompt, self.active.state) {
            ids.extend_from_slice(&self.active.generated);
            ids.truncate(state.len);
            self.engine.prefix.replace(Some((ids, state)));
        }
    }
}

/// A sequence's side of the MTP head.
#[derive(Default)]
struct MtpTrack {
    /// cells the MTP cache holds real (token, trunk residual) pairs for
    len: usize,
    /// the trunk's residual at the last cell it processed (h of the next pair)
    h: Vec<f32>,
    /// pairs the MTP block has not seen yet: (token, M-RoPE position, cell, h one cell back)
    queue: Vec<(u32, [i64; 3], usize, Vec<f32>)>,
}

/// Where a run's time went (reported on stderr at the end).
#[derive(Default)]
struct Stats {
    vision: f64,
    prefill: f64,
    prefill_rows: usize,
    decode: f64,
    steps: usize,
    tokens: usize,
    drafted: usize,
    accepted: usize,
    draft_secs: f64,
}

pub struct Engine {
    prefix: std::cell::RefCell<Option<(Vec<u32>, crate::gemma4::SeqState)>>,
    stats: std::cell::RefCell<Stats>,
    pub model: Decoder,
    pub vision: Option<Projector>,
    pub tok: Tokenizer,
    pub name: String,
    stops: Vec<u32>,
    think_end: u32,
    /// tokens the MTP head drafts per step (0 = plain decoding); set per run
    pub draft: std::cell::Cell<usize>,
    /// DRY breaker token sets, by breaker list (computed once per list from the vocabulary)
    dry_breaks: std::cell::RefCell<Vec<(Vec<String>, Arc<std::collections::HashSet<u32>>)>>,
}

impl Engine {
    pub fn load(model_path: &Path, mmproj: Option<&Path>, mtp: &MtpSource, max_ctx: usize) -> Result<Engine> {
        let dev = crate::worker::device()?;
        crate::ops::init(&dev)?;
        Self::load_on(dev, model_path, mmproj, mtp, max_ctx)
    }

    /// `load` on a given device (`ops::init` already run on it), e.g. one carrying another crate's kernels too
    /// (loki-scribe-tune trains on the engine's model and generates previews with the engine in the same process).
    pub fn load_on(dev: Arc<crate::cuda::Device>, model_path: &Path, mmproj: Option<&Path>, mtp: &MtpSource, max_ctx: usize) -> Result<Engine> {
        let t0 = Instant::now();
        let g = Arc::new(Gguf::open(model_path)?);
        let tok = Tokenizer::from_gguf(&g)?;
        let name = g.s("general.name").unwrap_or("").to_string();
        crate::info!("loading {} ({:.1} GB) ...", model_path.display(), g.file_bytes() as f64 / 1e9);
        let last = std::cell::Cell::new(0usize);
        let mut model = Decoder::load(dev.clone(), g.clone(), max_ctx, &|i, n| {
            let pct = i * 100 / n;
            if pct / 25 != last.get() / 25 && !crate::log::quiet() {
                eprintln!("  layers {i}/{n}");
            }
            last.set(pct);
        })?;
        if let Decoder::Qwen4(m) = &mut model {
            match mtp {
                MtpSource::Off => {}
                MtpSource::Own => {
                    if m.load_mtp(None)? {
                        crate::info!("MTP draft head: the model's own");
                    }
                }
                MtpSource::File(p) => {
                    let mg = Gguf::open(p)?;
                    m.load_mtp(Some(&mg)).with_context(|| format!("loading the MTP head {}", p.display()))?;
                    crate::info!("MTP draft head: {}", p.display());
                }
            }
        }
        let vision = match mmproj {
            Some(p) => {
                let vg = Gguf::open(p)?;
                Some(Projector::load(dev.clone(), &vg, model.style(), model.n_embd()).with_context(|| format!("loading the vision projector {}", p.display()))?)
            }
            None => None,
        };
        dev.sync()?;
        crate::info!("loaded in {:.1}s ({} layers, {:.1} GB on the GPU{})", t0.elapsed().as_secs_f64(), model.n_layer(), (model.vram_bytes() + vision.as_ref().map(Projector::vram_bytes).unwrap_or(0)) as f64 / 1e9, if vision.is_some() { ", vision on" } else { ", text only" });
        let mut stops = vec![tok.eos];
        for s in ["<|im_end|>", "<|endoftext|>", "<turn|>", "<|tool_response>"] {
            if let Ok(id) = tok.special(s) {
                if !stops.contains(&id) {
                    stops.push(id);
                }
            }
        }
        let think_end = tok.special(if model.style() == chat::Style::Gemma4 { "<channel|>" } else { "</think>" })?;
        Ok(Engine { prefix: Default::default(), stats: Default::default(), model, vision, tok, name, stops, think_end, draft: std::cell::Cell::new(3), dry_breaks: Default::default() })
    }

    /// The prompt pieces and per-image token counts of a job (images already prepared).
    /// The breaker token set for a breaker list: special tokens plus every token whose text contains a breaker.
    fn dry_breaker_set(&self, breakers: &[String]) -> Arc<std::collections::HashSet<u32>> {
        if let Some((_, set)) = self.dry_breaks.borrow().iter().find(|(b, _)| b.as_slice() == breakers) {
            return set.clone();
        }
        let pats: Vec<&[u8]> = breakers.iter().map(|b| b.as_bytes()).filter(|b| !b.is_empty()).collect();
        let mut set: std::collections::HashSet<u32> = self.tok.specials.values().copied().collect();
        for id in 0..self.tok.vocab_size() as u32 {
            let b = self.tok.token_bytes(id);
            if pats.iter().any(|p| b.windows(p.len()).any(|w| w == *p)) {
                set.insert(id);
            }
        }
        let set = Arc::new(set);
        self.dry_breaks.borrow_mut().push((breakers.to_vec(), set.clone()));
        set
    }

    /// DRY state for a request: breakers, and the prompt tail when `dry_range` > 0.
    fn dry_state(&self, s: &Sampling, pieces: &[Piece]) -> DryState {
        if s.dry_multiplier <= 0.0 {
            return DryState::default();
        }
        let mut ctx = Vec::new();
        if s.dry_range > 0 {
            for p in pieces.iter().rev() {
                if ctx.len() >= s.dry_range {
                    break;
                }
                ctx.push(match p { Piece::Tok(t) => *t, Piece::Image(_) => DRY_GAP });
            }
            ctx.reverse();
        }
        DryState { ctx, breaks: self.dry_breaker_set(&s.dry_breakers) }
    }

    pub fn build(&self, job: &Job, images: &[Prepared]) -> Result<Vec<Piece>> {
        if !images.is_empty() && self.vision.is_none() {
            bail!("this model has no vision projector (mmproj); it cannot read images");
        }
        let style = self.model.style();
        chat::prompt(&self.tok, style, job.system.as_deref(), images.len(), &job.prompt, job.params.think)
    }

    /// Run jobs with up to `parallel` sequences at once; `on_done` gets each result as it finishes.
    pub fn run(&self, jobs: Box<dyn Iterator<Item = Job> + Send>, parallel: usize, on_done: &mut dyn FnMut(Output) -> Result<()>) -> Result<()> {
        let parallel = parallel.clamp(1, MAX_BATCH);
        let style = self.model.style();
        // prefetch: decode + resize images ahead of the GPU
        let (tx, rx) = std::sync::mpsc::sync_channel::<Ready>(parallel * 2);
        std::thread::spawn(move || {
            for job in jobs {
                let images = match &job.error {
                    Some(e) => Err(anyhow::anyhow!("{e}")),
                    None => job.images.iter().map(|p| load_image_for(p, &job.params, style)).collect::<Result<Vec<_>>>(),
                };
                if tx.send(Ready { job, images }).is_err() {
                    break;
                }
            }
        });
        let mut pending: VecDeque<Ready> = VecDeque::new();
        let mut active: Vec<Active> = Vec::new();
        let mut inputs_done = false;
        let mut cap_limit = parallel;
        *self.stats.borrow_mut() = Stats::default();
        let t_run = Instant::now();
        loop {
            crate::worker::check_cancel()?;
            // collect what the prefetcher has; block only when there is nothing else to do
            while !inputs_done && pending.len() < parallel {
                let got = if active.is_empty() && pending.is_empty() {
                    rx.recv().ok()
                } else {
                    match rx.try_recv() {
                        Ok(x) => Some(x),
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => None,
                    }
                };
                match got {
                    Some(x) => pending.push_back(x),
                    None => inputs_done = true,
                }
            }
            // admit
            while active.len() < cap_limit {
                let Some(r) = pending.pop_front() else { break };
                let index = r.job.index;
                match self.admit(r) {
                    Ok(Admit::Started(a)) => active.push(a),
                    Ok(Admit::Finished(o)) => on_done(o)?,
                    Ok(Admit::NoMemory(r)) => {
                        if active.is_empty() {
                            on_done(fail(&r.job, anyhow::anyhow!("out of GPU memory for this request's context (lower --max-tokens / --max-image-tokens)"), Instant::now()))?;
                        } else {
                            cap_limit = active.len();
                            crate::info!("GPU memory holds {cap_limit} sequence(s) at once; the rest wait");
                            pending.push_front(r);
                        }
                        break;
                    }
                    Err(e) => {
                        crate::info!("request {index}: {e:#}");
                        return Err(e);
                    }
                }
            }
            if active.is_empty() {
                if inputs_done && pending.is_empty() {
                    break;
                }
                continue;
            }
            // one decode step for every active sequence
            self.step(&mut active)?;
            let mut i = 0;
            while i < active.len() {
                if let Some(o) = self.finished(&active[i]) {
                    active.swap_remove(i);
                    on_done(o)?;
                } else {
                    i += 1;
                }
            }
        }
        crate::model::PROF.report();
        let st = self.stats.borrow();
        if st.steps > 0 {
            crate::info!(
                "done in {:.1}s: vision {:.1}s, prefill {:.1}s ({} tokens, {:.0}/s), decode {:.1}s ({} steps, {:.1} ms/step, {} tokens, {:.1} tokens/s)",
                t_run.elapsed().as_secs_f64(), st.vision, st.prefill, st.prefill_rows, st.prefill_rows as f64 / st.prefill.max(1e-9), st.decode, st.steps, st.decode * 1000.0 / st.steps as f64, st.tokens, st.tokens as f64 / st.decode.max(1e-9)
            );
            if st.drafted > 0 {
                crate::info!("MTP: {} of {} drafts accepted ({:.0}%), drafting {:.1}s", st.accepted, st.drafted, st.accepted as f64 * 100.0 / st.drafted as f64, st.draft_secs);
            }
        }
        Ok(())
    }

    fn admit(&self, r: Ready) -> Result<Admit> {
        let started = Instant::now();
        let job = r.job;
        let images = match r.images {
            Ok(i) => i,
            Err(e) => return Ok(Admit::Finished(fail(&job, e, started))),
        };
        let pieces = match self.build(&job, &images) {
            Ok(p) => p,
            Err(e) => return Ok(Admit::Finished(fail(&job, e, started))),
        };
        self.admit_pieces(job, images, pieces, started, None)
    }

    /// Start a single, already templated request. Dropping the generation
    /// releases its sequence state immediately, including on disconnect.
    pub fn start_generation(&self, params: Params, pieces: Vec<Piece>, images: Vec<Prepared>) -> Result<Generation<'_>> {
        if !images.is_empty() && self.vision.is_none() {
            bail!("this model has no vision projector");
        }
        let mut prompt = None;
        let mut reuse = None;
        let cached = self.prefix.take();
        if let Decoder::Gemma4(m) = &self.model {
            if images.is_empty() {
                let ids: Vec<_> = pieces.iter().filter_map(|p| match p { Piece::Tok(t) => Some(*t), _ => None }).collect();
                let need = ids.len().saturating_add(params.max_tokens).saturating_add(1);
                if ids.len() != pieces.len() || need > m.max_ctx { bail!("invalid Gemma text prompt or context size"); }
                let state = match cached {
                    Some((prev, mut state)) if state.cap >= need => {
                        state.rewind(&m.cfg, &prev, &ids);
                        state
                    }
                    old => {
                        drop(old);
                        // Leave room for follow-ups without doubling large KV allocations.
                        let cap = if need <= 8192 { need.next_power_of_two() } else { need.next_multiple_of(2048) }.min(m.max_ctx);
                        if let Some(v) = &self.vision { v.release_for_long_context(cap)?; }
                        crate::gemma4::SeqState::new(&m.dev, &m.cfg, cap)
                            .or_else(|_| crate::gemma4::SeqState::new(&m.dev, &m.cfg, need))?
                    }
                };
                if state.len > 0 { crate::info!("reusing {} cached Gemma tokens", state.len); }
                reuse = Some(State::Gemma4(state));
                prompt = Some(ids);
            } else if let Some((_, state)) = cached {
                // Free the previous text cache before reloading image weights.
                let large = state.cap > 16384;
                drop(state);
                if large {
                    m.dev.sync()?;
                    m.dev.trim_pool();
                }
            }
        }
        let job = Job {
            index: 0, id: None, system: None, prompt: String::new(), images: Vec::new(),
            input: None, params, error: None,
        };
        match self.admit_pieces(job, images, pieces, Instant::now(), reuse)? {
            Admit::Started(active) => Ok(Generation { engine: self, active, emitted: 0, prompt }),
            Admit::NoMemory(_) => bail!("out of GPU memory for this request's context"),
            Admit::Finished(o) => bail!("{}", o.error.unwrap_or_default()),
        }
    }

    fn admit_pieces(&self, job: Job, images: Vec<Prepared>, pieces: Vec<Piece>, started: Instant, reuse: Option<State>) -> Result<Admit> {
        let mut n_rows = 0usize;
        for piece in &pieces {
            n_rows += match piece {
                Piece::Tok(_) => 1,
                Piece::Image(i) => images.get(*i).context("missing prompt image")?.tokens(),
            };
        }
        let cap = n_rows.saturating_add(job.params.max_tokens).saturating_add(1);
        if cap > self.model.max_ctx() {
            return Ok(Admit::Finished(fail(&job, anyhow::anyhow!("prompt of {n_rows} tokens + {} new exceeds the context of {} (raise --ctx or lower --max-image-tokens)", job.params.max_tokens, self.model.max_ctx()), started)));
        }
        let e = self.model.n_embd();
        // embedding rows and M-RoPE positions
        let mut embeds: Vec<Vec<f32>> = Vec::with_capacity(images.len());
        if let Some(v) = self.vision.as_ref().filter(|_| !images.is_empty()) {
            let t = Instant::now();
            for img in &images {
                embeds.push(v.encode(img)?);
            }
            self.stats.borrow_mut().vision += t.elapsed().as_secs_f64();
            v.release_for_long_context(cap)?;
        }
        let mut state = match reuse.map_or_else(|| self.model.new_state(cap), Ok) {
            Ok(s) => s,
            Err(_) => {
                self.model.dev().trim_pool();
                return Ok(Admit::NoMemory(Ready { job, images: Ok(images) }));
            }
        };
        let gpu_embed = self.model.style() == chat::Style::Gemma4;
        let mut x = if gpu_embed && images.is_empty() { Vec::new() } else { vec![0f32; n_rows * e] };
        let mut pos: Vec<[i64; 3]> = Vec::with_capacity(n_rows);
        let mut toks: Vec<Option<u32>> = Vec::with_capacity(n_rows);
        let mut p: i64 = 0;
        let mut row = 0;
        for piece in &pieces {
            match piece {
                Piece::Tok(t) => {
                    if !gpu_embed { self.model.embed(*t, &mut x[row * e..(row + 1) * e])?; }
                    pos.push([p, p, p]);
                    toks.push(Some(*t));
                    p += 1;
                    row += 1;
                }
                Piece::Image(i) => {
                    let (gy, gx) = images[*i].grid();
                    let emb = &embeds[*i];
                    x[row * e..(row + gy * gx) * e].copy_from_slice(&emb[..gy * gx * e]);
                    for yy in 0..gy {
                        for xx in 0..gx {
                            pos.push([p, p + yy as i64, p + xx as i64]);
                            toks.push(None);
                        }
                    }
                    row += gy * gx;
                    p += gy.max(gx) as i64;
                }
            }
        }
        // chunked prefill; the last chunk yields the first token's logits
        let mut logits = None;
        let mut mtp = MtpTrack::default();
        let mut r0 = state.len();
        let t_pre = Instant::now();
        while r0 < n_rows {
            crate::worker::check_cancel()?;
            // a short prompt is cheaper as a few 8-row passes over the quantized weights than one dequantized GEMM pass
            let chunk = if n_rows <= SMALL_PROMPT { MAX_BATCH } else { self.model.prefill_chunk() };
            let gemma_image = self.model.style() == chat::Style::Gemma4 && !images.is_empty();
            let mut r1 = (r0 + if gemma_image { self.model.prefill_chunk() } else { chunk }).min(n_rows);
            // Gemma uses a bidirectional local mask within one image. Never split one between tiles.
            if gemma_image && r1 < n_rows && toks[r1].is_none() {
                while r1 > r0 && toks[r1-1].is_none() { r1 -= 1; }
                if r1 == r0 { bail!("image exceeds the Gemma prefill chunk"); }
            }
            let last = r1 == n_rows;
            let input = if x.is_empty() { &[][..] } else { &x[r0 * e..r1 * e] };
            logits = self.model.forward(input, &toks[r0..r1], &pos[r0..r1], &mut [&mut state], true, last, false)?;
            if let Some(m) = self.model.mtp_model() {
                // the MTP block sees every prompt cell: (row r, trunk residual at r - 1; zeros before the first)
                let hcw = m.cfg.hc * e;
                let h = m.take_h();
                let mut hin = Vec::with_capacity((r1 - r0) * hcw);
                if mtp.h.is_empty() {
                    hin.resize(hcw, 0.0);
                } else {
                    hin.extend_from_slice(&mtp.h);
                }
                hin.extend_from_slice(&h[..(r1 - r0 - 1) * hcw]);
                let cells: Vec<usize> = (r0..r1).collect();
                m.mtp(&x[r0 * e..r1 * e], &hin, &pos[r0..r1], &cells, &vec![0; r1 - r0], &mut [state.q4()], false)?;
                mtp.h = h[(r1 - r0 - 1) * hcw..].to_vec();
                mtp.len = r1;
            }
            r0 = r1;
        }
        let logits = logits.context("prefill produced no logits")?;
        {
            let mut st = self.stats.borrow_mut();
            st.prefill += t_pre.elapsed().as_secs_f64();
            st.prefill_rows += n_rows;
        }
        if let Some(k) = std::env::var("LOKI_SCRIBE_DEBUG_TOP").ok().and_then(|v| v.parse::<usize>().ok()) {
            let lg = &logits[..self.model.output_n()];
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f64 = lg.iter().map(|v| ((v - mx) as f64).exp()).sum();
            let mut idx: Vec<usize> = (0..lg.len()).collect();
            idx.sort_by(|a, b| lg[*b].partial_cmp(&lg[*a]).unwrap_or(std::cmp::Ordering::Equal));
            for &i in idx.iter().take(k) {
                eprintln!("  first token {:>7} p={:.4} {:?}", i, ((lg[i] - mx) as f64).exp() / z, self.tok.decode(&[i as u32]));
            }
        }
        let dry = self.dry_state(&job.params.sampling, &pieces);
        let mut a = Active {
            rng: job.params.sampling.seed ^ (job.index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            job,
            state,
            next_pos: p,
            last: 0,
            generated: Vec::new(),
            seen: Default::default(),
            dry,
            prompt_tokens: n_rows,
            started,
            mtp,
        };
        let t = sample(&logits[..self.model.output_n()], &a.job.params.sampling, &a.seen, &a.generated, &a.dry, &mut a.rng);
        a.push(t);
        crate::info!("[{}] prompt {} tokens{} -> generating", a.job.input.as_deref().or(a.job.id.as_deref()).unwrap_or("request"), n_rows, if images.is_empty() { String::new() } else { format!(" ({} image(s))", images.len()) });
        Ok(Admit::Started(a))
    }

    /// Drafts per sequence for this step: the MTP head with one or two live sequences, as many as their context and
    /// token budgets leave room for (0 = a plain step).
    fn spec_k(&self, active: &[Active], live: &[usize]) -> usize {
        if self.model.mtp_model().is_none() {
            return 0;
        }
        let mut k = match live.len() {
            1 => self.draft.get().min(3),
            2 => self.draft.get().min(2),
            _ => 0,
        };
        for &i in live {
            let a = &active[i];
            k = k.min(a.state.cap().saturating_sub(a.state.len() + 1)).min(a.job.params.max_tokens.saturating_sub(a.generated.len() + 1));
        }
        k
    }

    fn step(&self, active: &mut [Active]) -> Result<()> {
        let t_step = Instant::now();
        let e = self.model.n_embd();
        let live: Vec<usize> = (0..active.len()).filter(|&i| !self.is_done(&active[i])).collect();
        if live.is_empty() {
            return Ok(());
        }
        let k = self.spec_k(active, &live);
        if k > 0 {
            return self.spec_step(active, &live, k, t_step);
        }
        let mut x = if self.model.style() == chat::Style::Gemma4 { Vec::new() } else { vec![0f32; live.len() * e] };
        let mut pos = Vec::with_capacity(live.len());
        let mut toks = Vec::with_capacity(live.len());
        for (r, &i) in live.iter().enumerate() {
            if !x.is_empty() { self.model.embed(active[i].last, &mut x[r * e..(r + 1) * e])?; }
            let p = active[i].next_pos;
            pos.push([p, p, p]);
            toks.push(Some(active[i].last));
        }
        let logits = {
            let mut states: Vec<&mut State> = Vec::with_capacity(live.len());
            // split borrows: collect &mut to each live sequence's state
            let mut rest: &mut [Active] = active;
            let mut base = 0;
            for &i in &live {
                let (head, tail) = rest.split_at_mut(i - base + 1);
                states.push(&mut head[i - base].state);
                rest = tail;
                base = i + 1;
            }
            self.model.forward(&x, &toks, &pos, &mut states, false, true, false)?.context("decode produced no logits")?
        };
        let v = self.model.output_n();
        let h = self.model.mtp_model().map(|m| m.take_h());
        for (r, &i) in live.iter().enumerate() {
            let a = &mut active[i];
            if let Some(h) = &h {
                // the MTP block catches up on these cells when it next drafts for this sequence
                let hcw = h.len() / live.len();
                let cell = a.state.len() - 1;
                a.mtp_note(a.last, [a.next_pos; 3], cell, &h[r * hcw..(r + 1) * hcw]);
            }
            a.next_pos += 1;
            let t = sample(&logits[r * v..(r + 1) * v], &a.job.params.sampling, &a.seen, &a.generated, &a.dry, &mut a.rng);
            a.push(t);
            // generation progress for callers that show it (the final count is logged when the sequence finishes)
            if a.generated.len() % PROGRESS_EVERY == 0 && !self.is_done(a) {
                crate::info!("[{}] {} tokens so far", a.job.input.as_deref().or(a.job.id.as_deref()).unwrap_or("request"), a.generated.len());
            }
        }
        let mut st = self.stats.borrow_mut();
        st.decode += t_step.elapsed().as_secs_f64();
        st.steps += 1;
        st.tokens += live.len();
        Ok(())
    }

    /// One speculative step for the live sequences: draft k tokens each with the MTP head, verify them with the
    /// trunk in one forward, keep what the sampler accepts.
    fn spec_step(&self, active: &mut [Active], live: &[usize], k: usize, t_step: Instant) -> Result<()> {
        let m = self.model.mtp_model().context("no MTP head")?;
        let e = self.model.n_embd();
        let hcw = m.cfg.hc * e;
        let v = self.model.output_n();
        let s_n = live.len();
        let t_draft = Instant::now();
        // ---- draft: catch the MTP cache up on each sequence's queued pairs, then (last token, h) and k - 1 more steps
        let mut drafts: Vec<Vec<u32>> = vec![Vec::with_capacity(k); s_n];
        let mut dh: Vec<f32> = Vec::new();
        {
            let mut x = Vec::new();
            let mut hin = Vec::new();
            let mut pos = Vec::new();
            let mut cells = Vec::new();
            let mut rseq = Vec::new();
            for (si, &i) in live.iter().enumerate() {
                let a = &mut active[i];
                // a long backlog (steps decoded with more sequences) goes first, on its own
                if a.mtp.queue.len() + 1 > MAX_BATCH / s_n {
                    let q = std::mem::take(&mut a.mtp.queue);
                    let mut qx = vec![0f32; q.len() * e];
                    for (r, (t, _, _, _)) in q.iter().enumerate() {
                        self.model.embed(*t, &mut qx[r * e..(r + 1) * e])?;
                    }
                    let qh: Vec<f32> = q.iter().flat_map(|r| r.3.iter().copied()).collect();
                    let qp: Vec<[i64; 3]> = q.iter().map(|r| r.1).collect();
                    let qc: Vec<usize> = q.iter().map(|r| r.2).collect();
                    m.mtp(&qx, &qh, &qp, &qc, &vec![0; q.len()], &mut [a.state.q4()], false)?;
                }
                for (t, p, c, h) in std::mem::take(&mut a.mtp.queue) {
                    let mut row = vec![0f32; e];
                    self.model.embed(t, &mut row)?;
                    x.extend_from_slice(&row);
                    hin.extend_from_slice(&h);
                    pos.push(p);
                    cells.push(c);
                    rseq.push(si);
                }
                let mut row = vec![0f32; e];
                self.model.embed(a.last, &mut row)?;
                x.extend_from_slice(&row);
                hin.extend_from_slice(&a.mtp.h);
                pos.push([a.next_pos; 3]);
                let cell = a.state.len();
                cells.push(cell);
                rseq.push(si);
                a.mtp.len = cell + 1;
            }
            for j in 0..k {
                if j > 0 {
                    x.clear();
                    pos.clear();
                    cells.clear();
                    rseq.clear();
                    for (si, &i) in live.iter().enumerate() {
                        let a = &active[i];
                        let mut row = vec![0f32; e];
                        self.model.embed(drafts[si][j - 1], &mut row)?;
                        x.extend_from_slice(&row);
                        pos.push([a.next_pos + j as i64; 3]);
                        cells.push(a.state.len() + j);
                        rseq.push(si);
                    }
                    hin = std::mem::take(&mut dh);
                }
                let (lg, h) = {
                    let mut states: Vec<&mut State> = states_of(active, live);
                    m.mtp(&x, &hin, &pos, &cells, &rseq, &mut q4_states(&mut states), true)?.context("MTP produced no logits")?
                };
                for si in 0..s_n {
                    drafts[si].push(argmax(&lg[si * v..(si + 1) * v]));
                }
                dh = h;
            }
        }
        let draft_secs = t_draft.elapsed().as_secs_f64();
        // ---- verify: [last, d1..dk] per sequence
        let t_n = k + 1;
        let mut x = vec![0f32; s_n * t_n * e];
        let mut pos = Vec::with_capacity(s_n * t_n);
        let mut toks = Vec::with_capacity(s_n * t_n);
        for (si, &i) in live.iter().enumerate() {
            let a = &active[i];
            for j in 0..t_n {
                let t = if j == 0 { a.last } else { drafts[si][j - 1] };
                let r = si * t_n + j;
                self.model.embed(t, &mut x[r * e..(r + 1) * e])?;
                let p = a.next_pos + j as i64;
                pos.push([p, p, p]);
                toks.push(Some(t));
            }
        }
        let logits = {
            let mut states = states_of(active, live);
            self.model.forward(&x, &toks, &pos, &mut states, false, true, true)?.context("verify produced no logits")?
        };
        let h = m.take_h();
        let (mut drafted, mut accepted, mut tokens) = (0, 0, 0);
        for (si, &i) in live.iter().enumerate() {
            let a = &mut active[i];
            let l0 = a.state.len() - t_n;
            // walk the rows: sample each as plain decoding would, go on while it matches its draft
            let mut keep = 0;
            for j in 0..t_n {
                let r = si * t_n + j;
                let t = sample(&logits[r * v..(r + 1) * v], &a.job.params.sampling, &a.seen, &a.generated, &a.dry, &mut a.rng);
                a.push(t);
                keep = j + 1;
                if j == k || t != drafts[si][j] || self.stops.contains(&t) || a.generated.len() >= a.job.params.max_tokens {
                    break;
                }
            }
            drafted += k;
            accepted += keep - 1;
            tokens += keep;
            m.rollback(a.state.q4(), si, t_n, keep)?;
            // the rows the trunk kept become MTP pairs (the first was already fed as the draft's head row)
            for j in 0..keep {
                let cell = l0 + j;
                let t = if j == 0 { toks[si * t_n].unwrap() } else { drafts[si][j - 1] };
                let row = &h[(si * t_n + j) * hcw..(si * t_n + j + 1) * hcw];
                a.mtp_note(t, [a.next_pos + j as i64; 3], cell, row);
            }
            a.next_pos += keep as i64;
            if a.generated.len() / PROGRESS_EVERY != (a.generated.len() - keep) / PROGRESS_EVERY && !self.is_done(a) {
                crate::info!("[{}] {} tokens so far", a.job.input.as_deref().or(a.job.id.as_deref()).unwrap_or("request"), a.generated.len());
            }
        }
        let mut st = self.stats.borrow_mut();
        st.decode += t_step.elapsed().as_secs_f64();
        st.steps += 1;
        st.tokens += tokens;
        st.drafted += drafted;
        st.accepted += accepted;
        st.draft_secs += draft_secs;
        Ok(())
    }

    fn is_done(&self, a: &Active) -> bool {
        a.generated.last().map(|t| self.stops.contains(t)).unwrap_or(false) || a.generated.len() >= a.job.params.max_tokens || a.state.len() + 1 >= a.state.cap()
    }

    fn finished(&self, a: &Active) -> Option<Output> {
        if !self.is_done(a) {
            return None;
        }
        let stopped = a.generated.last().map(|t| self.stops.contains(t)).unwrap_or(false);
        let toks: Vec<u32> = a.generated.iter().copied().filter(|t| !self.stops.contains(t)).collect();
        let (thinking, answer) = if self.model.style() == chat::Style::Gemma4 {
            let start = self.tok.specials.get("<|channel>");
            if let Some(i) = toks.iter().position(|t| Some(t) == start) {
                let j = toks.iter().position(|t| *t == self.think_end).unwrap_or(toks.len()).max(i+1);
                let thought = self.tok.decode(&toks[i+1..j]);
                (Some(thought.strip_prefix("thought\n").unwrap_or(&thought).trim().to_owned()), &toks[(j+1).min(toks.len())..])
            } else {
                (None, &toks[..])
            }
        } else { match toks.iter().position(|t| *t == self.think_end) {
            Some(i) => (Some(self.tok.decode(&toks[..i]).trim().to_string()), &toks[i + 1..]),
            None if a.job.params.think != Think::Off => (Some(self.tok.decode(&toks).trim().to_string()), &toks[toks.len()..]),
            None => (None, &toks[..]),
        }};
        let secs = a.started.elapsed().as_secs_f64();
        if std::env::var("LOKI_SCRIBE_DEBUG_TOP").is_ok() {
            let shown: Vec<String> = a.generated.iter().map(|t| format!("{t}:{:?}", self.tok.token_bytes(*t))).collect();
            eprintln!("  generated {}", shown.join(" "));
        }
        crate::info!("[{}] {} tokens in {:.1}s ({})", a.job.input.as_deref().or(a.job.id.as_deref()).unwrap_or("request"), a.generated.len(), secs, if stopped { "done" } else { "token limit" });
        Some(Output {
            index: a.job.index,
            id: a.job.id.clone(),
            input: a.job.input.clone(),
            text: self.tok.decode(answer).trim().to_string(),
            thinking: thinking.filter(|t| !t.is_empty()),
            prompt_tokens: a.prompt_tokens,
            tokens: a.generated.len(),
            finish: if stopped { "stop" } else { "length" },
            error: None,
            secs,
        })
    }
}

enum Admit {
    Started(Active),
    Finished(Output),
    NoMemory(Ready),
}

impl Active {
    fn push(&mut self, t: u32) {
        self.generated.push(t);
        self.seen.insert(t);
        self.last = t;
    }

    /// The trunk processed `tok` at `cell` and left residual `h` there: queue the MTP pair (tok, h one cell back)
    /// unless the MTP cache already holds it, and keep h for the next pair.
    fn mtp_note(&mut self, tok: u32, pos: [i64; 3], cell: usize, h: &[f32]) {
        if cell >= self.mtp.len {
            let prev = std::mem::take(&mut self.mtp.h);
            self.mtp.queue.push((tok, pos, cell, prev));
            self.mtp.len = cell + 1;
        }
        self.mtp.h = h.to_vec();
    }
}

/// &mut to the states of `active[live[..]]` (indices ascending).
fn states_of<'a>(active: &'a mut [Active], live: &[usize]) -> Vec<&'a mut State> {
    let mut out = Vec::with_capacity(live.len());
    let mut rest: &mut [Active] = active;
    let mut base = 0;
    for &i in live {
        let (head, tail) = rest.split_at_mut(i - base + 1);
        out.push(&mut head[i - base].state);
        rest = tail;
        base = i + 1;
    }
    out
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > best.1 {
            best = (i, x);
        }
    }
    best.0 as u32
}

impl TextModel {
    pub fn output_n(&self) -> usize {
        self.cfg.vocab
    }
}

fn fail(job: &Job, e: anyhow::Error, started: Instant) -> Output {
    Output { index: job.index, id: job.id.clone(), input: job.input.clone(), text: String::new(), thinking: None, prompt_tokens: 0, tokens: 0, finish: "error", error: Some(format!("{e:#}")), secs: started.elapsed().as_secs_f64() }
}

/// Load and prepare one image for the vision tower.
pub fn load_image(p: &Path, params: &Params) -> Result<Prepared> {
    load_image_for(p, params, chat::Style::Qwen35)
}

pub fn load_image_for(p: &Path, params: &Params, style: chat::Style) -> Result<Prepared> {
    let bytes = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
    let img = image::load_from_memory(&bytes).with_context(|| format!("decoding {}", p.display()))?;
    Ok(vision::prepare_for(&img, params.min_image_tokens, params.max_image_tokens, style))
}

// ---------------------------------------------------------------- sampling

fn next_u64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Longest repeat DRY looks at: beyond it the penalty has long saturated.
const DRY_MAX_MATCH: usize = 256;

/// DRY penalties for the next token. The sequence is the prompt tail in `dry.ctx` (empty unless
/// `dry_range` > 0) followed by the answer so far: for every earlier occurrence of the last token,
/// the length of the run ending there that equals the run ending now (never extending across a
/// breaker); the token that followed it would extend that repeat.
pub fn dry_penalties(history: &[u32], dry: &DryState, s: &Sampling) -> Vec<(u32, f32)> {
    if s.dry_multiplier <= 0.0 || (history.is_empty() && dry.ctx.is_empty()) {
        return Vec::new();
    }
    let joined;
    let seq: &[u32] = if dry.ctx.is_empty() {
        history
    } else {
        joined = [dry.ctx.as_slice(), history].concat();
        &joined
    };
    let n = seq.len();
    let is_break = |t: u32| t == DRY_GAP || dry.breaks.contains(&t);
    let last = seq[n - 1];
    if n < 2 || is_break(last) {
        return Vec::new();
    }
    let mut longest: std::collections::HashMap<u32, usize> = Default::default();
    for i in 0..n - 1 {
        if seq[i] != last || seq[i + 1] == DRY_GAP {
            continue;
        }
        let mut len = 1;
        while len < DRY_MAX_MATCH && len <= i && seq[i - len] == seq[n - 1 - len] && !is_break(seq[i - len]) {
            len += 1;
        }
        let e = longest.entry(seq[i + 1]).or_insert(0);
        *e = (*e).max(len);
    }
    longest
        .into_iter()
        .filter(|&(_, len)| len >= s.dry_allowed_length)
        .map(|(t, len)| (t, s.dry_multiplier * s.dry_base.powi((len - s.dry_allowed_length).min(40) as i32)))
        .collect()
}

/// Pick the next token: penalties, then greedy (temperature 0) or top-k / top-p / min-p sampling.
pub fn sample(logits: &[f32], s: &Sampling, seen: &std::collections::HashSet<u32>, history: &[u32], dry: &DryState, rng: &mut u64) -> u32 {
    // repeat/presence penalties touch only the tokens generated so far; DRY may also see the prompt tail
    let dry = dry_penalties(history, dry, s);
    let mut owned;
    let logits: &[f32] = if dry.is_empty() && (seen.is_empty() || (s.repeat_penalty == 1.0 && s.presence_penalty == 0.0)) {
        logits
    } else {
        owned = logits.to_vec();
        if s.repeat_penalty != 1.0 || s.presence_penalty != 0.0 {
            for &t in seen {
                let l = &mut owned[t as usize];
                if s.repeat_penalty != 1.0 {
                    *l = if *l > 0.0 { *l / s.repeat_penalty } else { *l * s.repeat_penalty };
                }
                *l -= s.presence_penalty;
            }
        }
        for (t, p) in dry {
            owned[t as usize] -= p;
        }
        &owned
    };
    let adj = |i: usize| logits[i];
    if s.temperature <= 0.0 {
        let mut best = (0usize, f32::NEG_INFINITY);
        for i in 0..logits.len() {
            let l = adj(i);
            if l > best.1 {
                best = (i, l);
            }
        }
        return best.0 as u32;
    }
    let k = if s.top_k == 0 { 256 } else { s.top_k.min(1024) };
    // top-k by partial selection
    let mut cand: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    let mut min_kept = f32::NEG_INFINITY;
    for i in 0..logits.len() {
        let l = adj(i);
        if cand.len() < k {
            cand.push((l, i as u32));
            if cand.len() == k {
                cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                min_kept = cand[k - 1].0;
            }
        } else if l > min_kept {
            let at = cand.partition_point(|c| c.0 >= l);
            cand.insert(at, (l, i as u32));
            cand.pop();
            min_kept = cand[k - 1].0;
        }
    }
    if cand.len() < k {
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    }
    let mx = cand[0].0;
    let mut probs: Vec<f32> = cand.iter().map(|c| ((c.0 - mx) / s.temperature).exp()).collect();
    let sum: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= sum);
    // min-p relative to the best, then top-p
    let mut n = probs.len();
    if s.min_p > 0.0 {
        let thr = probs[0] * s.min_p;
        n = probs.iter().take_while(|p| **p >= thr).count().max(1);
    }
    if s.top_p < 1.0 {
        let mut acc = 0.0;
        for (i, p) in probs.iter().take(n).enumerate() {
            acc += p;
            if acc >= s.top_p {
                n = i + 1;
                break;
            }
        }
    }
    let total: f32 = probs[..n].iter().sum();
    let r = (next_u64(rng) >> 11) as f64 / (1u64 << 53) as f64 * total as f64;
    let mut acc = 0.0f64;
    for i in 0..n {
        acc += probs[i] as f64;
        if r < acc {
            return cand[i].1;
        }
    }
    cand[n - 1].1
}

#[cfg(test)]
mod dry_tests {
    use super::*;

    fn s(allowed: usize) -> Sampling {
        Sampling { temperature: 0.2, top_k: 20, top_p: 0.8, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0, dry_multiplier: 0.8, dry_base: 1.75, dry_allowed_length: allowed, dry_range: 0, dry_breakers: Vec::new(), seed: 0 }
    }

    fn none() -> DryState {
        DryState::default()
    }

    #[test]
    fn prompt_tail_counts_when_in_range() {
        // the prompt ended with the line [5 6 7 8 9]; the answer starts it again: 5 6 7 8 -> 9
        let ctx = vec![1, 5, 6, 7, 8, 9, 2];
        let h = [5u32, 6, 7, 8];
        assert!(dry_penalties(&h, &none(), &s(2)).is_empty(), "answer alone has no repeat");
        let d = DryState { ctx, breaks: Default::default() };
        let p = dry_penalties(&h, &d, &s(2));
        assert!(p.iter().any(|&(t, x)| t == 9 && x > 0.8), "{p:?}");
    }

    #[test]
    fn breakers_cut_repeats() {
        // 9 is a breaker (a newline): "1 2 3 9 1 2 3" repeats only within the line, not across it
        let h = [4u32, 1, 2, 3, 9, 4, 1, 2, 3];
        let brk = DryState { ctx: vec![], breaks: Arc::new([9u32].into_iter().collect()) };
        let with = dry_penalties(&h, &brk, &s(2)).iter().find(|(t, _)| *t == 9).map(|x| x.1).unwrap();
        let without = dry_penalties(&h, &none(), &s(2)).iter().find(|(t, _)| *t == 9).map(|x| x.1).unwrap();
        assert!((with - without).abs() < 1e-6, "match ends before the breaker either way: {with} {without}");
        // the last token itself a breaker: nothing to extend
        assert!(dry_penalties(&[1, 9, 1, 9], &brk, &s(1)).is_empty());
        // a repeat spanning the breaker is cut at it
        let h2 = [1u32, 2, 9, 3, 4, 7, 1, 2, 9, 3, 4];
        let cut = dry_penalties(&h2, &brk, &s(2)).iter().find(|(t, _)| *t == 7).map(|x| x.1).unwrap();
        let full = dry_penalties(&h2, &none(), &s(2)).iter().find(|(t, _)| *t == 7).map(|x| x.1).unwrap();
        assert!(full > cut * 5.0, "{full} vs {cut}");
    }

    #[test]
    fn short_recurring_pieces_are_free() {
        // "A: x \n A: y \n A:" -> extending "A:" with the next token is a 2-token repeat
        let h = [1, 2, 10, 9, 1, 2, 11, 9, 1, 2];
        assert!(dry_penalties(&h, &none(), &s(4)).is_empty());
    }

    #[test]
    fn a_repeated_line_is_penalized_and_grows() {
        // the line [1 2 3 9] three times, then 1 2 3: the next 9 extends a 14-token repeat
        let line = [1u32, 2, 3, 9];
        let mut h: Vec<u32> = line.iter().cycle().take(15).copied().collect();
        let p = dry_penalties(&h, &none(), &s(8));
        let nine = p.iter().find(|(t, _)| *t == 9).map(|x| x.1).unwrap();
        assert!(nine > 0.8, "{nine}");
        h.extend_from_slice(&[9, 1, 2, 3]);
        let more = dry_penalties(&h, &none(), &s(8)).iter().find(|(t, _)| *t == 9).map(|x| x.1).unwrap();
        assert!(more > nine * 9.0, "penalty grows with the repeat: {nine} -> {more}");
    }

    #[test]
    fn off_by_default() {
        let mut x = s(2);
        x.dry_multiplier = 0.0;
        assert!(dry_penalties(&[1, 2, 1, 2, 1, 2], &none(), &x).is_empty());
    }
}
