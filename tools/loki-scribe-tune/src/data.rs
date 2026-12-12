//! Training data: chat JSONL (`{"messages": [system?, user, assistant]}` per line), tokenized with loki-scribe's own
//! chat template and tokenizer exactly as loki-scribe prompts at inference (Qwen4, thinking off), followed by the
//! reply, `<|im_end|>` and `\n`. The loss mask covers the reply and `<|im_end|>` (not the trailing newline). P2 checked
//! this token for token against Qwen's own tokenizer on all of train.jsonl.
use crate::st::Example;
use anyhow::{bail, ensure, Context, Result};
use loki_scribe::chat::{self, Piece, Style, Think};
use loki_scribe::tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};
use std::io::Read;

/// One conversation.
#[derive(Clone, Debug)]
pub struct Conv {
    pub system: Option<String>,
    pub user: String,
    pub reply: String,
}

/// Parse one JSONL line: optional system message, one user message, the assistant reply last.
pub fn parse_line(line: &str) -> Result<Conv> {
    let v: serde_json::Value = serde_json::from_str(line).context("not JSON")?;
    let msgs = v.get("messages").and_then(|m| m.as_array()).context("no \"messages\" array")?;
    let get = |role: &str| -> Vec<String> { msgs.iter().filter(|m| m["role"] == role).map(|m| m["content"].as_str().unwrap_or("").to_string()).collect() };
    let (sys, user, asst) = (get("system"), get("user"), get("assistant"));
    let others = msgs.len() - sys.len() - user.len() - asst.len();
    ensure!(others == 0, "messages with roles other than system / user / assistant");
    ensure!(sys.len() <= 1 && user.len() == 1 && asst.len() == 1, "want [system,] user, assistant (one turn); got {} system, {} user, {} assistant", sys.len(), user.len(), asst.len());
    ensure!(msgs.last().map(|m| m["role"] == "assistant").unwrap_or(false), "the assistant reply must come last");
    Ok(Conv { system: sys.into_iter().next(), user: user.into_iter().next().unwrap(), reply: asst.into_iter().next().unwrap() })
}

/// loki-scribe's prompt for the conversation (what loki-scribe sends at inference with `--system`) + reply +
/// `<|im_end|>` + `\n`; mask 1 on the reply and `<|im_end|>`.
pub fn render(tok: &Tokenizer, c: &Conv) -> Result<Example> {
    let pieces = chat::prompt(tok, Style::Qwen4, c.system.as_deref(), 0, &c.user, Think::Off)?;
    let mut ids: Vec<u32> = pieces
        .iter()
        .map(|p| match p {
            Piece::Tok(t) => Ok(*t),
            Piece::Image(_) => bail!("image in a text prompt"),
        })
        .collect::<Result<_>>()?;
    let np = ids.len();
    ids.extend(tok.encode(&c.reply));
    ids.push(tok.special("<|im_end|>")?);
    let nr = ids.len();
    ids.extend(tok.encode("\n"));
    let mask = (0..ids.len()).map(|i| (i >= np && i < nr) as u8).collect();
    Ok(Example { ids, mask })
}

/// The non-blank lines of the inputs (files, or `-` = stdin, at most once), in order, and per input its line count.
pub fn read_inputs(inputs: &[String]) -> Result<(Vec<String>, Vec<(String, usize)>)> {
    ensure!(inputs.iter().filter(|i| *i == "-").count() <= 1, "stdin (-) can be read only once");
    let mut lines = Vec::new();
    let mut per = Vec::new();
    for inp in inputs {
        let text = if inp == "-" {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).context("reading stdin")?;
            s
        } else {
            std::fs::read_to_string(inp).with_context(|| format!("reading {inp}"))?
        };
        let before = lines.len();
        lines.extend(text.lines().map(|l| l.trim_end_matches('\r')).filter(|l| !l.trim().is_empty()).map(str::to_string));
        per.push((inp.clone(), lines.len() - before));
    }
    Ok((lines, per))
}

/// A kept example: its line in the run's copy of the data, tokens and mask.
#[derive(Clone)]
pub struct Item {
    pub line: usize,
    pub ex: Example,
    pub trained: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Stats {
    pub min: usize,
    pub mean: f64,
    pub median: usize,
    pub p90: usize,
    pub p99: usize,
    pub max: usize,
    pub sum: u64,
}

impl Stats {
    pub fn of(v: &[usize]) -> Stats {
        if v.is_empty() {
            return Stats::default();
        }
        let mut s = v.to_vec();
        s.sort_unstable();
        let q = |f: f64| s[((s.len() - 1) as f64 * f).round() as usize];
        let sum: u64 = s.iter().map(|&x| x as u64).sum();
        Stats { min: s[0], mean: sum as f64 / s.len() as f64, median: q(0.5), p90: q(0.9), p99: q(0.99), max: *s.last().unwrap(), sum }
    }
}

/// What tokenizing a set gave.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SetInfo {
    /// the inputs as given and their line counts
    pub inputs: Vec<(String, usize)>,
    /// the run's copy of the lines (relative to the run folder)
    pub file: String,
    /// FNV-1a 64 of the copy (resume checks it)
    pub fnv64: String,
    pub lines: usize,
    pub kept: usize,
    /// over --max-tokens (dropped, never truncated)
    pub dropped_long: usize,
    /// the longest dropped example (tokens)
    pub longest_dropped: usize,
    /// lines of the dropped examples (first 50)
    pub dropped_lines: Vec<usize>,
    /// tokens per kept example
    pub tokens: Stats,
    /// trained (reply) tokens per kept example
    pub trained: Stats,
    /// the most common system prompt and how many examples carry it
    pub system_prompt: Option<String>,
    pub system_prompt_share: f64,
}

pub fn fnv64(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// Tokenize every line (on all cores); examples over `max_tokens` are dropped and counted. Malformed lines are an error.
pub fn tokenize(tok: &Tokenizer, lines: &[String], max_tokens: usize) -> Result<(Vec<Item>, SetInfo)> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 32);
    let chunk = lines.len().div_ceil(threads).max(1);
    let parts: Vec<Result<Vec<(Example, Option<String>)>>> = std::thread::scope(|s| {
        let hs: Vec<_> = lines
            .chunks(chunk)
            .enumerate()
            .map(|(ci, ls)| {
                s.spawn(move || {
                    ls.iter()
                        .enumerate()
                        .map(|(i, l)| {
                            let n = ci * chunk + i + 1;
                            let c = parse_line(l).with_context(|| format!("line {n}"))?;
                            Ok((render(tok, &c).with_context(|| format!("line {n}"))?, c.system))
                        })
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("tokenizer thread panicked")))).collect()
    });
    let mut items = Vec::new();
    let mut info = SetInfo { lines: lines.len(), ..Default::default() };
    let mut systems: std::collections::HashMap<String, usize> = Default::default();
    let mut li = 0usize;
    for p in parts {
        for (ex, sys) in p? {
            let t = ex.ids.len();
            if t > max_tokens {
                info.dropped_long += 1;
                info.longest_dropped = info.longest_dropped.max(t);
                if info.dropped_lines.len() < 50 {
                    info.dropped_lines.push(li + 1);
                }
            } else {
                let trained = crate::step::trained_tokens(&ex);
                *systems.entry(sys.unwrap_or_default()).or_default() += 1;
                items.push(Item { line: li, ex, trained });
            }
            li += 1;
        }
    }
    info.kept = items.len();
    info.tokens = Stats::of(&items.iter().map(|i| i.ex.ids.len()).collect::<Vec<_>>());
    info.trained = Stats::of(&items.iter().map(|i| i.trained).collect::<Vec<_>>());
    if let Some((s, n)) = systems.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))) {
        info.system_prompt_share = n as f64 / items.len().max(1) as f64;
        info.system_prompt = Some(s).filter(|s| !s.is_empty());
    }
    Ok((items, info))
}

/// The conversation of a kept example (previews).
pub fn conv_of(lines: &[String], it: &Item) -> Result<Conv> {
    parse_line(&lines[it.line])
}
