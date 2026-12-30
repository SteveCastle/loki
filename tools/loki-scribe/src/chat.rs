//! The Qwen3.5/3.8 chat template (as shipped in the GGUF's `tokenizer.chat_template`) for one user turn:
//!
//!   [<|im_start|>system\n{reasoning instructions}\n\n{system}<|im_end|>\n]
//!   <|im_start|>user\n{<|vision_start|><|image_pad|>*N<|vision_end|> per image}{text}<|im_end|>\n
//!   <|im_start|>assistant\n<think>\n            (thinking on)
//!   <|im_start|>assistant\n<think>\n\n</think>\n\n   (thinking off)
//!
//! Plain text between special tokens is BPE-encoded as one piece, exactly as when the rendered template is tokenized.
//!
//! Qwen4 (`Style::Qwen4`) always opens with a system turn naming the effort, keeps a caller's system prompt as a
//! turn of its own, and closes an empty think block without newlines:
//!
//!   <|im_start|>system\nReasoning effort is set to {xhigh|high|low|off}.<|im_end|>\n
//!   [<|im_start|>system\n{system}<|im_end|>\n]
//!   <|im_start|>user\n{images}{text}<|im_end|>\n
//!   <|im_start|>assistant\n<think>          (+ </think> when off)
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use serde_json::Value;
mod tools;

/// Which chat template family the model was trained with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Gemma4,
    Qwen35,
    Qwen4,
}

/// How hard the model thinks before answering (the template's `reasoning_effort`), or no thinking at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Think {
    Off,
    Low,
    Medium,
    High,
    /// Qwen4's xhigh; the same as High for Qwen3.5 (whose high is already its xhigh)
    XHigh,
}

impl Think {
    pub fn parse(s: &str) -> Option<Think> {
        Some(match s.to_ascii_lowercase().as_str() {
            "off" | "none" | "no" | "false" => Think::Off,
            "low" => Think::Low,
            "medium" => Think::Medium,
            // the template's default effort when thinking is enabled
            "high" | "on" | "yes" | "true" => Think::High,
            "xhigh" => Think::XHigh,
            _ => return None,
        })
    }
    /// Qwen4's effort name (it has no medium: that is its default, high).
    fn qwen4_effort(self) -> &'static str {
        match self {
            Think::Off => "off",
            Think::Low => "low",
            Think::Medium | Think::High => "high",
            Think::XHigh => "xhigh",
        }
    }
    fn instructions(self) -> &'static str {
        match self {
            Think::High | Think::XHigh => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            Think::Low => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            _ => "",
        }
    }
}

/// One element of the prompt sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    Tok(u32),
    /// image `i` of the request: its vision embeddings go here
    Image(usize),
}

struct Builder<'a> {
    tok: &'a Tokenizer,
    out: Vec<Piece>,
    text: String,
}

impl Builder<'_> {
    fn text(&mut self, s: &str) {
        self.text.push_str(s);
    }
    fn flush(&mut self) {
        if !self.text.is_empty() {
            let t = std::mem::take(&mut self.text);
            self.out.extend(self.tok.encode(&t).into_iter().map(Piece::Tok));
        }
    }
    fn special(&mut self, s: &str) -> Result<()> {
        self.flush();
        self.out.push(Piece::Tok(self.tok.special(s)?));
        Ok(())
    }
}

/// Build the prompt for `n_images` images followed by `user`.
pub fn prompt(tok: &Tokenizer, style: Style, system: Option<&str>, n_images: usize, user: &str, think: Think) -> Result<Vec<Piece>> {
    let mut parts: Vec<_> = (0..n_images).map(Part::Image).collect();
    parts.push(Part::Text(user.trim()));
    conversation(tok, style, system, &[Turn { role: "user", parts }], think)
}

pub enum Part<'a> {
    Text(&'a str),
    Image(usize),
    Call { name: &'a str, args: Value },
    Response { name: &'a str, text: String },
}

pub struct Turn<'a> {
    pub role: &'a str,
    pub parts: Vec<Part<'a>>,
}

/// Chat history, with image placeholders in content order. Only the new assistant turn opens reasoning.
pub fn conversation(tok: &Tokenizer, style: Style, system: Option<&str>, turns: &[Turn<'_>], think: Think) -> Result<Vec<Piece>> {
    conversation_with_tools(tok, style, system, turns, think, &[])
}

pub fn conversation_with_tools(tok: &Tokenizer, style: Style, system: Option<&str>, turns: &[Turn<'_>], think: Think, tools: &[Value]) -> Result<Vec<Piece>> {
    let mut b = Builder { tok, out: Vec::new(), text: String::new() };
    if style == Style::Gemma4 {
        b.special("<bos>")?;
        let sys = system.unwrap_or_default().trim();
        if !sys.is_empty() || think != Think::Off || !tools.is_empty() {
            b.special("<|turn>")?;
            b.text("system\n");
            if think != Think::Off {
                b.special("<|think|>")?;
                b.text("\n");
            }
            b.text(sys);
            b.gemma_tools(tools)?;
            b.special("<turn|>")?;
            b.text("\n");
        }
        // Calls, responses and the assistant continuation share a single model turn.
        for (i, turn) in turns.iter().enumerate() {
            let continued = turn.role == "assistant" && i > 0 && turns[i-1].role == "tool";
            if turn.role != "tool" && !continued {
                b.special("<|turn>")?;
                b.text(if turn.role == "assistant" { "model" } else { turn.role });
                b.text("\n");
            }
            for part in &turn.parts {
                match part {
                    Part::Text(s) => b.text(s.trim()),
                    Part::Call { name, args } => b.gemma_call(name, args)?,
                    Part::Response { name, text } => b.gemma_response(name, text)?,
                    Part::Image(i) => {
                        b.text("\n\n");
                        b.special("<|image>")?;
                        b.out.push(Piece::Image(*i));
                        b.special("<image|>")?;
                        b.text("\n\n");
                    }
                }
            }
            let next = turns.get(i+1).map(|t| t.role);
            if next == Some("tool") || (turn.role == "tool" && next == Some("assistant")) { continue; }
            if turn.role == "tool" && next.is_none() {
                b.flush();
                return Ok(b.out);
            }
            b.special("<turn|>")?;
            b.text("\n");
        }
        b.special("<|turn>")?;
        b.text("model\n");
        if think == Think::Off {
            b.special("<|channel>")?;
            b.text("thought\n");
            b.special("<channel|>")?;
        }
        b.flush();
        return Ok(b.out);
    }
    if style == Style::Qwen4 {
        b.special("<|im_start|>")?;
        b.text("system\nReasoning effort is set to ");
        b.text(think.qwen4_effort());
        b.text(".");
        b.qwen_tools(tools)?;
        b.special("<|im_end|>")?;
        b.text("\n");
    }
    let instr = if style == Style::Qwen35 { think.instructions() } else { "" };
    let sys = system.unwrap_or_default().trim();
    if !sys.is_empty() || !instr.is_empty() || (style == Style::Qwen35 && !tools.is_empty()) {
        b.special("<|im_start|>")?;
        b.text("system\n");
        if style == Style::Qwen35 && !tools.is_empty() {
            b.qwen_tools(tools)?;
            if !sys.is_empty() || !instr.is_empty() { b.text("\n\n"); }
        }
        b.text(instr);
        if !instr.is_empty() && !sys.is_empty() {
            b.text("\n\n");
        }
        b.text(sys);
        b.special("<|im_end|>")?;
        b.text("\n");
    }
    for (i, turn) in turns.iter().enumerate() {
        let grouped = style == Style::Qwen35 && turn.role == "tool";
        if !grouped || i == 0 || turns[i-1].role != "tool" {
            b.special("<|im_start|>")?;
            b.text(if grouped { "user" } else { turn.role });
        }
        b.text("\n");
        for part in &turn.parts {
            match part {
                Part::Text(s) => b.text(s),
                Part::Call { name, args } => b.qwen_call(name, args)?,
                Part::Response { text, .. } => {
                    if grouped { b.special("<tool_response>")?; b.text("\n"); }
                    b.text(text);
                    b.text("\n");
                    if grouped { b.special("</tool_response>")?; }
                }
                Part::Image(i) => {
                    b.special("<|vision_start|>")?;
                    b.out.push(Piece::Image(*i));
                    b.special("<|vision_end|>")?;
                }
            }
        }
        if grouped && turns.get(i+1).is_some_and(|t| t.role == "tool") { continue; }
        b.special("<|im_end|>")?;
        b.text("\n");
    }
    b.special("<|im_start|>")?;
    b.text("assistant\n");
    b.special("<think>")?;
    if think == Think::Off {
        let gap = if style == Style::Qwen35 { "\n\n" } else { "" };
        b.text(gap);
        b.special("</think>")?;
        b.text(gap);
    } else if style == Style::Qwen35 {
        b.text("\n");
    }
    b.flush();
    Ok(b.out)
}

/// The prompt as text, images shown as `<|image_pad|>` x their token count (for --show-prompt).
pub fn render(tok: &Tokenizer, pieces: &[Piece], image_tokens: &[usize]) -> String {
    let mut s = String::new();
    let rev: std::collections::HashMap<u32, &str> = tok.specials.iter().map(|(k, v)| (*v, k.as_str())).collect();
    let mut run: Vec<u32> = Vec::new();
    let flush = |run: &mut Vec<u32>, s: &mut String| {
        s.push_str(&tok.decode(run));
        run.clear();
    };
    for p in pieces {
        match p {
            Piece::Tok(t) => {
                if let Some(name) = rev.get(t) {
                    flush(&mut run, &mut s);
                    s.push_str(name);
                } else {
                    run.push(*t);
                }
            }
            Piece::Image(i) => {
                flush(&mut run, &mut s);
                s.push_str(&format!("<|image_pad|>x{}", image_tokens.get(*i).copied().unwrap_or(0)));
            }
        }
    }
    flush(&mut run, &mut s);
    s
}
