use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use loki_scribe::{
    chat::{self, Part, Piece, Style, Think, Turn},
    engine::{Engine, Params},
    vision::{self, Prepared},
};
use serde::Deserialize;
use serde_json::Value;
use std::io::Cursor;

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Deserialize)]
struct ImageUrl {
    url: String,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    content: Option<Content>,
    tool_calls: Option<Vec<HistoryCall>>,
    tool_call_id: Option<String>,
}

#[derive(Deserialize)]
struct HistoryCall {
    id: String,
    function: HistoryFunction,
}

#[derive(Deserialize)]
struct HistoryFunction {
    name: String,
    arguments: Value,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize, Default)]
pub(super) struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct Request {
    model: Option<String>,
    messages: Vec<Message>,
    prompt: Option<String>,
    n: Option<usize>,
    pub tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub stream: bool,
    pub stream_options: StreamOptions,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<i64>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<i64>,
    reasoning_effort: Option<String>,
    stop: Option<Stop>,
}

pub(super) struct Input {
    pub params: Params,
    pub pieces: Vec<Piece>,
    pub images: Vec<Prepared>,
    pub stops: Vec<String>,
}

impl Request {
    pub fn required(&self) -> bool {
        self.tool_choice.as_ref().is_some_and(|v| v == "required" || v.is_object())
    }

    fn select_tools(&mut self, chat: bool) -> Result<()> {
        let required = self.required();
        let tools = self.tools.get_or_insert_with(Vec::new);
        ensure!(chat || tools.is_empty(), "tools require chat completions");
        let mut names = std::collections::HashSet::new();
        for t in tools.iter() {
            let f = &t["function"];
            let name = f["name"].as_str().context("missing tool function name")?;
            ensure!(t["type"] == "function" && super::tools::valid_name(name), "invalid function tool");
            ensure!(names.insert(name), "duplicate function name");
            ensure!(f["parameters"].is_null() || f["parameters"].is_object(), "expected function parameter schema");
        }
        if let Some(choice) = &self.tool_choice {
            if choice == "none" {
                tools.clear();
            } else if choice["type"] == "function" {
                tools.retain(|t| t["function"]["name"] == choice["function"]["name"]);
            } else {
                ensure!(choice == "auto" || choice == "required", "invalid tool_choice");
            }
        }
        ensure!(!required || !tools.is_empty(), "tool_choice requires a matching function");
        Ok(())
    }

    fn params(&self, defaults: &Params, chat: bool) -> Result<Params> {
        let mut p = defaults.clone();
        if let Some(n) = self.max_tokens {
            ensure!(n > 0 || n == -1, "max_tokens must be positive or -1");
            p.max_tokens = if n == -1 { usize::MAX } else { n as usize };
        }
        if !chat {
            // Raw continuations have no template or implicit opening think tag.
            p.think = Think::Off;
        } else if let Some(effort) = &self.reasoning_effort {
            p.think = Think::parse(effort).context("invalid reasoning_effort")?;
        }
        let s = &mut p.sampling;
        s.temperature = self.temperature.unwrap_or(s.temperature);
        s.top_k = self.top_k.unwrap_or(s.top_k);
        s.top_p = self.top_p.unwrap_or(s.top_p);
        s.min_p = self.min_p.unwrap_or(s.min_p);
        s.presence_penalty = self.presence_penalty.unwrap_or(s.presence_penalty);
        s.repeat_penalty = self.repeat_penalty.unwrap_or(s.repeat_penalty);
        if let Some(seed) = self.seed {
            s.seed = seed as u64;
        }
        ensure!(s.temperature >= 0.0 && s.temperature.is_finite(), "invalid temperature");
        ensure!((0.0..=1.0).contains(&s.top_p) && (0.0..=1.0).contains(&s.min_p), "top_p and min_p must be in [0, 1]");
        ensure!(s.repeat_penalty > 0.0 && s.repeat_penalty.is_finite(), "invalid repeat_penalty");
        Ok(p)
    }

    pub fn prepare(&mut self, eng: &Engine, model: &str, defaults: &Params, system: Option<&str>, chat: bool) -> Result<Input> {
        ensure!(self.model.as_deref().is_none_or(|m| m == model || m.is_empty()), "loaded model is {model}");
        ensure!(self.n.unwrap_or(1) == 1, "only n=1 is supported");
        self.select_tools(chat)?;
        let stops = match self.stop.take() {
            Some(Stop::One(s)) => vec![s],
            Some(Stop::Many(v)) => v,
            None => vec![],
        };
        ensure!(
            stops.len() <= 64 && stops.iter().all(|s| (1..=256).contains(&s.len())),
            "expected up to 64 nonempty stops of at most 256 bytes each"
        );
        let mut params = self.params(defaults, chat)?;
        let mut images = Vec::new();
        let mut rows = 0;
        let ctx = eng.model.max_ctx();
        let pieces = if chat {
            let mut turns = Vec::new();
            let mut systems = Vec::new();
            let mut outstanding = std::collections::HashMap::new();
            let mut result_start = 0;
            for msg in &self.messages {
                let role = msg.role.as_str();
                ensure!(outstanding.is_empty() || role == "tool", "missing result for assistant tool call");
                let mut parts = Vec::new();
                match &msg.content {
                    None => ensure!(msg.tool_calls.as_ref().is_some_and(|c| !c.is_empty()), "missing message content"),
                    Some(Content::Text(text)) => parts.push(Part::Text(text)),
                    Some(Content::Parts(content)) => {
                        for part in content {
                            match part {
                                ContentPart::Text { text } => parts.push(Part::Text(text)),
                                ContentPart::ImageUrl { image_url } => {
                                    ensure!(role == "user", "images require a user message");
                                    ensure!(eng.vision.is_some(), "this model has no vision projector (mmproj)");
                                    let image = decode_image(&image_url.url, &params, eng.model.style())?;
                                    rows += image.tokens();
                                    ensure!(rows < ctx, "images exceed the context of {ctx} tokens");
                                    parts.push(Part::Image(images.len()));
                                    images.push(image);
                                }
                            }
                        }
                    }
                }
                if let Some(calls) = msg.tool_calls.as_ref().filter(|c| !c.is_empty()) {
                    ensure!(role == "assistant", "tool_calls require assistant role");
                    result_start = turns.len() + 1;
                    for (index, call) in calls.iter().enumerate() {
                        let name = call.function.name.as_str();
                        ensure!(super::tools::valid_name(name) && !call.id.is_empty(), "invalid tool call");
                        ensure!(outstanding.insert(call.id.as_str(), (name, index)).is_none(), "duplicate tool call id");
                        let args = match &call.function.arguments {
                            Value::String(s) if s.trim().is_empty() => serde_json::json!({}),
                            Value::String(s) => serde_json::from_str(s).context("invalid tool call arguments")?,
                            v => v.clone(),
                        };
                        ensure!(args.is_object(), "tool call arguments must be an object");
                        parts.push(Part::Call { name, args });
                    }
                }
                match role {
                    "tool" => {
                        let id = msg.tool_call_id.as_deref().context("missing tool_call_id")?;
                        let (name, index) = outstanding.remove(id).context("unmatched tool_call_id")?;
                        let text = parts
                            .into_iter()
                            .filter_map(|p| match p {
                                Part::Text(s) => Some(s),
                                _ => None,
                            })
                            .collect();
                        // Qwen pairs parallel results by position. Restore the caller's order.
                        let before = outstanding.values().filter(|(_, i)| *i < index).count();
                        turns.insert(result_start + index - before, Turn { role, parts: vec![Part::Response { name, text }] });
                    }
                    "system" | "developer" if turns.is_empty() => {
                        let mut text = String::new();
                        for part in parts {
                            if let Part::Text(s) = part {
                                text.push_str(s);
                            }
                        }
                        systems.push(text);
                    }
                    "user" | "assistant" | "system" => turns.push(Turn { role, parts }),
                    _ => bail!("unsupported message role {role}"),
                }
            }
            ensure!(!turns.is_empty(), "messages must contain a conversation");
            ensure!(outstanding.is_empty(), "missing result for assistant tool call");
            let style = eng.model.style();
            if systems.is_empty() {
                systems.extend(system.map(str::to_owned));
            }
            if self.required() {
                systems.push("You must call one of the provided functions in this response.".into());
            }
            if self.parallel_tool_calls == Some(false) {
                systems.push("Call at most one function at a time.".into());
            }
            let tools = self.tools.as_deref().unwrap_or_default();
            chat::conversation_with_tools(&eng.tok, style, Some(&systems.join("\n\n")), &turns, params.think, tools)?
        } else {
            let prompt = self.prompt.as_deref().filter(|p| !p.is_empty()).context("expected a nonempty string prompt")?;
            let mut raw = Vec::new();
            if eng.model.style() == Style::Gemma4 {
                raw.push(Piece::Tok(eng.tok.special("<bos>")?));
            }
            raw.extend(eng.tok.encode(prompt).into_iter().map(Piece::Tok));
            raw
        };
        rows += pieces.len() - images.len();
        // The engine reserves one extra cell. Fit the output budget to the
        // remaining context, including ModelPad's unlimited (-1) setting.
        ensure!(rows + 1 < ctx, "prompt of {rows} tokens leaves no room in the context of {ctx}");
        params.max_tokens = params.max_tokens.min(ctx - rows - 1);
        Ok(Input { params, pieces, images, stops })
    }
}

fn decode_image(url: &str, params: &Params, style: Style) -> Result<Prepared> {
    let (header, data) = url
        .split_once(',')
        .filter(|(h, _)| h.starts_with("data:image/") && h.ends_with(";base64"))
        .context("image_url must be a base64 image data URL")?;
    let bytes = STANDARD.decode(data).context("invalid base64 image")?;
    let mut reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let img = reader.decode().with_context(|| format!("invalid {header} image"))?;
    ensure!(img.width() > 0 && img.height() > 0, "empty image");
    Ok(vision::prepare_for(&img, params.min_image_tokens, params.max_image_tokens, style))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{params, Cli};
    use clap::Parser;
    use serde_json::json;

    #[test]
    fn server_is_opt_in() {
        for args in [&["-p", "hi"][..], &["--batch", "-", "--json"], &["--worker"], &["photo.jpg"]] {
            assert!(!Cli::try_parse_from(std::iter::once("scribe").chain(args.iter().copied())).unwrap().serve);
        }
        let cli = Cli::try_parse_from(["scribe", "--serve"]).unwrap();
        assert_eq!(cli.ctx, 32768);
        assert_eq!(Cli::try_parse_from(["scribe", "-p", "hi"]).unwrap().ctx, 16384);
        assert_eq!(Cli::try_parse_from(["scribe", "--serve", "--ctx", "8192"]).unwrap().ctx, 8192);
        assert!(cli.host.is_loopback());
        assert!(Cli::try_parse_from(["scribe", "--serve", "--worker"]).is_err());
        assert!(Cli::try_parse_from(["scribe", "--serve", "--batch", "-"]).is_err());
    }

    #[test]
    fn modelpad_sampling_and_content() {
        let defaults = params(&Cli::parse_from(["scribe", "--serve", "--max-tokens", "32"])).unwrap();
        let r: Request = serde_json::from_value(json!({
            "messages":[{"role":"system","content":"system"},{"role":"user","content":[
                {"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}],
            "stream":true, "stop":["END"], "reasoning_effort":"low", "temperature":0, "top_k":5,
            "top_p":0.6, "min_p":0.05, "repeat_penalty":1.12, "seed":42
        }))
        .unwrap();
        let p = r.params(&defaults, true).unwrap();
        assert_eq!(p.max_tokens, 32);
        assert_eq!(p.think, Think::Low);
        assert_eq!(r.params(&defaults, false).unwrap().think, Think::Off);
        let s = p.sampling;
        assert_eq!((s.temperature, s.top_k, s.top_p, s.min_p, s.repeat_penalty, s.seed), (0., 5, 0.6, 0.05, 1.12, 42));
        assert!(decode_image("file:///private.png", &defaults, Style::Qwen35).is_err());
        assert!(decode_image("https://example.com/a.jpg", &defaults, Style::Qwen35).is_err());
        let mut png = Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(2, 2).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let data = format!("data:image/png;base64,{}", STANDARD.encode(png.into_inner()));
        assert!(decode_image(&data, &defaults, Style::Qwen35).unwrap().tokens() > 0);
    }
}
