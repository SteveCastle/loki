use super::{error, json_response, timestamp};
use anyhow::{ensure, Result};
use loki_scribe::{chat::Think, engine::Generation};
use serde_json::{json, Value};
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use tiny_http::Request;

static SEQUENCE: AtomicU64 = AtomicU64::new(1);

/// Hold back only the bytes that could still complete a stop or UTF-8 character.
#[derive(Default)]
struct Pending(Vec<u8>);

impl Pending {
    fn push(&mut self, bytes: &[u8], stops: &[String]) -> (String, bool) {
        self.0.extend_from_slice(bytes);
        let mut end = self.0.len();
        let mut stopped = false;
        for stop in stops {
            let pattern = stop.as_bytes();
            if let Some(i) = self.0.windows(pattern.len()).position(|s| s == pattern) {
                end = if stopped { end.min(i) } else { i };
                stopped = true;
            } else if !stopped {
                let max = self.0.len().min(pattern.len() - 1);
                let hold = (1..=max).rev().find(|&n| self.0.ends_with(&pattern[..n])).unwrap_or(0);
                end = end.min(self.0.len() - hold);
            }
        }
        if !stopped {
            if let Some(last) = self.0[..end].utf8_chunks().last() {
                if std::str::from_utf8(last.invalid()).is_err_and(|e| e.error_len().is_none()) {
                    end -= last.invalid().len();
                }
            }
        }
        let text = String::from_utf8_lossy(&self.0[..end]).into_owned();
        self.0.drain(..end);
        (text, stopped)
    }

    fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.0)).into_owned()
    }
}

struct Reply<'a> {
    chat: bool,
    model: &'a str,
    id: String,
    created: u64,
    stream: Option<Box<dyn Write + Send>>,
    answer: String,
    reasoning: String,
    calls: Vec<Value>,
}

impl Reply<'_> {
    fn body(&self, choices: Value) -> Value {
        let object = match (self.chat, self.stream.is_some()) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            (false, _) => "text_completion",
        };
        json!({"id":self.id,"object":object,"created":self.created,"model":self.model,"choices":choices})
    }

    // tiny_http's reader-based responses buffer small writes. Frame and flush
    // each event explicitly so even a one-token delta reaches the client now.
    fn event(&mut self, data: &str) -> io::Result<()> {
        let out = self.stream.as_mut().unwrap();
        let frame = format!("data: {data}\n\n");
        write!(out, "{:x}\r\n{frame}\r\n", frame.len())?;
        out.flush()
    }

    fn chunk(&mut self, delta: Value, finish: Option<&str>) -> io::Result<()> {
        let mut choice = json!({"index":0,"finish_reason":finish});
        if self.chat {
            choice["delta"] = delta;
        } else {
            choice["text"] = json!(delta["content"].as_str().unwrap_or_default());
            choice["logprobs"] = Value::Null;
        }
        self.event(&self.body(json!([choice])).to_string())
    }

    fn text(&mut self, reasoning: bool, text: String) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if self.stream.is_some() {
            self.chunk(if reasoning { json!({"reasoning_content":text}) } else { json!({"content":text}) }, None)
        } else {
            if reasoning {
                self.reasoning.push_str(&text);
            } else {
                self.answer.push_str(&text);
            }
            Ok(())
        }
    }

    fn generate(&mut self, gen: &mut Generation<'_>, stops: &[String], options: &super::request::Request) -> Result<&'static str> {
        let mut pending = Pending::default();
        let gemma = gen.tokenizer().specials.contains_key("<|channel>");
        let mut reasoning = !gemma && gen.think() != Think::Off;
        let think_end = gen.tokenizer().special(if gemma { "<channel|>" } else { "</think>" })?;
        let think_start = gen.tokenizer().special(if gemma { "<|channel>" } else { "<think>" }).ok();
        let mut channel_header = false;
        let tools = options.tools.as_deref().unwrap_or_default();
        let (open, close) = if gemma { ("<|tool_call>", "<tool_call|>") } else { ("<tool_call>", "</tool_call>") };
        let start = gen.tokenizer().special(open).ok();
        let end = gen.tokenizer().special(close).ok();
        let mut call: Option<Vec<u8>> = None;
        while let Some(id) = gen.next_token()? {
            if let Some(buf) = &mut call {
                if Some(id) == end {
                    let key = format!("call_{}_{}", self.id, self.calls.len());
                    self.calls.push(super::tools::parse(std::str::from_utf8(buf)?, tools, &key)?);
                    call = None;
                    if options.parallel_tool_calls == Some(false) {
                        break;
                    }
                } else {
                    ensure!(Some(id) != start, "nested tool call");
                    buf.extend_from_slice(gen.tokenizer().token_bytes(id));
                }
                continue;
            }
            if !tools.is_empty() && !reasoning && Some(id) == start {
                self.text(false, pending.finish())?;
                call = Some(Vec::new());
                continue;
            }
            if self.chat && (id == think_end || Some(id) == think_start) {
                self.text(reasoning, pending.finish())?;
                reasoning = Some(id) == think_start;
                channel_header = gemma && reasoning;
                continue;
            }
            let mut bytes = gen.tokenizer().token_bytes(id);
            if channel_header {
                let Some(nl) = bytes.iter().position(|&b| b == b'\n') else { continue };
                bytes = &bytes[nl + 1..];
                channel_header = false;
            }
            let (text, stop) = pending.push(bytes, stops);
            self.text(reasoning, text)?;
            if stop {
                return Ok(if self.calls.is_empty() { "stop" } else { "tool_calls" });
            }
        }
        self.text(reasoning, pending.finish())?;
        if call.is_some() {
            ensure!(!gen.stopped(), "model returned an incomplete function call");
            self.calls.clear();
            return Ok("length");
        }
        if !self.calls.is_empty() {
            return Ok("tool_calls");
        }
        ensure!(!options.required() || !gen.stopped(), "model did not generate the required function call");
        Ok(if gen.stopped() { "stop" } else { "length" })
    }
}

pub(super) fn respond(
    req: Request,
    model: &str,
    chat: bool,
    options: &super::request::Request,
    mut gen: Generation<'_>,
    stops: &[String],
) -> io::Result<()> {
    let prefix = if chat { "chatcmpl" } else { "cmpl" };
    let created = timestamp();
    let id = format!("{prefix}-{created}-{}", SEQUENCE.fetch_add(1, Ordering::Relaxed));
    let mut reply = Reply { chat, model, id, created, stream: None, answer: String::new(), reasoning: String::new(), calls: Vec::new() };
    let request = if options.stream {
        let mut writer = req.into_writer();
        writer.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nX-Accel-Buffering: no\r\n\r\n")?;
        reply.stream = Some(writer);
        if chat {
            reply.chunk(json!({"role":"assistant","content":""}), None)?;
        }
        None
    } else {
        Some(req)
    };
    let result = reply.generate(&mut gen, stops, options);
    let (prompt, tokens) = gen.usage();
    if result.is_ok() {
        gen.cache_prefix();
    }
    let usage = json!({"prompt_tokens":prompt,"completion_tokens":tokens,"total_tokens":prompt+tokens});
    if let Some(req) = request {
        let finish = match result {
            Ok(f) => f,
            Err(e) => return json_response(req, 500, error(500, &format!("{e:#}"))),
        };
        let mut choice = json!({"index":0,"finish_reason":finish});
        if chat {
            choice["message"] = json!({"role":"assistant","content":reply.answer});
            if !reply.calls.is_empty() {
                if reply.answer.is_empty() {
                    choice["message"]["content"] = Value::Null;
                }
                choice["message"]["tool_calls"] = Value::Array(std::mem::take(&mut reply.calls));
            }
            if !reply.reasoning.is_empty() {
                choice["message"]["reasoning_content"] = json!(reply.reasoning);
            }
        } else {
            choice["text"] = json!(reply.answer);
            choice["logprobs"] = Value::Null;
        }
        let mut body = reply.body(json!([choice]));
        body["usage"] = usage;
        return json_response(req, 200, body);
    }
    match result {
        Ok(finish) => {
            // Publish only completed, validated calls. Never execute a partial edit
            // when a parallel response ran out of tokens inside its last call.
            for (index, mut call) in std::mem::take(&mut reply.calls).into_iter().enumerate() {
                call["index"] = json!(index);
                reply.chunk(json!({"tool_calls":[call]}), None)?;
            }
            reply.chunk(json!({}), Some(finish))?;
            if options.stream_options.include_usage {
                let mut body = reply.body(json!([]));
                body["usage"] = usage;
                reply.event(&body.to_string())?;
            }
        }
        Err(e) => reply.event(&error(500, &format!("{e:#}")).to_string())?,
    }
    reply.event("[DONE]")?;
    let writer = reply.stream.as_mut().unwrap();
    writer.write_all(b"0\r\n\r\n")?;
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_utf8_and_stop_across_tokens() {
        let mut buf = Pending::default();
        let stops = ["🛑".to_string(), "END".to_string()];
        let mut answer = String::new();
        for &b in " café 🦀🛑ignored".as_bytes() {
            let (text, done) = buf.push(&[b], &stops);
            answer.push_str(&text);
            if done {
                assert_eq!(answer, " café 🦀");
                return;
            }
        }
        panic!("missed stop");
    }

    #[test]
    fn partial_match_is_released_and_earliest_complete_stop_wins() {
        let mut buf = Pending::default();
        let stops = ["STOP".into(), "END".into()];
        assert_eq!(buf.push(b"hello ST", &stops), ("hello ".into(), false));
        assert_eq!(buf.push(b"art E", &stops), ("STart ".into(), false));
        assert_eq!(buf.push(b"ND STOP extra", &stops), (String::new(), true));
        let mut buf = Pending::default();
        assert_eq!(buf.push(b"ST", &stops), (String::new(), false));
        assert_eq!(buf.finish(), "ST");
    }

    #[test]
    fn invalid_bytes_do_not_block_later_text() {
        let mut buf = Pending::default();
        assert_eq!(buf.push(b"\xffA\xe2", &[]), ("�A".to_string(), false));
        assert_eq!(buf.push(b"\x82\xac", &[]), ("€".to_string(), false));
    }
}
