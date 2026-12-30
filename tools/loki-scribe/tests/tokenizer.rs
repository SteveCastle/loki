//! The tokenizer against llama.cpp's reference cases for the qwen35 vocabulary (GPU-free): a vocab-only GGUF and the
//! inputs / expected ids its own tokenizer test uses, fetched once into cargo's test tmpdir.
use loki_scribe::gguf::Gguf;
use loki_scribe::tokenizer::Tokenizer;
use std::path::{Path, PathBuf};

const BASE: &str = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/models/ggml-vocab-qwen35.gguf";

static FETCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn fetch(suffix: &str) -> PathBuf {
    let _one_at_a_time = FETCH.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vocab");
    std::fs::create_dir_all(&dir).unwrap();
    let dest = dir.join(format!("ggml-vocab-qwen35.gguf{suffix}"));
    if !dest.exists() {
        let resp = ureq::get(&format!("{BASE}{suffix}")).call().unwrap_or_else(|e| panic!("fetching the vocab fixture{suffix}: {e}"));
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut resp.into_reader(), &mut bytes).unwrap();
        std::fs::write(&dest, bytes).unwrap();
    }
    dest
}

#[test]
#[ignore = "requires a local 31B Gembrain GGUF, no GPU needed"]
fn gemma4_reference_tokens_and_chat_template() {
    use loki_scribe::chat::{prompt, render, Style, Think};
    let path = loki_scribe::models::resolve_model(Some("gembrain")).unwrap();
    let g = Gguf::open(&path).unwrap();
    let cfg = loki_scribe::gemma4::Config::read(&g).unwrap();
    assert_eq!(cfg.n_layer, 60);
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let text = "naïve café — 日本語 🦙\n\n  tabs\tand spaces  ";
    let ids = tok.encode(text);
    assert_eq!(ids, [1789, 238527, 560, 33443, 2192, 33375, 238582, 236743, 478, 397, 404, 391, 108, 138, 39218, 255968, 624, 9952, 138]);
    assert_eq!(tok.decode(&ids), text);
    let pieces = prompt(&tok, Style::Gemma4, None, 0, "hi", Think::Off).unwrap();
    assert_eq!(render(&tok, &pieces, &[]), "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");

    use loki_scribe::chat::{conversation_with_tools, Part, Turn};
    use serde_json::json;
    let tools = [json!({"type":"function","function":{"name":"find","description":"Find",
        "parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}})];
    let turns = [
        Turn { role: "user", parts: vec![Part::Text("hi")] },
        Turn { role: "assistant", parts: vec![Part::Call { name: "find", args: json!({"q":"book"}) }] },
        Turn { role: "tool", parts: vec![Part::Response { name: "find", text: "found".into() }] },
    ];
    let pieces = conversation_with_tools(&tok, Style::Gemma4, None, &turns, Think::Off, &tools).unwrap();
    assert_eq!(render(&tok, &pieces, &[]), concat!(
        "<bos><|turn>system\n<|tool>declaration:find{description:<|\"|>Find<|\"|>,parameters:{",
        "properties:{q:{type:<|\"|>STRING<|\"|>}},required:[<|\"|>q<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n",
        "<|turn>user\nhi<turn|>\n<|turn>model\n<|tool_call>call:find{q:<|\"|>book<|\"|>}<tool_call|>",
        "<|tool_response>response:find{value:<|\"|>found<|\"|>}<tool_response|>"
    ));
}

#[test]
fn matches_llama_cpp_reference() {
    let g = Gguf::open(&fetch("")).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let inp = std::fs::read_to_string(fetch(".inp")).unwrap();
    let out = std::fs::read_to_string(fetch(".out")).unwrap();
    let cases: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
    let want: Vec<&str> = out.lines().collect();
    assert!(want.len() >= 40, "fixture has {} cases", want.len());
    let mut bad = Vec::new();
    for (i, w) in want.iter().enumerate() {
        let got = tok.encode(cases[i]).iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" ");
        if got.trim() != w.trim() {
            bad.push(format!("case {i} {:?}\n  got  {got}\n  want {w}", cases[i]));
        }
    }
    assert!(bad.is_empty(), "{} of {} cases differ:\n{}", bad.len(), want.len(), bad.join("\n"));
}

#[test]
fn decode_round_trips() {
    let g = Gguf::open(&fetch("")).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for s in ["Hello, world!", "naïve café — 日本語 🦙\n\n  tabs\tand spaces  ", "MEN WALK ON MOON"] {
        assert_eq!(tok.decode(&tok.encode(s)), s);
    }
}

#[test]
fn chat_templates_keep_history_image_order_and_legacy_spacing() {
    use loki_scribe::chat::{conversation, prompt, render, Part, Style, Think, Turn};
    let g = Gguf::open(&fetch("")).unwrap();
    let mut tok = Tokenizer::from_gguf(&g).unwrap();
    // The vocabulary-only fixture omits some model-specific control tokens.
    for (i, name) in ["<|vision_start|>", "<|vision_end|>", "<think>", "</think>"].iter().enumerate() {
        tok.specials.entry(name.to_string()).or_insert(u32::MAX - i as u32);
    }
    let turns = [
        Turn { role: "user", parts: vec![Part::Text("before"), Part::Image(0), Part::Text("after")] },
        Turn { role: "assistant", parts: vec![Part::Text("first answer")] },
        Turn { role: "user", parts: vec![Part::Text("again")] },
    ];
    let pieces = conversation(&tok, Style::Qwen35, Some("system"), &turns, Think::Medium).unwrap();
    assert_eq!(render(&tok, &pieces, &[32]), concat!(
        "<|im_start|>system\nsystem<|im_end|>\n",
        "<|im_start|>user\nbefore<|vision_start|><|image_pad|>x32<|vision_end|>after<|im_end|>\n",
        "<|im_start|>assistant\nfirst answer<|im_end|>\n",
        "<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n<think>\n"
    ));
    let one = |style| render(&tok, &prompt(&tok, style, Some(" sys "), 0, " hi ", Think::Off).unwrap(), &[]);
    let common = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>";
    assert_eq!(one(Style::Qwen35), format!("{common}\n\n</think>\n\n"));
    assert_eq!(one(Style::Qwen4), format!("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n{common}</think>"));
}
