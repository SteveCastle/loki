//! Exercise a running Scribe instance without requiring a GPU for normal CI.
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::time::Duration;

#[test]
#[ignore = "start loki-scribe --serve and set LOKI_SCRIBE_TEST_URL to its base URL"]
fn openai_stream_and_completion() -> anyhow::Result<()> {
    let base = std::env::var("LOKI_SCRIBE_TEST_URL")?;
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(90)).build();
    let request = |method, path: &str| {
        let r = agent.request(method, &format!("{base}{path}"));
        match std::env::var("LOKI_SCRIBE_API_KEY") {
            Ok(key) if !key.is_empty() => r.set("Authorization", &format!("Bearer {key}")),
            _ => r,
        }
    };
    let models: Value = serde_json::from_str(&request("GET", "/v1/models").call()?.into_string()?)?;
    let model = &models["data"][0]["id"];
    assert!(model.is_string());
    assert!(models["data"][0]["meta"]["n_ctx"].as_u64().unwrap() > 0);
    let post = |path, body: Value| request("POST", path).set("Content-Type", "application/json").send_string(&body.to_string());
    let chat = json!({
        "model":model, "messages":[{"role":"user","content":"Count from one to ten."}],
        "temperature":0, "reasoning_effort":"none", "max_tokens":16,
        "stream":true, "stream_options":{"include_usage":true}
    });
    let response = post("/v1/chat/completions", chat)?;
    assert_eq!(response.header("Content-Type"), Some("text/event-stream"));
    let (mut content, mut finish, mut usage, mut done) = (String::new(), false, false, false);
    for line in BufReader::new(response.into_reader()).lines() {
        let line = line?;
        if line.is_empty() {
            continue;
        }
        assert!(!done);
        let data = line.strip_prefix("data: ").unwrap();
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let chunk: Value = serde_json::from_str(data)?;
        assert_eq!(chunk["object"], "chat.completion.chunk");
        if chunk["choices"] == json!([]) {
            assert!(finish);
            assert!(chunk["usage"]["completion_tokens"].as_u64().unwrap() > 0);
            usage = true;
        } else {
            assert!(!finish);
            let c = &chunk["choices"][0];
            content.push_str(c["delta"]["content"].as_str().unwrap_or_default());
            finish = c["finish_reason"].is_string();
        }
    }
    assert!(done && finish && usage && !content.is_empty());

    let body = json!({"model":model,"prompt":"1, 2, 3,","temperature":0,"max_tokens":4});
    let raw: Value = serde_json::from_str(&post("/v1/completions", body)?.into_string()?)?;
    assert_eq!(raw["object"], "text_completion");
    assert!(raw["choices"][0]["text"].is_string());
    assert!(raw["choices"][0]["finish_reason"].is_string());
    Ok(())
}

#[test]
#[ignore = "requires a tool-capable model at LOKI_SCRIBE_TEST_URL"]
fn openai_function_call_and_result() -> anyhow::Result<()> {
    let url = format!("{}/v1/chat/completions", std::env::var("LOKI_SCRIBE_TEST_URL")?);
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(90)).build();
    let post = |body: &Value| {
        let mut req = agent.post(&url).set("Content-Type", "application/json");
        if let Ok(key) = std::env::var("LOKI_SCRIBE_API_KEY") {
            if !key.is_empty() {
                req = req.set("Authorization", &format!("Bearer {key}"));
            }
        }
        req.send_string(&body.to_string())
    };
    let mut body = json!({
        "messages":[{"role":"user","content":"Call lookup with key orchid. Return only the code from the result."}],
        "tools":[{"type":"function","function":{"name":"lookup","description":"Find a code by key",
            "parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}}],
        "temperature":0, "reasoning_effort":"none", "max_tokens":100, "stream":true
    });
    let stream = post(&body)?.into_string()?;
    let deltas: Vec<Value> = stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    assert_eq!(deltas.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
    let streamed = deltas.iter().find_map(|d| d["choices"][0]["delta"]["tool_calls"].get(0)).unwrap();
    assert_eq!(streamed["index"], 0);
    assert_eq!(streamed["function"]["name"], "lookup");
    assert!(!stream.contains("<|tool_call>"));
    body["stream"] = json!(false);
    let response: Value = serde_json::from_str(&post(&body)?.into_string()?)?;
    let choice = &response["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["function"], streamed["function"]);
    assert!(call["id"].is_string() && call["id"] != streamed["id"]);
    let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap())?;
    assert_eq!(args["key"], "orchid");
    let history = body["messages"].as_array_mut().unwrap();
    history.push(choice["message"].clone());
    history.push(json!({"role":"tool","tool_call_id":call["id"],"content":"Code: AZURE-938"}));
    let result: Value = serde_json::from_str(&post(&body)?.into_string()?)?;
    assert!(result["choices"][0]["message"]["content"].as_str().unwrap().contains("AZURE-938"));
    body["messages"][2]["tool_call_id"] = json!("orphan");
    assert!(matches!(post(&body), Err(ureq::Error::Status(400, _))));
    Ok(())
}
