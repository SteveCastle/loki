//! Parse one complete model-emitted function call. Only expose calls declared by
//! this request. The client is responsible for authorization and execution.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

pub(super) fn valid_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
}

pub(super) fn parse(body: &str, tools: &[Value], id: &str) -> Result<Value> {
    let body = body.trim();
    let (name, args) = if let Some(call) = body.strip_prefix("call:") {
        let i = call.find('{').context("missing Gemma tool arguments")?;
        (call[..i].trim(), gemma_args(&call[i..])?)
    } else if let Some(call) = body.strip_prefix("<function=") {
        let (name, params) = call.split_once('>').context("missing function name")?;
        let params = params.trim().strip_suffix("</function>").context("incomplete function call")?;
        let f = function(tools, name)?;
        (name, qwen_args(params, &f["parameters"]["properties"])?)
    } else {
        // Some Qwen checkpoints emit the older JSON form.
        let call: Value = serde_json::from_str(body).context("invalid function call")?;
        let name = call["name"].as_str().context("missing tool name")?;
        let args = match &call["arguments"] {
            Value::String(s) => serde_json::from_str(s)?,
            v => v.clone(),
        };
        return make_call(tools, id, name, args);
    };
    make_call(tools, id, name, args)
}

fn function<'a>(tools: &'a [Value], name: &str) -> Result<&'a Value> {
    tools.iter().map(|t| &t["function"]).find(|f| f["name"] == name).context("model requested an undeclared function")
}

fn make_call(tools: &[Value], id: &str, name: &str, args: Value) -> Result<Value> {
    function(tools, name)?;
    ensure!(args.is_object(), "expected function arguments object");
    Ok(json!({"type":"function","id":id,"function":{"name":name,"arguments":args.to_string()}}))
}

// Gemma uses bare keys and a dedicated quote token. Strings are literal,
// including backslashes, newlines, embedded JSON and ordinary double quotes.
// Translate just those tokens, leaving structural validation to serde_json.
fn gemma_args(mut s: &str) -> Result<Value> {
    const QUOTE: &str = "<|\"|>";
    let mut out = String::with_capacity(s.len());
    while !s.is_empty() {
        if let Some(rest) = s.strip_prefix(QUOTE) {
            let (text, tail) = rest.split_once(QUOTE).context("unterminated Gemma string")?;
            out.push_str(&json!(text).to_string());
            s = tail;
        } else if s.starts_with('"') {
            let mut stream = serde_json::Deserializer::from_str(s).into_iter::<String>();
            stream.next().context("missing quoted string")??;
            let n = stream.byte_offset();
            out.push_str(&s[..n]);
            s = &s[n..];
        } else {
            let n = s.bytes().take_while(|b| b.is_ascii_alphanumeric() || b"_-.".contains(b)).count();
            if n == 0 {
                let c = s.chars().next().unwrap();
                out.push(c);
                s = &s[c.len_utf8()..];
            } else {
                let (word, tail) = s.split_at(n);
                if tail.trim_start().starts_with(':') {
                    out.push('"');
                    out.push_str(word);
                    out.push('"');
                } else {
                    out.push_str(word);
                }
                s = tail;
            }
        }
    }
    Ok(serde_json::from_str(&out).context("invalid Gemma tool arguments")?)
}

fn qwen_args(mut s: &str, props: &Value) -> Result<Value> {
    let mut args = json!({});
    while !s.trim().is_empty() {
        let param = s.trim_start().strip_prefix("<parameter=").context("expected function parameter")?;
        let (key, tail) = param.split_once('>').context("missing parameter name")?;
        let (val, tail) = tail.split_once("</parameter>").context("unterminated function parameter")?;
        let val = val.strip_prefix('\n').unwrap_or(val);
        let val = val.strip_suffix('\n').unwrap_or(val);
        ensure!(!key.is_empty() && args.get(key).is_none(), "invalid or duplicate parameter");
        args[key] = match props[key]["type"].as_str() {
            Some("integer" | "number" | "boolean" | "object" | "array" | "null") => serde_json::from_str(val)?,
            _ => json!(val),
        };
        s = tail;
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_gemma_edit() {
        let tools = [json!({"function":{"name":"edit_document"}})];
        let call = parse(
            r#"call:edit_document{changes:[{text:<|"|>one "two"
C:\code, {a:b}<|"|>,n:3}],ok:true,empty:null}"#,
            &tools,
            "call_1",
        )
        .unwrap();
        let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"changes":[{"text":"one \"two\"\nC:\\code, {a:b}","n":3}],"ok":true,"empty":null}));
        assert_eq!(call["id"], "call_1");
        assert!(parse("call:other{}", &tools, "1").is_err());
        assert!(parse("call:edit_document{x:<|\"|>unfinished}", &tools, "1").is_err());
        assert_eq!(gemma_args(r#"{x:"escaped \"quote\"", "y":[1,2]}"#).unwrap(), json!({"x":"escaped \"quote\"","y":[1,2]}));
    }

    #[test]
    fn qwen_parameter_types() {
        let tools = [json!({"function":{"name":"find","parameters":{"properties":{"id":{"type":"string"},"n":{"type":"integer"}}}}})];
        let call = parse("<function=find>\n<parameter=id>\n001\n</parameter>\n<parameter=n>3</parameter></function>", &tools, "1").unwrap();
        let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"id":"001","n":3}));
    }
}
