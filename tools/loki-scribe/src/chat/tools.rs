//! Native tool syntax. Control tokens are inserted by ID, never by scanning user data.
use super::*;
use serde_json::json;

impl Builder<'_> {
    fn gemma_string(&mut self, text: &str) -> Result<()> {
        self.special("<|\"|>")?;
        self.text(text);
        self.special("<|\"|>")
    }

    fn gemma_value(&mut self, v: &Value) -> Result<()> {
        match v {
            Value::String(s) => self.gemma_string(s)?,
            Value::Array(a) => {
                self.text("[");
                for (i, item) in a.iter().enumerate() {
                    if i > 0 {
                        self.text(",");
                    }
                    self.gemma_value(item)?;
                }
                self.text("]");
            }
            Value::Object(o) => {
                self.text("{");
                for (i, (k, item)) in o.iter().enumerate() {
                    if i > 0 {
                        self.text(",");
                    }
                    self.text(k);
                    self.text(":");
                    self.gemma_value(item)?;
                }
                self.text("}");
            }
            _ => self.text(&v.to_string()),
        }
        Ok(())
    }

    pub(super) fn gemma_tools(&mut self, tools: &[Value]) -> Result<()> {
        for tool in tools {
            let f = &tool["function"];
            self.special("<|tool>")?;
            self.text("declaration:");
            self.text(f["name"].as_str().unwrap_or_default());
            self.text("{description:");
            self.gemma_string(f["description"].as_str().unwrap_or_default())?;
            if f["parameters"].is_object() {
                self.text(",parameters:");
                self.gemma_value(&schema(&f["parameters"]))?;
            }
            self.text("}");
            self.special("<tool|>")?;
        }
        Ok(())
    }

    pub(super) fn gemma_call(&mut self, name: &str, args: &Value) -> Result<()> {
        self.special("<|tool_call>")?;
        self.text("call:");
        self.text(name);
        self.gemma_value(args)?;
        self.special("<tool_call|>")
    }

    pub(super) fn gemma_response(&mut self, name: &str, text: &str) -> Result<()> {
        self.special("<|tool_response>")?;
        self.text("response:");
        self.text(name);
        self.text("{value:");
        self.gemma_string(text)?;
        self.text("}");
        self.special("<tool_response|>")
    }

    pub(super) fn qwen_tools(&mut self, tools: &[Value]) -> Result<()> {
        if tools.is_empty() {
            return Ok(());
        }
        if !self.text.is_empty() {
            self.text("\n\n");
        }
        self.text("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
        for tool in tools {
            self.text(&tool.to_string());
            self.text("\n");
        }
        self.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.special("<tool_call>")?;
        self.text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        self.special("</tool_call>")
    }

    pub(super) fn qwen_call(&mut self, name: &str, args: &Value) -> Result<()> {
        self.special("<tool_call>")?;
        self.text(&format!("\n<function={name}>\n"));
        if let Some(args) = args.as_object() {
            for (key, value) in args {
                self.text(&format!("<parameter={key}>\n"));
                if let Some(s) = value.as_str() {
                    self.text(s);
                } else {
                    self.text(&value.to_string());
                }
                self.text("\n</parameter>\n");
            }
        }
        self.text("</function>\n");
        self.special("</tool_call>")
    }
}

// Only schema types are uppercased. A property named "type" and enum strings are data.
fn schema(v: &Value) -> Value {
    let mut out = json!({});
    for key in ["description", "required", "enum", "nullable"] {
        if !v[key].is_null() && v[key].as_array().is_none_or(|a| !a.is_empty()) {
            out[key] = v[key].clone();
        }
    }
    if let Some(props) = v["properties"].as_object() {
        out["properties"] = Value::Object(props.iter().map(|(k, p)| (k.clone(), schema(p))).collect());
    }
    if v["items"].is_object() {
        out["items"] = schema(&v["items"]);
    }
    out["type"] = match &v["type"] {
        Value::String(s) => json!(s.to_ascii_uppercase()),
        Value::Array(a) => json!(a.iter().filter_map(Value::as_str).map(str::to_ascii_uppercase).collect::<Vec<_>>()),
        _ if v["properties"].is_object() => json!("OBJECT"),
        _ => json!("STRING"),
    };
    out
}
