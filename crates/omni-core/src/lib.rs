use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::{SystemTime, UNIX_EPOCH};

pub fn id() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}
pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
pub fn field<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .with_context(|| format!("missing {key}"))
}
#[derive(Debug, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    pub engine: String,
    #[serde(flatten)]
    pub config: serde_json::Map<String, Value>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct AlgorithmSpec {
    pub id: String,
    pub engine: String,
    #[serde(flatten)]
    pub config: serde_json::Map<String, Value>,
}
#[derive(Debug, Deserialize, Serialize)]
pub struct UnifiedChatRequest {
    pub model: String,
    pub messages: Vec<Value>,
    pub max_tokens: u64,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}
#[derive(Default, Deserialize, Serialize)]
#[serde(default)]
pub struct UnifiedChatResponse {
    pub text: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
}
fn content(v: &Value) -> Result<Value> {
    if v.is_string() {
        return Ok(v.clone());
    }
    let mut out = Vec::new();
    for block in v.as_array().context("invalid content")? {
        out.push(match field(block, "type")? {
            "text" => json!({"type":"text","text":block["text"].as_str().context("text")?}),
            "image_url" => {
                field(&block["image_url"], "url")?;
                block.clone()
            }
            "image" => {
                let source = &block["source"];
                let url = match field(source, "type")? {
                    "base64" => format!(
                        "data:{};base64,{}",
                        field(source, "media_type")?,
                        field(source, "data")?
                    ),
                    "url" => field(source, "url")?.to_string(),
                    _ => anyhow::bail!("image source"),
                };
                json!({"type":"image_url","image_url":{"url":url}})
            }
            _ => anyhow::bail!("unsupported content block"),
        })
    }
    ensure!(!out.is_empty(), "empty content");
    Ok(Value::Array(out))
}
impl UnifiedChatRequest {
    pub fn parse(v: &Value) -> Result<Self> {
        let mut messages = vec![];
        if !v["system"].is_null() {
            messages.push(json!({"role":"system","content":content(&v["system"])?}));
        }
        let items = v["messages"].as_array().context("messages")?;
        ensure!(!items.is_empty(), "empty messages");
        for msg in items {
            let role = field(msg, "role")?;
            ensure!(
                matches!(role, "system" | "user" | "assistant" | "developer"),
                "role"
            );
            messages.push(json!({"role":if role=="developer"{"system"}else{role},"content":content(&msg["content"])?}));
        }
        let max_tokens = v
            .get("max_tokens")
            .filter(|val| !val.is_null())
            .or_else(|| v.get("max_completion_tokens").filter(|val| !val.is_null()))
            .map_or(Some(1024), Value::as_u64)
            .context("max_tokens")?;
        ensure!(max_tokens > 0, "max_tokens");
        Ok(Self {
            model: field(v, "model")?.into(),
            messages,
            max_tokens,
            stream: v["stream"].as_bool().unwrap_or(false),
            temperature: v["temperature"].as_f64(),
            response_format: v
                .get("response_format")
                .filter(|val| val.is_object())
                .cloned(),
            reasoning_effort: v["reasoning_effort"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        })
    }
}
impl UnifiedChatResponse {
    pub fn render(&self, model: &str, mid: &str, anthropic: bool) -> Value {
        if anthropic {
            json!({"id":mid,"model":model,"type":"message","role":"assistant","content":[{"type":"text","text":self.text}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":self.input_tokens,"output_tokens":self.output_tokens}})
        } else {
            json!({"id":mid,"model":model,"object":"chat.completion","created":now(),"choices":[{"index":0,"message":{"role":"assistant","content":self.text},"finish_reason":"stop"}],"usage":{"prompt_tokens":self.input_tokens,"completion_tokens":self.output_tokens,"total_tokens":self.output_tokens.saturating_add(self.input_tokens)}})
        }
    }
}

#[test]
fn vision_round_trip() {
    let r=UnifiedChatRequest::parse(&json!({"model":"demo","system":"guide","messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"QQ=="}}]}]})).unwrap();
    assert_eq!(r.messages[0]["role"], "system");
    assert_eq!(
        r.messages[1]["content"][0]["image_url"]["url"],
        "data:image/jpeg;base64,QQ=="
    );
    let o = UnifiedChatResponse {
        text: "ok".into(),
        ..Default::default()
    };
    assert_eq!(
        o.render("m", "1", true)["content"][0]["text"],
        o.render("m", "1", false)["choices"][0]["message"]["content"]
    );
}

#[test]
fn max_tokens_null_defaults_and_saturates_usage() {
    let r = UnifiedChatRequest::parse(&json!({
        "model": "demo",
        "max_tokens": null,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    assert_eq!(r.max_tokens, 1024);

    let r2 = UnifiedChatRequest::parse(&json!({
        "model": "demo",
        "max_tokens": null,
        "max_completion_tokens": 256,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    assert_eq!(r2.max_tokens, 256);

    let o = UnifiedChatResponse {
        text: "ok".into(),
        input_tokens: u64::MAX,
        output_tokens: 10,
    };
    assert_eq!(o.render("m", "1", false)["usage"]["total_tokens"], u64::MAX);
}
