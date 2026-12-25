use anyhow::{Context, Result, ensure};
use hmac::{Hmac, Mac};
use omni_core::{field, id, now};
use omni_storage::{MetadataStore, Sqlite};
use serde_json::{Value, json};
use sha2::Sha256;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{Notify, Semaphore};

const BACKOFF_SECS: [u64; 8] = [5, 15, 45, 120, 300, 900, 1800, 3600];
pub const DEFAULT_MAX_ATTEMPTS: u64 = 8;
pub const DEFAULT_TIMEOUT_SEC: u64 = 10;

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn sign_dingtalk(secret: &str, timestamp_ms: u64) -> String {
    let string_to_sign = format!("{timestamp_ms}\n{secret}");
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("any HMAC key length");
    mac.update(string_to_sign.as_bytes());
    base64_encode(&mac.finalize().into_bytes())
}

pub fn sign_feishu(secret: &str, timestamp_sec: u64) -> String {
    let key = format!("{timestamp_sec}\n{secret}");
    let mut mac = Hmac::<Sha256>::new_from_slice(key.as_bytes()).expect("any HMAC key length");
    mac.update(b"");
    base64_encode(&mac.finalize().into_bytes())
}

fn dingtalk_signed_url(raw_url: &str, secret: &str, timestamp_ms: u64) -> Result<String> {
    let mut url = reqwest::Url::parse(raw_url)?;
    let sign_b64 = sign_dingtalk(secret, timestamp_ms);
    url.query_pairs_mut()
        .append_pair("timestamp", &timestamp_ms.to_string())
        .append_pair("sign", &sign_b64);
    Ok(url.into())
}

pub fn is_reserved_header(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "host"
            | "content-length"
            | "transfer-encoding"
            | "connection"
            | "x-omni-signature"
            | "x-omni-signature-v2"
            | "x-omni-delivery"
            | "x-omni-timestamp"
            | "x-omni-event"
    )
}

pub fn compute_backoff(delivery_id: &str, attempt: u64) -> u64 {
    let idx = attempt.saturating_sub(1) as usize;
    let base = BACKOFF_SECS[idx.min(BACKOFF_SECS.len() - 1)];
    // Deterministic +/-10% jitter based on delivery id & attempt to avoid thundering herds.
    let hash = delivery_id
        .bytes()
        .fold(attempt.wrapping_mul(31), |acc, b| {
            acc.wrapping_mul(131).wrapping_add(u64::from(b))
        });
    let span = (base / 10).max(1);
    let offset = (hash % (span * 2 + 1)) as i64 - span as i64;
    (base as i64 + offset).max(1) as u64
}

pub fn matches_hook(hook: &Value, event: &Value) -> bool {
    if hook["enabled"].as_bool() == Some(false) {
        return false;
    }
    let event_name = event["event"].as_str().unwrap_or("");
    let event_ok = hook["events"]
        .as_array()
        .is_some_and(|a| a.iter().any(|s| s == "*" || s.as_str() == Some(event_name)));
    if !event_ok {
        return false;
    }

    let data = &event["data"];
    if let Some(hook_tenant) = hook["tenant_id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && data["tenant_id"].as_str().map(str::trim) != Some(hook_tenant)
    {
        return false;
    }

    let Some(filters) = hook["filters"].as_object() else {
        return true;
    };
    let check_str_list = |filter_key: &str, data_key: &str| -> bool {
        let Some(arr) = filters.get(filter_key).and_then(Value::as_array) else {
            return true;
        };
        let allowed: Vec<&str> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if allowed.is_empty() {
            return true;
        }
        data[data_key]
            .as_str()
            .map(str::trim)
            .is_some_and(|v| allowed.contains(&v))
    };

    if !check_str_list("stream_ids", "stream_id")
        || !check_str_list("regions", "region")
        || !check_str_list("risk_levels", "risk_level")
        || !check_str_list("pipeline_ids", "pipeline_id")
    {
        return false;
    }

    if let Some(min_score) = filters.get("min_score").and_then(Value::as_f64) {
        let score = data["score"]
            .as_f64()
            .or_else(|| data["small_model"]["score"].as_f64())
            .unwrap_or(0.0);
        if score < min_score {
            return false;
        }
    }

    true
}

pub trait WebhookFormatter {
    fn format(&self, event: &Value) -> Result<Value>;
}
pub struct Robot<'a>(pub &'a str);
impl WebhookFormatter for Robot<'_> {
    fn format(&self, event: &Value) -> Result<Value> {
        let text = event.to_string().chars().take(1500).collect::<String>();
        Ok(match self.0 {
            "json" => event.clone(),
            "dingtalk" | "wecom" => json!({"msgtype":"text","text":{"content":text}}),
            "feishu" => json!({"msg_type":"text","content":{"text":text}}),
            _ => anyhow::bail!("invalid webhook format"),
        })
    }
}

pub fn sign(secret: &str, body: &[u8]) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("any HMAC key length");
    mac.update(body);
    format!("sha256={}", hex::encode(mac.finalize().into_bytes()))
}

pub fn sign_v2(secret: &str, timestamp_sec: u64, body: &[u8]) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("any HMAC key length");
    mac.update(timestamp_sec.to_string().as_bytes());
    mac.update(b".");
    mac.update(body);
    format!(
        "t={timestamp_sec},v1={}",
        hex::encode(mac.finalize().into_bytes())
    )
}

#[derive(Debug, Clone, Default)]
pub struct DeliveryOutcome {
    pub http_status: Option<u16>,
    pub latency_ms: u64,
    pub response_snippet: Option<String>,
    pub error: Option<String>,
}

fn truncate_snippet(raw: &str, max_chars: usize) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.chars().take(max_chars).collect())
}

pub trait SinkAdapter {
    fn send(
        &self,
        hook: &Value,
        delivery: &Value,
    ) -> impl std::future::Future<Output = DeliveryOutcome> + Send;
}

impl SinkAdapter for reqwest::Client {
    async fn send(&self, hook: &Value, d: &Value) -> DeliveryOutcome {
        let started = Instant::now();
        let format = hook["format"].as_str().unwrap_or("json");
        let mut payload = match Robot(format).format(&d["payload"]) {
            Ok(v) => v,
            Err(e) => {
                return DeliveryOutcome {
                    latency_ms: started.elapsed().as_millis() as u64,
                    error: Some(e.to_string()),
                    ..Default::default()
                };
            }
        };
        let raw_url = match field(hook, "url") {
            Ok(u) => u,
            Err(e) => {
                return DeliveryOutcome {
                    latency_ms: started.elapsed().as_millis() as u64,
                    error: Some(e.to_string()),
                    ..Default::default()
                };
            }
        };
        let secret = hook["secret"].as_str().filter(|s| !s.is_empty());
        let ts_sec = now();

        let target_url = if format == "dingtalk" {
            if let Some(sec) = secret {
                let ts_ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64;
                match dingtalk_signed_url(raw_url, sec, ts_ms) {
                    Ok(u) => u,
                    Err(e) => {
                        return DeliveryOutcome {
                            latency_ms: started.elapsed().as_millis() as u64,
                            error: Some(e.to_string()),
                            ..Default::default()
                        };
                    }
                }
            } else {
                raw_url.to_owned()
            }
        } else {
            raw_url.to_owned()
        };

        if format == "feishu"
            && let Some(sec) = secret
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert("timestamp".into(), json!(ts_sec.to_string()));
            obj.insert("sign".into(), json!(sign_feishu(sec, ts_sec)));
        }

        let body = match serde_json::to_vec(&payload) {
            Ok(b) => b,
            Err(e) => {
                return DeliveryOutcome {
                    latency_ms: started.elapsed().as_millis() as u64,
                    error: Some(e.to_string()),
                    ..Default::default()
                };
            }
        };
        let delivery_id = d["id"].as_str().unwrap_or("unknown");
        let event_name = d["event"].as_str().unwrap_or("unknown");
        let timeout_sec = hook["timeout_sec"]
            .as_u64()
            .unwrap_or(DEFAULT_TIMEOUT_SEC)
            .clamp(3, 60);

        let mut request = self
            .post(target_url)
            .timeout(Duration::from_secs(timeout_sec))
            .header("Content-Type", "application/json")
            .header("X-Omni-Delivery", delivery_id)
            .header("X-Omni-Event", event_name)
            .header("X-Omni-Timestamp", ts_sec.to_string());

        if let Some(headers) = hook["headers"].as_object() {
            for (k, v) in headers {
                if is_reserved_header(k) {
                    continue;
                }
                if let Some(val_str) = v.as_str() {
                    request = request.header(k.as_str(), val_str);
                }
            }
        }

        if !matches!(format, "dingtalk" | "feishu")
            && let Some(sec) = secret
        {
            request = request
                .header("X-Omni-Signature", sign(sec, &body))
                .header("X-Omni-Signature-V2", sign_v2(sec, ts_sec, &body));
        }

        let response = match request.body(body).send().await {
            Ok(r) => r,
            Err(e) => {
                return DeliveryOutcome {
                    latency_ms: started.elapsed().as_millis() as u64,
                    error: Some(e.without_url().to_string()),
                    ..Default::default()
                };
            }
        };

        let status = response.status();
        let status_code = status.as_u16();
        let raw_text = response.text().await.unwrap_or_default();
        let snippet = truncate_snippet(&raw_text, 512);
        let latency_ms = started.elapsed().as_millis() as u64;

        if !status.is_success() {
            return DeliveryOutcome {
                http_status: Some(status_code),
                latency_ms,
                response_snippet: snippet,
                error: Some(format!("HTTP {status}")),
            };
        }

        if format != "json" {
            match serde_json::from_str::<Value>(&raw_text) {
                Ok(result)
                    if result["errcode"] == 0
                        || result["code"] == 0
                        || result["StatusCode"] == 0 => {}
                Ok(_) => {
                    return DeliveryOutcome {
                        http_status: Some(status_code),
                        latency_ms,
                        response_snippet: snippet,
                        error: Some("robot rejected message".into()),
                    };
                }
                Err(e) => {
                    return DeliveryOutcome {
                        http_status: Some(status_code),
                        latency_ms,
                        response_snippet: snippet,
                        error: Some(format!("invalid robot response: {e}")),
                    };
                }
            }
        }

        DeliveryOutcome {
            http_status: Some(status_code),
            latency_ms,
            response_snippet: snippet,
            error: None,
        }
    }
}

#[derive(Clone)]
pub struct Outbox {
    pub db: Sqlite,
    wake: Arc<Notify>,
}

impl Outbox {
    pub fn new(db: Sqlite) -> Self {
        Self {
            db,
            wake: Arc::new(Notify::new()),
        }
    }

    pub fn enqueue(&self, hook: &str, event: &Value) -> Result<Value> {
        let h = self.db.get("webhooks", hook)?;
        let tenant_id = h["tenant_id"]
            .as_str()
            .or_else(|| event["data"]["tenant_id"].as_str());
        let max_attempts = h["max_attempts"]
            .as_u64()
            .unwrap_or(DEFAULT_MAX_ATTEMPTS)
            .clamp(1, 12);
        let d = json!({
            "id": id(),
            "created": now(),
            "next": now(),
            "webhook_id": hook,
            "tenant_id": tenant_id,
            "event": field(event, "event")?,
            "payload": event,
            "attempts": 0,
            "max_attempts": max_attempts,
            "status": "pending",
        });
        self.db.put("deliveries", &d)?;
        self.wake.notify_one();
        Ok(d)
    }

    pub fn enqueue_ephemeral(&self, target: Value, event: &Value) -> Result<Value> {
        ensure!(target.is_object(), "callback target must be an object");
        field(&target, "url")?;
        let tenant_id = target["tenant_id"]
            .as_str()
            .or_else(|| event["data"]["tenant_id"].as_str());
        let max_attempts = target["max_attempts"]
            .as_u64()
            .unwrap_or(DEFAULT_MAX_ATTEMPTS)
            .clamp(1, 12);
        let d = json!({
            "id": id(),
            "created": now(),
            "next": now(),
            "webhook_id": "@ephemeral",
            "tenant_id": tenant_id,
            "event": field(event, "event")?,
            "payload": event,
            "target_override": target,
            "attempts": 0,
            "max_attempts": max_attempts,
            "status": "pending",
        });
        self.db.put("deliveries", &d)?;
        self.wake.notify_one();
        Ok(d)
    }

    pub fn publish(&self, event: &Value) -> Result<()> {
        for hook in self.db.list("webhooks")? {
            if matches_hook(&hook, event) {
                self.enqueue(field(&hook, "id")?, event)?;
            }
        }
        Ok(())
    }

    pub fn retry(&self, delivery: &str) -> Result<Value> {
        let prev = self.db.get("deliveries", delivery)?;
        if prev["target_override"].is_object() {
            return self.enqueue_ephemeral(prev["target_override"].clone(), &prev["payload"]);
        }
        self.enqueue(field(&prev, "webhook_id")?, &prev["payload"])
    }

    pub fn retry_failed(
        &self,
        webhook_id: Option<&str>,
        tenant_id: Option<&str>,
        limit: usize,
    ) -> Result<usize> {
        let cap = limit.clamp(1, 500);
        let rows = self.db.list_limit("deliveries", 2000)?;
        let mut retried = 0usize;
        for row in rows {
            if retried >= cap {
                break;
            }
            if row["status"].as_str() != Some("failed") {
                continue;
            }
            if let Some(wid) = webhook_id.filter(|s| !s.is_empty())
                && row["webhook_id"].as_str() != Some(wid)
            {
                continue;
            }
            if let Some(tid) = tenant_id.filter(|s| !s.is_empty())
                && row["tenant_id"].as_str() != Some(tid)
            {
                continue;
            }
            let ok = if row["target_override"].is_object() {
                self.enqueue_ephemeral(row["target_override"].clone(), &row["payload"])
                    .is_ok()
            } else if let Some(wid) = row["webhook_id"].as_str() {
                self.enqueue(wid, &row["payload"]).is_ok()
            } else {
                false
            };
            if ok {
                retried += 1;
            }
        }
        Ok(retried)
    }

    async fn deliver(&self, sink: &impl SinkAdapter, mut d: Value) -> Result<()> {
        let delivery_id = d["id"].as_str().unwrap_or("unknown").to_owned();
        let webhook_id = d["webhook_id"].as_str().unwrap_or("unknown").to_owned();
        let event_name = d["event"].as_str().unwrap_or("unknown").to_owned();

        let hook_res = if d["target_override"].is_object() {
            Ok(d["target_override"].clone())
        } else {
            self.db.get("webhooks", field(&d, "webhook_id")?)
        };

        let (outcome, max_attempts) = match hook_res {
            Ok(hook) => {
                let max_att = d["max_attempts"]
                    .as_u64()
                    .or_else(|| hook["max_attempts"].as_u64())
                    .unwrap_or(DEFAULT_MAX_ATTEMPTS)
                    .clamp(1, 12);
                (sink.send(&hook, &d).await, max_att)
            }
            Err(e) => (
                DeliveryOutcome {
                    error: Some(e.to_string()),
                    ..Default::default()
                },
                d["max_attempts"]
                    .as_u64()
                    .unwrap_or(DEFAULT_MAX_ATTEMPTS)
                    .clamp(1, 12),
            ),
        };

        let attempt = d["attempts"].as_u64().context("attempts")? + 1;
        d["attempts"] = json!(attempt);
        d["max_attempts"] = json!(max_attempts);
        d["updated"] = json!(now());
        d["http_status"] = outcome.http_status.map(Value::from).unwrap_or(Value::Null);
        d["latency_ms"] = json!(outcome.latency_ms);
        d["response_snippet"] = outcome
            .response_snippet
            .map(Value::from)
            .unwrap_or(Value::Null);

        match outcome.error {
            None => {
                d["status"] = json!("delivered");
                d["error"] = Value::Null;
                tracing::debug!(
                    delivery_id = %delivery_id,
                    webhook_id = %webhook_id,
                    event = %event_name,
                    attempt,
                    http_status = ?outcome.http_status,
                    latency_ms = outcome.latency_ms,
                    "webhook delivered"
                );
            }
            Some(err_str) => {
                let backoff = compute_backoff(&delivery_id, attempt);
                d["error"] = json!(err_str);
                d["next"] = json!(now() + backoff);
                if attempt >= max_attempts {
                    d["status"] = json!("failed");
                    tracing::error!(
                        delivery_id = %delivery_id,
                        webhook_id = %webhook_id,
                        event = %event_name,
                        attempt,
                        max_attempts,
                        http_status = ?outcome.http_status,
                        error = %err_str,
                        "webhook delivery permanently failed"
                    );
                } else {
                    tracing::warn!(
                        delivery_id = %delivery_id,
                        webhook_id = %webhook_id,
                        event = %event_name,
                        attempt,
                        max_attempts,
                        next_retry_sec = backoff,
                        error = %err_str,
                        "webhook delivery failed, scheduled retry"
                    );
                }
            }
        }
        self.db.put("deliveries", &d)?;
        if d["status"] != "pending" {
            self.db.count(field(&d, "status")?)?;
        }
        Ok(())
    }

    pub async fn run(self, client: reqwest::Client) {
        let sem = Arc::new(Semaphore::new(16));
        let in_flight = Arc::new(Mutex::new(HashSet::<String>::new()));
        loop {
            let pending = self.db.with_read(|db| {
                let mut stmt = db.prepare("SELECT body FROM resources WHERE kind='deliveries' AND json_extract(body,'$.status')='pending' AND json_extract(body,'$.next')<=? ORDER BY rowid LIMIT 16")?;
                let rows = stmt.query_map([now()], |r| r.get::<_, String>(0))?;
                rows.map(|v| Ok(serde_json::from_str::<Value>(&v?)?))
                    .collect::<Result<Vec<_>>>()
            });
            let mut dispatched = false;
            match pending {
                Ok(rows) => {
                    for row in rows {
                        let Some(did) = row["id"].as_str().map(str::to_owned) else {
                            continue;
                        };
                        {
                            let Ok(mut set) = in_flight.lock() else {
                                continue;
                            };
                            if set.contains(&did) {
                                continue;
                            }
                            let Ok(permit) = sem.clone().try_acquire_owned() else {
                                break;
                            };
                            set.insert(did.clone());
                            dispatched = true;
                            let client = client.clone();
                            let out = self.clone();
                            let in_flight = in_flight.clone();
                            tokio::spawn(async move {
                                let _permit = permit;
                                if let Err(e) = out.deliver(&client, row).await {
                                    tracing::warn!(error = ?e, "delivery audit write failed");
                                }
                                if let Ok(mut set) = in_flight.lock() {
                                    set.remove(&did);
                                }
                            });
                        }
                    }
                }
                Err(e) => tracing::warn!(error = %e, "outbox poll failed"),
            }
            if dispatched {
                tokio::time::sleep(Duration::from_millis(150)).await;
            } else {
                tokio::select! {
                    () = self.wake.notified() => {},
                    () = tokio::time::sleep(Duration::from_secs(1)) => {},
                }
            }
        }
    }
}

#[test]
fn formats_and_v2_signing() {
    let v = json!({"event":"alert"});
    assert_eq!(Robot("json").format(&v).unwrap(), v);
    for f in ["dingtalk", "wecom"] {
        assert_eq!(Robot(f).format(&v).unwrap()["msgtype"], "text")
    }
    assert_eq!(Robot("feishu").format(&v).unwrap()["msg_type"], "text");
    assert_eq!(
        sign("key", b"The quick brown fox jumps over the lazy dog"),
        "sha256=f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8"
    );
    let v2 = sign_v2("sec", 1_700_000_000, b"{\"ok\":true}");
    assert!(v2.starts_with("t=1700000000,v1="));
    assert_eq!(v2.len(), "t=1700000000,v1=".len() + 64);
    assert!(is_reserved_header("X-Omni-Signature"));
    assert!(is_reserved_header("Host"));
    assert!(!is_reserved_header("X-Custom-Auth"));
}

#[test]
fn hook_filtering_and_tenant_isolation() {
    let hook = json!({
        "id": "h1",
        "enabled": true,
        "tenant_id": "tenant-a",
        "events": ["alert.confirmed"],
        "filters": {
            "risk_levels": ["high"],
            "stream_ids": ["cam-1"],
            "min_score": 0.6
        }
    });
    let matching = json!({
        "event": "alert.confirmed",
        "data": {
            "tenant_id": "tenant-a",
            "risk_level": "high",
            "stream_id": "cam-1",
            "score": 0.85
        }
    });
    assert!(matches_hook(&hook, &matching));

    let wrong_tenant = json!({
        "event": "alert.confirmed",
        "data": { "tenant_id": "tenant-b", "risk_level": "high", "stream_id": "cam-1", "score": 0.85 }
    });
    assert!(!matches_hook(&hook, &wrong_tenant));

    let low_risk = json!({
        "event": "alert.confirmed",
        "data": { "tenant_id": "tenant-a", "risk_level": "low", "stream_id": "cam-1", "score": 0.85 }
    });
    assert!(!matches_hook(&hook, &low_risk));

    let low_score = json!({
        "event": "alert.confirmed",
        "data": { "tenant_id": "tenant-a", "risk_level": "high", "stream_id": "cam-1", "score": 0.4 }
    });
    assert!(!matches_hook(&hook, &low_score));

    let mut disabled = hook.clone();
    disabled["enabled"] = json!(false);
    assert!(!matches_hook(&disabled, &matching));
}

#[test]
fn dingtalk_and_feishu_native_signing() {
    assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
    assert_eq!(base64_encode(b"foob"), "Zm9vYg==");

    let dt_sig = sign_dingtalk("SECtest", 1_700_000_000_000);
    assert_eq!(dt_sig.len(), 44);
    assert!(dt_sig.ends_with('='));
    let url = dingtalk_signed_url(
        "https://oapi.dingtalk.com/robot/send?access_token=abc",
        "SECtest",
        1_700_000_000_000,
    )
    .unwrap();
    assert!(url.contains("access_token=abc"));
    assert!(url.contains("timestamp=1700000000000"));
    assert!(url.contains("sign="));

    let fs_sig = sign_feishu("mysecret", 1_700_000_000);
    assert_eq!(fs_sig.len(), 44);
    assert!(fs_sig.ends_with('='));
    assert_ne!(dt_sig, fs_sig);
}

#[tokio::test]
async fn retries_are_durable_and_support_ephemeral_and_batch_retry() {
    struct Fail;
    impl SinkAdapter for Fail {
        async fn send(&self, _: &Value, _: &Value) -> DeliveryOutcome {
            DeliveryOutcome {
                http_status: Some(503),
                latency_ms: 12,
                response_snippet: Some("service unavailable".into()),
                error: Some("HTTP 503".into()),
            }
        }
    }
    let q = Outbox::new(Sqlite::open(":memory:").unwrap());
    q.db.put(
        "webhooks",
        &json!({"id":"x","events":["foo"],"max_attempts":3,"tenant_id":"t1"}),
    )
    .unwrap();
    q.publish(&json!({"event":"foo","data":{"tenant_id":"t1"}}))
        .unwrap();
    for i in 1..=3 {
        q.deliver(&Fail, q.db.list("deliveries").unwrap().remove(0))
            .await
            .unwrap();
        let row = q.db.list("deliveries").unwrap().remove(0);
        assert_eq!(row["attempts"], i);
        assert_eq!(row["http_status"], 503);
        assert_eq!(row["status"], if i == 3 { "failed" } else { "pending" });
    }
    let retried = q.retry_failed(Some("x"), Some("t1"), 10).unwrap();
    assert_eq!(retried, 1);

    let eph = q
        .enqueue_ephemeral(
            json!({"url":"https://biz.example.com/cb","format":"json","max_attempts":2}),
            &json!({"event":"job.completed","data":{"job_id":"j1"}}),
        )
        .unwrap();
    assert_eq!(eph["webhook_id"], "@ephemeral");
}
