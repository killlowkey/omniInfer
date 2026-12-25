use anyhow::{Context, Result, ensure};
use hmac::{Hmac, Mac};
use omni_core::{field, id, now};
use omni_storage::{MetadataStore, Sqlite};
use serde_json::{Value, json};
use sha2::Sha256;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Notify, Semaphore};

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
pub trait SinkAdapter {
    fn send(
        &self,
        hook: &Value,
        delivery: &Value,
    ) -> impl std::future::Future<Output = Result<()>> + Send;
}
impl SinkAdapter for reqwest::Client {
    async fn send(&self, hook: &Value, d: &Value) -> Result<()> {
        let format = hook["format"].as_str().unwrap_or("json");
        let mut payload = Robot(format).format(&d["payload"])?;
        let raw_url = field(hook, "url")?;
        let secret = hook["secret"].as_str().filter(|s| !s.is_empty());

        let target_url = if format == "dingtalk" {
            if let Some(sec) = secret {
                let ts_ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64;
                dingtalk_signed_url(raw_url, sec, ts_ms)?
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
            let ts_sec = now();
            obj.insert("timestamp".into(), json!(ts_sec.to_string()));
            obj.insert("sign".into(), json!(sign_feishu(sec, ts_sec)));
        }

        let body = serde_json::to_vec(&payload)?;
        let mut request = self
            .post(target_url)
            .timeout(Duration::from_secs(8))
            .header("Content-Type", "application/json")
            .header("X-Omni-Delivery", field(d, "id")?);
        if !matches!(format, "dingtalk" | "feishu")
            && let Some(sec) = secret
        {
            request = request.header("X-Omni-Signature", sign(sec, &body));
        }
        let response = request
            .body(body)
            .send()
            .await
            .map_err(|e| e.without_url())?;
        ensure!(response.status().is_success(), "HTTP {}", response.status());
        if format != "json" {
            let result = response
                .json::<Value>()
                .await
                .map_err(|e| e.without_url())?;
            ensure!(
                result["errcode"] == 0 || result["code"] == 0 || result["StatusCode"] == 0,
                "robot rejected message"
            );
        }
        Ok(())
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
        self.db.get("webhooks", hook)?;
        let d = json!({"id":id(),"created":now(),"next":now(),"webhook_id":hook,"event":field(event,"event")?,"payload":event,"attempts":0,"status":"pending"});
        self.db.put("deliveries", &d)?;
        self.wake.notify_one();
        Ok(d)
    }
    pub fn publish(&self, event: &Value) -> Result<()> {
        for hook in self.db.list("webhooks")? {
            if hook["events"]
                .as_array()
                .is_some_and(|a| a.iter().any(|s| s == "*" || s == &event["event"]))
            {
                self.enqueue(field(&hook, "id")?, event)?;
            }
        }
        Ok(())
    }
    pub fn retry(&self, delivery: &str) -> Result<Value> {
        let prev = self.db.get("deliveries", delivery)?;
        self.enqueue(field(&prev, "webhook_id")?, &prev["payload"])
    }
    async fn deliver(&self, sink: &impl SinkAdapter, mut d: Value) -> Result<()> {
        let delivery_id = d["id"].as_str().unwrap_or("unknown").to_owned();
        let webhook_id = d["webhook_id"].as_str().unwrap_or("unknown").to_owned();
        let event_name = d["event"].as_str().unwrap_or("unknown").to_owned();
        let result = match self.db.get("webhooks", field(&d, "webhook_id")?) {
            Ok(hook) => sink.send(&hook, &d).await,
            Err(e) => Err(e),
        };
        let attempt = d["attempts"].as_u64().context("attempts")? + 1;
        d["attempts"] = json!(attempt);
        d["updated"] = json!(now());
        match result {
            Ok(()) => {
                d["status"] = json!("delivered");
                d["error"] = Value::Null;
                tracing::debug!(
                    delivery_id = %delivery_id,
                    webhook_id = %webhook_id,
                    event = %event_name,
                    attempt,
                    "webhook delivered"
                );
            }
            Err(e) => {
                let err_str = e.to_string();
                let backoff = 1u64 << attempt;
                d["error"] = json!(err_str);
                d["next"] = json!(now() + backoff);
                if attempt >= 4 {
                    d["status"] = json!("failed");
                    tracing::error!(
                        delivery_id = %delivery_id,
                        webhook_id = %webhook_id,
                        event = %event_name,
                        attempt,
                        error = %err_str,
                        "webhook delivery permanently failed"
                    );
                } else {
                    tracing::warn!(
                        delivery_id = %delivery_id,
                        webhook_id = %webhook_id,
                        event = %event_name,
                        attempt,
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
fn formats() {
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
async fn retries_are_durable() {
    struct Fail;
    impl SinkAdapter for Fail {
        async fn send(&self, _: &Value, _: &Value) -> Result<()> {
            anyhow::bail!("offline")
        }
    }
    let q = Outbox::new(Sqlite::open(":memory:").unwrap());
    q.db.put("webhooks", &json!({"id":"x","events":["foo"]}))
        .unwrap();
    q.publish(&json!({"event":"foo"})).unwrap();
    for i in 1..=4 {
        q.deliver(&Fail, q.db.list("deliveries").unwrap().remove(0))
            .await
            .unwrap();
        let row = q.db.list("deliveries").unwrap().remove(0);
        assert_eq!(row["attempts"], i);
        assert_eq!(row["status"], if i == 4 { "failed" } else { "pending" });
    }
}
