use anyhow::{Context, Result, ensure};
use hmac::{Hmac, Mac};
use omni_core::{field, id, now};
use omni_storage::{MetadataStore, Sqlite};
use serde_json::{Value, json};
use sha2::Sha256;
use std::time::Duration;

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
        let body = serde_json::to_vec(
            &Robot(hook["format"].as_str().unwrap_or("json")).format(&d["payload"])?,
        )?;
        let mut request = self
            .post(field(hook, "url")?)
            .timeout(Duration::from_secs(8))
            .header("Content-Type", "application/json")
            .header("X-Omni-Delivery", field(d, "id")?);
        if let Some(secret) = hook["secret"].as_str().filter(|s| !s.is_empty()) {
            request = request.header("X-Omni-Signature", sign(secret, &body));
        }
        let response = request
            .body(body)
            .send()
            .await
            .map_err(|e| e.without_url())?;
        ensure!(response.status().is_success(), "HTTP {}", response.status());
        if hook["format"].as_str().is_some_and(|s| s != "json") {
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
pub struct Outbox(pub Sqlite);
impl Outbox {
    pub fn enqueue(&self, hook: &str, event: &Value) -> Result<Value> {
        self.0.get("webhooks", hook)?;
        let d = json!({"id":id(),"created":now(),"next":now(),"webhook_id":hook,"event":field(event,"event")?,"payload":event,"attempts":0,"status":"pending"});
        self.0.put("deliveries", &d)?;
        Ok(d)
    }
    pub fn publish(&self, event: &Value) -> Result<()> {
        for hook in self.0.list("webhooks")? {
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
        let prev = self.0.get("deliveries", delivery)?;
        self.enqueue(field(&prev, "webhook_id")?, &prev["payload"])
    }
    async fn deliver(&self, sink: &impl SinkAdapter, mut d: Value) -> Result<()> {
        let result = match self.0.get("webhooks", field(&d, "webhook_id")?) {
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
            }
            Err(e) => {
                d["error"] = json!(e.to_string());
                d["next"] = json!(now() + (1 << attempt));
                if attempt >= 4 {
                    d["status"] = json!("failed");
                }
            }
        }
        self.0.put("deliveries", &d)?;
        if d["status"] != "pending" {
            self.0.count(field(&d, "status")?)?;
        }
        Ok(())
    }
    pub async fn run(self, client: reqwest::Client) {
        loop {
            let pending=self.0.with(|db|{
 let mut stmt=db.prepare("SELECT body FROM resources WHERE kind='deliveries' AND json_extract(body,'$.status')='pending' AND json_extract(body,'$.next')<=? ORDER BY rowid LIMIT 16")?;
 let rows=stmt.query_map([now()],|r|r.get::<_,String>(0))?;
 rows.map(|v|Ok(serde_json::from_str::<Value>(&v?)?)).collect::<Result<Vec<_>>>()
 });
            match pending {
                Ok(rows) => {
                    let mut tasks = tokio::task::JoinSet::new();
                    for row in rows {
                        let client = client.clone();
                        let out = self.clone();
                        tasks.spawn(async move { out.deliver(&client, row).await });
                    }
                    while let Some(result) = tasks.join_next().await {
                        if !matches!(result, Ok(Ok(()))) {
                            eprintln!("delivery audit write failed: {result:?}")
                        }
                    }
                }
                Err(e) => eprintln!("outbox: {e}"),
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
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
#[tokio::test]
async fn retries_are_durable() {
    struct Fail;
    impl SinkAdapter for Fail {
        async fn send(&self, _: &Value, _: &Value) -> Result<()> {
            anyhow::bail!("offline")
        }
    }
    let q = Outbox(Sqlite::open(":memory:").unwrap());
    q.0.put("webhooks", &json!({"id":"x","events":["foo"]}))
        .unwrap();
    q.publish(&json!({"event":"foo"})).unwrap();
    for i in 1..=4 {
        q.deliver(&Fail, q.0.list("deliveries").unwrap().remove(0))
            .await
            .unwrap();
        let row = q.0.list("deliveries").unwrap().remove(0);
        assert_eq!(row["attempts"], i);
        assert_eq!(row["status"], if i == 4 { "failed" } else { "pending" });
    }
}
