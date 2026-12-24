use super::*;
use omni_scheduler::{LocalPoolScheduler, SchedulerBackend};
use std::fmt;

#[derive(Debug)]
pub(crate) struct WorkerHttpError {
    pub status: StatusCode,
    pub message: String,
}
impl fmt::Display for WorkerHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for WorkerHttpError {}

#[derive(Debug)]
pub(crate) struct NoWorkerError;
impl fmt::Display for NoWorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("no compatible live worker")
    }
}
impl std::error::Error for NoWorkerError {}

async fn check_worker_response(
    path: &str,
    response: reqwest::Response,
) -> anyhow::Result<reqwest::Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().await.unwrap_or_default();
    let trimmed: String = body.trim().chars().take(512).collect();
    let message = if trimmed.is_empty() {
        format!("worker {path} returned {status}")
    } else {
        format!("worker {path} returned {status}: {trimmed}")
    };
    Err(WorkerHttpError { status, message }.into())
}

fn should_failover(err: &anyhow::Error) -> bool {
    if err
        .downcast_ref::<reqwest::Error>()
        .is_some_and(|e| e.is_connect() || e.is_timeout())
    {
        return true;
    }
    err.downcast_ref::<WorkerHttpError>().is_some_and(|e| {
        matches!(
            e.status,
            StatusCode::BAD_GATEWAY | StatusCode::SERVICE_UNAVAILABLE | StatusCode::GATEWAY_TIMEOUT
        )
    })
}

fn should_disable_node(err: &anyhow::Error) -> bool {
    if err
        .downcast_ref::<reqwest::Error>()
        .is_some_and(|e| e.is_connect() || e.is_timeout())
    {
        return true;
    }
    err.downcast_ref::<WorkerHttpError>().is_some_and(|e| {
        matches!(
            e.status,
            StatusCode::SERVICE_UNAVAILABLE | StatusCode::GATEWAY_TIMEOUT
        )
    })
}

impl App {
    pub(crate) fn worker_for(&self, spec: &Value) -> anyhow::Result<Value> {
        LocalPoolScheduler
            .rank(&self.db.list("nodes")?, spec, now())
            .into_iter()
            .next()
            .ok_or_else(|| NoWorkerError.into())
    }
    pub(crate) async fn get(&self, node: &Value, path: &str) -> anyhow::Result<reqwest::Response> {
        let url = format!("{}{path}", field(node, "url")?.trim_end_matches('/'));
        let response = self
            .client
            .get(url)
            .bearer_auth(&self.worker)
            .send()
            .await
            .map_err(|e| e.without_url())?;
        check_worker_response(path, response).await
    }
    pub(crate) async fn post_with_client(
        &self,
        client: &reqwest::Client,
        node: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        let url = format!("{}{path}", field(node, "url")?.trim_end_matches('/'));
        let response = client
            .post(url)
            .bearer_auth(&self.worker)
            .json(body)
            .send()
            .await
            .map_err(|e| e.without_url())?;
        check_worker_response(path, response).await
    }
    pub(crate) async fn post(
        &self,
        node: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        self.post_with_client(&self.client, node, path, body).await
    }
    async fn dispatch_with_client(
        &self,
        client: &reqwest::Client,
        spec: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        let candidates = LocalPoolScheduler.rank(&self.db.list("nodes")?, spec, now());
        let multiple = candidates.len() > 1;
        let mut last: anyhow::Error = NoWorkerError.into();
        for node in candidates {
            match self.post_with_client(client, &node, path, body).await {
                Ok(r) => return Ok(r),
                Err(e) => {
                    if should_failover(&e) {
                        if should_disable_node(&e)
                            && multiple
                            && let Some(nid) = node["id"].as_str()
                        {
                            let mut latest =
                                self.db.get("nodes", nid).unwrap_or_else(|_| node.clone());
                            latest["disabled_until"] = json!(now() + 10);
                            let _ = self.db.put("nodes", &latest);
                        }
                        last = e;
                    } else {
                        return Err(e);
                    }
                }
            }
        }
        Err(last)
    }
    async fn dispatch(
        &self,
        spec: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        self.dispatch_with_client(&self.client, spec, path, body)
            .await
    }
    pub async fn call(&self, spec: &Value, path: &str, body: Value) -> anyhow::Result<Value> {
        Ok(self.dispatch(spec, path, &body).await?.json().await?)
    }
    pub async fn chat(&self, mut body: Value) -> anyhow::Result<reqwest::Response> {
        self.db.count("chat")?;
        let model = self.db.get("models", field(&body, "model")?)?;
        let client = if body["stream"].as_bool().unwrap_or(false) {
            &self.stream_client
        } else {
            &self.client
        };
        body["model"] = model.clone();
        let result = self
            .dispatch_with_client(client, &model, "/chat", &body)
            .await;
        if result.is_err()
            && let Some(id) = model["fallback_id"].as_str().filter(|s| !s.is_empty())
        {
            let fallback = self.db.get("models", id)?;
            body["model"] = fallback.clone();
            return self
                .dispatch_with_client(client, &fallback, "/chat", &body)
                .await;
        }
        result
    }
    pub async fn infer(&self, spec: &Value, input: &Value) -> anyhow::Result<Value> {
        self.db.count("algorithm")?;
        self.call(spec, "/infer", json!({"algorithm":spec,"input":input}))
            .await
    }
    pub async fn vectors(
        &self,
        model: Option<&str>,
        texts: &[String],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        self.db.count("embedding")?;
        if let Some(mid) = model.filter(|s| !s.is_empty()) {
            let spec = self.db.get("models", mid)?;
            let mut out = vec![];
            for batch in texts.chunks(64) {
                let r = self
                    .call(&spec, "/embed", json!({"model":spec,"input":batch}))
                    .await?;
                let vectors: Vec<Vec<f32>> = serde_json::from_value(r["vectors"].clone())?;
                ensure!(vectors.len() == batch.len(), "embedding count mismatch");
                out.extend(vectors);
            }
            return Ok(out);
        }
        Ok(texts.iter().map(|t| omni_kb::local_vector(t)).collect())
    }
}
