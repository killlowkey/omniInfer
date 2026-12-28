use super::*;
use omni_scheduler::{LocalPoolScheduler, SchedulerBackend};
use std::collections::VecDeque;
use std::fmt;

/// Bounded FIFO cache for remote embedding vectors keyed by `model\0text`.
/// Repeated KB queries / alert searches with an embedding model avoid a worker round-trip.
#[derive(Default)]
pub(crate) struct EmbedCache {
    entries: HashMap<String, Vec<f32>>,
    order: VecDeque<String>,
}

impl EmbedCache {
    const MAX_ENTRIES: usize = 512;

    fn get(&self, key: &str) -> Option<Vec<f32>> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: String, vector: Vec<f32>) {
        if self.entries.contains_key(&key) {
            return;
        }
        while self.order.len() >= Self::MAX_ENTRIES {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            } else {
                break;
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, vector);
    }
}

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
        self.get_with_client(&self.client, node, path).await
    }
    pub(crate) async fn get_stream(
        &self,
        node: &Value,
        path: &str,
    ) -> anyhow::Result<reqwest::Response> {
        self.get_with_client(&self.stream_client, node, path).await
    }
    pub(crate) async fn get_with_client(
        &self,
        client: &reqwest::Client,
        node: &Value,
        path: &str,
    ) -> anyhow::Result<reqwest::Response> {
        let node_id = node["id"].as_str().unwrap_or("unknown");
        let url = format!("{}{path}", field(node, "url")?.trim_end_matches('/'));
        let start = Instant::now();
        let mut req = client.get(url).bearer_auth(&self.worker);
        if let Some(rid) = logging::current_request_id() {
            req = req.header("x-request-id", rid);
        }
        let response = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                let err = e.without_url();
                tracing::warn!(
                    node_id = %node_id,
                    path = %path,
                    latency_ms = start.elapsed().as_millis() as u64,
                    error = %err,
                    "worker GET request failed"
                );
                return Err(err.into());
            }
        };
        let status = response.status();
        let res = check_worker_response(path, response).await;
        let latency_ms = start.elapsed().as_millis() as u64;
        match &res {
            Ok(_) => tracing::debug!(
                node_id = %node_id,
                path = %path,
                status = status.as_u16(),
                latency_ms,
                "worker GET completed"
            ),
            Err(e) => tracing::warn!(
                node_id = %node_id,
                path = %path,
                status = status.as_u16(),
                latency_ms,
                error = %e,
                "worker GET returned error"
            ),
        }
        res
    }
    pub(crate) async fn post_with_client(
        &self,
        client: &reqwest::Client,
        node: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        let node_id = node["id"].as_str().unwrap_or("unknown");
        let url = format!("{}{path}", field(node, "url")?.trim_end_matches('/'));
        let start = Instant::now();
        let mut req = client.post(url).bearer_auth(&self.worker).json(body);
        if let Some(rid) = logging::current_request_id() {
            req = req.header("x-request-id", rid);
        }
        let response = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                let err = e.without_url();
                tracing::warn!(
                    node_id = %node_id,
                    path = %path,
                    latency_ms = start.elapsed().as_millis() as u64,
                    error = %err,
                    "worker POST request failed"
                );
                return Err(err.into());
            }
        };
        let status = response.status();
        let res = check_worker_response(path, response).await;
        let latency_ms = start.elapsed().as_millis() as u64;
        match &res {
            Ok(_) => tracing::debug!(
                node_id = %node_id,
                path = %path,
                status = status.as_u16(),
                latency_ms,
                "worker POST completed"
            ),
            Err(e) => tracing::warn!(
                node_id = %node_id,
                path = %path,
                status = status.as_u16(),
                latency_ms,
                error = %e,
                "worker POST returned error"
            ),
        }
        res
    }
    pub(crate) async fn post(
        &self,
        node: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        self.post_with_client(&self.client, node, path, body).await
    }
    pub(crate) async fn post_stream(
        &self,
        node: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        self.post_with_client(&self.stream_client, node, path, body)
            .await
    }
    async fn dispatch_with_client(
        &self,
        client: &reqwest::Client,
        spec: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        let candidates = LocalPoolScheduler.rank(&self.db.list("nodes")?, spec, now());
        if candidates.is_empty() {
            tracing::error!(
                path = %path,
                engine = spec["engine"].as_str().unwrap_or("-"),
                "dispatch failed: no compatible live worker available"
            );
            return Err(NoWorkerError.into());
        }
        let multiple = candidates.len() > 1;
        let mut last: anyhow::Error = NoWorkerError.into();
        for (idx, node) in candidates.into_iter().enumerate() {
            let nid = node["id"].as_str().unwrap_or("unknown").to_owned();
            match self.post_with_client(client, &node, path, body).await {
                Ok(r) => {
                    if idx > 0 {
                        tracing::info!(
                            node_id = %nid,
                            path = %path,
                            attempt = idx + 1,
                            "worker failover succeeded"
                        );
                    }
                    return Ok(r);
                }
                Err(e) => {
                    if should_failover(&e) {
                        let disabled = should_disable_node(&e) && multiple;
                        if disabled {
                            let mut latest =
                                self.db.get("nodes", &nid).unwrap_or_else(|_| node.clone());
                            latest["disabled_until"] = json!(now() + 10);
                            let _ = self.db.put("nodes", &latest);
                        }
                        tracing::warn!(
                            node_id = %nid,
                            path = %path,
                            attempt = idx + 1,
                            node_disabled = disabled,
                            error = %e,
                            "worker dispatch failed, attempting failover"
                        );
                        last = e;
                    } else {
                        return Err(e);
                    }
                }
            }
        }
        tracing::error!(
            path = %path,
            error = %last,
            "all candidate workers failed for dispatch"
        );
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
    pub(crate) async fn call_with_timeout(
        &self,
        spec: &Value,
        path: &str,
        body: Value,
        timeout: Duration,
    ) -> anyhow::Result<Value> {
        let resp = tokio::time::timeout(timeout, self.dispatch(spec, path, &body))
            .await
            .map_err(|_| {
                anyhow::anyhow!("worker {path} timed out after {}ms", timeout.as_millis())
            })??;
        Ok(tokio::time::timeout(timeout, resp.json())
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "worker {path} body read timed out after {}ms",
                    timeout.as_millis()
                )
            })??)
    }
    pub async fn chat(&self, mut body: Value) -> anyhow::Result<reqwest::Response> {
        self.db.count("chat")?;
        let model_id = field(&body, "model")?.to_owned();
        let model = self.db.get("models", &model_id)?;
        self.ensure_model_enabled(&model)?;
        let has_image = messages_contain_image(&body["messages"]);
        if has_image {
            self.ensure_model_supports_vision(&model)?;
        }
        let client = if body["stream"].as_bool().unwrap_or(false) {
            &self.stream_client
        } else {
            &self.client
        };
        body["model"] = model.clone();
        let result = self
            .dispatch_with_client(client, &model, "/chat", &body)
            .await;
        if let Err(ref primary_err) = result
            && !primary_err
                .downcast_ref::<WorkerHttpError>()
                .is_some_and(|e| {
                    e.status.is_client_error()
                        && !matches!(
                            e.status,
                            StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS
                        )
                })
            && let Some(id) = model["fallback_id"].as_str().filter(|s| !s.is_empty())
            && let Ok(fallback) = self.db.get("models", id)
            && self.ensure_model_enabled(&fallback).is_ok()
        {
            if has_image && self.ensure_model_supports_vision(&fallback).is_err() {
                tracing::warn!(
                    primary_model = %model_id,
                    fallback_model = %id,
                    "skipping incompatible non-vision fallback for image chat request"
                );
                return result;
            }
            tracing::warn!(
                primary_model = %model_id,
                fallback_model = %id,
                error = %primary_err,
                "primary chat model failed, switching to fallback"
            );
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
            self.ensure_model_enabled(&spec)?;
            let mut out: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
            let mut missing: Vec<(usize, String)> = Vec::new();
            for (idx, text) in texts.iter().enumerate() {
                let key = format!("{mid}\0{text}");
                let cached = self
                    .embed_cache
                    .lock()
                    .ok()
                    .and_then(|cache| cache.get(&key));
                if let Some(vec) = cached {
                    out[idx] = Some(vec);
                } else {
                    missing.push((idx, text.clone()));
                }
            }
            if !missing.is_empty() {
                // Preserve input order for batches while deduplicating identical texts.
                let mut pending: Vec<String> = Vec::new();
                let mut seen = HashSet::<String>::new();
                for (_, text) in &missing {
                    if seen.insert(text.clone()) {
                        pending.push(text.clone());
                    }
                }
                let mut fetched: HashMap<String, Vec<f32>> = HashMap::new();
                for batch in pending.chunks(64) {
                    let r = self
                        .call(&spec, "/embed", json!({"model":spec,"input":batch}))
                        .await?;
                    let vectors: Vec<Vec<f32>> = serde_json::from_value(r["vectors"].clone())?;
                    ensure!(vectors.len() == batch.len(), "embedding count mismatch");
                    for (text, vec) in batch.iter().zip(vectors) {
                        if let Ok(mut cache) = self.embed_cache.lock() {
                            cache.insert(format!("{mid}\0{text}"), vec.clone());
                        }
                        fetched.insert(text.clone(), vec);
                    }
                }
                for (idx, text) in missing {
                    out[idx] = Some(
                        fetched
                            .get(&text)
                            .cloned()
                            .ok_or_else(|| anyhow::anyhow!("missing embedding vector"))?,
                    );
                }
            }
            return out
                .into_iter()
                .map(|v| v.ok_or_else(|| anyhow::anyhow!("missing embedding vector")))
                .collect();
        }
        Ok(texts.iter().map(|t| omni_kb::local_vector(t)).collect())
    }
}
