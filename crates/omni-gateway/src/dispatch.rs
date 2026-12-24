use super::*;
use omni_scheduler::{LocalPoolScheduler, SchedulerBackend};

impl App {
    pub(crate) fn worker_for(&self, spec: &Value) -> anyhow::Result<Value> {
        LocalPoolScheduler
            .rank(&self.db.list("nodes")?, spec, now())
            .into_iter()
            .next()
            .context("no compatible live worker")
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
        ensure!(
            response.status().is_success(),
            "worker {path} returned {}",
            response.status()
        );
        Ok(response)
    }
    pub(crate) async fn post(
        &self,
        node: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        let url = format!("{}{path}", field(node, "url")?.trim_end_matches('/'));
        let response = self
            .client
            .post(url)
            .bearer_auth(&self.worker)
            .json(body)
            .send()
            .await
            .map_err(|e| e.without_url())?;
        ensure!(
            response.status().is_success(),
            "worker {path} returned {}",
            response.status()
        );
        Ok(response)
    }
    async fn dispatch(
        &self,
        spec: &Value,
        path: &str,
        body: &Value,
    ) -> anyhow::Result<reqwest::Response> {
        let candidates = LocalPoolScheduler.rank(&self.db.list("nodes")?, spec, now());
        let mut last = anyhow::anyhow!("no compatible live worker");
        for mut node in candidates {
            match self.post(&node, path, body).await {
                Ok(r) => return Ok(r),
                Err(e) => {
                    if e.downcast_ref::<reqwest::Error>()
                        .is_some_and(|e| e.is_connect())
                    {
                        node["disabled_until"] = json!(now() + 10);
                        self.db.put("nodes", &node)?;
                    } else {
                        return Err(e);
                    }
                    last = e;
                }
            }
        }
        Err(last)
    }
    pub async fn call(&self, spec: &Value, path: &str, body: Value) -> anyhow::Result<Value> {
        Ok(self.dispatch(spec, path, &body).await?.json().await?)
    }
    pub async fn chat(&self, mut body: Value) -> anyhow::Result<reqwest::Response> {
        self.db.count("chat")?;
        let model = self.db.get("models", field(&body, "model")?)?;
        body["model"] = model.clone();
        let result = self.dispatch(&model, "/chat", &body).await;
        if result.is_err() {
            if let Some(id) = model["fallback_id"].as_str() {
                let fallback = self.db.get("models", id)?;
                body["model"] = fallback.clone();
                return self.dispatch(&fallback, "/chat", &body).await;
            }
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
