use super::*;
use axum::body::Bytes;
use axum::extract::Query;
use axum::response::sse::{Event, Sse};
use omni_orchestrator::Graph;
use std::collections::HashMap;
use std::convert::Infallible;
const CONFIG: [&str; 7] = [
    "models",
    "algorithms",
    "streams",
    "pipelines",
    "knowledge-bases",
    "apps",
    "webhooks",
];
fn check_kind(kind: &str) -> anyhow::Result<()> {
    ensure!(CONFIG.contains(&kind), "unknown resource");
    Ok(())
}
fn redact(kind: &str, mut v: Value) -> Value {
    if let Some(obj) = v.as_object_mut() {
        obj.remove("digest");
        obj.remove("secret");
        if kind == "deliveries" {
            obj.remove("payload");
        }
    }
    v
}
pub async fn list(State(app): State<App>, Path(kind): Path<String>) -> Api {
    if !matches!(
        kind.as_str(),
        "deliveries" | "events" | "nodes" | "runs" | "jobs"
    ) {
        check_kind(&kind)?
    }
    let rows = app
        .db
        .list(&kind)?
        .into_iter()
        .map(|r| redact(&kind, r))
        .collect::<Vec<_>>();
    Ok(Json(json!(rows)))
}
fn validate_slug(s: &str) -> anyhow::Result<()> {
    ensure!(
        !s.is_empty()
            && s.len() <= 128
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            && !matches!(s, "." | ".."),
        "invalid id"
    );
    Ok(())
}
fn validate_url(s: &str) -> anyhow::Result<()> {
    let u = reqwest::Url::parse(s)?;
    ensure!(
        matches!(u.scheme(), "http" | "https")
            && u.host().is_some()
            && u.username().is_empty()
            && u.password().is_none(),
        "invalid endpoint"
    );
    Ok(())
}
fn validate(app: &App, kind: &str, v: &mut Value) -> anyhow::Result<()> {
    field(v, "name")?;
    match kind {
        "apps" => {
            let scopes = v["scopes"].as_array().context("scopes")?;
            ensure!(
                !scopes.is_empty()
                    && scopes.iter().all(|s| matches!(
                        s.as_str(),
                        Some("chat" | "embed" | "kb" | "run" | "infer" | "jobs")
                    )),
                "invalid scope"
            );
            ensure!(
                (1..=10000).contains(&v["qps"].as_u64().unwrap_or(0)),
                "invalid qps"
            );
            if let Some(hook) = v["callback_id"].as_str() {
                app.db.get("webhooks", hook)?;
            }
        }
        "webhooks" => {
            validate_url(field(v, "url")?)?;
            ensure!(
                matches!(
                    field(v, "format")?,
                    "json" | "dingtalk" | "wecom" | "feishu"
                ),
                "unknown webhook format"
            );
            ensure!(v["events"].is_array(), "events must be a list");
        }
        "pipelines" => {
            Graph::parse(v)?;
        }
        "algorithms" | "models" => {
            let engine = field(v, "engine")?;
            ensure!(v.get("api_key").is_none(), "use key_env");
            if kind == "models" {
                let _: omni_core::ModelSpec = serde_json::from_value(v.clone())?;
                ensure!(
                    omni_hal::supported_model_engines().contains(&engine),
                    "unsupported model"
                );
                if let Some(s) = v["base_url"].as_str().filter(|s| !s.is_empty()) {
                    validate_url(s)?
                }
            } else {
                let _: omni_core::AlgorithmSpec = serde_json::from_value(v.clone())?;
                ensure!(
                    omni_hal::supported_cv_engines().contains(&engine),
                    "unsupported algorithm engine"
                );
                if matches!(engine, "http" | "triton") {
                    validate_url(field(v, "url")?)?;
                }
                if engine == "plugin" {
                    field(v, "plugin")?;
                }
            }
            if matches!(engine, "onnx" | "ultralytics") {
                field(v, "path")?;
            }
        }
        "knowledge-bases" => {
            if let Some(model) = v["embedding_model"].as_str().filter(|s| !s.is_empty()) {
                app.db.get("models", model)?;
            }
        }
        "streams" => {
            field(v, "url")?;
            app.db.get("pipelines", field(v, "pipeline_id")?)?;
            let algo = app.db.get("algorithms", field(v, "algorithm_id")?)?;
            v["running"] = json!(false);
            if v["engine"].is_null() {
                v["engine"] = algo["engine"].clone();
            }
            if v["region"].is_null() {
                v["region"] = json!("默认园区");
            }
            if v["mode"].is_null() {
                v["mode"] = json!("realtime");
            }
            for (k, d) in [("fps", 1.), ("cooldown", 10.), ("threshold", 0.5)] {
                if v[k].is_null() {
                    v[k] = json!(d);
                }
            }
        }
        _ => anyhow::bail!("bad resource"),
    }
    Ok(())
}
pub async fn upsert(
    State(app): State<App>,
    Path(kind): Path<String>,
    Json(mut v): Json<Value>,
) -> Api {
    check_kind(&kind)?;
    if !v.is_object() {
        return Err(anyhow::anyhow!("object expected").into());
    }
    let key = v["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(id);
    validate_slug(&key)?;
    v["id"] = json!(key);
    validate(&app, &kind, &mut v)?;
    v["created"] = json!(now());
    let mut is_new_app = true;
    if let Ok(old) = app.db.get(&kind, &key) {
        if kind == "streams" && old["running"] == true {
            return Err(anyhow::anyhow!("stop before editing").into());
        }
        if kind == "knowledge-bases" && old["embedding_model"] != v["embedding_model"] {
            return Err(
                anyhow::anyhow!("create a new knowledge base to change embedding model").into(),
            );
        }
        if kind == "webhooks" && v["secret"].is_null() {
            v["secret"] = old["secret"].clone();
        }
        if kind == "apps" {
            v["digest"] = old["digest"].clone();
            is_new_app = false;
        }
    }
    let api_key = format!("omni-{}", id());
    if kind == "apps" && is_new_app {
        v["digest"] = json!(auth::hash(&api_key));
    }
    app.db.put(&kind, &v)?;
    if kind == "streams"
        && let Some(entry) = ShardedStreamRegistry::from_db_value(&v)
    {
        app.streams.upsert(entry);
    }
    if kind == "apps" && is_new_app {
        v["key"] = json!(api_key);
    }
    Ok(Json(redact(&kind, v)))
}
pub async fn remove(State(app): State<App>, Path((kind, key)): Path<(String, String)>) -> Api {
    check_kind(&kind)?;
    if kind == "streams" && app.db.get(&kind, &key)?["running"] == true {
        return Err(anyhow::anyhow!("stop before deleting").into());
    }
    app.db.delete(&kind, &key)?;
    if kind == "streams" {
        app.streams.remove(&key);
    }
    Ok(Json(json!({"ok":true})))
}
pub async fn heartbeat(State(app): State<App>, Json(mut node): Json<Value>) -> Api {
    let key = field(&node, "id")?;
    validate_slug(key)?;
    validate_url(field(&node, "url")?)?;
    if let Ok(old) = app.db.get("nodes", key) {
        node["disabled_until"] = old["disabled_until"].clone();
    }
    node["seen"] = json!(now());
    app.db.put("nodes", &node)?;
    Ok(Json(json!({})))
}
pub async fn reload(State(app): State<App>) -> Api {
    let mut plugins = std::collections::BTreeSet::new();
    let mut found = false;
    for mut node in omni_scheduler::SchedulerBackend::rank(
        &omni_scheduler::LocalPoolScheduler,
        &app.db.list("nodes")?,
        &Value::Null,
        now(),
    ) {
        let r = app
            .post(&node, "/reload", &json!({}))
            .await?
            .json::<Value>()
            .await
            .context("plugins")?;
        for name in r["plugins"].as_array().context("plugin list")? {
            plugins.insert(name.as_str().context("name")?.to_owned());
        }
        node["plugins"] = r["plugins"].clone();
        app.db.put("nodes", &node)?;
        found = true;
    }
    if !found {
        return Err(Error::upstream(anyhow::anyhow!("no live worker")));
    }
    Ok(Json(json!({"plugins":plugins})))
}
pub async fn test(
    State(app): State<App>,
    Path(key): Path<String>,
    uri: axum::extract::OriginalUri,
    Json(input): Json<Value>,
) -> Api {
    let kind = if uri.path().starts_with("/api/v1/models/") {
        "models"
    } else {
        "algorithms"
    };
    let spec = app.db.get(kind, &key)?;
    Ok(Json(app.infer(&spec, &input).await?))
}
pub async fn deploy(
    State(app): State<App>,
    Path(key): Path<String>,
    uri: axum::extract::OriginalUri,
) -> Api {
    let mut spec = app.db.get("models", &key)?;
    let load = uri.path().ends_with("/load");
    let node = if let Some(n) = spec["deployed_on"].as_str() {
        app.db.get("nodes", n)?
    } else {
        app.worker_for(&spec)?
    };
    app.post(
        &node,
        if load { "/load" } else { "/unload" },
        &json!({"model":spec}),
    )
    .await?;
    spec["deployed_on"] = if load {
        node["id"].clone()
    } else {
        Value::Null
    };
    app.db.put("models", &spec)?;
    Ok(Json(spec))
}
pub async fn stream_action(
    State(app): State<App>,
    Path(key): Path<String>,
    uri: axum::extract::OriginalUri,
) -> Api {
    let _guard = app.stream_lock.lock().await;
    let mut s = app.db.get("streams", &key)?;
    let start = uri.path().ends_with("/start");
    if s["running"] == start {
        return Ok(Json(s));
    }
    if start {
        let algorithm = app.db.get("algorithms", field(&s, "algorithm_id")?)?;
        app.db.get("pipelines", field(&s, "pipeline_id")?)?;
        let node = app.worker_for(&algorithm)?;
        let mut body = s.clone();
        body["algorithm"] = algorithm;
        app.post(&node, "/streams/start", &body).await?;
        s["node_id"] = node["id"].clone();
    } else {
        let node = app.db.get("nodes", field(&s, "node_id")?)?;
        app.post(&node, "/streams/stop", &json!({"id":key})).await?;
    }
    s["running"] = json!(start);
    app.db.put("streams", &s)?;
    app.streams
        .set_running(&key, start, s["node_id"].as_str().map(str::to_owned));
    Ok(Json(s))
}
pub async fn push(
    State(app): State<App>,
    Path(key): Path<String>,
    uri: axum::extract::OriginalUri,
) -> Api {
    if uri.path().ends_with("/retry") {
        return Ok(Json(app.outbox.retry(&key)?));
    }
    Ok(Json(app.outbox.enqueue(
        &key,
        &json!({"id":id(),"event":"webhook.test","created":now(),"data":{"ok":true}}),
    )?))
}
pub async fn rotate_app(State(app): State<App>, Path(key): Path<String>) -> Api {
    let mut item = app.db.get("apps", &key)?;
    let api_key = format!("omni-{}", id());
    item["digest"] = json!(auth::hash(&api_key));
    item["rotated_at"] = json!(now());
    app.db.put("apps", &item)?;
    item["key"] = json!(api_key);
    Ok(Json(redact("apps", item)))
}
pub async fn ping_node(State(app): State<App>, Path(key): Path<String>) -> Api {
    let node = app.db.get("nodes", &key)?;
    let started = std::time::Instant::now();
    app.get(&node, "/health").await.map_err(Error::upstream)?;
    Ok(Json(json!({
        "ok": true,
        "node_id": key,
        "latency_ms": started.elapsed().as_millis() as u64,
    })))
}
pub async fn stream_snapshot(State(app): State<App>, Path(key): Path<String>) -> Api {
    let s = app.db.get("streams", &key)?;
    if s["running"] != true {
        return Ok(Json(json!({"id": key, "running": false})));
    }
    let Some(node_id) = s["node_id"].as_str() else {
        return Ok(Json(
            json!({"id": key, "running": true, "image": null, "detections": []}),
        ));
    };
    let node = app.db.get("nodes", node_id)?;
    match app.get(&node, &format!("/streams/{key}/snapshot")).await {
        Ok(resp) => Ok(Json(
            resp.json::<Value>().await.map_err(anyhow::Error::from)?,
        )),
        Err(_) => Ok(Json(
            json!({"id": key, "running": true, "image": null, "detections": []}),
        )),
    }
}
pub async fn events(State(app): State<App>) -> Response {
    let mut rx = app.events.subscribe();
    Sse::new(async_stream::stream! {
    loop{match rx.recv().await{
    Ok(e)=>yield Ok::<_,Infallible>(Event::default().data(e.to_string())),
    Err(broadcast::error::RecvError::Lagged(_))=>continue,
    Err(_)=>break
    }}
    })
    .keep_alive(Default::default())
    .into_response()
}
fn validate_weight_name(name: &str) -> anyhow::Result<String> {
    let trimmed = name.trim();
    ensure!(
        !trimmed.is_empty()
            && trimmed.len() <= 128
            && !trimmed.contains('/')
            && !trimmed.contains('\\')
            && !trimmed.starts_with('.')
            && trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
        "invalid weight filename"
    );
    let lower = trimmed.to_ascii_lowercase();
    let allowed = [
        ".onnx", ".pt", ".pth", ".engine", ".plan", ".om", ".rknn", ".bmodel", ".mindir", ".ms",
        ".xml", ".pdmodel", ".bin", ".mm",
    ];
    ensure!(
        allowed.iter().any(|ext| lower.ends_with(ext)),
        "unsupported weight file extension"
    );
    Ok(trimmed.to_owned())
}
fn live_workers(app: &App) -> anyhow::Result<Vec<Value>> {
    Ok(omni_scheduler::SchedulerBackend::rank(
        &omni_scheduler::LocalPoolScheduler,
        &app.db.list("nodes")?,
        &Value::Null,
        now(),
    ))
}
pub async fn list_weights(State(app): State<App>) -> Api {
    let workers = live_workers(&app)?;
    let mut merged: std::collections::BTreeMap<String, Value> = Default::default();
    for node in workers {
        let Ok(resp) = app.get(&node, "/weights").await else {
            continue;
        };
        let Ok(body) = resp.json::<Value>().await else {
            continue;
        };
        if let Some(items) = body["weights"].as_array() {
            for item in items {
                if let Some(name) = item["name"].as_str() {
                    merged
                        .entry(name.to_owned())
                        .or_insert_with(|| item.clone());
                }
            }
        }
    }
    Ok(Json(
        json!({"weights": merged.into_values().collect::<Vec<_>>()}),
    ))
}
pub async fn upload_weight(
    State(app): State<App>,
    Query(params): Query<HashMap<String, String>>,
    body: Bytes,
) -> Api {
    let raw_name = params
        .get("name")
        .map(String::as_str)
        .context("missing name query parameter")?;
    let name = validate_weight_name(raw_name)?;
    if body.is_empty() {
        return Err(anyhow::anyhow!("empty weight file").into());
    }
    let workers = live_workers(&app)?;
    if workers.is_empty() {
        return Err(Error::upstream(anyhow::anyhow!("no live worker")));
    }
    let mut last_result = Value::Null;
    for node in workers {
        let base = field(&node, "url")?.trim_end_matches('/');
        let response = app
            .client
            .post(format!("{base}/weights"))
            .query(&[("name", &name)])
            .bearer_auth(&app.worker)
            .header("content-type", "application/octet-stream")
            .body(body.clone())
            .send()
            .await
            .map_err(|e| Error::upstream(e.without_url().into()))?;
        if !response.status().is_success() {
            let status = response.status();
            let detail = response.text().await.unwrap_or_default();
            return Err(Error::upstream(anyhow::anyhow!(
                "worker upload failed ({status}): {detail}"
            )));
        }
        last_result = response
            .json::<Value>()
            .await
            .map_err(|e| Error::upstream(e.into()))?;
    }
    Ok(Json(last_result))
}
pub async fn delete_weight(State(app): State<App>, Path(name): Path<String>) -> Api {
    let safe = validate_weight_name(&name)?;
    let workers = live_workers(&app)?;
    if workers.is_empty() {
        return Err(Error::upstream(anyhow::anyhow!("no live worker")));
    }
    let mut deleted = false;
    for node in workers {
        let base = field(&node, "url")?.trim_end_matches('/');
        let response = app
            .client
            .delete(format!("{base}/weights/{safe}"))
            .bearer_auth(&app.worker)
            .send()
            .await
            .map_err(|e| Error::upstream(e.without_url().into()))?;
        if response.status().is_success() {
            deleted = true;
        }
    }
    if !deleted {
        return Err(anyhow::anyhow!("weight file not found").into());
    }
    Ok(Json(json!({"ok": true, "name": safe})))
}
