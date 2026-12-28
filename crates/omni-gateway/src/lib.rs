mod admin;
mod alerts;
mod app_requests;
mod artifacts;
mod auth;
mod cluster;
mod devices;
mod dispatch;
mod flows;
mod flywheel;
mod idempotency;
pub mod logging;
mod logs_api;
mod open_api;
mod protocol;
mod reconciler;
mod spec;
#[cfg(test)]
mod tests;

use anyhow::{Context, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, Request, State},
    http::{HeaderName, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
};
use omni_core::{field, id, now};
use omni_scheduler::ShardedStreamRegistry;
use omni_storage::{AppUsageDelta, MetadataStore, Sqlite};
use omni_webhook::Outbox;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Mutex, RwLock, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Notify, Semaphore, broadcast};
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use tracing::Instrument;

type Api = Result<Json<Value>, Error>;
type AppCache = Arc<RwLock<(u64, Option<HashMap<String, Value>>)>>;
type SessionCacheEntry = (String, u64, Instant);
type SessionCache = Arc<RwLock<HashMap<String, SessionCacheEntry>>>;

/// Per-stream async mutex registry so slow start/stop RPCs for one stream never block others.
#[derive(Default)]
pub(crate) struct StreamLocks {
    inner: Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>,
}

impl StreamLocks {
    pub async fn lock_for(&self, key: &str) -> tokio::sync::OwnedMutexGuard<()> {
        let arc = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.get(key).and_then(Weak::upgrade) {
                existing
            } else {
                if guard.len() > 512 {
                    guard.retain(|_, w| w.strong_count() > 0);
                }
                let created = Arc::new(tokio::sync::Mutex::new(()));
                guard.insert(key.to_owned(), Arc::downgrade(&created));
                created
            }
        };
        arc.lock_owned().await
    }
}
#[derive(Debug)]
struct Error(StatusCode, String);
impl Error {
    fn upstream(e: anyhow::Error) -> Self {
        Self(StatusCode::BAD_GATEWAY, e.to_string())
    }
}
impl From<anyhow::Error> for Error {
    fn from(e: anyhow::Error) -> Self {
        let is_no_worker = e.downcast_ref::<dispatch::NoWorkerError>().is_some();
        let worker_http_status = e
            .downcast_ref::<dispatch::WorkerHttpError>()
            .map(|w| w.status);
        let is_upstream =
            worker_http_status.is_some() || e.downcast_ref::<reqwest::Error>().is_some();
        let msg = format!("{e:#}");
        Self(
            if is_no_worker {
                StatusCode::SERVICE_UNAVAILABLE
            } else if worker_http_status == Some(StatusCode::BAD_REQUEST) {
                StatusCode::BAD_REQUEST
            } else if is_upstream {
                StatusCode::BAD_GATEWAY
            } else if msg.ends_with("not found") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_REQUEST
            },
            msg,
        )
    }
}
impl IntoResponse for Error {
    fn into_response(self) -> Response {
        let mut err = json!({"type": auth::error_type(self.0), "message": self.1});
        if let Some(rid) = logging::current_request_id() {
            err["request_id"] = json!(rid);
        }
        (self.0, Json(json!({"type": "error", "error": err}))).into_response()
    }
}

#[derive(Clone)]
pub(crate) struct LoggedPrincipal(pub String);

fn is_quiet_path(path: &str) -> bool {
    path == "/health"
        || path == "/metrics"
        || path.starts_with("/api/v1/logs")
        || path.starts_with("/api/v1/evidence/")
        || path == "/api/v1/streams/multiplex"
        || path.ends_with("/snapshot")
        || path.ends_with("/mjpeg")
        || path.ends_with("/events")
        || path == "/internal/heartbeat"
}

async fn request_trace(req: Request, next: Next) -> Response {
    let incoming = req
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .and_then(logging::sanitize_request_id);
    let rid = incoming.unwrap_or_else(logging::new_request_id);
    let method = req.method().clone();
    let path = req.uri().path().to_owned();
    let start = Instant::now();
    let span = tracing::info_span!(
        "http",
        request_id = %rid,
        method = %method,
        path = %path,
    );

    let mut response = logging::CURRENT_REQUEST_ID
        .scope(rid.clone(), next.run(req).instrument(span.clone()))
        .await;

    let elapsed_ms = start.elapsed().as_millis() as u64;
    let status = response.status();
    let principal = response
        .extensions()
        .get::<LoggedPrincipal>()
        .map(|p| p.0.clone())
        .unwrap_or_else(|| "-".to_owned());

    if let Ok(val) = HeaderValue::from_str(&rid) {
        response
            .headers_mut()
            .insert(HeaderName::from_static("x-request-id"), val);
    }

    let _enter = span.enter();
    if status.is_server_error() {
        tracing::error!(
            method = %method,
            path = %path,
            status = status.as_u16(),
            latency_ms = elapsed_ms,
            principal = %principal,
            "HTTP request failed"
        );
    } else if status.is_client_error() {
        tracing::warn!(
            method = %method,
            path = %path,
            status = status.as_u16(),
            latency_ms = elapsed_ms,
            principal = %principal,
            "HTTP request rejected"
        );
    } else if is_quiet_path(&path) && elapsed_ms < 1000 {
        tracing::debug!(
            method = %method,
            path = %path,
            status = status.as_u16(),
            latency_ms = elapsed_ms,
            principal = %principal,
            "HTTP request completed"
        );
    } else if elapsed_ms >= 1000 {
        tracing::warn!(
            method = %method,
            path = %path,
            status = status.as_u16(),
            latency_ms = elapsed_ms,
            principal = %principal,
            "slow HTTP request completed"
        );
    } else {
        tracing::info!(
            method = %method,
            path = %path,
            status = status.as_u16(),
            latency_ms = elapsed_ms,
            principal = %principal,
            "HTTP request completed"
        );
    }
    response
}

#[derive(Clone)]
pub struct App {
    db: Sqlite,
    worker: String,
    jwt_secret: String,
    session_ttl_sec: u64,
    public_base_url: Option<String>,
    evidence_signing_key: String,
    evidence_url_ttl_sec: u64,
    client: reqwest::Client,
    stream_client: reqwest::Client,
    outbox: Outbox,
    bg_started: Arc<AtomicBool>,
    events: broadcast::Sender<Value>,
    buckets: Arc<Mutex<HashMap<String, auth::Bucket>>>,
    login_buckets: Arc<Mutex<HashMap<String, auth::Bucket>>>,
    usage_buffer: Arc<Mutex<HashMap<(String, String), AppUsageDelta>>>,
    app_cache: AppCache,
    session_cache: SessionCache,
    stream_locks: Arc<StreamLocks>,
    bg_semaphore: Arc<Semaphore>,
    vlm_semaphore: Arc<Semaphore>,
    vlm_backfill_inflight: Arc<Mutex<HashSet<String>>>,
    foreground_llm_inflight: Arc<AtomicUsize>,
    foreground_llm_notify: Arc<Notify>,
    active_stream_pipelines: Arc<Mutex<HashSet<String>>>,
    trigger_queue: Arc<flows::TriggerQueue>,
    streams: ShardedStreamRegistry,
    sim_streams: ShardedStreamRegistry,
    artifacts: artifacts::ArtifactStore,
    embed_cache: Arc<Mutex<dispatch::EmbedCache>>,
    rerank_cache: Arc<Mutex<alerts::RerankCache>>,
    alert_text_cache: Arc<RwLock<alerts::AlertTextCache>>,
    vlm_review_cache: Arc<Mutex<flows::VlmReviewCache>>,
    vlm_review_locks: Arc<StreamLocks>,
    logs: logging::LogHub,
    started_at: u64,
}
impl App {
    pub fn new(path: &str, admin_password: String, worker: String) -> anyhow::Result<Self> {
        Self::new_with_logs(
            path,
            "admin".into(),
            admin_password,
            worker,
            logging::LogHub::default(),
        )
    }
    pub fn new_with_logs(
        path: &str,
        admin_user: String,
        admin_password: String,
        worker: String,
        logs: logging::LogHub,
    ) -> anyhow::Result<Self> {
        let admin_user = admin_user.trim().to_owned();
        ensure!(
            !admin_user.is_empty()
                && !admin_password.trim().is_empty()
                && !worker.trim().is_empty(),
            "admin_user, admin_password and worker token are required"
        );
        let db = Sqlite::open(path)?;
        let salt = id();
        let pw_hash = auth::hash_password(&admin_password, &salt);
        let _ = db.ensure_admin_user(&admin_user, &salt, &pw_hash, now())?;

        let evidence_signing_key = std::env::var("OMNI_EVIDENCE_SIGNING_KEY")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                if let Ok(row) = db.get("meta", "evidence_signing_key")
                    && let Some(k) = row["key"].as_str().filter(|s| !s.is_empty())
                {
                    return k.to_owned();
                }
                let generated = format!("evk_{}{}", id(), id());
                let _ = db.put(
                    "meta",
                    &json!({"id": "evidence_signing_key", "key": generated, "created": now()}),
                );
                generated
            });
        let public_base_url = std::env::var("OMNI_PUBLIC_BASE_URL")
            .ok()
            .map(|v| v.trim().trim_end_matches('/').to_owned())
            .filter(|v| !v.is_empty());
        let evidence_url_ttl_sec = std::env::var("OMNI_EVIDENCE_URL_TTL_SEC")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(3600)
            .clamp(60, 86_400);
        let jwt_secret = std::env::var("OMNI_JWT_SECRET")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                if let Ok(row) = db.get("meta", "jwt_signing_key")
                    && let Some(k) = row["key"].as_str().filter(|s| !s.is_empty())
                {
                    return k.to_owned();
                }
                let generated = format!("jwt_{}{}", id(), id());
                let _ = db.put(
                    "meta",
                    &json!({"id": "jwt_signing_key", "key": generated, "created": now()}),
                );
                generated
            });
        let session_ttl_sec = std::env::var("OMNI_SESSION_TTL_SEC")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(auth::DEFAULT_SESSION_TTL_SEC)
            .clamp(300, 365 * 86_400);

        let artifacts = artifacts::ArtifactStore::new(path)?;
        let vlm_concurrency = std::env::var("OMNI_VLM_CONCURRENCY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 32);
        let app = Self {
            outbox: Outbox::new(db.clone()),
            bg_started: Arc::new(AtomicBool::new(false)),
            db,
            worker,
            jwt_secret,
            session_ttl_sec,
            public_base_url,
            evidence_signing_key,
            evidence_url_ttl_sec,
            client: reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(4))
                .timeout(Duration::from_secs(180))
                .build()?,
            stream_client: reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(4))
                .read_timeout(Duration::from_secs(180))
                .build()?,
            events: broadcast::channel(256).0,
            buckets: Default::default(),
            login_buckets: Default::default(),
            usage_buffer: Default::default(),
            app_cache: Arc::new(RwLock::new((0, None))),
            session_cache: Arc::new(RwLock::new(HashMap::new())),
            stream_locks: Default::default(),
            bg_semaphore: Arc::new(Semaphore::new(32)),
            vlm_semaphore: Arc::new(Semaphore::new(vlm_concurrency)),
            vlm_backfill_inflight: Default::default(),
            foreground_llm_inflight: Arc::new(AtomicUsize::new(0)),
            foreground_llm_notify: Arc::new(Notify::new()),
            active_stream_pipelines: Default::default(),
            trigger_queue: Arc::new(flows::TriggerQueue::default()),
            streams: ShardedStreamRegistry::new(),
            sim_streams: ShardedStreamRegistry::new(),
            artifacts,
            embed_cache: Default::default(),
            rerank_cache: Default::default(),
            alert_text_cache: Arc::new(RwLock::new(alerts::AlertTextCache::default())),
            vlm_review_cache: Default::default(),
            vlm_review_locks: Default::default(),
            logs,
            started_at: now(),
        };
        app.seed()?;
        app.ensure_vlm_and_disable_aliyun()?;
        app.hydrate_streams()?;
        Ok(app)
    }
    pub(crate) fn disabled_engines(&self) -> HashSet<String> {
        if let Ok(row) = self.db.get("meta", "disabled_engines")
            && let Some(arr) = row["engines"].as_array()
        {
            return arr
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect();
        }
        omni_hal::default_disabled_engines()
            .iter()
            .map(|s| (*s).to_owned())
            .collect()
    }
    pub(crate) fn set_engine_disabled(
        &self,
        engine_id: &str,
        disabled: bool,
    ) -> anyhow::Result<HashSet<String>> {
        let mut set = self.disabled_engines();
        if disabled {
            set.insert(engine_id.to_owned());
        } else {
            set.remove(engine_id);
        }
        let mut list: Vec<String> = set.iter().cloned().collect();
        list.sort();
        self.db
            .put("meta", &json!({"id": "disabled_engines", "engines": list}))?;
        Ok(set)
    }
    pub(crate) fn ensure_engine_enabled_for_model(&self, model: &Value) -> anyhow::Result<()> {
        let disabled_engines = self.disabled_engines();
        let engine = model["engine"].as_str().unwrap_or_default();
        if disabled_engines.contains(engine) {
            anyhow::bail!("engine '{engine}' is disabled");
        }
        if disabled_engines.contains("dashscope") && omni_hal::is_aliyun_model(model) {
            anyhow::bail!("Alibaba Cloud (DashScope) provider is disabled");
        }
        Ok(())
    }
    pub(crate) fn is_model_disabled(&self, model: &Value) -> bool {
        if model["disabled"].as_bool() == Some(true) {
            return true;
        }
        self.ensure_engine_enabled_for_model(model).is_err()
    }
    pub(crate) fn ensure_model_enabled(&self, model: &Value) -> anyhow::Result<()> {
        let mid = model["id"].as_str().unwrap_or("unknown");
        if model["disabled"].as_bool() == Some(true) {
            anyhow::bail!("model '{mid}' is disabled");
        }
        self.ensure_engine_enabled_for_model(model)
    }
    pub(crate) fn ensure_model_supports_vision(&self, model: &Value) -> anyhow::Result<()> {
        let mid = model["id"].as_str().unwrap_or("unknown");
        let mtype = model["type"].as_str().unwrap_or("");
        if !model_supports_vision(model) {
            anyhow::bail!(
                "模型 '{mid}'（type='{mtype}'）不支持图片/视觉输入，请切换至支持视觉的多模态模型（VLM）"
            );
        }
        Ok(())
    }
    fn ensure_vlm_and_disable_aliyun(&self) -> anyhow::Result<()> {
        if self.db.get("meta", "aliyun_disabled_v1").is_ok() {
            return Ok(());
        }
        let mut disabled_engines = self.disabled_engines();
        disabled_engines.insert("dashscope".to_owned());
        let mut engine_list: Vec<String> = disabled_engines.into_iter().collect();
        engine_list.sort();
        self.db.put(
            "meta",
            &json!({"id": "disabled_engines", "engines": engine_list}),
        )?;

        let mut aliyun_model_ids = HashSet::new();
        for mut m in self.db.list("models")? {
            if omni_hal::is_aliyun_model(&m) {
                if let Some(mid) = m["id"].as_str() {
                    aliyun_model_ids.insert(mid.to_owned());
                }
                if m["disabled"] != json!(true) {
                    m["disabled"] = json!(true);
                    self.db.put("models", &m)?;
                }
            }
        }

        if self.db.get("models", "ollama-qwen3-vl").is_err() {
            self.db.put(
                "models",
                &json!({
                    "id": "ollama-qwen3-vl",
                    "engine": "ollama",
                    "type": "vlm",
                    "model": "qwen3-vl:2b",
                    "base_url": "http://172.16.19.79:11434/v1",
                    "name": "Qwen3-VL 2B 视觉大模型 (172.16.19.79)",
                    "fallback_id": "local-vlm",
                    "disabled": false,
                    "created": now()
                }),
            )?;
        }
        if self.db.get("models", "ollama-qwen25-14b").is_err() {
            self.db.put(
                "models",
                &json!({
                    "id": "ollama-qwen25-14b",
                    "engine": "ollama",
                    "type": "llm",
                    "model": "qwen2.5:14b-instruct",
                    "base_url": "http://172.16.19.79:11434/v1",
                    "name": "Qwen2.5 14B 大模型 (172.16.19.79)",
                    "fallback_id": "local-vlm",
                    "disabled": false,
                    "created": now()
                }),
            )?;
        }

        if !aliyun_model_ids.is_empty() {
            for mut p in self.db.list("pipelines")? {
                let mut changed = false;
                if let Some(nodes) = p["nodes"].as_array_mut() {
                    for n in nodes {
                        let ntype = n["type"].as_str().unwrap_or_default();
                        let cur_model = n["model"].as_str().unwrap_or_default();
                        if aliyun_model_ids.contains(cur_model) {
                            if ntype == "vlm_analyze" {
                                n["model"] = json!("ollama-qwen3-vl");
                                changed = true;
                            } else if ntype == "llm_reason" {
                                n["model"] = json!("ollama-qwen25-14b");
                                changed = true;
                            }
                        }
                    }
                }
                if changed {
                    self.db.put("pipelines", &p)?;
                }
            }
            for mut kb in self.db.list("knowledge-bases")? {
                if let Some(emb) = kb["embedding_model"].as_str()
                    && aliyun_model_ids.contains(emb)
                {
                    kb["embedding_model"] = Value::Null;
                    self.db.put("knowledge-bases", &kb)?;
                }
            }
        }

        self.db.put(
            "meta",
            &json!({"id": "aliyun_disabled_v1", "applied_at": now()}),
        )
    }
    pub fn log_hub(&self) -> &logging::LogHub {
        &self.logs
    }
    pub fn flush_counters(&self) -> anyhow::Result<()> {
        let _ = self.flush_usage();
        self.db.flush_counters()
    }
    pub(crate) fn invalidate_app_cache(&self) {
        if let Ok(mut cache) = self.app_cache.write() {
            cache.0 = cache.0.wrapping_add(1);
            cache.1 = None;
        }
    }
    fn hydrate_streams(&self) -> anyhow::Result<()> {
        let ts = now();
        let online_nodes: HashSet<String> = self
            .db
            .list("nodes")?
            .into_iter()
            .filter(|n| {
                ts.saturating_sub(n["seen"].as_u64().unwrap_or_default()) <= 30
                    && n["disabled_until"].as_u64().unwrap_or_default() <= ts
            })
            .filter_map(|n| n["id"].as_str().map(str::to_owned))
            .collect();
        let mut rows = self.db.list("streams")?;
        for s in &mut rows {
            if s["running"] == true {
                let node_online = s["node_id"]
                    .as_str()
                    .is_some_and(|nid| online_nodes.contains(nid));
                if !node_online {
                    s["running"] = json!(false);
                    s["node_id"] = Value::Null;
                    self.db.put("streams", s)?;
                }
            }
        }
        let entries = rows
            .iter()
            .filter_map(ShardedStreamRegistry::from_db_value)
            .collect::<Vec<_>>();
        self.streams.batch_upsert(entries);
        Ok(())
    }
    fn seed(&self) -> anyhow::Result<()> {
        use omni_kb::{SqliteHybridVectorStore, VectorStore, local_vector};
        for mut job in self.db.list("jobs")? {
            if job["status"] == "pending" {
                job["status"] = json!("failed");
                job["error"] = json!("server restarted");
                self.db.put("jobs", &job)?;
            }
        }
        if self.db.get("meta", "seed").is_ok() {
            return Ok(());
        }
        self.db.put(
            "models",
            &json!({"id":"demo","engine":"mock","name":"本地演示模型","type":"llm","disabled":false,"created":now()}),
        )?;
        self.db.put(
            "models",
            &json!({"id":"local-vlm","engine":"local_vision","name":"内置工业视觉复核大模型","type":"vlm","disabled":false,"created":now()}),
        )?;
        self.db.put(
            "models",
            &json!({
                "id": "ollama-qwen3-vl",
                "engine": "ollama",
                "type": "vlm",
                "model": "qwen3-vl:2b",
                "base_url": "http://172.16.19.79:11434/v1",
                "name": "Qwen3-VL 2B 视觉大模型 (172.16.19.79)",
                "fallback_id": "local-vlm",
                "disabled": false,
                "created": now()
            }),
        )?;
        self.db.put(
            "models",
            &json!({
                "id": "ollama-qwen25-14b",
                "engine": "ollama",
                "type": "llm",
                "model": "qwen2.5:14b-instruct",
                "base_url": "http://172.16.19.79:11434/v1",
                "name": "Qwen2.5 14B 大模型 (172.16.19.79)",
                "fallback_id": "local-vlm",
                "disabled": false,
                "created": now()
            }),
        )?;
        self.db.put(
            "meta",
            &json!({"id":"disabled_engines","engines":omni_hal::default_disabled_engines()}),
        )?;
        self.db.put(
            "algorithms",
            &json!({"id":"detector","engine":"mock","name":"演示目标检测","created":now()}),
        )?;
        self.db.put(
            "algorithms",
            &json!({"id":"yolo-industrial","engine":"onnx","path":"weights/yolov8n.onnx","name":"YOLOv8n 工业通用检测","threshold":0.28,"annotate":true,"created":now()}),
        )?;
        self.db.put(
            "algorithms",
            &json!({"id":"ascend-detector","engine":"ascend_cann","path":"weights/yolov8n.onnx","name":"华为昇腾 CANN 国产视觉检测","precision":"fp16","threshold":0.28,"annotate":true,"created":now()}),
        )?;
        self.db.put(
            "algorithms",
            &json!({"id":"rknn-edge","engine":"rknn","path":"weights/yolov8n.onnx","name":"瑞芯微 RKNN 边缘盒检测","precision":"int8","threshold":0.28,"annotate":true,"created":now()}),
        )?;
        self.db.put(
            "algorithms",
            &json!({"id":"ppe-inspector","engine":"plugin","plugin":"ppe_safety","name":"安全帽与劳保合规检测","threshold":0.28,"annotate":true,"created":now()}),
        )?;
        self.db.put(
            "algorithms",
            &json!({"id":"traffic-counter","engine":"plugin","plugin":"traffic_count","name":"智慧交通车流与拥堵统计","threshold":0.28,"annotate":true,"created":now()}),
        )?;
        self.db.put(
            "algorithms",
            &json!({"id":"defect-scanner","engine":"plugin","plugin":"defect_inspect","name":"工业产线表面缺陷检测","annotate":true,"created":now()}),
        )?;
        self.db.put(
            "knowledge-bases",
            &json!({"id":"sop","name":"安防与质检 SOP","created":now()}),
        )?;
        let store = SqliteHybridVectorStore(self.db.clone());
        if store.chunks("sop")?.is_empty() {
            for (title, content) in [
                (
                    "安防应急处置 SOP",
                    "人员入侵 person detected in monitored area，通知值守人员复核区域权限，保留告警记录。发现烟火，按现场预案报告并组织疏散。",
                ),
                (
                    "工业质检标准",
                    "质检发现缺陷，应记录批次和缺陷等级，隔离不合格品并安排复检。",
                ),
            ] {
                store.add(
                    "sop",
                    &id(),
                    title,
                    &[content.into()],
                    &[local_vector(content)],
                )?;
            }
        }
        for p in omni_orchestrator::templates() {
            self.db.put("pipelines", &p)?;
        }
        for s in [
            json!({
                "id": "cam-plaza",
                "name": "园区主通道安防监控",
                "url": "sample://cctv_pedestrians.mp4",
                "fps": 2.0,
                "threshold": 0.35,
                "cooldown": 15.0,
                "analysis_mode": "hybrid",
                "detect_mode": "small_model",
                "engine": "onnx",
                "engine_config": {"engine": "onnx", "weight": "weights/yolov8n.onnx", "device": "auto", "precision": "fp32", "threshold": 0.28},
                "plugins": [
                    {"plugin": "object_detect", "enabled": true, "classes": ["person", "car"], "threshold": 0.30},
                    {"plugin": "intrusion", "enabled": true, "classes": ["person"], "threshold": 0.35}
                ],
                "vlm_review": {
                    "model": "ollama-qwen3-vl",
                    "prompt": "",
                    "trigger_strategy": "gray_zone",
                    "low_threshold": 0.35,
                    "high_threshold": 0.80,
                    "trigger_labels": [],
                    "evidence_mode": "all",
                    "max_crops": 3,
                    "pad_ratio": 0.15,
                    "decision_mode": "vlm_veto",
                    "vlm_weight": 0.6,
                    "consensus_threshold": 0.6
                },
                "algorithm_id": "",
                "pipeline_id": "",
                "region": "华北园区",
                "mode": "realtime",
                "running": false,
                "annotate": true,
                "created": now()
            }),
            json!({
                "id": "cam-factory",
                "name": "工业车间安全作业区",
                "url": "sample://worker_safety.mp4",
                "fps": 2.0,
                "threshold": 0.35,
                "cooldown": 15.0,
                "analysis_mode": "hybrid",
                "detect_mode": "small_model",
                "engine": "onnx",
                "engine_config": {"engine": "onnx", "weight": "weights/yolov8n.onnx", "device": "auto", "precision": "fp32", "threshold": 0.25},
                "plugins": [
                    {"plugin": "ppe_safety", "enabled": true, "classes": ["no_helmet", "no_vest"], "threshold": 0.28},
                    {"plugin": "fire_smoke", "enabled": true, "classes": ["fire", "smoke"], "threshold": 0.45}
                ],
                "vlm_review": {
                    "model": "ollama-qwen3-vl",
                    "prompt": "",
                    "trigger_strategy": "always",
                    "low_threshold": 0.35,
                    "high_threshold": 0.80,
                    "trigger_labels": [],
                    "evidence_mode": "full_and_crops",
                    "max_crops": 3,
                    "pad_ratio": 0.15,
                    "decision_mode": "vlm_veto",
                    "vlm_weight": 0.6,
                    "consensus_threshold": 0.6
                },
                "algorithm_id": "",
                "pipeline_id": "",
                "region": "华东工厂",
                "mode": "realtime",
                "running": false,
                "annotate": true,
                "created": now()
            }),
            json!({
                "id": "cam-conveyor",
                "name": "工业产线实时质检",
                "url": "sample://factory_conveyor.mp4",
                "fps": 2.0,
                "threshold": 0.35,
                "cooldown": 15.0,
                "analysis_mode": "small_only",
                "detect_mode": "small_model",
                "engine": "onnx",
                "engine_config": {"engine": "onnx", "weight": "weights/yolov8n.onnx", "device": "auto", "precision": "fp32", "threshold": 0.28},
                "plugins": [
                    {"plugin": "defect_inspect", "enabled": true, "classes": ["scratch", "surface_anomaly"], "threshold": 0.40}
                ],
                "algorithm_id": "",
                "pipeline_id": "",
                "region": "华东工厂",
                "mode": "realtime",
                "running": false,
                "annotate": true,
                "created": now()
            }),
        ] {
            self.db.put("streams", &s)?;
        }
        self.db.put("meta", &json!({"id":"seed"}))
    }
    pub fn router(self, web: &str) -> Router {
        if self
            .bg_started
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            tokio::spawn(self.outbox.clone().run(self.client.clone()));
            reconciler::start_background_tasks(self.clone());
        }
        let weights = Router::new()
            .route(
                "/api/v1/weights",
                get(admin::list_weights).post(admin::upload_weight),
            )
            .route("/api/v1/weights/{name}", delete(admin::delete_weight))
            .layer(DefaultBodyLimit::max(artifacts::MAX_WEIGHT_BYTES))
            .route_layer(middleware::from_fn_with_state(self.clone(), auth::guard));
        let protected = Router::new()
            .route("/api/v1/auth/me", get(auth::me))
            .route("/api/v1/auth/password", post(auth::change_password))
            .route("/api/v1/chat/completions", post(protocol::chat))
            .route("/api/v1/messages", post(protocol::chat))
            .route("/api/v1/embeddings", post(protocol::embed))
            .route("/api/v1/jobs", get(open_api::list_jobs).post(flows::job))
            .route("/api/v1/jobs/{id}", get(flows::status))
            .route("/api/v1/app-requests", get(app_requests::list_requests))
            .route(
                "/api/v1/app-requests/{id}/approve",
                post(app_requests::approve_request),
            )
            .route(
                "/api/v1/app-requests/{id}/reject",
                post(app_requests::reject_request),
            )
            .route("/api/v1/apps/{id}/usage", get(admin::app_usage))
            .route(
                "/api/v1/deliveries/retry-failed",
                post(admin::retry_failed_deliveries),
            )
            .route("/api/v1/bootstrap", get(cluster::bootstrap))
            .route(
                "/api/v1/evidence/{alert_id}/{filename}",
                get(artifacts::serve_evidence),
            )
            .route("/api/v1/alerts", get(alerts::list_alerts))
            .route("/api/v1/alerts/stats", get(alerts::alert_stats))
            .route("/api/v1/alerts/search", post(alerts::search_alerts))
            .route("/api/v1/alerts/reindex", post(alerts::reindex_alerts))
            .route("/api/v1/alerts/batch-triage", post(alerts::batch_triage))
            .route("/api/v1/alerts/{id}", get(alerts::get_alert))
            .route("/api/v1/alerts/{id}/triage", post(alerts::triage_alert))
            .route("/api/v1/flywheel/samples", get(flywheel::list_samples))
            .route(
                "/api/v1/flywheel/samples/{id}",
                delete(flywheel::delete_sample),
            )
            .route(
                "/api/v1/flywheel/memories",
                get(flywheel::list_memories).post(flywheel::upsert_memory),
            )
            .route(
                "/api/v1/flywheel/memories/{id}",
                delete(flywheel::delete_memory),
            )
            .route("/api/v1/flywheel/export", get(flywheel::export_dataset))
            .route("/api/v1/logs", get(logs_api::list_logs))
            .route("/api/v1/logs/stream", get(logs_api::stream_logs))
            .route(
                "/api/v1/logs/level",
                get(logs_api::get_log_level).put(logs_api::set_log_level),
            )
            .route("/api/v1/diagnostics", get(logs_api::diagnostics))
            .route("/api/v1/engines", get(cluster::engines))
            .route(
                "/api/v1/engines/{id}/status",
                post(cluster::set_engine_status),
            )
            .route("/api/v1/plugins", get(cluster::list_plugins))
            .route(
                "/api/v1/plugins/{name}",
                put(cluster::save_plugin).delete(cluster::delete_plugin),
            )
            .route("/api/v1/cluster/overview", get(cluster::overview))
            .route(
                "/api/v1/cluster/nodes",
                post(cluster::register_cluster_node),
            )
            .route(
                "/api/v1/cluster/nodes/{id}",
                delete(cluster::remove_cluster_node),
            )
            .route("/api/v1/cluster/rebalance", post(cluster::rebalance))
            .route("/api/v1/cluster/benchmark", post(cluster::benchmark))
            .route("/api/v1/streams/page", get(cluster::streams_page))
            .route("/api/v1/streams/multiplex", post(admin::stream_multiplex))
            .route("/api/v1/streams/batch", post(cluster::streams_batch_create))
            .route(
                "/api/v1/streams/batch-action",
                post(cluster::streams_batch_action),
            )
            .route("/api/v1/devices", get(devices::list).post(devices::upsert))
            .route("/api/v1/devices/{id}", delete(devices::remove))
            .route(
                "/api/v1/devices/onvif/discover",
                post(devices::discover_onvif),
            )
            .route("/api/v1/devices/onvif/probe", post(devices::probe_onvif))
            .route("/api/v1/devices/{id}/sync", post(devices::sync_device))
            .route("/api/v1/devices/{id}/ptz", post(devices::ptz))
            .route(
                "/api/v1/devices/{id}/channels/bind",
                post(devices::bind_channels),
            )
            .route(
                "/api/v1/gb28181/config",
                get(devices::get_gb28181_config).put(devices::update_gb28181_config),
            )
            .route("/api/v1/{kind}", get(admin::list).post(admin::upsert))
            .route("/api/v1/{kind}/{id}", delete(admin::remove))
            .route(
                "/api/v1/metrics",
                get(|State(a): State<App>| async move { Ok::<_, Error>(Json(a.db.metrics()?)) }),
            )
            .route("/api/v1/events/stream", get(admin::events))
            .route("/api/v1/algorithms/reload", post(admin::reload))
            .route("/api/v1/algorithms/{id}/test", post(admin::test))
            .route("/api/v1/models/{id}/test", post(admin::test))
            .route("/api/v1/models/{id}/status", post(admin::set_model_status))
            .route("/api/v1/models/{id}/load", post(admin::deploy))
            .route("/api/v1/models/{id}/unload", post(admin::deploy))
            .route("/api/v1/streams/{id}/start", post(admin::stream_action))
            .route("/api/v1/streams/{id}/stop", post(admin::stream_action))
            .route("/api/v1/streams/{id}/snapshot", get(admin::stream_snapshot))
            .route("/api/v1/streams/{id}/mjpeg", get(admin::stream_mjpeg))
            .route("/api/v1/streams/{id}/events", get(admin::stream_events))
            .route("/api/v1/apps/{id}/rotate", post(admin::rotate_app))
            .route("/api/v1/nodes/{id}/ping", post(admin::ping_node))
            .route("/api/v1/webhooks/{id}/test", post(admin::push))
            .route("/api/v1/deliveries/{id}/retry", post(admin::push))
            .route(
                "/api/v1/knowledge-bases/{id}/documents",
                get(flows::list_documents).post(flows::documents),
            )
            .route(
                "/api/v1/knowledge-bases/{id}/documents/{doc_id}",
                delete(flows::delete_document),
            )
            .route("/api/v1/knowledge-bases/{id}/chunks", get(flows::chunks))
            .route("/api/v1/knowledge-bases/{id}/search", post(flows::search))
            .route("/api/v1/knowledge-bases/{id}/ask", post(flows::search))
            .route("/api/v1/pipelines/{id}/run", post(flows::run))
            .route("/internal/heartbeat", post(admin::heartbeat))
            .route("/internal/trigger", post(flows::trigger))
            .route("/internal/device-event", post(devices::device_event))
            .route("/internal/artifacts/manifest", get(artifacts::get_manifest))
            .route(
                "/internal/artifacts/weights/{name}",
                get(artifacts::download_weight),
            )
            .route(
                "/internal/artifacts/plugins/{name}",
                get(artifacts::download_plugin),
            )
            .route("/open/v1/usage", get(open_api::my_usage))
            .route("/open/v1/kb/{id}/search", post(flows::search))
            .route("/open/v1/algorithms/{id}/infer", post(admin::test))
            .route("/open/v1/pipelines/{id}/run", post(flows::run))
            .route("/open/v1/jobs", get(open_api::list_jobs).post(flows::job))
            .route("/open/v1/jobs/{id}", get(flows::status))
            .route(
                "/open/v1/streams",
                get(open_api::list_streams).post(open_api::upsert_stream),
            )
            .route("/open/v1/streams/page", get(open_api::streams_page))
            .route(
                "/open/v1/streams/multiplex",
                post(open_api::stream_multiplex),
            )
            .route(
                "/open/v1/streams/{id}",
                get(open_api::get_stream)
                    .put(open_api::update_stream)
                    .delete(open_api::delete_stream),
            )
            .route("/open/v1/streams/{id}/start", post(open_api::stream_action))
            .route("/open/v1/streams/{id}/stop", post(open_api::stream_action))
            .route(
                "/open/v1/streams/{id}/snapshot",
                get(open_api::stream_snapshot),
            )
            .route("/open/v1/streams/{id}/mjpeg", get(open_api::stream_mjpeg))
            .route("/open/v1/streams/{id}/events", get(open_api::stream_events))
            .route(
                "/open/v1/devices",
                get(open_api::list_devices).post(open_api::upsert_device),
            )
            .route(
                "/open/v1/devices/{id}",
                get(open_api::get_device).delete(open_api::delete_device),
            )
            .route("/open/v1/devices/{id}/sync", post(open_api::sync_device))
            .route("/open/v1/devices/{id}/ptz", post(open_api::ptz_device))
            .route(
                "/open/v1/devices/{id}/channels/bind",
                post(open_api::bind_device_channels),
            )
            .route("/open/v1/alerts", get(open_api::list_alerts))
            .route("/open/v1/alerts/stats", get(open_api::alert_stats))
            .route("/open/v1/alerts/search", post(open_api::search_alerts))
            .route("/open/v1/alerts/batch-triage", post(open_api::batch_triage))
            .route("/open/v1/alerts/{id}", get(open_api::get_alert))
            .route("/open/v1/alerts/{id}/triage", post(open_api::triage_alert))
            .route(
                "/open/v1/alerts/{id}/evidence-urls",
                post(open_api::sign_alert_evidence),
            )
            .route(
                "/open/v1/evidence/{alert_id}/{filename}",
                get(artifacts::serve_evidence),
            )
            .route(
                "/open/v1/webhooks",
                get(open_api::list_webhooks).post(open_api::upsert_webhook),
            )
            .route("/open/v1/webhooks/{id}", delete(open_api::delete_webhook))
            .route("/open/v1/webhooks/{id}/test", post(open_api::test_webhook))
            .route("/open/v1/deliveries", get(open_api::list_deliveries))
            .route(
                "/open/v1/deliveries/{id}/retry",
                post(open_api::retry_delivery),
            )
            .route(
                "/open/v1/deliveries/retry-failed",
                post(open_api::retry_failed_deliveries),
            )
            .route("/open/v1/events/stream", get(open_api::events_stream))
            .route("/v1/models", get(protocol::models))
            .route("/v1/embeddings", post(protocol::embed))
            .route("/v1/chat/completions", post(protocol::chat))
            .route("/v1/messages", post(protocol::chat))
            .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
            .route_layer(middleware::from_fn_with_state(self.clone(), auth::guard));
        let cors = build_cors_layer();
        weights
            .merge(protected)
            .route("/api/v1/auth/login", post(auth::login))
            .route("/api/v1/auth/logout", post(auth::logout))
            .route("/open/v1/apps/apply", post(app_requests::apply_app))
            .route("/open/v1/apps/claim", post(app_requests::claim_app))
            .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
            .route("/metrics", get(cluster::prometheus_metrics))
            .route("/openapi.json", get(spec::openapi))
            .fallback_service(tower_http::services::ServeDir::new(web))
            .layer(cors)
            .layer(middleware::from_fn(request_trace))
            .with_state(self)
    }
}

fn build_cors_layer() -> CorsLayer {
    let methods = [
        Method::GET,
        Method::POST,
        Method::PUT,
        Method::DELETE,
        Method::OPTIONS,
    ];
    let allow_headers = [
        header::AUTHORIZATION,
        header::CONTENT_TYPE,
        HeaderName::from_static("x-api-key"),
        HeaderName::from_static("idempotency-key"),
        HeaderName::from_static("x-request-id"),
        HeaderName::from_static("anthropic-version"),
    ];
    let expose_headers = [
        HeaderName::from_static("x-request-id"),
        HeaderName::from_static("x-ratelimit-limit"),
        HeaderName::from_static("x-ratelimit-remaining"),
        HeaderName::from_static("x-ratelimit-reset"),
        header::RETRY_AFTER,
        HeaderName::from_static("idempotency-replayed"),
    ];
    let raw = std::env::var("OMNI_CORS_ORIGINS").unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed == "*" {
        return CorsLayer::new()
            .allow_origin(Any)
            .allow_methods(methods)
            .allow_headers(allow_headers)
            .expose_headers(expose_headers);
    }
    let origins: Vec<HeaderValue> = if !trimmed.is_empty() {
        trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|s| HeaderValue::from_str(s).ok())
            .collect()
    } else {
        [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
        .into_iter()
        .filter_map(|s| HeaderValue::from_str(s).ok())
        .collect()
    };
    CorsLayer::new()
        .allow_origin(AllowOrigin::list(origins))
        .allow_credentials(true)
        .allow_methods(methods)
        .allow_headers(allow_headers)
        .expose_headers(expose_headers)
}

fn has_vision_capability_token(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "vision" | "image" | "images" | "multimodal" | "vlm"
    )
}

fn hint_tokens(model: &Value) -> Vec<String> {
    let raw = format!(
        "{} {}",
        model["id"].as_str().unwrap_or(""),
        model["model"].as_str().unwrap_or("")
    )
    .to_ascii_lowercase();
    raw.split(['-', '_', '/', ':', '.', ' ', '\t'])
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect()
}

fn hint_looks_vision(model: &Value) -> bool {
    let raw = format!(
        "{} {}",
        model["id"].as_str().unwrap_or(""),
        model["model"].as_str().unwrap_or("")
    )
    .to_ascii_lowercase();
    let tokens = hint_tokens(model);
    if tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "vl" | "vlm"
                | "vision"
                | "llava"
                | "qvq"
                | "internvl"
                | "pixtral"
                | "moondream"
                | "glm4v"
                | "omnivl"
        )
    }) {
        return true;
    }
    [
        "minicpm-v",
        "gpt-4o",
        "gpt-4.1",
        "gemini",
        "claude-3",
        "claude-4",
        "glm-4v",
        "qwen-vl",
        "qwen2-vl",
        "qwen2.5-vl",
        "qwen3-vl",
        "qwen-omni",
    ]
    .iter()
    .any(|kw| raw.contains(kw))
}

fn hint_looks_text_only(model: &Value) -> bool {
    let raw = format!(
        "{} {}",
        model["id"].as_str().unwrap_or(""),
        model["model"].as_str().unwrap_or("")
    )
    .to_ascii_lowercase();
    [
        "qwen2.5",
        "qwen2",
        "deepseek-chat",
        "deepseek-r1",
        "deepseek-v3",
        "deepseek-coder",
        "codellama",
        "llama",
        "mistral",
        "starcoder",
        "bge-",
        "text-embedding",
    ]
    .iter()
    .any(|kw| raw.contains(kw))
}

/// True only when a model explicitly declares vision/multimodal capability (used for defaults/auto-pick).
pub(crate) fn model_is_explicit_vision(model: &Value) -> bool {
    if let Some(flag) = model["supports_vision"].as_bool() {
        return flag;
    }
    if let Some(caps) = model["capabilities"].as_array()
        && !caps.is_empty()
    {
        return caps
            .iter()
            .filter_map(Value::as_str)
            .any(has_vision_capability_token);
    }
    let engine = model["engine"].as_str().unwrap_or("");
    if engine == "local_vision" {
        return true;
    }
    match model["type"].as_str() {
        Some("vlm") => true,
        Some(_) => false,
        None => hint_looks_vision(model),
    }
}

/// Unified vision-input capability check shared across admin validation, pipelines, and /chat.
/// Prefers explicit metadata (`supports_vision`, `capabilities`, `type`), keeps `mock`/`local_vision`,
/// rejects known text-only LLMs, and permits custom models with no metadata unless clearly text-only.
pub(crate) fn model_supports_vision(model: &Value) -> bool {
    if let Some(flag) = model["supports_vision"].as_bool() {
        return flag;
    }
    if let Some(caps) = model["capabilities"].as_array()
        && !caps.is_empty()
    {
        return caps
            .iter()
            .filter_map(Value::as_str)
            .any(has_vision_capability_token);
    }
    let engine = model["engine"].as_str().unwrap_or("");
    if matches!(engine, "mock" | "local_vision") {
        return true;
    }
    match model["type"].as_str() {
        Some("vlm") => true,
        Some("llm" | "cv" | "embedding") => false,
        Some(_) => false,
        None => {
            if hint_looks_vision(model) {
                true
            } else {
                !hint_looks_text_only(model)
            }
        }
    }
}

/// Returns true if any chat message contains an image content block.
pub(crate) fn messages_contain_image(messages: &Value) -> bool {
    let Some(list) = messages.as_array() else {
        return false;
    };
    list.iter().any(|msg| {
        msg["content"].as_array().is_some_and(|blocks| {
            blocks.iter().any(|b| {
                matches!(
                    b["type"].as_str(),
                    Some("image_url" | "image" | "input_image")
                )
            })
        })
    })
}
