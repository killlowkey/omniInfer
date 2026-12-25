use super::*;
use axum::{
    extract::Query,
    response::sse::{Event, Sse},
};
use futures_util::future::join_all;
use logging::{LogEntry, LogQuery, level_rank, matches_query};
use std::convert::Infallible;

#[derive(Debug, Default, Deserialize)]
pub struct LogsParams {
    pub source: Option<String>,
    pub level: Option<String>,
    pub target: Option<String>,
    pub request_id: Option<String>,
    pub q: Option<String>,
    pub since: Option<u64>,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct SetLogLevelBody {
    #[serde(alias = "level")]
    pub directive: String,
    #[serde(default = "default_true")]
    pub apply_workers: bool,
}

fn default_true() -> bool {
    true
}

fn live_real_workers(app: &App) -> Vec<Value> {
    let ts = now();
    app.db
        .list("nodes")
        .unwrap_or_default()
        .into_iter()
        .filter(|n| {
            n["virtual"] != true
                && ts.saturating_sub(n["seen"].as_u64().unwrap_or_default()) <= 30
                && n["url"].as_str().is_some_and(|u| !u.trim().is_empty())
        })
        .collect()
}

fn infer_worker_level(directive: &str) -> &'static str {
    let lower = directive.to_ascii_lowercase();
    for token in lower.split(',') {
        let part = token.trim();
        let val = part.split_once('=').map_or(part, |(_, v)| v.trim());
        match val {
            "trace" | "debug" => return "DEBUG",
            "warn" | "warning" => return "WARNING",
            "error" | "critical" | "fatal" => return "ERROR",
            "info" => return "INFO",
            _ => {}
        }
    }
    "INFO"
}

fn build_worker_logs_query(params: &LogsParams, limit: usize) -> Vec<(&'static str, String)> {
    let mut pairs = vec![("limit", limit.to_string())];
    if let Some(level) = params.level.as_deref().filter(|s| !s.trim().is_empty()) {
        pairs.push(("level", level.trim().to_owned()));
    }
    if let Some(target) = params.target.as_deref().filter(|s| !s.trim().is_empty()) {
        pairs.push(("target", target.trim().to_owned()));
    }
    if let Some(rid) = params
        .request_id
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        pairs.push(("request_id", rid.trim().to_owned()));
    }
    if let Some(q) = params.q.as_deref().filter(|s| !s.trim().is_empty()) {
        pairs.push(("q", q.trim().to_owned()));
    }
    if let Some(since) = params.since {
        pairs.push(("since", since.to_string()));
    }
    pairs
}

async fn fetch_worker_logs(
    app: &App,
    node: &Value,
    query_pairs: &[(&'static str, String)],
) -> Result<(String, Vec<LogEntry>), String> {
    let nid = node["id"].as_str().unwrap_or("unknown").to_owned();
    let Some(base_url) = node["url"].as_str() else {
        return Err(format!("worker {nid}: missing url"));
    };
    let url = format!("{}/logs", base_url.trim_end_matches('/'));
    let mut req = app
        .client
        .get(url)
        .bearer_auth(&app.worker)
        .timeout(Duration::from_secs(3))
        .query(query_pairs);
    if let Some(rid) = logging::current_request_id() {
        req = req.header("x-request-id", rid);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("worker {nid}: {}", e.without_url()))?;
    if !resp.status().is_success() {
        return Err(format!("worker {nid}: HTTP {}", resp.status()));
    }
    let body = resp
        .json::<Value>()
        .await
        .map_err(|e| format!("worker {nid}: invalid JSON ({e})"))?;
    let mut entries: Vec<LogEntry> = body
        .get("entries")
        .cloned()
        .and_then(|v| serde_json::from_value(v).ok())
        .unwrap_or_default();
    let service_name = format!("worker:{nid}");
    for e in &mut entries {
        if e.service.is_empty() || e.service == "worker" {
            e.service.clone_from(&service_name);
        }
    }
    Ok((service_name, entries))
}

async fn query_aggregated_logs(
    app: &App,
    params: &LogsParams,
) -> (Vec<LogEntry>, Vec<String>, Vec<String>) {
    let source = params
        .source
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("all");
    let limit = params.limit.unwrap_or(200).clamp(1, 1000);

    let include_server = source == "all" || source == "server";
    let include_all_workers = source == "all" || source == "workers";
    let specific_worker = source.strip_prefix("worker:");

    let mut entries = Vec::new();
    let mut sources = vec!["server".to_owned()];
    let mut warnings = Vec::new();

    if include_server {
        let q = LogQuery {
            level: params.level.clone(),
            target: params.target.clone(),
            request_id: params.request_id.clone(),
            q: params.q.clone(),
            since: params.since,
            limit: Some(limit),
        };
        entries.extend(app.logs.query(&q));
    }

    let workers = live_real_workers(app);
    for w in &workers {
        if let Some(nid) = w["id"].as_str() {
            sources.push(format!("worker:{nid}"));
        }
    }

    if include_all_workers || specific_worker.is_some() {
        let query_pairs = build_worker_logs_query(params, limit);
        let selected: Vec<Value> = workers
            .into_iter()
            .filter(|w| match specific_worker {
                Some(target_id) => w["id"].as_str() == Some(target_id),
                None => true,
            })
            .collect();
        if let Some(target_id) = specific_worker
            && selected.is_empty()
        {
            warnings.push(format!("worker '{target_id}' is offline or not found"));
        }
        let fetches = selected
            .iter()
            .map(|node| fetch_worker_logs(app, node, &query_pairs));
        for res in join_all(fetches).await {
            match res {
                Ok((_, list)) => entries.extend(list),
                Err(msg) => warnings.push(msg),
            }
        }
    }

    entries.sort_by(|a, b| b.ts_ms.cmp(&a.ts_ms).then_with(|| b.seq.cmp(&a.seq)));
    entries.truncate(limit);
    (entries, sources, warnings)
}

pub async fn list_logs(State(app): State<App>, Query(params): Query<LogsParams>) -> Api {
    let (entries, sources, warnings) = query_aggregated_logs(&app, &params).await;
    Ok(Json(json!({
        "entries": entries,
        "total": entries.len(),
        "sources": sources,
        "filter": app.logs.current_filter(),
        "format": app.logs.format().as_str(),
        "file": app.logs.file_path().map(|p| p.display().to_string()),
        "warnings": warnings,
    })))
}

pub async fn stream_logs(State(app): State<App>, Query(params): Query<LogsParams>) -> Response {
    let mut rx = app.logs.subscribe();
    let min_rank = params.level.as_deref().map(level_rank);
    let target_lower = params
        .target
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let rid_filter = params
        .request_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let text_lower = params
        .q
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    Sse::new(async_stream::stream! {
        loop {
            match rx.recv().await {
                Ok(entry) => {
                    if matches_query(
                        &entry,
                        min_rank,
                        target_lower.as_deref(),
                        rid_filter.as_deref(),
                        text_lower.as_deref(),
                        None,
                    ) && let Ok(data) = serde_json::to_string(&entry)
                    {
                        yield Ok::<_, Infallible>(Event::default().data(data));
                    }
                }
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    let notice = json!({
                        "seq": 0,
                        "ts_ms": logging::now_ms(),
                        "ts": logging::format_iso8601_utc(logging::now_ms()),
                        "level": "WARN",
                        "service": "server",
                        "target": "omni_gateway::logs_api",
                        "message": format!("log stream lagged, skipped {skipped} entries"),
                        "fields": {"skipped": skipped},
                    });
                    yield Ok(Event::default().data(notice.to_string()));
                }
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    })
    .keep_alive(Default::default())
    .into_response()
}

pub async fn get_log_level(State(app): State<App>) -> Api {
    let workers = live_real_workers(&app);
    let fetches = workers.iter().map(|node| {
        let app = app.clone();
        let nid = node["id"].as_str().unwrap_or("unknown").to_owned();
        let url = node["url"].as_str().unwrap_or("").to_owned();
        async move {
            let endpoint = format!("{}/logs/level", url.trim_end_matches('/'));
            let mut req = app
                .client
                .get(endpoint)
                .bearer_auth(&app.worker)
                .timeout(Duration::from_secs(2));
            if let Some(rid) = logging::current_request_id() {
                req = req.header("x-request-id", rid);
            }
            match req.send().await {
                Ok(r) if r.status().is_success() => {
                    let body = r.json::<Value>().await.unwrap_or_else(|_| json!({}));
                    json!({
                        "id": nid,
                        "level": body["level"],
                        "format": body["format"],
                        "file": body["file"],
                    })
                }
                Ok(r) => json!({"id": nid, "error": format!("HTTP {}", r.status())}),
                Err(e) => json!({"id": nid, "error": e.without_url().to_string()}),
            }
        }
    });
    let worker_levels = join_all(fetches).await;

    Ok(Json(json!({
        "filter": app.logs.current_filter(),
        "format": app.logs.format().as_str(),
        "file": app.logs.file_path().map(|p| p.display().to_string()),
        "buffer_size": app.logs.len(),
        "workers": worker_levels,
    })))
}

pub async fn set_log_level(State(app): State<App>, Json(body): Json<SetLogLevelBody>) -> Api {
    let updated = app.logs.set_filter(&body.directive)?;
    let mut worker_results = Vec::new();
    let mut warnings = Vec::new();

    if body.apply_workers {
        let worker_level = infer_worker_level(&updated);
        let workers = live_real_workers(&app);
        let tasks = workers.iter().map(|node| {
            let app = app.clone();
            let nid = node["id"].as_str().unwrap_or("unknown").to_owned();
            let url = node["url"].as_str().unwrap_or("").to_owned();
            async move {
                let endpoint = format!("{}/logs/level", url.trim_end_matches('/'));
                let mut req = app
                    .client
                    .put(endpoint)
                    .bearer_auth(&app.worker)
                    .timeout(Duration::from_secs(3))
                    .json(&json!({"level": worker_level}));
                if let Some(rid) = logging::current_request_id() {
                    req = req.header("x-request-id", rid);
                }
                match req.send().await {
                    Ok(r) if r.status().is_success() => {
                        Ok(json!({"id": nid, "level": worker_level, "ok": true}))
                    }
                    Ok(r) => Err(format!("worker {nid}: HTTP {}", r.status())),
                    Err(e) => Err(format!("worker {nid}: {}", e.without_url())),
                }
            }
        });
        for res in join_all(tasks).await {
            match res {
                Ok(v) => worker_results.push(v),
                Err(msg) => warnings.push(msg),
            }
        }
    }

    tracing::info!(
        filter = %updated,
        apply_workers = body.apply_workers,
        worker_count = worker_results.len(),
        "log level updated dynamically"
    );

    Ok(Json(json!({
        "filter": updated,
        "workers": worker_results,
        "warnings": warnings,
    })))
}

pub async fn diagnostics(State(app): State<App>) -> Api {
    let ts_ms = logging::now_ms();
    let ts_sec = now();
    let metrics = app.db.metrics().unwrap_or_else(|_| json!({}));

    let nodes: Vec<Value> = app
        .db
        .list("nodes")
        .unwrap_or_default()
        .into_iter()
        .map(|n| {
            let online = ts_sec.saturating_sub(n["seen"].as_u64().unwrap_or_default()) <= 30
                && n["disabled_until"].as_u64().unwrap_or_default() <= ts_sec;
            json!({
                "id": n["id"],
                "url": n["url"],
                "zone": n["zone"],
                "virtual": n["virtual"].as_bool().unwrap_or(false),
                "online": online,
                "load": n["load"],
                "seen": n["seen"],
                "disabled_until": n["disabled_until"],
                "active_streams": n["active_streams"],
                "max_streams": n["max_streams"],
                "plugins": n["plugins"],
            })
        })
        .collect();

    let streams = app.db.list("streams").unwrap_or_default();
    let running_streams = streams.iter().filter(|s| s["running"] == true).count();

    let failed_runs: Vec<Value> = app
        .db
        .list_limit("runs", 100)
        .unwrap_or_default()
        .into_iter()
        .filter(|r| r["error"].is_string())
        .take(20)
        .collect();

    let failed_jobs: Vec<Value> = app
        .db
        .list_limit("jobs", 100)
        .unwrap_or_default()
        .into_iter()
        .filter(|j| j["status"] == "failed")
        .take(20)
        .collect();

    let failed_deliveries: Vec<Value> = app
        .db
        .list_limit("deliveries", 100)
        .unwrap_or_default()
        .into_iter()
        .filter(|d| d["status"] == "failed" || d["error"].is_string())
        .take(20)
        .collect();

    let err_params = LogsParams {
        source: Some("all".into()),
        level: Some("warn".into()),
        limit: Some(150),
        ..Default::default()
    };
    let (recent_errors, sources, warnings) = query_aggregated_logs(&app, &err_params).await;

    tracing::info!(
        recent_errors = recent_errors.len(),
        failed_runs = failed_runs.len(),
        failed_jobs = failed_jobs.len(),
        failed_deliveries = failed_deliveries.len(),
        "diagnostics bundle generated"
    );

    Ok(Json(json!({
        "generated_at": logging::format_iso8601_utc(ts_ms),
        "generated_at_ms": ts_ms,
        "uptime_sec": ts_sec.saturating_sub(app.started_at),
        "version": env!("CARGO_PKG_VERSION"),
        "logging": {
            "filter": app.logs.current_filter(),
            "format": app.logs.format().as_str(),
            "file": app.logs.file_path().map(|p| p.display().to_string()),
            "buffer_size": app.logs.len(),
            "sources": sources,
        },
        "metrics": metrics,
        "cluster": {
            "total_nodes": nodes.len(),
            "online_nodes": nodes.iter().filter(|n| n["online"] == true).count(),
            "total_streams": streams.len(),
            "running_streams": running_streams,
            "nodes": nodes,
        },
        "recent_errors": recent_errors,
        "failed_runs": failed_runs,
        "failed_jobs": failed_jobs,
        "failed_deliveries": failed_deliveries,
        "warnings": warnings,
    })))
}
