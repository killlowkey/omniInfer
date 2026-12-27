use super::*;
use auth::Principal;
use axum::{
    Extension,
    extract::Query,
    http::HeaderMap,
    response::sse::{Event, Sse},
};
use omni_scheduler::{ShardedStreamRegistry, StreamFilter};
use std::collections::HashMap;
use std::convert::Infallible;

fn attach_principal_tenant(principal: &Principal, v: &mut Value) -> Result<(), Error> {
    if let Some(ref tid) = principal.tenant_id {
        if let Some(provided) = v["tenant_id"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && provided != tid.as_str()
        {
            return Err(Error(
                StatusCode::FORBIDDEN,
                "cannot specify a tenant_id different from your application's tenant".into(),
            ));
        }
        v["tenant_id"] = json!(tid);
    }
    Ok(())
}

// ---------- Streams ----------

pub async fn list_streams(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Query(q): Query<HashMap<String, String>>,
) -> Api {
    let ext = q
        .get("external_id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let limit = q
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(500)
        .clamp(1, 5000);
    let rows: Vec<Value> = app
        .db
        .list_limit("streams", limit)?
        .into_iter()
        .filter(|s| user.enforce_tenant(s["tenant_id"].as_str()).is_ok())
        .filter(|s| ext.is_none_or(|e| s["external_id"].as_str() == Some(e)))
        .collect();
    Ok(Json(json!(rows)))
}

pub async fn streams_page(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Query(q): Query<cluster::StreamPageQuery>,
) -> Api {
    let tenant_id = user.tenant_id.clone().or(q.tenant_id);
    let filter = StreamFilter {
        query: q.q,
        status: q.status,
        node_id: q.node_id,
        region: q.region,
        engine: q.engine,
        tenant_id,
        external_id: q.external_id,
    };
    let page_num = q.page.unwrap_or(1).clamp(1, 100_000);
    let page_size = q.page_size.unwrap_or(50).clamp(1, 200);
    let res = app.streams.page(&filter, page_num, page_size);
    Ok(Json(json!({
        "items": res.items,
        "total": res.total,
        "running_total": res.running_total,
        "page": res.page,
        "page_size": res.page_size,
    })))
}

pub async fn get_stream(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(sid): Path<String>,
) -> Api {
    let s = app.db.get("streams", &sid)?;
    user.enforce_tenant(s["tenant_id"].as_str())?;
    Ok(Json(s))
}

pub async fn upsert_stream(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(mut v): Json<Value>,
) -> Result<Response, Error> {
    if !v.is_object() {
        return Err(anyhow::anyhow!("object expected").into());
    }
    attach_principal_tenant(&user, &mut v)?;
    if let Some(pid) = v["pipeline_id"].as_str().filter(|s| !s.trim().is_empty()) {
        user.enforce_allowlist("allowed_pipelines", pid)?;
    }
    if let Some(aid) = v["algorithm_id"].as_str().filter(|s| !s.is_empty()) {
        user.enforce_allowlist("allowed_algorithms", aid)?;
    }
    if let Some(sid) = v["id"].as_str().filter(|s| !s.is_empty())
        && let Ok(existing) = app.db.get("streams", sid)
    {
        user.enforce_tenant(existing["tenant_id"].as_str())?;
    }
    let body_clone = v.clone();
    let app_c = app.clone();
    idempotency::run_idempotent(
        &app_c,
        &user,
        "POST:/open/v1/streams",
        &headers,
        &body_clone,
        || async move { admin::upsert(State(app), Path("streams".into()), Json(v)).await },
    )
    .await
}

pub async fn update_stream(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(sid): Path<String>,
    Json(mut v): Json<Value>,
) -> Api {
    if !v.is_object() {
        return Err(anyhow::anyhow!("object expected").into());
    }
    let existing = app.db.get("streams", &sid)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    v["id"] = json!(sid);
    attach_principal_tenant(&user, &mut v)?;
    if let Some(pid) = v["pipeline_id"].as_str().filter(|s| !s.trim().is_empty()) {
        user.enforce_allowlist("allowed_pipelines", pid)?;
    }
    if let Some(aid) = v["algorithm_id"].as_str().filter(|s| !s.is_empty()) {
        user.enforce_allowlist("allowed_algorithms", aid)?;
    }
    admin::upsert(State(app), Path("streams".into()), Json(v)).await
}

pub async fn delete_stream(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(sid): Path<String>,
) -> Api {
    let existing = app.db.get("streams", &sid)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    admin::remove(State(app), Path(("streams".into(), sid))).await
}

pub async fn stream_action(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(sid): Path<String>,
    uri: axum::extract::OriginalUri,
) -> Api {
    let existing = app.db.get("streams", &sid)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    let start = uri.path().ends_with("/start");
    Ok(Json(admin::start_or_stop_stream(&app, &sid, start).await?))
}

pub async fn stream_snapshot(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(sid): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Api {
    let existing = app.db.get("streams", &sid)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    admin::stream_snapshot(State(app), Path(sid), Query(q)).await
}

pub async fn stream_mjpeg(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(sid): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Result<Response, Error> {
    let existing = app.db.get("streams", &sid)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    admin::stream_mjpeg(State(app), Path(sid), Query(q)).await
}

pub async fn stream_events(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(sid): Path<String>,
) -> Result<Response, Error> {
    let existing = app.db.get("streams", &sid)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    admin::stream_events(State(app), Path(sid)).await
}

pub async fn stream_multiplex(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Json(mut req): Json<admin::StreamMuxReq>,
) -> Result<Response, Error> {
    req.streams.retain(|item| {
        app.db
            .get("streams", &item.id)
            .ok()
            .is_some_and(|s| user.enforce_tenant(s["tenant_id"].as_str()).is_ok())
    });
    admin::stream_multiplex(State(app), Json(req)).await
}

// ---------- Devices ----------

pub async fn list_devices(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Query(q): Query<HashMap<String, String>>,
) -> Api {
    let ext = q
        .get("external_id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let rows: Vec<Value> = app
        .db
        .list("devices")?
        .into_iter()
        .filter(|d| user.enforce_tenant(d["tenant_id"].as_str()).is_ok())
        .filter(|d| ext.is_none_or(|e| d["external_id"].as_str() == Some(e)))
        .map(devices::redact_device)
        .collect();
    Ok(Json(json!(rows)))
}

pub async fn get_device(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(did): Path<String>,
) -> Api {
    let d = app.db.get("devices", &did)?;
    user.enforce_tenant(d["tenant_id"].as_str())?;
    Ok(Json(devices::redact_device(d)))
}

pub async fn upsert_device(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(mut v): Json<Value>,
) -> Result<Response, Error> {
    if !v.is_object() {
        return Err(anyhow::anyhow!("object expected").into());
    }
    attach_principal_tenant(&user, &mut v)?;
    if let Some(did) = v["id"].as_str().filter(|s| !s.is_empty())
        && let Ok(existing) = app.db.get("devices", did)
    {
        user.enforce_tenant(existing["tenant_id"].as_str())?;
    }
    let body_clone = v.clone();
    let app_c = app.clone();
    idempotency::run_idempotent(
        &app_c,
        &user,
        "POST:/open/v1/devices",
        &headers,
        &body_clone,
        || async move { devices::upsert(State(app), Json(v)).await },
    )
    .await
}

pub async fn delete_device(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(did): Path<String>,
) -> Api {
    let existing = app.db.get("devices", &did)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    devices::remove(State(app), Path(did)).await
}

pub async fn sync_device(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(did): Path<String>,
) -> Api {
    let existing = app.db.get("devices", &did)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    devices::sync_device(State(app), Path(did)).await
}

pub async fn ptz_device(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(did): Path<String>,
    Json(body): Json<Value>,
) -> Api {
    let existing = app.db.get("devices", &did)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    devices::ptz(State(app), Path(did), Json(body)).await
}

pub async fn bind_device_channels(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(did): Path<String>,
    Json(body): Json<Value>,
) -> Api {
    let existing = app.db.get("devices", &did)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    if let Some(pid) = body["pipeline_id"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
    {
        user.enforce_allowlist("allowed_pipelines", pid)?;
    }
    if let Some(aid) = body["algorithm_id"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
    {
        user.enforce_allowlist("allowed_algorithms", aid)?;
    }
    devices::bind_channels(State(app), Path(did), Json(body)).await
}

// ---------- Alerts & Evidence URLs ----------

pub async fn list_alerts(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Query(mut q): Query<HashMap<String, String>>,
) -> Api {
    if let Some(ref tid) = user.tenant_id {
        q.insert("tenant_id".into(), tid.clone());
    }
    alerts::list_alerts(State(app), Query(q)).await
}

pub async fn alert_stats(State(app): State<App>, Extension(user): Extension<Principal>) -> Api {
    alerts::alert_stats_for_tenant(&app, user.tenant_id.as_deref())
}

pub async fn search_alerts(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Json(mut body): Json<alerts::SearchAlertsBody>,
) -> Api {
    if let Some(ref tid) = user.tenant_id {
        body.tenant_id = Some(tid.clone());
    }
    alerts::search_alerts(State(app), Json(body)).await
}

pub async fn get_alert(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(alert_id): Path<String>,
) -> Api {
    let mut alert = app.db.get("alerts", &alert_id)?;
    user.enforce_tenant(alert["tenant_id"].as_str())?;
    app.enrich_alert_evidence(&mut alert, None);
    Ok(Json(alert))
}

pub async fn triage_alert(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(alert_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<alerts::TriageBody>,
) -> Result<Response, Error> {
    let alert = app.db.get("alerts", &alert_id)?;
    user.enforce_tenant(alert["tenant_id"].as_str())?;
    let body_json = json!({
        "verdict": body.verdict,
        "corrected_label": body.corrected_label,
        "note": body.note,
        "add_to_negative_memory": body.add_to_negative_memory,
    });
    let route_key = format!("POST:/open/v1/alerts/{alert_id}/triage");
    let app_c = app.clone();
    idempotency::run_idempotent(
        &app_c,
        &user,
        &route_key,
        &headers,
        &body_json,
        || async move { alerts::triage_alert(State(app), Path(alert_id), Json(body)).await },
    )
    .await
}

pub async fn batch_triage(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(body): Json<alerts::BatchTriageBody>,
) -> Result<Response, Error> {
    for aid in &body.ids {
        if let Ok(alert) = app.db.get("alerts", aid) {
            user.enforce_tenant(alert["tenant_id"].as_str())?;
        }
    }
    let body_json = json!({"ids": body.ids, "verdict": body.verdict, "note": body.note});
    let app_c = app.clone();
    idempotency::run_idempotent(
        &app_c,
        &user,
        "POST:/open/v1/alerts/batch-triage",
        &headers,
        &body_json,
        || async move { alerts::batch_triage(State(app), Json(body)).await },
    )
    .await
}

#[derive(Deserialize, Default)]
pub struct SignEvidenceBody {
    #[serde(default)]
    pub ttl_sec: Option<u64>,
}

pub async fn sign_alert_evidence(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(alert_id): Path<String>,
    body: Option<Json<SignEvidenceBody>>,
) -> Api {
    let mut alert = app.db.get("alerts", &alert_id)?;
    user.enforce_tenant(alert["tenant_id"].as_str())?;
    let ttl = body.and_then(|b| b.0.ttl_sec);
    app.enrich_alert_evidence(&mut alert, ttl);
    Ok(Json(json!({
        "alert_id": alert_id,
        "evidence": alert["evidence"],
        "evidence_urls": alert["evidence_urls"],
    })))
}

// ---------- Webhooks & Deliveries ----------

pub async fn list_webhooks(State(app): State<App>, Extension(user): Extension<Principal>) -> Api {
    let rows: Vec<Value> = app
        .db
        .list("webhooks")?
        .into_iter()
        .filter(|h| user.enforce_tenant(h["tenant_id"].as_str()).is_ok())
        .map(|h| admin::redact("webhooks", h))
        .collect();
    Ok(Json(json!(rows)))
}

pub async fn upsert_webhook(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Json(mut v): Json<Value>,
) -> Api {
    if !v.is_object() {
        return Err(anyhow::anyhow!("object expected").into());
    }
    attach_principal_tenant(&user, &mut v)?;
    if let Some(wid) = v["id"].as_str().filter(|s| !s.is_empty())
        && let Ok(existing) = app.db.get("webhooks", wid)
    {
        user.enforce_tenant(existing["tenant_id"].as_str())?;
    }
    admin::upsert(State(app), Path("webhooks".into()), Json(v)).await
}

pub async fn delete_webhook(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(wid): Path<String>,
) -> Api {
    let existing = app.db.get("webhooks", &wid)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    admin::remove(State(app), Path(("webhooks".into(), wid))).await
}

pub async fn test_webhook(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(wid): Path<String>,
) -> Api {
    let existing = app.db.get("webhooks", &wid)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    Ok(Json(app.outbox.enqueue(
        &wid,
        &json!({
            "id": id(),
            "event": "webhook.test",
            "created": now(),
            "data": {"ok": true, "tenant_id": existing["tenant_id"]}
        }),
    )?))
}

pub async fn list_deliveries(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Query(q): Query<HashMap<String, String>>,
) -> Api {
    let limit = q
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(200)
        .clamp(1, 1000);
    let status = q.get("status").map(|s| s.trim()).filter(|s| !s.is_empty());
    let webhook_id = q
        .get("webhook_id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let rows: Vec<Value> = app
        .db
        .list_limit("deliveries", limit)?
        .into_iter()
        .filter(|d| user.enforce_tenant(d["tenant_id"].as_str()).is_ok())
        .filter(|d| status.is_none_or(|st| d["status"].as_str() == Some(st)))
        .filter(|d| webhook_id.is_none_or(|w| d["webhook_id"].as_str() == Some(w)))
        .map(|d| admin::redact("deliveries", d))
        .collect();
    Ok(Json(json!(rows)))
}

pub async fn retry_delivery(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(did): Path<String>,
) -> Api {
    let existing = app.db.get("deliveries", &did)?;
    user.enforce_tenant(existing["tenant_id"].as_str())?;
    Ok(Json(app.outbox.retry(&did)?))
}

#[derive(Deserialize, Default)]
pub struct RetryFailedBody {
    #[serde(default)]
    pub webhook_id: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

pub async fn retry_failed_deliveries(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    body: Option<Json<RetryFailedBody>>,
) -> Api {
    let req = body.map(|b| b.0).unwrap_or_default();
    if let Some(ref wid) = req.webhook_id
        && !wid.is_empty()
    {
        let hook = app.db.get("webhooks", wid)?;
        user.enforce_tenant(hook["tenant_id"].as_str())?;
    }
    let retried = app.outbox.retry_failed(
        req.webhook_id.as_deref(),
        user.tenant_id.as_deref(),
        req.limit.unwrap_or(100),
    )?;
    Ok(Json(json!({"ok": true, "retried": retried})))
}

// ---------- Jobs, Events & Usage ----------

pub async fn list_jobs(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Query(q): Query<HashMap<String, String>>,
) -> Api {
    let limit = q
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(100)
        .clamp(1, 500);
    let status = q.get("status").map(|s| s.trim()).filter(|s| !s.is_empty());
    let ext = q
        .get("external_id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let rows: Vec<Value> = app
        .db
        .list_limit("jobs", limit)?
        .into_iter()
        .filter(|j| user.is_admin() || j["owner"].as_str() == Some(user.id.as_str()))
        .filter(|j| status.is_none_or(|st| j["status"].as_str() == Some(st)))
        .filter(|j| ext.is_none_or(|e| j["external_id"].as_str() == Some(e)))
        .collect();
    Ok(Json(json!(rows)))
}

pub async fn events_stream(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
) -> Response {
    let mut rx = app.events.subscribe();
    let tenant = user.tenant_id.clone();
    Sse::new(async_stream::stream! {
        loop {
            match rx.recv().await {
                Ok(e) => {
                    if let Some(ref my_t) = tenant {
                        let ev_t = e["data"]["tenant_id"].as_str().map(str::trim);
                        if ev_t != Some(my_t.as_str()) {
                            continue;
                        }
                    }
                    yield Ok::<_, Infallible>(Event::default().data(e.to_string()));
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => break,
            }
        }
    })
    .keep_alive(Default::default())
    .into_response()
}

pub async fn my_usage(State(app): State<App>, Extension(user): Extension<Principal>) -> Api {
    let _ = app.flush_usage();
    let rows = app.db.query_app_usage(&user.id, 90)?;
    Ok(Json(json!({
        "app_id": user.id,
        "name": user.app["name"],
        "tenant_id": user.tenant_id,
        "qps": user.app["qps"],
        "scopes": user.app["scopes"],
        "daily": rows,
    })))
}

// Keep ShardedStreamRegistry referenced cleanly if needed in future batch open ops
#[allow(dead_code)]
fn _keep_registry_import(_: &ShardedStreamRegistry) {}
