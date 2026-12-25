use super::*;
use axum::Extension;

#[derive(Deserialize)]
pub struct ApplyAppBody {
    pub name: String,
    pub applicant: String,
    #[serde(default)]
    pub contact: Option<String>,
    #[serde(default)]
    pub tenant_id: Option<String>,
    pub scopes: Vec<String>,
    #[serde(default)]
    pub qps: Option<u64>,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Deserialize)]
pub struct ClaimAppBody {
    pub request_id: String,
    pub claim_secret: String,
}

#[derive(Deserialize)]
pub struct ApproveAppBody {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub scopes: Option<Vec<String>>,
    #[serde(default)]
    pub qps: Option<u64>,
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub callback_id: Option<String>,
    #[serde(default)]
    pub allowed_models: Option<Vec<String>>,
    #[serde(default)]
    pub allowed_algorithms: Option<Vec<String>>,
    #[serde(default)]
    pub allowed_kbs: Option<Vec<String>>,
    #[serde(default)]
    pub allowed_pipelines: Option<Vec<String>>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Deserialize)]
pub struct RejectAppBody {
    #[serde(default)]
    pub reason: Option<String>,
}

fn redact_request(mut v: Value) -> Value {
    if let Some(obj) = v.as_object_mut() {
        obj.remove("claim_secret_hash");
        let has_unclaimed_key = obj
            .get("pending_key")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        obj.remove("pending_key");
        obj.insert("key_unclaimed".into(), json!(has_unclaimed_key));
    }
    v
}

/// Public endpoint for external business teams to apply for a dedicated per-application API key.
pub async fn apply_app(State(app): State<App>, Json(body): Json<ApplyAppBody>) -> Api {
    let name = body.name.trim();
    let applicant = body.applicant.trim();
    if name.is_empty() || name.len() > 80 {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "name must be 1..80 characters".into(),
        ));
    }
    if applicant.is_empty() || applicant.len() > 80 {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "applicant must be 1..80 characters".into(),
        ));
    }
    if body.scopes.is_empty() || !body.scopes.iter().all(|s| auth::is_valid_scope(s)) {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "at least one valid scope is required".into(),
        ));
    }
    let qps = body.qps.unwrap_or(20);
    if !(1..=10_000).contains(&qps) {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "qps must be between 1 and 10000".into(),
        ));
    }
    let tenant_id = body
        .tenant_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if let Some(ref tid) = tenant_id {
        admin::validate_slug(tid)?;
    }

    // Light rate limit on public application endpoint to prevent spam
    {
        let mut guard = app.login_buckets.lock().map_err(|_| {
            Error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "limiter unavailable".into(),
            )
        })?;
        let rl = guard
            .entry(format!("apply:{}", applicant.to_ascii_lowercase()))
            .or_insert_with(|| auth::Bucket::new(5.0))
            .take_with_burst(5.0 / 60.0, 5.0);
        if !rl.allowed {
            return Err(Error(
                StatusCode::TOO_MANY_REQUESTS,
                "too many key applications submitted, try again later".into(),
            ));
        }
    }

    let request_id = format!("req_{}", id());
    let claim_secret = format!("claim_{}{}", id(), id());
    let record = json!({
        "id": request_id,
        "name": name,
        "applicant": applicant,
        "contact": body.contact.as_deref().map(str::trim).filter(|s| !s.is_empty()),
        "tenant_id": tenant_id,
        "scopes": body.scopes,
        "qps": qps,
        "reason": body.reason.as_deref().map(str::trim).filter(|s| !s.is_empty()),
        "status": "pending",
        "claim_secret_hash": auth::hash(&claim_secret),
        "created": now(),
    });
    app.db.put("app_requests", &record)?;
    let _ = app.emit(
        "app.request.submitted",
        json!({
            "request_id": request_id,
            "name": name,
            "applicant": applicant,
            "tenant_id": tenant_id,
            "scopes": body.scopes,
        }),
        None,
    );
    Ok(Json(json!({
        "request_id": request_id,
        "claim_secret": claim_secret,
        "status": "pending",
        "message": "申请已提交，请妥善保存 claim_secret；管理员审批通过后凭 request_id 与 claim_secret 一次性领取应用密钥"
    })))
}

/// Public endpoint for applicants to check approval status and claim their issued key once.
pub async fn claim_app(State(app): State<App>, Json(body): Json<ClaimAppBody>) -> Api {
    let rid = body.request_id.trim();
    let secret = body.claim_secret.trim();
    if rid.is_empty() || secret.is_empty() {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "request_id and claim_secret are required".into(),
        ));
    }
    let mut rec = app.db.get("app_requests", rid).map_err(|_| {
        Error(
            StatusCode::NOT_FOUND,
            "application request not found".into(),
        )
    })?;
    let expected_hash = rec["claim_secret_hash"].as_str().unwrap_or("");
    if !auth::ct_eq(expected_hash, &auth::hash(secret)) {
        return Err(Error(
            StatusCode::UNAUTHORIZED,
            "invalid claim_secret".into(),
        ));
    }

    let status = rec["status"].as_str().unwrap_or("pending").to_owned();
    if status == "pending" {
        return Ok(Json(json!({
            "request_id": rid,
            "status": "pending",
            "name": rec["name"],
            "created": rec["created"],
        })));
    }
    if status == "rejected" {
        return Ok(Json(json!({
            "request_id": rid,
            "status": "rejected",
            "reject_reason": rec["reject_reason"],
            "reviewed_at": rec["reviewed_at"],
        })));
    }

    if let Some(plaintext_key) = rec["pending_key"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
    {
        if let Some(obj) = rec.as_object_mut() {
            obj.remove("pending_key");
            obj.insert("claimed_at".into(), json!(now()));
        }
        app.db.put("app_requests", &rec)?;
        return Ok(Json(json!({
            "request_id": rid,
            "status": "approved",
            "claimed": true,
            "app_id": rec["app_id"],
            "name": rec["name"],
            "tenant_id": rec["tenant_id"],
            "scopes": rec["approved_scopes"],
            "qps": rec["approved_qps"],
            "key": plaintext_key,
        })));
    }

    Ok(Json(json!({
        "request_id": rid,
        "status": "claimed",
        "claimed": false,
        "app_id": rec["app_id"],
        "claimed_at": rec["claimed_at"],
        "message": "该应用密钥已被领取，如需新密钥请联系管理员在控制台轮换"
    })))
}

/// Admin: list all application key requests.
pub async fn list_requests(State(app): State<App>) -> Api {
    let rows: Vec<Value> = app
        .db
        .list("app_requests")?
        .into_iter()
        .map(redact_request)
        .collect();
    Ok(Json(json!(rows)))
}

/// Admin: approve a pending application key request and issue its dedicated per-app API key.
pub async fn approve_request(
    State(app): State<App>,
    Extension(user): Extension<auth::Principal>,
    Path(rid): Path<String>,
    body: Option<Json<ApproveAppBody>>,
) -> Api {
    let overrides = body.map(|b| b.0);
    let mut rec = app.db.get("app_requests", &rid)?;
    if rec["status"].as_str() != Some("pending") {
        return Err(Error(
            StatusCode::CONFLICT,
            format!(
                "request already processed (status={})",
                rec["status"].as_str().unwrap_or("unknown")
            ),
        ));
    }

    let app_name = overrides
        .as_ref()
        .and_then(|o| o.name.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| rec["name"].as_str())
        .unwrap_or("business-app")
        .to_owned();
    let scopes: Vec<String> = overrides
        .as_ref()
        .and_then(|o| o.scopes.clone())
        .unwrap_or_else(|| {
            rec["scopes"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default()
        });
    if scopes.is_empty() || !scopes.iter().all(|s| auth::is_valid_scope(s)) {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "at least one valid scope is required".into(),
        ));
    }
    let qps = overrides
        .as_ref()
        .and_then(|o| o.qps)
        .or_else(|| rec["qps"].as_u64())
        .unwrap_or(20);
    if !(1..=10_000).contains(&qps) {
        return Err(Error(StatusCode::BAD_REQUEST, "invalid qps".into()));
    }
    let tenant_id = overrides
        .as_ref()
        .and_then(|o| o.tenant_id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            rec["tenant_id"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        });
    if let Some(ref tid) = tenant_id {
        admin::validate_slug(tid)?;
    }
    let callback_id = overrides
        .as_ref()
        .and_then(|o| o.callback_id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if let Some(ref cb) = callback_id {
        app.db.get("webhooks", cb)?;
    }

    let app_id = format!("app-{}", &id()[..10]);
    let api_key = format!("omni-{}", id());
    let ts = now();
    let mut app_record = json!({
        "id": app_id,
        "name": app_name,
        "scopes": scopes,
        "qps": qps,
        "tenant_id": tenant_id,
        "callback_id": callback_id,
        "disabled": false,
        "digest": auth::hash(&api_key),
        "applicant": rec["applicant"],
        "request_id": rid,
        "created": ts,
    });
    if let Some(ref o) = overrides {
        if let Some(ref v) = o.allowed_models {
            app_record["allowed_models"] = json!(v);
        }
        if let Some(ref v) = o.allowed_algorithms {
            app_record["allowed_algorithms"] = json!(v);
        }
        if let Some(ref v) = o.allowed_kbs {
            app_record["allowed_kbs"] = json!(v);
        }
        if let Some(ref v) = o.allowed_pipelines {
            app_record["allowed_pipelines"] = json!(v);
        }
    }
    app.db.put("apps", &app_record)?;
    app.invalidate_app_cache();

    rec["status"] = json!("approved");
    rec["app_id"] = json!(app_id);
    rec["approved_scopes"] = json!(scopes);
    rec["approved_qps"] = json!(qps);
    rec["tenant_id"] = json!(tenant_id);
    rec["pending_key"] = json!(api_key);
    rec["reviewed_by"] = json!(user.admin_username().unwrap_or("admin"));
    rec["reviewed_at"] = json!(ts);
    rec["review_note"] = json!(overrides.as_ref().and_then(|o| o.note.as_deref()));
    app.db.put("app_requests", &rec)?;

    tracing::info!(request_id = %rid, app_id = %app_id, "application key request approved");
    Ok(Json(json!({
        "request": redact_request(rec),
        "app": {
            "id": app_id,
            "name": app_name,
            "scopes": scopes,
            "qps": qps,
            "tenant_id": tenant_id,
            "key": api_key,
        }
    })))
}

/// Admin: reject a pending application key request.
pub async fn reject_request(
    State(app): State<App>,
    Extension(user): Extension<auth::Principal>,
    Path(rid): Path<String>,
    body: Option<Json<RejectAppBody>>,
) -> Api {
    let mut rec = app.db.get("app_requests", &rid)?;
    if rec["status"].as_str() != Some("pending") {
        return Err(Error(
            StatusCode::CONFLICT,
            "request already processed".into(),
        ));
    }
    rec["status"] = json!("rejected");
    rec["reject_reason"] = json!(
        body.and_then(|b| b.0.reason)
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "管理员已驳回".into())
    );
    rec["reviewed_by"] = json!(user.admin_username().unwrap_or("admin"));
    rec["reviewed_at"] = json!(now());
    if let Some(obj) = rec.as_object_mut() {
        obj.remove("pending_key");
    }
    app.db.put("app_requests", &rec)?;
    Ok(Json(redact_request(rec)))
}
