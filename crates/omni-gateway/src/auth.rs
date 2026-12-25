use super::*;
use axum::{
    extract::Request,
    http::{HeaderMap, HeaderValue, Method, header},
    middleware::Next,
};
use hmac::{Hmac, Mac};
use omni_storage::AppUsageDelta;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::time::Instant;

pub const SESSION_COOKIE_NAME: &str = "omni_session";
pub const SIGNED_EVIDENCE_PRINCIPAL: &str = "@signed-evidence";

pub const ALL_APP_SCOPES: [&str; 14] = [
    "chat",
    "embed",
    "kb",
    "infer",
    "run",
    "jobs",
    "streams:read",
    "streams:write",
    "devices:read",
    "devices:write",
    "alerts:read",
    "alerts:write",
    "webhooks:manage",
    "events:read",
];

pub fn is_valid_scope(s: &str) -> bool {
    ALL_APP_SCOPES.contains(&s)
}

#[derive(Clone)]
pub struct Principal {
    pub id: String,
    pub is_admin: bool,
    pub tenant_id: Option<String>,
    pub app: Value,
    pub session_token_hash: Option<String>,
}

impl Principal {
    pub fn admin(username: &str, token_hash: String) -> Self {
        Self {
            id: format!("@admin:{username}"),
            is_admin: true,
            tenant_id: None,
            app: Value::Null,
            session_token_hash: Some(token_hash),
        }
    }

    pub fn signed_evidence() -> Self {
        Self {
            id: SIGNED_EVIDENCE_PRINCIPAL.into(),
            is_admin: false,
            tenant_id: None,
            app: Value::Null,
            session_token_hash: None,
        }
    }

    pub fn is_admin(&self) -> bool {
        self.is_admin
    }

    pub fn admin_username(&self) -> Option<&str> {
        self.id.strip_prefix("@admin:")
    }

    pub(crate) fn enforce_tenant(&self, resource_tenant: Option<&str>) -> Result<(), Error> {
        if self.is_admin {
            return Ok(());
        }
        if let Some(ref my_tenant) = self.tenant_id {
            let res_t = resource_tenant.map(str::trim).filter(|s| !s.is_empty());
            if res_t != Some(my_tenant.as_str()) {
                return Err(Error(StatusCode::FORBIDDEN, "tenant access denied".into()));
            }
        }
        Ok(())
    }

    pub(crate) fn enforce_allowlist(&self, field_name: &str, target_id: &str) -> Result<(), Error> {
        if self.is_admin {
            return Ok(());
        }
        if let Some(arr) = self.app[field_name].as_array() {
            let allowed: Vec<&str> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if !allowed.is_empty() && !allowed.contains(&target_id) {
                return Err(Error(
                    StatusCode::FORBIDDEN,
                    format!("resource '{target_id}' is not allowed for this application"),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RateLimitInfo {
    pub allowed: bool,
    pub limit: u64,
    pub remaining: u64,
    pub reset_sec: u64,
}

pub struct Bucket {
    tokens: f64,
    at: Instant,
}

impl Bucket {
    pub(crate) fn new(tokens: f64) -> Self {
        Self {
            tokens,
            at: Instant::now(),
        }
    }

    pub(crate) fn take(&mut self, rate: f64) -> RateLimitInfo {
        self.take_with_burst(rate, rate.max(1.0))
    }

    pub(crate) fn take_with_burst(&mut self, rate: f64, burst: f64) -> RateLimitInfo {
        let rate = rate.max(0.01);
        let burst = burst.max(1.0);
        let now_inst = Instant::now();
        self.tokens =
            (self.tokens + now_inst.duration_since(self.at).as_secs_f64() * rate).min(burst);
        self.at = now_inst;
        let limit = burst.ceil().max(1.0) as u64;
        if self.tokens < 1.0 {
            let wait_secs = ((1.0 - self.tokens) / rate).ceil().max(1.0) as u64;
            return RateLimitInfo {
                allowed: false,
                limit,
                remaining: 0,
                reset_sec: wait_secs,
            };
        }
        self.tokens -= 1.0;
        let remaining = self.tokens.floor().max(0.0) as u64;
        let reset_sec = if self.tokens >= burst {
            0
        } else {
            ((burst - self.tokens) / rate).ceil().max(1.0) as u64
        };
        RateLimitInfo {
            allowed: true,
            limit,
            remaining,
            reset_sec,
        }
    }
}

pub fn hash(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

pub fn hash_password(password: &str, salt: &str) -> String {
    let mut state = Hmac::<Sha256>::new_from_slice(salt.as_bytes()).expect("any HMAC key length");
    state.update(password.as_bytes());
    let mut derived = state.finalize().into_bytes();
    for _ in 0..10_000 {
        let mut mac = Hmac::<Sha256>::new_from_slice(salt.as_bytes()).expect("any HMAC key length");
        mac.update(&derived);
        derived = mac.finalize().into_bytes();
    }
    hex::encode(derived)
}

pub(crate) fn ct_eq(a: &str, b: &str) -> bool {
    let da = Sha256::digest(a.as_bytes());
    let db = Sha256::digest(b.as_bytes());
    let mut diff = 0u8;
    for (x, y) in da.iter().zip(db.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn bearer_or_api_key(h: &HeaderMap) -> Option<&str> {
    h.get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            let (scheme, rest) = v.split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then(|| rest.trim())
        })
        .or_else(|| h.get("x-api-key")?.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub(crate) fn session_cookie(h: &HeaderMap) -> Option<String> {
    for val in h.get_all(header::COOKIE) {
        let Ok(raw) = val.to_str() else {
            continue;
        };
        for part in raw.split(';') {
            let trimmed = part.trim();
            if let Some((k, v)) = trimmed.split_once('=')
                && k.trim() == SESSION_COOKIE_NAME
            {
                let tok = v.trim();
                if !tok.is_empty() {
                    return Some(tok.to_owned());
                }
            }
        }
    }
    None
}

pub(crate) fn error_type(code: StatusCode) -> &'static str {
    match code.as_u16() {
        401 => "authentication_error",
        403 => "permission_error",
        409 => "conflict_error",
        429 => "rate_limit_error",
        500..=599 => "server_error",
        _ => "api_error",
    }
}

enum RouteAuth {
    Internal,
    AdminSession,
    Evidence { open_route: bool },
    AppKey(&'static str),
}

fn classify_route(method: &Method, path: &str) -> RouteAuth {
    if path.starts_with("/internal/") {
        return RouteAuth::Internal;
    }
    if path.starts_with("/api/v1/evidence/") {
        return RouteAuth::Evidence { open_route: false };
    }
    if path.starts_with("/open/v1/evidence/") {
        return RouteAuth::Evidence { open_route: true };
    }
    if path.starts_with("/api/v1/") {
        return RouteAuth::AdminSession;
    }
    match path {
        "/v1/chat/completions" | "/v1/messages" | "/v1/models" => RouteAuth::AppKey("chat"),
        "/v1/embeddings" => RouteAuth::AppKey("embed"),
        "/open/v1/usage" => RouteAuth::AppKey("*"),
        "/open/v1/events/stream" => RouteAuth::AppKey("events:read"),
        s if s.starts_with("/open/v1/kb/") => RouteAuth::AppKey("kb"),
        s if s.starts_with("/open/v1/algorithms/") => RouteAuth::AppKey("infer"),
        s if s.starts_with("/open/v1/pipelines/") => RouteAuth::AppKey("run"),
        s if s.starts_with("/open/v1/jobs") => RouteAuth::AppKey("jobs"),
        s if s.starts_with("/open/v1/streams") => {
            if *method == Method::GET || s == "/open/v1/streams/multiplex" {
                RouteAuth::AppKey("streams:read")
            } else {
                RouteAuth::AppKey("streams:write")
            }
        }
        s if s.starts_with("/open/v1/devices") => {
            if *method == Method::GET {
                RouteAuth::AppKey("devices:read")
            } else {
                RouteAuth::AppKey("devices:write")
            }
        }
        s if s.starts_with("/open/v1/alerts") => {
            if *method == Method::GET
                || s == "/open/v1/alerts/search"
                || s.ends_with("/evidence-urls")
            {
                RouteAuth::AppKey("alerts:read")
            } else {
                RouteAuth::AppKey("alerts:write")
            }
        }
        s if s.starts_with("/open/v1/webhooks") || s.starts_with("/open/v1/deliveries") => {
            RouteAuth::AppKey("webhooks:manage")
        }
        _ => RouteAuth::AdminSession,
    }
}

fn query_param(query: Option<&str>, key: &str) -> Option<String> {
    let q = query?;
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
            && !v.is_empty()
        {
            return Some(v.to_owned());
        }
    }
    None
}

fn parse_evidence_segments(path: &str) -> Option<(&str, &str)> {
    let rest = path
        .strip_prefix("/open/v1/evidence/")
        .or_else(|| path.strip_prefix("/api/v1/evidence/"))?;
    let (alert_id, filename) = rest.split_once('/')?;
    if !alert_id.is_empty() && !filename.is_empty() && !filename.contains('/') {
        Some((alert_id, filename))
    } else {
        None
    }
}

fn apply_rate_limit_headers(resp: &mut Response, rl: RateLimitInfo) {
    let h = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(&rl.limit.to_string()) {
        h.insert("x-ratelimit-limit", v);
    }
    if let Ok(v) = HeaderValue::from_str(&rl.remaining.to_string()) {
        h.insert("x-ratelimit-remaining", v);
    }
    if let Ok(v) = HeaderValue::from_str(&rl.reset_sec.to_string()) {
        h.insert("x-ratelimit-reset", v);
    }
    if !rl.allowed
        && let Ok(v) = HeaderValue::from_str(&rl.reset_sec.max(1).to_string())
    {
        h.insert(header::RETRY_AFTER, v);
    }
}

fn error_response(code: StatusCode, message: &str) -> Response {
    let mut err = json!({"message": message, "type": error_type(code)});
    if let Some(rid) = logging::current_request_id() {
        err["request_id"] = json!(rid);
    }
    (code, Json(json!({"type": "error", "error": err}))).into_response()
}

pub(crate) type AppAuthError = (
    StatusCode,
    Option<RateLimitInfo>,
    Option<String>,
    &'static str,
);

impl App {
    fn lookup_app_by_digest(&self, digest: &str) -> Result<Option<Value>, StatusCode> {
        let now_ts = now();
        let generation = {
            let guard = self
                .app_cache
                .read()
                .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
            if let Some(map) = guard.1.as_ref() {
                return Ok(map.get(digest).and_then(|a| {
                    let primary_ok = a["digest"].as_str().is_some_and(|d| ct_eq(d, digest));
                    let secondary_ok = a["secondary_digest"]
                        .as_str()
                        .is_some_and(|d| ct_eq(d, digest))
                        && a["secondary_expires_at"].as_u64().unwrap_or(0) > now_ts;
                    (primary_ok || secondary_ok).then(|| a.clone())
                }));
            }
            guard.0
        };
        let rows = self
            .db
            .list("apps")
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let mut map = HashMap::with_capacity(rows.len() * 2);
        let mut found = None;
        for a in rows {
            if let Some(d) = a["digest"].as_str() {
                if ct_eq(d, digest) {
                    found = Some(a.clone());
                }
                map.insert(d.to_owned(), a.clone());
            }
            if let Some(sd) = a["secondary_digest"].as_str()
                && !sd.is_empty()
            {
                if ct_eq(sd, digest) && a["secondary_expires_at"].as_u64().unwrap_or(0) > now_ts {
                    found = Some(a.clone());
                }
                map.insert(sd.to_owned(), a);
            }
        }
        if let Ok(mut guard) = self.app_cache.write()
            && guard.0 == generation
        {
            guard.1 = Some(map);
        }
        Ok(found)
    }

    pub(crate) fn check_app_key(
        &self,
        key: &str,
        scope: &str,
    ) -> Result<(Principal, RateLimitInfo), AppAuthError> {
        let digest = hash(key);
        let app = self
            .lookup_app_by_digest(&digest)
            .map_err(|c| (c, None, None, "authentication lookup failed"))?
            .ok_or((
                StatusCode::UNAUTHORIZED,
                None,
                None,
                "invalid application API key; apply for a dedicated app key in Open Platform",
            ))?;

        if app["disabled"].as_bool() == Some(true) {
            return Err((
                StatusCode::FORBIDDEN,
                None,
                app["id"].as_str().map(str::to_owned),
                "application key is disabled",
            ));
        }
        if let Some(exp) = app["expires_at"].as_u64()
            && exp > 0
            && now() >= exp
        {
            return Err((
                StatusCode::UNAUTHORIZED,
                None,
                app["id"].as_str().map(str::to_owned),
                "application key has expired",
            ));
        }
        if scope != "*"
            && !app["scopes"]
                .as_array()
                .is_some_and(|a| a.iter().any(|s| s.as_str() == Some(scope)))
        {
            return Err((
                StatusCode::FORBIDDEN,
                None,
                app["id"].as_str().map(str::to_owned),
                "application key lacks required scope",
            ));
        }
        let id = app["id"]
            .as_str()
            .ok_or((
                StatusCode::UNAUTHORIZED,
                None,
                None,
                "malformed application record",
            ))?
            .to_string();
        let rate = app["qps"].as_f64().unwrap_or(5.0);
        let rl = {
            let mut buckets = self.buckets.lock().map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    None,
                    Some(id.clone()),
                    "rate limiter unavailable",
                )
            })?;
            buckets
                .entry(id.clone())
                .or_insert(Bucket {
                    tokens: rate,
                    at: Instant::now(),
                })
                .take(rate)
        };
        if !rl.allowed {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                Some(rl),
                Some(id),
                "rate limit exceeded",
            ));
        }
        let tenant_id = app["tenant_id"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        Ok((
            Principal {
                id,
                is_admin: false,
                tenant_id,
                app,
                session_token_hash: None,
            },
            rl,
        ))
    }

    pub(crate) fn check_admin_session(&self, headers: &HeaderMap) -> Result<Principal, StatusCode> {
        let raw = session_cookie(headers).ok_or(StatusCode::UNAUTHORIZED)?;
        let tok_hash = hash(&raw);
        let username = self
            .db
            .get_session(&tok_hash, now())
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
            .ok_or(StatusCode::UNAUTHORIZED)?;
        Ok(Principal::admin(&username, tok_hash))
    }

    pub(crate) fn record_usage(&self, app_id: &str, scope: &str, delta: AppUsageDelta) {
        if let Ok(mut map) = self.usage_buffer.lock() {
            let entry = map
                .entry((app_id.to_owned(), scope.to_owned()))
                .or_default();
            entry.requests += delta.requests;
            entry.errors_4xx += delta.errors_4xx;
            entry.errors_5xx += delta.errors_5xx;
            entry.rate_limited += delta.rate_limited;
            entry.input_tokens += delta.input_tokens;
            entry.output_tokens += delta.output_tokens;
        }
    }

    pub fn flush_usage(&self) -> anyhow::Result<()> {
        let items: Vec<((String, String), AppUsageDelta)> = {
            let mut map = self
                .usage_buffer
                .lock()
                .map_err(|_| anyhow::anyhow!("usage buffer poisoned"))?;
            if map.is_empty() {
                return Ok(());
            }
            map.drain().collect()
        };
        let day = utc_day_string(now());
        for ((app_id, scope), delta) in items {
            if let Err(e) = self.db.record_app_usage(&app_id, &day, &scope, delta) {
                tracing::warn!(app_id = %app_id, scope = %scope, error = %e, "failed to persist app usage");
            }
        }
        Ok(())
    }
}

pub(crate) fn utc_day_string(unix_secs: u64) -> String {
    // Civil date conversion from Unix epoch days (Howard Hinnant's algorithm)
    let z = (unix_secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}")
}

pub async fn guard(State(app): State<App>, mut req: Request, next: Next) -> Response {
    let _ = app.db.count("requests");
    let method = req.method().clone();
    let path = req.uri().path().to_owned();
    let query = req.uri().query().map(str::to_owned);

    match classify_route(&method, &path) {
        RouteAuth::Internal => {
            let ok = bearer_or_api_key(req.headers()).is_some_and(|k| ct_eq(k, &app.worker));
            if !ok {
                return error_response(StatusCode::UNAUTHORIZED, "worker authentication failed");
            }
            req.extensions_mut().insert(Principal {
                id: "@worker".into(),
                is_admin: true,
                tenant_id: None,
                app: Value::Null,
                session_token_hash: None,
            });
            let mut resp = next.run(req).await;
            resp.extensions_mut()
                .insert(LoggedPrincipal("@worker".into()));
            resp
        }
        RouteAuth::AdminSession => match app.check_admin_session(req.headers()) {
            Ok(principal) => {
                let pid = principal.id.clone();
                req.extensions_mut().insert(principal);
                let mut resp = next.run(req).await;
                resp.extensions_mut().insert(LoggedPrincipal(pid));
                resp
            }
            Err(code) => {
                tracing::warn!(status = code.as_u16(), path = %path, "console session required");
                error_response(code, "administrator login session required")
            }
        },
        RouteAuth::Evidence { open_route } => {
            // 1. Signed temporary URL (?exp=...&sig=...) works passwordlessly on both routes
            if let (Some((alert_id, filename)), Some(exp_s), Some(sig)) = (
                parse_evidence_segments(&path),
                query_param(query.as_deref(), "exp"),
                query_param(query.as_deref(), "sig"),
            ) {
                if let Ok(exp) = exp_s.parse::<u64>()
                    && artifacts::verify_evidence_token(
                        &app.evidence_signing_key,
                        alert_id,
                        filename,
                        exp,
                        &sig,
                    )
                {
                    req.extensions_mut().insert(Principal::signed_evidence());
                    let mut resp = next.run(req).await;
                    resp.extensions_mut()
                        .insert(LoggedPrincipal(SIGNED_EVIDENCE_PRINCIPAL.into()));
                    return resp;
                }
                return error_response(
                    StatusCode::UNAUTHORIZED,
                    "invalid or expired evidence signature",
                );
            }
            // 2. Fallback: open route requires App Key (`alerts:read`), console route requires Admin Session
            if open_route {
                let Some(key) = bearer_or_api_key(req.headers()) else {
                    return error_response(
                        StatusCode::UNAUTHORIZED,
                        "evidence requires signed URL or application API key",
                    );
                };
                match app.check_app_key(key, "alerts:read") {
                    Ok((principal, rl)) => {
                        let pid = principal.id.clone();
                        req.extensions_mut().insert(principal);
                        let mut resp = next.run(req).await;
                        apply_rate_limit_headers(&mut resp, rl);
                        let st = resp.status();
                        app.record_usage(
                            &pid,
                            "alerts:read",
                            AppUsageDelta {
                                requests: 1,
                                errors_4xx: u64::from(st.is_client_error()),
                                errors_5xx: u64::from(st.is_server_error()),
                                ..Default::default()
                            },
                        );
                        resp.extensions_mut().insert(LoggedPrincipal(pid));
                        resp
                    }
                    Err((code, rl, app_id, msg)) => {
                        if let Some(aid) = app_id {
                            app.record_usage(
                                &aid,
                                "alerts:read",
                                AppUsageDelta {
                                    requests: 1,
                                    errors_4xx: u64::from(code.is_client_error()),
                                    rate_limited: u64::from(code == StatusCode::TOO_MANY_REQUESTS),
                                    ..Default::default()
                                },
                            );
                        }
                        let mut resp = error_response(code, msg);
                        if let Some(rl) = rl {
                            apply_rate_limit_headers(&mut resp, rl);
                        }
                        resp
                    }
                }
            } else {
                match app.check_admin_session(req.headers()) {
                    Ok(principal) => {
                        let pid = principal.id.clone();
                        req.extensions_mut().insert(principal);
                        let mut resp = next.run(req).await;
                        resp.extensions_mut().insert(LoggedPrincipal(pid));
                        resp
                    }
                    Err(code) => error_response(code, "administrator login session required"),
                }
            }
        }
        RouteAuth::AppKey(scope) => {
            let Some(key) = bearer_or_api_key(req.headers()) else {
                return error_response(
                    StatusCode::UNAUTHORIZED,
                    "application API key required; apply for a dedicated app key in Open Platform",
                );
            };
            match app.check_app_key(key, scope) {
                Ok((principal, rl)) => {
                    let pid = principal.id.clone();
                    req.extensions_mut().insert(principal);
                    let mut resp = next.run(req).await;
                    apply_rate_limit_headers(&mut resp, rl);
                    let st = resp.status();
                    app.record_usage(
                        &pid,
                        scope,
                        AppUsageDelta {
                            requests: 1,
                            errors_4xx: u64::from(st.is_client_error()),
                            errors_5xx: u64::from(st.is_server_error()),
                            ..Default::default()
                        },
                    );
                    resp.extensions_mut().insert(LoggedPrincipal(pid));
                    resp
                }
                Err((code, rl, app_id, msg)) => {
                    if let Some(aid) = app_id {
                        app.record_usage(
                            &aid,
                            scope,
                            AppUsageDelta {
                                requests: 1,
                                errors_4xx: u64::from(code.is_client_error()),
                                rate_limited: u64::from(code == StatusCode::TOO_MANY_REQUESTS),
                                ..Default::default()
                            },
                        );
                    }
                    tracing::warn!(
                        status = code.as_u16(),
                        scope = %scope,
                        path = %path,
                        reason = error_type(code),
                        "open API authentication or authorization denied"
                    );
                    let mut resp = error_response(code, msg);
                    if let Some(rl) = rl {
                        apply_rate_limit_headers(&mut resp, rl);
                    }
                    resp
                }
            }
        }
    }
}

#[derive(Deserialize)]
pub struct LoginBody {
    pub username: String,
    pub password: String,
}

fn is_https_request(headers: &HeaderMap) -> bool {
    headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("https"))
}

fn build_session_cookie(token: &str, max_age: u64, secure: bool) -> String {
    let mut cookie =
        format!("{SESSION_COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={max_age}");
    if secure {
        cookie.push_str("; Secure");
    }
    cookie
}

pub async fn login(
    State(app): State<App>,
    headers: HeaderMap,
    Json(body): Json<LoginBody>,
) -> Result<Response, Error> {
    let username = body.username.trim();
    if username.is_empty() || body.password.is_empty() {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "username and password are required".into(),
        ));
    }
    // Login brute-force protection: 10 attempts / minute per username
    {
        let mut guard = app
            .login_buckets
            .lock()
            .map_err(|_| Error(StatusCode::INTERNAL_SERVER_ERROR, "auth unavailable".into()))?;
        let rl = guard
            .entry(username.to_ascii_lowercase())
            .or_insert_with(|| Bucket::new(10.0))
            .take_with_burst(10.0 / 60.0, 10.0);
        if !rl.allowed {
            return Err(Error(
                StatusCode::TOO_MANY_REQUESTS,
                "too many login attempts, please try again later".into(),
            ));
        }
    }

    let user = app
        .db
        .get_admin_user(username)
        .map_err(Error::from)?
        .ok_or_else(|| {
            Error(
                StatusCode::UNAUTHORIZED,
                "invalid username or password".into(),
            )
        })?;
    let (salt, stored_hash, role) = user;
    let candidate = hash_password(&body.password, &salt);
    if !ct_eq(&candidate, &stored_hash) {
        return Err(Error(
            StatusCode::UNAUTHORIZED,
            "invalid username or password".into(),
        ));
    }

    let raw_token = format!("omnisess_{}{}", id(), id());
    let token_hash = hash(&raw_token);
    let ts = now();
    let expires_at = ts + app.session_ttl_sec;
    app.db
        .create_session(&token_hash, username, ts, expires_at)?;

    let cookie = build_session_cookie(&raw_token, app.session_ttl_sec, is_https_request(&headers));
    let mut resp = Json(json!({
        "username": username,
        "role": role,
        "expires_at": expires_at,
    }))
    .into_response();
    if let Ok(val) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    tracing::info!(username = %username, "administrator logged in");
    Ok(resp)
}

pub async fn logout(State(app): State<App>, headers: HeaderMap) -> Result<Response, Error> {
    if let Some(raw) = session_cookie(&headers) {
        let _ = app.db.delete_session(&hash(&raw));
    }
    let cookie = build_session_cookie("", 0, is_https_request(&headers));
    let mut resp = Json(json!({"ok": true})).into_response();
    if let Ok(val) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    Ok(resp)
}

pub async fn me(
    State(app): State<App>,
    axum::Extension(principal): axum::Extension<Principal>,
) -> Api {
    let username = principal
        .admin_username()
        .ok_or_else(|| Error(StatusCode::UNAUTHORIZED, "not logged in".into()))?;
    let (_, _, role) = app
        .db
        .get_admin_user(username)?
        .ok_or_else(|| Error(StatusCode::UNAUTHORIZED, "user not found".into()))?;
    Ok(Json(json!({
        "username": username,
        "role": role,
    })))
}

#[derive(Deserialize)]
pub struct ChangePasswordBody {
    pub old_password: String,
    pub new_password: String,
}

pub async fn change_password(
    State(app): State<App>,
    axum::Extension(principal): axum::Extension<Principal>,
    Json(body): Json<ChangePasswordBody>,
) -> Api {
    let username = principal
        .admin_username()
        .ok_or_else(|| Error(StatusCode::UNAUTHORIZED, "not logged in".into()))?;
    if body.new_password.len() < 8 || body.new_password.len() > 128 {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "new_password must be 8..128 characters".into(),
        ));
    }
    let (salt, stored_hash, _) = app
        .db
        .get_admin_user(username)?
        .ok_or_else(|| Error(StatusCode::UNAUTHORIZED, "user not found".into()))?;
    if !ct_eq(&hash_password(&body.old_password, &salt), &stored_hash) {
        return Err(Error(
            StatusCode::UNAUTHORIZED,
            "current password is incorrect".into(),
        ));
    }
    let new_salt = id();
    let new_hash = hash_password(&body.new_password, &new_salt);
    app.db
        .update_admin_password(username, &new_salt, &new_hash, now())?;
    app.db
        .delete_user_sessions(username, principal.session_token_hash.as_deref())?;
    tracing::info!(username = %username, "administrator password updated");
    Ok(Json(json!({"ok": true})))
}

#[test]
fn scopes_rate_dual_key_and_no_global_api_key() {
    let app = App::new(":memory:", "admin12345".into(), "worker".into()).unwrap();
    let old_key = "omni-old-key";
    let new_key = "omni-new-key";
    app.db
        .put(
            "apps",
            &json!({
                "id": "a",
                "digest": hash(new_key),
                "secondary_digest": hash(old_key),
                "secondary_expires_at": now() + 3600,
                "qps": 2,
                "scopes": ["chat", "streams:read"],
                "tenant_id": "org-1"
            }),
        )
        .unwrap();

    // Global admin password is NOT accepted as an API key
    assert!(app.check_app_key("admin12345", "chat").is_err());

    // Both primary and unexpired secondary key work
    let (p1, rl1) = app.check_app_key(new_key, "chat").unwrap();
    assert_eq!(p1.id, "a");
    assert_eq!(p1.tenant_id.as_deref(), Some("org-1"));
    assert_eq!(rl1.limit, 2);
    assert!(app.check_app_key(old_key, "streams:read").is_ok());

    // Third call within same instant hits rate limit
    let err = app.check_app_key(new_key, "chat").err().unwrap();
    assert_eq!(err.0, StatusCode::TOO_MANY_REQUESTS);
    assert!(err.1.is_some());

    // Missing scope returns 403
    let err = app.check_app_key(new_key, "streams:write").err().unwrap();
    assert_eq!(err.0, StatusCode::FORBIDDEN);

    // Tenant isolation helper
    assert!(p1.enforce_tenant(Some("org-1")).is_ok());
    assert!(p1.enforce_tenant(Some("org-2")).is_err());
    assert!(p1.enforce_tenant(None).is_err());

    assert!(ct_eq("secret-token", "secret-token"));
    assert!(!ct_eq("secret-token", "secret-token-2"));
}
