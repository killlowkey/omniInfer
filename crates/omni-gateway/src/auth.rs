use super::*;
use axum::{extract::Request, http::HeaderMap, middleware::Next};
use sha2::{Digest, Sha256};
use std::time::Instant;

#[derive(Clone)]
pub struct Principal {
    pub id: String,
    pub app: Value,
}
pub struct Bucket {
    tokens: f64,
    at: Instant,
}
impl Bucket {
    fn take(&mut self, rate: f64) -> bool {
        let now = Instant::now();
        self.tokens = (self.tokens + now.duration_since(self.at).as_secs_f64() * rate).min(rate);
        self.at = now;
        if self.tokens < 1. {
            return false;
        }
        self.tokens -= 1.;
        true
    }
}
pub fn hash(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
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
fn token(h: &HeaderMap) -> Option<&str> {
    h.get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            let (scheme, rest) = v.split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then(|| rest.trim())
        })
        .or_else(|| h.get("x-api-key")?.to_str().ok())
        .filter(|s| !s.is_empty())
}
pub(crate) fn error_type(code: StatusCode) -> &'static str {
    match code.as_u16() {
        401 => "authentication_error",
        403 => "permission_error",
        429 => "rate_limit_error",
        500..=599 => "server_error",
        _ => "api_error",
    }
}
pub trait AuthProvider {
    fn check(&self, key: &str, scope: &str) -> Result<Principal, StatusCode>;
}
impl App {
    fn lookup_app_by_digest(&self, digest: &str) -> Result<Option<Value>, StatusCode> {
        let generation = {
            let guard = self
                .app_cache
                .read()
                .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
            if let Some(map) = guard.1.as_ref() {
                return Ok(map.get(digest).and_then(|a| {
                    a["digest"]
                        .as_str()
                        .is_some_and(|d| ct_eq(d, digest))
                        .then(|| a.clone())
                }));
            }
            guard.0
        };
        let rows = self
            .db
            .list("apps")
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let mut map = HashMap::with_capacity(rows.len());
        let mut found = None;
        for a in rows {
            if let Some(d) = a["digest"].as_str() {
                if ct_eq(d, digest) {
                    found = Some(a.clone());
                }
                map.insert(d.to_owned(), a);
            }
        }
        if let Ok(mut guard) = self.app_cache.write()
            && guard.0 == generation
        {
            guard.1 = Some(map);
        }
        Ok(found)
    }
}
impl AuthProvider for App {
    fn check(&self, key: &str, scope: &str) -> Result<Principal, StatusCode> {
        if scope == "internal" {
            if !ct_eq(key, &self.worker) {
                return Err(StatusCode::UNAUTHORIZED);
            }
        } else if !ct_eq(key, &self.admin) {
            let digest = hash(key);
            let app = self
                .lookup_app_by_digest(&digest)?
                .ok_or(StatusCode::UNAUTHORIZED)?;
            if scope == "admin"
                || !app["scopes"]
                    .as_array()
                    .is_some_and(|a| a.iter().any(|s| s == scope))
            {
                return Err(StatusCode::FORBIDDEN);
            }
            let id = app["id"]
                .as_str()
                .ok_or(StatusCode::UNAUTHORIZED)?
                .to_string();
            let rate = app["qps"].as_f64().unwrap_or(5.);
            let mut buckets = self
                .buckets
                .lock()
                .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
            if !buckets
                .entry(id.clone())
                .or_insert(Bucket {
                    tokens: rate,
                    at: Instant::now(),
                })
                .take(rate)
            {
                return Err(StatusCode::TOO_MANY_REQUESTS);
            }
            return Ok(Principal { id, app });
        }
        Ok(Principal {
            id: "@admin".into(),
            app: Value::Null,
        })
    }
}
pub async fn guard(State(app): State<App>, mut req: Request, next: Next) -> Response {
    let _ = app.db.count("requests");
    let path = req.uri().path().to_owned();
    let scope = match path.as_str() {
        s if s.starts_with("/internal/") => "internal",
        "/v1/chat/completions" | "/v1/messages" | "/v1/models" => "chat",
        "/v1/embeddings" => "embed",
        s if s.starts_with("/open/v1/kb/") => "kb",
        s if s.starts_with("/open/v1/algorithms/") => "infer",
        s if s.starts_with("/open/v1/pipelines/") => "run",
        s if s.starts_with("/open/v1/jobs") => "jobs",
        _ => "admin",
    };
    match token(req.headers())
        .ok_or(StatusCode::UNAUTHORIZED)
        .and_then(|key| app.check(key, scope))
    {
        Ok(principal) => {
            let pid = principal.id.clone();
            req.extensions_mut().insert(principal);
            let mut resp = next.run(req).await;
            resp.extensions_mut().insert(LoggedPrincipal(pid));
            resp
        }
        Err(code) => {
            tracing::warn!(
                status = code.as_u16(),
                scope = %scope,
                path = %path,
                reason = error_type(code),
                "request authentication or authorization denied"
            );
            let mut err = json!({"message": code.to_string(), "type": error_type(code)});
            if let Some(rid) = logging::current_request_id() {
                err["request_id"] = json!(rid);
            }
            (code, Json(json!({"type": "error", "error": err}))).into_response()
        }
    }
}
#[test]
fn scopes_and_rate() {
    let app = App::new(":memory:", "admin".into(), "worker".into()).unwrap();
    app.db
        .put(
            "apps",
            &json!({"id":"a","digest":hash("key"),"qps":1,"scopes":["chat"]}),
        )
        .unwrap();
    let mut h = HeaderMap::new();
    h.insert("x-api-key", "key".parse().unwrap());
    assert!(matches!(
        app.check(token(&h).unwrap(), "admin"),
        Err(StatusCode::FORBIDDEN)
    ));
    assert!(app.check("key", "chat").is_ok());
    h.insert("authorization", "bearer key".parse().unwrap());
    assert!(matches!(
        app.check(token(&h).unwrap(), "chat"),
        Err(StatusCode::TOO_MANY_REQUESTS)
    ));
    assert!(app.check("admin", "internal").is_err());
    assert!(ct_eq("secret-token", "secret-token"));
    assert!(!ct_eq("secret-token", "secret-token-2"));
    assert_eq!(
        error_type(StatusCode::INTERNAL_SERVER_ERROR),
        "server_error"
    );
    assert_eq!(
        error_type(StatusCode::TOO_MANY_REQUESTS),
        "rate_limit_error"
    );
}
