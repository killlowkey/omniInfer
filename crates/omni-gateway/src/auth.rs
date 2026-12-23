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
fn token(h: &HeaderMap) -> Option<&str> {
    h.get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .or_else(|| h.get("x-api-key")?.to_str().ok())
        .filter(|s| !s.is_empty())
}
pub trait AuthProvider {
    fn check(&self, key: &str, scope: &str) -> Result<Principal, StatusCode>;
}
impl AuthProvider for App {
    fn check(&self, key: &str, scope: &str) -> Result<Principal, StatusCode> {
        if scope == "internal" {
            if key != self.worker {
                return Err(StatusCode::UNAUTHORIZED);
            }
        } else if key != self.admin {
            let digest = hash(key);
            let app = self
                .db
                .list("apps")
                .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
                .into_iter()
                .find(|a| a["digest"] == digest)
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
    let path = req.uri().path();
    let scope = match path {
        "/internal/heartbeat" | "/internal/trigger" => "internal",
        "/v1/chat/completions" | "/v1/messages" | "/v1/models" => "chat",
        "/v1/embeddings" => "embed",
        s if s.starts_with("/open/v1/kb/") => "kb",
        s if s.starts_with("/open/v1/algorithms/") => "infer",
        s if s.starts_with("/open/v1/pipelines/") => "run",
        s if s.starts_with("/open/v1/jobs") => "jobs",
        _ => "admin",
    };
    match token(req.headers()).ok_or(StatusCode::UNAUTHORIZED).and_then(|key|app.check(key,scope)){
 Ok(principal)=>{req.extensions_mut().insert(principal);next.run(req).await}
 Err(code)=>(code,Json(json!({"type":"error","error":{"message":code.to_string(),"type":match code.as_u16(){401=>"authentication_error",403=>"permission_error",_=>"rate_limit_error"}}}))).into_response()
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
    h.insert("authorization", "Bearer key".parse().unwrap());
    assert!(matches!(
        app.check(token(&h).unwrap(), "chat"),
        Err(StatusCode::TOO_MANY_REQUESTS)
    ));
    assert!(app.check("admin", "internal").is_err());
}
