use super::*;
use axum::http::{HeaderMap, HeaderValue, header};
use sha2::{Digest, Sha256};

const IDEMPOTENCY_TTL_SEC: u64 = 86_400;

fn extract_idem_key(headers: &HeaderMap) -> Result<Option<String>, Error> {
    let Some(raw) = headers.get("idempotency-key") else {
        return Ok(None);
    };
    let s = raw
        .to_str()
        .map_err(|_| {
            Error(
                StatusCode::BAD_REQUEST,
                "invalid Idempotency-Key header".into(),
            )
        })?
        .trim();
    if s.is_empty() {
        return Ok(None);
    }
    if s.len() > 128
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:/".contains(&b))
    {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "Idempotency-Key must be 1..128 safe ASCII characters".into(),
        ));
    }
    Ok(Some(s.to_owned()))
}

pub async fn run_idempotent<F, Fut>(
    app: &App,
    principal: &auth::Principal,
    route_key: &str,
    headers: &HeaderMap,
    request_body: &Value,
    exec: F,
) -> Result<Response, Error>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Api>,
{
    let Some(idem_key) = extract_idem_key(headers)? else {
        return Ok(exec().await?.into_response());
    };
    let req_bytes = serde_json::to_vec(request_body).unwrap_or_default();
    let req_hash = hex::encode(Sha256::digest(&req_bytes));
    let ts = now();

    if let Some(existing) = app.db.idempotency_begin(
        &principal.id,
        route_key,
        &idem_key,
        &req_hash,
        ts,
        ts + IDEMPOTENCY_TTL_SEC,
    )? {
        if existing.request_hash != req_hash {
            return Err(Error(
                StatusCode::CONFLICT,
                "Idempotency-Key already used with a different request payload".into(),
            ));
        }
        if existing.state != "completed" {
            return Err(Error(
                StatusCode::CONFLICT,
                "request with this Idempotency-Key is still in progress".into(),
            ));
        }
        let status = StatusCode::from_u16(existing.status).unwrap_or(StatusCode::OK);
        let mut resp = Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(existing.response_body))
            .map_err(|e| Error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        resp.headers_mut()
            .insert("idempotency-replayed", HeaderValue::from_static("true"));
        return Ok(resp);
    }

    match exec().await {
        Ok(Json(val)) => {
            let body_str = val.to_string();
            let _ =
                app.db
                    .idempotency_complete(&principal.id, route_key, &idem_key, 200, &body_str);
            Ok(Json(val).into_response())
        }
        Err(e) => {
            let _ = app
                .db
                .idempotency_abort(&principal.id, route_key, &idem_key);
            Err(e)
        }
    }
}
