use super::*;
use axum::body::Body;
use axum::extract::Query;
use axum::response::sse::{Event, Sse};
use omni_orchestrator::Graph;
use std::collections::HashMap;
use std::convert::Infallible;
use tokio::io::AsyncReadExt;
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
pub(crate) fn validate_business_context(v: &mut Value) -> anyhow::Result<()> {
    if let Some(tid) = v["tenant_id"].as_str() {
        let trimmed = tid.trim().to_owned();
        if trimmed.is_empty() {
            v["tenant_id"] = Value::Null;
        } else {
            validate_slug(&trimmed)?;
            v["tenant_id"] = json!(trimmed);
        }
    } else if !v["tenant_id"].is_null() {
        anyhow::bail!("tenant_id must be a string");
    }

    if let Some(eid) = v["external_id"].as_str() {
        let trimmed = eid.trim().to_owned();
        if trimmed.is_empty() {
            v["external_id"] = Value::Null;
        } else {
            ensure!(trimmed.len() <= 128, "external_id exceeds 128 characters");
            v["external_id"] = json!(trimmed);
        }
    } else if !v["external_id"].is_null() {
        anyhow::bail!("external_id must be a string");
    }

    if !v["metadata"].is_null() {
        ensure!(v["metadata"].is_object(), "metadata must be a JSON object");
        ensure!(
            v["metadata"].to_string().len() <= 16_384,
            "metadata exceeds 16 KB limit"
        );
    }
    Ok(())
}

fn is_sensitive_header_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("auth")
        || lower.contains("token")
        || lower.contains("secret")
        || lower.contains("key")
        || lower.contains("cookie")
}

pub(crate) fn redact(kind: &str, mut v: Value) -> Value {
    if let Some(obj) = v.as_object_mut() {
        obj.remove("digest");
        let has_secondary = obj
            .remove("secondary_digest")
            .and_then(|x| x.as_str().map(|s| !s.is_empty()))
            .unwrap_or(false)
            && obj
                .get("secondary_expires_at")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > now();
        if kind == "apps" {
            obj.insert("has_secondary_key".into(), json!(has_secondary));
        }
        let has_secret = obj
            .remove("secret")
            .and_then(|x| x.as_str().map(|s| !s.is_empty()))
            .unwrap_or(false);
        if kind == "webhooks" {
            obj.insert("has_secret".into(), json!(has_secret));
            if let Some(headers) = obj.get_mut("headers").and_then(Value::as_object_mut) {
                for (k, val) in headers.iter_mut() {
                    if is_sensitive_header_name(k) && val.as_str().is_some_and(|s| !s.is_empty()) {
                        *val = json!("***");
                    }
                }
            }
        }
        if kind == "deliveries" {
            obj.remove("payload");
            obj.remove("target_override");
        }
    }
    v
}
fn kind_needs_redaction(kind: &str) -> bool {
    matches!(kind, "apps" | "webhooks" | "deliveries")
}

pub async fn list(
    State(app): State<App>,
    Path(kind): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Result<Response, Error> {
    let bounded_kind = matches!(kind.as_str(), "deliveries" | "events" | "runs" | "jobs");
    if !bounded_kind && kind != "nodes" {
        check_kind(&kind)?
    }
    let limit = if bounded_kind {
        Some(
            q.get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(200)
                .clamp(1, 1000),
        )
    } else {
        q.get("limit")
            .and_then(|s| s.parse::<usize>().ok())
            .map(|l| l.clamp(1, 10_000))
    };
    let db = app.db.clone();
    if !kind_needs_redaction(&kind) {
        let raw_json = tokio::task::spawn_blocking(move || match limit {
            Some(lim) => db.list_limit_raw_json(&kind, lim),
            None => db.list_raw_json(&kind),
        })
        .await
        .map_err(|e| anyhow::anyhow!("list task failed: {e}"))??;
        return Ok((
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            raw_json,
        )
            .into_response());
    }
    let rows = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<Value>> {
        let items = match limit {
            Some(lim) => db.list_limit(&kind, lim)?,
            None => db.list(&kind)?,
        };
        Ok(items.into_iter().map(|r| redact(&kind, r)).collect())
    })
    .await
    .map_err(|e| anyhow::anyhow!("list task failed: {e}"))??;
    Ok(Json(json!(rows)).into_response())
}
pub(crate) fn validate_slug(s: &str) -> anyhow::Result<()> {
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
fn allow_private_urls() -> bool {
    !matches!(
        std::env::var("OMNI_ALLOW_PRIVATE_URLS")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}
fn is_blocked_v4(ip: std::net::Ipv4Addr, allow_private: bool) -> bool {
    let oct = ip.octets();
    let is_alibaba_imds = oct == [100, 100, 100, 200];
    if ip.is_unspecified() || ip.is_link_local() || ip.is_multicast() || is_alibaba_imds {
        return true;
    }
    if !allow_private {
        let is_cgnat = oct[0] == 100 && (oct[1] & 0xc0) == 64;
        if ip.is_loopback()
            || ip.is_private()
            || ip.is_broadcast()
            || ip.is_documentation()
            || is_cgnat
        {
            return true;
        }
    }
    false
}
fn check_ip_addr(ip: std::net::IpAddr, allow_private: bool) -> anyhow::Result<()> {
    match ip {
        std::net::IpAddr::V4(v4) => {
            ensure!(
                !is_blocked_v4(v4, allow_private),
                "endpoint address forbidden"
            );
        }
        std::net::IpAddr::V6(v6) => {
            let segs = v6.segments();
            let seg0 = segs[0];
            let is_link_local = (seg0 & 0xffc0) == 0xfe80;
            let is_ula = (seg0 & 0xfe00) == 0xfc00;
            let is_aws_v6_imds = segs == [0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254];
            if v6.is_unspecified() || is_link_local || v6.is_multicast() || is_aws_v6_imds {
                anyhow::bail!("endpoint address forbidden");
            }
            if let Some(v4) = v6.to_ipv4_mapped() {
                ensure!(
                    !is_blocked_v4(v4, allow_private),
                    "endpoint address forbidden"
                );
            } else if !allow_private && (v6.is_loopback() || is_ula) {
                anyhow::bail!("endpoint address forbidden");
            }
        }
    }
    Ok(())
}
pub(crate) fn validate_url_opts(
    s: &str,
    allowed_schemes: &[&str],
    allow_private: bool,
) -> anyhow::Result<()> {
    let u = reqwest::Url::parse(s)?;
    ensure!(
        allowed_schemes.contains(&u.scheme())
            && u.host().is_some()
            && u.username().is_empty()
            && u.password().is_none(),
        "invalid endpoint"
    );
    let raw_host = u.host_str().context("invalid endpoint")?;
    let clean_host = raw_host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.')
        .to_ascii_lowercase();
    ensure!(
        !matches!(
            clean_host.as_str(),
            "metadata.google.internal" | "metadata.goog" | "instance-data"
        ),
        "metadata endpoint forbidden"
    );
    if let Ok(ip) = clean_host.parse::<std::net::IpAddr>() {
        check_ip_addr(ip, allow_private)?;
    } else if !allow_private
        && (clean_host == "localhost"
            || clean_host.ends_with(".localhost")
            || clean_host.ends_with(".local"))
    {
        anyhow::bail!("private hostname forbidden");
    }
    Ok(())
}
pub(crate) fn validate_url(s: &str) -> anyhow::Result<()> {
    validate_url_opts(s, &["http", "https"], allow_private_urls())
}
fn validate(app: &App, kind: &str, v: &mut Value) -> anyhow::Result<()> {
    field(v, "name")?;
    match kind {
        "apps" => {
            validate_business_context(v)?;
            let scopes = v["scopes"].as_array().context("scopes")?;
            ensure!(
                !scopes.is_empty()
                    && scopes
                        .iter()
                        .all(|s| s.as_str().is_some_and(auth::is_valid_scope)),
                "invalid scope"
            );
            ensure!(
                (1..=10000).contains(&v["qps"].as_u64().unwrap_or(0)),
                "invalid qps"
            );
            if v["disabled"].is_null() {
                v["disabled"] = json!(false);
            } else {
                ensure!(v["disabled"].is_boolean(), "disabled must be a boolean");
            }
            for list_field in [
                "allowed_models",
                "allowed_algorithms",
                "allowed_kbs",
                "allowed_pipelines",
            ] {
                if !v[list_field].is_null() {
                    let arr = v[list_field]
                        .as_array()
                        .with_context(|| format!("{list_field} must be a list"))?;
                    ensure!(
                        arr.iter().all(|item| item.is_string()),
                        "{list_field} entries must be strings"
                    );
                }
            }
            if let Some(hook) = v["callback_id"].as_str() {
                if hook.trim().is_empty() {
                    v["callback_id"] = Value::Null;
                } else {
                    app.db.get("webhooks", hook)?;
                }
            }
        }
        "webhooks" => {
            validate_business_context(v)?;
            validate_url(field(v, "url")?)?;
            ensure!(
                matches!(
                    field(v, "format")?,
                    "json" | "dingtalk" | "wecom" | "feishu"
                ),
                "unknown webhook format"
            );
            ensure!(v["events"].is_array(), "events must be a list");
            if v["enabled"].is_null() {
                v["enabled"] = json!(true);
            } else {
                ensure!(v["enabled"].is_boolean(), "enabled must be a boolean");
            }
            if !v["timeout_sec"].is_null() {
                let t = v["timeout_sec"].as_u64().context("invalid timeout_sec")?;
                ensure!((3..=60).contains(&t), "timeout_sec must be 3..60");
            }
            if !v["max_attempts"].is_null() {
                let m = v["max_attempts"].as_u64().context("invalid max_attempts")?;
                ensure!((1..=12).contains(&m), "max_attempts must be 1..12");
            }
            if !v["headers"].is_null() {
                let map = v["headers"]
                    .as_object()
                    .context("headers must be a JSON object")?;
                ensure!(map.len() <= 32, "too many custom headers (max 32)");
                for (k, val) in map {
                    ensure!(
                        !k.trim().is_empty() && !omni_webhook::is_reserved_header(k),
                        "reserved or empty webhook header '{k}'"
                    );
                    ensure!(val.is_string(), "header '{k}' value must be a string");
                }
            }
            if !v["filters"].is_null() {
                let f = v["filters"]
                    .as_object()
                    .context("filters must be a JSON object")?;
                if let Some(ms) = f.get("min_score").filter(|x| !x.is_null()) {
                    let s = ms.as_f64().context("invalid filters.min_score")?;
                    ensure!(
                        s.is_finite() && (0.0..=1.0).contains(&s),
                        "invalid filters.min_score"
                    );
                }
            }
        }
        "pipelines" => {
            Graph::parse(v)?;
            if let Some(nodes) = v["nodes"].as_array() {
                for node in nodes {
                    if node["type"].as_str() == Some("vlm_analyze")
                        && let Some(mid) = node["model"]
                            .as_str()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        && let Ok(model) = app.db.get("models", mid)
                    {
                        app.ensure_model_supports_vision(&model)?;
                    }
                }
            }
        }
        "algorithms" | "models" => {
            let engine = field(v, "engine")?.to_owned();
            ensure!(v.get("api_key").is_none(), "use key_env");
            if kind == "models" {
                let _: omni_core::ModelSpec = serde_json::from_value(v.clone())?;
                ensure!(
                    omni_hal::supported_model_engines().contains(&engine.as_str()),
                    "unsupported model"
                );
                if let Some(s) = v["base_url"].as_str().filter(|s| !s.is_empty()) {
                    validate_url(s)?
                }
                if engine == "triton" {
                    validate_url(field(v, "url")?)?;
                }
                let disabled = if v["disabled"].is_null() {
                    false
                } else {
                    v["disabled"]
                        .as_bool()
                        .context("disabled must be a boolean")?
                };
                v["disabled"] = json!(disabled);
                if !disabled {
                    app.ensure_engine_enabled_for_model(v)?;
                }
            } else {
                let _: omni_core::AlgorithmSpec = serde_json::from_value(v.clone())?;
                ensure!(
                    omni_hal::supported_cv_engines().contains(&engine.as_str()),
                    "unsupported algorithm engine"
                );
                if matches!(engine.as_str(), "http" | "triton") {
                    validate_url(field(v, "url")?)?;
                }
                if engine == "plugin" {
                    field(v, "plugin")?;
                }
                if !v["threshold"].is_null() {
                    let t = v["threshold"].as_f64().context("invalid threshold")?;
                    ensure!(
                        t.is_finite() && (0.0..=1.0).contains(&t),
                        "invalid threshold"
                    );
                }
                if !v["iou_threshold"].is_null() {
                    let t = v["iou_threshold"]
                        .as_f64()
                        .context("invalid iou_threshold")?;
                    ensure!(
                        t.is_finite() && (0.0..=1.0).contains(&t),
                        "invalid iou_threshold"
                    );
                }
                if !v["max_det"].is_null() {
                    let n = v["max_det"].as_u64().context("invalid max_det")?;
                    ensure!((1..=500).contains(&n), "invalid max_det");
                }
                if !v["batch_size"].is_null() {
                    let n = v["batch_size"].as_u64().context("invalid batch_size")?;
                    ensure!((1..=128).contains(&n), "invalid batch_size");
                }
            }
            if matches!(engine.as_str(), "onnx" | "ultralytics") {
                field(v, "path")?;
            }
        }
        "knowledge-bases" => {
            if let Some(model) = v["embedding_model"].as_str() {
                if model.trim().is_empty() {
                    v["embedding_model"] = Value::Null;
                } else {
                    app.db.get("models", model)?;
                }
            }
        }
        "streams" => {
            normalize_and_validate_stream(app, v)?;
        }
        _ => anyhow::bail!("bad resource"),
    }
    Ok(())
}
pub(crate) fn pick_default_vlm_model(app: &App) -> Option<String> {
    for preferred in ["ollama-qwen3-vl", "local-vlm"] {
        if let Ok(m) = app.db.get("models", preferred)
            && !app.is_model_disabled(&m)
            && model_supports_vision(&m)
        {
            return Some(preferred.to_owned());
        }
    }
    if let Ok(models) = app.db.list("models") {
        // Prefer explicitly declared vision/VLM models first
        for m in &models {
            if !app.is_model_disabled(m)
                && model_is_explicit_vision(m)
                && let Some(mid) = m["id"].as_str()
            {
                return Some(mid.to_owned());
            }
        }
        // Fallback to any enabled vision-capable model (e.g. mock/demo)
        for m in &models {
            if !app.is_model_disabled(m)
                && model_supports_vision(m)
                && let Some(mid) = m["id"].as_str()
            {
                return Some(mid.to_owned());
            }
        }
    }
    None
}

pub(crate) fn normalize_vlm_review(
    app: &App,
    raw: &Value,
    require_model: bool,
) -> anyhow::Result<Value> {
    let obj = raw.as_object();
    let mut model = obj
        .and_then(|o| o.get("model"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if let Some(ref mid) = model {
        let m = app.db.get("models", mid)?;
        app.ensure_model_enabled(&m)?;
        app.ensure_model_supports_vision(&m)?;
    } else if require_model {
        model = pick_default_vlm_model(app);
        ensure!(model.is_some(), "vlm_review.model is required");
    }

    let trigger_strategy = obj
        .and_then(|o| o.get("trigger_strategy"))
        .and_then(Value::as_str)
        .unwrap_or("gray_zone");
    ensure!(
        matches!(trigger_strategy, "always" | "gray_zone" | "by_label"),
        "vlm_review.trigger_strategy must be always, gray_zone, or by_label"
    );

    let low_threshold = obj
        .and_then(|o| o.get("low_threshold"))
        .and_then(Value::as_f64)
        .unwrap_or(0.35);
    let high_threshold = obj
        .and_then(|o| o.get("high_threshold"))
        .and_then(Value::as_f64)
        .unwrap_or(0.80);
    ensure!(
        low_threshold.is_finite() && (0.0..=1.0).contains(&low_threshold),
        "invalid vlm_review.low_threshold"
    );
    ensure!(
        high_threshold.is_finite() && (0.0..=1.0).contains(&high_threshold),
        "invalid vlm_review.high_threshold"
    );
    if trigger_strategy == "gray_zone" {
        ensure!(
            low_threshold < high_threshold,
            "vlm_review.low_threshold must be less than high_threshold"
        );
    }

    let trigger_labels: Vec<String> = obj
        .and_then(|o| o.get("trigger_labels"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::trim).filter(|s| !s.is_empty()))
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let evidence_mode = obj
        .and_then(|o| o.get("evidence_mode"))
        .and_then(Value::as_str)
        .unwrap_or("full_and_crops");
    ensure!(
        matches!(
            evidence_mode,
            "full" | "full_and_crops" | "full_and_temporal" | "all"
        ),
        "invalid vlm_review.evidence_mode"
    );

    let max_crops = obj
        .and_then(|o| o.get("max_crops"))
        .and_then(Value::as_u64)
        .unwrap_or(3);
    ensure!((1..=4).contains(&max_crops), "invalid vlm_review.max_crops");

    let pad_ratio = obj
        .and_then(|o| o.get("pad_ratio"))
        .and_then(Value::as_f64)
        .unwrap_or(0.15);
    ensure!(
        pad_ratio.is_finite() && (0.0..=0.5).contains(&pad_ratio),
        "invalid vlm_review.pad_ratio"
    );

    let decision_mode = obj
        .and_then(|o| o.get("decision_mode"))
        .and_then(Value::as_str)
        .unwrap_or("vlm_veto");
    ensure!(
        matches!(decision_mode, "vlm_veto" | "vlm_enhance" | "consensus"),
        "invalid vlm_review.decision_mode"
    );

    let vlm_weight = obj
        .and_then(|o| o.get("vlm_weight"))
        .and_then(Value::as_f64)
        .unwrap_or(0.6);
    ensure!(
        vlm_weight.is_finite() && (0.0..=1.0).contains(&vlm_weight),
        "invalid vlm_review.vlm_weight"
    );

    let consensus_threshold = obj
        .and_then(|o| o.get("consensus_threshold"))
        .and_then(Value::as_f64)
        .unwrap_or(0.6);
    ensure!(
        consensus_threshold.is_finite() && (0.0..=1.0).contains(&consensus_threshold),
        "invalid vlm_review.consensus_threshold"
    );

    let prompt = obj
        .and_then(|o| o.get("prompt"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_owned();

    Ok(json!({
        "model": model.unwrap_or_default(),
        "prompt": prompt,
        "trigger_strategy": trigger_strategy,
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
        "trigger_labels": trigger_labels,
        "evidence_mode": evidence_mode,
        "max_crops": max_crops,
        "pad_ratio": pad_ratio,
        "decision_mode": decision_mode,
        "vlm_weight": vlm_weight,
        "consensus_threshold": consensus_threshold,
    }))
}

pub(crate) fn normalize_and_validate_stream(app: &App, v: &mut Value) -> anyhow::Result<()> {
    validate_business_context(v)?;
    field(v, "url")?;

    let pipeline_id = v["pipeline_id"]
        .as_str()
        .map(str::trim)
        .unwrap_or("")
        .to_owned();
    if !pipeline_id.is_empty() {
        app.db.get("pipelines", &pipeline_id)?;
    }
    v["pipeline_id"] = json!(pipeline_id);

    let explicit_analysis_mode = v["analysis_mode"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some();
    let analysis_mode = if let Some(m) = v["analysis_mode"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        ensure!(
            matches!(m, "small_only" | "hybrid" | "large_only"),
            "analysis_mode must be small_only, hybrid, or large_only"
        );
        m.to_owned()
    } else if let Some(dm) = v["detect_mode"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        ensure!(
            matches!(dm, "small_model" | "zero_shot"),
            "detect_mode must be small_model or zero_shot"
        );
        if dm == "zero_shot" {
            "large_only".to_owned()
        } else {
            "hybrid".to_owned()
        }
    } else {
        "hybrid".to_owned()
    };
    v["analysis_mode"] = json!(analysis_mode);
    v["detect_mode"] = json!(if analysis_mode == "large_only" {
        "zero_shot"
    } else {
        "small_model"
    });

    if analysis_mode == "large_only" {
        v["engine"] = json!(if explicit_analysis_mode {
            "large_only"
        } else {
            "zero_shot"
        });
        if v["algorithm_id"].is_null() {
            v["algorithm_id"] = json!("");
        }
        let mut raw_review = if v["vlm_review"].is_object() {
            v["vlm_review"].clone()
        } else {
            json!({})
        };
        if raw_review["prompt"]
            .as_str()
            .is_none_or(|s| s.trim().is_empty())
            && let Some(zsp) = v["zero_shot_prompt"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            raw_review["prompt"] = json!(zsp);
        }
        let normalized_review = normalize_vlm_review(app, &raw_review, pipeline_id.is_empty())?;
        if let Some(p) = normalized_review["prompt"]
            .as_str()
            .filter(|s| !s.is_empty())
        {
            v["zero_shot_prompt"] = json!(p);
        }
        v["vlm_review"] = normalized_review;
    } else {
        let has_plugins = v["plugins"].as_array().is_some_and(|arr| !arr.is_empty());
        if has_plugins {
            let arr = v["plugins"].as_array().context("plugins must be a list")?;
            let mut normalized_plugins = Vec::with_capacity(arr.len());
            let mut enabled_count = 0usize;
            for item in arr {
                let obj = item.as_object().context("plugin mount must be an object")?;
                let pname = obj
                    .get("plugin")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("plugin name is required")?;
                validate_slug(pname)?;
                let enabled = obj.get("enabled").and_then(Value::as_bool).unwrap_or(true);
                if enabled {
                    enabled_count += 1;
                }
                if let Some(t) = obj.get("threshold").filter(|x| !x.is_null()) {
                    let tf = t.as_f64().context("invalid plugin threshold")?;
                    ensure!(
                        tf.is_finite() && (0.0..=1.0).contains(&tf),
                        "invalid plugin threshold"
                    );
                }
                if let Some(cls) = obj.get("classes").filter(|x| !x.is_null()) {
                    let carr = cls.as_array().context("plugin classes must be a list")?;
                    ensure!(
                        carr.iter().all(|c| c.is_string()),
                        "plugin classes must be strings"
                    );
                }
                if let Some(params) = obj.get("params").filter(|x| !x.is_null()) {
                    ensure!(params.is_object(), "plugin params must be an object");
                }
                let mut clean = item.clone();
                clean["plugin"] = json!(pname);
                clean["enabled"] = json!(enabled);
                normalized_plugins.push(clean);
            }
            ensure!(
                enabled_count > 0,
                "at least one algorithm plugin must be enabled"
            );
            v["plugins"] = Value::Array(normalized_plugins);

            let mut eng_cfg = if v["engine_config"].is_object() {
                v["engine_config"].clone()
            } else {
                let fallback_eng = v["engine"]
                    .as_str()
                    .filter(|s| {
                        !s.is_empty() && *s != "plugin" && *s != "large_only" && *s != "zero_shot"
                    })
                    .unwrap_or("onnx");
                json!({"engine": fallback_eng})
            };
            let engine_id = eng_cfg["engine"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("onnx")
                .to_owned();
            ensure!(
                omni_hal::supported_cv_engines().contains(&engine_id.as_str())
                    && engine_id != "plugin",
                "unsupported stream engine '{engine_id}'"
            );
            ensure!(
                !app.disabled_engines().contains(&engine_id),
                "engine '{engine_id}' is disabled"
            );
            if matches!(engine_id.as_str(), "http" | "triton") {
                validate_url(field(&eng_cfg, "url")?)?;
            }
            if let Some(t) = eng_cfg.get("threshold").filter(|x| !x.is_null()) {
                let tf = t.as_f64().context("invalid engine_config.threshold")?;
                ensure!(
                    tf.is_finite() && (0.0..=1.0).contains(&tf),
                    "invalid engine_config.threshold"
                );
            }
            eng_cfg["engine"] = json!(engine_id);
            v["engine"] = json!(engine_id);
            v["engine_config"] = eng_cfg;
            if v["algorithm_id"].is_null() {
                v["algorithm_id"] = json!("");
            }
        } else {
            let algo = app.db.get("algorithms", field(v, "algorithm_id")?)?;
            if v["engine"].is_null()
                || v["engine"]
                    .as_str()
                    .is_some_and(|s| s.is_empty() || s == "zero_shot" || s == "large_only")
            {
                v["engine"] = algo["engine"].clone();
            }
        }

        if analysis_mode == "hybrid" && (v["vlm_review"].is_object() || pipeline_id.is_empty()) {
            let raw_review = if v["vlm_review"].is_object() {
                v["vlm_review"].clone()
            } else {
                json!({})
            };
            v["vlm_review"] = normalize_vlm_review(app, &raw_review, pipeline_id.is_empty())?;
        }
    }

    v["running"] = json!(false);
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
    let fps = v["fps"].as_f64().context("invalid fps")?;
    ensure!(fps.is_finite() && fps > 0.0 && fps <= 120.0, "invalid fps");
    let threshold = v["threshold"].as_f64().context("invalid threshold")?;
    ensure!(
        threshold.is_finite() && (0.0..=1.0).contains(&threshold),
        "invalid threshold"
    );
    let cooldown = v["cooldown"].as_f64().context("invalid cooldown")?;
    ensure!(cooldown.is_finite() && cooldown >= 0.0, "invalid cooldown");
    if !v["diff"].is_null() {
        let diff = v["diff"].as_f64().context("invalid diff")?;
        ensure!(diff.is_finite() && diff >= 0.0, "invalid diff");
    }
    if !v["min_dwell_sec"].is_null() {
        let dwell = v["min_dwell_sec"]
            .as_f64()
            .context("invalid min_dwell_sec")?;
        ensure!(dwell.is_finite() && dwell >= 0.0, "invalid min_dwell_sec");
    }
    Ok(())
}

pub(crate) fn build_worker_stream_payload(
    app: &App,
    s: &Value,
    source_config: Option<Value>,
) -> anyhow::Result<(Value, Value)> {
    let analysis_mode = s["analysis_mode"]
        .as_str()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| {
            if s["detect_mode"].as_str() == Some("zero_shot") {
                "large_only"
            } else {
                "hybrid"
            }
        });

    let mut body = s.clone();
    body["analysis_mode"] = json!(analysis_mode);
    if body["pipeline_id"].is_null() {
        body["pipeline_id"] = json!("");
    }
    if let Some(cfg) = source_config {
        body["source_config"] = cfg;
    }

    if analysis_mode == "large_only" {
        let sched_spec = json!({
            "id": "_large_only",
            "name": "纯大模型视觉巡检",
            "engine": "onnx"
        });
        body["algorithm"] = sched_spec.clone();
        return Ok((sched_spec, body));
    }

    let enabled_plugins: Vec<String> = s["plugins"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter(|p| p["enabled"].as_bool().unwrap_or(true))
                .filter_map(|p| {
                    p["plugin"]
                        .as_str()
                        .map(str::trim)
                        .filter(|n| !n.is_empty())
                })
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    if !enabled_plugins.is_empty() {
        let eng = s["engine_config"]["engine"]
            .as_str()
            .filter(|x| !x.is_empty())
            .or_else(|| {
                s["engine"]
                    .as_str()
                    .filter(|x| !x.is_empty() && *x != "plugin")
            })
            .unwrap_or("onnx");
        let device = s["engine_config"]["device"].as_str().unwrap_or("auto");
        let weight = s["engine_config"]["weight"]
            .as_str()
            .or_else(|| s["engine_config"]["path"].as_str());
        let mut sched_spec = json!({
            "engine": eng,
            "device": device,
            "plugins": enabled_plugins,
        });
        if let Some(w) = weight.filter(|x| !x.is_empty()) {
            sched_spec["path"] = json!(w);
        }
        // Provide a compatible `algorithm` summary for older worker code paths
        body["algorithm"] = json!({
            "id": format!("stream-{}", s["id"].as_str().unwrap_or("s")),
            "name": s["name"].as_str().unwrap_or("Stream Engine"),
            "engine": eng,
            "path": weight,
            "device": device,
            "precision": s["engine_config"]["precision"].clone(),
            "threshold": s["engine_config"]["threshold"].as_f64().unwrap_or(0.25),
        });
        return Ok((sched_spec, body));
    }

    let algorithm = app.db.get("algorithms", field(s, "algorithm_id")?)?;
    body["algorithm"] = algorithm.clone();
    Ok((algorithm, body))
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
    let existing_before = if kind == "models" {
        app.db.get(&kind, &key).ok()
    } else {
        None
    };
    if kind == "models"
        && v.get("disabled").is_none_or(Value::is_null)
        && let Some(old) = existing_before.as_ref()
        && !old["disabled"].is_null()
    {
        v["disabled"] = old["disabled"].clone();
    }
    validate(&app, &kind, &mut v)?;
    v["created"] = json!(now());
    let _stream_guard = if kind == "streams" {
        Some(app.stream_locks.lock_for(&key).await)
    } else {
        None
    };
    let mut is_new_app = true;
    if let Ok(old) = app.db.get(&kind, &key) {
        if kind == "streams" && old["running"] == true {
            return Err(anyhow::anyhow!("stop before editing").into());
        }
        let old_emb = old["embedding_model"]
            .as_str()
            .filter(|s| !s.trim().is_empty());
        let new_emb = v["embedding_model"]
            .as_str()
            .filter(|s| !s.trim().is_empty());
        if kind == "knowledge-bases" && old_emb != new_emb {
            return Err(
                anyhow::anyhow!("create a new knowledge base to change embedding model").into(),
            );
        }
        if !old["created"].is_null() {
            v["created"] = old["created"].clone();
        }
        if kind == "models" && !old["deployed_on"].is_null() {
            v["deployed_on"] = old["deployed_on"].clone();
        }
        if kind == "webhooks" {
            if v["secret"].is_null()
                || (v["secret"].as_str() == Some("") && v["clear_secret"] != true)
            {
                v["secret"] = old["secret"].clone();
            }
            if let (Some(new_h), Some(old_h)) =
                (v["headers"].as_object_mut(), old["headers"].as_object())
            {
                for (k, val) in new_h.iter_mut() {
                    if val.as_str() == Some("***")
                        && let Some(prev) = old_h.get(k)
                    {
                        *val = prev.clone();
                    }
                }
            }
        }
        if kind == "apps" {
            v["digest"] = old["digest"].clone();
            if !old["secondary_digest"].is_null() {
                v["secondary_digest"] = old["secondary_digest"].clone();
            }
            if !old["secondary_expires_at"].is_null() {
                v["secondary_expires_at"] = old["secondary_expires_at"].clone();
            }
            if !old["rotated_at"].is_null() {
                v["rotated_at"] = old["rotated_at"].clone();
            }
            is_new_app = false;
        }
    }
    if kind == "webhooks"
        && let Some(obj) = v.as_object_mut()
    {
        obj.remove("clear_secret");
    }
    let api_key = format!("omni-{}", id());
    if kind == "apps" && is_new_app {
        v["digest"] = json!(auth::hash(&api_key));
    }
    app.db.put(&kind, &v)?;
    if kind == "apps" {
        app.invalidate_app_cache();
    }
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
    let _stream_guard = if kind == "streams" {
        Some(app.stream_locks.lock_for(&key).await)
    } else {
        None
    };
    if kind == "streams" && app.db.get(&kind, &key)?["running"] == true {
        return Err(anyhow::anyhow!("stop before deleting").into());
    }
    let existed = app.db.delete(&kind, &key)?;
    if !existed {
        return Err(Error(
            StatusCode::NOT_FOUND,
            format!("{kind}/{key} not found"),
        ));
    }
    if kind == "streams" {
        app.streams.remove(&key);
    }
    if kind == "knowledge-bases" {
        omni_kb::invalidate_vector_cache();
    }
    if kind == "apps" {
        if let Ok(mut buckets) = app.buckets.lock() {
            buckets.remove(&key);
        }
        app.invalidate_app_cache();
    }
    Ok(Json(json!({"ok":true})))
}
pub async fn heartbeat(State(app): State<App>, Json(mut node): Json<Value>) -> Api {
    let key = field(&node, "id")?.to_owned();
    validate_slug(&key)?;
    // Internal worker heartbeats are authenticated by OMNI_WORKER_TOKEN and commonly use private/pod IPs.
    validate_url_opts(field(&node, "url")?, &["http", "https"], true)?;
    let app_for_blocking = app.clone();
    let key_for_blocking = key.clone();
    let (prev_seen, ts, resp) =
        tokio::task::spawn_blocking(move || -> anyhow::Result<(Option<u64>, u64, Value)> {
            let prev_seen = match app_for_blocking.db.get("nodes", &key_for_blocking) {
                Ok(old) => {
                    node["disabled_until"] = old["disabled_until"].clone();
                    old["seen"].as_u64()
                }
                Err(_) => None,
            };
            let ts = now();
            node["seen"] = json!(ts);
            app_for_blocking.db.put("nodes", &node)?;

            // Passively merge GB28181 live device snapshots carried in heartbeat (if any).
            if let Some(live_devs) = node["gb28181"]["devices"].as_array() {
                devices::merge_heartbeat_gb_devices(
                    &app_for_blocking,
                    &key_for_blocking,
                    live_devs,
                );
            }

            let mut resp = json!({
                "artifact_version": app_for_blocking.artifacts.version(),
            });
            if let Ok(mut gb_cfg) = app_for_blocking.db.get("meta", "gb28181_config") {
                let ingress = gb_cfg["ingress_node_id"].as_str().unwrap_or("").trim();
                if !ingress.is_empty() && ingress != key_for_blocking.as_str() {
                    gb_cfg["enabled"] = json!(false);
                }
                resp["gb28181_config"] = gb_cfg;
            }
            Ok((prev_seen, ts, resp))
        })
        .await
        .map_err(|e| anyhow::anyhow!("heartbeat task failed: {e}"))??;

    if prev_seen.is_none_or(|s| ts.saturating_sub(s) > 30) {
        tracing::info!(
            node_id = %key,
            "worker node online"
        );
    }
    Ok(Json(resp))
}
pub async fn reload(State(app): State<App>) -> Api {
    let mut plugins = std::collections::BTreeSet::new();
    let mut found = false;
    for node in omni_scheduler::SchedulerBackend::rank(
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
        if let Some(nid) = node["id"].as_str() {
            let mut latest = app.db.get("nodes", nid).unwrap_or_else(|_| node.clone());
            latest["plugins"] = r["plugins"].clone();
            app.db.put("nodes", &latest)?;
        }
        found = true;
    }
    if !found {
        return Err(Error::upstream(anyhow::anyhow!("no live worker")));
    }
    Ok(Json(json!({"plugins":plugins})))
}
pub async fn test(
    State(app): State<App>,
    axum::Extension(user): axum::Extension<auth::Principal>,
    Path(key): Path<String>,
    uri: axum::extract::OriginalUri,
    Json(input): Json<Value>,
) -> Api {
    if !input.is_object() {
        return Err(anyhow::anyhow!("input must be a JSON object").into());
    }
    let kind = if uri.path().starts_with("/api/v1/models/") {
        "models"
    } else {
        "algorithms"
    };
    if kind == "algorithms" {
        user.enforce_allowlist("allowed_algorithms", &key)?;
    }
    let spec = app.db.get(kind, &key)?;
    if kind == "models" {
        app.ensure_model_enabled(&spec)?;
        let engine = field(&spec, "engine")?;
        if !omni_hal::supported_cv_engines().contains(&engine) {
            return Err(anyhow::anyhow!(
                "model engine '{engine}' is an LLM/VLM model; test via /v1/chat/completions"
            )
            .into());
        }
    }
    Ok(Json(
        app.infer(&spec, &input).await.map_err(Error::upstream)?,
    ))
}
pub async fn set_model_status(
    State(app): State<App>,
    Path(key): Path<String>,
    Json(body): Json<Value>,
) -> Api {
    let disabled = body["disabled"]
        .as_bool()
        .context("disabled boolean required")?;
    let mut spec = app.db.get("models", &key)?;
    if disabled {
        if spec["deployed_on"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
        {
            return Err(anyhow::anyhow!("unload before disabling").into());
        }
    } else {
        app.ensure_engine_enabled_for_model(&spec)?;
    }
    spec["disabled"] = json!(disabled);
    app.db.put("models", &spec)?;
    tracing::info!(model_id = %key, disabled, "model status updated");
    Ok(Json(redact("models", spec)))
}
pub async fn deploy(
    State(app): State<App>,
    Path(key): Path<String>,
    uri: axum::extract::OriginalUri,
) -> Api {
    let mut spec = app.db.get("models", &key)?;
    let load = uri.path().ends_with("/load");
    if load {
        app.ensure_model_enabled(&spec)?;
        let engine = field(&spec, "engine")?.to_owned();
        if !omni_hal::supported_cv_engines().contains(&engine.as_str()) {
            return Err(
                anyhow::anyhow!("model engine '{engine}' is not a loadable CV runtime").into(),
            );
        }
        let live = live_workers(&app)?;
        let node = if let Some(n) = spec["deployed_on"].as_str().filter(|s| !s.is_empty())
            && let Some(found) = live.into_iter().find(|w| w["id"].as_str() == Some(n))
        {
            found
        } else {
            spec["deployed_on"] = Value::Null;
            app.worker_for(&spec)?
        };
        app.post(&node, "/load", &json!({"model": spec}))
            .await
            .map_err(Error::upstream)?;
        spec["deployed_on"] = node["id"].clone();
        app.db.put("models", &spec)?;
        tracing::info!(
            model_id = %key,
            node_id = %node["id"].as_str().unwrap_or(""),
            engine = %engine,
            "model loaded on worker"
        );
        return Ok(Json(spec));
    }
    if let Some(n) = spec["deployed_on"].as_str() {
        match app.db.get("nodes", n) {
            Ok(node) => {
                if let Err(e) = app.post(&node, "/unload", &json!({"model": spec})).await {
                    tracing::warn!(model = %key, node = %n, error = %e, "unload failed, clearing local state");
                }
            }
            Err(e) => {
                tracing::warn!(model = %key, node = %n, error = %e, "unload node missing, clearing local state");
            }
        }
    }
    spec["deployed_on"] = Value::Null;
    app.db.put("models", &spec)?;
    tracing::info!(model_id = %key, "model unloaded");
    Ok(Json(spec))
}
pub(crate) async fn start_or_stop_stream(
    app: &App,
    key: &str,
    start: bool,
) -> Result<Value, Error> {
    // Serialize per-stream state transitions without holding the global lock across worker RPCs.
    let _guard = app.stream_locks.lock_for(key).await;
    let mut s = app.db.get("streams", key)?;
    if s["running"] == start {
        return Ok(s);
    }
    if start {
        if let Some(pid) = s["pipeline_id"].as_str().filter(|p| !p.trim().is_empty()) {
            app.db.get("pipelines", pid)?;
        }
        let (source_config, preferred_node) = devices::resolve_stream_source(app, &s)?;
        let (sched_spec, body) = build_worker_stream_payload(app, &s, source_config)?;
        let node = if let Some(nid) = preferred_node.as_deref() {
            let mut spec = sched_spec.clone();
            spec["node_id"] = json!(nid);
            app.worker_for(&spec)
                .or_else(|_| app.worker_for(&sched_spec))?
        } else {
            app.worker_for(&sched_spec)?
        };
        // Worker `/streams/start` is non-blocking (SIP INVITE/decode happen in background), but
        // guard against a wedged worker so a single stream cannot hang the control plane.
        let started = tokio::time::timeout(
            Duration::from_secs(15),
            app.post(&node, "/streams/start", &body),
        )
        .await
        .map_err(|_| Error::upstream(anyhow::anyhow!("worker stream start timed out")))?
        .map_err(Error::upstream)?;
        drop(started);
        s["node_id"] = node["id"].clone();
        tracing::info!(
            stream_id = %key,
            node_id = %node["id"].as_str().unwrap_or(""),
            analysis_mode = %s["analysis_mode"].as_str().unwrap_or("hybrid"),
            algorithm_id = %s["algorithm_id"].as_str().unwrap_or(""),
            "stream started"
        );
    } else {
        if let Some(node_id) = s["node_id"].as_str().filter(|id| !id.is_empty()) {
            match app.db.get("nodes", node_id) {
                Ok(node) => {
                    match tokio::time::timeout(
                        Duration::from_secs(10),
                        app.post(&node, "/streams/stop", &json!({"id": key})),
                    )
                    .await
                    {
                        Ok(Ok(_)) => {}
                        Ok(Err(e)) => {
                            tracing::warn!(stream = %key, node = %node_id, error = %e, "stream stop on node failed, forcing local stop");
                        }
                        Err(_) => {
                            tracing::warn!(stream = %key, node = %node_id, "stream stop on node timed out, forcing local stop");
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!(stream = %key, node = %node_id, error = %e, "stream node missing, forcing local stop");
                }
            }
        }
        s["node_id"] = Value::Null;
        tracing::info!(stream_id = %key, "stream stopped");
    }
    s["running"] = json!(start);
    app.db.put("streams", &s)?;
    app.streams
        .set_running(key, start, s["node_id"].as_str().map(str::to_owned));
    Ok(s)
}
pub async fn stream_action(
    State(app): State<App>,
    Path(key): Path<String>,
    uri: axum::extract::OriginalUri,
) -> Api {
    let start = uri.path().ends_with("/start");
    Ok(Json(start_or_stop_stream(&app, &key, start).await?))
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
#[derive(Deserialize, Default)]
pub struct RotateAppBody {
    #[serde(default)]
    pub grace_period_sec: Option<u64>,
}

pub async fn rotate_app(
    State(app): State<App>,
    Path(key): Path<String>,
    body: Option<Json<RotateAppBody>>,
) -> Api {
    let mut item = app.db.get("apps", &key)?;
    let grace = body
        .and_then(|b| b.0.grace_period_sec)
        .unwrap_or(86_400)
        .min(30 * 86_400);
    let ts = now();
    if grace > 0 && item["digest"].as_str().is_some_and(|s| !s.is_empty()) {
        item["secondary_digest"] = item["digest"].clone();
        item["secondary_expires_at"] = json!(ts + grace);
    } else if let Some(obj) = item.as_object_mut() {
        obj.remove("secondary_digest");
        obj.remove("secondary_expires_at");
    }
    let api_key = format!("omni-{}", id());
    item["digest"] = json!(auth::hash(&api_key));
    item["rotated_at"] = json!(ts);
    app.db.put("apps", &item)?;
    app.invalidate_app_cache();
    item["key"] = json!(api_key);
    Ok(Json(redact("apps", item)))
}

pub async fn app_usage(State(app): State<App>, Path(key): Path<String>) -> Api {
    let item = app.db.get("apps", &key)?;
    let _ = app.flush_usage();
    let rows = app.db.query_app_usage(&key, 90)?;
    Ok(Json(json!({
        "app_id": key,
        "name": item["name"],
        "tenant_id": item["tenant_id"],
        "qps": item["qps"],
        "daily": rows,
    })))
}

pub async fn retry_failed_deliveries(
    State(app): State<App>,
    body: Option<Json<open_api::RetryFailedBody>>,
) -> Api {
    let req = body.map(|b| b.0).unwrap_or_default();
    let retried =
        app.outbox
            .retry_failed(req.webhook_id.as_deref(), None, req.limit.unwrap_or(100))?;
    Ok(Json(json!({"ok": true, "retried": retried})))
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
pub async fn stream_snapshot(
    State(app): State<App>,
    Path(key): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Api {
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
    let want_raw = matches!(q.get("raw").map(String::as_str), Some("1" | "true"));
    let meta_only = matches!(q.get("meta_only").map(String::as_str), Some("1" | "true"));
    let mut params = Vec::new();
    if want_raw {
        params.push("raw=true".to_owned());
    }
    if meta_only {
        params.push("meta_only=true".to_owned());
    }
    // Pass through optional resize/skip-image hints so preview callers never download full frames.
    if let Some(inc) = q.get("include_image").map(String::as_str) {
        match inc {
            "0" | "false" => params.push("include_image=false".to_owned()),
            "1" | "true" => params.push("include_image=true".to_owned()),
            _ => {}
        }
    }
    if let Some(mw) = q.get("max_width").and_then(|v| v.parse::<u16>().ok()) {
        params.push(format!("max_width={}", mw.min(3840)));
    }
    let path = if params.is_empty() {
        format!("/streams/{key}/snapshot")
    } else {
        format!("/streams/{key}/snapshot?{}", params.join("&"))
    };
    // Snapshot must be fast even when a worker is wedged or a camera has no first frame yet.
    let fallback = || {
        Ok(Json(
            json!({"id": key, "running": true, "image": null, "detections": []}),
        ))
    };
    match tokio::time::timeout(Duration::from_secs(6), app.get(&node, &path)).await {
        Ok(Ok(resp)) => {
            match tokio::time::timeout(Duration::from_secs(6), resp.json::<Value>()).await {
                Ok(Ok(body)) => Ok(Json(body)),
                _ => fallback(),
            }
        }
        _ => fallback(),
    }
}
pub async fn stream_mjpeg(
    State(app): State<App>,
    Path(key): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Result<Response, Error> {
    let s = app.db.get("streams", &key)?;
    if s["running"] != true {
        return Err(Error(StatusCode::NOT_FOUND, "stream is not running".into()));
    }
    let node_id = s["node_id"]
        .as_str()
        .ok_or_else(|| Error(StatusCode::NOT_FOUND, "stream has no active worker".into()))?;
    let node = app.db.get("nodes", node_id)?;
    let mut params = Vec::new();
    if matches!(q.get("annotated").map(String::as_str), Some("1" | "true")) {
        params.push("annotated=true".to_owned());
    }
    if let Some(qual) = q.get("quality").and_then(|v| v.parse::<u8>().ok()) {
        params.push(format!("quality={}", qual.clamp(40, 95)));
    }
    if let Some(mw) = q.get("max_width").and_then(|v| v.parse::<u16>().ok()) {
        params.push(format!("max_width={}", mw.min(3840)));
    }
    if let Some(mfps) = q
        .get("max_fps")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
    {
        params.push(format!("max_fps={:.2}", mfps.clamp(1.0, 60.0)));
    }
    let path = if params.is_empty() {
        format!("/streams/{key}/mjpeg")
    } else {
        format!("/streams/{key}/mjpeg?{}", params.join("&"))
    };
    let resp = app.get_stream(&node, &path).await?;
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("multipart/x-mixed-replace; boundary=frame")
        .to_owned();
    let body = Body::from_stream(resp.bytes_stream());
    Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, content_type)
        .header(
            axum::http::header::CACHE_CONTROL,
            "no-store, no-cache, must-revalidate",
        )
        .header("x-accel-buffering", "no")
        .body(body)
        .map_err(|e| Error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct StreamMuxItem {
    pub id: String,
    #[serde(default = "default_mux_max_width")]
    pub max_width: u16,
    #[serde(default = "default_mux_max_fps")]
    pub max_fps: f32,
    #[serde(default = "default_mux_quality")]
    pub quality: u8,
    #[serde(default)]
    pub annotated: bool,
    #[serde(default = "default_mux_include_frames")]
    pub include_frames: bool,
}
fn default_mux_max_width() -> u16 {
    640
}
fn default_mux_max_fps() -> f32 {
    15.0
}
fn default_mux_quality() -> u8 {
    72
}
fn default_mux_include_frames() -> bool {
    true
}
#[derive(Debug, Deserialize)]
pub struct StreamMuxReq {
    #[serde(default)]
    pub streams: Vec<StreamMuxItem>,
}

pub async fn stream_multiplex(
    State(app): State<App>,
    Json(req): Json<StreamMuxReq>,
) -> Result<Response, Error> {
    if req.streams.is_empty() {
        return Err(Error(StatusCode::BAD_REQUEST, "streams is required".into()));
    }
    let mut by_node: HashMap<String, (Value, Vec<StreamMuxItem>)> = HashMap::new();
    let mut seen = HashSet::new();
    for mut item in req.streams.into_iter().take(64) {
        if !seen.insert(item.id.clone()) {
            continue;
        }
        let Ok(s) = app.db.get("streams", &item.id) else {
            continue;
        };
        if s["running"] != true {
            continue;
        }
        let Some(node_id) = s["node_id"].as_str().filter(|v| !v.is_empty()) else {
            continue;
        };
        let Ok(node) = app.db.get("nodes", node_id) else {
            continue;
        };
        item.max_width = item.max_width.min(3840);
        item.quality = item.quality.clamp(40, 95);
        item.max_fps = if item.max_fps.is_finite() && item.max_fps > 0.0 {
            item.max_fps.clamp(1.0, 60.0)
        } else {
            15.0
        };
        by_node
            .entry(node_id.to_owned())
            .or_insert_with(|| (node, Vec::new()))
            .1
            .push(item);
    }
    if by_node.is_empty() {
        return Err(Error(
            StatusCode::NOT_FOUND,
            "no running streams available".into(),
        ));
    }

    if by_node.len() == 1 {
        let (_, (node, items)) = by_node.into_iter().next().unwrap();
        let resp = app
            .post_stream(&node, "/streams/multiplex", &json!({"streams": items}))
            .await?;
        let body = Body::from_stream(resp.bytes_stream());
        return Response::builder()
            .status(StatusCode::OK)
            .header(
                axum::http::header::CONTENT_TYPE,
                "application/x-omni-stream-mux",
            )
            .header(
                axum::http::header::CACHE_CONTROL,
                "no-store, no-cache, must-revalidate",
            )
            .header("x-accel-buffering", "no")
            .body(body)
            .map_err(|e| Error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
    }

    // Multi-worker fan-in: parse complete binary mux packets per worker so frames never interleave.
    let mut upstreams = Vec::with_capacity(by_node.len());
    for (_, (node, items)) in by_node {
        if let Ok(resp) = app
            .post_stream(&node, "/streams/multiplex", &json!({"streams": items}))
            .await
        {
            upstreams.push(resp);
        }
    }
    if upstreams.is_empty() {
        return Err(Error(
            StatusCode::BAD_GATEWAY,
            "failed to connect to upstream workers".into(),
        ));
    }

    let (tx, mut rx) = tokio::sync::mpsc::channel::<axum::body::Bytes>(64);
    for resp in upstreams {
        let tx_clone = tx.clone();
        tokio::spawn(async move {
            use futures_util::StreamExt;
            let mut stream = resp.bytes_stream();
            let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
            const MAX_PACKET: usize = 16 * 1024 * 1024;
            while let Some(chunk_res) = tokio::select! {
                _ = tx_clone.closed() => return,
                next = stream.next() => next,
            } {
                let Ok(chunk) = chunk_res else {
                    break;
                };
                buf.extend_from_slice(&chunk);
                loop {
                    if buf.len() < 7 {
                        break;
                    }
                    let id_len = u16::from_be_bytes([buf[1], buf[2]]) as usize;
                    let payload_len = u32::from_be_bytes([buf[3], buf[4], buf[5], buf[6]]) as usize;
                    let total = 7usize.saturating_add(id_len).saturating_add(payload_len);
                    if total > MAX_PACKET {
                        buf.clear();
                        return;
                    }
                    if buf.len() < total {
                        break;
                    }
                    let pkt: Vec<u8> = buf.drain(..total).collect();
                    if tx_clone.send(axum::body::Bytes::from(pkt)).await.is_err() {
                        return;
                    }
                }
            }
        });
    }
    drop(tx);

    let merged = async_stream::stream! {
        while let Some(pkt) = rx.recv().await {
            yield Ok::<_, std::io::Error>(pkt);
        }
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(
            axum::http::header::CONTENT_TYPE,
            "application/x-omni-stream-mux",
        )
        .header(
            axum::http::header::CACHE_CONTROL,
            "no-store, no-cache, must-revalidate",
        )
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(merged))
        .map_err(|e| Error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}
pub async fn stream_events(
    State(app): State<App>,
    Path(key): Path<String>,
) -> Result<Response, Error> {
    let s = app.db.get("streams", &key)?;
    if s["running"] != true {
        return Err(Error(StatusCode::NOT_FOUND, "stream is not running".into()));
    }
    let node_id = s["node_id"]
        .as_str()
        .ok_or_else(|| Error(StatusCode::NOT_FOUND, "stream has no active worker".into()))?;
    let node = app.db.get("nodes", node_id)?;
    let path = format!("/streams/{key}/events");
    let resp = app.get_stream(&node, &path).await?;
    let body = Body::from_stream(resp.bytes_stream());
    Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(body)
        .map_err(|e| Error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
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
pub(crate) fn validate_weight_name(name: &str) -> anyhow::Result<String> {
    let trimmed = name.trim();
    ensure!(
        !trimmed.is_empty()
            && trimmed.len() <= 128
            && trimmed.as_bytes()[0].is_ascii_alphanumeric()
            && !trimmed.contains('/')
            && !trimmed.contains('\\')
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
    let mut merged: std::collections::BTreeMap<String, Value> = Default::default();
    let store = app.artifacts.clone();
    if let Ok(stored) = tokio::task::spawn_blocking(move || store.list_weights()).await {
        for item in stored {
            if let Some(name) = item["name"].as_str() {
                merged.insert(name.to_owned(), item);
            }
        }
    }
    let workers = live_workers(&app)?;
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
    body: Body,
) -> Api {
    let raw_name = params
        .get("name")
        .map(String::as_str)
        .context("missing name query parameter")?;
    let name = validate_weight_name(raw_name)?;
    let stored = app.artifacts.save_weight_stream(&name, body).await?;
    let version = app.artifacts.version();
    let weight_path = app.artifacts.weight_path(&name);

    // Notify live workers to pull from control plane; fall back to streaming from disk
    // for legacy/mock workers that do not expose `/artifacts/sync`.
    let workers = live_workers(&app)?;
    let mut synced_meta = stored;
    for node in workers {
        let base = field(&node, "url")?.trim_end_matches('/');
        let sync_res = app
            .client
            .post(format!("{base}/artifacts/sync"))
            .bearer_auth(&app.worker)
            .json(&json!({"version": version, "weight": name}))
            .send()
            .await;
        match sync_res {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(v) = resp.json::<Value>().await
                    && let Some(meta) = v.get("weight").filter(|w| w.is_object())
                {
                    synced_meta = meta.clone();
                }
            }
            Ok(resp) if resp.status() == StatusCode::NOT_FOUND => {
                // Stream from disk without buffering the full file in RAM.
                if let Ok(mut file) = tokio::fs::File::open(&weight_path).await {
                    let file_stream = async_stream::stream! {
                        let mut buf = vec![0u8; 64 * 1024];
                        loop {
                            match file.read(&mut buf).await {
                                Ok(0) => break,
                                Ok(n) => yield Ok::<_, std::io::Error>(axum::body::Bytes::copy_from_slice(&buf[..n])),
                                Err(e) => {
                                    yield Err(e);
                                    break;
                                }
                            }
                        }
                    };
                    let push = app
                        .client
                        .post(format!("{base}/weights"))
                        .query(&[("name", &name)])
                        .bearer_auth(&app.worker)
                        .header("content-type", "application/octet-stream")
                        .body(reqwest::Body::wrap_stream(file_stream))
                        .send()
                        .await;
                    if let Ok(r) = push {
                        if !r.status().is_success() {
                            let status = r.status();
                            let detail = r.text().await.unwrap_or_default();
                            return Err(Error::upstream(anyhow::anyhow!(
                                "worker upload failed ({status}): {detail}"
                            )));
                        }
                        if let Ok(v) = r.json::<Value>().await {
                            synced_meta = v;
                        }
                    }
                }
            }
            Ok(resp) => {
                tracing::warn!(
                    node = %node["id"].as_str().unwrap_or(""),
                    status = %resp.status(),
                    "worker artifact sync returned error; will retry on heartbeat"
                );
            }
            Err(e) => {
                tracing::warn!(
                    node = %node["id"].as_str().unwrap_or(""),
                    error = %e.without_url(),
                    "worker artifact sync unreachable; will retry on heartbeat"
                );
            }
        }
    }
    Ok(Json(synced_meta))
}
pub async fn delete_weight(State(app): State<App>, Path(name): Path<String>) -> Api {
    let safe = validate_weight_name(&name)?;
    let mut deleted = app.artifacts.delete_weight(&safe).await?;
    let workers = live_workers(&app)?;
    for node in workers {
        let base = field(&node, "url")?.trim_end_matches('/');
        if let Ok(response) = app
            .client
            .delete(format!("{base}/weights/{safe}"))
            .bearer_auth(&app.worker)
            .send()
            .await
            && response.status().is_success()
        {
            deleted = true;
        }
    }
    if !deleted {
        return Err(anyhow::anyhow!("weight file not found").into());
    }
    Ok(Json(json!({"ok": true, "name": safe})))
}
