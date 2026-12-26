use super::*;
use omni_scheduler::{LocalPoolScheduler, SchedulerBackend, ShardedStreamRegistry};

const GB28181_META_ID: &str = "gb28181_config";

fn check(cond: bool, msg: &str) -> anyhow::Result<()> {
    ensure!(cond, "{msg}");
    Ok(())
}

pub(crate) fn redact_device(mut v: Value) -> Value {
    if let Some(obj) = v.as_object_mut() {
        let has_password = obj
            .get("password")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        obj.remove("password");
        obj.insert("has_password".into(), json!(has_password));
    }
    v
}

pub(crate) fn redact_gb_config(mut v: Value) -> Value {
    if let Some(obj) = v.as_object_mut() {
        let has_password = obj
            .get("password")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        obj.remove("password");
        obj.insert("has_password".into(), json!(has_password));
    }
    v
}

pub(crate) fn default_gb_config() -> Value {
    json!({
        "id": GB28181_META_ID,
        "enabled": false,
        "ingress_node_id": "",
        "sip_id": "34020000002000000001",
        "sip_domain": "3402000000",
        "listen_host": "0.0.0.0",
        "listen_port": 5060,
        "public_ip": "",
        "password": "",
        "rtp_port_start": 30000,
        "rtp_port_end": 30200,
        "media_server_rtsp_template": "",
    })
}

pub(crate) fn get_gb_config_raw(app: &App) -> Value {
    app.db
        .get("meta", GB28181_META_ID)
        .unwrap_or_else(|_| default_gb_config())
}

fn live_workers(app: &App) -> anyhow::Result<Vec<Value>> {
    Ok(LocalPoolScheduler.rank(&app.db.list("nodes")?, &Value::Null, now()))
}

fn pick_worker(app: &App, preferred_node_id: Option<&str>) -> anyhow::Result<Value> {
    let workers = live_workers(app)?;
    if let Some(nid) = preferred_node_id.filter(|s| !s.is_empty())
        && let Some(found) = workers.iter().find(|n| n["id"].as_str() == Some(nid))
    {
        return Ok(found.clone());
    }
    workers
        .into_iter()
        .next()
        .context("no compatible live worker")
}

fn sanitize_slug_part(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches(['-', '.']);
    if trimmed.is_empty() {
        "ch".into()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn validate_media_relay_url(s: &str) -> anyhow::Result<()> {
    admin::validate_url_opts(s, &["http", "https", "rtsp", "rtsps"], true)
        .map_err(|_| anyhow::anyhow!("invalid media relay URL"))
}

fn validate_gb_id(id_str: &str) -> anyhow::Result<()> {
    let s = id_str.trim();
    ensure!(
        (4..=64).contains(&s.len())
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
        "invalid GB28181 device ID"
    );
    Ok(())
}

fn find_device_by_gb_id(app: &App, gb_id: &str) -> anyhow::Result<Option<Value>> {
    for d in app.db.find_by_json_eq("devices", "gb_device_id", gb_id)? {
        if d["protocol"].as_str() == Some("gb28181") {
            return Ok(Some(d));
        }
    }
    Ok(None)
}

/// Passively merges live GB28181 device status carried in worker heartbeats.
pub(crate) fn merge_heartbeat_gb_devices(app: &App, node_id: &str, live_devs: &[Value]) {
    for ld in live_devs {
        let Some(gb_id) = ld["gb_device_id"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let Ok(existing) = find_device_by_gb_id(app, gb_id) else {
            continue;
        };
        let was_existing = existing.is_some();
        let prev = existing.clone();
        let mut record = existing.unwrap_or_else(|| {
            json!({
                "id": format!("gb-{}", sanitize_slug_part(gb_id)),
                "name": ld["name"].as_str().unwrap_or(gb_id),
                "protocol": "gb28181",
                "gb_device_id": gb_id,
                "transport": ld["transport"].as_str().unwrap_or("udp"),
                "region": "默认园区",
                "channels": [],
                "created": now(),
            })
        });
        record["ip"] = ld["ip"].clone();
        record["port"] = ld["port"].clone();
        record["status"] = ld["status"].clone();
        record["last_seen"] = ld["last_seen"].clone();
        record["node_id"] = json!(node_id);
        if ld["channels"].as_array().is_some_and(|a| !a.is_empty()) {
            record["channels"] = ld["channels"].clone();
        }
        for k in ["manufacturer", "model", "firmware"] {
            if record[k].as_str().unwrap_or("").is_empty()
                && let Some(s) = ld[k].as_str().filter(|s| !s.is_empty())
            {
                record[k] = json!(s);
            }
        }
        if was_existing && let Some(old) = prev {
            let unchanged = old["ip"] == record["ip"]
                && old["port"] == record["port"]
                && old["status"] == record["status"]
                && old["node_id"] == record["node_id"]
                && old["channels"] == record["channels"]
                && old["manufacturer"] == record["manufacturer"]
                && old["model"] == record["model"]
                && old["firmware"] == record["firmware"];
            let old_seen = old["last_seen"].as_u64().unwrap_or(0);
            let new_seen = record["last_seen"].as_u64().unwrap_or(0);
            if unchanged && new_seen.saturating_sub(old_seen) < 15 {
                continue;
            }
        }
        let _ = app.db.put("devices", &record);
    }
}

/// Resolves private device source_config and optional preferred worker node when starting a stream.
pub(crate) fn resolve_stream_source(
    app: &App,
    stream: &Value,
) -> anyhow::Result<(Option<Value>, Option<String>)> {
    let url = stream["url"].as_str().unwrap_or("").trim();
    let lower = url.to_ascii_lowercase();
    let proto_hint = stream["protocol"]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut device: Option<Value> = None;
    if let Some(did) = stream["device_id"].as_str().filter(|s| !s.is_empty()) {
        device = app.db.get("devices", did).ok();
    }

    if lower.starts_with("onvif://") || proto_hint == "onvif" {
        let (url_dev, url_ch) = if lower.starts_with("onvif://") {
            let rest = url.get(8..).unwrap_or("").trim_matches('/');
            let mut parts = rest.splitn(2, '/');
            (
                parts.next().filter(|s| !s.is_empty()),
                parts.next().filter(|s| !s.is_empty()),
            )
        } else {
            (None, None)
        };
        let dev_id = stream["device_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or(url_dev);
        let ch_token = stream["channel_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or(url_ch);
        if device.is_none()
            && let Some(did) = dev_id
        {
            device = app.db.get("devices", did).ok();
        }
        let dev = device.context("ONVIF device not found for stream")?;
        let channels = dev["channels"].as_array();
        let matched = channels.and_then(|arr| {
            ch_token
                .and_then(|tok| {
                    arr.iter()
                        .find(|c| c["token"].as_str() == Some(tok) || c["id"].as_str() == Some(tok))
                })
                .or_else(|| arr.first())
        });
        let transport = stream["transport"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or_else(|| dev["transport"].as_str())
            .unwrap_or("rtsp");
        let cfg = json!({
            "endpoint": dev["endpoint"].as_str().unwrap_or(""),
            "media_url": dev["media_url"].as_str().unwrap_or(""),
            "ptz_url": dev["ptz_url"].as_str().unwrap_or(""),
            "username": dev["username"].as_str().unwrap_or(""),
            "password": dev["password"].as_str().unwrap_or(""),
            "profile_token": ch_token
                .or_else(|| matched.and_then(|c| c["token"].as_str()))
                .unwrap_or(""),
            "rtsp_url": matched.and_then(|c| c["rtsp_url"].as_str()).unwrap_or(""),
            "snapshot_url": matched.and_then(|c| c["snapshot_url"].as_str()).unwrap_or(""),
            "transport": transport,
        });
        return Ok((Some(cfg), None));
    }

    if lower.starts_with("gb28181://") || proto_hint == "gb28181" {
        let (url_dev, url_ch) = if lower.starts_with("gb28181://") {
            let rest = url.get(10..).unwrap_or("").trim_matches('/');
            let mut parts = rest.splitn(2, '/');
            (
                parts.next().filter(|s| !s.is_empty()),
                parts.next().filter(|s| !s.is_empty()),
            )
        } else {
            (None, None)
        };
        if device.is_none()
            && let Some(gid) = url_dev
        {
            device = find_device_by_gb_id(app, gid)?;
        }
        let gb_dev_id = device
            .as_ref()
            .and_then(|d| d["gb_device_id"].as_str())
            .or(url_dev)
            .context("missing GB28181 device ID")?;
        let ch_id = stream["channel_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or(url_ch)
            .unwrap_or(gb_dev_id);
        let media_url = device
            .as_ref()
            .and_then(|d| d["media_url"].as_str())
            .unwrap_or("");
        let preferred_node = device
            .as_ref()
            .and_then(|d| d["node_id"].as_str())
            .map(str::to_owned);
        let cfg = json!({
            "gb_device_id": gb_dev_id,
            "channel_id": ch_id,
            "media_url": media_url,
            "transport": device
                .as_ref()
                .and_then(|d| d["transport"].as_str())
                .unwrap_or("udp"),
        });
        return Ok((Some(cfg), preferred_node));
    }

    Ok((None, None))
}

pub async fn list(State(app): State<App>) -> Api {
    let rows = app.db.list("devices")?;
    let redacted = rows.into_iter().map(redact_device).collect::<Vec<_>>();
    Ok(Json(json!(redacted)))
}

pub async fn upsert(State(app): State<App>, Json(mut v): Json<Value>) -> Api {
    if !v.is_object() {
        return Err(anyhow::anyhow!("object expected").into());
    }
    admin::validate_business_context(&mut v)?;
    let protocol = field(&v, "protocol")?.to_ascii_lowercase();
    check(
        matches!(protocol.as_str(), "onvif" | "gb28181"),
        "protocol must be onvif or gb28181",
    )?;
    v["protocol"] = json!(protocol);
    field(&v, "name")?;

    let key = v["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            if protocol == "gb28181"
                && let Some(gid) = v["gb_device_id"].as_str().filter(|s| !s.is_empty())
            {
                return format!("gb-{}", sanitize_slug_part(gid));
            }
            format!("{protocol}-{}", &id()[..8])
        });
    admin::validate_slug(&key)?;
    v["id"] = json!(key);

    if protocol == "onvif" {
        let ep = field(&v, "endpoint")?;
        admin::validate_url(ep)?;
        if let Some(murl) = v["media_url"].as_str().filter(|s| !s.trim().is_empty()) {
            admin::validate_url(murl)?;
        }
        if let Some(purl) = v["ptz_url"].as_str().filter(|s| !s.trim().is_empty()) {
            admin::validate_url(purl)?;
        }
        let parsed = reqwest::Url::parse(ep).map_err(anyhow::Error::from)?;
        v["host"] = json!(parsed.host_str().unwrap_or(""));
        v["port"] = json!(parsed.port_or_known_default().unwrap_or(80));
        let transport = v["transport"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("rtsp");
        check(
            matches!(transport, "rtsp" | "snapshot"),
            "onvif transport must be rtsp or snapshot",
        )?;
        v["transport"] = json!(transport);
    } else {
        let gid = field(&v, "gb_device_id")?;
        validate_gb_id(gid)?;
        if let Some(murl) = v["media_url"].as_str().filter(|s| !s.trim().is_empty()) {
            validate_media_relay_url(murl)?;
        }
        let transport = v["transport"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("udp");
        check(
            matches!(transport, "udp" | "tcp"),
            "gb28181 transport must be udp or tcp",
        )?;
        v["transport"] = json!(transport);
    }

    if v["region"].is_null() || v["region"].as_str().is_some_and(|s| s.trim().is_empty()) {
        v["region"] = json!("默认园区");
    }
    if v["channels"].is_null() {
        v["channels"] = json!([]);
    }
    v["created"] = json!(now());

    if let Ok(old) = app.db.get("devices", &key) {
        if !old["created"].is_null() {
            v["created"] = old["created"].clone();
        }
        if v["password"].is_null()
            || (v["password"].as_str() == Some("") && v["clear_password"] != true)
        {
            v["password"] = old["password"].clone();
        }
        let onvif_endpoint_changed = protocol == "onvif"
            && old["endpoint"].as_str().unwrap_or("") != v["endpoint"].as_str().unwrap_or("");
        if !onvif_endpoint_changed {
            for keep in [
                "channels",
                "manufacturer",
                "model",
                "firmware",
                "media_url",
                "ptz_url",
                "status",
                "last_seen",
                "node_id",
                "ip",
                "port",
            ] {
                if protocol == "gb28181" && keep == "media_url" && v[keep].is_string() {
                    continue;
                }
                let empty_in_new = v[keep].is_null()
                    || v[keep].as_str().is_some_and(|s| s.is_empty())
                    || v[keep].as_array().is_some_and(Vec::is_empty);
                if empty_in_new && !old[keep].is_null() {
                    v[keep] = old[keep].clone();
                }
            }
        }
    }
    if v["status"].is_null() || v["status"].as_str().is_some_and(|s| s.is_empty()) {
        v["status"] = json!("pending");
    }
    if let Some(obj) = v.as_object_mut() {
        obj.remove("clear_password");
        obj.remove("has_password");
    }

    app.db.put("devices", &v)?;
    Ok(Json(redact_device(v)))
}

pub async fn remove(State(app): State<App>, Path(key): Path<String>) -> Api {
    for s in app.db.find_by_json_eq("streams", "device_id", &key)? {
        if s["running"] == true {
            return Err(
                anyhow::anyhow!("stop streams bound to this device before deleting").into(),
            );
        }
    }
    let existed = app.db.delete("devices", &key)?;
    if !existed {
        return Err(Error(
            StatusCode::NOT_FOUND,
            format!("devices/{key} not found"),
        ));
    }
    Ok(Json(json!({"ok": true, "deleted": key})))
}

pub async fn discover_onvif(State(app): State<App>, Json(body): Json<Value>) -> Api {
    let timeout = body["timeout"].as_f64().unwrap_or(2.5).clamp(0.3, 10.0);
    let node = pick_worker(&app, None).map_err(Error::upstream)?;
    let resp = app
        .post(
            &node,
            "/devices/onvif/discover",
            &json!({"timeout": timeout}),
        )
        .await
        .map_err(Error::upstream)?
        .json::<Value>()
        .await
        .map_err(|e| Error::upstream(e.into()))?;
    Ok(Json(resp))
}

pub async fn probe_onvif(State(app): State<App>, Json(body): Json<Value>) -> Api {
    let device_id = body["device_id"].as_str().filter(|s| !s.is_empty());
    let stored = if let Some(did) = device_id {
        Some(app.db.get("devices", did)?)
    } else {
        None
    };

    let endpoint = body["endpoint"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| stored.as_ref().and_then(|d| d["endpoint"].as_str()))
        .context("missing endpoint")?
        .to_owned();
    admin::validate_url(&endpoint)?;

    let username = body["username"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| stored.as_ref().and_then(|d| d["username"].as_str()))
        .unwrap_or("")
        .to_owned();
    let password = body["password"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| stored.as_ref().and_then(|d| d["password"].as_str()))
        .unwrap_or("")
        .to_owned();
    let timeout = body["timeout"].as_f64().unwrap_or(6.0).clamp(1.0, 30.0);

    let node = pick_worker(&app, None).map_err(Error::upstream)?;
    let probed = app
        .post(
            &node,
            "/devices/onvif/probe",
            &json!({
                "endpoint": endpoint,
                "username": username,
                "password": password,
                "timeout": timeout,
            }),
        )
        .await
        .map_err(Error::upstream)?
        .json::<Value>()
        .await
        .map_err(|e| Error::upstream(e.into()))?;

    if let Some(mut dev) = stored {
        if let Some(murl) = probed["media_url"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
        {
            admin::validate_url(murl)?;
        }
        if let Some(purl) = probed["ptz_url"].as_str().filter(|s| !s.trim().is_empty()) {
            admin::validate_url(purl)?;
        }
        dev["manufacturer"] = probed["manufacturer"].clone();
        dev["model"] = probed["model"].clone();
        dev["firmware"] = probed["firmware"].clone();
        dev["media_url"] = probed["media_url"].clone();
        dev["ptz_url"] = probed["ptz_url"].clone();
        dev["channels"] = probed["channels"].clone();
        dev["status"] = json!("online");
        dev["last_seen"] = json!(now());
        app.db.put("devices", &dev)?;
    }

    Ok(Json(probed))
}

pub async fn sync_device(State(app): State<App>, Path(key): Path<String>) -> Api {
    let mut dev = app.db.get("devices", &key)?;
    let protocol = field(&dev, "protocol")?;
    if protocol == "onvif" {
        let node = pick_worker(&app, None).map_err(Error::upstream)?;
        let probed = app
            .post(
                &node,
                "/devices/onvif/probe",
                &json!({
                    "endpoint": dev["endpoint"].as_str().unwrap_or(""),
                    "username": dev["username"].as_str().unwrap_or(""),
                    "password": dev["password"].as_str().unwrap_or(""),
                    "timeout": 6.0,
                }),
            )
            .await
            .map_err(Error::upstream)?
            .json::<Value>()
            .await
            .map_err(|e| Error::upstream(e.into()))?;
        if let Some(murl) = probed["media_url"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
        {
            admin::validate_url(murl)?;
        }
        if let Some(purl) = probed["ptz_url"].as_str().filter(|s| !s.trim().is_empty()) {
            admin::validate_url(purl)?;
        }
        dev["manufacturer"] = probed["manufacturer"].clone();
        dev["model"] = probed["model"].clone();
        dev["firmware"] = probed["firmware"].clone();
        dev["media_url"] = probed["media_url"].clone();
        dev["ptz_url"] = probed["ptz_url"].clone();
        dev["channels"] = probed["channels"].clone();
        dev["status"] = json!("online");
        dev["last_seen"] = json!(now());
        app.db.put("devices", &dev)?;
        return Ok(Json(json!({"ok": true, "device": redact_device(dev)})));
    }
    if protocol == "gb28181" {
        let gb_id = field(&dev, "gb_device_id")?.to_owned();
        let node = pick_worker(&app, dev["node_id"].as_str()).map_err(Error::upstream)?;
        let res = app
            .post(
                &node,
                "/devices/gb28181/catalog",
                &json!({"device_id": gb_id}),
            )
            .await
            .map_err(Error::upstream)?
            .json::<Value>()
            .await
            .map_err(|e| Error::upstream(e.into()))?;
        return Ok(Json(json!({
            "ok": true,
            "catalog": res,
            "device": redact_device(dev),
        })));
    }
    Err(anyhow::anyhow!("unsupported device protocol").into())
}

pub async fn ptz(State(app): State<App>, Path(key): Path<String>, Json(body): Json<Value>) -> Api {
    let dev = app.db.get("devices", &key)?;
    let protocol = field(&dev, "protocol")?;
    let action = field(&body, "action")?;
    let speed = body["speed"].as_f64().unwrap_or(0.5).clamp(0.05, 1.0);
    if protocol == "onvif" {
        let token = body["profile_token"]
            .as_str()
            .or_else(|| body["channel_id"].as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                dev["channels"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(|c| c["token"].as_str())
            })
            .context("missing profile_token")?;
        let node = pick_worker(&app, None).map_err(Error::upstream)?;
        let resp = app
            .post(
                &node,
                "/devices/onvif/ptz",
                &json!({
                    "endpoint": dev["endpoint"].as_str().unwrap_or(""),
                    "ptz_url": dev["ptz_url"].as_str().unwrap_or(""),
                    "profile_token": token,
                    "action": action,
                    "username": dev["username"].as_str().unwrap_or(""),
                    "password": dev["password"].as_str().unwrap_or(""),
                    "speed": speed,
                    "preset_token": body["preset_token"],
                }),
            )
            .await
            .map_err(Error::upstream)?
            .json::<Value>()
            .await
            .map_err(|e| Error::upstream(e.into()))?;
        return Ok(Json(resp));
    }
    if protocol == "gb28181" {
        let gb_id = field(&dev, "gb_device_id")?;
        let channel_id = body["channel_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or(gb_id);
        let preset_num = body["preset_num"].as_u64().unwrap_or(1).clamp(1, 255);
        let node = pick_worker(&app, dev["node_id"].as_str()).map_err(Error::upstream)?;
        let resp = app
            .post(
                &node,
                "/devices/gb28181/ptz",
                &json!({
                    "device_id": gb_id,
                    "channel_id": channel_id,
                    "action": action,
                    "speed": speed,
                    "preset_num": preset_num,
                }),
            )
            .await
            .map_err(Error::upstream)?
            .json::<Value>()
            .await
            .map_err(|e| Error::upstream(e.into()))?;
        return Ok(Json(resp));
    }
    Err(anyhow::anyhow!("unsupported device protocol").into())
}

pub async fn bind_channels(
    State(app): State<App>,
    Path(key): Path<String>,
    Json(body): Json<Value>,
) -> Api {
    let dev = app.db.get("devices", &key)?;
    let protocol = field(&dev, "protocol")?.to_owned();
    let algorithm_id = body["algorithm_id"]
        .as_str()
        .map(str::trim)
        .unwrap_or("")
        .to_owned();
    let pipeline_id = body["pipeline_id"]
        .as_str()
        .map(str::trim)
        .unwrap_or("")
        .to_owned();
    let analysis_mode = body["analysis_mode"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let has_plugins = body["plugins"]
        .as_array()
        .is_some_and(|arr| !arr.is_empty());
    if !pipeline_id.is_empty() {
        app.db.get("pipelines", &pipeline_id)?;
    }
    let fallback_engine = if !algorithm_id.is_empty() {
        app.db.get("algorithms", &algorithm_id)?["engine"].clone()
    } else if analysis_mode.as_deref() == Some("large_only") {
        json!("large_only")
    } else {
        body["engine_config"]["engine"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(|s| json!(s))
            .unwrap_or_else(|| json!("onnx"))
    };
    if !has_plugins
        && analysis_mode.as_deref() != Some("large_only")
        && algorithm_id.is_empty()
    {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "provide `plugins` or `algorithm_id`".into(),
        ));
    }

    let fps = body["fps"].as_f64().unwrap_or(2.0);
    check(fps.is_finite() && fps > 0.0 && fps <= 120.0, "invalid fps")?;
    let threshold = body["threshold"].as_f64().unwrap_or(0.35);
    check(
        threshold.is_finite() && (0.0..=1.0).contains(&threshold),
        "invalid threshold",
    )?;
    let cooldown = body["cooldown"].as_f64().unwrap_or(15.0);
    check(cooldown.is_finite() && cooldown >= 0.0, "invalid cooldown")?;
    let auto_start = body["auto_start"].as_bool().unwrap_or(false);
    let transport = body["transport"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| dev["transport"].as_str())
        .unwrap_or(if protocol == "onvif" { "rtsp" } else { "udp" });

    let requested: Vec<String> = body["channels"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()))
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let dev_channels = dev["channels"].as_array().cloned().unwrap_or_default();
    let mut targets: Vec<(String, String)> = Vec::new();
    if requested.is_empty() {
        for ch in &dev_channels {
            if let Some(cid) = ch["id"].as_str().or_else(|| ch["token"].as_str()) {
                let cname = ch["name"].as_str().unwrap_or(cid);
                targets.push((cid.to_owned(), cname.to_owned()));
            }
        }
        if targets.is_empty() && protocol == "gb28181" {
            let gid = field(&dev, "gb_device_id")?;
            let dname = dev["name"].as_str().unwrap_or(gid);
            targets.push((gid.to_owned(), dname.to_owned()));
        }
    } else {
        for cid in requested {
            let cname = dev_channels
                .iter()
                .find(|c| {
                    c["id"].as_str() == Some(cid.as_str())
                        || c["token"].as_str() == Some(cid.as_str())
                })
                .and_then(|c| c["name"].as_str())
                .unwrap_or(&cid)
                .to_owned();
            targets.push((cid, cname));
        }
    }
    check(!targets.is_empty(), "no channels selected or discovered")?;

    let dev_name = dev["name"].as_str().unwrap_or(&key);
    let region = dev["region"].as_str().unwrap_or("默认园区");
    let mut created = Vec::new();
    let mut started = 0usize;
    let mut start_errors = Vec::new();

    for (cid, cname) in targets {
        let sid = format!("{}-{}", sanitize_slug_part(&key), sanitize_slug_part(&cid));
        let sid: String = sid.chars().take(120).collect();
        admin::validate_slug(&sid)?;
        let url = if protocol == "onvif" {
            format!("onvif://{key}/{cid}")
        } else {
            let gid = field(&dev, "gb_device_id")?;
            format!("gb28181://{gid}/{cid}")
        };
        let display_name = if cname == dev_name {
            dev_name.to_owned()
        } else {
            format!("{dev_name} · {cname}")
        };
        let mut stream_val = json!({
            "id": sid,
            "name": display_name,
            "url": url,
            "protocol": protocol,
            "device_id": key,
            "channel_id": cid,
            "transport": transport,
            "algorithm_id": algorithm_id,
            "pipeline_id": pipeline_id,
            "analysis_mode": analysis_mode.as_deref().unwrap_or("hybrid"),
            "engine": fallback_engine,
            "region": region,
            "tenant_id": dev["tenant_id"].clone(),
            "external_id": dev["external_id"].clone(),
            "metadata": dev["metadata"].clone(),
            "mode": "realtime",
            "fps": fps,
            "threshold": threshold,
            "cooldown": cooldown,
            "annotate": true,
            "running": false,
            "created": now(),
        });
        if body["engine_config"].is_object() {
            stream_val["engine_config"] = body["engine_config"].clone();
        }
        if body["plugins"].is_array() {
            stream_val["plugins"] = body["plugins"].clone();
        }
        if body["vlm_review"].is_object() {
            stream_val["vlm_review"] = body["vlm_review"].clone();
        }
        admin::normalize_and_validate_stream(&app, &mut stream_val)?;
        let already_running = {
            let _guard = app.stream_locks.lock_for(&sid).await;
            if let Ok(old) = app.db.get("streams", &sid)
                && old["running"] == true
            {
                Some(old)
            } else {
                app.db.put("streams", &stream_val)?;
                if let Some(entry) = ShardedStreamRegistry::from_db_value(&stream_val) {
                    app.streams.upsert(entry);
                }
                None
            }
        };
        if let Some(old) = already_running {
            created.push(old);
            continue;
        }
        if auto_start {
            match admin::start_or_stop_stream(&app, &sid, true).await {
                Ok(started_stream) => {
                    started += 1;
                    created.push(started_stream);
                }
                Err(e) => {
                    start_errors.push(json!({"stream_id": sid, "error": e.1}));
                    created.push(stream_val);
                }
            }
        } else {
            created.push(stream_val);
        }
    }

    Ok(Json(json!({
        "created": created,
        "count": created.len(),
        "started": started,
        "start_errors": start_errors,
    })))
}

pub async fn get_gb28181_config(State(app): State<App>) -> Api {
    let cfg = get_gb_config_raw(&app);
    let preferred = cfg["ingress_node_id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mut runtime = Value::Null;
    let mut sessions = json!([]);
    if let Ok(node) = pick_worker(&app, preferred)
        && let Ok(resp) = app.get(&node, "/devices/gb28181/status").await
        && let Ok(body) = resp.json::<Value>().await
    {
        runtime = body["status"].clone();
        sessions = body["sessions"].clone();
    }
    Ok(Json(json!({
        "config": redact_gb_config(cfg),
        "runtime": runtime,
        "sessions": sessions,
    })))
}

pub async fn update_gb28181_config(State(app): State<App>, Json(body): Json<Value>) -> Api {
    if !body.is_object() {
        return Err(anyhow::anyhow!("object expected").into());
    }
    let old = get_gb_config_raw(&app);
    let enabled = body["enabled"]
        .as_bool()
        .unwrap_or_else(|| old["enabled"].as_bool().unwrap_or(false));
    let ingress_node_id = body
        .get("ingress_node_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_else(|| old["ingress_node_id"].as_str().unwrap_or(""))
        .to_owned();
    if !ingress_node_id.is_empty() {
        admin::validate_slug(&ingress_node_id)?;
    }
    let sip_id = body["sip_id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| old["sip_id"].as_str().unwrap_or("34020000002000000001"))
        .to_owned();
    validate_gb_id(&sip_id)?;
    let sip_domain = body["sip_domain"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| old["sip_domain"].as_str().unwrap_or("3402000000"))
        .to_owned();
    check((4..=64).contains(&sip_domain.len()), "invalid sip_domain")?;
    let listen_host = body["listen_host"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| old["listen_host"].as_str().unwrap_or("0.0.0.0"))
        .to_owned();
    let listen_port = body["listen_port"]
        .as_u64()
        .unwrap_or_else(|| old["listen_port"].as_u64().unwrap_or(5060));
    check(listen_port <= 65535, "invalid listen_port")?;
    let public_ip = body["public_ip"]
        .as_str()
        .map(str::trim)
        .unwrap_or_else(|| old["public_ip"].as_str().unwrap_or(""))
        .to_owned();
    let rtp_port_start = body["rtp_port_start"]
        .as_u64()
        .unwrap_or_else(|| old["rtp_port_start"].as_u64().unwrap_or(30000));
    let rtp_port_end = body["rtp_port_end"]
        .as_u64()
        .unwrap_or_else(|| old["rtp_port_end"].as_u64().unwrap_or(30200));
    check(
        (1024..=65535).contains(&rtp_port_start)
            && (1024..=65535).contains(&rtp_port_end)
            && rtp_port_start <= rtp_port_end,
        "invalid RTP port range",
    )?;
    let rtsp_template = body["media_server_rtsp_template"]
        .as_str()
        .map(str::trim)
        .unwrap_or_else(|| old["media_server_rtsp_template"].as_str().unwrap_or(""))
        .to_owned();
    let password = if body["clear_password"] == true {
        String::new()
    } else if let Some(p) = body["password"].as_str().filter(|s| !s.is_empty()) {
        p.to_owned()
    } else {
        old["password"].as_str().unwrap_or("").to_owned()
    };

    let cfg = json!({
        "id": GB28181_META_ID,
        "enabled": enabled,
        "ingress_node_id": ingress_node_id,
        "sip_id": sip_id,
        "sip_domain": sip_domain,
        "listen_host": listen_host,
        "listen_port": listen_port,
        "public_ip": public_ip,
        "password": password,
        "rtp_port_start": rtp_port_start,
        "rtp_port_end": rtp_port_end,
        "media_server_rtsp_template": rtsp_template,
    });
    app.db.put("meta", &cfg)?;

    let mut last_runtime = Value::Null;
    for node in live_workers(&app)? {
        let nid = node["id"].as_str().unwrap_or("");
        let mut node_cfg = cfg.clone();
        let is_target = ingress_node_id.is_empty() || ingress_node_id == nid;
        if !is_target {
            node_cfg["enabled"] = json!(false);
        }
        let base = field(&node, "url")?.trim_end_matches('/');
        let resp = app
            .client
            .put(format!("{base}/devices/gb28181/config"))
            .bearer_auth(&app.worker)
            .json(&node_cfg)
            .send()
            .await
            .map_err(|e| Error::upstream(e.without_url().into()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = resp.text().await.unwrap_or_default();
            return Err(Error::upstream(anyhow::anyhow!(
                "worker GB28181 configure failed ({status}): {detail}"
            )));
        }
        let parsed = resp
            .json::<Value>()
            .await
            .map_err(|e| Error::upstream(e.into()))?;
        if is_target || last_runtime.is_null() {
            last_runtime = parsed["status"].clone();
        }
    }

    Ok(Json(json!({
        "config": redact_gb_config(cfg),
        "runtime": last_runtime,
    })))
}

pub async fn device_event(State(app): State<App>, Json(body): Json<Value>) -> Api {
    let event_name = body["event"].as_str().unwrap_or("device.updated");
    let protocol = body["protocol"].as_str().unwrap_or("gb28181");
    let node_id = body["node_id"].as_str().unwrap_or("local");

    if protocol == "gb28181"
        && let Some(dev_obj) = body.get("device").filter(|v| v.is_object())
        && let Some(gb_id) = dev_obj["gb_device_id"].as_str().filter(|s| !s.is_empty())
    {
        let mut record = find_device_by_gb_id(&app, gb_id)?.unwrap_or_else(|| {
            json!({
                "id": format!("gb-{}", sanitize_slug_part(gb_id)),
                "name": dev_obj["name"].as_str().unwrap_or(gb_id),
                "protocol": "gb28181",
                "gb_device_id": gb_id,
                "region": "默认园区",
                "transport": dev_obj["transport"].as_str().unwrap_or("udp"),
                "channels": [],
                "created": now(),
            })
        });
        record["ip"] = dev_obj["ip"].clone();
        record["port"] = dev_obj["port"].clone();
        record["status"] = dev_obj["status"].clone();
        record["last_seen"] = dev_obj["last_seen"].clone();
        record["node_id"] = json!(node_id);
        if dev_obj["channels"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
        {
            record["channels"] = dev_obj["channels"].clone();
        }
        for k in ["manufacturer", "model", "firmware"] {
            if let Some(s) = dev_obj[k].as_str().filter(|s| !s.is_empty()) {
                record[k] = json!(s);
            }
        }
        app.db.put("devices", &record)?;
    }

    let evt = json!({
        "id": id(),
        "event": event_name,
        "created": now(),
        "data": body,
    });
    let _ = app.db.put("events", &evt);
    let _ = app.events.send(evt);

    Ok(Json(json!({"ok": true})))
}
