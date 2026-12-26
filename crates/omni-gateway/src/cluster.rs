use super::*;
use axum::extract::Query;
use axum::http::header;
use omni_scheduler::{
    ClusterStreamStats, StreamEntry, StreamFilter, build_ring_from_nodes, node_distribution_json,
};
use std::collections::BTreeMap;
use std::time::Instant;

fn combined_stream_stats(app: &App) -> ClusterStreamStats {
    let real = app.streams.stats();
    let sim = app.sim_streams.stats();
    let mut by_node = real.by_node;
    for (k, v) in sim.by_node {
        *by_node.entry(k).or_default() += v;
    }
    let mut by_region = real.by_region;
    for (k, v) in sim.by_region {
        *by_region.entry(k).or_default() += v;
    }
    let mut by_engine = real.by_engine;
    for (k, v) in sim.by_engine {
        *by_engine.entry(k).or_default() += v;
    }
    ClusterStreamStats {
        total_streams: real.total_streams + sim.total_streams,
        running_streams: real.running_streams + sim.running_streams,
        real_streams: real.real_streams,
        simulated_streams: sim.simulated_streams,
        real_running_streams: real.real_running_streams,
        realtime_streams: real.realtime_streams + sim.realtime_streams,
        multiplexed_streams: real.multiplexed_streams + sim.multiplexed_streams,
        aggregate_fps: ((real.aggregate_fps + sim.aggregate_fps) * 10.0).round() / 10.0,
        by_node,
        by_region,
        by_engine,
    }
}

/// Single-request lightweight console bootstrap summary (replaces 13-endpoint polling storms).
pub async fn bootstrap(State(app): State<App>) -> Api {
    let stats = combined_stream_stats(&app);
    let artifact_version = app.artifacts.version();
    let db = app.db.clone();
    let (metrics, nodes, recent_events, kind_counts, pending_app_reqs) =
        tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            let metrics = db.metrics()?;
            let nodes = db.list("nodes")?;
            let recent_events = db.list_limit("events", 50)?;
            let kind_counts = db.count_all_kinds()?;
            let pending_app_reqs = db
                .count_by_json_eq("app_requests", "status", "pending")
                .unwrap_or(0);
            Ok((metrics, nodes, recent_events, kind_counts, pending_app_reqs))
        })
        .await
        .map_err(|e| anyhow::anyhow!("bootstrap task failed: {e}"))??;
    let cnt = |k: &str| kind_counts.get(k).copied().unwrap_or(0);
    let counts = json!({
        "models": cnt("models"),
        "algorithms": cnt("algorithms"),
        "knowledge-bases": cnt("knowledge-bases"),
        "pipelines": cnt("pipelines"),
        "streams": cnt("streams"),
        "apps": cnt("apps"),
        "webhooks": cnt("webhooks"),
        "devices": cnt("devices"),
        "nodes": nodes.len(),
        "events": cnt("events"),
        "deliveries": cnt("deliveries"),
        "runs": cnt("runs"),
        "jobs": cnt("jobs"),
        "alerts": cnt("alerts"),
        "app_requests_pending": pending_app_reqs,
        "feedback_samples": cnt("feedback_samples"),
        "negative_memories": cnt("negative_memories"),
    });
    Ok(Json(json!({
        "counts": counts,
        "nodes": nodes,
        "metrics": metrics,
        "streams_summary": node_distribution_json(&stats),
        "recent_events": recent_events,
        "artifact_version": artifact_version,
    })))
}

/// Returns the complete global + domestic inference engine catalog merged with live worker capabilities.
pub async fn engines(State(app): State<App>) -> Api {
    let nodes = app.db.list("nodes")?;
    let ts = now();
    let live_nodes: Vec<Value> = nodes
        .into_iter()
        .filter(|n| {
            ts.saturating_sub(n["seen"].as_u64().unwrap_or_default()) <= 30
                && n["disabled_until"].as_u64().unwrap_or_default() <= ts
        })
        .collect();

    let mut worker_engine_status: BTreeMap<String, String> = BTreeMap::new();
    let mut detected_devices: Vec<Value> = Vec::new();
    let mut ort_providers: Vec<String> = Vec::new();

    for node in &live_nodes {
        let node_id = node["id"].clone();
        if let Some(devs) = node["devices"].as_array() {
            for d in devs {
                let mut tagged = d.clone();
                if let Some(obj) = tagged.as_object_mut() {
                    obj.insert("node_id".into(), node_id.clone());
                }
                detected_devices.push(tagged);
            }
        }
        if let Some(provs) = node["capabilities"]["ort_providers"].as_array() {
            for p in provs {
                if let Some(s) = p.as_str()
                    && !ort_providers.iter().any(|x| x == s)
                {
                    ort_providers.push(s.to_owned());
                }
            }
        }
        if let Some(map) = node["capabilities"]["engines"].as_object() {
            let rank_status = |s: &str| -> u8 {
                match s {
                    "native" => 4,
                    "onnx_compat" => 3,
                    "remote_ready" | "sdk_ready" => 2,
                    "unavailable" => 1,
                    _ => 0,
                }
            };
            for (k, v) in map {
                if let Some(state) = v.as_str() {
                    let prev_rank = worker_engine_status
                        .get(k)
                        .map(|s| rank_status(s.as_str()))
                        .unwrap_or(0);
                    if rank_status(state) > prev_rank {
                        worker_engine_status.insert(k.clone(), state.to_owned());
                    }
                }
            }
        }
    }

    let has_live_worker = !live_nodes.is_empty();
    let disabled_engines = app.disabled_engines();
    let catalog = omni_hal::engine_catalog()
        .into_iter()
        .map(|mut item| {
            let id = item["id"].as_str().unwrap_or_default().to_owned();
            let category = item["category"].as_str().unwrap_or_default();
            let status = if let Some(s) = worker_engine_status.get(&id) {
                s.as_str()
            } else if category.starts_with("llm_") {
                "remote_ready"
            } else if has_live_worker {
                "sdk_ready"
            } else {
                "offline"
            };
            item["runtime_status"] = json!(status);
            item["disabled"] = json!(disabled_engines.contains(&id));
            item
        })
        .collect::<Vec<_>>();

    Ok(Json(json!({
        "engines": catalog,
        "devices": detected_devices,
        "ort_providers": ort_providers,
        "live_workers": live_nodes.len(),
    })))
}

/// Enables or disables an inference engine; disabling an engine also disables its registered models.
pub async fn set_engine_status(
    State(app): State<App>,
    Path(engine_id): Path<String>,
    Json(body): Json<Value>,
) -> Api {
    let exists = omni_hal::engine_catalog()
        .iter()
        .any(|e| e["id"].as_str() == Some(engine_id.as_str()));
    if !exists {
        return Err(Error(
            StatusCode::NOT_FOUND,
            format!("engine '{engine_id}' not found"),
        ));
    }
    let disabled = body["disabled"]
        .as_bool()
        .context("disabled boolean required")?;
    app.set_engine_disabled(&engine_id, disabled)?;
    let mut affected = 0usize;
    if disabled {
        for mut m in app.db.list("models")? {
            let matches_engine = m["engine"].as_str() == Some(engine_id.as_str())
                || (engine_id == "dashscope" && omni_hal::is_aliyun_model(&m));
            if matches_engine && m["disabled"] != json!(true) {
                m["disabled"] = json!(true);
                app.db.put("models", &m)?;
                affected += 1;
            }
        }
    }
    tracing::info!(engine_id = %engine_id, disabled, affected_models = affected, "engine status updated");
    Ok(Json(json!({
        "id": engine_id,
        "disabled": disabled,
        "affected_models": affected,
    })))
}

/// Lists custom Python algorithm plugins from live workers (including source code & parameter schema).
pub async fn list_plugins(State(app): State<App>) -> Api {
    let workers = omni_scheduler::SchedulerBackend::rank(
        &omni_scheduler::LocalPoolScheduler,
        &app.db.list("nodes")?,
        &Value::Null,
        now(),
    );
    let mut merged: BTreeMap<String, Value> = BTreeMap::new();
    for node in workers {
        if let Ok(resp) = app.get(&node, "/plugins").await
            && let Ok(body) = resp.json::<Value>().await
            && let Some(arr) = body["plugins"].as_array()
        {
            for item in arr {
                if let Some(name) = item["name"].as_str() {
                    merged
                        .entry(name.to_owned())
                        .or_insert_with(|| item.clone());
                }
            }
        }
    }
    Ok(Json(
        json!({"plugins": merged.into_values().collect::<Vec<_>>()}),
    ))
}

/// Creates or updates a custom Python algorithm plugin across all live workers and hot-reloads it.
pub async fn save_plugin(
    State(app): State<App>,
    Path(name): Path<String>,
    Json(body): Json<Value>,
) -> Api {
    admin::validate_slug(&name)?;
    let code = field(&body, "code")?;
    let workers = omni_scheduler::SchedulerBackend::rank(
        &omni_scheduler::LocalPoolScheduler,
        &app.db.list("nodes")?,
        &Value::Null,
        now(),
    );
    if workers.is_empty() {
        return Err(Error::upstream(anyhow::anyhow!("no live worker available")));
    }
    let mut last_resp = json!({"name": name});
    for node in workers {
        let url = format!(
            "{}/plugins/{name}",
            field(&node, "url")?.trim_end_matches('/')
        );
        let resp = app
            .client
            .put(url)
            .bearer_auth(&app.worker)
            .json(&json!({"code": code}))
            .send()
            .await
            .map_err(|e| Error::upstream(e.without_url().into()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = resp
                .json::<Value>()
                .await
                .ok()
                .and_then(|v| v["detail"].as_str().map(str::to_owned))
                .unwrap_or_else(|| format!("worker returned {status}"));
            let mapped = if matches!(
                status,
                StatusCode::BAD_REQUEST | StatusCode::FORBIDDEN | StatusCode::NOT_FOUND
            ) {
                status
            } else {
                StatusCode::BAD_GATEWAY
            };
            return Err(Error(mapped, detail));
        }
        let parsed = resp.json::<Value>().await.map_err(anyhow::Error::from)?;
        if let Some(arr) = parsed.get("plugins").filter(|v| v.is_array())
            && let Some(nid) = node["id"].as_str()
        {
            let mut latest = app.db.get("nodes", nid).unwrap_or_else(|_| node.clone());
            latest["plugins"] = arr.clone();
            app.db.put("nodes", &latest)?;
        }
        last_resp = parsed;
    }
    let _ = app.artifacts.save_plugin_source(&name, code).await;
    Ok(Json(last_resp))
}

/// Deletes a custom Python algorithm plugin across all live workers.
pub async fn delete_plugin(State(app): State<App>, Path(name): Path<String>) -> Api {
    admin::validate_slug(&name)?;
    let _ = app.artifacts.delete_plugin_source(&name).await;
    let workers = omni_scheduler::SchedulerBackend::rank(
        &omni_scheduler::LocalPoolScheduler,
        &app.db.list("nodes")?,
        &Value::Null,
        now(),
    );
    if workers.is_empty() {
        return Err(Error::upstream(anyhow::anyhow!("no live worker available")));
    }
    for node in workers {
        let url = format!(
            "{}/plugins/{name}",
            field(&node, "url")?.trim_end_matches('/')
        );
        let resp = app
            .client
            .delete(url)
            .bearer_auth(&app.worker)
            .send()
            .await
            .map_err(|e| Error::upstream(e.without_url().into()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = resp
                .json::<Value>()
                .await
                .ok()
                .and_then(|v| v["detail"].as_str().map(str::to_owned))
                .unwrap_or_else(|| format!("worker delete plugin returned {status}"));
            let mapped = if matches!(
                status,
                StatusCode::BAD_REQUEST | StatusCode::FORBIDDEN | StatusCode::NOT_FOUND
            ) {
                status
            } else {
                StatusCode::BAD_GATEWAY
            };
            return Err(Error(mapped, detail));
        }
        if let Some(nid) = node["id"].as_str() {
            let mut latest = app.db.get("nodes", nid).unwrap_or_else(|_| node.clone());
            if let Ok(parsed) = resp.json::<Value>().await
                && let Some(arr) = parsed.get("plugins").filter(|v| v.is_array())
            {
                latest["plugins"] = arr.clone();
                app.db.put("nodes", &latest)?;
            } else if let Some(arr) = latest["plugins"].as_array_mut() {
                arr.retain(|v| v.as_str() != Some(name.as_str()));
                app.db.put("nodes", &latest)?;
            }
        }
    }
    Ok(Json(json!({"deleted": name})))
}

fn all_cluster_nodes(app: &App) -> anyhow::Result<Vec<Value>> {
    let mut nodes = app.db.list("nodes")?;
    let mut seen: HashSet<String> = nodes
        .iter()
        .filter_map(|n| n["id"].as_str().map(str::to_owned))
        .collect();
    let ts = now();
    let virtual_nodes = app.db.list("cluster-nodes")?;
    for mut vn in virtual_nodes {
        let vid = vn["id"].as_str().unwrap_or_default().to_owned();
        if !seen.insert(vid) {
            continue;
        }
        vn["seen"] = json!(ts);
        vn["virtual"] = json!(true);
        nodes.push(vn);
    }
    Ok(nodes)
}

/// Cluster overview: real workers + elastic cluster pool nodes + 100k+ stream shard telemetry.
pub async fn overview(State(app): State<App>) -> Api {
    let ts = now();
    let mut nodes = all_cluster_nodes(&app)?;
    let stats = combined_stream_stats(&app);

    let mut online_nodes = 0usize;
    let mut real_online_nodes = 0usize;
    let mut virtual_nodes = 0usize;
    let mut total_capacity = 0u64;
    let mut accelerators: BTreeMap<String, usize> = BTreeMap::new();

    for n in &mut nodes {
        let is_virtual = n["virtual"] == true;
        if is_virtual {
            virtual_nodes += 1;
        }
        let is_online = ts.saturating_sub(n["seen"].as_u64().unwrap_or_default()) <= 30
            && n["disabled_until"].as_u64().unwrap_or_default() <= ts;
        let nid = n["id"].as_str().unwrap_or_default();
        let assigned = stats.by_node.get(nid).copied().unwrap_or(0);
        let cap = n["max_streams"].as_u64().unwrap_or(10_000);
        n["online"] = json!(is_online);
        n["assigned_streams"] = json!(assigned);
        n["max_streams"] = json!(cap);
        n["utilization"] = json!(((assigned as f64 / cap.max(1) as f64) * 1000.0).round() / 10.0);
        if is_online {
            online_nodes += 1;
            if !is_virtual {
                real_online_nodes += 1;
            }
            total_capacity += cap;
        }
        if let Some(devs) = n["devices"].as_array() {
            for d in devs {
                if let Some(k) = d["kind"].as_str() {
                    *accelerators.entry(k.to_owned()).or_default() += 1;
                }
            }
        }
    }

    Ok(Json(json!({
        "nodes": nodes,
        "online_nodes": online_nodes,
        "real_online_nodes": real_online_nodes,
        "virtual_nodes": virtual_nodes,
        "total_nodes": nodes.len(),
        "total_capacity": total_capacity,
        "real_streams": stats.real_streams,
        "simulated_streams": stats.simulated_streams,
        "real_running_streams": stats.real_running_streams,
        "streams": node_distribution_json(&stats),
        "accelerators": accelerators,
        "shards": 64,
        "hashing": "FNV-1a Consistent Hash Ring (weighted 16-256 vnodes/node)",
    })))
}

/// Register an elastic cluster worker node (NVIDIA / Ascend / RKNN / Sophgo / Cambricon / CPU).
pub async fn register_cluster_node(State(app): State<App>, Json(mut body): Json<Value>) -> Api {
    let nid = body["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("edge-{}", &id()[..8]));
    admin::validate_slug(&nid)?;
    if app.db.get("nodes", &nid).is_ok() {
        return Err(Error(
            StatusCode::CONFLICT,
            format!("cluster node id '{nid}' collides with a real worker node"),
        ));
    }
    let url = body["url"].as_str().unwrap_or("cluster://elastic-pool");
    if !url.starts_with("cluster://") {
        admin::validate_url(url)?;
    }
    let kind = body["device_kind"].as_str().unwrap_or("ascend");
    let vendor = match kind {
        "cuda" => "NVIDIA",
        "ascend" => "华为昇腾",
        "rknn" => "瑞芯微",
        "sophgo" => "算能 Sophgo",
        "cambricon" => "寒武纪",
        "hygon" => "海光 DCU",
        "musa" => "摩尔线程",
        "metax" => "沐曦",
        "kunlun" => "百度昆仑芯",
        "bpu" => "地平线",
        "openvino" => "Intel",
        "directml" => "Microsoft DirectML",
        _ => "Generic",
    };
    let max_streams = body["max_streams"]
        .as_u64()
        .unwrap_or(10_000)
        .clamp(100, 100_000);
    let zone = body["zone"].as_str().unwrap_or("cn-east-1");
    let domestic = !matches!(kind, "cuda" | "cpu" | "openvino" | "directml");
    body = json!({
        "id": nid,
        "url": url,
        "zone": zone,
        "max_streams": max_streams,
        "load": body["load"].as_f64().unwrap_or(0.18),
        "devices": [{
            "kind": kind,
            "name": body["device_name"].as_str().unwrap_or(vendor),
            "vendor": vendor,
            "free_mb": body["free_mb"].as_u64().unwrap_or(16384),
            "domestic": domestic,
        }],
        "plugins": ["intrusion", "ppe_safety", "fire_smoke", "traffic_count", "defect_inspect"],
        "seen": now(),
        "virtual": true,
    });
    app.db.put("cluster-nodes", &body)?;
    Ok(Json(body))
}

pub async fn remove_cluster_node(State(app): State<App>, Path(nid): Path<String>) -> Api {
    if !app.db.delete("cluster-nodes", &nid)? {
        return Err(Error(
            StatusCode::NOT_FOUND,
            format!("cluster-nodes/{nid} not found"),
        ));
    }
    let nodes = all_cluster_nodes(&app)?;
    let ring = build_ring_from_nodes(&nodes, now());
    let (running, migrated) = app.sim_streams.rebalance(&ring);
    Ok(Json(
        json!({"deleted": nid, "running_streams": running, "migrated": migrated}),
    ))
}

/// Zero-downtime consistent-hash shard rebalance across active cluster nodes.
pub async fn rebalance(State(app): State<App>) -> Api {
    let t0 = Instant::now();
    let nodes = all_cluster_nodes(&app)?;
    let ring = build_ring_from_nodes(&nodes, now());
    if ring.is_empty() {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "no online nodes in cluster".into(),
        ));
    }
    let (running, migrated) = app.sim_streams.rebalance(&ring);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let stats = combined_stream_stats(&app);
    Ok(Json(json!({
        "running_streams": running,
        "migrated_streams": migrated,
        "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
        "streams": node_distribution_json(&stats),
    })))
}

/// Live 100,000+ concurrent stream cluster scale benchmark and elastic pool provisioning.
pub async fn benchmark(State(app): State<App>, Json(body): Json<Value>) -> Api {
    let target_streams = body["streams"]
        .as_u64()
        .unwrap_or(100_000)
        .clamp(1_000, 200_000) as usize;
    let target_nodes = body["nodes"].as_u64().unwrap_or(16).clamp(1, 64) as usize;
    let fps = body["fps"].as_f64().unwrap_or(1.0).clamp(0.1, 30.0) as f32;
    let keep = body["keep"].as_bool().unwrap_or(true);

    // Ensure cluster pool has heterogeneous domestic + NVIDIA nodes covering target_streams
    let existing_virtual = app.db.list("cluster-nodes")?;
    for n in existing_virtual {
        if let Some(nid) = n["id"].as_str() {
            let _ = app.db.delete("cluster-nodes", nid);
        }
    }
    let profiles = [
        (
            "ascend",
            "华为昇腾 910B NPU",
            "华为昇腾",
            "cn-north-1",
            10_000u64,
            true,
        ),
        (
            "cuda",
            "NVIDIA L40S 48G",
            "NVIDIA",
            "cn-east-1",
            10_000u64,
            false,
        ),
        (
            "sophgo",
            "算能 BM1684X TPU",
            "算能 Sophgo",
            "cn-south-1",
            8_000u64,
            true,
        ),
        (
            "rknn",
            "瑞芯微 RK3588 边缘盒",
            "瑞芯微",
            "cn-west-1",
            4_000u64,
            true,
        ),
        (
            "cambricon",
            "寒武纪 MLU370-X8",
            "寒武纪",
            "cn-north-2",
            8_000u64,
            true,
        ),
        (
            "hygon",
            "海光深算 DCU",
            "海光",
            "cn-east-2",
            10_000u64,
            true,
        ),
    ];
    let ts = now();
    for i in 0..target_nodes {
        let (kind, name, vendor, zone, cap, domestic) = profiles[i % profiles.len()];
        let node = json!({
            "id": format!("cluster-{kind}-{:02}", i + 1),
            "url": format!("cluster://{kind}-node-{:02}:8090", i + 1),
            "zone": zone,
            "max_streams": cap.max((target_streams / target_nodes.max(1)) as u64 + 2000),
            "load": 0.22 + ((i % 5) as f64) * 0.08,
            "devices": [{
                "kind": kind,
                "name": name,
                "vendor": vendor,
                "free_mb": if kind == "rknn" { 6144 } else { 32768 },
                "domestic": domestic,
            }],
            "plugins": ["intrusion", "ppe_safety", "fire_smoke", "traffic_count", "defect_inspect"],
            "seen": ts,
            "virtual": true,
        });
        app.db.put("cluster-nodes", &node)?;
    }

    let nodes = all_cluster_nodes(&app)?;
    let ring = build_ring_from_nodes(&nodes, ts);

    // Clear previous simulated cluster streams before running benchmark (real streams untouched)
    app.sim_streams.clear_non_persisted();

    let engines = [
        "ascend_cann",
        "onnx",
        "rknn",
        "sophgo",
        "cambricon",
        "tensorrt",
    ];
    let regions = [
        "华北园区",
        "华东工厂",
        "华南港口",
        "西南矿区",
        "高速卡口",
        "智慧仓储",
    ];

    let t_route = Instant::now();
    let mut batch = Vec::with_capacity(target_streams);
    for i in 0..target_streams {
        let sid = format!("stream-{:06}", i + 1);
        let assigned = ring.assign(&sid).map(str::to_owned);
        batch.push(StreamEntry {
            id: sid,
            name: format!("{} · 通道 #{:06}", regions[i % regions.len()], i + 1),
            url: format!("gb28181://3402000000132{:07}", i + 1),
            algorithm_id: "yolo-industrial".into(),
            pipeline_id: "security".into(),
            engine: engines[i % engines.len()].into(),
            region: regions[i % regions.len()].into(),
            mode: "multiplexed".into(),
            fps,
            threshold: 0.5,
            cooldown: 15.0,
            running: true,
            node_id: assigned,
            created: ts,
            persisted: false,
            tenant_id: None,
            external_id: None,
        });
    }
    let route_ms = t_route.elapsed().as_secs_f64() * 1000.0;

    let t_insert = Instant::now();
    let inserted = app.sim_streams.batch_upsert_non_persisted(batch);
    let register_ms = t_insert.elapsed().as_secs_f64() * 1000.0;

    // Measure paginated query latency across 100k+ streams
    let t_query = Instant::now();
    let sample_page = app.sim_streams.page(
        &StreamFilter {
            region: Some("华东工厂".into()),
            status: Some("running".into()),
            ..Default::default()
        },
        1,
        50,
    );
    let query_ms = t_query.elapsed().as_secs_f64() * 1000.0;

    // Measure failover consistent-hash rebalance latency (simulating 1 node failover)
    let failover_ring = build_ring_from_nodes(&nodes[1..], ts);
    let t_rebal = Instant::now();
    let (_, failover_migrated) = app.sim_streams.rebalance(&failover_ring);
    let rebalance_ms = t_rebal.elapsed().as_secs_f64() * 1000.0;

    // Restore full-cluster assignment
    app.sim_streams.rebalance(&ring);
    let stats = combined_stream_stats(&app);

    if !keep {
        app.sim_streams.clear_non_persisted();
    }

    let total_ms = (route_ms + register_ms).max(0.1);
    let throughput = ((inserted as f64) / (total_ms / 1000.0)).round();

    Ok(Json(json!({
        "target_streams": target_streams,
        "registered_streams": inserted,
        "cluster_nodes": nodes.len(),
        "route_ms": (route_ms * 100.0).round() / 100.0,
        "register_ms": (register_ms * 100.0).round() / 100.0,
        "query_ms": (query_ms * 100.0).round() / 100.0,
        "rebalance_ms": (rebalance_ms * 100.0).round() / 100.0,
        "failover_migrated": failover_migrated,
        "sample_page_total": sample_page.total,
        "schedule_throughput_per_sec": throughput,
        "streams": node_distribution_json(&stats),
    })))
}

#[derive(Deserialize)]
pub struct StreamPageQuery {
    pub page: Option<usize>,
    pub page_size: Option<usize>,
    pub q: Option<String>,
    pub status: Option<String>,
    pub node_id: Option<String>,
    pub region: Option<String>,
    pub engine: Option<String>,
    pub tenant_id: Option<String>,
    pub external_id: Option<String>,
}

/// Paginated high-speed query over real + simulated cluster streams.
pub async fn streams_page(State(app): State<App>, Query(q): Query<StreamPageQuery>) -> Api {
    let filter = StreamFilter {
        query: q.q,
        status: q.status,
        node_id: q.node_id,
        region: q.region,
        engine: q.engine,
        tenant_id: q.tenant_id,
        external_id: q.external_id,
    };
    let page_num = q.page.unwrap_or(1).clamp(1, 100_000);
    let page_size = q.page_size.unwrap_or(50).clamp(1, 200);
    let skip = page_num.saturating_sub(1).saturating_mul(page_size);

    // Fetch the requested real page directly (previously only page 1..200 was read, breaking
    // pagination beyond the first 200 real streams).
    let real_page = app.streams.page(&filter, page_num, page_size);
    let real_total = real_page.total;
    let real_running = real_page.running_total;
    let mut items = real_page.items;

    let sim_total;
    let sim_running;
    if items.len() < page_size {
        let sim_skip = skip.saturating_sub(real_total);
        let sim_page_num = (sim_skip / page_size) + 1;
        let sim_offset = sim_skip % page_size;
        let need = page_size - items.len();
        let p1 = app.sim_streams.page(&filter, sim_page_num, page_size);
        sim_total = p1.total;
        sim_running = p1.running_total;
        items.extend(p1.items.into_iter().skip(sim_offset).take(need));
        if items.len() < page_size && sim_offset > 0 {
            let p2 = app.sim_streams.page(&filter, sim_page_num + 1, page_size);
            items.extend(p2.items.into_iter().take(page_size - items.len()));
        }
    } else {
        let p_meta = app.sim_streams.page(&filter, 1, 1);
        sim_total = p_meta.total;
        sim_running = p_meta.running_total;
    }

    let stats = combined_stream_stats(&app);
    Ok(Json(json!({
        "items": items,
        "total": real_total + sim_total,
        "running_total": real_running + sim_running,
        "page": page_num,
        "page_size": page_size,
        "summary": node_distribution_json(&stats),
    })))
}

/// Batch import up to 120,000 streams into the sharded cluster scheduler.
pub async fn streams_batch_create(State(app): State<App>, Json(body): Json<Value>) -> Api {
    let ts = now();
    let nodes = all_cluster_nodes(&app)?;
    let ring = build_ring_from_nodes(&nodes, ts);
    let mut entries = Vec::new();

    if let Some(arr) = body["streams"].as_array() {
        if arr.len() > 120_000 {
            return Err(Error(
                StatusCode::BAD_REQUEST,
                "max 120,000 streams per batch".into(),
            ));
        }
        for (idx, item) in arr.iter().enumerate() {
            let sid = item["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("batch-{}-{idx}", &id()[..6]));
            admin::validate_slug(&sid)?;
            let fps_val = item["fps"].as_f64().unwrap_or(1.0);
            let threshold_val = item["threshold"].as_f64().unwrap_or(0.5);
            let cooldown_val = item["cooldown"].as_f64().unwrap_or(15.0);
            if !fps_val.is_finite() || !(0.05..=120.0).contains(&fps_val) {
                return Err(Error(StatusCode::BAD_REQUEST, "invalid fps".into()));
            }
            if !threshold_val.is_finite() || !(0.0..=1.0).contains(&threshold_val) {
                return Err(Error(StatusCode::BAD_REQUEST, "invalid threshold".into()));
            }
            if !cooldown_val.is_finite() || cooldown_val < 0.0 || cooldown_val > 86_400.0 {
                return Err(Error(StatusCode::BAD_REQUEST, "invalid cooldown".into()));
            }
            let running = item["auto_start"].as_bool().unwrap_or(false);
            let node_id = if running {
                ring.assign(&sid).map(str::to_owned)
            } else {
                None
            };
            entries.push(StreamEntry {
                id: sid,
                name: item["name"].as_str().unwrap_or("批量视频流").to_owned(),
                url: item["url"].as_str().unwrap_or("gb28181://batch").to_owned(),
                algorithm_id: item["algorithm_id"]
                    .as_str()
                    .unwrap_or("yolo-industrial")
                    .to_owned(),
                pipeline_id: item["pipeline_id"]
                    .as_str()
                    .unwrap_or("security")
                    .to_owned(),
                engine: item["engine"].as_str().unwrap_or("onnx").to_owned(),
                region: item["region"].as_str().unwrap_or("默认园区").to_owned(),
                mode: item["mode"].as_str().unwrap_or("multiplexed").to_owned(),
                fps: fps_val as f32,
                threshold: threshold_val as f32,
                cooldown: cooldown_val as f32,
                running,
                node_id,
                created: ts,
                persisted: false,
                tenant_id: item["tenant_id"].as_str().map(str::to_owned),
                external_id: item["external_id"].as_str().map(str::to_owned),
            });
        }
    } else if let Some(count) = body["count"].as_u64() {
        let count = count.clamp(1, 120_000) as usize;
        let prefix = body["prefix"].as_str().unwrap_or("cam");
        admin::validate_slug(prefix)?;
        let region = body["region"].as_str().unwrap_or("工业园区");
        let engine = body["engine"].as_str().unwrap_or("ascend_cann");
        let algorithm_id = body["algorithm_id"].as_str().unwrap_or("yolo-industrial");
        let pipeline_id = body["pipeline_id"].as_str().unwrap_or("security");
        let auto_start = body["auto_start"].as_bool().unwrap_or(true);
        let fps_val = body["fps"].as_f64().unwrap_or(1.0);
        if !fps_val.is_finite() || !(0.05..=120.0).contains(&fps_val) {
            return Err(Error(StatusCode::BAD_REQUEST, "invalid fps".into()));
        }
        let fps = fps_val as f32;
        for i in 0..count {
            let sid = format!("{prefix}-{:06}", i + 1);
            let node_id = if auto_start {
                ring.assign(&sid).map(str::to_owned)
            } else {
                None
            };
            entries.push(StreamEntry {
                id: sid,
                name: format!("{region} · {prefix} #{:06}", i + 1),
                url: format!("gb28181://3402000000132{:07}", i + 1),
                algorithm_id: algorithm_id.to_owned(),
                pipeline_id: pipeline_id.to_owned(),
                engine: engine.to_owned(),
                region: region.to_owned(),
                mode: "multiplexed".to_owned(),
                fps,
                threshold: 0.5,
                cooldown: 15.0,
                running: auto_start,
                node_id,
                created: ts,
                persisted: false,
                tenant_id: None,
                external_id: None,
            });
        }
    } else {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "provide `streams` array or `count`".into(),
        ));
    }

    let created = app.sim_streams.batch_upsert_non_persisted(entries);
    let stats = combined_stream_stats(&app);
    Ok(Json(json!({
        "created": created,
        "summary": node_distribution_json(&stats),
    })))
}

/// Bulk action (`start`, `stop`, `clear_cluster`) across real or simulated cluster streams.
pub async fn streams_batch_action(State(app): State<App>, Json(body): Json<Value>) -> Api {
    let action = field(&body, "action")?;
    let ids: Option<Vec<String>> = body["ids"].as_array().map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect()
    });
    let nodes = all_cluster_nodes(&app)?;
    let ring = build_ring_from_nodes(&nodes, now());

    let affected = match action {
        "start" | "stop" => {
            let start = action == "start";
            if let Some(id_list) = ids {
                let mut real_ids = Vec::new();
                let mut sim_ids = Vec::new();
                for sid in id_list {
                    if app.streams.get(&sid).is_some() {
                        real_ids.push(sid);
                    } else {
                        sim_ids.push(sid);
                    }
                }
                let mut count = 0usize;
                for sid in real_ids {
                    if admin::start_or_stop_stream(&app, &sid, start).await.is_ok() {
                        count += 1;
                    }
                }
                if !sim_ids.is_empty() {
                    count += app
                        .sim_streams
                        .batch_set_running(Some(&sim_ids), start, &ring);
                }
                count
            } else {
                app.sim_streams.batch_set_running(None, start, &ring)
            }
        }
        "clear_cluster" => app.sim_streams.clear_non_persisted(),
        _ => {
            return Err(Error(
                StatusCode::BAD_REQUEST,
                "unsupported batch action".into(),
            ));
        }
    };
    let stats = combined_stream_stats(&app);
    Ok(Json(json!({
        "action": action,
        "affected": affected,
        "summary": node_distribution_json(&stats),
    })))
}

/// Prometheus metrics exposition for industrial Grafana/Alertmanager integration.
pub async fn prometheus_metrics(State(app): State<App>) -> Response {
    let stats = combined_stream_stats(&app);
    let ts = now();
    let real_nodes = app.db.list("nodes").unwrap_or_default();
    let real_online = real_nodes
        .iter()
        .filter(|n| {
            ts.saturating_sub(n["seen"].as_u64().unwrap_or_default()) <= 30
                && n["disabled_until"].as_u64().unwrap_or_default() <= ts
        })
        .count();
    let virtual_nodes = app.db.list("cluster-nodes").unwrap_or_default().len();
    let counters = app.db.metrics().unwrap_or_else(|_| json!({}));
    let alerts = counters["alerts"].as_u64().unwrap_or(0);
    let requests = counters["requests"].as_u64().unwrap_or(0);

    let mut out = String::new();
    out.push_str(
        "# HELP omni_cluster_nodes_online Number of healthy real inference worker nodes\n",
    );
    out.push_str("# TYPE omni_cluster_nodes_online gauge\n");
    out.push_str(&format!("omni_cluster_nodes_online {real_online}\n"));
    out.push_str("# HELP omni_cluster_nodes_virtual Number of simulated elastic pool nodes\n");
    out.push_str("# TYPE omni_cluster_nodes_virtual gauge\n");
    out.push_str(&format!("omni_cluster_nodes_virtual {virtual_nodes}\n"));
    out.push_str(
        "# HELP omni_cluster_streams_total Total registered streams in sharded registry\n",
    );
    out.push_str("# TYPE omni_cluster_streams_total gauge\n");
    out.push_str(&format!(
        "omni_cluster_streams_total {}\n",
        stats.total_streams
    ));
    out.push_str("# HELP omni_cluster_streams_running Active concurrent streams\n");
    out.push_str("# TYPE omni_cluster_streams_running gauge\n");
    out.push_str(&format!(
        "omni_cluster_streams_running {}\n",
        stats.running_streams
    ));
    out.push_str("# HELP omni_cluster_streams_real Persisted real media streams\n");
    out.push_str("# TYPE omni_cluster_streams_real gauge\n");
    out.push_str(&format!(
        "omni_cluster_streams_real {}\n",
        stats.real_streams
    ));
    out.push_str("# HELP omni_cluster_streams_simulated Simulated non-persisted cluster streams\n");
    out.push_str("# TYPE omni_cluster_streams_simulated gauge\n");
    out.push_str(&format!(
        "omni_cluster_streams_simulated {}\n",
        stats.simulated_streams
    ));
    out.push_str("# HELP omni_cluster_aggregate_fps Aggregate cluster inference FPS\n");
    out.push_str("# TYPE omni_cluster_aggregate_fps gauge\n");
    out.push_str(&format!(
        "omni_cluster_aggregate_fps {:.1}\n",
        stats.aggregate_fps
    ));
    out.push_str("# HELP omni_alerts_confirmed_total Confirmed industrial alerts\n");
    out.push_str("# TYPE omni_alerts_confirmed_total counter\n");
    out.push_str(&format!("omni_alerts_confirmed_total {alerts}\n"));
    out.push_str("# HELP omni_requests_total Total inference gateway requests\n");
    out.push_str("# TYPE omni_requests_total counter\n");
    out.push_str(&format!("omni_requests_total {requests}\n"));
    let vlm_reviewed = counters["alerts_vlm_reviewed"].as_u64().unwrap_or(0);
    let vlm_filtered = counters["alerts_vlm_filtered"].as_u64().unwrap_or(0);
    let vlm_queue_dropped = counters["vlm_queue_dropped"].as_u64().unwrap_or(0);
    out.push_str("# HELP omni_vlm_reviewed_total Total alerts reviewed by VLM\n");
    out.push_str("# TYPE omni_vlm_reviewed_total counter\n");
    out.push_str(&format!("omni_vlm_reviewed_total {vlm_reviewed}\n"));
    out.push_str("# HELP omni_vlm_filtered_total Total false-positive alerts filtered by VLM\n");
    out.push_str("# TYPE omni_vlm_filtered_total counter\n");
    out.push_str(&format!("omni_vlm_filtered_total {vlm_filtered}\n"));
    out.push_str(
        "# HELP omni_vlm_queue_dropped_total Stream triggers dropped under backpressure\n",
    );
    out.push_str("# TYPE omni_vlm_queue_dropped_total counter\n");
    out.push_str(&format!(
        "omni_vlm_queue_dropped_total {vlm_queue_dropped}\n"
    ));

    let deliv_pending = app
        .db
        .count_by_json_eq("deliveries", "status", "pending")
        .unwrap_or(0);
    let deliv_failed = app
        .db
        .count_by_json_eq("deliveries", "status", "failed")
        .unwrap_or(0);
    out.push_str("# HELP omni_webhook_deliveries_pending Pending webhook deliveries in outbox\n");
    out.push_str("# TYPE omni_webhook_deliveries_pending gauge\n");
    out.push_str(&format!(
        "omni_webhook_deliveries_pending {deliv_pending}\n"
    ));
    out.push_str("# HELP omni_webhook_deliveries_failed Permanently failed webhook deliveries\n");
    out.push_str("# TYPE omni_webhook_deliveries_failed gauge\n");
    out.push_str(&format!("omni_webhook_deliveries_failed {deliv_failed}\n"));

    let _ = app.flush_usage();
    if let Ok(app_totals) = app.db.query_all_app_usage_totals()
        && !app_totals.is_empty()
    {
        out.push_str("# HELP omni_app_requests_total Total Open API requests per application\n");
        out.push_str("# TYPE omni_app_requests_total counter\n");
        for (aid, reqs, _) in &app_totals {
            let safe = aid.replace('"', "");
            out.push_str(&format!(
                "omni_app_requests_total{{app_id=\"{safe}\"}} {reqs}\n"
            ));
        }
        out.push_str(
            "# HELP omni_app_rate_limited_total Total rate-limited requests per application\n",
        );
        out.push_str("# TYPE omni_app_rate_limited_total counter\n");
        for (aid, _, limited) in &app_totals {
            let safe = aid.replace('"', "");
            out.push_str(&format!(
                "omni_app_rate_limited_total{{app_id=\"{safe}\"}} {limited}\n"
            ));
        }
    }

    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        out,
    )
        .into_response()
}
