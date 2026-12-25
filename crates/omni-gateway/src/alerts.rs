use super::*;
use axum::extract::Query;
use omni_kb::{SqliteHybridVectorStore, VectorStore};
use omni_storage::JsonFilter;
use std::collections::{BTreeMap, HashMap, HashSet};

pub const ALERTS_KB_ID: &str = "__alerts__";

fn extract_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn localize_detection_label(label: &str) -> Option<&'static str> {
    match label.trim().to_ascii_lowercase().as_str() {
        "person" | "human" => Some("人体 人员 工人"),
        "pedestrian" => Some("行人 人员"),
        "worker" => Some("作业人员 工人"),
        "helmet_ok" | "helmet" => Some("佩戴安全帽 安全帽"),
        "no_helmet" => Some("未戴安全帽 未带安全帽 没戴安全帽 无安全帽"),
        "vest_ok" | "vest" => Some("穿反光衣 反光背心"),
        "no_vest" => Some("未穿反光衣 未穿反光背心 没穿反光衣"),
        "car" => Some("汽车 车辆"),
        "bus" => Some("公交车 车辆"),
        "truck" => Some("货车 车辆"),
        "bicycle" => Some("自行车"),
        "motorcycle" => Some("摩托车"),
        "fire" | "flame" => Some("明火 火焰 着火"),
        "smoke" => Some("烟雾 冒烟"),
        "scratch" => Some("划痕 划痕缺陷"),
        "surface_anomaly" => Some("表面异常 缺陷"),
        "defect" => Some("缺陷"),
        "dog" => Some("犬类"),
        "cat" => Some("猫"),
        "backpack" => Some("背包"),
        "cell phone" => Some("手机"),
        _ => None,
    }
}

fn collect_detection_labels(alert: &Value) -> Vec<String> {
    let mut labels: Vec<String> = Vec::new();
    if let Some(dets) = alert["small_model"]["detections"].as_array() {
        for d in dets {
            if let Some(lbl) = extract_str(d, "label")
                && !labels.iter().any(|x| x == lbl)
            {
                labels.push(lbl.to_owned());
            }
        }
    }
    labels
}

fn build_alert_scene_text(alert: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(s) = extract_str(alert, "stream_name") {
        parts.push(format!("点位:{s}"));
    }
    let labels = collect_detection_labels(alert);
    if !labels.is_empty() {
        let mut label_tokens: Vec<String> = Vec::new();
        for lbl in &labels {
            label_tokens.push(lbl.clone());
            if let Some(zh) = localize_detection_label(lbl) {
                label_tokens.push(zh.to_owned());
            }
        }
        parts.push(format!("目标:{}", label_tokens.join(" ")));
    }
    let vlm_desc = extract_str(&alert["vlm_review"], "description");
    if let Some(s) = vlm_desc {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(&alert["vlm_review"], "reason") {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(alert, "answer")
        && Some(s) != vlm_desc
    {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(&alert["human_feedback"], "corrected_label") {
        parts.push(format!("修正标签:{s}"));
    }
    if let Some(s) = extract_str(&alert["human_feedback"], "note") {
        parts.push(format!("备注:{s}"));
    }
    if parts.is_empty() {
        parts.push("视觉告警事件".to_owned());
    }
    parts.join(" | ")
}

fn build_alert_search_text(alert: &Value) -> String {
    let mut parts: Vec<String> = vec![build_alert_scene_text(alert)];
    if let Some(s) = extract_str(alert, "id") {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(alert, "stream_id") {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(alert, "external_id") {
        parts.push(format!("外部ID:{s}"));
    }
    if let Some(s) = extract_str(alert, "stream_external_id") {
        parts.push(format!("点位外部ID:{s}"));
    }
    if let Some(s) = extract_str(alert, "pipeline_id") {
        parts.push(format!("流程:{s}"));
    }
    if let Some(plugins) = alert["active_plugins"].as_array() {
        let pnames: Vec<&str> = plugins.iter().filter_map(Value::as_str).collect();
        if !pnames.is_empty() {
            parts.push(format!("插件:{}", pnames.join(" ")));
        }
    }
    if let Some(s) = extract_str(alert, "risk_level") {
        parts.push(format!("风险:{s}"));
    }
    parts.join(" | ")
}

impl App {
    pub fn index_alert_record(&self, alert: &Value) -> anyhow::Result<()> {
        let alert_id = field(alert, "id")?;
        let text = build_alert_search_text(alert);
        let normalized = normalize_semantic_text(&text);
        let title = extract_str(alert, "stream_name")
            .or_else(|| extract_str(alert, "pipeline_id"))
            .unwrap_or("告警事件");
        let vec = omni_kb::local_vector(&normalized);
        let store = SqliteHybridVectorStore(self.db.clone());
        // `add` replaces any previous chunks for the same document atomically in one transaction.
        store.add(ALERTS_KB_ID, alert_id, title, &[normalized], &[vec])?;
        Ok(())
    }

    /// Persists visual evidence images and creates a structured Alert record for pipeline runs
    /// involving vision algorithms, streams, or VLM review.
    pub fn record_pipeline_alert(
        &self,
        pipeline_id: &str,
        run_id: &str,
        input: &Value,
        raw_result: &Value,
    ) -> anyhow::Result<Option<Value>> {
        let trace = raw_result["trace"].as_array();
        let has_vlm = trace.is_some_and(|steps| {
            steps
                .iter()
                .any(|s| s["type"].as_str() == Some("vlm_analyze"))
        });
        let has_algo = trace.is_some_and(|steps| {
            steps
                .iter()
                .any(|s| s["type"].as_str() == Some("algorithm"))
        });
        let stream_id = extract_str(input, "stream_id")
            .or_else(|| extract_str(raw_result, "stream_id"))
            .map(str::to_owned);

        if !has_vlm && !has_algo && stream_id.is_none() {
            return Ok(None);
        }

        let alert_id = format!("al_{}", id());
        let mut evidence = serde_json::Map::new();

        // Full original frame
        let full_b64 = extract_str(raw_result, "full_image")
            .or_else(|| extract_str(input, "image"))
            .or_else(|| extract_str(raw_result, "image"));
        if let Some(b64) = full_b64
            && let Ok(url) = self
                .artifacts
                .save_evidence_base64(&alert_id, "full.jpg", b64)
        {
            evidence.insert("full".into(), json!(url));
        }

        // Annotated frame from small model
        if let Some(b64) = extract_str(raw_result, "annotated_image")
            && let Ok(url) = self
                .artifacts
                .save_evidence_base64(&alert_id, "annotated.jpg", b64)
        {
            evidence.insert("annotated".into(), json!(url));
        }

        // Multi-frame temporal strip
        if let Some(b64) = extract_str(input, "keyframes_strip")
            .or_else(|| extract_str(raw_result, "keyframes_strip"))
            && let Ok(url) = self
                .artifacts
                .save_evidence_base64(&alert_id, "strip.jpg", b64)
        {
            evidence.insert("strip".into(), json!(url));
        }

        // Target crops (Top-K)
        let mut crop_urls: Vec<Value> = Vec::new();
        if let Some(crops) = raw_result["crop_images"].as_array() {
            for (idx, crop) in crops.iter().take(4).enumerate() {
                if let Some(b64) = crop.as_str()
                    && let Ok(url) = self.artifacts.save_evidence_base64(
                        &alert_id,
                        &format!("crop_{idx}.jpg"),
                        b64,
                    )
                {
                    crop_urls.push(json!(url));
                }
            }
        }
        if !crop_urls.is_empty() {
            evidence.insert("crops".into(), Value::Array(crop_urls));
        }

        let stream_row = stream_id
            .as_deref()
            .and_then(|sid| self.db.get("streams", sid).ok());
        let stream_name = stream_row
            .as_ref()
            .and_then(|s| s["name"].as_str().map(str::to_owned))
            .or_else(|| extract_str(input, "stream_name").map(str::to_owned))
            .or_else(|| stream_id.clone());
        let tenant_id = extract_str(input, "tenant_id")
            .or_else(|| extract_str(raw_result, "tenant_id"))
            .or_else(|| {
                stream_row
                    .as_ref()
                    .and_then(|s| extract_str(s, "tenant_id"))
            })
            .map(str::to_owned);
        let external_id = extract_str(input, "external_id")
            .or_else(|| extract_str(raw_result, "external_id"))
            .map(str::to_owned);
        let stream_external_id = extract_str(input, "stream_external_id")
            .or_else(|| {
                stream_row
                    .as_ref()
                    .and_then(|s| extract_str(s, "external_id"))
            })
            .map(str::to_owned);
        let region = extract_str(input, "region")
            .or_else(|| stream_row.as_ref().and_then(|s| extract_str(s, "region")))
            .map(str::to_owned);
        let metadata = if input["metadata"].is_object() {
            input["metadata"].clone()
        } else if let Some(sr) = stream_row.as_ref()
            && sr["metadata"].is_object()
        {
            sr["metadata"].clone()
        } else {
            Value::Null
        };

        let detections = raw_result["detections"]
            .as_array()
            .or_else(|| input["detections"].as_array())
            .cloned()
            .unwrap_or_default();
        let small_score = raw_result["score"]
            .as_f64()
            .or_else(|| input["score"].as_f64())
            .unwrap_or(0.0);
        let algorithm_id = trace
            .and_then(|steps| {
                steps
                    .iter()
                    .find(|s| s["type"].as_str() == Some("algorithm"))
                    .and_then(|s| s["output"]["algorithm_id"].as_str())
            })
            .or_else(|| extract_str(input, "algorithm_id"))
            .or_else(|| extract_str(raw_result, "algorithm_id"))
            .unwrap_or_default()
            .to_owned();

        let vlm_confirmed = raw_result["confirmed"].as_bool();
        let is_rule_filtered = raw_result["filtered"] == true;
        let triage_result = if has_vlm {
            if vlm_confirmed == Some(true) {
                "confirmed"
            } else {
                "filtered"
            }
        } else if is_rule_filtered {
            "rule_filtered"
        } else if !detections.is_empty() || small_score > 0.0 {
            "direct_confirmed"
        } else {
            "screened"
        };

        let initial_status = match triage_result {
            "confirmed" | "direct_confirmed" => "pending",
            "filtered" | "rule_filtered" => "auto_filtered",
            _ => "pending",
        };

        let risk_level = extract_str(raw_result, "risk_level")
            .unwrap_or_else(|| {
                if triage_result == "filtered" || triage_result == "rule_filtered" {
                    "low"
                } else if small_score >= 0.75 || vlm_confirmed == Some(true) {
                    "high"
                } else {
                    "medium"
                }
            })
            .to_owned();

        let vlm_latency_ms = raw_result["vlm_latency_ms"].as_u64().unwrap_or(0);
        let vlm_in_tokens = raw_result["vlm_input_tokens"].as_u64().unwrap_or(0);
        let vlm_out_tokens = raw_result["vlm_output_tokens"].as_u64().unwrap_or(0);
        let vlm_review = if has_vlm {
            json!({
                "model": raw_result["vlm_model"].as_str().unwrap_or(""),
                "confirmed": vlm_confirmed.unwrap_or(false),
                "confidence": raw_result["vlm_confidence"].as_f64(),
                "risk_level": risk_level,
                "description": raw_result["description"].as_str().unwrap_or(""),
                "reason": raw_result["reason"].as_str().unwrap_or(""),
                "latency_ms": vlm_latency_ms,
                "input_tokens": vlm_in_tokens,
                "output_tokens": vlm_out_tokens,
            })
        } else {
            Value::Null
        };

        let analysis_mode = extract_str(raw_result, "analysis_mode")
            .or_else(|| extract_str(input, "analysis_mode"))
            .or_else(|| {
                stream_row
                    .as_ref()
                    .and_then(|s| extract_str(s, "analysis_mode"))
            })
            .map(str::to_owned);
        let engine = extract_str(raw_result, "engine")
            .or_else(|| extract_str(input, "engine"))
            .or_else(|| stream_row.as_ref().and_then(|s| extract_str(s, "engine")))
            .map(str::to_owned);
        let active_plugins = raw_result["active_plugins"]
            .as_array()
            .or_else(|| input["active_plugins"].as_array())
            .cloned()
            .unwrap_or_default();
        let trigger_route = extract_str(raw_result, "trigger_route").map(str::to_owned);
        let evidence_mode = extract_str(raw_result, "evidence_mode").map(str::to_owned);
        let decision_mode = extract_str(raw_result, "decision_mode").map(str::to_owned);
        let fused_score = raw_result["fused_score"].as_f64();

        let created = now();
        let mut alert = json!({
            "id": alert_id,
            "run_id": run_id,
            "pipeline_id": pipeline_id,
            "stream_id": stream_id,
            "stream_name": stream_name,
            "analysis_mode": analysis_mode,
            "engine": engine,
            "active_plugins": active_plugins,
            "trigger_route": trigger_route,
            "evidence_mode": evidence_mode,
            "decision_mode": decision_mode,
            "fused_score": fused_score,
            "tenant_id": tenant_id,
            "external_id": external_id,
            "stream_external_id": stream_external_id,
            "region": region,
            "metadata": metadata,
            "created": created,
            "triage_result": triage_result,
            "status": initial_status,
            "risk_level": risk_level,
            "small_model": {
                "algorithm_id": algorithm_id,
                "engine": engine,
                "plugins": active_plugins,
                "score": small_score,
                "detections": detections,
                "detection_count": detections.len(),
                "frame_width": input["frame_width"].as_u64().or_else(|| raw_result["frame_width"].as_u64()),
                "frame_height": input["frame_height"].as_u64().or_else(|| raw_result["frame_height"].as_u64()),
            },
            "vlm_review": vlm_review,
            "answer": raw_result["answer"].as_str().unwrap_or(""),
            "evidence": Value::Object(evidence),
            "human_feedback": Value::Null,
        });

        self.db.put("alerts", &alert)?;
        self.enrich_alert_evidence(&mut alert, None);

        // Update funnel counters
        self.db.count("alerts_screened")?;
        if has_vlm {
            self.db.count("alerts_vlm_reviewed")?;
            self.db.count_by("vlm_latency_ms_total", vlm_latency_ms)?;
            self.db
                .count_by("vlm_tokens_total", vlm_in_tokens + vlm_out_tokens)?;
            if triage_result == "filtered" {
                self.db.count("alerts_vlm_filtered")?;
            }
        }
        match triage_result {
            "confirmed" => {
                self.db.count("alerts_confirmed")?;
            }
            "direct_confirmed" => {
                self.db.count("alerts_confirmed")?;
                self.db.count("alerts_direct_confirmed")?;
            }
            _ => {}
        }

        // Auto-mine hard negatives when VLM filters out a mid/high-score small-model trigger
        if triage_result == "filtered" && small_score >= 0.45 {
            let _ = self.upsert_feedback_sample(
                &alert,
                "false_positive",
                "auto_hard_negative",
                None,
                raw_result["reason"]
                    .as_str()
                    .or_else(|| raw_result["description"].as_str()),
            );
        }

        // Index for semantic alert search ("以文搜告警")
        if let Err(e) = self.index_alert_record(&alert) {
            tracing::warn!(alert_id = %alert_id, error = %e, "failed to index alert semantics");
        }

        let _ = self.events.send(json!({
            "id": id(),
            "event": "alert.recorded",
            "created": created,
            "data": {
                "alert_id": alert_id,
                "tenant_id": tenant_id,
                "external_id": external_id,
                "stream_external_id": stream_external_id,
                "region": region,
                "triage_result": triage_result,
                "status": initial_status,
                "risk_level": risk_level,
                "stream_id": stream_id,
                "stream_name": stream_name,
                "pipeline_id": pipeline_id,
                "evidence_urls": alert["evidence_urls"].clone(),
            }
        }));

        Ok(Some(alert))
    }
}

pub async fn list_alerts(State(app): State<App>, Query(q): Query<HashMap<String, String>>) -> Api {
    let status = q.get("status").map(|s| s.trim()).filter(|s| !s.is_empty());
    let triage = q
        .get("triage_result")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let stream_id = q
        .get("stream_id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let pipeline_id = q
        .get("pipeline_id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let risk_level = q
        .get("risk_level")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let tenant_id = q
        .get("tenant_id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let external_id = q
        .get("external_id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let keyword = q
        .get("q")
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let page = q
        .get("page")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let page_size = q
        .get("page_size")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(24)
        .clamp(1, 200);

    // Fast path: push all structured filters into indexed SQL and paginate in the database,
    // avoiding loading thousands of alert JSON bodies on every page change.
    if keyword.is_none() {
        let mut filters: Vec<JsonFilter<'_>> = Vec::new();
        if let Some(st) = status {
            filters.push(JsonFilter::Eq {
                field: "status",
                value: st,
            });
        }
        if let Some(tr) = triage {
            filters.push(JsonFilter::Eq {
                field: "triage_result",
                value: tr,
            });
        }
        if let Some(sid) = stream_id {
            filters.push(JsonFilter::Eq {
                field: "stream_id",
                value: sid,
            });
        }
        if let Some(pid) = pipeline_id {
            filters.push(JsonFilter::Eq {
                field: "pipeline_id",
                value: pid,
            });
        }
        if let Some(rl) = risk_level {
            filters.push(JsonFilter::Eq {
                field: "risk_level",
                value: rl,
            });
        }
        if let Some(tid) = tenant_id {
            filters.push(JsonFilter::Eq {
                field: "tenant_id",
                value: tid,
            });
        }
        let ext_pairs = external_id.map(|eid| [("external_id", eid), ("stream_external_id", eid)]);
        if let Some(ref pairs) = ext_pairs {
            filters.push(JsonFilter::OrEq { pairs });
        }
        let offset = (page - 1).saturating_mul(page_size);
        let (mut items, total) = app.db.query_page("alerts", &filters, page_size, offset)?;
        for item in &mut items {
            app.enrich_alert_evidence(item, None);
        }
        return Ok(Json(json!({
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        })));
    }

    let all = app.db.list_limit("alerts", 5000)?;
    let filtered: Vec<Value> = all
        .into_iter()
        .filter(|a| {
            if let Some(st) = status
                && a["status"].as_str() != Some(st)
            {
                return false;
            }
            if let Some(tr) = triage
                && a["triage_result"].as_str() != Some(tr)
            {
                return false;
            }
            if let Some(sid) = stream_id
                && a["stream_id"].as_str() != Some(sid)
            {
                return false;
            }
            if let Some(pid) = pipeline_id
                && a["pipeline_id"].as_str() != Some(pid)
            {
                return false;
            }
            if let Some(rl) = risk_level
                && a["risk_level"].as_str() != Some(rl)
            {
                return false;
            }
            if let Some(tid) = tenant_id
                && a["tenant_id"].as_str() != Some(tid)
            {
                return false;
            }
            if let Some(eid) = external_id
                && a["external_id"].as_str() != Some(eid)
                && a["stream_external_id"].as_str() != Some(eid)
            {
                return false;
            }
            if let Some(ref kw) = keyword {
                let hay = build_alert_search_text(a).to_ascii_lowercase();
                if !hay.contains(kw) {
                    return false;
                }
            }
            true
        })
        .collect();

    let total = filtered.len();
    let offset = (page - 1).saturating_mul(page_size);
    let mut items: Vec<Value> = filtered.into_iter().skip(offset).take(page_size).collect();
    for item in &mut items {
        app.enrich_alert_evidence(item, None);
    }

    Ok(Json(json!({
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
    })))
}

pub async fn get_alert(State(app): State<App>, Path(alert_id): Path<String>) -> Api {
    let mut alert = app.db.get("alerts", &alert_id)?;
    app.enrich_alert_evidence(&mut alert, None);
    Ok(Json(alert))
}

pub async fn alert_stats(State(app): State<App>) -> Api {
    alert_stats_for_tenant(&app, None)
}

pub(crate) fn alert_stats_for_tenant(app: &App, tenant_id: Option<&str>) -> Api {
    // Only project the small scalar fields needed for aggregation; alert bodies contain
    // evidence maps and VLM payloads that are costly to deserialize on every dashboard refresh.
    const FIELDS: &[&str] = &[
        "triage_result",
        "status",
        "stream_name",
        "stream_id",
        "risk_level",
        "vlm_review.latency_ms",
        "vlm_review.input_tokens",
        "vlm_review.output_tokens",
    ];
    let filter = tenant_id.map(|tid| ("tenant_id", tid));
    let rows = app.db.project_rows("alerts", FIELDS, filter, 5000)?;
    let metrics = if tenant_id.is_none() {
        app.db.metrics()?
    } else {
        json!({})
    };

    let mut screened = 0u64;
    let mut vlm_reviewed = 0u64;
    let mut vlm_filtered = 0u64;
    let mut confirmed = 0u64;
    let mut direct_confirmed = 0u64;
    let mut rule_filtered = 0u64;
    let mut pending = 0u64;
    let mut human_confirmed = 0u64;
    let mut human_fp = 0u64;
    let mut human_ignored = 0u64;
    let mut total_vlm_latency = 0u64;
    let mut total_vlm_tokens = 0u64;
    let mut by_stream: BTreeMap<String, u64> = BTreeMap::new();
    let mut by_risk: BTreeMap<String, u64> = BTreeMap::new();

    for row in &rows {
        screened += 1;
        let tr = row[0].as_str().unwrap_or("");
        match tr {
            "confirmed" => {
                vlm_reviewed += 1;
                confirmed += 1;
            }
            "filtered" => {
                vlm_reviewed += 1;
                vlm_filtered += 1;
            }
            "direct_confirmed" => {
                confirmed += 1;
                direct_confirmed += 1;
            }
            "rule_filtered" => {
                rule_filtered += 1;
            }
            _ => {}
        }
        match row[1].as_str().unwrap_or("") {
            "pending" => pending += 1,
            "confirmed" => human_confirmed += 1,
            "false_positive" => human_fp += 1,
            "ignored" => human_ignored += 1,
            _ => {}
        }
        total_vlm_latency += row[5].as_u64().unwrap_or(0);
        total_vlm_tokens += row[6].as_u64().unwrap_or(0) + row[7].as_u64().unwrap_or(0);
        if let Some(sname) = row[2]
            .as_str()
            .or_else(|| row[3].as_str())
            .filter(|s| !s.is_empty())
        {
            *by_stream.entry(sname.to_owned()).or_default() += 1;
        }
        let risk = row[4].as_str().unwrap_or("medium");
        *by_risk.entry(risk.to_owned()).or_default() += 1;
    }

    let eff_screened = screened.max(metrics["alerts_screened"].as_u64().unwrap_or(0));
    let eff_vlm_reviewed = vlm_reviewed.max(metrics["alerts_vlm_reviewed"].as_u64().unwrap_or(0));
    let eff_vlm_filtered = vlm_filtered.max(metrics["alerts_vlm_filtered"].as_u64().unwrap_or(0));
    let eff_confirmed = confirmed.max(metrics["alerts_confirmed"].as_u64().unwrap_or(0));
    let eff_direct_confirmed =
        direct_confirmed.max(metrics["alerts_direct_confirmed"].as_u64().unwrap_or(0));
    let eff_vlm_tokens = total_vlm_tokens.max(metrics["vlm_tokens_total"].as_u64().unwrap_or(0));
    let eff_vlm_latency =
        total_vlm_latency.max(metrics["vlm_latency_ms_total"].as_u64().unwrap_or(0));

    let fp_reduction_rate = if eff_vlm_reviewed > 0 {
        ((eff_vlm_filtered as f64 / eff_vlm_reviewed as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let avg_vlm_latency_ms = eff_vlm_latency.checked_div(eff_vlm_reviewed).unwrap_or(0);

    let sample_count = app.db.count_kind("feedback_samples").unwrap_or(0);
    let memory_count = app.db.count_kind("negative_memories").unwrap_or(0);

    Ok(Json(json!({
        "screened": eff_screened,
        "vlm_reviewed": eff_vlm_reviewed,
        "vlm_filtered": eff_vlm_filtered,
        "confirmed": eff_confirmed,
        "direct_confirmed": eff_direct_confirmed,
        "rule_filtered": rule_filtered,
        "false_positive_reduction_rate": fp_reduction_rate,
        "avg_vlm_latency_ms": avg_vlm_latency_ms,
        "vlm_tokens_total": eff_vlm_tokens,
        "pending": pending,
        "human_confirmed": human_confirmed,
        "human_false_positive": human_fp,
        "human_ignored": human_ignored,
        "feedback_samples": sample_count,
        "negative_memories": memory_count,
        "by_stream": by_stream,
        "by_risk": by_risk,
    })))
}

#[derive(Deserialize)]
pub struct TriageBody {
    pub verdict: String,
    #[serde(default)]
    pub corrected_label: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub add_to_negative_memory: Option<bool>,
}

pub async fn triage_alert(
    State(app): State<App>,
    Path(alert_id): Path<String>,
    Json(body): Json<TriageBody>,
) -> Api {
    let verdict = body.verdict.trim();
    if !matches!(
        verdict,
        "confirmed" | "false_positive" | "ignored" | "pending"
    ) {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "invalid verdict: expected confirmed|false_positive|ignored|pending".into(),
        ));
    }
    let mut alert = app.db.get("alerts", &alert_id)?;
    let ts = now();
    alert["status"] = json!(verdict);
    alert["human_feedback"] = json!({
        "verdict": verdict,
        "corrected_label": body.corrected_label,
        "note": body.note,
        "updated_at": ts,
    });
    app.db.put("alerts", &alert)?;

    // Record into Data Flywheel feedback samples
    if matches!(verdict, "confirmed" | "false_positive") {
        let _ = app.upsert_feedback_sample(
            &alert,
            verdict,
            "human_triage",
            body.corrected_label.as_deref(),
            body.note.as_deref(),
        );
    }

    // Immediate loop: append negative memory rule on human false_positive
    if verdict == "false_positive" && body.add_to_negative_memory.unwrap_or(true) {
        let _ = app.record_negative_memory_from_alert(&alert, body.note.as_deref());
    }

    // Re-index alert with human note / corrected label
    let _ = app.index_alert_record(&alert);
    let _ = app.emit(
        "alert.triaged",
        json!({
            "alert_id": alert_id,
            "verdict": verdict,
            "tenant_id": alert["tenant_id"].clone(),
            "external_id": alert["external_id"].clone(),
            "stream_id": alert["stream_id"].clone(),
            "stream_external_id": alert["stream_external_id"].clone(),
        }),
        None,
    );

    app.enrich_alert_evidence(&mut alert, None);
    Ok(Json(alert))
}

#[derive(Deserialize)]
pub struct BatchTriageBody {
    pub ids: Vec<String>,
    pub verdict: String,
    #[serde(default)]
    pub note: Option<String>,
}

pub async fn batch_triage(State(app): State<App>, Json(body): Json<BatchTriageBody>) -> Api {
    let verdict = body.verdict.trim();
    if !matches!(
        verdict,
        "confirmed" | "false_positive" | "ignored" | "pending"
    ) {
        return Err(Error(StatusCode::BAD_REQUEST, "invalid verdict".into()));
    }
    if body.ids.is_empty() || body.ids.len() > 200 {
        return Err(Error(StatusCode::BAD_REQUEST, "1..200 ids required".into()));
    }
    let ts = now();
    let mut updated = 0usize;
    for alert_id in &body.ids {
        if let Ok(mut alert) = app.db.get("alerts", alert_id) {
            alert["status"] = json!(verdict);
            alert["human_feedback"] = json!({
                "verdict": verdict,
                "note": body.note,
                "updated_at": ts,
            });
            app.db.put("alerts", &alert)?;
            if matches!(verdict, "confirmed" | "false_positive") {
                let _ = app.upsert_feedback_sample(
                    &alert,
                    verdict,
                    "human_triage",
                    None,
                    body.note.as_deref(),
                );
            }
            if verdict == "false_positive" {
                let _ = app.record_negative_memory_from_alert(&alert, body.note.as_deref());
            }
            let _ = app.index_alert_record(&alert);
            updated += 1;
        }
    }
    Ok(Json(json!({"ok": true, "updated": updated})))
}

#[derive(Deserialize, Clone)]
pub struct SearchAlertsBody {
    pub query: String,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stream_id: Option<String>,
    #[serde(default)]
    pub triage_result: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub external_id: Option<String>,
}

fn normalize_semantic_text(input: &str) -> String {
    let mut s = input.trim().to_lowercase();
    for (from, to) in [
        ("没有带", "没有戴"),
        ("未带", "未戴"),
        ("没带", "没戴"),
        ("不带", "不戴"),
        ("安全头盔", "安全帽"),
        ("工程头盔", "安全帽"),
        ("头盔", "安全帽"),
        ("反光背心", "反光衣"),
        ("反光服", "反光衣"),
        ("安全背心", "反光衣"),
        ("着火", "明火"),
        ("起火", "明火"),
        ("火苗", "明火"),
        ("火焰", "明火"),
        ("冒烟", "烟雾"),
        ("no_helmet", "未戴安全帽"),
        ("helmet_ok", "佩戴安全帽"),
        ("no_vest", "未穿反光衣"),
        ("vest_ok", "穿反光衣"),
    ] {
        if s.contains(from) {
            s = s.replace(from, to);
        }
    }
    s
}

fn is_clause_delim(c: char) -> bool {
    matches!(
        c,
        ' ' | '\t'
            | '\n'
            | '\r'
            | '，'
            | ','
            | '。'
            | '.'
            | '！'
            | '!'
            | '？'
            | '?'
            | '；'
            | ';'
            | '|'
            | '：'
            | ':'
            | '、'
            | '('
            | ')'
            | '（'
            | '）'
            | '「'
            | '」'
            | '"'
            | '\''
    )
}

fn is_stop_char(c: char) -> bool {
    matches!(
        c,
        '的' | '了'
            | '在'
            | '是'
            | '有'
            | '和'
            | '与'
            | '或'
            | '及'
            | '个'
            | '名'
            | '一'
            | '中'
            | '内'
            | '处'
            | '着'
            | '被'
            | '把'
            | '将'
            | '向'
            | '到'
            | '为'
            | '于'
    )
}

fn clean_target_stem(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    for verb in [
        "佩戴着",
        "穿着",
        "穿戴着",
        "戴着",
        "佩戴",
        "穿戴",
        "携带",
        "使用",
        "系着",
        "戴",
        "穿",
        "系",
        "有",
    ] {
        if let Some(rest) = s.strip_prefix(verb) {
            s = rest.trim();
            break;
        }
    }
    for color in [
        "黄色的",
        "红色的",
        "蓝色的",
        "白色的",
        "橙色的",
        "绿色的",
        "黑色的",
        "黄色",
        "红色",
        "蓝色",
        "白色",
        "橙色",
        "绿色",
        "黑色",
        "黄",
        "红",
        "蓝",
        "白",
        "橙",
        "绿",
        "黑",
    ] {
        if let Some(rest) = s.strip_prefix(color)
            && rest.chars().count() >= 2
        {
            s = rest.trim();
            break;
        }
    }
    let mut stem = String::new();
    for c in s.chars() {
        if is_clause_delim(c) || matches!(c, '的' | '和' | '与' | '或' | '及' | '且' | '但' | '而')
        {
            break;
        }
        stem.push(c);
    }
    let mut cleaned = stem.trim().to_owned();
    for suffix in ["作业人员", "工作人员", "人员", "工人", "员工", "行人", "人"] {
        if let Some(prefix) = cleaned.strip_suffix(suffix)
            && prefix.chars().count() >= 2
        {
            cleaned = prefix.to_owned();
            break;
        }
    }
    if cleaned.is_empty() || cleaned.chars().all(is_stop_char) {
        None
    } else {
        Some(cleaned)
    }
}

fn extract_negated_targets(norm_q: &str) -> Vec<String> {
    const NEG_PREFIXES: &[&str] = &[
        "没有佩戴",
        "未佩戴",
        "没有戴",
        "没有穿",
        "未穿着",
        "未穿戴",
        "不佩戴",
        "不穿戴",
        "未戴",
        "没戴",
        "不戴",
        "未穿",
        "没穿",
        "不穿",
        "缺少",
        "没有",
        "未见",
        "未发现",
        "without ",
        "missing ",
        "no ",
        "无",
        "未",
        "没",
        "不",
        "非",
    ];
    let mut targets = Vec::new();
    let mut byte_idx = 0usize;
    while byte_idx < norm_q.len() {
        let rest = &norm_q[byte_idx..];
        let matched = NEG_PREFIXES
            .iter()
            .find(|&&pref| rest.starts_with(pref))
            .copied();
        if let Some(pref) = matched {
            let after = &rest[pref.len()..];
            if let Some(stem) = clean_target_stem(after)
                && !targets.contains(&stem)
            {
                targets.push(stem);
            }
            byte_idx += pref.len();
        } else if let Some(ch) = rest.chars().next() {
            byte_idx += ch.len_utf8();
        } else {
            break;
        }
    }
    targets
}

fn extract_affirmative_wearable_targets(norm_q: &str) -> Vec<String> {
    const POS_VERBS: &[&str] = &[
        "佩戴着",
        "佩戴",
        "戴着",
        "穿着",
        "穿戴着",
        "穿戴",
        "戴",
        "穿",
    ];
    let mut targets = Vec::new();
    let mut byte_idx = 0usize;
    while byte_idx < norm_q.len() {
        let rest = &norm_q[byte_idx..];
        let matched = POS_VERBS
            .iter()
            .find(|&&verb| rest.starts_with(verb))
            .copied();
        if let Some(verb) = matched {
            let prev_window: String = norm_q[..byte_idx]
                .chars()
                .rev()
                .take_while(|&c| !is_clause_delim(c))
                .take(4)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let negated_before = prev_window.contains('未')
                || prev_window.contains('没')
                || prev_window.contains('无')
                || prev_window.contains('不')
                || prev_window.contains('非')
                || prev_window.contains('缺');
            if !negated_before {
                let after = &rest[verb.len()..];
                if let Some(stem) = clean_target_stem(after)
                    && stem.chars().count() >= 2
                    && !targets.contains(&stem)
                {
                    targets.push(stem);
                }
            }
            byte_idx += verb.len();
        } else if let Some(ch) = rest.chars().next() {
            byte_idx += ch.len_utf8();
        } else {
            break;
        }
    }
    targets
}

/// Returns `(has_negated_occurrence, has_affirmative_occurrence)` for `target` inside `norm_text`.
fn analyze_target_polarity(norm_text: &str, target: &str) -> (bool, bool) {
    let mut has_neg = false;
    let mut has_aff = false;
    let mut search_from = 0usize;
    while let Some(rel) = norm_text[search_from..].find(target) {
        let start = search_from + rel;
        let prev_window: String = norm_text[..start]
            .chars()
            .rev()
            .take_while(|&c| !is_clause_delim(c))
            .take(8)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let is_neg = prev_window.contains('未')
            || prev_window.contains('没')
            || prev_window.contains('无')
            || prev_window.contains('不')
            || prev_window.contains('非')
            || prev_window.contains('缺')
            || prev_window.contains("without")
            || prev_window.contains("missing")
            || prev_window.contains("no_")
            || prev_window.ends_with("no ");
        if is_neg {
            has_neg = true;
        } else {
            has_aff = true;
        }
        search_from = start + target.len();
    }
    (has_neg, has_aff)
}

fn extract_search_tokens(norm_s: &str) -> (Vec<String>, Vec<String>) {
    let mut bigrams_and_words: Vec<String> = Vec::new();
    let mut unigrams: Vec<String> = Vec::new();
    let mut ascii_word = String::new();
    let mut prev_cjk: Option<char> = None;

    for c in norm_s.chars().chain([' ']) {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            ascii_word.push(c);
            prev_cjk = None;
            continue;
        }
        if !ascii_word.is_empty() {
            let w = std::mem::take(&mut ascii_word);
            if w.len() >= 2 && !bigrams_and_words.contains(&w) {
                bigrams_and_words.push(w.clone());
            }
            if !unigrams.contains(&w) {
                unigrams.push(w);
            }
        }
        if c.is_alphanumeric() && !is_stop_char(c) {
            if let Some(p) = prev_cjk {
                let bg = format!("{p}{c}");
                if !bigrams_and_words.contains(&bg) {
                    bigrams_and_words.push(bg);
                }
            }
            let ug = c.to_string();
            if !unigrams.contains(&ug) {
                unigrams.push(ug);
            }
            prev_cjk = Some(c);
        } else {
            prev_cjk = None;
        }
    }
    (bigrams_and_words, unigrams)
}

struct LexicalQuery {
    norm: String,
    q_vec: Vec<f32>,
    negated_targets: Vec<String>,
    affirmative_targets: Vec<String>,
    tokens: (Vec<String>, Vec<String>),
}

impl LexicalQuery {
    fn new(query: &str) -> Self {
        let norm = normalize_semantic_text(query);
        let q_vec = omni_kb::local_vector(&norm);
        let negated_targets = extract_negated_targets(&norm);
        let affirmative_targets = extract_affirmative_wearable_targets(&norm);
        let tokens = extract_search_tokens(&norm);
        Self {
            norm,
            q_vec,
            negated_targets,
            affirmative_targets,
            tokens,
        }
    }

    fn polarity_compatible(&self, norm_text: &str) -> bool {
        for target in &self.negated_targets {
            if !analyze_target_polarity(norm_text, target).0 {
                return false;
            }
        }
        for target in &self.affirmative_targets {
            if !analyze_target_polarity(norm_text, target).1 {
                return false;
            }
        }
        true
    }

    fn has_contradiction(&self, norm_text: &str) -> bool {
        for target in &self.negated_targets {
            let (has_neg, has_aff) = analyze_target_polarity(norm_text, target);
            if has_aff && !has_neg {
                return true;
            }
        }
        for target in &self.affirmative_targets {
            let (has_neg, has_aff) = analyze_target_polarity(norm_text, target);
            if has_neg && !has_aff {
                return true;
            }
        }
        false
    }
}

fn compute_lexical_relevance_normalized(
    q: &LexicalQuery,
    _raw_query: &str,
    scene_text: &str,
    full_text: &str,
) -> f64 {
    if q.norm.is_empty() {
        return 0.0;
    }
    let norm_scene = normalize_semantic_text(scene_text);
    let norm_full = normalize_semantic_text(full_text);
    if !q.polarity_compatible(&norm_full) {
        return 0.0;
    }

    let calc_vec_cos = || {
        let s_vec = omni_kb::local_vector(&norm_scene);
        f64::from(omni_kb::cosine_similarity(&q.q_vec, &s_vec)).clamp(0.0, 1.0)
    };

    if norm_scene.contains(&q.norm) {
        return (0.86 + 0.12 * calc_vec_cos()).clamp(0.86, 0.99);
    }
    if norm_full.contains(&q.norm) {
        return (0.78 + 0.14 * calc_vec_cos()).clamp(0.78, 0.94);
    }

    let (bigrams, unigrams) = &q.tokens;
    if !bigrams.is_empty() {
        let hit_full = bigrams
            .iter()
            .filter(|t| norm_full.contains(t.as_str()))
            .count();
        let bigram_cov = hit_full as f64 / bigrams.len() as f64;
        let unigram_cov = if unigrams.is_empty() {
            0.0
        } else {
            unigrams
                .iter()
                .filter(|t| norm_full.contains(t.as_str()))
                .count() as f64
                / unigrams.len() as f64
        };
        // Fast reject before computing 512-dim FNV vector when neither bigram nor unigram
        // coverage can possibly pass the relevance gate.
        if bigram_cov < 0.34 && unigram_cov < 0.75 {
            return 0.0;
        }
        let vec_cos = calc_vec_cos();
        if bigram_cov < 0.34 && vec_cos < 0.28 {
            return 0.0;
        }
        let hit_scene = bigrams
            .iter()
            .filter(|t| norm_scene.contains(t.as_str()))
            .count();
        let scene_bigram_cov = hit_scene as f64 / bigrams.len() as f64;
        let score =
            0.50 * bigram_cov + 0.15 * scene_bigram_cov + 0.20 * unigram_cov + 0.15 * vec_cos;
        if score < 0.38 {
            return 0.0;
        }
        score.clamp(0.0, 0.96)
    } else if !unigrams.is_empty() {
        let hit = unigrams
            .iter()
            .filter(|t| norm_full.contains(t.as_str()))
            .count();
        let unigram_cov = hit as f64 / unigrams.len() as f64;
        if unigram_cov < 1.0 {
            return 0.0;
        }
        (0.62 + 0.28 * calc_vec_cos()).clamp(0.62, 0.90)
    } else {
        0.0
    }
}

fn alert_matches_filters(alert: &Value, body: &SearchAlertsBody) -> bool {
    if let Some(ref sid) = body.stream_id
        && !sid.is_empty()
        && alert["stream_id"].as_str() != Some(sid.as_str())
    {
        return false;
    }
    if let Some(ref tr) = body.triage_result
        && !tr.is_empty()
        && alert["triage_result"].as_str() != Some(tr.as_str())
    {
        return false;
    }
    if let Some(ref st) = body.status
        && !st.is_empty()
        && alert["status"].as_str() != Some(st.as_str())
    {
        return false;
    }
    if let Some(ref tid) = body.tenant_id
        && !tid.is_empty()
        && alert["tenant_id"].as_str() != Some(tid.as_str())
    {
        return false;
    }
    if let Some(ref eid) = body.external_id
        && !eid.is_empty()
        && alert["external_id"].as_str() != Some(eid.as_str())
        && alert["stream_external_id"].as_str() != Some(eid.as_str())
    {
        return false;
    }
    true
}

#[derive(Clone)]
struct RerankDecision {
    matched: bool,
    score: f64,
    reason: Option<String>,
}

/// Bounded TTL cache + per-model failure circuit-breaker for LLM alert reranking.
/// Prevents repeated queries or slow/unreachable local LLMs from stalling every search.
#[derive(Default)]
pub(crate) struct RerankCache {
    entries: HashMap<String, (Instant, HashMap<String, RerankDecision>)>,
    order: std::collections::VecDeque<String>,
    cooldowns: HashMap<String, Instant>,
}

impl RerankCache {
    const MAX_ENTRIES: usize = 256;
    const TTL: Duration = Duration::from_secs(120);
    const COOLDOWN: Duration = Duration::from_secs(45);

    fn is_cooling_down(&mut self, model_id: &str) -> bool {
        if let Some(&until) = self.cooldowns.get(model_id) {
            if Instant::now() < until {
                return true;
            }
            self.cooldowns.remove(model_id);
        }
        false
    }

    fn mark_failed(&mut self, model_id: &str) {
        self.cooldowns
            .insert(model_id.to_owned(), Instant::now() + Self::COOLDOWN);
    }

    fn get(&mut self, key: &str) -> Option<HashMap<String, RerankDecision>> {
        if let Some((stored_at, val)) = self.entries.get(key) {
            if stored_at.elapsed() <= Self::TTL {
                return Some(val.clone());
            }
            self.entries.remove(key);
        }
        None
    }

    fn insert(&mut self, key: String, val: HashMap<String, RerankDecision>) {
        if let std::collections::hash_map::Entry::Occupied(mut e) =
            self.entries.entry(key.clone())
        {
            e.insert((Instant::now(), val));
            return;
        }
        while self.order.len() >= Self::MAX_ENTRIES {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            } else {
                break;
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, (Instant::now(), val));
    }
}

fn parse_rerank_json(text: &str) -> Option<HashMap<String, RerankDecision>> {
    let trimmed = text.trim();
    let candidate = if let Some(end_think) = trimmed.rfind("</think>") {
        let after = trimmed[end_think + "</think>".len()..].trim();
        if !after.is_empty() { after } else { trimmed }
    } else {
        trimmed
    };

    let parse_obj = |v: &Value| -> Option<HashMap<String, RerankDecision>> {
        let arr = v.get("results")?.as_array()?;
        let mut map = HashMap::new();
        for item in arr {
            let Some(id) = item.get("id").and_then(Value::as_str).map(str::trim) else {
                continue;
            };
            if id.is_empty() {
                continue;
            }
            let matched = item
                .get("match")
                .and_then(|m| {
                    m.as_bool()
                        .or_else(|| m.as_i64().map(|n| n != 0))
                        .or_else(|| {
                            m.as_str()
                                .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
                                    "true" | "1" | "yes" => Some(true),
                                    "false" | "0" | "no" => Some(false),
                                    _ => None,
                                })
                        })
                })
                .unwrap_or(false);
            let score = item
                .get("score")
                .and_then(|s| s.as_f64().or_else(|| s.as_str()?.parse::<f64>().ok()))
                .unwrap_or(if matched { 0.7 } else { 0.0 })
                .clamp(0.0, 1.0);
            let reason = item
                .get("reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            map.insert(
                id.to_owned(),
                RerankDecision {
                    matched,
                    score,
                    reason,
                },
            );
        }
        Some(map)
    };

    if let Ok(v) = serde_json::from_str::<Value>(candidate)
        && let Some(m) = parse_obj(&v)
    {
        return Some(m);
    }

    let bytes = candidate.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'{' {
            let mut de = serde_json::Deserializer::from_str(&candidate[idx..]).into_iter::<Value>();
            if let Some(Ok(v)) = de.next()
                && let Some(m) = parse_obj(&v)
            {
                return Some(m);
            }
        }
    }
    None
}

impl App {
    fn pick_semantic_rerank_model(&self) -> Option<String> {
        let models = self.db.list("models").ok()?;
        let mut fallback_vlm: Option<String> = None;
        for m in models {
            if self.ensure_model_enabled(&m).is_err() {
                continue;
            }
            let engine = m["engine"].as_str().unwrap_or("");
            if matches!(engine, "mock" | "local_vision") {
                continue;
            }
            if self.worker_for(&m).is_err() {
                continue;
            }
            let mtype = m["type"].as_str().unwrap_or("");
            let Some(mid) = m["id"].as_str().filter(|s| !s.is_empty()) else {
                continue;
            };
            if mtype == "llm" {
                return Some(mid.to_owned());
            }
            if mtype == "vlm" && fallback_vlm.is_none() {
                fallback_vlm = Some(mid.to_owned());
            }
        }
        fallback_vlm
    }

    async fn llm_rerank_alerts(
        &self,
        model_id: &str,
        query: &str,
        candidates: &[(String, String)],
    ) -> Option<HashMap<String, RerankDecision>> {
        if candidates.is_empty() {
            return Some(HashMap::new());
        }
        let mut cache_key = format!("{model_id}\0{query}");
        for (aid, summary) in candidates {
            cache_key.push('\0');
            cache_key.push_str(aid);
            cache_key.push(':');
            cache_key.push_str(&summary.len().to_string());
        }
        if let Ok(mut guard) = self.rerank_cache.lock() {
            if let Some(hit) = guard.get(&cache_key) {
                return Some(hit);
            }
            if guard.is_cooling_down(model_id) {
                tracing::debug!(
                    model = %model_id,
                    "skipping alert LLM rerank during slow/error cooldown"
                );
                return None;
            }
        }
        let mut list_text = String::new();
        for (aid, summary) in candidates {
            let compact: String = summary.chars().take(160).collect();
            list_text.push_str(&format!("- id={aid} | {compact}\n"));
        }
        let prompt = format!(
            "你是工业视觉安防告警的语义检索裁判。根据查询「{query}」，从候选告警中选出真正符合的条目。\n\
            规则：\n\
            1. 严格区分肯定与否定语义（如搜「未戴安全帽」时，「佩戴安全帽」完全相反，不得命中）。\n\
            2. 理解同义词和口语表达（未带=未戴/没戴/无，头盔=安全帽，反光背心=反光衣，着火=明火/火焰，走动=移动）。\n\
            3. 仅返回真正匹配且 score>=0.45 的条目（不匹配的条目不要输出，无匹配时返回 {{\"results\":[]}}）。\n\
            4. 只输出严格 JSON：{{\"results\":[{{\"id\":\"告警id\",\"match\":true,\"score\":0.92,\"reason\":\"12字内理由\"}}]}}\n\n\
            候选告警：\n{list_text}"
        );
        let payload = json!({
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 384,
            "temperature": 0.0,
            "stream": false,
            "reasoning_effort": "none",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "alert_semantic_rerank",
                    "strict": false,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "results": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": { "type": "string" },
                                        "match": { "type": "boolean" },
                                        "score": { "type": "number" },
                                        "reason": { "type": "string" }
                                    },
                                    "required": ["id", "match", "score"]
                                }
                            }
                        },
                        "required": ["results"]
                    }
                }
            }
        });

        let resp = match tokio::time::timeout(
            std::time::Duration::from_millis(4500),
            self.chat(payload),
        )
        .await
        {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                if let Ok(mut guard) = self.rerank_cache.lock() {
                    guard.mark_failed(model_id);
                }
                tracing::debug!(model = %model_id, error = %e, "alert semantic LLM rerank failed, falling back to lexical");
                return None;
            }
            Err(_) => {
                if let Ok(mut guard) = self.rerank_cache.lock() {
                    guard.mark_failed(model_id);
                }
                tracing::warn!(model = %model_id, "alert semantic LLM rerank timed out, falling back to lexical");
                return None;
            }
        };
        let parsed: omni_core::UnifiedChatResponse = match tokio::time::timeout(
            std::time::Duration::from_millis(2000),
            resp.json(),
        )
        .await
        {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                if let Ok(mut guard) = self.rerank_cache.lock() {
                    guard.mark_failed(model_id);
                }
                tracing::debug!(model = %model_id, error = %e, "alert semantic rerank response decode failed");
                return None;
            }
            Err(_) => {
                if let Ok(mut guard) = self.rerank_cache.lock() {
                    guard.mark_failed(model_id);
                }
                tracing::warn!(model = %model_id, "alert semantic rerank response read timed out");
                return None;
            }
        };
        let decisions = parse_rerank_json(&parsed.text)?;
        if let Ok(mut guard) = self.rerank_cache.lock() {
            guard.insert(cache_key, decisions.clone());
        }
        Some(decisions)
    }
}

pub async fn search_alerts(State(app): State<App>, Json(body): Json<SearchAlertsBody>) -> Api {
    let query = body.query.trim().to_owned();
    if query.is_empty() {
        return Err(Error(StatusCode::BAD_REQUEST, "query is required".into()));
    }
    let top_k = body.top_k.unwrap_or(24).clamp(1, 100);
    let norm_query = normalize_semantic_text(&query);
    let q_vec = omni_kb::local_vector(&norm_query);
    let db = app.db.clone();
    let q_clone = norm_query.clone();

    // Stage 1a: Hybrid FTS + vector recall from ALERTS_KB_ID
    let kb_hits = tokio::task::spawn_blocking(move || {
        SqliteHybridVectorStore(db).search(ALERTS_KB_ID, &q_clone, &q_vec, 100)
    })
    .await
    .map_err(|e| anyhow::anyhow!("alert search task failed: {e}"))??;

    // Stage 1b: Load filtered alerts so structured filters never lose matches to premature KB truncation
    // and newly created/unindexed alerts or pure semantic paraphrases are still covered.
    // Run the SQLite scan + lexical scoring on the blocking pool so the async runtime stays responsive.
    let db = app.db.clone();
    let query_for_blocking = query.clone();
    let kb_hits_for_blocking = kb_hits;
    let body_for_blocking = body.clone();
    let (alert_by_id, filtered_order, lexical_scores, kb_candidate_ids) =
        tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            let mut filter_predicates: Vec<JsonFilter<'_>> = Vec::new();
            if let Some(sid) = body_for_blocking.stream_id.as_deref().filter(|s| !s.is_empty()) {
                filter_predicates.push(JsonFilter::Eq {
                    field: "stream_id",
                    value: sid,
                });
            }
            if let Some(tr) = body_for_blocking.triage_result.as_deref().filter(|s| !s.is_empty()) {
                filter_predicates.push(JsonFilter::Eq {
                    field: "triage_result",
                    value: tr,
                });
            }
            if let Some(st) = body_for_blocking.status.as_deref().filter(|s| !s.is_empty()) {
                filter_predicates.push(JsonFilter::Eq {
                    field: "status",
                    value: st,
                });
            }
            if let Some(tid) = body_for_blocking.tenant_id.as_deref().filter(|s| !s.is_empty()) {
                filter_predicates.push(JsonFilter::Eq {
                    field: "tenant_id",
                    value: tid,
                });
            }
            let ext_pairs: Option<[(&str, &str); 2]> = body_for_blocking
                .external_id
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|eid| [("external_id", eid), ("stream_external_id", eid)]);
            if let Some(ref pairs) = ext_pairs {
                filter_predicates.push(JsonFilter::OrEq { pairs });
            }
            let all_alerts = if filter_predicates.is_empty() {
                db.list_limit("alerts", 5000)?
            } else {
                db.query_list("alerts", &filter_predicates, 5000)?
            };
            let mut alert_by_id: HashMap<String, Value> = HashMap::new();
            let mut filtered_order: Vec<String> = Vec::new();
            for a in all_alerts {
                if let Some(aid) = a["id"].as_str().map(str::to_owned)
                    && alert_matches_filters(&a, &body_for_blocking)
                {
                    filtered_order.push(aid.clone());
                    alert_by_id.insert(aid, a);
                }
            }

            // Lazily prune ghost alert entries in ALERTS_KB_ID whose records no longer exist.
            // Batch existence check into one SQL query instead of N per-hit DB lookups.
            let kb_hit_ids: Vec<String> = kb_hits_for_blocking
                .iter()
                .filter_map(|hit| hit["document"].as_str().map(str::to_owned))
                .filter(|aid| !alert_by_id.contains_key(aid))
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            let mut stale_ids: Vec<String> = Vec::new();
            if !kb_hit_ids.is_empty() {
                let existing: HashSet<String> = db.existing_ids("alerts", &kb_hit_ids)?;
                for aid in kb_hit_ids {
                    if !existing.contains(&aid) {
                        stale_ids.push(aid);
                    }
                }
            }
            let mut kb_candidate_ids: Vec<String> = Vec::new();
            let mut seen_ids: HashSet<String> = HashSet::new();
            for hit in &kb_hits_for_blocking {
                let Some(aid) = hit["document"].as_str() else {
                    continue;
                };
                if alert_by_id.contains_key(aid) && seen_ids.insert(aid.to_owned()) {
                    kb_candidate_ids.push(aid.to_owned());
                }
            }
            if !stale_ids.is_empty() {
                let store = SqliteHybridVectorStore(db.clone());
                for stale in stale_ids {
                    let _ = store.delete_document(ALERTS_KB_ID, &stale);
                }
            }

            // Compute deterministic negation-aware lexical relevance across all filtered alerts.
            // Precompute query-side analysis once instead of per candidate alert.
            let lex_query = LexicalQuery::new(&query_for_blocking);
            let mut lexical_scores: HashMap<String, (f64, String, String)> = HashMap::new();
            for aid in &filtered_order {
                if let Some(alert) = alert_by_id.get(aid) {
                    let scene = build_alert_scene_text(alert);
                    let full = build_alert_search_text(alert);
                    let score =
                        compute_lexical_relevance_normalized(&lex_query, &query_for_blocking, &scene, &full);
                    lexical_scores.insert(aid.clone(), (score, scene, full));
                }
            }
            Ok((alert_by_id, filtered_order, lexical_scores, kb_candidate_ids))
        })
        .await
        .map_err(|e| anyhow::anyhow!("alert search scan task failed: {e}"))??;
    let mut alert_by_id = alert_by_id;
    let lex_query = LexicalQuery::new(&query);

    // Stage 2: Optional LLM semantic rerank + polarity verification when a real LLM is available
    let rerank_model = app.pick_semantic_rerank_model();
    let mut final_scored: Vec<(String, f64, Option<String>)> = Vec::new();
    let mut search_mode = "lexical_hybrid";
    let mut used_model: Option<String> = None;

    if let Some(ref model_id) = rerank_model
        && !filtered_order.is_empty()
    {
        // Cap LLM rerank candidates at 12 and skip alerts with explicit polarity contradiction
        // before calling the model, slashing prompt & output token latency.
        const MAX_RERANK_CANDIDATES: usize = 12;
        let mut rerank_ids: Vec<String> = Vec::new();
        let mut added: HashSet<String> = HashSet::new();

        let mut lex_ranked: Vec<(&String, f64)> = lexical_scores
            .iter()
            .filter(|(_, (sc, _, _))| *sc > 0.0)
            .map(|(id, (sc, _, _))| (id, *sc))
            .collect();
        lex_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (aid, _) in lex_ranked.into_iter().take(MAX_RERANK_CANDIDATES) {
            if added.insert(aid.clone()) {
                rerank_ids.push(aid.clone());
            }
        }
        for aid in &kb_candidate_ids {
            if rerank_ids.len() >= MAX_RERANK_CANDIDATES {
                break;
            }
            if added.insert(aid.clone()) {
                rerank_ids.push(aid.clone());
            }
        }
        for aid in &filtered_order {
            if rerank_ids.len() >= MAX_RERANK_CANDIDATES {
                break;
            }
            if added.insert(aid.clone()) {
                rerank_ids.push(aid.clone());
            }
        }

        let candidates: Vec<(String, String)> = rerank_ids
            .iter()
            .filter_map(|aid| {
                let (_, scene, full) = lexical_scores.get(aid)?;
                let norm_full = normalize_semantic_text(full);
                if lex_query.has_contradiction(&norm_full) {
                    return None;
                }
                Some((aid.clone(), scene.clone()))
            })
            .collect();

        if let Some(decisions) = app.llm_rerank_alerts(model_id, &query, &candidates).await {
            search_mode = "llm_rerank";
            used_model = Some(model_id.clone());
            for (aid, dec) in decisions {
                if !dec.matched || dec.score < 0.45 {
                    continue;
                }
                if let Some((_, _, full)) = lexical_scores.get(&aid) {
                    let norm_full = normalize_semantic_text(full);
                    if lex_query.has_contradiction(&norm_full) {
                        continue;
                    }
                    final_scored.push((aid, dec.score, dec.reason));
                }
            }
        }
    }

    if search_mode != "llm_rerank" {
        for (aid, (sc, _, _)) in &lexical_scores {
            if *sc >= 0.38 {
                final_scored.push((aid.clone(), *sc, None));
            }
        }
    }

    final_scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| {
            let ca = alert_by_id
                .get(&a.0)
                .and_then(|v| v["created"].as_u64())
                .unwrap_or(0);
            let cb = alert_by_id
                .get(&b.0)
                .and_then(|v| v["created"].as_u64())
                .unwrap_or(0);
            cb.cmp(&ca)
        })
    });

    let mut results: Vec<Value> = Vec::new();
    for (aid, score, reason) in final_scored.into_iter().take(top_k) {
        let Some(mut alert) = alert_by_id.remove(&aid) else {
            continue;
        };
        app.enrich_alert_evidence(&mut alert, None);
        let rounded_score = (score * 1000.0).round() / 1000.0;
        alert["search_score"] = json!(rounded_score);
        if let Some(r) = reason {
            alert["search_reason"] = json!(r);
        }
        if let Some((_, scene, _)) = lexical_scores.get(&aid) {
            alert["matched_snippet"] = json!(scene);
        }
        results.push(alert);
    }

    Ok(Json(json!({
        "query": query,
        "search_mode": search_mode,
        "rerank_model": used_model,
        "total": results.len(),
        "items": results,
    })))
}
