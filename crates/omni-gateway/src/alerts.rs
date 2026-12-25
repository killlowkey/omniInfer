use super::*;
use axum::extract::Query;
use omni_kb::{SqliteHybridVectorStore, VectorStore};
use std::collections::{BTreeMap, HashMap};

pub const ALERTS_KB_ID: &str = "__alerts__";

fn extract_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn build_alert_search_text(alert: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(s) = extract_str(alert, "stream_name") {
        parts.push(format!("点位:{s}"));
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
    if let Some(s) = extract_str(alert, "analysis_mode") {
        parts.push(match s {
            "small_only" => "模式:只小模型 small_only".to_owned(),
            "hybrid" => "模式:大小模型协同 hybrid".to_owned(),
            "large_only" => "模式:只大模型 large_only".to_owned(),
            _ => format!("模式:{s}"),
        });
    }
    if let Some(s) = extract_str(alert, "trigger_route") {
        parts.push(format!("路由:{s}"));
    }
    if let Some(plugins) = alert["active_plugins"].as_array() {
        let pnames: Vec<&str> = plugins.iter().filter_map(Value::as_str).collect();
        if !pnames.is_empty() {
            parts.push(format!("插件:{}", pnames.join(" ")));
        }
    }
    if let Some(s) = extract_str(alert, "triage_result") {
        parts.push(match s {
            "confirmed" => "大模型确认 真警 confirmed".to_owned(),
            "filtered" => "大模型拦截 误报过滤 filtered".to_owned(),
            "direct_confirmed" => "高置信直出 真警 direct_confirmed".to_owned(),
            _ => s.to_owned(),
        });
    }
    if let Some(s) = extract_str(alert, "risk_level") {
        parts.push(format!("风险:{s}"));
    }
    if let Some(dets) = alert["small_model"]["detections"].as_array() {
        let mut labels: Vec<String> = Vec::new();
        for d in dets {
            if let Some(lbl) = extract_str(d, "label")
                && !labels.iter().any(|x| x == lbl)
            {
                labels.push(lbl.to_owned());
            }
        }
        if !labels.is_empty() {
            parts.push(format!("目标:{}", labels.join(" ")));
        }
    }
    if let Some(s) = extract_str(&alert["vlm_review"], "description") {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(&alert["vlm_review"], "reason") {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(alert, "answer") {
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

impl App {
    pub fn index_alert_record(&self, alert: &Value) -> anyhow::Result<()> {
        let alert_id = field(alert, "id")?;
        let text = build_alert_search_text(alert);
        let title = extract_str(alert, "stream_name")
            .or_else(|| extract_str(alert, "pipeline_id"))
            .unwrap_or("告警事件");
        let vec = omni_kb::local_vector(&text);
        let store = SqliteHybridVectorStore(self.db.clone());
        let _ = store.delete_document(ALERTS_KB_ID, alert_id);
        store.add(ALERTS_KB_ID, alert_id, title, &[text], &[vec])?;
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
            .or_else(|| {
                stream_row
                    .as_ref()
                    .and_then(|s| extract_str(s, "engine"))
            })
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
    let alerts: Vec<Value> = app
        .db
        .list_limit("alerts", 5000)?
        .into_iter()
        .filter(|a| tenant_id.is_none_or(|t| a["tenant_id"].as_str() == Some(t)))
        .collect();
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

    for a in &alerts {
        screened += 1;
        let tr = a["triage_result"].as_str().unwrap_or("");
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
        match a["status"].as_str().unwrap_or("") {
            "pending" => pending += 1,
            "confirmed" => human_confirmed += 1,
            "false_positive" => human_fp += 1,
            "ignored" => human_ignored += 1,
            _ => {}
        }
        if let Some(vlm) = a["vlm_review"].as_object() {
            total_vlm_latency += vlm.get("latency_ms").and_then(Value::as_u64).unwrap_or(0);
            total_vlm_tokens += vlm.get("input_tokens").and_then(Value::as_u64).unwrap_or(0)
                + vlm
                    .get("output_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
        }
        if let Some(sname) = a["stream_name"]
            .as_str()
            .or_else(|| a["stream_id"].as_str())
            && !sname.is_empty()
        {
            *by_stream.entry(sname.to_owned()).or_default() += 1;
        }
        let risk = a["risk_level"].as_str().unwrap_or("medium");
        *by_risk.entry(risk.to_owned()).or_default() += 1;
    }

    let fp_reduction_rate = if vlm_reviewed > 0 {
        ((vlm_filtered as f64 / vlm_reviewed as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let avg_vlm_latency_ms = total_vlm_latency.checked_div(vlm_reviewed).unwrap_or(0);

    let sample_count = app.db.count_kind("feedback_samples").unwrap_or(0);
    let memory_count = app.db.count_kind("negative_memories").unwrap_or(0);

    Ok(Json(json!({
        "screened": screened.max(metrics["alerts_screened"].as_u64().unwrap_or(0)),
        "vlm_reviewed": vlm_reviewed.max(metrics["alerts_vlm_reviewed"].as_u64().unwrap_or(0)),
        "vlm_filtered": vlm_filtered.max(metrics["alerts_vlm_filtered"].as_u64().unwrap_or(0)),
        "confirmed": confirmed.max(metrics["alerts_confirmed"].as_u64().unwrap_or(0)),
        "direct_confirmed": direct_confirmed.max(metrics["alerts_direct_confirmed"].as_u64().unwrap_or(0)),
        "rule_filtered": rule_filtered,
        "false_positive_reduction_rate": fp_reduction_rate,
        "avg_vlm_latency_ms": avg_vlm_latency_ms,
        "vlm_tokens_total": total_vlm_tokens.max(metrics["vlm_tokens_total"].as_u64().unwrap_or(0)),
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

#[derive(Deserialize)]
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

pub async fn search_alerts(State(app): State<App>, Json(body): Json<SearchAlertsBody>) -> Api {
    let query = body.query.trim().to_owned();
    if query.is_empty() {
        return Err(Error(StatusCode::BAD_REQUEST, "query is required".into()));
    }
    let top_k = body.top_k.unwrap_or(24).clamp(1, 100);
    let q_vec = omni_kb::local_vector(&query);
    let db = app.db.clone();
    let q_clone = query.clone();
    let fetch_k = (top_k * 3).min(200);

    let hits = tokio::task::spawn_blocking(move || {
        SqliteHybridVectorStore(db).search(ALERTS_KB_ID, &q_clone, &q_vec, fetch_k)
    })
    .await
    .map_err(|e| anyhow::anyhow!("alert search task failed: {e}"))??;

    let mut results: Vec<Value> = Vec::new();
    for hit in hits {
        let Some(alert_id) = hit["document"].as_str() else {
            continue;
        };
        let Ok(mut alert) = app.db.get("alerts", alert_id) else {
            continue;
        };
        if let Some(ref sid) = body.stream_id
            && !sid.is_empty()
            && alert["stream_id"].as_str() != Some(sid.as_str())
        {
            continue;
        }
        if let Some(ref tr) = body.triage_result
            && !tr.is_empty()
            && alert["triage_result"].as_str() != Some(tr.as_str())
        {
            continue;
        }
        if let Some(ref st) = body.status
            && !st.is_empty()
            && alert["status"].as_str() != Some(st.as_str())
        {
            continue;
        }
        if let Some(ref tid) = body.tenant_id
            && !tid.is_empty()
            && alert["tenant_id"].as_str() != Some(tid.as_str())
        {
            continue;
        }
        if let Some(ref eid) = body.external_id
            && !eid.is_empty()
            && alert["external_id"].as_str() != Some(eid.as_str())
            && alert["stream_external_id"].as_str() != Some(eid.as_str())
        {
            continue;
        }
        app.enrich_alert_evidence(&mut alert, None);
        alert["search_score"] = hit["score"].clone();
        alert["matched_snippet"] = hit["content"].clone();
        results.push(alert);
        if results.len() >= top_k {
            break;
        }
    }

    Ok(Json(json!({
        "query": query,
        "total": results.len(),
        "items": results,
    })))
}
