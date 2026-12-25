use super::*;
use axum::body::Body;
use axum::extract::Query;
use axum::http::header;
use std::collections::{BTreeSet, HashMap};

impl App {
    pub fn upsert_feedback_sample(
        &self,
        alert: &Value,
        verdict: &str,
        source: &str,
        corrected_label: Option<&str>,
        note: Option<&str>,
    ) -> anyhow::Result<Value> {
        let alert_id = field(alert, "id")?;
        let sample_id = format!("smp_{alert_id}");
        let sample = json!({
            "id": sample_id,
            "alert_id": alert_id,
            "stream_id": alert["stream_id"],
            "stream_name": alert["stream_name"],
            "pipeline_id": alert["pipeline_id"],
            "algorithm_id": alert["small_model"]["algorithm_id"],
            "verdict": verdict,
            "source": source,
            "corrected_label": corrected_label,
            "note": note,
            "score": alert["small_model"]["score"],
            "detections": alert["small_model"]["detections"],
            "frame_width": alert["small_model"]["frame_width"],
            "frame_height": alert["small_model"]["frame_height"],
            "vlm_description": alert["vlm_review"]["description"],
            "vlm_reason": alert["vlm_review"]["reason"],
            "evidence": alert["evidence"],
            "created": now(),
        });
        self.db.put("feedback_samples", &sample)?;
        Ok(sample)
    }

    pub fn record_negative_memory_from_alert(
        &self,
        alert: &Value,
        note: Option<&str>,
    ) -> anyhow::Result<Option<Value>> {
        let rule_text = note
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                let desc = alert["vlm_review"]["description"]
                    .as_str()
                    .unwrap_or("")
                    .trim();
                let labels: Vec<&str> = alert["small_model"]["detections"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|d| d["label"].as_str())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                if !desc.is_empty() {
                    Some(format!(
                        "历史误报场景（人工确认为误报，应判为正常）：{desc}"
                    ))
                } else if !labels.is_empty() {
                    Some(format!(
                        "历史误报场景（人工确认误检目标 {}，需谨慎核验环境干扰）",
                        labels.join("/")
                    ))
                } else {
                    None
                }
            });

        let Some(rule) = rule_text else {
            return Ok(None);
        };

        let alert_id = alert["id"].as_str().unwrap_or("");
        let mem_id = format!("mem_{}", id());
        let memory = json!({
            "id": mem_id,
            "stream_id": alert["stream_id"],
            "stream_name": alert["stream_name"],
            "algorithm_id": alert["small_model"]["algorithm_id"],
            "alert_id": alert_id,
            "rule": rule,
            "enabled": true,
            "created": now(),
        });
        self.db.put("negative_memories", &memory)?;
        Ok(Some(memory))
    }

    /// Collects up to 6 active negative-memory hints matching this stream/algorithm (or global)
    /// to inject into VLM prompts for immediate false-positive suppression.
    pub fn negative_memories_for(
        &self,
        stream_id: Option<&str>,
        algorithm_id: Option<&str>,
    ) -> Vec<String> {
        let Ok(rows) = self.db.list_limit("negative_memories", 200) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for row in rows {
            if row["enabled"] == false {
                continue;
            }
            let r_stream = row["stream_id"].as_str().filter(|s| !s.is_empty());
            let r_algo = row["algorithm_id"].as_str().filter(|s| !s.is_empty());
            let stream_match = r_stream.is_none() || r_stream == stream_id;
            let algo_match = r_algo.is_none() || r_algo == algorithm_id;
            if stream_match
                && algo_match
                && let Some(rule) = row["rule"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                && !out.iter().any(|x| x == rule)
            {
                out.push(rule.to_owned());
                if out.len() >= 6 {
                    break;
                }
            }
        }
        out
    }
}

pub async fn list_samples(State(app): State<App>, Query(q): Query<HashMap<String, String>>) -> Api {
    let verdict = q.get("verdict").map(|s| s.trim()).filter(|s| !s.is_empty());
    let source = q.get("source").map(|s| s.trim()).filter(|s| !s.is_empty());
    let stream_id = q
        .get("stream_id")
        .map(|s| s.trim())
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

    let all = app.db.list_limit("feedback_samples", 2000)?;
    let filtered: Vec<Value> = all
        .into_iter()
        .filter(|s| {
            if let Some(v) = verdict
                && s["verdict"].as_str() != Some(v)
            {
                return false;
            }
            if let Some(src) = source
                && s["source"].as_str() != Some(src)
            {
                return false;
            }
            if let Some(sid) = stream_id
                && s["stream_id"].as_str() != Some(sid)
            {
                return false;
            }
            true
        })
        .collect();

    let total = filtered.len();
    let offset = (page - 1).saturating_mul(page_size);
    let items: Vec<Value> = filtered.into_iter().skip(offset).take(page_size).collect();
    Ok(Json(json!({
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
    })))
}

pub async fn delete_sample(State(app): State<App>, Path(sample_id): Path<String>) -> Api {
    let deleted = app.db.delete("feedback_samples", &sample_id)?;
    Ok(Json(json!({"ok": true, "deleted": deleted})))
}

pub async fn list_memories(State(app): State<App>) -> Api {
    let items = app.db.list_limit("negative_memories", 200)?;
    Ok(Json(json!({"items": items, "total": items.len()})))
}

#[derive(Deserialize)]
pub struct MemoryBody {
    #[serde(default)]
    pub id: Option<String>,
    pub rule: String,
    #[serde(default)]
    pub stream_id: Option<String>,
    #[serde(default)]
    pub algorithm_id: Option<String>,
    #[serde(default)]
    pub enabled: Option<bool>,
}

pub async fn upsert_memory(State(app): State<App>, Json(body): Json<MemoryBody>) -> Api {
    let rule = body.rule.trim();
    if rule.is_empty() || rule.len() > 500 {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "rule must be 1..500 chars".into(),
        ));
    }
    let mem_id = body
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("mem_{}", id()));
    let stream_name = body
        .stream_id
        .as_deref()
        .and_then(|sid| app.db.get("streams", sid).ok())
        .and_then(|s| s["name"].as_str().map(str::to_owned));
    let item = json!({
        "id": mem_id,
        "rule": rule,
        "stream_id": body.stream_id,
        "stream_name": stream_name,
        "algorithm_id": body.algorithm_id,
        "enabled": body.enabled.unwrap_or(true),
        "created": now(),
    });
    app.db.put("negative_memories", &item)?;
    Ok(Json(item))
}

pub async fn delete_memory(State(app): State<App>, Path(mem_id): Path<String>) -> Api {
    let deleted = app.db.delete("negative_memories", &mem_id)?;
    Ok(Json(json!({"ok": true, "deleted": deleted})))
}

/// Exports feedback samples as a standard ZIP archive in YOLO, COCO, or VLM SFT JSONL format.
pub async fn export_dataset(
    State(app): State<App>,
    Query(q): Query<HashMap<String, String>>,
) -> Result<Response, Error> {
    let format = q.get("format").map(String::as_str).unwrap_or("yolo");
    if !matches!(format, "yolo" | "coco" | "vlm_jsonl") {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "format must be yolo, coco, or vlm_jsonl".into(),
        ));
    }
    let verdict_filter = q.get("verdict").map(|s| s.trim()).filter(|s| !s.is_empty());
    let samples: Vec<Value> = app
        .db
        .list_limit("feedback_samples", 2000)?
        .into_iter()
        .filter(|s| verdict_filter.is_none() || s["verdict"].as_str() == verdict_filter)
        .collect();

    let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
    let mut class_set: BTreeSet<String> = BTreeSet::new();
    for s in &samples {
        if let Some(c) = s["corrected_label"]
            .as_str()
            .map(str::trim)
            .filter(|x| !x.is_empty())
        {
            class_set.insert(c.to_owned());
        }
        if let Some(dets) = s["detections"].as_array() {
            for d in dets {
                if let Some(lbl) = d["label"].as_str().map(str::trim).filter(|x| !x.is_empty()) {
                    class_set.insert(lbl.to_owned());
                }
            }
        }
    }
    let classes: Vec<String> = class_set.into_iter().collect();
    let class_idx: HashMap<&str, usize> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i))
        .collect();

    let mut coco_images: Vec<Value> = Vec::new();
    let mut coco_annotations: Vec<Value> = Vec::new();
    let mut coco_ann_id = 1usize;
    let mut vlm_lines: Vec<String> = Vec::new();

    for (idx, s) in samples.iter().enumerate() {
        let alert_id = s["alert_id"].as_str().unwrap_or("");
        let img_name = format!("{alert_id}.jpg");
        let img_bytes = app
            .artifacts
            .read_evidence_bytes(alert_id, "full.jpg")
            .or_else(|_| app.artifacts.read_evidence_bytes(alert_id, "annotated.jpg"))
            .ok();
        let has_img = img_bytes.is_some();
        if let Some(bytes) = img_bytes {
            entries.push((format!("images/{img_name}"), bytes));
        }

        let fw = s["frame_width"].as_f64().unwrap_or(640.0).max(1.0);
        let fh = s["frame_height"].as_f64().unwrap_or(480.0).max(1.0);
        let verdict = s["verdict"].as_str().unwrap_or("false_positive");
        let corrected = s["corrected_label"]
            .as_str()
            .map(str::trim)
            .filter(|x| !x.is_empty());
        let dets = s["detections"].as_array();

        match format {
            "yolo" => {
                // False positive samples emit empty label files (standard YOLO background / hard negative)
                let mut lines: Vec<String> = Vec::new();
                if verdict == "confirmed"
                    && let Some(arr) = dets
                {
                    for d in arr {
                        let lbl = corrected.or_else(|| d["label"].as_str()).unwrap_or("");
                        let Some(&cid) = class_idx.get(lbl) else {
                            continue;
                        };
                        if let Some(b) = d["box"].as_array()
                            && b.len() == 4
                        {
                            let x1 = b[0].as_f64().unwrap_or(0.0);
                            let y1 = b[1].as_f64().unwrap_or(0.0);
                            let x2 = b[2].as_f64().unwrap_or(0.0);
                            let y2 = b[3].as_f64().unwrap_or(0.0);
                            let cx = ((x1 + x2) * 0.5 / fw).clamp(0.0, 1.0);
                            let cy = ((y1 + y2) * 0.5 / fh).clamp(0.0, 1.0);
                            let bw = ((x2 - x1).abs() / fw).clamp(0.0, 1.0);
                            let bh = ((y2 - y1).abs() / fh).clamp(0.0, 1.0);
                            lines.push(format!("{cid} {cx:.6} {cy:.6} {bw:.6} {bh:.6}"));
                        }
                    }
                }
                entries.push((
                    format!("labels/{alert_id}.txt"),
                    lines.join("\n").into_bytes(),
                ));
            }
            "coco" => {
                let image_id = idx + 1;
                coco_images.push(json!({
                    "id": image_id,
                    "file_name": format!("images/{img_name}"),
                    "width": fw as u64,
                    "height": fh as u64,
                    "verdict": verdict,
                    "has_image": has_img,
                }));
                if verdict == "confirmed"
                    && let Some(arr) = dets
                {
                    for d in arr {
                        let lbl = corrected.or_else(|| d["label"].as_str()).unwrap_or("");
                        let Some(&cid) = class_idx.get(lbl) else {
                            continue;
                        };
                        if let Some(b) = d["box"].as_array()
                            && b.len() == 4
                        {
                            let x1 = b[0].as_f64().unwrap_or(0.0);
                            let y1 = b[1].as_f64().unwrap_or(0.0);
                            let x2 = b[2].as_f64().unwrap_or(0.0);
                            let y2 = b[3].as_f64().unwrap_or(0.0);
                            let w = (x2 - x1).abs();
                            let h = (y2 - y1).abs();
                            coco_annotations.push(json!({
                                "id": coco_ann_id,
                                "image_id": image_id,
                                "category_id": cid + 1,
                                "bbox": [x1, y1, w, h],
                                "area": w * h,
                                "iscrowd": 0,
                            }));
                            coco_ann_id += 1;
                        }
                    }
                }
            }
            "vlm_jsonl" => {
                let is_confirmed = verdict == "confirmed";
                let desc = s["note"]
                    .as_str()
                    .filter(|x| !x.trim().is_empty())
                    .or_else(|| {
                        s["vlm_description"]
                            .as_str()
                            .filter(|x| !x.trim().is_empty())
                    })
                    .unwrap_or(if is_confirmed {
                        "确认为真实异常事件"
                    } else {
                        "确认为误报干扰，无实际风险"
                    });
                let row = json!({
                    "id": s["id"],
                    "image": format!("images/{img_name}"),
                    "messages": [
                        {
                            "role": "user",
                            "content": format!("请复核监控画面异常并返回JSON：检测到 {:?}", s["detections"])
                        },
                        {
                            "role": "assistant",
                            "content": json!({"confirmed": is_confirmed, "description": desc}).to_string()
                        }
                    ]
                });
                vlm_lines.push(row.to_string());
            }
            _ => {}
        }
    }

    match format {
        "yolo" => {
            entries.push(("classes.txt".into(), classes.join("\n").into_bytes()));
            let yaml = format!(
                "path: .\ntrain: images\nval: images\nnames:\n{}\n",
                classes
                    .iter()
                    .enumerate()
                    .map(|(i, c)| format!("  {i}: {c}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            entries.push(("dataset.yaml".into(), yaml.into_bytes()));
        }
        "coco" => {
            let categories: Vec<Value> = classes
                .iter()
                .enumerate()
                .map(|(i, c)| json!({"id": i + 1, "name": c}))
                .collect();
            let doc = json!({
                "images": coco_images,
                "annotations": coco_annotations,
                "categories": categories,
            });
            entries.push((
                "annotations.json".into(),
                serde_json::to_vec_pretty(&doc).unwrap_or_default(),
            ));
        }
        "vlm_jsonl" => {
            entries.push(("dataset.jsonl".into(), vlm_lines.join("\n").into_bytes()));
        }
        _ => {}
    }

    let zip_bytes = build_store_zip(&entries);
    let filename = format!("omni-flywheel-{format}.zip");
    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/zip")
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{filename}\""),
        )
        .header(header::CONTENT_LENGTH, zip_bytes.len().to_string())
        .body(Body::from(zip_bytes))
        .map_err(|e| Error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(resp)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Builds a standards-compliant uncompressed (STORE method) ZIP archive with zero external crates.
pub(crate) fn build_store_zip(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    let count = files.len() as u16;

    for (name, data) in files {
        let name_bytes = name.as_bytes();
        let offset = out.len() as u32;
        let checksum = crc32(data);
        let size = data.len() as u32;

        // Local file header
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        out.extend_from_slice(&0u16.to_le_bytes()); // STORE method
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory file header
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        central.extend_from_slice(&0u16.to_le_bytes()); // STORE
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&checksum.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attr
        central.extend_from_slice(&0u32.to_le_bytes()); // external attr
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    // End of central directory record
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}
