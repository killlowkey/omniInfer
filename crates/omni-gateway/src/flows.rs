use super::*;
use auth::Principal;
use axum::Extension;
use omni_kb::{Chunker, Paragraphs, SqliteHybridVectorStore, VectorStore};
use omni_orchestrator::{Graph, NodeExecutor};

fn strip_heavy_images(v: &Value) -> Value {
    let mut out = v.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.remove("image");
        obj.remove("annotated_image");
        if let Some(trace) = obj.get_mut("trace").and_then(Value::as_array_mut) {
            for step in trace {
                if let Some(step_out) = step.get_mut("output").and_then(Value::as_object_mut)
                    && step_out.remove("annotated_image").is_some()
                {
                    step_out.insert("annotated_image_present".into(), json!(true));
                }
            }
        }
    }
    out
}

fn repair_json_candidate(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_string = false;
    let mut escaped = false;
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if in_string {
            if escaped {
                escaped = false;
                if ch == '\'' {
                    out.push('\'');
                } else {
                    out.push('\\');
                    out.push(ch);
                }
            } else if ch == '\\' {
                escaped = true;
            } else {
                if ch == '"' {
                    in_string = false;
                }
                out.push(ch);
            }
        } else {
            if ch == '"' {
                in_string = true;
                out.push(ch);
            } else if ch == ',' {
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                if j < chars.len() && matches!(chars[j], '}' | ']') {
                    i += 1;
                    continue;
                }
                out.push(ch);
            } else {
                out.push(ch);
            }
        }
        i += 1;
    }
    if escaped {
        out.push('\\');
    }
    out
}

fn try_parse_json_object(s: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(s)
        && v.is_object()
    {
        return Some(v);
    }
    let repaired = repair_json_candidate(s);
    if repaired != s
        && let Ok(v) = serde_json::from_str::<Value>(&repaired)
        && v.is_object()
    {
        return Some(v);
    }
    None
}

fn collect_json_objects(trimmed: &str) -> Vec<Value> {
    let mut found = Vec::new();
    if let Some(v) = try_parse_json_object(trimmed) {
        found.push(v);
        return found;
    }
    // Extract fenced markdown code blocks cleanly without clobbering prose
    let mut rest = trimmed;
    while let Some(open) = rest.find("```") {
        let after_ticks = &rest[open + 3..];
        let body = match after_ticks.find('\n') {
            Some(nl) => &after_ticks[nl + 1..],
            None => after_ticks,
        };
        let candidate = match body.find("```") {
            Some(close) => body[..close].trim(),
            None => body.trim(),
        };
        if let Some(v) = try_parse_json_object(candidate) {
            found.push(v);
        }
        match body.find("```") {
            Some(close) => rest = &body[close + 3..],
            None => break,
        }
    }
    // Balanced `{...}` scan respecting JSON strings and escapes
    let mut depth = 0usize;
    let mut start = None;
    let mut in_string = false;
    let mut escaped = false;
    for (idx, ch) in trimmed.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => {
                if depth == 0 {
                    start = Some(idx);
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0
                    && let Some(s) = start.take()
                    && let Some(v) = try_parse_json_object(&trimmed[s..=idx])
                {
                    found.push(v);
                }
            }
            _ => {}
        }
    }
    found
}

fn pick_best_vlm_object(candidates: Vec<Value>) -> Option<Value> {
    if let Some(v) = candidates
        .iter()
        .find(|v| v.get("confirmed").is_some())
        .cloned()
    {
        return Some(v);
    }
    candidates.into_iter().next()
}

pub(crate) fn parse_vlm_json(text: &str) -> anyhow::Result<Value> {
    let trimmed = text.trim();
    if let Some(end_think) = trimmed.rfind("</think>") {
        let after = trimmed[end_think + "</think>".len()..].trim();
        if !after.is_empty()
            && let Some(v) = pick_best_vlm_object(collect_json_objects(after))
        {
            return Ok(v);
        }
    }
    if let Some(v) = pick_best_vlm_object(collect_json_objects(trimmed)) {
        return Ok(v);
    }
    anyhow::bail!("VLM response did not contain valid JSON object")
}

impl App {
    pub fn emit(&self, name: &str, data: Value, target: Option<&str>) -> anyhow::Result<Value> {
        let clean = strip_heavy_images(&data);
        let e = json!({"id":id(),"event":name,"created":now(),"data":clean});
        self.db.put("events", &e)?;
        let _ = self.events.send(e.clone());
        if let Some(hook) = target {
            self.outbox.enqueue(hook, &e)?;
        } else if name != "alert.filtered" {
            self.outbox.publish(&e)?;
        }
        if name == "alert.confirmed" {
            self.db.count("alerts")?;
        }
        Ok(e)
    }
    pub async fn search(&self, kb: &str, q: &str, k: usize) -> anyhow::Result<Vec<Value>> {
        let config = self.db.get("knowledge-bases", kb)?;
        let vectors = self
            .vectors(config["embedding_model"].as_str(), &[q.into()])
            .await?;
        let db = self.db.clone();
        let kb_owned = kb.to_owned();
        let q_owned = q.to_owned();
        let vec0 = vectors.into_iter().next().context("missing query vector")?;
        tokio::task::spawn_blocking(move || {
            SqliteHybridVectorStore(db).search(&kb_owned, &q_owned, &vec0, k)
        })
        .await
        .map_err(|e| anyhow::anyhow!("kb search task failed: {e}"))?
    }
    pub async fn answer(
        &self,
        model: &str,
        prompt: &str,
        state: &Value,
        vision: bool,
    ) -> anyhow::Result<String> {
        self.answer_with_options(model, prompt, state, vision, Value::Null)
            .await
    }
    pub async fn answer_with_options(
        &self,
        model: &str,
        prompt: &str,
        state: &Value,
        vision: bool,
        extra: Value,
    ) -> anyhow::Result<String> {
        let mut sections = vec![prompt.to_owned()];
        for (label, key) in [
            ("输入", "query"),
            ("检测", "detections"),
            ("复核", "description"),
            ("参考资料", "citations"),
        ] {
            let val = &state[key];
            let empty = val.is_null()
                || val.as_str().is_some_and(|s| s.trim().is_empty())
                || val.as_array().is_some_and(Vec::is_empty);
            if !empty {
                sections.push(format!("{label}：{val}"));
            }
        }
        let text = sections.join("\n");
        let mut content = vec![json!({"type":"text","text":text})];
        if vision {
            if let Some(img) = state["image"].as_str() {
                let url = if img.starts_with("data:") {
                    img.to_owned()
                } else {
                    format!("data:image/jpeg;base64,{img}")
                };
                content.push(json!({"type":"image_url","image_url":{"url":url}}))
            }
        }
        let mut payload = json!({
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1024,
            "stream": false
        });
        if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        let response = self.chat(payload).await?;
        let output: omni_core::UnifiedChatResponse = response.json().await?;
        Ok(output.text)
    }
    pub async fn run(
        &self,
        pipeline: &str,
        input: Value,
        precomputed: Option<String>,
    ) -> anyhow::Result<Value> {
        let p = self.db.get("pipelines", pipeline)?;
        let graph = Graph::parse(&p)?;
        let run_id = id();
        let start = Instant::now();
        let span = tracing::info_span!("pipeline", run_id = %run_id, pipeline_id = %pipeline);
        let executor = Executor {
            app: self,
            precomputed,
            run_id: &run_id,
        };
        let res = graph.run(&executor, input).instrument(span.clone()).await;
        let duration_ms = start.elapsed().as_millis() as u64;
        match res {
            Ok(mut result) => {
                let obj = result.as_object_mut().context("object")?;
                obj.remove("image");
                result["pipeline_id"] = json!(pipeline);
                result["run_id"] = json!(run_id);
                let persisted = strip_heavy_images(&result);
                self.db.put(
                    "runs",
                    &json!({"id":run_id,"created":now(),"result":persisted}),
                )?;
                if persisted["filtered"] == true {
                    self.emit("alert.filtered", persisted.clone(), None)?;
                } else if persisted["confirmed"] == true
                    && persisted["trace"]
                        .as_array()
                        .is_some_and(|a| a.iter().any(|step| step["type"] == "vlm_analyze"))
                {
                    self.emit("alert.confirmed", persisted.clone(), None)?;
                }
                if persisted["filtered"] != true {
                    self.emit("pipeline.completed", persisted.clone(), None)?;
                }
                let _enter = span.enter();
                tracing::info!(
                    duration_ms,
                    filtered = persisted["filtered"].as_bool().unwrap_or(false),
                    confirmed = persisted["confirmed"].as_bool().unwrap_or(false),
                    "pipeline run completed"
                );
                Ok(result)
            }
            Err(e) => {
                let _enter = span.enter();
                tracing::error!(
                    duration_ms,
                    error = %e,
                    "pipeline run failed"
                );
                let fail = json!({"id":run_id,"pipeline_id":pipeline,"created":now(),"error":format!("{e:#}")});
                self.db.put("runs", &fail)?;
                self.emit("pipeline.failed", fail, None)?;
                Err(e)
            }
        }
    }
}
struct Executor<'a> {
    app: &'a App,
    precomputed: Option<String>,
    run_id: &'a str,
}
impl NodeExecutor for Executor<'_> {
    async fn execute(&self, node: &Value, state: &mut Value) -> anyhow::Result<()> {
        let app = self.app;
        match field(node, "type")? {
            "algorithm" => {
                let aid = field(node, "algorithm_id")?;
                if self.precomputed.as_deref() != Some(aid) {
                    let out = app.infer(&app.db.get("algorithms", aid)?, state).await?;
                    state
                        .as_object_mut()
                        .context("state")?
                        .extend(out.as_object().context("algorithm response")?.clone());
                    app.emit(
                        "algorithm.detected",
                        json!({"algorithm_id":aid,"score":state["score"],"run_id":self.run_id}),
                        None,
                    )?;
                }
            }
            "roi_crop" => {
                let valid_box = state["detections"]
                    .get(0)
                    .and_then(|d| d.get("box"))
                    .and_then(Value::as_array)
                    .is_some_and(|b| {
                        b.len() == 4 && b.iter().all(|n| n.as_f64().is_some_and(f64::is_finite))
                    });
                if state["image"].is_string() && valid_box {
                    let crop = app
                        .call(
                            &Value::Null,
                            "/crop",
                            json!({"image":state["image"],"box":state["detections"][0]["box"]}),
                        )
                        .await?;
                    state["image"] = crop["image"].clone();
                }
            }
            "kb_retrieve" => {
                let query = state["description"]
                    .as_str()
                    .or(state["query"].as_str())
                    .or(state["detections"][0]["label"].as_str())
                    .unwrap_or("安防 质检");
                let hits = app
                    .search(
                        field(node, "kb_id")?,
                        query,
                        node["top_k"].as_u64().unwrap_or(3) as usize,
                    )
                    .await?;
                state["citations"] = json!(hits);
            }
            "vlm_analyze" => {
                let _vlm_permit = app
                    .vlm_semaphore
                    .acquire()
                    .await
                    .map_err(|_| anyhow::anyhow!("vlm concurrency limiter closed"))?;
                let model = field(node, "model")?;
                let opts = json!({
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "vlm_review",
                            "strict": true,
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "confirmed": { "type": "boolean" },
                                    "description": { "type": "string" }
                                },
                                "required": ["confirmed", "description"],
                                "additionalProperties": false
                            }
                        }
                    },
                    "reasoning_effort": "none",
                    "temperature": 0.1
                });
                let text = app
                    .answer_with_options(
                        model,
                        node["prompt"]
                            .as_str()
                            .unwrap_or("返回 JSON {confirmed:bool,description:string}"),
                        state,
                        true,
                        opts,
                    )
                    .await?;
                let result = match parse_vlm_json(&text) {
                    Ok(v) => v,
                    Err(e) => {
                        let preview: String = text.trim().chars().take(240).collect();
                        tracing::warn!(
                            model = %model,
                            raw_preview = %preview,
                            "vlm_analyze response did not contain valid JSON object"
                        );
                        return Err(e);
                    }
                };
                let confirmed = result["confirmed"]
                    .as_bool()
                    .or_else(|| {
                        result["confirmed"].as_str().and_then(|s| {
                            match s.trim().to_ascii_lowercase().as_str() {
                                "true" | "1" | "yes" => Some(true),
                                "false" | "0" | "no" => Some(false),
                                _ => None,
                            }
                        })
                    })
                    .or_else(|| {
                        result["confirmed"].as_i64().and_then(|n| match n {
                            1 => Some(true),
                            0 => Some(false),
                            _ => None,
                        })
                    })
                    .context("expected boolean confirmed")?;
                state["confirmed"] = json!(confirmed);
                state["description"] = if result["description"].is_string() {
                    result["description"].clone()
                } else {
                    json!(text.trim())
                };
            }
            "llm_reason" => {
                let _vlm_permit = app
                    .vlm_semaphore
                    .acquire()
                    .await
                    .map_err(|_| anyhow::anyhow!("vlm concurrency limiter closed"))?;
                state["answer"] = json!(
                    app.answer(
                        field(node, "model")?,
                        node["prompt"].as_str().unwrap_or("依据材料回答"),
                        state,
                        false
                    )
                    .await?
                )
            }
            "webhook_push" => {
                let mut data = strip_heavy_images(state);
                data["run_id"] = json!(self.run_id);
                app.emit(
                    node["event"].as_str().unwrap_or("pipeline.push"),
                    data,
                    Some(field(node, "webhook_id")?),
                )?;
            }
            _ => anyhow::bail!("unknown node"),
        }
        Ok(())
    }
}
pub async fn documents(
    State(app): State<App>,
    Path(kb): Path<String>,
    Json(v): Json<Value>,
) -> Api {
    let config = app.db.get("knowledge-bases", &kb)?;
    let title = field(&v, "title")?.to_owned();
    let chunks = Paragraphs {
        size: v["chunk_size"].as_u64().unwrap_or(512) as usize,
        overlap: v["overlap"].as_u64().unwrap_or(48) as usize,
    }
    .split(field(&v, "content")?)?;
    let vectors = app
        .vectors(config["embedding_model"].as_str(), &chunks)
        .await?;
    let doc = id();
    let chunk_count = chunks.len();
    let db = app.db.clone();
    let doc_id = doc.clone();
    tokio::task::spawn_blocking(move || {
        SqliteHybridVectorStore(db).add(&kb, &doc_id, &title, &chunks, &vectors)
    })
    .await
    .map_err(|e| anyhow::anyhow!("kb add task failed: {e}"))??;
    Ok(Json(json!({"id":doc,"chunks":chunk_count})))
}
pub async fn list_documents(State(app): State<App>, Path(kb): Path<String>) -> Api {
    app.db.get("knowledge-bases", &kb)?;
    let db = app.db.clone();
    let docs = tokio::task::spawn_blocking(move || SqliteHybridVectorStore(db).documents(&kb))
        .await
        .map_err(|e| anyhow::anyhow!("kb list task failed: {e}"))??;
    Ok(Json(json!(docs)))
}
pub async fn delete_document(
    State(app): State<App>,
    Path((kb, doc_id)): Path<(String, String)>,
) -> Api {
    app.db.get("knowledge-bases", &kb)?;
    let db = app.db.clone();
    let removed = tokio::task::spawn_blocking(move || {
        SqliteHybridVectorStore(db).delete_document(&kb, &doc_id)
    })
    .await
    .map_err(|e| anyhow::anyhow!("kb delete task failed: {e}"))??;
    if removed == 0 {
        return Err(anyhow::anyhow!("document not found").into());
    }
    Ok(Json(json!({"ok": true, "removed_chunks": removed})))
}
pub async fn chunks(State(app): State<App>, Path(kb): Path<String>) -> Api {
    app.db.get("knowledge-bases", &kb)?;
    let db = app.db.clone();
    let rows = tokio::task::spawn_blocking(move || SqliteHybridVectorStore(db).chunks(&kb))
        .await
        .map_err(|e| anyhow::anyhow!("kb chunks task failed: {e}"))??;
    Ok(Json(json!(rows)))
}
pub async fn search(
    State(app): State<App>,
    Path(kb): Path<String>,
    uri: axum::extract::OriginalUri,
    Json(v): Json<Value>,
) -> Api {
    let q = field(&v, "query")?;
    let citations = app
        .search(&kb, q, v["top_k"].as_u64().unwrap_or(5) as usize)
        .await?;
    if uri.path().ends_with("/ask") {
        let answer = app
            .answer(
                v["model"].as_str().unwrap_or("demo"),
                "结合以下资料回答，并标注出处。",
                &json!({"query":q,"citations":citations}),
                false,
            )
            .await?;
        return Ok(Json(json!({"answer":answer,"citations":citations})));
    }
    Ok(Json(json!(citations)))
}
pub async fn run(State(app): State<App>, Path(pid): Path<String>, Json(input): Json<Value>) -> Api {
    Ok(Json(app.run(&pid, input, None).await?))
}
pub async fn job(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Json(v): Json<Value>,
) -> Api {
    let pid = field(&v, "pipeline_id")?.to_owned();
    app.db.get("pipelines", &pid)?;
    let permit = app.bg_semaphore.clone().try_acquire_owned().map_err(|_| {
        tracing::warn!(pipeline_id = %pid, owner = %user.id, "background job rejected: concurrency limit reached");
        Error(
            StatusCode::TOO_MANY_REQUESTS,
            "too many concurrent background pipeline jobs".into(),
        )
    })?;
    let job_id = id();
    let mut job =
        json!({"id":job_id,"owner":user.id,"status":"pending","created":now(),"pipeline_id":pid});
    app.db.put("jobs", &job)?;
    let response = job.clone();
    let rid = logging::current_request_id().unwrap_or_else(logging::new_request_id);
    let span =
        tracing::info_span!("bg_job", request_id = %rid, job_id = %job_id, pipeline_id = %pid);
    tokio::spawn(
        logging::CURRENT_REQUEST_ID
            .scope(rid, async move {
                let _permit = permit;
                let event_name = match app
                    .run(&pid, v.get("input").cloned().unwrap_or(json!({})), None)
                    .await
                {
                    Ok(result) => {
                        job["status"] = json!("completed");
                        job["result"] = strip_heavy_images(&result);
                        "job.completed"
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "background pipeline job failed");
                        job["status"] = json!("failed");
                        job["error"] = json!(format!("{e:#}"));
                        "job.failed"
                    }
                };
                if let Err(e) = app
                    .db
                    .put("jobs", &job)
                    .and_then(|_| app.emit(event_name, job, user.app["callback_id"].as_str()))
                {
                    tracing::warn!(error = %e, "job audit write failed");
                }
            })
            .instrument(span),
    );
    Ok(Json(response))
}
pub async fn status(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Api {
    let j = app.db.get("jobs", &id)?;
    if user.id != "@admin" && j["owner"] != user.id {
        return Err(Error(StatusCode::FORBIDDEN, "forbidden".into()));
    }
    Ok(Json(j))
}
struct ActiveStreamGuard {
    active: Arc<Mutex<HashSet<String>>>,
    stream_id: String,
}
impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        if let Ok(mut set) = self.active.lock() {
            set.remove(&self.stream_id);
        }
    }
}
pub async fn trigger(State(app): State<App>, Json(v): Json<Value>) -> Api {
    let stream = app.db.get("streams", field(&v, "stream_id")?)?;
    if stream["running"] != true || stream["pipeline_id"] != v["pipeline_id"] {
        return Err(anyhow::anyhow!("stream inactive").into());
    }
    let sid = field(&stream, "id")?.to_owned();
    let inserted = app
        .active_stream_pipelines
        .lock()
        .map_err(|_| anyhow::anyhow!("active stream lock poisoned"))?
        .insert(sid.clone());
    if !inserted {
        tracing::debug!(
            stream_id = %sid,
            "stream trigger skipped: previous pipeline run still in flight"
        );
        return Ok(Json(json!({"ok": true, "skipped": "in_flight"})));
    }
    let active_guard = ActiveStreamGuard {
        active: app.active_stream_pipelines.clone(),
        stream_id: sid.clone(),
    };
    let permit = app.bg_semaphore.clone().try_acquire_owned().map_err(|_| {
        tracing::warn!(stream_id = %sid, "stream trigger rejected: concurrency limit reached");
        Error(
            StatusCode::TOO_MANY_REQUESTS,
            "too many concurrent stream triggers".into(),
        )
    })?;
    let pid = field(&v, "pipeline_id")?.to_owned();
    let aid = field(&stream, "algorithm_id")?.to_owned();
    app.db.count("algorithm")?;
    app.emit("stream.triggered",json!({"stream_id":sid,"pipeline_id":pid,"score":v["input"]["score"],"detections":v["input"]["detections"]}),None)?;
    let rid = logging::current_request_id().unwrap_or_else(logging::new_request_id);
    let span = tracing::info_span!("stream_trigger", request_id = %rid, stream_id = %sid, pipeline_id = %pid);
    tokio::spawn(
        logging::CURRENT_REQUEST_ID
            .scope(rid, async move {
                let _active_guard = active_guard;
                let _permit = permit;
                if let Err(e) = app.run(&pid, v["input"].clone(), Some(aid)).await {
                    tracing::warn!(pipeline = %pid, error = %e, "stream pipeline failed");
                }
            })
            .instrument(span),
    );
    Ok(Json(json!({"ok":true})))
}
