use super::*;
use auth::Principal;
use axum::Extension;
use omni_kb::{Chunker, Paragraphs, SqliteHybridVectorStore, VectorStore};
use omni_orchestrator::{Graph, NodeExecutor};

fn parse_vlm_json(text: &str) -> anyhow::Result<Value> {
    let trimmed = text.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed)
        .trim()
        .strip_suffix("```")
        .unwrap_or(trimmed)
        .trim();
    if let Ok(v) = serde_json::from_str::<Value>(stripped)
        && v.is_object()
    {
        return Ok(v);
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
        && let Ok(v) = serde_json::from_str::<Value>(&trimmed[start..=end])
        && v.is_object()
    {
        return Ok(v);
    }
    anyhow::bail!("VLM response did not contain valid JSON object")
}

impl App {
    pub fn emit(&self, name: &str, data: Value, target: Option<&str>) -> anyhow::Result<Value> {
        let e = json!({"id":id(),"event":name,"created":now(),"data":data});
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
        SqliteHybridVectorStore(self.db.clone()).search(kb, q, &vectors[0], k)
    }
    pub async fn answer(
        &self,
        model: &str,
        prompt: &str,
        state: &Value,
        vision: bool,
    ) -> anyhow::Result<String> {
        let text = format!(
            "{prompt}\n输入：{}\n检测：{}\n复核：{}\n参考资料：{}",
            state["query"], state["detections"], state["description"], state["citations"]
        );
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
        let response=self.chat(json!({"model":model,"messages":[{"role":"user","content":content}],"max_tokens":1024,"stream":false})).await?;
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
        let executor = Executor {
            app: self,
            precomputed,
            run_id: &run_id,
        };
        let res = graph.run(&executor, input).await;
        match res {
            Ok(mut result) => {
                let obj = result.as_object_mut().context("object")?;
                obj.remove("image");
                result["pipeline_id"] = json!(pipeline);
                result["run_id"] = json!(run_id);
                self.db.put(
                    "runs",
                    &json!({"id":run_id,"created":now(),"result":result}),
                )?;
                if result["filtered"] == true {
                    self.emit("alert.filtered", result.clone(), None)?;
                } else if result["confirmed"] == true
                    && result["trace"]
                        .as_array()
                        .is_some_and(|a| a.iter().any(|step| step["type"] == "vlm_analyze"))
                {
                    self.emit("alert.confirmed", result.clone(), None)?;
                }
                if result["filtered"] != true {
                    self.emit("pipeline.completed", result.clone(), None)?;
                }
                Ok(result)
            }
            Err(e) => {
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
                if state["image"].is_string() {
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
                let text = app
                    .answer(
                        field(node, "model")?,
                        node["prompt"]
                            .as_str()
                            .unwrap_or("返回 JSON {confirmed:bool,description:string}"),
                        state,
                        true,
                    )
                    .await?;
                let result = parse_vlm_json(&text)?;
                let confirmed = result["confirmed"]
                    .as_bool()
                    .or_else(|| match result["confirmed"].as_str() {
                        Some("true") | Some("True") => Some(true),
                        Some("false") | Some("False") => Some(false),
                        _ => None,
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
                let mut data = state.clone();
                data.as_object_mut().context("state")?.remove("image");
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
    let chunks = Paragraphs {
        size: v["chunk_size"].as_u64().unwrap_or(512) as usize,
        overlap: v["overlap"].as_u64().unwrap_or(48) as usize,
    }
    .split(field(&v, "content")?)?;
    let vectors = app
        .vectors(config["embedding_model"].as_str(), &chunks)
        .await?;
    let doc = id();
    SqliteHybridVectorStore(app.db).add(&kb, &doc, field(&v, "title")?, &chunks, &vectors)?;
    Ok(Json(json!({"id":doc,"chunks":chunks.len()})))
}
pub async fn list_documents(State(app): State<App>, Path(kb): Path<String>) -> Api {
    app.db.get("knowledge-bases", &kb)?;
    Ok(Json(json!(SqliteHybridVectorStore(app.db).documents(&kb)?)))
}
pub async fn delete_document(
    State(app): State<App>,
    Path((kb, doc_id)): Path<(String, String)>,
) -> Api {
    app.db.get("knowledge-bases", &kb)?;
    let removed = SqliteHybridVectorStore(app.db).delete_document(&kb, &doc_id)?;
    if removed == 0 {
        return Err(anyhow::anyhow!("document not found").into());
    }
    Ok(Json(json!({"ok": true, "removed_chunks": removed})))
}
pub async fn chunks(State(app): State<App>, Path(kb): Path<String>) -> Api {
    Ok(Json(json!(SqliteHybridVectorStore(app.db).chunks(&kb)?)))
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
    let mut job =
        json!({"id":id(),"owner":user.id,"status":"pending","created":now(),"pipeline_id":pid});
    app.db.put("jobs", &job)?;
    let response = job.clone();
    tokio::spawn(async move {
        match app
            .run(&pid, v.get("input").cloned().unwrap_or(json!({})), None)
            .await
        {
            Ok(result) => {
                job["status"] = json!("completed");
                job["result"] = result;
            }
            Err(e) => {
                job["status"] = json!("failed");
                job["error"] = json!(format!("{e:#}"));
            }
        }
        if let Err(e) = app
            .db
            .put("jobs", &job)
            .and_then(|_| app.emit("job.completed", job, user.app["callback_id"].as_str()))
        {
            eprintln!("job audit: {e}")
        }
    });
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
pub async fn trigger(State(app): State<App>, Json(v): Json<Value>) -> Api {
    let stream = app.db.get("streams", field(&v, "stream_id")?)?;
    if stream["running"] != true || stream["pipeline_id"] != v["pipeline_id"] {
        return Err(anyhow::anyhow!("stream inactive").into());
    }
    let pid = field(&v, "pipeline_id")?.to_owned();
    let aid = field(&stream, "algorithm_id")?.to_owned();
    app.db.count("algorithm")?;
    app.emit("stream.triggered",json!({"stream_id":stream["id"],"pipeline_id":pid,"score":v["input"]["score"],"detections":v["input"]["detections"]}),None)?;
    tokio::spawn(async move {
        if let Err(e) = app.run(&pid, v["input"].clone(), Some(aid)).await {
            eprintln!("stream pipeline: {e:#}")
        }
    });
    Ok(Json(json!({"ok":true})))
}
