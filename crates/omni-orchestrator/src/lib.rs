use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
pub trait NodeExecutor: Sync {
    fn execute(
        &self,
        node: &Value,
        state: &mut Value,
    ) -> impl std::future::Future<Output = Result<()>> + Send;
}
pub struct Graph<'a> {
    nodes: Vec<&'a Value>,
    edges: HashMap<&'a str, Vec<(&'a str, Option<bool>)>>,
}
fn string<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key]
        .as_str()
        .filter(|x| !x.is_empty())
        .with_context(|| key.to_string())
}
// A path carries only its ancestors' writes. Replay in topological order
// (edge declaration order breaks ties), so siblings cannot reset unrelated fields.
type Writes = std::collections::BTreeMap<usize, serde_json::Map<String, Value>>;
fn materialize(base: &Value, writes: &Writes) -> Value {
    let mut state = base.clone();
    for changes in writes.values() {
        state.as_object_mut().unwrap().extend(changes.clone());
    }
    state
}
impl<'a> Graph<'a> {
    pub fn parse(p: &'a Value) -> Result<Self> {
        let nodes = p["nodes"].as_array().context("nodes")?;
        ensure!(
            !nodes.is_empty() && nodes.len() <= 128,
            "require 1..128 nodes"
        );
        let mut degree = HashMap::new();
        let mut lookup = HashMap::new();
        let mut inputs = 0;
        for n in nodes {
            let id = string(n, "id")?;
            ensure!(degree.insert(id, 0usize).is_none(), "duplicate id");
            lookup.insert(id, n);
            match string(n, "type")? {
                "input" => inputs += 1,
                "algorithm" => {
                    string(n, "algorithm_id")?;
                }
                "kb_retrieve" => {
                    string(n, "kb_id")?;
                }
                "webhook_push" => {
                    string(n, "webhook_id")?;
                }
                "vlm_analyze" | "llm_reason" => {
                    string(n, "model")?;
                }
                "condition" => {
                    string(n, "field")?;
                    ensure!(
                        matches!(
                            n["op"].as_str(),
                            Some(
                                "gte"
                                    | "gt"
                                    | "lte"
                                    | "lt"
                                    | "eq"
                                    | "ne"
                                    | "between"
                                    | "contains"
                                    | "len_gte"
                            )
                        ) && !n["value"].is_null(),
                        "invalid condition"
                    );
                    if n["op"].as_str() == Some("between") {
                        let arr = n["value"]
                            .as_array()
                            .context("between requires [min, max] array")?;
                        ensure!(
                            arr.len() == 2
                                && arr[0].as_f64().is_some()
                                && arr[1].as_f64().is_some(),
                            "between requires two numbers"
                        );
                    }
                }
                "roi_crop" => {}
                _ => anyhow::bail!("unknown node"),
            }
        }
        let mut edges = HashMap::<_, Vec<_>>::new();
        for e in p["edges"].as_array().context("edges")? {
            let from = string(e, "source")?;
            let to = string(e, "target")?;
            ensure!(lookup.contains_key(from), "missing source");
            *degree.get_mut(to).context("missing target")? += 1;
            edges
                .entry(from)
                .or_default()
                .push((to, e["when"].as_bool()));
        }
        let mut queue: VecDeque<_> = degree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(&id, _)| id)
            .collect();
        ensure!(
            inputs == 1 && queue.len() == 1 && lookup[queue[0]]["type"] == "input",
            "require one input root"
        );
        let mut sorted = vec![];
        while let Some(id) = queue.pop_front() {
            sorted.push(lookup[id]);
            for (to, _) in edges.get(id).into_iter().flatten() {
                let count = degree.get_mut(to).context("target")?;
                *count -= 1;
                if *count == 0 {
                    queue.push_back(*to)
                }
            }
        }
        ensure!(sorted.len() == nodes.len(), "cycle");
        Ok(Self {
            nodes: sorted,
            edges,
        })
    }
    pub async fn run(&self, executor: &impl NodeExecutor, mut state: Value) -> Result<Value> {
        ensure!(state.is_object(), "input must be an object");
        state.as_object_mut().unwrap().remove("confirmed");
        let mut active = HashMap::from([(string(self.nodes[0], "id")?, Writes::new())]);
        let mut trace = vec![];
        let mut completed = Writes::new();
        let mut rejected = Writes::new();
        let mut success = false;
        for (index, n) in self.nodes.iter().enumerate() {
            let id = string(n, "id")?;
            let Some(mut writes) = active.remove(id) else {
                continue;
            };
            let mut branch = materialize(&state, &writes);
            let mut condition = None;
            let mut step_output = Value::Null;
            let started = std::time::Instant::now();
            match string(n, "type")? {
                "input" => {}
                "condition" => {
                    let left = &branch[string(n, "field")?];
                    let right = &n["value"];
                    let op = n["op"].as_str().unwrap_or("gte");
                    let passed = match op {
                        "eq" => left
                            .as_f64()
                            .zip(right.as_f64())
                            .map_or_else(|| left == right, |(a, b)| (a - b).abs() <= f64::EPSILON),
                        "ne" => left
                            .as_f64()
                            .zip(right.as_f64())
                            .map_or_else(|| left != right, |(a, b)| (a - b).abs() > f64::EPSILON),
                        "gt" => left
                            .as_f64()
                            .zip(right.as_f64())
                            .is_some_and(|(a, b)| a > b),
                        "lte" => left
                            .as_f64()
                            .zip(right.as_f64())
                            .is_some_and(|(a, b)| a <= b),
                        "lt" => left
                            .as_f64()
                            .zip(right.as_f64())
                            .is_some_and(|(a, b)| a < b),
                        "between" => left.as_f64().is_some_and(|v| {
                            right.as_array().is_some_and(|arr| {
                                arr.len() == 2
                                    && arr[0]
                                        .as_f64()
                                        .zip(arr[1].as_f64())
                                        .is_some_and(|(lo, hi)| v >= lo && v < hi)
                            })
                        }),
                        "contains" => {
                            if let Some(s) = left.as_str() {
                                right.as_str().is_some_and(|needle| {
                                    s.to_lowercase().contains(&needle.to_lowercase())
                                })
                            } else if let Some(arr) = left.as_array() {
                                arr.iter().any(|item| {
                                    item == right
                                        || item
                                            .get("label")
                                            .and_then(Value::as_str)
                                            .zip(right.as_str())
                                            .is_some_and(|(l, r)| l.eq_ignore_ascii_case(r))
                                })
                            } else {
                                false
                            }
                        }
                        "len_gte" => left
                            .as_array()
                            .map(|a| a.len() as f64)
                            .zip(right.as_f64())
                            .is_some_and(|(len, min)| len >= min),
                        _ => left
                            .as_f64()
                            .zip(right.as_f64())
                            .is_some_and(|(a, b)| a >= b),
                    };
                    condition = Some(passed);
                    step_output =
                        json!({"field": n["field"], "op": op, "actual": left, "passed": passed});
                }
                kind => {
                    let before = branch.clone();
                    executor
                        .execute(n, &mut branch)
                        .await
                        .with_context(|| format!("node {id}"))?;
                    let changes: serde_json::Map<String, Value> = branch
                        .as_object()
                        .context("node output")?
                        .iter()
                        .filter(|(k, v)| {
                            if k.as_str() == "confirmed" {
                                kind == "vlm_analyze"
                            } else {
                                before.get(*k) != Some(*v)
                            }
                        })
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    let mut summary = serde_json::Map::new();
                    for (k, v) in &changes {
                        if k == "image" {
                            summary.insert("image_updated".into(), json!(true));
                        } else if k == "annotated_image" {
                            summary.insert("annotated_image_present".into(), json!(true));
                        } else if k == "citations" {
                            if let Some(arr) = v.as_array() {
                                summary.insert("citations_count".into(), json!(arr.len()));
                            }
                        } else {
                            summary.insert(k.clone(), v.clone());
                        }
                    }
                    if !summary.is_empty() {
                        step_output = Value::Object(summary);
                    }
                    writes.insert(index, changes);
                }
            }
            trace.push(json!({
                "id": id,
                "type": n["type"],
                "condition": condition,
                "duration_ms": started.elapsed().as_millis() as u64,
                "output": step_output,
            }));
            let mut followed = false;
            for (to, when) in self.edges.get(id).into_iter().flatten() {
                if condition.is_none() || condition == Some(when.unwrap_or(true)) {
                    active.entry(*to).or_default().extend(writes.clone());
                    followed = true;
                }
            }
            if !followed {
                if condition == Some(false) || self.edges.contains_key(id) {
                    rejected.extend(writes);
                } else {
                    success = true;
                    completed.extend(writes);
                }
            }
        }
        let filtered = !success;
        state = materialize(&state, if success { &completed } else { &rejected });
        if filtered && state["confirmed"] == true {
            state.as_object_mut().unwrap().remove("confirmed");
        }
        state["trace"] = json!(trace);
        state["filtered"] = json!(filtered);
        Ok(state)
    }
}
pub fn templates() -> Vec<Value> {
    let input = json!({"type":"input"});
    let detector = json!({"type":"algorithm","algorithm_id":"yolo-industrial"});
    let gate = json!({"type":"condition","field":"score","op":"gte","value":0.5});
    let kb = json!({"type":"kb_retrieve","kb_id":"sop","top_k":3});
    let confirm = json!({"type":"condition","field":"confirmed","op":"eq","value":true});
    let review = json!({"type":"vlm_analyze","model":"ollama-qwen3-vl","prompt":"复核异常，返回 JSON，包含 confirmed 布尔值和 description 描述。"});
    let reason = json!({"type":"llm_reason","model":"ollama-qwen25-14b","prompt":"依据检索的制度与检测结果回答，注明来源。"});
    let mut result = vec![];
    for (id, name, mut nodes) in [
        (
            "security",
            "安防协同处置",
            vec![
                input.clone(),
                detector.clone(),
                gate.clone(),
                json!({"type":"roi_crop"}),
                review,
                confirm.clone(),
                kb.clone(),
                reason.clone(),
            ],
        ),
        (
            "quality",
            "工业质检分级",
            vec![
                input.clone(),
                detector,
                gate,
                kb.clone(),
                json!({"type":"llm_reason","model":"ollama-qwen25-14b","prompt":"依据质检标准对缺陷分级，并提出复检建议。"}),
            ],
        ),
        (
            "qa",
            "企业知识问答",
            vec![input.clone(), kb.clone(), reason.clone()],
        ),
        (
            "ppe",
            "工业车间劳保合规复核",
            vec![
                input.clone(),
                json!({"type":"algorithm","algorithm_id":"ppe-inspector"}),
                json!({"type":"condition","field":"score","op":"gte","value":0.35}),
                json!({"type":"vlm_analyze","model":"ollama-qwen3-vl","prompt":"复核车间人员安全帽佩戴情况，返回 JSON，包含 confirmed 布尔值和 description 描述。"}),
                kb.clone(),
                reason.clone(),
            ],
        ),
        (
            "traffic",
            "智慧交通车流分析",
            vec![
                input.clone(),
                json!({"type":"algorithm","algorithm_id":"traffic-counter"}),
                json!({"type":"vlm_analyze","model":"ollama-qwen3-vl","prompt":"复核道路人车密度与交通异常，返回 JSON，包含 confirmed 布尔值和 description 描述。"}),
                reason.clone(),
            ],
        ),
        (
            "zero_shot_patrol",
            "零样本自然语言巡检",
            vec![
                input.clone(),
                json!({"type":"vlm_analyze","model":"ollama-qwen3-vl","prompt":"请作为现场安全巡检专家检查画面是否存在消防通道堵塞、违规堆放杂物、人员未按规作业或其他安全隐患，返回 JSON，包含 confirmed 布尔值、risk_level(low/medium/high)、description 与 reason。"}),
                confirm.clone(),
                kb.clone(),
                reason.clone(),
            ],
        ),
    ] {
        let mut edges = vec![];
        for (i, n) in nodes.iter_mut().enumerate() {
            n["id"] = json!(i.to_string());
            if i > 0 {
                edges.push(json!({"source":(i-1).to_string(),"target":i.to_string()}))
            }
        }
        result.push(json!({"id":id,"name":name,"nodes":nodes,"edges":edges}));
    }

    // Add 3-tier gray-zone routing template: <0.35 drop | 0.35..0.80 VLM review | >=0.80 direct alert
    result.push(json!({
        "id": "tiered_triage",
        "name": "三级灰区协同复核（省算力）",
        "nodes": [
            {"id": "0", "type": "input"},
            {"id": "1", "type": "algorithm", "algorithm_id": "yolo-industrial"},
            {"id": "2", "type": "condition", "field": "score", "op": "gte", "value": 0.35},
            {"id": "3", "type": "condition", "field": "score", "op": "between", "value": [0.35, 0.80]},
            {"id": "4", "type": "roi_crop", "max_crops": 3, "pad_ratio": 0.15, "keep_full_image": true},
            {"id": "5", "type": "vlm_analyze", "model": "ollama-qwen3-vl", "prompt": "当前小模型置信度处于灰区(0.35~0.80)，请结合全景画面、目标特写与时序帧复核是否存在真实异常，返回 JSON {confirmed, confidence, risk_level, description, reason}。"},
            {"id": "6", "type": "condition", "field": "confirmed", "op": "eq", "value": true},
            {"id": "7", "type": "kb_retrieve", "kb_id": "sop", "top_k": 3},
            {"id": "8", "type": "llm_reason", "model": "ollama-qwen25-14b", "prompt": "依据制度与视觉复核结果生成告警研判与处置建议，注明来源。"}
        ],
        "edges": [
            {"source": "0", "target": "1"},
            {"source": "1", "target": "2"},
            {"source": "2", "target": "3", "when": true},
            {"source": "3", "target": "4", "when": true},
            {"source": "4", "target": "5"},
            {"source": "5", "target": "6"},
            {"source": "6", "target": "7", "when": true},
            {"source": "3", "target": "7", "when": false},
            {"source": "7", "target": "8"}
        ]
    }));

    result
}
#[test]
fn rejects_cycle() {
    let mut p = templates().remove(2);
    assert!(Graph::parse(&p).is_ok());
    p["edges"]
        .as_array_mut()
        .unwrap()
        .push(json!({"source":"2","target":"1"}));
    assert!(Graph::parse(&p).is_err());
}

#[test]
fn numeric_eq_and_trace_strips_annotated_image() {
    struct MockExec;
    impl NodeExecutor for MockExec {
        async fn execute(&self, _node: &Value, state: &mut Value) -> Result<()> {
            state["annotated_image"] = json!("data:image/jpeg;base64,HUGE");
            state["score"] = json!(1.0);
            Ok(())
        }
    }
    let p = json!({
        "id": "t",
        "nodes": [
            {"id": "0", "type": "input"},
            {"id": "1", "type": "algorithm", "algorithm_id": "yolo-industrial"},
            {"id": "2", "type": "condition", "field": "score", "op": "eq", "value": 1}
        ],
        "edges": [
            {"source": "0", "target": "1"},
            {"source": "1", "target": "2"}
        ]
    });
    let g = Graph::parse(&p).unwrap();
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let fut = g.run(&MockExec, json!({}));
    let mut fut = std::pin::pin!(fut);
    let out = match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(res) => res.unwrap(),
        std::task::Poll::Pending => panic!("unexpected pending"),
    };
    assert_eq!(out["filtered"], false);
    assert_eq!(out["annotated_image"], "data:image/jpeg;base64,HUGE");
    let step1_out = &out["trace"][1]["output"];
    assert!(step1_out.get("annotated_image").is_none());
    assert_eq!(step1_out["annotated_image_present"], true);
}

#[test]
fn extended_condition_operators_and_tiered_templates() {
    struct NoopExec;
    impl NodeExecutor for NoopExec {
        async fn execute(&self, node: &Value, state: &mut Value) -> Result<()> {
            if node["type"] == "vlm_analyze" {
                state["vlm_called"] = json!(true);
                state["confirmed"] = json!(true);
            }
            if node["type"] == "llm_reason" {
                state["answer"] = json!("ok");
            }
            Ok(())
        }
    }

    // All built-in templates including tiered_triage and zero_shot_patrol parse cleanly
    let tpls = templates();
    assert!(tpls.iter().any(|t| t["id"] == "tiered_triage"));
    assert!(tpls.iter().any(|t| t["id"] == "zero_shot_patrol"));
    for t in &tpls {
        assert!(Graph::parse(t).is_ok(), "template {} failed", t["id"]);
    }

    let tiered = tpls
        .iter()
        .find(|t| t["id"] == "tiered_triage")
        .unwrap()
        .clone();
    let g = Graph::parse(&tiered).unwrap();

    let poll_run = |input: Value| {
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        let fut = g.run(&NoopExec, input);
        let mut fut = std::pin::pin!(fut);
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(res) => res.unwrap(),
            std::task::Poll::Pending => panic!("unexpected pending"),
        }
    };

    // High confidence (>= 0.80) skips VLM and goes straight to llm_reason
    let high = poll_run(json!({"score": 0.92}));
    assert!(high.get("vlm_called").is_none());
    assert_eq!(high["answer"], "ok");

    // Gray zone (0.35 <= score < 0.80) routes through VLM review
    let mid = poll_run(json!({"score": 0.55}));
    assert_eq!(mid["vlm_called"], true);
    assert_eq!(mid["answer"], "ok");

    // Low confidence (< 0.35) gets filtered
    let low = poll_run(json!({"score": 0.15}));
    assert_eq!(low["filtered"], true);

    // Test contains and len_gte operators
    let p_extra = json!({
        "id": "extra",
        "nodes": [
            {"id": "0", "type": "input"},
            {"id": "1", "type": "condition", "field": "detections", "op": "len_gte", "value": 2},
            {"id": "2", "type": "condition", "field": "detections", "op": "contains", "value": "person"}
        ],
        "edges": [
            {"source": "0", "target": "1"},
            {"source": "1", "target": "2", "when": true}
        ]
    });
    let g2 = Graph::parse(&p_extra).unwrap();
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let fut = g2.run(
        &NoopExec,
        json!({"detections": [{"label": "person"}, {"label": "car"}]}),
    );
    let mut fut = std::pin::pin!(fut);
    let r2 = match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(res) => res.unwrap(),
        std::task::Poll::Pending => panic!("unexpected pending"),
    };
    assert_eq!(r2["filtered"], false);
}
