use super::*;
use axum::http::header;
async fn serve(router: Router) -> String {
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(socket, router).await.unwrap() });
    url
}
fn new_app() -> App {
    App::new(":memory:", "admin123".into(), "worker".into()).unwrap()
}

fn admin_cookie(app: &App) -> String {
    let (token, _) = app.issue_admin_jwt("admin", "admin", 3600).unwrap();
    format!("{}={token}", auth::SESSION_COOKIE_NAME)
}

fn test_app_key(app: &App, scopes: &[&str], tenant_id: Option<&str>) -> String {
    let key = format!("omni-test-{}", id());
    let app_id = format!("app-{}", &id()[..8]);
    app.db
        .put(
            "apps",
            &json!({
                "id": app_id,
                "name": "test-app",
                "digest": auth::hash(&key),
                "qps": 1000,
                "scopes": scopes,
                "tenant_id": tenant_id,
                "disabled": false,
                "created": now(),
            }),
        )
        .unwrap();
    app.invalidate_app_cache();
    key
}

#[tokio::test]
async fn both_protocols_stream_vision() {
    let worker = serve(Router::new().route(
        "/chat",
        post(|Json(v): Json<Value>| async move {
            assert_eq!(
                v["messages"][0]["content"][0]["image_url"]["url"],
                "data:image/jpeg;base64,QQ=="
            );
            assert_eq!(v["model"]["id"], "demo");
            "{\"text\":\"烟\"}\n{\"text\":\"火\"}\n"
        }),
    ))
    .await;
    let app = new_app();
    app.db.put("nodes",&json!({"id":"fake","seen":now(),"url":worker,"devices":[{"name":"cpu","kind":"cpu","free_mb":0}]})).unwrap();
    let base = serve(app.clone().router("web/dist")).await;
    let chat_key = test_app_key(&app, &["chat"], None);
    for api in ["messages", "chat/completions"] {
        let image = if api == "messages" {
            json!({"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"QQ=="}})
        } else {
            json!({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,QQ=="}})
        };
        let r=reqwest::Client::new().post(format!("{base}/v1/{api}")).header("x-api-key",&chat_key).json(&json!({"model":"demo","stream":true,"max_tokens":80,"messages":[{"role":"user","content":[image]}]})).send().await.unwrap();
        assert_eq!(r.headers()[header::CONTENT_TYPE], "text/event-stream");
        let body = r.text().await.unwrap();
        assert!(body.contains('烟') && body.contains('火'));
        if api == "messages" {
            let names = body
                .lines()
                .filter_map(|s| s.strip_prefix("event: "))
                .collect::<Vec<_>>();
            assert_eq!(
                names,
                [
                    "message_start",
                    "content_block_start",
                    "content_block_delta",
                    "content_block_delta",
                    "content_block_stop",
                    "message_delta",
                    "message_stop"
                ]
            );
        } else {
            assert!(body.contains("[DONE]"));
        }
    }
}

#[tokio::test]
async fn gated_retrieval_and_push() {
    let app = new_app();
    app.db
        .put(
            "webhooks",
            &json!({"id":"h","events":["alert.filtered","alert.confirmed"]}),
        )
        .unwrap();
    app.db.put("pipelines",&json!({"id":"p","nodes":[{"type":"input","id":"a"},{"type":"condition","id":"b","field":"score","value":0.5,"op":"gte"},{"type":"kb_retrieve","id":"c","kb_id":"sop"},{"type":"webhook_push","id":"d","webhook_id":"h"}],"edges":[{"source":"a","target":"b"},{"source":"b","target":"c"},{"source":"c","target":"d"}]})).unwrap();
    let low = app.run("p", json!({"score":0.2}), None).await.unwrap();
    assert_eq!(low["filtered"], true);
    assert!(app.db.list("deliveries").unwrap().is_empty());
    let high = app
        .run(
            "p",
            json!({"score":0.9,"query":"质检","confirmed":true}),
            None,
        )
        .await
        .unwrap();
    assert_eq!(high["citations"][0]["title"], "工业质检标准");
    let pending = app.db.list("deliveries").unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(
        pending[0]["payload"]["data"]["citations"],
        high["citations"]
    );
}

#[tokio::test]
async fn app_edit_rotate_and_kb_documents() {
    let app = new_app();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();
    let created: Value = client
        .post(format!("{base}/api/v1/apps"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"name":"demo-app","scopes":["chat"],"qps":10}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let app_id = created["id"].as_str().unwrap();
    let first_key = created["key"].as_str().unwrap().to_owned();
    assert!(first_key.starts_with("omni-"));

    // Updating existing app preserves original key
    let updated: Value = client
        .post(format!("{base}/api/v1/apps"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"id":app_id,"name":"demo-app-v2","scopes":["chat","run"],"qps":50}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(updated.get("key").is_none());
    let models_res = client
        .get(format!("{base}/v1/models"))
        .bearer_auth(&first_key)
        .send()
        .await
        .unwrap();
    assert!(models_res.status().is_success());

    // Rotating with grace_period_sec=0 immediately invalidates old key and issues a new one
    let rotated: Value = client
        .post(format!("{base}/api/v1/apps/{app_id}/rotate"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"grace_period_sec": 0}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let new_key = rotated["key"].as_str().unwrap().to_owned();
    assert_ne!(first_key, new_key);
    assert_eq!(
        client
            .get(format!("{base}/v1/models"))
            .bearer_auth(&first_key)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::UNAUTHORIZED
    );
    assert!(
        client
            .get(format!("{base}/v1/models"))
            .bearer_auth(&new_key)
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );

    // Knowledge base document listing and single document deletion
    let doc: Value = client
        .post(format!("{base}/api/v1/knowledge-bases/sop/documents"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"title":"测试规范","content":"消防栓每季度巡检一次并做好签字记录。"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let doc_id = doc["id"].as_str().unwrap();
    let docs: Vec<Value> = client
        .get(format!("{base}/api/v1/knowledge-bases/sop/documents"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(docs.iter().any(|d| d["id"] == doc_id));
    let del = client
        .delete(format!(
            "{base}/api/v1/knowledge-bases/sop/documents/{doc_id}"
        ))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap();
    assert!(del.status().is_success());
    let docs_after: Vec<Value> = client
        .get(format!("{base}/api/v1/knowledge-bases/sop/documents"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!docs_after.iter().any(|d| d["id"] == doc_id));
}

#[tokio::test]
async fn weights_proxy_and_vlm_json_extraction() {
    use axum::body::Bytes;
    use axum::extract::Query;
    let store = Arc::new(Mutex::new(HashMap::<String, usize>::new()));
    let s1 = store.clone();
    let s2 = store.clone();
    let s3 = store.clone();
    let worker = serve(
        Router::new()
            .route(
                "/weights",
                get(move || {
                    let s = s1.clone();
                    async move {
                        let list: Vec<Value> = s
                            .lock()
                            .unwrap()
                            .iter()
                            .map(|(k, v)| json!({"name":k,"path":format!("weights/{k}"),"size":v,"format":"onnx"}))
                            .collect();
                        Json(json!({"weights": list}))
                    }
                })
                .post(move |Query(q): Query<HashMap<String, String>>, body: Bytes| {
                    let s = s2.clone();
                    async move {
                        let name = q["name"].clone();
                        s.lock().unwrap().insert(name.clone(), body.len());
                        Json(json!({"name":name,"path":format!("weights/{name}"),"size":body.len(),"format":"onnx"}))
                    }
                }),
            )
            .route(
                "/weights/{name}",
                delete(move |Path(name): Path<String>| {
                    let s = s3.clone();
                    async move {
                        let ok = s.lock().unwrap().remove(&name).is_some();
                        if ok {
                            (StatusCode::OK, Json(json!({"ok":true}))).into_response()
                        } else {
                            (StatusCode::NOT_FOUND, Json(json!({"detail":"not found"})))
                                .into_response()
                        }
                    }
                }),
            )
            .route(
                "/chat",
                post(|| async {
                    Json(json!({
                        "text": "分析完成：\n```json\n{\"confirmed\": true, \"description\": \"发现未戴安全帽人员\"}\n```",
                        "input_tokens": 10,
                        "output_tokens": 20
                    }))
                }),
            ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id":"w1","seen":now(),"url":worker,"devices":[{"name":"cpu","kind":"cpu","free_mb":1024}]}),
        )
        .unwrap();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    // Reject unsupported extension
    assert_eq!(
        client
            .post(format!("{base}/api/v1/weights?name=evil.exe"))
            .header(header::COOKIE, admin_cookie(&app))
            .body(vec![1u8, 2, 3])
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );

    // Upload, list, delete
    let up: Value = client
        .post(format!("{base}/api/v1/weights?name=custom.onnx"))
        .header(header::COOKIE, admin_cookie(&app))
        .body(vec![42u8; 16])
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(up["path"], "weights/custom.onnx");
    assert_eq!(up["size"], 16);

    let list: Value = client
        .get(format!("{base}/api/v1/weights"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list["weights"].as_array().unwrap().len(), 1);

    assert!(
        client
            .delete(format!("{base}/api/v1/weights/custom.onnx"))
            .header(header::COOKIE, admin_cookie(&app))
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );

    // VLM response with prose + markdown JSON fence parses cleanly
    app.db
        .put(
            "pipelines",
            &json!({
                "id": "vlm_fence",
                "nodes": [
                    {"id": "0", "type": "input"},
                    {"id": "1", "type": "vlm_analyze", "model": "demo", "prompt": "check"}
                ],
                "edges": [{"source": "0", "target": "1"}]
            }),
        )
        .unwrap();
    let out = app
        .run("vlm_fence", json!({"query": "test"}), None)
        .await
        .unwrap();
    assert_eq!(out["confirmed"], true);
    assert_eq!(out["description"], "发现未戴安全帽人员");
}

#[tokio::test]
async fn batch_action_keeps_explicit_selection_scoped() {
    let app = new_app();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);
    let post = |path: &str, body: Value| {
        client
            .post(format!("{base}/api/v1/streams/{path}"))
            .header(header::COOKIE, &cookie)
            .json(&body)
            .send()
    };
    post("batch", json!({"count": 2, "auto_start": true}))
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    for body in [
        json!({"action":"stop","ids":"cam-000001"}),
        json!({"action":"stop","ids":null}),
        json!({"action":"stop","ids":["cam-000001",42]}),
        json!({"action":"stop","ids":["cam-000001"," "]}),
        json!({"action":"clear_cluster","ids":["cam-000001"]}),
    ] {
        let response = post("batch-action", body).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(app.sim_streams.stats().running_streams, 2);
    }

    for (body, affected, running) in [
        (json!({"action":"stop","ids":[]}), 0, 2),
        (
            json!({"action":"stop","ids":["cam-000001","cam-000001"]}),
            1,
            1,
        ),
        (json!({"action":"start"}), 2, 2),
        (json!({"action":"clear_cluster"}), 2, 0),
    ] {
        let response = post("batch-action", body).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let result = response.json::<Value>().await.unwrap();
        assert_eq!(result["affected"], affected);
        assert_eq!(app.sim_streams.stats().running_streams, running);
    }
}

#[tokio::test]
async fn cluster_100k_streams_engines_and_metrics() {
    let app = new_app();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    // 1. Engine catalog covers domestic + global engines
    let eng: Value = client
        .get(format!("{base}/api/v1/engines"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let engines = eng["engines"].as_array().unwrap();
    assert!(engines.len() >= 25);
    assert!(engines.iter().any(|e| e["id"] == "ascend_cann"));
    assert!(engines.iter().any(|e| e["id"] == "mindie"));
    assert!(engines.iter().any(|e| e["id"] == "deepseek"));

    // 2. Live 100,000 concurrent stream benchmark across 16 heterogeneous cluster nodes
    let bench: Value = client
        .post(format!("{base}/api/v1/cluster/benchmark"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"streams": 100_000, "nodes": 16, "fps": 1.0, "keep": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bench["registered_streams"], 100_000);
    assert_eq!(bench["streams"]["running_streams"], 100_000);
    assert!(bench["failover_migrated"].as_u64().unwrap() > 1000);

    // 3. Paginated search over 100,000+ streams
    let page: Value = client
        .get(format!(
            "{base}/api/v1/streams/page?page=1&page_size=20&status=running"
        ))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page["items"].as_array().unwrap().len(), 20);
    assert!(page["total"].as_u64().unwrap() >= 100_000);

    // 3b. Real persisted streams remain reachable beyond the first page
    for idx in 0..12 {
        app.streams.upsert(omni_scheduler::StreamEntry {
            id: format!("page-real-{idx:02}"),
            name: format!("Page Real {idx}"),
            url: "synthetic".into(),
            algorithm_id: "detector".into(),
            pipeline_id: "security".into(),
            engine: "onnx".into(),
            region: "default".into(),
            mode: "realtime".into(),
            fps: 1.0,
            threshold: 0.5,
            cooldown: 10.0,
            running: false,
            node_id: None,
            created: 1000 + idx,
            persisted: true,
            tenant_id: None,
            external_id: None,
        });
    }
    let page2: Value = client
        .get(format!(
            "{base}/api/v1/streams/page?page=2&page_size=5&status=stopped"
        ))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = page2["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["id"].as_str())
        .collect();
    assert_eq!(ids.len(), 5, "unexpected page2: {page2}");
    assert!(ids.iter().all(|id| id.starts_with("page-real-")));
    assert!(
        ids.contains(&"page-real-06"),
        "page2 should contain real stream beyond first 5: {ids:?}"
    );
    assert_eq!(page2["page"], 2);

    // 4. Cluster overview & Prometheus metrics
    let ov: Value = client
        .get(format!("{base}/api/v1/cluster/overview"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ov["online_nodes"], 16);
    assert!(ov["total_capacity"].as_u64().unwrap() >= 100_000);

    let prom = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(prom.contains("omni_cluster_streams_running 100000"));
    assert!(prom.contains("omni_cluster_nodes_virtual 16"));
    assert!(prom.contains("omni_cluster_streams_simulated 100000"));
    // Requests counter was incremented by earlier protected API calls
    let req_line = prom
        .lines()
        .find(|l| l.starts_with("omni_requests_total "))
        .unwrap();
    let req_count: u64 = req_line.split_whitespace().nth(1).unwrap().parse().unwrap();
    assert!(
        req_count >= 4,
        "expected non-zero requests, got {req_count}"
    );
}

#[tokio::test]
async fn zombie_stream_stop_url_guard_annotated_strip_and_roi_crop_guard() {
    let worker = serve(
        Router::new()
            .route(
                "/infer",
                post(|| async {
                    Json(json!({
                        "score": 0.92,
                        "detections": [],
                        "annotated_image": "data:image/jpeg;base64,BIGDATA"
                    }))
                }),
            )
            .route(
                "/crop",
                post(|| async {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"detail": "crop should not be called without valid box"})),
                    )
                }),
            ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id":"w1","seen":now(),"url":worker,"devices":[{"name":"cpu","kind":"cpu","free_mb":1024}]}),
        )
        .unwrap();
    // Simulate a zombie stream attached to a missing/offline worker node
    let mut zombie = app.db.get("streams", "cam-plaza").unwrap();
    zombie["running"] = json!(true);
    zombie["node_id"] = json!("dead-node-missing");
    app.db.put("streams", &zombie).unwrap();

    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    // 1. Stopping zombie stream with missing node succeeds and clears state
    let stopped: Value = client
        .post(format!("{base}/api/v1/streams/cam-plaza/stop"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stopped["running"], false);
    assert!(stopped["node_id"].is_null());

    // 2. Deleting a non-existent resource returns 404
    let del_missing = client
        .delete(format!("{base}/api/v1/apps/nonexistent-id"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap();
    assert_eq!(del_missing.status(), StatusCode::NOT_FOUND);

    // 3. URL validation always rejects cloud metadata & link-local endpoints
    for bad_url in [
        "http://169.254.169.254/latest/meta-data",
        "http://metadata.google.internal/computeMetadata/v1",
        "http://0.0.0.0:8080/hook",
        "http://[fe80::1]/hook",
    ] {
        let resp = client
            .post(format!("{base}/api/v1/webhooks"))
            .header(header::COOKIE, admin_cookie(&app))
            .json(&json!({"name":"bad","url":bad_url,"format":"json","events":["*"]}))
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "expected rejection for {bad_url}"
        );
    }

    // 4. Pipeline with roi_crop skips /crop when detections is empty, keeps annotated_image in HTTP response,
    //    and strips annotated_image from persisted runs/events/trace
    app.db
        .put(
            "pipelines",
            &json!({
                "id": "p_crop_strip",
                "nodes": [
                    {"id": "0", "type": "input"},
                    {"id": "1", "type": "algorithm", "algorithm_id": "detector"},
                    {"id": "2", "type": "roi_crop"}
                ],
                "edges": [
                    {"source": "0", "target": "1"},
                    {"source": "1", "target": "2"}
                ]
            }),
        )
        .unwrap();
    let run_out = app
        .run("p_crop_strip", json!({"image": "QQ=="}), None)
        .await
        .unwrap();
    assert_eq!(run_out["annotated_image"], "data:image/jpeg;base64,BIGDATA");
    assert!(
        run_out["trace"][1]["output"]
            .get("annotated_image")
            .is_none()
    );
    assert_eq!(
        run_out["trace"][1]["output"]["annotated_image_present"],
        true
    );

    let runs = app.db.list("runs").unwrap();
    let saved_run = runs.iter().find(|r| r["id"] == run_out["run_id"]).unwrap();
    assert!(saved_run["result"].get("annotated_image").is_none());

    let events = app.db.list("events").unwrap();
    assert!(
        events
            .iter()
            .all(|e| e["data"].get("annotated_image").is_none())
    );

    // 5. parse_vlm_json handles braces inside quoted strings and unclosed fences
    let parsed = flows::parse_vlm_json(
        "Result: {\"confirmed\": true, \"description\": \"saw {box} alert\"} trailing {not json",
    )
    .unwrap();
    assert_eq!(parsed["confirmed"], true);
    assert_eq!(parsed["description"], "saw {box} alert");
}

#[tokio::test]
async fn stream_snapshot_forwards_raw_query() {
    use axum::extract::Query;

    let worker = serve(Router::new().route(
        "/streams/{key}/snapshot",
        get(
            |Path(key): Path<String>, Query(q): Query<HashMap<String, String>>| async move {
                let is_raw = q.get("raw").map(String::as_str) == Some("true");
                Json(json!({
                    "id": key,
                    "running": true,
                    "annotated": !is_raw,
                    "frame_width": 640,
                    "frame_height": 360,
                    "image": if is_raw { "RAW_IMG" } else { "ANN_IMG" },
                    "detections": []
                }))
            },
        ),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id":"w_snap","seen":now(),"url":worker,"devices":[{"name":"cpu","kind":"cpu","free_mb":0}]}),
        )
        .unwrap();
    app.db
        .put(
            "streams",
            &json!({"id":"cam_raw","name":"Cam","url":"synthetic","fps":2.0,"threshold":0.5,"cooldown":10.0,"algorithm_id":"detector","pipeline_id":"security","running":true,"node_id":"w_snap"}),
        )
        .unwrap();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    let default_snap: Value = client
        .get(format!("{base}/api/v1/streams/cam_raw/snapshot"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(default_snap["annotated"], true);
    assert_eq!(default_snap["image"], "ANN_IMG");

    let raw_snap: Value = client
        .get(format!("{base}/api/v1/streams/cam_raw/snapshot?raw=1"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(raw_snap["annotated"], false);
    assert_eq!(raw_snap["image"], "RAW_IMG");
}

#[tokio::test]
async fn stream_mjpeg_and_events_proxy() {
    let worker = serve(
        Router::new()
            .route(
                "/streams/{key}/mjpeg",
                get(|| async {
                    (
                        [(
                            axum::http::header::CONTENT_TYPE,
                            "multipart/x-mixed-replace; boundary=frame",
                        )],
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 4\r\n\r\n\xff\xd8\xff\xd9\r\n".as_slice(),
                    )
                }),
            )
            .route(
                "/streams/{key}/events",
                get(|Path(key): Path<String>| async move {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        format!(
                            "data: {}\n\n",
                            json!({"id": key, "running": true, "detections": [], "video_fps": 25.0})
                        ),
                    )
                }),
            ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id":"w_live","seen":now(),"url":worker,"devices":[{"name":"cpu","kind":"cpu","free_mb":0}]}),
        )
        .unwrap();
    app.db
        .put(
            "streams",
            &json!({"id":"cam_live","name":"Live","url":"synthetic","fps":2.0,"threshold":0.5,"cooldown":10.0,"algorithm_id":"detector","pipeline_id":"security","running":true,"node_id":"w_live"}),
        )
        .unwrap();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    let mjpeg_resp = client
        .get(format!("{base}/api/v1/streams/cam_live/mjpeg?quality=78"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap();
    assert_eq!(mjpeg_resp.status(), StatusCode::OK);
    assert!(
        mjpeg_resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("multipart/x-mixed-replace")
    );
    let mjpeg_body = mjpeg_resp.bytes().await.unwrap();
    assert!(mjpeg_body.windows(2).any(|w| w == [0xff, 0xd8]));

    let sse_resp = client
        .get(format!("{base}/api/v1/streams/cam_live/events"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    assert!(
        sse_resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let sse_body = sse_resp.text().await.unwrap();
    assert!(sse_body.contains("\"video_fps\":25.0"));
}

#[tokio::test]
async fn onvif_and_gb28181_device_lifecycle_and_binding() {
    let started_payloads = Arc::new(Mutex::new(Vec::<Value>::new()));
    let sp1 = started_payloads.clone();
    let gb_cfg_state = Arc::new(Mutex::new(json!({"enabled": false, "running": false})));
    let g1 = gb_cfg_state.clone();
    let g2 = gb_cfg_state.clone();

    let worker = serve(
        Router::new()
            .route(
                "/devices/onvif/discover",
                post(|| async {
                    Json(json!({
                        "devices": [{
                            "endpoint_ref": "urn:uuid:cam-lan-1",
                            "endpoint": "http://192.168.1.50/onvif/device_service",
                            "xaddrs": ["http://192.168.1.50/onvif/device_service"],
                            "host": "192.168.1.50",
                            "port": 80,
                            "name": "East Gate IPC"
                        }]
                    }))
                }),
            )
            .route(
                "/devices/onvif/probe",
                post(|Json(body): Json<Value>| async move {
                    assert_eq!(body["password"], "cam-secret");
                    Json(json!({
                        "endpoint": body["endpoint"],
                        "media_url": "http://192.168.1.50/onvif/media_service",
                        "ptz_url": "http://192.168.1.50/onvif/ptz_service",
                        "manufacturer": "Hikvision",
                        "model": "DS-2CD2T47",
                        "firmware": "V5.7",
                        "channels": [{
                            "id": "Profile_1",
                            "token": "Profile_1",
                            "name": "MainStream",
                            "codec": "H264",
                            "width": 1920,
                            "height": 1080,
                            "rtsp_url": "rtsp://192.168.1.50:554/stream1",
                            "snapshot_url": "http://192.168.1.50/snap.jpg",
                            "ptz_supported": true,
                            "status": "ON"
                        }],
                        "status": "online"
                    }))
                }),
            )
            .route(
                "/devices/onvif/ptz",
                post(|Json(body): Json<Value>| async move {
                    assert_eq!(body["password"], "cam-secret");
                    Json(json!({"ok": true, "action": body["action"]}))
                }),
            )
            .route(
                "/devices/gb28181/status",
                get(move || {
                    let s = g1.clone();
                    async move {
                        let st = s.lock().unwrap().clone();
                        Json(json!({"status": st, "devices": [], "sessions": []}))
                    }
                }),
            )
            .route(
                "/devices/gb28181/config",
                put(move |Json(body): Json<Value>| {
                    let s = g2.clone();
                    async move {
                        let st = json!({
                            "enabled": body["enabled"],
                            "running": body["enabled"],
                            "sip_id": body["sip_id"],
                            "sip_domain": body["sip_domain"],
                            "listen_port": body["listen_port"],
                            "online_devices": 0,
                            "total_devices": 0,
                            "active_sessions": 0,
                        });
                        *s.lock().unwrap() = st.clone();
                        Json(json!({"status": st}))
                    }
                }),
            )
            .route(
                "/devices/gb28181/catalog",
                post(|Json(body): Json<Value>| async move {
                    Json(json!({"ok": true, "device_id": body["device_id"], "sent": "Catalog"}))
                }),
            )
            .route(
                "/devices/gb28181/ptz",
                post(|Json(body): Json<Value>| async move {
                    Json(json!({"ok": true, "action": body["action"]}))
                }),
            )
            .route(
                "/streams/start",
                post(move |Json(body): Json<Value>| {
                    let sp = sp1.clone();
                    async move {
                        sp.lock().unwrap().push(body);
                        Json(json!({"ok": true}))
                    }
                }),
            )
            .route(
                "/streams/stop",
                post(|| async { Json(json!({"ok": true})) }),
            ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id":"w_dev","seen":now(),"url":worker,"devices":[{"name":"cpu","kind":"cpu","free_mb":0}]}),
        )
        .unwrap();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    // 1. Discover ONVIF
    let disc: Value = client
        .post(format!("{base}/api/v1/devices/onvif/discover"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"timeout": 1.0}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(disc["devices"].as_array().unwrap().len(), 1);

    // 2. Create ONVIF device -> password redacted, preserved on edit
    let created: Value = client
        .post(format!("{base}/api/v1/devices"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "id": "onvif-east",
            "name": "东门球机",
            "protocol": "onvif",
            "endpoint": "http://192.168.1.50/onvif/device_service",
            "username": "admin",
            "password": "cam-secret"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(created["has_password"], true);
    assert!(created.get("password").is_none());

    // Edit without password keeps original password
    let edited: Value = client
        .post(format!("{base}/api/v1/devices"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "id": "onvif-east",
            "name": "东门球机-主",
            "protocol": "onvif",
            "endpoint": "http://192.168.1.50/onvif/device_service",
            "username": "admin"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(edited["has_password"], true);

    // 3. Sync ONVIF channels + PTZ + bind analysis stream with auto_start
    let synced: Value = client
        .post(format!("{base}/api/v1/devices/onvif-east/sync"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(synced["device"]["manufacturer"], "Hikvision");
    assert_eq!(synced["device"]["channels"].as_array().unwrap().len(), 1);

    let ptz: Value = client
        .post(format!("{base}/api/v1/devices/onvif-east/ptz"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"action": "up", "profile_token": "Profile_1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ptz["ok"], true);

    let bound: Value = client
        .post(format!("{base}/api/v1/devices/onvif-east/channels/bind"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "channels": ["Profile_1"],
            "algorithm_id": "detector",
            "pipeline_id": "security",
            "fps": 2.0,
            "auto_start": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bound["count"], 1);
    assert_eq!(bound["started"], 1);
    let stream_id = bound["created"][0]["id"].as_str().unwrap().to_owned();
    {
        let payloads = started_payloads.lock().unwrap();
        assert_eq!(payloads.len(), 1);
        assert_eq!(payloads[0]["source_config"]["password"], "cam-secret");
        assert_eq!(payloads[0]["source_config"]["profile_token"], "Profile_1");
    }

    // Cannot delete device while bound stream is running
    let del_busy = client
        .delete(format!("{base}/api/v1/devices/onvif-east"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap();
    assert_eq!(del_busy.status(), StatusCode::BAD_REQUEST);
    client
        .post(format!("{base}/api/v1/streams/{stream_id}/stop"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({}))
        .send()
        .await
        .unwrap();

    // 4. Configure GB/T 28181 SIP server & verify heartbeat sync + /internal/device-event auth
    let gb_put: Value = client
        .put(format!("{base}/api/v1/gb28181/config"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "enabled": true,
            "sip_id": "34020000002000000001",
            "sip_domain": "3402000000",
            "listen_host": "0.0.0.0",
            "listen_port": 5060,
            "password": "sip-password"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(gb_put["config"]["has_password"], true);
    assert!(gb_put["config"].get("password").is_none());
    assert_eq!(gb_put["runtime"]["running"], true);

    // Heartbeat returns enabled gb28181_config for worker auto-sync
    let hb: Value = client
        .post(format!("{base}/internal/heartbeat"))
        .bearer_auth("worker")
        .json(
            &json!({"id":"w_dev","url":worker,"devices":[{"name":"cpu","kind":"cpu","free_mb":0}]}),
        )
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hb["gb28181_config"]["enabled"], true);

    // /internal/device-event requires worker token (rejects admin token)
    let bad_ev = client
        .post(format!("{base}/internal/device-event"))
        .bearer_auth("wrong-worker-token")
        .json(&json!({"event": "device.registered"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_ev.status(), StatusCode::UNAUTHORIZED);

    // Valid worker device-event auto-registers GB28181 device + channels
    let ok_ev = client
        .post(format!("{base}/internal/device-event"))
        .bearer_auth("worker")
        .json(&json!({
            "event": "device.catalog",
            "protocol": "gb28181",
            "node_id": "w_dev",
            "device": {
                "gb_device_id": "34020000001110000001",
                "name": "园区 NVR",
                "ip": "192.168.1.60",
                "port": 5060,
                "status": "online",
                "last_seen": now(),
                "channels": [{
                    "id": "34020000001320000001",
                    "name": "北门枪机",
                    "status": "ON",
                    "ptz_supported": true
                }]
            }
        }))
        .send()
        .await
        .unwrap();
    assert!(ok_ev.status().is_success());

    let devices: Vec<Value> = client
        .get(format!("{base}/api/v1/devices"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let gb_dev = devices
        .iter()
        .find(|d| d["gb_device_id"] == "34020000001110000001")
        .expect("GB28181 device registered");
    let gb_id = gb_dev["id"].as_str().unwrap();

    let gb_bind: Value = client
        .post(format!("{base}/api/v1/devices/{gb_id}/channels/bind"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "channels": ["34020000001320000001"],
            "algorithm_id": "detector",
            "pipeline_id": "security",
            "auto_start": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(gb_bind["started"], 1);
    {
        let payloads = started_payloads.lock().unwrap();
        assert_eq!(payloads.len(), 2);
        assert_eq!(
            payloads[1]["source_config"]["gb_device_id"],
            "34020000001110000001"
        );
        assert_eq!(
            payloads[1]["source_config"]["channel_id"],
            "34020000001320000001"
        );
    }
}

#[tokio::test]
async fn bugfix_regressions_fallback_device_edit_prune_and_scheduler() {
    use omni_scheduler::{LocalPoolScheduler, SchedulerBackend};

    let worker = serve(Router::new().route(
        "/chat",
        post(|Json(v): Json<Value>| async move {
            if v["model"]["id"] == "primary" {
                return (StatusCode::BAD_GATEWAY, "upstream llm error").into_response();
            }
            (
                StatusCode::OK,
                Json(json!({"text":"fallback ok","input_tokens":1,"output_tokens":2})),
            )
                .into_response()
        }),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id":"w1","seen":now(),"url":worker,"devices":[{"name":"cpu","kind":"cpu","free_mb":0}]}),
        )
        .unwrap();
    app.db
        .put(
            "models",
            &json!({"id":"fallback","engine":"mock","name":"Fallback","created":now()}),
        )
        .unwrap();
    app.db
        .put(
            "models",
            &json!({"id":"primary","engine":"mock","name":"Primary","fallback_id":"fallback","created":now()}),
        )
        .unwrap();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();
    let chat_key = test_app_key(&app, &["chat"], None);

    // 1. Primary model 502 must not blacklist sole healthy worker; fallback_id succeeds
    let res = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(&chat_key)
        .json(&json!({"model":"primary","messages":[{"role":"user","content":"hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body: Value = res.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "fallback ok");

    // 2. Unknown model returns 404 Not Found (not 502)
    let missing = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(&chat_key)
        .json(&json!({"model":"does-not-exist","messages":[{"role":"user","content":"hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);

    // 3. Editing an online GB28181 device preserves online status and allows clearing media_url
    app.db
        .put(
            "devices",
            &json!({
                "id": "gb-cam1",
                "name": "GB Cam",
                "protocol": "gb28181",
                "gb_device_id": "34020000001110000099",
                "media_url": "rtsp://10.0.0.10:554/live",
                "status": "online",
                "created": now()
            }),
        )
        .unwrap();
    let edited: Value = client
        .post(format!("{base}/api/v1/devices"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "id": "gb-cam1",
            "name": "GB Cam Updated",
            "protocol": "gb28181",
            "gb_device_id": "34020000001110000099",
            "media_url": ""
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(edited["status"], "online");
    assert_eq!(edited["media_url"], "");

    // 4. ONVIF resolve_stream_source parses channel token when device_id is present but channel_id is absent
    app.db
        .put(
            "devices",
            &json!({
                "id": "onvif-1",
                "name": "ONVIF Cam",
                "protocol": "onvif",
                "endpoint": "http://192.168.1.50/onvif/device_service",
                "channels": [{"id":"Profile_2","token":"Profile_2","rtsp_url":"rtsp://192.168.1.50:554/ch2"}],
                "created": now()
            }),
        )
        .unwrap();
    let (cfg, _) = devices::resolve_stream_source(
        &app,
        &json!({
            "url": "onvif://onvif-1/Profile_2",
            "protocol": "onvif",
            "device_id": "onvif-1"
        }),
    )
    .unwrap();
    assert_eq!(cfg.unwrap()["profile_token"], "Profile_2");

    // 5. Scheduler ignores empty device/plugin strings
    let nodes = app.db.list("nodes").unwrap();
    let ranked = LocalPoolScheduler.rank(
        &nodes,
        &json!({"device": "", "plugin": "", "node_id": ""}),
        now(),
    );
    assert_eq!(ranked.len(), 1);

    // 6. Sqlite::prune preserves pending deliveries
    app.db
        .put("deliveries", &json!({"id":"d1","status":"pending"}))
        .unwrap();
    app.db
        .put("deliveries", &json!({"id":"d2","status":"delivered"}))
        .unwrap();
    app.db
        .put("deliveries", &json!({"id":"d3","status":"delivered"}))
        .unwrap();
    app.db.prune("deliveries", 1).unwrap();
    assert!(app.db.get("deliveries", "d1").is_ok());
}

#[tokio::test]
async fn reconciler_artifacts_bootstrap_and_gb28181_ingress_affinity() {
    let starts = Arc::new(Mutex::new(Vec::<String>::new()));
    let starts_ref = starts.clone();
    let worker = serve(
        Router::new()
            .route(
                "/streams/start",
                post(move |Json(v): Json<Value>| {
                    let s = starts_ref.clone();
                    async move {
                        if let Some(id) = v["id"].as_str() {
                            s.lock().unwrap().push(id.to_owned());
                        }
                        Json(json!({"ok": true}))
                    }
                }),
            )
            .route(
                "/artifacts/sync",
                post(|| async { Json(json!({"ok": true})) }),
            ),
    )
    .await;

    let app = new_app();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    // 1. Worker heartbeat reports empty active_stream_ids; start a real stream then reconcile
    client
        .post(format!("{base}/internal/heartbeat"))
        .bearer_auth("worker")
        .json(&json!({
            "id": "w_rec",
            "url": worker,
            "devices": [{"name": "cpu", "kind": "cpu", "free_mb": 1024}],
            "active_stream_ids": []
        }))
        .send()
        .await
        .unwrap();

    client
        .post(format!("{base}/api/v1/streams"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "id": "real-cam-1",
            "name": "Real Cam",
            "url": "synthetic",
            "algorithm_id": "detector",
            "pipeline_id": "security",
            "fps": 1.0
        }))
        .send()
        .await
        .unwrap();

    assert!(
        client
            .post(format!("{base}/api/v1/streams/real-cam-1/start"))
            .header(header::COOKIE, admin_cookie(&app))
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );
    assert_eq!(starts.lock().unwrap().len(), 1);

    // Worker restarted -> active_stream_ids is still [] -> reconciler recovers it!
    let rec = app.reconcile_streams().await;
    assert_eq!(rec.checked, 1);
    assert_eq!(rec.recovered, 1);
    assert_eq!(starts.lock().unwrap().len(), 2);

    // Worker goes offline -> reconciler stops stale stream
    let mut stale_node = app.db.get("nodes", "w_rec").unwrap();
    stale_node["seen"] = json!(1);
    app.db.put("nodes", &stale_node).unwrap();
    let rec2 = app.reconcile_streams().await;
    assert_eq!(rec2.stopped_stale, 1);
    assert_eq!(
        app.db.get("streams", "real-cam-1").unwrap()["running"],
        false
    );

    // 2. Pull-based artifact store: upload weight -> manifest + internal download match bytes
    let payload = b"ONNX-BINARY-PAYLOAD-1234567890".to_vec();
    let up: Value = client
        .post(format!("{base}/api/v1/weights?name=pull_test.onnx"))
        .header(header::COOKIE, admin_cookie(&app))
        .body(payload.clone())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(up["size"], payload.len());
    assert!(up["sha256"].as_str().is_some_and(|s| s.len() == 64));

    let manifest: Value = client
        .get(format!("{base}/internal/artifacts/manifest"))
        .bearer_auth("worker")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(manifest["version"].as_u64().unwrap() >= 2);
    assert!(
        manifest["weights"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["name"] == "pull_test.onnx")
    );

    let dl = client
        .get(format!("{base}/internal/artifacts/weights/pull_test.onnx"))
        .bearer_auth("worker")
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(dl.as_ref(), payload.as_slice());

    // 3. Single-request /api/v1/bootstrap returns counts, metrics, and artifact_version
    let boot: Value = client
        .get(format!("{base}/api/v1/bootstrap"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(boot["counts"]["models"].as_u64().unwrap() >= 2);
    assert!(boot["artifact_version"].as_u64().unwrap() >= 2);

    // 4. GB28181 ingress_node_id restricts enabled=true to designated worker only
    app.db
        .put(
            "meta",
            &json!({
                "id": "gb28181_config",
                "enabled": true,
                "ingress_node_id": "sip-gw-1",
                "sip_id": "34020000002000000001",
                "sip_domain": "3402000000",
                "listen_host": "0.0.0.0",
                "listen_port": 5060
            }),
        )
        .unwrap();
    let hb_other: Value = client
        .post(format!("{base}/internal/heartbeat"))
        .bearer_auth("worker")
        .json(&json!({"id":"gpu-worker-2","url":worker,"devices":[]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hb_other["gb28181_config"]["enabled"], false);
    let hb_ingress: Value = client
        .post(format!("{base}/internal/heartbeat"))
        .bearer_auth("worker")
        .json(&json!({"id":"sip-gw-1","url":worker,"devices":[]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hb_ingress["gb28181_config"]["enabled"], true);
}

#[tokio::test]
async fn logging_correlation_aggregation_level_and_diagnostics() {
    let seen_rid = Arc::new(Mutex::new(String::new()));
    let seen_rid_chat = seen_rid.clone();
    let seen_level = Arc::new(Mutex::new("INFO".to_owned()));
    let seen_level_get = seen_level.clone();
    let seen_level_put = seen_level.clone();

    let worker =
        serve(
            Router::new()
                .route(
                    "/chat",
                    post(move |headers: axum::http::HeaderMap| {
                        let seen = seen_rid_chat.clone();
                        async move {
                            if let Some(v) =
                                headers.get("x-request-id").and_then(|h| h.to_str().ok())
                            {
                                *seen.lock().unwrap() = v.to_owned();
                            }
                            Json(json!({"text":"pong"}))
                        }
                    }),
                )
                .route(
                    "/logs",
                    get(|| async {
                        Json(json!({
                            "entries": [
                                {
                                    "seq": 1,
                                    "ts_ms": 2_000_000_000_000u64,
                                    "ts": "2033-05-18T03:33:20.000Z",
                                    "level": "WARN",
                                    "service": "worker:w-log",
                                    "target": "omni_worker.streams",
                                    "request_id": "req-trace-1",
                                    "message": "worker stream warning"
                                }
                            ],
                            "total": 1
                        }))
                    }),
                )
                .route(
                    "/logs/level",
                    get(move || {
                        let lvl = seen_level_get.clone();
                        async move {
                            Json(json!({"level": lvl.lock().unwrap().clone(), "format": "text"}))
                        }
                    })
                    .put(move |Json(body): Json<Value>| {
                        let lvl = seen_level_put.clone();
                        async move {
                            if let Some(v) = body["level"].as_str() {
                                *lvl.lock().unwrap() = v.to_owned();
                            }
                            Json(json!({"level": lvl.lock().unwrap().clone(), "ok": true}))
                        }
                    }),
                ),
        )
        .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id":"w-log","seen":now(),"url":worker,"devices":[{"name":"cpu","kind":"cpu","free_mb":0}]}),
        )
        .unwrap();
    app.log_hub().record(logging::LogEntry {
        seq: 0,
        ts_ms: 1_900_000_000_000,
        ts: logging::format_iso8601_utc(1_900_000_000_000),
        level: "ERROR".into(),
        service: "server".into(),
        target: "omni_gateway::dispatch".into(),
        request_id: Some("req-trace-1".into()),
        message: "server dispatch error".into(),
        fields: serde_json::Map::new(),
    });

    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();
    let chat_key = test_app_key(&app, &["chat"], None);

    // 1. Incoming X-Request-Id echoed back and propagated to worker
    let chat_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-api-key", &chat_key)
        .header("x-request-id", "req-custom-42")
        .json(&json!({"model":"demo","stream":false,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), StatusCode::OK);
    assert_eq!(
        chat_resp
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok()),
        Some("req-custom-42")
    );
    assert_eq!(seen_rid.lock().unwrap().as_str(), "req-custom-42");

    // 2. Unauthorized error includes X-Request-Id header and error.request_id body field
    let unauth = client
        .get(format!("{base}/api/v1/logs"))
        .header("x-request-id", "req-unauth-9")
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        unauth
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok()),
        Some("req-unauth-9")
    );
    let unauth_body: Value = unauth.json().await.unwrap();
    assert_eq!(unauth_body["error"]["request_id"], "req-unauth-9");

    // 3. Aggregated /api/v1/logs merges server + worker entries
    let logs_resp: Value = client
        .get(format!(
            "{base}/api/v1/logs?source=all&request_id=req-trace-1"
        ))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let entries = logs_resp["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0]["service"], "worker:w-log");
    assert_eq!(entries[1]["service"], "server");

    // 4. Dynamic log level change applies to server & worker, and rejects invalid directives
    let set_resp: Value = client
        .put(format!("{base}/api/v1/logs/level"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"directive": "debug,tower_http=info", "apply_workers": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(set_resp["filter"], "debug,tower_http=info");
    assert_eq!(seen_level.lock().unwrap().as_str(), "DEBUG");

    let bad_level = client
        .put(format!("{base}/api/v1/logs/level"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"directive": "   "}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_level.status(), StatusCode::BAD_REQUEST);

    // 5. Diagnostics endpoint aggregates cluster state and recent warnings/errors
    let diag: Value = client
        .get(format!("{base}/api/v1/diagnostics"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(diag["logging"]["filter"], "debug,tower_http=info");
    assert!(diag["recent_errors"].as_array().unwrap().len() >= 2);
    assert_eq!(diag["cluster"]["online_nodes"], 1);
}

#[tokio::test]
async fn model_and_engine_disable_and_ollama_vlm_default() {
    let app = new_app();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    // 1. Default seed includes 172.16.19.79 Ollama VLM/LLM and disables dashscope engine
    let models: Value = client
        .get(format!("{base}/api/v1/models"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let arr = models.as_array().unwrap();
    let vlm = arr.iter().find(|m| m["id"] == "ollama-qwen3-vl").unwrap();
    assert_eq!(vlm["engine"], "ollama");
    assert_eq!(vlm["model"], "qwen3-vl:2b");
    assert_eq!(vlm["base_url"], "http://172.16.19.79:11434/v1");
    assert_eq!(vlm["disabled"], false);

    let eng: Value = client
        .get(format!("{base}/api/v1/engines"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let dash = eng["engines"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == "dashscope")
        .unwrap();
    assert_eq!(dash["disabled"], true);

    // 2. Active Alibaba Cloud / DashScope models cannot be registered while dashscope is disabled
    let bad_aliyun = client
        .post(format!("{base}/api/v1/models"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "id": "aliyun-vlm",
            "name": "Aliyun VLM",
            "engine": "openai",
            "type": "vlm",
            "model": "qwen3-vl-plus",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "key_env": "DASHSCOPE_API_KEY"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_aliyun.status(), StatusCode::BAD_REQUEST);

    // 3. Disabling a model hides it from /v1/models and rejects chat/embeddings
    let dis_resp = client
        .post(format!("{base}/api/v1/models/demo/status"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"disabled": true}))
        .send()
        .await
        .unwrap();
    assert!(dis_resp.status().is_success());
    assert_eq!(dis_resp.json::<Value>().await.unwrap()["disabled"], true);

    let chat_key = test_app_key(&app, &["chat"], None);
    let v1_models: Value = client
        .get(format!("{base}/v1/models"))
        .bearer_auth(&chat_key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        !v1_models["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"] == "demo")
    );

    let chat_disabled = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(&chat_key)
        .json(&json!({"model": "demo", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_disabled.status(), StatusCode::BAD_REQUEST);

    // Re-enabling restores availability in /v1/models
    assert!(
        client
            .post(format!("{base}/api/v1/models/demo/status"))
            .header(header::COOKIE, admin_cookie(&app))
            .json(&json!({"disabled": false}))
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );

    // 4. Disabling an engine cascades to its models
    let dis_eng: Value = client
        .post(format!("{base}/api/v1/engines/ollama/status"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"disabled": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(dis_eng["disabled"], true);
    assert!(dis_eng["affected_models"].as_u64().unwrap() >= 2);
    assert_eq!(
        app.db.get("models", "ollama-qwen3-vl").unwrap()["disabled"],
        true
    );

    // Re-enable engine and model
    assert!(
        client
            .post(format!("{base}/api/v1/engines/ollama/status"))
            .header(header::COOKIE, admin_cookie(&app))
            .json(&json!({"disabled": false}))
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );
    assert!(
        client
            .post(format!("{base}/api/v1/models/ollama-qwen3-vl/status"))
            .header(header::COOKIE, admin_cookie(&app))
            .json(&json!({"disabled": false}))
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );
}

#[tokio::test]
async fn vlm_analyze_sends_structured_json_and_handles_thinking_output() {
    // 1. parse_vlm_json skips <think> echoed JSON and repairs minor LLM escapes/commas
    let raw = "<think>检测到 {\"label\":\"person\",\"score\":0.85}，需要复核</think>\n{\"confirmed\": true, \"description\": \"发现\\'person\\'入侵\",}";
    let parsed = flows::parse_vlm_json(raw).unwrap();
    assert_eq!(parsed["confirmed"], true);
    assert_eq!(parsed["description"], "发现'person'入侵");

    // Even without </think>, prefers object with `confirmed` over echoed detection JSON
    let raw2 = "输入检测为 {\"label\":\"person\",\"score\":0.91}，最终结论：{\"confirmed\": false, \"description\": \"误报\"}";
    let parsed2 = flows::parse_vlm_json(raw2).unwrap();
    assert_eq!(parsed2["confirmed"], false);
    assert_eq!(parsed2["description"], "误报");

    // 2. vlm_analyze passes response_format json_schema + reasoning_effort=none and omits null fields
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_clone = seen.clone();
    let worker = serve(Router::new().route(
        "/chat",
        post(move |Json(body): Json<Value>| {
            let seen_clone = seen_clone.clone();
            async move {
                seen_clone.lock().unwrap().push(body);
                Json(json!({
                    "text": "{\"confirmed\": true, \"description\": \"园区通道发现行人\"}",
                    "input_tokens": 12,
                    "output_tokens": 18
                }))
            }
        }),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_vlm", "url": worker, "seen": now(), "capabilities": ["ollama", "mock"]}),
        )
        .unwrap();
    app.db
        .put(
            "pipelines",
            &json!({
                "id": "vlm_structured",
                "nodes": [
                    {"id": "0", "type": "input"},
                    {"id": "1", "type": "vlm_analyze", "model": "ollama-qwen3-vl", "prompt": "复核异常"}
                ],
                "edges": [{"source": "0", "target": "1"}]
            }),
        )
        .unwrap();

    let out = app
        .run(
            "vlm_structured",
            json!({"detections": [{"label": "person", "score": 0.88}]}),
            None,
        )
        .await
        .unwrap();
    assert_eq!(out["confirmed"], true);
    assert_eq!(out["description"], "园区通道发现行人");

    let reqs = seen.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0]["reasoning_effort"], "none");
    assert_eq!(reqs[0]["response_format"]["type"], "json_schema");
    let user_msg = reqs[0]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "user")
        .unwrap();
    let prompt_text = user_msg["content"][0]["text"].as_str().unwrap();
    assert!(prompt_text.contains("检测："));
    assert!(!prompt_text.contains("输入：null"));
    assert!(!prompt_text.contains("复核：null"));
}

#[tokio::test]
async fn stream_trigger_deduplicates_in_flight_and_multiplex_proxies() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let chat_calls = Arc::new(AtomicUsize::new(0));
    let chat_calls_c = chat_calls.clone();

    let worker = serve(
        Router::new()
            .route(
                "/chat",
                post(move || {
                    let calls = chat_calls_c.clone();
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(180)).await;
                        Json(json!({"text": r#"{"confirmed": true, "description": "ok"}"#}))
                    }
                }),
            )
            .route(
                "/streams/multiplex",
                post(|Json(body): Json<Value>| async move {
                    let ids: Vec<String> = body["streams"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x["id"].as_str().unwrap().to_owned())
                        .collect();
                    let mut out = Vec::new();
                    for sid in ids {
                        let meta =
                            json!({"id": sid, "running": true, "video_fps": 12.0}).to_string();
                        out.push(2u8);
                        out.extend_from_slice(&(sid.len() as u16).to_be_bytes());
                        out.extend_from_slice(&(meta.len() as u32).to_be_bytes());
                        out.extend_from_slice(sid.as_bytes());
                        out.extend_from_slice(meta.as_bytes());
                    }
                    (
                        [(
                            axum::http::header::CONTENT_TYPE,
                            "application/x-omni-stream-mux",
                        )],
                        out,
                    )
                }),
            ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_mux", "url": worker, "seen": now(), "capabilities": ["ollama", "mock"]}),
        )
        .unwrap();
    app.db
        .put(
            "pipelines",
            &json!({
                "id": "p_slow_vlm",
                "nodes": [
                    {"id": "0", "type": "input"},
                    {"id": "1", "type": "vlm_analyze", "model": "ollama-qwen3-vl", "prompt": "复核"}
                ],
                "edges": [{"source": "0", "target": "1"}]
            }),
        )
        .unwrap();
    for sid in ["cam_a", "cam_b"] {
        app.db
            .put(
                "streams",
                &json!({
                    "id": sid,
                    "name": sid,
                    "url": "synthetic",
                    "fps": 2.0,
                    "threshold": 0.5,
                    "cooldown": 10.0,
                    "algorithm_id": "detector",
                    "pipeline_id": "p_slow_vlm",
                    "running": true,
                    "node_id": "w_mux"
                }),
            )
            .unwrap();
    }

    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    // 1. Concurrent triggers for the same stream: second one must be skipped as in_flight
    let payload = json!({
        "stream_id": "cam_a",
        "algorithm_id": "detector",
        "pipeline_id": "p_slow_vlm",
        "input": {"score": 0.9, "detections": [{"label": "person", "score": 0.9, "box": [0,0,10,10]}]}
    });
    let r1: Value = client
        .post(format!("{base}/internal/trigger"))
        .bearer_auth("worker")
        .json(&payload)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r1["ok"], true);
    assert!(r1.get("skipped").is_none());

    let r2: Value = client
        .post(format!("{base}/internal/trigger"))
        .bearer_auth("worker")
        .json(&payload)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r2["ok"], true);
    assert_eq!(r2["skipped"], "in_flight");

    // 2. Single /api/v1/streams/multiplex request serves both streams in one response
    let mux_resp = client
        .post(format!("{base}/api/v1/streams/multiplex"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "streams": [
                {"id": "cam_a", "max_width": 640, "max_fps": 12.0, "quality": 68},
                {"id": "cam_b", "max_width": 640, "max_fps": 12.0, "quality": 68}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(mux_resp.status(), StatusCode::OK);
    assert_eq!(
        mux_resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap(),
        "application/x-omni-stream-mux"
    );
    let raw = mux_resp.bytes().await.unwrap();
    let text = String::from_utf8_lossy(&raw);
    assert!(text.contains("cam_a") && text.contains("cam_b"));

    tokio::time::sleep(Duration::from_millis(260)).await;
    assert_eq!(chat_calls.load(Ordering::SeqCst), 1);

    // After first run completes, a new trigger is accepted again
    let r3: Value = client
        .post(format!("{base}/internal/trigger"))
        .bearer_auth("worker")
        .json(&payload)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r3["ok"], true);
    assert!(r3.get("skipped").is_none());
}

#[tokio::test]
async fn alerts_evidence_semantic_search_flywheel_negative_memory_and_zero_shot() {
    let seen_prompts = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_c = seen_prompts.clone();
    let call_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let idx_c = call_idx.clone();

    let worker = serve(
        Router::new()
            .route(
                "/crop",
                post(|| async { Json(json!({"image": "AQIDBA=="})) }),
            )
            .route(
                "/chat",
                post(move |Json(body): Json<Value>| {
                    let seen_c = seen_c.clone();
                    let idx_c = idx_c.clone();
                    async move {
                        let txt = body["messages"]
                            .as_array()
                            .and_then(|msgs| msgs.iter().find(|m| m["role"] == "user"))
                            .and_then(|m| m["content"][0]["text"].as_str())
                            .unwrap_or("")
                            .to_owned();
                        seen_c.lock().unwrap().push(txt);
                        let n = idx_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if n == 0 {
                            Json(json!({
                                "text": "{\"confirmed\": false, \"description\": \"东门绿化带树影晃动误检\", \"reason\": \"风吹树影非人员入侵\", \"risk_level\": \"low\", \"confidence\": 0.92}",
                                "input_tokens": 120,
                                "output_tokens": 40
                            }))
                        } else {
                            Json(json!({
                                "text": "{\"confirmed\": true, \"description\": \"车间通道发现未戴安全帽人员\", \"reason\": \"清晰可见头部无安全帽\", \"risk_level\": \"high\", \"confidence\": 0.96}",
                                "input_tokens": 130,
                                "output_tokens": 45
                            }))
                        }
                    }
                }),
            ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_alert", "url": worker, "seen": now(), "capabilities": ["ollama", "onnx", "mock"]}),
        )
        .unwrap();
    app.db
        .put(
            "pipelines",
            &json!({
                "id": "review_pipe",
                "name": "复核测试",
                "nodes": [
                    {"id": "0", "type": "input"},
                    {"id": "1", "type": "roi_crop", "max_crops": 2, "pad_ratio": 0.15, "keep_full_image": true},
                    {"id": "2", "type": "vlm_analyze", "model": "ollama-qwen3-vl", "prompt": "复核画面异常"}
                ],
                "edges": [
                    {"source": "0", "target": "1"},
                    {"source": "1", "target": "2"}
                ]
            }),
        )
        .unwrap();

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();

    // 1. Run pipeline #1 (VLM filters false positive + saves full/crop/strip evidence + auto hard negative)
    let r1 = app
        .run(
            "review_pipe",
            json!({
                "stream_id": "cam_east",
                "stream_name": "东门通道",
                "algorithm_id": "yolo-industrial",
                "score": 0.62,
                "image": "AQIDBA==",
                "keyframes_strip": "AQIDBA==",
                "detections": [{"label": "person", "score": 0.62, "box": [10, 20, 80, 120]}]
            }),
            None,
        )
        .await
        .unwrap();
    let alert_id_1 = r1["alert_id"].as_str().unwrap().to_owned();
    assert_eq!(r1["triage_result"], "filtered");
    let full_url = r1["evidence"]["full"].as_str().unwrap();
    let strip_url = r1["evidence"]["strip"].as_str().unwrap();
    assert!(r1["evidence"]["crops"].as_array().unwrap().len() == 1);

    // Fetch saved evidence image with auth
    let ev_resp = client
        .get(format!("{base}{full_url}"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap();
    assert_eq!(ev_resp.status(), StatusCode::OK);
    assert_eq!(ev_resp.bytes().await.unwrap().as_ref(), &[1u8, 2, 3, 4]);
    let strip_resp = client
        .get(format!("{base}{strip_url}"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap();
    assert_eq!(strip_resp.status(), StatusCode::OK);

    // 2. Human triage marks alert_1 as false_positive with custom negative memory rule
    let triaged: Value = client
        .post(format!("{base}/api/v1/alerts/{alert_id_1}/triage"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "verdict": "false_positive",
            "note": "东门右下角广告牌人形图案不是真实人员",
            "add_to_negative_memory": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(triaged["status"], "false_positive");

    // 3. Run pipeline #2 on same stream -> negative memory must be injected into VLM prompt!
    let r2 = app
        .run(
            "review_pipe",
            json!({
                "stream_id": "cam_east",
                "stream_name": "东门通道",
                "algorithm_id": "yolo-industrial",
                "score": 0.78,
                "image": "AQIDBA==",
                "detections": [{"label": "no_helmet", "score": 0.78, "box": [15, 25, 90, 140]}]
            }),
            None,
        )
        .await
        .unwrap();
    assert_eq!(r2["triage_result"], "confirmed");
    {
        let prompts = seen_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        assert!(prompts[1].contains("历史防误报记忆"));
        assert!(prompts[1].contains("广告牌人形图案"));
    }

    // 4. Semantic search ("以文搜告警") finds the helmet alert
    let search_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"query": "未戴安全帽"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(search_res["total"].as_u64().unwrap() >= 1);
    assert_eq!(search_res["items"][0]["id"], r2["alert_id"]);

    // 5. Funnel stats reflect 2 screened, 2 reviewed, 1 filtered (50% reduction)
    let stats: Value = client
        .get(format!("{base}/api/v1/alerts/stats"))
        .header(header::COOKIE, admin_cookie(&app))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stats["vlm_reviewed"], 2);
    assert_eq!(stats["vlm_filtered"], 1);
    assert_eq!(stats["false_positive_reduction_rate"], 50.0);
    assert!(stats["vlm_tokens_total"].as_u64().unwrap() >= 335);

    // 6. Export YOLO, COCO, and VLM JSONL ZIP archives
    for fmt in ["yolo", "coco", "vlm_jsonl"] {
        let zip_resp = client
            .get(format!("{base}/api/v1/flywheel/export?format={fmt}"))
            .header(header::COOKIE, admin_cookie(&app))
            .send()
            .await
            .unwrap();
        assert_eq!(zip_resp.status(), StatusCode::OK);
        let bytes = zip_resp.bytes().await.unwrap();
        assert!(
            bytes.len() > 22 && &bytes[0..4] == b"PK\x03\x04",
            "invalid zip for {fmt}"
        );
    }

    // 7. Create a zero_shot stream without algorithm_id
    let zs_resp = client
        .post(format!("{base}/api/v1/streams"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({
            "id": "zs_cam",
            "name": "消防通道零样本巡检",
            "url": "synthetic",
            "detect_mode": "zero_shot",
            "zero_shot_prompt": "检查消防通道是否堵塞",
            "pipeline_id": "zero_shot_patrol",
            "fps": 1,
            "cooldown": 10,
            "threshold": 0.5
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(zs_resp.status(), StatusCode::OK);
    let zs_body: Value = zs_resp.json().await.unwrap();
    assert_eq!(zs_body["detect_mode"], "zero_shot");
    assert_eq!(zs_body["engine"], "zero_shot");
}

#[tokio::test]
async fn dual_track_auth_isolation_and_login_flow() {
    let app = new_app();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    // 1. Admin login issues 30-day HS256 JWT in HttpOnly cookie and response body
    let login_resp = client
        .post(format!("{base}/api/v1/auth/login"))
        .json(&json!({"username": "admin", "password": "admin123"}))
        .send()
        .await
        .unwrap();
    assert_eq!(login_resp.status(), StatusCode::OK);
    let set_cookie = login_resp
        .headers()
        .get(header::SET_COOKIE)
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    assert!(set_cookie.contains("omni_session="));
    assert!(set_cookie.contains("HttpOnly"));
    assert!(set_cookie.contains(&format!("Max-Age={}", auth::DEFAULT_SESSION_TTL_SEC)));
    let cookie_pair = set_cookie.split(';').next().unwrap().to_owned();
    let login_body: Value = login_resp.json().await.unwrap();
    let jwt = login_body["token"].as_str().unwrap().to_owned();
    assert_eq!(jwt.split('.').count(), 3);
    assert_eq!(login_body["token_type"], "Bearer");
    assert_eq!(login_body["expires_in"], auth::DEFAULT_SESSION_TTL_SEC);
    assert_eq!(cookie_pair, format!("omni_session={jwt}"));

    // 2. Session cookie and Bearer JWT both work on /api/v1/auth/me and /api/v1/jobs
    let me: Value = client
        .get(format!("{base}/api/v1/auth/me"))
        .header(header::COOKIE, &cookie_pair)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(me["username"], "admin");

    let jobs_resp = client
        .get(format!("{base}/api/v1/jobs"))
        .header(header::COOKIE, &cookie_pair)
        .send()
        .await
        .unwrap();
    assert_eq!(jobs_resp.status(), StatusCode::OK);
    assert!(jobs_resp.json::<Value>().await.unwrap().is_array());

    let me_bearer: Value = client
        .get(format!("{base}/api/v1/auth/me"))
        .bearer_auth(&jwt)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(me_bearer["username"], "admin");

    // 3. Session cookie and admin JWT MUST NOT work on /open/v1/* or /v1/* (no unified API key!)
    let open_with_cookie = client
        .get(format!("{base}/v1/models"))
        .header(header::COOKIE, &cookie_pair)
        .send()
        .await
        .unwrap();
    assert_eq!(open_with_cookie.status(), StatusCode::UNAUTHORIZED);
    let open_with_jwt = client
        .get(format!("{base}/v1/models"))
        .bearer_auth(&jwt)
        .send()
        .await
        .unwrap();
    assert_eq!(open_with_jwt.status(), StatusCode::UNAUTHORIZED);

    // 4. Admin password MUST NOT work as Bearer token on /v1/models or /api/v1/models
    let global_attempt = client
        .get(format!("{base}/v1/models"))
        .bearer_auth("admin123")
        .send()
        .await
        .unwrap();
    assert_eq!(global_attempt.status(), StatusCode::UNAUTHORIZED);

    // 5. App key MUST NOT work on /api/v1/* admin endpoints
    let app_k = test_app_key(&app, &["chat", "streams:read"], Some("tenant-a"));
    let admin_with_app_key = client
        .get(format!("{base}/api/v1/apps"))
        .bearer_auth(&app_k)
        .send()
        .await
        .unwrap();
    assert_eq!(admin_with_app_key.status(), StatusCode::UNAUTHORIZED);

    // 6. Logout invalidates the session immediately
    let logout_resp = client
        .post(format!("{base}/api/v1/auth/logout"))
        .header(header::COOKIE, &cookie_pair)
        .send()
        .await
        .unwrap();
    assert_eq!(logout_resp.status(), StatusCode::OK);
    let me_after = client
        .get(format!("{base}/api/v1/auth/me"))
        .header(header::COOKIE, &cookie_pair)
        .send()
        .await
        .unwrap();
    assert_eq!(me_after.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn app_self_service_apply_approve_claim_and_open_apis() {
    let app = new_app();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    // 1. Business team submits self-service key application (no auth needed)
    let applied: Value = client
        .post(format!("{base}/open/v1/apps/apply"))
        .json(&json!({
            "name": "安防中台",
            "applicant": "李四",
            "tenant_id": "park-a",
            "scopes": ["streams:read", "streams:write", "alerts:read", "alerts:write", "webhooks:manage", "jobs"],
            "qps": 50,
            "reason": "对接园区摄像头与告警"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let req_id = applied["request_id"].as_str().unwrap().to_owned();
    let claim_secret = applied["claim_secret"].as_str().unwrap().to_owned();
    assert_eq!(applied["status"], "pending");

    // 2. Claiming before approval returns pending without key
    let pre_claim: Value = client
        .post(format!("{base}/open/v1/apps/claim"))
        .json(&json!({"request_id": req_id, "claim_secret": claim_secret}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(pre_claim["status"], "pending");
    assert!(pre_claim.get("key").is_none());

    // 3. Admin approves the request
    let approved: Value = client
        .post(format!("{base}/api/v1/app-requests/{req_id}/approve"))
        .header(header::COOKIE, &cookie)
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let app_id = approved["app"]["id"].as_str().unwrap().to_owned();

    // 4. Applicant claims the key ONCE
    let claimed: Value = client
        .post(format!("{base}/open/v1/apps/claim"))
        .json(&json!({"request_id": req_id, "claim_secret": claim_secret}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(claimed["status"], "approved");
    let app_key = claimed["key"].as_str().unwrap().to_owned();
    assert!(app_key.starts_with("omni-"));

    // 5. Second claim MUST NOT reveal plaintext key again
    let second_claim: Value = client
        .post(format!("{base}/open/v1/apps/claim"))
        .json(&json!({"request_id": req_id, "claim_secret": claim_secret}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(second_claim["status"], "claimed");
    assert!(second_claim.get("key").is_none());

    // 6. Use the dedicated app key on /open/v1/streams with Idempotency-Key & metadata
    let create_stream_body = json!({
        "id": "cam-park-a-1",
        "name": "北门入口",
        "url": "sample://cctv_pedestrians.mp4",
        "algorithm_id": "yolo-industrial",
        "pipeline_id": "security",
        "external_id": "BIZ-CAM-88",
        "metadata": {"building": "B2"}
    });
    let s1 = client
        .post(format!("{base}/open/v1/streams"))
        .bearer_auth(&app_key)
        .header("Idempotency-Key", "idem-stream-1")
        .json(&create_stream_body)
        .send()
        .await
        .unwrap();
    assert_eq!(s1.status(), StatusCode::OK);
    assert!(s1.headers().get("x-ratelimit-limit").is_some());
    assert!(s1.headers().get("x-ratelimit-remaining").is_some());
    let s1_json: Value = s1.json().await.unwrap();
    assert_eq!(s1_json["tenant_id"], "park-a");
    assert_eq!(s1_json["external_id"], "BIZ-CAM-88");

    // 7. Replaying same Idempotency-Key + same body returns Idempotency-Replayed: true
    let s2 = client
        .post(format!("{base}/open/v1/streams"))
        .bearer_auth(&app_key)
        .header("Idempotency-Key", "idem-stream-1")
        .json(&create_stream_body)
        .send()
        .await
        .unwrap();
    assert_eq!(s2.status(), StatusCode::OK);
    assert_eq!(s2.headers().get("idempotency-replayed").unwrap(), "true");

    // 8. Same Idempotency-Key with DIFFERENT body returns 409 Conflict
    let mut diff_body = create_stream_body.clone();
    diff_body["name"] = json!("南门入口");
    let s3 = client
        .post(format!("{base}/open/v1/streams"))
        .bearer_auth(&app_key)
        .header("Idempotency-Key", "idem-stream-1")
        .json(&diff_body)
        .send()
        .await
        .unwrap();
    assert_eq!(s3.status(), StatusCode::CONFLICT);

    // 9. Another tenant's app key MUST be isolated from park-a's stream
    let tenant_b_key = test_app_key(&app, &["streams:read", "alerts:read"], Some("park-b"));
    let cross_get = client
        .get(format!("{base}/open/v1/streams/cam-park-a-1"))
        .bearer_auth(&tenant_b_key)
        .send()
        .await
        .unwrap();
    assert_eq!(cross_get.status(), StatusCode::FORBIDDEN);

    // 10. Dual-key smooth rotation keeps old key valid during grace period
    let rotated: Value = client
        .post(format!("{base}/api/v1/apps/{app_id}/rotate"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"grace_period_sec": 3600}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rotated["has_secondary_key"], true);
    let new_key = rotated["key"].as_str().unwrap().to_owned();
    assert_eq!(
        client
            .get(format!("{base}/open/v1/streams/cam-park-a-1"))
            .bearer_auth(&app_key)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        client
            .get(format!("{base}/open/v1/streams/cam-park-a-1"))
            .bearer_auth(&new_key)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );

    // 11. Per-app usage endpoint returns recorded calls
    let usage: Value = client
        .get(format!("{base}/open/v1/usage"))
        .bearer_auth(&new_key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["app_id"], app_id);
    assert!(!usage["daily"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn signed_evidence_urls_cors_and_complete_openapi() {
    let app = new_app();
    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();

    // Save an evidence image and alert for tenant-x
    let alert_id = "al_sig_test";
    let ev_rel = app
        .artifacts
        .save_evidence_bytes(alert_id, "annotated.jpg", &[9, 8, 7, 6])
        .unwrap();
    app.db
        .put(
            "alerts",
            &json!({
                "id": alert_id,
                "run_id": "r1",
                "pipeline_id": "security",
                "tenant_id": "tenant-x",
                "external_id": "EXT-999",
                "status": "pending",
                "triage_result": "confirmed",
                "risk_level": "high",
                "created": now(),
                "evidence": {"annotated": ev_rel},
            }),
        )
        .unwrap();

    // Request alert via open API -> automatically enriched with signed evidence_urls
    let key_x = test_app_key(&app, &["alerts:read"], Some("tenant-x"));
    let alert: Value = client
        .get(format!("{base}/open/v1/alerts/{alert_id}"))
        .bearer_auth(&key_x)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let signed_url = alert["evidence_urls"]["annotated"].as_str().unwrap();
    assert!(signed_url.contains("exp=") && signed_url.contains("sig="));

    // Fetch signed URL WITHOUT any Authorization header or Cookie -> 200 OK!
    let dl = client
        .get(format!("{base}{signed_url}"))
        .send()
        .await
        .unwrap();
    assert_eq!(dl.status(), StatusCode::OK);
    assert_eq!(dl.bytes().await.unwrap().as_ref(), &[9u8, 8, 7, 6]);

    // Tampered signature -> 401 Unauthorized
    let tampered = format!("{signed_url}0");
    let bad_dl = client
        .get(format!("{base}{tampered}"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_dl.status(), StatusCode::UNAUTHORIZED);

    // CORS preflight on /open/v1/alerts succeeds for localhost origin
    let preflight = client
        .request(reqwest::Method::OPTIONS, format!("{base}/open/v1/alerts"))
        .header("Origin", "http://localhost:5173")
        .header("Access-Control-Request-Method", "GET")
        .header(
            "Access-Control-Request-Headers",
            "authorization,idempotency-key",
        )
        .send()
        .await
        .unwrap();
    assert!(preflight.status().is_success());
    assert_eq!(
        preflight
            .headers()
            .get("access-control-allow-origin")
            .unwrap(),
        "http://localhost:5173"
    );

    // OpenAPI 3.1 includes all major open business endpoints
    let spec: Value = client
        .get(format!("{base}/openapi.json"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let paths = spec["paths"].as_object().unwrap();
    for required in [
        "/open/v1/apps/apply",
        "/open/v1/apps/claim",
        "/open/v1/streams",
        "/open/v1/devices",
        "/open/v1/alerts",
        "/open/v1/alerts/{id}/triage",
        "/open/v1/evidence/{alert_id}/{filename}",
        "/open/v1/webhooks",
        "/open/v1/deliveries/retry-failed",
        "/open/v1/usage",
    ] {
        assert!(
            paths.contains_key(required),
            "missing OpenAPI path {required}"
        );
    }
}

#[tokio::test]
async fn self_contained_stream_modes_and_hybrid_compounding() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let app = new_app();
    let vlm_calls = Arc::new(AtomicUsize::new(0));
    let crop_calls = Arc::new(AtomicUsize::new(0));
    let last_chat_images = Arc::new(Mutex::new(0usize));
    let vlm_confirm_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let vlm_conf_bits = Arc::new(std::sync::atomic::AtomicU64::new(0.85_f64.to_bits()));

    let vc = vlm_calls.clone();
    let cc = crop_calls.clone();
    let lci = last_chat_images.clone();
    let vcf = vlm_confirm_flag.clone();
    let vcb = vlm_conf_bits.clone();

    let mock_worker = Router::new()
        .route(
            "/chat",
            post(move |Json(req): Json<Value>| {
                let vc = vc.clone();
                let lci = lci.clone();
                let vcf = vcf.clone();
                let vcb = vcb.clone();
                async move {
                    vc.fetch_add(1, Ordering::SeqCst);
                    let img_cnt = req["messages"]
                        .as_array()
                        .and_then(|msgs| msgs.iter().find(|m| m["role"] == "user"))
                        .and_then(|m| m["content"].as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter(|b| b["type"].as_str() == Some("image_url"))
                                .count()
                        })
                        .unwrap_or(0);
                    *lci.lock().unwrap() = img_cnt;
                    let confirmed = vcf.load(Ordering::SeqCst);
                    let conf = f64::from_bits(vcb.load(Ordering::SeqCst));
                    Json(json!({
                        "text": json!({
                            "confirmed": confirmed,
                            "confidence": conf,
                            "risk_level": if confirmed { "high" } else { "low" },
                            "description": if confirmed { "确认存在异常" } else { "背景反光误报" },
                            "reason": "mock vlm"
                        }).to_string(),
                        "input_tokens": 20,
                        "output_tokens": 12
                    }))
                }
            }),
        )
        .route(
            "/crop",
            post(move |Json(_req): Json<Value>| {
                let cc = cc.clone();
                async move {
                    cc.fetch_add(1, Ordering::SeqCst);
                    Json(json!({"image": "QQ=="}))
                }
            }),
        )
        .route(
            "/streams/start",
            post(|| async { Json(json!({"ok": true})) }),
        )
        .route(
            "/streams/stop",
            post(|| async { Json(json!({"ok": true})) }),
        );

    let worker_url = serve(mock_worker).await;
    app.db
        .put(
            "nodes",
            &json!({
                "id": "w-self",
                "url": worker_url,
                "seen": now(),
                "load": 0.1,
                "devices": [{"kind": "cpu", "name": "CPU", "free_mb": 4096}],
                "plugins": ["object_detect", "ppe_safety", "fire_smoke"],
                "capabilities": {"engines": {"onnx": "native"}}
            }),
        )
        .unwrap();

    // Register a mock VLM model routed to our mock worker
    app.db
        .put(
            "models",
            &json!({
                "id": "test-vlm",
                "name": "Test VLM",
                "engine": "mock",
                "type": "vlm",
                "disabled": false,
                "created": now()
            }),
        )
        .unwrap();

    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    // 1. Create small_only stream WITHOUT pipeline_id or algorithm_id
    let r = client
        .post(format!("{base}/api/v1/streams"))
        .header(header::COOKIE, &cookie)
        .json(&json!({
            "id": "s-small-only",
            "name": "纯小模型流",
            "url": "synthetic",
            "analysis_mode": "small_only",
            "engine_config": {"engine": "onnx", "weight": "weights/yolov8n.onnx", "device": "cpu"},
            "plugins": [{"plugin": "object_detect", "enabled": true, "classes": ["person"]}],
            "fps": 2.0,
            "threshold": 0.3,
            "cooldown": 5.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r.status(),
        StatusCode::OK,
        "small_only stream create failed"
    );
    let small_stream: Value = r.json().await.unwrap();
    assert_eq!(small_stream["analysis_mode"], "small_only");
    assert_eq!(small_stream["pipeline_id"], "");

    let small_out = app
        .execute_stream_trigger(
            &small_stream,
            json!({
                "image": "QQ==",
                "score": 0.65,
                "detections": [{"label": "person", "score": 0.65, "box": [10, 10, 80, 120], "plugin": "object_detect"}],
                "stream_id": "s-small-only",
                "stream_name": "纯小模型流"
            }),
        )
        .await
        .unwrap();
    assert_eq!(small_out["filtered"], false);
    assert_eq!(small_out["trigger_route"], "small_only");
    assert_eq!(small_out["triage_result"], "direct_confirmed");
    assert_eq!(vlm_calls.load(Ordering::SeqCst), 0);

    // 2. Hybrid stream: gray_zone + all evidence + vlm_veto
    let r_hyb = client
        .post(format!("{base}/api/v1/streams"))
        .header(header::COOKIE, &cookie)
        .json(&json!({
            "id": "s-hybrid-gz",
            "name": "灰区协同流",
            "url": "synthetic",
            "analysis_mode": "hybrid",
            "engine_config": {"engine": "onnx", "weight": "weights/yolov8n.onnx", "device": "cpu"},
            "plugins": [
                {"plugin": "ppe_safety", "enabled": true, "classes": ["no_helmet"]},
                {"plugin": "fire_smoke", "enabled": true, "classes": ["fire", "smoke"]}
            ],
            "vlm_review": {
                "model": "test-vlm",
                "trigger_strategy": "gray_zone",
                "low_threshold": 0.35,
                "high_threshold": 0.80,
                "evidence_mode": "all",
                "max_crops": 2,
                "pad_ratio": 0.15,
                "decision_mode": "vlm_veto"
            },
            "fps": 2.0,
            "threshold": 0.35,
            "cooldown": 5.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_hyb.status(),
        StatusCode::OK,
        "hybrid stream create failed"
    );
    let hyb_stream: Value = r_hyb.json().await.unwrap();

    // 2a. Low score (<0.35) -> dropped without calling VLM
    let drop_out = app
        .execute_stream_trigger(
            &hyb_stream,
            json!({"image": "QQ==", "score": 0.20, "detections": [], "stream_id": "s-hybrid-gz"}),
        )
        .await
        .unwrap();
    assert_eq!(drop_out["filtered"], true);
    assert_eq!(drop_out["trigger_route"], "gray_zone_drop");
    assert_eq!(vlm_calls.load(Ordering::SeqCst), 0);

    // 2b. High score (>=0.80) -> direct_confirmed without calling VLM
    let high_out = app
        .execute_stream_trigger(
            &hyb_stream,
            json!({
                "image": "QQ==",
                "score": 0.92,
                "detections": [{"label": "no_helmet", "score": 0.92, "box": [10, 10, 60, 80]}],
                "stream_id": "s-hybrid-gz"
            }),
        )
        .await
        .unwrap();
    assert_eq!(high_out["filtered"], false);
    assert_eq!(high_out["trigger_route"], "gray_zone_direct");
    assert_eq!(high_out["triage_result"], "direct_confirmed");
    assert_eq!(vlm_calls.load(Ordering::SeqCst), 0);

    // 2c. Gray zone (0.55) with VLM confirmed=false -> filtered by vlm_veto, crops + strip sent (3 images total)
    vlm_confirm_flag.store(false, Ordering::SeqCst);
    let gz_out = app
        .execute_stream_trigger(
            &hyb_stream,
            json!({
                "image": "QQ==",
                "keyframes_strip": "QQ==",
                "score": 0.55,
                "detections": [{"label": "fire", "score": 0.55, "box": [10, 10, 60, 80]}],
                "stream_id": "s-hybrid-gz"
            }),
        )
        .await
        .unwrap();
    assert_eq!(gz_out["filtered"], true);
    assert_eq!(gz_out["trigger_route"], "gray_zone_vlm");
    assert_eq!(gz_out["triage_result"], "filtered");
    assert_eq!(vlm_calls.load(Ordering::SeqCst), 1);
    assert_eq!(crop_calls.load(Ordering::SeqCst), 1);
    assert_eq!(*last_chat_images.lock().unwrap(), 3); // full + 1 crop + strip

    // 3. Hybrid vlm_enhance retains alert even when VLM returns confirmed=false
    let mut enhance_stream = hyb_stream.clone();
    enhance_stream["vlm_review"]["trigger_strategy"] = json!("always");
    enhance_stream["vlm_review"]["evidence_mode"] = json!("full");
    enhance_stream["vlm_review"]["decision_mode"] = json!("vlm_enhance");
    let enh_out = app
        .execute_stream_trigger(
            &enhance_stream,
            json!({
                "image": "QQ==",
                "keyframes_strip": "QQ==",
                "score": 0.55,
                "detections": [{"label": "fire", "score": 0.55, "box": [10, 10, 60, 80]}],
                "stream_id": "s-hybrid-gz"
            }),
        )
        .await
        .unwrap();
    assert_eq!(enh_out["filtered"], false);
    assert_eq!(enh_out["confirmed"], true);
    assert_eq!(enh_out["vlm_raw_confirmed"], false);
    assert_eq!(*last_chat_images.lock().unwrap(), 1); // full only (no crop, no strip)

    // 4. Hybrid consensus decision fusion
    vlm_confirm_flag.store(true, Ordering::SeqCst);
    vlm_conf_bits.store(0.90_f64.to_bits(), Ordering::SeqCst);
    let mut cons_stream = hyb_stream.clone();
    cons_stream["vlm_review"]["trigger_strategy"] = json!("by_label");
    cons_stream["vlm_review"]["trigger_labels"] = json!(["fire"]);
    cons_stream["vlm_review"]["evidence_mode"] = json!("full");
    cons_stream["vlm_review"]["decision_mode"] = json!("consensus");
    cons_stream["vlm_review"]["vlm_weight"] = json!(0.6);
    cons_stream["vlm_review"]["consensus_threshold"] = json!(0.80);

    // Non-matching label -> direct confirmed without VLM
    let before_calls = vlm_calls.load(Ordering::SeqCst);
    let direct_lbl = app
        .execute_stream_trigger(
            &cons_stream,
            json!({
                "image": "QQ==",
                "score": 0.70,
                "detections": [{"label": "no_helmet", "score": 0.70, "box": [10, 10, 60, 80]}],
                "stream_id": "s-hybrid-gz"
            }),
        )
        .await
        .unwrap();
    assert_eq!(direct_lbl["trigger_route"], "label_direct");
    assert_eq!(vlm_calls.load(Ordering::SeqCst), before_calls);

    // Matching label "fire": fused = 0.4 * 0.75 + 0.6 * 0.90 = 0.84 >= 0.80 -> confirmed
    let cons_ok = app
        .execute_stream_trigger(
            &cons_stream,
            json!({
                "image": "QQ==",
                "score": 0.75,
                "detections": [{"label": "fire", "score": 0.75, "box": [10, 10, 60, 80]}],
                "stream_id": "s-hybrid-gz"
            }),
        )
        .await
        .unwrap();
    assert_eq!(cons_ok["trigger_route"], "label_vlm");
    assert_eq!(cons_ok["filtered"], false);
    assert!((cons_ok["fused_score"].as_f64().unwrap() - 0.84).abs() < 1e-4);

    // 5. Large-only stream creation & direct execution
    let r_lg = client
        .post(format!("{base}/api/v1/streams"))
        .header(header::COOKIE, &cookie)
        .json(&json!({
            "id": "s-large-only",
            "name": "纯大模型巡检流",
            "url": "synthetic",
            "analysis_mode": "large_only",
            "vlm_review": {
                "model": "test-vlm",
                "prompt": "检查消防通道是否畅通",
                "evidence_mode": "full_and_temporal"
            },
            "fps": 1.0,
            "threshold": 0.5,
            "cooldown": 10.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_lg.status(),
        StatusCode::OK,
        "large_only stream create failed"
    );
    let lg_stream: Value = r_lg.json().await.unwrap();
    let lg_out = app
        .execute_stream_trigger(
            &lg_stream,
            json!({"image": "QQ==", "keyframes_strip": "QQ==", "stream_id": "s-large-only"}),
        )
        .await
        .unwrap();
    assert_eq!(lg_out["trigger_route"], "large_only");
    assert_eq!(lg_out["confirmed"], true);
    assert_eq!(lg_out["filtered"], false);
}

#[tokio::test]
async fn alert_semantic_search_respects_negation_and_normalized_scores() {
    let app = new_app();
    let wearing = json!({
        "id": "al_wearing",
        "stream_id": "s_test",
        "stream_name": "提测前端",
        "pipeline_id": "security",
        "created": now(),
        "triage_result": "confirmed",
        "status": "confirmed",
        "risk_level": "high",
        "small_model": {
            "score": 0.91,
            "detections": [{"label": "person", "score": 0.91}]
        },
        "vlm_review": {
            "model": "ollama-qwen3-vl",
            "confirmed": true,
            "description": "画面中检测到一名佩戴黄色安全帽和橙色反光背心的工人，位于建筑内部的空旷区域。",
            "reason": "",
            "latency_ms": 1200,
            "input_tokens": 1000,
            "output_tokens": 50
        }
    });
    let no_helmet = json!({
        "id": "al_no_helmet",
        "stream_id": "s_test",
        "stream_name": "东门通道",
        "pipeline_id": "security",
        "created": now(),
        "triage_result": "confirmed",
        "status": "pending",
        "risk_level": "high",
        "small_model": {
            "score": 0.88,
            "detections": [{"label": "no_helmet", "score": 0.88}]
        },
        "vlm_review": {
            "model": "ollama-qwen3-vl",
            "confirmed": true,
            "description": "东门通道发现一名未戴安全帽的作业人员。",
            "reason": "头部清晰可见未佩戴防护帽",
            "latency_ms": 1100,
            "input_tokens": 900,
            "output_tokens": 40
        }
    });
    let scratch = json!({
        "id": "al_scratch",
        "stream_id": "s_line",
        "stream_name": "产线工位1",
        "pipeline_id": "qc",
        "created": now(),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "medium",
        "small_model": {
            "score": 0.82,
            "detections": [{"label": "scratch", "score": 0.82}]
        },
        "vlm_review": null
    });
    for a in [&wearing, &no_helmet, &scratch] {
        app.db.put("alerts", a).unwrap();
        app.index_alert_record(a).unwrap();
    }

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    // 1. Searching "未带安全帽" (negated + typo) MUST match al_no_helmet only, NOT al_wearing
    let res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "未带安全帽"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(res["total"], 1, "unexpected hits: {res}");
    assert_eq!(res["items"][0]["id"], "al_no_helmet");
    let score = res["items"][0]["search_score"].as_f64().unwrap();
    assert!(
        (0.80..=1.0).contains(&score),
        "expected normalized 0..1 score, got {score}"
    );

    // 2. Searching "佩戴黄色安全帽" MUST match al_wearing only, NOT al_no_helmet
    let pos_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "佩戴黄色安全帽"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(pos_res["total"], 1, "unexpected pos hits: {pos_res}");
    assert_eq!(pos_res["items"][0]["id"], "al_wearing");

    // 3. Searching "未穿反光衣" MUST NOT match worker wearing 橙色反光背心
    let vest_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "未穿反光衣"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(vest_res["total"], 0, "unexpected vest hits: {vest_res}");

    // 4. Searching Chinese localized detection label "划痕" matches small_only "scratch" alert
    let qc_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "划痕"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(qc_res["total"], 1, "unexpected scratch hits: {qc_res}");
    assert_eq!(qc_res["items"][0]["id"], "al_scratch");

    // 5. Pruned alerts are lazily cleaned from ALERTS_KB_ID on search
    assert!(app.db.delete("alerts", "al_no_helmet").unwrap());
    let after_del: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "未带安全帽"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after_del["total"], 0);
    let remaining_docs = omni_kb::VectorStore::documents(
        &omni_kb::SqliteHybridVectorStore(app.db.clone()),
        alerts::ALERTS_KB_ID,
    )
    .unwrap();
    assert!(
        !remaining_docs.iter().any(|d| d["id"] == "al_no_helmet"),
        "stale alert document should be pruned from ALERTS_KB_ID"
    );
}

#[tokio::test]
async fn alert_semantic_search_uses_llm_rerank_and_polarity_guard() {
    let worker = serve(
        Router::new().route(
            "/chat",
            post(|Json(body): Json<Value>| async move {
                let prompt = body["messages"][0]["content"].as_str().unwrap_or("");
                if prompt.contains("有人在走动") {
                    Json(json!({
                        "text": "{\"results\":[{\"id\":\"al_moving\",\"match\":true,\"score\":0.91,\"reason\":\"工人存在连续位移\"}]}",
                        "input_tokens": 80,
                        "output_tokens": 30
                    }))
                } else {
                    // Simulate a weak LLM falsely matching a helmet-wearing worker for "未带安全帽"
                    Json(json!({
                        "text": "{\"results\":[{\"id\":\"al_moving\",\"match\":true,\"score\":0.88,\"reason\":\"误判测试\"}]}",
                        "input_tokens": 80,
                        "output_tokens": 30
                    }))
                }
            }),
        ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_rerank", "url": worker, "seen": now(), "capabilities": ["ollama"]}),
        )
        .unwrap();

    let moving = json!({
        "id": "al_moving",
        "stream_id": "s_test",
        "stream_name": "提测前端",
        "pipeline_id": "security",
        "created": now(),
        "triage_result": "confirmed",
        "status": "confirmed",
        "risk_level": "high",
        "small_model": {
            "score": 0.86,
            "detections": [{"label": "person", "score": 0.86}]
        },
        "vlm_review": {
            "model": "ollama-qwen3-vl",
            "confirmed": true,
            "description": "画面中检测到一名佩戴黄色安全帽和橙色反光背心的工人，工人在T-0s时出现且在T-3s和T-6s时有明显移动。",
            "reason": "",
            "latency_ms": 1200,
            "input_tokens": 1000,
            "output_tokens": 50
        }
    });
    app.db.put("alerts", &moving).unwrap();
    app.index_alert_record(&moving).unwrap();

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    // 1. Paraphrased semantic query succeeds via explicit LLM rerank
    let res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "画面里有人在走动", "rerank": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(res["search_mode"], "llm_rerank");
    assert_eq!(res["total"], 1);
    assert_eq!(res["items"][0]["id"], "al_moving");
    assert_eq!(res["items"][0]["search_score"], 0.91);
    assert_eq!(res["items"][0]["search_reason"], "工人存在连续位移");

    // 2. Explicit polarity contradiction guard still rejects "未带安全帽" even if LLM hallucinates
    let neg_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "未带安全帽", "rerank": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(neg_res["search_mode"], "llm_rerank");
    assert_eq!(
        neg_res["total"], 0,
        "polarity guard should reject contradiction: {neg_res}"
    );
}

#[tokio::test]
async fn alert_semantic_search_caches_rerank_and_cools_down_failing_llm() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_srv = calls.clone();
    let worker = serve(Router::new().route(
        "/chat",
        post(move |Json(body): Json<Value>| {
            let calls_inner = calls_srv.clone();
            async move {
                calls_inner.fetch_add(1, Ordering::SeqCst);
                let prompt = body["messages"][0]["content"].as_str().unwrap_or("");
                if prompt.contains("触发故障") {
                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "down"})));
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "text": "{\"results\":[{\"id\":\"al_cache_1\",\"match\":true,\"score\":0.93,\"reason\":\"命中缓存测试\"}]}",
                        "input_tokens": 50,
                        "output_tokens": 20
                    })),
                )
            }
        }),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_cache", "url": worker, "seen": now(), "capabilities": ["ollama"]}),
        )
        .unwrap();
    let rec = json!({
        "id": "al_cache_1",
        "stream_id": "s_cache",
        "stream_name": "仓库入口",
        "pipeline_id": "security",
        "created": now(),
        "triage_result": "confirmed",
        "status": "pending",
        "risk_level": "high",
        "small_model": {"score": 0.9, "detections": [{"label": "person", "score": 0.9}]},
        "vlm_review": {
            "model": "ollama-qwen3-vl",
            "confirmed": true,
            "description": "仓库入口检测到人员走动并搬运货物。",
            "reason": ""
        }
    });
    app.db.put("alerts", &rec).unwrap();
    app.index_alert_record(&rec).unwrap();

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    // 1. Repeated identical search hits RerankCache without hitting /chat a second time.
    for _ in 0..2 {
        let r: Value = client
            .post(format!("{base}/api/v1/alerts/search"))
            .header(header::COOKIE, &cookie)
            .json(&json!({"query": "仓库有人搬运", "rerank": true}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r["search_mode"], "llm_rerank");
        assert_eq!(r["total"], 1);
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "second search should hit rerank cache"
    );

    // 2. Upstream LLM error falls back to lexical_hybrid and puts model into cooldown.
    let fail_r: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "触发故障", "rerank": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fail_r["search_mode"], "lexical_hybrid");
    let calls_after_fail = calls.load(Ordering::SeqCst);
    assert!(
        calls_after_fail >= 2,
        "failing search should attempt /chat at least once"
    );

    // Next distinct query during cooldown skips /chat immediately and uses lexical_hybrid.
    let cooled: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "仓库入口人员", "rerank": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cooled["search_mode"], "lexical_hybrid");
    assert_eq!(cooled["total"], 1);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        calls_after_fail,
        "cooldown should skip failing LLM"
    );
}

#[tokio::test]
async fn visual_search_matches_color_clothing_phone_and_rejects_wrong_color() {
    let app = new_app();
    let ts = now();

    let white_and_phone = json!({
        "id": "al_white_phone",
        "stream_id": "cam_office",
        "stream_name": "办公区通道",
        "pipeline_id": "security",
        "created": ts,
        "triage_result": "confirmed",
        "status": "pending",
        "risk_level": "medium",
        "small_model": {
            "score": 0.91,
            "detections": [
                {"label": "person", "score": 0.91},
                {"label": "cell phone", "score": 0.84}
            ]
        },
        "visual_index": {
            "objects": ["person", "cell phone"],
            "object_zh": ["人", "手机"],
            "colors": ["白色", "黑色"],
            "person_attributes": [
                {"upper_color": "白色", "lower_color": "黑色", "has_phone": true, "has_bag": false}
            ],
            "tags": ["人", "手机", "白色衣服", "白色上衣", "白衣", "黑色裤子", "手持手机"],
            "caption": "画面中可见1人（穿白色上衣、黑色下装，疑似手持手机），可见物体：人、手机"
        },
        "vlm_review": null
    });
    let black_and_phone = json!({
        "id": "al_black_phone",
        "stream_id": "cam_office",
        "stream_name": "办公区通道",
        "pipeline_id": "security",
        "created": ts.saturating_sub(30),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {
            "score": 0.72,
            "detections": [
                {"label": "person", "score": 0.72},
                {"label": "cell phone", "score": 0.65}
            ]
        },
        "visual_index": {
            "objects": ["person", "cell phone"],
            "object_zh": ["人", "手机"],
            "colors": ["黑色"],
            "person_attributes": [
                {"upper_color": "黑色", "lower_color": "黑色", "has_phone": true, "has_bag": false}
            ],
            "tags": ["人", "手机", "黑色衣服", "黑色上衣", "黑衣", "手持手机"],
            "caption": "画面中可见1人（穿黑色上衣、黑色下装，疑似手持手机），可见物体：人、手机"
        },
        "vlm_review": null
    });
    let white_only = json!({
        "id": "al_white_only",
        "stream_id": "cam_gate",
        "stream_name": "园区大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(60),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {
            "score": 0.63,
            "detections": [{"label": "person", "score": 0.63}]
        },
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色", "蓝色"],
            "person_attributes": [
                {"upper_color": "白色", "lower_color": "蓝色", "has_phone": false, "has_bag": false}
            ],
            "tags": ["人", "白色衣服", "白色上衣", "白衣", "蓝色裤子"],
            "caption": "画面中可见1人（穿白色上衣、蓝色下装），可见物体：人"
        },
        "vlm_review": null
    });
    let layered_jacket = json!({
        "id": "al_layered_white",
        "stream_id": "cam_gate",
        "stream_name": "园区大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(90),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {
            "score": 0.68,
            "detections": [{"label": "person", "score": 0.68}]
        },
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["黑色", "白色"],
            "person_attributes": [
                {"upper_color": "黑色", "secondary_upper_color": "白色", "lower_color": "黑色", "has_phone": false, "has_bag": false}
            ],
            "tags": ["人", "黑色上衣", "白色内搭"],
            "caption": "画面中可见1人（穿黑色外套、白色内搭）"
        },
        "vlm_review": null
    });
    for a in [
        &white_and_phone,
        &black_and_phone,
        &white_only,
        &layered_jacket,
    ] {
        app.db.put("alerts", a).unwrap();
        app.index_alert_record(a).unwrap();
    }

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    // 1. "白色衣服" / "穿白衣" / "白T恤" must hit white_and_phone, white_only & layered_jacket (secondary_upper_color), NEVER black_and_phone
    for q in ["白色衣服", "穿白衣", "白T恤"] {
        let res: Value = client
            .post(format!("{base}/api/v1/alerts/search"))
            .header(header::COOKIE, &cookie)
            .json(&json!({"query": q, "rerank": false}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(res["search_mode"], "visual_hybrid");
        assert_eq!(res["visual_indexed"], 4);
        assert!(res["latency_ms"].as_u64().is_some());
        let ids: Vec<&str> = res["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|x| x["id"].as_str())
            .collect();
        assert!(
            ids.contains(&"al_white_phone"),
            "query {q} missed al_white_phone: {res}"
        );
        assert!(
            ids.contains(&"al_white_only"),
            "query {q} missed al_white_only: {res}"
        );
        assert!(
            ids.contains(&"al_layered_white"),
            "query {q} missed al_layered_white: {res}"
        );
        assert!(
            !ids.contains(&"al_black_phone"),
            "query {q} falsely matched black shirt: {res}"
        );
        assert!(
            res["items"][0]["search_reason"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "missing search_reason for {q}: {res}"
        );
    }

    // 2. "手机" hits phone alerts only
    let phone_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "手机"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let phone_ids: Vec<&str> = phone_res["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["id"].as_str())
        .collect();
    assert!(phone_ids.contains(&"al_white_phone"));
    assert!(phone_ids.contains(&"al_black_phone"));
    assert!(!phone_ids.contains(&"al_white_only"));

    // 3. Compound query "白色衣服 手机" enforces strict AND (only full 2/2 match returned)
    let comp_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "白色衣服 手机"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let items = comp_res["items"].as_array().unwrap();
    assert_eq!(
        items.len(),
        1,
        "strict AND should return only 2/2 match: {comp_res}"
    );
    assert_eq!(items[0]["id"], "al_white_phone");
    assert!(
        items[0]["search_reason"]
            .as_str()
            .is_some_and(|r| r.contains("白色") && r.contains("手机")),
        "expected reason to explain both features: {}",
        items[0]["search_reason"]
    );
}

#[tokio::test]
async fn alerts_reindex_backfills_visual_index_from_worker_describe() {
    let describe_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let dc_srv = describe_calls.clone();
    let worker = serve(Router::new().route(
        "/vision/describe",
        post(move |Json(body): Json<Value>| {
            let dc = dc_srv.clone();
            async move {
                dc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                assert!(body["image"].as_str().is_some_and(|s| !s.is_empty()));
                // Must NOT forward plugin-filtered `small_model.detections` so worker runs full COCO 80-class detection.
                assert!(
                    body.get("detections").is_none(),
                    "reindex must omit filtered detections, got: {body}"
                );
                Json(json!({
                    "objects": ["person", "cell phone"],
                    "object_zh": ["人", "手机"],
                    "colors": ["白色", "黑色"],
                    "person_attributes": [
                        {"upper_color": "白色", "lower_color": "黑色", "has_phone": true, "has_bag": false}
                    ],
                    "tags": ["人", "手机", "白色衣服", "白色上衣", "白衣", "手持手机"],
                    "caption": "画面中可见1人穿白色上衣手持手机",
                    "image_feature_version": 1,
                    "dhash": "ff00ff00aa55aa55",
                    "color_hist": [0.5, 0.5],
                    "latency_ms": 9.5
                }))
            }
        }),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_desc", "url": worker, "seen": now(), "capabilities": ["onnx", "mock"]}),
        )
        .unwrap();

    // Save legacy alert lacking visual_index with full.jpg on disk
    let full_url = app
        .artifacts
        .save_evidence_base64("al_legacy_vis", "full.jpg", "AQIDBA==")
        .unwrap();
    let legacy = json!({
        "id": "al_legacy_vis",
        "stream_id": "cam_legacy",
        "stream_name": "老旧摄像头",
        "pipeline_id": "security",
        "created": now(),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "medium",
        "small_model": {"score": 0.77, "detections": [{"label": "person", "score": 0.77}]},
        "evidence": {"full": full_url},
        "vlm_review": null
    });
    app.db.put("alerts", &legacy).unwrap();
    app.index_alert_record(&legacy).unwrap();

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    // Unauthenticated request rejected (admin auth required)
    let unauth = client
        .post(format!("{base}/api/v1/alerts/reindex"))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // Before reindex, searching "白色衣服" finds nothing
    let before: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "白色衣服"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(before["total"], 0);

    // Reindex backfills visual_index
    let reidx: Value = client
        .post(format!("{base}/api/v1/alerts/reindex"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"force": false, "limit": 100}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reidx["ok"], true);
    assert_eq!(reidx["processed"], 1);
    assert_eq!(reidx["updated"], 1);
    assert_eq!(reidx["failed"], 0);
    assert!(reidx["latency_ms"].as_u64().is_some());
    assert_eq!(describe_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    // Immediately searchable after reindex
    let after: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "白色衣服"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after["search_mode"], "visual_hybrid");
    assert_eq!(after["total"], 1);
    assert_eq!(after["items"][0]["id"], "al_legacy_vis");

    // Second reindex with force=false skips already-indexed alert
    let reidx2: Value = client
        .post(format!("{base}/api/v1/alerts/reindex"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"force": false, "limit": 100}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reidx2["updated"], 0);
    assert_eq!(reidx2["skipped"], 1);
    assert_eq!(describe_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn concurrent_vlm_reviews_share_only_matching_successful_results() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let worker = serve(Router::new().route(
        "/chat",
        post(move || {
            let call = counter.fetch_add(1, Ordering::SeqCst);
            async move {
                let text = if call < 2 {
                    "invalid"
                } else {
                    r#"{"confirmed":true,"description":"person","confidence":0.9}"#
                };
                Json(json!({"text":text,"input_tokens":120,"output_tokens":21}))
            }
        }),
    ))
    .await;
    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id":"w_review","url":worker,"seen":now(),"capabilities":["ollama"]}),
        )
        .unwrap();
    let review = |mut state: Value| {
        let app = &app;
        async move {
            app.execute_vlm_review("ollama-qwen3-vl", "review", &mut state)
                .await?;
            Ok::<_, anyhow::Error>(state)
        }
    };
    let input = json!({
        "stream_id":"cam_a", "image":"AQIDBA==",
        "detections":[{"label":"person","score":0.9,"box":[10,10,100,100]}]
    });
    // All three futures start before the mock worker can return its first response.
    let (a, b, c) =
        tokio::join!(biased; review(input.clone()), review(input.clone()), review(input.clone()));
    assert!(a.is_err());
    let (b, c) = (b.unwrap(), c.unwrap());
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(b["vlm_input_tokens"], 120);
    assert_eq!(c["vlm_input_tokens"], 0);
    assert_eq!(c["vlm_dedup_hit"], true);
    assert_eq!(c["description"], "person");
    assert_eq!(c["vlm_confidence"], 0.9);

    let mut other = input.clone();
    other["stream_id"] = json!("cam_b");
    let (first, duplicate) = tokio::join!(biased; review(other.clone()), review(other));
    assert_eq!(first.unwrap()["vlm_input_tokens"], 120);
    assert_eq!(duplicate.unwrap()["vlm_dedup_hit"], true);
    assert_eq!(calls.load(Ordering::SeqCst), 4);

    let mut moved = input.clone();
    moved["detections"][0]["box"] = json!([200, 200, 290, 290]);
    assert_eq!(review(moved).await.unwrap()["vlm_input_tokens"], 120);
    let mut anonymous = input;
    anonymous.as_object_mut().unwrap().remove("stream_id");
    let (d, e) = tokio::join!(review(anonymous.clone()), review(anonymous));
    assert_eq!(d.unwrap()["vlm_input_tokens"], 120);
    assert_eq!(e.unwrap()["vlm_input_tokens"], 120);
    assert_eq!(calls.load(Ordering::SeqCst), 7);
}

#[tokio::test]
async fn vlm_review_uses_batch_crop_compact_prompt_system_and_persists_scene_tags() {
    let crop_batch_req = Arc::new(Mutex::new(None::<Value>));
    let crop_batch_srv = crop_batch_req.clone();
    let chat_reqs = Arc::new(Mutex::new(Vec::<Value>::new()));
    let chat_reqs_srv = chat_reqs.clone();

    let worker = serve(
        Router::new()
            .route(
                "/crop/batch",
                post(move |Json(body): Json<Value>| {
                    let cbr = crop_batch_srv.clone();
                    async move {
                        let count = body["boxes"].as_array().map_or(0, Vec::len);
                        *cbr.lock().unwrap() = Some(body);
                        let imgs: Vec<&str> = (0..count).map(|_| "AQIDBA==").collect();
                        Json(json!({"images": imgs}))
                    }
                }),
            )
            .route(
                "/chat",
                post(move |Json(body): Json<Value>| {
                    let cr = chat_reqs_srv.clone();
                    async move {
                        cr.lock().unwrap().push(body);
                        Json(json!({
                            "text": "{\"confirmed\": true, \"description\": \"车间通道人员未戴安全帽\", \"reason\": \"清晰无安全帽\", \"risk_level\": \"high\", \"confidence\": 0.91, \"scene_tags\": [\"白色上衣\", \"手持手机\", \"车间通道\"]}",
                            "input_tokens": 95,
                            "output_tokens": 35
                        }))
                    }
                }),
            ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_batch", "url": worker, "seen": now(), "capabilities": ["ollama", "onnx"]}),
        )
        .unwrap();
    app.db
        .put(
            "pipelines",
            &json!({
                "id": "batch_vlm_pipe",
                "nodes": [
                    {"id": "0", "type": "input"},
                    {"id": "1", "type": "roi_crop"},
                    {"id": "2", "type": "vlm_analyze", "model": "ollama-qwen3-vl", "prompt": "复核安全帽"}
                ],
                "edges": [
                    {"source": "0", "target": "1"},
                    {"source": "1", "target": "2"}
                ]
            }),
        )
        .unwrap();

    // 3 detections where #2 overlaps #1 heavily -> default max_crops=2 picks #1 and #3 (non-overlapping)
    let input = json!({
        "stream_id": "cam_dedup",
        "stream_name": "车间通道",
        "score": 0.72,
        "image": "AQIDBA==",
        "detections": [
            {"label": "no_helmet", "score": 0.723456789012345, "box": [120.123456789, 40.2, 210.8, 180.9], "dwell_sec": 5.2},
            {"label": "no_helmet", "score": 0.70, "box": [122.0, 42.0, 208.0, 178.0]},
            {"label": "cell phone", "score": 0.61, "box": [320.0, 100.0, 380.0, 160.0]}
        ]
    });

    let r1 = app
        .run("batch_vlm_pipe", input.clone(), None)
        .await
        .unwrap();
    assert_eq!(r1["confirmed"], true);

    // Check /crop/batch payload
    let batch_payload = crop_batch_req.lock().unwrap().clone().unwrap();
    assert_eq!(batch_payload["max_side"], 384);
    assert_eq!(batch_payload["boxes"].as_array().unwrap().len(), 2);

    // Check /chat payload: system prompt, max_tokens=320, reasoning_effort=none, compact detections, scene_tags schema
    {
        let reqs = chat_reqs.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0]["max_tokens"], 320);
        assert_eq!(reqs[0]["temperature"], 0.1);
        assert_eq!(reqs[0]["reasoning_effort"], "none");
        assert_eq!(reqs[0]["messages"][0]["role"], "system");
        let sys_txt = reqs[0]["messages"][0]["content"].as_str().unwrap();
        assert!(sys_txt.contains("scene_tags"));
        assert!(sys_txt.contains("海报"));
        let user_txt = reqs[0]["messages"][1]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(
            user_txt.contains("1. no_helmet 72% [120,40,211,181] 停留5.2s"),
            "got: {user_txt}"
        );
        assert!(
            !user_txt.contains("0.723456789012345"),
            "raw float leaked: {user_txt}"
        );
        assert_eq!(
            reqs[0]["response_format"]["json_schema"]["schema"]["properties"]["scene_tags"]["type"],
            "string"
        );
    }

    // Verify scene_tags persisted into vlm_review & visual_index & searchable
    let alert_id = r1["alert_id"].as_str().unwrap();
    let alert = app.db.get("alerts", alert_id).unwrap();
    assert_eq!(
        alert["vlm_review"]["scene_tags"],
        json!(["白色上衣", "手持手机", "车间通道"])
    );
    assert!(
        alert["visual_index"]["tags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "白色上衣")
    );

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let sres: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, admin_cookie(&app))
        .json(&json!({"query": "白色上衣", "rerank": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sres["total"], 1);
    assert_eq!(sres["items"][0]["id"], alert_id);

    // Repeating identical stream trigger within dedup window reuses cached VLM result (no 2nd /chat)
    let r2 = app.run("batch_vlm_pipe", input, None).await.unwrap();
    assert_eq!(r2["confirmed"], true);
    assert_eq!(r2["vlm_dedup_hit"], true);
    assert_eq!(chat_reqs.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn default_alert_search_skips_slow_llm_and_returns_fast() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let chat_calls = Arc::new(AtomicUsize::new(0));
    let cc_srv = chat_calls.clone();
    let worker = serve(Router::new().route(
        "/chat",
        post(move || {
            let cc = cc_srv.clone();
            async move {
                cc.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_secs(5)).await;
                Json(json!({"text": "{\"results\":[]}"}))
            }
        }),
    ))
    .await;

    let app = new_app();
    // Disable the fast resident VLM so only the heavy 14B LLM (`ollama-qwen25-14b`) is enabled.
    let mut vlm_model = app.db.get("models", "ollama-qwen3-vl").unwrap();
    vlm_model["disabled"] = json!(true);
    app.db.put("models", &vlm_model).unwrap();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_slow", "url": worker, "seen": now(), "capabilities": ["ollama"]}),
        )
        .unwrap();
    let a = json!({
        "id": "al_fast_1",
        "stream_id": "cam_f",
        "stream_name": "快速检索测试点位",
        "pipeline_id": "security",
        "created": now(),
        "triage_result": "confirmed",
        "status": "pending",
        "risk_level": "high",
        "small_model": {"score": 0.85, "detections": [{"label": "no_helmet", "score": 0.85}]},
        "vlm_review": {"model": "ollama-qwen3-vl", "confirmed": true, "description": "发现未戴安全帽工人"}
    });
    app.db.put("alerts", &a).unwrap();
    app.index_alert_record(&a).unwrap();

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    let t0 = std::time::Instant::now();
    let res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "未戴安全帽"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(
        elapsed_ms < 500,
        "default search should be fast, took {elapsed_ms}ms"
    );
    assert_eq!(res["search_mode"], "lexical_hybrid");
    assert_eq!(res["total"], 1);
    assert_eq!(
        chat_calls.load(Ordering::SeqCst),
        0,
        "default search must not call slow LLM"
    );

    // Opt-in rerank=true respects strict 2200ms timeout and falls back gracefully
    let t1 = std::time::Instant::now();
    let rerank_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "未戴安全帽", "rerank": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rerank_elapsed_ms = t1.elapsed().as_millis();
    assert!(
        rerank_elapsed_ms < 3500,
        "rerank should time out at ~2200ms, took {rerank_elapsed_ms}ms"
    );
    assert_eq!(rerank_res["search_mode"], "lexical_hybrid");
    assert_eq!(rerank_res["total"], 1);
}

#[tokio::test]
async fn open_vocab_vlm_caption_string_scene_tags_and_compound_chinese_queries() {
    // 1. normalize_scene_tags accepts both comma-separated strings (qwen3-vl:2b safe) and arrays
    assert_eq!(
        flows::normalize_scene_tags(Some(&json!(
            "白色上衣，手持手机、红色凳子; 办公室\n白色上衣"
        ))),
        vec!["白色上衣", "手持手机", "红色凳子", "办公室"]
    );
    assert_eq!(
        flows::normalize_scene_tags(Some(&json!(["戴眼镜", " 笔记本电脑 ", "戴眼镜"]))),
        vec!["戴眼镜", "笔记本电脑"]
    );

    // 2. Mock worker supports both fast local /vision/describe and array-free VLM /chat captioning
    let vlm_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let vc_srv = vlm_calls.clone();
    let seen_schema = Arc::new(Mutex::new(None::<Value>));
    let ss_srv = seen_schema.clone();
    let worker = serve(
        Router::new()
            .route(
                "/vision/describe",
                post(|| async {
                    Json(json!({
                        "objects": ["person", "cell phone"],
                        "object_zh": ["人", "手机"],
                        "colors": ["白色", "黑色"],
                        "person_attributes": [
                            {"upper_color": "白色", "lower_color": "黑色", "has_phone": true, "has_bag": false}
                        ],
                        "tags": ["人", "手机", "白色衣服", "白色上衣", "白衣", "手持手机"],
                        "caption": "画面中可见1人穿白色上衣手持手机"
                    }))
                }),
            )
            .route(
                "/chat",
                post(move |Json(body): Json<Value>| {
                    let vc = vc_srv.clone();
                    let ss = ss_srv.clone();
                    async move {
                        vc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        assert_eq!(body["max_tokens"], 180);
                        assert_eq!(body["reasoning_effort"], "none");
                        assert_eq!(body["temperature"], 0.0);
                        let prompt_txt = body["messages"][0]["content"][0]["text"]
                            .as_str()
                            .unwrap_or("");
                        assert!(prompt_txt.contains("禁止编造未看到的物体"), "got: {prompt_txt}");
                        assert!(prompt_txt.contains("性别与发型特征"), "got: {prompt_txt}");
                        assert!(!prompt_txt.contains("如穿白衣、拿手机、看电脑"), "old hallucinating prompt leaked: {prompt_txt}");
                        *ss.lock().unwrap() = Some(body["response_format"]["json_schema"]["schema"].clone());
                        Json(json!({
                            "text": "{\"scene\":\"会议室\",\"people\":\"一名穿白色衣服拿着手机的人\",\"objects\":\"红色凳子,数字会议系统,电脑\"}",
                            "input_tokens": 90,
                            "output_tokens": 42
                        }))
                    }
                }),
            ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_vlm_cap", "url": worker, "seen": now(), "capabilities": ["ollama", "onnx"]}),
        )
        .unwrap();

    let full_url = app
        .artifacts
        .save_evidence_base64("al_openvocab", "full.jpg", "AQIDBA==")
        .unwrap();
    let alert = json!({
        "id": "al_openvocab",
        "stream_id": "cam_meet",
        "stream_name": "三楼会议室",
        "pipeline_id": "security",
        "created": now(),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.78, "detections": [{"label": "person", "score": 0.78}]},
        "evidence": {"full": full_url},
        "vlm_review": null
    });
    let distractor = json!({
        "id": "al_only_person",
        "stream_id": "cam_meet",
        "stream_name": "三楼会议室",
        "pipeline_id": "security",
        "created": now(),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.70, "detections": [{"label": "person", "score": 0.70}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["黑色"],
            "person_attributes": [
                {"upper_color": "黑色", "lower_color": "黑色", "has_phone": false, "has_bag": false}
            ],
            "tags": ["人", "黑色衣服", "黑色上衣"],
            "caption": "画面中可见1人穿黑色上衣",
            "vlm_caption": "走廊；一名穿黑衣走过的人；可见：墙面",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    app.db.put("alerts", &alert).unwrap();
    app.index_alert_record(&alert).unwrap();
    app.db.put("alerts", &distractor).unwrap();
    app.index_alert_record(&distractor).unwrap();

    // 3. Reindex runs local /vision/describe sync and queues background VLM captioning
    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    let reidx: Value = client
        .post(format!("{base}/api/v1/alerts/reindex"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"force": false, "limit": 100}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reidx["ok"], true);
    assert_eq!(reidx["updated"], 1);
    assert_eq!(reidx["vlm_queued"], 1);

    // Wait briefly for the spawned background VLM caption task to persist
    for _ in 0..40 {
        let cur = app.db.get("alerts", "al_openvocab").unwrap();
        if cur["visual_index"]["vlm_indexed"] == true {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let updated_alert = app.db.get("alerts", "al_openvocab").unwrap();
    assert_eq!(updated_alert["visual_index"]["vlm_indexed"], true);
    assert_eq!(updated_alert["visual_index"]["vlm_caption_version"], 2);
    assert!(
        updated_alert["visual_index"]["vlm_caption"]
            .as_str()
            .is_some_and(|s| s.contains("红色凳子") && s.contains("数字会议系统"))
    );
    assert_eq!(vlm_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    // Verify array-free JSON schema was sent to VLM
    let schema = seen_schema.lock().unwrap().clone().unwrap();
    assert_eq!(schema["properties"]["scene"]["type"], "string");
    assert_eq!(schema["properties"]["people"]["type"], "string");
    assert_eq!(schema["properties"]["objects"]["type"], "string");

    // 4. Compound Chinese & open-vocab queries match accurately and rank al_openvocab FIRST
    for q in [
        "拿着手机的人",
        "穿白色衣服拿着手机的人",
        "红色凳子",
        "数字会议系统",
    ] {
        let res: Value = client
            .post(format!("{base}/api/v1/alerts/search"))
            .header(header::COOKIE, &cookie)
            .json(&json!({"query": q, "rerank": false}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(res["search_mode"], "visual_hybrid", "query={q}");
        let items = res["items"].as_array().unwrap();
        assert!(!items.is_empty(), "query {q} returned no hits: {res}");
        assert_eq!(
            items[0]["id"], "al_openvocab",
            "query {q} ranked wrong top item: {res}"
        );
        if items.len() > 1 {
            let top = items[0]["search_score"].as_f64().unwrap();
            let second = items[1]["search_score"].as_f64().unwrap();
            assert!(
                top > second,
                "query {q} expected top ({top}) > second ({second}): {res}"
            );
        }
    }
}

#[tokio::test]
async fn strict_and_gender_exclusivity_unmatched_remainder_light_white_and_v1_upgrade() {
    // 1. Unit assertions on parse_query_clauses preserving unmatched substrings & splitting gender
    let c_girl = alerts::parse_query_clauses_for_test("白色衣服的女孩");
    assert_eq!(c_girl.len(), 2, "got: {c_girl:?}");
    let c_rem = alerts::parse_query_clauses_for_test("白色衣服戴口罩");
    assert_eq!(c_rem.len(), 2, "got: {c_rem:?}");
    assert!(
        c_rem.iter().any(|s| s.contains("戴口罩")),
        "unmatched remainder lost: {c_rem:?}"
    );
    let c_glass = alerts::parse_query_clauses_for_test("白色衣服戴眼镜");
    assert_eq!(c_glass.len(), 2, "got: {c_glass:?}");

    // 2. Mock worker verifying non-force reindex auto-upgrades v1 vlm_caption to v2
    let vlm_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let vc_srv = vlm_calls.clone();
    let worker = serve(
        Router::new()
            .route(
                "/vision/describe",
                post(|| async {
                    Json(json!({
                        "objects": ["person"],
                        "object_zh": ["人"],
                        "colors": ["棕色"],
                        "person_attributes": [
                            {"upper_color": "棕色", "lower_color": "黑色", "has_phone": false, "has_bag": false}
                        ],
                        "tags": ["人", "棕色上衣", "棕色衣服"],
                        "caption": "画面中可见1人穿棕色上衣"
                    }))
                }),
            )
            .route(
                "/chat",
                post(move |Json(body): Json<Value>| {
                    let vc = vc_srv.clone();
                    async move {
                        vc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        assert_eq!(body["temperature"], 0.0);
                        assert_eq!(body["max_tokens"], 180);
                        assert_eq!(body["reasoning_effort"], "none");
                        let prompt = body["messages"][0]["content"][0]["text"].as_str().unwrap();
                        assert!(prompt.contains("禁止编造未看到的物体"));
                        Json(json!({
                            "text": "{\"scene\":\"走廊\",\"people\":\"短发男性，棕色夹克，黑色长裤，走动\",\"objects\":\"门,桌椅\"}",
                            "input_tokens": 80,
                            "output_tokens": 30
                        }))
                    }
                }),
            ),
    )
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_v2", "url": worker, "seen": now(), "capabilities": ["ollama", "onnx"]}),
        )
        .unwrap();
    let ts = now();

    let white_girl = json!({
        "id": "al_white_girl",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts,
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.80, "detections": [{"label": "person", "score": 0.80}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "白色上衣", "白色衣服", "长发女性"],
            "caption": "白色上衣长发女性",
            "vlm_caption": "大厅；长发女性，穿白色上衣，黑色裤子，站立；可见：椅子",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let light_jacket_girl = json!({
        "id": "al_light_jacket_girl",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(10),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.78, "detections": [{"label": "person", "score": 0.78}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["灰色"],
            "person_attributes": [{"upper_color": "灰色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "浅色羽绒服", "长发女性"],
            "caption": "浅色羽绒服长发女性",
            "vlm_caption": "大厅；长发女性，穿浅色羽绒服，黑色裤子，行走；可见：墙面",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let white_man = json!({
        "id": "al_white_man",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(5),
        "triage_result": "confirmed",
        "status": "pending",
        "risk_level": "medium",
        "small_model": {"score": 0.94, "detections": [{"label": "person", "score": 0.94}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "白色上衣", "白色衣服", "短发男性"],
            "caption": "白色上衣短发男性",
            "vlm_caption": "大厅；短发男性，穿白色衬衫，黑色裤子，走动；可见：桌椅",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let gray_man = json!({
        "id": "al_gray_man",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(15),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.91, "detections": [{"label": "person", "score": 0.91}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["灰色"],
            "person_attributes": [{"upper_color": "灰色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "灰色上衣", "短发男性"],
            "caption": "灰色上衣短发男性",
            "vlm_caption": "大厅；短发男性，穿灰色卫衣，走动；可见：其他杂物",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let neutral_white_human = json!({
        "id": "al_neutral_white_human",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(20),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.90, "detections": [{"label": "human", "score": 0.90}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "蓝色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "白色上衣", "白色衣服"],
            "caption": "白色上衣人员",
            "vlm_caption": "大厅；人，穿白色上衣，其他物品",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let black_girl = json!({
        "id": "al_black_girl",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(25),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.82, "detections": [{"label": "person", "score": 0.82}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["黑色"],
            "person_attributes": [{"upper_color": "黑色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "黑色上衣", "长发女性"],
            "caption": "黑色上衣长发女性",
            "vlm_caption": "大厅；长发女性，穿黑色外套，站立；可见：门",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let phone_girl = json!({
        "id": "al_phone_girl",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(30),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.81, "detections": [{"label": "person", "score": 0.81}, {"label": "cell phone", "score": 0.72}]},
        "visual_index": {
            "objects": ["person", "cell phone"],
            "object_zh": ["人", "手机"],
            "colors": ["蓝色"],
            "person_attributes": [{"upper_color": "蓝色", "lower_color": "黑色", "has_phone": true, "has_bag": false}],
            "tags": ["人", "手机", "手持手机", "长发女性"],
            "caption": "长发女性手持手机",
            "vlm_caption": "大厅；长发女性，穿蓝色上衣，手持手机；可见：手机",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let phone_man = json!({
        "id": "al_phone_man",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(35),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.88, "detections": [{"label": "person", "score": 0.88}, {"label": "cell phone", "score": 0.76}]},
        "visual_index": {
            "objects": ["person", "cell phone"],
            "object_zh": ["人", "手机"],
            "colors": ["黑色"],
            "person_attributes": [{"upper_color": "黑色", "lower_color": "黑色", "has_phone": true, "has_bag": false}],
            "tags": ["人", "手机", "手持手机", "短发男性"],
            "caption": "短发男性手持手机",
            "vlm_caption": "大厅；短发男性，穿黑色衣服，手持手机；可见：手机",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let white_glasses = json!({
        "id": "al_white_glasses",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(40),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.79, "detections": [{"label": "person", "score": 0.79}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "白色上衣", "白色衣服", "戴眼镜"],
            "caption": "白色上衣戴眼镜",
            "vlm_caption": "办公室；穿白色衣服，戴眼镜的人；可见：电脑",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let black_glasses = json!({
        "id": "al_black_glasses",
        "stream_id": "cam_a",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(45),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.79, "detections": [{"label": "person", "score": 0.79}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["黑色"],
            "person_attributes": [{"upper_color": "黑色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "黑色上衣", "戴眼镜"],
            "caption": "黑色上衣戴眼镜",
            "vlm_caption": "办公室；穿黑色衣服，戴眼镜的人；可见：电脑",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let full_url = app
        .artifacts
        .save_evidence_base64("al_v1_stale", "full.jpg", "AQIDBA==")
        .unwrap();
    let v1_stale = json!({
        "id": "al_v1_stale",
        "stream_id": "cam_a",
        "stream_name": "走廊",
        "pipeline_id": "security",
        "created": ts.saturating_sub(50),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.70, "detections": [{"label": "person", "score": 0.70}]},
        "evidence": {"full": full_url},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["棕色"],
            "person_attributes": [{"upper_color": "棕色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "棕色上衣"],
            "caption": "棕色夹克男",
            "vlm_caption": "走廊；穿白衣拿手机；可见：电脑",
            "vlm_indexed": true,
            "vlm_caption_version": 1
        },
        "vlm_review": null
    });

    for a in [
        &white_girl,
        &light_jacket_girl,
        &white_man,
        &gray_man,
        &neutral_white_human,
        &black_girl,
        &phone_girl,
        &phone_man,
        &white_glasses,
        &black_glasses,
        &v1_stale,
    ] {
        app.db.put("alerts", a).unwrap();
        app.index_alert_record(a).unwrap();
    }

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    let search = |q: &'static str| {
        let client = client.clone();
        let base = base.clone();
        let cookie = cookie.clone();
        async move {
            client
                .post(format!("{base}/api/v1/alerts/search"))
                .header(header::COOKIE, &cookie)
                .json(&json!({"query": q, "rerank": false}))
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        }
    };

    // a) "白色衣服的女孩" returns white_girl (#1) and light_jacket_girl (#2), NEVER men or black-shirt girl or generic human
    let wg = search("白色衣服的女孩").await;
    let wg_items = wg["items"].as_array().unwrap();
    let wg_ids: Vec<&str> = wg_items.iter().filter_map(|x| x["id"].as_str()).collect();
    assert_eq!(
        wg_ids,
        vec!["al_white_girl", "al_light_jacket_girl"],
        "got: {wg}"
    );
    assert!(
        wg_items[0]["search_score"].as_f64().unwrap()
            > wg_items[1]["search_score"].as_f64().unwrap(),
        "pure white must rank strictly above light jacket: {wg}"
    );

    // b) "拿着手机的女孩" returns only phone_girl
    let pg = search("拿着手机的女孩").await;
    let pg_ids: Vec<&str> = pg["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["id"].as_str())
        .collect();
    assert_eq!(pg_ids, vec!["al_phone_girl"], "got: {pg}");

    // c) "白色衣服的男人" returns only white_man (never "其他"/"human" false positives or women)
    let wm = search("白色衣服的男人").await;
    let wm_ids: Vec<&str> = wm["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["id"].as_str())
        .collect();
    assert_eq!(wm_ids, vec!["al_white_man"], "got: {wm}");

    // d) "白色衣服戴眼镜" enforces both white clothes AND glasses
    let wgla = search("白色衣服戴眼镜").await;
    let wgla_ids: Vec<&str> = wgla["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["id"].as_str())
        .collect();
    assert_eq!(wgla_ids, vec!["al_white_glasses"], "got: {wgla}");

    // e) Controlled fallback when strict AND returns 0: keeps color & gender exclusivity, caps score <= 0.52
    let no_color_girl = search("紫色衣服的女孩").await;
    assert_eq!(
        no_color_girl["total"], 0,
        "single-color & gender exclusivity must hold in fallback: {no_color_girl}"
    );

    let mask_fb = search("白色衣服戴口罩").await;
    let fb_items = mask_fb["items"].as_array().unwrap();
    assert!(
        !fb_items.is_empty(),
        "expected controlled fallback for white clothes: {mask_fb}"
    );
    for item in fb_items {
        assert!(
            item["search_score"].as_f64().unwrap() <= 0.52,
            "fallback score must be <= 0.52: {item}"
        );
        assert!(
            item["search_reason"]
                .as_str()
                .is_some_and(|r| r.starts_with("部分命中：")),
            "fallback reason must be labeled 部分命中：: {item}"
        );
    }

    // f) Non-force reindex automatically queues v1 stale vlm_caption for v2 upgrade
    let reidx: Value = client
        .post(format!("{base}/api/v1/alerts/reindex"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"force": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reidx["ok"], true);
    assert_eq!(
        reidx["vlm_queued"], 1,
        "expected v1 alert to be queued for upgrade: {reidx}"
    );

    for _ in 0..40 {
        let cur = app.db.get("alerts", "al_v1_stale").unwrap();
        if cur["visual_index"]["vlm_caption_version"] == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let upgraded = app.db.get("alerts", "al_v1_stale").unwrap();
    assert_eq!(upgraded["visual_index"]["vlm_caption_version"], 2);
    assert!(
        upgraded["visual_index"]["vlm_caption"]
            .as_str()
            .is_some_and(|s| s.contains("棕色夹克") && !s.contains("拿手机"))
    );
    assert_eq!(vlm_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn default_fast_vlm_compact_hits_rerank_and_timeout_fallback() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let chat_calls = Arc::new(AtomicUsize::new(0));
    let cc_srv = chat_calls.clone();
    let fail_mode = Arc::new(AtomicBool::new(false));
    let fm_srv = fail_mode.clone();
    let last_req = Arc::new(Mutex::new(None::<Value>));
    let lr_srv = last_req.clone();

    let worker = serve(Router::new().route(
        "/chat",
        post(move |Json(body): Json<Value>| {
            let cc = cc_srv.clone();
            let fm = fm_srv.clone();
            let lr = lr_srv.clone();
            async move {
                cc.fetch_add(1, Ordering::SeqCst);
                *lr.lock().unwrap() = Some(body.clone());
                if fm.load(Ordering::SeqCst) {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"error": "vlm down"})),
                    );
                }
                let prompt = body["messages"][0]["content"].as_str().unwrap_or("");
                let mut hit_idx = None;
                let mut boy_idx = None;
                let mut glasses_idx = None;
                for line in prompt.lines() {
                    if let Some((num, rest)) = line.split_once(". ") {
                        if rest.contains("低头看手机") {
                            hit_idx = Some(num);
                        } else if rest.contains("短发男性穿白衬衫") {
                            boy_idx = Some(num);
                        } else if rest.contains("戴着镜框") {
                            glasses_idx = Some(num);
                        }
                    }
                }
                let hits = if prompt.contains("刷手机的女生") {
                    format!(
                        "{}:95,{}:0,{}:40",
                        hit_idx.unwrap_or("1"),
                        boy_idx.unwrap_or("2"),
                        glasses_idx.unwrap_or("3")
                    )
                } else {
                    String::new()
                };
                (
                    StatusCode::OK,
                    Json(json!({
                        "text": json!({"hits": hits}).to_string(),
                        "input_tokens": 60,
                        "output_tokens": 12
                    })),
                )
            }
        }),
    ))
    .await;

    let app = new_app();
    // Register heavy LLMs to prove pick_fast_semantic_rerank_model never picks 14B/32B/72B automatically.
    app.db
        .put(
            "models",
            &json!({"id": "ollama-qwen32b", "type": "llm", "engine": "ollama", "model": "qwen2.5:32b"}),
        )
        .unwrap();
    app.db
        .put(
            "models",
            &json!({"id": "ollama-qwen72b", "type": "llm", "engine": "ollama", "model": "qwen2.5:72b"}),
        )
        .unwrap();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_fast_vlm", "url": worker, "seen": now(), "capabilities": ["ollama"]}),
        )
        .unwrap();

    let ts = now();
    let scroll_girl = json!({
        "id": "al_scroll_girl",
        "stream_id": "cam_1",
        "stream_name": "走廊",
        "pipeline_id": "security",
        "created": ts,
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.80, "detections": [{"label": "person", "score": 0.80}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["黑色"],
            "person_attributes": [{"upper_color": "黑色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "长发女性"],
            "caption": "长发女性低头",
            "vlm_caption": "走廊；长发女性低头看手机；可见：门",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let boy_white = json!({
        "id": "al_boy_white",
        "stream_id": "cam_1",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(10),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.90, "detections": [{"label": "person", "score": 0.90}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "白色上衣", "短发男性"],
            "caption": "短发男性白衬衫",
            "vlm_caption": "大厅；短发男性穿白衬衫走动；可见：桌椅",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    let girl_glasses = json!({
        "id": "al_girl_glasses",
        "stream_id": "cam_1",
        "stream_name": "办公室",
        "pipeline_id": "security",
        "created": ts.saturating_sub(20),
        "triage_result": "direct_confirmed",
        "status": "pending",
        "risk_level": "low",
        "small_model": {"score": 0.78, "detections": [{"label": "person", "score": 0.78}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "白色上衣", "长发女性"],
            "caption": "长发女生白衣",
            "vlm_caption": "办公室；长发女生戴着镜框；可见：电脑",
            "vlm_indexed": true,
            "vlm_caption_version": 2
        },
        "vlm_review": null
    });
    for a in [&scroll_girl, &boy_white, &girl_glasses] {
        app.db.put("alerts", a).unwrap();
        app.index_alert_record(a).unwrap();
    }

    let base = serve(app.clone().router("")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);

    // 1. Default search automatically invokes fast VLM compact `hits` rerank (never 14B/32B/72B)
    let res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "刷手机的女生"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(res["search_mode"], "llm_rerank", "got: {res}");
    assert_eq!(res["rerank_model"], "ollama-qwen3-vl");
    let items = res["items"].as_array().unwrap();
    assert_eq!(items.len(), 1, "expected only score>=45 hit, got: {res}");
    assert_eq!(items[0]["id"], "al_scroll_girl");
    assert_eq!(items[0]["search_score"], 0.95);
    assert!(
        items[0]["search_reason"]
            .as_str()
            .is_some_and(|s| s.contains("语义命中") || s.contains("命中")),
        "got: {}",
        items[0]["search_reason"]
    );

    let sent = last_req.lock().unwrap().clone().unwrap();
    assert_eq!(sent["model"]["id"], "ollama-qwen3-vl");
    assert_eq!(sent["max_tokens"], 96);
    assert_eq!(sent["temperature"], 0.0);
    assert_eq!(sent["reasoning_effort"], "none");
    assert_eq!(
        sent["response_format"]["json_schema"]["schema"]["properties"]["hits"]["type"],
        "string"
    );
    assert_eq!(chat_calls.load(Ordering::SeqCst), 1);

    // 2. Explicit rerank=false bypasses even enabled fast VLM completely
    let local_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "白色衣服的女孩", "rerank": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(local_res["search_mode"], "visual_hybrid");
    assert_eq!(chat_calls.load(Ordering::SeqCst), 1);

    // 3. When fast VLM errors, search seamlessly falls back to Stage 1 strict AND + gender exclusivity
    fail_mode.store(true, Ordering::SeqCst);
    let fb_res: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "白色衣服的女孩"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fb_res["search_mode"], "visual_hybrid", "got: {fb_res}");
    let fb_ids: Vec<&str> = fb_res["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["id"].as_str())
        .collect();
    assert_eq!(
        fb_ids,
        vec!["al_girl_glasses"],
        "0 men may leak on fallback: {fb_res}"
    );

    // 4. Lightweight model matcher rejects 14b/32b/72b while accepting 2b/3b/1.5b/flash
    assert!(!alerts::is_lightweight_rerank_model(
        &json!({"id": "m1", "type": "llm", "model": "qwen2.5:14b"})
    ));
    assert!(!alerts::is_lightweight_rerank_model(
        &json!({"id": "m2", "type": "llm", "model": "qwen2.5:32b"})
    ));
    assert!(!alerts::is_lightweight_rerank_model(
        &json!({"id": "m3", "type": "llm", "model": "qwen2.5:72b"})
    ));
    assert!(alerts::is_lightweight_rerank_model(
        &json!({"id": "m4", "type": "vlm", "model": "qwen3-vl:2b"})
    ));
    assert!(alerts::is_lightweight_rerank_model(
        &json!({"id": "m5", "type": "llm", "model": "qwen2.5:3b"})
    ));
    assert!(alerts::is_lightweight_rerank_model(
        &json!({"id": "m6", "type": "llm", "model": "qwen2.5:1.5b"})
    ));
    assert!(alerts::is_lightweight_rerank_model(
        &json!({"id": "m7", "type": "llm", "model": "gemini-2.5-flash"})
    ));
}

#[tokio::test]
async fn multi_person_search_binds_attributes_to_same_person_including_rerank() {
    let rerank_prompt_seen = Arc::new(std::sync::Mutex::new(String::new()));
    let rp_srv = rerank_prompt_seen.clone();
    let worker = serve(Router::new().route(
        "/chat",
        post(move |Json(body): Json<Value>| {
            let rp = rp_srv.clone();
            async move {
                let prompt = body["messages"][0]["content"].as_str().unwrap_or("");
                *rp.lock().unwrap() = prompt.to_owned();
                (
                    StatusCode::OK,
                    Json(json!({
                        "text": r#"{"hits":"1:95,2:90"}"#,
                        "input_tokens": 20,
                        "output_tokens": 10
                    })),
                )
            }
        }),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "models",
            &json!({
                "id": "fast_rerank",
                "name": "Fast Rerank",
                "type": "vlm",
                "engine": "ollama",
                "model": "qwen3-vl:2b",
                "enabled": true,
            }),
        )
        .unwrap();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_mp_rerank", "url": worker, "seen": now(), "capabilities": ["ollama"]}),
        )
        .unwrap();

    let ts = now();
    let same_person = json!({
        "id": "al_same_person",
        "stream_id": "cam_1",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts,
        "triage_result": "confirmed",
        "status": "pending",
        "small_model": {"score": 0.90, "detections": [{"label": "person", "score": 0.90}, {"label": "cell phone", "score": 0.85}]},
        "visual_index": {
            "objects": ["person", "cell phone"],
            "object_zh": ["人", "手机"],
            "colors": ["白色", "黑色"],
            "person_attributes": [
                {"upper_color": "白色", "lower_color": "黑色", "has_phone": true, "has_bag": false},
                {"upper_color": "灰色", "lower_color": "蓝色", "has_phone": false, "has_bag": false}
            ],
            "tags": ["人", "手机", "白色上衣", "白色衣服", "手持手机"],
            "caption": "画面中可见2人（穿白色上衣、手持手机；穿灰色上衣）",
            "vlm_caption": "大厅内两名人员，其中穿白色上衣的人员手持手机。"
        },
        "vlm_review": null
    });
    let stitched_two_people = json!({
        "id": "al_stitched",
        "stream_id": "cam_1",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts.saturating_sub(10),
        "triage_result": "confirmed",
        "status": "pending",
        "small_model": {"score": 0.92, "detections": [{"label": "person", "score": 0.92}, {"label": "cell phone", "score": 0.88}]},
        "visual_index": {
            "objects": ["person", "cell phone"],
            "object_zh": ["人", "手机"],
            "colors": ["白色", "黑色"],
            "person_attributes": [
                {"upper_color": "白色", "lower_color": "蓝色", "has_phone": false, "has_bag": false},
                {"upper_color": "黑色", "lower_color": "黑色", "has_phone": true, "has_bag": false}
            ],
            "tags": ["人", "手机", "白色上衣", "白色衣服", "黑色上衣", "手持手机"],
            "caption": "画面中可见2人（穿白色上衣；穿黑色上衣、手持手机）",
            "vlm_caption": "白衣人员未拿手机，旁边黑衣人员手持手机。"
        },
        "vlm_review": null
    });
    app.db.put("alerts", &same_person).unwrap();
    app.db.put("alerts", &stitched_two_people).unwrap();
    app.index_alert_record(&same_person).unwrap();
    app.index_alert_record(&stitched_two_people).unwrap();

    let base = serve(app.clone().router("")).await;
    let cookie = admin_cookie(&app);
    let client = reqwest::Client::new();

    // Stage 1 (rerank: false): only same_person should match strict AND
    let s1: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "白色衣服 手机", "rerank": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let s1_ids: Vec<&str> = s1["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["id"].as_str())
        .collect();
    assert_eq!(
        s1_ids,
        vec!["al_same_person"],
        "cross-person attributes must not stitch: {s1}"
    );

    // Stage 2 (rerank: true): stitched alert must be excluded both before and after rerank
    let s2: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"query": "白色衣服 手机", "rerank": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s2["search_mode"], "llm_rerank");
    let s2_ids: Vec<&str> = s2["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["id"].as_str())
        .collect();
    assert_eq!(
        s2_ids,
        vec!["al_same_person"],
        "rerank must also enforce single-person binding: {s2}"
    );
    assert!(
        rerank_prompt_seen.lock().unwrap().contains("同一个人"),
        "rerank prompt should state single-person constraint"
    );

    // Stage 1 fallback & no-rerank: if ONLY stitched multi-person alert exists (no strict hit),
    // it must NOT leak through fallback_results.
    let stitched_only_app = new_app();
    let only_stitched = json!({
        "id": "al_only_stitched",
        "stream_id": "cam_1",
        "stream_name": "大厅",
        "pipeline_id": "security",
        "created": ts,
        "triage_result": "confirmed",
        "status": "pending",
        "small_model": {"score": 0.92, "detections": [{"label": "person", "score": 0.92}, {"label": "cell phone", "score": 0.88}]},
        "visual_index": {
            "objects": ["person", "cell phone"],
            "object_zh": ["人", "手机"],
            "colors": ["白色", "黑色"],
            "person_attributes": [
                {"upper_color": "白色", "lower_color": "蓝色", "has_phone": false, "has_bag": false},
                {"upper_color": "黑色", "lower_color": "黑色", "has_phone": true, "has_bag": false}
            ],
            "tags": ["人", "手机", "白色上衣", "白色衣服", "黑色上衣", "手持手机"],
            "caption": "画面中可见2人（穿白色上衣；穿黑色上衣、手持手机）",
            "image_feature_version": 1,
            "dhash": "ff00ff00aa55aa55",
            "color_hist": [0.5, 0.5]
        },
        "vlm_review": null
    });
    let single_vlm_rescue = json!({
        "id": "al_single_vlm",
        "stream_id": "cam_2",
        "stream_name": "走廊",
        "pipeline_id": "security",
        "created": ts.saturating_sub(5),
        "triage_result": "confirmed",
        "status": "pending",
        "small_model": {"score": 0.85, "detections": [{"label": "person", "score": 0.85}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色"],
            "person_attributes": [
                {"upper_color": "白色", "lower_color": "黑色", "has_phone": false, "has_bag": false}
            ],
            "tags": ["人", "白色上衣"],
            "caption": "画面中可见1人（穿白色上衣）",
            "vlm_caption": "走廊内一名穿白色上衣的人员手持手机。"
        },
        "vlm_review": null
    });
    let multi_no_pos_vlm_rescue = json!({
        "id": "al_multi_no_pos_vlm",
        "stream_id": "cam_3",
        "stream_name": "会议室",
        "pipeline_id": "security",
        "created": ts.saturating_sub(8),
        "triage_result": "confirmed",
        "status": "pending",
        "small_model": {"score": 0.83, "detections": [{"label": "person", "score": 0.83}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色", "黑色"],
            "person_attributes": [
                {"upper_color": "白色", "lower_color": "蓝色", "has_phone": false, "has_bag": false},
                {"upper_color": "黑色", "lower_color": "黑色", "has_phone": false, "has_bag": false}
            ],
            "tags": ["人", "白色上衣", "黑色上衣"],
            "caption": "画面中可见2人",
            "vlm_caption": "会议室内白衣人员低头看手机，旁有黑衣人员。"
        },
        "vlm_review": null
    });
    let img_seed = json!({
        "id": "al_img_seed",
        "stream_id": "cam_9",
        "stream_name": "种子",
        "pipeline_id": "security",
        "created": ts.saturating_sub(20),
        "triage_result": "filtered",
        "status": "pending",
        "small_model": {"score": 0.5, "detections": []},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色", "黑色"],
            "image_feature_version": 1,
            "dhash": "ff00ff00aa55aa55",
            "color_hist": [0.5, 0.5]
        },
        "vlm_review": null
    });
    for a in [
        &only_stitched,
        &single_vlm_rescue,
        &multi_no_pos_vlm_rescue,
        &img_seed,
    ] {
        stitched_only_app.db.put("alerts", a).unwrap();
        stitched_only_app.index_alert_record(a).unwrap();
    }
    let b2 = serve(stitched_only_app.clone().router("")).await;
    let c2 = admin_cookie(&stitched_only_app);

    // Filter to cam_1 (only stitched alert): must return 0 items even with rerank:false (no fallback leak)
    let fb_stitched: Value = client
        .post(format!("{b2}/api/v1/alerts/search"))
        .header(header::COOKIE, &c2)
        .json(&json!({"query": "白色衣服 手机", "stream_id": "cam_1", "rerank": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        fb_stitched["total"], 0,
        "stitched alert must not leak via fallback: {fb_stitched}"
    );

    // Image + text combined search must also exclude stitched alert
    let img_txt_stitched: Value = client
        .post(format!("{b2}/api/v1/alerts/search"))
        .header(header::COOKIE, &c2)
        .json(&json!({"source_alert_id": "al_img_seed", "query": "白色衣服 手机", "stream_id": "cam_1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        img_txt_stitched["total"], 0,
        "image+text search must not leak stitched alert: {img_txt_stitched}"
    );

    // Single-person alert with has_phone=false keeps VLM fallback recall
    let single_res: Value = client
        .post(format!("{b2}/api/v1/alerts/search"))
        .header(header::COOKIE, &c2)
        .json(&json!({"query": "白色衣服 手机", "stream_id": "cam_2", "rerank": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        single_res["total"], 1,
        "single-person VLM fallback must be preserved: {single_res}"
    );
    assert_eq!(single_res["items"][0]["id"], "al_single_vlm");

    // Multi-person alert with all has_phone=false (no positive evidence) keeps VLM fallback recall
    let multi_res: Value = client
        .post(format!("{b2}/api/v1/alerts/search"))
        .header(header::COOKIE, &c2)
        .json(&json!({"query": "白色衣服 手机", "stream_id": "cam_3", "rerank": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        multi_res["total"], 1,
        "multi-person without positive phone evidence must keep VLM fallback: {multi_res}"
    );
    assert_eq!(multi_res["items"][0]["id"], "al_multi_no_pos_vlm");
}

#[tokio::test]
async fn image_search_supports_upload_and_source_alert_with_filters_tenant_and_legacy_fallback() {
    // 1x1 valid PNG
    const MIN_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII=";

    let describe_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let worker_status = Arc::new(std::sync::atomic::AtomicU16::new(200));
    let dc_srv = describe_calls.clone();
    let ws_srv = worker_status.clone();

    let hist_a = vec![
        0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.8,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.2,
    ];
    let mut hist_a_comp = hist_a.clone();
    hist_a_comp[0] = 0.78;
    hist_a_comp[8] = 0.22;
    let hist_diff_layout = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.8, 0.0,
    ];
    let hist_q_ret = hist_a.clone();

    let worker = serve(Router::new().route(
        "/vision/describe",
        post(move |_body: Json<Value>| {
            let dc = dc_srv.clone();
            let ws = ws_srv.clone();
            let hist_ret = hist_q_ret.clone();
            async move {
                dc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let code = ws.load(std::sync::atomic::Ordering::SeqCst);
                if code == 400 {
                    return (StatusCode::BAD_REQUEST, Json(json!({"detail": "invalid JPEG"})));
                }
                if code >= 500 {
                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "boom"})));
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "objects": ["person"],
                        "object_zh": ["人"],
                        "colors": ["白色", "黑色"],
                        "person_attributes": [
                            {"upper_color": "白色", "lower_color": "黑色", "has_phone": true, "has_bag": false}
                        ],
                        "tags": ["人", "白色上衣", "手持手机"],
                        "caption": "上传查询图",
                        "image_feature_version": 1,
                        "dhash": "ff00ff00aa55aa55",
                        "color_hist": hist_ret,
                        "latency_ms": 4.2
                    })),
                )
            }
        }),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_img", "url": worker, "seen": now(), "capabilities": ["onnx", "mock"]}),
        )
        .unwrap();
    let ts = now();

    let al_src = json!({
        "id": "al_src",
        "tenant_id": "t1",
        "stream_id": "cam_a",
        "stream_name": "入口A",
        "pipeline_id": "sec",
        "created": ts,
        "status": "pending",
        "triage_result": "confirmed",
        "small_model": {"score": 0.9, "detections": [{"label": "person", "score": 0.9}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色", "黑色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "黑色", "has_phone": true, "has_bag": false}],
            "tags": ["人", "白色上衣", "手持手机"],
            "caption": "源告警",
            "image_feature_version": 1,
            "dhash": "ff00ff00aa55aa55",
            "color_hist": hist_a
        }
    });
    let al_compressed = json!({
        "id": "al_comp",
        "tenant_id": "t1",
        "stream_id": "cam_a",
        "stream_name": "入口A",
        "pipeline_id": "sec",
        "created": ts - 10,
        "status": "pending",
        "triage_result": "confirmed",
        "small_model": {"score": 0.88, "detections": [{"label": "person", "score": 0.88}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色", "黑色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "黑色", "has_phone": true, "has_bag": false}],
            "tags": ["人", "白色上衣", "手持手机"],
            "caption": "同图压缩",
            "image_feature_version": 1,
            "dhash": "fe00ff00aa55aa55",
            "color_hist": hist_a_comp
        }
    });
    let al_same_color_diff_img = json!({
        "id": "al_diff_layout",
        "tenant_id": "t1",
        "stream_id": "cam_a",
        "stream_name": "入口A",
        "pipeline_id": "sec",
        "created": ts - 20,
        "status": "pending",
        "triage_result": "confirmed",
        "small_model": {"score": 0.85, "detections": [{"label": "person", "score": 0.85}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色", "黑色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
            "tags": ["人", "白色上衣"],
            "caption": "同色异图",
            "image_feature_version": 1,
            "dhash": "00ff00ff55aa55aa",
            "color_hist": hist_diff_layout
        }
    });
    let al_legacy = json!({
        "id": "al_legacy",
        "tenant_id": "t1",
        "stream_id": "cam_b",
        "stream_name": "入口B",
        "pipeline_id": "sec",
        "created": ts - 30,
        "status": "pending",
        "triage_result": "confirmed",
        "small_model": {"score": 0.80, "detections": [{"label": "person", "score": 0.80}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色", "黑色"],
            "person_attributes": [{"upper_color": "白色", "lower_color": "黑色", "has_phone": true, "has_bag": false}],
            "tags": ["人", "白色上衣", "手持手机"],
            "caption": "旧索引无特征"
        }
    });
    let al_empty = json!({
        "id": "al_empty",
        "tenant_id": "t1",
        "stream_id": "cam_a",
        "stream_name": "入口A",
        "pipeline_id": "sec",
        "created": ts - 40,
        "status": "pending",
        "triage_result": "confirmed",
        "small_model": {"score": 0.5, "detections": []},
        "visual_index": {}
    });
    let al_other_tenant = json!({
        "id": "al_t2",
        "tenant_id": "t2",
        "stream_id": "cam_a",
        "stream_name": "租户2",
        "pipeline_id": "sec",
        "created": ts - 5,
        "status": "pending",
        "triage_result": "confirmed",
        "small_model": {"score": 0.9, "detections": [{"label": "person", "score": 0.9}]},
        "visual_index": {
            "objects": ["person"],
            "object_zh": ["人"],
            "colors": ["白色", "黑色"],
            "image_feature_version": 1,
            "dhash": "ff00ff00aa55aa55",
            "color_hist": hist_a
        }
    });

    for a in [
        &al_src,
        &al_compressed,
        &al_same_color_diff_img,
        &al_legacy,
        &al_empty,
        &al_other_tenant,
    ] {
        app.db.put("alerts", a).unwrap();
    }

    let base = serve(app.clone().router("")).await;
    let cookie = admin_cookie(&app);
    let client = reqwest::Client::new();

    // 1. Source alert search excludes self, respects tenant_id, ranks compressed > legacy, rejects diff_layout & empty
    let r_src: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"source_alert_id": "al_src", "tenant_id": "t1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_src["search_mode"], "image_similarity");
    let src_ids: Vec<&str> = r_src["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["id"].as_str())
        .collect();
    assert!(!src_ids.contains(&"al_src"), "must exclude self");
    assert!(!src_ids.contains(&"al_t2"), "must isolate tenant");
    assert!(
        !src_ids.contains(&"al_empty"),
        "empty visual_index must not match"
    );
    assert!(
        !src_ids.contains(&"al_diff_layout"),
        "same-color different layout should not beat/match"
    );
    assert_eq!(
        src_ids.first().copied(),
        Some("al_comp"),
        "compressed match must rank #1: {r_src}"
    );
    assert!(
        src_ids.contains(&"al_legacy"),
        "legacy index should degrade gracefully: {r_src}"
    );
    assert_eq!(
        describe_calls.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "featured source alert needs 0 worker calls"
    );

    // 2. Cross-tenant source_alert_id is denied with 403
    let r_forbid = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"source_alert_id": "al_t2", "tenant_id": "t1"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_forbid.status(), StatusCode::FORBIDDEN);

    // 3. Upload image search calls /vision/describe exactly once and respects stream_id filter
    let r_up: Value = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"image": format!("data:image/png;base64,{MIN_PNG_B64}"), "tenant_id": "t1", "stream_id": "cam_a"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        describe_calls.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "upload must call worker once"
    );
    let up_ids: Vec<&str> = r_up["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["id"].as_str())
        .collect();
    assert!(up_ids.contains(&"al_src") && up_ids.contains(&"al_comp"));
    assert!(
        !up_ids.contains(&"al_legacy"),
        "stream_id=cam_a filter must exclude cam_b"
    );

    // 4. Reject SVG & GIF payloads with 400
    let r_svg = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"image": "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4="}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_svg.status(), StatusCode::BAD_REQUEST);

    let r_gif = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"image": "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_gif.status(),
        StatusCode::BAD_REQUEST,
        "GIF must be rejected consistently with worker"
    );

    // 5. Worker 400 decode error maps to 400 (not 503)
    worker_status.store(400, std::sync::atomic::Ordering::SeqCst);
    let r_bad_decode = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"image": format!("data:image/png;base64,{MIN_PNG_B64}")}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_bad_decode.status(),
        StatusCode::BAD_REQUEST,
        "worker 4xx decode error must return 400"
    );

    // 6. Worker 500 failure on upload keeps returning 503 cleanly
    worker_status.store(500, std::sync::atomic::Ordering::SeqCst);
    let r_fail = client
        .post(format!("{base}/api/v1/alerts/search"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"image": format!("data:image/png;base64,{MIN_PNG_B64}")}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_fail.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn alerts_reindex_backfills_missing_image_features_on_legacy_index() {
    let worker = serve(Router::new().route(
        "/vision/describe",
        post(|_body: Json<Value>| async move {
            Json(json!({
                "objects": ["person"],
                "object_zh": ["人"],
                "colors": ["蓝色"],
                "person_attributes": [{"upper_color": "蓝色", "lower_color": "黑色", "has_phone": false, "has_bag": false}],
                "tags": ["人", "蓝色上衣"],
                "caption": "补建图像特征",
                "image_feature_version": 1,
                "dhash": "1234567890abcdef",
                "color_hist": [0.5, 0.5],
                "latency_ms": 2.0
            }))
        }),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_reidx", "url": worker, "seen": now(), "capabilities": ["onnx", "mock"]}),
        )
        .unwrap();
    let aid = "al_old_idx";
    app.artifacts
        .save_evidence_base64(aid, "full.jpg", "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII=")
        .unwrap();
    app.db
        .put(
            "alerts",
            &json!({
                "id": aid,
                "stream_id": "cam_1",
                "pipeline_id": "sec",
                "created": now(),
                "status": "pending",
                "triage_result": "confirmed",
                "small_model": {"score": 0.9, "detections": [{"label": "person", "score": 0.9}]},
                "visual_index": {
                    "objects": ["person"],
                    "object_zh": ["人"],
                    "colors": ["蓝色"],
                    "tags": ["人", "蓝色上衣"],
                    "caption": "旧索引文本"
                },
                "evidence": {"full": "full.jpg"}
            }),
        )
        .unwrap();

    let base = serve(app.clone().router("")).await;
    let cookie = admin_cookie(&app);
    let client = reqwest::Client::new();
    let res: Value = client
        .post(format!("{base}/api/v1/alerts/reindex"))
        .header(header::COOKIE, &cookie)
        .json(&json!({"force": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        res["updated"], 1,
        "legacy alert lacking image features should backfill even with force=false: {res}"
    );
    let updated = app.db.get("alerts", aid).unwrap();
    assert_eq!(updated["visual_index"]["dhash"], "1234567890abcdef");
    assert_eq!(updated["visual_index"]["color_hist"], json!([0.5, 0.5]));
}

#[tokio::test]
async fn raw_list_and_concurrent_alert_search_and_session_cache_invalidation() {
    let app = new_app();
    for i in 0..5 {
        app.db
            .put(
                "runs",
                &json!({"id": format!("run_{i}"), "pipeline_id": "sec", "created": now() + i}),
            )
            .unwrap();
        let aid = format!("al_conc_{i}");
        let alert = json!({
            "id": aid,
            "stream_id": "cam_1",
            "stream_name": "大厅通道",
            "pipeline_id": "sec",
            "created": now() + i,
            "status": "pending",
            "triage_result": "confirmed",
            "small_model": {"score": 0.9, "detections": [{"label": "person", "score": 0.9}]},
            "visual_index": {
                "objects": ["person"],
                "object_zh": ["人"],
                "colors": ["蓝色"],
                "tags": ["人", "蓝色上衣"],
                "caption": format!("大厅通道出现穿蓝色上衣人员 {i}")
            }
        });
        app.db.put("alerts", &alert).unwrap();
        app.index_alert_record(&alert).unwrap();
    }

    let base = serve(app.clone().router("")).await;
    let cookie = admin_cookie(&app);
    let client = reqwest::Client::new();

    // 1. Raw-JSON fast path returns exact valid JSON array in newest-first order
    let runs: Vec<Value> = client
        .get(format!("{base}/api/v1/runs?limit=3"))
        .header(header::COOKIE, &cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(runs.len(), 3);
    assert_eq!(runs[0]["id"], "run_4");

    // 2. Bootstrap single-query kind counts match stored rows
    let boot: Value = client
        .get(format!("{base}/api/v1/bootstrap"))
        .header(header::COOKIE, &cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(boot["counts"]["runs"], 5);
    assert_eq!(boot["counts"]["alerts"], 5);

    // 3. Concurrent alert searches share AlertTextCache via RwLock without deadlock or error
    let mut futs = Vec::new();
    for _ in 0..8 {
        let c = client.clone();
        let url = format!("{base}/api/v1/alerts/search");
        let ck = cookie.clone();
        futs.push(tokio::spawn(async move {
            let r: Value = c
                .post(url)
                .header(header::COOKIE, ck)
                .json(&json!({"query": "蓝色上衣", "rerank": false}))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            r["total"].as_u64().unwrap_or(0)
        }));
    }
    for f in futs {
        assert_eq!(f.await.unwrap(), 5);
    }

    // 4. Logout immediately invalidates the short-TTL session cache
    let out = client
        .post(format!("{base}/api/v1/auth/logout"))
        .header(header::COOKIE, &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(out.status(), StatusCode::OK);
    let after_logout = client
        .get(format!("{base}/api/v1/runs"))
        .header(header::COOKIE, &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(after_logout.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn vlm_review_json_truncation_recovery_and_bounded_retry() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Real-world truncated repeating scene_tags with complete confirmed=false + description recovers cleanly
    let truncated_false = r#"{"confirmed": false, "description": "画面中存在模糊人物图像", "reason": "图像模糊导致人物特征不清晰", "risk_level": "low", "scene_tags": "人穿黑外套, 人穿灰裤子, 人穿黑鞋, 人穿黑外套, 人穿灰裤子, 人穿黑外套, "#;
    let (parsed_false, recovered_false) = flows::parse_vlm_review_json(truncated_false).unwrap();
    assert!(recovered_false);
    assert_eq!(parsed_false["confirmed"], false);
    assert_eq!(parsed_false["description"], "画面中存在模糊人物图像");
    assert_eq!(parsed_false["risk_level"], "low");
    assert_eq!(
        parsed_false["scene_tags"],
        json!(["人穿黑外套", "人穿灰裤子", "人穿黑鞋"])
    );

    // 2. Truncated scene_tags with complete confirmed=true preserves true (never flips sign)
    let truncated_true = r#"{"confirmed": true, "description": "禁区发现明火", "risk_level": "high", "scene_tags": "明火, 浓烟, 半截被"#;
    let (parsed_true, recovered_true) = flows::parse_vlm_review_json(truncated_true).unwrap();
    assert!(recovered_true);
    assert_eq!(parsed_true["confirmed"], true);
    assert_eq!(parsed_true["scene_tags"], json!(["明火", "浓烟"]));

    // 3. Truncated scene_tags with missing confirmed MUST be rejected (never silent false/true)
    let missing_confirmed = r#"{"description": "画面模糊", "scene_tags": "模糊, 模糊, "#;
    assert!(flows::parse_vlm_review_json(missing_confirmed).is_err());

    // 4. Truncated description MUST be rejected so retry/error runs
    let truncated_desc = r#"{"confirmed": false, "description": "画面模糊无"#;
    assert!(flows::parse_vlm_review_json(truncated_desc).is_err());

    // 5. Conflicting duplicate confirmed keys MUST be rejected (ambiguous)
    let dup_confirmed = r#"{"confirmed": true, "confirmed": false, "description": "冲突"}"#;
    assert!(flows::parse_vlm_review_json(dup_confirmed).is_err());
    let dup_confirmed_trunc =
        r#"{"confirmed": true, "confirmed": false, "description": "冲突", "scene_tags": "a, a"#;
    assert!(flows::parse_vlm_review_json(dup_confirmed_trunc).is_err());

    // 6. Garbled / non-JSON output MUST be rejected
    assert!(flows::parse_vlm_review_json("乱码 ### 完全不是JSON").is_err());

    // 6b. Single-tag repeat loop and multi-tag cycle loop recover cleanly with dedup
    let single_loop = r#"{"confirmed": false, "description": "路边桶", "reason": "误检", "risk_level": "low", "scene_tags": "垃圾桶, 垃圾桶, 垃圾桶, 垃圾桶, 垃"#;
    let (p_single, r_single) = flows::parse_vlm_review_json(single_loop).unwrap();
    assert!(r_single);
    assert_eq!(p_single["confirmed"], false);
    assert_eq!(p_single["scene_tags"], json!(["垃圾桶"]));

    let multi_loop = r#"{"confirmed": false, "description": "反光", "reason": "玻璃倒影", "risk_level": "low", "scene_tags": "植物, 玻璃幕墙, 植物, 灯光, 植物, 玻璃幕墙, 植"#;
    let (p_multi, r_multi) = flows::parse_vlm_review_json(multi_loop).unwrap();
    assert!(r_multi);
    assert_eq!(p_multi["scene_tags"], json!(["植物", "玻璃幕墙", "灯光"]));

    // 6c. Escaped quotes inside description/reason survive truncated scene_tags recovery
    let escaped_ok = r#"{"confirmed": true, "description": "发现\"异常\"人员", "reason": "位于\\\"通道\\\"", "scene_tags": "黑衣, 通道, 黑"#;
    let (p_esc, r_esc) = flows::parse_vlm_review_json(escaped_ok).unwrap();
    assert!(r_esc);
    assert_eq!(p_esc["confirmed"], true);
    assert_eq!(p_esc["description"], "发现\"异常\"人员");
    assert_eq!(p_esc["reason"], "位于\\\"通道\\\"");
    assert_eq!(p_esc["scene_tags"], json!(["黑衣", "通道"]));

    // 6d. Malformed middle fields MUST prevent truncated recovery
    let bad_risk_trunc = r#"{"confirmed": false, "description": "ok", "risk_level": "invalid_level", "scene_tags": "a, b"#;
    assert!(flows::parse_vlm_review_json(bad_risk_trunc).is_err());
    let bad_conf_trunc =
        r#"{"confirmed": false, "description": "ok", "confidence": "bad", "scene_tags": "a, b"#;
    assert!(flows::parse_vlm_review_json(bad_conf_trunc).is_err());
    let bad_mid_struct =
        r#"{"confirmed": false, "description": "ok", "extra": [1, 2, "scene_tags": "a, b"#;
    assert!(flows::parse_vlm_review_json(bad_mid_struct).is_err());

    // 6e. alerts.rs:903 compatibility: parse_vlm_json still parses scene/people/objects without confirmed
    let caption = flows::parse_vlm_json(
        r#"{"scene": "街道", "people": "行人穿黑衣", "objects": "手机, 红灯笼"}"#,
    )
    .unwrap();
    assert_eq!(caption["scene"], "街道");
    assert_eq!(caption["people"], "行人穿黑衣");
    assert_eq!(caption["objects"], "手机, 红灯笼");

    // 6f. Never fall back into <think>...</think> examples when post-think JSON is truncated
    let think_leak = r#"<think>{"confirmed":true,"description":"示例"}</think>{"confirmed":false,"description":"真实","scene_tags":"重复,重"#;
    let (p_think, r_think) = flows::parse_vlm_review_json(think_leak).unwrap();
    assert!(r_think);
    assert_eq!(p_think["confirmed"], false);
    assert_eq!(p_think["description"], "真实");
    assert_eq!(p_think["scene_tags"], json!(["重复"]));

    // 6g. Fenced and prose-prefixed conflicting confirmed keys MUST be rejected
    let fenced_dup =
        "```json\n{\"confirmed\": true, \"confirmed\": false, \"description\": \"冲突\"}\n```";
    assert!(flows::parse_vlm_review_json(fenced_dup).is_err());
    let prose_dup =
        "最终结论：{\"confirmed\": true, \"confirmed\": false, \"description\": \"冲突\"}";
    assert!(flows::parse_vlm_review_json(prose_dup).is_err());

    // 6h. Complete JSON missing confirmed/description or empty description MUST be rejected;
    //     protocol-compatible boolean values remain accepted
    assert!(flows::parse_vlm_review_json(r#"{"confirmed": false}"#).is_err());
    assert!(flows::parse_vlm_review_json(r#"{"confirmed": false, "description": "   "}"#).is_err());
    assert!(flows::parse_vlm_review_json(r#"{"description": "缺确认字段"}"#).is_err());
    let (compat_str, compat_rec) =
        flows::parse_vlm_review_json(r#"{"confirmed": "true", "description": "兼容布尔"}"#)
            .unwrap();
    assert!(!compat_rec);
    assert_eq!(compat_str["confirmed"], "true");
    let (compat_int, _) =
        flows::parse_vlm_review_json(r#"{"confirmed": 1, "description": "兼容整数"}"#).unwrap();
    assert_eq!(compat_int["confirmed"], 1);

    // 7. execute_vlm_review: normal JSON -> 1 call, truncated scene_tags -> 1 call,
    //    garbled/truncated description -> bounded 1 retry without scene_tags -> succeeds
    let call_idx = Arc::new(AtomicUsize::new(0));
    let ci = call_idx.clone();
    let seen_reqs = Arc::new(Mutex::new(Vec::<Value>::new()));
    let sr = seen_reqs.clone();
    let worker = serve(Router::new().route(
        "/chat",
        post(move |Json(body): Json<Value>| {
            let ci = ci.clone();
            let sr = sr.clone();
            async move {
                let n = ci.fetch_add(1, Ordering::SeqCst);
                sr.lock().unwrap().push(body);
                let text = match n {
                    // Case A: normal JSON
                    0 => r#"{"confirmed": true, "description": "发现入侵", "scene_tags": "黑衣, 通道"}"#.to_owned(),
                    // Case B: truncated repeating scene_tags
                    1 => r#"{"confirmed": false, "description": "画面模糊", "reason": "看不清", "risk_level": "low", "scene_tags": "模糊, 人影, 模糊, 人影, 模"#.to_owned(),
                    // Case C: truncated description -> triggers 1 simplified retry (call 3)
                    2 => r#"{"confirmed": false, "description": "被截断"#.to_owned(),
                    3 => r#"{"confirmed": true, "description": "重试后确认入侵", "risk_level": "high"}"#.to_owned(),
                    // Case D: both calls garbled -> must return Err (calls 4 and 5)
                    _ => "乱码无法解析".to_owned(),
                };
                Json(json!({"text": text, "input_tokens": 10, "output_tokens": 20}))
            }
        }),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_trunc", "url": worker, "seen": now()}),
        )
        .unwrap();
    app.db
        .put(
            "models",
            &json!({"id": "vlm-test", "name": "VLM", "engine": "ollama", "type": "vlm", "model": "qwen3-vl:2b"}),
        )
        .unwrap();

    // Case A: normal JSON
    let mut s_a = json!({"detections": [{"label": "person", "score": 0.8}]});
    app.execute_vlm_review("vlm-test", "复核", &mut s_a)
        .await
        .unwrap();
    assert_eq!(s_a["confirmed"], true);
    assert_eq!(s_a["scene_tags"], json!(["黑衣", "通道"]));
    assert_eq!(call_idx.load(Ordering::SeqCst), 1);

    // Case B: truncated scene_tags recovers in 1 call (no retry needed)
    let mut s_b = json!({"detections": [{"label": "person", "score": 0.6}]});
    app.execute_vlm_review("vlm-test", "复核", &mut s_b)
        .await
        .unwrap();
    assert_eq!(s_b["confirmed"], false);
    assert_eq!(s_b["description"], "画面模糊");
    assert_eq!(s_b["scene_tags"], json!(["模糊", "人影"]));
    assert_eq!(s_b["vlm_scene_tags_truncated"], true);
    assert_eq!(call_idx.load(Ordering::SeqCst), 2);

    // Case C: truncated description retries ONCE without scene_tags and succeeds
    let mut s_c = json!({"detections": [{"label": "person", "score": 0.7}]});
    app.execute_vlm_review("vlm-test", "复核", &mut s_c)
        .await
        .unwrap();
    assert_eq!(s_c["confirmed"], true);
    assert_eq!(s_c["description"], "重试后确认入侵");
    assert_eq!(call_idx.load(Ordering::SeqCst), 4);
    {
        let reqs = seen_reqs.lock().unwrap();
        // Verify primary prompt has length constraints & maxLength hint
        assert!(
            reqs[0]["messages"][0]["content"]
                .as_str()
                .unwrap()
                .contains("≤36字")
        );
        assert_eq!(
            reqs[0]["response_format"]["json_schema"]["schema"]["properties"]["scene_tags"]["maxLength"],
            60
        );
        // Verify retry omits scene_tags and uses compact max_tokens=180
        assert_eq!(reqs[3]["max_tokens"], 180);
        assert!(
            reqs[3]["response_format"]["json_schema"]["schema"]["properties"]
                .get("scene_tags")
                .is_none()
        );
    }

    // Case D: both attempts garbled -> returns error (bounded at 2 attempts, never silent false/true)
    let mut s_d = json!({"detections": [{"label": "person", "score": 0.9}]});
    assert!(
        app.execute_vlm_review("vlm-test", "复核", &mut s_d)
            .await
            .is_err()
    );
    assert_eq!(call_idx.load(Ordering::SeqCst), 6);
}

#[tokio::test]
async fn vision_capability_validation_across_admin_pipeline_and_chat() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Unit checks for unified model_supports_vision / model_is_explicit_vision
    assert!(model_supports_vision(
        &json!({"id": "v", "engine": "ollama", "type": "vlm"})
    ));
    assert!(!model_supports_vision(
        &json!({"id": "l", "engine": "ollama", "type": "llm"})
    ));
    assert!(model_supports_vision(
        &json!({"id": "demo", "engine": "mock", "type": "llm"})
    ));
    assert!(model_supports_vision(
        &json!({"id": "local-vlm", "engine": "local_vision", "type": "vlm"})
    ));
    assert!(!model_supports_vision(
        &json!({"id": "e", "engine": "openai", "type": "embedding"})
    ));
    assert!(!model_supports_vision(
        &json!({"id": "c", "engine": "onnx", "type": "cv"})
    ));
    // Explicit capability metadata overrides type
    assert!(model_supports_vision(
        &json!({"id": "x", "engine": "ollama", "type": "llm", "supports_vision": true})
    ));
    assert!(!model_supports_vision(
        &json!({"id": "x", "engine": "ollama", "type": "vlm", "supports_vision": false})
    ));
    assert!(model_supports_vision(
        &json!({"id": "x", "engine": "ollama", "type": "llm", "capabilities": ["vision"]})
    ));
    assert!(!model_supports_vision(
        &json!({"id": "x", "engine": "ollama", "type": "vlm", "capabilities": ["text"]})
    ));
    // Missing type: known vision vs known text-only vs unknown custom endpoint
    assert!(model_supports_vision(
        &json!({"id": "u1", "engine": "ollama", "model": "qwen3-vl:8b"})
    ));
    assert!(!model_supports_vision(
        &json!({"id": "u2", "engine": "ollama", "model": "qwen2.5:14b-instruct"})
    ));
    assert!(model_supports_vision(
        &json!({"id": "u3", "engine": "openai", "model": "custom-prod-endpoint"})
    ));
    assert!(!model_is_explicit_vision(
        &json!({"id": "u3", "engine": "openai", "model": "custom-prod-endpoint"})
    ));
    assert!(!model_is_explicit_vision(
        &json!({"id": "demo", "engine": "mock", "type": "llm"})
    ));

    let worker_calls = Arc::new(AtomicUsize::new(0));
    let wc = worker_calls.clone();
    let worker = serve(Router::new().route(
        "/chat",
        post(move || {
            let wc = wc.clone();
            async move {
                wc.fetch_add(1, Ordering::SeqCst);
                Json(json!({"text": "ok", "input_tokens": 2, "output_tokens": 1}))
            }
        }),
    ))
    .await;

    let app = new_app();
    app.db
        .put(
            "nodes",
            &json!({"id": "w_vis", "url": worker, "seen": now()}),
        )
        .unwrap();
    app.db
        .put(
            "models",
            &json!({"id": "text-llm", "name": "Text LLM", "engine": "ollama", "type": "llm", "model": "qwen2.5:14b-instruct", "fallback_id": "vlm-ok"}),
        )
        .unwrap();
    app.db
        .put(
            "models",
            &json!({"id": "vlm-ok", "name": "VLM OK", "engine": "ollama", "type": "vlm", "model": "qwen3-vl:2b"}),
        )
        .unwrap();

    // pick_default_vlm_model skips text-only LLM and picks an enabled VLM
    let default_vlm = admin::pick_default_vlm_model(&app).unwrap();
    let default_vlm_spec = app.db.get("models", &default_vlm).unwrap();
    assert!(model_supports_vision(&default_vlm_spec));
    assert_ne!(default_vlm, "text-llm");

    let base = serve(app.clone().router("web/dist")).await;
    let client = reqwest::Client::new();
    let cookie = admin_cookie(&app);
    let chat_key = test_app_key(&app, &["chat"], None);

    // 2. Stream validation rejects text-only LLM as vlm_review.model
    let bad_stream = client
        .post(format!("{base}/api/v1/streams"))
        .header(header::COOKIE, &cookie)
        .json(&json!({
            "id": "s_bad_vlm",
            "name": "Bad VLM Stream",
            "url": "sample://cctv_pedestrians.mp4",
            "analysis_mode": "hybrid",
            "vlm_review": {"model": "text-llm"}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_stream.status(), StatusCode::BAD_REQUEST);

    // 3. Pipeline validation rejects text-only LLM in vlm_analyze, accepts llm_reason
    let bad_pipe = client
        .post(format!("{base}/api/v1/pipelines"))
        .header(header::COOKIE, &cookie)
        .json(&json!({
            "id": "p_bad_vlm",
            "name": "Bad VLM Pipe",
            "nodes": [
                {"id": "0", "type": "input"},
                {"id": "1", "type": "vlm_analyze", "model": "text-llm"}
            ],
            "edges": [{"source": "0", "target": "1"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_pipe.status(), StatusCode::BAD_REQUEST);

    let good_llm_pipe = client
        .post(format!("{base}/api/v1/pipelines"))
        .header(header::COOKIE, &cookie)
        .json(&json!({
            "id": "p_good_llm",
            "name": "Good LLM Pipe",
            "nodes": [
                {"id": "0", "type": "input"},
                {"id": "1", "type": "llm_reason", "model": "text-llm"}
            ],
            "edges": [{"source": "0", "target": "1"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(good_llm_pipe.status().is_success());

    // 4. Image chat to text-only LLM fails with 400 BEFORE hitting worker or fallback
    let bad_chat = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-api-key", &chat_key)
        .json(&json!({
            "model": "text-llm",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QQ=="}}
            ]}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_chat.status(), StatusCode::BAD_REQUEST);
    assert_eq!(worker_calls.load(Ordering::SeqCst), 0);

    // 5. Pure text chat to text-only LLM STILL succeeds
    let text_chat = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-api-key", &chat_key)
        .json(&json!({
            "model": "text-llm",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "你好"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(text_chat.status(), StatusCode::OK);
    assert_eq!(worker_calls.load(Ordering::SeqCst), 1);

    // 6. Image chat to VLM and mock/demo succeed
    let vlm_chat = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-api-key", &chat_key)
        .json(&json!({
            "model": "vlm-ok",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QQ=="}}
            ]}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(vlm_chat.status(), StatusCode::OK);
    assert_eq!(worker_calls.load(Ordering::SeqCst), 2);

    // 7. Already-saved bad config fails clearly at runtime without calling worker
    app.db
        .put(
            "pipelines",
            &json!({
                "id": "p_legacy_bad",
                "name": "Legacy Bad",
                "nodes": [
                    {"id": "0", "type": "input"},
                    {"id": "1", "type": "vlm_analyze", "model": "text-llm"}
                ],
                "edges": [{"source": "0", "target": "1"}]
            }),
        )
        .unwrap();
    let err = app
        .run("p_legacy_bad", json!({"detections": []}), None)
        .await
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("不支持图片"),
        "unexpected error: {err:#}"
    );
    assert_eq!(worker_calls.load(Ordering::SeqCst), 2);

    // 8. Image chat fallback skips incompatible text-only fallback_id, still uses VLM fallback
    let fb_seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let fb_srv = fb_seen.clone();
    let fb_worker = serve(Router::new().route(
        "/chat",
        post(move |Json(body): Json<Value>| {
            let fb_srv = fb_srv.clone();
            async move {
                let mid = body["model"]["id"].as_str().unwrap_or("").to_owned();
                fb_srv.lock().unwrap().push(mid.clone());
                if mid.starts_with("vlm-primary") {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"detail": "primary down"})),
                    );
                }
                (
                    StatusCode::OK,
                    Json(json!({"text": "fallback ok", "input_tokens": 1, "output_tokens": 1})),
                )
            }
        }),
    ))
    .await;
    let fb_app = new_app();
    fb_app
        .db
        .put(
            "nodes",
            &json!({"id": "w_fb", "url": fb_worker, "seen": now()}),
        )
        .unwrap();
    fb_app
        .db
        .put(
            "models",
            &json!({"id": "llm-fb", "name": "LLM FB", "engine": "ollama", "type": "llm", "model": "qwen2.5:14b"}),
        )
        .unwrap();
    fb_app
        .db
        .put(
            "models",
            &json!({"id": "vlm-fb", "name": "VLM FB", "engine": "ollama", "type": "vlm", "model": "qwen3-vl:2b"}),
        )
        .unwrap();
    fb_app
        .db
        .put(
            "models",
            &json!({"id": "vlm-primary-bad-fb", "name": "P1", "engine": "ollama", "type": "vlm", "model": "qwen3-vl:2b", "fallback_id": "llm-fb"}),
        )
        .unwrap();
    fb_app
        .db
        .put(
            "models",
            &json!({"id": "vlm-primary-good-fb", "name": "P2", "engine": "ollama", "type": "vlm", "model": "qwen3-vl:2b", "fallback_id": "vlm-fb"}),
        )
        .unwrap();
    let img_payload = |m: &str| {
        json!({
            "model": m,
            "max_tokens": 16,
            "stream": false,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QQ=="}}
            ]}]
        })
    };
    assert!(
        fb_app
            .chat(img_payload("vlm-primary-bad-fb"))
            .await
            .is_err()
    );
    assert_eq!(*fb_seen.lock().unwrap(), vec!["vlm-primary-bad-fb"]);

    let ok_resp = fb_app
        .chat(img_payload("vlm-primary-good-fb"))
        .await
        .unwrap();
    assert_eq!(ok_resp.status(), StatusCode::OK);
    assert_eq!(
        *fb_seen.lock().unwrap(),
        vec!["vlm-primary-bad-fb", "vlm-primary-good-fb", "vlm-fb"]
    );

    // 9. Worker HTTP 400 (non-parameter client error) MUST NOT fall back to demo/local-vlm
    let c400_seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let c400_srv = c400_seen.clone();
    let c400_worker = serve(Router::new().route(
        "/chat",
        post(move |Json(body): Json<Value>| {
            let c400_srv = c400_srv.clone();
            async move {
                let mid = body["model"]["id"].as_str().unwrap_or("").to_owned();
                c400_srv.lock().unwrap().push(mid);
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"detail": "upstream rejected request: model does not support image/vision input"})),
                )
            }
        }),
    ))
    .await;
    let c400_app = new_app();
    c400_app
        .db
        .put(
            "nodes",
            &json!({"id": "w_400", "url": c400_worker, "seen": now()}),
        )
        .unwrap();
    c400_app
        .db
        .put(
            "models",
            &json!({"id": "custom-vlm-400", "name": "Custom", "engine": "ollama", "type": "vlm", "model": "bad-vlm", "fallback_id": "demo"}),
        )
        .unwrap();
    let c400_err = c400_app
        .chat(img_payload("custom-vlm-400"))
        .await
        .unwrap_err();
    assert!(c400_err.to_string().contains("400"));
    assert_eq!(*c400_seen.lock().unwrap(), vec!["custom-vlm-400"]);

    // Verify gateway HTTP endpoint maps worker 400 -> HTTP 400 (not 502) and 5xx stays 502
    let c400_base = serve(c400_app.clone().router("web/dist")).await;
    let c400_key = test_app_key(&c400_app, &["chat"], None);
    let c400_http = client
        .post(format!("{c400_base}/v1/chat/completions"))
        .header("x-api-key", &c400_key)
        .json(&img_payload("custom-vlm-400"))
        .send()
        .await
        .unwrap();
    assert_eq!(c400_http.status(), StatusCode::BAD_REQUEST);

    // 429 rate-limit error remains eligible for fallback
    let fb429_seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let fb429_srv = fb429_seen.clone();
    let fb429_worker = serve(Router::new().route(
        "/chat",
        post(move |Json(body): Json<Value>| {
            let fb429_srv = fb429_srv.clone();
            async move {
                let mid = body["model"]["id"].as_str().unwrap_or("").to_owned();
                fb429_srv.lock().unwrap().push(mid.clone());
                if mid == "vlm-429" {
                    return (
                        StatusCode::TOO_MANY_REQUESTS,
                        Json(json!({"detail": "rate limited"})),
                    );
                }
                (
                    StatusCode::OK,
                    Json(json!({"text": "ok", "input_tokens": 1, "output_tokens": 1})),
                )
            }
        }),
    ))
    .await;
    let fb429_app = new_app();
    fb429_app
        .db
        .put(
            "nodes",
            &json!({"id": "w_429", "url": fb429_worker, "seen": now()}),
        )
        .unwrap();
    fb429_app
        .db
        .put(
            "models",
            &json!({"id": "vlm-429-fb", "name": "FB", "engine": "ollama", "type": "vlm", "model": "qwen3-vl:2b"}),
        )
        .unwrap();
    fb429_app
        .db
        .put(
            "models",
            &json!({"id": "vlm-429", "name": "P", "engine": "ollama", "type": "vlm", "model": "qwen3-vl:2b", "fallback_id": "vlm-429-fb"}),
        )
        .unwrap();
    let fb429_resp = fb429_app.chat(img_payload("vlm-429")).await.unwrap();
    assert_eq!(fb429_resp.status(), StatusCode::OK);
    assert_eq!(*fb429_seen.lock().unwrap(), vec!["vlm-429", "vlm-429-fb"]);
}
