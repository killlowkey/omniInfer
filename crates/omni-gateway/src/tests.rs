use super::*;
use axum::http::header;
async fn serve(router: Router) -> String {
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(socket, router).await.unwrap() });
    url
}
fn new_app() -> App {
    App::new(":memory:", "admin".into(), "worker".into()).unwrap()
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
    let base = serve(app.router("web/dist")).await;
    for api in ["messages", "chat/completions"] {
        let image = if api == "messages" {
            json!({"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"QQ=="}})
        } else {
            json!({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,QQ=="}})
        };
        let r=reqwest::Client::new().post(format!("{base}/v1/{api}")).header("x-api-key","admin").json(&json!({"model":"demo","stream":true,"max_tokens":80,"messages":[{"role":"user","content":[image]}]})).send().await.unwrap();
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
    let base = serve(app.router("web/dist")).await;
    let client = reqwest::Client::new();
    let created: Value = client
        .post(format!("{base}/api/v1/apps"))
        .bearer_auth("admin")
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
        .bearer_auth("admin")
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

    // Rotating invalidates old key and issues a new one
    let rotated: Value = client
        .post(format!("{base}/api/v1/apps/{app_id}/rotate"))
        .bearer_auth("admin")
        .json(&json!({}))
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
        .bearer_auth("admin")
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
        .bearer_auth("admin")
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
        .bearer_auth("admin")
        .send()
        .await
        .unwrap();
    assert!(del.status().is_success());
    let docs_after: Vec<Value> = client
        .get(format!("{base}/api/v1/knowledge-bases/sop/documents"))
        .bearer_auth("admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!docs_after.iter().any(|d| d["id"] == doc_id));
}
