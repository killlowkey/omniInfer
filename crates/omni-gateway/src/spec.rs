use super::*;
pub async fn openapi() -> Json<Value> {
    let mut paths = json!({});
    for (path, scope, sample) in [
        ("/v1/models", "chat", Value::Null),
        (
            "/v1/chat/completions",
            "chat",
            json!({"model":"demo","messages":[{"role":"user","content":"你好"}],"stream":false}),
        ),
        (
            "/v1/messages",
            "chat",
            json!({"model":"demo","max_tokens":256,"messages":[{"role":"user","content":"你好"}]}),
        ),
        (
            "/v1/embeddings",
            "embed",
            json!({"model":"demo","input":["text"]}),
        ),
        (
            "/open/v1/kb/{id}/search",
            "kb",
            json!({"query":"烟火","top_k":3}),
        ),
        (
            "/open/v1/algorithms/{id}/infer",
            "infer",
            json!({"image":"base64"}),
        ),
        (
            "/open/v1/pipelines/{id}/run",
            "run",
            json!({"query":"质检"}),
        ),
        (
            "/open/v1/jobs",
            "jobs",
            json!({"pipeline_id":"qa","input":{"query":"质检"}}),
        ),
        ("/open/v1/jobs/{id}", "jobs", Value::Null),
    ] {
        let mut op = json!({"summary":format!("{scope} · {path}"),"x-scope":scope,"responses":{"200":{"description":"JSON or SSE for streaming chat"},"401":{"description":"Missing key"},"403":{"description":"Scope denied"},"429":{"description":"Rate limited"}}});
        if path.contains("{id}") {
            op["parameters"] =
                json!([{"in":"path","name":"id","required":true,"schema":{"type":"string"}}]);
        }
        let method = if sample.is_null() {
            "get"
        } else {
            op["requestBody"] = json!({"required":true,"content":{"application/json":{"schema":{"type":"object"},"example":sample}}});
            "post"
        };
        paths[path][method] = op;
    }
    Json(
        json!({"openapi":"3.1.0","info":{"title":"OmniInfer","version":env!("CARGO_PKG_VERSION")},"paths":paths,"components":{"securitySchemes":{"bearer":{"type":"http","scheme":"bearer"},"key":{"type":"apiKey","in":"header","name":"x-api-key"}}},"security":[{"bearer":[]},{"key":[]}]}),
    )
}
