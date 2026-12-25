use super::*;

struct OpDef<'a> {
    path: &'a str,
    method: &'a str,
    tag: &'a str,
    summary: &'a str,
    scope: &'a str,
    public: bool,
    idempotent: bool,
    sample: Value,
}

pub async fn openapi() -> Json<Value> {
    let defs: &[OpDef<'_>] = &[
        // --- App Key Self-Service ---
        OpDef {
            path: "/open/v1/apps/apply",
            method: "post",
            tag: "App Keys",
            summary: "业务应用自助申请独立 API Key",
            scope: "public",
            public: true,
            idempotent: false,
            sample: json!({"name":"园区安防中台","applicant":"张三","contact":"zhangsan@example.com","tenant_id":"park-north","scopes":["streams:read","streams:write","alerts:read","alerts:write","webhooks:manage"],"qps":50,"reason":"对接监控点位与告警工单"}),
        },
        OpDef {
            path: "/open/v1/apps/claim",
            method: "post",
            tag: "App Keys",
            summary: "查询审批进度并一次性领取应用密钥",
            scope: "public",
            public: true,
            idempotent: false,
            sample: json!({"request_id":"req_xxx","claim_secret":"claim_xxx"}),
        },
        OpDef {
            path: "/open/v1/usage",
            method: "get",
            tag: "App Keys",
            summary: "查询当前应用配额与每日调用量统计",
            scope: "*",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        // --- Chat & Embeddings ---
        OpDef {
            path: "/v1/models",
            method: "get",
            tag: "Chat & Embeddings",
            summary: "获取可用模型列表 (OpenAI 兼容)",
            scope: "chat",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/v1/chat/completions",
            method: "post",
            tag: "Chat & Embeddings",
            summary: "多模态对话补全 (OpenAI 兼容)",
            scope: "chat",
            public: false,
            idempotent: false,
            sample: json!({"model":"demo","messages":[{"role":"user","content":"你好"}],"stream":false}),
        },
        OpDef {
            path: "/v1/messages",
            method: "post",
            tag: "Chat & Embeddings",
            summary: "多模态对话补全 (Anthropic 兼容)",
            scope: "chat",
            public: false,
            idempotent: false,
            sample: json!({"model":"demo","max_tokens":256,"messages":[{"role":"user","content":"你好"}]}),
        },
        OpDef {
            path: "/v1/embeddings",
            method: "post",
            tag: "Chat & Embeddings",
            summary: "文本向量化",
            scope: "embed",
            public: false,
            idempotent: false,
            sample: json!({"model":"demo","input":["烟火处置规范"]}),
        },
        // --- Vision, KB & Pipelines ---
        OpDef {
            path: "/open/v1/kb/{id}/search",
            method: "post",
            tag: "Vision & Pipelines",
            summary: "知识库混合检索",
            scope: "kb",
            public: false,
            idempotent: false,
            sample: json!({"query":"烟火","top_k":3}),
        },
        OpDef {
            path: "/open/v1/algorithms/{id}/infer",
            method: "post",
            tag: "Vision & Pipelines",
            summary: "单图算法推理",
            scope: "infer",
            public: false,
            idempotent: false,
            sample: json!({"image":"base64"}),
        },
        OpDef {
            path: "/open/v1/pipelines/{id}/run",
            method: "post",
            tag: "Vision & Pipelines",
            summary: "同步执行推理流程",
            scope: "run",
            public: false,
            idempotent: true,
            sample: json!({"query":"质检","external_id":"order-1001","metadata":{"line":"A1"}}),
        },
        OpDef {
            path: "/open/v1/jobs",
            method: "get",
            tag: "Vision & Pipelines",
            summary: "查询当前应用的异步任务列表",
            scope: "jobs",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/jobs",
            method: "post",
            tag: "Vision & Pipelines",
            summary: "提交异步任务（支持按次指定动态 callback_url）",
            scope: "jobs",
            public: false,
            idempotent: true,
            sample: json!({"pipeline_id":"qa","external_id":"task-2026","metadata":{"biz":"inspection"},"callback_url":"https://biz.example.com/omni/callback","input":{"query":"质检"}}),
        },
        OpDef {
            path: "/open/v1/jobs/{id}",
            method: "get",
            tag: "Vision & Pipelines",
            summary: "查询异步任务状态与结果",
            scope: "jobs",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        // --- Streams ---
        OpDef {
            path: "/open/v1/streams",
            method: "get",
            tag: "Streams",
            summary: "获取视频流列表（自动按租户过滤，支持 external_id 检索）",
            scope: "streams:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/streams",
            method: "post",
            tag: "Streams",
            summary: "创建或更新视频流（支持 external_id 与 metadata 透传）",
            scope: "streams:write",
            public: false,
            idempotent: true,
            sample: json!({"id":"cam-gate-1","name":"东门入口","url":"rtsp://10.0.0.10/stream1","algorithm_id":"yolo-industrial","pipeline_id":"security","fps":2.0,"external_id":"BIZ_CAM_001","metadata":{"building":"A栋"}}),
        },
        OpDef {
            path: "/open/v1/streams/page",
            method: "get",
            tag: "Streams",
            summary: "分页检索视频流",
            scope: "streams:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/streams/{id}",
            method: "get",
            tag: "Streams",
            summary: "获取单条视频流详情",
            scope: "streams:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/streams/{id}",
            method: "put",
            tag: "Streams",
            summary: "更新视频流配置",
            scope: "streams:write",
            public: false,
            idempotent: false,
            sample: json!({"name":"东门入口(改)","url":"rtsp://10.0.0.10/stream1","algorithm_id":"yolo-industrial","pipeline_id":"security","fps":2.0}),
        },
        OpDef {
            path: "/open/v1/streams/{id}",
            method: "delete",
            tag: "Streams",
            summary: "删除已停止的视频流",
            scope: "streams:write",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/streams/{id}/start",
            method: "post",
            tag: "Streams",
            summary: "启动视频流实时分析",
            scope: "streams:write",
            public: false,
            idempotent: false,
            sample: json!({}),
        },
        OpDef {
            path: "/open/v1/streams/{id}/stop",
            method: "post",
            tag: "Streams",
            summary: "停止视频流分析",
            scope: "streams:write",
            public: false,
            idempotent: false,
            sample: json!({}),
        },
        OpDef {
            path: "/open/v1/streams/{id}/snapshot",
            method: "get",
            tag: "Streams",
            summary: "获取最新抓拍帧与检测框",
            scope: "streams:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/streams/{id}/mjpeg",
            method: "get",
            tag: "Streams",
            summary: "拉取 MJPEG 实时预览流",
            scope: "streams:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/streams/{id}/events",
            method: "get",
            tag: "Streams",
            summary: "订阅单路视频实时检测 SSE 事件",
            scope: "streams:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/streams/multiplex",
            method: "post",
            tag: "Streams",
            summary: "多路视频二进制复用拉流",
            scope: "streams:read",
            public: false,
            idempotent: false,
            sample: json!({"streams":[{"id":"cam-gate-1","max_width":640,"max_fps":10}]}),
        },
        // --- Devices ---
        OpDef {
            path: "/open/v1/devices",
            method: "get",
            tag: "Devices",
            summary: "查询 ONVIF / GB28181 设备列表",
            scope: "devices:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/devices",
            method: "post",
            tag: "Devices",
            summary: "注册或更新摄像头设备",
            scope: "devices:write",
            public: false,
            idempotent: true,
            sample: json!({"name":"东门球机","protocol":"onvif","endpoint":"http://10.0.0.20/onvif/device_service","external_id":"DEV_001","metadata":{"zone":"east"}}),
        },
        OpDef {
            path: "/open/v1/devices/{id}",
            method: "get",
            tag: "Devices",
            summary: "查询单台设备详情与通道",
            scope: "devices:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/devices/{id}",
            method: "delete",
            tag: "Devices",
            summary: "删除设备",
            scope: "devices:write",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/devices/{id}/sync",
            method: "post",
            tag: "Devices",
            summary: "同步设备通道目录",
            scope: "devices:write",
            public: false,
            idempotent: false,
            sample: json!({}),
        },
        OpDef {
            path: "/open/v1/devices/{id}/ptz",
            method: "post",
            tag: "Devices",
            summary: "云台 PTZ 控制",
            scope: "devices:write",
            public: false,
            idempotent: false,
            sample: json!({"action":"left","speed":0.5}),
        },
        OpDef {
            path: "/open/v1/devices/{id}/channels/bind",
            method: "post",
            tag: "Devices",
            summary: "将设备通道一键绑定为视频分析流",
            scope: "devices:write",
            public: false,
            idempotent: false,
            sample: json!({"algorithm_id":"yolo-industrial","pipeline_id":"security","auto_start":true}),
        },
        // --- Alerts & Evidence ---
        OpDef {
            path: "/open/v1/alerts",
            method: "get",
            tag: "Alerts & Evidence",
            summary: "分页查询告警（自动附带免密签名 evidence_urls）",
            scope: "alerts:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/alerts/stats",
            method: "get",
            tag: "Alerts & Evidence",
            summary: "获取告警漏斗与复核统计",
            scope: "alerts:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/alerts/search",
            method: "post",
            tag: "Alerts & Evidence",
            summary: "自然语言语义检索告警",
            scope: "alerts:read",
            public: false,
            idempotent: false,
            sample: json!({"query":"未戴安全帽","top_k":10}),
        },
        OpDef {
            path: "/open/v1/alerts/{id}",
            method: "get",
            tag: "Alerts & Evidence",
            summary: "查询单条告警详情与签名证据链接",
            scope: "alerts:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/alerts/{id}/triage",
            method: "post",
            tag: "Alerts & Evidence",
            summary: "业务侧回写单条告警人工复核结果",
            scope: "alerts:write",
            public: false,
            idempotent: true,
            sample: json!({"verdict":"confirmed","note":"现场值班员已确认"}),
        },
        OpDef {
            path: "/open/v1/alerts/batch-triage",
            method: "post",
            tag: "Alerts & Evidence",
            summary: "批量回写告警复核结果",
            scope: "alerts:write",
            public: false,
            idempotent: true,
            sample: json!({"ids":["al_1","al_2"],"verdict":"false_positive","note":"反光误报"}),
        },
        OpDef {
            path: "/open/v1/alerts/{id}/evidence-urls",
            method: "post",
            tag: "Alerts & Evidence",
            summary: "重新签发指定有效期的免密证据图临时访问链接",
            scope: "alerts:read",
            public: false,
            idempotent: false,
            sample: json!({"ttl_sec":3600}),
        },
        OpDef {
            path: "/open/v1/evidence/{alert_id}/{filename}",
            method: "get",
            tag: "Alerts & Evidence",
            summary: "下载告警证据图（支持 ?exp=&sig= 免密签名或 alerts:read 应用密钥）",
            scope: "alerts:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        // --- Webhooks & Events ---
        OpDef {
            path: "/open/v1/webhooks",
            method: "get",
            tag: "Webhooks & Events",
            summary: "查询当前租户的 Webhook 通道",
            scope: "webhooks:manage",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/webhooks",
            method: "post",
            tag: "Webhooks & Events",
            summary: "创建或更新 Webhook（支持自定义 headers、过滤条件、超时与重试次数）",
            scope: "webhooks:manage",
            public: false,
            idempotent: false,
            sample: json!({"name":"业务告警回调","url":"https://biz.example.com/hook","format":"json","secret":"my-secret","events":["alert.confirmed"],"headers":{"X-Biz-Token":"abc"},"filters":{"risk_levels":["high","medium"]},"timeout_sec":10,"max_attempts":8}),
        },
        OpDef {
            path: "/open/v1/webhooks/{id}",
            method: "delete",
            tag: "Webhooks & Events",
            summary: "删除 Webhook 通道",
            scope: "webhooks:manage",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/webhooks/{id}/test",
            method: "post",
            tag: "Webhooks & Events",
            summary: "发送测试回调",
            scope: "webhooks:manage",
            public: false,
            idempotent: false,
            sample: json!({}),
        },
        OpDef {
            path: "/open/v1/deliveries",
            method: "get",
            tag: "Webhooks & Events",
            summary: "查询 Webhook 投递记录（含 HTTP 状态码与耗时）",
            scope: "webhooks:manage",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
        OpDef {
            path: "/open/v1/deliveries/{id}/retry",
            method: "post",
            tag: "Webhooks & Events",
            summary: "手动重推单条投递",
            scope: "webhooks:manage",
            public: false,
            idempotent: false,
            sample: json!({}),
        },
        OpDef {
            path: "/open/v1/deliveries/retry-failed",
            method: "post",
            tag: "Webhooks & Events",
            summary: "批量重推失败投递",
            scope: "webhooks:manage",
            public: false,
            idempotent: false,
            sample: json!({"limit":100}),
        },
        OpDef {
            path: "/open/v1/events/stream",
            method: "get",
            tag: "Webhooks & Events",
            summary: "订阅租户隔离的实时 SSE 事件流",
            scope: "events:read",
            public: false,
            idempotent: false,
            sample: Value::Null,
        },
    ];

    let mut paths = serde_json::Map::new();
    for d in defs {
        let mut params = Vec::new();
        for seg in d.path.split('/') {
            if let Some(name) = seg.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
                params.push(
                    json!({"in":"path","name":name,"required":true,"schema":{"type":"string"}}),
                );
            }
        }
        if d.idempotent {
            params.push(json!({
                "in": "header",
                "name": "Idempotency-Key",
                "required": false,
                "description": "可选写操作幂等键（1..128 字符，24 小时内相同键与请求体直接回放）",
                "schema": {"type": "string"}
            }));
        }
        let mut op = json!({
            "tags": [d.tag],
            "summary": d.summary,
            "x-scope": d.scope,
            "responses": {
                "200": {"description": "JSON、SSE 或二进制媒体流响应"},
                "400": {"description": "请求参数错误"},
                "401": {"description": "缺少或无效的应用独立 API Key"},
                "403": {"description": "应用权限 Scope 不足或跨租户越权"},
                "404": {"description": "资源不存在"},
                "409": {"description": "Idempotency-Key 冲突或并发执行中"},
                "429": {"description": "触发应用级 QPS 限流（见 X-RateLimit-* 与 Retry-After）"}
            }
        });
        if !params.is_empty() {
            op["parameters"] = Value::Array(params);
        }
        if !d.sample.is_null() {
            op["requestBody"] = json!({
                "required": true,
                "content": {
                    "application/json": {
                        "schema": {"type": "object"},
                        "example": d.sample
                    }
                }
            });
        }
        if d.public {
            op["security"] = json!([]);
        }
        let entry = paths.entry(d.path.to_owned()).or_insert_with(|| json!({}));
        entry[d.method] = op;
    }

    Json(json!({
        "openapi": "3.1.0",
        "info": {
            "title": "OmniInfer Open Platform API",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "每个业务应用须通过 /open/v1/apps/apply 或控制台独立申请专属 App Key，不支持统一全局 API Key。所有应用请求返回 X-RateLimit-Limit/Remaining/Reset 响应头。"
        },
        "paths": Value::Object(paths),
        "components": {
            "securitySchemes": {
                "bearer": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "应用独立 API Key（omni-...）"
                },
                "key": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "x-api-key",
                    "description": "应用独立 API Key（omni-...）"
                }
            }
        },
        "security": [{"bearer": []}, {"key": []}]
    }))
}
