# 开放平台、独立应用密钥与 Webhook 对接指南

OmniInfer 采用**双轨鉴权隔离**架构，不设统一的全局业务 API Key：

- **管理控制台 (`/api/v1/*`)**：管理员使用账号密码通过 `POST /api/v1/auth/login` 登录，服务端签发默认 30 天有效（`OMNI_SESSION_TTL_SEC`，默认 `2592000` 秒）的 HS256 JWT（同时写入 `HttpOnly` Cookie `omni_session` 并在响应体返回 `token`，支持 Cookie 或 `Authorization: Bearer <jwt>` 鉴权）。首次启动通过 `OMNI_ADMIN_USER`（默认 `admin`）与 `OMNI_ADMIN_PASSWORD`（本地回环默认 `admin123`，非回环须 >= 12 位）初始化。
- **对外开放接口 (`/v1/*`, `/open/v1/*`)**：每个接入的业务系统须独立申请并持有自己的专属 App Key（`omni-...`），支持独立租户隔离（`tenant_id`）、资源白名单、QPS 限流与标准限流响应头（`X-RateLimit-Limit` / `X-RateLimit-Remaining` / `X-RateLimit-Reset` / `Retry-After`）、双密钥平滑轮换、写操作幂等键（`Idempotency-Key`）与每日用量审计。

## 独立应用密钥申请流程

支持两种签发方式：

1. **业务方自助申请 + 管理员审批**：
   - 业务方调用 `POST /open/v1/apps/apply` 提交应用名称、申请人、所属租户与权限范围，获得 `request_id` 与 `claim_secret`。
   - 管理员在控制台“开放平台 -> 申请审批”批准并签发。
   - 业务方调用 `POST /open/v1/apps/claim` 凭 `request_id` 与 `claim_secret` **一次性领取**明文 `key`（领取后服务端自动擦除明文，仅留摘要）。
2. **管理员直接签发**：管理员在控制台“开放平台 -> 应用”直接创建应用、配置 `tenant_id`、Scope 与白名单，并支持带宽限期（默认 24 小时）的双密钥无缝轮换。

## 权限 Scope 与开放路由

完整 OpenAPI 3.1 规范见 `GET /openapi.json`。

| Scope | 路由 |
| --- | --- |
| `chat` | `GET /v1/models`，`POST /v1/chat/completions`、`POST /v1/messages` |
| `embed` | `POST /v1/embeddings` |
| `infer` | `POST /open/v1/algorithms/{id}/infer` |
| `kb` | `POST /open/v1/kb/{id}/search` |
| `run` | `POST /open/v1/pipelines/{id}/run`（支持 `Idempotency-Key`） |
| `jobs` | `GET/POST /open/v1/jobs`（支持 `Idempotency-Key` 与动态 `callback_url`），`GET /open/v1/jobs/{id}` |
| `streams:read` | `GET /open/v1/streams`、`/page`、`/{id}`、`/{id}/snapshot`、`/{id}/mjpeg`、`/{id}/events`，`POST /open/v1/streams/multiplex` |
| `streams:write` | `POST /open/v1/streams`、`PUT/DELETE /open/v1/streams/{id}`、`POST /open/v1/streams/{id}/start\|stop` |
| `devices:read` | `GET /open/v1/devices`、`GET /open/v1/devices/{id}` |
| `devices:write` | `POST /open/v1/devices`、`DELETE /open/v1/devices/{id}`、`sync`、`ptz`、`channels/bind` |
| `alerts:read` | `GET /open/v1/alerts`、`/stats`、`/{id}`，`POST /open/v1/alerts/search`、`/{id}/evidence-urls`，`GET /open/v1/evidence/{alert_id}/{filename}` |
| `alerts:write` | `POST /open/v1/alerts/{id}/triage`、`POST /open/v1/alerts/batch-triage` |
| `webhooks:manage` | `GET/POST /open/v1/webhooks`、`DELETE/test`，`GET /open/v1/deliveries`、`retry`、`retry-failed` |
| `events:read` | `GET /open/v1/events/stream`（自动按租户过滤） |
| 任意有效应用 Key | `GET /open/v1/usage`（自查本应用每日调用与限流统计） |

## 业务上下文透传与证据图外链

- 设备、视频流、告警与异步任务原生支持 `tenant_id`、`external_id` 与 `metadata`（最大 16 KB JSON 对象），并在 `Device -> Stream -> Trigger -> Alert -> Webhook` 全链路自动透传。
- 配置 `OMNI_PUBLIC_BASE_URL` 后，告警详情与 Webhook payload 自动附加免密临时签名外链 `evidence_urls`（有效时长由 `OMNI_EVIDENCE_URL_TTL_SEC` 控制，默认 3600 秒），业务前端 `<img>` 或工单系统可直接加载，无需传递任何鉴权头。

## 生产级 Webhook 推送与验签

- 通道支持 `enabled`、`tenant_id`、`headers`（自定义请求头，禁止覆盖保留头）、`filters`（`stream_ids` / `regions` / `risk_levels` / `pipeline_ids` / `min_score`）、`timeout_sec`（默认 10s）与 `max_attempts`（默认 8 次，指数退避 + 抖动覆盖约 2 小时）。
- 请求头附带 `X-Omni-Delivery`、`X-Omni-Event`、`X-Omni-Timestamp`、`X-Omni-Signature`（V1 兼容）以及防重放签名 `X-Omni-Signature-V2: t=<ts>,v1=<hmac_sha256(ts + "." + body)>`。

```python
import hashlib
import hmac
import time

def verify_v2(secret: str, raw_body: bytes, sig_header: str, tolerance_sec: int = 300) -> bool:
    parts = dict(item.split("=", 1) for item in sig_header.split(","))
    ts = int(parts["t"])
    if abs(time.time() - ts) > tolerance_sec:
        return False
    expected = hmac.new(
        secret.encode(),
        f"{ts}.".encode() + raw_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, parts["v1"])
```

## 跨域与留存配置

- 通过 `OMNI_CORS_ORIGINS` 配置允许跨域的业务前端来源（逗号分隔或 `*`）。
- 通过 `OMNI_RETENTION_ALERTS_MAX`（默认 50000）、`OMNI_RETENTION_DELIVERIES_MAX`（默认 20000，保护 24h 内失败投递）、`OMNI_RETENTION_JOBS_MAX` / `EVENTS_MAX` / `RUNS_MAX`（默认 10000）控制历史数据留存上限。
