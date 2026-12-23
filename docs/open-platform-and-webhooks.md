# 开放平台与推送

管理员在控制台创建应用，保存创建时返回的 key。服务端仅持久化其摘要。重新提交相同应用 ID 会生成新密钥，删除应用即可撤销。QPS 同时决定令牌桶容量和每秒补充速率。请求使用 Authorization Bearer 或 x-api-key。无凭证返回 401，权限不足返回 403，限流返回 429。完整开放路由示例见服务的 GET /openapi.json。

| Scope | 路由 |
| --- | --- |
| chat | GET /v1/models，POST /v1/chat/completions、/v1/messages |
| embed | POST /v1/embeddings |
| infer | POST /open/v1/algorithms/{id}/infer |
| kb | POST /open/v1/kb/{id}/search |
| run | POST /open/v1/pipelines/{id}/run |
| jobs | POST /open/v1/jobs，GET /open/v1/jobs/{id} |

应用权限按操作类型生效。同一操作可访问组织内的全部对应资源。授权 run 或 jobs 意味着可以触发流程中配置的检索、模型和推送。不同应用不可互查任务。jobs 接收 pipeline_id 和 input，返回含 id 的任务记录。为应用绑定已注册的 callback_id 后，完成或失败时向指定接收器推送 job.completed。回调无法覆盖任务状态，以查询结果为准。

## 官方客户端

在 Worker 环境注入 OPENAI_API_KEY、ANTHROPIC_API_KEY 或 VLLM_API_KEY，在控制台注册对应 engine 和上游 model。OpenAI 兼容 base_url 通常包含 /v1，Anthropic 客户端使用服务根地址。网关按模型 ID 选后端，可交叉使用两类客户端。以下使用应用密钥与预置演示模型。

```python
import os
from openai import OpenAI
from anthropic import Anthropic

key = os.environ["OMNI_APP_KEY"]
base = "http://127.0.0.1:8080"
messages = [{"role": "user", "content": "你好"}]
print(OpenAI(api_key=key, base_url=base + "/v1").chat.completions.create(
    model="demo", messages=messages
).choices[0].message.content)
with Anthropic(api_key=key, base_url=base).messages.stream(
    model="demo", messages=messages, max_tokens=128
) as stream:
    for text in stream.text_stream:
        print(text, end="")
```

```sh
curl -N -H "x-api-key: $OMNI_APP_KEY" -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/messages \
  -d '{"model":"demo","messages":[{"role":"user","content":"你好"}],"max_tokens":128,"stream":true}'
```

当前网关覆盖系统提示、文本、图片 URL 和 Base64、温度、最大输出长度、流式文本和非流式文本。兼容子集未实现工具调用、完整计费统计及所有厂商专属参数。向量接口接收文本或文本数组，返回浮点向量。非云端演示结果不代表真实模型精度。

## Webhook

配置接收地址、format、events 和签名密钥。json 发送 id、event、created 和 data。dingtalk、feishu、wecom 将事件转为机器人文本。启用机器人自己的签名校验时需要接收端适配相应平台规则。地址中可能包含机器人令牌，请保护配置和数据库。

全局 events 可指定 stream.triggered、algorithm.detected、alert.confirmed、pipeline.completed、pipeline.failed、job.completed 或 *。被过滤的告警只保留审计。webhook_push 节点和指定的任务回调直接路由到指定接收器。订阅和节点同时配置可能产生多次通知。

配置 secret 后，头 X-Omni-Signature 为 sha256= 加原始请求体 HMAC-SHA256 小写十六进制。验签前保留字节流，验证后再解析 JSON。按事件 id 去重，检查 created 是否符合业务时间窗口。X-Omni-Delivery 表示本次投递记录。同一次自动重试沿用该 ID，手工重推会新建投递记录。通用接收器响应 2xx 表示接受。单次请求超时 8 秒，首次失败后按 2、4、8 秒等待，最多共四次尝试。待发送队列随数据库保留。

```python
import hashlib
import hmac

def verify(secret: str, raw_body: bytes, supplied: str) -> bool:
    mac = hmac.new(secret.encode(), raw_body, hashlib.sha256)
    return hmac.compare_digest("sha256=" + mac.hexdigest(), supplied)
```

控制台使用 GET /api/v1/events/stream 接收实时事件，重连后可从 /api/v1/events 查询已有记录。
