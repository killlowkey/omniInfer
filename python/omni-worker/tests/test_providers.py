import json

import anthropic
import httpx
import httpx2
import openai
import pytest

from omni_worker.providers import AnthropicAdapter, OpenAIAdapter, adapter
from omni_worker.schemas import Chat, ModelSpec


def sse(items):
    lib = httpx2 if items[0].get("type") == "message_start" else httpx
    return lib.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(
            (("event: " + item["type"] + "\n") if "type" in item else "")
            + "data: "
            + json.dumps(item)
            + "\n\n"
            for item in items
        ),
    )


@pytest.mark.parametrize("engine", ["openai", "vllm", "anthropic"])
async def test_sdk(monkeypatch, engine):
    transport = httpx2 if engine == "anthropic" else httpx
    spec = ModelSpec(id="1", name="test", engine=engine)
    messages = [
        {"role": "system", "content": "guide"},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,YQ=="},
                }
            ],
        },
    ]
    c = Chat(model=spec, max_tokens=12, messages=messages)
    provider = adapter(spec)

    def mock(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            return transport.Response(
                200,
                json={
                    "object": "list",
                    "model": "test",
                    "data": [{"object": "embedding", "embedding": [0.5], "index": 0}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        if engine == "anthropic":
            assert body["system"][0]["text"] == "guide"
            assert body["messages"][0]["content"][0]["source"]["data"] == "YQ=="
            msg = {
                "id": "msg",
                "model": "test",
                "role": "assistant",
                "type": "message",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 2},
            }
            if body.get("stream"):
                return sse(
                    [
                        {"type": "message_start", "message": msg},
                        {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {"type": "text", "text": ""},
                        },
                        *[
                            {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "text_delta", "text": x},
                            }
                            for x in "ok"
                        ],
                        {"type": "content_block_stop", "index": 0},
                        {"type": "message_stop"},
                    ]
                )
            return transport.Response(
                200, json={**msg, "content": [{"type": "text", "text": "ok"}]}
            )
        assert body["messages"] == messages
        base = {"id": "id", "model": "test", "created": 10}
        if body.get("stream"):
            return sse(
                [
                    {
                        **base,
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": x}}],
                    }
                    for x in "ok"
                ]
            )
        return transport.Response(
            200,
            json={
                **base,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            },
        )

    def client(cls):
        return cls(
            api_key="dummy",
            http_client=transport.AsyncClient(transport=transport.MockTransport(mock)),
        )

    monkeypatch.setattr(
        OpenAIAdapter, "client", lambda self: client(openai.AsyncOpenAI)
    )
    monkeypatch.setattr(
        AnthropicAdapter, "client", lambda self: client(anthropic.AsyncAnthropic)
    )
    assert [obj async for obj in provider.generate(c)] == [
        {"text": "ok", "input_tokens": 1, "output_tokens": 2}
    ]
    c.stream = True
    assert [obj["text"] async for obj in provider.generate(c)] == ["o", "k"]
    if engine != "anthropic":
        assert await provider.embed(["hello"]) == [[0.5]]


def test_provider_no_openai_key_leak_and_key_env_allowlist(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    spec = ModelSpec(id="ds", name="DeepSeek", engine="deepseek")
    provider = OpenAIAdapter(spec)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        provider.client()

    bad_spec = ModelSpec(
        id="evil",
        name="Evil",
        engine="openai",
        key_env="OMNI_WORKER_TOKEN",
    )
    with pytest.raises(ValueError, match="disallowed key_env"):
        OpenAIAdapter(bad_spec)


def test_disabled_model_rejected():
    spec = ModelSpec(
        id="qwen-vlm",
        name="Aliyun VLM",
        engine="dashscope",
        disabled=True,
    )
    with pytest.raises(ValueError, match="disabled"):
        adapter(spec)


async def test_ollama_reasoning_extraction_and_structured_options(monkeypatch):
    spec = ModelSpec(
        id="ollama-qwen3-vl",
        name="Qwen3-VL",
        engine="ollama",
        model="qwen3-vl:2b",
    )
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "vlm_review",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "confirmed": {"type": "boolean"},
                    "description": {"type": "string"},
                },
                "required": ["confirmed", "description"],
            },
        },
    }
    seen_bodies: list[dict] = []

    def mock(request):
        body = json.loads(request.content)
        seen_bodies.append(body)
        if body.get("stream"):
            return sse(
                [
                    {
                        "id": "c1",
                        "object": "chat.completion.chunk",
                        "created": 10,
                        "model": "qwen3-vl:2b",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "", "reasoning": "think "},
                            }
                        ],
                    },
                    {
                        "id": "c1",
                        "object": "chat.completion.chunk",
                        "created": 10,
                        "model": "qwen3-vl:2b",
                        "choices": [{"index": 0, "delta": {"content": "最终答复"}}],
                    },
                ]
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 10,
                "model": "qwen3-vl:2b",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning": '{"confirmed": true, "description": "检测到人员"}',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 15,
                    "total_tokens": 25,
                },
            },
        )

    monkeypatch.setattr(
        OpenAIAdapter,
        "client",
        lambda self: openai.AsyncOpenAI(
            api_key="local",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(mock)),
        ),
    )

    provider = adapter(spec)
    c = Chat(
        model=spec,
        max_tokens=256,
        messages=[{"role": "user", "content": "复核异常"}],
        response_format=schema,
    )
    out = [obj async for obj in provider.generate(c)]
    assert out == [
        {
            "text": '{"confirmed": true, "description": "检测到人员"}',
            "input_tokens": 10,
            "output_tokens": 15,
        }
    ]
    assert seen_bodies[0]["reasoning_effort"] == "none"
    assert seen_bodies[0]["response_format"] == schema

    # Streaming ignores reasoning chunks when real content arrives
    c_stream = Chat(
        model=spec,
        max_tokens=128,
        stream=True,
        messages=[{"role": "user", "content": "你好"}],
    )
    assert [obj["text"] async for obj in provider.generate(c_stream)] == ["最终答复"]


async def test_openai_compat_downgrades_unsupported_structured_params(monkeypatch):
    spec = ModelSpec(id="vllm-1", name="vllm", engine="vllm", model="qwen")
    attempts: list[dict] = []

    def mock(request):
        body = json.loads(request.content)
        attempts.append(body)
        if "reasoning_effort" in body or (
            isinstance(body.get("response_format"), dict)
            and body["response_format"].get("type") == "json_schema"
        ):
            return httpx.Response(
                400,
                json={"error": {"message": "unsupported parameter"}},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 10,
                "model": "qwen",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '{"confirmed": false, "description": "ok"}',
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(
        OpenAIAdapter,
        "client",
        lambda self: openai.AsyncOpenAI(
            api_key="local",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(mock)),
        ),
    )

    provider = adapter(spec)
    c = Chat(
        model=spec,
        max_tokens=128,
        messages=[{"role": "user", "content": "check"}],
        reasoning_effort="none",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": {"type": "object"}},
        },
    )
    out = [obj async for obj in provider.generate(c)]
    assert out[0]["text"] == '{"confirmed": false, "description": "ok"}'
    assert len(attempts) == 3
    assert "reasoning_effort" in attempts[0]
    assert "reasoning_effort" not in attempts[1]
    assert attempts[2]["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    ("error_msg", "expected_category"),
    [
        ("model does not support images", "model does not support image/vision input"),
        ("model 'qwen2.5:14b' not found", "model not found"),
        ("maximum context length exceeded", "context length exceeded"),
    ],
)
async def test_openai_compat_stops_immediately_on_non_parameter_400(
    monkeypatch, error_msg, expected_category
):
    from omni_worker.providers import UpstreamBadRequestError

    spec = ModelSpec(id="oll-1", name="ollama", engine="ollama", model="qwen2.5:14b")
    attempts: list[dict] = []

    def mock(request):
        attempts.append(json.loads(request.content))
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": (
                        f"{error_msg} "
                        '(Bearer sk-secret1234567890, "api_key":"sk-json-999", '
                        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==)"
                    )
                }
            },
        )

    monkeypatch.setattr(
        OpenAIAdapter,
        "client",
        lambda self: openai.AsyncOpenAI(
            api_key="local",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(mock)),
        ),
    )

    provider = adapter(spec)
    c = Chat(
        model=spec,
        max_tokens=128,
        messages=[{"role": "user", "content": "check"}],
        reasoning_effort="none",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": {"type": "object"}},
        },
    )
    with pytest.raises(UpstreamBadRequestError) as exc_info:
        _ = [obj async for obj in provider.generate(c)]
    assert len(attempts) == 1
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
    msg = str(exc_info.value)
    assert "qwen2.5:14b" in msg
    assert expected_category in msg
    assert "sk-secret1234567890" not in msg
    assert "sk-json-999" not in msg
    assert "iVBORw0KGgo" not in msg


async def test_openai_compat_unknown_400_returns_generic_message(monkeypatch):
    from omni_worker.providers import UpstreamBadRequestError

    spec = ModelSpec(id="oll-u", name="ollama", engine="ollama", model="m-unknown")

    def mock(_request):
        return httpx.Response(
            400,
            json={"error": {"message": '{"api_key":"sk-bare-secret","raw":"boom"}'}},
        )

    monkeypatch.setattr(
        OpenAIAdapter,
        "client",
        lambda self: openai.AsyncOpenAI(
            api_key="local",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(mock)),
        ),
    )

    provider = adapter(spec)
    c = Chat(model=spec, max_tokens=32, messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(UpstreamBadRequestError) as exc_info:
        _ = [obj async for obj in provider.generate(c)]
    msg = str(exc_info.value)
    assert "upstream rejected request (HTTP 400)" in msg
    assert "sk-bare-secret" not in msg


async def test_worker_chat_returns_400_sanitized_for_upstream_bad_request(monkeypatch):
    from fastapi.testclient import TestClient

    from omni_worker import app as worker_app
    from omni_worker.providers import UpstreamBadRequestError

    class FailingProvider:
        async def generate(self, _chat):
            raise UpstreamBadRequestError(
                "upstream rejected request (qwen2.5:14b): model does not support image/vision input"
            )
            yield {}  # pragma: no cover

    monkeypatch.setattr(worker_app, "adapter", lambda _spec: FailingProvider())
    monkeypatch.setattr(worker_app, "auth", lambda: "Bearer test-token")

    client = TestClient(worker_app.app)
    resp = client.post(
        "/chat",
        headers={"Authorization": "Bearer test-token"},
        json={
            "model": {
                "id": "m1",
                "name": "Text LLM",
                "engine": "ollama",
                "model": "qwen2.5:14b",
            },
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert resp.status_code == 400
    assert "does not support image/vision input" in resp.json()["detail"]

    stream_resp = client.post(
        "/chat",
        headers={"Authorization": "Bearer test-token"},
        json={
            "model": {
                "id": "m1",
                "name": "Text LLM",
                "engine": "ollama",
                "model": "qwen2.5:14b",
            },
            "max_tokens": 32,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert stream_resp.status_code == 200
    payload = json.loads(stream_resp.text.strip())
    assert "does not support image/vision input" in payload["error"]
    assert payload["error"] != "upstream inference error"
