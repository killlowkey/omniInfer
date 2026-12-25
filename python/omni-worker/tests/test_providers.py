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
