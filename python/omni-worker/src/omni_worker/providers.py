from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import anthropic
    import openai

from .schemas import Chat, ModelSpec


class LlmProviderAdapter(ABC):
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.name = spec.model or spec.name
        if spec.base_url:
            url = urlsplit(spec.base_url)
            if (
                url.username is not None
                or url.query
                or url.fragment
                or url.scheme not in ("https", "http")
            ):
                raise ValueError("invalid upstream URL")

    def key(self, default: str) -> str | None:
        if self.spec.key_env:
            return os.environ[self.spec.key_env]
        return os.getenv(default)

    def options(self, c: Chat) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "model": self.name,
            "max_tokens": c.max_tokens,
            "messages": c.messages,
        }
        if c.temperature is not None:
            opts["temperature"] = c.temperature
        return opts

    @abstractmethod
    def generate(self, c: Chat) -> AsyncGenerator[dict[str, Any]]: ...
    async def embed(self, inputs: list[str]) -> list[list[float]]:
        raise NotImplementedError("provider has no embeddings API")


class OpenAIAdapter(LlmProviderAdapter):
    def client(self) -> openai.AsyncOpenAI:
        import openai

        key = (
            (self.key("VLLM_API_KEY") or "local")
            if self.spec.engine == "vllm"
            else self.key("OPENAI_API_KEY")
        )
        url = self.spec.base_url or (
            "http://127.0.0.1:8000/v1" if self.spec.engine == "vllm" else None
        )
        return openai.AsyncOpenAI(api_key=key, base_url=url)

    async def generate(self, c: Chat) -> AsyncGenerator[dict[str, Any]]:
        async with self.client() as client:
            if c.stream:
                chunks = await client.chat.completions.create(
                    **self.options(c), stream=True
                )
                async for chunk in chunks:
                    if chunk.choices and (text := chunk.choices[0].delta.content):
                        yield {"text": text}
            else:
                res = await client.chat.completions.create(
                    **self.options(c), stream=False
                )
                msg = res.choices[0].message
                text = msg.content or getattr(msg, "reasoning_content", None) or ""
                yield {
                    "text": text,
                    "input_tokens": res.usage.prompt_tokens if res.usage else 0,
                    "output_tokens": res.usage.completion_tokens if res.usage else 0,
                }

    async def embed(self, inputs: list[str]) -> list[list[float]]:
        async with self.client() as client:
            res = await client.embeddings.create(model=self.name, input=inputs)
            return [d.embedding for d in sorted(res.data, key=lambda d: d.index)]


def blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    result = []
    for item in content:
        if item["type"] != "image_url":
            result.append(item)
            continue
        url = item["image_url"]["url"]
        if url.startswith("data:"):
            mime, data = url[5:].split(";base64,", 1)
            source = {"type": "base64", "media_type": mime, "data": data}
        else:
            source = {"type": "url", "url": url}
        result.append({"type": "image", "source": source})
    return result


class AnthropicAdapter(LlmProviderAdapter):
    def client(self) -> anthropic.AsyncAnthropic:
        import anthropic

        return anthropic.AsyncAnthropic(
            api_key=self.key("ANTHROPIC_API_KEY"), base_url=self.spec.base_url
        )

    async def generate(self, c: Chat) -> AsyncGenerator[dict[str, Any]]:
        opts = self.options(c)
        system = []
        messages = []
        for msg in c.messages:
            content = blocks(msg["content"])
            if msg["role"] == "system":
                system.extend(content)
            else:
                messages.append({"role": msg["role"], "content": content})
        opts["messages"] = messages
        if system:
            opts["system"] = system
        async with self.client() as client:
            if c.stream:
                async with client.messages.stream(**opts) as stream:
                    async for text in stream.text_stream:
                        yield {"text": text}
            else:
                res = await client.messages.create(**opts, stream=False)
                yield {
                    "text": "".join(b.text for b in res.content if b.type == "text"),
                    "input_tokens": res.usage.input_tokens,
                    "output_tokens": res.usage.output_tokens,
                }


class MockAdapter(LlmProviderAdapter):
    async def generate(self, c: Chat) -> AsyncGenerator[dict[str, Any]]:
        prompt = "\n".join(
            str(b["text"])
            for m in c.messages
            for b in blocks(m["content"])
            if b["type"] == "text"
        )
        text = (
            json.dumps(
                {"confirmed": True, "description": "Person detected in monitored area"}
            )
            if "confirmed" in prompt.lower()
            else "Mock answer from supplied context: " + prompt
        )
        if c.stream:
            for i in range(0, len(text), 12):
                yield {"text": text[i : i + 12]}
        else:
            yield {
                "text": text,
                "input_tokens": len(prompt.split()),
                "output_tokens": len(text.split()),
            }

    async def embed(self, inputs: list[str]) -> list[list[float]]:
        vectors = []
        for value in inputs:
            vector = [0.0] * 256
            for char in value.lower():
                vector[hashlib.sha256(char.encode()).digest()[0]] += 1
            vectors.append(vector)
        return vectors


def adapter(spec: ModelSpec) -> LlmProviderAdapter:
    providers: dict[str, type[LlmProviderAdapter]] = {
        "mock": MockAdapter,
        "openai": OpenAIAdapter,
        "vllm": OpenAIAdapter,
        "anthropic": AnthropicAdapter,
    }
    return providers[spec.engine](spec)
