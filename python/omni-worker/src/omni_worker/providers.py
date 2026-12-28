from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import logging
import os
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from threading import Lock
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote_to_bytes
from weakref import WeakKeyDictionary

import cv2
import numpy as np

from .logging_utils import redact_text

try:
    import httpx2 as _httpx_pool
except ImportError:
    import httpx as _httpx_pool  # type: ignore[no-redef]

if TYPE_CHECKING:
    import anthropic
    import openai

from .engines import (
    OnnxEngine,
    decode,
    encode,
    find_default_onnx_weight,
    validate_external_url,
    validate_key_env,
)
from .schemas import AlgorithmSpec, Chat, ModelSpec

# Built-in defaults for domestic + local + global OpenAI-compatible inference engines
OPENAI_COMPAT_DEFAULTS: dict[str, tuple[str | None, str, bool]] = {
    # engine: (default_base_url, default_key_env, allow_local_dummy_key)
    "openai": (None, "OPENAI_API_KEY", False),
    "vllm": ("http://127.0.0.1:8000/v1", "VLLM_API_KEY", True),
    "sglang": ("http://127.0.0.1:30000/v1", "SGLANG_API_KEY", True),
    "ollama": ("http://172.16.19.79:11434/v1", "OLLAMA_API_KEY", True),
    "lmdeploy": ("http://127.0.0.1:23333/v1", "LMDEPLOY_API_KEY", True),
    "xinference": ("http://127.0.0.1:9997/v1", "XINFERENCE_API_KEY", True),
    "mindie": ("http://127.0.0.1:1025/v1", "MINDIE_API_KEY", True),
    "tensorrt_llm": ("http://127.0.0.1:8000/v1", "TRTLLM_API_KEY", True),
    "llama_cpp": ("http://127.0.0.1:8081/v1", "LLAMACPP_API_KEY", True),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", False),
    "dashscope": (
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "DASHSCOPE_API_KEY",
        False,
    ),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "ZHIPU_API_KEY", False),
    "moonshot": ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY", False),
    "volcengine": (
        "https://ark.cn-beijing.volces.com/api/v3",
        "ARK_API_KEY",
        False,
    ),
    "siliconflow": ("https://api.siliconflow.cn/v1", "SILICONFLOW_API_KEY", False),
    "spark": ("https://spark-api-open.xf-yun.com/v1", "SPARK_API_KEY", False),
}

LOCAL_LLM_ENGINES: frozenset[str] = frozenset(
    {
        "ollama",
        "vllm",
        "sglang",
        "lmdeploy",
        "xinference",
        "mindie",
        "tensorrt_llm",
        "llama_cpp",
    }
)

LLM_ENGINES: frozenset[str] = frozenset(OPENAI_COMPAT_DEFAULTS) | frozenset(
    {"anthropic", "local_vision"}
)


class _PooledAsyncClient(_httpx_pool.AsyncClient):
    """Shared AsyncClient whose normal aclose() is a no-op so SDK context managers reuse the pool."""

    async def aclose(self) -> None:
        return None

    async def force_close(self) -> None:
        await super().aclose()


# Per (event loop, base_url, api_key) SDK client cache. Creating a fresh AsyncOpenAI /
# AsyncAnthropic per request forces a new TLS handshake and drops the keep-alive pool; and
# OpenAI/Anthropic SDKs bind their own httpx2.AsyncClient (not httpx), so the shared httpx
# client alone never pooled those connections. Reusing the SDK client reuses its connection
# pool while keeping `async with client` a harmless no-op (we never close cached clients).
_SDK_CLIENTS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, OrderedDict[tuple[Any, ...], Any]
] = WeakKeyDictionary()
_SDK_CLIENTS_LOCK = Lock()
_SDK_CLIENT_MAX = 32
# Remember OpenAI-compatible endpoints/models that reject reasoning_effort or json_schema
# so subsequent calls skip doomed 400 round-trips.
_UNSUPPORTED_PARAM_CACHE: OrderedDict[tuple[str, str], set[str]] = OrderedDict()
_UNSUPPORTED_PARAM_LOCK = Lock()
_UNSUPPORTED_PARAM_MAX = 128


def _get_unsupported_params(endpoint_key: tuple[str, str]) -> set[str]:
    with _UNSUPPORTED_PARAM_LOCK:
        vals = _UNSUPPORTED_PARAM_CACHE.get(endpoint_key)
        if vals is not None:
            _UNSUPPORTED_PARAM_CACHE.move_to_end(endpoint_key)
            return set(vals)
        return set()


def _mark_unsupported_param(endpoint_key: tuple[str, str], param: str) -> None:
    with _UNSUPPORTED_PARAM_LOCK:
        vals = _UNSUPPORTED_PARAM_CACHE.get(endpoint_key)
        if vals is None:
            vals = set()
            _UNSUPPORTED_PARAM_CACHE[endpoint_key] = vals
        vals.add(param)
        _UNSUPPORTED_PARAM_CACHE.move_to_end(endpoint_key)
        while len(_UNSUPPORTED_PARAM_CACHE) > _UNSUPPORTED_PARAM_MAX:
            _UNSUPPORTED_PARAM_CACHE.popitem(last=False)


def _cached_sdk_client(key: tuple[Any, ...], factory: Any) -> Any:
    loop = asyncio.get_running_loop()
    with _SDK_CLIENTS_LOCK:
        bucket = _SDK_CLIENTS.get(loop)
        if bucket is None:
            bucket = OrderedDict()
            _SDK_CLIENTS[loop] = bucket
        client = bucket.get(key)
        if client is not None:
            bucket.move_to_end(key)
            return client
        client = factory()
        if client is None:
            # No shared pooled transport available: build an uncached client so the SDK's
            # own `async with` close never tears down a shared pool we handed out.
            return None
        bucket[key] = client
        while len(bucket) > _SDK_CLIENT_MAX:
            _, evicted = bucket.popitem(last=False)
            try:
                loop.create_task(evicted.close())
            except RuntimeError:
                pass
        return client


async def _close_cached_sdk_clients() -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    with _SDK_CLIENTS_LOCK:
        bucket = _SDK_CLIENTS.pop(loop, None)
    if bucket:
        log = logging.getLogger(__name__)
        for client in bucket.values():
            try:
                await client.close()
            except Exception as exc:  # noqa: BLE001
                log.debug("cached SDK client close failed (%s)", type(exc).__name__)


_SHARED_CLIENTS: WeakKeyDictionary[asyncio.AbstractEventLoop, _PooledAsyncClient] = (
    WeakKeyDictionary()
)


def _get_shared_httpx_client() -> _PooledAsyncClient | None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    client = _SHARED_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = _PooledAsyncClient(timeout=_httpx_pool.Timeout(60.0, connect=10.0))
        _SHARED_CLIENTS[loop] = client
    return client


async def close_shared_http_clients() -> None:
    await _close_cached_sdk_clients()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    client = _SHARED_CLIENTS.pop(loop, None)
    if client is not None and not client.is_closed:
        await client.force_close()


_LOCAL_DETECTOR: OnnxEngine | None = None
_LOCAL_DETECTOR_LOCK = Lock()


def _get_local_detector() -> OnnxEngine | None:
    global _LOCAL_DETECTOR
    with _LOCAL_DETECTOR_LOCK:
        if _LOCAL_DETECTOR is not None:
            return _LOCAL_DETECTOR
        weight = find_default_onnx_weight()
        if weight is None:
            return None
        try:
            _LOCAL_DETECTOR = OnnxEngine(
                AlgorithmSpec(
                    id="_builtin_local_vision",
                    name="Built-in YOLO Vision",
                    engine="onnx",
                    path=str(weight),
                    threshold=0.25,
                ),
                path_override=weight,
            )
        except Exception:  # noqa: BLE001
            return None
        return _LOCAL_DETECTOR


def reset_local_detector() -> None:
    global _LOCAL_DETECTOR
    with _LOCAL_DETECTOR_LOCK:
        _LOCAL_DETECTOR = None


class LlmProviderAdapter(ABC):
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.name = spec.model or spec.name
        if spec.key_env:
            validate_key_env(spec.key_env)
        if spec.base_url:
            allow_private = True if spec.engine in LOCAL_LLM_ENGINES else None
            validate_external_url(
                spec.base_url,
                allow_private=allow_private,
                allowed_schemes=("http", "https"),
                reject_query_fragment=True,
            )

    def key(self, default: str) -> str | None:
        if self.spec.key_env:
            safe_env = validate_key_env(self.spec.key_env)
            val = os.getenv(safe_env)
            return val if val else None
        val = os.getenv(default)
        return val if val else None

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


def _extract_reasoning_text(obj: Any) -> str:
    for field in ("reasoning_content", "reasoning"):
        val = getattr(obj, field, None)
        if isinstance(val, str) and val:
            return val
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict):
        for field in ("reasoning_content", "reasoning"):
            val = extra.get(field)
            if isinstance(val, str) and val:
                return val
    return ""


def _extract_message_text(msg: Any) -> str:
    content = getattr(msg, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    reasoning = _extract_reasoning_text(msg)
    if reasoning:
        return reasoning
    return content if isinstance(content, str) else ""


def _vlm_max_image_side() -> int:
    raw = os.getenv("OMNI_VLM_MAX_IMAGE_SIDE", "").strip()
    if raw.isdigit():
        return int(raw)
    if raw == "0":
        return 0
    return 640


def _jpeg_fits(url: str, start: int, max_side: int) -> bool:
    """Check only a bounded prefix of ordinary JPEGs. Unknown headers fall back to OpenCV."""
    try:
        header = base64.b64decode(url[start : start + 4096], validate=True)
    except ValueError:
        return False
    if not header.startswith(b"\xff\xd8"):
        return False
    pos = 2
    while pos + 4 <= len(header) and header[pos] == 0xFF:
        marker = header[pos + 1]
        length = int.from_bytes(header[pos + 2 : pos + 4], "big")
        if length < 2 or pos + 2 + length > len(header):
            return False
        if marker in (0xC0, 0xC1, 0xC2) and length >= 11:
            height = int.from_bytes(header[pos + 5 : pos + 7], "big")
            width = int.from_bytes(header[pos + 7 : pos + 9], "big")
            return 0 < height <= max_side and 0 < width <= max_side
        if not (0xE0 <= marker <= 0xEF or marker in (0xDB, 0xC4, 0xFE, 0xDD)):
            return False
        pos += 2 + length
    return False


def _downscale_image_data_url(url: str, max_side: int, quality: int = 78) -> str:
    if max_side <= 0 or not url.startswith("data:image/"):
        return url
    separator = url.find(";base64,")
    if separator < 0:
        return url
    start = separator + len(";base64,")
    if _jpeg_fits(url, start, max_side):
        return url
    payload = url[start:]
    if not payload.strip():
        return url
    try:
        frame = decode(payload)
    except Exception:  # noqa: BLE001 - leave un-decodable/mock URIs untouched
        return url
    h, w = frame.shape[:2]
    cur_max = max(h, w)
    if cur_max <= max_side:
        return url
    scale = max_side / float(cur_max)
    resized = cv2.resize(
        frame,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return f"data:image/jpeg;base64,{encode(resized, quality)}"


def _downscale_messages_images(
    messages: list[dict[str, Any]], max_side: int, quality: int = 78
) -> list[dict[str, Any]]:
    if max_side <= 0:
        return messages
    changed = False
    out_msgs: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            out_msgs.append(msg)
            continue
        msg_changed = False
        new_blocks: list[Any] = []
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "image_url":
                new_blocks.append(block)
                continue
            img_val = block.get("image_url")
            if isinstance(img_val, dict):
                url = str(img_val.get("url", ""))
                new_url = _downscale_image_data_url(url, max_side, quality)
                if new_url != url:
                    new_blocks.append(
                        {**block, "image_url": {**img_val, "url": new_url}}
                    )
                    msg_changed = True
                else:
                    new_blocks.append(block)
            elif isinstance(img_val, str):
                new_url = _downscale_image_data_url(img_val, max_side, quality)
                if new_url != img_val:
                    new_blocks.append({**block, "image_url": new_url})
                    msg_changed = True
                else:
                    new_blocks.append(block)
            else:
                new_blocks.append(block)
        if msg_changed:
            changed = True
            out_msgs.append({**msg, "content": new_blocks})
        else:
            out_msgs.append(msg)
    return out_msgs if changed else messages


def _messages_have_data_images(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "image_url":
                continue
            img_val = block.get("image_url")
            url = (
                str(img_val.get("url", ""))
                if isinstance(img_val, dict)
                else (img_val if isinstance(img_val, str) else "")
            )
            if url.startswith("data:image/") and ";base64," in url:
                return True
    return False


class UpstreamBadRequestError(ValueError):
    """Sanitized upstream HTTP 400 error (returned as 400 without blind retries)."""


_NON_PARAMETER_BAD_REQUEST_HINTS = (
    "does not support images",
    "does not support vision",
    "does not support multimodal",
    "image input is not supported",
    "images are not supported",
    "vision is not supported",
    "not a vision model",
    "unsupported content type",
    "image_url is only supported",
    "invalid image",
    "cannot decode image",
    "failed to load image",
    "model not found",
    "no such model",
    "does not exist",
    "unknown model",
    "model is required",
    "context length",
    "maximum context",
    "too many tokens",
    "token limit",
    "content policy",
    "safety system",
)

_PARAMETER_COMPAT_BAD_REQUEST_HINTS = (
    "unsupported parameter",
    "unknown parameter",
    "unrecognized parameter",
    "invalid parameter",
    "bad parameter",
    "unknown field",
    "unrecognized field",
    "unexpected keyword",
    "extra inputs are not permitted",
    "additional properties",
    "not permitted",
    "not supported for this model",
    "unsupported argument",
    "unknown argument",
    "response_format",
    "json_schema",
    "reasoning_effort",
    "extra_body",
)


def _extract_bad_request_message(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    raw = ""
    if isinstance(body, dict):
        err_obj = body.get("error")
        if isinstance(err_obj, dict) and err_obj.get("message"):
            raw = str(err_obj["message"])
        elif body.get("message"):
            raw = str(body["message"])
        elif body.get("detail"):
            raw = str(body["detail"])
    if not raw:
        raw = str(exc)
    cleaned = redact_text(" ".join(raw.split()))
    if len(cleaned) > 240:
        cleaned = cleaned[:237] + "..."
    return cleaned or "bad request"


def _classify_bad_request_category(msg_lower: str) -> str:
    if any(
        k in msg_lower
        for k in (
            "does not support images",
            "does not support vision",
            "does not support multimodal",
            "image input is not supported",
            "images are not supported",
            "vision is not supported",
            "not a vision model",
            "unsupported content type",
            "image_url is only supported",
        )
    ):
        return "model does not support image/vision input"
    if any(
        k in msg_lower
        for k in ("invalid image", "cannot decode image", "failed to load image")
    ):
        return "invalid image input"
    if any(
        k in msg_lower
        for k in (
            "model not found",
            "no such model",
            "does not exist",
            "unknown model",
            "model is required",
        )
    ) or re.search(r"\bmodel\b.{0,80}\bnot found\b", msg_lower):
        return "model not found"
    if any(
        k in msg_lower
        for k in ("context length", "maximum context", "too many tokens", "token limit")
    ):
        return "context length exceeded"
    if any(k in msg_lower for k in ("content policy", "safety system")):
        return "request rejected by content policy"
    if _is_parameter_compat_bad_request(msg_lower):
        return "unsupported request parameter"
    return "upstream rejected request (HTTP 400)"


def _is_non_parameter_bad_request(msg_lower: str) -> bool:
    return any(hint in msg_lower for hint in _NON_PARAMETER_BAD_REQUEST_HINTS) or bool(
        re.search(r"\bmodel\b.{0,80}\bnot found\b", msg_lower)
    )


def _is_parameter_compat_bad_request(msg_lower: str) -> bool:
    return any(hint in msg_lower for hint in _PARAMETER_COMPAT_BAD_REQUEST_HINTS)


class OpenAIAdapter(LlmProviderAdapter):
    def options(self, c: Chat, *, downscale_images: bool = True) -> dict[str, Any]:
        opts = super().options(c)
        if downscale_images:
            max_side = _vlm_max_image_side()
            if max_side > 0 and _messages_have_data_images(opts["messages"]):
                opts["messages"] = _downscale_messages_images(
                    opts["messages"], max_side, quality=78
                )
        if c.response_format is not None:
            opts["response_format"] = c.response_format
        reasoning_effort = c.reasoning_effort
        if (
            reasoning_effort is None
            and self.spec.engine == "ollama"
            and c.response_format is not None
        ):
            reasoning_effort = "none"
        if reasoning_effort is not None:
            opts["reasoning_effort"] = reasoning_effort
        if self.spec.engine == "ollama" and reasoning_effort == "none":
            opts["extra_body"] = {"think": False, "keep_alive": "30m"}
        return opts

    def client(self) -> openai.AsyncOpenAI:
        import openai

        default_url, default_env, allow_local = OPENAI_COMPAT_DEFAULTS.get(
            self.spec.engine, (None, "OPENAI_API_KEY", False)
        )
        key = self.key(default_env)
        if not key and not allow_local:
            raise ValueError(f"missing API key env: {self.spec.key_env or default_env}")
        if not key and allow_local:
            key = "local"
        url = self.spec.base_url or default_url

        def _build() -> openai.AsyncOpenAI:
            shared_http = _get_shared_httpx_client()
            if shared_http is None:
                return None  # type: ignore[return-value]
            return openai.AsyncOpenAI(
                api_key=key, base_url=url, http_client=shared_http
            )

        cached = _cached_sdk_client(("openai", url, key), _build)
        if cached is not None:
            return cached
        return openai.AsyncOpenAI(api_key=key, base_url=url)

    @asynccontextmanager
    async def _use_client(self) -> AsyncGenerator[openai.AsyncOpenAI]:
        client = self.client()
        is_cached = False
        try:
            loop = asyncio.get_running_loop()
            with _SDK_CLIENTS_LOCK:
                bucket = _SDK_CLIENTS.get(loop)
                is_cached = bool(bucket and any(v is client for v in bucket.values()))
        except RuntimeError:
            pass
        try:
            yield client
        finally:
            if not is_cached:
                await client.close()

    async def _create_completion(
        self, client: openai.AsyncOpenAI, opts: dict[str, Any], *, stream: bool
    ) -> Any:
        import openai

        endpoint_key = (str(self.spec.base_url or self.spec.engine), self.name)
        unsupported = _get_unsupported_params(endpoint_key)
        cur = dict(opts)
        if "reasoning_effort" in unsupported:
            cur.pop("reasoning_effort", None)
        if "extra_body" in unsupported:
            cur.pop("extra_body", None)
        elif isinstance(cur.get("extra_body"), dict):
            eb = {k: v for k, v in cur["extra_body"].items() if k not in unsupported}
            if eb:
                cur["extra_body"] = eb
            else:
                cur.pop("extra_body", None)
        rf = cur.get("response_format")
        if (
            isinstance(rf, dict)
            and rf.get("type") == "json_schema"
            and "json_schema" in unsupported
        ):
            if "response_format" in unsupported:
                cur.pop("response_format", None)
            else:
                cur["response_format"] = {"type": "json_object"}
        elif "response_format" in unsupported:
            cur.pop("response_format", None)

        dropped_flags: list[str] = []
        while True:
            try:
                res = await client.chat.completions.create(**cur, stream=stream)
                for flag in dropped_flags:
                    _mark_unsupported_param(endpoint_key, flag)
                return res
            except openai.BadRequestError as exc:
                clean_msg = _extract_bad_request_message(exc)
                msg = clean_msg.lower()
                category = _classify_bad_request_category(msg)
                next_flag: str | None = None
                if _is_non_parameter_bad_request(msg):
                    logging.getLogger(__name__).warning(
                        "upstream /chat rejected request (model=%s, retrying=no, category=%s)",
                        self.name,
                        category,
                    )
                    raise UpstreamBadRequestError(
                        f"upstream rejected request ({self.name}): {category}"
                    ) from None

                if (
                    "think" in msg
                    and isinstance(cur.get("extra_body"), dict)
                    and "think" in cur["extra_body"]
                ):
                    eb = {k: v for k, v in cur["extra_body"].items() if k != "think"}
                    if eb:
                        cur["extra_body"] = eb
                    else:
                        cur.pop("extra_body", None)
                    next_flag = "think"
                elif (
                    "keep_alive" in msg
                    and isinstance(cur.get("extra_body"), dict)
                    and "keep_alive" in cur["extra_body"]
                ):
                    eb = {
                        k: v for k, v in cur["extra_body"].items() if k != "keep_alive"
                    }
                    if eb:
                        cur["extra_body"] = eb
                    else:
                        cur.pop("extra_body", None)
                    next_flag = "keep_alive"
                elif "extra_body" in msg and "extra_body" in cur:
                    cur.pop("extra_body", None)
                    next_flag = "extra_body"
                elif "reasoning_effort" in msg and "reasoning_effort" in cur:
                    cur.pop("reasoning_effort", None)
                    next_flag = "reasoning_effort"
                elif (
                    ("json_schema" in msg or "schema" in msg)
                    and isinstance(cur.get("response_format"), dict)
                    and cur["response_format"].get("type") == "json_schema"
                ):
                    cur["response_format"] = {"type": "json_object"}
                    next_flag = "json_schema"
                elif _is_parameter_compat_bad_request(msg):
                    if "reasoning_effort" in cur:
                        cur.pop("reasoning_effort", None)
                        next_flag = "reasoning_effort"
                    elif "extra_body" in cur:
                        cur.pop("extra_body", None)
                        next_flag = "extra_body"
                    elif (
                        isinstance(cur.get("response_format"), dict)
                        and cur["response_format"].get("type") == "json_schema"
                    ):
                        cur["response_format"] = {"type": "json_object"}
                        next_flag = "json_schema"
                    elif "response_format" in cur:
                        cur.pop("response_format", None)
                        next_flag = "response_format"

                logging.getLogger(__name__).warning(
                    "upstream /chat returned 400 (model=%s, retrying=%s, category=%s)",
                    self.name,
                    next_flag or "no",
                    category,
                )
                if next_flag is None:
                    raise UpstreamBadRequestError(
                        f"upstream rejected request ({self.name}): {category}"
                    ) from None
                dropped_flags.append(next_flag)

    async def generate(self, c: Chat) -> AsyncGenerator[dict[str, Any]]:
        opts = self.options(c, downscale_images=False)
        max_side = _vlm_max_image_side()
        if max_side > 0 and _messages_have_data_images(opts["messages"]):
            opts["messages"] = await asyncio.to_thread(
                _downscale_messages_images, opts["messages"], max_side, 78
            )
        async with self._use_client() as client:
            if c.stream:
                chunks = await self._create_completion(client, opts, stream=True)
                saw_content = False
                reasoning_fallback: list[str] = []
                try:
                    async for chunk in chunks:
                        if not chunk.choices:
                            continue
                        delta = chunk.choices[0].delta
                        if delta.content:
                            saw_content = True
                            yield {"text": delta.content}
                        elif not saw_content:
                            rc = _extract_reasoning_text(delta)
                            if rc:
                                reasoning_fallback.append(rc)
                finally:
                    # Release the upstream HTTP stream when the consumer disconnects early
                    # (e.g. client abort), otherwise the connection leaks until GC.
                    close = getattr(chunks, "close", None) or getattr(
                        chunks, "aclose", None
                    )
                    if close is not None:
                        try:
                            res = close()
                            if inspect.isawaitable(res):
                                await res
                        except Exception as exc:  # noqa: BLE001
                            logging.getLogger(__name__).debug(
                                "stream close failed (%s)", type(exc).__name__
                            )
                if not saw_content and reasoning_fallback:
                    yield {"text": "".join(reasoning_fallback)}
            else:
                res = await self._create_completion(client, opts, stream=False)
                if res.choices:
                    text = _extract_message_text(res.choices[0].message)
                else:
                    text = ""
                yield {
                    "text": text,
                    "input_tokens": res.usage.prompt_tokens if res.usage else 0,
                    "output_tokens": res.usage.completion_tokens if res.usage else 0,
                }

    async def embed(self, inputs: list[str]) -> list[list[float]]:
        async with self._use_client() as client:
            res = await client.embeddings.create(model=self.name, input=inputs)
            return [d.embedding for d in sorted(res.data, key=lambda d: d.index)]


def blocks(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    result = []
    for item in content:
        if item["type"] != "image_url":
            result.append(item)
            continue
        url = item["image_url"]["url"]
        if url.startswith("data:"):
            header, sep, payload = url[5:].partition(",")
            if not sep:
                raise ValueError("malformed data URI")
            if ";base64" in header:
                mime = header.split(";base64", 1)[0] or "application/octet-stream"
                source = {"type": "base64", "media_type": mime, "data": payload}
            else:
                mime = header.split(";", 1)[0] or "application/octet-stream"
                encoded = base64.b64encode(unquote_to_bytes(payload)).decode("ascii")
                source = {"type": "base64", "media_type": mime, "data": encoded}
        else:
            source = {"type": "url", "url": url}
        result.append({"type": "image", "source": source})
    return result


class AnthropicAdapter(LlmProviderAdapter):
    def client(self) -> anthropic.AsyncAnthropic:
        import anthropic

        key = self.key("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError(
                f"missing API key env: {self.spec.key_env or 'ANTHROPIC_API_KEY'}"
            )

        def _build() -> anthropic.AsyncAnthropic:
            shared_http = _get_shared_httpx_client()
            if shared_http is None:
                return None  # type: ignore[return-value]
            return anthropic.AsyncAnthropic(
                api_key=key, base_url=self.spec.base_url, http_client=shared_http
            )

        cached = _cached_sdk_client(("anthropic", self.spec.base_url, key), _build)
        if cached is not None:
            return cached
        return anthropic.AsyncAnthropic(api_key=key, base_url=self.spec.base_url)

    @asynccontextmanager
    async def _use_client(self) -> AsyncGenerator[anthropic.AsyncAnthropic]:
        client = self.client()
        is_cached = False
        try:
            loop = asyncio.get_running_loop()
            with _SDK_CLIENTS_LOCK:
                bucket = _SDK_CLIENTS.get(loop)
                is_cached = bool(bucket and any(v is client for v in bucket.values()))
        except RuntimeError:
            pass
        try:
            yield client
        finally:
            if not is_cached:
                await client.close()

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
        async with self._use_client() as client:
            if c.stream:
                stream_ctx = client.messages.stream(**opts)
                stream = await stream_ctx.__aenter__()
                try:
                    async for text in stream.text_stream:
                        yield {"text": text}
                finally:
                    # Ensure upstream SSE connection is released on early client abort.
                    await stream_ctx.__aexit__(None, None, None)
            else:
                res = await client.messages.create(**opts, stream=False)
                yield {
                    "text": "".join(
                        b.text for b in res.content if getattr(b, "type", "") == "text"
                    ),
                    "input_tokens": res.usage.input_tokens,
                    "output_tokens": res.usage.output_tokens,
                }


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return str(content or "")


def _extract_images_and_text(messages: list[dict[str, Any]]) -> tuple[str, list[str]]:
    texts: list[str] = []
    images: list[str] = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    texts.append(str(block.get("text", "")))
                elif block.get("type") == "image_url":
                    img_val = block.get("image_url")
                    url = (
                        str(img_val.get("url", ""))
                        if isinstance(img_val, dict)
                        else (img_val if isinstance(img_val, str) else "")
                    )
                    if url.startswith("data:") and ";base64," in url:
                        images.append(url.split(";base64,", 1)[1])
    return "\n".join(texts), images


def _analyze_frame_semantics(image_b64: str) -> dict[str, Any]:
    frame = decode(image_b64)
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    brightness = float(np.mean(hsv[:, :, 2]))
    # Flame/fire orange-red pixel ratio
    fire_mask = cv2.inRange(hsv, (0, 120, 180), (26, 255, 255))
    fire_ratio = float(np.count_nonzero(fire_mask)) / max(1, h * w)
    # Smoke low-saturation mid-high value region ratio
    smoke_mask = cv2.inRange(hsv, (0, 0, 145), (180, 42, 235))
    smoke_ratio = float(np.count_nonzero(smoke_mask)) / max(1, h * w)

    detections: list[dict[str, Any]] = []
    detector = _get_local_detector()
    if detector is not None:
        res = detector.infer({"_frame": frame})
        detections = res.get("detections", [])

    counts: dict[str, int] = {}
    for d in detections:
        lbl = str(d["label"])
        counts[lbl] = counts.get(lbl, 0) + 1
    top_score = max((float(d["score"]) for d in detections), default=0.0)
    return {
        "width": w,
        "height": h,
        "brightness": round(brightness, 1),
        "fire_ratio": round(fire_ratio, 4),
        "smoke_ratio": round(smoke_ratio, 4),
        "detections": detections,
        "counts": counts,
        "top_score": round(top_score, 3),
    }


class LocalVisionLlmAdapter(LlmProviderAdapter):
    """Built-in offline heuristic analyzer grounded in ONNX detection + OpenCV features (not a real VLM)."""

    async def generate(self, c: Chat) -> AsyncGenerator[dict[str, Any]]:
        prompt_text, images = _extract_images_and_text(c.messages)
        wants_json = "JSON" in prompt_text or "confirmed" in prompt_text

        if images:
            sem = await asyncio.to_thread(_analyze_frame_semantics, images[-1])
            counts = sem["counts"]
            total = sum(counts.values())
            summary_items = (
                "、".join(f"{k}×{v}" for k, v in counts.items())
                if counts
                else "未检出明显前景目标"
            )
            has_fire = sem["fire_ratio"] > 0.045
            risk = (
                "高风险"
                if has_fire or counts.get("person", 0) >= 3
                else ("中风险" if total > 0 else "低风险")
            )
            confirmed = total > 0 or has_fire
            desc = (
                f"[离线启发式检测分析，非真实VLM] 实测画面分辨率 {sem['width']}×{sem['height']}，"
                f"检出 {total} 个目标（{summary_items}），"
                f"最高置信度 {sem['top_score'] * 100:.1f}%，环境平均亮度 {sem['brightness']:.0f}。"
            )
            if has_fire:
                desc += f" 画面存在高饱和橙红异常区域（占比 {sem['fire_ratio'] * 100:.2f}%），疑似烟火风险。"
            if wants_json:
                text = json.dumps(
                    {
                        "confirmed": confirmed,
                        "risk_level": risk,
                        "mode": "heuristic_offline",
                        "objects": counts,
                        "top_confidence": sem["top_score"],
                        "description": desc,
                        "recommendation": (
                            "建议立即通知值守人员复核现场并留存抓帧证据。"
                            if confirmed
                            else "当前画面未发现异常目标，判定为误报过滤。"
                        ),
                    },
                    ensure_ascii=False,
                )
            else:
                text = (
                    f"【离线启发式分析结论（非真实 VLM）| {risk}】\n"
                    f"1. 目标识别：{desc}\n"
                    f"2. 风险判定：{'已确认存在关注目标，需按现场 SOP 跟进。' if confirmed else '未触发异常规则，建议忽略。'}\n"
                    f"3. 处置建议：{'触发事件归档并推送值守通道；如需真实 VLM 语义推理，可在引擎页配置 Qwen2.5-VL / GLM-4V / MindIE。' if confirmed else '保持常规低频巡检采样即可。'}"
                )
        elif wants_json:
            text = json.dumps(
                {
                    "confirmed": True,
                    "risk_level": "中风险",
                    "mode": "heuristic_offline",
                    "description": "[离线启发式分析，非真实VLM] 已完成文本上下文规则复核，建议按知识库 SOP 执行标准处置流程。",
                },
                ensure_ascii=False,
            )
        else:
            last_user = ""
            for m in reversed(c.messages):
                if m.get("role") == "user":
                    last_user = _content_to_text(m.get("content", ""))
                    break
            if (
                "参考资料" in last_user
                or "质检" in last_user
                or "烟火" in last_user
                or "入侵" in last_user
            ):
                text = (
                    "【OmniInfer 离线规则研判（非真实 LLM）】\n"
                    "1. 研判结论：结合实时检测结果与 SOP 知识库条款，事件需进入分级处置流程。\n"
                    "2. 处置动作：立即留存关键抓帧与轨迹快照，通知对应区域负责人二次复核，并同步工单/告警 Webhook。\n"
                    "3. 引擎提示：当前由内置离线启发式引擎生成；接入 DeepSeek / 通义千问 / 昇腾 MindIE / vLLM 后可获得真实大模型推理能力。"
                )
            else:
                text = (
                    f"[离线启发式引擎] 已收到您的指令（{last_user[:48].strip() or '通用查询'}）。\n"
                    "OmniInfer 已接入 ONNX / YOLO / 昇腾 CANN / RKNN / 算能 / 寒武纪 / 飞桨等视觉引擎，以及 DeepSeek / Qwen-VL / GLM / MindIE / vLLM / Ollama 等大模型引擎。\n"
                    "您可以上传图片体验「小模型检测 + 离线启发式复核」，或前往引擎中心配置真实云端/本地大模型。"
                )

        if c.stream:
            step = 18
            for i in range(0, len(text), step):
                yield {"text": text[i : i + step]}
        else:
            yield {
                "text": text,
                "analysis_mode": "heuristic_offline",
                "input_tokens": max(1, len(prompt_text) // 4),
                "output_tokens": max(1, len(text) // 4),
            }

    async def embed(self, inputs: list[str]) -> list[list[float]]:
        raise NotImplementedError(
            "local_vision is an offline heuristic vision analyzer and does not provide text embeddings"
        )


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
    if spec.disabled:
        raise ValueError(f"model '{spec.id}' is disabled")
    if spec.engine in OPENAI_COMPAT_DEFAULTS:
        return OpenAIAdapter(spec)
    if spec.engine == "anthropic":
        return AnthropicAdapter(spec)
    if spec.engine == "local_vision":
        return LocalVisionLlmAdapter(spec)
    if spec.engine == "mock":
        return MockAdapter(spec)
    raise ValueError(f"unsupported provider {spec.engine}")
