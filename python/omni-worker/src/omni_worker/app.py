import asyncio
import json
import logging
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from typing import Annotated
from urllib.parse import urlsplit

import httpx
import psutil
import uvicorn
from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import hal
from .engines import Data, Registry, decode, encode
from .providers import adapter
from .schemas import AlgorithmSpec, Chat, Crop, Embed, Infer, ModelSpec, Stream
from .streams import Streams


def auth() -> str:
    return "Bearer " + (os.getenv("OMNI_WORKER_TOKEN") or "local-worker")


def address(name: str, default: str) -> str:
    value = os.getenv(name, default).rstrip("/")
    url = urlsplit(value)
    if (
        url.username is not None
        or url.query
        or url.fragment
        or url.scheme not in ("https", "http")
    ):
        raise ValueError("invalid service URL")
    return value


async def send(path: str, payload: Data) -> None:
    server = address("OMNI_SERVER_URL", "http://127.0.0.1:8080")
    async with httpx.AsyncClient(timeout=4) as client:
        response = await client.post(
            server + path, headers={"Authorization": auth()}, json=payload
        )
        response.raise_for_status()


async def heartbeat(registry: Registry) -> None:
    while True:
        start = asyncio.get_running_loop().time()
        try:
            devices = await asyncio.to_thread(hal.devices)
            await send(
                "/internal/heartbeat",
                {
                    "id": os.getenv("OMNI_WORKER_ID", "local"),
                    "url": address("OMNI_WORKER_URL", "http://127.0.0.1:8090"),
                    "devices": devices,
                    "load": psutil.cpu_percent() / 100,
                    "plugins": sorted(registry.plugins),
                },
            )
        except Exception as exc:  # noqa: BLE001 - isolate upstream failures without leaking credentials
            logging.getLogger(__name__).warning(
                "heartbeat failed (%s)", type(exc).__name__
            )
        await asyncio.sleep(max(0, start + 5 - asyncio.get_running_loop().time()))


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = Registry()
    app.state.registry = registry
    streams = Streams(registry, send)
    app.state.streams = streams
    task = asyncio.create_task(heartbeat(registry))
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for key in list(streams.tasks):
            await streams.stop(key)
        for key in list(registry.cache):
            registry.unload(key)


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def protect(request: Request, call_next):
    if not (
        request.method == "GET" and request.url.path == "/health"
    ) and not secrets.compare_digest(
        request.headers.get("authorization", "").encode(), auth().encode()
    ):
        return JSONResponse({"detail": "unauthorized"}, status_code=401)
    try:
        return await call_next(request)
    except NotImplementedError:
        return JSONResponse({"detail": "unsupported operation"}, status_code=400)
    except Exception as exc:  # noqa: BLE001 - isolate upstream failures without leaking credentials
        logging.getLogger(__name__).warning(
            "worker request failed (%s)", type(exc).__name__
        )
        return JSONResponse({"detail": "worker request failed"}, status_code=502)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, error: RequestValidationError):
    return JSONResponse({"detail": "invalid request"}, status_code=422)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
async def chat(c: Chat) -> Response:
    parts = adapter(c.model).generate(c)
    first = await anext(parts, None)
    if not c.stream:
        await parts.aclose()
        return JSONResponse(first)

    async def lines() -> AsyncIterator[str]:
        async with aclosing(parts):
            if first:
                yield json.dumps(first) + "\n"
            try:
                async for part in parts:
                    yield json.dumps(part) + "\n"
            except Exception:  # noqa: BLE001 - redact SDK error bodies
                yield json.dumps({"error": "upstream stream interrupted"}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/embed")
async def embed(e: Embed):
    return {"vectors": await adapter(e.model).embed(e.input)}


@app.post("/infer")
def infer(i: Infer):
    return app.state.registry.infer(i.algorithm, i.input)


@app.post("/crop")
def crop(c: Crop):
    frame = decode(c.image)
    x, y, r, b = [max(0, round(v)) for v in c.box]
    if frame[y:b, x:r].size == 0:
        return JSONResponse({"detail": "empty crop"}, status_code=422)
    return {"image": encode(frame[y:b, x:r])}


@app.post("/reload")
def reload_plugins():
    return {"plugins": app.state.registry.reload()}


@app.post("/load")
def load(model: Annotated[ModelSpec, Body(embed=True)]):
    app.state.registry.load(
        AlgorithmSpec.model_validate(model.model_dump(exclude_none=True))
    )
    return {"ok": True}


@app.post("/unload")
def unload(model: Annotated[ModelSpec, Body(embed=True)]):
    app.state.registry.unload(model.id)
    return {"ok": True}


@app.post("/streams/start")
async def start(s: Stream):
    await app.state.streams.start(s)
    return {"ok": True}


@app.post("/streams/stop")
async def stop(id: str = Body(embed=True)):
    await app.state.streams.stop(id)
    return {"ok": True}


@app.get("/streams/{stream_id}/snapshot")
def stream_snapshot(stream_id: str) -> Response:
    snap = app.state.streams.snapshot(stream_id)
    if snap is None:
        return JSONResponse({"detail": "stream not active"}, status_code=404)
    return JSONResponse(snap)


def main() -> None:
    uvicorn.run(
        app,
        host=os.getenv("OMNI_WORKER_HOST", "127.0.0.1"),
        port=int(os.getenv("OMNI_WORKER_PORT", "8090")),
        access_log=False,
    )
