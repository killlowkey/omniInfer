import asyncio
import json
import logging
import os
import re
import secrets
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

import httpx
import psutil
import uvicorn
from fastapi import Body, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import hal
from .engines import (
    Data,
    Registry,
    _parse_embedded_names,
    decode,
    encode,
    weights_dir,
)
from .providers import adapter
from .schemas import (
    AlgorithmSpec,
    BatchInfer,
    Chat,
    Crop,
    Embed,
    Infer,
    ModelSpec,
    PluginSource,
    Stream,
    StreamBatchStart,
    StreamBatchStop,
)
from .streams import Streams

ALLOWED_WEIGHT_EXTS = {
    ".onnx",
    ".pt",
    ".pth",
    ".engine",
    ".plan",
    ".om",
    ".rknn",
    ".bmodel",
    ".mindir",
    ".ms",
    ".xml",
    ".pdmodel",
    ".bin",
    ".mm",
}
MAX_WEIGHT_BYTES = 512 * 1024 * 1024
SAFE_WEIGHT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _sanitize_weight_name(raw: str) -> str:
    base = Path(raw.replace("\\", "/")).name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).lstrip(".")
    if not cleaned or not SAFE_WEIGHT_RE.match(cleaned):
        raise ValueError("invalid weight filename")
    ext = Path(cleaned).suffix.lower()
    if ext not in ALLOWED_WEIGHT_EXTS:
        raise ValueError(
            f"unsupported weight extension {ext}; allowed: {', '.join(sorted(ALLOWED_WEIGHT_EXTS))}"
        )
    return cleaned


def _inspect_weight(path: Path) -> Data:
    stat = path.stat()
    ext = path.suffix.lower().lstrip(".")
    info: Data = {
        "name": path.name,
        "path": f"weights/{path.name}",
        "size": stat.st_size,
        "format": ext,
        "modified": int(stat.st_mtime),
    }
    if ext == "onnx":
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            meta = sess.get_modelmeta().custom_metadata_map
            names = _parse_embedded_names(meta.get("names"))
            if names:
                info["labels"] = [names[k] for k in sorted(names)]
            inp = sess.get_inputs()[0]
            info["input_shape"] = [d if isinstance(d, int) else -1 for d in inp.shape]
        except Exception as exc:  # noqa: BLE001 - metadata inspection is best-effort
            logging.getLogger(__name__).debug(
                "weight metadata skipped (%s)", type(exc).__name__
            )
    return info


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


async def heartbeat(registry: Registry, streams: Streams) -> None:
    while True:
        start = asyncio.get_running_loop().time()
        try:
            devices = await asyncio.to_thread(hal.devices)
            caps = await asyncio.to_thread(hal.runtime_capabilities)
            st = streams.stats()
            await send(
                "/internal/heartbeat",
                {
                    "id": os.getenv("OMNI_WORKER_ID", "local"),
                    "url": address("OMNI_WORKER_URL", "http://127.0.0.1:8090"),
                    "zone": os.getenv("OMNI_WORKER_ZONE", "default"),
                    "devices": devices,
                    "load": psutil.cpu_percent() / 100,
                    "plugins": sorted(registry.plugins),
                    "capabilities": caps,
                    "active_streams": st["active_streams"],
                    "max_streams": st["max_streams"],
                    "processed_frames": st["processed_frames"],
                },
            )
        except Exception as exc:  # noqa: BLE001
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
    task = asyncio.create_task(heartbeat(registry, streams))
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await streams.close_all()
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
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning(
            "request %s failed (%s)",
            request.url.path,
            type(exc).__name__,
        )
        return JSONResponse({"detail": "worker failure"}, status_code=502)


@app.exception_handler(RequestValidationError)
async def invalid(_: Request, exc: RequestValidationError):
    return JSONResponse({"detail": exc.errors()}, status_code=400)


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/capabilities")
async def capabilities():
    devices = await asyncio.to_thread(hal.devices)
    caps = await asyncio.to_thread(hal.runtime_capabilities)
    return {
        "devices": devices,
        "capabilities": caps,
        "plugins": sorted(app.state.registry.plugins),
        "streams": app.state.streams.stats(),
    }


@app.post("/chat")
async def chat(req: Chat):
    provider = adapter(req.model)
    if not req.stream:
        async with aclosing(provider.generate(req)) as stream:
            async for item in stream:
                return item
        return {"text": ""}

    async def lines() -> AsyncIterator[bytes]:
        try:
            async with aclosing(provider.generate(req)) as stream:
                async for item in stream:
                    yield (json.dumps(item, ensure_ascii=False) + "\n").encode()
        except Exception as exc:  # noqa: BLE001
            yield (json.dumps({"error": str(exc) or "upstream error"}) + "\n").encode()

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/embed")
async def embed(req: Embed):
    return {"vectors": await adapter(req.model).embed(req.input)}


@app.post("/infer")
async def infer(req: Infer):
    return await asyncio.to_thread(app.state.registry.infer, req.algorithm, req.input)


@app.post("/infer/batch")
async def infer_batch(req: BatchInfer):
    engine = await asyncio.to_thread(app.state.registry.get, req.algorithm)
    results = await asyncio.to_thread(engine.infer_batch, req.inputs)
    return {"results": results, "batch_size": len(results)}


@app.post("/crop")
async def crop(req: Crop):
    def run() -> str:
        frame = decode(req.image)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (round(v) for v in req.box)
        x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
        x2, y2 = max(x1 + 1, min(x2, w)), max(y1 + 1, min(y2, h))
        return encode(frame[y1:y2, x1:x2])

    return {"image": await asyncio.to_thread(run)}


@app.post("/load")
async def load(model: Annotated[ModelSpec, Body(embed=True)]):
    algo = AlgorithmSpec.model_validate(model.model_dump(exclude_none=True))
    await asyncio.to_thread(app.state.registry.load, algo)
    return {"ok": True, "loaded": model.id}


@app.post("/unload")
async def unload(model: Annotated[ModelSpec, Body(embed=True)]):
    app.state.registry.unload(model.id)
    return {"ok": True, "unloaded": model.id}


@app.post("/reload")
async def reload():
    return {"plugins": app.state.registry.reload()}


@app.get("/plugins")
async def list_plugins():
    return {"plugins": await asyncio.to_thread(app.state.registry.list_plugins)}


@app.put("/plugins/{name}")
async def save_plugin(name: str, body: PluginSource):
    try:
        saved = await asyncio.to_thread(app.state.registry.save_plugin, name, body.code)
        return {"plugin": saved, "plugins": sorted(app.state.registry.plugins)}
    except (ValueError, TypeError, SyntaxError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)


@app.delete("/plugins/{name}")
async def delete_plugin(name: str):
    try:
        await asyncio.to_thread(app.state.registry.delete_plugin, name)
        return {"deleted": name, "plugins": sorted(app.state.registry.plugins)}
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=404)


@app.get("/weights")
async def list_weights():
    def scan() -> list[Data]:
        folder = weights_dir()
        files = [
            p
            for p in sorted(folder.iterdir(), key=lambda p: p.name.lower())
            if p.is_file() and p.suffix.lower() in ALLOWED_WEIGHT_EXTS
        ]
        return [_inspect_weight(p) for p in files]

    return {"weights": await asyncio.to_thread(scan)}


@app.post("/weights")
async def upload_weight(
    request: Request,
    name: Annotated[str, Query(min_length=1, max_length=160)],
) -> Response:
    try:
        safe = _sanitize_weight_name(name)
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    folder = weights_dir()
    dest = folder / safe
    tmp = folder / f".{safe}.{secrets.token_hex(6)}.part"
    written = 0
    try:
        with tmp.open("wb") as fh:
            async for chunk in request.stream():
                if not chunk:
                    continue
                written += len(chunk)
                if written > MAX_WEIGHT_BYTES:
                    fh.close()
                    tmp.unlink(missing_ok=True)
                    return JSONResponse(
                        {"detail": "weight file exceeds 512 MB limit"}, status_code=413
                    )
                fh.write(chunk)
        if written == 0:
            tmp.unlink(missing_ok=True)
            return JSONResponse({"detail": "empty weight file"}, status_code=400)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    with app.state.registry.lock:
        for key in list(app.state.registry.cache):
            app.state.registry.unload(key)

    return JSONResponse(await asyncio.to_thread(_inspect_weight, dest))


@app.delete("/weights/{name}")
async def delete_weight(name: str):
    safe = _sanitize_weight_name(name)
    target = weights_dir() / safe
    if not target.is_file():
        return JSONResponse({"detail": "weight not found"}, status_code=404)
    target.unlink()
    return {"deleted": safe}


@app.post("/streams/start")
async def start(s: Stream):
    await app.state.streams.start(s)
    return {"ok": True, "started": s.id}


@app.post("/streams/stop")
async def stop(id: Annotated[str, Body(embed=True)]):
    await app.state.streams.stop(id)
    return {"ok": True, "stopped": id}


@app.post("/streams/batch/start")
async def start_batch(req: StreamBatchStart):
    return await app.state.streams.start_batch(req.streams)


@app.post("/streams/batch/stop")
async def stop_batch(req: StreamBatchStop):
    return await app.state.streams.stop_batch(req.ids)


@app.get("/streams/stats")
async def stream_stats():
    return app.state.streams.stats()


@app.get("/streams/{key}/snapshot")
async def stream_snapshot(key: str):
    snap = app.state.streams.snapshot(key)
    if snap is None:
        return Response(status_code=404)
    return snap


def main() -> None:
    bind = os.getenv("OMNI_WORKER_BIND")
    if bind and ":" in bind:
        host, port_s = bind.rsplit(":", 1)
        port = int(port_s)
    else:
        host = os.getenv("OMNI_WORKER_HOST", "127.0.0.1")
        port = int(os.getenv("OMNI_WORKER_PORT", "8090"))
    uvicorn.run(app, host=host, port=port, access_log=False)
