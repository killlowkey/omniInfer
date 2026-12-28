import asyncio
import json
import logging
import os
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, Any
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

import httpx
import psutil
import uvicorn
from fastapi import Body, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import hal
from .artifacts import ArtifactSyncer
from .engines import (
    Data,
    Registry,
    _parse_embedded_names,
    clear_shared_onnx_sessions,
    decode,
    encode,
    env_truthy,
    get_cached_onnx_weight_meta,
    weights_dir,
)
from .gb28181 import Gb28181Config, Gb28181Server
from .logging_utils import (
    current_request_id,
    get_log_hub,
    new_request_id,
    redact_text,
    request_id_var,
    sanitize_request_id,
    setup_logging,
)
from .onvif import OnvifClient, discover_onvif_devices
from .providers import (
    LLM_ENGINES,
    UpstreamBadRequestError,
    _get_local_detector,
    adapter,
    close_shared_http_clients,
    reset_local_detector,
)
from .schemas import (
    AlgorithmSpec,
    BatchInfer,
    Chat,
    Crop,
    CropBatch,
    Embed,
    Gb28181CatalogReq,
    Gb28181ConfigReq,
    Gb28181PtzReq,
    Infer,
    OnvifDiscoverReq,
    OnvifProbeReq,
    OnvifPtzReq,
    PluginSource,
    Stream,
    StreamBatchStart,
    StreamBatchStop,
    StreamMuxReq,
    VisionDescribe,
)
from .streams import Streams
from .vision_index import describe_frame_visuals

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
PICKLE_WEIGHT_EXTS = {".pt", ".pth"}
MAX_WEIGHT_BYTES = 512 * 1024 * 1024
SAFE_WEIGHT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_WEIGHT_INFO_CACHE: OrderedDict[tuple[str, int, int], Data] = OrderedDict()
_WEIGHT_INFO_LOCK = Lock()
_WEIGHT_INFO_MAX_CACHE = 256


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


def _evict_weight_info_cache(path: Path) -> None:
    target = str(path.resolve())
    with _WEIGHT_INFO_LOCK:
        for key in [k for k in _WEIGHT_INFO_CACHE if k[0] == target]:
            _WEIGHT_INFO_CACHE.pop(key, None)
    clear_shared_onnx_sessions(path)


def _inspect_weight(path: Path) -> Data:
    resolved = str(path.resolve())
    stat = path.stat()
    cache_key = (resolved, stat.st_mtime_ns, stat.st_size)
    with _WEIGHT_INFO_LOCK:
        cached = _WEIGHT_INFO_CACHE.get(cache_key)
        if cached is not None:
            _WEIGHT_INFO_CACHE.move_to_end(cache_key)
            return dict(cached)

    ext = path.suffix.lower().lstrip(".")
    info: Data = {
        "name": path.name,
        "path": f"weights/{path.name}",
        "size": stat.st_size,
        "format": ext,
        "modified": int(stat.st_mtime),
    }
    if ext == "onnx":
        cached_meta = get_cached_onnx_weight_meta(path)
        if cached_meta is not None:
            names, shape = cached_meta
            if names:
                info["labels"] = [names[k] for k in sorted(names)]
            if shape:
                info["input_shape"] = shape
        else:
            try:
                import onnxruntime as ort

                # Disable graph optimizations and memory arenas when only inspecting metadata
                # so GET /weights doesn't spend seconds compiling the graph.
                meta_opts = ort.SessionOptions()
                meta_opts.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                )
                meta_opts.enable_mem_pattern = False
                meta_opts.enable_cpu_mem_arena = False
                meta_opts.intra_op_num_threads = 1
                meta_opts.inter_op_num_threads = 1
                sess = ort.InferenceSession(
                    str(path),
                    sess_options=meta_opts,
                    providers=["CPUExecutionProvider"],
                )
                meta = sess.get_modelmeta().custom_metadata_map
                names = _parse_embedded_names(meta.get("names"))
                if names:
                    info["labels"] = [names[k] for k in sorted(names)]
                inp = sess.get_inputs()[0]
                info["input_shape"] = [
                    d if isinstance(d, int) else -1 for d in inp.shape
                ]
            except Exception as exc:  # noqa: BLE001 - metadata inspection is best-effort
                logging.getLogger(__name__).debug(
                    "weight metadata skipped (%s)", type(exc).__name__
                )

    with _WEIGHT_INFO_LOCK:
        _WEIGHT_INFO_CACHE[cache_key] = dict(info)
        _WEIGHT_INFO_CACHE.move_to_end(cache_key)
        while len(_WEIGHT_INFO_CACHE) > _WEIGHT_INFO_MAX_CACHE:
            _WEIGHT_INFO_CACHE.popitem(last=False)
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


_CONTROL_CLIENTS: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
    WeakKeyDictionary()
)


def _get_control_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _CONTROL_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=4.0))
        _CONTROL_CLIENTS[loop] = client
    return client


async def _close_control_client() -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    client = _CONTROL_CLIENTS.pop(loop, None)
    if client is not None and not client.is_closed:
        await client.aclose()


async def send(path: str, payload: Data) -> Data:
    server = address("OMNI_SERVER_URL", "http://127.0.0.1:8080")
    client = _get_control_client()
    headers = {"Authorization": auth()}
    if rid := current_request_id():
        headers["X-Request-Id"] = rid
    response = await client.post(server + path, headers=headers, json=payload)
    response.raise_for_status()
    try:
        body = response.json()
        return body if isinstance(body, dict) else {}
    except ValueError:
        return {}


async def _send_void(path: str, payload: Data) -> None:
    await send(path, payload)


async def _emit_device_event(path: str, payload: Data) -> None:
    enriched = {
        **payload,
        "node_id": os.getenv("OMNI_WORKER_ID", "local"),
    }
    await send(path, enriched)


def _on_synced_weight_changed(registry: Registry, dest: Path) -> None:
    _evict_weight_info_cache(dest)
    registry.clear_cache()
    reset_local_detector()


async def heartbeat(
    registry: Registry,
    streams: Streams,
    gb28181: Gb28181Server,
    syncer: ArtifactSyncer,
) -> None:
    log = logging.getLogger(__name__)
    connected = False
    while True:
        start = asyncio.get_running_loop().time()
        try:
            devices = await asyncio.to_thread(hal.devices)
            caps = await asyncio.to_thread(hal.runtime_capabilities)
            st = streams.stats()
            gb_payload = {**gb28181.status(), "devices": gb28181.list_devices()}
            resp = await send(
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
                    "active_stream_ids": streams.active_realtime_ids(),
                    "max_streams": st["max_streams"],
                    "processed_frames": st["processed_frames"],
                    "gb28181": gb_payload,
                },
            )
            if not connected:
                connected = True
                log.info(
                    "heartbeat connected to control plane",
                    extra={
                        "omni_fields": {
                            "server_url": address(
                                "OMNI_SERVER_URL", "http://127.0.0.1:8080"
                            ),
                            "plugins": len(registry.plugins),
                        }
                    },
                )
            if isinstance(resp, dict):
                if isinstance(resp.get("gb28181_config"), dict):
                    desired = Gb28181Config.from_dict(resp["gb28181_config"])
                    if desired != gb28181.config or (
                        desired.enabled and not gb28181.running
                    ):
                        await gb28181.configure(desired)
                art_ver = resp.get("artifact_version")
                if isinstance(art_ver, int) and art_ver > syncer.synced_version:
                    await syncer.sync_if_needed(
                        art_ver,
                        client=_get_control_client(),
                        server_url=address("OMNI_SERVER_URL", "http://127.0.0.1:8080"),
                        auth_header=auth(),
                        registry=registry,
                        on_weight_changed=lambda p: _on_synced_weight_changed(
                            registry, p
                        ),
                        inspect_weight=_inspect_weight,
                    )
        except Exception as exc:  # noqa: BLE001
            connected = False
            log.warning(
                "heartbeat failed (%s): %s",
                type(exc).__name__,
                redact_text(str(exc)),
            )
        await asyncio.sleep(max(0, start + 5 - asyncio.get_running_loop().time()))


@asynccontextmanager
async def lifespan(app: FastAPI):
    hub = setup_logging()
    log = logging.getLogger(__name__)
    registry = Registry()
    app.state.registry = registry
    syncer = ArtifactSyncer()
    app.state.artifact_syncer = syncer
    gb28181 = Gb28181Server(emit_event=_emit_device_event)
    app.state.gb28181 = gb28181
    if gb28181.config.enabled:
        try:
            await gb28181.start()
        except OSError as exc:
            log.warning("GB28181 SIP server failed to start on boot: %s", exc)
    streams = Streams(registry, _send_void, gb28181=gb28181)
    app.state.streams = streams
    log.info(
        "OmniInfer worker started",
        extra={
            "omni_fields": {
                "service": hub.service,
                "log_level": hub.level_name,
                "log_format": hub.log_format,
                "log_file": str(hub.log_file) if hub.log_file else "stdout-only",
                "plugins": len(registry.plugins),
            }
        },
    )
    task = asyncio.create_task(heartbeat(registry, streams, gb28181, syncer))
    warmup_task: asyncio.Task[None] | None = None
    if (
        not env_truthy("OMNI_SKIP_WARMUP", default=False)
        and "PYTEST_CURRENT_TEST" not in os.environ
    ):

        async def _prewarm_default_detector() -> None:
            t0 = time.monotonic()
            det = await asyncio.to_thread(_get_local_detector)
            if det is not None:
                log.info(
                    "default local ONNX detector pre-warmed",
                    extra={
                        "omni_fields": {
                            "elapsed_ms": round((time.monotonic() - t0) * 1000),
                            "providers": det.active_providers,
                        }
                    },
                )

        warmup_task = asyncio.create_task(_prewarm_default_detector())
    try:
        yield
    finally:
        log.info("OmniInfer worker shutting down")
        task.cancel()
        if warmup_task is not None:
            warmup_task.cancel()
            await asyncio.gather(task, warmup_task, return_exceptions=True)
        else:
            await asyncio.gather(task, return_exceptions=True)
        await streams.close_all(shutdown_pools=True)
        await gb28181.stop()
        await _close_control_client()
        await close_shared_http_clients()
        await asyncio.to_thread(reset_local_detector)
        await asyncio.to_thread(registry.clear_cache)


app = FastAPI(lifespan=lifespan)


def _is_quiet_worker_path(path: str) -> bool:
    return (
        path in ("/health", "/capabilities", "/streams/multiplex")
        or path.startswith("/logs")
        or path.endswith(("/snapshot", "/mjpeg", "/events"))
    )


@app.middleware("http")
async def protect(request: Request, call_next):
    rid = sanitize_request_id(request.headers.get("x-request-id")) or new_request_id()
    tok = request_id_var.set(rid)
    start = time.monotonic()
    log = logging.getLogger("omni_worker.http")
    path = request.url.path
    method = request.method
    try:
        if not (method == "GET" and path == "/health") and not secrets.compare_digest(
            request.headers.get("authorization", "").encode(), auth().encode()
        ):
            log.warning(
                "worker request unauthorized",
                extra={"omni_fields": {"method": method, "path": path, "status": 401}},
            )
            resp: Response = JSONResponse(
                {"detail": "unauthorized", "request_id": rid}, status_code=401
            )
            resp.headers["X-Request-Id"] = rid
            return resp
        try:
            resp = await call_next(request)
        except UpstreamBadRequestError as exc:
            safe_detail = redact_text(str(exc)) or "invalid request"
            log.warning(
                "request %s rejected (%s): %s", path, type(exc).__name__, safe_detail
            )
            resp = JSONResponse(
                {"detail": safe_detail, "request_id": rid},
                status_code=400,
            )
        except ValueError as exc:
            log.warning(
                "request %s invalid (%s): %s",
                path,
                type(exc).__name__,
                redact_text(str(exc)),
                exc_info=True,
            )
            resp = JSONResponse(
                {
                    "detail": redact_text(str(exc)) or "invalid request",
                    "request_id": rid,
                },
                status_code=400,
            )
        except (KeyError, FileNotFoundError) as exc:
            log.warning(
                "request %s not found (%s)",
                path,
                type(exc).__name__,
                exc_info=True,
            )
            resp = JSONResponse(
                {"detail": "resource not found", "request_id": rid}, status_code=404
            )
        except NotImplementedError as exc:
            log.warning(
                "request %s not implemented (%s)",
                path,
                type(exc).__name__,
                exc_info=True,
            )
            resp = JSONResponse(
                {"detail": str(exc) or "not implemented", "request_id": rid},
                status_code=501,
            )
        except Exception as exc:
            log.exception(
                "request %s failed (%s)",
                path,
                type(exc).__name__,
            )
            resp = JSONResponse(
                {"detail": "worker failure", "request_id": rid}, status_code=502
            )

        resp.headers["X-Request-Id"] = rid
        latency_ms = round((time.monotonic() - start) * 1000)
        status = resp.status_code
        fields = {
            "method": method,
            "path": path,
            "status": status,
            "latency_ms": latency_ms,
        }
        if status >= 500:
            log.error("worker HTTP request failed", extra={"omni_fields": fields})
        elif status >= 400:
            log.warning("worker HTTP request rejected", extra={"omni_fields": fields})
        elif _is_quiet_worker_path(path) and latency_ms < 1000:
            log.debug("worker HTTP request completed", extra={"omni_fields": fields})
        elif latency_ms >= 1000:
            log.warning(
                "slow worker HTTP request completed", extra={"omni_fields": fields}
            )
        else:
            log.info("worker HTTP request completed", extra={"omni_fields": fields})
        return resp
    finally:
        request_id_var.reset(tok)


@app.exception_handler(RequestValidationError)
async def invalid(_: Request, exc: RequestValidationError):
    rid = current_request_id()
    body: dict[str, Any] = {"detail": exc.errors()}
    if rid:
        body["request_id"] = rid
    return JSONResponse(body, status_code=400)


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/logs")
async def get_logs(
    level: Annotated[str | None, Query()] = None,
    target: Annotated[str | None, Query()] = None,
    request_id: Annotated[str | None, Query()] = None,
    q: Annotated[str | None, Query()] = None,
    since: Annotated[int | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
):
    hub = get_log_hub()
    entries = hub.query(
        level=level,
        target=target,
        request_id=request_id,
        q=q,
        since=since,
        limit=limit,
    )
    return {
        "entries": entries,
        "total": len(entries),
        **hub.status(),
    }


@app.get("/logs/level")
async def get_log_level():
    return get_log_hub().status()


@app.put("/logs/level")
async def set_log_level(body: Annotated[Data, Body()]):
    raw = str(body.get("level") or body.get("directive") or "").strip()
    if not raw:
        return JSONResponse({"detail": "level is required"}, status_code=400)
    hub = get_log_hub()
    try:
        updated = hub.set_level(raw)
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    logging.getLogger(__name__).info(
        "worker log level updated dynamically",
        extra={"omni_fields": {"level": updated}},
    )
    return hub.status()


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
        except UpstreamBadRequestError as exc:
            logging.getLogger(__name__).warning(
                "streaming /chat rejected (%s)", redact_text(str(exc))
            )
            yield (
                json.dumps({"error": redact_text(str(exc))}, ensure_ascii=False) + "\n"
            ).encode()
        except Exception:
            logging.getLogger(__name__).exception("streaming /chat failed")
            yield (json.dumps({"error": "upstream inference error"}) + "\n").encode()

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/embed")
async def embed(req: Embed):
    provider = adapter(req.model)
    return {"vectors": await provider.embed(req.input)}


@app.post("/infer")
async def infer(req: Infer):
    return await asyncio.to_thread(app.state.registry.infer, req.algorithm, req.input)


@app.post("/infer/batch")
async def infer_batch(req: BatchInfer):
    results = await asyncio.to_thread(
        app.state.registry.infer_batch, req.algorithm, req.inputs
    )
    return {"results": results, "batch_size": len(results)}


def _crop_patch(
    frame: Any,
    box: tuple[float, float, float, float],
    pad_ratio: float,
    max_side: int,
) -> str:
    import cv2

    h, w = frame.shape[:2]
    rx1, ry1, rx2, ry2 = (float(v) for v in box)
    x1f, x2f = min(rx1, rx2), max(rx1, rx2)
    y1f, y2f = min(ry1, ry2), max(ry1, ry2)
    if pad_ratio > 0.0:
        pw_box = max(1.0, x2f - x1f)
        ph_box = max(1.0, y2f - y1f)
        x1f -= pw_box * pad_ratio
        x2f += pw_box * pad_ratio
        y1f -= ph_box * pad_ratio
        y2f += ph_box * pad_ratio
    x1, y1 = max(0, min(round(x1f), w - 1)), max(0, min(round(y1f), h - 1))
    x2, y2 = max(x1 + 1, min(round(x2f), w)), max(y1 + 1, min(round(y2f), h))
    patch = frame[y1:y2, x1:x2]
    ph, pw = patch.shape[:2]
    cur_max = max(ph, pw)
    if max_side > 0 and cur_max > max_side:
        scale = float(max_side) / float(cur_max)
        patch = cv2.resize(
            patch,
            (max(1, round(pw * scale)), max(1, round(ph * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return encode(patch, 75)


@app.post("/crop")
async def crop(req: Crop):
    def run() -> str:
        frame = decode(req.image)
        return _crop_patch(frame, req.box, req.pad_ratio, req.max_side)

    return {"image": await asyncio.to_thread(run)}


@app.post("/crop/batch")
async def crop_batch(req: CropBatch):
    def run() -> list[str]:
        frame = decode(req.image)
        return [
            _crop_patch(frame, box, req.pad_ratio, req.max_side) for box in req.boxes
        ]

    return {"images": await asyncio.to_thread(run)}


@app.post("/vision/describe")
async def vision_describe(req: VisionDescribe):
    def run() -> Data:
        frame = decode(req.image)
        dets = req.detections
        if dets is None:
            detector = _get_local_detector()
            if detector is not None:
                try:
                    res = detector.infer(
                        {"_frame": frame, "annotate": False, "threshold": 0.25}
                    )
                    dets = list(res.get("detections", []))
                except Exception as exc:  # noqa: BLE001 - graceful fallback
                    logging.getLogger(__name__).debug(
                        "vision_describe detector fallback (%s)", type(exc).__name__
                    )
                    dets = []
            else:
                dets = []
        return describe_frame_visuals(frame, dets)

    return await asyncio.to_thread(run)


@app.post("/load")
async def load(model: Annotated[AlgorithmSpec, Body(embed=True)]):
    if model.engine in LLM_ENGINES:
        return {"ok": True, "loaded": model.id, "noop": True}
    await asyncio.to_thread(app.state.registry.load, model)
    return {"ok": True, "loaded": model.id}


@app.post("/unload")
async def unload(model: Annotated[AlgorithmSpec, Body(embed=True)]):
    await asyncio.to_thread(app.state.registry.unload, model.id)
    return {"ok": True, "unloaded": model.id}


@app.post("/reload")
async def reload():
    return {"plugins": await asyncio.to_thread(app.state.registry.reload)}


@app.get("/plugins")
async def list_plugins():
    return {"plugins": await asyncio.to_thread(app.state.registry.list_plugins)}


def _plugin_edit_disabled_response() -> JSONResponse | None:
    if not env_truthy("OMNI_ALLOW_PLUGIN_EDIT", default=False):
        return JSONResponse(
            {
                "detail": "plugin editing disabled (set OMNI_ALLOW_PLUGIN_EDIT=1 to enable)"
            },
            status_code=403,
        )
    return None


@app.put("/plugins/{name}")
async def save_plugin(name: str, body: PluginSource):
    if denied := _plugin_edit_disabled_response():
        return denied
    try:
        saved = await asyncio.to_thread(app.state.registry.save_plugin, name, body.code)
        return {"plugin": saved, "plugins": sorted(app.state.registry.plugins)}
    except (ValueError, TypeError, SyntaxError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)


@app.delete("/plugins/{name}")
async def delete_plugin(name: str):
    if denied := _plugin_edit_disabled_response():
        return denied
    try:
        await asyncio.to_thread(app.state.registry.delete_plugin, name)
        return {"deleted": name, "plugins": sorted(app.state.registry.plugins)}
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=404)


@app.post("/artifacts/sync")
async def sync_artifacts(body: Annotated[Data, Body()]):
    version = int(body.get("version") or 0) if isinstance(body, dict) else 0
    requested_weight = (
        str(body.get("weight") or "").strip() or None
        if isinstance(body, dict)
        else None
    )
    return await app.state.artifact_syncer.sync_if_needed(
        version,
        client=_get_control_client(),
        server_url=address("OMNI_SERVER_URL", "http://127.0.0.1:8080"),
        auth_header=auth(),
        registry=app.state.registry,
        on_weight_changed=lambda p: _on_synced_weight_changed(app.state.registry, p),
        inspect_weight=_inspect_weight,
        requested_weight=requested_weight,
        force=True,
    )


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
    ext = Path(safe).suffix.lower()
    if ext in PICKLE_WEIGHT_EXTS and not env_truthy(
        "OMNI_ALLOW_PICKLE_WEIGHTS", default=False
    ):
        return JSONResponse(
            {
                "detail": "pickle-based weight formats (.pt/.pth) are disabled by default (set OMNI_ALLOW_PICKLE_WEIGHTS=1 to enable)"
            },
            status_code=400,
        )

    folder = await asyncio.to_thread(weights_dir)
    dest = folder / safe
    tmp = folder / f".{safe}.{secrets.token_hex(6)}.part"
    written = 0
    fh = await asyncio.to_thread(tmp.open, "wb")
    committed = False
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            written += len(chunk)
            if written > MAX_WEIGHT_BYTES:
                return JSONResponse(
                    {"detail": "weight file exceeds 512 MB limit"}, status_code=413
                )
            await asyncio.to_thread(fh.write, chunk)
        await asyncio.to_thread(fh.close)
        if written == 0:
            return JSONResponse({"detail": "empty weight file"}, status_code=400)
        await asyncio.to_thread(tmp.replace, dest)
        committed = True
    finally:
        if not fh.closed:
            await asyncio.shield(asyncio.to_thread(fh.close))
        if not committed:
            await asyncio.shield(asyncio.to_thread(tmp.unlink, missing_ok=True))

    def _finalize() -> Data:
        _evict_weight_info_cache(dest)
        app.state.registry.clear_cache()
        reset_local_detector()
        return _inspect_weight(dest)

    return JSONResponse(await asyncio.to_thread(_finalize))


@app.delete("/weights/{name}")
async def delete_weight(name: str):
    try:
        safe = _sanitize_weight_name(name)
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    def _remove() -> bool:
        target = weights_dir() / safe
        if not target.is_file():
            return False
        target.unlink()
        _evict_weight_info_cache(target)
        app.state.registry.clear_cache()
        reset_local_detector()
        return True

    removed = await asyncio.to_thread(_remove)
    if not removed:
        return JSONResponse({"detail": "weight not found"}, status_code=404)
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
async def stream_snapshot(
    key: str,
    raw: Annotated[bool, Query()] = False,
    meta_only: Annotated[bool, Query()] = False,
    include_image: Annotated[bool, Query()] = True,
    max_width: Annotated[int, Query(ge=0, le=3840)] = 0,
):
    want_image = include_image and not meta_only
    snap = await asyncio.to_thread(
        app.state.streams.snapshot,
        key,
        raw=raw,
        include_image=want_image,
        max_width=max_width,
    )
    if snap is None:
        return Response(status_code=404)
    return snap


@app.get("/streams/{key}/mjpeg")
async def stream_mjpeg(
    request: Request,
    key: str,
    annotated: Annotated[bool, Query()] = False,
    quality: Annotated[int, Query(ge=40, le=95)] = 78,
    max_width: Annotated[int, Query(ge=0, le=3840)] = 0,
    max_fps: Annotated[float, Query(gt=0, le=60)] = 30.0,
):
    if not app.state.streams.has_realtime(key):
        return Response(status_code=404)

    async def body():
        async for chunk in app.state.streams.iter_mjpeg(
            key,
            annotated=annotated,
            quality=quality,
            max_width=max_width,
            max_fps=max_fps,
        ):
            if await request.is_disconnected():
                break
            yield chunk

    return StreamingResponse(
        body(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/streams/multiplex")
async def stream_multiplex(request: Request, req: StreamMuxReq):
    if not any(app.state.streams.has_realtime(item.id) for item in req.streams):
        return Response(status_code=404)

    async def body():
        async for chunk in app.state.streams.iter_multiplex(req.streams):
            if await request.is_disconnected():
                break
            yield chunk

    return StreamingResponse(
        body(),
        media_type="application/x-omni-stream-mux",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/streams/{key}/events")
async def stream_events(request: Request, key: str):
    if not app.state.streams.has_realtime(key):
        return Response(status_code=404)

    async def body():
        async for chunk in app.state.streams.iter_events(key):
            if await request.is_disconnected():
                break
            yield chunk

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/devices/onvif/discover")
async def onvif_discover(req: OnvifDiscoverReq):
    found = await asyncio.to_thread(discover_onvif_devices, req.timeout)
    return {"devices": found}


@app.post("/devices/onvif/probe")
async def onvif_probe(req: OnvifProbeReq):
    def _probe() -> Data:
        client = OnvifClient(
            req.endpoint,
            username=req.username,
            password=req.password,
            timeout=req.timeout,
        )
        return client.probe()

    return await asyncio.to_thread(_probe)


@app.post("/devices/onvif/ptz")
async def onvif_ptz(req: OnvifPtzReq):
    def _ptz() -> Data:
        client = OnvifClient(
            req.endpoint,
            username=req.username,
            password=req.password,
        )
        client.sync_clock()
        return client.ptz_control(
            req.ptz_url,
            req.profile_token,
            req.action,
            speed=req.speed,
            preset_token=req.preset_token,
        )

    return await asyncio.to_thread(_ptz)


@app.get("/devices/gb28181/status")
async def gb28181_status():
    gb: Gb28181Server = app.state.gb28181
    return {
        "status": gb.status(),
        "devices": gb.list_devices(),
        "sessions": [s.to_dict() for s in gb.sessions.values()],
    }


@app.put("/devices/gb28181/config")
async def gb28181_configure(req: Gb28181ConfigReq):
    gb: Gb28181Server = app.state.gb28181
    cfg = Gb28181Config.from_dict(req.model_dump())
    try:
        status = await gb.configure(cfg)
    except OSError as exc:
        raise ValueError(f"failed to bind GB28181 SIP port: {exc}") from exc
    return {"status": status}


@app.post("/devices/gb28181/catalog")
async def gb28181_catalog(req: Gb28181CatalogReq):
    gb: Gb28181Server = app.state.gb28181
    return await gb.query_catalog(req.device_id)


@app.post("/devices/gb28181/ptz")
async def gb28181_ptz(req: Gb28181PtzReq):
    gb: Gb28181Server = app.state.gb28181
    return await gb.ptz_control(
        req.device_id,
        req.channel_id,
        req.action,
        speed=req.speed,
        preset_num=req.preset_num,
    )


def main() -> None:
    setup_logging()
    bind = os.getenv("OMNI_WORKER_BIND")
    if bind and ":" in bind:
        host, port_s = bind.rsplit(":", 1)
        host = host.strip("[]")
        port = int(port_s)
    else:
        host = os.getenv("OMNI_WORKER_HOST", "127.0.0.1").strip("[]")
        port = int(os.getenv("OMNI_WORKER_PORT", "8090"))
    uvicorn.run(app, host=host, port=port, access_log=False, log_config=None)
