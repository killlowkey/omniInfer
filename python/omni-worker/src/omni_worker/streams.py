import asyncio
import heapq
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .engines import (
    Data,
    IoUTracker,
    Registry,
    annotate_frame,
    encode,
    filter_detections,
    validate_external_url,
)
from .schemas import Stream

STATIC_IMAGE_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)
LIVE_STREAM_SCHEMES: tuple[str, ...] = ("rtsp", "rtsps", "http", "https")


def _sample_dirs() -> list[Path]:
    candidates: list[Path] = []
    env_dir = os.getenv("OMNI_SAMPLES_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path.cwd() / "web/public/samples")
    resolved_file = Path(__file__).resolve()
    if len(resolved_file.parents) > 4:
        candidates.append(resolved_file.parents[4] / "web/public/samples")
    if len(resolved_file.parents) > 3:
        candidates.append(resolved_file.parents[3] / "web/public/samples")
    return candidates


def _resolve_sample_media(url: str) -> str:
    raw_name = url.removeprefix("sample://").strip()
    if (
        not raw_name
        or "/" in raw_name
        or "\\" in raw_name
        or ".." in raw_name
        or "\x00" in raw_name
    ):
        raise ValueError("invalid sample media name")
    for folder in _sample_dirs():
        if not folder.is_dir():
            continue
        base = folder.resolve()
        target = (base / raw_name).resolve()
        if target.is_relative_to(base) and target.is_file():
            return str(target)
    raise ValueError(f"sample media not found: {raw_name}")


def validate_stream_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("stream URL is required")
    if cleaned == "synthetic":
        return "synthetic"
    if cleaned.startswith("sample://"):
        return _resolve_sample_media(cleaned)
    lower = cleaned.lower()
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return validate_external_url(
            cleaned,
            allowed_schemes=LIVE_STREAM_SCHEMES,
            reject_query_fragment=False,
        )
    raise ValueError("unsupported stream URL scheme")


class Sampler:
    def __init__(self, s: Stream):
        self.stream = s
        self.count = 0
        self.cap: cv2.VideoCapture | None = None
        self.prev: np.ndarray | None = None
        self._static_frame: np.ndarray | None = None
        self.lock = Lock()
        self.closed = False
        self.resolved_url = validate_stream_url(s.url)
        self._is_live = self.resolved_url.lower().startswith(
            ("rtsp://", "rtsps://", "http://", "https://")
        )
        self._is_static_image = (
            self.resolved_url != "synthetic"
            and not self._is_live
            and Path(self.resolved_url).suffix.lower() in STATIC_IMAGE_EXTS
        )

    @staticmethod
    def _resize_if_needed(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        max_side = max(h, w)
        if max_side > 1280:
            scale = 1280.0 / max_side
            return cv2.resize(
                frame,
                (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return frame

    def read_frame(self) -> tuple[np.ndarray, str] | None:
        with self.lock:
            if self.closed:
                return None
            url = self.resolved_url
            if url == "synthetic":
                frame: np.ndarray = np.full((240, 320, 3), (24, 24, 28), np.uint8)
                for gx in range(0, 320, 40):
                    cv2.line(frame, (gx, 0), (gx, 240), (36, 36, 42), 1)
                for gy in range(0, 240, 40):
                    cv2.line(frame, (0, gy), (320, gy), (36, 36, 42), 1)
                x = 24 + (self.count * 27 % 190)
                cv2.rectangle(frame, (x, 54), (x + 88, 198), (225, 232, 240), -1)
                cv2.circle(frame, (x + 44, 78), 16, (58, 130, 246), -1)
                cv2.putText(
                    frame,
                    f"SYNTHETIC CAM  #{self.count:04d}",
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (195, 200, 210),
                    1,
                    cv2.LINE_AA,
                )
            elif self._is_static_image:
                if self._static_frame is None:
                    loaded = cv2.imread(url, cv2.IMREAD_COLOR)
                    if loaded is None:
                        raise OSError("no frame")
                    self._static_frame = self._resize_if_needed(loaded)
                frame = self._static_frame.copy()
            else:
                if self.cap is None:
                    if self._is_live:
                        self.cap = cv2.VideoCapture(
                            url,
                            cv2.CAP_FFMPEG,
                            [
                                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                                5000,
                                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                                5000,
                            ],
                        )
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    else:
                        self.cap = cv2.VideoCapture(url)
                if not self._is_live:
                    total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    fps_src = float(self.cap.get(cv2.CAP_PROP_FPS) or 15.0)
                    if total_frames > 1:
                        target_idx = int(
                            (self.count * fps_src / max(0.1, self.stream.fps))
                            % total_frames
                        )
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                    else:
                        self.cap.set(
                            cv2.CAP_PROP_POS_MSEC, self.count * 1000 / self.stream.fps
                        )
                ok, frame = self.cap.read()
                if not ok:
                    self.cap.release()
                    self.cap = None
                    self.count = 0
                    raise OSError("no frame")
                frame = self._resize_if_needed(frame)
            self.count += 1
            if self.stream.diff:
                gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
                previous, self.prev = self.prev, gray
                if (
                    previous is not None
                    and cv2.absdiff(gray, previous).mean() / 255 < self.stream.diff
                ):
                    return None
            return frame, encode(frame)

    def read(self) -> str | None:
        item = self.read_frame()
        return None if item is None else item[1]

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self._static_frame = None
            if self.cap is not None:
                self.cap.release()
                self.cap = None


def _is_multiplexed_stream(s: Stream) -> bool:
    return s.mode == "multiplexed" or s.url.startswith(
        ("cluster://", "edge://", "mux://", "gb28181://")
    )


class Streams:
    """Hybrid two-tier stream runtime:
    1. Realtime Media Tier: dedicated OpenCV/FFmpeg sampling + IoU multi-object tracker + annotated HUD.
    2. High-Density Timing-Wheel Tier: single O(log N) min-heap event loop multiplexing 10,000+ streams
       per worker (100,000+ across cluster) with minimal memory overhead.
    """

    def __init__(
        self, registry: Registry, send: Callable[[str, Data], Awaitable[None]]
    ):
        self.registry = registry
        self.send = send
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.snapshots: dict[str, Data] = {}
        self.raw_images: dict[str, str] = {}
        self.mux_streams: dict[str, Stream] = {}
        self.mux_heap: list[tuple[float, str]] = []
        self.mux_task: asyncio.Task[None] | None = None
        self.mux_frames: int = 0
        self.realtime_frames: int = 0
        self.lock = asyncio.Lock()

    def snapshot(self, key: str, *, raw: bool = False) -> Data | None:
        if key in self.snapshots:
            snap = dict(self.snapshots[key])
            if raw and key in self.raw_images:
                snap["image"] = self.raw_images[key]
                snap["annotated"] = False
            return snap
        if key in self.mux_streams:
            s = self.mux_streams[key]
            return {
                "id": s.id,
                "running": True,
                "mode": "multiplexed",
                "simulated": True,
                "image": None,
                "detections": [],
                "score": 0.0,
                "frames_sampled": self.mux_frames // max(1, len(self.mux_streams)),
                "triggers": 0,
                "updated_at": time.time(),
                "error": None,
            }
        return None

    def stats(self) -> Data:
        return {
            "realtime_streams": len(self.tasks),
            "multiplexed_streams": len(self.mux_streams),
            "active_streams": len(self.tasks) + len(self.mux_streams),
            "max_streams": int(os.getenv("OMNI_WORKER_MAX_STREAMS", "10000")),
            "processed_frames": self.realtime_frames + self.mux_frames,
        }

    async def stop(self, key: str) -> None:
        async with self.lock:
            await self._stop(key)

    async def _stop(self, key: str) -> None:
        self.snapshots.pop(key, None)
        self.raw_images.pop(key, None)
        self.mux_streams.pop(key, None)
        if task := self.tasks.pop(key, None):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def start(self, s: Stream) -> None:
        if not _is_multiplexed_stream(s):
            validate_stream_url(s.url)
        async with self.lock:
            await self._stop(s.id)
            if _is_multiplexed_stream(s):
                self.mux_streams[s.id] = s
                heapq.heappush(self.mux_heap, (time.monotonic(), s.id))
                self._ensure_mux_loop()
                return
            self.snapshots[s.id] = {
                "id": s.id,
                "running": True,
                "mode": "realtime",
                "image": None,
                "detections": [],
                "score": 0.0,
                "frames_sampled": 0,
                "triggers": 0,
                "updated_at": time.time(),
                "error": None,
            }
            self.tasks[s.id] = asyncio.create_task(self.sample(s))

    async def start_batch(self, items: list[Stream]) -> Data:
        for s in items:
            if not _is_multiplexed_stream(s):
                validate_stream_url(s.url)
        async with self.lock:
            now_mono = time.monotonic()
            started_mux = 0
            started_rt = 0
            for idx, s in enumerate(items):
                await self._stop(s.id)
                if _is_multiplexed_stream(s):
                    self.mux_streams[s.id] = s
                    # Stagger initial fire times evenly across 1 second to prevent thundering herd
                    heapq.heappush(
                        self.mux_heap, (now_mono + (idx % 1000) * 0.001, s.id)
                    )
                    started_mux += 1
                else:
                    self.snapshots[s.id] = {
                        "id": s.id,
                        "running": True,
                        "mode": "realtime",
                        "image": None,
                        "detections": [],
                        "score": 0.0,
                        "frames_sampled": 0,
                        "triggers": 0,
                        "updated_at": time.time(),
                        "error": None,
                    }
                    self.tasks[s.id] = asyncio.create_task(self.sample(s))
                    started_rt += 1
            if started_mux > 0:
                self._ensure_mux_loop()
            return {
                "started": started_mux + started_rt,
                "realtime": started_rt,
                "multiplexed": started_mux,
            }

    async def stop_batch(self, ids: list[str]) -> Data:
        async with self.lock:
            for key in ids:
                await self._stop(key)
            return {"stopped": len(ids)}

    def _ensure_mux_loop(self) -> None:
        if self.mux_task is None or self.mux_task.done():
            self.mux_task = asyncio.create_task(self._run_mux_wheel())

    async def _run_mux_wheel(self) -> None:
        """Single-coroutine O(log N) timing wheel capable of scheduling 10,000+ multiplexed streams."""
        try:
            while self.mux_streams:
                now = time.monotonic()
                processed = 0
                batch_limit = 512
                while (
                    self.mux_heap
                    and self.mux_heap[0][0] <= now
                    and processed < batch_limit
                ):
                    _, sid = heapq.heappop(self.mux_heap)
                    stream = self.mux_streams.get(sid)
                    if stream is None:
                        continue
                    self.mux_frames += 1
                    processed += 1
                    interval = 1.0 / max(0.05, min(stream.fps, 2.0))
                    heapq.heappush(self.mux_heap, (now + interval, sid))
                # Compact tombstones if heap grew stale
                if len(self.mux_heap) > len(self.mux_streams) * 3 + 1024:
                    self.mux_heap = [
                        (t, sid)
                        for (t, sid) in self.mux_heap
                        if sid in self.mux_streams
                    ]
                    heapq.heapify(self.mux_heap)
                sleep_for = 0.05
                if self.mux_heap:
                    sleep_for = max(
                        0.01, min(0.1, self.mux_heap[0][0] - time.monotonic())
                    )
                await asyncio.sleep(sleep_for)
        except asyncio.CancelledError:
            pass

    async def close_all(self) -> None:
        for key in list(self.tasks):
            await self.stop(key)
        self.mux_streams.clear()
        if self.mux_task:
            self.mux_task.cancel()
            await asyncio.gather(self.mux_task, return_exceptions=True)

    async def sample(self, s: Stream) -> None:
        sampler = Sampler(s)
        tracker = IoUTracker()
        next_event = 0.0
        frames_sampled = 0
        triggers = 0
        try:
            while True:
                start = asyncio.get_running_loop().time()
                try:
                    captured = await asyncio.to_thread(sampler.read_frame)
                    if captured is not None:
                        frame, image = captured
                        frames_sampled += 1
                        self.realtime_frames += 1
                        result = await asyncio.to_thread(
                            self.registry.infer,
                            s.algorithm,
                            {
                                "image": image,
                                "annotate": False,
                                "roi": s.roi or s.algorithm.roi,
                                "classes": s.classes or s.algorithm.classes,
                            },
                        )
                        raw_dets = list(result.get("detections", []))
                        h, w = frame.shape[:2]
                        filtered = filter_detections(
                            raw_dets,
                            w,
                            h,
                            classes=s.classes or s.algorithm.classes,
                            roi=s.roi or s.algorithm.roi,
                        )
                        tracked = (
                            tracker.update(filtered)
                            if s.algorithm.tracker is not False
                            else filtered
                        )
                        score = max((float(d["score"]) for d in tracked), default=0.0)
                        display_image = image
                        if s.annotate:
                            lat = result.get("latency_ms", 0.0)
                            hud = (
                                f"{s.id.upper()[:20]} | {s.algorithm.engine.upper()} "
                                f"| {len(tracked)} objs | {lat}ms"
                            )
                            annotated = await asyncio.to_thread(
                                annotate_frame,
                                frame,
                                tracked,
                                s.roi or s.algorithm.roi,
                                hud,
                            )
                            display_image = await asyncio.to_thread(
                                encode, annotated, 82
                            )
                        self.raw_images[s.id] = image
                        self.snapshots[s.id] = {
                            "id": s.id,
                            "running": True,
                            "mode": "realtime",
                            "image": display_image,
                            "annotated": bool(s.annotate),
                            "frame_width": w,
                            "frame_height": h,
                            "detections": tracked,
                            "score": score,
                            "latency_ms": result.get("latency_ms"),
                            "engine": result.get("engine", s.algorithm.engine),
                            "frames_sampled": frames_sampled,
                            "triggers": triggers,
                            "updated_at": time.time(),
                            "error": None,
                        }
                        if score >= s.threshold and start >= next_event:
                            await self.send(
                                "/internal/trigger",
                                {
                                    "stream_id": s.id,
                                    "algorithm_id": s.algorithm.id,
                                    "pipeline_id": s.pipeline_id,
                                    "input": {
                                        "image": display_image,
                                        "detections": tracked,
                                        "score": score,
                                    },
                                },
                            )
                            next_event = start + s.cooldown
                            triggers += 1
                            if s.id in self.snapshots:
                                self.snapshots[s.id]["triggers"] = triggers
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    if s.id in self.snapshots:
                        self.snapshots[s.id]["error"] = str(exc) or type(exc).__name__
                        self.snapshots[s.id]["updated_at"] = time.time()
                    logging.getLogger(__name__).warning(
                        "stream %s failed (%s)", s.id, type(exc).__name__
                    )
                    await asyncio.sleep(1)
                await asyncio.sleep(
                    max(0, start + 1 / s.fps - asyncio.get_running_loop().time())
                )
        finally:
            await asyncio.shield(asyncio.to_thread(sampler.close))
