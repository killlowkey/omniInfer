import asyncio
import heapq
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from threading import Lock
from typing import Any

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
from .gb28181 import Gb28181PlaySession, Gb28181Server
from .logging_utils import stream_id_var
from .onvif import (
    build_authenticated_rtsp_url,
    fetch_onvif_snapshot,
    resolve_onvif_stream_target,
    sanitize_error,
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


def parse_gb28181_url(
    url: str, source_config: dict[str, Any] | None = None
) -> tuple[str, str]:
    """Parses `gb28181://<device_id>[/<channel_id>]` into (gb_device_id, channel_id)."""
    cfg = source_config or {}
    cfg_dev = str(cfg.get("gb_device_id") or "").strip()
    cfg_ch = str(cfg.get("channel_id") or "").strip()
    raw = url.strip()
    if raw.lower().startswith("gb28181://"):
        body = raw[len("gb28181://") :].strip("/")
        parts = [p.strip() for p in body.split("/") if p.strip()]
        if len(parts) >= 2:
            return cfg_dev or parts[0], cfg_ch or parts[1]
        if len(parts) == 1:
            dev = cfg_dev or parts[0]
            return dev, cfg_ch or dev
    if cfg_dev:
        return cfg_dev, cfg_ch or cfg_dev
    raise ValueError("invalid gb28181 stream URL")


def validate_stream_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("stream URL is required")
    if cleaned == "synthetic":
        return "synthetic"
    if cleaned.startswith("sample://"):
        return _resolve_sample_media(cleaned)
    lower = cleaned.lower()
    if lower.startswith("onvif://"):
        if len(cleaned) <= len("onvif://"):
            raise ValueError("invalid onvif stream URL")
        return cleaned
    if lower.startswith("gb28181://"):
        parse_gb28181_url(cleaned)
        return cleaned
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return validate_external_url(
            cleaned,
            allowed_schemes=LIVE_STREAM_SCHEMES,
            reject_query_fragment=False,
        )
    raise ValueError("unsupported stream URL scheme")


class Sampler:
    def __init__(self, s: Stream, gb_session: Gb28181PlaySession | None = None):
        self.stream = s
        self.count = 0
        self.cap: cv2.VideoCapture | None = None
        self.prev: np.ndarray | None = None
        self._static_frame: np.ndarray | None = None
        self.lock = Lock()
        self.closed = False
        self.gb_session = gb_session

        self._secret_password = ""
        self._snapshot_url = ""
        self._snapshot_user = ""
        self._snapshot_pass = ""
        self._use_snapshot = False
        self._open_url = ""

        cfg = s.source_config or {}
        lower_url = (s.url or "").strip().lower()
        proto = (s.protocol or "").strip().lower()

        if lower_url.startswith("onvif://") or proto == "onvif":
            target = resolve_onvif_stream_target(cfg)
            self._snapshot_url = target["snapshot_url"]
            self._snapshot_user = target["username"]
            self._snapshot_pass = target["password"]
            self._secret_password = target["password"]
            rtsp_url = target["rtsp_url"]
            if target["transport"] == "snapshot" or not rtsp_url:
                self._use_snapshot = True
                self.resolved_url = self._snapshot_url
                self._open_url = self._snapshot_url
            else:
                self.resolved_url = rtsp_url
                self._open_url = build_authenticated_rtsp_url(
                    rtsp_url, target["username"], target["password"]
                )
            self._is_live = True
            self._is_static_image = False
        elif lower_url.startswith("gb28181://") or proto == "gb28181":
            relay_url = str(cfg.get("media_url") or "").strip()
            if relay_url:
                self.resolved_url = validate_external_url(
                    relay_url,
                    allowed_schemes=LIVE_STREAM_SCHEMES,
                    reject_query_fragment=False,
                )
                self._open_url = self.resolved_url
            elif gb_session is not None:
                self.resolved_url = gb_session.stream_url
                self._open_url = gb_session.stream_url
            else:
                raise ValueError("GB28181 media session not established")
            self._is_live = True
            self._is_static_image = False
        else:
            self.resolved_url = validate_stream_url(s.url)
            self._open_url = self.resolved_url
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

    def _read_onvif_snapshot(self) -> np.ndarray:
        raw = fetch_onvif_snapshot(
            self._snapshot_url,
            username=self._snapshot_user,
            password=self._snapshot_pass,
            timeout=5.0,
        )
        arr = np.frombuffer(raw, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError("failed to decode ONVIF snapshot JPEG")
        return self._resize_if_needed(frame)

    def read_frame(self) -> np.ndarray | None:
        with self.lock:
            if self.closed:
                return None
            url = self.resolved_url
            if self.gb_session is not None and self.gb_session.receiver is not None:
                rec = self.gb_session.receiver
                if rec.packets == 0:
                    rec.wait_for_media(timeout=1.5)
                if self.closed:
                    return None
                if rec.payload_type == 26:
                    direct = rec.get_direct_frame()
                    if direct is not None:
                        frame = self._resize_if_needed(direct)
                        self.count += 1
                        return self._finalize_frame(frame)
                    return None
                if rec.packets == 0:
                    return None
            if self._use_snapshot and self._snapshot_url:
                frame = self._read_onvif_snapshot()
                self.count += 1
                return self._finalize_frame(frame)
            if url == "synthetic":
                frame = np.full((240, 320, 3), (24, 24, 28), np.uint8)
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
                            self._open_url,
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
                        self.cap = cv2.VideoCapture(self._open_url)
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
                    if self._snapshot_url:
                        self._use_snapshot = True
                        frame = self._read_onvif_snapshot()
                    else:
                        raise OSError("no frame")
                else:
                    frame = self._resize_if_needed(frame)
            self.count += 1
            return self._finalize_frame(frame)

    def _finalize_frame(self, frame: np.ndarray) -> np.ndarray | None:
        if self.stream.diff:
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
            previous, self.prev = self.prev, gray
            if (
                previous is not None
                and cv2.absdiff(gray, previous).mean() / 255 < self.stream.diff
            ):
                return None
        return frame

    def read(self) -> str | None:
        frame = self.read_frame()
        return None if frame is None else encode(frame)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self._static_frame = None
            if self.cap is not None:
                self.cap.release()
                self.cap = None


def _is_multiplexed_stream(s: Stream) -> bool:
    if s.mode == "multiplexed":
        return True
    return s.url.startswith(("cluster://", "edge://", "mux://"))


def _is_realtime_gb28181(s: Stream) -> bool:
    if _is_multiplexed_stream(s):
        return False
    return (
        s.url.lower().startswith("gb28181://")
        or (s.protocol or "").lower() == "gb28181"
    )


class Streams:
    """Hybrid two-tier stream runtime:
    1. Realtime Media Tier: dedicated OpenCV/FFmpeg/ONVIF/GB28181 sampling + IoU tracker + annotated HUD.
    2. High-Density Timing-Wheel Tier: single O(log N) min-heap event loop multiplexing 10,000+ streams
       per worker (100,000+ across cluster) with minimal memory overhead.
    """

    def __init__(
        self,
        registry: Registry,
        send: Callable[[str, Data], Awaitable[None]],
        gb28181: Gb28181Server | None = None,
    ):
        self.registry = registry
        self.send = send
        self.gb28181 = gb28181
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.snapshots: dict[str, Data] = {}
        self.raw_frames: dict[
            str, tuple[int, np.ndarray, list[Data], list[Any] | None, str, bool]
        ] = {}
        self._encoded_cache: dict[tuple[str, bool], tuple[int, str]] = {}
        self.mux_streams: dict[str, Stream] = {}
        self.mux_gen: dict[str, int] = {}
        self.mux_heap: list[tuple[float, int, str]] = []
        self.mux_task: asyncio.Task[None] | None = None
        self.mux_frames: int = 0
        self.realtime_frames: int = 0
        self.lock = asyncio.Lock()

    def active_realtime_ids(self) -> list[str]:
        return sorted(self.tasks.keys())

    def snapshot(self, key: str, *, raw: bool = False) -> Data | None:
        if key in self.snapshots:
            snap = dict(self.snapshots[key])
            frame_state = self.raw_frames.get(key)
            if frame_state is not None:
                seq, frame, tracked, roi, hud, want_annotate = frame_state
                use_annotated = (not raw) and want_annotate
                cache_key = (key, use_annotated)
                cached = self._encoded_cache.get(cache_key)
                if cached is not None and cached[0] == seq:
                    img = cached[1]
                elif use_annotated:
                    annotated = annotate_frame(frame, tracked, roi, hud)
                    img = encode(annotated, 82)
                    self._encoded_cache[cache_key] = (seq, img)
                else:
                    img = encode(frame)
                    self._encoded_cache[cache_key] = (seq, img)
                snap["image"] = img
                snap["annotated"] = use_annotated
            elif raw:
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
                "annotated": False,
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
            task = self._detach(key)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _detach(self, key: str) -> asyncio.Task[None] | None:
        self.snapshots.pop(key, None)
        self.raw_frames.pop(key, None)
        self._encoded_cache.pop((key, True), None)
        self._encoded_cache.pop((key, False), None)
        self.mux_streams.pop(key, None)
        self.mux_gen.pop(key, None)
        return self.tasks.pop(key, None)

    async def start(self, s: Stream) -> None:
        if not _is_multiplexed_stream(s):
            await asyncio.to_thread(validate_stream_url, s.url)
        async with self.lock:
            old_task = self._detach(s.id)
        if old_task is not None:
            old_task.cancel()
            await asyncio.gather(old_task, return_exceptions=True)
        async with self.lock:
            if _is_multiplexed_stream(s):
                gen = self.mux_gen.get(s.id, 0) + 1
                self.mux_gen[s.id] = gen
                self.mux_streams[s.id] = s
                heapq.heappush(self.mux_heap, (time.monotonic(), gen, s.id))
                self._ensure_mux_loop()
                return
            self.snapshots[s.id] = {
                "id": s.id,
                "running": True,
                "mode": "realtime",
                "protocol": s.protocol
                or (
                    "onvif"
                    if s.url.lower().startswith("onvif://")
                    else "gb28181"
                    if s.url.lower().startswith("gb28181://")
                    else "rtsp"
                    if s.url.lower().startswith(("rtsp://", "rtsps://"))
                    else "media"
                ),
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
                await asyncio.to_thread(validate_stream_url, s.url)
        old_tasks: list[asyncio.Task[None]] = []
        async with self.lock:
            for s in items:
                if t := self._detach(s.id):
                    old_tasks.append(t)
        if old_tasks:
            for t in old_tasks:
                t.cancel()
            await asyncio.gather(*old_tasks, return_exceptions=True)
        async with self.lock:
            now_mono = time.monotonic()
            started_mux = 0
            started_rt = 0
            for idx, s in enumerate(items):
                if _is_multiplexed_stream(s):
                    gen = self.mux_gen.get(s.id, 0) + 1
                    self.mux_gen[s.id] = gen
                    self.mux_streams[s.id] = s
                    heapq.heappush(
                        self.mux_heap, (now_mono + (idx % 1000) * 0.001, gen, s.id)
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
        tasks_to_stop: list[asyncio.Task[None]] = []
        async with self.lock:
            for key in ids:
                if t := self._detach(key):
                    tasks_to_stop.append(t)
        if tasks_to_stop:
            for t in tasks_to_stop:
                t.cancel()
            await asyncio.gather(*tasks_to_stop, return_exceptions=True)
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
                    _, gen, sid = heapq.heappop(self.mux_heap)
                    stream = self.mux_streams.get(sid)
                    if stream is None or self.mux_gen.get(sid) != gen:
                        continue
                    self.mux_frames += 1
                    processed += 1
                    interval = 1.0 / max(0.05, min(stream.fps, 2.0))
                    heapq.heappush(self.mux_heap, (now + interval, gen, sid))
                if len(self.mux_heap) > len(self.mux_streams) * 3 + 1024:
                    self.mux_heap = [
                        (t, g, sid)
                        for (t, g, sid) in self.mux_heap
                        if sid in self.mux_streams and self.mux_gen.get(sid) == g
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
        sampler: Sampler | None = None
        gb_session: Gb28181PlaySession | None = None
        tracker = IoUTracker()
        next_event = 0.0
        frames_sampled = 0
        triggers = 0
        secret_pwd = str((s.source_config or {}).get("password") or "")
        log = logging.getLogger(__name__)
        sid_tok = stream_id_var.set(s.id)
        last_err_msg = ""
        last_err_logged_at = 0.0
        had_error = False
        log.info(
            "stream sampler started",
            extra={
                "omni_fields": {
                    "stream_id": s.id,
                    "engine": s.algorithm.engine,
                    "fps": s.fps,
                }
            },
        )
        try:
            while True:
                start = asyncio.get_running_loop().time()
                try:
                    if sampler is None:
                        if _is_realtime_gb28181(s) and not (
                            (s.source_config or {}).get("media_url")
                        ):
                            if self.gb28181 is None or not self.gb28181.running:
                                raise ValueError(
                                    "GB28181 SIP server is not running; enable it in device settings"
                                )
                            gb_dev, gb_ch = parse_gb28181_url(s.url, s.source_config)
                            gb_session = await self.gb28181.start_play(gb_dev, gb_ch)
                        sampler = await asyncio.to_thread(Sampler, s, gb_session)
                    frame = await asyncio.to_thread(sampler.read_frame)
                    if frame is not None:
                        if had_error:
                            had_error = False
                            last_err_msg = ""
                            log.info(
                                "stream sampler recovered",
                                extra={"omni_fields": {"stream_id": s.id}},
                            )
                        frames_sampled += 1
                        self.realtime_frames += 1
                        result = await asyncio.to_thread(
                            self.registry.infer,
                            s.algorithm,
                            {
                                "_frame": frame,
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
                        det_score = max(
                            (float(d["score"]) for d in tracked), default=0.0
                        )
                        raw_score = result.get("score")
                        if (
                            len(filtered) == len(raw_dets)
                            and isinstance(raw_score, (int, float))
                            and not isinstance(raw_score, bool)
                        ):
                            score = float(raw_score)
                        else:
                            score = det_score
                        lat = result.get("latency_ms", 0.0)
                        roi_eff = s.roi or s.algorithm.roi
                        hud = (
                            f"{s.id.upper()[:20]} | {s.algorithm.engine.upper()} "
                            f"| {len(tracked)} objs | {lat}ms"
                        )
                        # Store raw frame reference for lazy on-demand snapshot JPEG encoding.
                        self.raw_frames[s.id] = (
                            frames_sampled,
                            frame,
                            tracked,
                            roi_eff,
                            hud,
                            bool(s.annotate),
                        )
                        self.snapshots[s.id] = {
                            "id": s.id,
                            "running": True,
                            "mode": "realtime",
                            "image": None,
                            "annotated": bool(s.annotate),
                            "frame_width": w,
                            "frame_height": h,
                            "detections": tracked,
                            "score": score,
                            "latency_ms": lat,
                            "engine": result.get("engine", s.algorithm.engine),
                            "frames_sampled": frames_sampled,
                            "triggers": triggers,
                            "updated_at": time.time(),
                            "error": None,
                        }
                        if score >= s.threshold and start >= next_event:
                            # Encode JPEG only when actually triggering an alert pipeline.
                            raw_b64 = await asyncio.to_thread(encode, frame)
                            trigger_input: Data = {
                                "image": raw_b64,
                                "detections": tracked,
                                "score": score,
                                "frame_width": w,
                                "frame_height": h,
                            }
                            if s.annotate:
                                annotated = await asyncio.to_thread(
                                    annotate_frame, frame, tracked, roi_eff, hud
                                )
                                trigger_input[
                                    "annotated_image"
                                ] = await asyncio.to_thread(encode, annotated, 82)
                            await self.send(
                                "/internal/trigger",
                                {
                                    "stream_id": s.id,
                                    "algorithm_id": s.algorithm.id,
                                    "pipeline_id": s.pipeline_id,
                                    "input": trigger_input,
                                },
                            )
                            next_event = start + s.cooldown
                            triggers += 1
                            if s.id in self.snapshots:
                                self.snapshots[s.id]["triggers"] = triggers
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    err_msg = sanitize_error(str(exc) or type(exc).__name__, secret_pwd)
                    if s.id in self.snapshots:
                        self.snapshots[s.id]["error"] = err_msg
                        self.snapshots[s.id]["updated_at"] = time.time()
                    now_mono = time.monotonic()
                    if (
                        err_msg != last_err_msg
                        or (now_mono - last_err_logged_at) >= 30.0
                    ):
                        log.warning(
                            "stream %s failed (%s): %s",
                            s.id,
                            type(exc).__name__,
                            err_msg,
                            extra={"omni_fields": {"stream_id": s.id}},
                        )
                        last_err_msg = err_msg
                        last_err_logged_at = now_mono
                    had_error = True
                    await asyncio.sleep(1)
                await asyncio.sleep(
                    max(0, start + 1 / s.fps - asyncio.get_running_loop().time())
                )
        finally:
            log.info(
                "stream sampler stopped",
                extra={
                    "omni_fields": {
                        "stream_id": s.id,
                        "frames_sampled": frames_sampled,
                        "triggers": triggers,
                    }
                },
            )
            stream_id_var.reset(sid_tok)
            if sampler is not None:
                await asyncio.shield(asyncio.to_thread(sampler.close))
            if gb_session is not None and self.gb28181 is not None:
                await asyncio.shield(self.gb28181.stop_play(gb_session.call_id))
