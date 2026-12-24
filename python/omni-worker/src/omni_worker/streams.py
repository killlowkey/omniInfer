import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from threading import Lock

import cv2
import numpy as np

from .engines import Data, Registry, encode
from .schemas import Stream


class Sampler:
    def __init__(self, s: Stream):
        self.stream = s
        self.count = 0
        self.cap: cv2.VideoCapture | None = None
        self.prev: np.ndarray | None = None
        self.lock = Lock()
        self.closed = False

    def read(self) -> str | None:
        with self.lock:
            if self.closed:
                return None
            url = self.stream.url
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
            else:
                if self.cap is None:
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
                if not url.lower().startswith(("rtsp://", "rtmp://", "rtsps://")):
                    self.cap.set(
                        cv2.CAP_PROP_POS_MSEC, self.count * 1000 / self.stream.fps
                    )
                ok, frame = self.cap.read()
                if not ok:
                    self.cap.release()
                    self.cap = None
                    self.count = 0
                    raise OSError("no frame")
                h, w = frame.shape[:2]
                max_side = max(h, w)
                if max_side > 1280:
                    scale = 1280.0 / max_side
                    frame = cv2.resize(
                        frame,
                        (max(1, round(w * scale)), max(1, round(h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
            self.count += 1
            if self.stream.diff:
                gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
                previous, self.prev = self.prev, gray
                if (
                    previous is not None
                    and cv2.absdiff(gray, previous).mean() / 255 < self.stream.diff
                ):
                    return None
            return encode(frame)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            if self.cap is not None:
                self.cap.release()


class Streams:
    def __init__(
        self, registry: Registry, send: Callable[[str, Data], Awaitable[None]]
    ):
        self.registry = registry
        self.send = send
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.snapshots: dict[str, Data] = {}
        self.lock = asyncio.Lock()

    def snapshot(self, key: str) -> Data | None:
        return self.snapshots.get(key)

    async def stop(self, key: str) -> None:
        async with self.lock:
            await self._stop(key)

    async def _stop(self, key: str) -> None:
        self.snapshots.pop(key, None)
        if task := self.tasks.pop(key, None):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def start(self, s: Stream) -> None:
        async with self.lock:
            await self._stop(s.id)
            self.snapshots[s.id] = {
                "id": s.id,
                "running": True,
                "image": None,
                "detections": [],
                "score": 0.0,
                "frames_sampled": 0,
                "triggers": 0,
                "updated_at": time.time(),
                "error": None,
            }
            self.tasks[s.id] = asyncio.create_task(self.sample(s))

    async def sample(self, s: Stream) -> None:
        sampler = Sampler(s)
        next_event = 0.0
        frames_sampled = 0
        triggers = 0
        try:
            while True:
                start = time.monotonic()
                try:
                    image = await asyncio.to_thread(sampler.read)
                    if image:
                        frames_sampled += 1
                        result = await asyncio.to_thread(
                            self.registry.infer, s.algorithm, {"image": image}
                        )
                        if start >= next_event and result["score"] >= s.threshold:
                            await self.send(
                                "/internal/trigger",
                                {
                                    "stream_id": s.id,
                                    "pipeline_id": s.pipeline_id,
                                    "input": {**result, "image": image},
                                },
                            )
                            triggers += 1
                            next_event = time.monotonic() + s.cooldown
                        self.snapshots[s.id] = {
                            "id": s.id,
                            "running": True,
                            "image": image,
                            "detections": result.get("detections", []),
                            "score": result.get("score", 0.0),
                            "frames_sampled": frames_sampled,
                            "triggers": triggers,
                            "updated_at": time.time(),
                            "error": None,
                        }
                except Exception as exc:  # noqa: BLE001 - isolate upstream failures without leaking credentials
                    logging.getLogger(__name__).warning(
                        "stream sample failed (%s)", type(exc).__name__
                    )
                    prev = self.snapshots.get(s.id, {})
                    self.snapshots[s.id] = {
                        **prev,
                        "id": s.id,
                        "running": True,
                        "frames_sampled": frames_sampled,
                        "triggers": triggers,
                        "updated_at": time.time(),
                        "error": type(exc).__name__,
                    }
                    await asyncio.sleep(1)
                await asyncio.sleep(max(0, start + 1 / s.fps - time.monotonic()))
        finally:
            await asyncio.to_thread(sampler.close)
