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
                frame: np.ndarray = np.zeros((240, 320, 3), np.uint8)
                x = self.count * 33 % 230
                cv2.rectangle(frame, (x, 40), (x + 90, 200), (255, 255, 255), -1)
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
        self.lock = asyncio.Lock()

    async def stop(self, key: str) -> None:
        async with self.lock:
            await self._stop(key)

    async def _stop(self, key: str) -> None:
        if task := self.tasks.pop(key, None):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def start(self, s: Stream) -> None:
        async with self.lock:
            await self._stop(s.id)
            self.tasks[s.id] = asyncio.create_task(self.sample(s))

    async def sample(self, s: Stream) -> None:
        sampler = Sampler(s)
        next_event = 0.0
        try:
            while True:
                start = time.monotonic()
                try:
                    image = await asyncio.to_thread(sampler.read)
                    if image and start >= next_event:
                        result = await asyncio.to_thread(
                            self.registry.infer, s.algorithm, {"image": image}
                        )
                        if result["score"] >= s.threshold:
                            await self.send(
                                "/internal/trigger",
                                {
                                    "stream_id": s.id,
                                    "pipeline_id": s.pipeline_id,
                                    "input": {**result, "image": image},
                                },
                            )
                            next_event = time.monotonic() + s.cooldown
                except Exception as exc:  # noqa: BLE001 - isolate upstream failures without leaking credentials
                    logging.getLogger(__name__).warning(
                        "stream sample failed (%s)", type(exc).__name__
                    )
                    await asyncio.sleep(1)
                await asyncio.sleep(max(0, start + 1 / s.fps - time.monotonic()))
        finally:
            await asyncio.to_thread(sampler.close)
