import base64
import os
import runpy
from abc import ABC, abstractmethod
from importlib.metadata import entry_points
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np

from .schemas import AlgorithmSpec, Result

Data = dict[str, Any]


def decode(image: str) -> np.ndarray:
    raw = base64.b64decode(image.split(",")[-1], validate=True)
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("invalid JPEG")
    return frame


def encode(frame: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf).decode()


class InferenceEngine(ABC):
    def __init__(self, spec: AlgorithmSpec):
        self.spec = spec

    def close(self) -> None:
        pass

    @abstractmethod
    def infer(self, data: Data) -> Data: ...


class AlgorithmPlugin(InferenceEngine):
    name: str


class OnnxEngine(InferenceEngine):
    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        if not spec.path or spec.device not in (None, "", "cpu", "auto"):
            raise ValueError("CPU model path required")
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            spec.path, providers=["CPUExecutionProvider"]
        )

    def infer(self, data: Data) -> Data:
        frame = decode(data["image"])
        h, w = frame.shape[:2]
        meta = self.session.get_inputs()[0]
        _, _, ih, iw = meta.shape
        ih = ih if isinstance(ih, int) else h
        iw = iw if isinstance(iw, int) else w
        rgb = cv2.cvtColor(cv2.resize(frame, (iw, ih)), cv2.COLOR_BGR2RGB)
        batch = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
        rows = np.asarray(self.session.run(None, {meta.name: batch})[0])
        if rows.ndim == 3 and rows.shape[0] == 1:
            rows = rows[0]
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise ValueError("expected N x 6")
        labels = self.spec.labels or []
        detections: list[Data] = []
        for x, y, r, b, score, cls in rows:
            i = int(cls)
            detections.append(
                {
                    "label": labels[i] if 0 <= i < len(labels) else str(i),
                    "score": float(score),
                    "box": [x * w / iw, y * h / ih, r * w / iw, b * h / ih],
                }
            )
        return {
            "detections": detections,
            "score": max((d["score"] for d in detections), default=0),
        }


class YoloEngine(InferenceEngine):
    def __init__(self, spec: AlgorithmSpec):
        from ultralytics import YOLO

        super().__init__(spec)
        if not spec.path or not Path(spec.path).is_file():
            raise ValueError("local model required")
        self.model = YOLO(spec.path, task="detect")
        self.lock = RLock()

    def infer(self, data: Data) -> Data:
        with self.lock:
            res = self.model.predict(
                decode(data["image"]),
                device=self.spec.device if self.spec.device != "auto" else None,
                conf=self.spec.threshold if self.spec.threshold is not None else 0.25,
                verbose=False,
            )[0]
            detections = [
                {"label": res.names[int(row[5])], "score": row[4], "box": row[:4]}
                for row in res.boxes.data.tolist()
            ]
        return {
            "detections": detections,
            "score": max((d["score"] for d in detections), default=0),
        }


class HttpEngine(InferenceEngine):
    def infer(self, data: Data) -> Data:
        url = self.spec.url or ""
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("https", "http")
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("invalid algorithm URL")
        headers = {}
        if key := getattr(self.spec, "key_env", None):
            headers["Authorization"] = "Bearer " + os.environ[key]
        response = httpx.post(url, json=data, headers=headers, timeout=20)
        return response.raise_for_status().json()


class MockEngine(InferenceEngine):
    def infer(self, data: Data) -> Data:
        h, w = decode(data["image"]).shape[:2] if data.get("image") else (240, 320)
        return {
            "score": 0.95,
            "detections": [
                {
                    "label": (self.spec.labels or ["person"])[0],
                    "score": 0.95,
                    "box": [w // 4, h // 4, w * 3 // 4, h * 3 // 4],
                }
            ],
        }


class Registry:
    def __init__(self):
        self.lock = RLock()
        self.engines: dict[str, type[InferenceEngine]] = {
            "onnx": OnnxEngine,
            "ultralytics": YoloEngine,
            "http": HttpEngine,
            "mock": MockEngine,
        }
        for ep in entry_points(group="omni_worker.engines"):
            self.engines[ep.name] = ep.load()
        self.cache: dict[str, InferenceEngine] = {}
        self.plugins: dict[str, type[AlgorithmPlugin]] = {}
        self.reload()

    def reload(self) -> list[str]:
        folder = Path(os.getenv("OMNI_PLUGIN_DIR", "plugins/algorithms"))
        plugins = {}
        for path in sorted(folder.glob("*.py")):
            if path.name.startswith("_"):
                continue
            scope = runpy.run_path(str(path))
            plugin = scope["Plugin"]
            if not issubclass(plugin, AlgorithmPlugin) or plugin.name in plugins:
                raise ValueError("invalid plugin")
            plugins[plugin.name] = plugin
        with self.lock:
            self.plugins = plugins
            for key, engine in list(self.cache.items()):
                if isinstance(engine, AlgorithmPlugin):
                    self.unload(key)
        return sorted(plugins)

    def load(self, spec: AlgorithmSpec) -> InferenceEngine:
        with self.lock:
            cached = self.cache.get(spec.id)
            if cached and cached.spec == spec:
                return cached
            factory = (
                self.plugins[spec.plugin or spec.id]
                if spec.engine == "plugin"
                else self.engines[spec.engine]
            )
            engine = factory(spec)
            self.unload(spec.id)
            self.cache[spec.id] = engine
            return engine

    def unload(self, key: str) -> None:
        with self.lock:
            if old := self.cache.pop(key, None):
                old.close()

    def infer(self, spec: AlgorithmSpec, data: Data) -> Data:
        result = Result.model_validate(self.load(spec).infer(data))
        if spec.threshold is not None:
            result.detections = [
                d for d in result.detections if d.score >= spec.threshold
            ]
            if result.score < spec.threshold:
                result.score = 0
        return result.model_dump(mode="json")
