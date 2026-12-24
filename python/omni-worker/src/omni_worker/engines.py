import ast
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


def weights_dir() -> Path:
    folder = Path(os.getenv("OMNI_WEIGHTS_DIR", "weights"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def resolve_weight_path(path_str: str | None) -> Path:
    if not path_str or not path_str.strip():
        raise ValueError("model weight path required")
    candidate = Path(path_str.strip())
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        in_weights = weights_dir() / candidate
        if in_weights.is_file():
            return in_weights
        if candidate.parts and candidate.parts[0] == "weights":
            stripped = weights_dir() / Path(*candidate.parts[1:])
            if stripped.is_file():
                return stripped
    raise ValueError(f"weight file not found: {path_str}")


def _parse_embedded_names(raw: str | None) -> dict[int, str]:
    if not raw:
        return {}
    try:
        parsed = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        return {}
    if isinstance(parsed, dict):
        return {int(k): str(v) for k, v in parsed.items()}
    if isinstance(parsed, list):
        return {i: str(v) for i, v in enumerate(parsed)}
    return {}


def _letterbox(
    frame: np.ndarray, target_w: int, target_h: int
) -> tuple[np.ndarray, float, int, int]:
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = (
        cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w, new_h) != (w, h)
        else frame
    )
    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0
    top = round(pad_h - 0.1)
    bottom = target_h - new_h - top
    left = round(pad_w - 0.1)
    right = target_w - new_w - left
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, left, top


def _nms_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    conf_thres: float,
    iou_thres: float = 0.45,
    max_det: int = 100,
) -> list[tuple[float, float, float, float, float, int]]:
    if len(boxes) == 0:
        return []
    # Offset boxes by class id so NMS operates per class without cross-class suppression.
    max_wh = 7680.0
    offsets = class_ids.astype(np.float32) * max_wh
    xywh = np.column_stack(
        [
            boxes[:, 0] + offsets,
            boxes[:, 1] + offsets,
            np.maximum(0.0, boxes[:, 2] - boxes[:, 0]),
            np.maximum(0.0, boxes[:, 3] - boxes[:, 1]),
        ]
    )
    indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf_thres, iou_thres)
    if len(indices) == 0:
        return []
    flat = np.asarray(indices).reshape(-1)
    ordered = flat[np.argsort(-scores[flat])][:max_det]
    return [
        (
            float(boxes[i, 0]),
            float(boxes[i, 1]),
            float(boxes[i, 2]),
            float(boxes[i, 3]),
            float(scores[i]),
            int(class_ids[i]),
        )
        for i in ordered
    ]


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
        model_path = resolve_weight_path(spec.path)
        import onnxruntime as ort

        available = ort.get_available_providers()
        device = (spec.device or "auto").lower()
        if device == "cuda":
            if "CUDAExecutionProvider" not in available:
                raise ValueError("CUDAExecutionProvider unavailable on this worker")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device in ("", "cpu", "auto"):
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device == "auto" and "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )
        else:
            raise ValueError(f"unsupported device: {spec.device}")

        self.session = ort.InferenceSession(str(model_path), providers=providers)
        meta_map = self.session.get_modelmeta().custom_metadata_map
        self.embedded_names = _parse_embedded_names(meta_map.get("names"))
        self.lock = RLock()

    def _label(self, class_id: int) -> str:
        if self.spec.labels and 0 <= class_id < len(self.spec.labels):
            return self.spec.labels[class_id]
        if class_id in self.embedded_names:
            return self.embedded_names[class_id]
        return str(class_id)

    def _decode_outputs(
        self, raw: np.ndarray, conf_thres: float
    ) -> list[tuple[float, float, float, float, float, int]]:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"unsupported ONNX output shape: {tuple(raw.shape)}")

        rows, cols = arr.shape
        # Format 1: End-to-end NMS output [N, 6] -> [x1, y1, x2, y2, score, cls]
        if cols == 6 and rows != 84 and rows != 85:
            out: list[tuple[float, float, float, float, float, int]] = []
            for x1, y1, x2, y2, score, cls in arr:
                if float(score) >= conf_thres:
                    out.append(
                        (
                            float(x1),
                            float(y1),
                            float(x2),
                            float(y2),
                            float(score),
                            int(cls),
                        )
                    )
            out.sort(key=lambda item: item[4], reverse=True)
            return out

        # Format 2: YOLOv8 / YOLO11 [4 + C, N] where rows < cols (e.g. 84 x 8400)
        if rows >= 5 and rows < cols:
            preds = arr.T
            class_scores = preds[:, 4:]
            class_ids = np.argmax(class_scores, axis=1)
            scores = class_scores[np.arange(preds.shape[0]), class_ids]
            mask = scores >= conf_thres
            if not np.any(mask):
                return []
            xywh = preds[mask, :4]
            scores = scores[mask]
            class_ids = class_ids[mask]
            boxes = np.column_stack(
                [
                    xywh[:, 0] - xywh[:, 2] * 0.5,
                    xywh[:, 1] - xywh[:, 3] * 0.5,
                    xywh[:, 0] + xywh[:, 2] * 0.5,
                    xywh[:, 1] + xywh[:, 3] * 0.5,
                ]
            )
            return _nms_xyxy(boxes, scores, class_ids, conf_thres)

        # Format 3: YOLOv5 / YOLOX [N, 5 + C] (cx, cy, w, h, obj, cls...)
        if cols > 6:
            obj = arr[:, 4:5]
            class_scores = arr[:, 5:] * obj
            class_ids = np.argmax(class_scores, axis=1)
            scores = class_scores[np.arange(rows), class_ids]
            mask = scores >= conf_thres
            if not np.any(mask):
                return []
            xywh = arr[mask, :4]
            scores = scores[mask]
            class_ids = class_ids[mask]
            boxes = np.column_stack(
                [
                    xywh[:, 0] - xywh[:, 2] * 0.5,
                    xywh[:, 1] - xywh[:, 3] * 0.5,
                    xywh[:, 0] + xywh[:, 2] * 0.5,
                    xywh[:, 1] + xywh[:, 3] * 0.5,
                ]
            )
            return _nms_xyxy(boxes, scores, class_ids, conf_thres)

        raise ValueError(f"unsupported ONNX detection shape: {tuple(arr.shape)}")

    def infer(self, data: Data) -> Data:
        frame = decode(data["image"])
        h, w = frame.shape[:2]
        meta = self.session.get_inputs()[0]
        _, _, ih, iw = meta.shape
        ih = ih if isinstance(ih, int) and ih > 0 else 640
        iw = iw if isinstance(iw, int) and iw > 0 else 640

        padded, scale, pad_x, pad_y = _letterbox(frame, iw, ih)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        batch = (
            np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        )

        with self.lock:
            raw_out = self.session.run(None, {meta.name: batch})[0]

        conf_thres = self.spec.threshold if self.spec.threshold is not None else 0.25
        decoded = self._decode_outputs(np.asarray(raw_out), conf_thres)

        detections: list[Data] = []
        for x1, y1, x2, y2, score, cls_id in decoded:
            ox1 = float(np.clip((x1 - pad_x) / scale, 0.0, float(w)))
            oy1 = float(np.clip((y1 - pad_y) / scale, 0.0, float(h)))
            ox2 = float(np.clip((x2 - pad_x) / scale, 0.0, float(w)))
            oy2 = float(np.clip((y2 - pad_y) / scale, 0.0, float(h)))
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            detections.append(
                {
                    "label": self._label(cls_id),
                    "score": float(score),
                    "box": [ox1, oy1, ox2, oy2],
                }
            )
        return {
            "detections": detections,
            "score": max((d["score"] for d in detections), default=0.0),
        }


class YoloEngine(InferenceEngine):
    def __init__(self, spec: AlgorithmSpec):
        from ultralytics import YOLO

        super().__init__(spec)
        model_path = resolve_weight_path(spec.path)
        self.model = YOLO(str(model_path), task="detect")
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
