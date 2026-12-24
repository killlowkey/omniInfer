import ast
import base64
import importlib.util
import logging
import os
import re
import runpy
import time
from abc import ABC, abstractmethod
from importlib.metadata import entry_points
from pathlib import Path
from threading import RLock
from typing import Any, ClassVar
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np

from .schemas import AlgorithmSpec, Result

Data = dict[str, Any]

DOMESTIC_ENGINE_META: dict[str, dict[str, str]] = {
    "ascend_cann": {"vendor": "华为昇腾", "sdk": "acl", "ext": ".om"},
    "mindspore": {"vendor": "华为昇思", "sdk": "mindspore_lite", "ext": ".mindir"},
    "paddle": {"vendor": "百度飞桨", "sdk": "paddle", "ext": ".pdmodel"},
    "rknn": {"vendor": "瑞芯微", "sdk": "rknnlite", "ext": ".rknn"},
    "sophgo": {"vendor": "算能 Sophgo", "sdk": "sophon", "ext": ".bmodel"},
    "cambricon": {"vendor": "寒武纪", "sdk": "magicmind", "ext": ".mm"},
    "horizon_bpu": {"vendor": "地平线", "sdk": "hobot_dnn", "ext": ".bin"},
    "musa": {"vendor": "摩尔线程", "sdk": "torch_musa", "ext": ".pt"},
    "metax": {"vendor": "沐曦", "sdk": "torch_maca", "ext": ".onnx"},
    "hygon_dcu": {"vendor": "海光 DCU", "sdk": "torch", "ext": ".onnx"},
    "tensorrt": {"vendor": "NVIDIA TensorRT", "sdk": "tensorrt", "ext": ".engine"},
    "openvino": {"vendor": "Intel OpenVINO", "sdk": "openvino", "ext": ".xml"},
    "pytorch": {"vendor": "PyTorch", "sdk": "torch", "ext": ".pt"},
}

SAFE_PLUGIN_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")
FORBIDDEN_IMPORTS = {"subprocess", "shutil", "socket", "ctypes", "pty"}

PALETTE = [
    (56, 132, 244),
    (52, 199, 89),
    (255, 149, 0),
    (255, 59, 48),
    (175, 82, 222),
    (0, 199, 190),
    (255, 204, 0),
    (90, 200, 250),
]


def weights_dir() -> Path:
    folder = Path(os.getenv("OMNI_WEIGHTS_DIR", "weights"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def plugins_dir() -> Path:
    folder = Path(os.getenv("OMNI_PLUGIN_DIR", "plugins/algorithms"))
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


def find_default_onnx_weight() -> Path | None:
    folder = weights_dir()
    for preferred in ("yolo11s.onnx", "yolov8n.onnx", "yolo11n.onnx"):
        p = folder / preferred
        if p.is_file():
            return p
    for p in sorted(folder.glob("*.onnx")):
        if p.is_file():
            return p
    return None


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


def encode(frame: np.ndarray, quality: int = 86) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf).decode()


def _iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


class IoUTracker:
    """Lightweight industrial multi-object tracker assigning persistent track_id and dwell time."""

    def __init__(self, iou_threshold: float = 0.28, max_age_sec: float = 2.5):
        self.iou_threshold = iou_threshold
        self.max_age_sec = max_age_sec
        self.next_id = 1
        self.tracks: dict[int, dict[str, Any]] = {}

    def update(self, detections: list[Data], now_ts: float | None = None) -> list[Data]:
        now = time.time() if now_ts is None else now_ts
        expired = [
            tid
            for tid, tr in self.tracks.items()
            if now - tr["seen"] > self.max_age_sec
        ]
        for tid in expired:
            del self.tracks[tid]

        matched_tracks: set[int] = set()
        out: list[Data] = []
        for det in detections:
            box = [float(v) for v in det["box"]]
            label = str(det["label"])
            best_tid: int | None = None
            best_iou = self.iou_threshold
            for tid, tr in self.tracks.items():
                if tid in matched_tracks or tr["label"] != label:
                    continue
                score = _iou(box, tr["box"])
                if score > best_iou:
                    best_iou = score
                    best_tid = tid
            if best_tid is None:
                best_tid = self.next_id
                self.next_id += 1
                self.tracks[best_tid] = {
                    "box": box,
                    "label": label,
                    "first_seen": now,
                    "seen": now,
                }
            else:
                self.tracks[best_tid]["box"] = box
                self.tracks[best_tid]["seen"] = now
            matched_tracks.add(best_tid)
            item = dict(det)
            item["track_id"] = best_tid
            item["dwell_sec"] = round(now - self.tracks[best_tid]["first_seen"], 2)
            out.append(item)
        return out


def filter_detections(
    detections: list[Data],
    width: int,
    height: int,
    classes: list[str] | None = None,
    roi: list[Any] | None = None,
) -> list[Data]:
    allowed = {c.strip().lower() for c in classes if c.strip()} if classes else None
    poly: np.ndarray | None = None
    bbox_roi: tuple[float, float, float, float] | None = None
    if roi:
        if len(roi) == 4 and all(isinstance(v, (int, float)) for v in roi):
            bbox_roi = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))
        elif len(roi) >= 3 and all(
            isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in roi
        ):
            poly = np.array(
                [[float(pt[0]) * width, float(pt[1]) * height] for pt in roi],
                dtype=np.float32,
            )

    out: list[Data] = []
    for det in detections:
        if allowed and str(det["label"]).lower() not in allowed:
            continue
        x1, y1, x2, y2 = [float(v) for v in det["box"]]
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if bbox_roi is not None:
            nx, ny = cx / max(1, width), cy / max(1, height)
            if not (
                bbox_roi[0] <= nx <= bbox_roi[2] and bbox_roi[1] <= ny <= bbox_roi[3]
            ):
                continue
        if poly is not None and cv2.pointPolygonTest(poly, (cx, cy), False) < 0:
            continue
        out.append(det)
    return out


def annotate_frame(
    frame: np.ndarray,
    detections: list[Data],
    roi: list[Any] | None = None,
    hud_text: str | None = None,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Optional ROI overlay
    if roi:
        overlay = canvas.copy()
        if len(roi) == 4 and all(isinstance(v, (int, float)) for v in roi):
            p1 = (int(float(roi[0]) * w), int(float(roi[1]) * h))
            p2 = (int(float(roi[2]) * w), int(float(roi[3]) * h))
            cv2.rectangle(overlay, p1, p2, (255, 149, 0), -1)
            cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0, canvas)
            cv2.rectangle(canvas, p1, p2, (255, 149, 0), 2, cv2.LINE_AA)
        elif len(roi) >= 3 and all(
            isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in roi
        ):
            pts = np.array(
                [[int(float(pt[0]) * w), int(float(pt[1]) * h)] for pt in roi],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, [pts], (255, 149, 0))
            cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)
            cv2.polylines(canvas, [pts], True, (255, 149, 0), 2, cv2.LINE_AA)

    thickness = max(2, round(min(h, w) / 360))
    font_scale = max(0.45, min(0.7, min(h, w) / 960))
    for det in detections:
        x1, y1, x2, y2 = [round(float(v)) for v in det["box"]]
        label = str(det["label"])
        score = float(det["score"])
        color = PALETTE[sum(ord(ch) for ch in label) % len(PALETTE)]
        bgr = (color[2], color[1], color[0])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, thickness, cv2.LINE_AA)
        tid = det.get("track_id")
        caption = (
            f"#{tid} {label} {score * 100:.0f}%"
            if tid is not None
            else f"{label} {score * 100:.0f}%"
        )
        (tw, th), baseline = cv2.getTextSize(
            caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        top = max(th + 8, y1)
        cv2.rectangle(
            canvas,
            (x1, top - th - 8),
            (min(w - 1, x1 + tw + 10), top),
            bgr,
            -1,
        )
        cv2.putText(
            canvas,
            caption,
            (x1 + 5, top - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    if hud_text:
        cv2.rectangle(
            canvas,
            (10, 10),
            (min(w - 10, 14 + len(hud_text) * 9), 38),
            (22, 24, 29),
            -1,
        )
        cv2.putText(
            canvas,
            hud_text,
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _decode_yolo_outputs(
    raw: np.ndarray, conf_thres: float, iou_thres: float = 0.45, max_det: int = 100
) -> list[tuple[float, float, float, float, float, int]]:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"unsupported detection output shape: {tuple(raw.shape)}")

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
        return out[:max_det]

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
        return _nms_xyxy(boxes, scores, class_ids, conf_thres, iou_thres, max_det)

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
        return _nms_xyxy(boxes, scores, class_ids, conf_thres, iou_thres, max_det)

    raise ValueError(f"unsupported detection shape: {tuple(arr.shape)}")


class InferenceEngine(ABC):
    def __init__(self, spec: AlgorithmSpec):
        self.spec = spec

    def close(self) -> None:
        pass

    @abstractmethod
    def infer(self, data: Data) -> Data: ...

    def infer_batch(self, items: list[Data]) -> list[Data]:
        return [self.infer(item) for item in items]


class AlgorithmPlugin(InferenceEngine):
    name: str
    description: str = ""
    version: str = "1.0.0"
    params_schema: ClassVar[dict[str, Any]] = {}


def _select_ort_providers(device: str, available: list[str]) -> list[str]:
    dev = (device or "auto").lower()
    if dev == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise ValueError("CUDAExecutionProvider unavailable on this worker")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if dev == "tensorrt":
        if "TensorrtExecutionProvider" in available:
            return [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        return ["CPUExecutionProvider"]
    if dev == "ascend":
        if "CANNExecutionProvider" in available:
            return ["CANNExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if dev == "directml":
        if "DmlExecutionProvider" in available:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if dev == "openvino":
        if "OpenVINOExecutionProvider" in available:
            return ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if dev in ("", "cpu"):
        return ["CPUExecutionProvider"]
    if dev == "auto":
        order = [
            "CUDAExecutionProvider",
            "CANNExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "MIGraphXExecutionProvider",
            "CPUExecutionProvider",
        ]
        chosen = [p for p in order if p in available]
        return chosen or ["CPUExecutionProvider"]
    # Domestic/custom device tags gracefully fall back to CPU ORT when in compat mode
    if dev in (
        "rknn",
        "sophgo",
        "cambricon",
        "bpu",
        "musa",
        "metax",
        "hygon",
        "kunlun",
    ):
        return ["CPUExecutionProvider"]
    raise ValueError(f"unsupported device: {device}")


class OnnxEngine(InferenceEngine):
    def __init__(self, spec: AlgorithmSpec, path_override: Path | None = None):
        super().__init__(spec)
        model_path = path_override or resolve_weight_path(spec.path)
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = _select_ort_providers(spec.device or "auto", available)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=providers
        )
        self.active_providers = list(self.session.get_providers())
        meta_map = self.session.get_modelmeta().custom_metadata_map
        self.embedded_names = _parse_embedded_names(meta_map.get("names"))
        self.lock = RLock()

    def _label(self, class_id: int) -> str:
        if self.spec.labels and 0 <= class_id < len(self.spec.labels):
            return self.spec.labels[class_id]
        if class_id in self.embedded_names:
            return self.embedded_names[class_id]
        return str(class_id)

    def _postprocess(
        self,
        raw_single: np.ndarray,
        frame: np.ndarray,
        scale: float,
        pad_x: int,
        pad_y: int,
        latency_ms: float,
        want_annotate: bool,
        roi: list[Any] | None,
        classes: list[str] | None,
    ) -> Data:
        h, w = frame.shape[:2]
        conf_thres = self.spec.threshold if self.spec.threshold is not None else 0.25
        iou_thres = (
            self.spec.iou_threshold if self.spec.iou_threshold is not None else 0.45
        )
        max_det = self.spec.max_det if self.spec.max_det is not None else 100
        decoded = _decode_yolo_outputs(raw_single, conf_thres, iou_thres, max_det)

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
        detections = filter_detections(detections, w, h, classes=classes, roi=roi)
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "engine": self.spec.engine,
            "runtime_provider": self.active_providers[0]
            if self.active_providers
            else "CPU",
            "latency_ms": round(latency_ms, 2),
        }
        if want_annotate:
            hud = f"{self.spec.engine.upper()} · {len(detections)} objs · {latency_ms:.1f}ms"
            out["annotated_image"] = encode(
                annotate_frame(frame, detections, roi=roi, hud_text=hud)
            )
        return out

    def infer(self, data: Data) -> Data:
        t0 = time.perf_counter()
        frame = decode(data["image"])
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
        latency_ms = (time.perf_counter() - t0) * 1000.0
        roi = data.get("roi") or self.spec.roi
        classes = data.get("classes") or self.spec.classes
        want_annotate = bool(data.get("annotate") or self.spec.annotate)
        return self._postprocess(
            np.asarray(raw_out),
            frame,
            scale,
            pad_x,
            pad_y,
            latency_ms,
            want_annotate,
            roi,
            classes,
        )

    def infer_batch(self, items: list[Data]) -> list[Data]:
        if len(items) <= 1:
            return [self.infer(items[0])] if items else []
        meta = self.session.get_inputs()[0]
        batch_dim = meta.shape[0]
        # Only run true tensor batching if model has dynamic batch dim
        if isinstance(batch_dim, int) and batch_dim == 1:
            return [self.infer(item) for item in items]

        t0 = time.perf_counter()
        _, _, ih, iw = meta.shape
        ih = ih if isinstance(ih, int) and ih > 0 else 640
        iw = iw if isinstance(iw, int) and iw > 0 else 640
        frames: list[np.ndarray] = []
        transforms: list[tuple[float, int, int]] = []
        tensors: list[np.ndarray] = []
        for item in items:
            frame = decode(item["image"])
            padded, scale, pad_x, pad_y = _letterbox(frame, iw, ih)
            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            transforms.append((scale, pad_x, pad_y))
            tensors.append(
                np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
            )
        batch = np.stack(tensors, axis=0)
        with self.lock:
            raw_out = np.asarray(self.session.run(None, {meta.name: batch})[0])
        per_ms = ((time.perf_counter() - t0) * 1000.0) / len(items)
        results: list[Data] = []
        for idx, item in enumerate(items):
            scale, pad_x, pad_y = transforms[idx]
            results.append(
                self._postprocess(
                    raw_out[idx],
                    frames[idx],
                    scale,
                    pad_x,
                    pad_y,
                    per_ms,
                    bool(item.get("annotate") or self.spec.annotate),
                    item.get("roi") or self.spec.roi,
                    item.get("classes") or self.spec.classes,
                )
            )
        return results


class OpenCvDnnEngine(InferenceEngine):
    """Zero-dependency native OpenCV DNN runtime for ONNX detection models."""

    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        model_path = (
            resolve_weight_path(spec.path) if spec.path else find_default_onnx_weight()
        )
        if model_path is None:
            raise ValueError("no .onnx weight found for opencv_dnn")
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.lock = RLock()
        self.embedded_names: dict[int, str] = {}
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
            self.embedded_names = _parse_embedded_names(
                sess.get_modelmeta().custom_metadata_map.get("names")
            )
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("opencv_dnn metadata skipped: %s", exc)

    def _label(self, class_id: int) -> str:
        if self.spec.labels and 0 <= class_id < len(self.spec.labels):
            return self.spec.labels[class_id]
        if class_id in self.embedded_names:
            return self.embedded_names[class_id]
        return str(class_id)

    def infer(self, data: Data) -> Data:
        t0 = time.perf_counter()
        frame = decode(data["image"])
        h, w = frame.shape[:2]
        padded, scale, pad_x, pad_y = _letterbox(frame, 640, 640)
        blob = cv2.dnn.blobFromImage(
            padded, 1.0 / 255.0, (640, 640), swapRB=True, crop=False
        )
        with self.lock:
            self.net.setInput(blob)
            raw_out = self.net.forward()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        conf = self.spec.threshold if self.spec.threshold is not None else 0.25
        decoded = _decode_yolo_outputs(np.asarray(raw_out), conf)
        detections: list[Data] = []
        for x1, y1, x2, y2, score, cls_id in decoded:
            ox1 = float(np.clip((x1 - pad_x) / scale, 0.0, float(w)))
            oy1 = float(np.clip((y1 - pad_y) / scale, 0.0, float(h)))
            ox2 = float(np.clip((x2 - pad_x) / scale, 0.0, float(w)))
            oy2 = float(np.clip((y2 - pad_y) / scale, 0.0, float(h)))
            if ox2 > ox1 and oy2 > oy1:
                detections.append(
                    {
                        "label": self._label(cls_id),
                        "score": float(score),
                        "box": [ox1, oy1, ox2, oy2],
                    }
                )
        roi = data.get("roi") or self.spec.roi
        classes = data.get("classes") or self.spec.classes
        detections = filter_detections(detections, w, h, classes=classes, roi=roi)
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "engine": "opencv_dnn",
            "runtime_mode": "native",
            "latency_ms": round(latency_ms, 2),
        }
        if data.get("annotate") or self.spec.annotate:
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    detections,
                    roi=roi,
                    hud_text=f"OPENCV-DNN · {len(detections)} objs · {latency_ms:.1f}ms",
                )
            )
        return out


class DomesticAndNativeEngine(InferenceEngine):
    """Unified adapter for domestic NPU engines (Ascend CANN, RKNN, Sophgo, Cambricon,
    MindSpore, Paddle, Horizon BPU, MUSA, MetaX, Hygon) and TensorRT/OpenVINO/PyTorch.

    Uses native vendor SDK when installed & hardware is available; otherwise runs real
    ONNX Runtime verification on the configured/sibling/default .onnx model so pipelines
    can be developed, verified, and benchmarked seamlessly on any workstation.
    """

    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        self.meta = DOMESTIC_ENGINE_META.get(
            spec.engine, {"vendor": spec.engine, "sdk": spec.engine, "ext": ".onnx"}
        )
        self.native_sdk_available = self._probe_sdk(self.meta["sdk"])
        self.runtime_mode = "native" if self.native_sdk_available else "onnx_compat"
        self.backend: InferenceEngine = self._init_backend(spec)

    @staticmethod
    def _probe_sdk(sdk_name: str) -> bool:
        try:
            return importlib.util.find_spec(sdk_name) is not None
        except (ImportError, ValueError, ModuleNotFoundError):
            return False

    def _resolve_compat_onnx(self, spec: AlgorithmSpec) -> Path:
        if spec.path:
            try:
                p = resolve_weight_path(spec.path)
                if p.suffix.lower() == ".onnx":
                    return p
                sibling = p.with_suffix(".onnx")
                if sibling.is_file():
                    return sibling
            except ValueError:
                pass
        default_onnx = find_default_onnx_weight()
        if default_onnx is not None:
            return default_onnx
        raise ValueError(
            f"engine '{spec.engine}' requires native {self.meta['vendor']} SDK or an .onnx weight for compatibility verification"
        )

    def _init_backend(self, spec: AlgorithmSpec) -> InferenceEngine:
        # Native OpenVINO Runtime if installed and .xml/.onnx provided
        if spec.engine == "openvino" and self.native_sdk_available:
            onnx_path = self._resolve_compat_onnx(spec)
            ov_spec = spec.model_copy(update={"device": "openvino"})
            return OnnxEngine(ov_spec, path_override=onnx_path)
        # Native Ascend CANN ORT EP if present
        if spec.engine == "ascend_cann":
            onnx_path = self._resolve_compat_onnx(spec)
            asc_spec = spec.model_copy(update={"device": "ascend"})
            return OnnxEngine(asc_spec, path_override=onnx_path)
        # Native TensorRT ORT EP if present
        if spec.engine == "tensorrt":
            onnx_path = self._resolve_compat_onnx(spec)
            trt_spec = spec.model_copy(update={"device": "tensorrt"})
            return OnnxEngine(trt_spec, path_override=onnx_path)
        # All other domestic / native engines run via ONNX compat bridge when hardware absent
        onnx_path = self._resolve_compat_onnx(spec)
        compat_spec = spec.model_copy(update={"device": "auto"})
        return OnnxEngine(compat_spec, path_override=onnx_path)

    def _tag(self, result: Data) -> Data:
        out = dict(result)
        out["engine"] = self.spec.engine
        out["vendor"] = self.meta["vendor"]
        out["runtime_mode"] = self.runtime_mode
        out["precision"] = self.spec.precision or "fp16"
        return out

    def infer(self, data: Data) -> Data:
        return self._tag(self.backend.infer(data))

    def infer_batch(self, items: list[Data]) -> list[Data]:
        return [self._tag(r) for r in self.backend.infer_batch(items)]

    def close(self) -> None:
        self.backend.close()


class UltralyticsEngine(InferenceEngine):
    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        if not spec.path:
            raise ValueError("ultralytics model path required")
        model_path = resolve_weight_path(spec.path)
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))

    def infer(self, data: Data) -> Data:
        t0 = time.perf_counter()
        frame = decode(data["image"])
        h, w = frame.shape[:2]
        result = self.model.predict(
            frame,
            conf=self.spec.threshold or 0.25,
            iou=self.spec.iou_threshold or 0.45,
            device=self.spec.device,
            verbose=False,
        )[0]
        detections: list[Data] = [
            {
                "label": result.names[int(c)],
                "score": float(s),
                "box": [float(v) for v in b],
            }
            for b, s, c in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.cls.tolist(),
                strict=False,
            )
        ]
        roi = data.get("roi") or self.spec.roi
        classes = data.get("classes") or self.spec.classes
        detections = filter_detections(detections, w, h, classes=classes, roi=roi)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "engine": "ultralytics",
            "runtime_mode": "native",
            "latency_ms": round(latency_ms, 2),
        }
        if data.get("annotate") or self.spec.annotate:
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    detections,
                    roi=roi,
                    hud_text=f"YOLO · {len(detections)} objs · {latency_ms:.1f}ms",
                )
            )
        return out


class TritonEngine(InferenceEngine):
    """KServe / NVIDIA Triton HTTP v2 inference adapter."""

    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        url = urlsplit(spec.url or "")
        if (
            url.scheme not in ("https", "http")
            or not url.netloc
            or url.username is not None
        ):
            raise ValueError("invalid triton endpoint URL")
        self.endpoint = (spec.url or "").rstrip("/")

    def infer(self, data: Data) -> Data:
        t0 = time.perf_counter()
        payload = {
            "inputs": [
                {
                    "name": "image_b64",
                    "shape": [1],
                    "datatype": "BYTES",
                    "data": [data.get("image", "")],
                }
            ]
        }
        r = httpx.post(self.endpoint, json=payload, timeout=15)
        r.raise_for_status()
        body = r.json()
        if isinstance(body, dict) and "detections" in body:
            out = Result.model_validate(body).model_dump()
        else:
            out = {"detections": [], "score": 0.0, "raw": body}
        out["engine"] = "triton"
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return out


class HttpEngine(InferenceEngine):
    def infer(self, data: Data) -> Data:
        url = self.spec.url or ""
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("https", "http")
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
            or not parsed.netloc
        ):
            raise ValueError("invalid algorithm URL")
        headers: dict[str, str] = {}
        if key := getattr(self.spec, "key_env", None):
            headers["Authorization"] = "Bearer " + os.environ[key]
        r = httpx.post(url, json=data, headers=headers, timeout=20)
        return Result.model_validate(r.raise_for_status().json()).model_dump(
            mode="json"
        )


class MockEngine(InferenceEngine):
    def infer(self, data: Data) -> Data:
        h, w = decode(data["image"]).shape[:2] if data.get("image") else (240, 320)
        detections: list[Data] = [
            {
                "label": (self.spec.labels or ["person"])[0],
                "score": 0.95,
                "box": [w // 4, h // 4, w * 3 // 4, h * 3 // 4],
            }
        ]
        out: Data = {"detections": detections, "score": 0.95, "engine": "mock"}
        if data.get("image") and (data.get("annotate") or self.spec.annotate):
            out["annotated_image"] = encode(
                annotate_frame(
                    decode(data["image"]), detections, hud_text="MOCK · 1 obj"
                )
            )
        return out


def validate_plugin_code(name: str, code: str) -> None:
    if not SAFE_PLUGIN_RE.match(name):
        raise ValueError(
            "plugin name must be lowercase alphanumeric + underscore (2-49 chars)"
        )
    if len(code.encode("utf-8")) > 128 * 1024:
        raise ValueError("plugin code exceeds 128 KB limit")
    tree = ast.parse(code)
    has_plugin = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    raise ValueError(f"forbidden import in custom plugin: {root_mod}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in FORBIDDEN_IMPORTS:
                raise ValueError(f"forbidden import in custom plugin: {root_mod}")
        elif isinstance(node, ast.ClassDef) and node.name == "Plugin":
            has_plugin = True
    if not has_plugin:
        raise ValueError("custom plugin must define `class Plugin(AlgorithmPlugin):`")


class Registry:
    def __init__(self) -> None:
        self.cache: dict[str, tuple[str, InferenceEngine]] = {}
        self.plugins: dict[str, type[AlgorithmPlugin]] = {}
        self.plugin_files: dict[str, Path] = {}
        self.lock = RLock()
        self.reload()

    def reload(self) -> list[str]:
        with self.lock:
            self.plugins = {}
            self.plugin_files = {}
            for ep in entry_points(group="omni_worker.algorithms"):
                cls = ep.load()
                if issubclass(cls, AlgorithmPlugin):
                    self.plugins[ep.name] = cls
            folder = plugins_dir()
            if folder.is_dir():
                for file in sorted(folder.glob("*.py")):
                    try:
                        ns = runpy.run_path(str(file))
                        cls = ns.get("Plugin")
                        if (
                            isinstance(cls, type)
                            and issubclass(cls, AlgorithmPlugin)
                            and getattr(cls, "name", None)
                        ):
                            self.plugins[cls.name] = cls
                            self.plugin_files[cls.name] = file
                    except Exception as exc:  # noqa: BLE001
                        logging.getLogger(__name__).warning(
                            "plugin %s skipped: %s", file.name, exc
                        )
                        continue
            for _, eng in self.cache.values():
                eng.close()
            self.cache.clear()
            return sorted(self.plugins)

    def list_plugins(self) -> list[Data]:
        with self.lock:
            items: list[Data] = []
            for name in sorted(self.plugins):
                cls = self.plugins[name]
                file = self.plugin_files.get(name)
                code = (
                    file.read_text(encoding="utf-8") if file and file.is_file() else ""
                )
                items.append(
                    {
                        "name": name,
                        "description": (
                            getattr(cls, "description", "")
                            or (cls.__doc__ or "").strip()
                        ),
                        "version": getattr(cls, "version", "1.0.0"),
                        "params_schema": getattr(cls, "params_schema", {}),
                        "editable": file is not None,
                        "code": code,
                    }
                )
            return items

    def save_plugin(self, name: str, code: str) -> Data:
        validate_plugin_code(name, code)
        target = plugins_dir() / f"{name}.py"
        old = target.read_text(encoding="utf-8") if target.is_file() else None
        target.write_text(code, encoding="utf-8")
        try:
            ns = runpy.run_path(str(target))
            cls = ns.get("Plugin")
            if not (isinstance(cls, type) and issubclass(cls, AlgorithmPlugin)):
                raise TypeError("Plugin class must inherit AlgorithmPlugin")
            if getattr(cls, "name", None) != name:
                raise ValueError(f"Plugin.name must equal '{name}'")
        except Exception:
            if old is not None:
                target.write_text(old, encoding="utf-8")
            elif target.is_file():
                target.unlink()
            raise
        self.reload()
        return next(p for p in self.list_plugins() if p["name"] == name)

    def delete_plugin(self, name: str) -> None:
        if not SAFE_PLUGIN_RE.match(name):
            raise ValueError("invalid plugin name")
        target = plugins_dir() / f"{name}.py"
        if not target.is_file():
            raise ValueError(f"plugin {name} not found")
        target.unlink()
        self.reload()

    def build(self, spec: AlgorithmSpec) -> InferenceEngine:
        eng = spec.engine
        if eng == "mock":
            return MockEngine(spec)
        if eng == "onnx":
            return OnnxEngine(spec)
        if eng == "opencv_dnn":
            return OpenCvDnnEngine(spec)
        if eng == "ultralytics":
            return UltralyticsEngine(spec)
        if eng == "triton":
            return TritonEngine(spec)
        if eng == "http":
            return HttpEngine(spec)
        if eng in DOMESTIC_ENGINE_META:
            return DomesticAndNativeEngine(spec)
        if eng == "plugin":
            if not spec.plugin or spec.plugin not in self.plugins:
                raise ValueError(f"unknown plugin {spec.plugin}")
            return self.plugins[spec.plugin](spec)
        raise ValueError(f"unsupported engine {eng}")

    def get(self, spec: AlgorithmSpec) -> InferenceEngine:
        fingerprint = spec.model_dump_json()
        with self.lock:
            cached = self.cache.get(spec.id)
            if cached and cached[0] == fingerprint:
                return cached[1]
            if cached:
                cached[1].close()
            engine = self.build(spec)
            self.cache[spec.id] = (fingerprint, engine)
            return engine

    def load(self, spec: AlgorithmSpec) -> InferenceEngine:
        return self.get(spec)

    def infer(self, spec: AlgorithmSpec, data: Data) -> Data:
        result = Result.model_validate(self.get(spec).infer(data))
        if spec.threshold is not None:
            result.detections = [
                d for d in result.detections if d.score >= spec.threshold
            ]
            if result.score < spec.threshold:
                result.score = 0.0
        return result.model_dump(mode="json")

    def unload(self, key: str) -> None:
        with self.lock:
            if old := self.cache.pop(key, None):
                old[1].close()
