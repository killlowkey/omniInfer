from threading import Lock
from typing import Any, ClassVar

from omni_worker.engines import (
    AlgorithmPlugin,
    Data,
    OnnxEngine,
    annotate_frame,
    decode,
    encode,
    filter_detections,
    find_default_onnx_weight,
    resolve_weight_path,
)
from omni_worker.schemas import AlgorithmSpec

TRAFFIC_LABELS = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


class Plugin(AlgorithmPlugin):
    """智慧交通与卡口车流统计：自动识别人车并评估道路密度与拥堵等级。"""

    name = "traffic_count"
    description = "道路车流与人流统计及拥堵研判"
    version = "2.1.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "congestion_threshold": {
            "type": "number",
            "default": 6,
            "label": "拥堵目标阈值",
        },
        "threshold": {"type": "number", "default": 0.25, "label": "目标检测阈值"},
    }

    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        self._detector: OnnxEngine | None = None
        self._lock = Lock()

    def _resolve_threshold(self) -> float:
        if self.spec.threshold is not None:
            return float(self.spec.threshold)
        params = self.spec.params or {}
        if params.get("threshold") is not None:
            return float(params["threshold"])
        return 0.25

    def _get_detector(self) -> OnnxEngine | None:
        with self._lock:
            if self._detector is not None:
                return self._detector
            weight = (
                resolve_weight_path(self.spec.path)
                if self.spec.path
                else find_default_onnx_weight()
            )
            if weight is None:
                return None
            self._detector = OnnxEngine(
                AlgorithmSpec(
                    id="_traffic_det",
                    name="Traffic Base Detector",
                    engine="onnx",
                    path=str(weight),
                    device=self.spec.device,
                    threshold=self._resolve_threshold(),
                ),
                path_override=weight,
            )
            return self._detector

    def close(self) -> None:
        with self._lock:
            if self._detector is not None:
                self._detector.close()
                self._detector = None

    def infer(self, data: Data) -> Data:
        if not data.get("image"):
            return {
                "detections": [],
                "score": 0.0,
                "counts": {},
                "congestion": "畅通",
                "congestion_code": "CLEAR",
            }
        frame = decode(data["image"])
        h, w = frame.shape[:2]
        detections = data.get("detections")
        if detections is None:
            det = self._get_detector()
            detections = (
                det.infer({"image": data["image"]})["detections"] if det else []
            )

        roi = data.get("roi") or self.spec.roi
        classes = data.get("classes") or self.spec.classes or sorted(TRAFFIC_LABELS)
        filtered = filter_detections(detections, w, h, classes=classes, roi=roi)
        counts: dict[str, int] = {}
        for d in filtered:
            lbl = str(d["label"])
            counts[lbl] = counts.get(lbl, 0) + 1
        total = len(filtered)
        params = self.spec.params or {}
        limit = int(
            params["congestion_threshold"]
            if params.get("congestion_threshold") is not None
            else 6
        )
        if total >= limit:
            level, ascii_level = "拥堵", "CONGESTED"
        elif total >= max(3, limit // 2):
            level, ascii_level = "缓行", "SLOW"
        else:
            level, ascii_level = "畅通", "CLEAR"

        out: Data = {
            "detections": filtered,
            "score": max((float(d["score"]) for d in filtered), default=0.0),
            "counts": counts,
            "total": total,
            "congestion": level,
            "congestion_code": ascii_level,
            "engine": "plugin:traffic_count",
        }
        if data.get("annotate") or self.spec.annotate:
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    filtered,
                    roi=roi,
                    hud_text=f"TRAFFIC | {total} objs | {ascii_level}",
                )
            )
        return out
