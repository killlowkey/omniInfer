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
)
from omni_worker.schemas import AlgorithmSpec

TRAFFIC_LABELS = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


class Plugin(AlgorithmPlugin):
    """智慧交通与卡口车流统计：自动识别人车并评估道路密度与拥堵等级。"""

    name = "traffic_count"
    description = "道路车流与人流统计及拥堵研判"
    version = "2.0.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "congestion_threshold": {
            "type": "number",
            "default": 6,
            "label": "拥堵目标阈值",
        },
    }

    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        self._detector: OnnxEngine | None = None

    def _get_detector(self) -> OnnxEngine | None:
        if self._detector is not None:
            return self._detector
        weight = find_default_onnx_weight()
        if weight is None:
            return None
        self._detector = OnnxEngine(
            AlgorithmSpec(
                id="_traffic_det",
                name="Traffic Base Detector",
                engine="onnx",
                path=str(weight),
                threshold=self.spec.threshold or 0.25,
            ),
            path_override=weight,
        )
        return self._detector

    def infer(self, data: Data) -> Data:
        if not data.get("image"):
            return {"detections": [], "score": 0.0, "counts": {}, "congestion": "畅通"}
        frame = decode(data["image"])
        h, w = frame.shape[:2]
        detections = data.get("detections")
        if detections is None:
            det = self._get_detector()
            detections = (
                det.infer({"image": data["image"]})["detections"] if det else []
            )

        roi = data.get("roi") or self.spec.roi
        filtered = filter_detections(
            detections, w, h, classes=sorted(TRAFFIC_LABELS), roi=roi
        )
        counts: dict[str, int] = {}
        for d in filtered:
            lbl = str(d["label"])
            counts[lbl] = counts.get(lbl, 0) + 1
        total = len(filtered)
        limit = int((self.spec.params or {}).get("congestion_threshold", 6))
        level = (
            "拥堵"
            if total >= limit
            else ("缓行" if total >= max(3, limit // 2) else "畅通")
        )

        out: Data = {
            "detections": filtered,
            "score": max((float(d["score"]) for d in filtered), default=0.0),
            "counts": counts,
            "total": total,
            "congestion": level,
            "engine": "plugin:traffic_count",
        }
        if data.get("annotate") or self.spec.annotate:
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    filtered,
                    roi=roi,
                    hud_text=f"TRAFFIC · {total} objs · {level}",
                )
            )
        return out
