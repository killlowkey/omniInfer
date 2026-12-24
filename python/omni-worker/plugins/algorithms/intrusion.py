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


class Plugin(AlgorithmPlugin):
    """区域入侵检测：支持矩形/多边形 ROI 与目标类别过滤，可直接独立运行或串联上游检测。"""

    name = "intrusion"
    description = "区域入侵与越界检测（支持自定义多边形 ROI 与类别过滤）"
    version = "2.0.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "roi": {
            "type": "array",
            "default": [0.05, 0.05, 0.95, 0.95],
            "label": "归一化检测区域",
        },
        "target_classes": {"type": "array", "default": ["person"], "label": "目标类别"},
        "threshold": {"type": "number", "default": 0.25, "label": "置信度阈值"},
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
                id="_intrusion_det",
                name="Intrusion Base Detector",
                engine="onnx",
                path=str(weight),
                threshold=self.spec.threshold or 0.25,
            ),
            path_override=weight,
        )
        return self._detector

    def infer(self, data: Data) -> Data:
        frame = decode(data["image"]) if data.get("image") else None
        h, w = frame.shape[:2] if frame is not None else (1, 1)
        params = self.spec.params or {}
        roi = (
            data.get("roi")
            or getattr(self.spec, "roi", None)
            or params.get("roi")
            or [0, 0, 1, 1]
        )
        classes = (
            data.get("classes")
            or self.spec.classes
            or params.get("target_classes")
            or ["person"]
        )

        detections = data.get("detections")
        if detections is None and frame is not None:
            det = self._get_detector()
            detections = (
                det.infer({"image": data["image"]})["detections"] if det else []
            )
        detections = detections or []

        matches = filter_detections(detections, w, h, classes=classes, roi=roi)
        out: Data = {
            "detections": matches,
            "score": max((float(d["score"]) for d in matches), default=0.0),
            "intrusion": bool(matches),
            "count": len(matches),
            "engine": "plugin:intrusion",
        }
        if frame is not None and (data.get("annotate") or self.spec.annotate):
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    matches,
                    roi=roi,
                    hud_text=f"INTRUSION · {len(matches)} alert(s)",
                )
            )
        return out
