from threading import Lock
from typing import Any, ClassVar

from omni_worker.engines import (
    AlgorithmPlugin,
    Data,
    OnnxEngine,
    annotate_frame,
    encode,
    extract_frame,
    filter_detections,
    find_default_onnx_weight,
    resolve_weight_path,
    should_annotate,
)
from omni_worker.schemas import AlgorithmSpec


class Plugin(AlgorithmPlugin):
    """区域入侵检测：支持矩形/多边形 ROI 与目标类别过滤，可直接独立运行或串联上游检测。"""

    name = "intrusion"
    title = "区域入侵与越界检测"
    category = "周界安防"
    description = "结合目标检测与自定义矩形/多边形 ROI 区域过滤，实时判断指定目标（默认人员）是否闯入禁区。"
    scene = (
        "园区周界、变电站、仓库禁区及危险作业区闯入告警（可独立运行或串联上游检测器）"
    )
    outputs: ClassVar[list[str]] = [
        "person 等目标框",
        "intrusion（是否入侵）",
        "count（入侵目标数）",
    ]
    supported_labels: ClassVar[list[str]] = [
        "person",
        "car",
        "truck",
        "motorcycle",
        "bicycle",
    ]
    default_vlm_prompt = (
        "请复核监控禁区内是否存在异常人员或车辆越界入侵行为，结合周边环境与时序变化排除误检，"
        "返回 JSON {confirmed, confidence, risk_level, description, reason}。"
    )
    recommended_sample = "/samples/cctv_plaza.jpg"
    requires_base_model = True
    supports_raw_frame = True
    version = "2.2.0"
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
                    id="_intrusion_det",
                    name="Intrusion Base Detector",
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
            self._detector = None

    def infer(self, data: Data) -> Data:
        frame = extract_frame(data, required=False)
        params = self.spec.params or {}
        roi = data.get("roi") or self.spec.roi or params.get("roi") or [0, 0, 1, 1]
        classes = (
            data.get("classes")
            or self.spec.classes
            or params.get("target_classes")
            or ["person"]
        )

        raw_thres = data.get("threshold")
        thres = (
            float(raw_thres)
            if isinstance(raw_thres, (int, float)) and not isinstance(raw_thres, bool)
            else self._resolve_threshold()
        )
        detections = data.get("detections")
        if detections is None and frame is not None:
            det = self._get_detector()
            detections = (
                det.infer({"_frame": frame, "annotate": False, "threshold": thres})[
                    "detections"
                ]
                if det
                else []
            )
        detections = [
            dict(d) for d in (detections or []) if float(d.get("score", 0.0)) >= thres
        ]

        effective_roi: list[Any] | None = roi
        if frame is not None:
            h, w = frame.shape[:2]
        elif (data.get("frame_width") or data.get("width")) and (
            data.get("frame_height") or data.get("height")
        ):
            w = int(data.get("frame_width") or data["width"])
            h = int(data.get("frame_height") or data["height"])
        else:
            # When image dimensions are absent and upstream boxes are in pixel coordinates (> 1.0),
            # avoid dropping valid pixel-box detections against a dummy 1x1 frame.
            has_pixel_boxes = any(
                any(float(v) > 1.0 for v in d.get("box", ())) for d in detections
            )
            h, w = 1, 1
            if has_pixel_boxes:
                effective_roi = None

        matches = filter_detections(
            detections, w, h, classes=classes, roi=effective_roi
        )
        out: Data = {
            "detections": matches,
            "score": max((float(d["score"]) for d in matches), default=0.0),
            "intrusion": bool(matches),
            "count": len(matches),
            "engine": "plugin:intrusion",
        }
        if frame is not None and should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    matches,
                    roi=roi,
                    hud_text=f"INTRUSION | {len(matches)} alert(s)",
                )
            )
        return out
