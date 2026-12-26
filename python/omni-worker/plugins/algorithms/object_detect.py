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
    """通用目标检测：复用流底层推理引擎检测常见人、车、物目标，支持按勾选类别与置信度过滤。"""

    name = "object_detect"
    title = "通用目标检测"
    category = "基础感知"
    description = "基于所选 CV 引擎实时检出画面中的行人、车辆与常见物品，支持灵活勾选目标类别与置信度阈值。"
    scene = "园区安防、周界巡检、仓储盘点、交通卡口及通用目标监测"
    outputs: ClassVar[list[str]] = [
        "detections（目标框与类别）",
        "counts（分类计数）",
        "total（目标总数）",
    ]
    supported_labels: ClassVar[list[str]] = [
        "person",
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle",
        "backpack",
        "handbag",
        "suitcase",
        "cell phone",
        "bottle",
        "chair",
        "dog",
        "cat",
    ]
    default_vlm_prompt = (
        "请复核画面中小模型检出的目标是否真实存在且符合异常告警条件，"
        "排除海报、倒影、误检和正常背景干扰，返回 JSON {confirmed, confidence, risk_level, description, reason}。"
    )
    recommended_sample = "/samples/cctv_plaza.jpg"
    requires_base_model = True
    supports_raw_frame = True
    version = "1.0.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "threshold": {"type": "number", "default": 0.28, "label": "置信度阈值"},
    }

    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        self._detector: OnnxEngine | None = None
        self._lock = Lock()

    def _resolve_threshold(self, data: Data) -> float:
        raw = data.get("threshold")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        if self.spec.threshold is not None:
            return float(self.spec.threshold)
        params = self.spec.params or {}
        if params.get("threshold") is not None:
            return float(params["threshold"])
        return 0.28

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
                    id="_obj_detect_base",
                    name="Object Detect Base",
                    engine="onnx",
                    path=str(weight),
                    device=self.spec.device,
                    threshold=self._resolve_threshold({}),
                ),
                path_override=weight,
            )
            return self._detector

    def close(self) -> None:
        with self._lock:
            self._detector = None

    def infer(self, data: Data) -> Data:
        frame = extract_frame(data, required=False)
        if frame is None and data.get("detections") is None:
            return {"detections": [], "score": 0.0, "counts": {}, "total": 0}

        thres = self._resolve_threshold(data)
        detections = data.get("detections")
        if detections is None and frame is not None:
            det = self._get_detector()
            if det is not None:
                detections = det.infer(
                    {"_frame": frame, "annotate": False, "threshold": thres}
                )["detections"]
            else:
                detections = []
        detections = [
            dict(d) for d in (detections or []) if float(d.get("score", 0.0)) >= thres
        ]

        roi = data.get("roi") or self.spec.roi
        classes = data.get("classes") or self.spec.classes
        if frame is not None:
            h, w = frame.shape[:2]
            filtered = filter_detections(detections, w, h, classes=classes, roi=roi)
        else:
            w = int(data.get("frame_width") or 1)
            h = int(data.get("frame_height") or 1)
            filtered = filter_detections(detections, w, h, classes=classes)

        counts: dict[str, int] = {}
        deduped: list[Data] = []
        for cand in sorted(
            filtered, key=lambda d: float(d.get("score", 0.0)), reverse=True
        ):
            cb = cand["box"]
            c_area = max(1e-6, (cb[2] - cb[0]) * (cb[3] - cb[1]))
            dup = False
            for kept in deduped:
                if kept["label"] != cand["label"]:
                    continue
                kb = kept["box"]
                inter = max(0.0, min(cb[2], kb[2]) - max(cb[0], kb[0])) * max(
                    0.0, min(cb[3], kb[3]) - max(cb[1], kb[1])
                )
                if inter <= 0.0:
                    continue
                k_area = max(1e-6, (kb[2] - kb[0]) * (kb[3] - kb[1]))
                if inter / max(1e-6, c_area + k_area - inter) >= 0.75:
                    dup = True
                    break
            if not dup:
                deduped.append(cand)
        filtered = deduped
        for d in filtered:
            lbl = str(d.get("label", ""))
            counts[lbl] = counts.get(lbl, 0) + 1

        out: Data = {
            "detections": filtered,
            "score": max((float(d["score"]) for d in filtered), default=0.0),
            "counts": counts,
            "total": len(filtered),
            "engine": "plugin:object_detect",
        }
        if frame is not None and should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    filtered,
                    roi=roi,
                    hud_text=f"OBJECT | {len(filtered)} objs",
                )
            )
        return out
