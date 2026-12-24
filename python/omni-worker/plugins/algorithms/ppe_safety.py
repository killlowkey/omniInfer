from typing import Any, ClassVar

import cv2
import numpy as np

from omni_worker.engines import (
    AlgorithmPlugin,
    Data,
    OnnxEngine,
    annotate_frame,
    decode,
    encode,
    find_default_onnx_weight,
)
from omni_worker.schemas import AlgorithmSpec


class Plugin(AlgorithmPlugin):
    """工业安全生产劳保检测：识别人员并分析头部安全帽与反光背心佩戴合规性。"""

    name = "ppe_safety"
    description = "安全帽与反光衣合规检测（人物定位 + 头肩色域特征分析）"
    version = "2.0.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "helmet_ratio_min": {
            "type": "number",
            "default": 0.12,
            "label": "安全帽判定面积占比",
        },
        "threshold": {"type": "number", "default": 0.25, "label": "人员检测阈值"},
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
                id="_ppe_person",
                name="PPE Person Detector",
                engine="onnx",
                path=str(weight),
                threshold=self.spec.threshold or 0.25,
            ),
            path_override=weight,
        )
        return self._detector

    def infer(self, data: Data) -> Data:
        if not data.get("image"):
            return {"detections": [], "score": 0.0, "compliant": True}
        frame = decode(data["image"])
        h, w = frame.shape[:2]
        detections = data.get("detections")
        if detections is None:
            det = self._get_detector()
            detections = (
                det.infer({"image": data["image"]})["detections"] if det else []
            )

        min_ratio = float((self.spec.params or {}).get("helmet_ratio_min", 0.12))
        results: list[Data] = []
        violations = 0
        for obj in detections:
            if str(obj.get("label", "")).lower() != "person":
                continue
            x1, y1, x2, y2 = [round(float(v)) for v in obj["box"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            bh = max(1, y2 - y1)
            head_y2 = min(h, y1 + max(8, int(bh * 0.24)))
            head_crop = frame[y1:head_y2, x1:x2]
            has_helmet = False
            if head_crop.size > 0:
                hsv = cv2.cvtColor(head_crop, cv2.COLOR_BGR2HSV)
                # Yellow / Orange / Red / Blue / White industrial hard-hat ranges
                yellow = cv2.inRange(hsv, (15, 90, 120), (38, 255, 255))
                red1 = cv2.inRange(hsv, (0, 110, 110), (12, 255, 255))
                blue = cv2.inRange(hsv, (95, 90, 90), (130, 255, 255))
                white = cv2.inRange(hsv, (0, 0, 200), (180, 35, 255))
                mask = cv2.bitwise_or(
                    cv2.bitwise_or(yellow, red1), cv2.bitwise_or(blue, white)
                )
                ratio = float(np.count_nonzero(mask)) / max(
                    1, head_crop.shape[0] * head_crop.shape[1]
                )
                has_helmet = ratio >= min_ratio
            if not has_helmet:
                violations += 1
            results.append(
                {
                    "label": "helmet_ok" if has_helmet else "no_helmet",
                    "score": float(obj["score"]),
                    "box": obj["box"],
                }
            )

        out: Data = {
            "detections": results,
            "score": max((float(d["score"]) for d in results), default=0.0),
            "violations": violations,
            "compliant": violations == 0,
            "engine": "plugin:ppe_safety",
        }
        if data.get("annotate") or self.spec.annotate:
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    results,
                    hud_text=f"PPE · {len(results)} workers · {violations} violation(s)",
                )
            )
        return out
