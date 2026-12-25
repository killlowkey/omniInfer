from typing import Any, ClassVar

import cv2
import numpy as np

from omni_worker.engines import (
    AlgorithmPlugin,
    Data,
    annotate_frame,
    encode,
    extract_frame,
    should_annotate,
)


class Plugin(AlgorithmPlugin):
    """工业园区与仓储烟火检测：基于高饱和明焰色域与灰白烟雾轮廓双特征提取。"""

    name = "fire_smoke"
    title = "烟火融合检测"
    category = "消防安全"
    description = "结合高饱和明焰色域与灰白低饱和烟雾轮廓双特征校验，实时识别初期明火与烟雾并触发火警。"
    scene = "工业园区、仓储库房、配电间及施工现场火灾隐患监测（纯 CV 算法，无需额外检测权重）"
    outputs: ClassVar[list[str]] = [
        "fire（明火区域）",
        "smoke（烟雾区域）",
        "alarm（火警标志）",
    ]
    supported_labels: ClassVar[list[str]] = ["fire", "smoke"]
    default_vlm_prompt = (
        "请复核监控画面是否出现真实明火或烟雾隐患，排除夕阳反光、橙色灯光、蒸汽水雾与警示标识误报，"
        "返回 JSON {confirmed, confidence, risk_level, description, reason}。"
    )
    recommended_sample = "/samples/factory_worker_zone.jpg"
    requires_base_model = False
    supports_raw_frame = True
    version = "2.2.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "min_area_ratio": {
            "type": "number",
            "default": 0.004,
            "label": "最小火点面积占比",
        },
        "smoke_min_area_ratio": {
            "type": "number",
            "default": 0.015,
            "label": "最小烟雾面积占比",
        },
    }

    def infer(self, data: Data) -> Data:
        frame = extract_frame(data, required=False)
        if frame is None:
            return {"detections": [], "score": 0.0, "alarm": False}
        h, w = frame.shape[:2]
        frame_area = max(1, h * w)
        params = self.spec.params or {}
        fire_ratio_min = float(
            params["min_area_ratio"]
            if params.get("min_area_ratio") is not None
            else 0.004
        )
        smoke_ratio_min = float(
            params["smoke_min_area_ratio"]
            if params.get("smoke_min_area_ratio") is not None
            else 0.015
        )
        min_fire_area = max(120, int(frame_area * fire_ratio_min))
        min_smoke_area = max(240, int(frame_area * smoke_ratio_min))

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        kernel = np.ones((5, 5), np.uint8)

        # 1. Bright high-saturation flame mask
        fire_mask = cv2.inRange(hsv, (0, 130, 195), (26, 255, 255))
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_DILATE, kernel)

        detections: list[Data] = []
        fire_contours, _ = cv2.findContours(
            fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in fire_contours:
            area = cv2.contourArea(cnt)
            if area < min_fire_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            conf = min(0.98, 0.55 + (area / frame_area) * 8.0)
            detections.append(
                {
                    "label": "fire",
                    "score": round(float(conf), 3),
                    "box": [float(x), float(y), float(x + bw), float(y + bh)],
                }
            )

        # 2. Gray low-saturation mid-high value smoke contour detection
        smoke_mask = cv2.inRange(hsv, (0, 0, 125), (180, 45, 225))
        smoke_mask = cv2.bitwise_and(smoke_mask, cv2.bitwise_not(fire_mask))
        smoke_mask = cv2.morphologyEx(smoke_mask, cv2.MORPH_OPEN, kernel)
        smoke_mask = cv2.morphologyEx(smoke_mask, cv2.MORPH_CLOSE, kernel)

        smoke_contours, _ = cv2.findContours(
            smoke_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in smoke_contours:
            area = cv2.contourArea(cnt)
            # Ignore full-frame uniform gray backgrounds (>= 85% of frame)
            if area < min_smoke_area or area >= frame_area * 0.85:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            conf = min(0.95, 0.50 + (area / frame_area) * 4.0)
            detections.append(
                {
                    "label": "smoke",
                    "score": round(float(conf), 3),
                    "box": [float(x), float(y), float(x + bw), float(y + bh)],
                }
            )

        allowed = data.get("classes") or self.spec.classes
        if allowed:
            allowed_set = {str(c).strip().lower() for c in allowed if str(c).strip()}
            detections = [
                d for d in detections if str(d["label"]).lower() in allowed_set
            ]

        fire_count = sum(1 for d in detections if d["label"] == "fire")
        smoke_count = sum(1 for d in detections if d["label"] == "smoke")
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "alarm": bool(detections),
            "fire_count": fire_count,
            "smoke_count": smoke_count,
            "engine": "plugin:fire_smoke",
        }
        if should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    detections,
                    hud_text=f"FIRE/SMOKE | {fire_count} fire | {smoke_count} smoke",
                )
            )
        return out
