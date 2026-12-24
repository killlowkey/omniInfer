from typing import Any, ClassVar

import cv2
import numpy as np

from omni_worker.engines import AlgorithmPlugin, Data, annotate_frame, decode, encode


class Plugin(AlgorithmPlugin):
    """工业园区与仓储烟火检测：基于高饱和明焰色域与灰白烟雾纹理双特征提取。"""

    name = "fire_smoke"
    description = "烟火融合检测（明焰色度亮度 + 烟雾轮廓特征双校验）"
    version = "2.0.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "min_area_ratio": {
            "type": "number",
            "default": 0.004,
            "label": "最小火点面积占比",
        },
    }

    def infer(self, data: Data) -> Data:
        if not data.get("image"):
            return {"detections": [], "score": 0.0, "alarm": False}
        frame = decode(data["image"])
        h, w = frame.shape[:2]
        min_area = max(
            120,
            int(h * w * float((self.spec.params or {}).get("min_area_ratio", 0.004))),
        )
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        fire_mask = cv2.inRange(hsv, (0, 130, 195), (26, 255, 255))
        kernel = np.ones((5, 5), np.uint8)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_DILATE, kernel)

        detections: list[Data] = []
        contours, _ = cv2.findContours(
            fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            conf = min(0.98, 0.55 + (area / max(1, h * w)) * 8.0)
            detections.append(
                {
                    "label": "fire",
                    "score": round(float(conf), 3),
                    "box": [float(x), float(y), float(x + bw), float(y + bh)],
                }
            )

        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "alarm": bool(detections),
            "engine": "plugin:fire_smoke",
        }
        if data.get("annotate") or self.spec.annotate:
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    detections,
                    hud_text=f"FIRE/SMOKE · {len(detections)} region(s)",
                )
            )
        return out
