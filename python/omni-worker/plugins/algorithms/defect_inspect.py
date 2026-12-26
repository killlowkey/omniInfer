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
    """工业表面缺陷检测：基于自适应边缘异常与局部对比度轮廓提取表面划痕与异物。"""

    name = "defect_inspect"
    title = "产线表面缺陷检测"
    category = "工业质检"
    description = "基于自适应高斯滤波与局部对比度轮廓提取，识别产线产品表面划痕与异物，并自动输出 A/B/C 质量分级。"
    scene = "工业产线质检、瓶装/金属/包装件外观异常巡检（纯 CV 算法，无需额外检测权重）"
    outputs: ClassVar[list[str]] = [
        "scratch（划痕）",
        "surface_anomaly（表面异物）",
        "grade（A/B/C 质量等级）",
    ]
    supported_labels: ClassVar[list[str]] = ["scratch", "surface_anomaly"]
    default_vlm_prompt = (
        "请复核工业产线产品表面是否存在真实划痕、破损或异物缺陷，排除反光与阴影干扰，"
        "返回 JSON {confirmed, confidence, risk_level, description, reason}。"
    )
    recommended_sample = "/samples/factory_conveyor.jpg"
    requires_base_model = False
    supports_raw_frame = True
    version = "2.1.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "sensitivity": {"type": "number", "default": 42, "label": "局部对比度阈值"},
        "min_defect_area": {
            "type": "number",
            "default": 180,
            "label": "最小缺陷像素面积",
        },
    }

    def infer(self, data: Data) -> Data:
        frame = extract_frame(data, required=False)
        if frame is None:
            return {"detections": [], "score": 0.0, "grade": "A"}
        frame_area = max(1, frame.shape[0] * frame.shape[1])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        diff = cv2.absdiff(gray, blur)
        params = self.spec.params or {}
        sens = max(
            1,
            min(
                254,
                int(
                    params["sensitivity"]
                    if params.get("sensitivity") is not None
                    else 42
                ),
            ),
        )
        min_area = max(
            1,
            int(
                params["min_defect_area"]
                if params.get("min_defect_area") is not None
                else 180
            ),
        )
        _, mask = cv2.threshold(diff, sens, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Data] = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:24]:
            area = cv2.contourArea(cnt)
            if area < min_area or area >= frame_area * 0.75:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            ratio = max(bw, bh) / max(1, min(bw, bh))
            label = "scratch" if ratio >= 3.0 else "surface_anomaly"
            conf = min(0.92, 0.48 + min(0.42, area / 4000.0))
            cb = [float(x), float(y), float(x + bw), float(y + bh)]
            c_area = max(1e-6, float(bw * bh))
            dup = False
            for kept in detections:
                if kept["label"] != label:
                    continue
                kb = kept["box"]
                inter = max(0.0, min(cb[2], kb[2]) - max(cb[0], kb[0])) * max(
                    0.0, min(cb[3], kb[3]) - max(cb[1], kb[1])
                )
                if inter <= 0.0:
                    continue
                k_area = max(1e-6, (kb[2] - kb[0]) * (kb[3] - kb[1]))
                if inter / max(1e-6, c_area + k_area - inter) >= 0.60:
                    dup = True
                    break
            if dup:
                continue
            detections.append(
                {
                    "label": label,
                    "score": round(float(conf), 3),
                    "box": cb,
                }
            )
            if len(detections) >= 12:
                break

        allowed = data.get("classes") or self.spec.classes
        if allowed:
            allowed_set = {str(c).strip().lower() for c in allowed if str(c).strip()}
            detections = [
                d for d in detections if str(d["label"]).lower() in allowed_set
            ]

        grade = "C" if len(detections) >= 4 else ("B" if detections else "A")
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "grade": grade,
            "defect_count": len(detections),
            "engine": "plugin:defect_inspect",
        }
        if should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    detections,
                    hud_text=f"DEFECT | Grade {grade} | {len(detections)} issue(s)",
                )
            )
        return out
