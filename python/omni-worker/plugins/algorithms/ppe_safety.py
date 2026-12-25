from threading import Lock
from typing import Any, ClassVar

import cv2
import numpy as np

from omni_worker.engines import (
    AlgorithmPlugin,
    Data,
    OnnxEngine,
    annotate_frame,
    encode,
    extract_frame,
    find_default_onnx_weight,
    resolve_weight_path,
    should_annotate,
)
from omni_worker.schemas import AlgorithmSpec


class Plugin(AlgorithmPlugin):
    """工业安全生产劳保检测：识别人员并分析头部安全帽与反光背心佩戴合规性。"""

    name = "ppe_safety"
    title = "安全帽与反光衣合规检测"
    category = "安全生产"
    description = "先定位画面中的作业人员，再分别分析头部工业安全帽与躯干高可见度反光背心的佩戴合规性。"
    scene = "建筑工地、工厂车间、电力运维与高危作业区劳保着装合规巡检"
    outputs: ClassVar[list[str]] = [
        "helmet_ok / no_helmet",
        "vest_ok / no_vest",
        "violations（违规数）",
        "compliant（合规标志）",
    ]
    supported_labels: ClassVar[list[str]] = [
        "no_helmet",
        "no_vest",
        "helmet_ok",
        "vest_ok",
    ]
    default_vlm_prompt = (
        "请复核车间或工地作业人员是否未佩戴安全帽或未穿戴反光背心，"
        "排除安全帽反光、遮挡或非作业区域人员误报，返回 JSON {confirmed, confidence, risk_level, description, reason}。"
    )
    recommended_sample = "/samples/factory_worker_zone.jpg"
    requires_base_model = True
    supports_raw_frame = True
    version = "2.2.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "helmet_ratio_min": {
            "type": "number",
            "default": 0.12,
            "label": "安全帽判定面积占比",
        },
        "vest_ratio_min": {
            "type": "number",
            "default": 0.10,
            "label": "反光背心判定面积占比",
        },
        "threshold": {"type": "number", "default": 0.25, "label": "人员检测阈值"},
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
                    id="_ppe_person",
                    name="PPE Person Detector",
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
        if frame is None:
            return {
                "detections": [],
                "score": 0.0,
                "violations": 0,
                "helmet_violations": 0,
                "vest_violations": 0,
                "compliant": True,
            }
        h, w = frame.shape[:2]
        detections = data.get("detections")
        if detections is None:
            det = self._get_detector()
            detections = (
                det.infer({"_frame": frame, "annotate": False})["detections"]
                if det
                else []
            )

        params = self.spec.params or {}
        helmet_min_ratio = float(
            params["helmet_ratio_min"]
            if params.get("helmet_ratio_min") is not None
            else 0.12
        )
        vest_min_ratio = float(
            params["vest_ratio_min"]
            if params.get("vest_ratio_min") is not None
            else 0.10
        )

        results: list[Data] = []
        ppe_details: list[Data] = []
        workers = 0
        helmet_violations = 0
        vest_violations = 0

        for obj in detections:
            if str(obj.get("label", "")).lower() != "person":
                continue
            x1, y1, x2, y2 = [round(float(v)) for v in obj["box"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            workers += 1
            bh = max(1, y2 - y1)

            # 1. Head region: colored industrial hard-hat check (yellow/orange/red/blue; excludes white walls/sky)
            head_y2 = min(h, y1 + max(8, int(bh * 0.24)))
            head_crop = frame[y1:head_y2, x1:x2]
            has_helmet = False
            if head_crop.size > 0:
                hsv = cv2.cvtColor(head_crop, cv2.COLOR_BGR2HSV)
                yellow = cv2.inRange(hsv, (15, 90, 120), (38, 255, 255))
                red1 = cv2.inRange(hsv, (0, 110, 110), (12, 255, 255))
                red2 = cv2.inRange(hsv, (168, 110, 110), (180, 255, 255))
                blue = cv2.inRange(hsv, (95, 90, 90), (130, 255, 255))
                mask = cv2.bitwise_or(
                    cv2.bitwise_or(yellow, blue), cv2.bitwise_or(red1, red2)
                )
                ratio = float(np.count_nonzero(mask)) / max(
                    1, head_crop.shape[0] * head_crop.shape[1]
                )
                has_helmet = ratio >= helmet_min_ratio

            # 2. Torso region (below head): high-vis yellow-green / safety-orange reflective vest check
            torso_y1 = min(h, head_y2)
            torso_y2 = min(h, y1 + max(torso_y1 - y1 + 8, int(bh * 0.65)))
            torso_crop = frame[torso_y1:torso_y2, x1:x2]
            has_vest = False
            if torso_crop.size > 0:
                torso_hsv = cv2.cvtColor(torso_crop, cv2.COLOR_BGR2HSV)
                hi_vis_green = cv2.inRange(torso_hsv, (24, 95, 130), (50, 255, 255))
                hi_vis_orange = cv2.inRange(torso_hsv, (5, 120, 140), (24, 255, 255))
                vest_mask = cv2.bitwise_or(hi_vis_green, hi_vis_orange)
                vest_ratio = float(np.count_nonzero(vest_mask)) / max(
                    1, torso_crop.shape[0] * torso_crop.shape[1]
                )
                has_vest = vest_ratio >= vest_min_ratio

            if not has_helmet:
                helmet_violations += 1
            if not has_vest:
                vest_violations += 1

            score = float(obj["score"])
            results.append(
                {
                    "label": "helmet_ok" if has_helmet else "no_helmet",
                    "score": score,
                    "box": [float(x1), float(y1), float(x2), float(y2)],
                }
            )
            if torso_y2 > torso_y1 and x2 > x1:
                results.append(
                    {
                        "label": "vest_ok" if has_vest else "no_vest",
                        "score": score,
                        "box": [float(x1), float(torso_y1), float(x2), float(torso_y2)],
                    }
                )
            ppe_details.append(
                {
                    "box": [float(x1), float(y1), float(x2), float(y2)],
                    "has_helmet": has_helmet,
                    "has_vest": has_vest,
                }
            )

        allowed = data.get("classes") or self.spec.classes
        if allowed:
            allowed_set = {str(c).strip().lower() for c in allowed if str(c).strip()}
            results = [d for d in results if str(d["label"]).lower() in allowed_set]

        violations = helmet_violations + vest_violations
        violation_score = max(
            (
                float(d["score"])
                for d in results
                if d["label"] in ("no_helmet", "no_vest")
            ),
            default=0.0,
        )
        if allowed and not any(
            str(c).strip().lower() in ("no_helmet", "no_vest") for c in allowed
        ):
            score_out = max((float(d["score"]) for d in results), default=0.0)
        else:
            score_out = violation_score
        out: Data = {
            "detections": results,
            "score": score_out,
            "workers": workers,
            "violations": violations,
            "helmet_violations": helmet_violations,
            "vest_violations": vest_violations,
            "ppe_details": ppe_details,
            "compliant": violations == 0,
            "engine": "plugin:ppe_safety",
        }
        if should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    results,
                    hud_text=f"PPE | {workers} workers | {violations} violation(s)",
                )
            )
        return out
