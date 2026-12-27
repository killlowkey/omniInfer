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
            bw = max(1, x2 - x1)
            person_conf = max(0.0, min(1.0, float(obj.get("score", 0.0))))

            # 1. Head region: colored industrial hard-hat (yellow/orange/red/blue) + white hard-hat
            head_y2 = min(h, y1 + max(8, int(bh * 0.24)))
            head_crop = frame[y1:head_y2, x1:x2]
            head_h, head_w = head_crop.shape[:2] if head_crop.size > 0 else (0, 0)
            has_helmet = False
            helmet_type = "none"
            best_helmet_ratio = 0.0

            top_truncated = y1 <= 2 and (bh < 160 or bh < h * 0.55)
            tiny_target = bh < 80 or bw < 32 or head_h < 18 or head_w < 20
            low_res_head = head_h < 26 or head_w < 28

            if head_crop.size > 0:
                hsv = cv2.cvtColor(head_crop, cv2.COLOR_BGR2HSV)
                yellow = cv2.inRange(hsv, (15, 90, 120), (38, 255, 255))
                red1 = cv2.inRange(hsv, (0, 110, 110), (12, 255, 255))
                red2 = cv2.inRange(hsv, (168, 110, 110), (180, 255, 255))
                blue = cv2.inRange(hsv, (95, 90, 90), (130, 255, 255))
                color_mask = cv2.bitwise_or(
                    cv2.bitwise_or(yellow, blue), cv2.bitwise_or(red1, red2)
                )
                color_ratio = float(np.count_nonzero(color_mask)) / max(
                    1, head_h * head_w
                )
                best_helmet_ratio = color_ratio
                if color_ratio >= helmet_min_ratio:
                    has_helmet = True
                    helmet_type = "colored"
                else:
                    # White hard-hat detection on horizontally centered upper crown
                    # Guarded by brightness contrast against lower face/neck and surrounding background
                    # so plain white walls behind bare heads are NOT misclassified as helmets.
                    crown_h = max(4, int(head_h * 0.72))
                    inset_x = int(head_w * 0.14)
                    cx1 = inset_x if head_w - 2 * inset_x >= 4 else 0
                    cx2 = head_w - inset_x if head_w - 2 * inset_x >= 4 else head_w
                    crown_hsv = hsv[:crown_h, cx1:cx2]
                    crown_area = max(1, crown_hsv.shape[0] * crown_hsv.shape[1])
                    white_mask = cv2.inRange(crown_hsv, (0, 0, 190), (180, 45, 255))
                    white_ratio = float(np.count_nonzero(white_mask)) / crown_area
                    white_min_ratio = max(0.28, helmet_min_ratio * 2.0)

                    # Compare crown brightness with lower head/upper face strip
                    lower_y1 = min(h, y1 + max(4, int(bh * 0.16)))
                    lower_y2 = min(h, y1 + max(lower_y1 - y1 + 4, int(bh * 0.34)))
                    lx1 = min(w - 1, x1 + inset_x)
                    lx2 = max(lx1 + 1, x2 - inset_x)
                    lower_crop = frame[lower_y1:lower_y2, lx1:lx2]
                    crown_v_mean = float(np.mean(crown_hsv[:, :, 2]))
                    if lower_crop.size > 0:
                        lower_hsv = cv2.cvtColor(lower_crop, cv2.COLOR_BGR2HSV)
                        lower_v_mean = float(np.mean(lower_hsv[:, :, 2]))
                        lower_white = cv2.inRange(
                            lower_hsv, (0, 0, 190), (180, 45, 255)
                        )
                        lower_white_ratio = float(np.count_nonzero(lower_white)) / max(
                            1, lower_hsv.shape[0] * lower_hsv.shape[1]
                        )
                    else:
                        lower_v_mean = crown_v_mean
                        lower_white_ratio = 0.0
                    contrast_v = crown_v_mean - lower_v_mean

                    # Check surrounding background ring just outside top/sides of head box
                    bg_samples: list[float] = []
                    bg_white_ratios: list[float] = []
                    pad = max(6, int(head_w * 0.18))
                    bg_regions = [
                        frame[max(0, y1 - pad) : y1, x1:x2],
                        frame[y1:head_y2, max(0, x1 - pad) : x1],
                        frame[y1:head_y2, x2 : min(w, x2 + pad)],
                    ]
                    for reg in bg_regions:
                        if reg.size > 0 and reg.shape[0] >= 2 and reg.shape[1] >= 2:
                            rhsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)
                            bg_samples.append(float(np.mean(rhsv[:, :, 2])))
                            rw = cv2.inRange(rhsv, (0, 0, 190), (180, 45, 255))
                            bg_white_ratios.append(
                                float(np.count_nonzero(rw))
                                / max(1, rhsv.shape[0] * rhsv.shape[1])
                            )
                    bg_white_ratio = (
                        float(np.mean(bg_white_ratios)) if bg_white_ratios else 0.0
                    )
                    bg_v_mean = float(np.mean(bg_samples)) if bg_samples else 0.0

                    # Edge density checks for a physical helmet dome boundary
                    crown_gray = cv2.cvtColor(
                        head_crop[:crown_h, cx1:cx2], cv2.COLOR_BGR2GRAY
                    )
                    edges = cv2.Canny(crown_gray, 50, 140)
                    edge_density = float(np.count_nonzero(edges)) / crown_area

                    crown_white_v = (
                        float(np.mean(crown_hsv[:, :, 2][white_mask > 0]))
                        if np.any(white_mask)
                        else 0.0
                    )
                    looks_like_white_wall = (
                        bg_white_ratio >= 0.55
                        and white_ratio <= bg_white_ratio + 0.18
                        and abs(crown_white_v - bg_v_mean) < 28.0
                    )
                    has_face_contrast = contrast_v >= 18.0 or (
                        white_ratio - lower_white_ratio >= 0.20 and contrast_v >= 10.0
                    )
                    has_dome_edge = edge_density >= 0.015 and not looks_like_white_wall
                    white_ok = (
                        white_ratio >= white_min_ratio
                        and not looks_like_white_wall
                        and (has_face_contrast or has_dome_edge)
                    )
                    if white_ok:
                        has_helmet = True
                        helmet_type = "white"
                        best_helmet_ratio = max(best_helmet_ratio, white_ratio)
                    else:
                        # Discount unverified white ratio so pure walls don't look close to helmet
                        best_helmet_ratio = max(color_ratio, 0.0)

            # 2. Torso region (below head): high-vis yellow-green / safety-orange reflective vest check
            torso_y1 = min(h, head_y2)
            torso_y2 = min(h, y1 + max(torso_y1 - y1 + 8, int(bh * 0.65)))
            torso_crop = frame[torso_y1:torso_y2, x1:x2]
            torso_h = torso_crop.shape[0] if torso_crop.size > 0 else 0
            has_vest = False
            vest_ratio = 0.0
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

            # 3. Calibrate scores: avoid blindly copying raw person score (e.g. 0.91)
            # straight into no_helmet/no_vest and skipping VLM gray-zone review (>= 0.80).
            if has_helmet:
                helmet_evidence = min(
                    1.0, best_helmet_ratio / max(1e-4, helmet_min_ratio)
                )
                helmet_score = round(
                    min(0.98, person_conf * (0.84 + 0.14 * helmet_evidence)), 3
                )
            else:
                clarity = min(1.0, max(0.35, (bh - 40.0) / 180.0))
                margin = max(
                    0.0,
                    min(
                        1.0,
                        (helmet_min_ratio - best_helmet_ratio)
                        / max(1e-4, helmet_min_ratio),
                    ),
                )
                cal_h = person_conf * (0.48 + 0.34 * clarity) * (0.72 + 0.28 * margin)
                if top_truncated:
                    cal_h *= 0.72
                elif tiny_target:
                    cal_h *= 0.70
                elif low_res_head:
                    cal_h *= 0.84
                helmet_score = round(max(0.15, min(0.79, cal_h)), 3)

            if has_vest:
                vest_evidence = min(1.0, vest_ratio / max(1e-4, vest_min_ratio))
                vest_score = round(
                    min(0.98, person_conf * (0.84 + 0.14 * vest_evidence)), 3
                )
            else:
                torso_clarity = min(1.0, max(0.35, (torso_h - 20.0) / 110.0))
                vest_margin = max(
                    0.0,
                    min(
                        1.0,
                        (vest_min_ratio - vest_ratio) / max(1e-4, vest_min_ratio),
                    ),
                )
                cal_v = (
                    person_conf
                    * (0.46 + 0.32 * torso_clarity)
                    * (0.72 + 0.28 * vest_margin)
                )
                if tiny_target or torso_h < 28:
                    cal_v *= 0.72
                vest_score = round(max(0.15, min(0.78, cal_v)), 3)

            results.append(
                {
                    "label": "helmet_ok" if has_helmet else "no_helmet",
                    "score": helmet_score,
                    "box": [float(x1), float(y1), float(x2), float(y2)],
                }
            )
            if torso_y2 > torso_y1 and x2 > x1:
                results.append(
                    {
                        "label": "vest_ok" if has_vest else "no_vest",
                        "score": vest_score,
                        "box": [float(x1), float(torso_y1), float(x2), float(torso_y2)],
                    }
                )
            ppe_details.append(
                {
                    "box": [float(x1), float(y1), float(x2), float(y2)],
                    "has_helmet": has_helmet,
                    "helmet_type": helmet_type,
                    "has_vest": has_vest,
                    "truncated": top_truncated,
                    "low_res": tiny_target or low_res_head,
                    "helmet_score": helmet_score,
                    "vest_score": vest_score,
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
