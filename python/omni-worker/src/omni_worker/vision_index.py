"""Fast local visual attribute & scene feature extractor for text-to-image alert search."""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

# Complete COCO 80-class bilingual dictionary (primary Chinese label first, aliases after)
COCO_ZH: dict[str, tuple[str, ...]] = {
    "person": ("人", "人员"),
    "bicycle": ("自行车", "单车"),
    "car": ("汽车", "小汽车", "轿车"),
    "motorcycle": ("摩托车", "电动车"),
    "airplane": ("飞机",),
    "bus": ("公交车", "大巴"),
    "train": ("火车", "列车"),
    "truck": ("卡车", "货车"),
    "boat": ("船", "船只"),
    "traffic light": ("红绿灯", "交通灯"),
    "fire hydrant": ("消防栓",),
    "stop sign": ("停车标志", "停止牌"),
    "parking meter": ("停车收费表",),
    "bench": ("长椅",),
    "bird": ("鸟",),
    "cat": ("猫",),
    "dog": ("狗",),
    "horse": ("马",),
    "sheep": ("羊",),
    "cow": ("牛",),
    "elephant": ("大象",),
    "bear": ("熊",),
    "zebra": ("斑马",),
    "giraffe": ("长颈鹿",),
    "backpack": ("背包", "双肩包"),
    "umbrella": ("雨伞", "伞"),
    "handbag": ("手提包", "拎包", "包"),
    "tie": ("领带",),
    "suitcase": ("行李箱", "拉杆箱"),
    "frisbee": ("飞盘",),
    "skis": ("滑雪板",),
    "snowboard": ("单板滑雪板",),
    "sports ball": ("球", "运动球"),
    "kite": ("风筝",),
    "baseball bat": ("棒球棒",),
    "baseball glove": ("棒球手套",),
    "skateboard": ("滑板",),
    "surfboard": ("冲浪板",),
    "tennis racket": ("网球拍",),
    "bottle": ("水瓶", "瓶子"),
    "wine glass": ("酒杯", "高脚杯"),
    "cup": ("水杯", "杯子"),
    "fork": ("叉子",),
    "knife": ("刀",),
    "spoon": ("勺子",),
    "bowl": ("碗",),
    "banana": ("香蕉",),
    "apple": ("苹果",),
    "sandwich": ("三明治",),
    "orange": ("橙子",),
    "broccoli": ("西兰花",),
    "carrot": ("胡萝卜",),
    "hot dog": ("热狗",),
    "pizza": ("披萨",),
    "donut": ("甜甜圈",),
    "cake": ("蛋糕",),
    "chair": ("椅子",),
    "couch": ("沙发",),
    "potted plant": ("盆栽", "植物"),
    "bed": ("床",),
    "dining table": ("餐桌", "桌子"),
    "toilet": ("马桶",),
    "tv": ("显示器", "屏幕", "电视"),
    "laptop": ("电脑", "笔记本", "笔记本电脑"),
    "mouse": ("鼠标",),
    "remote": ("遥控器",),
    "keyboard": ("键盘",),
    "cell phone": ("手机",),
    "microwave": ("微波炉",),
    "oven": ("烤箱",),
    "toaster": ("烤面包机",),
    "sink": ("水槽", "洗手池"),
    "refrigerator": ("冰箱",),
    "book": ("书", "书籍"),
    "clock": ("时钟", "钟表"),
    "vase": ("花瓶",),
    "scissors": ("剪刀",),
    "teddy bear": ("泰迪熊", "毛绒玩具"),
    "hair drier": ("吹风机",),
    "toothbrush": ("牙刷",),
}

CUSTOM_LABEL_ZH: dict[str, tuple[str, ...]] = {
    "no_helmet": ("未戴安全帽",),
    "helmet_ok": ("佩戴安全帽",),
    "no_vest": ("未穿反光衣",),
    "vest_ok": ("穿反光衣",),
    "fire": ("明火", "火焰"),
    "smoke": ("烟雾",),
    "scratch": ("划痕",),
    "surface_anomaly": ("表面异常",),
    "defect": ("缺陷",),
}

COLOR_SHORT: dict[str, str] = {
    "白色": "白",
    "黑色": "黑",
    "灰色": "灰",
    "红色": "红",
    "蓝色": "蓝",
    "绿色": "绿",
    "黄色": "黄",
    "橙色": "橙",
    "棕色": "棕",
    "紫色": "紫",
}

COLORABLE_OBJECTS: frozenset[str] = frozenset(
    {
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle",
        "backpack",
        "handbag",
        "suitcase",
        "bottle",
        "cup",
        "chair",
        "couch",
        "umbrella",
        "laptop",
        "cell phone",
    }
)

BAG_LABELS: dict[str, str] = {
    "backpack": "背背包",
    "handbag": "拎包",
    "suitcase": "拉行李箱",
}


LARGE_VEHICLE_LABELS: frozenset[str] = frozenset({"car", "bus", "truck"})


def _dedup(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = item.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _translate_label(label: str) -> tuple[str, tuple[str, ...]]:
    low = label.strip().lower()
    if low in COCO_ZH:
        vals = COCO_ZH[low]
        return vals[0], vals
    if low in CUSTOM_LABEL_ZH:
        vals = CUSTOM_LABEL_ZH[low]
        return vals[0], vals
    return low, (low,) if low else ()


def _inset_crop(
    frame: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    pad_x_frac: float = 0.16,
    pad_y_frac: float = 0.10,
) -> np.ndarray:
    h, w = frame.shape[:2]
    bx1 = max(0, min(w - 1, round(min(x1, x2))))
    by1 = max(0, min(h - 1, round(min(y1, y2))))
    bx2 = max(bx1 + 1, min(w, round(max(x1, x2))))
    by2 = max(by1 + 1, min(h, round(max(y1, y2))))
    bw = bx2 - bx1
    bh = by2 - by1
    ix = int(bw * pad_x_frac) if bw >= 8 else 0
    iy = int(bh * pad_y_frac) if bh >= 8 else 0
    cx1 = min(bx2 - 1, bx1 + ix)
    cx2 = max(cx1 + 1, bx2 - ix)
    cy1 = min(by2 - 1, by1 + iy)
    cy2 = max(cy1 + 1, by2 - iy)
    return frame[cy1:cy2, cx1:cx2]


def _classify_color_counts(crop_bgr: np.ndarray) -> dict[str, int]:
    if crop_bgr.size == 0 or crop_bgr.shape[0] == 0 or crop_bgr.shape[1] == 0:
        return {}
    ch, cw = crop_bgr.shape[:2]
    max_side = max(ch, cw)
    if max_side > 64:
        scale = 64.0 / float(max_side)
        crop_bgr = cv2.resize(
            crop_bgr,
            (max(1, round(cw * scale)), max(1, round(ch * scale))),
            interpolation=cv2.INTER_AREA,
        )

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)

    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    l_ch = lab[:, :, 0].astype(np.float32) * (100.0 / 255.0)
    a_ch = lab[:, :, 1].astype(np.float32) - 128.0
    b_ch = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a_ch, b_ch)

    white = ((s_ch <= 28) & (v_ch >= 158)) | ((l_ch >= 74.0) & (chroma <= 8.5))
    black = (v_ch <= 58) | ((l_ch <= 22.0) & (chroma <= 9.0))
    gray = (
        (~white)
        & (~black)
        & (
            ((s_ch <= 45) & (v_ch > 58) & (v_ch < 158))
            | ((chroma <= 8.5) & (l_ch > 22.0) & (l_ch < 74.0))
        )
    )

    chromatic = ~(white | black | gray)
    brown = chromatic & (h_ch >= 5) & (h_ch <= 24) & ((v_ch < 145) | (l_ch < 52.0))
    rem = chromatic & (~brown)
    red = rem & ((h_ch <= 10) | (h_ch >= 165))
    orange = rem & (h_ch >= 11) & (h_ch <= 24)
    yellow = rem & (h_ch >= 25) & (h_ch <= 38)
    green = rem & (h_ch >= 39) & (h_ch <= 85)
    blue = rem & (h_ch >= 86) & (h_ch <= 132)
    purple = rem & (h_ch >= 133) & (h_ch <= 164)

    return {
        "白色": int(np.count_nonzero(white)),
        "黑色": int(np.count_nonzero(black)),
        "灰色": int(np.count_nonzero(gray)),
        "红色": int(np.count_nonzero(red)),
        "蓝色": int(np.count_nonzero(blue)),
        "绿色": int(np.count_nonzero(green)),
        "黄色": int(np.count_nonzero(yellow)),
        "橙色": int(np.count_nonzero(orange)),
        "棕色": int(np.count_nonzero(brown)),
        "紫色": int(np.count_nonzero(purple)),
    }


def extract_dominant_color(crop_bgr: np.ndarray, *, min_ratio: float = 0.22) -> str:
    counts = _classify_color_counts(crop_bgr)
    total = sum(counts.values())
    if total <= 0:
        return ""
    name, best = max(counts.items(), key=lambda kv: kv[1])
    if best / float(total) < min_ratio:
        return ""
    return name


def _extract_upper_colors(
    crop_bgr: np.ndarray,
    *,
    min_primary: float = 0.22,
    min_secondary: float = 0.24,
) -> tuple[str, list[str]]:
    counts = _classify_color_counts(crop_bgr)
    total = sum(counts.values())
    if total <= 0:
        return "", []
    ranked = sorted(
        ((name, cnt / float(total)) for name, cnt in counts.items()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    selected: list[str] = []
    ratios: dict[str, float] = {}
    if ranked and ranked[0][1] >= min_primary:
        selected.append(ranked[0][0])
        ratios[ranked[0][0]] = ranked[0][1]
    if len(ranked) >= 2 and ranked[1][1] >= min_secondary:
        selected.append(ranked[1][0])
        ratios[ranked[1][0]] = ranked[1][1]
    if not selected:
        return "", []
    primary = selected[0]
    # Indoor white shirts often pick up gray shadow folds; prioritize white over gray when both meet threshold.
    if primary == "灰色" and "白色" in ratios and ratios["白色"] >= min_secondary:
        primary = "白色"
        selected = ["白色", *[c for c in selected if c != "白色"]]
    return primary, selected


def _top_colors(
    crop_bgr: np.ndarray, *, limit: int = 2, min_ratio: float = 0.18
) -> list[str]:
    counts = _classify_color_counts(crop_bgr)
    total = sum(counts.values())
    if total <= 0:
        return []
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return [name for name, cnt in ranked[:limit] if cnt / float(total) >= min_ratio]


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _is_near_person(
    pbox: list[float], obox: list[float], pad_frac: float = 0.15
) -> bool:
    if _box_iou(pbox, obox) > 0.02:
        return True
    pw = max(1.0, pbox[2] - pbox[0])
    ph = max(1.0, pbox[3] - pbox[1])
    ex1 = pbox[0] - pw * pad_frac
    ey1 = pbox[1] - ph * pad_frac
    ex2 = pbox[2] + pw * pad_frac
    ey2 = pbox[3] + ph * pad_frac
    ocx = (obox[0] + obox[2]) * 0.5
    ocy = (obox[1] + obox[3]) * 0.5
    if ex1 <= ocx <= ex2 and ey1 <= ocy <= ey2:
        return True
    pcx = (pbox[0] + pbox[2]) * 0.5
    pcy = (pbox[1] + pbox[3]) * 0.5
    return math.hypot(ocx - pcx, ocy - pcy) <= max(pw, ph) * 0.65


IMAGE_FEATURE_VERSION = 1


def extract_image_features(frame: np.ndarray) -> dict[str, Any]:
    """Extracts compact, compression-robust global image features (dHash + 2x2 HSV-L hist)."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return {
            "image_feature_version": IMAGE_FEATURE_VERSION,
            "dhash": "",
            "color_hist": [],
        }
    if frame.ndim == 2:
        bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    else:
        bgr = frame

    # 64-bit grayscale difference hash (9x8 -> 8x8 horizontal gradient comparisons)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small_gray = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small_gray[:, 1:] > small_gray[:, :-1]
    bits = diff.flatten()
    dhash_val = 0
    for bit in bits:
        dhash_val = (dhash_val << 1) | int(bool(bit))
    dhash = f"{dhash_val:016x}"

    # 2x2 spatial grid HSV-L histogram with soft chroma/achromatic weighting to avoid
    # hard-threshold cliff drift under JPEG compression: 8 hue + 4 value bins per cell = 48 dims
    compact = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(compact, cv2.COLOR_BGR2HSV).astype(np.float32)
    color_hist: list[float] = []
    for gy in (0, 32):
        for gx in (0, 32):
            cell = hsv[gy : gy + 32, gx : gx + 32]
            h_ch = cell[:, :, 0]
            s_ch = cell[:, :, 1]
            v_ch = cell[:, :, 2]
            # Smooth transition across saturation/value boundaries prevents JPEG drift spikes
            w_chroma = np.clip((s_ch - 25.0) / 40.0, 0.0, 1.0) * np.clip(
                (v_ch - 20.0) / 30.0, 0.0, 1.0
            )
            w_achro = 1.0 - w_chroma
            # Soft-bin hue across 8 circular bins
            h_pos = (h_ch / 180.0) * 8.0
            h_lo = np.floor(h_pos).astype(np.int32) % 8
            h_hi = (h_lo + 1) % 8
            h_frac = h_pos - np.floor(h_pos)
            h_bins = np.zeros(8, dtype=np.float32)
            np.add.at(h_bins, h_lo, w_chroma * (1.0 - h_frac))
            np.add.at(h_bins, h_hi, w_chroma * h_frac)
            # Soft-bin value across 4 luminance bins
            v_pos = np.clip((v_ch / 256.0) * 4.0, 0.0, 3.999)
            v_lo = np.floor(v_pos).astype(np.int32)
            v_hi = np.minimum(v_lo + 1, 3)
            v_frac = v_pos - v_lo
            v_bins = np.zeros(4, dtype=np.float32)
            np.add.at(v_bins, v_lo, w_achro * (1.0 - v_frac))
            np.add.at(v_bins, v_hi, w_achro * v_frac)
            cell_hist = np.concatenate([h_bins, v_bins])
            total = float(cell_hist.sum())
            if total > 0.0:
                cell_hist /= total
            color_hist.extend(round(float(x), 4) for x in cell_hist)

    return {
        "image_feature_version": IMAGE_FEATURE_VERSION,
        "dhash": dhash,
        "color_hist": color_hist,
    }


def describe_frame_visuals(
    frame: np.ndarray,
    detections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extracts structured bilingual visual tags, clothing colors, and object interactions."""
    t0 = time.perf_counter()
    h, w = frame.shape[:2]
    frame_area = max(1.0, float(w) * float(h))
    dets = detections or []

    objects: list[str] = []
    object_zh: list[str] = []
    colors: list[str] = []
    person_attributes: list[dict[str, Any]] = []

    upper_primary_tags: list[str] = []
    action_tags: list[str] = []
    lower_primary_tags: list[str] = []
    colored_object_tags: list[str] = []
    garment_extra_tags: list[str] = []
    primary_object_tags: list[str] = []
    alias_tags: list[str] = []

    persons: list[list[float]] = []
    phones: list[list[float]] = []
    bags: list[tuple[str, list[float]]] = []

    for det in dets:
        raw_box = det.get("box")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        x1 = float(np.clip(min(float(raw_box[0]), float(raw_box[2])), 0.0, float(w)))
        y1 = float(np.clip(min(float(raw_box[1]), float(raw_box[3])), 0.0, float(h)))
        x2 = float(np.clip(max(float(raw_box[0]), float(raw_box[2])), 0.0, float(w)))
        y2 = float(np.clip(max(float(raw_box[1]), float(raw_box[3])), 0.0, float(h)))
        if x2 <= x1 or y2 <= y1:
            continue
        box = [x1, y1, x2, y2]

        label = str(det.get("label", "")).strip().lower()
        if not label:
            continue

        raw_score = det.get("score")
        score: float | None = None
        if raw_score is not None:
            try:
                parsed = float(raw_score)
                if math.isfinite(parsed):
                    score = parsed
            except (TypeError, ValueError):
                score = None

        if score is not None:
            if label == "person":
                if score < 0.25:
                    continue
            elif label == "cell phone":
                if score < 0.20:
                    continue
            else:
                if score < 0.42:
                    continue
                if (
                    label not in LARGE_VEHICLE_LABELS
                    and ((x2 - x1) * (y2 - y1)) / frame_area >= 0.35
                    and score < 0.85
                ):
                    continue

        primary_zh, aliases = _translate_label(label)
        objects.append(label)
        object_zh.append(primary_zh)
        primary_object_tags.append(primary_zh)
        alias_tags.extend(a for a in aliases if a != primary_zh)

        if label == "person":
            persons.append(box)
        elif label == "cell phone":
            phones.append(box)
        elif label in BAG_LABELS:
            bags.append((label, box))

        if label in COLORABLE_OBJECTS:
            obj_crop = _inset_crop(
                frame, x1, y1, x2, y2, pad_x_frac=0.18, pad_y_frac=0.18
            )
            obj_color = extract_dominant_color(obj_crop, min_ratio=0.25)
            if obj_color:
                colors.append(obj_color)
                colored_object_tags.append(f"{obj_color}{primary_zh}")

    # Analyze each person's upper/lower garment colors and nearby phones/bags
    for pbox in persons:
        px1, py1, px2, py2 = pbox
        ph = max(1.0, py2 - py1)
        upper_crop = _inset_crop(
            frame,
            px1,
            py1 + ph * 0.22,
            px2,
            py1 + ph * 0.56,
            pad_x_frac=0.22,
            pad_y_frac=0.06,
        )
        lower_crop = _inset_crop(
            frame,
            px1,
            py1 + ph * 0.56,
            px2,
            py1 + ph * 0.90,
            pad_x_frac=0.24,
            pad_y_frac=0.06,
        )
        upper_color, upper_colors = _extract_upper_colors(
            upper_crop, min_primary=0.22, min_secondary=0.24
        )
        lower_color = extract_dominant_color(lower_crop, min_ratio=0.22)

        has_phone = any(_is_near_person(pbox, phone_box) for phone_box in phones)
        person_bags = [bl for bl, bbox in bags if _is_near_person(pbox, bbox)]
        has_bag = bool(person_bags)

        for uc in upper_colors:
            colors.append(uc)
            upper_primary_tags.append(f"{uc}上衣")
            garment_extra_tags.append(f"{uc}衣服")
            short = COLOR_SHORT.get(uc)
            if short:
                alias_tags.append(f"{short}衣")
        if lower_color:
            colors.append(lower_color)
            lower_primary_tags.append(f"{lower_color}裤子")
            garment_extra_tags.append(f"{lower_color}下装")
            short = COLOR_SHORT.get(lower_color)
            if short:
                alias_tags.append(f"{short}裤")
        if has_phone:
            action_tags.append("手持手机")
            alias_tags.append("拿手机")
            primary_object_tags.append("手机")
        for bl in person_bags:
            action_tags.append(BAG_LABELS[bl])

        person_attributes.append(
            {
                "upper_color": upper_color,
                "lower_color": lower_color,
                "has_phone": has_phone,
                "has_bag": has_bag,
                "box": [round(v, 1) for v in pbox],
            }
        )

    objects = _dedup(objects)
    object_zh = _dedup(object_zh)
    colors = _dedup(colors)
    tags = _dedup(
        [
            *upper_primary_tags,
            *action_tags,
            *lower_primary_tags,
            *colored_object_tags,
            *garment_extra_tags,
            *primary_object_tags,
            *alias_tags,
        ]
    )

    # Global fallback when no detections survived filtering (e.g. large_only or missing weights)
    if not objects:
        center_crop = _inset_crop(
            frame, 0.0, 0.0, float(w), float(h), pad_x_frac=0.15, pad_y_frac=0.15
        )
        g_colors = _top_colors(center_crop, limit=2, min_ratio=0.22)
        colors = _dedup(g_colors)
        gray_mean = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        tone = (
            "画面偏亮"
            if gray_mean >= 175
            else ("画面偏暗" if gray_mean <= 65 else "光线适中")
        )
        tags = _dedup([*colors, tone])
        color_part = "、".join(colors) if colors else "未识别主色"
        caption = f"未检出明确目标（主色调：{color_part}，{tone}）"
    else:
        parts: list[str] = []
        if person_attributes:
            p_descs: list[str] = []
            for pa in person_attributes[:3]:
                attrs: list[str] = []
                if pa["upper_color"]:
                    attrs.append(f"穿{pa['upper_color']}上衣")
                if pa["lower_color"]:
                    attrs.append(f"{pa['lower_color']}下装")
                if pa["has_phone"]:
                    attrs.append("疑似手持手机")
                if pa["has_bag"]:
                    attrs.append("随身带包")
                if attrs:
                    p_descs.append("、".join(attrs))
            detail = f"（{'；'.join(p_descs)}）" if p_descs else ""
            parts.append(f"画面中可见{len(person_attributes)}人{detail}")
        if object_zh:
            parts.append(f"可见物体：{'、'.join(object_zh[:8])}")
        caption = "，".join(parts) if parts else "画面已建立视觉特征索引"

    img_features = extract_image_features(frame)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "objects": objects,
        "object_zh": object_zh,
        "colors": colors,
        "person_attributes": person_attributes,
        "tags": tags,
        "caption": caption,
        "image_feature_version": img_features["image_feature_version"],
        "dhash": img_features["dhash"],
        "color_hist": img_features["color_hist"],
        "latency_ms": latency_ms,
    }
