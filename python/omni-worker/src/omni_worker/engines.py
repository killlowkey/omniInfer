import ast
import base64
import ipaddress
import json
import logging
import math
import os
import re
import runpy
import socket
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from threading import Lock, RLock, local
from typing import Any, ClassVar
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np

from .hal import DOMESTIC_ENGINE_META, probe_engine_sdk
from .schemas import AlgorithmSpec, Result

Data = dict[str, Any]

SAFE_PLUGIN_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

ALLOWED_PLUGIN_MODULES: frozenset[str] = frozenset(
    {
        "math",
        "typing",
        "collections",
        "dataclasses",
        "enum",
        "functools",
        "itertools",
        "json",
        "re",
        "statistics",
        "threading",
        "time",
        "cv2",
        "numpy",
        "scipy",
        "PIL",
    }
)
ALLOWED_OMNI_ENGINE_SYMBOLS: frozenset[str] = frozenset(
    {
        "AlgorithmPlugin",
        "Data",
        "IoUTracker",
        "OnnxEngine",
        "PALETTE",
        "annotate_frame",
        "decode",
        "encode",
        "extract_frame",
        "filter_detections",
        "find_default_onnx_weight",
        "resolve_weight_path",
        "should_annotate",
    }
)
ALLOWED_OMNI_SCHEMA_SYMBOLS: frozenset[str] = frozenset(
    {"AlgorithmSpec", "Detection", "Result"}
)
FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "importlib",
        "builtins",
        "runpy",
        "subprocess",
        "shutil",
        "socket",
        "ctypes",
        "pty",
        "pathlib",
        "http",
        "urllib",
        "httpx",
        "pickle",
    }
)
FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        "breakpoint",
        "input",
    }
)
FORBIDDEN_ATTRS: frozenset[str] = (
    FORBIDDEN_CALLS
    | FORBIDDEN_IMPORTS
    | frozenset(
        {
            "__builtins__",
            "__subclasses__",
            "__globals__",
            "__code__",
            "__loader__",
            "__spec__",
        }
    )
)

ALLOWED_KEY_ENVS: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "VLLM_API_KEY",
        "SGLANG_API_KEY",
        "OLLAMA_API_KEY",
        "LMDEPLOY_API_KEY",
        "XINFERENCE_API_KEY",
        "MINDIE_API_KEY",
        "TRTLLM_API_KEY",
        "LLAMACPP_API_KEY",
        "DEEPSEEK_API_KEY",
        "DASHSCOPE_API_KEY",
        "ZHIPU_API_KEY",
        "ARK_API_KEY",
        "MOONSHOT_API_KEY",
        "SILICONFLOW_API_KEY",
        "SPARK_API_KEY",
    }
)

BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {"metadata.google.internal", "metadata.goog", "instance-data"}
)

NATIVE_VENDOR_EPS: dict[str, frozenset[str]] = {
    "ascend_cann": frozenset({"CANNExecutionProvider"}),
    "tensorrt": frozenset({"TensorrtExecutionProvider"}),
    "openvino": frozenset({"OpenVINOExecutionProvider"}),
    "hygon_dcu": frozenset({"MIGraphXExecutionProvider"}),
}

PALETTE = [
    (56, 132, 244),
    (52, 199, 89),
    (255, 149, 0),
    (255, 59, 48),
    (175, 82, 222),
    (0, 199, 190),
    (255, 204, 0),
    (90, 200, 250),
]


def env_truthy(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def validate_key_env(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or not ENV_NAME_RE.match(cleaned):
        raise ValueError("invalid key_env name")
    if cleaned in ALLOWED_KEY_ENVS or cleaned.startswith("OMNI_EXT_KEY_"):
        return cleaned
    raise ValueError(f"disallowed key_env: {cleaned}")


BLOCKED_METADATA_IPS: frozenset[ipaddress.IPv4Address | ipaddress.IPv6Address] = (
    frozenset(
        {
            ipaddress.ip_address("169.254.169.254"),
            ipaddress.ip_address("100.100.100.200"),
            ipaddress.ip_address("fd00:ec2::254"),
        }
    )
)


def _check_ip_allowed(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address, allow_private: bool
) -> None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        ip in BLOCKED_METADATA_IPS
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
        or ip.is_reserved
    ):
        raise ValueError("blocked link-local, metadata, or reserved IP address")
    if not allow_private and not ip.is_global:
        raise ValueError("blocked non-global IP address")


def validate_external_url(
    url: str,
    *,
    allow_private: bool | None = None,
    allowed_schemes: tuple[str, ...] = ("http", "https"),
    reject_query_fragment: bool = True,
) -> str:
    if not url or not url.strip():
        raise ValueError("URL is required")
    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() not in allowed_schemes:
        raise ValueError("unsupported URL scheme")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URL credentials are not allowed")
    if reject_query_fragment and (parsed.query or parsed.fragment):
        raise ValueError("URL query and fragment are not allowed")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("URL hostname is required")
    if host in BLOCKED_METADATA_HOSTS:
        raise ValueError("blocked metadata hostname")

    private_ok = (
        env_truthy("OMNI_ALLOW_PRIVATE_URLS", default=True)
        if allow_private is None
        else allow_private
    )

    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    host_no_zone = host.split("%", 1)[0]
    try:
        ips.append(ipaddress.ip_address(host_no_zone))
    except ValueError:
        if host == "localhost" or host.endswith(".localhost"):
            ips.append(ipaddress.ip_address("127.0.0.1"))
            ips.append(ipaddress.ip_address("::1"))
        else:
            try:
                infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
                for info in infos:
                    sockaddr = info[4]
                    if sockaddr:
                        addr_str = str(sockaddr[0]).split("%", 1)[0]
                        ips.append(ipaddress.ip_address(addr_str))
            except OSError:
                # Allow unresolvable hostnames to be handled at request time (e.g. mocked tests)
                pass

    for ip in ips:
        _check_ip_allowed(ip, private_ok)

    return url.strip()


def weights_dir() -> Path:
    folder = Path(os.getenv("OMNI_WEIGHTS_DIR", "weights"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def plugins_dir() -> Path:
    folder = Path(os.getenv("OMNI_PLUGIN_DIR", "plugins/algorithms"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def resolve_weight_path(path_str: str | None) -> Path:
    if not path_str or not path_str.strip():
        raise ValueError("model weight path required")
    raw = path_str.strip()
    if "\x00" in raw:
        raise ValueError("invalid weight path")

    base = weights_dir().resolve()
    allow_external = env_truthy("OMNI_ALLOW_EXTERNAL_WEIGHTS", default=False)
    candidate = Path(raw)

    if candidate.is_absolute():
        resolved = candidate.resolve()
        if resolved.is_relative_to(base):
            if resolved.is_file():
                return resolved
            raise ValueError(f"weight file not found: {path_str}")
        if allow_external:
            if resolved.is_file():
                return resolved
            raise ValueError(f"weight file not found: {path_str}")
        raise ValueError("weight path outside weights directory")

    # Relative path: check against weights_dir (handling optional leading "weights/")
    candidates: list[Path] = []
    if candidate.parts and candidate.parts[0] == "weights" and len(candidate.parts) > 1:
        candidates.append(base / Path(*candidate.parts[1:]))
    candidates.append(base / candidate)

    escaped = False
    for target in candidates:
        resolved = target.resolve()
        if not resolved.is_relative_to(base):
            escaped = True
            continue
        if resolved.is_file():
            return resolved

    if allow_external:
        ext_resolved = candidate.resolve()
        if ext_resolved.is_file():
            return ext_resolved

    if escaped:
        raise ValueError("weight path escapes weights directory")
    raise ValueError(f"weight file not found: {path_str}")


def find_default_onnx_weight() -> Path | None:
    folder = weights_dir()
    for preferred in ("yolo11s.onnx", "yolov8n.onnx", "yolo11n.onnx"):
        p = folder / preferred
        if p.is_file():
            return p
    for p in sorted(folder.glob("*.onnx")):
        if p.is_file():
            return p
    return None


def _parse_embedded_names(raw: str | None) -> dict[int, str]:
    if not raw:
        return {}
    try:
        parsed = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        return {}
    if isinstance(parsed, dict):
        return {int(k): str(v) for k, v in parsed.items()}
    if isinstance(parsed, list):
        return {i: str(v) for i, v in enumerate(parsed)}
    return {}


def _ascii_hud(text: str) -> str:
    cleaned = text.replace("·", "|").replace("×", "x")
    return cleaned.encode("ascii", errors="ignore").decode("ascii").strip()


def _letterbox(
    frame: np.ndarray, target_w: int, target_h: int
) -> tuple[np.ndarray, float, int, int]:
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = (
        cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w, new_h) != (w, h)
        else frame
    )
    if (new_w, new_h) == (target_w, target_h):
        return resized, scale, 0, 0
    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0
    top = round(pad_h - 0.1)
    bottom = target_h - new_h - top
    left = round(pad_w - 0.1)
    right = target_w - new_w - left
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, left, top


def _nms_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    conf_thres: float,
    iou_thres: float = 0.45,
    max_det: int = 100,
) -> list[tuple[float, float, float, float, float, int]]:
    if len(boxes) == 0:
        return []
    max_wh = 7680.0
    offsets = class_ids.astype(np.float32) * max_wh
    xywh = np.column_stack(
        [
            boxes[:, 0] + offsets,
            boxes[:, 1] + offsets,
            np.maximum(0.0, boxes[:, 2] - boxes[:, 0]),
            np.maximum(0.0, boxes[:, 3] - boxes[:, 1]),
        ]
    )
    indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf_thres, iou_thres)
    if len(indices) == 0:
        return []
    flat = np.asarray(indices).reshape(-1)
    ordered = flat[np.argsort(-scores[flat])][:max_det]
    return [
        (
            float(boxes[i, 0]),
            float(boxes[i, 1]),
            float(boxes[i, 2]),
            float(boxes[i, 3]),
            float(scores[i]),
            int(class_ids[i]),
        )
        for i in ordered
    ]


def decode(image: str) -> np.ndarray:
    if not isinstance(image, str) or not image.strip():
        raise ValueError("image is required")
    payload = image.split(",")[-1].strip()
    if not payload:
        raise ValueError("empty image payload")
    raw = base64.b64decode(payload, validate=True)
    if not raw:
        raise ValueError("empty image payload")
    try:
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("invalid image") from exc
    if frame is None:
        raise ValueError("invalid JPEG")
    return frame


def encode_jpeg_bytes(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def encode(frame: np.ndarray, quality: int = 86) -> str:
    return base64.b64encode(encode_jpeg_bytes(frame, quality)).decode()


def extract_frame(data: Data, *, required: bool = True) -> np.ndarray | None:
    """Zero-copy fast path for in-process stream frames; falls back to Base64 decode."""
    raw_frame = data.get("_frame")
    if isinstance(raw_frame, np.ndarray):
        return raw_frame
    image = data.get("image")
    if isinstance(image, str) and image.strip():
        return decode(image)
    if required:
        raise ValueError("image is required")
    return None


def _iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _line_side(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


class IoUTracker:
    """Lightweight industrial multi-object tracker assigning persistent track_id, dwell time, and optional tripwire crossing."""

    def __init__(
        self,
        iou_threshold: float = 0.28,
        max_age_sec: float = 2.5,
        ema_alpha: float = 0.6,
        center_dist_factor: float = 1.6,
    ):
        self.iou_threshold = iou_threshold
        self.max_age_sec = max_age_sec
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        self.center_dist_factor = max(0.0, float(center_dist_factor))
        self.next_id = 1
        self.tracks: dict[int, dict[str, Any]] = {}

    @staticmethod
    def _predict_box(
        tr: dict[str, Any], now: float
    ) -> tuple[list[float], float, float]:
        box = tr["box"]
        cx, cy = tr.get("center", ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5))
        vx, vy = tr.get("velocity", (0.0, 0.0))
        dt = max(0.0, min(1.0, now - float(tr["seen"])))
        dx, dy = vx * dt, vy * dt
        return (
            [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy],
            cx + dx,
            cy + dy,
        )

    def update(
        self,
        detections: list[Data],
        now_ts: float | None = None,
        *,
        tripwire: dict[str, Any] | None = None,
        frame_width: int = 0,
        frame_height: int = 0,
    ) -> list[Data]:
        now = time.monotonic() if now_ts is None else now_ts
        expired = [
            tid
            for tid, tr in self.tracks.items()
            if now - tr["seen"] > self.max_age_sec
        ]
        for tid in expired:
            del self.tracks[tid]

        line_pts: tuple[float, float, float, float] | None = None
        want_dir = "both"
        if tripwire and isinstance(tripwire.get("points"), list):
            pts = tripwire["points"]
            if len(pts) == 2 and all(
                isinstance(p, (list, tuple)) and len(p) == 2 for p in pts
            ):
                fw = float(max(1, frame_width))
                fh = float(max(1, frame_height))
                line_pts = (
                    float(pts[0][0]) * fw,
                    float(pts[0][1]) * fh,
                    float(pts[1][0]) * fw,
                    float(pts[1][1]) * fh,
                )
                want_dir = str(tripwire.get("direction") or "both")

        ordered = sorted(
            detections, key=lambda d: float(d.get("score", 0.0)), reverse=True
        )
        matched_tracks: set[int] = set()
        out: list[Data] = []
        for det in ordered:
            box = [float(v) for v in det["box"]]
            bw = max(1.0, box[2] - box[0])
            bh = max(1.0, box[3] - box[1])
            cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
            det_area = bw * bh
            raw_score = float(det.get("score", 0.0))
            label = str(det["label"])

            best_tid: int | None = None
            best_iou = self.iou_threshold
            best_dist_tid: int | None = None
            best_dist = float("inf")

            for tid, tr in self.tracks.items():
                if tid in matched_tracks or tr["label"] != label:
                    continue
                pred_box, pred_cx, pred_cy = self._predict_box(tr, now)
                iou_val = max(_iou(box, tr["box"]), _iou(box, pred_box))
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_tid = tid
                elif best_tid is None and self.center_dist_factor > 0.0:
                    tr_box = tr["box"]
                    tr_w = max(1.0, tr_box[2] - tr_box[0])
                    tr_h = max(1.0, tr_box[3] - tr_box[1])
                    tr_area = tr_w * tr_h
                    area_ratio = det_area / max(1.0, tr_area)
                    if 0.25 <= area_ratio <= 4.0:
                        ref_size = max(bw, bh, tr_w, tr_h)
                        if ref_size <= 200.0:
                            dist = math.hypot(cx - pred_cx, cy - pred_cy)
                            max_dist = max(
                                12.0, min(160.0, ref_size * self.center_dist_factor)
                            )
                            if dist <= max_dist and dist < best_dist:
                                best_dist = dist
                                best_dist_tid = tid

            if best_tid is None and best_dist_tid is not None:
                best_tid = best_dist_tid

            crossed = False
            cross_dir: str | None = None
            if best_tid is None:
                best_tid = self.next_id
                self.next_id += 1
                self.tracks[best_tid] = {
                    "box": box,
                    "center": (cx, cy),
                    "velocity": (0.0, 0.0),
                    "ema_score": raw_score,
                    "label": label,
                    "first_seen": now,
                    "seen": now,
                }
                smoothed_score = raw_score
            else:
                tr = self.tracks[best_tid]
                prev_cx, prev_cy = tr.get("center", (cx, cy))
                dt = now - float(tr["seen"])
                if line_pts is not None:
                    ax, ay, bx, by = line_pts
                    s1 = _line_side(prev_cx, prev_cy, ax, ay, bx, by)
                    s2 = _line_side(cx, cy, ax, ay, bx, by)
                    if (s1 < 0.0 < s2) or (s1 > 0.0 > s2):
                        d_name = "a_to_b" if s1 < 0.0 < s2 else "b_to_a"
                        if want_dir == "both" or want_dir == d_name:
                            crossed = True
                            cross_dir = d_name
                if dt > 1e-4:
                    inst_vx = max(-2000.0, min(2000.0, (cx - prev_cx) / dt))
                    inst_vy = max(-2000.0, min(2000.0, (cy - prev_cy) / dt))
                    pvx, pvy = tr.get("velocity", (0.0, 0.0))
                    if pvx == 0.0 and pvy == 0.0:
                        tr["velocity"] = (inst_vx, inst_vy)
                    else:
                        tr["velocity"] = (
                            0.5 * pvx + 0.5 * inst_vx,
                            0.5 * pvy + 0.5 * inst_vy,
                        )
                prev_ema = float(tr.get("ema_score", raw_score))
                smoothed_score = (
                    self.ema_alpha * raw_score + (1.0 - self.ema_alpha) * prev_ema
                )
                tr["ema_score"] = smoothed_score
                tr["box"] = box
                tr["center"] = (cx, cy)
                tr["seen"] = now
            matched_tracks.add(best_tid)
            item = dict(det)
            item["score"] = round(float(smoothed_score), 4)
            item["track_id"] = best_tid
            item["dwell_sec"] = round(
                max(0.0, now - self.tracks[best_tid]["first_seen"]), 2
            )
            if crossed:
                item["crossed_line"] = True
                item["cross_direction"] = cross_dir
            out.append(item)
        return out


def _parse_polygon(
    raw: Any, width: int, height: int
) -> tuple[tuple[float, float, float, float] | None, np.ndarray | None]:
    if not isinstance(raw, list) or not raw:
        return None, None
    if len(raw) == 4 and all(isinstance(v, (int, float)) for v in raw):
        rx1, ry1, rx2, ry2 = (float(v) for v in raw)
        return (min(rx1, rx2), min(ry1, ry2), max(rx1, rx2), max(ry1, ry2)), None
    if len(raw) >= 3 and all(
        isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in raw
    ):
        poly = np.array(
            [[float(pt[0]) * width, float(pt[1]) * height] for pt in raw],
            dtype=np.float32,
        )
        return None, poly
    return None, None


def filter_detections(
    detections: list[Data],
    width: int,
    height: int,
    classes: list[str] | None = None,
    roi: list[Any] | None = None,
    exclude_rois: list[Any] | None = None,
) -> list[Data]:
    allowed = {c.strip().lower() for c in classes if c.strip()} if classes else None
    bbox_roi, poly = _parse_polygon(roi, width, height) if roi else (None, None)

    excludes: list[
        tuple[tuple[float, float, float, float] | None, np.ndarray | None]
    ] = []
    if exclude_rois:
        for ex in exclude_rois:
            eb, ep = _parse_polygon(ex, width, height)
            if eb is not None or ep is not None:
                excludes.append((eb, ep))

    out: list[Data] = []
    for det in detections:
        if allowed and str(det["label"]).lower() not in allowed:
            continue
        x1, y1, x2, y2 = [float(v) for v in det["box"]]
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        nx, ny = cx / max(1, width), cy / max(1, height)
        if bbox_roi is not None and not (
            bbox_roi[0] <= nx <= bbox_roi[2] and bbox_roi[1] <= ny <= bbox_roi[3]
        ):
            continue
        if poly is not None and cv2.pointPolygonTest(poly, (cx, cy), False) < 0:
            continue
        excluded = False
        for eb, ep in excludes:
            if eb is not None and (eb[0] <= nx <= eb[2] and eb[1] <= ny <= eb[3]):
                excluded = True
                break
            if ep is not None and cv2.pointPolygonTest(ep, (cx, cy), False) >= 0:
                excluded = True
                break
        if excluded:
            continue
        out.append(det)
    return out


def should_annotate(data: Data, spec: AlgorithmSpec) -> bool:
    explicit = data.get("annotate")
    if explicit is not None:
        return bool(explicit)
    return bool(spec.annotate)


_should_annotate = should_annotate


def _resolve_threshold(data: Data, spec: AlgorithmSpec, default: float = 0.25) -> float:
    raw = data.get("threshold")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(0.0, min(1.0, float(raw)))
    return float(spec.threshold) if spec.threshold is not None else default


PERSON_LABELS: frozenset[str] = frozenset(
    {
        "person",
        "human",
        "pedestrian",
        "worker",
        "people",
        "helmet_ok",
        "vest_ok",
        "man",
        "woman",
        "child",
    }
)
ALERT_LABELS: frozenset[str] = frozenset(
    {"no_helmet", "no_vest", "fire", "smoke", "defect", "scratch", "surface_anomaly"}
)


def _box_color_rgb(label: str) -> tuple[int, int, int]:
    low = label.strip().lower()
    if low in ALERT_LABELS or low.startswith("no_"):
        return (239, 68, 68)
    if low in PERSON_LABELS or "person" in low or "worker" in low:
        return (16, 185, 129)
    return PALETTE[sum(ord(ch) for ch in label) % len(PALETTE)]


def annotate_frame(
    frame: np.ndarray,
    detections: list[Data],
    roi: list[Any] | None = None,
    hud_text: str | None = None,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Optional ROI overlay
    if roi:
        overlay = canvas.copy()
        if len(roi) == 4 and all(isinstance(v, (int, float)) for v in roi):
            p1 = (int(float(roi[0]) * w), int(float(roi[1]) * h))
            p2 = (int(float(roi[2]) * w), int(float(roi[3]) * h))
            cv2.rectangle(overlay, p1, p2, (255, 149, 0), -1)
            cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0, canvas)
            cv2.rectangle(canvas, p1, p2, (255, 149, 0), 2, cv2.LINE_AA)
        elif len(roi) >= 3 and all(
            isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in roi
        ):
            pts = np.array(
                [[int(float(pt[0]) * w), int(float(pt[1]) * h)] for pt in roi],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, [pts], (255, 149, 0))
            cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)
            cv2.polylines(canvas, [pts], True, (255, 149, 0), 2, cv2.LINE_AA)

    thickness = max(2, round(min(h, w) / 360))
    font_scale = max(0.45, min(0.7, min(h, w) / 960))
    for det in detections:
        x1, y1, x2, y2 = [round(float(v)) for v in det["box"]]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        label = str(det["label"])
        score = float(det["score"])
        color = _box_color_rgb(label)
        bgr = (color[2], color[1], color[0])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, thickness, cv2.LINE_AA)
        # Draw corner accent ticks for high visual clarity
        tick = max(6, min(18, min(bw, bh) // 4))
        tick_t = thickness + 1
        for px, py, dx, dy in (
            (x1, y1, tick, tick),
            (x2, y1, -tick, tick),
            (x1, y2, tick, -tick),
            (x2, y2, -tick, -tick),
        ):
            cv2.line(canvas, (px, py), (px + dx, py), bgr, tick_t, cv2.LINE_AA)
            cv2.line(canvas, (px, py), (px, py + dy), bgr, tick_t, cv2.LINE_AA)
        tid = det.get("track_id")
        dwell = det.get("dwell_sec")
        parts: list[str] = []
        if tid is not None:
            parts.append(f"#{tid}")
        parts.append(label)
        parts.append(f"{score * 100:.0f}%")
        if isinstance(dwell, (int, float)) and dwell > 0:
            parts.append(f"{float(dwell):.1f}s")
        parts.append(f"{bw}x{bh}")
        raw_caption = " ".join(parts)
        caption = _ascii_hud(raw_caption) or f"{score * 100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(
            caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        top = max(th + 8, y1)
        cv2.rectangle(
            canvas,
            (x1, top - th - 8),
            (min(w - 1, x1 + tw + 10), top),
            bgr,
            -1,
        )
        cv2.putText(
            canvas,
            caption,
            (x1 + 5, top - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    if hud_text:
        safe_hud = _ascii_hud(hud_text)
        if safe_hud:
            (hw, _), _ = cv2.getTextSize(safe_hud, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(
                canvas,
                (10, 10),
                (min(w - 10, 26 + hw), 38),
                (22, 24, 29),
                -1,
            )
            cv2.putText(
                canvas,
                safe_hud,
                (18, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (240, 244, 248),
                1,
                cv2.LINE_AA,
            )
    return canvas


def _decode_yolo_outputs(
    raw: np.ndarray, conf_thres: float, iou_thres: float = 0.45, max_det: int = 100
) -> list[tuple[float, float, float, float, float, int]]:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"unsupported detection output shape: {tuple(raw.shape)}")

    rows, cols = arr.shape
    # Format 1: End-to-end NMS output [N, 6] -> [x1, y1, x2, y2, score, cls]
    if cols == 6:
        kept = arr[arr[:, 4] >= conf_thres]
        if kept.shape[0] == 0:
            return []
        order = np.argsort(-kept[:, 4])[:max_det]
        return [
            (
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                int(row[5]),
            )
            for row in kept[order]
        ]

    # Format 2: YOLOv8 / YOLO11 [4 + C, N] where rows < cols (e.g. 84 x 8400)
    if rows >= 5 and rows < cols:
        preds = arr.T
        class_scores = preds[:, 4:]
        max_scores = class_scores.max(axis=1)
        mask = max_scores >= conf_thres
        if not np.any(mask):
            return []
        cand_preds = preds[mask]
        cand_class_scores = cand_preds[:, 4:]
        class_ids = np.argmax(cand_class_scores, axis=1)
        scores = max_scores[mask]
        xywh = cand_preds[:, :4]
        half_w = xywh[:, 2] * 0.5
        half_h = xywh[:, 3] * 0.5
        boxes = np.column_stack(
            [
                xywh[:, 0] - half_w,
                xywh[:, 1] - half_h,
                xywh[:, 0] + half_w,
                xywh[:, 1] + half_h,
            ]
        )
        return _nms_xyxy(boxes, scores, class_ids, conf_thres, iou_thres, max_det)

    # Format 3: YOLOv5 / YOLOX [N, 5 + C] (cx, cy, w, h, obj, cls...)
    if cols > 6:
        # Reduce first to avoid allocating an N x C product for rejected anchors.
        # Retain the original multiplication order for negative objectness and ties.
        obj = arr[:, 4]
        if np.any(obj < 0):
            max_scores = (arr[:, 5:] * obj[:, None]).max(axis=1)
        else:
            max_scores = arr[:, 5:].max(axis=1) * obj
        mask = max_scores >= conf_thres
        if not np.any(mask):
            return []
        candidates = arr[mask]
        cand_class_scores = candidates[:, 5:] * candidates[:, 4:5]
        class_ids = np.argmax(cand_class_scores, axis=1)
        scores = max_scores[mask]
        xywh = candidates[:, :4]
        half_w = xywh[:, 2] * 0.5
        half_h = xywh[:, 3] * 0.5
        boxes = np.column_stack(
            [
                xywh[:, 0] - half_w,
                xywh[:, 1] - half_h,
                xywh[:, 0] + half_w,
                xywh[:, 1] + half_h,
            ]
        )
        return _nms_xyxy(boxes, scores, class_ids, conf_thres, iou_thres, max_det)

    raise ValueError(f"unsupported detection shape: {tuple(arr.shape)}")


class InferenceEngine(ABC):
    def __init__(self, spec: AlgorithmSpec):
        self.spec = spec

    def close(self) -> None:
        pass

    @abstractmethod
    def infer(self, data: Data) -> Data: ...

    def infer_batch(self, items: list[Data]) -> list[Data]:
        return [self.infer(item) for item in items]


class AlgorithmPlugin(InferenceEngine):
    name: str
    title: str = ""
    category: str = ""
    description: str = ""
    scene: str = ""
    outputs: ClassVar[list[str]] = []
    supported_labels: ClassVar[list[str]] = []
    default_vlm_prompt: str = ""
    recommended_sample: str = ""
    requires_base_model: bool = False
    supports_raw_frame: bool = False
    version: str = "1.0.0"
    params_schema: ClassVar[dict[str, Any]] = {}


def _select_ort_providers(device: str, available: list[str]) -> list[str]:
    dev = (device or "auto").lower()
    if dev == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise ValueError("CUDAExecutionProvider unavailable on this worker")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if dev == "tensorrt":
        if "TensorrtExecutionProvider" in available:
            return [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        return ["CPUExecutionProvider"]
    if dev == "ascend":
        if "CANNExecutionProvider" in available:
            return ["CANNExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if dev == "directml":
        if "DmlExecutionProvider" in available:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if dev == "openvino":
        if "OpenVINOExecutionProvider" in available:
            return ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if dev in ("", "cpu"):
        return ["CPUExecutionProvider"]
    if dev == "auto":
        order = [
            "CUDAExecutionProvider",
            "CANNExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "MIGraphXExecutionProvider",
            "CPUExecutionProvider",
        ]
        chosen = [p for p in order if p in available]
        return chosen or ["CPUExecutionProvider"]
    # Domestic/custom device tags gracefully fall back to CPU ORT when in compat mode
    if dev in (
        "rknn",
        "sophgo",
        "cambricon",
        "bpu",
        "musa",
        "metax",
        "hygon",
        "kunlun",
    ):
        return ["CPUExecutionProvider"]
    raise ValueError(f"unsupported device: {device}")


@dataclass(frozen=True)
class _SharedOrtEntry:
    session: Any
    active_providers: tuple[str, ...]
    embedded_names: dict[int, str]
    input_type: str
    input_name: str
    input_h: int
    input_w: int
    batch_dim: Any
    input_shape: tuple[int, ...]
    actual_precision: str


_SHARED_ORT_LOCK = Lock()
_SHARED_ORT_SESSIONS: OrderedDict[
    tuple[str, int, int, tuple[str, ...]], _SharedOrtEntry
] = OrderedDict()
_SHARED_ORT_BUILD_LOCKS: dict[tuple[str, int, int, tuple[str, ...]], Lock] = {}
_SHARED_ORT_MAX = 8


def clear_shared_onnx_sessions(path: Path | None = None) -> None:
    """Evicts cached shared ONNX Runtime sessions (all, or matching a specific weight path)."""
    target = str(path.resolve()) if path is not None else None
    with _SHARED_ORT_LOCK:
        if target is None:
            _SHARED_ORT_SESSIONS.clear()
            return
        for key in [k for k in _SHARED_ORT_SESSIONS if k[0] == target]:
            _SHARED_ORT_SESSIONS.pop(key, None)


def get_cached_onnx_weight_meta(path: Path) -> tuple[dict[int, str], list[int]] | None:
    """Returns cached (embedded_names, input_shape) if an ONNX session for `path` is already loaded."""
    try:
        resolved = str(path.resolve())
        stat = path.stat()
    except OSError:
        return None
    with _SHARED_ORT_LOCK:
        for (p, mtime_ns, size, _), entry in _SHARED_ORT_SESSIONS.items():
            if p == resolved and mtime_ns == stat.st_mtime_ns and size == stat.st_size:
                return dict(entry.embedded_names), list(entry.input_shape)
    return None


def _build_shared_ort_entry(
    model_path: Path, providers: list[str]
) -> _SharedOrtEntry:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True
    if providers and providers[0] == "CPUExecutionProvider":
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        raw_threads = os.getenv("OMNI_ORT_INTRA_THREADS", "").strip()
        if raw_threads.isdigit() and int(raw_threads) > 0:
            opts.intra_op_num_threads = int(raw_threads)
        else:
            cpu_n = os.cpu_count() or 4
            raw_workers = os.getenv("OMNI_INFER_WORKERS", "").strip()
            infer_workers = (
                int(raw_workers)
                if raw_workers.isdigit() and int(raw_workers) > 0
                else max(1, min(4, cpu_n // 4))
            )
            opts.intra_op_num_threads = max(1, min(8, cpu_n // max(1, infer_workers)))
        raw_spin = os.getenv("OMNI_ORT_ALLOW_SPINNING", "").strip()
        if raw_spin in ("0", "1"):
            opts.add_session_config_entry("session.intra_op.allow_spinning", raw_spin)
            opts.add_session_config_entry("session.inter_op.allow_spinning", raw_spin)
    session: Any = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=providers
    )
    active_providers = tuple(session.get_providers())
    meta_map = session.get_modelmeta().custom_metadata_map
    embedded_names = _parse_embedded_names(meta_map.get("names"))
    inp_meta = session.get_inputs()[0]
    inp_type = str(getattr(inp_meta, "type", "")).lower()
    input_name = str(inp_meta.name)
    shape = list(inp_meta.shape)
    if len(shape) != 4:
        raise ValueError(
            f"unsupported ONNX input shape (expected 4D NCHW): {tuple(shape)}"
        )
    input_h = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 640
    input_w = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else 640
    batch_dim: Any = shape[0]
    input_shape = tuple(d if isinstance(d, int) else -1 for d in shape)
    if "float16" in inp_type:
        actual_precision = "fp16"
    elif "int8" in inp_type or "uint8" in inp_type:
        actual_precision = "int8"
    else:
        actual_precision = "fp32"
    # Warm up once per shared session so every consumer avoids first-inference JIT/arena stalls.
    try:
        batch_n = batch_dim if isinstance(batch_dim, int) and batch_dim > 0 else 1
        if "uint8" in inp_type:
            dtype: Any = np.uint8
        elif "float16" in inp_type:
            dtype = np.float16
        else:
            dtype = np.float32
        dummy = np.zeros((batch_n, 3, input_h, input_w), dtype=dtype)
        session.run(None, {input_name: dummy})
    except Exception as exc:  # noqa: BLE001 - warmup is best-effort
        logging.getLogger(__name__).debug(
            "ONNX warmup skipped (%s): %s", type(exc).__name__, exc
        )
    return _SharedOrtEntry(
        session=session,
        active_providers=active_providers,
        embedded_names=embedded_names,
        input_type=inp_type,
        input_name=input_name,
        input_h=input_h,
        input_w=input_w,
        batch_dim=batch_dim,
        input_shape=input_shape,
        actual_precision=actual_precision,
    )


def _get_or_create_shared_ort_entry(
    model_path: Path, providers: list[str]
) -> _SharedOrtEntry:
    resolved = str(model_path.resolve())
    stat = model_path.stat()
    cache_key = (resolved, stat.st_mtime_ns, stat.st_size, tuple(providers))
    with _SHARED_ORT_LOCK:
        hit = _SHARED_ORT_SESSIONS.get(cache_key)
        if hit is not None:
            _SHARED_ORT_SESSIONS.move_to_end(cache_key)
            return hit
        build_lock = _SHARED_ORT_BUILD_LOCKS.get(cache_key)
        if build_lock is None:
            build_lock = Lock()
            _SHARED_ORT_BUILD_LOCKS[cache_key] = build_lock

    with build_lock:
        with _SHARED_ORT_LOCK:
            hit = _SHARED_ORT_SESSIONS.get(cache_key)
            if hit is not None:
                _SHARED_ORT_SESSIONS.move_to_end(cache_key)
                return hit
        built = _build_shared_ort_entry(model_path, providers)
        with _SHARED_ORT_LOCK:
            _SHARED_ORT_SESSIONS[cache_key] = built
            _SHARED_ORT_SESSIONS.move_to_end(cache_key)
            while len(_SHARED_ORT_SESSIONS) > _SHARED_ORT_MAX:
                _SHARED_ORT_SESSIONS.popitem(last=False)
            _SHARED_ORT_BUILD_LOCKS.pop(cache_key, None)
        return built


# A synchronous session.run consumes its input before the next inference on this
# thread. Keep one bounded buffer per thread, shared across model instances.
_ORT_INPUT = local()


class OnnxEngine(InferenceEngine):
    def __init__(self, spec: AlgorithmSpec, path_override: Path | None = None):
        super().__init__(spec)
        model_path = path_override or resolve_weight_path(spec.path)
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = _select_ort_providers(spec.device or "auto", available)
        entry = _get_or_create_shared_ort_entry(model_path, providers)
        self.session: Any = entry.session
        self.active_providers = list(entry.active_providers)
        self.embedded_names = dict(entry.embedded_names)
        self._input_type = entry.input_type
        self._input_name: str = entry.input_name
        self._input_h = entry.input_h
        self._input_w = entry.input_w
        self._batch_dim: Any = entry.batch_dim
        self.actual_precision = entry.actual_precision
        self.lock = RLock()

    def _warmup(self) -> None:
        if self.session is None:
            return
        try:
            batch_n = (
                self._batch_dim
                if isinstance(self._batch_dim, int) and self._batch_dim > 0
                else 1
            )
            if "uint8" in self._input_type:
                dtype: Any = np.uint8
            elif "float16" in self._input_type:
                dtype = np.float16
            else:
                dtype = np.float32
            dummy = np.zeros(
                (batch_n, 3, self._input_h, self._input_w), dtype=dtype
            )
            self.session.run(None, {self._input_name: dummy})
        except Exception as exc:  # noqa: BLE001 - warmup is best-effort
            logging.getLogger(__name__).debug(
                "ONNX warmup skipped (%s): %s", type(exc).__name__, exc
            )

    def close(self) -> None:
        # Let garbage collection release ORT session once all in-flight infer() calls finish
        return None

    def _input_buffer(self, count: int) -> np.ndarray:
        shape = (count, 3, self._input_h, self._input_w)
        dtype: Any = np.float32
        if "uint8" in self._input_type:
            dtype = np.uint8
        elif "float16" in self._input_type:
            dtype = np.float16
        blob = getattr(_ORT_INPUT, "blob", None)
        if blob is None or blob.shape != shape or blob.dtype != dtype:
            blob = np.empty(shape, dtype=dtype)
            if blob.nbytes <= 8 * 1024 * 1024:
                _ORT_INPUT.blob = blob
        return blob

    def _prepare_batch_blob(self, padded: np.ndarray) -> np.ndarray:
        return self._prepare_batch_blobs([padded])

    def _prepare_batch_blobs(self, padded_frames: list[np.ndarray]) -> np.ndarray:
        blob = self._input_buffer(len(padded_frames))
        for dst, frame in zip(blob, padded_frames, strict=True):
            # Transpose and reverse channels as views, writing RGB directly into NCHW.
            rgb = frame.transpose(2, 0, 1)[::-1]
            if dst.dtype == np.uint8:
                dst[:] = rgb
            else:
                np.multiply(rgb, np.float32(1.0 / 255.0), out=dst)
        return blob

    def _require_session(self) -> Any:
        if self.session is None:
            raise ValueError("ONNX session has been closed")
        return self.session

    def _label(self, class_id: int) -> str:
        if self.spec.labels and 0 <= class_id < len(self.spec.labels):
            return self.spec.labels[class_id]
        if class_id in self.embedded_names:
            return self.embedded_names[class_id]
        return str(class_id)

    def _postprocess(
        self,
        raw_single: np.ndarray,
        frame: np.ndarray,
        scale: float,
        pad_x: int,
        pad_y: int,
        latency_ms: float,
        want_annotate: bool,
        roi: list[Any] | None,
        classes: list[str] | None,
        conf_override: float | None = None,
    ) -> Data:
        h, w = frame.shape[:2]
        conf_thres = (
            conf_override
            if conf_override is not None
            else (self.spec.threshold if self.spec.threshold is not None else 0.25)
        )
        iou_thres = (
            self.spec.iou_threshold if self.spec.iou_threshold is not None else 0.45
        )
        max_det = self.spec.max_det if self.spec.max_det is not None else 100
        decoded = _decode_yolo_outputs(raw_single, conf_thres, iou_thres, max_det)

        detections: list[Data] = []
        for x1, y1, x2, y2, score, cls_id in decoded:
            ox1 = float(np.clip((x1 - pad_x) / scale, 0.0, float(w)))
            oy1 = float(np.clip((y1 - pad_y) / scale, 0.0, float(h)))
            ox2 = float(np.clip((x2 - pad_x) / scale, 0.0, float(w)))
            oy2 = float(np.clip((y2 - pad_y) / scale, 0.0, float(h)))
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            detections.append(
                {
                    "label": self._label(cls_id),
                    "score": float(score),
                    "box": [ox1, oy1, ox2, oy2],
                }
            )
        detections = filter_detections(detections, w, h, classes=classes, roi=roi)
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "engine": self.spec.engine,
            "runtime_provider": self.active_providers[0]
            if self.active_providers
            else "CPU",
            "latency_ms": round(latency_ms, 2),
            "frame_width": w,
            "frame_height": h,
        }
        if want_annotate:
            hud = f"{self.spec.engine.upper()} | {len(detections)} objs | {latency_ms:.1f}ms"
            out["annotated_image"] = encode(
                annotate_frame(frame, detections, roi=roi, hud_text=hud)
            )
        return out

    def _input_hw(self, meta: Any) -> tuple[int, int]:
        shape = list(meta.shape)
        if len(shape) != 4:
            raise ValueError(
                f"unsupported ONNX input shape (expected 4D NCHW): {tuple(shape)}"
            )
        ih = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 640
        iw = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else 640
        return ih, iw

    def infer(self, data: Data) -> Data:
        t0 = time.perf_counter()
        frame = extract_frame(data, required=True)
        assert frame is not None
        # Preprocess completely outside any lock so concurrent streams scale across CPU cores.
        padded, scale, pad_x, pad_y = _letterbox(frame, self._input_w, self._input_h)
        batch = self._prepare_batch_blob(padded)
        sess = self._require_session()
        raw_out = sess.run(None, {self._input_name: batch})[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        roi = data.get("roi") or self.spec.roi
        classes = data.get("classes") or self.spec.classes
        want_annotate = _should_annotate(data, self.spec)
        conf_override = _resolve_threshold(data, self.spec)
        return self._postprocess(
            np.asarray(raw_out),
            frame,
            scale,
            pad_x,
            pad_y,
            latency_ms,
            want_annotate,
            roi,
            classes,
            conf_override=conf_override,
        )

    def infer_batch(self, items: list[Data]) -> list[Data]:
        if len(items) <= 1:
            return [self.infer(items[0])] if items else []
        sess = self._require_session()
        # Only run true tensor batching when dynamic batch or exact static match
        if isinstance(self._batch_dim, int) and self._batch_dim != len(items):
            return [self.infer(item) for item in items]

        t0 = time.perf_counter()
        frames: list[np.ndarray] = []
        transforms: list[tuple[float, int, int]] = []
        padded_frames: list[np.ndarray] = []
        for item in items:
            frame = extract_frame(item, required=True)
            assert frame is not None
            padded, scale, pad_x, pad_y = _letterbox(
                frame, self._input_w, self._input_h
            )
            frames.append(frame)
            transforms.append((scale, pad_x, pad_y))
            padded_frames.append(padded)
        batch = self._prepare_batch_blobs(padded_frames)
        raw_out = np.asarray(sess.run(None, {self._input_name: batch})[0])
        per_ms = ((time.perf_counter() - t0) * 1000.0) / len(items)
        results: list[Data] = []
        for idx, item in enumerate(items):
            scale, pad_x, pad_y = transforms[idx]
            results.append(
                self._postprocess(
                    raw_out[idx],
                    frames[idx],
                    scale,
                    pad_x,
                    pad_y,
                    per_ms,
                    _should_annotate(item, self.spec),
                    item.get("roi") or self.spec.roi,
                    item.get("classes") or self.spec.classes,
                    conf_override=_resolve_threshold(item, self.spec),
                )
            )
        return results


class OpenCvDnnEngine(InferenceEngine):
    """Zero-dependency native OpenCV DNN runtime for ONNX detection models."""

    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        model_path = (
            resolve_weight_path(spec.path) if spec.path else find_default_onnx_weight()
        )
        if model_path is None:
            raise ValueError("no .onnx weight found for opencv_dnn")
        self.net: Any = cv2.dnn.readNetFromONNX(str(model_path))
        self.lock = RLock()
        self.embedded_names: dict[int, str] = {}
        self.input_h = 640
        self.input_w = 640
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
            self.embedded_names = _parse_embedded_names(
                sess.get_modelmeta().custom_metadata_map.get("names")
            )
            inp_shape = sess.get_inputs()[0].shape
            if len(inp_shape) == 4:
                if isinstance(inp_shape[2], int) and inp_shape[2] > 0:
                    self.input_h = inp_shape[2]
                if isinstance(inp_shape[3], int) and inp_shape[3] > 0:
                    self.input_w = inp_shape[3]
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("opencv_dnn metadata skipped: %s", exc)

    def close(self) -> None:
        return None

    def _label(self, class_id: int) -> str:
        if self.spec.labels and 0 <= class_id < len(self.spec.labels):
            return self.spec.labels[class_id]
        if class_id in self.embedded_names:
            return self.embedded_names[class_id]
        return str(class_id)

    def infer(self, data: Data) -> Data:
        t0 = time.perf_counter()
        frame = extract_frame(data, required=True)
        assert frame is not None
        h, w = frame.shape[:2]
        padded, scale, pad_x, pad_y = _letterbox(frame, self.input_w, self.input_h)
        blob = cv2.dnn.blobFromImage(
            padded, 1.0 / 255.0, (self.input_w, self.input_h), swapRB=True, crop=False
        )
        with self.lock:
            if self.net is None:
                raise ValueError("OpenCV DNN net has been closed")
            self.net.setInput(blob)
            raw_out = self.net.forward()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        conf = _resolve_threshold(data, self.spec)
        iou = self.spec.iou_threshold if self.spec.iou_threshold is not None else 0.45
        max_det = self.spec.max_det if self.spec.max_det is not None else 100
        decoded = _decode_yolo_outputs(np.asarray(raw_out), conf, iou, max_det)
        detections: list[Data] = []
        for x1, y1, x2, y2, score, cls_id in decoded:
            ox1 = float(np.clip((x1 - pad_x) / scale, 0.0, float(w)))
            oy1 = float(np.clip((y1 - pad_y) / scale, 0.0, float(h)))
            ox2 = float(np.clip((x2 - pad_x) / scale, 0.0, float(w)))
            oy2 = float(np.clip((y2 - pad_y) / scale, 0.0, float(h)))
            if ox2 > ox1 and oy2 > oy1:
                detections.append(
                    {
                        "label": self._label(cls_id),
                        "score": float(score),
                        "box": [ox1, oy1, ox2, oy2],
                    }
                )
        roi = data.get("roi") or self.spec.roi
        classes = data.get("classes") or self.spec.classes
        detections = filter_detections(detections, w, h, classes=classes, roi=roi)
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "engine": "opencv_dnn",
            "runtime_mode": "native",
            "latency_ms": round(latency_ms, 2),
            "frame_width": w,
            "frame_height": h,
        }
        if _should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    detections,
                    roi=roi,
                    hud_text=f"OPENCV-DNN | {len(detections)} objs | {latency_ms:.1f}ms",
                )
            )
        return out


class DomesticAndNativeEngine(InferenceEngine):
    """Unified adapter for domestic NPU engines (Ascend CANN, RKNN, Sophgo, Cambricon,
    MindSpore, Paddle, Horizon BPU, MUSA, MetaX, Hygon) and TensorRT/OpenVINO/PyTorch.

    Uses native vendor ORT execution provider when active on hardware; otherwise runs
    honestly labeled ONNX Runtime compatibility execution.
    """

    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        self.meta = DOMESTIC_ENGINE_META.get(
            spec.engine, {"vendor": spec.engine, "sdk": spec.engine, "ext": ".onnx"}
        )
        self.native_sdk_available = probe_engine_sdk(spec.engine)
        self.fallback_weight = False
        self.backend: OnnxEngine = self._init_backend(spec)
        expected_eps = NATIVE_VENDOR_EPS.get(spec.engine, frozenset())
        active_eps = set(getattr(self.backend, "active_providers", []))
        self.runtime_mode = (
            "native"
            if (expected_eps and bool(active_eps & expected_eps))
            else "onnx_compat"
        )

    def _resolve_compat_onnx(self, spec: AlgorithmSpec) -> Path:
        allow_fallback = bool((spec.params or {}).get("allow_compat_fallback", True))
        if spec.path:
            try:
                p = resolve_weight_path(spec.path)
                if p.suffix.lower() == ".onnx":
                    return p
                sibling = p.with_suffix(".onnx")
                if sibling.is_file():
                    return sibling
            except ValueError as exc:
                msg = str(exc)
                if (
                    "outside weights directory" in msg
                    or "escapes weights directory" in msg
                    or not allow_fallback
                ):
                    raise
            if not allow_fallback:
                raise ValueError(
                    f"configured weight for '{spec.engine}' is missing a compatible .onnx file: {spec.path}"
                )
        default_onnx = find_default_onnx_weight()
        if default_onnx is not None:
            self.fallback_weight = True
            return default_onnx
        raise ValueError(
            f"engine '{spec.engine}' requires native {self.meta['vendor']} SDK or an .onnx weight for compatibility verification"
        )

    def _init_backend(self, spec: AlgorithmSpec) -> OnnxEngine:
        onnx_path = self._resolve_compat_onnx(spec)
        if spec.engine == "openvino" and self.native_sdk_available:
            ov_spec = spec.model_copy(update={"device": "openvino"})
            return OnnxEngine(ov_spec, path_override=onnx_path)
        if spec.engine == "ascend_cann":
            asc_spec = spec.model_copy(update={"device": "ascend"})
            return OnnxEngine(asc_spec, path_override=onnx_path)
        if spec.engine == "tensorrt":
            trt_spec = spec.model_copy(update={"device": "tensorrt"})
            return OnnxEngine(trt_spec, path_override=onnx_path)
        compat_spec = spec.model_copy(update={"device": "auto"})
        return OnnxEngine(compat_spec, path_override=onnx_path)

    def _tag(self, result: Data) -> Data:
        out = dict(result)
        out["engine"] = self.spec.engine
        out["vendor"] = self.meta["vendor"]
        out["runtime_mode"] = self.runtime_mode
        out["precision"] = getattr(self.backend, "actual_precision", "fp32")
        if self.spec.precision:
            out["requested_precision"] = self.spec.precision
        if self.fallback_weight:
            out["fallback_weight"] = True
        return out

    def infer(self, data: Data) -> Data:
        return self._tag(self.backend.infer(data))

    def infer_batch(self, items: list[Data]) -> list[Data]:
        return [self._tag(r) for r in self.backend.infer_batch(items)]

    def close(self) -> None:
        self.backend.close()


class UltralyticsEngine(InferenceEngine):
    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        if not spec.path:
            raise ValueError("ultralytics model path required")
        model_path = resolve_weight_path(spec.path)
        from ultralytics import YOLO

        self.model: Any = YOLO(str(model_path))
        self.lock = RLock()

    def close(self) -> None:
        return None

    def infer(self, data: Data) -> Data:
        t0 = time.perf_counter()
        frame = extract_frame(data, required=True)
        assert frame is not None
        h, w = frame.shape[:2]
        conf = _resolve_threshold(data, self.spec)
        iou = self.spec.iou_threshold if self.spec.iou_threshold is not None else 0.45
        max_det = self.spec.max_det if self.spec.max_det is not None else 100
        with self.lock:
            if self.model is None:
                raise ValueError("Ultralytics model has been closed")
            result = self.model.predict(
                frame,
                conf=conf,
                iou=iou,
                max_det=max_det,
                device=self.spec.device,
                verbose=False,
            )[0]
        detections: list[Data] = [
            {
                "label": result.names[int(c)],
                "score": float(s),
                "box": [float(v) for v in b],
            }
            for b, s, c in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.cls.tolist(),
                strict=False,
            )
        ]
        roi = data.get("roi") or self.spec.roi
        classes = data.get("classes") or self.spec.classes
        detections = filter_detections(detections, w, h, classes=classes, roi=roi)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "engine": "ultralytics",
            "runtime_mode": "native",
            "latency_ms": round(latency_ms, 2),
            "frame_width": w,
            "frame_height": h,
        }
        if _should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(
                    frame,
                    detections,
                    roi=roi,
                    hud_text=f"YOLO | {len(detections)} objs | {latency_ms:.1f}ms",
                )
            )
        return out


class TritonEngine(InferenceEngine):
    """KServe / NVIDIA Triton HTTP v2 inference adapter."""

    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        self.endpoint = validate_external_url(
            spec.url or "",
            allowed_schemes=("http", "https"),
            reject_query_fragment=True,
        ).rstrip("/")
        key_env = getattr(spec, "key_env", None)
        if key_env:
            validate_key_env(str(key_env))

    def _label(self, class_id: int) -> str:
        if self.spec.labels and 0 <= class_id < len(self.spec.labels):
            return self.spec.labels[class_id]
        return str(class_id)

    def _decode_v2_outputs(
        self, outputs: list[dict[str, Any]], data: Data
    ) -> Data | None:
        conf_thres = _resolve_threshold(data, self.spec)
        iou_thres = (
            self.spec.iou_threshold if self.spec.iou_threshold is not None else 0.45
        )
        max_det = self.spec.max_det if self.spec.max_det is not None else 100

        for tensor in outputs:
            if not isinstance(tensor, dict):
                continue
            shape = tensor.get("shape")
            raw_data = tensor.get("data")
            datatype = str(tensor.get("datatype", "")).upper()
            if not isinstance(shape, list) or not isinstance(raw_data, list):
                continue
            if datatype and datatype not in ("FP32", "FP16", "FP64", "INT32", "INT64"):
                continue
            try:
                arr = np.asarray(raw_data, dtype=np.float32).reshape(
                    [int(d) for d in shape]
                )
                decoded = _decode_yolo_outputs(arr, conf_thres, iou_thres, max_det)
            except (ValueError, TypeError):
                continue

            frame = decode(data["image"]) if data.get("image") else None
            detections: list[Data] = []
            for x1, y1, x2, y2, score, cls_id in decoded:
                if frame is not None:
                    h, w = frame.shape[:2]
                    ox1 = float(np.clip(x1, 0.0, float(w)))
                    oy1 = float(np.clip(y1, 0.0, float(h)))
                    ox2 = float(np.clip(x2, 0.0, float(w)))
                    oy2 = float(np.clip(y2, 0.0, float(h)))
                else:
                    ox1, oy1, ox2, oy2 = x1, y1, x2, y2
                if ox2 <= ox1 or oy2 <= oy1:
                    continue
                detections.append(
                    {
                        "label": self._label(cls_id),
                        "score": float(score),
                        "box": [ox1, oy1, ox2, oy2],
                    }
                )

            roi = data.get("roi") or self.spec.roi
            classes = data.get("classes") or self.spec.classes
            if frame is not None:
                h, w = frame.shape[:2]
                detections = filter_detections(
                    detections, w, h, classes=classes, roi=roi
                )
            elif classes:
                detections = filter_detections(detections, 1, 1, classes=classes)

            out: Data = {
                "detections": detections,
                "score": max((float(d["score"]) for d in detections), default=0.0),
                "output_name": tensor.get("name"),
            }
            if frame is not None and _should_annotate(data, self.spec):
                out["annotated_image"] = encode(
                    annotate_frame(
                        frame,
                        detections,
                        roi=roi,
                        hud_text=f"TRITON | {len(detections)} objs",
                    )
                )
            return out
        return None

    def infer(self, data: Data) -> Data:
        t0 = time.perf_counter()
        raw_image = data.get("image")
        if not raw_image and isinstance(data.get("_frame"), np.ndarray):
            raw_image = encode(data["_frame"])
        payload = {
            "inputs": [
                {
                    "name": "image_b64",
                    "shape": [1],
                    "datatype": "BYTES",
                    "data": [raw_image or ""],
                }
            ]
        }
        headers: dict[str, str] = {}
        key_env = getattr(self.spec, "key_env", None)
        if key_env:
            safe_env = validate_key_env(str(key_env))
            token = os.getenv(safe_env)
            if not token:
                raise ValueError(f"missing API key env: {safe_env}")
            headers["Authorization"] = "Bearer " + token

        r = httpx.post(self.endpoint, json=payload, headers=headers, timeout=15)
        r.raise_for_status()
        body = r.json()
        if isinstance(body, dict) and "detections" in body:
            out = Result.model_validate(body).model_dump()
            frame = (
                data["_frame"]
                if isinstance(data.get("_frame"), np.ndarray)
                else (decode(raw_image) if raw_image else None)
            )
            roi = data.get("roi") or self.spec.roi
            classes = data.get("classes") or self.spec.classes
            dets = list(out.get("detections", []))
            if frame is not None:
                h, w = frame.shape[:2]
                dets = filter_detections(dets, w, h, classes=classes, roi=roi)
                out["detections"] = dets
                out["score"] = max((float(d["score"]) for d in dets), default=0.0)
                if _should_annotate(data, self.spec):
                    out["annotated_image"] = encode(
                        annotate_frame(
                            frame,
                            dets,
                            roi=roi,
                            hud_text=f"TRITON | {len(dets)} objs",
                        )
                    )
            elif classes:
                dets = filter_detections(dets, 1, 1, classes=classes)
                out["detections"] = dets
                out["score"] = max((float(d["score"]) for d in dets), default=0.0)
        elif isinstance(body, dict) and isinstance(body.get("outputs"), list):
            parsed = self._decode_v2_outputs(body["outputs"], data)
            out = (
                parsed
                if parsed is not None
                else {"detections": [], "score": 0.0, "raw": body}
            )
        else:
            out = {"detections": [], "score": 0.0, "raw": body}
        out["engine"] = "triton"
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return out


class HttpEngine(InferenceEngine):
    def __init__(self, spec: AlgorithmSpec):
        super().__init__(spec)
        self.url = validate_external_url(
            spec.url or "",
            allowed_schemes=("http", "https"),
            reject_query_fragment=True,
        )
        key_env = getattr(spec, "key_env", None)
        if key_env:
            validate_key_env(str(key_env))

    def infer(self, data: Data) -> Data:
        url = validate_external_url(
            self.spec.url or "",
            allowed_schemes=("http", "https"),
            reject_query_fragment=True,
        )
        headers: dict[str, str] = {}
        if key := getattr(self.spec, "key_env", None):
            safe_env = validate_key_env(str(key))
            token = os.getenv(safe_env)
            if not token:
                raise ValueError(f"missing API key env: {safe_env}")
            headers["Authorization"] = "Bearer " + token
        payload = {k: v for k, v in data.items() if k != "_frame"}
        if "image" not in payload and isinstance(data.get("_frame"), np.ndarray):
            payload["image"] = encode(data["_frame"])
        r = httpx.post(url, json=payload, headers=headers, timeout=20)
        return Result.model_validate(r.raise_for_status().json()).model_dump(
            mode="json"
        )


class MockEngine(InferenceEngine):
    def infer(self, data: Data) -> Data:
        decoded = extract_frame(data, required=False)
        h, w = decoded.shape[:2] if decoded is not None else (240, 320)
        detections: list[Data] = [
            {
                "label": (self.spec.labels or ["person"])[0],
                "score": 0.95,
                "box": [w // 4, h // 4, w * 3 // 4, h * 3 // 4],
            }
        ]
        out: Data = {
            "detections": detections,
            "score": 0.95,
            "engine": "mock",
            "frame_width": w,
            "frame_height": h,
        }
        if decoded is not None and _should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(decoded, detections, hud_text="MOCK | 1 obj")
            )
        return out


def validate_plugin_code(name: str, code: str) -> None:
    if not SAFE_PLUGIN_RE.match(name):
        raise ValueError(
            "plugin name must be lowercase alphanumeric + underscore (2-49 chars)"
        )
    if len(code.encode("utf-8")) > 128 * 1024:
        raise ValueError("plugin code exceeds 128 KB limit")
    tree = ast.parse(code)
    has_plugin = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_PLUGIN_MODULES:
                    raise ValueError(f"forbidden import in custom plugin: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or not mod:
                raise ValueError("relative imports are forbidden in custom plugins")
            if mod == "omni_worker.engines":
                for alias in node.names:
                    if alias.name not in ALLOWED_OMNI_ENGINE_SYMBOLS:
                        raise ValueError(
                            f"forbidden import symbol in custom plugin: {alias.name}"
                        )
            elif mod == "omni_worker.schemas":
                for alias in node.names:
                    if alias.name not in ALLOWED_OMNI_SCHEMA_SYMBOLS:
                        raise ValueError(
                            f"forbidden import symbol in custom plugin: {alias.name}"
                        )
            else:
                root_mod = mod.split(".")[0]
                if root_mod not in ALLOWED_PLUGIN_MODULES:
                    raise ValueError(f"forbidden import in custom plugin: {mod}")
                for alias in node.names:
                    if (
                        alias.name == "*"
                        or alias.name in FORBIDDEN_CALLS
                        or alias.name in FORBIDDEN_IMPORTS
                    ):
                        raise ValueError(
                            f"forbidden import symbol in custom plugin: {alias.name}"
                        )
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALLS or node.id == "__builtins__":
                raise ValueError(f"forbidden builtin in custom plugin: {node.id}")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in FORBIDDEN_ATTRS or (
                attr.startswith("__")
                and attr.endswith("__")
                and attr not in ("__doc__", "__name__", "__init__")
            ):
                raise ValueError(f"forbidden attribute in custom plugin: {attr}")
        elif isinstance(node, ast.ClassDef) and node.name == "Plugin":
            has_plugin = True
    if not has_plugin:
        raise ValueError("custom plugin must define `class Plugin(AlgorithmPlugin):`")


class Registry:
    def __init__(self, max_cache_size: int = 32) -> None:
        self.cache: OrderedDict[str, tuple[str, InferenceEngine]] = OrderedDict()
        self.max_cache_size = max(1, max_cache_size)
        self.plugins: dict[str, type[AlgorithmPlugin]] = {}
        self.plugin_files: dict[str, Path] = {}
        self.lock = RLock()
        self.reload()

    def reload(self) -> list[str]:
        with self.lock:
            self.plugins = {}
            self.plugin_files = {}
            for ep in entry_points(group="omni_worker.algorithms"):
                cls = ep.load()
                if issubclass(cls, AlgorithmPlugin):
                    self.plugins[ep.name] = cls
            folder = plugins_dir()
            if folder.is_dir():
                for file in sorted(folder.glob("*.py")):
                    try:
                        code = file.read_text(encoding="utf-8")
                        validate_plugin_code(file.stem, code)
                        ns = runpy.run_path(str(file))
                        cls = ns.get("Plugin")
                        if (
                            isinstance(cls, type)
                            and issubclass(cls, AlgorithmPlugin)
                            and getattr(cls, "name", None)
                        ):
                            self.plugins[cls.name] = cls
                            self.plugin_files[cls.name] = file
                    except Exception as exc:  # noqa: BLE001
                        logging.getLogger(__name__).warning(
                            "plugin %s skipped: %s", file.name, exc
                        )
                        continue
            to_close = [eng for _, eng in self.cache.values()]
            self.cache.clear()
            loaded = sorted(self.plugins)
        for eng in to_close:
            eng.close()
        return loaded

    def list_plugins(self) -> list[Data]:
        with self.lock:
            items: list[Data] = []
            for name in sorted(self.plugins):
                cls = self.plugins[name]
                file = self.plugin_files.get(name)
                code = (
                    file.read_text(encoding="utf-8") if file and file.is_file() else ""
                )
                items.append(
                    {
                        "name": name,
                        "title": getattr(cls, "title", "") or "",
                        "category": getattr(cls, "category", "") or "",
                        "description": (
                            getattr(cls, "description", "")
                            or (cls.__doc__ or "").strip()
                        ),
                        "scene": getattr(cls, "scene", "") or "",
                        "outputs": list(getattr(cls, "outputs", []) or []),
                        "supported_labels": list(
                            getattr(cls, "supported_labels", []) or []
                        ),
                        "default_vlm_prompt": (
                            getattr(cls, "default_vlm_prompt", "") or ""
                        ),
                        "recommended_sample": (
                            getattr(cls, "recommended_sample", "") or ""
                        ),
                        "requires_base_model": bool(
                            getattr(cls, "requires_base_model", False)
                        ),
                        "version": getattr(cls, "version", "1.0.0"),
                        "params_schema": getattr(cls, "params_schema", {}),
                        "editable": file is not None,
                        "code": code,
                    }
                )
            return items

    def save_plugin(self, name: str, code: str) -> Data:
        validate_plugin_code(name, code)
        with self.lock:
            target = plugins_dir() / f"{name}.py"
            old = target.read_text(encoding="utf-8") if target.is_file() else None
            target.write_text(code, encoding="utf-8")
            try:
                ns = runpy.run_path(str(target))
                cls = ns.get("Plugin")
                if not (isinstance(cls, type) and issubclass(cls, AlgorithmPlugin)):
                    raise TypeError("Plugin class must inherit AlgorithmPlugin")
                if getattr(cls, "name", None) != name:
                    raise ValueError(f"Plugin.name must equal '{name}'")
            except Exception:
                if old is not None:
                    target.write_text(old, encoding="utf-8")
                elif target.is_file():
                    target.unlink()
                raise
            self.reload()
            return next(p for p in self.list_plugins() if p["name"] == name)

    def delete_plugin(self, name: str) -> None:
        if not SAFE_PLUGIN_RE.match(name):
            raise ValueError("invalid plugin name")
        with self.lock:
            target = plugins_dir() / f"{name}.py"
            if not target.is_file():
                raise ValueError(f"plugin {name} not found")
            target.unlink()
            self.reload()

    def build(self, spec: AlgorithmSpec) -> InferenceEngine:
        eng = spec.engine
        if eng == "mock":
            return MockEngine(spec)
        if eng == "onnx":
            return OnnxEngine(spec)
        if eng == "opencv_dnn":
            return OpenCvDnnEngine(spec)
        if eng == "ultralytics":
            return UltralyticsEngine(spec)
        if eng == "triton":
            return TritonEngine(spec)
        if eng == "http":
            return HttpEngine(spec)
        if eng in DOMESTIC_ENGINE_META:
            return DomesticAndNativeEngine(spec)
        if eng == "plugin":
            with self.lock:
                plugin_cls = self.plugins.get(spec.plugin or "")
            if plugin_cls is None:
                raise ValueError(f"unknown plugin {spec.plugin}")
            return plugin_cls(spec)
        raise ValueError(f"unsupported engine {eng}")

    def get(self, spec: AlgorithmSpec) -> InferenceEngine:
        fingerprint = json.dumps(spec.model_dump(), sort_keys=True)
        with self.lock:
            cached = self.cache.get(spec.id)
            if cached and cached[0] == fingerprint:
                self.cache.move_to_end(spec.id)
                return cached[1]

        # Build outside the lock so slow initialization doesn't block other requests
        # and failures never evict/close an existing healthy cached engine.
        engine = self.build(spec)
        to_close: list[InferenceEngine] = []
        with self.lock:
            existing = self.cache.get(spec.id)
            if existing and existing[0] == fingerprint:
                self.cache.move_to_end(spec.id)
                to_close.append(engine)
                chosen = existing[1]
            else:
                if existing:
                    to_close.append(existing[1])
                self.cache[spec.id] = (fingerprint, engine)
                self.cache.move_to_end(spec.id)
                while len(self.cache) > self.max_cache_size:
                    _, (_, evicted) = self.cache.popitem(last=False)
                    to_close.append(evicted)
                chosen = engine

        for old_eng in to_close:
            old_eng.close()
        return chosen

    def load(self, spec: AlgorithmSpec) -> InferenceEngine:
        t0 = time.monotonic()
        eng = self.get(spec)
        logging.getLogger(__name__).info(
            "inference engine ready",
            extra={
                "omni_fields": {
                    "algorithm_id": spec.id,
                    "engine": spec.engine,
                    "path": spec.path or "-",
                    "elapsed_ms": round((time.monotonic() - t0) * 1000),
                }
            },
        )
        return eng

    @staticmethod
    def _validate_result(spec: AlgorithmSpec, data: Data, raw: Data) -> Data:
        result = Result.model_validate(raw)
        has_req_threshold = isinstance(
            data.get("threshold"), (int, float)
        ) and not isinstance(data.get("threshold"), bool)
        if has_req_threshold or spec.threshold is not None:
            effective = _resolve_threshold(data, spec)
            before = len(result.detections)
            result.detections = [d for d in result.detections if d.score >= effective]
            if result.score < effective:
                result.score = 0.0
            elif len(result.detections) != before:
                max_remaining = max((d.score for d in result.detections), default=0.0)
                result.score = min(result.score, max_remaining)
        return result.model_dump(mode="json")

    def _prepare_engine_input(self, spec: AlgorithmSpec, data: Data) -> Data:
        if isinstance(data.get("_frame"), np.ndarray) and not data.get("image"):
            if spec.engine in ("http", "triton"):
                copy = {k: v for k, v in data.items() if k != "_frame"}
                copy["image"] = encode(data["_frame"])
                return copy
            if spec.engine == "plugin":
                with self.lock:
                    plugin_cls = self.plugins.get(spec.plugin or "")
                if plugin_cls is not None and getattr(
                    plugin_cls, "supports_raw_frame", False
                ):
                    return data
                copy = {k: v for k, v in data.items() if k != "_frame"}
                copy["image"] = encode(data["_frame"])
                return copy
        return data

    def infer(self, spec: AlgorithmSpec, data: Data) -> Data:
        prepared = self._prepare_engine_input(spec, data)
        return self._validate_result(spec, prepared, self.get(spec).infer(prepared))

    def infer_batch(self, spec: AlgorithmSpec, items: list[Data]) -> list[Data]:
        prepared = [self._prepare_engine_input(spec, item) for item in items]
        raw_results = self.get(spec).infer_batch(prepared)
        return [
            self._validate_result(spec, item, raw)
            for item, raw in zip(prepared, raw_results, strict=True)
        ]

    def unload(self, key: str) -> None:
        old_eng: InferenceEngine | None = None
        with self.lock:
            if old := self.cache.pop(key, None):
                old_eng = old[1]
        if old_eng is not None:
            old_eng.close()
            logging.getLogger(__name__).info(
                "inference engine unloaded",
                extra={"omni_fields": {"algorithm_id": key}},
            )

    def clear_cache(self) -> None:
        engines: list[InferenceEngine] = []
        with self.lock:
            for _, eng in self.cache.values():
                engines.append(eng)
            self.cache.clear()
        clear_shared_onnx_sessions()
        for eng in engines:
            eng.close()
