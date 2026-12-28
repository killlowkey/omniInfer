import asyncio
import functools
import heapq
import json
import logging
import os
import queue
import shutil
import struct
import subprocess
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from .engines import (
    Data,
    IoUTracker,
    Registry,
    annotate_frame,
    encode,
    encode_jpeg_bytes,
    filter_detections,
    find_default_onnx_weight,
    validate_external_url,
)
from .gb28181 import Gb28181PlaySession, Gb28181Server, RtpStreamReceiver
from .logging_utils import stream_id_var
from .onvif import (
    build_authenticated_rtsp_url,
    fetch_onvif_snapshot,
    resolve_onvif_stream_target,
    sanitize_error,
)
from .schemas import AlgorithmSpec, Stream, StreamMuxItem
from .vision_index import describe_frame_visuals


def _effective_analysis_mode(s: Stream) -> str:
    if s.analysis_mode in ("small_only", "hybrid", "large_only"):
        return s.analysis_mode
    if s.detect_mode == "zero_shot":
        return "large_only"
    return "hybrid"


def _effective_engine_name(s: Stream) -> str:
    if _effective_analysis_mode(s) == "large_only":
        return "large_only"
    if s.engine_config and s.engine_config.engine:
        return s.engine_config.engine
    if s.algorithm and s.algorithm.engine:
        return s.algorithm.engine
    return "onnx"


def _effective_roi(s: Stream) -> list[Any] | None:
    return s.roi or (s.algorithm.roi if s.algorithm else None)


def _enabled_plugin_mounts(s: Stream) -> list[Any]:
    if not s.plugins:
        return []
    return [m for m in s.plugins if m.enabled and (m.plugin or "").strip()]


MUX_KIND_KEEPALIVE = 0
MUX_KIND_FRAME = 1
MUX_KIND_META = 2


def pack_mux_packet(kind: int, stream_id: str, payload: bytes) -> bytes:
    """Packs a binary multiplexed frame: [1B kind][2B id_len][4B payload_len][id][payload]."""
    sid_bytes = stream_id.encode("utf-8")
    return struct.pack("!BHI", kind, len(sid_bytes), len(payload)) + sid_bytes + payload


def _resize_max_side(frame: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return frame
    h, w = frame.shape[:2]
    cur_max = max(h, w)
    if cur_max <= max_side:
        return frame
    scale = max_side / float(cur_max)
    return cv2.resize(
        frame,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_LINEAR,
    )


STATIC_IMAGE_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)
LIVE_STREAM_SCHEMES: tuple[str, ...] = ("rtsp", "rtsps", "http", "https")


def _sample_dirs() -> list[Path]:
    candidates: list[Path] = []
    env_dir = os.getenv("OMNI_SAMPLES_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path.cwd() / "web/public/samples")
    resolved_file = Path(__file__).resolve()
    if len(resolved_file.parents) > 4:
        candidates.append(resolved_file.parents[4] / "web/public/samples")
    if len(resolved_file.parents) > 3:
        candidates.append(resolved_file.parents[3] / "web/public/samples")
    return candidates


def _resolve_sample_media(url: str) -> str:
    raw_name = url.removeprefix("sample://").strip()
    if (
        not raw_name
        or "/" in raw_name
        or "\\" in raw_name
        or ".." in raw_name
        or "\x00" in raw_name
    ):
        raise ValueError("invalid sample media name")
    for folder in _sample_dirs():
        if not folder.is_dir():
            continue
        base = folder.resolve()
        target = (base / raw_name).resolve()
        if target.is_relative_to(base) and target.is_file():
            return str(target)
    raise ValueError(f"sample media not found: {raw_name}")


def parse_gb28181_url(
    url: str, source_config: dict[str, Any] | None = None
) -> tuple[str, str]:
    """Parses `gb28181://<device_id>[/<channel_id>]` into (gb_device_id, channel_id)."""
    cfg = source_config or {}
    cfg_dev = str(cfg.get("gb_device_id") or "").strip()
    cfg_ch = str(cfg.get("channel_id") or "").strip()
    raw = url.strip()
    if raw.lower().startswith("gb28181://"):
        body = raw[len("gb28181://") :].strip("/")
        parts = [p.strip() for p in body.split("/") if p.strip()]
        if len(parts) >= 2:
            return cfg_dev or parts[0], cfg_ch or parts[1]
        if len(parts) == 1:
            dev = cfg_dev or parts[0]
            return dev, cfg_ch or dev
    if cfg_dev:
        return cfg_dev, cfg_ch or cfg_dev
    raise ValueError("invalid gb28181 stream URL")


def validate_stream_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("stream URL is required")
    if cleaned == "synthetic":
        return "synthetic"
    if cleaned.startswith("sample://"):
        return _resolve_sample_media(cleaned)
    lower = cleaned.lower()
    if lower.startswith("onvif://"):
        if len(cleaned) <= len("onvif://"):
            raise ValueError("invalid onvif stream URL")
        return cleaned
    if lower.startswith("gb28181://"):
        parse_gb28181_url(cleaned)
        return cleaned
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return validate_external_url(
            cleaned,
            allowed_schemes=LIVE_STREAM_SCHEMES,
            reject_query_fragment=False,
        )
    raise ValueError("unsupported stream URL scheme")


_FFMPEG_BIN: str | None = shutil.which("ffmpeg")
_GB_NO_PACKET_RECONNECT_SEC = 6.0
_GB_STALE_PACKET_RECONNECT_SEC = 10.0
_GB_GRAY_RESTART_SEC = 3.0
_GB_GRAY_RESTART_MIN_FRAMES = 15
_GB_MAX_DECODER_SOFT_RESTARTS = 2

# Ensure OpenCV's bundled FFmpeg uses low-latency TCP defaults when not overridden by operator.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000",
)


def is_decoder_gray_frame(frame: np.ndarray) -> bool:
    """Detects FFmpeg/libavcodec error-concealment gray frames (YUV 128,128,128 -> BGR ~128-130).

    Catches both solid mid-gray frames (missing IDR reference) and heavily concealed ghost frames
    (>=60% flat mid-gray concealment background with sparse P-frame motion residuals).
    Real CCTV frames (night/dark, bright glare, painted walls, colored test frames) stay unaffected.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    b_mean, g_mean, r_mean = (float(x) for x in small.mean(axis=(0, 1)))
    if (
        122.0 <= b_mean <= 136.0
        and 122.0 <= g_mean <= 136.0
        and 122.0 <= r_mean <= 136.0
        and max(b_mean, g_mean, r_mean) - min(b_mean, g_mean, r_mean) <= 3.0
        and float(small.std()) < 3.0
    ):
        return True
    cmax = small.max(axis=2)
    cmin = small.min(axis=2)
    mid_gray = (cmin >= 123) & (cmax <= 136) & ((cmax - cmin) <= 4)
    if float(mid_gray.mean()) < 0.60:
        return False
    gray = small[:, :, 1].astype(np.int16)
    dx = np.abs(gray[:, 1:] - gray[:, :-1]) <= 2
    dy = np.abs(gray[1:, :] - gray[:-1, :]) <= 2
    flat = np.zeros_like(mid_gray)
    flat[:-1, :-1] = dx[:-1, :] & dy[:, :-1]
    return float((mid_gray & flat).mean()) >= 0.60


class _FfmpegStreamDecoder:
    """Low-latency FFmpeg pipe decoder fed directly from an in-process RtpStreamReceiver.

    Bypasses OpenCV VideoCapture's hard-coded 5 MB / 5 s `avformat_find_stream_info` probe
    stall on live HTTP MPEG-PS / H.264 streams (especially Hikvision/NVR PS streams that
    declare silent audio tracks in PSM), filters out error-concealment gray frames, and
    always retains only the newest valid decoded frame.
    """

    def __init__(self, receiver: RtpStreamReceiver, ffmpeg_bin: str) -> None:
        self._receiver = receiver
        self._closed = threading.Event()
        self._frame_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._last_delivered_seq = 0
        self._error: str | None = None
        self._stderr_tail: deque[str] = deque(maxlen=8)
        self._gray_dropped = 0
        self._consecutive_gray = 0
        self._gray_since = 0.0
        self.soft_restart_requested = False

        attached = receiver.subscribe_stream()
        if attached is None:
            raise OSError("GB28181 media session closed")
        preroll, self._q = attached

        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-fflags",
            "+nobuffer+discardcorrupt",
            "-flags",
            "+low_delay",
            "-probesize",
            "262144",
            "-analyzeduration",
            "1000000",
            "-fpsprobesize",
            "0",
            "-threads",
            "1",
        ]
        if receiver.payload_type == 98:
            cmd.extend(["-f", "h264"])
        elif receiver.payload_type == 96:
            cmd.extend(["-f", "mpeg"])
        cmd.extend(
            [
                "-i",
                "pipe:0",
                "-an",
                "-sn",
                "-dn",
                "-fps_mode",
                "passthrough",
                "-vf",
                "scale='min(1280,iw)':-2",
                "-threads",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-q:v",
                "5",
                "-flush_packets",
                "1",
                "pipe:1",
            ]
        )
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError:
            receiver.unsubscribe_stream(self._q)
            raise

        self._feeder_thread = threading.Thread(
            target=self._feed_loop,
            args=(preroll,),
            name=f"gb-ff-in-{receiver.rtp_port}",
            daemon=True,
        )
        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"gb-ff-out-{receiver.rtp_port}",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop,
            name=f"gb-ff-err-{receiver.rtp_port}",
            daemon=True,
        )
        self._feeder_thread.start()
        self._reader_thread.start()
        self._stderr_thread.start()

    def _stderr_loop(self) -> None:
        stderr = self._proc.stderr
        if stderr is None:
            return
        try:
            for raw_line in stderr:
                if self._closed.is_set():
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_tail.append(line)
        except OSError:
            pass

    def _feed_loop(self, preroll: list[bytes]) -> None:
        stdin = self._proc.stdin
        if stdin is None:
            return
        try:
            for preroll_chunk in preroll:
                if self._closed.is_set() or self._receiver.is_closed:
                    return
                if preroll_chunk:
                    stdin.write(preroll_chunk)
                    stdin.flush()
            while not self._closed.is_set() and not self._receiver.is_closed:
                try:
                    chunk = self._q.get(timeout=0.3)
                except queue.Empty:
                    if self._proc.poll() is not None:
                        break
                    continue
                if chunk is None:
                    break
                if not chunk:
                    continue
                stdin.write(chunk)
                stdin.flush()
        except OSError:
            pass
        finally:
            self._receiver.unsubscribe_stream(self._q)
            try:
                stdin.close()
            except OSError:
                pass

    def _read_loop(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            return
        fd = stdout.fileno()
        buf = bytearray()
        log = logging.getLogger(__name__)
        try:
            while not self._closed.is_set():
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                # Keep only complete JPEG frames (SOI 0xFFD8 .. EOI 0xFFD9); drop older frames
                # if multiple arrived in one read so we always deliver the freshest live image.
                latest_jpg: bytes | None = None
                while True:
                    start = buf.find(b"\xff\xd8")
                    if start == -1:
                        buf.clear()
                        break
                    end = buf.find(b"\xff\xd9", start + 2)
                    if end == -1:
                        if start > 0:
                            del buf[:start]
                        if len(buf) > 4 * 1024 * 1024:
                            buf.clear()
                        break
                    latest_jpg = bytes(buf[start : end + 2])
                    del buf[: end + 2]
                if latest_jpg is not None:
                    arr = np.frombuffer(latest_jpg, np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        if is_decoder_gray_frame(frame):
                            now = time.monotonic()
                            self._gray_dropped += 1
                            self._consecutive_gray += 1
                            if self._gray_since == 0.0:
                                self._gray_since = now
                            if (
                                self._consecutive_gray >= _GB_GRAY_RESTART_MIN_FRAMES
                                and (now - self._gray_since) >= _GB_GRAY_RESTART_SEC
                            ):
                                log.warning(
                                    "GB28181 FFmpeg decoder produced %d consecutive gray frames "
                                    "(%.1fs); restarting decoder to resync on next keyframe",
                                    self._consecutive_gray,
                                    now - self._gray_since,
                                )
                                self.soft_restart_requested = True
                                self._error = (
                                    "GB28181 FFmpeg decoder stuck on gray frames"
                                )
                                break
                            continue
                        self._consecutive_gray = 0
                        self._gray_since = 0.0
                        with self._frame_lock:
                            self._latest_frame = frame
                            self._frame_seq += 1
                        self._frame_event.set()
        finally:
            if not self._closed.is_set() and self._error is None:
                tail = " | ".join(list(self._stderr_tail)[-3:])
                if tail:
                    log.debug("GB28181 FFmpeg exited stderr: %s", tail)
                self._error = "GB28181 FFmpeg decoder stopped"
            self._frame_event.set()

    def read(self, timeout: float = 1.5) -> np.ndarray | None:
        if self._closed.is_set():
            return None
        with self._frame_lock:
            if (
                self._latest_frame is not None
                and self._frame_seq > self._last_delivered_seq
            ):
                self._last_delivered_seq = self._frame_seq
                return self._latest_frame
            self._frame_event.clear()
        if self._error is not None:
            raise OSError(self._error)
        self._frame_event.wait(timeout=max(0.05, timeout))
        if self._closed.is_set():
            return None
        with self._frame_lock:
            if (
                self._latest_frame is not None
                and self._frame_seq > self._last_delivered_seq
            ):
                self._last_delivered_seq = self._frame_seq
                return self._latest_frame
        if self._error is not None:
            raise OSError(self._error)
        return None

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._frame_event.set()
        self._receiver.unsubscribe_stream(self._q)
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        proc = self._proc
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=1.5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass


class Sampler:
    def __init__(self, s: Stream, gb_session: Gb28181PlaySession | None = None):
        self.stream = s
        self.count = 0
        self.cap: cv2.VideoCapture | None = None
        self._ffmpeg_decoder: _FfmpegStreamDecoder | None = None
        self._gb_soft_restarts = 0
        self._cap_gray_count = 0
        self._cap_gray_since = 0.0
        self.prev: np.ndarray | None = None
        self._static_frame: np.ndarray | None = None
        self.source_fps: float = 0.0
        self.lock = Lock()
        self.closed = False
        self.gb_session = gb_session

        self._secret_password = ""
        self._snapshot_url = ""
        self._snapshot_user = ""
        self._snapshot_pass = ""
        self._use_snapshot = False
        self._open_url = ""

        cfg = s.source_config or {}
        lower_url = (s.url or "").strip().lower()
        proto = (s.protocol or "").strip().lower()

        if lower_url.startswith("onvif://") or proto == "onvif":
            target = resolve_onvif_stream_target(cfg)
            self._snapshot_url = target["snapshot_url"]
            self._snapshot_user = target["username"]
            self._snapshot_pass = target["password"]
            self._secret_password = target["password"]
            rtsp_url = target["rtsp_url"]
            if target["transport"] == "snapshot" or not rtsp_url:
                self._use_snapshot = True
                self.resolved_url = self._snapshot_url
                self._open_url = self._snapshot_url
            else:
                self.resolved_url = rtsp_url
                self._open_url = build_authenticated_rtsp_url(
                    rtsp_url, target["username"], target["password"]
                )
            self._is_live = True
            self._is_static_image = False
        elif lower_url.startswith("gb28181://") or proto == "gb28181":
            relay_url = str(cfg.get("media_url") or "").strip()
            if relay_url:
                self.resolved_url = validate_external_url(
                    relay_url,
                    allowed_schemes=LIVE_STREAM_SCHEMES,
                    reject_query_fragment=False,
                )
                self._open_url = self.resolved_url
            elif gb_session is not None:
                self.resolved_url = gb_session.stream_url
                self._open_url = gb_session.stream_url
            else:
                raise ValueError("GB28181 media session not established")
            self._is_live = True
            self._is_static_image = False
        else:
            self.resolved_url = validate_stream_url(s.url)
            self._open_url = self.resolved_url
            self._is_live = self.resolved_url.lower().startswith(
                ("rtsp://", "rtsps://", "http://", "https://")
            )
            self._is_static_image = (
                self.resolved_url != "synthetic"
                and not self._is_live
                and Path(self.resolved_url).suffix.lower() in STATIC_IMAGE_EXTS
            )

    @staticmethod
    def _resize_if_needed(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        max_side = max(h, w)
        if max_side > 1280:
            scale = 1280.0 / max_side
            return cv2.resize(
                frame,
                (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return frame

    def _read_onvif_snapshot(self) -> np.ndarray:
        raw = fetch_onvif_snapshot(
            self._snapshot_url,
            username=self._snapshot_user,
            password=self._snapshot_pass,
            timeout=5.0,
        )
        arr = np.frombuffer(raw, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError("failed to decode ONVIF snapshot JPEG")
        return self._resize_if_needed(frame)

    def playback_fps(self) -> float:
        """Target smooth video playback rate decoupled from AI inference cadence."""
        if self._is_static_image:
            return 2.0
        if self._use_snapshot:
            return min(10.0, max(2.0, float(self.stream.fps or 5.0)))
        if self.resolved_url == "synthetic":
            return min(30.0, max(20.0, float(self.stream.fps or 25.0)))
        if self._is_live:
            if 1.0 <= self.source_fps <= 30.0:
                return self.source_fps
            return 30.0
        if 1.0 <= self.source_fps <= 60.0:
            return min(30.0, self.source_fps)
        return 25.0

    def read_frame(self, *, apply_diff: bool = True) -> np.ndarray | None:
        with self.lock:
            if self.closed:
                return None
            url = self.resolved_url
            if self.gb_session is not None and self.gb_session.receiver is not None:
                rec = self.gb_session.receiver
                if rec.is_closed:
                    raise OSError("GB28181 media session closed")
                if not rec.is_ready_for_decode():
                    rec.wait_for_media(timeout=1.5)
                if self.closed:
                    return None
                if rec.is_closed:
                    raise OSError("GB28181 media session closed")
                if rec.payload_type == 26:
                    direct = rec.get_direct_frame()
                    if direct is not None:
                        frame = self._resize_if_needed(direct)
                        self.count += 1
                        return self._finalize_frame(frame) if apply_diff else frame
                    return None
                if not rec.is_ready_for_decode():
                    return None
                if _FFMPEG_BIN:
                    if self._ffmpeg_decoder is None:
                        self._ffmpeg_decoder = _FfmpegStreamDecoder(rec, _FFMPEG_BIN)
                    try:
                        decoded = self._ffmpeg_decoder.read(timeout=1.5)
                    except OSError:
                        dec = self._ffmpeg_decoder
                        self._ffmpeg_decoder = None
                        dec.close()
                        # If RTP is still flowing, try resyncing FFmpeg on the latest keyframe
                        # before tearing down the SIP Play session with BYE/re-INVITE.
                        if (
                            not rec.is_closed
                            and rec.packets > 0
                            and self._gb_soft_restarts < _GB_MAX_DECODER_SOFT_RESTARTS
                        ):
                            self._gb_soft_restarts += 1
                            return None
                        raise
                    if decoded is None:
                        return None
                    self._gb_soft_restarts = 0
                    frame = self._resize_if_needed(decoded)
                    self.count += 1
                    return self._finalize_frame(frame) if apply_diff else frame
            if self._use_snapshot and self._snapshot_url:
                frame = self._read_onvif_snapshot()
                self.count += 1
                return self._finalize_frame(frame) if apply_diff else frame
            if url == "synthetic":
                frame = np.full((240, 320, 3), (24, 24, 28), np.uint8)
                for gx in range(0, 320, 40):
                    cv2.line(frame, (gx, 0), (gx, 240), (36, 36, 42), 1)
                for gy in range(0, 240, 40):
                    cv2.line(frame, (0, gy), (320, gy), (36, 36, 42), 1)
                x = 24 + (self.count * 6 % 190)
                cv2.rectangle(frame, (x, 54), (x + 88, 198), (225, 232, 240), -1)
                cv2.circle(frame, (x + 44, 78), 16, (58, 130, 246), -1)
                cv2.putText(
                    frame,
                    f"SYNTHETIC CAM  #{self.count:04d}",
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (195, 200, 210),
                    1,
                    cv2.LINE_AA,
                )
            elif self._is_static_image:
                if self._static_frame is None:
                    loaded = cv2.imread(url, cv2.IMREAD_COLOR)
                    if loaded is None:
                        raise OSError("no frame")
                    self._static_frame = self._resize_if_needed(loaded)
                frame = self._static_frame.copy()
            else:
                if self.cap is None:
                    if self._is_live:
                        self.cap = cv2.VideoCapture(
                            self._open_url,
                            cv2.CAP_FFMPEG,
                            [
                                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                                5000,
                                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                                5000,
                            ],
                        )
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    else:
                        self.cap = cv2.VideoCapture(self._open_url)
                    fps_src = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    if 1.0 <= fps_src <= 120.0:
                        self.source_fps = fps_src
                ok, frame = self.cap.read()
                if not ok and not self._is_live:
                    # Seamless loop back to frame 0 for local video files without releasing capture
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.cap.read()
                if not ok:
                    self.cap.release()
                    self.cap = None
                    self.count = 0
                    if self._snapshot_url:
                        self._use_snapshot = True
                        frame = self._read_onvif_snapshot()
                    else:
                        raise OSError("no frame")
                else:
                    if self.gb_session is not None and is_decoder_gray_frame(frame):
                        now_mono = time.monotonic()
                        self._cap_gray_count += 1
                        if self._cap_gray_since == 0.0:
                            self._cap_gray_since = now_mono
                        if (
                            self._cap_gray_count >= _GB_GRAY_RESTART_MIN_FRAMES
                            and (now_mono - self._cap_gray_since)
                            >= _GB_GRAY_RESTART_SEC
                        ):
                            self.cap.release()
                            self.cap = None
                            self._cap_gray_count = 0
                            self._cap_gray_since = 0.0
                        return None
                    self._cap_gray_count = 0
                    self._cap_gray_since = 0.0
                    frame = self._resize_if_needed(frame)
            self.count += 1
            return self._finalize_frame(frame) if apply_diff else frame

    def _finalize_frame(self, frame: np.ndarray) -> np.ndarray | None:
        if self.stream.diff:
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
            previous, self.prev = self.prev, gray
            if (
                previous is not None
                and cv2.absdiff(gray, previous).mean() / 255 < self.stream.diff
            ):
                return None
        return frame

    def read(self) -> str | None:
        frame = self.read_frame()
        return None if frame is None else encode(frame)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self._static_frame = None
            if self._ffmpeg_decoder is not None:
                self._ffmpeg_decoder.close()
                self._ffmpeg_decoder = None
            if self.cap is not None:
                self.cap.release()
                self.cap = None


def _is_multiplexed_stream(s: Stream) -> bool:
    if s.mode == "multiplexed":
        return True
    return s.url.startswith(("cluster://", "edge://", "mux://"))


def _is_realtime_gb28181(s: Stream) -> bool:
    if _is_multiplexed_stream(s):
        return False
    return (
        s.url.lower().startswith("gb28181://")
        or (s.protocol or "").lower() == "gb28181"
    )


def _stream_protocol(s: Stream) -> str:
    return s.protocol or (
        "onvif"
        if s.url.lower().startswith("onvif://")
        else "gb28181"
        if s.url.lower().startswith("gb28181://")
        else "rtsp"
        if s.url.lower().startswith(("rtsp://", "rtsps://"))
        else "media"
    )


def _in_arming_schedule(
    schedule: list[dict[str, Any]] | None, now_dt: datetime | None = None
) -> bool:
    """Returns True if `now_dt` falls in any configured arming window (empty schedule = always armed)."""
    if not schedule:
        return True
    dt = now_dt or datetime.now()
    weekday = dt.isoweekday()  # 1=Mon .. 7=Sun
    cur_min = dt.hour * 60 + dt.minute
    for window in schedule:
        days = window.get("days")
        if isinstance(days, list) and days and weekday not in days:
            continue
        start_s = str(window.get("start") or "00:00")
        end_s = str(window.get("end") or "23:59")
        try:
            sh, sm = (int(x) for x in start_s.split(":", 1))
            eh, em = (int(x) for x in end_s.split(":", 1))
            s_min, e_min = sh * 60 + sm, eh * 60 + em
        except ValueError:
            return True
        if s_min <= e_min:
            if s_min <= cur_min <= e_min:
                return True
        else:
            # Overnight window, e.g. 22:00 -> 06:00
            if cur_min >= s_min or cur_min <= e_min:
                return True
    return False


def _build_keyframes_strip(
    ring: list[tuple[float, np.ndarray]], current_frame: np.ndarray, now_ts: float
) -> str | None:
    """Stitches up to 3 temporal frames [pre, mid, current] horizontally with time-offset badges."""
    panels: list[tuple[str, np.ndarray]] = []
    if len(ring) >= 2:
        t0, f0 = ring[0]
        t1, f1 = ring[len(ring) // 2]
        panels.append((f"T-{max(1, round(now_ts - t0))}s", f0))
        panels.append((f"T-{max(1, round(now_ts - t1))}s", f1))
    elif len(ring) == 1:
        t0, f0 = ring[0]
        panels.append((f"T-{max(1, round(now_ts - t0))}s", f0))
    panels.append(("T-0s", _resize_max_side(current_frame, 320)))
    if len(panels) < 2:
        return None
    target_h = 180
    target_w = 240
    tiles: list[np.ndarray] = []
    for label, img in panels:
        tile = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (4, 4), (72, 24), (15, 23, 42), -1)
        cv2.putText(
            tile,
            label,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    strip = cv2.hconcat(tiles)
    return encode(strip, 72)


@dataclass
class RealtimeStreamState:
    stream: Stream
    stopped: bool = False
    # Decoupled video capture state
    frame_seq: int = 0
    latest_frame: np.ndarray | None = None
    frame_width: int = 0
    frame_height: int = 0
    video_fps: float = 0.0
    frames_captured: int = 0
    capture_error: str | None = None
    # Decoupled AI inference state
    meta_seq: int = 0
    detections: list[Data] = field(default_factory=list)
    score: float = 0.0
    latency_ms: float = 0.0
    infer_fps: float = 0.0
    engine: str = ""
    active_plugins: list[str] = field(default_factory=list)
    plugin_results: dict[str, Data] = field(default_factory=dict)
    frames_sampled: int = 0
    triggers: int = 0
    infer_error: str | None = None
    updated_at: float = field(default_factory=time.time)
    # Waiter sets for zero-latency MJPEG + SSE fan-out
    frame_waiters: set[asyncio.Event] = field(default_factory=set)
    meta_waiters: set[asyncio.Event] = field(default_factory=set)
    # Per-stream lazy JPEG byte cache keyed by (annotated, quality, max_width) -> (cache_key, jpg_bytes)
    jpeg_cache: dict[tuple[bool, int, int], tuple[tuple[int, int], bytes]] = field(
        default_factory=dict
    )
    # Compact temporal ring buffer: (monotonic_ts, 320px BGR frame) for multi-frame VLM review
    ring_buffer: deque[tuple[float, np.ndarray]] = field(
        default_factory=lambda: deque(maxlen=6)
    )
    last_ring_ts: float = 0.0
    trigger_task: asyncio.Task[None] | None = None

    def notify_frame(self) -> None:
        for ev in list(self.frame_waiters):
            ev.set()

    def notify_meta(self) -> None:
        for ev in list(self.meta_waiters):
            ev.set()

    def mark_stopped(self) -> None:
        self.stopped = True
        self.notify_frame()
        self.notify_meta()

    def hud_text(self) -> str:
        eng = (self.engine or _effective_engine_name(self.stream)).upper()
        return (
            f"{self.stream.id.upper()[:20]} | {eng} "
            f"| {len(self.detections)} objs | {self.latency_ms}ms"
        )

    def meta_payload(self) -> Data:
        return {
            "id": self.stream.id,
            "running": not self.stopped,
            "mode": "realtime",
            "analysis_mode": _effective_analysis_mode(self.stream),
            "protocol": _stream_protocol(self.stream),
            "annotated": bool(self.stream.annotate),
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "detections": self.detections,
            "score": self.score,
            "latency_ms": self.latency_ms,
            "engine": self.engine or _effective_engine_name(self.stream),
            "active_plugins": list(self.active_plugins),
            "plugin_results": dict(self.plugin_results),
            "frames_sampled": self.frames_sampled,
            "frames_captured": self.frames_captured,
            "video_fps": round(self.video_fps, 1),
            "infer_fps": round(self.infer_fps, 1),
            "triggers": self.triggers,
            "updated_at": self.updated_at,
            "error": self.capture_error or self.infer_error,
        }


class Streams:
    """Hybrid two-tier stream runtime:
    1. Realtime Media Tier: decoupled high-FPS video capture + async latest-frame AI inference
       + MJPEG live stream + SSE detection metadata stream.
    2. High-Density Timing-Wheel Tier: single O(log N) min-heap event loop multiplexing 10,000+ streams
       per worker (100,000+ across cluster) with minimal memory overhead.
    """

    def __init__(
        self,
        registry: Registry,
        send: Callable[[str, Data], Awaitable[None]],
        gb28181: Gb28181Server | None = None,
    ):
        self.registry = registry
        self.send = send
        self.gb28181 = gb28181
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.infer_tasks: dict[str, asyncio.Task[None]] = {}
        self.states: dict[str, RealtimeStreamState] = {}
        self.snapshots: dict[str, Data] = {}
        self.raw_frames: dict[
            str, tuple[int, np.ndarray, list[Data], list[Any] | None, str, bool]
        ] = {}
        self._encoded_cache: dict[tuple[str, bool, int], tuple[int, str]] = {}
        self.mux_streams: dict[str, Stream] = {}
        self.mux_gen: dict[str, int] = {}
        self.mux_heap: list[tuple[float, int, str]] = []
        self.mux_task: asyncio.Task[None] | None = None
        self.mux_frames: int = 0
        self.realtime_frames: int = 0
        self.lock = asyncio.Lock()
        cpu_n = os.cpu_count() or 4
        # Keep infer_workers * ORT intra_op_threads (~2) within physical core budget to prevent HT thrashing
        default_infer_workers = max(1, min(4, cpu_n // 4))
        infer_workers = int(
            os.getenv("OMNI_INFER_WORKERS", "") or default_infer_workers
        )
        io_workers = int(os.getenv("OMNI_IO_WORKERS", "") or max(4, min(16, cpu_n * 2)))
        capture_workers = int(
            os.getenv("OMNI_CAPTURE_WORKERS", "") or max(8, min(32, cpu_n * 4))
        )
        self._infer_pool = ThreadPoolExecutor(
            max_workers=max(1, infer_workers), thread_name_prefix="omni-infer"
        )
        self._io_pool = ThreadPoolExecutor(
            max_workers=max(2, io_workers), thread_name_prefix="omni-io"
        )
        # Dedicated capture pool so slow/offline cameras never starve MJPEG/multiplex encoding.
        self._capture_pool = ThreadPoolExecutor(
            max_workers=max(4, capture_workers), thread_name_prefix="omni-cap"
        )

    def _run_infer_sync(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Awaitable[Any]:
        loop = asyncio.get_running_loop()
        call = (
            functools.partial(fn, *args, **kwargs)
            if kwargs
            else functools.partial(fn, *args)
        )
        return loop.run_in_executor(self._infer_pool, call)

    def _run_io_sync(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Awaitable[Any]:
        loop = asyncio.get_running_loop()
        call = (
            functools.partial(fn, *args, **kwargs)
            if kwargs
            else functools.partial(fn, *args)
        )
        return loop.run_in_executor(self._io_pool, call)

    def _run_capture_sync(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Awaitable[Any]:
        loop = asyncio.get_running_loop()
        call = (
            functools.partial(fn, *args, **kwargs)
            if kwargs
            else functools.partial(fn, *args)
        )
        return loop.run_in_executor(self._capture_pool, call)

    def active_realtime_ids(self) -> list[str]:
        return sorted(self.tasks.keys())

    def has_realtime(self, key: str) -> bool:
        state = self.states.get(key)
        return state is not None and not state.stopped

    def encode_mjpeg_frame(
        self,
        key: str,
        *,
        annotated: bool = False,
        quality: int = 78,
        max_width: int = 0,
    ) -> tuple[tuple[int, int], bytes] | None:
        state = self.states.get(key)
        if state is None or state.latest_frame is None:
            return None
        frame = state.latest_frame
        fseq = state.frame_seq
        mseq = state.meta_seq if annotated else 0
        cache_ver = (fseq, mseq)
        ckey = (annotated, quality, max_width)
        cached = state.jpeg_cache.get(ckey)
        if cached is not None and cached[0] == cache_ver:
            return cached
        work = frame
        if annotated:
            roi_eff = _effective_roi(state.stream)
            rendered = annotate_frame(
                work, list(state.detections), roi_eff, state.hud_text()
            )
            if max_width > 0:
                rendered = _resize_max_side(rendered, max_width)
            jpg = encode_jpeg_bytes(rendered, quality)
        else:
            if max_width > 0:
                work = _resize_max_side(work, max_width)
            jpg = encode_jpeg_bytes(work, quality)
        if len(state.jpeg_cache) >= 8 and ckey not in state.jpeg_cache:
            state.jpeg_cache.clear()
        state.jpeg_cache[ckey] = (cache_ver, jpg)
        return (cache_ver, jpg)

    async def iter_mjpeg(
        self,
        key: str,
        *,
        annotated: bool = False,
        quality: int = 78,
        max_fps: float = 30.0,
        max_width: int = 0,
    ) -> AsyncIterator[bytes]:
        state = self.states.get(key)
        if state is None or state.stopped:
            return
        ev = asyncio.Event()
        state.frame_waiters.add(ev)
        last_sent_ver: tuple[int, int] | None = None
        last_emit_at = 0.0
        min_interval = 1.0 / max(1.0, min(max_fps, 60.0))
        try:
            while not state.stopped and self.states.get(key) is state:
                ev.clear()
                now_mono = time.monotonic()
                has_new = state.latest_frame is not None and (
                    last_sent_ver is None
                    or state.frame_seq != last_sent_ver[0]
                    or (annotated and state.meta_seq != last_sent_ver[1])
                )
                keepalive_due = (
                    state.latest_frame is not None and (now_mono - last_emit_at) >= 10.0
                )
                if has_new or keepalive_due:
                    if last_emit_at > 0.0 and has_new:
                        wait_gap = min_interval - (now_mono - last_emit_at)
                        if wait_gap > 0.002:
                            await asyncio.sleep(wait_gap)
                    encoded = await self._run_io_sync(
                        self.encode_mjpeg_frame,
                        key,
                        annotated=annotated,
                        quality=quality,
                        max_width=max_width,
                    )
                    if encoded is not None:
                        ver, jpg = encoded
                        last_sent_ver = ver
                        last_emit_at = time.monotonic()
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        yield header + jpg + b"\r\n"
                        continue
                try:
                    await asyncio.wait_for(ev.wait(), timeout=10.0)
                except TimeoutError:
                    continue
        finally:
            state.frame_waiters.discard(ev)

    async def iter_multiplex(self, items: list[StreamMuxItem]) -> AsyncIterator[bytes]:
        """Multiplexes JPEG frames and detection metadata for multiple streams over one connection."""
        active_items: list[tuple[StreamMuxItem, RealtimeStreamState]] = []
        seen_ids: set[str] = set()
        for item in items:
            if item.id in seen_ids:
                continue
            state = self.states.get(item.id)
            if state is None or state.stopped:
                continue
            seen_ids.add(item.id)
            active_items.append((item, state))
        if not active_items:
            return

        # Priority queues: kind=2 metadata is never dropped and always drained before frames,
        # while stale kind=1 frames drop oldest-first if a slow client falls behind.
        meta_q: deque[bytes] = deque()
        frame_q: deque[bytes] = deque(maxlen=max(16, len(active_items) * 4))
        ready = asyncio.Event()

        def _enqueue(packet: bytes, *, droppable: bool) -> None:
            if droppable:
                frame_q.append(packet)
            else:
                if len(meta_q) >= max(64, len(active_items) * 8):
                    meta_q.popleft()
                meta_q.append(packet)
            ready.set()

        async def _pump_frames(item: StreamMuxItem, state: RealtimeStreamState) -> None:
            ev = asyncio.Event()
            state.frame_waiters.add(ev)
            last_sent_ver: tuple[int, int] | None = None
            last_emit_at = 0.0
            min_interval = 1.0 / max(1.0, min(item.max_fps, 60.0))
            try:
                while not state.stopped and self.states.get(item.id) is state:
                    ev.clear()
                    now_mono = time.monotonic()
                    has_new = state.latest_frame is not None and (
                        last_sent_ver is None
                        or state.frame_seq != last_sent_ver[0]
                        or (item.annotated and state.meta_seq != last_sent_ver[1])
                    )
                    if has_new:
                        if last_emit_at > 0.0:
                            wait_gap = min_interval - (now_mono - last_emit_at)
                            if wait_gap > 0.002:
                                await asyncio.sleep(wait_gap)
                        encoded = await self._run_io_sync(
                            self.encode_mjpeg_frame,
                            item.id,
                            annotated=item.annotated,
                            quality=item.quality,
                            max_width=item.max_width,
                        )
                        if encoded is not None:
                            ver, jpg = encoded
                            last_sent_ver = ver
                            last_emit_at = time.monotonic()
                            _enqueue(
                                pack_mux_packet(MUX_KIND_FRAME, item.id, jpg),
                                droppable=True,
                            )
                            continue
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=10.0)
                    except TimeoutError:
                        continue
            finally:
                state.frame_waiters.discard(ev)

        async def _pump_meta(item: StreamMuxItem, state: RealtimeStreamState) -> None:
            ev = asyncio.Event()
            state.meta_waiters.add(ev)
            last_sent_meta = -1
            last_sent_fps_at = 0.0
            try:
                while not state.stopped and self.states.get(item.id) is state:
                    ev.clear()
                    now_mono = time.monotonic()
                    if (
                        state.meta_seq != last_sent_meta
                        or (now_mono - last_sent_fps_at) >= 2.0
                    ):
                        last_sent_meta = state.meta_seq
                        last_sent_fps_at = now_mono
                        payload = json.dumps(
                            state.meta_payload(), ensure_ascii=False
                        ).encode("utf-8")
                        _enqueue(
                            pack_mux_packet(MUX_KIND_META, item.id, payload),
                            droppable=False,
                        )
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=10.0)
                    except TimeoutError:
                        continue
            finally:
                state.meta_waiters.discard(ev)

        pump_tasks: list[asyncio.Task[None]] = []
        for item, state in active_items:
            pump_tasks.append(asyncio.create_task(_pump_meta(item, state)))
            if item.include_frames:
                pump_tasks.append(asyncio.create_task(_pump_frames(item, state)))

        try:
            while any(not t.done() for t in pump_tasks) or meta_q or frame_q:
                if meta_q:
                    yield meta_q.popleft()
                    continue
                if frame_q:
                    yield frame_q.popleft()
                    continue
                ready.clear()
                if not any(not t.done() for t in pump_tasks):
                    break
                try:
                    await asyncio.wait_for(ready.wait(), timeout=12.0)
                except TimeoutError:
                    yield pack_mux_packet(MUX_KIND_KEEPALIVE, "", b"")
                    continue
        finally:
            for t in pump_tasks:
                t.cancel()
            await asyncio.gather(*pump_tasks, return_exceptions=True)

    async def iter_events(self, key: str) -> AsyncIterator[str]:
        state = self.states.get(key)
        if state is None or state.stopped:
            return
        ev = asyncio.Event()
        state.meta_waiters.add(ev)
        last_sent_meta = -1
        last_sent_fps_at = 0.0
        try:
            while not state.stopped and self.states.get(key) is state:
                ev.clear()
                now_mono = time.monotonic()
                if (
                    state.meta_seq != last_sent_meta
                    or (now_mono - last_sent_fps_at) >= 2.0
                ):
                    last_sent_meta = state.meta_seq
                    last_sent_fps_at = now_mono
                    payload = json.dumps(state.meta_payload(), ensure_ascii=False)
                    yield f"data: {payload}\n\n"
                try:
                    await asyncio.wait_for(ev.wait(), timeout=15.0)
                except TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            state.meta_waiters.discard(ev)

    def snapshot(
        self,
        key: str,
        *,
        raw: bool = False,
        include_image: bool = True,
        max_width: int = 0,
    ) -> Data | None:
        mw = max(0, min(int(max_width or 0), 3840))
        state = self.states.get(key)
        if state is not None:
            snap = state.meta_payload()
            if not include_image:
                snap["image"] = None
                if raw:
                    snap["annotated"] = False
                return snap
            frame = state.latest_frame
            if frame is not None:
                use_annotated = (not raw) and bool(state.stream.annotate)
                seq_key = (
                    state.frame_seq * 1_000_000 + state.meta_seq
                    if use_annotated
                    else state.frame_seq
                )
                cache_key = (key, use_annotated, mw)
                cached = self._encoded_cache.get(cache_key)
                if cached is not None and cached[0] == seq_key:
                    img = cached[1]
                elif use_annotated:
                    roi_eff = _effective_roi(state.stream)
                    annotated = annotate_frame(
                        frame, list(state.detections), roi_eff, state.hud_text()
                    )
                    if mw > 0:
                        annotated = _resize_max_side(annotated, mw)
                    img = encode(annotated, 82)
                    if len(self._encoded_cache) >= 128:
                        self._encoded_cache.clear()
                    self._encoded_cache[cache_key] = (seq_key, img)
                else:
                    work = _resize_max_side(frame, mw) if mw > 0 else frame
                    img = encode(work)
                    if len(self._encoded_cache) >= 128:
                        self._encoded_cache.clear()
                    self._encoded_cache[cache_key] = (seq_key, img)
                snap["image"] = img
                snap["annotated"] = use_annotated
            else:
                snap["image"] = None
                if raw:
                    snap["annotated"] = False
            return snap
        if key in self.snapshots:
            snap = dict(self.snapshots[key])
            if not include_image:
                snap["image"] = None
                if raw:
                    snap["annotated"] = False
                return snap
            frame_state = self.raw_frames.get(key)
            if frame_state is not None:
                seq, frame, tracked, roi, hud, want_annotate = frame_state
                use_annotated = (not raw) and want_annotate
                cache_key = (key, use_annotated, mw)
                cached = self._encoded_cache.get(cache_key)
                if cached is not None and cached[0] == seq:
                    img = cached[1]
                elif use_annotated:
                    annotated = annotate_frame(frame, tracked, roi, hud)
                    if mw > 0:
                        annotated = _resize_max_side(annotated, mw)
                    img = encode(annotated, 82)
                    self._encoded_cache[cache_key] = (seq, img)
                else:
                    work = _resize_max_side(frame, mw) if mw > 0 else frame
                    img = encode(work)
                    self._encoded_cache[cache_key] = (seq, img)
                snap["image"] = img
                snap["annotated"] = use_annotated
            elif raw:
                snap["annotated"] = False
            return snap
        if key in self.mux_streams:
            s = self.mux_streams[key]
            return {
                "id": s.id,
                "running": True,
                "mode": "multiplexed",
                "simulated": True,
                "image": None,
                "annotated": False,
                "detections": [],
                "score": 0.0,
                "frames_sampled": self.mux_frames // max(1, len(self.mux_streams)),
                "triggers": 0,
                "updated_at": time.time(),
                "error": None,
            }
        return None

    def stats(self) -> Data:
        return {
            "realtime_streams": len(self.tasks),
            "multiplexed_streams": len(self.mux_streams),
            "active_streams": len(self.tasks) + len(self.mux_streams),
            "max_streams": int(os.getenv("OMNI_WORKER_MAX_STREAMS", "10000")),
            "processed_frames": self.realtime_frames + self.mux_frames,
        }

    async def stop(self, key: str) -> None:
        async with self.lock:
            tasks = self._detach(key)
        if tasks:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def _detach(self, key: str) -> list[asyncio.Task[None]]:
        state = self.states.pop(key, None)
        if state is not None:
            state.mark_stopped()
        self.snapshots.pop(key, None)
        self.raw_frames.pop(key, None)
        for ckey in [k for k in self._encoded_cache if k[0] == key]:
            self._encoded_cache.pop(ckey, None)
        self.mux_streams.pop(key, None)
        self.mux_gen.pop(key, None)
        tasks: list[asyncio.Task[None]] = []
        if state is not None and state.trigger_task is not None:
            tasks.append(state.trigger_task)
            state.trigger_task = None
        if cap_task := self.tasks.pop(key, None):
            tasks.append(cap_task)
        if inf_task := self.infer_tasks.pop(key, None):
            tasks.append(inf_task)
        return tasks

    def _spawn_realtime(self, s: Stream) -> None:
        active_plugins = [m.plugin for m in _enabled_plugin_mounts(s)]
        state = RealtimeStreamState(
            stream=s,
            engine=_effective_engine_name(s),
            active_plugins=active_plugins,
        )
        self.states[s.id] = state
        self.snapshots[s.id] = {**state.meta_payload(), "image": None}
        self.tasks[s.id] = asyncio.create_task(self._capture_loop(state))
        self.infer_tasks[s.id] = asyncio.create_task(self._infer_loop(state))

    def _build_base_engine_spec(self, s: Stream) -> AlgorithmSpec:
        cfg = s.engine_config
        engine = (cfg.engine if cfg and cfg.engine else None) or (
            s.algorithm.engine
            if s.algorithm and s.algorithm.engine != "plugin"
            else "onnx"
        )
        raw_path = (
            (cfg.weight or cfg.path)
            if cfg
            else (s.algorithm.path if s.algorithm else None)
        )
        if not raw_path and engine not in ("mock", "http", "triton"):
            default_w = find_default_onnx_weight()
            if default_w is not None:
                raw_path = str(default_w)
        device = (cfg.device if cfg else None) or (
            s.algorithm.device if s.algorithm else None
        )
        precision = (cfg.precision if cfg else None) or (
            s.algorithm.precision if s.algorithm else None
        )
        url = (cfg.url if cfg else None) or (s.algorithm.url if s.algorithm else None)
        base_thres = (
            cfg.threshold
            if cfg and cfg.threshold is not None
            else (
                s.algorithm.threshold
                if s.algorithm and s.algorithm.threshold is not None
                else 0.2
            )
        )
        cache_id = f"_base:{engine}:{raw_path or ''}:{device or 'auto'}:{precision or 'default'}:{url or ''}"
        return AlgorithmSpec(
            id=cache_id,
            name=f"Stream Base ({engine})",
            engine=engine,
            path=raw_path,
            device=device,
            precision=precision,
            url=url,
            threshold=base_thres,
            iou_threshold=cfg.iou_threshold if cfg else None,
            max_det=cfg.max_det if cfg else None,
            labels=cfg.labels if cfg else None,
            annotate=False,
        )

    def _infer_stream_frame(self, s: Stream, frame: np.ndarray) -> Data:
        """Runs shared base CV engine once (if needed) and fans out to all mounted algorithm plugins."""
        mounts = _enabled_plugin_mounts(s)
        if not mounts:
            if s.algorithm is None:
                res = self.registry.infer(
                    self._build_base_engine_spec(s),
                    {
                        "_frame": frame,
                        "annotate": False,
                        "roi": s.roi,
                        "classes": None,
                    },
                )
                all_dets = list(res.get("detections", []))
                out = dict(res)
                out["all_detections"] = all_dets
                return out
            # Keep full base detections prior to stream-level class filtering so visual_index retains
            # secondary objects (e.g. cell phone, backpack) alongside primary alert targets.
            res = self.registry.infer(
                s.algorithm,
                {
                    "_frame": frame,
                    "annotate": False,
                    "roi": s.roi or s.algorithm.roi,
                    "classes": s.algorithm.classes if s.algorithm.classes else None,
                },
            )
            all_dets = list(res.get("detections", []))
            out = dict(res)
            out["all_detections"] = all_dets
            return out

        t0 = time.perf_counter()
        with self.registry.lock:
            plugin_classes = {
                m.plugin: self.registry.plugins.get(m.plugin) for m in mounts
            }
        need_base = any(
            getattr(cls, "requires_base_model", False)
            for cls in plugin_classes.values()
            if cls is not None
        )

        base_spec = self._build_base_engine_spec(s) if need_base else None
        base_dets: list[Data] | None = None
        engine_label = _effective_engine_name(s)
        if base_spec is not None:
            # Use the lowest threshold across base config and base-dependent plugins so no plugin misses candidates
            cand_thresholds = [
                float(base_spec.threshold) if base_spec.threshold is not None else 0.25
            ]
            for m in mounts:
                cls = plugin_classes.get(m.plugin)
                if (
                    cls is not None
                    and getattr(cls, "requires_base_model", False)
                    and m.threshold is not None
                ):
                    cand_thresholds.append(float(m.threshold))
            base_res = self.registry.infer(
                base_spec,
                {
                    "_frame": frame,
                    "annotate": False,
                    "threshold": max(0.05, min(cand_thresholds)),
                },
            )
            base_dets = list(base_res.get("detections", []))
            engine_label = str(base_res.get("engine", base_spec.engine))

        merged_dets: list[Data] = []
        plugin_results: dict[str, Data] = {}
        max_plugin_score = 0.0
        for m in mounts:
            cls = plugin_classes.get(m.plugin)
            uses_base = bool(
                cls is not None and getattr(cls, "requires_base_model", False)
            )
            mount_spec = AlgorithmSpec(
                id=f"_mount:{s.id}:{m.plugin}",
                name=m.plugin,
                engine="plugin",
                plugin=m.plugin,
                path=base_spec.path if base_spec else None,
                device=base_spec.device
                if base_spec
                else (s.engine_config.device if s.engine_config else None),
                threshold=m.threshold,
                classes=m.classes,
                roi=s.roi,
                annotate=False,
                params=m.params,
            )
            mount_in: Data = {
                "_frame": frame,
                "annotate": False,
                "roi": s.roi,
                "classes": m.classes if m.classes is not None else s.classes,
            }
            if m.threshold is not None:
                mount_in["threshold"] = float(m.threshold)
            if uses_base and base_dets is not None:
                mount_in["detections"] = [dict(d) for d in base_dets]
            res = self.registry.infer(mount_spec, mount_in)
            p_dets = list(res.get("detections", []))
            for d in p_dets:
                tagged = dict(d)
                tagged["plugin"] = m.plugin
                merged_dets.append(tagged)
            p_score = float(res.get("score", 0.0) or 0.0)
            max_plugin_score = max(max_plugin_score, p_score)
            summary = {
                k: v
                for k, v in res.items()
                if k not in ("detections", "annotated_image", "image", "engine")
            }
            summary["count"] = len(p_dets)
            summary["score"] = round(p_score, 4)
            plugin_results[m.plugin] = summary

        total_ms = (time.perf_counter() - t0) * 1000.0
        det_score = max((float(d["score"]) for d in merged_dets), default=0.0)
        return {
            "detections": merged_dets,
            "all_detections": list(base_dets)
            if base_dets is not None
            else list(merged_dets),
            "score": max(det_score, max_plugin_score),
            "engine": engine_label,
            "latency_ms": round(total_ms, 2),
            "active_plugins": [m.plugin for m in mounts],
            "plugin_results": plugin_results,
        }

    async def start(self, s: Stream) -> None:
        if not _is_multiplexed_stream(s):
            await asyncio.to_thread(validate_stream_url, s.url)
        async with self.lock:
            old_tasks = self._detach(s.id)
        if old_tasks:
            for t in old_tasks:
                t.cancel()
            await asyncio.gather(*old_tasks, return_exceptions=True)
        async with self.lock:
            if _is_multiplexed_stream(s):
                gen = self.mux_gen.get(s.id, 0) + 1
                self.mux_gen[s.id] = gen
                self.mux_streams[s.id] = s
                heapq.heappush(self.mux_heap, (time.monotonic(), gen, s.id))
                self._ensure_mux_loop()
                return
            self._spawn_realtime(s)

    async def start_batch(self, items: list[Stream]) -> Data:
        for s in items:
            if not _is_multiplexed_stream(s):
                await asyncio.to_thread(validate_stream_url, s.url)
        old_tasks: list[asyncio.Task[None]] = []
        async with self.lock:
            for s in items:
                old_tasks.extend(self._detach(s.id))
        if old_tasks:
            for t in old_tasks:
                t.cancel()
            await asyncio.gather(*old_tasks, return_exceptions=True)
        async with self.lock:
            now_mono = time.monotonic()
            started_mux = 0
            started_rt = 0
            for idx, s in enumerate(items):
                if _is_multiplexed_stream(s):
                    gen = self.mux_gen.get(s.id, 0) + 1
                    self.mux_gen[s.id] = gen
                    self.mux_streams[s.id] = s
                    heapq.heappush(
                        self.mux_heap, (now_mono + (idx % 1000) * 0.001, gen, s.id)
                    )
                    started_mux += 1
                else:
                    self._spawn_realtime(s)
                    started_rt += 1
            if started_mux > 0:
                self._ensure_mux_loop()
            return {
                "started": started_mux + started_rt,
                "realtime": started_rt,
                "multiplexed": started_mux,
            }

    async def stop_batch(self, ids: list[str]) -> Data:
        tasks_to_stop: list[asyncio.Task[None]] = []
        async with self.lock:
            for key in ids:
                tasks_to_stop.extend(self._detach(key))
        if tasks_to_stop:
            for t in tasks_to_stop:
                t.cancel()
            await asyncio.gather(*tasks_to_stop, return_exceptions=True)
        return {"stopped": len(ids)}

    def _ensure_mux_loop(self) -> None:
        if self.mux_task is None or self.mux_task.done():
            self.mux_task = asyncio.create_task(self._run_mux_wheel())

    async def _run_mux_wheel(self) -> None:
        """Single-coroutine O(log N) timing wheel capable of scheduling 10,000+ multiplexed streams."""
        try:
            while self.mux_streams:
                now = time.monotonic()
                processed = 0
                batch_limit = 512
                while (
                    self.mux_heap
                    and self.mux_heap[0][0] <= now
                    and processed < batch_limit
                ):
                    _, gen, sid = heapq.heappop(self.mux_heap)
                    stream = self.mux_streams.get(sid)
                    if stream is None or self.mux_gen.get(sid) != gen:
                        continue
                    self.mux_frames += 1
                    processed += 1
                    interval = 1.0 / max(0.05, min(stream.fps, 2.0))
                    heapq.heappush(self.mux_heap, (now + interval, gen, sid))
                if len(self.mux_heap) > len(self.mux_streams) * 3 + 1024:
                    self.mux_heap = [
                        (t, g, sid)
                        for (t, g, sid) in self.mux_heap
                        if sid in self.mux_streams and self.mux_gen.get(sid) == g
                    ]
                    heapq.heapify(self.mux_heap)
                sleep_for = 0.05
                if self.mux_heap:
                    sleep_for = max(
                        0.01, min(0.1, self.mux_heap[0][0] - time.monotonic())
                    )
                await asyncio.sleep(sleep_for)
        except asyncio.CancelledError:
            pass

    async def close_all(self, *, shutdown_pools: bool = False) -> None:
        for key in list(self.tasks):
            await self.stop(key)
        self.mux_streams.clear()
        if self.mux_task:
            self.mux_task.cancel()
            await asyncio.gather(self.mux_task, return_exceptions=True)
        if shutdown_pools:
            self._infer_pool.shutdown(wait=False, cancel_futures=True)
            self._io_pool.shutdown(wait=False, cancel_futures=True)
            self._capture_pool.shutdown(wait=False, cancel_futures=True)

    async def _capture_loop(self, state: RealtimeStreamState) -> None:
        """Dedicated smooth video capture loop — completely decoupled from AI inference."""
        s = state.stream
        sampler: Sampler | None = None
        gb_session: Gb28181PlaySession | None = None
        secret_pwd = str((s.source_config or {}).get("password") or "")
        log = logging.getLogger(__name__)
        sid_tok = stream_id_var.set(s.id)
        last_err_msg = ""
        last_err_logged_at = 0.0
        had_error = False
        last_frame_mono = 0.0
        gb_started_mono = 0.0
        log.info(
            "stream sampler started",
            extra={
                "omni_fields": {
                    "stream_id": s.id,
                    "engine": _effective_engine_name(s),
                    "analysis_mode": _effective_analysis_mode(s),
                    "fps": s.fps,
                }
            },
        )
        try:
            loop = asyncio.get_running_loop()
            while not state.stopped:
                start = loop.time()
                try:
                    if sampler is None:
                        if _is_realtime_gb28181(s) and not (
                            (s.source_config or {}).get("media_url")
                        ):
                            if self.gb28181 is None or not self.gb28181.running:
                                raise ValueError(
                                    "GB28181 SIP server is not running; enable it in device settings"
                                )
                            gb_dev, gb_ch = parse_gb28181_url(s.url, s.source_config)
                            gb_transport = str(
                                (s.source_config or {}).get("transport") or ""
                            )
                            gb_session = await self.gb28181.start_play(
                                gb_dev, gb_ch, transport=gb_transport
                            )
                            gb_started_mono = loop.time()
                        sampler = await self._run_capture_sync(Sampler, s, gb_session)
                    frame = await self._run_capture_sync(
                        sampler.read_frame, apply_diff=False
                    )
                    if frame is not None:
                        recovered_or_first = had_error or state.frames_captured == 0
                        if had_error:
                            had_error = False
                            last_err_msg = ""
                            state.capture_error = None
                            log.info(
                                "stream sampler recovered",
                                extra={"omni_fields": {"stream_id": s.id}},
                            )
                        now_mono = loop.time()
                        if last_frame_mono > 0.0:
                            dt = now_mono - last_frame_mono
                            if dt > 0.001:
                                inst_fps = min(60.0, 1.0 / dt)
                                state.video_fps = (
                                    inst_fps
                                    if state.video_fps <= 0.0
                                    else state.video_fps * 0.8 + inst_fps * 0.2
                                )
                        last_frame_mono = now_mono
                        h, w = frame.shape[:2]
                        state.latest_frame = frame
                        state.frame_width = w
                        state.frame_height = h
                        state.frame_seq += 1
                        state.frames_captured += 1
                        state.capture_error = None
                        state.notify_frame()
                        if recovered_or_first:
                            state.updated_at = time.time()
                            state.meta_seq += 1
                            self.snapshots[s.id] = {
                                **state.meta_payload(),
                                "image": None,
                            }
                            state.notify_meta()
                    elif gb_session is not None and gb_session.receiver is not None:
                        rec = gb_session.receiver
                        now_mono = loop.time()
                        if rec.is_closed:
                            raise OSError("GB28181 media session closed by device")
                        if (
                            rec.packets == 0
                            and gb_started_mono > 0.0
                            and (now_mono - gb_started_mono)
                            >= _GB_NO_PACKET_RECONNECT_SEC
                        ):
                            raise OSError(
                                f"GB28181 RTP timeout: no packets received on port {rec.rtp_port}"
                            )
                        if (
                            rec.packets > 0
                            and rec.last_packet_at > 0.0
                            and (time.time() - rec.last_packet_at)
                            >= _GB_STALE_PACKET_RECONNECT_SEC
                        ):
                            raise OSError("GB28181 RTP media stream stalled")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    err_msg = sanitize_error(str(exc) or type(exc).__name__, secret_pwd)
                    state.capture_error = err_msg
                    state.updated_at = time.time()
                    state.meta_seq += 1
                    self.snapshots[s.id] = {**state.meta_payload(), "image": None}
                    state.notify_meta()
                    # Tear down dead/stalled GB28181 session so the next iteration re-INVITEs cleanly.
                    if gb_session is not None:
                        old_sampler, sampler = sampler, None
                        old_gb, gb_session = gb_session, None
                        gb_started_mono = 0.0
                        if old_sampler is not None:
                            await asyncio.shield(
                                self._run_capture_sync(old_sampler.close)
                            )
                        if self.gb28181 is not None:
                            await asyncio.shield(self.gb28181.stop_play(old_gb.call_id))
                    now_mono = time.monotonic()
                    if (
                        err_msg != last_err_msg
                        or (now_mono - last_err_logged_at) >= 30.0
                    ):
                        log.warning(
                            "stream %s failed (%s): %s",
                            s.id,
                            type(exc).__name__,
                            err_msg,
                            extra={"omni_fields": {"stream_id": s.id}},
                        )
                        last_err_msg = err_msg
                        last_err_logged_at = now_mono
                    had_error = True
                    await asyncio.sleep(1.0)
                    continue
                target_fps = sampler.playback_fps() if sampler is not None else 25.0
                sleep_for = start + (1.0 / max(1.0, target_fps)) - loop.time()
                if sleep_for > 0.0:
                    await asyncio.sleep(sleep_for)
        finally:
            log.info(
                "stream sampler stopped",
                extra={
                    "omni_fields": {
                        "stream_id": s.id,
                        "frames_captured": state.frames_captured,
                        "frames_sampled": state.frames_sampled,
                        "triggers": state.triggers,
                    }
                },
            )
            stream_id_var.reset(sid_tok)
            if sampler is not None:
                await asyncio.shield(asyncio.to_thread(sampler.close))
            if gb_session is not None and self.gb28181 is not None:
                await asyncio.shield(self.gb28181.stop_play(gb_session.call_id))

    async def _infer_loop(self, state: RealtimeStreamState) -> None:
        """Async latest-frame AI inference loop — never blocks video playback."""
        s = state.stream
        tracker = IoUTracker()
        next_event = 0.0
        track_cooldowns: dict[int, float] = {}
        last_inferred_seq = 0
        last_infer_mono = 0.0
        prev_gray: np.ndarray | None = None
        log = logging.getLogger(__name__)
        sid_tok = stream_id_var.set(s.id)
        ev = asyncio.Event()
        state.frame_waiters.add(ev)
        last_err_msg = ""
        last_err_logged_at = 0.0
        try:
            loop = asyncio.get_running_loop()
            while not state.stopped:
                ev.clear()
                if state.frame_seq <= last_inferred_seq or state.latest_frame is None:
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=1.0)
                    except TimeoutError:
                        continue
                    if state.stopped or state.latest_frame is None:
                        continue
                    if state.frame_seq <= last_inferred_seq:
                        continue

                start = loop.time()
                frame = state.latest_frame
                last_inferred_seq = state.frame_seq

                try:
                    # Respect arming schedule (skip inference & triggers outside schedule)
                    if s.schedule and not _in_arming_schedule(s.schedule):
                        await asyncio.sleep(1.0)
                        continue

                    # Maintain compact 1fps ring buffer for multi-frame temporal VLM review
                    if start - state.last_ring_ts >= 1.0:
                        thumb = await self._run_io_sync(_resize_max_side, frame, 320)
                        state.ring_buffer.append((start, thumb))
                        state.last_ring_ts = start

                    if s.diff:
                        gray = await self._run_io_sync(
                            lambda f: cv2.resize(
                                cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 48)
                            ),
                            frame,
                        )
                        previous, prev_gray = prev_gray, gray
                        if (
                            previous is not None
                            and float(cv2.absdiff(gray, previous).mean()) / 255.0
                            < s.diff
                        ):
                            sleep_for = start + 1.0 / max(0.1, s.fps) - loop.time()
                            if sleep_for > 0.0:
                                await asyncio.sleep(sleep_for)
                            continue

                    h, w = frame.shape[:2]
                    eff_mode = _effective_analysis_mode(s)

                    # Large-model-only natural-language VLM patrol mode (no small model required)
                    if eff_mode == "large_only":
                        state.frames_sampled += 1
                        self.realtime_frames += 1
                        state.detections = []
                        state.score = 1.0
                        state.latency_ms = 0.0
                        state.engine = "large_only"
                        state.active_plugins = []
                        state.plugin_results = {}
                        state.infer_error = None
                        state.updated_at = time.time()
                        state.meta_seq += 1
                        self.snapshots[s.id] = {**state.meta_payload(), "image": None}
                        state.notify_meta()
                        if start >= next_event and (
                            state.trigger_task is None or state.trigger_task.done()
                        ):
                            next_event = start + max(3.0, s.cooldown)
                            state.trigger_task = asyncio.create_task(
                                self._dispatch_trigger(
                                    state,
                                    frame,
                                    [],
                                    1.0,
                                    w,
                                    h,
                                    list(state.ring_buffer),
                                    start,
                                )
                            )
                        sleep_for = (
                            start + 1.0 / max(0.1, float(s.fps or 1.0)) - loop.time()
                        )
                        if sleep_for > 0.0:
                            await asyncio.sleep(sleep_for)
                        continue

                    result = await self._run_infer_sync(
                        self._infer_stream_frame, s, frame
                    )
                    raw_dets = list(result.get("detections", []))
                    all_dets = (
                        list(result["all_detections"])
                        if isinstance(result.get("all_detections"), list)
                        else list(raw_dets)
                    )
                    mounts = _enabled_plugin_mounts(s)
                    # When plugins are mounted, each plugin already applied its own classes filter;
                    # only apply stream-level ROI & exclude_rois here.
                    eff_classes = (
                        None
                        if mounts
                        else (
                            s.classes or (s.algorithm.classes if s.algorithm else None)
                        )
                    )
                    filtered = filter_detections(
                        raw_dets,
                        w,
                        h,
                        classes=eff_classes,
                        roi=_effective_roi(s),
                        exclude_rois=s.exclude_rois,
                    )
                    use_tracker = (
                        s.algorithm.tracker is not False if s.algorithm else True
                    )
                    tracked = (
                        tracker.update(
                            filtered,
                            tripwire=s.tripwire,
                            frame_width=w,
                            frame_height=h,
                        )
                        if use_tracker
                        else filtered
                    )
                    det_score = max((float(d["score"]) for d in tracked), default=0.0)
                    raw_score = result.get("score")
                    if (
                        len(filtered) == len(raw_dets)
                        and isinstance(raw_score, (int, float))
                        and not isinstance(raw_score, bool)
                    ):
                        score = float(raw_score)
                    else:
                        score = det_score
                    lat = float(result.get("latency_ms", 0.0))
                    now_mono = loop.time()
                    if last_infer_mono > 0.0:
                        dt = now_mono - last_infer_mono
                        if dt > 0.001:
                            inst_ifps = min(60.0, 1.0 / dt)
                            state.infer_fps = (
                                inst_ifps
                                if state.infer_fps <= 0.0
                                else state.infer_fps * 0.7 + inst_ifps * 0.3
                            )
                    last_infer_mono = now_mono

                    state.frames_sampled += 1
                    self.realtime_frames += 1
                    state.detections = tracked
                    state.score = score
                    state.latency_ms = round(lat, 1)
                    state.engine = str(result.get("engine", _effective_engine_name(s)))
                    if "active_plugins" in result:
                        state.active_plugins = list(result["active_plugins"])
                    if "plugin_results" in result:
                        state.plugin_results = dict(result["plugin_results"])
                    state.infer_error = None
                    state.updated_at = time.time()
                    state.meta_seq += 1
                    self.snapshots[s.id] = {**state.meta_payload(), "image": None}
                    state.notify_meta()

                    # Evaluate dwell_sec, tripwire, and per-track_id cooldown deduplication
                    eligible = [
                        d
                        for d in tracked
                        if float(d.get("dwell_sec", 0.0))
                        >= float(s.min_dwell_sec or 0.0)
                        and (not s.tripwire or bool(d.get("crossed_line")))
                    ]
                    should_trigger = False
                    if score >= s.threshold and (
                        eligible
                        or (not tracked and not s.tripwire and s.min_dwell_sec <= 0.0)
                    ):
                        if eligible and all("track_id" in d for d in eligible):
                            track_cooldowns = {
                                tid: ts
                                for tid, ts in track_cooldowns.items()
                                if ts > start
                            }
                            fresh_tids = [
                                int(d["track_id"])
                                for d in eligible
                                if track_cooldowns.get(int(d["track_id"]), 0.0) <= start
                            ]
                            if fresh_tids:
                                should_trigger = True
                                for tid in fresh_tids:
                                    track_cooldowns[tid] = start + s.cooldown
                        elif start >= next_event:
                            should_trigger = True
                            next_event = start + s.cooldown

                    if should_trigger and (
                        state.trigger_task is None or state.trigger_task.done()
                    ):
                        state.trigger_task = asyncio.create_task(
                            self._dispatch_trigger(
                                state,
                                frame,
                                list(eligible or tracked),
                                score,
                                w,
                                h,
                                list(state.ring_buffer),
                                start,
                                all_detections=all_dets,
                            )
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    err_msg = str(exc) or type(exc).__name__
                    state.infer_error = err_msg
                    state.updated_at = time.time()
                    state.meta_seq += 1
                    state.notify_meta()
                    now_mono = time.monotonic()
                    if (
                        err_msg != last_err_msg
                        or (now_mono - last_err_logged_at) >= 30.0
                    ):
                        log.warning(
                            "stream %s inference failed (%s): %s",
                            s.id,
                            type(exc).__name__,
                            err_msg,
                            extra={"omni_fields": {"stream_id": s.id}},
                        )
                        last_err_msg = err_msg
                        last_err_logged_at = now_mono
                    await asyncio.sleep(1.0)
                    continue

                sleep_for = start + 1.0 / max(0.1, float(s.fps or 2.0)) - loop.time()
                if sleep_for > 0.0:
                    await asyncio.sleep(sleep_for)
        finally:
            state.frame_waiters.discard(ev)
            stream_id_var.reset(sid_tok)

    async def _dispatch_trigger(
        self,
        state: RealtimeStreamState,
        frame: np.ndarray,
        tracked: list[Data],
        score: float,
        w: int,
        h: int,
        ring_frames: list[tuple[float, np.ndarray]] | None = None,
        now_ts: float | None = None,
        all_detections: list[Data] | None = None,
    ) -> None:
        """Encodes compact trigger frame + temporal keyframes strip and posts /internal/trigger off the inference critical path."""
        s = state.stream
        log = logging.getLogger(__name__)
        try:
            compact = _resize_max_side(frame, 640)
            ch, cw = compact.shape[:2]

            def _scale_boxes(items: list[Data]) -> list[Data]:
                if (cw, ch) == (w, h) or w <= 0 or h <= 0:
                    return items
                sx, sy = cw / float(w), ch / float(h)
                scaled: list[Data] = []
                for det in items:
                    item = dict(det)
                    box = det.get("box")
                    if isinstance(box, (list, tuple)) and len(box) == 4:
                        item["box"] = [
                            float(box[0]) * sx,
                            float(box[1]) * sy,
                            float(box[2]) * sx,
                            float(box[3]) * sy,
                        ]
                    scaled.append(item)
                return scaled

            scaled_dets = _scale_boxes(tracked)
            scaled_all_dets = _scale_boxes(
                all_detections if all_detections is not None else tracked
            )
            raw_b64 = await self._run_io_sync(encode, compact, 75)
            visual_index: Data | None = None
            try:
                visual_index = await self._run_io_sync(
                    describe_frame_visuals, compact, scaled_all_dets
                )
            except Exception as exc:  # noqa: BLE001 - best-effort visual indexing
                log.debug(
                    "stream %s visual_index skipped (%s): %s",
                    s.id,
                    type(exc).__name__,
                    exc,
                )
            strip_b64: str | None = None
            if ring_frames:
                strip_b64 = await self._run_io_sync(
                    _build_keyframes_strip,
                    ring_frames,
                    compact,
                    now_ts if now_ts is not None else time.monotonic(),
                )
            max_dwell = max(
                (float(d.get("dwell_sec", 0.0)) for d in scaled_dets), default=0.0
            )
            eff_mode = _effective_analysis_mode(s)
            trigger_input: Data = {
                "image": raw_b64,
                "detections": scaled_dets,
                "score": score,
                "frame_width": cw,
                "frame_height": ch,
                "stream_id": s.id,
                "stream_name": s.name,
                "analysis_mode": eff_mode,
                "engine": state.engine or _effective_engine_name(s),
                "active_plugins": list(state.active_plugins),
                "max_dwell_sec": round(max_dwell, 2),
            }
            if visual_index is not None:
                trigger_input["visual_index"] = visual_index
            if state.plugin_results:
                trigger_input["plugin_results"] = dict(state.plugin_results)
            if strip_b64:
                trigger_input["keyframes_strip"] = strip_b64
            vlm_prompt = (
                s.vlm_review.prompt if s.vlm_review else None
            ) or s.zero_shot_prompt
            if eff_mode == "large_only" and vlm_prompt:
                trigger_input["query"] = vlm_prompt
            await self.send(
                "/internal/trigger",
                {
                    "stream_id": s.id,
                    "algorithm_id": s.algorithm.id if s.algorithm else "",
                    "pipeline_id": s.pipeline_id or "",
                    "input": trigger_input,
                },
            )
            if not state.stopped:
                state.triggers += 1
                state.meta_seq += 1
                self.snapshots[s.id] = {**state.meta_payload(), "image": None}
                state.notify_meta()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "stream %s async trigger failed (%s): %s",
                s.id,
                type(exc).__name__,
                exc,
                extra={"omni_fields": {"stream_id": s.id}},
            )
