"""GB/T 28181-2016/2022 SIP signaling server and RTP/PS/H.264 media receiver.

Implements:
- Simultaneous Asyncio UDP + TCP SIP server on the same port (REGISTER + Digest MD5 auth,
  Keepalive, Catalog, DeviceInfo, Alarm, PTZ)
- Real-time Play session signaling (INVITE + GB28181 SDP `y=<ssrc>`, ACK, BYE) over UDP or TCP
- Built-in RTP receiver supporting UDP and TCP Passive (RFC 4571) for MPEG-PS (PT 96),
  H.264 RFC 6184 (PT 98), and direct JPEG frames (PT 26)
- Loopback HTTP stream bridge so OpenCV's bundled FFmpeg decodes live PS/H.264 with zero external binaries
- Optional external media server (ZLMediaKit / SRS / WVP) RTSP relay template support
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import queue
import re
import secrets
import socket
import struct
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np

from .engines import Data

logger = logging.getLogger(__name__)

_SIP_USER_RE = re.compile(r"sip:([^@>;:\s]+)@([^>;:\s]+)", re.IGNORECASE)
_DIGEST_KV_RE = re.compile(r'(\w+)\s*=\s*(?:"([^"]*)"|([^,\s]+))')
_TAG_RE = re.compile(r";\s*tag=([^;\s>]+)", re.IGNORECASE)
_BRANCH_RE = re.compile(r";\s*branch=([^;\s]+)", re.IGNORECASE)
_CONTACT_EXPIRES_RE = re.compile(r";\s*expires=(\d+)", re.IGNORECASE)
_XML_ENC_RE = re.compile(rb'encoding=["\']([^"\']+)["\']', re.IGNORECASE)
_SAFE_SIP_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_CONTENT_LENGTH_RE = re.compile(
    rb"^(?:content-length|l)\s*:\s*(\d+)", re.IGNORECASE | re.MULTILINE
)
_MAX_H264_FU_BYTES = 4 * 1024 * 1024
_MAX_SIP_HEADER_BYTES = 64 * 1024
_MAX_SIP_BODY_BYTES = 2 * 1024 * 1024
_DIRECT_FRAME_STALE_SEC = 5.0
# Pre-buffer latest keyframe-aligned PS/H.264 GOP so attaching decoders start immediately
# instead of waiting 2-4s for the next periodic IDR.
_BRIDGE_PREROLL_BYTES = 2 * 1024 * 1024
_BRIDGE_PREROLL_PACKETS = 2048
# Brief window to accept a mismatched SSRC on a freshly allocated per-session RTP port
# without discarding the camera's initial IDR keyframe.
_SSRC_MISMATCH_GRACE_SEC = 0.15
_SSRC_MISMATCH_PROMOTE_PKTS = 4
_SSRC_MISMATCH_BUF_MAX = 32
# Bound the H.264 depacketizer buffer so a dropped FU-A tail can never wedge the next IDR.
_FU_IDLE_RESET_SEC = 1.0
# Cap per-HTTP-client backlog so a slow FFmpeg reader resyncs on the next keyframe instead of
# stalling the RTP receive thread or slicing an IDR mid-frame.
_BRIDGE_CLIENT_QUEUE_MAX = 2048
# Short UDP RTP reorder window absorbs LAN burst out-of-order packets without breaking keyframes.
_RTP_REORDER_MAX_PACKETS = 32
_RTP_REORDER_MAX_WAIT_SEC = 0.035
# Wait for a clean keyframe before handing a new GB28181 stream to FFmpeg; fall back after this
# grace period for non-standard intra-refresh streams that never emit an explicit IDR NAL.
_KEYFRAME_WAIT_FALLBACK_SEC = 2.5
_PS_PACK_HEADER = b"\x00\x00\x01\xba"
_ANNEXB_SC_RE = re.compile(rb"\x00\x00\x00?\x01")


def _validate_sip_token(value: str, label: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned or not _SAFE_SIP_ID_RE.match(cleaned):
        raise ValueError(f"invalid GB28181 {label}")
    return cleaned


def _detect_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def _gb_date_header() -> str:
    now = datetime.now(tz=UTC)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}"


def _decode_gb_xml(raw: bytes) -> str:
    if not raw:
        return ""
    m = _XML_ENC_RE.search(raw[:160])
    if m:
        enc = m.group(1).decode("ascii", errors="ignore").strip().lower()
        if enc in ("gb2312", "gbk", "gb18030"):
            return raw.decode("gb18030", errors="replace")
        try:
            return raw.decode(enc, errors="replace")
        except LookupError:
            pass
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("gb18030", errors="replace")


def _strip_xml_decl(text: str) -> str:
    return re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", text, flags=re.IGNORECASE)


def _xml_text(elem: ET.Element, tag: str, default: str = "") -> str:
    node = elem.find(tag)
    if node is not None and node.text:
        return node.text.strip()
    return default


def encode_gb_ptz_cmd(action: str, *, speed: float = 0.5, preset_num: int = 1) -> str:
    """Encodes a GB/T 28181 8-byte hex PTZ command (A5 0F 01 ... checksum)."""
    act = action.strip().lower()
    spd = max(1, min(255, round(max(0.05, min(1.0, speed)) * 255)))
    zoom_spd = max(1, min(15, round(max(0.05, min(1.0, speed)) * 15)))
    b = [0xA5, 0x0F, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00]
    if act == "stop":
        pass
    elif act == "right":
        b[3], b[4] = 0x01, spd
    elif act == "left":
        b[3], b[4] = 0x02, spd
    elif act == "down":
        b[3], b[5] = 0x04, spd
    elif act == "up":
        b[3], b[5] = 0x08, spd
    elif act == "zoom_in":
        b[3], b[6] = 0x10, (zoom_spd << 4) & 0xF0
    elif act == "zoom_out":
        b[3], b[6] = 0x20, (zoom_spd << 4) & 0xF0
    elif act == "goto_preset":
        b[3], b[5] = 0x82, max(1, min(255, int(preset_num)))
    else:
        raise ValueError(f"unsupported GB28181 PTZ action: {action}")
    b[7] = sum(b[:7]) & 0xFF
    return "".join(f"{x:02X}" for x in b)


@dataclass
class SipMessage:
    is_request: bool
    method: str = ""
    uri: str = ""
    status_code: int = 0
    reason: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    vias: list[str] = field(default_factory=list)
    body: bytes = b""

    def header(self, name: str, default: str = "") -> str:
        return self.headers.get(name.lower(), default)


def extract_sip_frame(buf: bytearray) -> bytes | None:
    """Extracts one complete SIP message from a TCP stream buffer using Content-Length."""
    # Discard RFC 5626 CRLF keepalive bytes between messages
    leading = 0
    buf_len = len(buf)
    while leading < buf_len and buf[leading] in (10, 13):
        leading += 1
    if leading:
        del buf[:leading]
    if not buf:
        return None

    sep = b"\r\n\r\n"
    idx = buf.find(sep)
    if idx == -1:
        sep = b"\n\n"
        idx = buf.find(sep)
    if idx == -1:
        if len(buf) > _MAX_SIP_HEADER_BYTES:
            raise ValueError("SIP TCP header too large")
        return None
    if idx > _MAX_SIP_HEADER_BYTES:
        raise ValueError("SIP TCP header too large")

    head_bytes = bytes(buf[:idx])
    m_len = _CONTENT_LENGTH_RE.search(head_bytes)
    content_length = int(m_len.group(1)) if m_len else 0
    if content_length > _MAX_SIP_BODY_BYTES:
        raise ValueError("SIP TCP body too large")

    total = idx + len(sep) + content_length
    if len(buf) < total:
        return None
    frame = bytes(buf[:total])
    del buf[:total]
    return frame


def parse_sip_message(raw: bytes) -> SipMessage | None:
    sep = b"\r\n\r\n"
    idx = raw.find(sep)
    if idx == -1:
        sep = b"\n\n"
        idx = raw.find(sep)
    if idx == -1:
        head_bytes, body = raw, b""
    else:
        head_bytes, body = raw[:idx], raw[idx + len(sep) :]
    lines = head_bytes.decode("utf-8", errors="replace").splitlines()
    if not lines:
        return None
    start = lines[0].strip()
    parts = start.split(" ", 2)
    if len(parts) < 2:
        return None
    if parts[0].upper().startswith("SIP/"):
        try:
            code = int(parts[1])
        except ValueError:
            return None
        msg = SipMessage(
            is_request=False,
            status_code=code,
            reason=parts[2] if len(parts) > 2 else "",
            body=body,
        )
    else:
        msg = SipMessage(
            is_request=True,
            method=parts[0].upper(),
            uri=parts[1],
            body=body,
        )
    for line in lines[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        kl = k.strip().lower()
        val = v.strip()
        if kl in ("via", "v"):
            msg.vias.append(val)
            msg.headers.setdefault("via", val)
        else:
            aliases = {
                "f": "from",
                "t": "to",
                "i": "call-id",
                "m": "contact",
                "c": "content-type",
                "l": "content-length",
            }
            canonical = aliases.get(kl, kl)
            msg.headers[canonical] = val
    return msg


def parse_digest_auth(header_value: str) -> dict[str, str]:
    val = header_value.strip()
    if val.lower().startswith("digest "):
        val = val[7:]
    out: dict[str, str] = {}
    for match in _DIGEST_KV_RE.finditer(val):
        key = match.group(1).lower()
        out[key] = match.group(2) if match.group(2) is not None else match.group(3)
    return out


def verify_digest_auth(method: str, auth_params: dict[str, str], password: str) -> bool:
    username = auth_params.get("username", "")
    realm = auth_params.get("realm", "")
    nonce = auth_params.get("nonce", "")
    uri = auth_params.get("uri", "")
    response = auth_params.get("response", "").lower()
    if not (username and realm and nonce and uri and response):
        return False
    ha1 = hashlib.md5(f"{username}:{realm}:{password}".encode()).hexdigest()
    ha2 = hashlib.md5(f"{method}:{uri}".encode()).hexdigest()
    qop = auth_params.get("qop", "").lower()
    if qop:
        nc = auth_params.get("nc", "")
        cnonce = auth_params.get("cnonce", "")
        expected = hashlib.md5(
            f"{ha1}:{nonce}:{nc}:{cnonce}:{qop}:{ha2}".encode()
        ).hexdigest()
    else:
        expected = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()
    return secrets.compare_digest(expected.lower(), response)


def compute_digest_response(
    method: str, username: str, realm: str, password: str, nonce: str, uri: str
) -> str:
    ha1 = hashlib.md5(f"{username}:{realm}:{password}".encode()).hexdigest()
    ha2 = hashlib.md5(f"{method}:{uri}".encode()).hexdigest()
    return hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()


def extract_sip_user(header_val: str) -> tuple[str, str]:
    m = _SIP_USER_RE.search(header_val or "")
    if not m:
        return "", ""
    return m.group(1), m.group(2)


def extract_ps_video_es(ps_bytes: bytes) -> bytes:
    """Extracts H.264/H.265 video elementary stream bytes from MPEG-PS packets (00 00 01 E0..EF)."""
    out = bytearray()
    i = 0
    n = len(ps_bytes)
    while i + 6 <= n:
        pos = ps_bytes.find(b"\x00\x00\x01", i)
        if pos == -1 or pos + 4 > n:
            break
        code = ps_bytes[pos + 3]
        if code == 0xBA:
            if pos + 14 > n:
                break
            stuffing = ps_bytes[pos + 13] & 0x07
            i = pos + 14 + stuffing
        elif code in (0xBB, 0xBC, 0xBD, 0xBE, 0xBF) or 0xC0 <= code <= 0xDF:
            if pos + 6 > n:
                break
            plen = struct.unpack("!H", ps_bytes[pos + 4 : pos + 6])[0]
            i = pos + 6 + plen
        elif 0xE0 <= code <= 0xEF:
            if pos + 9 > n:
                break
            plen = struct.unpack("!H", ps_bytes[pos + 4 : pos + 6])[0]
            hdr_len = ps_bytes[pos + 8]
            payload_start = pos + 9 + hdr_len
            if plen == 0:
                next_pos = ps_bytes.find(b"\x00\x00\x01\xba", payload_start)
                payload_end = n if next_pos == -1 else next_pos
            else:
                payload_end = min(n, pos + 6 + plen)
            if payload_start < payload_end:
                out.extend(ps_bytes[payload_start:payload_end])
            i = payload_end
        else:
            i = pos + 3
    return bytes(out)


def parse_rtp_packet(packet: bytes) -> tuple[int, int, int, int, bytes] | None:
    """Parses a standard RFC 3550 RTP packet -> (payload_type, seq, timestamp, ssrc, payload)."""
    if len(packet) < 12:
        return None
    v_p_x_cc = packet[0]
    version = (v_p_x_cc >> 6) & 0x03
    if version != 2:
        return None
    has_padding = bool((v_p_x_cc >> 5) & 0x01)
    has_ext = bool((v_p_x_cc >> 4) & 0x01)
    cc = v_p_x_cc & 0x0F
    payload_type = packet[1] & 0x7F
    seq, timestamp, ssrc = struct.unpack("!HII", packet[2:12])
    offset = 12 + cc * 4
    if offset > len(packet):
        return None
    if has_ext:
        if offset + 4 > len(packet):
            return None
        ext_words = struct.unpack("!H", packet[offset + 2 : offset + 4])[0]
        offset += 4 + ext_words * 4
    end = len(packet)
    if has_padding and end > offset:
        pad_len = packet[-1]
        if pad_len <= end - offset:
            end -= pad_len
    if offset > end:
        return None
    return payload_type, seq, timestamp, ssrc, packet[offset:end]


def _iter_annexb_nals(data: bytes) -> list[bytes]:
    """Splits Annex-B byte stream into individual NAL units (supporting 3- and 4-byte start codes)."""
    if not data:
        return []
    matches = list(_ANNEXB_SC_RE.finditer(data))
    if not matches:
        return []
    nals: list[bytes] = []
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(data)
        nal = data[match.start() : end]
        # Require at least start code + 1 header byte
        if len(nal) > (match.end() - match.start()):
            nals.append(nal)
    return nals


def _annexb_nal_header_offset(nal: bytes) -> int:
    if nal.startswith(b"\x00\x00\x00\x01"):
        return 4
    if nal.startswith(b"\x00\x00\x01"):
        return 3
    return -1


def _parse_psm_video_codec(ps_chunk: bytes) -> tuple[str | None, bytes]:
    """Parses ISO 13818-1 Program Stream Map (00 00 01 BC) to identify H.264 vs H.265 and cache PSM."""
    pos = ps_chunk.find(b"\x00\x00\x01\xbc")
    if pos == -1 or pos + 10 > len(ps_chunk):
        return None, b""
    psm_len = struct.unpack("!H", ps_chunk[pos + 4 : pos + 6])[0]
    psm_end = pos + 6 + psm_len
    if psm_len < 10 or psm_end > len(ps_chunk):
        return None, b""
    psm_bytes = ps_chunk[pos:psm_end]
    # Header: 4B start code + 2B len + 2B flags + 2B ps_info_len
    ps_info_len = struct.unpack("!H", ps_chunk[pos + 8 : pos + 10])[0]
    es_map_len_pos = pos + 10 + ps_info_len
    if es_map_len_pos + 2 > psm_end:
        return None, psm_bytes
    es_map_len = struct.unpack("!H", ps_chunk[es_map_len_pos : es_map_len_pos + 2])[0]
    cur = es_map_len_pos + 2
    es_map_end = min(psm_end - 4, cur + es_map_len)
    codec: str | None = None
    while cur + 4 <= es_map_end:
        stream_type = ps_chunk[cur]
        es_id = ps_chunk[cur + 1]
        es_info_len = struct.unpack("!H", ps_chunk[cur + 2 : cur + 4])[0]
        if 0xE0 <= es_id <= 0xEF:
            if stream_type == 0x24:
                codec = "hevc"
                break
            if stream_type == 0x1B:
                codec = "h264"
                break
        cur += 4 + es_info_len
    return codec, psm_bytes


def _inspect_es_nals(
    es_bytes: bytes, codec_hint: str | None = None
) -> tuple[bool, bool, str | None]:
    """Inspects Annex-B video elementary stream bytes for keyframe vs non-keyframe slices.

    Returns (has_keyframe_nal, has_non_keyframe_slice, detected_codec).
    """
    if not es_bytes:
        return False, False, codec_hint
    has_key = False
    has_non_key = False
    codec = codec_hint
    for match in _ANNEXB_SC_RE.finditer(es_bytes):
        hdr_pos = match.end()
        if hdr_pos >= len(es_bytes):
            continue
        b0 = es_bytes[hdr_pos]
        if b0 & 0x80:
            # forbidden_zero_bit must be 0 for both H.264 and H.265
            continue
        # Detect HEVC parameter sets (VPS=32, SPS=33, PPS=34) when codec is not yet known from PSM
        if codec is None and hdr_pos + 1 < len(es_bytes):
            b1 = es_bytes[hdr_pos + 1]
            hevc_type = (b0 >> 1) & 0x3F
            nuh_layer_id = ((b0 & 0x01) << 5) | ((b1 >> 3) & 0x1F)
            nuh_tid = b1 & 0x07
            if hevc_type in (32, 33, 34) and nuh_layer_id == 0 and nuh_tid >= 1:
                codec = "hevc"
        if codec == "hevc":
            if hdr_pos + 1 >= len(es_bytes):
                continue
            b1 = es_bytes[hdr_pos + 1]
            hevc_type = (b0 >> 1) & 0x3F
            nuh_layer_id = ((b0 & 0x01) << 5) | ((b1 >> 3) & 0x1F)
            nuh_tid = b1 & 0x07
            if nuh_layer_id == 0 and nuh_tid >= 1:
                if hevc_type in (19, 20, 21):  # IDR_W_RADL, IDR_N_LP, CRA_NUT
                    has_key = True
                elif hevc_type in (0, 1):  # TRAIL_N, TRAIL_R (non-IRAP slice)
                    has_non_key = True
        else:
            h264_type = b0 & 0x1F
            if h264_type == 5:  # H.264 IDR slice
                has_key = True
                if codec is None:
                    codec = "h264"
            elif h264_type == 1:  # H.264 non-IDR slice
                has_non_key = True
                if codec is None:
                    codec = "h264"
            elif h264_type in (7, 8) and codec is None:
                codec = "h264"
    return has_key, has_non_key, codec


def _insert_psm_after_pack_header(ps_bytes: bytes, psm_bytes: bytes) -> bytes:
    """Injects cached PSM right after the first PS Pack Header when missing on reconnect."""
    if not psm_bytes or not ps_bytes.startswith(_PS_PACK_HEADER) or len(ps_bytes) < 14:
        return ps_bytes
    if b"\x00\x00\x01\xbc" in ps_bytes[:512]:
        return ps_bytes
    stuffing = ps_bytes[13] & 0x07
    insert_pos = 14 + stuffing
    if insert_pos > len(ps_bytes):
        return ps_bytes
    # If a System Header (00 00 01 BB) follows the Pack Header, place PSM after it per ISO 13818-1.
    if (
        insert_pos + 6 <= len(ps_bytes)
        and ps_bytes[insert_pos : insert_pos + 4] == b"\x00\x00\x01\xbb"
    ):
        sys_len = struct.unpack("!H", ps_bytes[insert_pos + 4 : insert_pos + 6])[0]
        after_sys = insert_pos + 6 + sys_len
        if after_sys <= len(ps_bytes):
            insert_pos = after_sys
    return ps_bytes[:insert_pos] + psm_bytes + ps_bytes[insert_pos:]


class _RtpReorderBuffer:
    """Bounded 16-bit sequence-number reorder buffer for UDP RTP streams.

    In-order packets pass through with zero latency; short out-of-order bursts (typical during
    large IDR keyframes over LAN UDP) are reordered before reaching the MPEG-PS / H.264 decoder.
    """

    def __init__(
        self,
        max_packets: int = _RTP_REORDER_MAX_PACKETS,
        max_wait_sec: float = _RTP_REORDER_MAX_WAIT_SEC,
    ) -> None:
        self._max_packets = max(2, max_packets)
        self._max_wait_sec = max(0.005, max_wait_sec)
        self._expected_seq: int | None = None
        self._buf: dict[int, bytes] = {}
        self._gap_since: float = 0.0

    @staticmethod
    def _seq_diff(a: int, b: int) -> int:
        d = (a - b) & 0xFFFF
        return d - 0x10000 if d >= 0x8000 else d

    def _drain_contiguous(self) -> list[tuple[int, bytes]]:
        out: list[tuple[int, bytes]] = []
        assert self._expected_seq is not None
        while self._expected_seq in self._buf:
            seq = self._expected_seq
            out.append((seq, self._buf.pop(seq)))
            self._expected_seq = (seq + 1) & 0xFFFF
        if not self._buf:
            self._gap_since = 0.0
        return out

    def _advance_past_gap(self, now: float) -> list[tuple[int, bytes]]:
        if not self._buf or self._expected_seq is None:
            self._gap_since = 0.0
            return []
        next_seq = min(
            self._buf.keys(),
            key=lambda s: self._seq_diff(s, self._expected_seq or 0),
        )
        self._expected_seq = next_seq
        out = self._drain_contiguous()
        if self._buf:
            self._gap_since = now
        return out

    def push(
        self, seq: int, payload: bytes, now: float
    ) -> tuple[list[tuple[int, bytes]], bool]:
        if self._expected_seq is None:
            self._expected_seq = (seq + 1) & 0xFFFF
            return [(seq, payload)], False

        diff = self._seq_diff(seq, self._expected_seq)
        if diff == 0:
            self._expected_seq = (seq + 1) & 0xFFFF
            out = [(seq, payload)]
            if self._buf:
                out.extend(self._drain_contiguous())
                if (
                    self._buf
                    and self._gap_since
                    and (now - self._gap_since) >= self._max_wait_sec
                ):
                    out.extend(self._advance_past_gap(now))
                    return out, True
            return out, False

        if diff < 0:
            if diff > -1000:
                # Duplicate or late packet already skipped
                return [], False
            # Major sequence reset (encoder restarted)
            self._buf.clear()
            self._gap_since = 0.0
            self._expected_seq = (seq + 1) & 0xFFFF
            return [(seq, payload)], True

        if diff > 1000:
            # Major forward jump (stream discontinuity)
            self._buf.clear()
            self._gap_since = 0.0
            self._expected_seq = (seq + 1) & 0xFFFF
            return [(seq, payload)], True

        if seq not in self._buf:
            self._buf[seq] = payload
            if not self._gap_since:
                self._gap_since = now

        if len(self._buf) >= self._max_packets or (
            self._gap_since and (now - self._gap_since) >= self._max_wait_sec
        ):
            return self._advance_past_gap(now), True
        return [], False

    def flush_expired(self, now: float) -> tuple[list[tuple[int, bytes]], bool]:
        if (
            self._buf
            and self._gap_since
            and (now - self._gap_since) >= self._max_wait_sec
        ):
            return self._advance_past_gap(now), True
        return [], False


@dataclass
class _StreamClient:
    queue: queue.Queue[bytes | None]
    needs_keyframe: bool = False


class _H264Depacketizer:
    """RFC 6184 H.264 RTP depacketizer (Single NAL, STAP-A, FU-A) -> Annex-B bytes."""

    def __init__(self) -> None:
        self._fu_buf = bytearray()
        self._fu_started_at = 0.0
        self._fu_last_seq: int | None = None
        self._last_nal_type = 0

    def reset(self) -> None:
        self._fu_buf.clear()
        self._fu_last_seq = None

    def push(self, payload: bytes, *, seq: int | None = None) -> bytes:
        if not payload:
            return b""
        nal_type = payload[0] & 0x1F
        if 1 <= nal_type <= 23:
            self._fu_buf.clear()
            self._fu_last_seq = None
            self._last_nal_type = nal_type
            return b"\x00\x00\x00\x01" + payload
        if nal_type == 24:  # STAP-A
            self._fu_buf.clear()
            self._fu_last_seq = None
            out = bytearray()
            pos = 1
            while pos + 2 <= len(payload):
                size = struct.unpack("!H", payload[pos : pos + 2])[0]
                pos += 2
                if pos + size <= len(payload):
                    out.extend(b"\x00\x00\x00\x01")
                    out.extend(payload[pos : pos + size])
                pos += size
            if out:
                self._last_nal_type = 24
            return bytes(out)
        if nal_type == 28 and len(payload) >= 2:  # FU-A
            fu_indicator = payload[0]
            fu_header = payload[1]
            start = bool(fu_header & 0x80)
            end = bool(fu_header & 0x40)
            orig_nal_header = (fu_indicator & 0xE0) | (fu_header & 0x1F)
            now = time.monotonic()
            if start:
                self._fu_buf = bytearray(b"\x00\x00\x00\x01")
                self._fu_buf.append(orig_nal_header)
                self._fu_buf.extend(payload[2:])
                self._fu_started_at = now
                self._fu_last_seq = seq
                self._last_nal_type = orig_nal_header & 0x1F
            elif self._fu_buf:
                # Drop partial NAL immediately if a mid-FU RTP packet was lost or stalled so
                # the decoder never receives a corrupted IDR/slice that triggers gray screens.
                if (
                    seq is not None
                    and self._fu_last_seq is not None
                    and ((seq - self._fu_last_seq) & 0xFFFF) != 1
                ):
                    self._fu_buf.clear()
                    self._fu_last_seq = None
                    return b""
                if now - self._fu_started_at > _FU_IDLE_RESET_SEC:
                    self._fu_buf.clear()
                    self._fu_last_seq = None
                    return b""
                if len(self._fu_buf) + len(payload) - 2 > _MAX_H264_FU_BYTES:
                    self._fu_buf.clear()
                    self._fu_last_seq = None
                    return b""
                self._fu_buf.extend(payload[2:])
                self._fu_last_seq = seq
            if end and self._fu_buf:
                res = bytes(self._fu_buf)
                self._fu_buf.clear()
                self._fu_last_seq = None
                return res
            return b""
        self._fu_buf.clear()
        self._fu_last_seq = None
        return b""


class RtpStreamReceiver:
    """Receives GB/T 28181 RTP packets (UDP or TCP Passive RFC 4571) and bridges them to frames.

    - PT 96 (MPEG-PS) & PT 98 (H.264): streamed over a local loopback HTTP bridge so
      `cv2.VideoCapture` (with bundled FFmpeg) can decode live frames directly.
    - PT 26 (JPEG / MJPEG frame payload): decoded directly into BGR frames for low-latency
      camera / test ingestion without external muxing overhead.
    """

    def __init__(
        self,
        bind_host: str,
        rtp_port: int,
        ssrc: str = "",
        transport: str = "udp",
    ) -> None:
        self.bind_host = bind_host
        self.rtp_port = rtp_port
        self.ssrc = ssrc
        self.transport = "tcp" if transport.strip().lower() == "tcp" else "udp"
        self._expected_ssrc: int | None = None
        if ssrc:
            try:
                self._expected_ssrc = int(ssrc) & 0xFFFFFFFF
            except ValueError:
                self._expected_ssrc = None
        self.packets = 0
        self.bytes_received = 0
        self.payload_type: int | None = None
        self.last_packet_at = 0.0
        self._first_packet_mono = 0.0
        self._created_mono = time.monotonic()
        self._closed = threading.Event()
        self._media_ready = threading.Event()
        self._keyframe_ready = threading.Event()
        self._queues_lock = threading.Lock()
        self._clients: list[_StreamClient] = []
        # Rolling keyframe-aligned preroll buffer kept updated across the session lifetime so
        # both first attach and any decoder reconnect start on a valid PS/H.264 keyframe.
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._preroll_has_keyframe = False
        self._has_verified_keyframe = False
        self._preroll_corrupt = False
        self._preroll_lock = threading.Lock()
        self._mismatch_ssrc: int | None = None
        self._mismatch_first_mono: float = 0.0
        self._mismatch_buf: list[bytes] = []
        # Latest H.264 parameter sets + IDR (Annex-B) so a newly attached FFmpeg can start
        # decoding immediately even if the next IDR is seconds away.
        self._h264_sps: bytes = b""
        self._h264_pps: bytes = b""
        self._h264_last_idr: bytes = b""
        self._h264_param_lock = threading.Lock()
        # MPEG-PS pack & codec state (PT 96) so multi-packet PS keyframes (BA+BB+BC+E0+IDR)
        # are anchored cleanly on the PS Pack Header boundary and retain PSM across reconnects.
        self._ps_video_codec: str | None = None
        self._ps_psm_packet: bytes = b""
        self._ps_pack_chunks: list[bytes] = []
        self._ps_pack_bytes = 0
        self._ps_pack_promoted = False
        self._ps_pack_has_sys_psm = False
        self._ps_pack_saw_non_key = False
        self._ps_pack_corrupt = False
        self._ps_tail = b""
        self._ps_lock = threading.Lock()
        self._reorder: _RtpReorderBuffer | None = (
            _RtpReorderBuffer() if self.transport == "udp" else None
        )
        self._direct_lock = threading.Lock()
        self._direct_frame: np.ndarray | None = None
        self._direct_at = 0.0
        self._direct_seq = 0
        self._h264 = _H264Depacketizer()
        self._udp_sock: socket.socket | None = None
        self._tcp_sock: socket.socket | None = None
        self._tcp_client: socket.socket | None = None
        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None

        try:
            if self.transport == "tcp":
                self._tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._tcp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self._tcp_sock.bind((bind_host, rtp_port))
                self._tcp_sock.listen(2)
                self.rtp_port = int(self._tcp_sock.getsockname()[1])
                self._tcp_sock.settimeout(0.25)
            else:
                self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self._udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                # Larger receive buffer absorbs keyframe bursts without kernel-side packet loss.
                try:
                    self._udp_sock.setsockopt(
                        socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024
                    )
                except OSError:
                    pass
                self._udp_sock.bind((bind_host, rtp_port))
                self.rtp_port = int(self._udp_sock.getsockname()[1])
                self._udp_sock.settimeout(0.05)

            self._http_server = self._start_http_bridge()
            self.local_stream_url = (
                f"http://127.0.0.1:{self._http_server.server_address[1]}/live.ps"
            )
        except OSError:
            # Never leak a bound socket / HTTP bridge if construction fails part-way.
            for sock in (self._tcp_sock, self._udp_sock):
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            self._tcp_sock = None
            self._udp_sock = None
            if self._http_server is not None:
                try:
                    self._http_server.shutdown()
                    self._http_server.server_close()
                except OSError:
                    pass
                self._http_server = None
            raise
        recv_target = (
            self._recv_loop_tcp if self.transport == "tcp" else self._recv_loop_udp
        )
        self._recv_thread = threading.Thread(
            target=recv_target,
            name=f"gb-rtp-{self.transport}-{self.rtp_port}",
            daemon=True,
        )
        self._recv_thread.start()

    @property
    def is_closed(self) -> bool:
        return self._closed.is_set()

    @property
    def has_keyframe(self) -> bool:
        return self._keyframe_ready.is_set()

    def is_ready_for_decode(self) -> bool:
        """True once media has a clean keyframe (or fallback grace elapsed for intra-refresh)."""
        if self._closed.is_set() or self.packets == 0:
            return False
        if self.payload_type == 26 or self._keyframe_ready.is_set():
            return True
        return (
            self._first_packet_mono > 0.0
            and (time.monotonic() - self._first_packet_mono)
            >= _KEYFRAME_WAIT_FALLBACK_SEC
        )

    def subscribe_stream(self) -> tuple[list[bytes], queue.Queue[bytes | None]] | None:
        """Attaches an in-process decoder queue and returns (preroll_chunks, live_queue)."""
        q: queue.Queue[bytes | None] = queue.Queue(maxsize=_BRIDGE_CLIENT_QUEUE_MAX)
        with self._queues_lock:
            if self._closed.is_set():
                return None
            preroll = self._preroll_for_attach()
            # If no clean keyframe is available in preroll yet, gate live writes until one arrives
            # (unless the fallback window already elapsed for intra-refresh-only streams).
            need_kf = (
                not preroll
                and not self._keyframe_ready.is_set()
                and (
                    self._first_packet_mono == 0.0
                    or (time.monotonic() - self._first_packet_mono)
                    < _KEYFRAME_WAIT_FALLBACK_SEC
                )
            )
            self._clients.append(_StreamClient(queue=q, needs_keyframe=need_kf))
        return preroll, q

    def unsubscribe_stream(self, q: queue.Queue[bytes | None]) -> None:
        with self._queues_lock:
            self._clients = [c for c in self._clients if c.queue is not q]

    def _start_http_bridge(self) -> ThreadingHTTPServer:
        receiver = self

        class _Handler(BaseHTTPRequestHandler):
            # HTTP/1.0 raw byte streaming avoids chunked framing overhead and lets FFmpeg
            # read live MPEG-PS/H.264 bytes continuously without seeking or premature EOF.
            protocol_version = "HTTP/1.0"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                attached = receiver.subscribe_stream()
                if attached is None:
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                preroll, q = attached
                content_type = (
                    "video/H264" if receiver.payload_type == 98 else "video/MP2P"
                )
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    for preroll_chunk in preroll:
                        if not preroll_chunk:
                            continue
                        self.wfile.write(preroll_chunk)
                        self.wfile.flush()
                    while not receiver._closed.is_set():
                        try:
                            chunk = q.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        if chunk is None:
                            break
                        if not chunk:
                            continue
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except OSError:
                    pass
                finally:
                    receiver.unsubscribe_stream(q)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.daemon_threads = True
        self._http_thread = threading.Thread(
            target=server.serve_forever,
            name=f"gb-http-{self.rtp_port}",
            daemon=True,
        )
        self._http_thread.start()
        return server

    def _record_h264(self, annexb: bytes) -> bool:
        """Tracks latest SPS/PPS/IDR (3- or 4-byte start codes) and returns True if IDR present."""
        saw_idr = False
        for nal in _iter_annexb_nals(annexb):
            off = _annexb_nal_header_offset(nal)
            if off < 0 or off >= len(nal):
                continue
            nal_type = nal[off] & 0x1F
            if nal_type == 7:
                with self._h264_param_lock:
                    self._h264_sps = nal
            elif nal_type == 8:
                with self._h264_param_lock:
                    self._h264_pps = nal
            elif nal_type == 5:
                saw_idr = True
                with self._h264_param_lock:
                    self._h264_last_idr = nal
        return saw_idr

    def _preroll_for_attach(self) -> list[bytes]:
        with self._preroll_lock:
            preroll = list(self._preroll)
            has_kf = self._preroll_has_keyframe
            corrupt = self._preroll_corrupt
        if self.payload_type == 98:
            with self._h264_param_lock:
                prefix = self._h264_sps + self._h264_pps
                idr = self._h264_last_idr
            if not (prefix and idr):
                # Never feed SPS+PPS + P-frames without an IDR; FFmpeg would decode gray frames.
                if (
                    self._first_packet_mono > 0.0
                    and (time.monotonic() - self._first_packet_mono)
                    >= _KEYFRAME_WAIT_FALLBACK_SEC
                ):
                    return [prefix, *preroll] if prefix else preroll
                return []
            if corrupt or not has_kf:
                return [prefix + idr]
            joined = b"".join(preroll)
            if idr not in joined:
                return [prefix + idr, *preroll]
            return [prefix, *preroll]
        if self.payload_type == 96 or self.payload_type is None:
            if not preroll:
                return []
            if not has_kf and (
                self._first_packet_mono == 0.0
                or (time.monotonic() - self._first_packet_mono)
                < _KEYFRAME_WAIT_FALLBACK_SEC
            ):
                return []
            # MPEG-PS: align to the first PS pack header and ensure PSM is present so FFmpeg
            # identifies H.264/H.265 immediately without mis-probing mid-GOP bytes.
            joined = b"".join(preroll)
            pack_idx = joined.find(_PS_PACK_HEADER)
            if pack_idx > 0:
                joined = joined[pack_idx:]
            elif pack_idx == -1:
                return []
            with self._ps_lock:
                psm = self._ps_psm_packet
            if psm:
                joined = _insert_psm_after_pack_header(joined, psm)
            return [joined]
        return preroll

    @staticmethod
    def _clear_queue_nowait(q: queue.Queue[bytes | None]) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                return

    def _enqueue_stream_bytes(
        self,
        data: bytes,
        *,
        is_keyframe_start: bool = False,
        keyframe_chunks: list[bytes] | None = None,
        mark_corrupt: bool = False,
    ) -> None:
        if not data:
            return
        with self._queues_lock:
            clients = list(self._clients)
            with self._preroll_lock:
                if is_keyframe_start:
                    # Anchor rolling GOP buffer on the latest clean keyframe boundary so late or
                    # reconnecting decoders decode frame #1 cleanly without waiting a GOP.
                    self._preroll.clear()
                    self._preroll_bytes = 0
                    self._preroll_has_keyframe = True
                    self._preroll_corrupt = False
                    if keyframe_chunks:
                        for kc in keyframe_chunks:
                            if kc:
                                self._preroll.append(kc)
                                self._preroll_bytes += len(kc)
                    else:
                        self._preroll.append(data)
                        self._preroll_bytes += len(data)
                else:
                    if mark_corrupt:
                        self._preroll_corrupt = True
                    self._preroll.append(data)
                    self._preroll_bytes += len(data)
                while (
                    self._preroll_bytes > _BRIDGE_PREROLL_BYTES
                    or len(self._preroll) > _BRIDGE_PREROLL_PACKETS
                ):
                    dropped = self._preroll.popleft()
                    self._preroll_bytes -= len(dropped)
                    self._preroll_has_keyframe = False
        fallback_open = (
            self._first_packet_mono > 0.0
            and (time.monotonic() - self._first_packet_mono)
            >= _KEYFRAME_WAIT_FALLBACK_SEC
        )
        resync_chunks: list[bytes] | None = None
        if is_keyframe_start:
            if keyframe_chunks:
                resync_chunks = list(keyframe_chunks)
                if self.payload_type == 96:
                    with self._ps_lock:
                        psm = self._ps_psm_packet
                    if psm and resync_chunks:
                        resync_chunks[0] = _insert_psm_after_pack_header(
                            resync_chunks[0], psm
                        )
            elif self.payload_type == 98:
                with self._h264_param_lock:
                    prefix = self._h264_sps + self._h264_pps
                resync_chunks = [prefix + data] if prefix else [data]
            else:
                resync_chunks = [data]

        for client in clients:
            q = client.queue
            if client.needs_keyframe:
                if is_keyframe_start and resync_chunks is not None:
                    self._clear_queue_nowait(q)
                    ok = True
                    for chunk in resync_chunks:
                        if not chunk:
                            continue
                        try:
                            q.put_nowait(chunk)
                        except queue.Full:
                            ok = False
                            break
                    if ok:
                        client.needs_keyframe = False
                    else:
                        self._clear_queue_nowait(q)
                elif fallback_open and not self._keyframe_ready.is_set():
                    client.needs_keyframe = False
                    try:
                        q.put_nowait(data)
                    except queue.Full:
                        self._clear_queue_nowait(q)
                        client.needs_keyframe = True
                continue
            try:
                q.put_nowait(data)
            except queue.Full:
                # Never slice a frame by popping a single RTP packet from the head; flush the
                # stale backlog and resync cleanly on the next keyframe boundary instead.
                self._clear_queue_nowait(q)
                if is_keyframe_start and resync_chunks is not None:
                    ok = True
                    for chunk in resync_chunks:
                        if not chunk:
                            continue
                        try:
                            q.put_nowait(chunk)
                        except queue.Full:
                            ok = False
                            break
                    client.needs_keyframe = not ok
                else:
                    client.needs_keyframe = True

    def _process_ps_payload(
        self, payload: bytes, *, discontinuity: bool = False
    ) -> None:
        """Tracks MPEG-PS pack boundaries, PSM codec type, and true H.264/H.265 IDR keyframes."""
        if not payload:
            return
        is_pack_start = payload.startswith(_PS_PACK_HEADER)
        if discontinuity and not is_pack_start:
            self._ps_pack_corrupt = True
            self._ps_tail = b""

        if is_pack_start:
            self._ps_pack_chunks = [payload]
            self._ps_pack_bytes = len(payload)
            self._ps_pack_promoted = False
            self._ps_pack_saw_non_key = False
            self._ps_pack_corrupt = False
            self._ps_pack_has_sys_psm = (
                b"\x00\x00\x01\xbb" in payload[:256]
                or b"\x00\x00\x01\xbc" in payload[:256]
            )
            self._ps_tail = b""
        elif (
            self._ps_pack_chunks
            and not self._ps_pack_promoted
            and self._ps_pack_bytes < 65536
        ):
            self._ps_pack_chunks.append(payload)
            self._ps_pack_bytes += len(payload)
            if not self._ps_pack_has_sys_psm and (
                b"\x00\x00\x01\xbb" in payload[:128]
                or b"\x00\x00\x01\xbc" in payload[:128]
            ):
                self._ps_pack_has_sys_psm = True

        # Parse and cache PSM whenever present (some NVRs emit PSM only on the first keyframe)
        if b"\x00\x00\x01\xbc" in payload:
            codec, psm_bytes = _parse_psm_video_codec(payload)
            with self._ps_lock:
                if codec:
                    self._ps_video_codec = codec
                if psm_bytes:
                    self._ps_psm_packet = psm_bytes

        # Inspect video elementary stream bytes (including 6-byte boundary overlap across RTP pkts)
        with self._ps_lock:
            codec_hint = self._ps_video_codec
        scan_es = b""
        if b"\x00\x00\x01" in payload:
            extracted = extract_ps_video_es(payload)
            if extracted:
                if not is_pack_start and not payload.startswith(b"\x00\x00\x01"):
                    # Continuation bytes before the next PES header in this RTP packet also belong to ES.
                    first_sc = payload.find(b"\x00\x00\x01")
                    scan_es = self._ps_tail + payload[:first_sc] + extracted
                else:
                    scan_es = extracted
        if not scan_es and not is_pack_start:
            scan_es = self._ps_tail + payload
        has_key_nal, has_non_key_nal, detected_codec = _inspect_es_nals(
            scan_es, codec_hint
        )
        if detected_codec and detected_codec != codec_hint:
            with self._ps_lock:
                self._ps_video_codec = detected_codec
            codec_hint = detected_codec
        self._ps_tail = scan_es[-6:] if scan_es else payload[-6:]

        if has_non_key_nal and not has_key_nal:
            self._ps_pack_saw_non_key = True
            # If an earlier header-only BA+BB/BC packet was optimistically promoted before codec
            # detection, revoke keyframe readiness when the actual slice turns out to be non-IDR.
            if self._ps_pack_promoted and not self._ps_pack_corrupt:
                self._ps_pack_promoted = False
                with self._preroll_lock:
                    if not self._has_verified_keyframe:
                        self._preroll_has_keyframe = False
                        self._keyframe_ready.clear()

        promote_keyframe = False
        verified_keyframe = False
        if (
            not self._ps_pack_promoted
            and not self._ps_pack_corrupt
            and self._ps_pack_chunks
        ):
            if has_key_nal:
                promote_keyframe = True
                verified_keyframe = True
            elif (
                codec_hint is None
                and is_pack_start
                and self._ps_pack_has_sys_psm
                and not self._ps_pack_saw_non_key
                and not scan_es
            ):
                # Compatibility with synthetic/minimal PS packets carrying BA+BB/BC without ES NALs
                promote_keyframe = True

        if promote_keyframe:
            self._ps_pack_promoted = True
            if verified_keyframe:
                self._has_verified_keyframe = True
            self._keyframe_ready.set()
            self._enqueue_stream_bytes(
                payload,
                is_keyframe_start=True,
                keyframe_chunks=list(self._ps_pack_chunks),
            )
        else:
            self._enqueue_stream_bytes(
                payload,
                is_keyframe_start=False,
                mark_corrupt=discontinuity,
            )

    def _deliver_ordered_payload(
        self, pt: int, seq: int, payload: bytes, *, discontinuity: bool = False
    ) -> None:
        now_ts = time.time()
        if pt == 26:
            # Direct JPEG payload (used by lightweight MJPEG/test devices)
            if not payload:
                return
            arr = np.frombuffer(payload, np.uint8)
            try:
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            except cv2.error:
                return
            if frame is not None:
                with self._direct_lock:
                    self._direct_frame = frame
                    self._direct_at = now_ts
                    self._direct_seq += 1
                self._media_ready.set()
                self._keyframe_ready.set()
        elif pt == 98:
            self._media_ready.set()
            if discontinuity:
                self._h264.reset()
            annexb = self._h264.push(payload, seq=seq)
            if annexb:
                saw_idr = self._record_h264(annexb)
                with self._h264_param_lock:
                    has_params = bool(self._h264_sps and self._h264_pps)
                is_clean_key = saw_idr and has_params
                if is_clean_key:
                    self._keyframe_ready.set()
                self._enqueue_stream_bytes(
                    annexb,
                    is_keyframe_start=is_clean_key,
                    mark_corrupt=discontinuity,
                )
        else:
            # PT 96 MPEG-PS (GB/T 28181 mandatory default) or raw stream.
            self._media_ready.set()
            self._process_ps_payload(payload, discontinuity=discontinuity)

    def _handle_rtp_packet(self, packet: bytes) -> None:
        parsed = parse_rtp_packet(packet)
        if parsed is None:
            return
        pt, seq, _ts, pkt_ssrc, payload = parsed
        if self._expected_ssrc is not None and pkt_ssrc != self._expected_ssrc:
            # Many IPCs/NVRs ignore SDP y= and send their own SSRC. Buffer mismatched packets
            # briefly on this freshly-allocated port and promote them as soon as a consistent
            # stream is confirmed, so the very first IDR keyframe is never lost.
            if self.packets == 0:
                now_mono = time.monotonic()
                if self._mismatch_ssrc != pkt_ssrc:
                    self._mismatch_ssrc = pkt_ssrc
                    self._mismatch_first_mono = now_mono
                    self._mismatch_buf = [packet]
                elif len(self._mismatch_buf) < _SSRC_MISMATCH_BUF_MAX:
                    self._mismatch_buf.append(packet)
                if (
                    len(self._mismatch_buf) >= _SSRC_MISMATCH_PROMOTE_PKTS
                    or (now_mono - self._mismatch_first_mono)
                    >= _SSRC_MISMATCH_GRACE_SEC
                ):
                    self._expected_ssrc = pkt_ssrc
                    buffered = self._mismatch_buf
                    self._mismatch_buf = []
                    self._mismatch_ssrc = None
                    for buffered_pkt in buffered:
                        self._handle_rtp_packet(buffered_pkt)
                return
            return
        if self._mismatch_buf:
            self._mismatch_buf.clear()
            self._mismatch_ssrc = None
        self.packets += 1
        self.bytes_received += len(payload)
        self.payload_type = pt
        now_ts = time.time()
        now_mono = time.monotonic()
        if self._first_packet_mono == 0.0:
            self._first_packet_mono = now_mono
        self.last_packet_at = now_ts

        if self._reorder is not None and pt != 26:
            ready, discontinuity = self._reorder.push(seq, payload, now_mono)
            for idx, (ordered_seq, ordered_payload) in enumerate(ready):
                self._deliver_ordered_payload(
                    pt,
                    ordered_seq,
                    ordered_payload,
                    discontinuity=(discontinuity and idx == 0),
                )
        else:
            self._deliver_ordered_payload(pt, seq, payload, discontinuity=False)

    def _recv_loop_udp(self) -> None:
        assert self._udp_sock is not None
        while not self._closed.is_set():
            try:
                packet, _ = self._udp_sock.recvfrom(65535)
            except TimeoutError:
                if self._reorder is not None and self.payload_type not in (None, 26):
                    ready, discontinuity = self._reorder.flush_expired(time.monotonic())
                    for idx, (ordered_seq, ordered_payload) in enumerate(ready):
                        self._deliver_ordered_payload(
                            self.payload_type,
                            ordered_seq,
                            ordered_payload,
                            discontinuity=(discontinuity and idx == 0),
                        )
                continue
            except OSError:
                break
            try:
                self._handle_rtp_packet(packet)
            except Exception:
                logger.debug("GB28181 RTP packet dropped", exc_info=True)

    def _recv_exact(self, conn: socket.socket, size: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < size and not self._closed.is_set():
            try:
                chunk = conn.recv(size - len(buf))
            except TimeoutError:
                continue
            except OSError:
                return None
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf) if len(buf) == size else None

    def _recv_loop_tcp(self) -> None:
        assert self._tcp_sock is not None
        while not self._closed.is_set():
            try:
                conn, _ = self._tcp_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            # Replace any previous stale TCP media connection (camera reconnected).
            old = self._tcp_client
            self._tcp_client = conn
            if old is not None and old is not conn:
                try:
                    old.close()
                except OSError:
                    pass
            conn.settimeout(0.25)
            try:
                while not self._closed.is_set():
                    hdr = self._recv_exact(conn, 2)
                    if hdr is None:
                        break
                    pkt_len = struct.unpack("!H", hdr)[0]
                    if pkt_len == 0:
                        continue
                    packet = self._recv_exact(conn, pkt_len)
                    if packet is None:
                        break
                    try:
                        self._handle_rtp_packet(packet)
                    except Exception:
                        logger.debug("GB28181 TCP RTP packet dropped", exc_info=True)
            finally:
                if self._tcp_client is conn:
                    self._tcp_client = None
                try:
                    conn.close()
                except OSError:
                    pass

    def wait_for_media(self, timeout: float = 1.5) -> bool:
        if self.is_ready_for_decode():
            return True
        deadline = time.monotonic() + max(0.0, timeout)
        while not self._closed.is_set():
            if self.is_ready_for_decode():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return self.is_ready_for_decode()
            self._keyframe_ready.wait(timeout=min(remaining, 0.2))
        return False

    def get_direct_frame(
        self, max_age: float = _DIRECT_FRAME_STALE_SEC
    ) -> np.ndarray | None:
        with self._direct_lock:
            if self._direct_frame is None:
                return None
            if max_age > 0 and (time.time() - self._direct_at) > max_age:
                return None
            return self._direct_frame.copy()

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._media_ready.set()
        self._keyframe_ready.set()
        with self._queues_lock:
            clients = list(self._clients)
        for client in clients:
            try:
                client.queue.put_nowait(None)
            except queue.Full:
                self._clear_queue_nowait(client.queue)
                try:
                    client.queue.put_nowait(None)
                except queue.Full:
                    pass
        for sock in (self._tcp_client, self._tcp_sock, self._udp_sock):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self._tcp_client = None
        self._tcp_sock = None
        self._udp_sock = None
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
                self._http_server.server_close()
            except OSError:
                pass
            self._http_server = None
        with self._preroll_lock:
            self._preroll.clear()
            self._preroll_bytes = 0


@dataclass
class Gb28181Config:
    enabled: bool = False
    sip_id: str = "34020000002000000001"
    sip_domain: str = "3402000000"
    listen_host: str = "0.0.0.0"
    listen_port: int = 5060
    public_ip: str = ""
    password: str = ""
    rtp_port_start: int = 30000
    rtp_port_end: int = 30200
    media_server_rtsp_template: str = ""

    @classmethod
    def from_env(cls) -> Gb28181Config:
        enabled = os.getenv("OMNI_GB28181_ENABLED", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        return cls(
            enabled=enabled,
            sip_id=os.getenv("OMNI_GB28181_SIP_ID", "34020000002000000001").strip(),
            sip_domain=os.getenv("OMNI_GB28181_SIP_DOMAIN", "3402000000").strip(),
            listen_host=os.getenv("OMNI_GB28181_HOST", "0.0.0.0").strip(),
            listen_port=int(os.getenv("OMNI_GB28181_PORT", "5060")),
            public_ip=os.getenv("OMNI_GB28181_PUBLIC_IP", "").strip(),
            password=os.getenv("OMNI_GB28181_PASSWORD", ""),
            rtp_port_start=int(os.getenv("OMNI_GB28181_RTP_START", "30000")),
            rtp_port_end=int(os.getenv("OMNI_GB28181_RTP_END", "30200")),
            media_server_rtsp_template=os.getenv(
                "OMNI_GB28181_RTSP_TEMPLATE", ""
            ).strip(),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Gb28181Config:
        return cls(
            enabled=bool(data.get("enabled", False)),
            sip_id=str(data.get("sip_id") or "34020000002000000001").strip(),
            sip_domain=str(data.get("sip_domain") or "3402000000").strip(),
            listen_host=str(data.get("listen_host") or "0.0.0.0").strip(),
            listen_port=int(data.get("listen_port", 5060)),
            public_ip=str(data.get("public_ip") or "").strip(),
            password=str(data.get("password") or ""),
            rtp_port_start=int(data.get("rtp_port_start", 30000)),
            rtp_port_end=int(data.get("rtp_port_end", 30200)),
            media_server_rtsp_template=str(
                data.get("media_server_rtsp_template") or ""
            ).strip(),
        )


@dataclass
class Gb28181Device:
    device_id: str
    ip: str
    port: int
    transport: str = "UDP"
    expires: int = 3600
    registered_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    status: str = "online"
    name: str = ""
    manufacturer: str = ""
    model: str = ""
    firmware: str = ""
    channels: dict[str, Data] = field(default_factory=dict)

    def to_dict(self) -> Data:
        return {
            "gb_device_id": self.device_id,
            "name": self.name or f"GB28181-{self.device_id[-6:]}",
            "ip": self.ip,
            "port": self.port,
            "transport": self.transport.lower(),
            "expires": self.expires,
            "registered_at": int(self.registered_at),
            "last_seen": int(self.last_seen),
            "status": self.status,
            "manufacturer": self.manufacturer,
            "model": self.model,
            "firmware": self.firmware,
            "channels": list(self.channels.values()),
        }


@dataclass
class Gb28181PlaySession:
    call_id: str
    device_id: str
    channel_id: str
    ssrc: str
    rtp_port: int
    from_tag: str
    to_tag: str = ""
    cseq: int = 1
    remote_ip: str = ""
    remote_port: int = 0
    sip_transport: str = "UDP"
    media_transport: str = "udp"
    stream_url: str = ""
    receiver: RtpStreamReceiver | None = None
    established: bool = False
    ref_count: int = 1
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Data:
        return {
            "call_id": self.call_id,
            "device_id": self.device_id,
            "channel_id": self.channel_id,
            "ssrc": self.ssrc,
            "rtp_port": self.rtp_port,
            "transport": self.media_transport,
            "established": self.established,
            "packets": self.receiver.packets if self.receiver else 0,
            "bytes_received": self.receiver.bytes_received if self.receiver else 0,
            "stream_url": self.stream_url,
            "created_at": int(self.created_at),
        }


class _SipUdpProtocol(asyncio.DatagramProtocol):
    def __init__(self, server: Gb28181Server) -> None:
        self.server = server

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self.server._spawn_bg(self.server._handle_datagram(data, addr))


class Gb28181Server:
    """Built-in GB/T 28181 SIP signaling server (UDP+TCP) + RTP media session manager."""

    def __init__(
        self,
        emit_event: Callable[[str, Data], Awaitable[None]] | None = None,
    ) -> None:
        self.config = Gb28181Config.from_env()
        self.emit_event = emit_event
        self.transport: asyncio.DatagramTransport | None = None
        self.tcp_server: asyncio.Server | None = None
        self.actual_port: int = 0
        self.devices: dict[str, Gb28181Device] = {}
        self.sessions: dict[str, Gb28181PlaySession] = {}
        self._channel_sessions: dict[tuple[str, str], str] = {}
        self._nonces: dict[str, float] = {}
        self._pending_invites: dict[str, asyncio.Future[SipMessage]] = {}
        self._tcp_writers: set[asyncio.StreamWriter] = set()
        self._tcp_addr_writers: dict[tuple[str, int], asyncio.StreamWriter] = {}
        self._device_tcp_writers: dict[str, asyncio.StreamWriter] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._sn = 1
        self._cseq = 1
        self._reaper_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._play_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._pending_invite_uris: dict[str, str] = {}

    def _spawn_bg(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task: asyncio.Task[Any] = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _next_sn(self) -> int:
        self._sn = (self._sn % 999999) + 1
        return self._sn

    def _next_cseq(self) -> int:
        self._cseq = (self._cseq % 999999) + 1
        return self._cseq

    @staticmethod
    def _sip_proto(transport: str) -> str:
        return "TCP" if transport.strip().upper() == "TCP" else "UDP"

    @property
    def running(self) -> bool:
        udp_ok = self.transport is not None and not self.transport.is_closing()
        tcp_ok = self.tcp_server is not None and self.tcp_server.is_serving()
        return udp_ok and tcp_ok

    def advertised_ip(self) -> str:
        if self.config.public_ip:
            return self.config.public_ip
        if self.config.listen_host not in ("", "0.0.0.0", "::"):
            return self.config.listen_host
        return _detect_local_ip()

    async def start(self) -> None:
        async with self._lock:
            await self._stop_unlocked()
            if not self.config.enabled:
                return
            loop = asyncio.get_running_loop()
            host = self.config.listen_host
            req_port = self.config.listen_port
            attempts = 5 if req_port == 0 else 1
            last_err: OSError | None = None
            for _ in range(attempts):
                udp_transport: asyncio.DatagramTransport | None = None
                try:
                    udp_transport, _ = await loop.create_datagram_endpoint(
                        lambda: _SipUdpProtocol(self),
                        local_addr=(host, req_port),
                    )
                    sockname = udp_transport.get_extra_info("sockname")
                    bound_port = int(sockname[1]) if sockname else req_port
                    tcp_server = await asyncio.start_server(
                        self._handle_tcp_client,
                        host=host,
                        port=bound_port,
                        reuse_address=True,
                    )
                    self.transport = udp_transport
                    self.tcp_server = tcp_server
                    self.actual_port = bound_port
                    last_err = None
                    break
                except OSError as exc:
                    if udp_transport is not None:
                        udp_transport.close()
                    last_err = exc
            if last_err is not None:
                raise last_err
            self._reaper_task = asyncio.create_task(self._reaper_loop())
            logger.info(
                "GB28181 SIP server listening on %s:%d (UDP+TCP, SIP ID: %s)",
                self.config.listen_host,
                self.actual_port,
                self.config.sip_id,
            )

    async def configure(self, cfg: Gb28181Config) -> Data:
        prev_cfg = self.config
        was_running = self.running
        same_binding = (
            was_running
            and cfg.enabled
            and cfg.listen_host == prev_cfg.listen_host
            and cfg.listen_port == prev_cfg.listen_port
        )
        self.config = cfg
        if not cfg.enabled:
            await self.stop()
        elif not same_binding:
            try:
                await self.start()
            except OSError:
                self.config = prev_cfg
                if was_running and prev_cfg.enabled:
                    try:
                        await self.start()
                    except OSError:
                        pass
                raise
        return self.status()

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_unlocked()

    async def _stop_unlocked(self) -> None:
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            await asyncio.gather(self._reaper_task, return_exceptions=True)
            self._reaper_task = None
        for call_id in list(self.sessions):
            await self._close_session(call_id, send_bye=True)
        for fut in list(self._pending_invites.values()):
            if not fut.done():
                fut.cancel()
        self._pending_invites.clear()
        for writer in list(self._tcp_writers):
            try:
                writer.close()
            except OSError:
                pass
        self._tcp_writers.clear()
        self._tcp_addr_writers.clear()
        self._device_tcp_writers.clear()
        self._pending_invite_uris.clear()
        if self.tcp_server is not None:
            self.tcp_server.close()
            await self.tcp_server.wait_closed()
            self.tcp_server = None
        if self.transport is not None:
            self.transport.close()
            self.transport = None
        self.actual_port = 0

    def status(self) -> Data:
        online = sum(1 for d in self.devices.values() if d.status == "online")
        return {
            "enabled": self.config.enabled,
            "running": self.running,
            "transports": ["udp", "tcp"],
            "sip_id": self.config.sip_id,
            "sip_domain": self.config.sip_domain,
            "listen_host": self.config.listen_host,
            "listen_port": self.actual_port or self.config.listen_port,
            "public_ip": self.advertised_ip(),
            "rtp_port_start": self.config.rtp_port_start,
            "rtp_port_end": self.config.rtp_port_end,
            "media_server_rtsp_template": self.config.media_server_rtsp_template,
            "has_password": bool(self.config.password),
            "online_devices": online,
            "total_devices": len(self.devices),
            "active_sessions": len(self.sessions),
        }

    def list_devices(self) -> list[Data]:
        return [d.to_dict() for d in self.devices.values()]

    async def _reaper_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(15)
                now = time.time()
                # Prune stale auth nonces
                for nonce, ts in list(self._nonces.items()):
                    if now - ts > 300:
                        self._nonces.pop(nonce, None)
                for dev in self.devices.values():
                    timeout = max(90, min(dev.expires, 600))
                    if dev.status == "online" and now - dev.last_seen > timeout:
                        dev.status = "offline"
                        await self._notify(
                            "device.offline",
                            {"protocol": "gb28181", "device": dev.to_dict()},
                        )
        except asyncio.CancelledError:
            pass

    async def _notify(self, event_name: str, payload: Data) -> None:
        if self.emit_event is None:
            return
        try:
            await self.emit_event(
                "/internal/device-event",
                {"event": event_name, **payload},
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("GB28181 event push skipped (%s)", type(exc).__name__)

    def _send_raw(
        self,
        payload: bytes,
        addr: tuple[str, int],
        *,
        writer: asyncio.StreamWriter | None = None,
    ) -> None:
        if writer is not None:
            if not writer.is_closing():
                try:
                    writer.write(payload)
                    # UDP-style retransmission uses the same writer; TCP writes buffer in the
                    # transport, so nothing else is required here.
                except OSError:
                    pass
            return
        if self.transport is not None and not self.transport.is_closing():
            try:
                self.transport.sendto(payload, addr)
            except OSError:
                pass

    def _find_tcp_writer(
        self, addr: tuple[str, int], device_id: str = ""
    ) -> asyncio.StreamWriter | None:
        if device_id:
            w = self._device_tcp_writers.get(device_id)
            if w is not None and not w.is_closing():
                return w
        w = self._tcp_addr_writers.get(addr)
        if w is not None and not w.is_closing():
            return w
        return None

    async def _ensure_tcp_writer(
        self, addr: tuple[str, int], device_id: str = ""
    ) -> asyncio.StreamWriter | None:
        existing = self._find_tcp_writer(addr, device_id)
        if existing is not None:
            return existing
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(addr[0], addr[1]), timeout=3.0
            )
        except (OSError, TimeoutError):
            return None
        self._tcp_writers.add(writer)
        self._tcp_addr_writers[addr] = writer
        if device_id:
            self._device_tcp_writers[device_id] = writer
        self._spawn_bg(self._handle_tcp_client(reader, writer, registered=True))
        return writer

    def _send_to_peer(
        self,
        payload: bytes,
        addr: tuple[str, int],
        *,
        proto: str = "UDP",
        device_id: str = "",
        writer: asyncio.StreamWriter | None = None,
    ) -> None:
        if self._sip_proto(proto) == "TCP":
            target = writer or self._find_tcp_writer(addr, device_id)
            if target is not None:
                self._send_raw(payload, addr, writer=target)
            return
        self._send_raw(payload, addr)

    async def _send_to_peer_async(
        self,
        payload: bytes,
        addr: tuple[str, int],
        *,
        proto: str = "UDP",
        device_id: str = "",
    ) -> None:
        if self._sip_proto(proto) == "TCP":
            writer = await self._ensure_tcp_writer(addr, device_id)
            if writer is None:
                raise ValueError(
                    f"GB28181 TCP signaling connection unavailable for {device_id or addr}"
                )
            self._send_raw(payload, addr, writer=writer)
            return
        self._send_raw(payload, addr)

    async def _handle_tcp_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        registered: bool = False,
    ) -> None:
        peer = writer.get_extra_info("peername")
        addr = (str(peer[0]), int(peer[1])) if peer else ("0.0.0.0", 0)
        if not registered:
            self._tcp_writers.add(writer)
            self._tcp_addr_writers[addr] = writer
        buf = bytearray()
        try:
            while True:
                chunk = await reader.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    frame = extract_sip_frame(buf)
                    if frame is None:
                        break
                    await self._handle_sip_packet(
                        frame, addr, proto="TCP", writer=writer
                    )
        except (OSError, ValueError, asyncio.CancelledError):
            pass
        finally:
            self._tcp_writers.discard(writer)
            if self._tcp_addr_writers.get(addr) is writer:
                self._tcp_addr_writers.pop(addr, None)
            for did, dev_writer in list(self._device_tcp_writers.items()):
                if dev_writer is writer:
                    self._device_tcp_writers.pop(did, None)
            try:
                writer.close()
            except OSError:
                pass

    def _build_response(
        self,
        req: SipMessage,
        status_code: int,
        reason: str,
        extra_headers: list[str] | None = None,
    ) -> bytes:
        to_hdr = req.header("to")
        if ";tag=" not in to_hdr.lower():
            to_hdr = f"{to_hdr};tag={secrets.token_hex(6)}"
        lines = [f"SIP/2.0 {status_code} {reason}"]
        for via in req.vias:
            lines.append(f"Via: {via}")
        lines.extend(
            [
                f"From: {req.header('from')}",
                f"To: {to_hdr}",
                f"Call-ID: {req.header('call-id')}",
                f"CSeq: {req.header('cseq')}",
                "User-Agent: OmniInfer-GB28181/1.0",
            ]
        )
        if extra_headers:
            lines.extend(extra_headers)
        lines.append("Content-Length: 0")
        return ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8")

    async def _handle_datagram(self, data: bytes, addr: tuple[str, int]) -> None:
        await self._handle_sip_packet(data, addr, proto="UDP")

    async def _handle_sip_packet(
        self,
        data: bytes,
        addr: tuple[str, int],
        *,
        proto: str = "UDP",
        writer: asyncio.StreamWriter | None = None,
    ) -> None:
        msg = parse_sip_message(data)
        if msg is None:
            return
        if not msg.is_request:
            await self._handle_response(msg, addr, proto=proto, writer=writer)
            return
        if msg.method == "REGISTER":
            await self._handle_register(msg, addr, proto=proto, writer=writer)
        elif msg.method == "MESSAGE":
            await self._handle_message(msg, addr, proto=proto, writer=writer)
        elif msg.method == "BYE":
            call_id = msg.header("call-id")
            self._send_raw(self._build_response(msg, 200, "OK"), addr, writer=writer)
            if call_id in self.sessions:
                # Close the media session off the signaling path so a slow receiver shutdown
                # can never stall processing of subsequent SIP packets on this connection.
                self._spawn_bg(self._close_session(call_id, send_bye=False))
        elif msg.method == "ACK":
            # Absorb stray/retransmitted ACK without replying.
            return
        else:
            self._send_raw(self._build_response(msg, 200, "OK"), addr, writer=writer)

    async def _handle_register(
        self,
        msg: SipMessage,
        addr: tuple[str, int],
        *,
        proto: str = "UDP",
        writer: asyncio.StreamWriter | None = None,
    ) -> None:
        device_id, _ = extract_sip_user(msg.header("from"))
        if not device_id:
            self._send_raw(
                self._build_response(msg, 400, "Bad Request"), addr, writer=writer
            )
            return
        if self.config.password:
            auth_hdr = msg.header("authorization")
            params = parse_digest_auth(auth_hdr) if auth_hdr else {}
            nonce = params.get("nonce", "")
            valid = (
                bool(nonce)
                and nonce in self._nonces
                and verify_digest_auth("REGISTER", params, self.config.password)
            )
            if not valid:
                new_nonce = secrets.token_hex(16)
                self._nonces[new_nonce] = time.time()
                challenge = (
                    f'WWW-Authenticate: Digest realm="{self.config.sip_domain}", '
                    f'nonce="{new_nonce}", algorithm=MD5'
                )
                self._send_raw(
                    self._build_response(msg, 401, "Unauthorized", [challenge]),
                    addr,
                    writer=writer,
                )
                return

        expires_hdr = msg.header("expires").strip()
        if not expires_hdr:
            m_exp = _CONTACT_EXPIRES_RE.search(msg.header("contact"))
            if m_exp:
                expires_hdr = m_exp.group(1)
        try:
            expires = max(0, int(expires_hdr or "3600"))
        except ValueError:
            expires = 3600

        extra = [
            f"Date: {_gb_date_header()}",
            f"Expires: {expires}",
        ]
        if msg.header("contact"):
            extra.append(f"Contact: {msg.header('contact')}")
        self._send_raw(self._build_response(msg, 200, "OK", extra), addr, writer=writer)

        now = time.time()
        sip_proto = self._sip_proto(proto)
        existing = self.devices.get(device_id)
        if expires == 0:
            self._device_tcp_writers.pop(device_id, None)
            if existing is not None:
                existing.status = "offline"
                existing.last_seen = now
                await self._notify(
                    "device.offline",
                    {"protocol": "gb28181", "device": existing.to_dict()},
                )
            return

        if sip_proto == "TCP" and writer is not None:
            self._device_tcp_writers[device_id] = writer
        else:
            self._device_tcp_writers.pop(device_id, None)

        is_new_or_reonline = existing is None or existing.status != "online"
        if existing is None:
            dev = Gb28181Device(
                device_id=device_id,
                ip=addr[0],
                port=addr[1],
                transport=sip_proto,
                expires=expires,
                registered_at=now,
                last_seen=now,
                status="online",
            )
            self.devices[device_id] = dev
        else:
            existing.ip = addr[0]
            existing.port = addr[1]
            existing.transport = sip_proto
            existing.expires = expires
            existing.last_seen = now
            existing.status = "online"
            dev = existing

        await self._notify(
            "device.registered",
            {"protocol": "gb28181", "device": dev.to_dict()},
        )
        if is_new_or_reonline:
            self._spawn_bg(self.query_catalog(device_id))
            self._spawn_bg(self.query_device_info(device_id))

    async def _handle_message(
        self,
        msg: SipMessage,
        addr: tuple[str, int],
        *,
        proto: str = "UDP",
        writer: asyncio.StreamWriter | None = None,
    ) -> None:
        sip_user = extract_sip_user(msg.header("from"))[0]
        xml_text = _strip_xml_decl(_decode_gb_xml(msg.body))
        root: ET.Element | None = None
        if xml_text.strip():
            try:
                root = ET.fromstring(xml_text)
            except ET.ParseError:
                root = None
        xml_dev_id = _xml_text(root, "DeviceID") if root is not None else ""
        device_id = sip_user or xml_dev_id
        if not device_id:
            self._send_raw(
                self._build_response(msg, 400, "Bad Request"), addr, writer=writer
            )
            return

        dev = self.devices.get(device_id)
        if dev is None and xml_dev_id and xml_dev_id in self.devices:
            dev = self.devices[xml_dev_id]
            device_id = xml_dev_id
        same_peer = dev is not None and (dev.ip, dev.port) == addr
        if not same_peer and dev is not None and writer is not None:
            same_peer = self._device_tcp_writers.get(device_id) is writer
        if dev is None or dev.status != "online" or not same_peer:
            self._send_raw(
                self._build_response(msg, 401, "Unauthorized"), addr, writer=writer
            )
            return

        self._send_raw(self._build_response(msg, 200, "OK"), addr, writer=writer)
        if root is None:
            return
        cmd_type = _xml_text(root, "CmdType")
        now = time.time()
        dev.last_seen = now
        dev.status = "online"

        if cmd_type == "Keepalive":
            return
        if cmd_type == "Catalog":
            dev_list = root.find("DeviceList")
            if dev_list is not None:
                for item in dev_list.findall("Item"):
                    cid = _xml_text(item, "DeviceID")
                    if not cid:
                        continue
                    ptz_type = 0
                    info_node = item.find("Info")
                    if info_node is not None:
                        try:
                            ptz_type = int(_xml_text(info_node, "PTZType", "0") or 0)
                        except ValueError:
                            ptz_type = 0
                    dev.channels[cid] = {
                        "id": cid,
                        "token": cid,
                        "name": _xml_text(item, "Name") or f"通道 {cid[-4:]}",
                        "manufacturer": _xml_text(item, "Manufacturer"),
                        "model": _xml_text(item, "Model"),
                        "owner": _xml_text(item, "Owner"),
                        "address": _xml_text(item, "Address"),
                        "parent_id": _xml_text(item, "ParentID") or device_id,
                        "status": (_xml_text(item, "Status") or "ON").upper(),
                        "longitude": _xml_text(item, "Longitude"),
                        "latitude": _xml_text(item, "Latitude"),
                        "ptz_supported": ptz_type in (1, 2, 3),
                        "ptz_type": ptz_type,
                    }
            await self._notify(
                "device.catalog",
                {"protocol": "gb28181", "device": dev.to_dict()},
            )
        elif cmd_type == "DeviceInfo":
            dev.name = _xml_text(root, "DeviceName") or dev.name
            dev.manufacturer = _xml_text(root, "Manufacturer") or dev.manufacturer
            dev.model = _xml_text(root, "Model") or dev.model
            dev.firmware = _xml_text(root, "Firmware") or dev.firmware
            await self._notify(
                "device.catalog",
                {"protocol": "gb28181", "device": dev.to_dict()},
            )
        elif cmd_type == "Alarm":
            alarm = {
                "gb_device_id": device_id,
                "priority": _xml_text(root, "AlarmPriority"),
                "method": _xml_text(root, "AlarmMethod"),
                "time": _xml_text(root, "AlarmTime"),
                "description": _xml_text(root, "AlarmDescription"),
            }
            await self._notify(
                "device.alarm",
                {"protocol": "gb28181", "device": dev.to_dict(), "alarm": alarm},
            )

    def _send_ack(self, session: Gb28181PlaySession) -> None:
        media_ip = self.advertised_ip()
        sip_port = self.actual_port or self.config.listen_port
        sip_proto = self._sip_proto(session.sip_transport)
        ack_branch = f"z9hG4bK{secrets.token_hex(8)}"
        to_hdr = (
            f"<sip:{session.channel_id}@{self.config.sip_domain}>;tag={session.to_tag}"
            if session.to_tag
            else f"<sip:{session.channel_id}@{self.config.sip_domain}>"
        )
        ack_lines = [
            f"ACK sip:{session.channel_id}@{session.remote_ip}:{session.remote_port} SIP/2.0",
            f"Via: SIP/2.0/{sip_proto} {media_ip}:{sip_port};rport;branch={ack_branch}",
            f"From: <sip:{self.config.sip_id}@{self.config.sip_domain}>;tag={session.from_tag}",
            f"To: {to_hdr}",
            f"Call-ID: {session.call_id}",
            f"CSeq: {session.cseq} ACK",
            "Max-Forwards: 70",
            "Content-Length: 0",
        ]
        self._send_to_peer(
            ("\r\n".join(ack_lines) + "\r\n\r\n").encode("utf-8"),
            (session.remote_ip, session.remote_port),
            proto=sip_proto,
            device_id=session.device_id,
        )

    async def _handle_response(
        self,
        msg: SipMessage,
        addr: tuple[str, int] | None = None,
        *,
        proto: str = "UDP",
        writer: asyncio.StreamWriter | None = None,
    ) -> None:
        call_id = msg.header("call-id")
        if not call_id:
            return
        fut = self._pending_invites.get(call_id)
        if fut is not None and not fut.done():
            if msg.status_code < 200:
                return  # Ignore 100 Trying / 180 Ringing
            if msg.status_code >= 300 and addr is not None:
                # RFC 3261: non-2xx final responses to INVITE are ACKed hop-by-hop.
                self._send_raw(self._build_non_2xx_ack(msg, proto), addr, writer=writer)
            fut.set_result(msg)
            return
        if 200 <= msg.status_code < 300 and call_id in self.sessions:
            # 2xx responses to INVITE (and their retransmissions) must be ACKed.
            session = self.sessions[call_id]
            if self._sip_proto(session.sip_transport) == "TCP":
                # ACK over TCP is written inline on the known writer; no connect needed.
                self._send_ack(session)
            else:
                self._spawn_bg(self._send_ack_bg(session))

    async def _send_ack_bg(self, session: Gb28181PlaySession) -> None:
        try:
            self._send_ack(session)
        except Exception:
            logger.debug("GB28181 ACK failed", exc_info=True)

    def _build_non_2xx_ack(self, msg: SipMessage, proto: str) -> bytes:
        # RFC 3261 §17.1.1.3: ACK for a non-2xx final response MUST copy the top Via
        # (same transaction branch) and original INVITE Request-URI.
        sip_proto = self._sip_proto(proto)
        top_via = (
            msg.vias[0]
            if msg.vias
            else f"SIP/2.0/{sip_proto} {self.advertised_ip()}:{self.actual_port or self.config.listen_port};rport;branch=z9hG4bK{secrets.token_hex(8)}"
        )
        call_id = msg.header("call-id")
        req_uri = self._pending_invite_uris.get(
            call_id, f"sip:{self.config.sip_domain}"
        )
        cseq_num = (msg.header("cseq").split(" ") or ["1"])[0]
        lines = [
            f"ACK {req_uri} SIP/2.0",
            f"Via: {top_via}",
            f"From: {msg.header('from')}",
            f"To: {msg.header('to')}",
            f"Call-ID: {call_id}",
            f"CSeq: {cseq_num} ACK",
            "Max-Forwards: 70",
            "Content-Length: 0",
        ]
        return ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8")

    async def _send_sip_message_xml(self, dev: Gb28181Device, xml_body: str) -> None:
        body_bytes = xml_body.encode("utf-8")
        branch = f"z9hG4bK{secrets.token_hex(8)}"
        call_id = f"{secrets.token_hex(12)}@{self.advertised_ip()}"
        from_tag = secrets.token_hex(6)
        cseq = self._next_cseq()
        sip_port = self.actual_port or self.config.listen_port
        sip_proto = self._sip_proto(dev.transport)
        lines = [
            f"MESSAGE sip:{dev.device_id}@{dev.ip}:{dev.port} SIP/2.0",
            f"Via: SIP/2.0/{sip_proto} {self.advertised_ip()}:{sip_port};rport;branch={branch}",
            f"From: <sip:{self.config.sip_id}@{self.config.sip_domain}>;tag={from_tag}",
            f"To: <sip:{dev.device_id}@{self.config.sip_domain}>",
            f"Call-ID: {call_id}",
            f"CSeq: {cseq} MESSAGE",
            "Max-Forwards: 70",
            "Content-Type: Application/MANSCDP+xml",
            f"Content-Length: {len(body_bytes)}",
        ]
        raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body_bytes
        await self._send_to_peer_async(
            raw, (dev.ip, dev.port), proto=sip_proto, device_id=dev.device_id
        )

    async def query_catalog(self, device_id: str) -> Data:
        device_id = _validate_sip_token(device_id, "device_id")
        dev = self.devices.get(device_id)
        if dev is None:
            raise ValueError(f"GB28181 device not registered: {device_id}")
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\r\n'
            "<Query>\r\n"
            "<CmdType>Catalog</CmdType>\r\n"
            f"<SN>{self._next_sn()}</SN>\r\n"
            f"<DeviceID>{xml_escape(device_id)}</DeviceID>\r\n"
            "</Query>\r\n"
        )
        await self._send_sip_message_xml(dev, xml)
        return {"ok": True, "device_id": device_id, "sent": "Catalog"}

    async def query_device_info(self, device_id: str) -> Data:
        device_id = _validate_sip_token(device_id, "device_id")
        dev = self.devices.get(device_id)
        if dev is None:
            raise ValueError(f"GB28181 device not registered: {device_id}")
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\r\n'
            "<Query>\r\n"
            "<CmdType>DeviceInfo</CmdType>\r\n"
            f"<SN>{self._next_sn()}</SN>\r\n"
            f"<DeviceID>{xml_escape(device_id)}</DeviceID>\r\n"
            "</Query>\r\n"
        )
        await self._send_sip_message_xml(dev, xml)
        return {"ok": True, "device_id": device_id, "sent": "DeviceInfo"}

    async def ptz_control(
        self,
        device_id: str,
        channel_id: str,
        action: str,
        *,
        speed: float = 0.5,
        preset_num: int = 1,
    ) -> Data:
        device_id = _validate_sip_token(device_id, "device_id")
        target_ch = _validate_sip_token(channel_id or device_id, "channel_id")
        dev = self.devices.get(device_id)
        if dev is None:
            raise ValueError(f"GB28181 device not registered: {device_id}")
        ptz_hex = encode_gb_ptz_cmd(action, speed=speed, preset_num=preset_num)
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\r\n'
            "<Control>\r\n"
            "<CmdType>DeviceControl</CmdType>\r\n"
            f"<SN>{self._next_sn()}</SN>\r\n"
            f"<DeviceID>{xml_escape(target_ch)}</DeviceID>\r\n"
            f"<PTZCmd>{ptz_hex}</PTZCmd>\r\n"
            "</Control>\r\n"
        )
        await self._send_sip_message_xml(dev, xml)
        return {
            "ok": True,
            "device_id": device_id,
            "channel_id": target_ch,
            "action": action,
            "ptz_cmd": ptz_hex,
        }

    def _allocate_rtp_receiver(
        self, ssrc: str, transport: str = "udp"
    ) -> RtpStreamReceiver:
        used = {s.rtp_port for s in self.sessions.values()}
        bind_host = (
            self.config.listen_host
            if self.config.listen_host not in ("", "::")
            else "0.0.0.0"
        )
        start = max(1024, self.config.rtp_port_start)
        end = max(start, self.config.rtp_port_end)
        for port in range(start, end + 1, 2):
            if port in used:
                continue
            try:
                return RtpStreamReceiver(
                    bind_host, port, ssrc=ssrc, transport=transport
                )
            except OSError:
                continue
        # Fallback to OS ephemeral port if configured range is exhausted
        return RtpStreamReceiver(bind_host, 0, ssrc=ssrc, transport=transport)

    async def start_play(
        self,
        device_id: str,
        channel_id: str,
        *,
        transport: str = "",
        timeout: float = 8.0,
    ) -> Gb28181PlaySession:
        device_id = _validate_sip_token(device_id, "device_id")
        channel_id = _validate_sip_token(channel_id or device_id, "channel_id")
        ch_key = (device_id, channel_id)
        play_lock = self._play_locks.setdefault(ch_key, asyncio.Lock())
        async with play_lock:
            existing_cid = self._channel_sessions.get(ch_key)
            if existing_cid and existing_cid in self.sessions:
                session = self.sessions[existing_cid]
                session.ref_count += 1
                return session

            dev = self.devices.get(device_id)
            if dev is None:
                raise ValueError(f"GB28181 device not registered: {device_id}")
            if not self.running:
                raise ValueError("GB28181 SIP server is not running")

            req_tr = transport.strip().lower()
            media_transport = req_tr if req_tr in ("udp", "tcp") else "udp"
            sip_proto = self._sip_proto(dev.transport)

            ssrc = "0" + f"{secrets.randbelow(900_000_000) + 100_000_000:09d}"
            receiver = await asyncio.to_thread(
                self._allocate_rtp_receiver, ssrc, media_transport
            )
            call_id = f"play-{secrets.token_hex(10)}@{self.advertised_ip()}"
            from_tag = secrets.token_hex(6)
            cseq = self._next_cseq()
            media_ip = self.advertised_ip()
            sip_port = self.actual_port or self.config.listen_port

            try:
                if media_transport == "tcp":
                    sdp_lines = [
                        "v=0",
                        f"o={channel_id} 0 0 IN IP4 {media_ip}",
                        "s=Play",
                        f"c=IN IP4 {media_ip}",
                        "t=0 0",
                        f"m=video {receiver.rtp_port} TCP/RTP/AVP 96 98 97 26",
                        "a=recvonly",
                        "a=setup:passive",
                        "a=connection:new",
                        "a=rtpmap:96 PS/90000",
                        "a=rtpmap:98 H264/90000",
                        "a=rtpmap:97 MPEG4/90000",
                        "a=rtpmap:26 JPEG/90000",
                        f"y={ssrc}",
                    ]
                else:
                    sdp_lines = [
                        "v=0",
                        f"o={channel_id} 0 0 IN IP4 {media_ip}",
                        "s=Play",
                        f"c=IN IP4 {media_ip}",
                        "t=0 0",
                        f"m=video {receiver.rtp_port} RTP/AVP 96 98 97 26",
                        "a=recvonly",
                        "a=rtpmap:96 PS/90000",
                        "a=rtpmap:98 H264/90000",
                        "a=rtpmap:97 MPEG4/90000",
                        "a=rtpmap:26 JPEG/90000",
                        f"y={ssrc}",
                    ]
                sdp = ("\r\n".join(sdp_lines) + "\r\n").encode()

                branch = f"z9hG4bK{secrets.token_hex(8)}"
                contact_suffix = ";transport=tcp" if sip_proto == "TCP" else ""
                invite_lines = [
                    f"INVITE sip:{channel_id}@{dev.ip}:{dev.port} SIP/2.0",
                    f"Via: SIP/2.0/{sip_proto} {media_ip}:{sip_port};rport;branch={branch}",
                    f"From: <sip:{self.config.sip_id}@{self.config.sip_domain}>;tag={from_tag}",
                    f"To: <sip:{channel_id}@{self.config.sip_domain}>",
                    f"Call-ID: {call_id}",
                    f"CSeq: {cseq} INVITE",
                    f"Contact: <sip:{self.config.sip_id}@{media_ip}:{sip_port}{contact_suffix}>",
                    "Max-Forwards: 70",
                    f"Subject: {channel_id}:{ssrc},{self.config.sip_id}:0",
                    "Content-Type: APPLICATION/SDP",
                    f"Content-Length: {len(sdp)}",
                ]
                invite_raw = ("\r\n".join(invite_lines) + "\r\n\r\n").encode(
                    "utf-8"
                ) + sdp

                loop = asyncio.get_running_loop()
                fut: asyncio.Future[SipMessage] = loop.create_future()
                self._pending_invites[call_id] = fut
                self._pending_invite_uris[call_id] = (
                    f"sip:{channel_id}@{dev.ip}:{dev.port}"
                )
                invite_task: asyncio.Task[None] | None = None
                try:
                    await self._send_to_peer_async(
                        invite_raw,
                        (dev.ip, dev.port),
                        proto=sip_proto,
                        device_id=dev.device_id,
                    )
                    # UDP INVITE retransmission (RFC 3261 T1=500ms, exponential backoff) so a
                    # single dropped datagram never costs the full 8s timeout before video starts.
                    if sip_proto == "UDP":
                        invite_task = self._spawn_bg(
                            self._retransmit_invite_udp(
                                call_id,
                                invite_raw,
                                (dev.ip, dev.port),
                                fut,
                                timeout=timeout,
                            )
                        )
                    resp = await asyncio.wait_for(fut, timeout=timeout)
                except TimeoutError as exc:
                    raise ValueError(
                        f"GB28181 INVITE timeout waiting for {device_id}/{channel_id}"
                    ) from exc
                finally:
                    self._pending_invites.pop(call_id, None)
                    self._pending_invite_uris.pop(call_id, None)
                    if invite_task is not None and not invite_task.done():
                        invite_task.cancel()

                if resp.status_code != 200:
                    raise ValueError(
                        f"GB28181 INVITE rejected ({resp.status_code} {resp.reason})"
                    )

                to_tag_match = _TAG_RE.search(resp.header("to"))
                to_tag = to_tag_match.group(1) if to_tag_match else ""

                stream_url = receiver.local_stream_url
                if self.config.media_server_rtsp_template:
                    try:
                        stream_url = self.config.media_server_rtsp_template.format(
                            device_id=device_id,
                            channel_id=channel_id,
                            ssrc=ssrc,
                            stream_id=f"{device_id}_{channel_id}",
                        )
                    except (KeyError, ValueError, IndexError) as exc:
                        raise ValueError(
                            f"invalid media_server_rtsp_template: {exc}"
                        ) from exc

                session = Gb28181PlaySession(
                    call_id=call_id,
                    device_id=device_id,
                    channel_id=channel_id,
                    ssrc=ssrc,
                    rtp_port=receiver.rtp_port,
                    from_tag=from_tag,
                    to_tag=to_tag,
                    cseq=cseq,
                    remote_ip=dev.ip,
                    remote_port=dev.port,
                    sip_transport=sip_proto,
                    media_transport=media_transport,
                    stream_url=stream_url,
                    receiver=receiver,
                    established=True,
                )
                self._send_ack(session)
                self.sessions[call_id] = session
                self._channel_sessions[ch_key] = call_id
                return session
            except BaseException:
                await asyncio.shield(asyncio.to_thread(receiver.close))
                raise

    async def _retransmit_invite_udp(
        self,
        call_id: str,
        invite_raw: bytes,
        addr: tuple[str, int],
        fut: asyncio.Future[SipMessage],
        *,
        timeout: float,
    ) -> None:
        interval = 0.5
        deadline = time.monotonic() + max(1.0, timeout)
        try:
            while not fut.done() and time.monotonic() < deadline:
                await asyncio.sleep(interval)
                if fut.done() or self._pending_invites.get(call_id) is not fut:
                    return
                self._send_raw(invite_raw, addr)
                interval = min(2.0, interval * 2.0)
        except asyncio.CancelledError:
            return

    async def stop_play(self, call_id: str) -> None:
        session = self.sessions.get(call_id)
        if session is None:
            return
        if session.ref_count > 1:
            session.ref_count -= 1
            return
        await self._close_session(call_id, send_bye=True)

    async def stop_play_by_channel(self, device_id: str, channel_id: str) -> None:
        call_id = self._channel_sessions.get((device_id, channel_id or device_id))
        if call_id:
            await self._close_session(call_id, send_bye=True)

    async def _close_session(self, call_id: str, *, send_bye: bool) -> None:
        session = self.sessions.pop(call_id, None)
        if session is None:
            return
        self._channel_sessions.pop((session.device_id, session.channel_id), None)
        if session.receiver is not None:
            await asyncio.to_thread(session.receiver.close)
        if send_bye and session.remote_ip and session.remote_port:
            media_ip = self.advertised_ip()
            sip_port = self.actual_port or self.config.listen_port
            sip_proto = self._sip_proto(session.sip_transport)
            branch = f"z9hG4bK{secrets.token_hex(8)}"
            to_hdr = (
                f"<sip:{session.channel_id}@{self.config.sip_domain}>;tag={session.to_tag}"
                if session.to_tag
                else f"<sip:{session.channel_id}@{self.config.sip_domain}>"
            )
            bye_lines = [
                f"BYE sip:{session.channel_id}@{session.remote_ip}:{session.remote_port} SIP/2.0",
                f"Via: SIP/2.0/{sip_proto} {media_ip}:{sip_port};rport;branch={branch}",
                f"From: <sip:{self.config.sip_id}@{self.config.sip_domain}>;tag={session.from_tag}",
                f"To: {to_hdr}",
                f"Call-ID: {session.call_id}",
                f"CSeq: {self._next_cseq()} BYE",
                "Max-Forwards: 70",
                "Content-Length: 0",
            ]
            self._send_to_peer(
                ("\r\n".join(bye_lines) + "\r\n\r\n").encode("utf-8"),
                (session.remote_ip, session.remote_port),
                proto=sip_proto,
                device_id=session.device_id,
            )
