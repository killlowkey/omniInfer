"""Standards-compliant ONVIF Profile S/T client and WS-Discovery scanner.

Implements:
- WS-Discovery UDP multicast probe (239.255.255.250:3702)
- WS-Security UsernameToken (SHA-1 PasswordDigest with device clock sync)
- SOAP 1.2 / 1.1 Device, Media, and PTZ services
- Secure RTSP & HTTP Snapshot transport resolution without credential leakage
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import socket
import struct
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from xml.sax.saxutils import escape as xml_escape

import httpx

from .engines import Data, validate_external_url

logger = logging.getLogger(__name__)

WS_DISCOVERY_ADDR = ("239.255.255.250", 3702)
WS_DISCOVERY_PROBES = (
    "dn:NetworkVideoTransmitter",
    "tds:Device",
)

NS_SOAP12 = "http://www.w3.org/2003/05/soap-envelope"
NS_SOAP11 = "http://schemas.xmlsoap.org/soap/envelope/"
NS_WSSE = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"
)
NS_WSU = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd"
)
NS_PASS_DIGEST = (
    "http://docs.oasis-open.org/wss/2004/01/"
    "oasis-200401-wss-username-token-profile-1.0#PasswordDigest"
)
NS_BASE64 = (
    "http://docs.oasis-open.org/wss/2004/01/"
    "oasis-200401-wss-soap-message-security-1.0#Base64Binary"
)
NS_TDS = "http://www.onvif.org/ver10/device/wsdl"
NS_TRT = "http://www.onvif.org/ver10/media/wsdl"
NS_TPTZ = "http://www.onvif.org/ver20/ptz/wsdl"
NS_TT = "http://www.onvif.org/ver10/schema"

_CRED_URL_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@]+)@")


def sanitize_error(message: str, secret: str = "") -> str:
    cleaned = _CRED_URL_RE.sub(r"\1***@", message)
    if secret:
        cleaned = cleaned.replace(secret, "***")
        encoded = quote(secret, safe="")
        if encoded and encoded != secret:
            cleaned = cleaned.replace(encoded, "***")
    return cleaned


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _find_first(elem: ET.Element, name: str) -> ET.Element | None:
    for node in elem.iter():
        if _local(node.tag) == name:
            return node
    return None


def _find_all(elem: ET.Element, name: str) -> list[ET.Element]:
    return [node for node in elem.iter() if _local(node.tag) == name]


def _find_text(elem: ET.Element, name: str, default: str = "") -> str:
    node = _find_first(elem, name)
    if node is not None and node.text:
        return node.text.strip()
    return default


def _build_ws_discovery_probe(device_type: str) -> bytes:
    msg_id = f"urn:uuid:{uuid.uuid4()}"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<e:Envelope xmlns:e="{NS_SOAP12}" '
        'xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
        'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" '
        'xmlns:dn="http://www.onvif.org/ver10/network/wsdl" '
        f'xmlns:tds="{NS_TDS}">'
        "<e:Header>"
        f"<w:MessageID>{msg_id}</w:MessageID>"
        '<w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>'
        '<w:Action e:mustUnderstand="true">'
        "http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe"
        "</w:Action>"
        "</e:Header>"
        "<e:Body>"
        "<d:Probe>"
        f"<d:Types>{device_type}</d:Types>"
        "</d:Probe>"
        "</e:Body>"
        "</e:Envelope>"
    )
    return xml.encode("utf-8")


def parse_ws_discovery_response(
    raw: bytes, source_ip: str = "", source_port: int = 0
) -> list[Data]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []
    matches: list[Data] = []
    for match in _find_all(root, "ProbeMatch"):
        xaddrs_raw = _find_text(match, "XAddrs")
        xaddrs = [x.strip() for x in xaddrs_raw.split() if x.strip()]
        if not xaddrs:
            continue
        scopes_raw = _find_text(match, "Scopes")
        scopes = [s.strip() for s in scopes_raw.split() if s.strip()]
        name = ""
        hardware = ""
        location = ""
        profiles: list[str] = []
        for scope in scopes:
            lower = scope.lower()
            if "/name/" in lower:
                idx = lower.index("/name/") + len("/name/")
                name = unquote(scope[idx:])
            elif "/hardware/" in lower:
                idx = lower.index("/hardware/") + len("/hardware/")
                hardware = unquote(scope[idx:])
            elif "/location/" in lower:
                idx = lower.index("/location/") + len("/location/")
                location = unquote(scope[idx:])
            elif "/profile/" in lower:
                idx = lower.index("/profile/") + len("/profile/")
                profiles.append(unquote(scope[idx:]))
        endpoint = next(
            (u for u in xaddrs if u.lower().startswith(("http://", "https://"))),
            xaddrs[0],
        )
        parsed = urlsplit(endpoint)
        host = parsed.hostname or source_ip
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError:
            continue
        epr = _find_text(match, "Address") or endpoint
        matches.append(
            {
                "endpoint_ref": epr,
                "endpoint": endpoint,
                "xaddrs": xaddrs,
                "host": host,
                "port": port,
                "name": name or hardware or f"ONVIF {host}",
                "hardware": hardware,
                "location": location,
                "profiles": profiles,
                "source_ip": source_ip or host,
                "source_port": source_port,
            }
        )
    return matches


def discover_onvif_devices(timeout: float = 2.5) -> list[Data]:
    """Broadcasts ONVIF WS-Discovery probes on the local LAN and collects matching devices."""
    timeout = max(0.3, min(float(timeout), 10.0))
    found: dict[str, Data] = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(
                socket.IPPROTO_IP,
                socket.IP_MULTICAST_TTL,
                struct.pack("b", 2),
            )
        except OSError:
            pass
        sock.settimeout(0.25)
        sock.bind(("", 0))
        for dtype in WS_DISCOVERY_PROBES:
            try:
                sock.sendto(_build_ws_discovery_probe(dtype), WS_DISCOVERY_ADDR)
            except OSError as exc:
                logger.debug("WS-Discovery send failed for %s: %s", dtype, exc)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                data, addr = sock.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError:
                break
            for item in parse_ws_discovery_response(data, addr[0], addr[1]):
                key = str(item.get("endpoint") or item.get("endpoint_ref"))
                if key not in found:
                    found[key] = item
    except OSError as exc:
        logger.warning("ONVIF WS-Discovery unavailable: %s", exc)
    finally:
        sock.close()
    return list(found.values())


def build_wsse_header(
    username: str,
    password: str,
    *,
    clock_offset_sec: float = 0.0,
    nonce: bytes | None = None,
    created: str | None = None,
) -> str:
    if not username:
        return ""
    raw_nonce = nonce if nonce is not None else os.urandom(16)
    created_str = created or datetime.fromtimestamp(
        time.time() + clock_offset_sec, tz=UTC
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest_raw = hashlib.sha1(
        raw_nonce + created_str.encode("utf-8") + password.encode("utf-8")
    ).digest()
    digest_b64 = base64.b64encode(digest_raw).decode("ascii")
    nonce_b64 = base64.b64encode(raw_nonce).decode("ascii")
    user_xml = xml_escape(username)
    return (
        f'<wsse:Security xmlns:wsse="{NS_WSSE}" xmlns:wsu="{NS_WSU}">'
        "<wsse:UsernameToken>"
        f"<wsse:Username>{user_xml}</wsse:Username>"
        f'<wsse:Password Type="{NS_PASS_DIGEST}">{digest_b64}</wsse:Password>'
        f'<wsse:Nonce EncodingType="{NS_BASE64}">{nonce_b64}</wsse:Nonce>'
        f"<wsu:Created>{created_str}</wsu:Created>"
        "</wsse:UsernameToken>"
        "</wsse:Security>"
    )


def _soap_envelope(
    body_xml: str,
    *,
    username: str = "",
    password: str = "",
    clock_offset_sec: float = 0.0,
    soap11: bool = False,
) -> bytes:
    ns = NS_SOAP11 if soap11 else NS_SOAP12
    sec = (
        build_wsse_header(username, password, clock_offset_sec=clock_offset_sec)
        if username
        else ""
    )
    header_xml = f"<s:Header>{sec}</s:Header>" if sec else "<s:Header/>"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<s:Envelope xmlns:s="{ns}" '
        f'xmlns:tds="{NS_TDS}" '
        f'xmlns:trt="{NS_TRT}" '
        f'xmlns:tptz="{NS_TPTZ}" '
        f'xmlns:tt="{NS_TT}">'
        f"{header_xml}"
        f"<s:Body>{body_xml}</s:Body>"
        "</s:Envelope>"
    )
    return xml.encode("utf-8")


def _format_netloc(host: str, port: int | None) -> str:
    h = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"{h}:{port}" if port else h


def _same_host(url_a: str, url_b: str) -> bool:
    ha = (urlsplit(url_a).hostname or "").strip().lower().rstrip(".")
    hb = (urlsplit(url_b).hostname or "").strip().lower().rstrip(".")
    return bool(ha and hb and ha == hb)


def _normalize_xaddr(
    xaddr: str,
    fallback_endpoint: str,
    *,
    allowed_schemes: tuple[str, ...] = ("http", "https"),
    require_same_host: bool = True,
) -> str:
    cleaned = (xaddr or "").strip()
    if not cleaned:
        return fallback_endpoint
    parsed = urlsplit(cleaned)
    fb = urlsplit(fallback_endpoint)
    try:
        parsed_port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid ONVIF service port") from exc
    if parsed.hostname in (None, "", "0.0.0.0", "::"):
        host = fb.hostname or ""
        port = parsed_port or fb.port
        netloc = _format_netloc(host, port)
        cleaned = urlunsplit(
            (
                parsed.scheme or fb.scheme or "http",
                netloc,
                parsed.path,
                parsed.query,
                "",
            )
        )
    validated = validate_external_url(
        cleaned,
        allowed_schemes=allowed_schemes,
        reject_query_fragment=False,
    )
    if require_same_host and not _same_host(validated, fallback_endpoint):
        raise ValueError("ONVIF service URL host does not match device endpoint")
    return validated


def build_authenticated_rtsp_url(
    rtsp_url: str, username: str = "", password: str = ""
) -> str:
    """Validates an RTSP/HTTP stream URL and attaches credentials strictly for in-memory FFmpeg open."""
    validated = validate_external_url(
        rtsp_url,
        allowed_schemes=("rtsp", "rtsps", "http", "https"),
        reject_query_fragment=False,
    )
    if not username:
        return validated
    parsed = urlsplit(validated)
    netloc = _format_netloc(parsed.hostname or "", parsed.port)
    u = quote(username, safe="")
    p = quote(password, safe="")
    auth_netloc = f"{u}:{p}@{netloc}" if password else f"{u}@{netloc}"
    return urlunsplit(
        (parsed.scheme, auth_netloc, parsed.path, parsed.query, parsed.fragment)
    )


class OnvifClient:
    """Stateless-friendly ONVIF Profile S/T SOAP client."""

    def __init__(
        self,
        endpoint: str,
        username: str = "",
        password: str = "",
        timeout: float = 6.0,
    ):
        self.endpoint = validate_external_url(
            endpoint,
            allowed_schemes=("http", "https"),
            reject_query_fragment=False,
        )
        self.username = username
        self.password = password
        self.timeout = max(1.0, min(float(timeout), 30.0))
        self.clock_offset_sec = 0.0

    def _soap_call(
        self,
        url: str,
        action: str,
        body_xml: str,
        *,
        authenticated: bool = True,
    ) -> ET.Element:
        target = validate_external_url(
            url,
            allowed_schemes=("http", "https"),
            reject_query_fragment=False,
        )
        if authenticated and self.username and not _same_host(target, self.endpoint):
            raise ValueError("ONVIF service URL host does not match device endpoint")
        user = self.username if authenticated else ""
        pwd = self.password if authenticated else ""
        payload = _soap_envelope(
            body_xml,
            username=user,
            password=pwd,
            clock_offset_sec=self.clock_offset_sec,
            soap11=False,
        )
        headers = {
            "Content-Type": f'application/soap+xml; charset=utf-8; action="{action}"'
        }
        try:
            resp = httpx.post(
                target,
                content=payload,
                headers=headers,
                timeout=self.timeout,
                follow_redirects=False,
            )
            if resp.status_code == 401 and authenticated and user:
                resp = httpx.post(
                    target,
                    content=payload,
                    headers=headers,
                    auth=httpx.DigestAuth(user, pwd),
                    timeout=self.timeout,
                    follow_redirects=False,
                )
                if resp.status_code == 401:
                    resp = httpx.post(
                        target,
                        content=payload,
                        headers=headers,
                        auth=httpx.BasicAuth(user, pwd),
                        timeout=self.timeout,
                        follow_redirects=False,
                    )
            if resp.status_code in (415, 500) and b"VersionMismatch" in resp.content:
                payload11 = _soap_envelope(
                    body_xml,
                    username=user,
                    password=pwd,
                    clock_offset_sec=self.clock_offset_sec,
                    soap11=True,
                )
                resp = httpx.post(
                    target,
                    content=payload11,
                    headers={
                        "Content-Type": "text/xml; charset=utf-8",
                        "SOAPAction": f'"{action}"',
                    },
                    auth=httpx.DigestAuth(user, pwd)
                    if (authenticated and user)
                    else None,
                    timeout=self.timeout,
                    follow_redirects=False,
                )
        except httpx.HTTPError as exc:
            raise ValueError(
                sanitize_error(f"ONVIF request failed: {exc}", self.password)
            ) from None

        if resp.status_code == 401:
            raise ValueError("ONVIF authentication failed (401 Unauthorized)")
        if resp.status_code >= 400:
            fault = self._extract_fault(resp.content)
            raise ValueError(
                sanitize_error(
                    fault or f"ONVIF service returned HTTP {resp.status_code}",
                    self.password,
                )
            )
        try:
            root = ET.fromstring(resp.content)
        except ET.ParseError as exc:
            raise ValueError(f"invalid ONVIF XML response: {exc}") from exc
        fault_node = _find_first(root, "Fault")
        if fault_node is not None:
            reason = _find_text(fault_node, "Text") or _find_text(
                fault_node, "faultstring"
            )
            raise ValueError(
                sanitize_error(
                    f"ONVIF SOAP fault: {reason or 'unknown'}", self.password
                )
            )
        return root

    @staticmethod
    def _extract_fault(content: bytes) -> str:
        try:
            root = ET.fromstring(content)
            fault_node = _find_first(root, "Fault")
            if fault_node is not None:
                return (
                    _find_text(fault_node, "Text")
                    or _find_text(fault_node, "faultstring")
                    or "SOAP Fault"
                )
        except ET.ParseError:
            pass
        return ""

    def sync_clock(self) -> float:
        try:
            root = self._soap_call(
                self.endpoint,
                f"{NS_TDS}/GetSystemDateAndTime",
                "<tds:GetSystemDateAndTime/>",
                authenticated=False,
            )
            utc = _find_first(root, "UTCDateTime")
            if utc is None:
                return 0.0
            dt = datetime(
                int(_find_text(utc, "Year", "1970")),
                int(_find_text(utc, "Month", "1")),
                int(_find_text(utc, "Day", "1")),
                int(_find_text(utc, "Hour", "0")),
                int(_find_text(utc, "Minute", "0")),
                int(_find_text(utc, "Second", "0")),
                tzinfo=UTC,
            )
            self.clock_offset_sec = dt.timestamp() - time.time()
            return self.clock_offset_sec
        except Exception:  # noqa: BLE001 - clock sync is best-effort
            return 0.0

    def get_device_information(self) -> Data:
        root = self._soap_call(
            self.endpoint,
            f"{NS_TDS}/GetDeviceInformation",
            "<tds:GetDeviceInformation/>",
        )
        return {
            "manufacturer": _find_text(root, "Manufacturer"),
            "model": _find_text(root, "Model"),
            "firmware": _find_text(root, "FirmwareVersion"),
            "serial_number": _find_text(root, "SerialNumber"),
            "hardware_id": _find_text(root, "HardwareId"),
        }

    def get_capabilities(self) -> Data:
        root = self._soap_call(
            self.endpoint,
            f"{NS_TDS}/GetCapabilities",
            "<tds:GetCapabilities><tds:Category>All</tds:Category></tds:GetCapabilities>",
        )
        media_node = _find_first(root, "Media")
        ptz_node = _find_first(root, "PTZ")
        media_url = (
            _normalize_xaddr(_find_text(media_node, "XAddr"), self.endpoint)
            if media_node is not None and _find_text(media_node, "XAddr")
            else self.endpoint
        )
        ptz_url = (
            _normalize_xaddr(_find_text(ptz_node, "XAddr"), self.endpoint)
            if ptz_node is not None and _find_text(ptz_node, "XAddr")
            else ""
        )
        return {"media_url": media_url, "ptz_url": ptz_url}

    @staticmethod
    def _safe_int(val: str, default: int = 0) -> int:
        try:
            return int(float(val)) if val else default
        except ValueError:
            return default

    @staticmethod
    def _safe_float(val: str, default: float = 0.0) -> float:
        try:
            return float(val) if val else default
        except ValueError:
            return default

    def get_profiles(self, media_url: str) -> list[Data]:
        root = self._soap_call(
            media_url,
            f"{NS_TRT}/GetProfiles",
            "<trt:GetProfiles/>",
        )
        profiles: list[Data] = []
        for prof in _find_all(root, "Profiles"):
            token = (prof.attrib.get("token") or "").strip()
            if not token:
                continue
            name = _find_text(prof, "Name") or token
            enc = _find_first(prof, "VideoEncoderConfiguration")
            codec = _find_text(enc, "Encoding") if enc is not None else ""
            width = self._safe_int(_find_text(enc, "Width")) if enc is not None else 0
            height = self._safe_int(_find_text(enc, "Height")) if enc is not None else 0
            fps = (
                self._safe_float(_find_text(enc, "FrameRateLimit"))
                if enc is not None
                else 0.0
            )
            bitrate = (
                self._safe_int(_find_text(enc, "BitrateLimit"))
                if enc is not None
                else 0
            )
            ptz_supported = _find_first(prof, "PTZConfiguration") is not None
            profiles.append(
                {
                    "id": token,
                    "token": token,
                    "name": name,
                    "codec": codec or "H264",
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "bitrate_kbps": bitrate,
                    "ptz_supported": ptz_supported,
                    "status": "ON",
                }
            )
        return profiles[:64]

    def get_stream_uri(self, media_url: str, profile_token: str) -> str:
        tok = xml_escape(profile_token)
        body = (
            "<trt:GetStreamUri>"
            "<trt:StreamSetup>"
            "<tt:Stream>RTP-Unicast</tt:Stream>"
            "<tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport>"
            "</trt:StreamSetup>"
            f"<trt:ProfileToken>{tok}</trt:ProfileToken>"
            "</trt:GetStreamUri>"
        )
        root = self._soap_call(media_url, f"{NS_TRT}/GetStreamUri", body)
        uri = _find_text(root, "Uri")
        if not uri:
            return ""
        return _normalize_xaddr(
            uri,
            self.endpoint,
            allowed_schemes=("rtsp", "rtsps", "http", "https"),
            require_same_host=False,
        )

    def get_snapshot_uri(self, media_url: str, profile_token: str) -> str:
        tok = xml_escape(profile_token)
        body = f"<trt:GetSnapshotUri><trt:ProfileToken>{tok}</trt:ProfileToken></trt:GetSnapshotUri>"
        root = self._soap_call(media_url, f"{NS_TRT}/GetSnapshotUri", body)
        uri = _find_text(root, "Uri")
        if not uri:
            return ""
        return _normalize_xaddr(uri, self.endpoint)

    def probe(self) -> Data:
        """Performs full ONVIF discovery handshake: clock sync, info, capabilities, profiles & URIs."""
        self.sync_clock()
        info = self.get_device_information()
        caps = self.get_capabilities()
        media_url = str(caps["media_url"])
        ptz_url = str(caps["ptz_url"])
        profiles = self.get_profiles(media_url)
        channels: list[Data] = []
        for prof in profiles:
            token = str(prof["token"])
            rtsp_url = ""
            snapshot_url = ""
            try:
                rtsp_url = self.get_stream_uri(media_url, token)
            except Exception as exc:  # noqa: BLE001
                logger.debug("GetStreamUri failed for %s: %s", token, exc)
            try:
                snapshot_url = self.get_snapshot_uri(media_url, token)
            except Exception as exc:  # noqa: BLE001
                logger.debug("GetSnapshotUri failed for %s: %s", token, exc)
            channels.append(
                {
                    **prof,
                    "rtsp_url": rtsp_url,
                    "snapshot_url": snapshot_url,
                }
            )
        parsed = urlsplit(self.endpoint)
        return {
            "endpoint": self.endpoint,
            "host": parsed.hostname or "",
            "port": parsed.port or (443 if parsed.scheme == "https" else 80),
            "media_url": media_url,
            "ptz_url": ptz_url,
            "manufacturer": info["manufacturer"],
            "model": info["model"],
            "firmware": info["firmware"],
            "serial_number": info["serial_number"],
            "hardware_id": info["hardware_id"],
            "channels": channels,
            "status": "online",
        }

    def ptz_control(
        self,
        ptz_url: str,
        profile_token: str,
        action: str,
        *,
        speed: float = 0.5,
        preset_token: str | None = None,
    ) -> Data:
        target = ptz_url or self.get_capabilities().get("ptz_url") or self.endpoint
        tok = xml_escape(profile_token)
        spd = max(0.05, min(float(speed), 1.0))
        act = action.strip().lower()
        if act == "stop":
            body = (
                "<tptz:Stop>"
                f"<tptz:ProfileToken>{tok}</tptz:ProfileToken>"
                "<tptz:PanTilt>true</tptz:PanTilt>"
                "<tptz:Zoom>true</tptz:Zoom>"
                "</tptz:Stop>"
            )
            self._soap_call(str(target), f"{NS_TPTZ}/Stop", body)
            return {"ok": True, "action": "stop", "profile_token": profile_token}
        if act == "goto_preset":
            if not preset_token:
                raise ValueError("preset_token is required for goto_preset")
            ptok = xml_escape(preset_token)
            body = (
                "<tptz:GotoPreset>"
                f"<tptz:ProfileToken>{tok}</tptz:ProfileToken>"
                f"<tptz:PresetToken>{ptok}</tptz:PresetToken>"
                "</tptz:GotoPreset>"
            )
            self._soap_call(str(target), f"{NS_TPTZ}/GotoPreset", body)
            return {
                "ok": True,
                "action": "goto_preset",
                "profile_token": profile_token,
                "preset_token": preset_token,
            }
        vectors: dict[str, tuple[float, float, float]] = {
            "up": (0.0, spd, 0.0),
            "down": (0.0, -spd, 0.0),
            "left": (-spd, 0.0, 0.0),
            "right": (spd, 0.0, 0.0),
            "zoom_in": (0.0, 0.0, spd),
            "zoom_out": (0.0, 0.0, -spd),
        }
        if act not in vectors:
            raise ValueError(f"unsupported PTZ action: {action}")
        pan, tilt, zoom = vectors[act]
        vel_parts: list[str] = []
        if pan != 0.0 or tilt != 0.0:
            vel_parts.append(f'<tt:PanTilt x="{pan:.3f}" y="{tilt:.3f}"/>')
        if zoom != 0.0:
            vel_parts.append(f'<tt:Zoom x="{zoom:.3f}"/>')
        body = (
            "<tptz:ContinuousMove>"
            f"<tptz:ProfileToken>{tok}</tptz:ProfileToken>"
            f"<tptz:Velocity>{''.join(vel_parts)}</tptz:Velocity>"
            "</tptz:ContinuousMove>"
        )
        self._soap_call(str(target), f"{NS_TPTZ}/ContinuousMove", body)
        return {
            "ok": True,
            "action": act,
            "profile_token": profile_token,
            "speed": spd,
        }


def fetch_onvif_snapshot(
    snapshot_url: str,
    username: str = "",
    password: str = "",
    timeout: float = 5.0,
) -> bytes:
    """Fetches a single JPEG frame from an ONVIF SnapshotUri (supports Digest & Basic auth)."""
    target = validate_external_url(
        snapshot_url,
        allowed_schemes=("http", "https"),
        reject_query_fragment=False,
    )
    try:
        resp = httpx.get(target, timeout=timeout, follow_redirects=False)
        if resp.status_code == 401 and username:
            resp = httpx.get(
                target,
                auth=httpx.DigestAuth(username, password),
                timeout=timeout,
                follow_redirects=False,
            )
            if resp.status_code == 401:
                resp = httpx.get(
                    target,
                    auth=httpx.BasicAuth(username, password),
                    timeout=timeout,
                    follow_redirects=False,
                )
    except httpx.HTTPError as exc:
        raise ValueError(
            sanitize_error(f"ONVIF snapshot failed: {exc}", password)
        ) from None
    if resp.status_code >= 400 or not resp.content:
        raise ValueError(f"ONVIF snapshot HTTP {resp.status_code}")
    return resp.content


def resolve_onvif_stream_target(source_config: dict[str, Any]) -> dict[str, str]:
    """Resolves RTSP / Snapshot URLs for an ONVIF stream from its device source_config."""
    endpoint = str(source_config.get("endpoint") or "").strip()
    username = str(source_config.get("username") or "")
    password = str(source_config.get("password") or "")
    profile_token = str(source_config.get("profile_token") or "").strip()
    media_url = str(source_config.get("media_url") or "").strip()
    rtsp_url = str(source_config.get("rtsp_url") or "").strip()
    snapshot_url = str(source_config.get("snapshot_url") or "").strip()
    transport = str(source_config.get("transport") or "rtsp").strip().lower()

    need_probe = bool(
        endpoint
        and (
            (transport == "snapshot" and not snapshot_url)
            or (transport != "snapshot" and not rtsp_url and not snapshot_url)
        )
    )
    if need_probe:
        client = OnvifClient(endpoint, username=username, password=password)
        client.sync_clock()
        if not media_url:
            media_url = str(client.get_capabilities()["media_url"])
        if not profile_token:
            profiles = client.get_profiles(media_url)
            if not profiles:
                raise ValueError("ONVIF device returned no media profiles")
            profile_token = str(profiles[0]["token"])
        if not rtsp_url:
            try:
                rtsp_url = client.get_stream_uri(media_url, profile_token)
            except Exception:  # noqa: BLE001
                rtsp_url = ""
        if not snapshot_url:
            try:
                snapshot_url = client.get_snapshot_uri(media_url, profile_token)
            except Exception:  # noqa: BLE001
                snapshot_url = ""

    if (
        endpoint
        and snapshot_url
        and username
        and not _same_host(snapshot_url, endpoint)
    ):
        raise ValueError("ONVIF snapshot URL host does not match device endpoint")

    if not rtsp_url and not snapshot_url:
        raise ValueError("ONVIF stream target has neither RTSP nor Snapshot URI")

    return {
        "rtsp_url": rtsp_url,
        "snapshot_url": snapshot_url,
        "transport": transport,
        "username": username,
        "password": password,
        "profile_token": profile_token,
    }
