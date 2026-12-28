"""End-to-end tests for ONVIF service and GB/T 28181 SIP/RTP device access & analysis."""

from __future__ import annotations

import base64
import hashlib
import re
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import omni_worker.app as worker
from omni_worker.gb28181 import (
    _H264Depacketizer,
    compute_digest_response,
    encode_gb_ptz_cmd,
    extract_ps_video_es,
    extract_sip_frame,
    parse_digest_auth,
    parse_rtp_packet,
    parse_sip_message,
)
from omni_worker.onvif import (
    build_wsse_header,
    parse_ws_discovery_response,
    sanitize_error,
)

MOCK = {"id": "demo", "name": "Demo", "engine": "mock"}


@pytest.fixture
def client(monkeypatch):
    messages = []
    trigger_event = threading.Event()
    device_events = []

    async def capture(path, payload):
        messages.append((path, payload))
        if path == "/internal/trigger":
            trigger_event.set()
        elif path == "/internal/device-event":
            device_events.append(payload)
        return {}

    monkeypatch.setattr(worker, "send", capture)
    monkeypatch.setattr(worker.hal, "devices", worker.hal.cpu)
    monkeypatch.setenv("OMNI_WORKER_TOKEN", "secret")
    monkeypatch.setenv("OMNI_ALLOW_PRIVATE_URLS", "1")
    with TestClient(worker.app) as c:
        c.headers["Authorization"] = "Bearer secret"
        c.messages = messages
        c.trigger_event = trigger_event
        c.device_events = device_events
        yield c


def test_onvif_ws_discovery_wsse_and_sanitization():
    sample_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
                xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
                xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
      <e:Body>
        <d:ProbeMatches>
          <d:ProbeMatch>
            <w:EndpointReference><w:Address>urn:uuid:cam-001</w:Address></w:EndpointReference>
            <d:Scopes>onvif://www.onvif.org/name/East%20Gate onvif://www.onvif.org/hardware/DS-2CD2047G2 onvif://www.onvif.org/location/NorthPark onvif://www.onvif.org/Profile/Streaming</d:Scopes>
            <d:XAddrs>http://192.168.10.22:8080/onvif/device_service</d:XAddrs>
          </d:ProbeMatch>
        </d:ProbeMatches>
      </e:Body>
    </e:Envelope>"""
    found = parse_ws_discovery_response(sample_xml, "192.168.10.22", 3702)
    assert len(found) == 1
    assert found[0]["name"] == "East Gate"
    assert found[0]["hardware"] == "DS-2CD2047G2"
    assert found[0]["location"] == "NorthPark"
    assert found[0]["endpoint"] == "http://192.168.10.22:8080/onvif/device_service"

    nonce = b"0123456789abcdef"
    created = "2026-12-25T00:00:00Z"
    header = build_wsse_header("admin", "s3cr3t!", nonce=nonce, created=created)
    expected_digest = base64.b64encode(
        hashlib.sha1(nonce + created.encode() + b"s3cr3t!").digest()
    ).decode()
    assert expected_digest in header
    assert "<wsse:Username>admin</wsse:Username>" in header

    scrubbed = sanitize_error(
        "failed opening rtsp://admin:s3cr3t!@10.0.0.5:554/stream1", "s3cr3t!"
    )
    assert "s3cr3t!" not in scrubbed
    assert "rtsp://***@10.0.0.5:554/stream1" in scrubbed


def test_onvif_probe_ptz_and_realtime_analysis(client):
    jpeg_frame = np.full((180, 320, 3), (40, 120, 200), np.uint8)
    ok, encoded_jpg = cv2.imencode(".jpg", jpeg_frame)
    assert ok
    jpg_bytes = encoded_jpg.tobytes()

    ptz_actions: list[str] = []

    class FakeOnvifHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/snapshot.jpg":
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg_bytes)))
                self.end_headers()
                self.wfile.write(jpg_bytes)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            base = f"http://127.0.0.1:{self.server.server_address[1]}"
            if "GetSystemDateAndTime" in raw:
                body = (
                    "<tds:GetSystemDateAndTimeResponse><tds:SystemDateAndTime>"
                    "<tt:UTCDateTime><tt:Time><tt:Hour>12</tt:Hour><tt:Minute>0</tt:Minute><tt:Second>0</tt:Second></tt:Time>"
                    "<tt:Date><tt:Year>2026</tt:Year><tt:Month>12</tt:Month><tt:Day>25</tt:Day></tt:Date></tt:UTCDateTime>"
                    "</tds:SystemDateAndTime></tds:GetSystemDateAndTimeResponse>"
                )
            elif "GetDeviceInformation" in raw:
                assert "UsernameToken" in raw and "admin" in raw
                body = (
                    "<tds:GetDeviceInformationResponse>"
                    "<tds:Manufacturer>Hikvision</tds:Manufacturer>"
                    "<tds:Model>DS-2CD2T47</tds:Model>"
                    "<tds:FirmwareVersion>V5.7.1</tds:FirmwareVersion>"
                    "<tds:SerialNumber>SN-8899</tds:SerialNumber>"
                    "<tds:HardwareId>HW-1</tds:HardwareId>"
                    "</tds:GetDeviceInformationResponse>"
                )
            elif "GetCapabilities" in raw:
                body = (
                    "<tds:GetCapabilitiesResponse><tds:Capabilities>"
                    f"<tt:Media><tt:XAddr>{base}/onvif/media_service</tt:XAddr></tt:Media>"
                    f"<tt:PTZ><tt:XAddr>{base}/onvif/ptz_service</tt:XAddr></tt:PTZ>"
                    "</tds:Capabilities></tds:GetCapabilitiesResponse>"
                )
            elif "GetProfiles" in raw:
                body = (
                    "<trt:GetProfilesResponse>"
                    '<trt:Profiles token="Profile_1"><tt:Name>MainStream</tt:Name>'
                    "<tt:VideoEncoderConfiguration><tt:Encoding>H264</tt:Encoding>"
                    "<tt:Resolution><tt:Width>1920</tt:Width><tt:Height>1080</tt:Height></tt:Resolution>"
                    "<tt:RateControl><tt:FrameRateLimit>25</tt:FrameRateLimit><tt:BitrateLimit>4096</tt:BitrateLimit></tt:RateControl>"
                    "</tt:VideoEncoderConfiguration><tt:PTZConfiguration/></trt:Profiles>"
                    '<trt:Profiles token="Profile_2"><tt:Name>SubStream</tt:Name>'
                    "<tt:VideoEncoderConfiguration><tt:Encoding>H265</tt:Encoding>"
                    "<tt:Resolution><tt:Width>640</tt:Width><tt:Height>480</tt:Height></tt:Resolution>"
                    "</tt:VideoEncoderConfiguration></trt:Profiles>"
                    "</trt:GetProfilesResponse>"
                )
            elif "GetStreamUri" in raw:
                tok = "1" if "Profile_1" in raw else "2"
                body = (
                    "<trt:GetStreamUriResponse><trt:MediaUri>"
                    f"<tt:Uri>rtsp://127.0.0.1:554/Streaming/Channels/10{tok}</tt:Uri>"
                    "</trt:MediaUri></trt:GetStreamUriResponse>"
                )
            elif "GetSnapshotUri" in raw:
                body = (
                    "<trt:GetSnapshotUriResponse><trt:MediaUri>"
                    f"<tt:Uri>{base}/snapshot.jpg</tt:Uri>"
                    "</trt:MediaUri></trt:GetSnapshotUriResponse>"
                )
            elif "ContinuousMove" in raw:
                ptz_actions.append("move")
                body = "<tptz:ContinuousMoveResponse/>"
            elif "<tptz:Stop>" in raw:
                ptz_actions.append("stop")
                body = "<tptz:StopResponse/>"
            else:
                self.send_response(400)
                self.end_headers()
                return
            resp = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
                'xmlns:tds="http://www.onvif.org/ver10/device/wsdl" '
                'xmlns:trt="http://www.onvif.org/ver10/media/wsdl" '
                'xmlns:tptz="http://www.onvif.org/ver20/ptz/wsdl" '
                'xmlns:tt="http://www.onvif.org/ver10/schema">'
                f"<s:Body>{body}</s:Body></s:Envelope>"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/soap+xml; charset=utf-8")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOnvifHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        ep = f"http://127.0.0.1:{server.server_address[1]}/onvif/device_service"
        probed = client.post(
            "/devices/onvif/probe",
            json={"endpoint": ep, "username": "admin", "password": "topsecret"},
        )
        assert probed.status_code == 200
        pdata = probed.json()
        assert pdata["manufacturer"] == "Hikvision"
        assert pdata["model"] == "DS-2CD2T47"
        assert len(pdata["channels"]) == 2
        assert pdata["channels"][0]["token"] == "Profile_1"
        assert pdata["channels"][0]["ptz_supported"] is True
        assert pdata["channels"][0]["rtsp_url"].startswith("rtsp://")

        # PTZ control
        r_ptz = client.post(
            "/devices/onvif/ptz",
            json={
                "endpoint": ep,
                "ptz_url": pdata["ptz_url"],
                "profile_token": "Profile_1",
                "action": "up",
                "username": "admin",
                "password": "topsecret",
            },
        )
        assert r_ptz.status_code == 200
        r_stop = client.post(
            "/devices/onvif/ptz",
            json={
                "endpoint": ep,
                "ptz_url": pdata["ptz_url"],
                "profile_token": "Profile_1",
                "action": "stop",
                "username": "admin",
                "password": "topsecret",
            },
        )
        assert r_stop.status_code == 200
        assert ptz_actions == ["move", "stop"]

        # Start real ONVIF stream using snapshot transport -> verify analysis & trigger!
        start_res = client.post(
            "/streams/start",
            json={
                "id": "onvif-gate",
                "name": "ONVIF Gate",
                "url": "onvif://cam-1/Profile_1",
                "protocol": "onvif",
                "fps": 10,
                "threshold": 0.5,
                "cooldown": 30,
                "algorithm": MOCK,
                "pipeline_id": "security",
                "source_config": {
                    "endpoint": ep,
                    "username": "admin",
                    "password": "topsecret",
                    "profile_token": "Profile_1",
                    "snapshot_url": pdata["channels"][0]["snapshot_url"],
                    "transport": "snapshot",
                },
            },
        )
        assert start_res.status_code == 200
        assert client.trigger_event.wait(5)
        snap = client.get("/streams/onvif-gate/snapshot").json()
        assert snap["frames_sampled"] >= 1
        assert snap["image"]
        assert "topsecret" not in str(snap)
        assert (
            client.post("/streams/stop", json={"id": "onvif-gate"}).status_code == 200
        )
    finally:
        server.shutdown()
        server.server_close()


def test_gb28181_ps_h264_ptz_helpers():
    # PTZ checksum verification
    cmd_right = encode_gb_ptz_cmd("right", speed=0.5)
    assert len(cmd_right) == 16
    raw = bytes.fromhex(cmd_right)
    assert raw[0:4] == bytes([0xA5, 0x0F, 0x01, 0x01])
    assert raw[7] == sum(raw[:7]) & 0xFF

    # MPEG-PS PES video extraction
    pack_hdr = b"\x00\x00\x01\xba" + b"\x00" * 9 + b"\x00"
    es_payload = b"\x00\x00\x00\x01\x67\x42\x00\x1f"
    pes_hdr = b"\x80\x00\x00"
    pes_len = len(pes_hdr) + len(es_payload)
    pes_pkt = b"\x00\x00\x01\xe0" + struct.pack("!H", pes_len) + pes_hdr + es_payload
    assert extract_ps_video_es(pack_hdr + pes_pkt) == es_payload

    # RFC 6184 H.264 FU-A depacketizer
    dep = _H264Depacketizer()
    assert dep.push(b"\x65\xaa\xbb") == b"\x00\x00\x00\x01\x65\xaa\xbb"
    assert dep.push(bytes([0x7C, 0x85, 0x11, 0x22])) == b""
    assert (
        dep.push(bytes([0x7C, 0x45, 0x33, 0x44]))
        == b"\x00\x00\x00\x01\x65\x11\x22\x33\x44"
    )

    # RTP parser
    rtp = struct.pack("!BBHII", 0x80, 96, 12, 90000, 0x12345678) + b"payload"
    parsed = parse_rtp_packet(rtp)
    assert parsed == (96, 12, 90000, 0x12345678, b"payload")

    # SIP-over-TCP stream framing (CRLF keepalive + pipelined + split bodies)
    msg1 = b"SIP/2.0 200 OK\r\nContent-Length: 4\r\n\r\nabcd"
    msg2 = b"MESSAGE sip:a@b SIP/2.0\r\nl: 2\r\n\r\nxy"
    buf = bytearray(b"\r\n\r\n" + msg1 + msg2[:-1])
    assert extract_sip_frame(buf) == msg1
    assert extract_sip_frame(buf) is None
    buf.extend(msg2[-1:])
    assert extract_sip_frame(buf) == msg2
    assert buf == bytearray()


def test_gb28181_full_sip_register_catalog_ptz_invite_rtp_and_bye(client):
    # 1. Start built-in GB/T 28181 SIP server on ephemeral loopback UDP port
    cfg_resp = client.put(
        "/devices/gb28181/config",
        json={
            "enabled": True,
            "sip_id": "34020000002000000001",
            "sip_domain": "3402000000",
            "listen_host": "127.0.0.1",
            "listen_port": 0,
            "public_ip": "127.0.0.1",
            "password": "gb-password-99",
            "rtp_port_start": 31000,
            "rtp_port_end": 31100,
        },
    )
    assert cfg_resp.status_code == 200
    status = cfg_resp.json()["status"]
    assert status["running"] is True
    sip_port = int(status["listen_port"])
    assert sip_port > 0

    dev_id = "34020000001110000001"
    ch_id = "34020000001320000001"
    server_addr = ("127.0.0.1", sip_port)

    ipc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ipc_sock.bind(("127.0.0.1", 0))
    ipc_port = ipc_sock.getsockname()[1]
    ipc_sock.settimeout(0.2)

    state = {
        "ptz_cmds": [],
        "invite_received": False,
        "ack_received": False,
        "bye_received": False,
        "stop": False,
    }
    frame = np.full((160, 240, 3), (50, 180, 90), np.uint8)
    ok, enc = cv2.imencode(".jpg", frame)
    assert ok
    jpg_bytes = enc.tobytes()

    def build_register(cseq: int, auth_line: str = "") -> bytes:
        lines = [
            "REGISTER sip:34020000002000000001@3402000000 SIP/2.0",
            f"Via: SIP/2.0/UDP 127.0.0.1:{ipc_port};rport;branch=z9hG4bKreg{cseq}",
            f"From: <sip:{dev_id}@3402000000>;tag=devtag1",
            f"To: <sip:{dev_id}@3402000000>",
            "Call-ID: reg-call-01@127.0.0.1",
            f"CSeq: {cseq} REGISTER",
            f"Contact: <sip:{dev_id}@127.0.0.1:{ipc_port}>",
            "Expires: 3600",
        ]
        if auth_line:
            lines.append(auth_line)
        lines.append("Content-Length: 0")
        return ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8")

    def reply_ok(req, body: bytes = b"", content_type: str = "") -> bytes:
        lines = [
            "SIP/2.0 200 OK",
            f"Via: {req.header('via')}",
            f"From: {req.header('from')}",
            f"To: {req.header('to')};tag=ipctag9",
            f"Call-ID: {req.header('call-id')}",
            f"CSeq: {req.header('cseq')}",
        ]
        if content_type:
            lines.append(f"Content-Type: {content_type}")
        lines.append(f"Content-Length: {len(body)}")
        return ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body

    def rtp_sender(target_port: int, ssrc_num: int):
        rs = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        seq = 1
        try:
            while not state["stop"] and not state["bye_received"]:
                pkt = (
                    struct.pack("!BBHII", 0x80, 26, seq & 0xFFFF, seq * 3000, ssrc_num)
                    + jpg_bytes
                )
                rs.sendto(pkt, ("127.0.0.1", target_port))
                seq += 1
                time.sleep(0.05)
        finally:
            rs.close()

    def ipc_loop():
        # Step A: unauthenticated REGISTER -> 401 Digest challenge -> authenticated REGISTER -> 200 OK
        ipc_sock.sendto(build_register(1), server_addr)
        while not state["stop"]:
            try:
                data, _ = ipc_sock.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError:
                break
            msg = parse_sip_message(data)
            if msg is None:
                continue
            if not msg.is_request and msg.status_code == 401:
                ch = parse_digest_auth(msg.header("www-authenticate"))
                uri = "sip:34020000002000000001@3402000000"
                resp_hash = compute_digest_response(
                    "REGISTER", dev_id, ch["realm"], "gb-password-99", ch["nonce"], uri
                )
                auth_hdr = (
                    f'Authorization: Digest username="{dev_id}", realm="{ch["realm"]}", '
                    f'nonce="{ch["nonce"]}", uri="{uri}", response="{resp_hash}", algorithm=MD5'
                )
                ipc_sock.sendto(build_register(2, auth_hdr), server_addr)
            elif msg.is_request and msg.method == "MESSAGE":
                ipc_sock.sendto(reply_ok(msg), server_addr)
                text = msg.body.decode("utf-8", errors="replace")
                if "<CmdType>Catalog</CmdType>" in text:
                    # Reply with GB2312-encoded Chinese channel name like real Hikvision/Dahua IPCs
                    cat_xml = (
                        '<?xml version="1.0" encoding="GB2312"?>'
                        "<Response><CmdType>Catalog</CmdType><SN>1</SN>"
                        f"<DeviceID>{dev_id}</DeviceID><SumNum>1</SumNum>"
                        '<DeviceList Num="1"><Item>'
                        f"<DeviceID>{ch_id}</DeviceID>"
                        "<Name>东门枪机</Name>"
                        "<Manufacturer>Dahua</Manufacturer>"
                        "<Model>DH-IPC-HFW</Model>"
                        "<Status>ON</Status>"
                        "<Info><PTZType>1</PTZType></Info>"
                        "</Item></DeviceList></Response>"
                    ).encode("gb2312")
                    cat_req = (
                        f"MESSAGE sip:34020000002000000001@3402000000 SIP/2.0\r\n"
                        f"Via: SIP/2.0/UDP 127.0.0.1:{ipc_port};branch=z9hG4bKcat1\r\n"
                        f"From: <sip:{dev_id}@3402000000>;tag=ctag\r\n"
                        f"To: <sip:34020000002000000001@3402000000>\r\n"
                        f"Call-ID: cat-01@127.0.0.1\r\n"
                        f"CSeq: 3 MESSAGE\r\n"
                        f"Content-Type: Application/MANSCDP+xml\r\n"
                        f"Content-Length: {len(cat_xml)}\r\n\r\n"
                    ).encode() + cat_xml
                    ipc_sock.sendto(cat_req, server_addr)
                elif "<CmdType>DeviceControl</CmdType>" in text:
                    m = re.search(r"<PTZCmd>([0-9A-Fa-f]+)</PTZCmd>", text)
                    if m:
                        state["ptz_cmds"].append(m.group(1))
            elif msg.is_request and msg.method == "INVITE":
                state["invite_received"] = True
                sdp_text = msg.body.decode("utf-8", errors="replace")
                m_port = re.search(r"m=video\s+(\d+)", sdp_text)
                m_ssrc = re.search(r"y=(\d+)", sdp_text)
                assert m_port and m_ssrc
                rtp_port = int(m_port.group(1))
                ssrc_val = int(m_ssrc.group(1))
                sdp_ans = (
                    "v=0\r\n"
                    f"o={ch_id} 0 0 IN IP4 127.0.0.1\r\n"
                    "s=Play\r\n"
                    "c=IN IP4 127.0.0.1\r\n"
                    "t=0 0\r\n"
                    "m=video 25000 RTP/AVP 26\r\n"
                    "a=sendonly\r\n"
                    f"y={m_ssrc.group(1)}\r\n"
                ).encode()
                ipc_sock.sendto(reply_ok(msg, sdp_ans, "application/sdp"), server_addr)
                threading.Thread(
                    target=rtp_sender, args=(rtp_port, ssrc_val), daemon=True
                ).start()
            elif msg.is_request and msg.method == "ACK":
                state["ack_received"] = True
            elif msg.is_request and msg.method == "BYE":
                state["bye_received"] = True
                ipc_sock.sendto(reply_ok(msg), server_addr)

    ipc_thread = threading.Thread(target=ipc_loop, daemon=True)
    ipc_thread.start()
    try:
        # Wait for REGISTER + Catalog sync
        deadline = time.monotonic() + 5.0
        gb_devices = []
        while time.monotonic() < deadline:
            gb_devices = client.get("/devices/gb28181/status").json()["devices"]
            if gb_devices and gb_devices[0]["channels"]:
                break
            time.sleep(0.1)
        assert len(gb_devices) == 1
        assert gb_devices[0]["gb_device_id"] == dev_id
        assert gb_devices[0]["status"] == "online"
        assert gb_devices[0]["channels"][0]["id"] == ch_id
        assert gb_devices[0]["channels"][0]["name"] == "东门枪机"
        assert gb_devices[0]["channels"][0]["ptz_supported"] is True

        # PTZ control via SIP MESSAGE DeviceControl
        ptz_res = client.post(
            "/devices/gb28181/ptz",
            json={
                "device_id": dev_id,
                "channel_id": ch_id,
                "action": "right",
                "speed": 0.5,
            },
        )
        assert ptz_res.status_code == 200
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not state["ptz_cmds"]:
            time.sleep(0.05)
        assert state["ptz_cmds"] and state["ptz_cmds"][0].startswith("A50F0101")

        # Start real GB28181 analysis stream -> INVITE -> ACK -> RTP JPEG -> AI Inference -> Trigger!
        st_res = client.post(
            "/streams/start",
            json={
                "id": "gb-east-gate",
                "name": "东门枪机",
                "url": f"gb28181://{dev_id}/{ch_id}",
                "protocol": "gb28181",
                "fps": 10,
                "threshold": 0.5,
                "cooldown": 30,
                "algorithm": MOCK,
                "pipeline_id": "security",
            },
        )
        assert st_res.status_code == 200
        assert client.trigger_event.wait(5)
        assert state["invite_received"] is True
        assert state["ack_received"] is True
        snap = client.get("/streams/gb-east-gate/snapshot").json()
        assert snap["frames_sampled"] >= 1
        assert snap["image"]

        # Stop stream -> verifies SIP BYE sent cleanly
        assert (
            client.post("/streams/stop", json={"id": "gb-east-gate"}).status_code == 200
        )
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not state["bye_received"]:
            time.sleep(0.05)
        assert state["bye_received"] is True

        # Unauthenticated / spoofed SIP MESSAGE from unknown socket is rejected (401)
        spoof_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        spoof_sock.bind(("127.0.0.1", 0))
        spoof_port = spoof_sock.getsockname()[1]
        spoof_sock.settimeout(2.0)
        try:
            fake_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<Notify><CmdType>Keepalive</CmdType><SN>9</SN>"
                f"<DeviceID>{dev_id}</DeviceID><Status>OK</Status></Notify>"
            ).encode()
            spoof_req = (
                "MESSAGE sip:34020000002000000001@3402000000 SIP/2.0\r\n"
                f"Via: SIP/2.0/UDP 127.0.0.1:{spoof_port};branch=z9hG4bKspoof1\r\n"
                f"From: <sip:{dev_id}@3402000000>;tag=spooftag\r\n"
                "To: <sip:34020000002000000001@3402000000>\r\n"
                "Call-ID: spoof-01@127.0.0.1\r\n"
                "CSeq: 1 MESSAGE\r\n"
                "Content-Type: Application/MANSCDP+xml\r\n"
                f"Content-Length: {len(fake_xml)}\r\n\r\n"
            ).encode() + fake_xml
            spoof_sock.sendto(spoof_req, server_addr)
            reply_bytes, _ = spoof_sock.recvfrom(4096)
            reply_msg = parse_sip_message(reply_bytes)
            assert reply_msg is not None and reply_msg.status_code == 401
            # Original camera port must not have been hijacked
            cur_devs = client.get("/devices/gb28181/status").json()["devices"]
            assert cur_devs[0]["port"] == ipc_port
        finally:
            spoof_sock.close()
    finally:
        state["stop"] = True
        ipc_sock.close()
        ipc_thread.join(timeout=2)


def test_gb28181_simultaneous_tcp_and_udp_with_tcp_passive_rtp(client):
    cfg_resp = client.put(
        "/devices/gb28181/config",
        json={
            "enabled": True,
            "sip_id": "34020000002000000001",
            "sip_domain": "3402000000",
            "listen_host": "127.0.0.1",
            "listen_port": 0,
            "public_ip": "127.0.0.1",
            "password": "tcp-password-77",
            "rtp_port_start": 31200,
            "rtp_port_end": 31300,
        },
    )
    assert cfg_resp.status_code == 200
    status = cfg_resp.json()["status"]
    assert status["running"] is True
    assert status["transports"] == ["udp", "tcp"]
    sip_port = int(status["listen_port"])
    assert sip_port > 0
    server_addr = ("127.0.0.1", sip_port)

    tcp_dev_id = "34020000001110000002"
    tcp_ch_id = "34020000001320000002"
    udp_dev_id = "34020000001110000003"

    tcp_sock = socket.create_connection(server_addr, timeout=3.0)
    tcp_local_port = tcp_sock.getsockname()[1]
    tcp_sock.settimeout(0.2)

    state = {
        "ptz_cmds": [],
        "invite_via": "",
        "invite_sdp": "",
        "ack_received": False,
        "bye_received": False,
        "stop": False,
    }
    frame = np.full((160, 240, 3), (120, 70, 210), np.uint8)
    ok, enc = cv2.imencode(".jpg", frame)
    assert ok
    jpg_bytes = enc.tobytes()

    def build_tcp_register(cseq: int, auth_line: str = "") -> bytes:
        lines = [
            "REGISTER sip:34020000002000000001@3402000000 SIP/2.0",
            f"Via: SIP/2.0/TCP 127.0.0.1:{tcp_local_port};rport;branch=z9hG4bKtcpreg{cseq}",
            f"From: <sip:{tcp_dev_id}@3402000000>;tag=tcptag1",
            f"To: <sip:{tcp_dev_id}@3402000000>",
            "Call-ID: tcp-reg-01@127.0.0.1",
            f"CSeq: {cseq} REGISTER",
            f"Contact: <sip:{tcp_dev_id}@127.0.0.1:{tcp_local_port};transport=tcp>",
            "Expires: 3600",
        ]
        if auth_line:
            lines.append(auth_line)
        lines.append("Content-Length: 0")
        return ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8")

    def reply_ok(req, body: bytes = b"", content_type: str = "") -> bytes:
        lines = [
            "SIP/2.0 200 OK",
            f"Via: {req.header('via')}",
            f"From: {req.header('from')}",
            f"To: {req.header('to')};tag=tcpipc9",
            f"Call-ID: {req.header('call-id')}",
            f"CSeq: {req.header('cseq')}",
        ]
        if content_type:
            lines.append(f"Content-Type: {content_type}")
        lines.append(f"Content-Length: {len(body)}")
        return ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body

    def rtp_tcp_sender(target_port: int, ssrc_num: int):
        rs = socket.create_connection(("127.0.0.1", target_port), timeout=3.0)
        seq = 1
        try:
            while not state["stop"] and not state["bye_received"]:
                pkt = (
                    struct.pack("!BBHII", 0x80, 26, seq & 0xFFFF, seq * 3000, ssrc_num)
                    + jpg_bytes
                )
                rs.sendall(struct.pack("!H", len(pkt)) + pkt)
                seq += 1
                time.sleep(0.05)
        except OSError:
            pass
        finally:
            rs.close()

    def tcp_ipc_loop():
        tcp_sock.sendall(build_tcp_register(1))
        buf = bytearray()
        while not state["stop"]:
            try:
                chunk = tcp_sock.recv(65535)
            except TimeoutError:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                raw_frame = extract_sip_frame(buf)
                if raw_frame is None:
                    break
                msg = parse_sip_message(raw_frame)
                if msg is None:
                    continue
                if not msg.is_request and msg.status_code == 401:
                    ch = parse_digest_auth(msg.header("www-authenticate"))
                    uri = "sip:34020000002000000001@3402000000"
                    resp_hash = compute_digest_response(
                        "REGISTER",
                        tcp_dev_id,
                        ch["realm"],
                        "tcp-password-77",
                        ch["nonce"],
                        uri,
                    )
                    auth_hdr = (
                        f'Authorization: Digest username="{tcp_dev_id}", realm="{ch["realm"]}", '
                        f'nonce="{ch["nonce"]}", uri="{uri}", response="{resp_hash}", algorithm=MD5'
                    )
                    tcp_sock.sendall(build_tcp_register(2, auth_hdr))
                elif msg.is_request and msg.method == "MESSAGE":
                    tcp_sock.sendall(reply_ok(msg))
                    text = msg.body.decode("utf-8", errors="replace")
                    if "<CmdType>Catalog</CmdType>" in text:
                        cat_xml = (
                            '<?xml version="1.0" encoding="UTF-8"?>'
                            "<Response><CmdType>Catalog</CmdType><SN>1</SN>"
                            f"<DeviceID>{tcp_dev_id}</DeviceID><SumNum>1</SumNum>"
                            '<DeviceList Num="1"><Item>'
                            f"<DeviceID>{tcp_ch_id}</DeviceID>"
                            "<Name>西门TCP球机</Name>"
                            "<Manufacturer>Hikvision</Manufacturer>"
                            "<Status>ON</Status>"
                            "<Info><PTZType>1</PTZType></Info>"
                            "</Item></DeviceList></Response>"
                        ).encode()
                        cat_req = (
                            "MESSAGE sip:34020000002000000001@3402000000 SIP/2.0\r\n"
                            f"Via: SIP/2.0/TCP 127.0.0.1:{tcp_local_port};branch=z9hG4bKtcpcat1\r\n"
                            f"From: <sip:{tcp_dev_id}@3402000000>;tag=tcpctag\r\n"
                            "To: <sip:34020000002000000001@3402000000>\r\n"
                            "Call-ID: tcp-cat-01@127.0.0.1\r\n"
                            "CSeq: 3 MESSAGE\r\n"
                            "Content-Type: Application/MANSCDP+xml\r\n"
                            f"Content-Length: {len(cat_xml)}\r\n\r\n"
                        ).encode() + cat_xml
                        tcp_sock.sendall(cat_req)
                    elif "<CmdType>DeviceControl</CmdType>" in text:
                        m = re.search(r"<PTZCmd>([0-9A-Fa-f]+)</PTZCmd>", text)
                        if m:
                            state["ptz_cmds"].append(m.group(1))
                elif msg.is_request and msg.method == "INVITE":
                    state["invite_via"] = msg.header("via")
                    sdp_text = msg.body.decode("utf-8", errors="replace")
                    state["invite_sdp"] = sdp_text
                    m_port = re.search(r"m=video\s+(\d+)\s+TCP/RTP/AVP", sdp_text)
                    m_ssrc = re.search(r"y=(\d+)", sdp_text)
                    assert m_port and m_ssrc
                    rtp_port = int(m_port.group(1))
                    ssrc_val = int(m_ssrc.group(1))
                    sdp_ans = (
                        "v=0\r\n"
                        f"o={tcp_ch_id} 0 0 IN IP4 127.0.0.1\r\n"
                        "s=Play\r\n"
                        "c=IN IP4 127.0.0.1\r\n"
                        "t=0 0\r\n"
                        "m=video 25002 TCP/RTP/AVP 26\r\n"
                        "a=sendonly\r\n"
                        "a=setup:active\r\n"
                        f"y={m_ssrc.group(1)}\r\n"
                    ).encode()
                    tcp_sock.sendall(reply_ok(msg, sdp_ans, "application/sdp"))
                    threading.Thread(
                        target=rtp_tcp_sender, args=(rtp_port, ssrc_val), daemon=True
                    ).start()
                elif msg.is_request and msg.method == "ACK":
                    state["ack_received"] = True
                elif msg.is_request and msg.method == "BYE":
                    state["bye_received"] = True
                    tcp_sock.sendall(reply_ok(msg))

    tcp_thread = threading.Thread(target=tcp_ipc_loop, daemon=True)
    tcp_thread.start()

    # Simultaneously register a second camera over UDP on the exact same SIP port
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.bind(("127.0.0.1", 0))
    udp_port = udp_sock.getsockname()[1]
    udp_sock.settimeout(2.0)

    try:

        def build_udp_reg(cseq: int, auth_line: str = "") -> bytes:
            lines = [
                "REGISTER sip:34020000002000000001@3402000000 SIP/2.0",
                f"Via: SIP/2.0/UDP 127.0.0.1:{udp_port};rport;branch=z9hG4bKudpreg{cseq}",
                f"From: <sip:{udp_dev_id}@3402000000>;tag=udptag1",
                f"To: <sip:{udp_dev_id}@3402000000>",
                "Call-ID: udp-reg-01@127.0.0.1",
                f"CSeq: {cseq} REGISTER",
                f"Contact: <sip:{udp_dev_id}@127.0.0.1:{udp_port}>",
                "Expires: 3600",
            ]
            if auth_line:
                lines.append(auth_line)
            lines.append("Content-Length: 0")
            return ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8")

        udp_sock.sendto(build_udp_reg(1), server_addr)
        raw_401, _ = udp_sock.recvfrom(4096)
        msg_401 = parse_sip_message(raw_401)
        assert msg_401 is not None and msg_401.status_code == 401
        ch = parse_digest_auth(msg_401.header("www-authenticate"))
        uri = "sip:34020000002000000001@3402000000"
        resp_hash = compute_digest_response(
            "REGISTER", udp_dev_id, ch["realm"], "tcp-password-77", ch["nonce"], uri
        )
        udp_sock.sendto(
            build_udp_reg(
                2,
                f'Authorization: Digest username="{udp_dev_id}", realm="{ch["realm"]}", '
                f'nonce="{ch["nonce"]}", uri="{uri}", response="{resp_hash}", algorithm=MD5',
            ),
            server_addr,
        )
        raw_200, _ = udp_sock.recvfrom(4096)
        msg_200 = parse_sip_message(raw_200)
        assert msg_200 is not None and msg_200.status_code == 200

        # Wait until TCP device has registered + synced catalog, and UDP device is also online
        deadline = time.monotonic() + 5.0
        by_id: dict[str, dict] = {}
        while time.monotonic() < deadline:
            devs = client.get("/devices/gb28181/status").json()["devices"]
            by_id = {d["gb_device_id"]: d for d in devs}
            if (
                tcp_dev_id in by_id
                and udp_dev_id in by_id
                and by_id[tcp_dev_id]["channels"]
            ):
                break
            time.sleep(0.1)
        assert by_id[tcp_dev_id]["transport"] == "tcp"
        assert by_id[tcp_dev_id]["channels"][0]["name"] == "西门TCP球机"
        assert by_id[udp_dev_id]["transport"] == "udp"

        # PTZ over TCP
        ptz_res = client.post(
            "/devices/gb28181/ptz",
            json={
                "device_id": tcp_dev_id,
                "channel_id": tcp_ch_id,
                "action": "left",
                "speed": 0.5,
            },
        )
        assert ptz_res.status_code == 200
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not state["ptz_cmds"]:
            time.sleep(0.05)
        assert state["ptz_cmds"] and state["ptz_cmds"][0].startswith("A50F0102")

        # Start stream using TCP Passive RTP over TCP SIP signaling
        st_res = client.post(
            "/streams/start",
            json={
                "id": "gb-west-tcp",
                "name": "西门TCP球机",
                "url": f"gb28181://{tcp_dev_id}/{tcp_ch_id}",
                "protocol": "gb28181",
                "fps": 10,
                "threshold": 0.5,
                "cooldown": 30,
                "algorithm": MOCK,
                "pipeline_id": "security",
                "source_config": {
                    "gb_device_id": tcp_dev_id,
                    "channel_id": tcp_ch_id,
                    "transport": "tcp",
                },
            },
        )
        assert st_res.status_code == 200
        assert client.trigger_event.wait(5)
        assert "SIP/2.0/TCP" in state["invite_via"]
        assert "TCP/RTP/AVP" in state["invite_sdp"]
        assert "a=setup:passive" in state["invite_sdp"]
        assert state["ack_received"] is True
        snap = client.get("/streams/gb-west-tcp/snapshot").json()
        assert snap["frames_sampled"] >= 1
        assert snap["image"]

        # Stop stream -> verifies SIP BYE over TCP
        assert (
            client.post("/streams/stop", json={"id": "gb-west-tcp"}).status_code == 200
        )
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not state["bye_received"]:
            time.sleep(0.05)
        assert state["bye_received"] is True
    finally:
        state["stop"] = True
        tcp_sock.close()
        udp_sock.close()
        tcp_thread.join(timeout=2)


def test_gb28181_ssrc_mismatch_preserves_initial_keyframe_and_preroll(client):
    from omni_worker.gb28181 import RtpStreamReceiver

    # Expected SSRC does not match camera's actual SSRC (common on real NVRs/IPCs).
    rec = RtpStreamReceiver("127.0.0.1", 0, ssrc="0123456789", transport="udp")
    try:
        actual_ssrc = 0x55AA1234
        # Packet 1 carries PS Pack Header + System Header + PSM (keyframe anchor)
        ps_key = (
            b"\x00\x00\x01\xba"
            + b"\x00" * 10
            + b"\x00\x00\x01\xbb\x00\x06"
            + b"\x11" * 6
        )
        ps_p = b"\x00\x00\x01\xe0\x00\x08\x80\x00\x00" + b"FRAME"
        for seq, payload in enumerate([ps_key, ps_p, ps_p, ps_p], start=1):
            pkt = (
                struct.pack("!BBHII", 0x80, 96, seq, seq * 3600, actual_ssrc) + payload
            )
            rec._handle_rtp_packet(pkt)

        # After 4 consistent packets, receiver promotes SSRC and replays all 4 packets
        # without dropping the initial keyframe packet.
        assert rec.packets == 4
        assert rec.payload_type == 96

        # First attach and reconnect both receive the keyframe-aligned preroll.
        first = rec.subscribe_stream()
        assert first is not None
        preroll1, q1 = first
        assert b"".join(preroll1).startswith(b"\x00\x00\x01\xba")
        rec.unsubscribe_stream(q1)

        second = rec.subscribe_stream()
        assert second is not None
        preroll2, q2 = second
        assert b"".join(preroll2).startswith(b"\x00\x00\x01\xba")
        rec.unsubscribe_stream(q2)
    finally:
        rec.close()
        assert rec.is_closed is True

    # Snapshot query parameters include_image=false & max_width work on running streams
    start_res = client.post(
        "/streams/start",
        json={
            "id": "snap-resize-test",
            "name": "Snap Resize",
            "url": "synthetic",
            "fps": 10,
            "threshold": 0.99,
            "cooldown": 30,
            "algorithm": MOCK,
        },
    )
    assert start_res.status_code == 200
    try:
        deadline = time.monotonic() + 3.0
        snap_small = None
        while time.monotonic() < deadline:
            r = client.get(
                "/streams/snap-resize-test/snapshot?include_image=true&max_width=160"
            )
            assert r.status_code == 200
            data = r.json()
            if data.get("image"):
                snap_small = data
                break
            time.sleep(0.05)
        assert snap_small is not None
        img_bytes = base64.b64decode(snap_small["image"])
        decoded = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert max(decoded.shape[:2]) <= 160

        snap_no_img = client.get(
            "/streams/snap-resize-test/snapshot?include_image=false"
        ).json()
        assert snap_no_img["image"] is None
    finally:
        client.post("/streams/stop", json={"id": "snap-resize-test"})


def test_gb28181_rtp_reorder_fua_loss_and_h264_keyframe_gating():
    from omni_worker.gb28181 import RtpStreamReceiver, _RtpReorderBuffer

    # 1. UDP RTP reorder buffer handles out-of-order packets, duplicates, 16-bit wrap, and gaps
    rb = _RtpReorderBuffer(max_packets=8, max_wait_sec=0.03)
    now = 100.0
    assert rb.push(65534, b"a", now) == ([(65534, b"a")], False)
    # Seq 0 arrives before 65535 -> buffered
    assert rb.push(0, b"c", now + 0.005) == ([], False)
    # Duplicate old packet dropped
    assert rb.push(65534, b"dup", now + 0.006) == ([], False)
    # Missing 65535 arrives in time -> drains 65535 and 0 cleanly without discontinuity
    assert rb.push(65535, b"b", now + 0.01) == ([(65535, b"b"), (0, b"c")], False)
    # Missing seq 1 times out -> advances to seq 2 with discontinuity=True
    assert rb.push(2, b"e", now + 0.02) == ([], False)
    assert rb.flush_expired(now + 0.06) == ([(2, b"e")], True)

    # 2. H.264 FU-A drops corrupted partial NAL when an intermediate RTP packet is lost
    dep = _H264Depacketizer()
    assert dep.push(bytes([0x7C, 0x85, 0x11, 0x22]), seq=10) == b""
    # Seq 11 lost; seq 12 (end) must discard the broken IDR rather than emit corrupt bytes
    assert dep.push(bytes([0x7C, 0x45, 0x33, 0x44]), seq=12) == b""
    # Next intact FU-A works cleanly
    assert dep.push(bytes([0x7C, 0x85, 0xAA]), seq=13) == b""
    assert (
        dep.push(bytes([0x7C, 0x45, 0xBB]), seq=14) == b"\x00\x00\x00\x01\x65\xaa\xbb"
    )

    # 3. PT 98 gates decode readiness until SPS + PPS + IDR are received (never feeds bare P-frames)
    rec = RtpStreamReceiver("127.0.0.1", 0, ssrc="0123456789", transport="udp")
    try:
        ssrc = int("0123456789")
        sps = b"\x67\x42\x00\x1f\x95\xa8"
        pps = b"\x68\xce\x3c\x80"
        p_slice = b"\x41\x9a\x01\x02"
        idr = b"\x65\x88\x84\x00\x11"
        for seq, nal in enumerate([sps, pps, p_slice], start=1):
            pkt = struct.pack("!BBHII", 0x80, 98, seq, seq * 3600, ssrc) + nal
            rec._handle_rtp_packet(pkt)
        assert rec.packets == 3
        assert rec.is_ready_for_decode() is False
        attached_early = rec.subscribe_stream()
        assert attached_early is not None
        preroll_early, q_early = attached_early
        assert preroll_early == []
        rec.unsubscribe_stream(q_early)

        # Now deliver the IDR -> receiver becomes ready and preroll starts with SPS+PPS+IDR
        idr_pkt = struct.pack("!BBHII", 0x80, 98, 4, 4 * 3600, ssrc) + idr
        rec._handle_rtp_packet(idr_pkt)
        assert rec.is_ready_for_decode() is True
        attached = rec.subscribe_stream()
        assert attached is not None
        preroll, q = attached
        joined = b"".join(preroll)
        assert b"\x00\x00\x00\x01" + sps in joined
        assert b"\x00\x00\x00\x01" + pps in joined
        assert b"\x00\x00\x00\x01" + idr in joined
        rec.unsubscribe_stream(q)
    finally:
        rec.close()


def test_gb28181_ps_hevc_multiframe_keyframe_psm_injection_and_queue_resync():
    from omni_worker.gb28181 import RtpStreamReceiver

    def make_psm(stream_type: int) -> bytes:
        # Minimal valid ISO 13818-1 PSM: 00 00 01 BC + len + 2B flags + ps_info_len(0) + es_map + 4B CRC
        es_map = bytes([stream_type, 0xE0, 0x00, 0x00])
        body = (
            b"\xe1\xff\x00\x00"
            + struct.pack("!H", len(es_map))
            + es_map
            + b"\x00\x00\x00\x00"
        )
        return b"\x00\x00\x01\xbc" + struct.pack("!H", len(body)) + body

    def make_pes_video(es: bytes) -> bytes:
        pes_hdr = b"\x80\x00\x00"
        return (
            b"\x00\x00\x01\xe0"
            + struct.pack("!H", len(pes_hdr) + len(es))
            + pes_hdr
            + es
        )

    pack_hdr = b"\x00\x00\x01\xba" + b"\x00" * 9 + b"\x00"
    hevc_psm = make_psm(0x24)  # H.265 / HEVC
    # HEVC TRAIL_R (type 1 -> b0 = 0x02, b1 = 0x01)
    hevc_p_es = b"\x00\x00\x00\x01\x02\x01\xaa\xbb"
    # HEVC VPS(32=0x40), SPS(33=0x42), PPS(34=0x44), IDR_N_LP(20=0x28)
    hevc_vps_sps_pps = (
        b"\x00\x00\x00\x01\x40\x01\x0c"
        b"\x00\x00\x00\x01\x42\x01\x01"
        b"\x00\x00\x00\x01\x44\x01\xc0"
    )
    hevc_idr_es = b"\x00\x00\x01\x28\x01\xde\xad\xbe\xef"  # 3-byte start code!

    rec = RtpStreamReceiver("127.0.0.1", 0, ssrc="0123456789", transport="udp")
    try:
        ssrc = int("0123456789")
        # 1. A P-frame that also carries a PSM must NOT be mistaken for a keyframe
        p_with_psm = pack_hdr + hevc_psm + make_pes_video(hevc_p_es)
        rec._handle_rtp_packet(
            struct.pack("!BBHII", 0x80, 96, 1, 3600, ssrc) + p_with_psm
        )
        assert rec.is_ready_for_decode() is False

        # 2. Multi-packet HEVC keyframe WITHOUT repeating PSM (sent out-of-order: seq 3 before seq 2!)
        pkt2_payload = pack_hdr + make_pes_video(hevc_vps_sps_pps)
        pkt3_payload = make_pes_video(hevc_idr_es)
        rec._handle_rtp_packet(
            struct.pack("!BBHII", 0x80, 96, 3, 7200, ssrc) + pkt3_payload
        )
        assert rec.is_ready_for_decode() is False  # waiting for seq 2 in reorder buffer
        rec._handle_rtp_packet(
            struct.pack("!BBHII", 0x80, 96, 2, 7200, ssrc) + pkt2_payload
        )
        assert rec.is_ready_for_decode() is True

        # Preroll must start on the PS Pack Header, inject the cached HEVC PSM, and include the IDR
        attached = rec.subscribe_stream()
        assert attached is not None
        preroll, q = attached
        joined = b"".join(preroll)
        assert joined.startswith(pack_hdr)
        assert hevc_psm in joined[:128]
        assert hevc_idr_es in joined

        # 3. Overflowing client queue must flush and resync cleanly on next keyframe (never slice P-frames)
        while not q.full():
            q.put_nowait(b"fill")
        p_only = pack_hdr + make_pes_video(hevc_p_es)
        rec._handle_rtp_packet(struct.pack("!BBHII", 0x80, 96, 4, 10800, ssrc) + p_only)
        # Queue was flushed and client is now waiting for the next keyframe; P-frame is skipped
        assert q.empty()
        rec._handle_rtp_packet(struct.pack("!BBHII", 0x80, 96, 5, 14400, ssrc) + p_only)
        assert q.empty()

        # Next clean HEVC keyframe resumes delivery starting on a full PS Pack + PSM + IDR
        kf2 = pack_hdr + make_pes_video(hevc_vps_sps_pps + hevc_idr_es)
        rec._handle_rtp_packet(struct.pack("!BBHII", 0x80, 96, 6, 18000, ssrc) + kf2)
        resumed = q.get_nowait()
        assert resumed is not None
        assert resumed.startswith(pack_hdr)
        assert hevc_psm in resumed[:128]
        assert hevc_idr_es in resumed
        rec.unsubscribe_stream(q)
    finally:
        rec.close()


def test_decoder_gray_frame_guard_and_ffmpeg_filters_corrupt_hevc_gray():
    import shutil
    import subprocess

    from omni_worker.gb28181 import RtpStreamReceiver
    from omni_worker.streams import _FfmpegStreamDecoder, is_decoder_gray_frame

    # Unit checks for gray concealment detection vs real/colored/dark/bright scenes
    assert (
        is_decoder_gray_frame(np.full((360, 640, 3), (130, 130, 130), np.uint8)) is True
    )
    assert (
        is_decoder_gray_frame(np.full((360, 640, 3), (128, 128, 128), np.uint8)) is True
    )
    # 75% flat mid-gray concealment + 25% motion residual ghosting
    ghost = np.full((360, 640, 3), (130, 130, 130), np.uint8)
    ghost[40:140, 100:260] = (40, 180, 220)
    assert is_decoder_gray_frame(ghost) is True
    # Normal dark, bright, and solid colored test frames must NOT be rejected
    assert is_decoder_gray_frame(np.zeros((360, 640, 3), np.uint8)) is False
    assert is_decoder_gray_frame(np.full((360, 640, 3), 255, np.uint8)) is False
    assert (
        is_decoder_gray_frame(np.full((360, 640, 3), (50, 180, 90), np.uint8)) is False
    )
    assert (
        is_decoder_gray_frame(np.full((360, 640, 3), (120, 70, 210), np.uint8)) is False
    )

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not installed in test environment")

    # End-to-end verification: generate an H.264-in-MPEG-PS stream with a corrupted 1st GOP
    # (or truncated HEVC) followed by a clean keyframe, and confirm _FfmpegStreamDecoder
    # skips all error-concealment gray frames and delivers only valid video frames.
    hevc_raw = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=25,drawbox=x=60:y=60:w=80:h=80:c=red:t=fill",
            "-t",
            "2.5",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-x265-params",
            "keyint=25:bframes=0:repeat-headers=1:log-level=error",
            "-f",
            "hevc",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    # Truncate the first HEVC IDR so FFmpeg emits ~25 consecutive gray RGB(130,130,130) frames
    # before recovering at the 2nd IDR.
    matches = list(re.finditer(rb"\x00\x00\x00?\x01", hevc_raw))
    corrupt_stream = bytearray()
    truncated_first = False
    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(hevc_raw)
        nal = hevc_raw[m.start() : end]
        nal_type = (hevc_raw[m.end()] >> 1) & 0x3F
        if nal_type in (19, 20, 21) and not truncated_first:
            truncated_first = True
            corrupt_stream.extend(nal[:20])
        else:
            corrupt_stream.extend(nal)
    assert truncated_first

    # Wrap in raw receiver queue (payload_type=None lets FFmpeg auto-detect raw HEVC)
    rec = RtpStreamReceiver("127.0.0.1", 0, transport="tcp")
    try:
        dec = _FfmpegStreamDecoder(rec, ffmpeg_bin)
        try:
            # Feed the corrupted-start + recovered-second-GOP stream into the decoder queue
            data = bytes(corrupt_stream)
            for off in range(0, len(data), 1400):
                dec._q.put(data[off : off + 1400])
            dec._q.put(None)

            got_frames = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    fr = dec.read(timeout=0.3)
                except OSError:
                    break
                if fr is not None:
                    assert not is_decoder_gray_frame(fr)
                    got_frames.append(fr)
                    break
            assert got_frames, (
                "decoder should recover and deliver a valid non-gray frame"
            )
            assert dec._gray_dropped >= 1, (
                "corrupt HEVC gray frames must have been filtered"
            )
        finally:
            dec.close()
    finally:
        rec.close()
