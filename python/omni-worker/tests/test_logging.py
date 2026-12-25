from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi.testclient import TestClient

from omni_worker import app as worker_app
from omni_worker import logging_utils

AUTH_HEADERS = {"Authorization": "Bearer local-worker"}


def test_redaction_and_formatting():
    assert (
        logging_utils.redact_text("Authorization: Bearer secret-token-99 failed")
        == "Authorization: Bearer [REDACTED] failed"
    )
    assert (
        logging_utils.redact_text("rtsp://admin:pass123@10.0.0.5:554/live")
        == "rtsp://admin:[REDACTED]@10.0.0.5:554/live"
    )
    assert (
        logging_utils.redact_text("error password=topsecret&token=xyz")
        == "error password=[REDACTED]&token=[REDACTED]"
    )
    huge = "B" * 3000
    trimmed = logging_utils.redact_text(huge)
    assert "[truncated 3000 chars]" in trimmed
    assert len(trimmed) < 700


def test_file_logging_and_context_vars(tmp_path: Path):
    hub = logging_utils.setup_logging(
        force=True,
        log_dir=tmp_path,
        level="INFO",
        log_format="json",
        write_stdout=False,
    )
    tok_r = logging_utils.request_id_var.set("req-py-123")
    tok_s = logging_utils.stream_id_var.set("cam-01")
    try:
        logging.getLogger("omni_worker.test").warning(
            "connect rtsp://user:secret@192.168.1.2/h264 failed",
            extra={"omni_fields": {"password": "raw", "attempt": 2}},
        )
    finally:
        logging_utils.stream_id_var.reset(tok_s)
        logging_utils.request_id_var.reset(tok_r)

    entries = hub.query(request_id="req-py-123", level="warn")
    assert len(entries) == 1
    entry = entries[0]
    assert entry["request_id"] == "req-py-123"
    assert entry["fields"]["stream_id"] == "cam-01"
    assert entry["fields"]["password"] == "[REDACTED]"
    assert entry["fields"]["attempt"] == 2
    assert "user:[REDACTED]@192.168.1.2" in entry["message"]

    assert hub.log_file is not None and hub.log_file.is_file()
    lines = hub.log_file.read_text(encoding="utf-8").strip().splitlines()
    assert lines
    parsed = json.loads(lines[-1])
    assert parsed["request_id"] == "req-py-123"
    assert parsed["level"] == "WARN"


def test_worker_log_endpoints_and_request_id_propagation(tmp_path: Path):
    logging_utils.setup_logging(
        force=True,
        log_dir=tmp_path,
        level="INFO",
        log_format="text",
        write_stdout=False,
    )
    with TestClient(worker_app.app) as client:
        # 1. X-Request-Id echoed back on normal & unauthorized responses
        r_ok = client.get("/health", headers={"X-Request-Id": "req-health-1"})
        assert r_ok.status_code == 200
        assert r_ok.headers["x-request-id"] == "req-health-1"

        r_unauth = client.get("/logs", headers={"X-Request-Id": "req-denied-1"})
        assert r_unauth.status_code == 401
        assert r_unauth.headers["x-request-id"] == "req-denied-1"
        assert r_unauth.json()["request_id"] == "req-denied-1"

        # 2. Query /logs for the unauthorized warning correlated by request_id
        r_logs = client.get(
            "/logs",
            params={"request_id": "req-denied-1", "level": "warn"},
            headers=AUTH_HEADERS,
        )
        assert r_logs.status_code == 200
        data = r_logs.json()
        assert data["total"] >= 1
        assert any(e["request_id"] == "req-denied-1" for e in data["entries"])

        # 3. Dynamic level change + validation
        r_lvl = client.put(
            "/logs/level",
            json={"level": "DEBUG"},
            headers=AUTH_HEADERS,
        )
        assert r_lvl.status_code == 200
        assert r_lvl.json()["level"] == "DEBUG"

        r_bad = client.put(
            "/logs/level",
            json={"level": "NO_SUCH_LEVEL"},
            headers=AUTH_HEADERS,
        )
        assert r_bad.status_code == 400
