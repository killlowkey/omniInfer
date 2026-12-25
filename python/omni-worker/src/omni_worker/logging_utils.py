from __future__ import annotations

import json
import logging
import os
import re
import secrets
import sys
import traceback
from collections import deque
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock
from typing import Any

DEFAULT_RING_CAPACITY = 2000
DEFAULT_MAX_FILE_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_FILES = 5
MAX_FIELD_LEN = 2048
TRUNCATE_PREFIX_LEN = 512

request_id_var: ContextVar[str | None] = ContextVar("omni_request_id", default=None)
stream_id_var: ContextVar[str | None] = ContextVar("omni_stream_id", default=None)

_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+([^\s\"',}\])]+)")
_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@\"']+)@")
_KV_SECRET_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(password|passwd|secret|token|api_key|apikey)=([^\s&,\"';)}\]]+)"
)
_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "authorization",
        "x-api-key",
        "digest",
        "key",
        "admin_key",
        "worker_token",
        "credential",
    }
)
_HEAVY_MEDIA_KEYS = frozenset({"image", "annotated_image", "frame", "raw_image"})

_LEVEL_MAP: dict[str, tuple[str, int]] = {
    "TRACE": ("DEBUG", logging.DEBUG),
    "DEBUG": ("DEBUG", logging.DEBUG),
    "INFO": ("INFO", logging.INFO),
    "WARN": ("WARN", logging.WARNING),
    "WARNING": ("WARN", logging.WARNING),
    "ERROR": ("ERROR", logging.ERROR),
    "CRITICAL": ("ERROR", logging.CRITICAL),
    "FATAL": ("ERROR", logging.CRITICAL),
}


def sanitize_request_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if _SAFE_REQ_ID_RE.match(cleaned):
        return cleaned
    return None


def new_request_id() -> str:
    return f"req-{secrets.token_hex(8)}"


def current_request_id() -> str | None:
    val = request_id_var.get()
    return val if val else None


def normalize_level(raw: str) -> tuple[str, int]:
    key = (raw or "").strip().upper()
    if key not in _LEVEL_MAP:
        raise ValueError(
            f"invalid log level '{raw}'; expected one of DEBUG, INFO, WARN, ERROR"
        )
    return _LEVEL_MAP[key]


def level_rank(level: str) -> int:
    key = (level or "INFO").strip().upper()
    if key == "TRACE":
        return 0
    if key == "DEBUG":
        return 1
    if key in ("WARN", "WARNING"):
        return 3
    if key in ("ERROR", "CRITICAL", "FATAL"):
        return 4
    return 2


def format_iso8601_utc(ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts_ms % 1000:03d}Z"


def redact_text(text: str) -> str:
    def _mask_url_cred(m: re.Match[str]) -> str:
        prefix, userinfo = m.group(1), m.group(2)
        if ":" in userinfo:
            user = userinfo.split(":", 1)[0]
            return f"{prefix}{user}:[REDACTED]@"
        return f"{prefix}[REDACTED]@"

    out = _BEARER_RE.sub(r"\1 [REDACTED]", text)
    out = _URL_CRED_RE.sub(_mask_url_cred, out)
    out = _KV_SECRET_RE.sub(r"\1=[REDACTED]", out)
    if len(out) > MAX_FIELD_LEN:
        return f"{out[:TRUNCATE_PREFIX_LEN]}...[truncated {len(out)} chars]"
    return out


def _redact_field(key: str, value: Any) -> Any:
    low = key.lower()
    if low in _SENSITIVE_KEYS or low.endswith(
        ("_password", "_secret", "_token", "_api_key")
    ):
        return "[REDACTED]"
    if low in _HEAVY_MEDIA_KEYS and isinstance(value, str) and len(value) > 64:
        return f"[media {len(value)} bytes]"
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_text(str(value))


def format_entry_line(entry: dict[str, Any], log_format: str) -> str:
    if log_format == "json":
        return json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    rid = entry.get("request_id")
    rid_part = f" [{rid}]" if rid else ""
    line = (
        f"{entry['ts']} {entry['level']:<5} ({entry['service']}){rid_part} "
        f"{entry['target']}: {entry['message']}"
    )
    fields = entry.get("fields")
    if isinstance(fields, dict) and fields:
        extras = []
        for k, v in fields.items():
            if isinstance(v, str) and (" " in v or not v):
                extras.append(f"{k}={json.dumps(v, ensure_ascii=False)}")
            else:
                extras.append(f"{k}={v}")
        line += " " + " ".join(extras)
    return line


class WorkerLogHub:
    def __init__(
        self,
        *,
        service: str,
        level_name: str = "INFO",
        log_format: str = "text",
        log_file: Path | None = None,
        capacity: int = DEFAULT_RING_CAPACITY,
    ) -> None:
        self.service = service
        self.level_name = level_name
        self.log_format = log_format
        self.log_file = log_file
        self._entries: deque[dict[str, Any]] = deque(maxlen=max(16, capacity))
        self._seq = 0
        self._lock = Lock()

    def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            entry["seq"] = self._seq
            self._entries.append(entry)
            return entry

    def query(
        self,
        *,
        level: str | None = None,
        target: str | None = None,
        request_id: str | None = None,
        q: str | None = None,
        since: int | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        min_rank = level_rank(level) if level and level.strip() else None
        target_low = target.strip().lower() if target and target.strip() else None
        rid = request_id.strip() if request_id and request_id.strip() else None
        q_low = q.strip().lower() if q and q.strip() else None
        cap = max(1, min(limit, 1000))

        with self._lock:
            snapshot = list(self._entries)

        out: list[dict[str, Any]] = []
        for entry in reversed(snapshot):
            if min_rank is not None and level_rank(entry["level"]) < min_rank:
                continue
            if since is not None and int(entry.get("ts_ms", 0)) < since:
                continue
            if rid is not None and entry.get("request_id") != rid:
                continue
            if target_low is not None and target_low not in entry["target"].lower():
                continue
            if q_low is not None:
                in_msg = q_low in entry["message"].lower()
                in_tgt = q_low in entry["target"].lower()
                in_rid = q_low in str(entry.get("request_id") or "").lower()
                in_fields = bool(entry.get("fields")) and (
                    q_low in json.dumps(entry["fields"], ensure_ascii=False).lower()
                )
                if not (in_msg or in_tgt or in_rid or in_fields):
                    continue
            out.append(entry)
            if len(out) >= cap:
                break
        return out

    def set_level(self, raw: str) -> str:
        norm, py_level = normalize_level(raw)
        with self._lock:
            self.level_name = norm
        root = logging.getLogger()
        root.setLevel(py_level)
        for name in ("omni_worker", "uvicorn", "uvicorn.error"):
            logging.getLogger(name).setLevel(py_level)
        for handler in root.handlers:
            if isinstance(handler, _OmniWorkerHandler):
                handler.setLevel(py_level)
        return norm

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "service": self.service,
                "level": self.level_name,
                "format": self.log_format,
                "file": str(self.log_file) if self.log_file else None,
                "buffer_size": len(self._entries),
            }


class _OmniWorkerHandler(logging.Handler):
    def __init__(
        self,
        hub: WorkerLogHub,
        *,
        file_handler: RotatingFileHandler | None = None,
        write_stdout: bool = True,
    ) -> None:
        super().__init__()
        self.hub = hub
        self.file_handler = file_handler
        self.write_stdout = write_stdout
        self._io_lock = Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            ts_ms = int(record.created * 1000)
            level = (
                "WARN"
                if record.levelname == "WARNING"
                else ("ERROR" if record.levelno >= logging.ERROR else record.levelname)
            )
            msg = redact_text(record.getMessage())
            fields: dict[str, Any] = {}
            extra_fields = getattr(record, "omni_fields", None)
            if isinstance(extra_fields, dict):
                for k, v in extra_fields.items():
                    fields[str(k)] = _redact_field(str(k), v)

            rid = getattr(record, "request_id", None) or current_request_id()
            sid = getattr(record, "stream_id", None) or stream_id_var.get()
            if sid and "stream_id" not in fields:
                fields["stream_id"] = sid

            if record.exc_info and record.exc_info[0] is not None:
                tb = "".join(traceback.format_exception(*record.exc_info)).strip()
                fields["exception"] = redact_text(tb)

            entry: dict[str, Any] = {
                "seq": 0,
                "ts_ms": ts_ms,
                "ts": format_iso8601_utc(ts_ms),
                "level": level,
                "service": self.hub.service,
                "target": record.name,
                "message": msg,
            }
            if rid:
                entry["request_id"] = rid
            if fields:
                entry["fields"] = fields

            recorded = self.hub.record(entry)
            line = format_entry_line(recorded, self.hub.log_format)

            with self._io_lock:
                if self.write_stdout:
                    stream = sys.stdout
                    stream.write(line + "\n")
                    stream.flush()
                if self.file_handler is not None:
                    file_rec = logging.LogRecord(
                        name=record.name,
                        level=record.levelno,
                        pathname=record.pathname,
                        lineno=record.lineno,
                        msg=line,
                        args=(),
                        exc_info=None,
                    )
                    self.file_handler.emit(file_rec)
        except Exception:  # noqa: BLE001 - logging must never crash worker
            self.handleError(record)

    def close(self) -> None:
        if self.file_handler is not None:
            self.file_handler.close()
        super().close()


_HUB: WorkerLogHub | None = None
_SETUP_LOCK = Lock()


def get_log_hub() -> WorkerLogHub:
    if _HUB is None:
        return setup_logging()
    return _HUB


def setup_logging(
    *,
    force: bool = False,
    log_dir: str | Path | None = None,
    level: str | None = None,
    log_format: str | None = None,
    write_stdout: bool = True,
) -> WorkerLogHub:
    global _HUB
    with _SETUP_LOCK:
        if _HUB is not None and not force:
            return _HUB

        worker_id = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            os.getenv("OMNI_WORKER_ID", "local").strip() or "local",
        )
        raw_level = level or os.getenv("OMNI_LOG_LEVEL", "INFO")
        try:
            norm_level, py_level = normalize_level(raw_level)
        except ValueError:
            norm_level, py_level = ("INFO", logging.INFO)

        fmt = (log_format or os.getenv("OMNI_LOG_FORMAT", "text")).strip().lower()
        if fmt not in ("text", "json"):
            fmt = "text"

        raw_file = os.getenv("OMNI_LOG_FILE", "").strip()
        resolved_dir = (
            str(log_dir).strip()
            if log_dir is not None
            else os.getenv("OMNI_LOG_DIR", "").strip()
        )
        log_file: Path | None = None
        if raw_file and log_dir is None:
            log_file = Path(raw_file)
        elif resolved_dir:
            log_file = Path(resolved_dir) / f"omni-worker-{worker_id}.log"

        max_bytes = max(
            4096,
            int(
                os.getenv("OMNI_LOG_MAX_BYTES", str(DEFAULT_MAX_FILE_BYTES))
                or DEFAULT_MAX_FILE_BYTES
            ),
        )
        max_files = max(
            1,
            int(
                os.getenv("OMNI_LOG_MAX_FILES", str(DEFAULT_MAX_FILES))
                or DEFAULT_MAX_FILES
            ),
        )

        file_handler: RotatingFileHandler | None = None
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                str(log_file),
                maxBytes=max_bytes,
                backupCount=max_files,
                encoding="utf-8",
            )
            file_handler.setFormatter(logging.Formatter("%(message)s"))

        hub = WorkerLogHub(
            service=f"worker:{worker_id}",
            level_name=norm_level,
            log_format=fmt,
            log_file=log_file,
        )
        handler = _OmniWorkerHandler(
            hub,
            file_handler=file_handler,
            write_stdout=write_stdout,
        )
        handler.setLevel(py_level)

        root = logging.getLogger()
        for existing in list(root.handlers):
            if isinstance(existing, _OmniWorkerHandler):
                root.removeHandler(existing)
                existing.close()
        if not any(isinstance(h, _OmniWorkerHandler) for h in root.handlers):
            root.handlers = [handler]
        root.setLevel(py_level)

        for noisy in ("httpx", "httpcore", "multipart"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        for uv_name in ("uvicorn", "uvicorn.error"):
            uv_logger = logging.getLogger(uv_name)
            uv_logger.handlers = []
            uv_logger.propagate = True
            uv_logger.setLevel(py_level)
        logging.getLogger("uvicorn.access").disabled = True

        _HUB = hub
        return hub
