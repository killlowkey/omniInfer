"""Download open-source YOLO ONNX weights and verify sample media for OmniInfer."""

from __future__ import annotations

import os
import pathlib
import secrets
import shutil
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "python/omni-worker/weights"

DEFAULT_WEIGHTS = {
    "yolov8n.onnx": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.onnx",
    "yolo11s.onnx": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.onnx",
}


def download(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{secrets.token_hex(6)}.part"
    req = urllib.request.Request(url, headers={"User-Agent": "omniInfer/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, url in DEFAULT_WEIGHTS.items():
        target = WEIGHTS / name
        if target.is_file() and target.stat().st_size > 100_000:
            print(f"[ok] {name} already exists ({target.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"[download] {name} <- {url}")
        try:
            download(url, target)
            print(f"[ok] saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[error] failed to download {name}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
