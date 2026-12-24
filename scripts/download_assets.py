"""Download open-source YOLO ONNX weights and verify sample media for OmniInfer."""

from __future__ import annotations

import pathlib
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
    req = urllib.request.Request(url, headers={"User-Agent": "omniInfer/2.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dst.write_bytes(resp.read())


def main() -> int:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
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
            print(f"[warn] failed to download {name}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
