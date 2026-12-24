import importlib.util
import platform
import subprocess
from pathlib import Path
from typing import Any

import psutil


def cpu() -> list[dict[str, Any]]:
    vm = psutil.virtual_memory()
    return [
        {
            "kind": "cpu",
            "name": platform.processor() or platform.machine() or "CPU",
            "vendor": "Generic",
            "free_mb": vm.available // 2**20,
            "total_mb": vm.total // 2**20,
            "domestic": False,
        }
    ]


def nvidia() -> list[dict[str, Any]]:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        out: list[dict[str, Any]] = []
        for line in output.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                out.append(
                    {
                        "kind": "cuda",
                        "name": parts[0],
                        "vendor": "NVIDIA",
                        "free_mb": int(parts[1]),
                        "total_mb": int(parts[2]) if len(parts) >= 3 else int(parts[1]),
                        "domestic": False,
                    }
                )
        return out
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def ascend() -> list[dict[str, Any]]:
    try:
        output = subprocess.check_output(
            ["npu-smi", "info", "-l"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        count = sum(1 for line in output.splitlines() if "NPU ID" in line)
        if count == 0 and "Ascend" in output:
            count = 1
        return [
            {
                "kind": "ascend",
                "name": f"Huawei Ascend NPU #{i}",
                "vendor": "华为昇腾",
                "free_mb": 16384,
                "total_mb": 32768,
                "domestic": True,
            }
            for i in range(count)
        ]
    except (OSError, subprocess.SubprocessError):
        return []


def _probe_domestic_cli(
    cmd: list[str], kind: str, name: str, vendor: str, mem_mb: int
) -> list[dict[str, Any]]:
    try:
        subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=2)
        return [
            {
                "kind": kind,
                "name": name,
                "vendor": vendor,
                "free_mb": mem_mb,
                "total_mb": mem_mb,
                "domestic": True,
            }
        ]
    except (OSError, subprocess.SubprocessError):
        return []


def rknn() -> list[dict[str, Any]]:
    if any(
        Path(p).exists()
        for p in ("/sys/kernel/debug/rknpu", "/dev/rknpu", "/usr/lib/librknnrt.so")
    ):
        return [
            {
                "kind": "rknn",
                "name": "Rockchip RKNN NPU",
                "vendor": "瑞芯微",
                "free_mb": 4096,
                "total_mb": 8192,
                "domestic": True,
            }
        ]
    return []


def cambricon() -> list[dict[str, Any]]:
    return _probe_domestic_cli(
        ["cnmon", "info"], "cambricon", "Cambricon MLU", "寒武纪", 16384
    )


def sophgo() -> list[dict[str, Any]]:
    return _probe_domestic_cli(
        ["bm-smi", "--op=show"], "sophgo", "Sophgo BM1684X TPU", "算能 Sophgo", 16384
    )


def hygon() -> list[dict[str, Any]]:
    return _probe_domestic_cli(["hy-smi"], "hygon", "Hygon DCU", "海光", 32768)


def musa() -> list[dict[str, Any]]:
    return _probe_domestic_cli(
        ["mthreads-gmi"], "musa", "Moore Threads MUSA GPU", "摩尔线程", 16384
    )


def metax() -> list[dict[str, Any]]:
    return _probe_domestic_cli(["mx-smi"], "metax", "MetaX MACA GPU", "沐曦", 32768)


def kunlun() -> list[dict[str, Any]]:
    return _probe_domestic_cli(
        ["xpu_smi"], "kunlun", "KunlunXin XPU", "百度昆仑芯", 16384
    )


def bpu() -> list[dict[str, Any]]:
    return _probe_domestic_cli(["hrut_somstatus"], "bpu", "Horizon BPU", "地平线", 4096)


detectors = [
    cpu,
    nvidia,
    ascend,
    rknn,
    cambricon,
    sophgo,
    hygon,
    musa,
    metax,
    kunlun,
    bpu,
]


def devices() -> list[dict[str, Any]]:
    return [device for detect in detectors for device in detect()]


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


_CACHED_CAPS: dict[str, Any] | None = None


def runtime_capabilities() -> dict[str, Any]:
    global _CACHED_CAPS
    if _CACHED_CAPS is not None:
        return _CACHED_CAPS
    ort_providers: list[str] = []
    if _has_module("onnxruntime"):
        try:
            import onnxruntime as ort

            ort_providers = list(ort.get_available_providers())
        except Exception:  # noqa: BLE001
            ort_providers = []

    sdks = {
        "onnx": bool(ort_providers),
        "opencv_dnn": _has_module("cv2"),
        "ultralytics": _has_module("ultralytics"),
        "tensorrt": _has_module("tensorrt")
        or "TensorrtExecutionProvider" in ort_providers,
        "openvino": _has_module("openvino")
        or "OpenVINOExecutionProvider" in ort_providers,
        "pytorch": _has_module("torch"),
        "paddle": _has_module("paddle"),
        "ascend_cann": _has_module("acl")
        or _has_module("ais_bench")
        or "CANNExecutionProvider" in ort_providers,
        "mindspore": _has_module("mindspore_lite") or _has_module("mindspore"),
        "rknn": _has_module("rknnlite") or _has_module("rknn"),
        "sophgo": _has_module("sophon"),
        "cambricon": _has_module("magicmind") or _has_module("torch_mlu"),
        "horizon_bpu": _has_module("hobot_dnn"),
        "musa": _has_module("torch_musa"),
        "metax": _has_module("torch_maca"),
        "hygon_dcu": _has_module("torch")
        and "MIGraphXExecutionProvider" in ort_providers,
        "triton": True,
        "http": True,
        "plugin": True,
        "local_vision": bool(ort_providers) and _has_module("cv2"),
    }
    _CACHED_CAPS = {
        "ort_providers": ort_providers,
        "engines": {
            k: ("native" if v else ("onnx_compat" if ort_providers else "unavailable"))
            for k, v in sdks.items()
        },
        "native_engines": sorted(k for k, v in sdks.items() if v),
    }
    return _CACHED_CAPS
