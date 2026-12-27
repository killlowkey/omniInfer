import importlib.util
import platform
import shutil
import subprocess
import time
from pathlib import Path
from threading import Lock
from typing import Any

import psutil

DOMESTIC_ENGINE_META: dict[str, dict[str, str]] = {
    "ascend_cann": {"vendor": "华为昇腾", "sdk": "acl", "ext": ".om"},
    "mindspore": {"vendor": "华为昇思", "sdk": "mindspore_lite", "ext": ".mindir"},
    "paddle": {"vendor": "百度飞桨", "sdk": "paddle", "ext": ".pdmodel"},
    "rknn": {"vendor": "瑞芯微", "sdk": "rknnlite", "ext": ".rknn"},
    "sophgo": {"vendor": "算能 Sophgo", "sdk": "sophon", "ext": ".bmodel"},
    "cambricon": {"vendor": "寒武纪", "sdk": "magicmind", "ext": ".mm"},
    "horizon_bpu": {"vendor": "地平线", "sdk": "hobot_dnn", "ext": ".bin"},
    "musa": {"vendor": "摩尔线程", "sdk": "torch_musa", "ext": ".pt"},
    "metax": {"vendor": "沐曦", "sdk": "torch_maca", "ext": ".onnx"},
    "hygon_dcu": {"vendor": "海光 DCU", "sdk": "torch", "ext": ".onnx"},
    "tensorrt": {"vendor": "NVIDIA TensorRT", "sdk": "tensorrt", "ext": ".engine"},
    "openvino": {"vendor": "Intel OpenVINO", "sdk": "openvino", "ext": ".xml"},
    "pytorch": {"vendor": "PyTorch", "sdk": "torch", "ext": ".pt"},
}

ONNX_COMPAT_ENGINES: frozenset[str] = frozenset(DOMESTIC_ENGINE_META)

_CLI_PATH_CACHE: dict[str, str | None] = {}


def _which_cached(binary: str) -> str | None:
    if binary not in _CLI_PATH_CACHE:
        _CLI_PATH_CACHE[binary] = shutil.which(binary)
    return _CLI_PATH_CACHE[binary]


def _parse_mb(raw: str) -> int:
    try:
        return int(float(raw.strip()))
    except ValueError:
        return 0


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
    binary = _which_cached("nvidia-smi")
    if binary is None:
        return []
    try:
        output = subprocess.check_output(
            [
                binary,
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
            if len(parts) >= 2 and parts[0]:
                free_mb = _parse_mb(parts[1])
                total_mb = _parse_mb(parts[2]) if len(parts) >= 3 else free_mb
                out.append(
                    {
                        "kind": "cuda",
                        "name": parts[0],
                        "vendor": "NVIDIA",
                        "free_mb": free_mb,
                        "total_mb": total_mb,
                        "domestic": False,
                    }
                )
        return out
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def ascend() -> list[dict[str, Any]]:
    binary = _which_cached("npu-smi")
    if binary is None:
        return []
    try:
        output = subprocess.check_output(
            [binary, "info", "-l"],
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
    binary = _which_cached(cmd[0])
    if binary is None:
        return []
    try:
        subprocess.check_output(
            [binary, *cmd[1:]], text=True, stderr=subprocess.DEVNULL, timeout=2
        )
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
    for path in ("/sys/kernel/debug/rknpu", "/dev/rknpu", "/usr/lib/librknnrt.so"):
        try:
            if not Path(path).exists():
                continue
        except OSError:
            # Unprivileged workers may not be able to inspect debugfs.
            continue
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


_DEVICES_CACHE_LOCK = Lock()
_DEVICES_CACHE: tuple[float, list[dict[str, Any]]] | None = None
_DEVICES_CACHE_TTL_SEC = 15.0


def clear_devices_cache() -> None:
    global _DEVICES_CACHE
    with _DEVICES_CACHE_LOCK:
        _DEVICES_CACHE = None


def devices(*, force: bool = False) -> list[dict[str, Any]]:
    """Probes available compute devices with a short TTL cache to avoid spawning
    expensive GPU/NPU CLI tools (e.g. nvidia-smi) on every 5-second heartbeat."""
    global _DEVICES_CACHE
    now_ts = time.monotonic()
    if not force:
        with _DEVICES_CACHE_LOCK:
            if (
                _DEVICES_CACHE is not None
                and (now_ts - _DEVICES_CACHE[0]) < _DEVICES_CACHE_TTL_SEC
            ):
                return [dict(d) for d in _DEVICES_CACHE[1]]
    probed = [device for detect in detectors for device in detect()]
    with _DEVICES_CACHE_LOCK:
        _DEVICES_CACHE = (time.monotonic(), [dict(d) for d in probed])
    return probed


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def available_ort_providers() -> list[str]:
    if not _has_module("onnxruntime"):
        return []
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return []


def probe_engine_sdk(engine: str, ort_providers: list[str] | None = None) -> bool:
    providers = (
        available_ort_providers() if ort_providers is None else list(ort_providers)
    )
    probes: dict[str, bool] = {
        "onnx": bool(providers),
        "opencv_dnn": _has_module("cv2"),
        "ultralytics": _has_module("ultralytics"),
        "tensorrt": _has_module("tensorrt") or "TensorrtExecutionProvider" in providers,
        "openvino": _has_module("openvino") or "OpenVINOExecutionProvider" in providers,
        "pytorch": _has_module("torch"),
        "paddle": _has_module("paddle"),
        "ascend_cann": _has_module("acl")
        or _has_module("ais_bench")
        or "CANNExecutionProvider" in providers,
        "mindspore": _has_module("mindspore_lite") or _has_module("mindspore"),
        "rknn": _has_module("rknnlite") or _has_module("rknn"),
        "sophgo": _has_module("sophon"),
        "cambricon": _has_module("magicmind") or _has_module("torch_mlu"),
        "horizon_bpu": _has_module("hobot_dnn"),
        "musa": _has_module("torch_musa"),
        "metax": _has_module("torch_maca"),
        "hygon_dcu": _has_module("torch") and "MIGraphXExecutionProvider" in providers,
        "triton": True,
        "http": True,
        "plugin": True,
        "local_vision": bool(providers) and _has_module("cv2"),
    }
    if engine in probes:
        return probes[engine]
    meta = DOMESTIC_ENGINE_META.get(engine)
    return _has_module(meta["sdk"]) if meta else False


_CACHED_CAPS: dict[str, Any] | None = None


def runtime_capabilities() -> dict[str, Any]:
    global _CACHED_CAPS
    if _CACHED_CAPS is not None:
        return _CACHED_CAPS
    ort_providers = available_ort_providers()
    engine_names = (
        "onnx",
        "opencv_dnn",
        "ultralytics",
        "tensorrt",
        "openvino",
        "pytorch",
        "paddle",
        "ascend_cann",
        "mindspore",
        "rknn",
        "sophgo",
        "cambricon",
        "horizon_bpu",
        "musa",
        "metax",
        "hygon_dcu",
        "triton",
        "http",
        "plugin",
        "local_vision",
    )
    sdks = {name: probe_engine_sdk(name, ort_providers) for name in engine_names}
    _CACHED_CAPS = {
        "ort_providers": ort_providers,
        "engines": {
            k: (
                "native"
                if v
                else (
                    "onnx_compat"
                    if (ort_providers and k in ONNX_COMPAT_ENGINES)
                    else "unavailable"
                )
            )
            for k, v in sdks.items()
        },
        "native_engines": sorted(k for k, v in sdks.items() if v),
    }
    return _CACHED_CAPS
