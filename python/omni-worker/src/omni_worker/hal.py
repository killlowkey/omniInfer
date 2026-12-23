import platform
import subprocess
from typing import Any

import psutil


def cpu() -> list[dict[str, Any]]:
    return [
        {
            "kind": "cpu",
            "name": platform.processor() or platform.machine() or "CPU",
            "free_mb": psutil.virtual_memory().available // 2**20,
        }
    ]


def nvidia() -> list[dict[str, Any]]:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return [
            {"kind": "cuda", "name": name, "free_mb": int(free)}
            for line in output.splitlines()
            for name, free in [line.rsplit(",", 1)]
        ]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


detectors = [cpu, nvidia]


def devices() -> list[dict[str, Any]]:
    return [device for detect in detectors for device in detect()]
