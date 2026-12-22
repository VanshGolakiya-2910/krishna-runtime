"""Hardware probe: RAM, disk, GPU → suggested profile.

    uv run python -m devtools.hardware
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

_GPU_VENDORS = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}


def ram_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024**2, 1)
    return 0.0


def ollama_models_dir() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models"))


def disk_free_gb(path: Path | None = None) -> float:
    path = path or ollama_models_dir()
    while not path.exists():          # models dir may not exist before first pull
        path = path.parent
    return round(shutil.disk_usage(path).free / 1024**3, 1)


def gpus() -> list[dict]:
    """Discrete NVIDIA GPUs via nvidia-smi (with VRAM), else any DRM GPU by PCI vendor."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout
            found = []
            for line in out.strip().splitlines():
                name, mem = (p.strip() for p in line.split(","))
                found.append({"vendor": "nvidia", "name": name, "vram_gb": round(int(mem) / 1024, 1)})
            if found:
                return found
        except (subprocess.SubprocessError, ValueError):
            pass

    found = []
    for vendor_file in sorted(Path("/sys/class/drm").glob("card[0-9]/device/vendor")):
        vendor = _GPU_VENDORS.get(vendor_file.read_text().strip(), "unknown")
        found.append({"vendor": vendor, "name": vendor_file.parent.parent.name, "vram_gb": None})
    return found


def suggest_profile(ram: float, gpu_list: list[dict]) -> str:
    vram = max((g["vram_gb"] or 0) for g in gpu_list) if gpu_list else 0
    if vram >= 8:
        return "gpu-8gb"
    return "laptop-cpu"


def probe() -> dict:
    ram = ram_gb()
    gpu_list = gpus()
    return {
        "ram_gb": ram,
        "cpu_threads": os.cpu_count(),
        "gpus": gpu_list,
        "models_dir": str(ollama_models_dir()),
        "disk_free_gb": disk_free_gb(),
        "suggested_profile": suggest_profile(ram, gpu_list),
    }


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
