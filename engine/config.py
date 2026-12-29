import os
import platform
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Literal

import psutil
import tomli_w
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(os.getenv("INFERENCE_HOME", Path.home() / ".local-inference")).resolve()
GIB = 1024**3
HOST = "127.0.0.1"
PORT = int(os.getenv("INFERENCE_PORT", "1234"))
URL = f"http://{HOST}:{PORT}"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: Literal["balanced", "performance", "low"] = "balanced"
    context: int = Field(8192, ge=512, le=131072)
    threads: int = Field(min(12, psutil.cpu_count(logical=False) or 4), ge=1, le=256)
    gpu_layers: int = Field(-1, ge=-1, le=999)
    reserve_vram: float = Field(1.5, ge=0, le=512)
    reserve_ram: float = Field(12, ge=0, le=4096)
    reserve_disk: float = Field(10, ge=1, le=4096)
    idle_seconds: int = Field(300, ge=0, le=86400)
    aliases: dict[str, str] = {
        "writer": "gemma",
        "fast": "qwen",
        "checker": "qwen",
        "reasoning": "inkling",
    }

    # Arbitrary executables can only be selected through the local environment.
    @property
    def idle(self):
        return {"performance": 0, "low": 30}.get(self.profile, self.idle_seconds)

    @classmethod
    def read(cls):
        ROOT.mkdir(parents=True, exist_ok=True)
        f = ROOT / "config.toml"
        return cls(**tomllib.loads(f.read_text("utf8"))) if f.exists() else cls()

    def save(self):
        tmp = ROOT / "config.tmp"
        tmp.write_bytes(tomli_w.dumps(self.model_dump()).encode())
        tmp.replace(ROOT / "config.toml")


def hardware():
    mem = psutil.virtual_memory()
    disk = shutil.disk_usage(ROOT)
    gpu = None
    backend = "cpu"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        backend = "metal"
    try:
        row = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
            creationflags=HIDDEN,
        )
        name, total, free, usage, temp = row.strip().split(", ")
        gpu = {
            "name": name,
            "total": int(total) / 1024,
            "free": int(free) / 1024,
            "usage": usage,
            "temp": temp,
        }
        backend = "cuda"
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {
        "backend": backend,
        "gpu": gpu,
        "ram": mem.total / GIB,
        "available": mem.available / GIB,
        "disk": disk.free / GIB,
        "cores": psutil.cpu_count(logical=False),
        "system": platform.system(),
        "cpu": psutil.cpu_percent(),
    }


def placement(size, hw, cfg):
    # Conservative initial weight budget. llama.cpp fits layers to actual KV and graph costs.
    spare = max(0, hw["available"] - cfg.reserve_ram)
    overhead = 0.75 + cfg.context / 8192 * 0.75
    if hw["backend"] == "metal" and cfg.gpu_layers != 0:
        return "Metal" if size + overhead <= spare else "Low RAM"
    budget = 0
    if hw["gpu"] and cfg.gpu_layers != 0:
        budget = max(
            0, hw["gpu"]["free"] - cfg.reserve_vram - (1 if cfg.profile == "low" else 0) - overhead
        )
    if size <= budget:
        return "GPU"
    if size - budget + overhead > spare:
        return "Low RAM"
    return "Hybrid" if budget else "CPU"
