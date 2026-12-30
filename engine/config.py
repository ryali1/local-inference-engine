import os
import platform
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Literal

import psutil
import tomli_w
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(os.getenv("INFERENCE_HOME", Path.home() / ".local-inference")).resolve()
GIB = 1024**3
HOST = "127.0.0.1"
PORT = int(os.getenv("INFERENCE_PORT", "1234"))
URL = f"http://{HOST}:{PORT}"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


Profile = Literal["balanced", "eco", "performance", "gaming", "low"]
# CPU %, threads, free VRAM, available RAM, slots, residents, idle seconds
PROFILES = {
    "balanced": (25, 8, 2.5, 20, 2, 2, 180),
    "eco": (12.5, 4, 4, 24, 1, 1, 30),
    "performance": (50, 16, 1.5, 12, 4, 2, 0),
    "gaming": (6.25, 2, 0, 28, 0, 0, 0),
}
PROFILES["low"] = PROFILES["eco"]
BUDGET_FIELDS = (
    "cpu_percent",
    "threads",
    "reserve_vram",
    "reserve_ram",
    "gpu_slots",
    "resident_models",
    "idle_seconds",
)


def preset(profile):
    defaults = dict(zip(BUDGET_FIELDS, PROFILES[profile], strict=True))
    defaults["threads"] = min(defaults["threads"], psutil.cpu_count(logical=False) or 4)
    defaults["reserve_ram"] = min(
        defaults["reserve_ram"], round(psutil.virtual_memory().total / GIB * 0.4, 1)
    )
    return defaults


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: Profile = "balanced"
    gpu_slots: int = Field(2, ge=0, le=8)
    resident_models: int = Field(2, ge=0, le=4)
    cpu_percent: float = Field(25, ge=1, le=100)
    background_delay_ms: int = Field(0, ge=0, le=60000)
    competing_gpu_percent: int = Field(40, ge=5, le=100)
    context: int = Field(8192, ge=512, le=131072)
    threads: int = Field(min(8, psutil.cpu_count(logical=False) or 4), ge=1, le=256)
    gpu_layers: int = Field(-1, ge=-1, le=999)
    reserve_vram: float = Field(2.5, ge=0, le=512)
    reserve_ram: float = Field(20, ge=0, le=4096)
    reserve_disk: float = Field(10, ge=1, le=4096)
    idle_seconds: int = Field(180, ge=0, le=86400)
    aliases: dict[str, str] = {
        "writer": "gemma",
        "fast": "qwen",
        "checker": "qwen",
        "reasoning": "inkling",
    }

    @model_validator(mode="before")
    @classmethod
    def apply_profile(cls, values):
        profile = values.get("profile", "balanced")
        if not isinstance(profile, str) or profile not in PROFILES:
            return values
        return {**preset(profile), **values}

    @property
    def idle(self):
        return self.idle_seconds

    @property
    def cpu_only(self):
        return (
            self.profile == "gaming"
            or self.gpu_layers == 0
            or not self.gpu_slots
            or not self.resident_models
        )

    @classmethod
    def read(cls):
        ROOT.mkdir(parents=True, exist_ok=True)
        f = ROOT / "config.toml"
        if not f.exists():
            return cls()
        data = tomllib.loads(f.read_text("utf8"))
        if "cpu_percent" not in data:
            for field, old in {
                "threads": 12,
                "idle_seconds": 300,
                "reserve_vram": 1.5,
                "reserve_ram": 12,
            }.items():
                if data.get(field) == old:
                    data.pop(field)
        return cls(**data)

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
    if hw["backend"] == "metal" and not cfg.cpu_only:
        return "Metal" if size + overhead <= spare else "Low RAM"
    budget = 0
    if hw["gpu"] and not cfg.cpu_only:
        budget = max(0, hw["gpu"]["free"] - cfg.reserve_vram - overhead)
    if size <= budget:
        return "GPU"
    if size - budget + overhead > spare:
        return "Low RAM"
    return "Hybrid" if budget else "CPU"
