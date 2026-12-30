"""Optional Fermion backend. Keep its packages and weight format separate from GGUF."""

import os
import shutil

from .config import HOST, ROOT


def executable():
    installed = ROOT / "fermion-path.txt"
    return (
        os.getenv("INFERENCE_FERMION")
        or shutil.which("fermion")
        or (installed.read_text("utf8").strip() if installed.is_file() else None)
    )


def command(cfg, path, p, env, hw, token, slots):
    exe = executable()
    if not exe:
        raise ValueError("Install fermion-research[cuda] with uv tool install or set INFERENCE_FERMION")
    if hw["backend"] == "cpu" or cfg.cpu_only:
        raise ValueError("Neutrino-2 needs NVIDIA or Apple Silicon")
    if hw["gpu"] and hw["gpu"]["free"] < cfg.reserve_vram + 5.3:
        raise ValueError("Free more VRAM before loading Neutrino-2")
    env["FERMION_MODEL_DIR"] = str(path.parent)
    return [
        exe,
        "serve",
        "neutrino-2",
        "--host",
        HOST,
        "--port",
        str(p),
        "--api-key",
        token,
        "--no-spec",
        "--effort",
        "none",
        "--ctx",
        str(cfg.context),
        "--parallel",
        str(slots),
        "--kv",
        "compact",
    ]
