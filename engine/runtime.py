import os
import platform
import shutil
import tarfile
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import download
from .config import GIB, ROOT

LLAMA = "b13808"
WHISPER = "b5907"
RELEASES = {
    "Windows-cuda": [
        (
            "llama-b13808-bin-win-cuda-12.4-x64.zip",
            393075598,
            "395064abd5c34b60fa59152d5dd48e434efb965ddf360474f1969df6cbc83f9a",
        ),
        (
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            391443627,
            "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
        ),
    ],
    "Windows-cpu": [
        (
            "llama-b13808-bin-win-cpu-x64.zip",
            27822331,
            "65df36799cc76530435caafa40027d8ab3b4a4d165e29102c09846734619701a",
        )
    ],
    "Darwin-metal": [
        (
            "llama-b13808-bin-macos-arm64.tar.gz",
            17972113,
            "e2c3e96593d392cb60bea0dc953b2e5a6efe00d16dae13a80771da6aee1c81ae",
        )
    ],
    "Linux-cpu": [
        (
            "llama-b13808-bin-ubuntu-x64.tar.gz",
            24880887,
            "707589aee55524f22241837cf08284d08349dd9223d7adcba17d646b6fb23a19",
        )
    ],
    "Linux-cuda": [
        (
            "llama-b13808-bin-ubuntu-cuda-12.8-x64.tar.gz",
            244922507,
            "e341b09fdb131cc77270fc8a49d6f1d3c211702bafe801fe18f2e3244d88082d",
        ),
        (
            "cudart-llama-b13808-bin-ubuntu-cuda-12.8-x64.tar.gz",
            594379618,
            "64a228dc5b2701b0bd5ddfd2cd798cb6af903ba577ae60df7f92aefb691f8354",
        ),
    ],
    "Windows-whisper": [
        (
            "whisper-bin-x64.zip",
            9168428,
            "ecca07b277d943e9b9f4712856a144b857271a6b333104e511e1988e80db582b",
        )
    ],
    "Linux-whisper": [
        (
            "whisper-bin-ubuntu-x64.tar.gz",
            10413708,
            "a6199027fe5b4239c84171d2bca4c0ff44ec86a515494d5a39b237b212d429bd",
        )
    ],
}


def binary(hw, cfg, speech=False, install=False, progress=lambda *a: None):
    app = "whisper-cli" if speech else "llama-server"
    override = os.getenv("INFERENCE_WHISPER" if speech else "INFERENCE_LLAMA")
    if override:
        return Path(override).resolve(strict=True)
    tag = WHISPER if speech else LLAMA
    project = "whisper.cpp" if speech else "llama.cpp"
    backend = hw["backend"]
    if cfg.gpu_layers == 0 and backend == "cuda":
        backend = "cpu"
    target = platform.system() + "-" + ("whisper" if speech else backend)
    folder = ROOT / "runtimes" / tag / target
    exe = app + (".exe" if os.name == "nt" else "")
    found = next(folder.rglob(exe), None)
    if found:
        return found
    if target not in RELEASES or (
        platform.system() != "Darwin" and platform.machine().lower() not in ("x86_64", "amd64")
    ):
        if local := shutil.which(app):
            return Path(local)
        raise ValueError(f"Install {app} and add it to PATH on this platform")
    if not install:
        raise ValueError(f"Install runtime with inference setup{' --speech' if speech else ''}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        dest = Path(tmp) / "bin"
        for name, size, sha in RELEASES[target]:
            archive = ROOT / name
            download(
                f"https://github.com/ggml-org/{project}/releases/download/{tag}/{name}",
                archive,
                size,
                sha,
                cfg,
                progress,
                extra=size * 3,
            )
            try:
                if name.endswith(".zip"):
                    with zipfile.ZipFile(archive) as z:
                        if (
                            sum(x.file_size for x in z.infolist()) + cfg.reserve_disk * GIB
                            > shutil.disk_usage(ROOT).free
                        ):
                            raise ValueError("Insufficient space for runtime")
                        z.extractall(dest)
                else:
                    with tarfile.open(archive) as t:
                        t.extractall(dest, filter="data")
            finally:
                archive.unlink()
        if not next(dest.rglob(exe), None):
            raise ValueError(f"Release missing {app}")
        dest.rename(folder)
    return next(folder.rglob(exe))
