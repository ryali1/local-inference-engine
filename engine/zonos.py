"""Optional ZONOS3 Mini sidecar, configured only through the local CLI."""

import asyncio
import json
import os
import time
from contextlib import suppress
from pathlib import Path

import httpx

from .catalog import digest, download
from .config import HOST, ROOT, Settings
from .worker import port

REVISION = "8843977b1f3340c2bd8d7082692809ad5189e33c"
FILES = [
    (
        "backbone-ptq.gguf",
        663150624,
        "66fceb6d73a8c30bde80249e4112bb308380ab7f3384fa11c8e4048115e4ceec",
    ),
    ("zac-keep2.gguf", 452325440, "834e5b70b88294afc3c702a478487e0664dcc6b574c16fc6167d72444aabeafd"),
]


def install(executable: Path, voices: Path):
    cfg = Settings.read()
    exe = executable.resolve(strict=True)
    if exe.name not in {"zonos3-server.exe", "zonos3-server"} or not voices.is_dir():
        raise ValueError("Specify zonos3-server and the bundled default_voices folder")
    folder = ROOT / "zonos"
    for name, size, sha in FILES:
        path = folder / name
        if path.is_file():
            if digest(path) != sha:
                raise ValueError("Invalid Zonos weights")
            continue
        download(
            f"https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/{REVISION}/gguf/{name}",
            path,
            size,
            sha,
            cfg,
        )
    (folder / "server.json").write_text(json.dumps([str(exe), str(voices.resolve())]), "utf8")


class Zonos:
    def __init__(self, budget):
        self.budget = budget
        self.proc = None
        self.lock = asyncio.Lock()
        self.last = 0

    async def stop(self):
        if self.proc and self.proc.returncode is None:
            with suppress(ProcessLookupError):
                self.proc.kill()
                await self.proc.wait()
        self.proc = None

    async def start(self, client):
        config = ROOT / "zonos" / "server.json"
        if os.getenv("INFERENCE_ZONOS_PORT") or not config.exists():
            return int(os.getenv("INFERENCE_ZONOS_PORT", "1919"))
        if self.proc and self.proc.returncode is None:
            return self.port
        exe, voices = json.loads(config.read_text("utf8"))
        self.port = port()
        self.proc = await self.budget.spawn(
            exe,
            str(config.parent / FILES[0][0]),
            "--host",
            HOST,
            "--port",
            str(self.port),
            "--tts-default-voices-dir",
            voices,
            "--cpu",
            "--zac-cpu",
            "--zac-threads",
            "2",
            "--batch",
            "1",
            cwd=config.parent,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            for _ in range(200):
                if self.proc.returncode is not None:
                    break
                try:
                    r = await client.get(f"http://{HOST}:{self.port}/v1/models", timeout=1)
                    if r.is_success:
                        return self.port
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.2)
            raise ValueError("ZONOS3 failed to start")
        except BaseException:
            await self.stop()
            raise

    async def stream(self, client, payload):
        async with self.lock:
            try:
                p = await self.start(client)
                async with client.stream(
                    "POST", f"http://{HOST}:{p}/v1/audio/speech", json=payload
                ) as response:
                    response.raise_for_status()
                    async for chunk in response.aiter_bytes():
                        yield chunk
            finally:
                self.last = time.monotonic()
