"""One active model at a time. The slot covers the entire response, including streaming."""

import asyncio
import os
import secrets
import socket
import time
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import HTTPException

from .config import GIB, HIDDEN, HOST, ROOT, hardware, placement
from .runtime import binary


class Scheduler:
    def __init__(self):
        self.busy = False
        self.waiting = []
        self.changed = asyncio.Condition()
        self.paused = False

    @asynccontextmanager
    async def slot(self, priority="normal"):
        async with self.changed:
            if len(self.waiting) >= 32:
                raise HTTPException(429, "Queue full")
            # A background job waiting 30 seconds outranks new interactive work.
            ticket = (
                time.monotonic() + {"interactive": 0, "normal": 10, "background": 30}[priority],
                object(),
            )
            self.waiting.append(ticket)
            try:
                async with asyncio.timeout(180):
                    await self.changed.wait_for(
                        lambda: (
                            self.paused
                            or (not self.busy and min(self.waiting, key=lambda x: x[0]) is ticket)
                        )
                    )
                if self.paused:
                    raise HTTPException(503, "Inference paused")
                self.busy = True
            except TimeoutError:
                raise HTTPException(503, "Queue timed out")
            finally:
                self.waiting.remove(ticket)
                self.changed.notify_all()
        try:
            yield
        finally:
            async with self.changed:
                self.busy = False
                self.changed.notify_all()


def port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


class Worker:
    def __init__(self, cfg, registry):
        from .zonos import Zonos

        self.voice = Zonos()
        self.cfg = cfg
        self.registry = registry
        self.queue = Scheduler()
        self.proc = None
        self.loaded = None
        self.loading = None
        self.last = time.monotonic()
        self.stats = {}
        self.client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(300, connect=2))

    def alive(self):
        return self.proc is not None and self.proc.returncode is None

    async def stop(self):
        if self.alive():
            with suppress(ProcessLookupError):
                self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), 5)
                except TimeoutError:
                    self.proc.kill()
                    await self.proc.wait()
        self.proc = None
        self.loaded = None

    async def reaper(self):
        while True:
            await asyncio.sleep(1)
            if not self.voice.lock.locked() and (
                self.queue.paused
                or (self.cfg.idle and time.monotonic() - self.voice.last > self.cfg.idle)
            ):
                await self.voice.stop()
            if (
                self.proc
                and not self.queue.busy
                and (
                    not self.alive()
                    or self.queue.paused
                    or (self.cfg.idle and time.monotonic() - self.last > self.cfg.idle)
                )
            ):
                # Hold the queue condition while terminating so a new job cannot race the reaper.
                async with self.queue.changed:
                    if not self.queue.busy:
                        await self.stop()

    async def load(self, name):
        key, spec, path = self.registry.resolve(name, self.cfg)
        if self.loaded == key and self.alive():
            return
        await self.stop()
        cfg = self.cfg
        hw = await asyncio.to_thread(hardware)
        fit = placement(spec[4] / GIB, hw, cfg)
        if fit == "Low RAM":
            raise ValueError("Not enough free memory after reserves")
        if spec[7] == "transcription":
            raise ValueError("Use the audio transcription endpoint")
        p = port()
        self.base = f"http://{HOST}:{p}"
        token = secrets.token_urlsafe()
        self.headers = {"Authorization": "Bearer " + token}
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "HF_"))}
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
        if key == "neutrino":
            from .fermion import command

            args = command(cfg, path, p, env, hw, token)
        else:
            exe = binary(hw, cfg)
            args = [
                str(exe),
                "-m",
                str(path),
                "--alias",
                key,
                "--host",
                HOST,
                "--port",
                str(p),
                "--api-key",
                token,
                "--no-webui",
                "--offline",
                "--no-context-shift",
                "--parallel",
                "1",
                "--threads",
                str(cfg.threads),
                "--ctx-size",
                str(cfg.context if spec[7] == "chat" else 512),
                "--log-disable",
            ]
            if spec[7] == "embedding":
                args += ["--embedding", "--pooling", "mean"]
            if key == "inkling":
                args += ["--reasoning-effort", "none"]
            projector = ROOT / "models" / (key + ".mmproj.gguf")
            if projector.exists():
                args += ["--mmproj", str(projector)]
            if fit == "CPU" or cfg.gpu_layers >= 0 or spec[7] == "embedding":
                args += [
                    "--gpu-layers",
                    str(0 if fit == "CPU" or spec[7] == "embedding" else cfg.gpu_layers),
                ]
            else:
                args += [
                    "--fit",
                    "on",
                    "--fit-target",
                    str(
                        int(
                            (
                                cfg.reserve_vram
                                + (cfg.profile == "low")
                                + (1.5 if fit == "Hybrid" else 0)
                            )
                            * 1024
                        )
                    ),
                ]
            env["LD_LIBRARY_PATH"] = str(exe.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        self.loading = key
        start = time.monotonic()
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *args,
                env=env,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                creationflags=HIDDEN,
            )
            while time.monotonic() - start < 150 and self.alive():
                try:
                    res = await self.client.get(
                        self.base + "/v1/models", headers=self.headers, timeout=1
                    )
                    if res.is_success:
                        self.loaded = key
                        self.stats = {
                            "load_seconds": round(time.monotonic() - start, 2),
                            "placement": fit,
                        }
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.2)
            raise HTTPException(
                503, f"Unable to load {key}. Check the runtime, available memory and context size."
            )
        except BaseException:
            await self.stop()
            raise
        finally:
            self.loading = None
            self.last = time.monotonic()

    @asynccontextmanager
    async def session(self, name, priority="normal"):
        async with self.queue.slot(priority):
            try:
                await self.load(name)
                yield
            finally:
                self.last = time.monotonic()

    async def request(self, body, endpoint):
        body["model"] = "neutrino-2" if self.loaded == "neutrino" else self.loaded
        req = self.client.build_request("POST", self.base + endpoint, json=body, headers=self.headers)
        try:
            response = await self.client.send(req, stream=True)
        except httpx.HTTPError:
            await self.stop()
            raise HTTPException(503, "Worker unavailable")
        if not response.is_success:
            await response.aclose()
            raise HTTPException(
                422 if response.status_code < 500 else 503,
                "Worker rejected request. Check context, modality and sampling options.",
            )
        return response
