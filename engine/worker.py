"""One private runtime per resident model. The pool owns admission and lifetime."""

import asyncio
import os
import secrets
import socket
import time
from contextlib import suppress

import httpx
from fastapi import HTTPException

from .config import HOST, ROOT, Settings
from .runtime import binary


def port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


class Worker:
    def __init__(self, pool, key, slots, threads, fit, estimate):
        self.cfg = pool.cfg
        self.registry = pool.registry
        self.budget = pool.budget
        self.client = pool.client
        self.key = key
        self.slots = slots
        self.threads = threads
        self.fit = fit
        self.estimate = estimate
        self.proc = None
        self.loaded = None
        self.loading = key
        self.last = time.monotonic()
        self.stats = {}
        self.active = 0
        self.retiring = False
        self.starting = True

    def alive(self):
        return self.proc is not None and self.proc.returncode is None

    async def stop(self):
        children = self.budget.tree(self.proc.pid) if self.proc else []
        if self.alive():
            with suppress(ProcessLookupError):
                self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), 5)
                except TimeoutError:
                    self.proc.kill()
                    await self.proc.wait()
        await self.budget.reap(children)
        self.proc = None
        self.loaded = None

    async def load(self, hw):
        key, spec, path = self.registry.resolve(self.key, self.cfg)
        cfg = self.cfg
        fit = self.fit
        if spec[7] == "transcription":
            raise ValueError("Use the audio transcription endpoint")
        p = port()
        self.base = f"http://{HOST}:{p}"
        token = secrets.token_urlsafe()
        self.headers = {"Authorization": "Bearer " + token}
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "HF_"))}
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
        env.update(
            OMP_NUM_THREADS=str(self.threads),
            MKL_NUM_THREADS=str(self.threads),
            OPENBLAS_NUM_THREADS=str(self.threads),
        )
        if key == "neutrino":
            from .fermion import command

            args = command(cfg, path, p, env, hw, token, self.slots)
        else:
            if fit == "CPU":
                env["CUDA_VISIBLE_DEVICES"] = "-1"
            try:
                exe = binary(hw, cfg.model_copy(update={"gpu_layers": 0}) if fit == "CPU" else cfg)
            except ValueError:
                # A CUDA build with all devices disabled can serve CPU work too.
                if fit != "CPU" or hw["backend"] != "cuda":
                    raise
                exe = binary(hw, Settings())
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
                str(self.slots),
                "--cont-batching",
                "--no-kv-unified",
                "--threads",
                str(self.threads),
                "--threads-batch",
                str(self.threads),
                "--ctx-size",
                str(cfg.context * self.slots if spec[7] == "chat" else 512),
                "--log-disable",
            ]
            if fit == "CPU":
                args += ["--device", "none"]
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
                    str(int((cfg.reserve_vram + (1.5 if fit == "Hybrid" else 0)) * 1024)),
                ]
            env["LD_LIBRARY_PATH"] = str(exe.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        self.loading = key
        start = time.monotonic()
        try:
            self.proc = await self.budget.spawn(
                *args,
                env=env,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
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

    async def request(self, body, endpoint):
        body["model"] = "neutrino-2" if self.loaded == "neutrino" else self.loaded
        req = self.client.build_request("POST", self.base + endpoint, json=body, headers=self.headers)
        try:
            response = await self.client.send(req, stream=True)
        except httpx.HTTPError:
            raise HTTPException(503, "Worker unavailable")
        if not response.is_success:
            await response.aclose()
            raise HTTPException(
                422 if response.status_code < 500 else 503,
                "Worker rejected request. Check context, modality and sampling options.",
            )
        return response
