"""Admission, native worker ownership and cancellation on the server event loop."""

import asyncio
import logging
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
import psutil
from fastapi import HTTPException

from .config import GIB, hardware
from .governor import CpuBudget, GpuCounters, Pressure
from .worker import Worker
from .zonos import Zonos

WEIGHT = {"realtime": 0, "interactive": 1, "normal": 2, "background": 3, "maintenance": 4}


def deferred(reason):
    return HTTPException(503, reason, headers={"Retry-After": "5"})


@dataclass(eq=False)
class Ticket:
    key: str
    priority: str
    client: str
    gpu: bool
    threads: int
    size: float
    retryable: bool = False
    id: str = field(default_factory=lambda: secrets.token_hex(8))
    created: float = field(default_factory=time.monotonic)
    started: float = 0
    reason: str = "Waiting for a slot"
    cancelled: str = ""
    task: asyncio.Task | None = None

    @property
    def background(self):
        return WEIGHT[self.priority] >= 3

    def cancel(self, reason):
        self.cancelled = reason
        if self.task and not self.task.done():
            self.task.cancel()

    def check(self):
        if self.cancelled:
            raise deferred(self.cancelled)

    async def run(self, op):
        self.task = asyncio.ensure_future(op)
        if self.cancelled:
            self.task.cancel()
        try:
            return await self.task
        except asyncio.CancelledError:
            self.check()
            raise
        finally:
            self.task = None

    def describe(self):
        return {
            "id": self.id,
            "model": self.key,
            "priority": self.priority,
            "client_id": self.client,
            "state": "running" if self.started else "waiting",
            "reason": self.cancelled or self.reason,
            "seconds": round(time.monotonic() - (self.started or self.created), 2),
            "queue_seconds": round((self.started or time.monotonic()) - self.created, 2),
        }


class Pool:
    def __init__(self, cfg, registry):
        self.cfg = cfg
        self.registry = registry
        self.client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(300, connect=2))
        self.budget = CpuBudget(cfg.cpu_percent)
        self.voice = Zonos(self.budget)
        self.counters = GpuCounters()
        self.pressure = Pressure()
        self.hw = {}
        self.running = []
        self.waiting = []
        self.workers = {}
        self.whisper = None
        self.paused = self.background = self.released = self.changing = False
        self.next_background = 0
        self.samples = {}
        self.last_client = {}
        self.sampling = asyncio.Lock()

    @property
    def blocked(self):
        return (
            self.paused
            or self.background
            or self.cfg.profile == "gaming"
            or bool(self.pressure.reasons)
        )

    def resources(self):
        return {
            "profile": self.cfg.profile,
            "hardware": self.hw,
            "limits": self.cfg.model_dump(exclude={"aliases"}),
            "cpu_control": self.budget.mode,
            "telemetry_ok": self.pressure.health,
            "paused": self.paused,
            "background_paused": self.blocked,
            "manual_background": self.background,
            "gpu_released": self.released,
            "reasons": sorted(self.pressure.reasons),
            "history": list(self.pressure.history),
        }

    def describe(self):
        rows = []
        for w in self.workers.values():
            pid = w.proc.pid if w.proc else None
            cpu, rss = self.budget.usage(self.samples, pid) if pid else (0, 0)
            rows.append(
                dict(
                    model=w.key,
                    pid=pid,
                    placement=w.fit,
                    active=w.active,
                    slots=w.slots,
                    state="unloading" if w.retiring else "loading" if w.loading else "ready",
                    threads=w.threads,
                    cpu=round(cpu, 2),
                    rss_gib=round(rss / GIB, 2),
                    estimated_gib=round(w.estimate, 2),
                    **{k: v for k, v in w.stats.items() if k != "placement"},
                )
            )
        for key, proc in (("@voice", self.voice.proc), ("@whisper", self.whisper)):
            if proc is None or proc.returncode is not None:
                continue
            cpu, rss = self.budget.usage(self.samples, proc.pid)
            rows.append(
                {
                    "model": "zonos" if key == "@voice" else "whisper",
                    "pid": proc.pid,
                    "placement": "CPU",
                    "active": sum(t.key == key for t in self.running),
                    "slots": 1,
                    "state": "ready",
                    "threads": min(2, self.cfg.threads),
                    "cpu": round(cpu, 2),
                    "rss_gib": round(rss / GIB, 2),
                }
            )
        return rows

    async def sample(self):
        async with self.sampling:
            hw = await asyncio.to_thread(hardware)
        # psutil measures CPU deltas per thread. Always use the event loop thread.
        hw["cpu"] = psutil.cpu_percent()
        self.samples = self.budget.sample()
        hw["managed_cpu"] = round(sum(v[0] for v in self.samples.values()), 1)
        other = self.counters.read(self.samples)
        if other is None and not any(t.gpu for t in self.running):
            usage = (hw.get("gpu") or {}).get("usage")
            if str(usage).isdigit():
                other = float(usage)
        hw["competing_gpu"] = other
        self.hw = hw
        self.pressure.update(hw, self.cfg)

    def unsafe(self, t):
        if self.hw["available"] < 2:
            return "Critical RAM"
        if t.gpu:
            if "GPU cooldown" in self.pressure.reasons:
                return "GPU cooldown"
            if (self.hw["gpu"] or {}).get("free", 999) < 1:
                return "Critical VRAM"
        return ""

    def restricted(self, t):
        if self.changing or self.paused:
            return "Inference paused"
        if t.gpu and not self.pressure.health:
            return "GPU telemetry unavailable"
        if t.gpu and self.released:
            return "GPU released"
        if t.background and self.blocked:
            return "Background work paused"
        return self.unsafe(t)

    async def retire(self, w):
        if w.active or w.retiring:
            return
        w.retiring = True
        try:
            task = asyncio.create_task(w.stop())
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise
            finally:
                if not w.alive() and self.workers.get(w.key) is w:
                    self.workers.pop(w.key, None)
        finally:
            w.retiring = False

    async def drain(self, gpu_only=False):
        for w in list(self.workers.values()):
            if not gpu_only or w.fit != "CPU":
                await self.retire(w)
        if not gpu_only and not self.voice.lock.locked():
            await self.voice.stop()

    def interrupt(self, reason, when):
        for t in self.running + self.waiting:
            if when(t):
                t.cancel(reason)

    async def wait_for_stop(self, gpu_only=False):
        try:
            async with asyncio.timeout(12):
                while any(t.gpu or not gpu_only for t in self.running + self.waiting) or any(
                    w.retiring and (w.fit != "CPU" or not gpu_only) for w in self.workers.values()
                ):
                    await asyncio.sleep(0.025)
        except TimeoutError:
            raise HTTPException(409, "Worker is still shutting down")

    async def configure(self, cfg, force=False):
        if self.changing or ((self.running or self.waiting) and not force):
            raise HTTPException(409, "Wait for active work to finish")
        self.changing = True
        try:
            if force:
                self.interrupt("Switching to gaming", lambda t: True)
                await self.wait_for_stop()
            await self.drain()
            cfg.save()
            self.budget.close()
            self.cfg = cfg
            self.budget = CpuBudget(cfg.cpu_percent)
            self.voice.budget = self.budget
            self.next_background = 0
            self.pressure.update(self.hw, cfg)
        finally:
            self.changing = False

    async def govern(self):
        reasons = self.pressure.reasons
        for t in self.running:
            if why := self.unsafe(t):
                t.cancel(why)
            elif t.background and self.blocked:
                t.cancel("Background work paused")
        now = time.monotonic()
        for w in list(self.workers.values()):
            gpu = w.fit != "CPU"
            if (
                not w.alive()
                or self.paused
                or (self.cfg.idle and now - w.last >= self.cfg.idle)
                or "RAM reserve" in reasons
                or (
                    gpu
                    and (
                        self.released
                        or reasons.intersection(
                            {
                                "Other GPU workload",
                                "VRAM reserve",
                                "GPU cooldown",
                                "GPU temperature",
                                "GPU telemetry lost",
                            }
                        )
                    )
                )
            ):
                await self.retire(w)
        if not self.voice.lock.locked() and (
            self.paused
            or "RAM reserve" in reasons
            or (self.cfg.idle and now - self.voice.last >= self.cfg.idle)
        ):
            await self.voice.stop()

    async def reaper(self):
        while True:
            await asyncio.sleep(1)
            try:
                await self.sample()
                await self.govern()
            except (OSError, psutil.Error, ValueError):
                logging.getLogger(__name__).exception("Resource monitor unavailable")
                self.pressure.health = False
                self.pressure.reasons.add("GPU telemetry lost")
                self.interrupt("Resource monitor unavailable", lambda t: t.background)

    def plan(self, t):
        cfg = self.cfg
        spare = self.hw["available"] - cfg.reserve_ram

        # Reserve a graph and a full independent KV cache per sequence.
        def need(n):
            if t.key == "neutrino":
                return t.size + 0.60 + 0.25 * n * cfg.context / 8192
            return t.size + 0.75 + 0.75 * n * cfg.context / 8192

        if not t.gpu:
            cost = t.size + 0.5 if t.key == "minilm" else need(1)
            return (1, "CPU", cost) if spare >= cost else None
        metal = self.hw["backend"] == "metal"
        budget = spare if metal else self.hw["gpu"]["free"] - cfg.reserve_vram
        if spare < 1:
            return None
        for n in range(cfg.gpu_slots, 0, -1):
            if need(n) <= budget:
                return n, "Metal" if metal else "GPU", need(n)
        if (
            not metal
            and t.key != "neutrino"
            and cfg.gpu_layers < 0
            and budget >= 2
            and need(1) - budget + 1.5 <= spare
            and not any(w.fit != "CPU" for w in self.workers.values())
        ):
            return 1, "Hybrid", need(1)
        return None

    def order(self, t, now):
        # FIFO within a client. Every 15 seconds promote a waiting job one tier.
        rank = max(0, WEIGHT[t.priority] - int((now - t.created) / 15))
        return rank, self.last_client.get(t.client, 0), t.created

    def can_run(self, t, now):
        if self.restricted(t):
            return False
        if t.background and now < self.next_background:
            t.reason = "Background pacing"
            return False
        w = self.workers.get(t.key)
        same = [j for j in self.running if j.key == t.key]
        if (w and (w.starting or w.retiring or (w.active and not w.alive()))) or len(same) >= (
            w.slots if w else 1
        ):
            t.reason = "Model busy"
            return False
        if t.gpu:
            if not self.pressure.health or self.pressure.reasons.intersection(
                {"VRAM reserve", "GPU temperature", "Other GPU workload"}
            ):
                t.reason = "Waiting for GPU headroom"
                return False
            if sum(j.gpu for j in self.running) >= (1 if self.pressure.reasons else self.cfg.gpu_slots):
                t.reason = "GPU slots busy"
                return False
        if "RAM reserve" in self.pressure.reasons:
            t.reason = "Waiting for memory"
            return False
        used = sum({j.key: j.threads for j in self.running}.values())
        if not same and used + t.threads > self.cfg.threads:
            t.reason = "Thread budget"
            return False
        if t.key in {"@voice", "@whisper"}:
            if self.hw["available"] < self.cfg.reserve_ram + (
                0 if t.key == "@voice" and self.voice.proc else t.size
            ):
                t.reason = "Speech memory budget"
                return False
            return True
        if w and w.alive():
            return True
        if any(m.starting or m.retiring for m in self.workers.values()):
            t.reason = "Resizing worker pool"
            return False
        residents, cap = self.residency(t)
        if (
            residents
            and all(w.active for w in residents)
            and (len(residents) >= cap or not self.plan(t))
        ):
            t.reason = "Waiting for a resident model to finish"
            return False
        return True

    def residency(self, t):
        if t.gpu:
            return [w for w in self.workers.values() if w.fit != "CPU"], self.cfg.resident_models
        if t.key == "minilm":
            return [], 1
        return [w for w in self.workers.values() if w.fit == "CPU" and w.key != "minilm"], 1

    async def claim(self, t):
        while True:
            t.check()
            if why := self.restricted(t):
                raise deferred(why)
            now = time.monotonic()
            candidates = sorted(self.waiting, key=lambda j: self.order(j, now))
            first = next((j for j in candidates if self.can_run(j, now)), None)
            if first is t:
                if t.key.startswith("@"):
                    return None
                current = self.workers.get(t.key)
                if current:
                    if current.alive():
                        return current
                    await self.retire(current)
                    continue
                plan = self.plan(t)
                residents, cap = self.residency(t)
                if not plan or len(residents) >= cap:
                    idle = [w for w in residents if not w.active]
                    if idle:
                        await self.retire(min(idle, key=lambda w: w.last))
                        await self.sample()
                        continue
                    if not residents:
                        raise deferred("Insufficient memory after reserves")
                    t.reason = "Waiting for a resident model to finish"
                else:
                    slots, fit, cost = plan
                    w = Worker(self, t.key, slots, t.threads, fit, cost)
                    self.workers[t.key] = w
                    return w
            if (
                t.priority in ("realtime", "interactive")
                and now - t.created > 2
                and t.reason
                in (
                    "Model busy",
                    "GPU slots busy",
                    "Waiting for a resident model to finish",
                    "Thread budget",
                )
            ):
                victim = next(
                    (
                        j
                        for j in self.running
                        if j.retryable
                        and j.background
                        and (j.key == t.key or (t.gpu and j.gpu) or t.reason == "Thread budget")
                    ),
                    None,
                )
                if victim and not victim.cancelled:
                    victim.cancel("Yielded to interactive work")
            await asyncio.sleep(0.05)

    @asynccontextmanager
    async def session(
        self, name, priority="normal", client_id="local", queue_timeout=180, retryable=False
    ):
        if len(self.waiting) >= 32:
            raise HTTPException(429, "Queue full", headers={"Retry-After": "5"})
        if name in ("@voice", "@whisper"):
            key, size, gpu = name, 3 if name == "@voice" else 1, False
        else:
            key, spec, _ = self.registry.resolve(name, self.cfg)
            size = spec[4] / GIB
            gpu = spec[7] == "chat" and not self.cfg.cpu_only and self.hw["backend"] != "cpu"
            if spec[7] == "chat" and not self.cfg.cpu_only and not self.pressure.health:
                raise deferred("GPU telemetry lost")
            if key == "neutrino" and not gpu:
                raise deferred("Neutrino needs GPU access")
        threads = min(
            self.cfg.threads,
            1
            if key == "minilm"
            else 2
            if key.startswith("@")
            else max(1, self.cfg.threads // 2)
            if gpu
            else self.cfg.threads,
        )
        t = Ticket(key, priority, client_id, gpu, threads, size, retryable)
        self.waiting.append(t)
        try:
            async with asyncio.timeout(queue_timeout):
                w = await self.claim(t)
        except TimeoutError:
            raise deferred("Queue timed out. " + t.reason)
        finally:
            self.waiting.remove(t)
        self.running.append(t)
        t.started = time.monotonic()
        t.reason = ""
        if len(self.last_client) > 256:
            self.last_client.clear()
        self.last_client[t.client] = t.started
        if t.background:
            self.next_background = t.started + self.cfg.background_delay_ms / 1000
        if w:
            w.active += 1
        try:
            if w and w.starting:
                t.reason = "Loading model"
                await t.run(w.load(self.hw))
                await self.sample()
                if (
                    self.unsafe(t)
                    or "RAM reserve" in self.pressure.reasons
                    or (gpu and "VRAM reserve" in self.pressure.reasons)
                ):
                    raise deferred("Model exceeded memory budget")
                w.starting = False
                t.reason = ""
            t.check()
            yield t, w
        finally:
            self.running.remove(t)
            if w:
                w.active -= 1
                w.last = time.monotonic()
                if (
                    w.starting
                    or not w.alive()
                    or self.paused
                    or (gpu and self.released)
                    or self.unsafe(t)
                ):
                    await self.retire(w)
