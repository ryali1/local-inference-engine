import asyncio
import time

import pytest
from fastapi import HTTPException

from engine.config import GIB, Settings
from engine.governor import Pressure
from engine.pool import Pool, Ticket
from engine.worker import Worker


def reading(*, free=9, other=0, temp=50, ram=40, cpu=10):
    return {
        "gpu": {"free": free, "temp": str(temp), "usage": "100"},
        "backend": "cuda",
        "available": ram,
        "cpu": cpu,
        "competing_gpu": other,
    }


def test_external_pressure_and_recovery():
    cfg, p = Settings(), Pressure()
    for now in range(10):
        p.update(reading(), cfg, now)
    assert not p.reasons  # Inference itself can run at 100%.
    for now in range(10, 15):
        p.update(reading(other=62), cfg, now)
    assert not p.reasons
    p.update(reading(other=62), cfg, 15)
    assert p.reasons == {"Other GPU workload"}
    p.update(reading(), cfg, 16)
    p.update(reading(), cfg, 30)
    assert p.reasons
    p.update(reading(), cfg, 31)
    assert not p.reasons
    p.update(reading(free=1.5, ram=cfg.reserve_ram - 0.5, temp=81), cfg, 32)
    assert p.reasons == {"VRAM reserve", "RAM reserve", "GPU temperature"}
    p.update(reading(temp=86), cfg, 33)
    assert "GPU cooldown" in p.reasons


def test_cpu_and_telemetry():
    cfg, p = Settings(), Pressure()
    for i in range(910):
        p.update(reading(cpu=80), cfg, i)
    assert len(p.history) == 900
    assert p.reasons == {"CPU pressure"}
    p.update({"gpu": None, "available": 30}, cfg, 920)
    assert not p.health


class Models:
    def resolve(self, key, cfg):
        key = cfg.aliases.get(key, key)
        spec = [None] * 8
        spec[4] = 2.3 * GIB
        spec[7] = "chat"
        return key, spec, None


@pytest.fixture
async def pool(monkeypatch):
    p = Pool(Settings(threads=8, reserve_ram=20), Models())
    p.hw = reading()

    async def load(self, hw):
        await asyncio.sleep(0.001)
        self.loaded = self.key
        self.loading = None

    async def stop(self):
        self.loaded = None

    async def sample():
        p.pressure.update(p.hw, p.cfg)

    monkeypatch.setattr(p, "sample", sample)
    monkeypatch.setattr(Worker, "load", load)
    monkeypatch.setattr(Worker, "stop", stop)
    monkeypatch.setattr(Worker, "alive", lambda w: w.loaded is not None)
    yield p
    assert not p.running and not p.waiting
    await p.drain()
    p.budget.close()
    p.counters.close()
    await p.client.aclose()


def test_presets():
    assert Settings(profile="eco").gpu_slots == 1
    assert Settings(profile="gaming").cpu_only
    assert Settings(profile="low").idle == 30
    assert Settings(profile="performance", gpu_slots=3).gpu_slots == 3


async def test_placement(pool):
    t = Ticket("qwen", "interactive", "chat", True, 4, 2.3)
    for free, n in [(8, 2), (6.5, 1)]:
        pool.hw = reading(free=free)
        assert pool.plan(t)[:2] == (n, "GPU")
    pool.hw = reading(free=2.5)
    assert pool.plan(t) is None
    pool.hw = reading(free=7)
    t.size = 16
    assert pool.plan(t)[:2] == (1, "Hybrid")
    t.key = "neutrino"
    assert pool.plan(t) is None


async def test_parallel_aliases_and_bound(pool):
    async with pool.session("fast") as (_, first):
        async with pool.session("qwen") as (_, second):
            assert first is second and first.active == 2
            with pytest.raises(HTTPException, match="timed out"):
                async with pool.session("qwen", queue_timeout=0.015):
                    pytest.fail()
            # An independent CPU job still fits.
            async with pool.session("@whisper"):
                assert len(pool.running) == 3
        assert first.active == 1
    assert first.active == 0


async def test_preempt_only_retryable_background(pool):
    pool.cfg.gpu_slots = 1

    async def chat():
        async with pool.session("fast", "interactive"):
            return "finished"

    async with pool.session("qwen", "background", retryable=True) as (job, _):
        task = asyncio.create_task(chat())
        await asyncio.sleep(0.01)
        pool.waiting[0].created -= 3
        with pytest.raises(HTTPException, match="Yielded"):
            await job.run(asyncio.sleep(0.5))
    assert await task == "finished"


async def test_shed_background_and_drain_only_when_idle(pool):
    async with pool.session("fast", "interactive") as (chat, w):
        async with pool.session("qwen", "background") as (bg, _):
            pool.pressure.reasons.add("Other GPU workload")
            await pool.govern()
            assert bg.cancelled and not chat.cancelled
            assert w.alive()
            with pytest.raises(HTTPException, match="paused"):
                async with pool.session("qwen", "background"):
                    pytest.fail()
        await pool.govern()
        assert w.alive() and not chat.cancelled
    await pool.govern()
    assert not w.alive()


@pytest.mark.parametrize("danger", [reading(temp=86), reading(free=0.7), reading(ram=1)])
async def test_emergency_stops_chat(pool, danger):
    async with pool.session("fast", "interactive") as (job, w):
        pool.hw = danger
        await pool.sample()
        await pool.govern()
        assert job.cancelled
    assert not w.alive()


async def test_eviction_never_kills_busy_model(pool):
    pool.cfg.resident_models = 1
    async with pool.session("fast") as (_, w):
        with pytest.raises(HTTPException, match="timed out"):
            async with pool.session("writer", queue_timeout=0.02):
                pytest.fail()
        assert w.alive()
    async with pool.session("writer"):
        assert not w.alive() and set(pool.workers) == {"gemma"}


async def test_fair_and_bounded(pool):
    now = time.monotonic()
    a = Ticket("x", "normal", "one", True, 2, 1)
    b = Ticket("x", "normal", "two", True, 2, 1)
    pool.last_client["one"] = now
    assert pool.order(b, now) < pool.order(a, now)
    a.created -= 35
    assert pool.order(a, now) < pool.order(b, now)
    pool.waiting = [a] * 32
    with pytest.raises(HTTPException) as e:
        async with pool.session("fast"):
            pytest.fail()
    assert e.value.status_code == 429
    pool.waiting.clear()
