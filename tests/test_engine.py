import asyncio
import hashlib

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from engine import catalog, config, runtime, worker
from engine.api import create_app
from engine.config import Settings, placement
from engine.worker import Scheduler


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for module in [config, catalog, runtime, worker]:
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr("engine.api.hardware", lambda: {"gpu": None, "available": 32, "backend": "cpu"})


@pytest.fixture
def client(tmp_path, monkeypatch):
    app = create_app()
    w = app.state.worker
    file = tmp_path / "demo.gguf"
    file.write_bytes(b"GGUFexample")
    w.registry.register("custom", str(file))
    w.cfg.aliases["fast"] = "custom"

    async def load(key):
        w.loaded = key

    monkeypatch.setattr(w, "load", load)

    async def send(body, endpoint):
        if body.get("stream"):
            return httpx.Response(200, content=b"data: [DONE]\\n\\n".replace(b"\\n", b"\n"))
        if endpoint.endswith("embeddings"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"name":"ok"}'}, "finish_reason": "stop"}]}
        )

    monkeypatch.setattr(w, "request", send)
    with TestClient(app, base_url="http://127.0.0.1:1234") as c:
        yield c


payload = {"model": "fast", "messages": [{"role": "user", "content": "Hello"}]}
admin = {"x-inference": "1"}
chat = "/v1/chat/completions"


def test_registry(client, tmp_path):
    rows = client.get("/v1/models").json()["data"]
    assert rows[0]["canonical"] == rows[-1]["canonical"] == "custom"
    assert rows[0]["sha256"] == hashlib.sha256(b"GGUFexample").hexdigest()
    assert client.post("/admin/models/remove", json={"model": "custom"}, headers=admin).is_success
    assert (tmp_path / "demo.gguf").exists()
    assert client.post(chat, json=payload).status_code == 400


def test_local_boundary(client):
    assert client.get("/health", headers={"host": "example.com"}).status_code == 400
    assert client.post(chat, json=payload, headers={"origin": "https://example.com"}).status_code == 403
    assert client.post("/admin/pause").status_code == 403
    assert client.post("/admin/pause", headers=admin).is_success
    assert client.post(chat, json=payload).status_code == 503
    assert client.post("/admin/resume", headers=admin).is_success
    assert client.post(chat, json=payload).json()["model"] == "custom"
    image = {"type": "image_url", "image_url": {"url": "https://example.com/test.png"}}
    assert (
        client.post(
            chat, json={**payload, "messages": [{"role": "user", "content": [image]}]}
        ).status_code
        == 422
    )


def test_schema_and_stream(client):
    def formatted(schema):
        return {
            **payload,
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
        }

    assert client.post(chat, json=formatted({"required": ["name"]})).is_success
    assert client.post(chat, json=formatted({"required": ["other"]})).status_code == 502
    assert client.post(chat, json=formatted({"$ref": "https://example.com/schema"})).status_code == 400
    assert "[DONE]" in client.post(chat, json={**payload, "stream": True}).text
    assert not client.get("/admin/status").json()["busy"]
    assert client.post("/v1/embeddings", json={"model": "fast", "input": "abc"}).status_code == 400


def test_settings(client):
    assert client.post("/admin/settings", headers=admin, json={"context": 10}).status_code == 422
    assert (
        client.post("/admin/settings", headers=admin, json={"aliases": {"fast": "unknown"}}).status_code
        == 400
    )
    assert client.post("/admin/settings", headers=admin, json={"profile": "low"}).is_success
    assert Settings.read().idle == 30


def test_transfer_recovery(tmp_path, monkeypatch):
    from contextlib import contextmanager

    @contextmanager
    def stream(*args, **kwargs):
        assert kwargs["headers"]["Range"] == "bytes=2-"
        yield httpx.Response(
            206,
            headers={"content-range": "bytes 2-3/4"},
            content=b"cd",
            request=httpx.Request("GET", "https://example.com"),
        )

    monkeypatch.setattr(httpx, "stream", stream)
    dest = tmp_path / "weights"
    part = tmp_path / "weights.part"
    cfg = Settings(reserve_disk=1)
    part.write_bytes(b"ab")
    catalog.download("url", dest, 4, hashlib.sha256(b"abcd").hexdigest(), cfg)
    assert dest.read_bytes() == b"abcd"
    part.write_bytes(b"junk")
    with pytest.raises(ValueError, match="Checksum"):
        catalog.download("url", dest, 4, "wrong", cfg)
    assert dest.read_bytes() == b"abcd"
    with pytest.raises(ValueError, match="disk"):
        catalog.download("url", dest, 10**18, "wrong", cfg)


def test_planning():
    hw = {"gpu": {"free": 9}, "backend": "cuda", "available": 42}
    assert placement(3, hw, Settings()) == "GPU"
    assert placement(17, hw, Settings()) == "Hybrid"
    assert placement(17, hw, Settings(gpu_layers=0)) == "CPU"
    assert placement(50, hw, Settings()) == "Low RAM"


async def test_queue():
    q = Scheduler()
    order = []

    async def record(p):
        async with q.slot(p):
            order.append(p)

    async with q.slot():
        bg = asyncio.create_task(record("background"))
        fg = asyncio.create_task(record("interactive"))
        cancel = asyncio.create_task(record("normal"))
        await asyncio.sleep(0.01)
        cancel.cancel()
        await asyncio.gather(cancel, return_exceptions=True)
    await asyncio.gather(bg, fg)
    assert order == ["interactive", "background"]
    assert not q.waiting and not q.busy
    q.paused = True
    with pytest.raises(HTTPException):
        await record("normal")
    assert not q.busy


def test_audio_bad_input(client):
    assert (
        client.post("/v1/audio/transcriptions", files={"file": ("bad.wav", b"bad")}).status_code == 400
    )
    with client.websocket_connect("ws://127.0.0.1:1234/v1/realtime") as ws:
        ws.send_text("cancel")
        assert ws.receive_json() == {"type": "cancelled"}


def test_speech_payload(client, monkeypatch):
    async def synth(_, payload):
        assert payload == {"model": "zonos3", "input": "Hello", "response_format": "wav"}
        yield b"RIFF"
        yield b"audio"

    monkeypatch.setattr(client.app.state.worker.voice, "stream", synth)
    res = client.post("/v1/audio/speech", json={"input": "Hello"})
    assert res.content == b"RIFFaudio" and res.headers["content-type"] == "audio/wav"
