"""Audio stays on the host. Accept uncompressed WAV and emit plain text or speech."""

import asyncio
import io
import tempfile
import wave
from contextlib import suppress
from pathlib import Path
from typing import Literal

import httpx
from fastapi import Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .runtime import binary


class Speech(BaseModel):
    model: Literal["zonos"] = "zonos"
    input: str = Field(min_length=1, max_length=4096)
    voice: str = Field(default="", max_length=100, pattern=r"^[\w .-]*$")
    response_format: Literal["wav", "pcm"] = "wav"


async def transcribe(worker, data, model="whisper"):
    try:
        with wave.open(io.BytesIO(data)) as f:
            if (
                f.getsampwidth() != 2
                or f.getnchannels() != 1
                or f.getframerate() != 16000
                or f.getnframes() > 16000 * 600
            ):
                raise ValueError("Use 16 kHz mono 16-bit WAV, up to ten minutes")
    except (wave.Error, EOFError):
        raise ValueError("Expected uncompressed WAV")
    _key, s, p = worker.registry.resolve(model, worker.cfg)
    if s[7] != "transcription":
        raise ValueError("Expected a transcription model")
    exe = binary(worker.hw, worker.cfg, True)
    async with worker.session("@whisper", "realtime") as (ticket, _):
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "speech.wav"
            audio.write_bytes(data)
            proc = await worker.budget.spawn(
                str(exe),
                "-m",
                str(p),
                "-f",
                str(audio),
                "-t",
                str(ticket.threads),
                "-ng",
                "-l",
                "auto",
                "-otxt",
                "-of",
                str(audio),
                "-nt",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            worker.whisper = proc
            try:
                if await ticket.run(asyncio.wait_for(proc.wait(), 180)):
                    raise HTTPException(503, "Transcription failed")
                return Path(str(audio) + ".txt").read_text("utf8").strip()
            finally:
                worker.whisper = None
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()


async def synth(worker, body):
    payload = {**body.model_dump(), "model": "zonos3"}
    if not body.voice:
        payload.pop("voice")
    async with worker.session("@voice", "realtime") as (ticket, _):
        stream = worker.voice.stream(worker.client, payload)
        try:
            while True:
                chunk = await ticket.run(anext(stream, None))
                if chunk is None:
                    break
                yield chunk
        finally:
            await stream.aclose()


def attach(api, worker, origins):
    @api.post("/v1/audio/transcriptions")
    async def transcription(file: UploadFile, model: str = Form("whisper")):
        return {"text": await transcribe(worker, await file.read(20_000_000), model)}

    @api.post("/v1/audio/speech")
    async def speech(body: Speech):
        if worker.paused:
            raise HTTPException(503, "Paused")
        stream = synth(worker, body)
        try:
            first = await anext(stream)
        except (OSError, ValueError, httpx.HTTPError, StopAsyncIteration):
            raise HTTPException(503, "Check the local ZONOS3 server and voice selection")

        async def chunks():
            try:
                yield first
                async for chunk in stream:
                    yield chunk
            finally:
                await stream.aclose()

        return StreamingResponse(
            chunks(),
            media_type="audio/wav" if body.response_format == "wav" else "application/octet-stream",
        )

    @api.websocket("/v1/realtime")
    async def realtime(ws: WebSocket):
        if ws.headers.get("origin") and ws.headers["origin"] not in origins:
            return await ws.close(1008)
        await ws.accept()

        async def turn(data):
            try:
                text = await transcribe(worker, data)
                await ws.send_json({"type": "transcript", "text": text})
                async with worker.session("fast", "realtime") as (ticket, instance):
                    res = await ticket.run(
                        instance.request(
                            {"messages": [{"role": "user", "content": text}], "max_tokens": 150},
                            "/v1/chat/completions",
                        )
                    )
                    try:
                        await ticket.run(res.aread())
                        reply = res.json()["choices"][0]["message"]["content"]
                    finally:
                        await res.aclose()
                await ws.send_json({"type": "reply", "text": reply})
                async for chunk in synth(worker, Speech(input=reply, response_format="pcm")):
                    await ws.send_bytes(chunk)
                await ws.send_json({"type": "done"})
            except (OSError, ValueError, KeyError, IndexError, HTTPException, httpx.HTTPError):
                await ws.send_json(
                    {"type": "error", "detail": "Check input WAV, fast model, Whisper and ZONOS3"}
                )

        active = None
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if active:
                    active.cancel()
                    await asyncio.gather(active, return_exceptions=True)
                if msg.get("bytes"):
                    active = asyncio.create_task(turn(msg["bytes"]))
                else:
                    await ws.send_json({"type": "cancelled"})
        except WebSocketDisconnect:
            pass
        finally:
            if active:
                active.cancel()
                await asyncio.gather(active, return_exceptions=True)
