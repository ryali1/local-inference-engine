import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import anyio
import httpx
import jsonschema
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .catalog import Registry
from .config import PORT, Settings, hardware
from .runtime import binary
from .worker import Worker

ORIGINS = {f"http://{h}:{PORT}" for h in ("localhost", "127.0.0.1")}


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[dict]

    @model_validator(mode="after")
    def inline(self):
        if isinstance(self.content, list):
            clean = []
            for piece in self.content:
                if piece.get("type") == "text" and isinstance(piece.get("text"), str):
                    clean.append({"type": "text", "text": piece["text"]})
                elif piece.get("type") == "image_url":
                    image = piece.get("image_url")
                    url = image.get("url") if isinstance(image, dict) else None
                    if not isinstance(url, str) or not url.startswith(
                        ("data:image/png;base64,", "data:image/jpeg;base64,")
                    ):
                        raise ValueError("Provide inline PNG or JPEG data")
                    clean.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    raise ValueError("Unsupported content")
            self.content = clean
        return self


class Chat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(512, ge=1, le=131072)
    top_p: float = Field(1, gt=0, le=1)
    seed: int | None = None
    stop: str | list[str] | None = None
    response_format: dict | None = None
    priority: Literal["normal", "interactive", "background"] = "normal"


class Embedding(BaseModel):
    model: str
    input: str | list[str]
    encoding_format: Literal["float", "base64"] = "float"


class ModelAction(BaseModel):
    model: str


def schema_for(fmt):
    if not fmt:
        return None
    if fmt.get("type") == "json_object":
        return {"type": "object"}
    details = fmt.get("json_schema")
    if (
        fmt.get("type") != "json_schema"
        or not isinstance(details, dict)
        or not isinstance(details.get("schema"), dict)
    ):
        raise ValueError("Expected json_object or json_schema")
    schema = details["schema"]

    def check(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("$ref", "$dynamicRef", "$recursiveRef") and (
                    not isinstance(v, str) or not v.startswith("#/")
                ):
                    raise ValueError("Only internal schema references are allowed")
                check(v)
        if isinstance(x, list):
            for v in x:
                check(v)

    check(schema)
    try:
        jsonschema.Draft202012Validator.check_schema(schema)
    except jsonschema.SchemaError:
        raise ValueError("Invalid JSON schema")
    return schema


def create_app(server=None):
    registry = Registry()
    worker = Worker(Settings.read(), registry)
    downloads = {}
    tasks = set()
    installing = asyncio.Lock()
    hw = {}

    async def refresh():
        nonlocal hw
        while True:
            hw = await asyncio.to_thread(hardware)
            await asyncio.sleep(3)

    @asynccontextmanager
    async def lifespan(app):
        jobs = [asyncio.create_task(worker.reaper()), asyncio.create_task(refresh())]
        yield
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await worker.stop()
        await worker.voice.stop()
        await worker.client.aclose()
        await asyncio.gather(*tasks, return_exceptions=True)

    api = FastAPI(title="Local Inference Engine", lifespan=lifespan, docs_url=None, redoc_url=None)
    api.state.worker = worker
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @api.middleware("http")
    async def local(req: Request, call_next):
        origin = req.headers.get("origin")
        if (origin and origin not in ORIGINS) or req.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"error": "Origin denied"}, 403)
        if (
            req.method != "GET"
            and req.url.path.startswith("/admin/")
            and req.headers.get("x-inference") != "1"
        ):
            return JSONResponse({"error": "Missing X-Inference header"}, 403)
        if int(req.headers.get("content-length") or 0) > 32 * 1024**2:
            return JSONResponse({"error": "Payload too large"}, 413)
        resp = await call_next(req)
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    @api.exception_handler(ValueError)
    async def invalid(req, e):
        return JSONResponse({"detail": str(e)}, 400)

    @api.get("/health")
    async def health():
        return {"status": "paused" if worker.queue.paused else "ok"}

    @api.get("/admin/status")
    async def status():
        current = hw or await asyncio.to_thread(hardware)
        return {
            "hardware": current,
            "models": registry.list(current, worker.cfg),
            "settings": worker.cfg.model_dump(),
            "active": worker.loaded if worker.alive() else None,
            "loading": worker.loading,
            "stats": worker.stats,
            "queued": len(worker.queue.waiting),
            "busy": worker.queue.busy,
            "paused": worker.queue.paused,
            "downloads": downloads,
        }

    @api.get("/v1/models")
    async def models():
        installed = {
            k: s for k, (s, p) in registry.all().items() if p.is_file() and p.stat().st_size == s[4]
        }
        ids = {k: k for k in installed} | {
            a: k for a, k in worker.cfg.aliases.items() if k in installed
        }
        return {
            "object": "list",
            "data": [
                {
                    "id": a,
                    "object": "model",
                    "owned_by": "local",
                    "created": 0,
                    "canonical": k,
                    "revision": installed[k][2],
                    "sha256": installed[k][5],
                    "kind": installed[k][7],
                }
                for a, k in ids.items()
            ],
        }

    @api.post("/admin/settings")
    async def settings(body: Settings):
        if worker.queue.busy or tasks:
            raise HTTPException(409, "Wait for active work to finish")
        if any(a in registry.all() or k not in registry.all() for a, k in body.aliases.items()):
            raise ValueError("Aliases must refer directly to model IDs and cannot shadow them")
        async with worker.queue.slot():
            await worker.stop()
            body.save()
            worker.cfg = body
        return body

    @api.post("/admin/pause")
    async def pause():
        async with worker.queue.changed:
            worker.queue.paused = True
            worker.queue.changed.notify_all()
            if not worker.queue.busy:
                await worker.stop()
        return {"paused": True}

    @api.post("/admin/resume")
    async def resume():
        worker.queue.paused = False
        return {"paused": False}

    @api.post("/admin/stop")
    async def stop():
        if tasks:
            raise HTTPException(409, "Wait for downloads to finish")
        if server:
            server.should_exit = True
        return {"stopping": True}

    @api.post("/admin/models/load")
    async def load(body: ModelAction):
        async with worker.session(body.model):
            return {"model": worker.loaded, **worker.stats}

    @api.post("/admin/models/unload")
    async def unload():
        async with worker.queue.slot():
            await worker.stop()
        return {"active": None}

    @api.post("/admin/models/remove")
    async def remove(body: ModelAction):
        if body.model not in registry.all() or tasks:
            raise HTTPException(409, "Unknown model or installation in progress")
        async with worker.queue.slot():
            if worker.loaded == body.model:
                await worker.stop()
            registry.remove(body.model)
        return {"removed": body.model}

    async def install(key):
        def progress(done, total):
            downloads[key] = {"progress": round(done / total * 100, 1), "stage": stage}

        try:
            async with installing:
                stage = "Runtime"
                if key != "neutrino":
                    await asyncio.to_thread(
                        binary,
                        hw or await asyncio.to_thread(hardware),
                        worker.cfg,
                        key == "whisper",
                        True,
                        progress,
                    )
                stage = "Weights"
                await asyncio.to_thread(registry.pull, key, worker.cfg, progress)
                downloads.pop(key, None)
        except (ValueError, OSError, httpx.HTTPError, EOFError) as exc:
            downloads[key] = {
                "error": str(exc).splitlines()[0][:160]
                if isinstance(exc, ValueError)
                else f"{type(exc).__name__}. Retry to resume."
            }

    @api.post("/admin/models/pull", status_code=202)
    async def pull(body: ModelAction):
        k = body.model
        if k not in registry.all():
            raise ValueError("Unknown model")
        if k not in downloads or downloads[k].get("error"):
            downloads[k] = {"stage": "Waiting", "progress": 0}
            task = asyncio.create_task(install(k))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        return {"model": k}

    @api.post("/v1/chat/completions")
    @api.post("/v1/embeddings")
    async def inference(req: Request, body: dict):
        # Validate again using the endpoint-specific type to avoid arbitrary worker flags.
        from pydantic import ValidationError

        chat = req.url.path.endswith("completions")
        try:
            params = Chat(**body) if chat else Embedding(**body)
        except ValidationError as e:
            raise HTTPException(422, e.errors()[0]["msg"])
        key, spec, _ = registry.resolve(params.model, worker.cfg)
        if spec[7] != ("chat" if chat else "embedding"):
            raise ValueError("Wrong model capability")
        schema = schema_for(params.response_format) if chat else None
        if schema is not None and params.stream:
            raise ValueError("Use stream=false for validated JSON")
        data = params.model_dump(exclude_none=True, exclude={"priority"})
        if schema is not None and key == "neutrino":
            data["messages"].insert(
                0,
                {
                    "role": "system",
                    "content": "Return only JSON matching this schema: " + json.dumps(schema),
                },
            )
            data["response_format"] = {"type": "json_object"}
        lease = worker.session(key, getattr(params, "priority", "normal"))

        async def connected(awaitable):
            job = asyncio.create_task(awaitable)
            try:
                while not job.done():
                    if await req.is_disconnected():
                        raise HTTPException(499, "Client disconnected")
                    await asyncio.wait([job], timeout=0.3)
                return job.result()
            finally:
                if not job.done():
                    job.cancel()
                    await asyncio.gather(job, return_exceptions=True)

        await connected(lease.__aenter__())
        response = None
        streaming = False

        async def close():
            with anyio.CancelScope(shield=True):
                try:
                    if response is not None:
                        await response.aclose()
                finally:
                    await lease.__aexit__(None, None, None)

        try:
            if await req.is_disconnected():
                raise HTTPException(499, "Client disconnected")
            started = time.monotonic()
            response = await connected(worker.request(data, req.url.path))
            if chat and params.stream:

                async def events():
                    try:
                        async for chunk in response.aiter_bytes():
                            yield chunk
                    finally:
                        await close()

                streaming = True
                return StreamingResponse(events(), media_type="text/event-stream")
            await response.aread()
            try:
                result = response.json()
                if schema is not None:
                    choice = result["choices"][0]
                    if choice.get("finish_reason") == "length":
                        raise ValueError()
                    jsonschema.Draft202012Validator(schema).validate(
                        json.loads(choice["message"]["content"])
                    )
            except (ValueError, KeyError, IndexError, TypeError, jsonschema.ValidationError):
                raise HTTPException(502, "Invalid or truncated structured answer")
            worker.stats.update(
                seconds=round(time.monotonic() - started, 3),
                tokens_per_second=result.get("timings", {}).get("predicted_per_second"),
            )
            result.update(
                model=key,
                model_sha256=spec[5],
                revision=spec[2],
                model_family="inkling" if key in {"neutrino", "inkling"} else key,
            )
            return result
        finally:
            if not streaming:
                await close()

    from .audio import attach

    attach(api, worker, ORIGINS)
    static = Path(__file__).parent / "static"
    if static.exists():
        api.mount("/", StaticFiles(directory=static, html=True))
    return api
