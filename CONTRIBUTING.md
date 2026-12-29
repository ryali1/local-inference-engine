# Development

Use Python 3.12 and Node 24. Run the following from the checkout.

```sh
uv sync --locked
uv run pytest -q
uv run ruff check engine tests
uv run ruff format engine tests
uv build --wheel
cd web
npm ci
npm test
npm run build
```

Commit the generated dashboard under engine/static alongside changes to web/src. The bundled client works offline. Do not commit a runtime, weights, local settings, prompts or credentials.

The FastAPI entry point owns a Worker with one active text or embedding process. A lease spans the entire response. The scheduler uses bounded priority ordering and ages waiting jobs. The registry combines pinned catalog entries with local SQLite records. Runtime installation is explicit. ZONOS3 uses its own serialized sidecar and Whisper runs a short-lived process per recording.

For new adapters, implement startup, readiness, inference, cancellation and termination. Bind workers to loopback, keep model resolution local, expose capability and identity, and add failure tests. CI uses fake transports and temporary directories. Verify hardware behavior separately with the benchmark command and record model revision, hardware, settings and cold versus warm timings.
