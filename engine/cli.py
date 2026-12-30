import asyncio
import json
import os
import shutil
import threading
import time
import webbrowser
from pathlib import Path

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from .catalog import Registry
from .config import GIB, HOST, PORT, ROOT, URL, Settings, hardware
from .runtime import binary

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
console = Console()


def call(route, data=None):
    try:
        with httpx.Client(trust_env=False, timeout=330, headers={"X-Inference": "1"}) as client:
            res = client.get(URL + route) if data is None else client.post(URL + route, json=data)
            if res.is_error:
                raise typer.BadParameter(str(res.json().get("detail", res.status_code)))
            return res.json()
    except httpx.HTTPError as e:
        raise typer.BadParameter("Check inference start and INFERENCE_PORT") from e


@app.command()
def start(browser: bool = True):
    """Start the local server and dashboard."""
    from .api import create_app

    if browser:
        try:
            with httpx.Client(trust_env=False, timeout=1) as client:
                info = client.get(URL + "/openapi.json").json().get("info", {})
                if info.get("title") == "Local Inference Engine":
                    webbrowser.open(URL)
                    return
        except (httpx.HTTPError, ValueError, AttributeError):
            pass

    server = uvicorn.Server(
        uvicorn.Config(None, host=HOST, port=PORT, access_log=False, proxy_headers=False)
    )
    server.config.app = create_app(server)
    if browser:

        def open_ui():
            for _ in range(100):
                if server.started:
                    webbrowser.open(URL)
                    break
                time.sleep(0.1)

        threading.Thread(target=open_ui, daemon=True).start()
    server.run()


@app.command()
def doctor():
    """Inspect hardware and runtime availability without downloading."""
    cfg = Settings.read()
    hw = hardware()
    console.print(hw)
    for audio in (False, True):
        try:
            console.print(str(binary(hw, cfg, audio)))
        except ValueError as e:
            console.print(str(e))
    from .fermion import executable

    console.print("Fermion:", executable() or "optional")
    console.print("ZONOS3:", "registered" if (ROOT / "zonos" / "server.json").exists() else "external")


@app.command()
def setup(speech: bool = False, fermion: Path | None = None):
    """Install a verified native runtime."""
    cfg = Settings.read()
    if fermion:
        path = fermion.resolve(strict=True)
        if path.name not in {"fermion.exe", "fermion"}:
            raise typer.BadParameter("Select the Fermion executable")
        (ROOT / "fermion-path.txt").write_text(str(path), "utf8")
        console.print("Registered", str(path))
        return
    console.print(str(binary(hardware(), cfg, speech, True)))


@app.command()
def voice(executable: Path, voices: Path):
    """Connect a local zonos3-server build and install the Mini weights."""
    from .zonos import install

    install(executable, voices)
    console.print("ZONOS3 Mini ready")


@app.command("list")
@app.command("search")
def search(query: str = ""):
    """Browse the pinned catalog and local imports."""
    cfg = Settings.read()
    table = Table("ID", "Model", "GiB", "Estimate", "Terms", "Installed")
    for m in Registry().list(hardware(), cfg):
        if query.lower() in (m["id"] + " " + m["title"]).lower():
            table.add_row(
                m["id"],
                m["title"],
                f"{m['size'] / GIB:.2f}",
                m["fit"],
                m["license"],
                "yes" if m["installed"] else "-",
            )
    console.print(table)


@app.command()
def pull(model: str):
    """Download a model and its runtime. Retry to resume."""
    cfg = Settings.read()
    r = Registry()
    if model not in r.all():
        raise typer.BadParameter("Unknown model. Try inference list")
    if model != "neutrino":
        binary(hardware(), cfg, model == "whisper", True)
    from rich.progress import Progress

    with Progress() as bar:
        task = bar.add_task(model, total=r.all()[model][0][4])
        r.pull(model, cfg, lambda done, total: bar.update(task, completed=done))
    console.print("Verified", model)


@app.command("add")
def register(model: str, source: str, filename: str | None = None):
    """Register a local file or owner/repo with --filename FILE.gguf."""
    cfg = Settings.read()
    if model in cfg.aliases:
        raise typer.BadParameter("ID conflicts with alias")
    Registry().register(model, source, filename)
    if filename:
        pull(model)


@app.command()
def quantize(source: Path, output: Path, kind: str = "Q4_K_M"):
    """Quantize high precision GGUF weights to a separate file."""
    cfg = Settings.read()
    exe = binary(hardware(), cfg).with_name("llama-quantize" + (".exe" if os.name == "nt" else ""))
    if output.exists() or source.suffix.lower() != ".gguf" or output.suffix.lower() != ".gguf":
        raise typer.BadParameter("Choose an existing GGUF input and a new .gguf destination")
    if kind not in ("Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
        raise typer.BadParameter("Unsupported quantization")
    if shutil.disk_usage(output.parent).free < cfg.reserve_disk * GIB + source.stat().st_size:
        raise typer.BadParameter("Need room for a separate copy above the disk reserve")
    tmp = output.with_suffix(".partial.gguf")
    if tmp.exists() or tmp == output:
        raise typer.BadParameter("Choose a new output name")
    from .governor import CpuBudget

    if cfg.profile == "gaming":
        raise typer.BadParameter("Leave gaming mode before quantizing")

    async def convert():
        budget = CpuBudget(cfg.cpu_percent)
        try:
            proc = await budget.spawn(
                str(exe), str(source.resolve()), str(tmp.resolve()), kind, str(cfg.threads)
            )
            try:
                if await proc.wait():
                    raise typer.BadParameter("Quantization failed")
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
        finally:
            budget.close()

    asyncio.run(convert())
    tmp.rename(output)


@app.command()
def run(model: str):
    """Warm a model on the running server."""
    console.print(call("/admin/models/load", {"model": model}))


@app.command()
def chat(model: str = "fast"):
    """Interactive, streaming chat. Empty line ends the session."""
    messages = []
    while prompt := typer.prompt("You", default="", show_default=False):
        messages.append({"role": "user", "content": prompt})
        text = ""
        with httpx.stream(
            "POST",
            URL + "/v1/chat/completions",
            json={"model": model, "messages": messages, "stream": True, "priority": "interactive"},
            trust_env=False,
            timeout=330,
        ) as r:
            if r.is_error:
                raise typer.BadParameter(r.read().decode())
            for line in r.iter_lines():
                if line.startswith("data: ") and "[DONE]" not in line:
                    choices = json.loads(line[6:])["choices"]
                    if choices:
                        part = choices[0]["delta"].get("content") or ""
                        print(part, end="", flush=True)
                        text += part
        print()
        messages.append({"role": "assistant", "content": text})


@app.command()
def benchmark(
    model: str = "fast", runs: int = typer.Option(2, min=1, max=20), concurrency: str = "1,2,4,8"
):
    """Measure warm throughput at each allowed concurrency without overriding limits."""
    try:
        levels = list(dict.fromkeys(int(n) for n in concurrency.split(",")))
    except ValueError:
        levels = []
    if not levels or not all(1 <= n <= 8 for n in levels):
        raise typer.BadParameter("Use comma-separated levels from 1 to 8")
    cold = call("/admin/models/load", {"model": model})
    print(json.dumps(cold))

    async def measure():
        async with httpx.AsyncClient(base_url=URL, trust_env=False, timeout=330) as client:

            async def run(i):
                start = time.monotonic()
                first = None
                count = 0
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "priority": "maintenance",
                        "client_id": "benchmark",
                        "temperature": 0,
                        "max_tokens": 128,
                        "stream": True,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Test number {i}. List 100 animal species and their habitat, one per line.",
                            }
                        ],
                    },
                ) as res:
                    if res.is_error:
                        raise typer.BadParameter((await res.aread()).decode())
                    async for line in res.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        if line.endswith("[DONE]"):
                            break
                        msg = json.loads(line[6:])
                        if msg.get("error"):
                            raise typer.BadParameter("Benchmark interrupted")
                        for choice in msg.get("choices", []):
                            if choice.get("delta", {}).get("content"):
                                first = first or time.monotonic()
                        count = msg.get("timings", {}).get("predicted_n", count)
                        if msg.get("usage"):
                            count = msg["usage"].get("completion_tokens", count)
                return count, round((first - start) * 1000) if first else None

            for n in levels:
                if n > cold["slots"]:
                    print(json.dumps({"concurrency": n, "skipped": "above admitted slots"}))
                    continue
                for r in range(runs):
                    start = time.monotonic()
                    rows = await asyncio.gather(*(run(i + 1 + r * n) for i in range(n)))
                    elapsed = time.monotonic() - start
                    total = sum(x[0] for x in rows)
                    print(
                        json.dumps(
                            {
                                "concurrency": n,
                                "seconds": round(elapsed, 3),
                                "tokens": total,
                                "aggregate_tps": round(total / elapsed, 2) if total else None,
                                "first_token_ms": [x[1] for x in rows],
                            }
                        )
                    )

    asyncio.run(measure())


@app.command()
def profile(name: str):
    """Apply balanced, eco, performance or gaming. Gaming interrupts active requests."""
    console.print(call("/admin/profile", {"profile": name}))


@app.command()
def resources():
    data = call("/admin/resources")
    data.pop("history")
    console.print(data)


@app.command()
def workers():
    console.print(call("/admin/workers"))


@app.command()
def queue():
    console.print(call("/admin/queue"))


@app.command()
def cancel(request_id: str):
    if not request_id.isalnum():
        raise typer.BadParameter("Invalid request ID")
    console.print(call("/admin/requests/" + request_id + "/cancel", {}))


@app.command()
def release(gpu: bool = typer.Option(False, "--gpu")):
    """Interrupt GPU requests and prevent GPU loads until resume."""
    if not gpu:
        raise typer.BadParameter("Specify --gpu to interrupt active GPU work")
    console.print(call("/admin/release", {}))


@app.command()
def unload(all: bool = True):
    """Release the active worker."""
    console.print(call("/admin/models/unload", {}))


@app.command()
def ps():
    console.print(call("/admin/status"))


@app.command()
def remove(model: str):
    """Delete managed weights or unregister a local import."""
    console.print(call("/admin/models/remove", {"model": model}))


@app.command()
def pause(background: bool = False):
    console.print(call("/admin/pause" + ("?background=true" if background else ""), {}))


@app.command()
def resume():
    console.print(call("/admin/resume", {}))


@app.command()
def stop():
    console.print(call("/admin/stop", {}))


if __name__ == "__main__":
    app()
