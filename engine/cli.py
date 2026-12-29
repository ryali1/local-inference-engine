import json
import os
import shutil
import subprocess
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
    subprocess.run([str(exe), str(source.resolve()), str(tmp.resolve()), kind], check=True)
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
def benchmark(model: str = "fast", runs: int = typer.Option(2, min=1, max=20)):
    """Measure a cold prompt and subsequent warm requests."""
    call("/admin/models/unload", {})
    for i in range(runs):
        start = time.monotonic()
        data = call(
            "/v1/chat/completions",
            {
                "model": model,
                "temperature": 0,
                "max_tokens": 96,
                "messages": [
                    {
                        "role": "user",
                        "content": f"List ten facts about planet number {i % 8 + 1} in our solar system.",
                    }
                ],
            },
        )
        elapsed = time.monotonic() - start
        count = data.get("usage", {}).get("completion_tokens", 0)
        print(
            json.dumps(
                {
                    "model": data["model"],
                    "cold": i == 0,
                    "seconds": round(elapsed, 3),
                    "tokens": count,
                    "end_to_end_tps": round(count / elapsed, 2),
                    "stats": call("/admin/status")["stats"],
                }
            )
        )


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
def pause():
    console.print(call("/admin/pause", {}))


@app.command()
def resume():
    console.print(call("/admin/resume", {}))


@app.command()
def stop():
    console.print(call("/admin/stop", {}))


if __name__ == "__main__":
    app()
