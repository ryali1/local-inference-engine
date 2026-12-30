import hashlib
import json
import platform
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

import httpx

from .config import GIB, ROOT, placement

# title, source, revision, file, bytes, SHA-256, terms, capability
CATALOG = {
    "neutrino": (
        "Neutrino-2 · Inkling",
        "FermionResearch/Neutrino-2",
        "1c3d929300a9c4629a469b33ca6c247f81939990",
        *(
            (
                "neutrino-2-mac.weights",
                4841920896,
                "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2",
            )
            if platform.system() == "Darwin"
            else (
                "neutrino-2-server.weights",
                4795427584,
                "6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be",
            )
        ),
        "See Fermion terms",
        "chat",
    ),
    "qwen": (
        "Qwen3 4B Instruct",
        "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "a06e946bb6b655725eafa393f4a9745d460374c9",
        "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        2497281120,
        "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
        "Apache-2.0",
        "chat",
    ),
    "gemma": (
        "Gemma 3 4B IT",
        "unsloth/gemma-3-4b-it-GGUF",
        "5a3566e716d80f709ed7b79817eaf7733d2a1fce",
        "gemma-3-4b-it-Q4_K_M.gguf",
        2489894016,
        "04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19",
        "Gemma terms",
        "chat",
    ),
    "inkling": (
        "Inkling 2 Mini",
        "InterpreticAI/Inkling-2-Mini-GGUF",
        "08d0a6612d4f4383c5268eb6a9836c9192e63072",
        "Inkling-2-Mini-Q4_K_M.gguf",
        17478094208,
        "15510e6daa2092fa272a1fb0341d57a3b4536a1c1db80ebea724d3ec78eadc65",
        "Apache-2.0",
        "chat",
    ),
    "minilm": (
        "MiniLM L6 v2",
        "second-state/All-MiniLM-L6-v2-Embedding-GGUF",
        "544f204f2eaa2d71361ffc74d6df7170285b286a",
        "all-MiniLM-L6-v2-Q8_0.gguf",
        25008064,
        "263215c3cadd6e16740741a7624ab4cbb6c8e777688bd5331ecfbf5681c2f8ed",
        "Apache-2.0",
        "embedding",
    ),
    "whisper": (
        "Whisper Small",
        "ggerganov/whisper.cpp",
        "5359861c739e955e79d9a303bcbc70fb988958b1",
        "ggml-small.bin",
        487601967,
        "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
        "MIT",
        "transcription",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, dest, size, sha, cfg, progress=lambda *args: None, extra=0):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    if start > size:
        start = 0

    def check(need):
        if shutil.disk_usage(dest.parent).free < cfg.reserve_disk * GIB + need + extra:
            raise ValueError("Insufficient disk space after the configured reserve")

    check(size - start)
    if start < size:
        with httpx.stream(
            "GET",
            url,
            headers={"Range": f"bytes={start}-", "Accept-Encoding": "identity"}
            if start
            else {"Accept-Encoding": "identity"},
            follow_redirects=True,
            timeout=90,
        ) as r:
            r.raise_for_status()
            if r.status_code == 200:
                start = 0
                check(size)
            elif not r.headers.get("content-range", "").startswith(f"bytes {start}-"):
                raise ValueError("Invalid resumed download range")
            with part.open("ab" if start else "wb") as f:
                for buf in r.iter_bytes(1024 * 1024):
                    if f.tell() + len(buf) > size:
                        raise ValueError("Unexpected file size")
                    f.write(buf)
                    progress(f.tell(), size)
    if part.stat().st_size != size:
        raise ValueError("Incomplete download. Retry to resume.")
    progress(size, size)
    if digest(part) != sha:
        part.unlink()
        raise ValueError("Checksum mismatch. Discarded partial download.")
    part.replace(dest)


class Registry:
    def __init__(self):
        self.db = ROOT / "registry.sqlite"
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY, spec TEXT, path TEXT)")

    def all(self):
        result = {
            k: (
                v,
                ROOT
                / "models"
                / (v[3] if k == "neutrino" else k + (".bin" if k == "whisper" else ".gguf")),
            )
            for k, v in CATALOG.items()
        }
        with closing(sqlite3.connect(self.db)) as db:
            for k, spec, path in db.execute("SELECT * FROM models"):
                result[k] = (json.loads(spec), Path(path))
        return result

    def list(self, hw, cfg):
        return [
            {
                "id": k,
                "title": s[0],
                "repo": s[1],
                "revision": s[2],
                "filename": s[3],
                "size": s[4],
                "sha256": s[5],
                "license": s[6],
                "kind": s[7],
                "installed": p.is_file() and p.stat().st_size == s[4],
                "fit": "GPU required"
                if k == "neutrino" and (cfg.cpu_only or hw["backend"] == "cpu")
                else "CPU"
                if s[7] != "chat"
                else placement(s[4] / GIB, hw, cfg),
                "downloadable": bool(s[1]),
            }
            for k, (s, p) in self.all().items()
        ]

    def resolve(self, name, cfg):
        key = cfg.aliases.get(name, name)
        if key not in self.all():
            raise ValueError("Unknown model")
        s, p = self.all()[key]
        if not p.is_file() or p.stat().st_size != s[4]:
            raise ValueError(f"Install {key} first")
        return key, s, p

    def register(self, key, source, filename=None):
        if not re.fullmatch("[a-z0-9][a-z0-9_-]{0,47}", key) or key in self.all():
            raise ValueError("Choose a unique lowercase id")
        if filename:
            if (
                not re.fullmatch(r"[\w.-]+/[\w.-]+", source)
                or not re.fullmatch(r"[\w./-]+\.gguf", filename)
                or ".." in source + filename
            ):
                raise ValueError("Expected owner/repo and a GGUF filename")
            r = httpx.get(
                f"https://huggingface.co/api/models/{source}?blobs=true",
                timeout=30,
                follow_redirects=True,
            )
            r.raise_for_status()
            data = r.json()
            item = next(
                (x for x in data["siblings"] if x["rfilename"] == filename and "lfs" in x), None
            )
            if not item:
                raise ValueError("No matching file with published SHA-256")
            spec = [
                key,
                source,
                data["sha"],
                filename,
                item["size"],
                item["lfs"]["sha256"],
                data.get("cardData", {}).get("license", "See model card"),
                "chat",
            ]
            path = ROOT / "models" / (key + ".gguf")
        else:
            path = Path(source).expanduser().resolve(strict=True)
            with path.open("rb") as f:
                if path.suffix.lower() != ".gguf" or f.read(4) != b"GGUF":
                    raise ValueError("Expected GGUF weights")
            spec = [key, "", "local", path.name, path.stat().st_size, digest(path), "Local", "chat"]
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("INSERT INTO models VALUES(?,?,?)", (key, json.dumps(spec), str(path)))
            db.commit()

    def pull(self, key, cfg, progress=lambda *a: None):
        if key not in self.all():
            raise ValueError("Unknown model")
        s, p = self.all()[key]
        if p.exists():
            if digest(p) != s[5]:
                raise ValueError("Existing file failed verification")
            return
        if not s[1]:
            raise ValueError("Local file missing")
        download(
            f"https://huggingface.co/{s[1]}/resolve/{s[2]}/{quote(s[3])}", p, s[4], s[5], cfg, progress
        )

    def remove(self, key):
        s, p = self.all()[key]
        if s[1] and p.parent == ROOT / "models":
            p.unlink(missing_ok=True)
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("DELETE FROM models WHERE id=?", (key,))
            db.commit()
