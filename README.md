# Local Inference Engine

Run models on your own computer from a dashboard, terminal, or OpenAI client. Install a model once and use it offline. One local service handles switching, queueing, streaming and unloading.

## Start here

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Then run

```sh
git clone https://github.com/ryali1/local-inference-engine
cd local-inference-engine
uv run --python 3.12 inference start
```

Open [the dashboard](http://127.0.0.1:1234), go to **Models**, and install **Qwen3 4B Instruct**. This downloads about 2.5 GB of weights plus the platform runtime. Click **Chat** and send a message. The dashboard ships with the Python package. Node is only needed to edit it.

![Dashboard showing a loaded model, utilization, memory and storage](docs/dashboard.png)

Prefer the terminal? Leave the server running and open a second terminal in the project.

```sh
uv run inference doctor
uv run inference list
uv run inference pull qwen
uv run inference chat --model fast
uv run inference benchmark --model qwen
uv run inference pause
uv run inference resume
uv run inference stop
```

Use `start --no-browser` for a headless server. Windows x64 uses CUDA when an NVIDIA card is detected. CPU builds are available for Windows and Linux x64. The native Apple Silicon path uses Metal. Hardware validation so far covers Windows with a 12 GB RTX 3060. See [setup and limitations](docs/runtime.md) for Mac, audio, vision, and alternative runtimes.

## Choose a model

| ID | Use | Download | Runtime |
| --- | --- | ---: | --- |
| qwen | Fast conversation, verification | 2.50 GB | llama.cpp |
| gemma | Writing | 2.49 GB | llama.cpp |
| inkling | Inkling 2 Mini Q4_K_M | 17.48 GB | llama.cpp with RAM offload |
| neutrino | Compressed Inkling 2 Mini | 4.80 GB on NVIDIA | Optional Fermion |
| minilm | Embeddings | 25 MB | llama.cpp on CPU |
| whisper | Transcription | 488 MB | whisper.cpp |
| zonos | Streaming speech | 1.12 GB | Optional ZONOS3 Mini |

The `fast` and `checker` aliases default to Qwen, `writer` to Gemma and `reasoning` to Inkling. Change them in Settings. Model licenses and runtime terms apply separately. Review the linked model card in the catalog before installing. No weights ship in this repository.

## Use the API

Install the OpenAI Python client in your application. The local server ignores the placeholder key.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="local")
answer = client.chat.completions.create(
    model="fast",
    messages=[{"role": "user", "content": "Explain a solar eclipse in one sentence."}],
)
print(answer.choices[0].message.content)
```

| Route | Behavior |
| --- | --- |
| GET /v1/models | Installed IDs, aliases, SHA-256 and revision |
| POST /v1/chat/completions | Messages, sampling, SSE or non-streaming JSON schema |
| POST /v1/embeddings | Single string or batch with model minilm |
| POST /v1/audio/transcriptions | Multipart WAV, 16 kHz mono PCM16 |
| POST /v1/audio/speech | Local ZONOS3, WAV or streaming PCM |
| WS /v1/realtime | Experimental turn-based audio protocol described in the runtime guide |
| GET /health and /admin/status | Readiness, hardware, settings, live queue and models |

A validated JSON request must set `stream=false`. Invalid or truncated structured answers return HTTP 502. Send `priority` as `interactive`, `normal`, or `background` via the client's `extra_body`. Only the documented subset is supported. No external inference fallback, telemetry, or saved chat history.

## Bring your own model

```sh
uv run inference add local-chat /path/to/model.gguf
uv run inference add custom owner/repository --filename file.gguf
uv run inference quantize full-precision.gguf smaller.gguf --kind Q4_K_M
uv run inference add smaller smaller.gguf
```

Use trusted single-file GGUF models. The Hugging Face importer records the resolved commit and checksum. Local imports reference the original file in place. Removing an import leaves that file intact. Quantization requires a compatible high precision input and a new output path. Avoid repeated quantization. Fermion weights require their own runtime.

## Contribute

See [CONTRIBUTING.md](CONTRIBUTING.md) for the architecture and test commands and [SECURITY.md](SECURITY.md) for deployment boundaries. Original code is licensed under Apache-2.0. Bundled frontend notices are in [THIRD_PARTY.txt](THIRD_PARTY.txt).
