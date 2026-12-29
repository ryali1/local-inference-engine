# Runtime guide

## Configuration

Files live in `~/.local-inference` by default. Override the root with `INFERENCE_HOME` and the HTTP port with `INFERENCE_PORT` before starting the CLI and server. Settings saves config.toml. The model registry uses SQLite. Installations resume incomplete transfers when the host supports byte ranges. Use one installer at a time.

Balanced mode targets 1.5 GiB free VRAM, 12 GiB free system memory, a 10 GiB disk reserve, 8,192 tokens, and a five-minute idle timeout. These are estimates for placement. Other processes and native runtimes can change memory consumption. Adjust reserves on smaller systems. Low mode adds GPU headroom and unloads after 30 seconds. Performance mode keeps the active model warm. Pause rejects queued jobs and frees the model after active work finishes.

Only one text or embedding model occupies the worker slot. Switching incurs another cold load. Use `inference run MODEL` to warm a model. For CPU only, set GPU layers to zero and run `inference setup` to install the CPU runtime. Set `INFERENCE_LLAMA` or `INFERENCE_WHISPER` to a compatible native executable to override the release installer. Apple Silicon users should install whisper.cpp separately and place whisper-cli on PATH.

For vision, place the exact matching projector at `models/<id>.mmproj.gguf` under the engine root and reload the model. Send OpenAI-style text and image_url content parts using inline base64 PNG or JPEG data. Vision is experimental.

## Fermion Neutrino-2

Review [Fermion's terms](https://huggingface.co/FermionResearch/Neutrino-2) and install the optional runtime separately for NVIDIA or Apple Silicon. Use the CUDA extra on Windows.

```sh
uv tool install --python 3.12 "fermion-research[cuda]==0.3.46"
uv run inference pull neutrino
```

Restart the engine with fermion on PATH, set INFERENCE_FERMION, or register the executable via `inference setup --fermion PATH`. The engine uses one conversation, compact KV and no speculative head. Fermion treats JSON instructions as prompts. The gateway validates the response. Benchmark the model on your own workload before relying on structured output.

## Local speech

Install Whisper via Models or `uv run inference pull whisper`. For [ZONOS3 Mini](https://github.com/Zyphra/ZONOS3-Mini), build the upstream ggml server separately with Rust, Git, CMake and a C++ compiler. The following commands use a CPU build on Windows. The executable path on single-configuration systems is usually build/zonos3-server.

```sh
git -c core.autocrlf=false clone https://github.com/Zyphra/ZONOS3-Mini.git zonos
git -C zonos checkout 9d9dfaae33f8b8303f22966e7b047fb976f261b2
git -C zonos -c core.autocrlf=false submodule update --init servers/ggml/ggml third_party/zyphra-textnorm
cmake -S zonos/servers/ggml -B zonos/build
cmake --build zonos/build --config Release --target zonos3-server
# Windows PowerShell with shared ggml libraries
Copy-Item zonos/build/bin/Release/*.dll zonos/build/Release/
uv run inference voice zonos/build/Release/zonos3-server.exe zonos/assets/default_voices
```

The voice command registers the executable and downloads a pinned backbone and decoder. The worker starts on demand and uses the default voice. Alternatively set INFERENCE_ZONOS_PORT to the port of an existing local ZONOS3 server. The external default is 1919. Request WAV for buffered playback or PCM for streaming 44.1 kHz audio.

The experimental WebSocket at /v1/realtime accepts one complete 16 kHz PCM16 mono WAV per binary message. It sends JSON events with type transcript and reply, then binary PCM chunks and a done event. A text frame cancels the current turn. A new binary frame replaces it. Each turn uses Whisper, fast and ZONOS3. This protocol is turn-based and independent of OpenAI Realtime.

## Measurements

Example single runs with 96 generated tokens on a Windows RTX 3060 12 GB and Ryzen 9 5950X. Wall-clock rates include request overhead. Warm responses use a second prompt. Actual performance varies with context size and competing GPU use.

| Model | First request | Warm request | Warm tokens/s |
| --- | ---: | ---: | ---: |
| Qwen3 4B Q4_K_M | 3.70 s | 1.22 s | 78.8 |
| Neutrino-2 | 14.53 s | 1.67 s | 57.4 |
| Inkling 2 Mini Q4_K_M | 19.91 s | 5.50 s | 17.5 |

The initial Inkling hybrid test used almost all available VRAM. The figures above use the additional 1.5 GiB hybrid margin, leaving 1,730 MiB free during the test. Re-run the benchmark to measure your configuration.
