# Runtime guide

## Configuration

Files live in `~/.local-inference` by default. Override the root with `INFERENCE_HOME` and the HTTP port with `INFERENCE_PORT` before starting the CLI and server. Settings saves config.toml. The model registry uses SQLite. Installations resume incomplete transfers when the host supports byte ranges. Use one installer at a time.

## Resource controls

Profiles apply immediately and persist in config.toml. They keep model aliases, context, GPU layer settings and the disk reserve. Switching to Gaming stops active work. Other profile changes and settings edits require an idle queue. Use Settings for custom limits after selecting a profile.

| Profile | CPU target | Thread budget | GPU slots | GPU models | VRAM target | RAM target | Idle unload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Balanced | 25% | 8 | 2 | 2 | 2.5 GiB | 20 GiB | 180 s |
| Eco | 12.5% | 4 | 1 | 1 | 4 GiB | 24 GiB | 30 s |
| Performance | 50% | 16 | 4 | 2 | 1.5 GiB | 12 GiB | Keep warm |
| Gaming | 6.25% | 2 | 0 | 0 | CPU only | 28 GiB | Keep CPU warm |

Preset threads are limited to physical cores. Preset RAM targets are capped at 40% of installed RAM. The legacy low profile maps to Eco. Default context is 8,192 tokens per slot. Default disk reserve is 10 GiB.

A model and all its aliases share a runtime. llama.cpp uses continuous batching with a separate KV cache per slot. The scheduler estimates memory for weights, context and compute buffers before launch, reduces slots to fit, then checks measured memory after loading. Large GGUFs can use a single hybrid slot. Forcing GPU layers limits automatic placement. The scheduler can unload idle models to make room. Active requests hold slots through the last streaming chunk. Memory targets are best effort. Another application may allocate memory faster than the monitor can react.

Managed Windows workers run below normal priority and share one CPU rate limit through a Job Object. If Windows denies the assignment, Resources reports an affinity fallback. Other platforms use thread limits and lower scheduling priority. The control applies to managed inference processes. An existing external voice service and the HTTP server are outside the limit. Standalone CLI quantization has a separate CPU budget. Avoid running it alongside inference. GPU utilization has no fixed ceiling. A busy GPU can still affect frame pacing, so switch to Gaming before latency-sensitive work.

The monitor samples roughly once a second. Windows GPU engine counters exclude managed worker processes. If attribution is unavailable, the engine checks total GPU load while its GPU jobs are idle. Apple Silicon uses the system memory budget. NVIDIA temperature and dedicated VRAM rules need nvidia-smi.

* After five seconds of competing GPU load at or above 40% or system CPU at or above 75%, the engine defers background work. CPU pressure lowers GPU admission to one request. GPU contention holds new GPU requests and unloads idle GPU workers.
* Falling below a memory target or reaching 80 °C also pauses background work. Active chat can finish. At 85 °C or below 1 GiB free GPU memory, the engine interrupts GPU jobs. Below 2 GiB available system memory it interrupts all jobs.
* Automatic pauses lift after 15 seconds of headroom. CPU recovery requires below 65%, GPU contention below three quarters of its threshold, temperature below 75 °C and free memory margins of 1 GiB RAM and 0.25 GiB VRAM. Manual pauses last until Resume or restart. Gaming persists until the profile changes.

### Queue and API

Send scheduling options in the JSON body of chat or embedding requests. These fields stay in the local service. A background client might use

```json
{"priority":"background","client_id":"batch","queue_timeout":20,"retryable":true}
```

Priority runs from realtime through interactive, normal, background and maintenance. The default is normal. Waiting work gains one priority level every 15 seconds. Clients take turns within a tier. Up to 32 requests can wait, with a default wait of 180 seconds. A foreground request blocked for two seconds can displace retryable background work. Streaming requests never opt in to that displacement. Manual and safety pauses can still interrupt streams. A deferred request returns HTTP 503 and a full queue returns 429. Clients should retry later if needed. The engine never replays interrupted output. Success headers include X-Request-ID and X-Queue-Ms.

Read /admin/resources, /admin/workers or /admin/queue to inspect usage without prompt text. POST /admin/requests/{id}/cancel to stop one request. POST /admin/pause?background=true, /admin/pause, /admin/release or /admin/resume to control admission. POST /admin/profile with a profile field to switch presets. Include X-Inference set to 1 on admin writes. The CLI equivalents include `inference workers`, `inference queue` and `inference cancel ID`.

### Parallel measurements

On a Windows RTX 3060 12 GB and Ryzen 9 5950X in Balanced, a short warm streaming benchmark with up to 128 output tokens measured median aggregate Qwen throughput of 96 tokens/s at one request and 188 tokens/s at two across three runs. A single Neutrino-2 run measured 61 and 103 tokens/s respectively. These figures vary with load, context and sampling. The benchmark skips concurrency above the worker's admitted slots.

### Runtime selection

Use `inference run MODEL` to warm a model. For CPU only, set GPU layers to zero and run `inference setup` to install the CPU runtime. Set `INFERENCE_LLAMA` or `INFERENCE_WHISPER` to a compatible native executable to override the release installer. Apple Silicon users should install whisper.cpp separately and place whisper-cli on PATH.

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

Earlier v0.1 single runs with 96 generated tokens on a Windows RTX 3060 12 GB and Ryzen 9 5950X. Wall-clock rates include request overhead. Warm responses use a second prompt. Actual performance varies with context size and competing GPU use.

| Model | First request | Warm request | Warm tokens/s |
| --- | ---: | ---: | ---: |
| Qwen3 4B Q4_K_M | 3.70 s | 1.22 s | 78.8 |
| Neutrino-2 | 14.53 s | 1.67 s | 57.4 |
| Inkling 2 Mini Q4_K_M | 19.91 s | 5.50 s | 17.5 |

The initial Inkling hybrid test used almost all available VRAM. The figures above use the additional 1.5 GiB hybrid margin, leaving 1,730 MiB free during the test. Re-run the benchmark to measure your configuration.
