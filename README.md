<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/YRwuhu/SolTTS@6df502d/images/banner_v2.png" alt="SolTTS – Local Voice. Your Expression." width="860">
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick Start</strong></a>
  &nbsp; · &nbsp;
  <a href="docs/ARCHITECTURE.md"><strong>Documentation</strong></a>
  &nbsp; · &nbsp;
  <a href="docs/API.md"><strong>API</strong></a>
  &nbsp; · &nbsp;
  <a href="https://github.com/YRwuhu/SolTTS/releases"><strong>Releases</strong></a>
</p>

<p align="center">
  <a href="https://github.com/YRwuhu/SolTTS/releases/latest"><img src="https://img.shields.io/github/v/release/YRwuhu/SolTTS?color=76bad9" alt="Release"></a>
  <a href="https://dotnet.microsoft.com/download"><img src="https://img.shields.io/badge/.NET-10.0-512BD4" alt=".NET 10"></a>
  <a href="https://github.com/YRwuhu/SolTTS/releases"><img src="https://img.shields.io/github/downloads/YRwuhu/SolTTS/total?color=76bad9" alt="Downloads"></a>
  <a href="https://github.com/YRwuhu/SolTTS/blob/master/LICENSE"><img src="https://img.shields.io/github/license/YRwuhu/SolTTS?color=green" alt="License"></a>
  <a href="https://deepwiki.com/YRwuhu/SolTTS"><img src="https://img.shields.io/badge/Ask-DeepWiki-007ec6" alt="Ask DeepWiki"></a>
</p>

---

<p align="center">SolTTS is a self-hosted text-to-speech engine built on <strong>ONNX Runtime and .NET 10</strong>, with a single V1 inference engine. It runs converted GPT-SoVITS ONNX models with no Python runtime dependency for inference, and ships with a WebUI, HTTP API, OpenAI-compatible API, batch API, CLI, and embeddable C# SDK.</p>

<p align="center">
  <a href="./README_zh.md">简体中文</a> ·
  <a href="./README_EN.md">English</a>
</p>

## Interface

<p align="center">
  <img src="images/webui_dark_theme.png" alt="SolTTS WebUI — Dashboard (dark)" width="720">
</p>

<p align="center">
  <img src="images/synthesis_lab_dark_theme.png" alt="SolTTS WebUI — Synthesis Lab" width="720">
</p>

<table>
  <tr>
    <td><img src="images/webui_light_theme.png" alt="Light theme dashboard" width="360"></td>
    <td><img src="images/voice_manager_dark_theme.png" alt="Voice Library" width="360"></td>
  </tr>
  <tr>
    <td><img src="images/control_center_dark_theme.png" alt="Control Center" width="360"></td>
    <td><img src="images/model_converter_dark_theme.png" alt="Model Converter" width="360"></td>
  </tr>
</table>

## Capabilities

- **V1 ONNX inference only**: one engine path (`TtsEngineV1` → `InferenceEngineV1`), ONNX Runtime 1.31.1, native KV layout decoders, parallel sentence decoding, and streaming cross-sentence overlap.
- **Voice cloning**: synthesize speech from a short reference clip and transcript.
- **Low-latency streaming**: bounded-channel streaming over HTTP (`audio/pcm`, 32 kHz `f32le`) and local playback, with cancellation-safe background tasks and capability-token streaming sessions.
- **Mixed-language G2P**: Chinese / English / Japanese code-switching, hardened normalization and G2P rules, custom dictionary language validation, and reference-audio G2P independent of request language filters.
- **BERT frontend**: span-aligned tokenization, 512-token sliding windows with 128-token overlap, and a span-aware feature cache.
- **Emotion guidance**: 19-label emotion control via speaker-embedding direction vectors (`τ`), weighted blends (`happy:0.6,shy:0.4`), and optional speaking-rate presets. See [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md).
- **Hybrid GPU vocoder**: runs the VITS vocoder on GPU via [onnxruntime-ggml](https://github.com/thewh1teagle/onnxruntime-ggml) (Vulkan on Windows/Linux, Metal on macOS) with automatic CPU fallback and diagnostics.
- **Production service layer**: request validation, deterministic 400/429/503 mapping, optional API keys/admin loopback guard, path confinement, CSP/DOM-safe WebUI, atomic config save, graceful shutdown, health/readiness/status probes.
- **Batch & OpenAI-compatible APIs**: `/api/tts/batch`, `/api/tts/batch/stream` (NDJSON), `/v1/audio/speech`, `/v1/models`.
- **Tooling**: WebUI for synthesis/voices/config, V1 model converter with fail-closed validation + manifest + verifier, and OpenAPI/Scalar docs at `/scalar`.

## Quick Start

### Windows (Pre-built Release)

Pre-built self-contained packages are available on the [Releases](https://github.com/YRwuhu/SolTTS/releases) page. No .NET runtime installation is required.

1. Download and extract the archive; keep `resources/` alongside the executables.
2. Start the server: `.\sol-server.exe`
3. Open the WebUI at <http://localhost:5000> (API docs at `/scalar`).

### CLI

```bash
sol-cli.exe -O out.wav -- "今天天气真好。"
sol-cli.exe -s -- "今天天气真好。"
sol-cli.exe -e happy -a 0.35 -O happy.wav -- "今天天气真好呀。"
sol-cli.exe --json --speed 1.1 --top-k 20 -O out.wav -- "今天天气真好。"
```

Running `sol-cli.exe` without text enters interactive mode (`/avatar`, `/ref`, `/emotion`, `/langs`, `/stream`, `/reload`, `/exit`). `--help` lists options; exit codes are `0` success, `1` runtime error, `2` invalid arguments, `130` cancelled.

### HTTP API

```bash
# Full synthesis (audio/wav)
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气真好。","emotionId":"happy","emotionAlpha":0.3}' \
  -o out.wav

# Streaming synthesis (32 kHz mono float32 PCM)
ffplay -f f32le -ar 32000 -ac 1 \
  "http://localhost:5000/api/tts/predict-stream?text=今天天气真好"

# Streaming session (returns capability token)
curl -X POST http://localhost:5000/api/tts/stream/create \
  -H "Content-Type: application/json" -d '{"text":"你好"}'

# Batch / OpenAI-compatible
curl -X POST http://localhost:5000/api/tts/batch -H "Content-Type: application/json" \
  -d '{"items":[{"text":"第一句"},{"text":"Second"}]}'
curl http://localhost:5000/v1/models
```

Full endpoint reference: [docs/API.md](docs/API.md), [docs/BATCH_API.md](docs/BATCH_API.md), [docs/OPENAI_API.md](docs/OPENAI_API.md).

## Configuration

Runtime behavior is controlled by `config.yaml` (generated from [`config.template.yaml`](config.template.yaml)). Pass `-c <path>` to `sol-server` or `sol-cli`.

| Key | Default | Description |
|---|---|---|
| `ResourcesDir` | `./resources` | Root for models, G2P dictionaries, avatars, emotion vectors. |
| `DefaultAvatarId` | `atri` | Default voice. |
| `UseVocoderGgml` | `true` | Offload `vits.onnx` to ggml/Vulkan/Metal with CPU fallback. |
| `UseNativeKvLayout` | `true` | Use matched `*_kvlayout.onnx` decoders when present. |
| `ParallelSentenceDegree` | `3` | Max sentences decoded concurrently (non-streaming). |
| `VocoderRetriggerFactor` | `4.0` | Streaming vocoder retrigger growth factor. |
| `SentencePauseMs` / `BoundaryFadeMs` | `0` / `0` | Optional sentence boundary pause/fade (upstream recommends `200` / `10`). |
| `PoolCapacity` / `MaxQueueDepth` / `QueueTimeoutMs` | `1` / `0` / `0` | Engine pool capacity and optional bounded wait queue (`0` = unbounded/unlimited). |
| `TtsApiKey` / `AdminApiKey` / `OpenAIApiKey` | empty | Optional API keys (env overrides: `SOLTTS_API_KEY`, `SOLTTS_ADMIN_API_KEY`, `SOLTTS_OPENAI_API_KEY`). |
| `G2P.Languages` | `["zh", "ja"]` | Active language pair (any two of `zh`, `en`, `ja`). |

See [`config.template.yaml`](config.template.yaml) and [docs/SECURITY.md](docs/SECURITY.md).

## Building from Source

Requires the [.NET 10 SDK](https://dotnet.microsoft.com/download).

```bash
dotnet build SolTTS.sln -c Release
dotnet test SolTTS.Tests/SolTTS.Tests.csproj -c Release
dotnet test SolTTS.Web.Tests/SolTTS.Web.Tests.csproj -c Release
dotnet test SolTTS.CLI.Tests/SolTTS.CLI.Tests.csproj -c Release
python -m unittest discover -s tools/converter/tests -v
```

Versioning is centralized in [`VERSION`](VERSION) + [`Directory.Build.props`](Directory.Build.props); `pack-release.sh` / `pack-mac-dmg.sh` read the same source.

Self-contained publish scripts: `./publish.ps1` (Windows), `./publish-linux.sh` (Linux), `./publish-mac.sh` (macOS).

- **Model resources**: ONNX weights are not tracked in git. Copy `resources/` from a release or convert checkpoints with the built-in V1 converter (see [docs/CONVERTER.md](docs/CONVERTER.md)).
- **Converter environment (Linux/macOS)**: `./init-env.sh` / `./init-env-mac.sh` creates `tools/converter/.venv`.
- **GPU vocoder plugin**: Windows bundles `SolTTS.Core/third_party/onnxruntime_ggml.dll`; see [SolTTS.Core/third_party/README.md](SolTTS.Core/third_party/README.md).
- **Docker**: multi-stage `Dockerfile` at the repo root; requires `--build-arg RESOURCES_DIR=resources-minimal`, runs non-root, exposes port 5000 with a `/healthz` healthcheck and `/app/resources` volume.

## Performance

Reference environment: Ryzen 5 5500 (6C/12T) + Radeon RX 5500 XT, ONNX Runtime 1.31.1, `onnxruntime-ggml` 0.2.0 (Vulkan). Upgrading ORT kept ggml registration on the Vulkan GPU (verified with `tools/ggml_probe`, `1907/1907` nodes claimed).

| Workload | Median |
|---|---|
| Single short sentence (~4 s audio) | ~2.0 s |
| 3 sentences, non-streaming | ~2.4 s |
| Streaming time to first audio (TTFB) | ~0.55–0.59 s |
| Cold-start model load | ~7 s |

Details and benchmark matrices: [docs/PERFORMANCE.md](docs/PERFORMANCE.md), [docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md).

## Repository Layout

```text
SolTTS.Core/          V1 engine, ONNX runtime, G2P/BERT frontend, emotion controller, SDK
SolTTS.Web/           ASP.NET Core server, auth/security middleware, WebUI, Scalar OpenAPI
SolTTS.CLI/           Command-line and interactive synthesis client
SolTTS.Tests/         Core unit tests (pool/SDK, audio, quality guard, G2P hardcases, emotion)
SolTTS.Web.Tests/     Web validation/auth/session/controller tests
SolTTS.CLI.Tests/     CLI option/exit-code tests
tools/                V1 converter/verifier, emotion tools, benchmark harnesses
docs/                 Architecture, API, security, batch, OpenAI, G2P, quality, converter docs
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — V1-only architecture, lifecycle, streaming, frontend
- [docs/API.md](docs/API.md) — HTTP endpoints, validation and errors
- [docs/SECURITY.md](docs/SECURITY.md) — API keys, path confinement, CSP/XSS, atomic config
- [docs/BATCH_API.md](docs/BATCH_API.md) / [docs/OPENAI_API.md](docs/OPENAI_API.md)
- [docs/G2P.md](docs/G2P.md) — G2P hardening, custom dictionary, reference G2P, BERT alignment
- [docs/QUALITY.md](docs/QUALITY.md) — QualityGuard, boundary settings, test/benchmark gates
- [docs/CONVERTER.md](docs/CONVERTER.md) — V1 converter, verifier, manifest, Web jobs
- [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md) — emotion guidance reference
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md) / [docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md)
- [docs/GPU_TRACK_PLAN.md](docs/GPU_TRACK_PLAN.md) / [docs/ATRI_EMOTION_REPORT.md](docs/ATRI_EMOTION_REPORT.md)

## License & Acknowledgements

Licensed under the [MIT License](LICENSE). Original work © 2026 Blackwood416; fork modifications © 2026 YRwuhu.

SolTTS is a fork of [AstraTTS](https://github.com/Blackwood416/AstraTTS), drawing on architectures and algorithms from [Genie-TTS](https://github.com/High-Logic/Genie-TTS) and [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS).
