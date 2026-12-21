# SolTTS

<p align="center">
  <img src="images/banner.png" alt="SolTTS" width="640">
</p>

English | [简体中文](README_zh.md)

SolTTS is a self-hosted text-to-speech engine built on ONNX Runtime and .NET 10. It runs converted GPT-SoVITS v2ProPlus ONNX models natively with no Python runtime dependency, and ships with a WebUI, HTTP API, CLI, and embeddable C# SDK.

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

The WebUI ships with the SolTTS app icon (favicon, PWA manifest, and Windows
executable icon), a dark/light theme, and English/Chinese language switching.

## Capabilities

- **Voice cloning**: synthesize speech from a short reference clip and transcript.
- **Low-latency streaming**: incremental audio streaming via HTTP (`audio/pcm`, 32 kHz `f32le`) and local playback.
- **Mixed-language G2P**: Chinese/English and Chinese/Japanese code-switching in the same utterance.
- **Emotion guidance**: 19-label emotion control via speaker-embedding direction vectors (`τ`), supporting weighted blends (e.g. `happy:0.6,shy:0.4`) and optional speaking-rate presets without emotional reference audio. See [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md).
- **Hybrid GPU acceleration**: runs the VITS vocoder on GPU via [onnxruntime-ggml](https://github.com/thewh1teagle/onnxruntime-ggml) (Vulkan on Windows/Linux, Metal on macOS) with automatic CPU fallback.
- **Built-in tooling**: WebUI for synthesis, voice/reference management, runtime settings, and GPT-SoVITS v2ProPlus model conversion, plus OpenAPI/Scalar API documentation.

> SolTTS currently provides V1 (ONNX) inference only. Legacy V2 configuration markers are ignored; macOS also uses V1.

## Quick Start

### Windows (Pre-built Release)

Pre-built self-contained packages are available on the [Releases](https://github.com/YRwuhu/SolTTS/releases) page. No .NET runtime installation is required.

1. Download and extract the Windows archive. Keep the `resources/` directory alongside the executables.
2. Start the server:

```powershell
.\sol-server.exe
```

3. Open the WebUI at <http://localhost:5000> (interactive API docs are available at <http://localhost:5000/scalar>).

### CLI

```bash
# Synthesize to a WAV file
sol-cli.exe -O out.wav -- "今天天气真好。"

# Stream directly to the default audio device
sol-cli.exe -s -- "今天天气真好。"

# Apply emotion guidance or weighted blends (English IDs, Chinese names, and aliases are accepted)
sol-cli.exe -e happy -a 0.35 -O happy.wav -- "今天天气真好呀。"
sol-cli.exe -e "happy:0.6,shy:0.4" -a 0.35 -O blend.wav -- "能和你一起走真开心。"
```

Running `sol-cli.exe` without text enters interactive mode, where you can switch voices (`/avatar`), references (`/ref`), emotions (`/emotion happy 0.3`), languages (`/langs zh,en`), and streaming mode (`/stream`). Run `sol-cli.exe --help` for the full option list.

### HTTP API

All endpoints live under `/api/tts`. Full schemas are served at `/scalar`.

```bash
# Full synthesis (returns audio/wav)
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气真好。","emotionId":"happy","emotionAlpha":0.3}' \
  -o out.wav

# Emotion blend
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"才、才不是特意等你的呢！","emotionId":"angry:0.4,shy:0.6","emotionAlpha":0.35}' \
  -o blend.wav

# Streaming synthesis (32 kHz mono float32 PCM, playable directly with ffplay)
ffplay -f f32le -ar 32000 -ac 1 \
  "http://localhost:5000/api/tts/predict-stream?text=今天天气真好&emotionId=happy&emotionAlpha=0.3"

# List loaded emotions and readiness status
curl http://localhost:5000/api/tts/emotions
```

Two-step streaming sessions (`POST /api/tts/stream/create` followed by `GET /api/tts/stream/{sessionId}`) are also available for browser clients that need JSON request payloads.

## Configuration

Runtime behavior is controlled by `config.yaml` (generated from [`config.template.yaml`](config.template.yaml)). Pass `-c <path>` to either `sol-server` or `sol-cli` to load an alternate file.

Commonly adjusted options:

| Key | Default | Description |
|---|---|---|
| `ResourcesDir` | `./resources` | Root directory containing models, G2P dictionaries, avatars, and emotion vectors. |
| `DefaultAvatarId` | `atri` | Default voice ID used when requests omit `avatarId`. |
| `UseVocoderGgml` | `true` | Offload `vits.onnx` to Vulkan/Metal via `onnxruntime_ggml`. Falls back to CPU if unavailable. |
| `UseNativeKvLayout` | `true` | Use pre-converted native-KV decoders (`*_kvlayout.onnx`) when present. |
| `ParallelSentenceDegree` | `3` | Max sentences decoded concurrently for non-streaming requests (`1` disables). |
| `VocoderRetriggerFactor` | `4.0` | Streaming vocoder retrigger growth factor (`1.2`–`4.0`). Higher values reduce redundant vocoder calls. |
| `UseEmotionControl` | `true` | Enable emotion vector injection (`EmotionVectorPath`, `EmotionAlpha`, `UseEmotionProsodyPresets`). |
| `UseNativeAudio` | `false` | Use the optional Rust `sol_audio` library for CLI playback DSP and ring buffering. |
| `G2P.Languages` | `["zh", "ja"]` | Active language pair (any two of `zh`, `en`, `ja`). |

See [`config.template.yaml`](config.template.yaml) for the complete reference.

## Building from Source

Requires the [.NET 10 SDK](https://dotnet.microsoft.com/download).

```bash
dotnet build SolTTS.sln -c Release
```

Self-contained publish scripts are provided for each platform:

```bash
./publish.ps1        # Windows (win-x64 -> publish/)
./publish-linux.sh   # Linux (linux-x64 -> publish-linux/)
./publish-mac.sh     # macOS (auto-detects arm64/x64 -> publish-mac-<arch>/)
```

### Additional Components

- **Model resources**: ONNX model weights are not tracked in git. Copy `resources/` from a release package or convert your own GPT-SoVITS v2ProPlus checkpoints (`.ckpt` / `.pth`) via the WebUI converter.
- **Model converter environment (Linux / macOS)**: Python is only needed if you use the built-in model converter. Run `./init-env.sh` (Linux) or `./init-env-mac.sh` (macOS) once to create `tools/converter/.venv`.
- **GPU vocoder plugin**: Windows builds bundle `SolTTS.Core/third_party/onnxruntime_ggml.dll`. For Linux/macOS or custom paths, see [SolTTS.Core/third_party/README.md](SolTTS.Core/third_party/README.md).
- **Optional Rust audio library**: Build `native/sol_audio` with Cargo if you want `UseNativeAudio: true`. See [native/sol_audio/README.md](native/sol_audio/README.md).
- **Docker**: A multi-stage `Dockerfile` is included at the repository root (expects a `resources-minimal/` directory in the build context and exposes port `5000`).

## Performance

Measured medians on a Ryzen 5 5500 (6C/12T) + Radeon RX 5500 XT with parallel sentence decoding, native KV layout, and the Vulkan GPU vocoder enabled:

| Workload | Median |
|---|---|
| Single short sentence (~4 s audio) | ~2.0 s |
| 3 sentences, non-streaming | ~2.4 s |
| Streaming time to first audio (TTFB) | ~0.55–0.59 s |
| Cold-start model load | ~7 s |

Detailed benchmarks, decoder profiling, and investigated trade-offs are documented in [docs/PERFORMANCE.md](docs/PERFORMANCE.md) and [docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md).

## Repository Layout

```text
SolTTS.Core/          V1 inference engine, G2P/BERT frontend, emotion controller, SDK
SolTTS.Web/           ASP.NET Core HTTP server, Scalar OpenAPI UI, and WebUI frontend
SolTTS.CLI/           Command-line and interactive synthesis client
SolTTS.Tests/         Unit tests (G2P, tone sandhi, emotion control, native audio)
native/sol_audio/     Optional Rust cdylib for real-time audio ring buffer and DSP primitives
tools/                Model conversion scripts, emotion vector extraction, and benchmark harnesses
docs/                 Technical documentation and benchmark reports
```

## Documentation

- [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md) — Emotion guidance architecture, 19-label reference, blending, decorrelation, and custom extraction
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md) — Benchmark summary, applied optimizations, and rejected experiments
- [docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md) — V1 semantic decoder profiling, KV-layout rewrite, and CPU vs. GPU analysis
- [docs/GPU_TRACK_PLAN.md](docs/GPU_TRACK_PLAN.md) — Feasibility analysis and staged design for GPU-resident decoder offload and multi-token verification
- [docs/ATRI_EMOTION_REPORT.md](docs/ATRI_EMOTION_REPORT.md) — ATRI corpus annotation and 19-label direction vector evaluation report
- [native/sol_audio/README.md](native/sol_audio/README.md) — Building and enabling the Rust audio primitives library

## License & Acknowledgements

Licensed under the [MIT License](LICENSE). Original work © 2026 Blackwood416; fork modifications © 2026 YRwuhu.

SolTTS is a fork of [AstraTTS](https://github.com/Blackwood416/AstraTTS), drawing on architectures and algorithms from [Genie-TTS](https://github.com/High-Logic/Genie-TTS) and [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS).
