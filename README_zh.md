<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/YRwuhu/SolTTS@6df502d/images/banner_v2.png" alt="SolTTS – Local Voice. Your Expression." width="860">
</p>

<p align="center">
  <a href="#快速开始"><strong>快速开始</strong></a>
  &nbsp; · &nbsp;
  <a href="docs/ARCHITECTURE.md"><strong>文档</strong></a>
  &nbsp; · &nbsp;
  <a href="docs/API.md"><strong>API</strong></a>
  &nbsp; · &nbsp;
  <a href="https://github.com/YRwuhu/SolTTS/releases"><strong>发布版本</strong></a>
</p>

<p align="center">
  <a href="https://github.com/YRwuhu/SolTTS/releases/latest"><img src="https://img.shields.io/github/v/release/YRwuhu/SolTTS?color=76bad9" alt="Release"></a>
  <a href="https://dotnet.microsoft.com/download"><img src="https://img.shields.io/badge/.NET-10.0-512BD4" alt=".NET 10"></a>
  <a href="https://github.com/YRwuhu/SolTTS/releases"><img src="https://img.shields.io/github/downloads/YRwuhu/SolTTS/total?color=76bad9" alt="Downloads"></a>
  <a href="https://github.com/YRwuhu/SolTTS/blob/master/LICENSE"><img src="https://img.shields.io/github/license/YRwuhu/SolTTS?color=green" alt="License"></a>
  <a href="https://deepwiki.com/YRwuhu/SolTTS"><img src="https://img.shields.io/badge/Ask-DeepWiki-007ec6" alt="Ask DeepWiki"></a>
</p>

---

<p align="center">SolTTS 是一个基于 <strong>ONNX Runtime 和 .NET 10</strong> 的自托管语音合成引擎，仅包含单一 V1 推理引擎。它直接运行转换后的 GPT-SoVITS ONNX 模型，推理阶段不依赖 Python，并提供 WebUI、HTTP API、OpenAI 兼容 API、批处理 API、命令行工具和可嵌入的 C# SDK。</p>

<p align="center">
  <a href="./README_zh.md">简体中文</a> ·
  <a href="./README_EN.md">English</a>
</p>

## 界面

<p align="center">
  <img src="images/webui_dark_theme.png" alt="SolTTS WebUI — Dashboard (dark)" width="720">
</p>

<p align="center">
  <img src="images/synthesis_lab_dark_theme.png" alt="SolTTS WebUI — Synthesis Lab" width="720">
</p>

## 能力

- **仅 V1 ONNX 推理**：唯一推理路径 `TtsEngineV1` → `InferenceEngineV1`，ONNX Runtime 1.31.1，支持 native KV 布局解码器、并行句解码和流式跨句重叠。
- **音色克隆**：使用短参考音频与文本克隆音色。
- **低延迟流式**：有界 Channel 流式输出（`audio/pcm`，32 kHz `f32le`）与本地播放；后台任务可取消并在租约归还前等待收尾；流式会话使用能力 token。
- **混合语种 G2P**：中/英/日混合、强化后的文本规范化与 G2P 规则、自定义词典语种校验，参考音频 G2P 与请求语种过滤解耦。
- **BERT 前端**：基于 offset 的 span 对齐、超过 512 token 的滑动窗口（128 overlap）、包含 span 的特征缓存。
- **情感控制**：19 类情感向量 `τ`、加权混合（如 `happy:0.6,shy:0.4`）和可选语速预设。见 [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md)。
- **混合 GPU 声码器**：通过 [onnxruntime-ggml](https://github.com/thewh1teagle/onnxruntime-ggml)（Windows/Linux Vulkan，macOS Metal）加速 VITS 声码器，失败自动回退 CPU。
- **服务层加固**：请求校验、确定性 400/429/503 映射、可选 API Key 与管理端点回环限制、路径根目录约束、CSP 与 DOM 安全 WebUI、原子配置保存、优雅关闭、健康/就绪/状态探针。
- **批处理与 OpenAI 兼容**：`/api/tts/batch`、`/api/tts/batch/stream`（NDJSON）、`/v1/audio/speech`、`/v1/models`。
- **工具链**：WebUI 合成/音色/配置管理；V1 模型转换器（fail-closed 校验、manifest、验证器）；`/scalar` OpenAPI 文档。

## 快速开始

### Windows 发布包

从 [Releases](https://github.com/YRwuhu/SolTTS/releases) 下载自包含压缩包，保持 `resources/` 与可执行文件同级，运行 `.\sol-server.exe`，访问 <http://localhost:5000>（API 文档 `/scalar`）。

### CLI

```bash
sol-cli.exe -O out.wav -- "今天天气真好。"
sol-cli.exe -s -- "今天天气真好。"
sol-cli.exe -e happy -a 0.35 -O happy.wav -- "今天天气真好呀。"
sol-cli.exe --json --speed 1.1 --top-k 20 -O out.wav -- "今天天气真好。"
```

不带文本运行进入交互模式（`/avatar`、`/ref`、`/emotion`、`/langs`、`/stream`、`/reload`、`/exit`）。退出码：`0` 成功、`1` 运行错误、`2` 参数错误、`130` 取消。

### HTTP API

```bash
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气真好。","emotionId":"happy","emotionAlpha":0.3}' \
  -o out.wav

ffplay -f f32le -ar 32000 -ac 1 \
  "http://localhost:5000/api/tts/predict-stream?text=今天天气真好"
```

完整接口见 [docs/API.md](docs/API.md)、[docs/BATCH_API.md](docs/BATCH_API.md)、[docs/OPENAI_API.md](docs/OPENAI_API.md)。

## 配置

配置文件为 `config.yaml`（由 [`config.template.yaml`](config.template.yaml) 生成），可用 `-c <path>` 指定。常用项：

| 键 | 默认 | 说明 |
|---|---|---|
| `ResourcesDir` | `./resources` | 模型、G2P 词典、音色、情感向量根目录。 |
| `UseVocoderGgml` | `true` | VITS 声码器使用 ggml/Vulkan/Metal，失败回退 CPU。 |
| `UseNativeKvLayout` | `true` | 存在成对 `*_kvlayout.onnx` 时启用 native KV 解码器。 |
| `ParallelSentenceDegree` | `3` | 非流式并行句解码上限。 |
| `VocoderRetriggerFactor` | `4.0` | 流式声码器重触发增长因子。 |
| `SentencePauseMs` / `BoundaryFadeMs` | `0` / `0` | 句边界静音/淡入淡出（上游建议 `200` / `10`）。 |
| `PoolCapacity` / `MaxQueueDepth` / `QueueTimeoutMs` | `1` / `0` / `0` | 引擎池容量与可选有界等待队列（`0` 表示不限）。 |
| `TtsApiKey` / `AdminApiKey` / `OpenAIApiKey` | 空 | 可选 API Key（环境变量：`SOLTTS_API_KEY`、`SOLTTS_ADMIN_API_KEY`、`SOLTTS_OPENAI_API_KEY`）。 |
| `G2P.Languages` | `["zh", "ja"]` | 允许语种（`zh`/`en`/`ja` 中最多两项）。 |

详见 [`config.template.yaml`](config.template.yaml) 与 [docs/SECURITY.md](docs/SECURITY.md)。

## 从源码构建

需要 [.NET 10 SDK](https://dotnet.microsoft.com/download)。

```bash
dotnet build SolTTS.sln -c Release
dotnet test SolTTS.Tests/SolTTS.Tests.csproj -c Release
dotnet test SolTTS.Web.Tests/SolTTS.Web.Tests.csproj -c Release
dotnet test SolTTS.CLI.Tests/SolTTS.CLI.Tests.csproj -c Release
python -m unittest discover -s tools/converter/tests -v
```

版本号统一来源于 [`VERSION`](VERSION) 与 [`Directory.Build.props`](Directory.Build.props)；`pack-release.sh` / `pack-mac-dmg.sh` 读取同一来源。

发布脚本：`./publish.ps1`（Windows）、`./publish-linux.sh`（Linux）、`./publish-mac.sh`（macOS）。

- **模型资源**：ONNX 权重不纳入 Git；可从 Release 复制 `resources/`，或用内置 V1 转换器从 checkpoint 生成（见 [docs/CONVERTER.md](docs/CONVERTER.md)）。
- **Docker**：仓库根目录 `Dockerfile` 需要 `--build-arg RESOURCES_DIR=resources-minimal`，非 root 运行，暴露 5000 端口，含 `/healthz` 健康检查和 `/app/resources` 卷。

## 性能

参考环境：Ryzen 5 5500 + Radeon RX 5500 XT，ONNX Runtime 1.31.1，`onnxruntime-ggml` 0.2.0（Vulkan，升级后已验证 1907/1907 节点全部由 GPU 后端 claim）。

| 场景 | 中位数 |
|---|---|
| 单短句（约 4 s 音频） | ~2.0 s |
| 3 句非流式 | ~2.4 s |
| 流式首包 TTFB | ~0.55–0.59 s |
| 冷启动加载 | ~7 s |

更多数据：[docs/PERFORMANCE.md](docs/PERFORMANCE.md)、[docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md)。

## 文档

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — V1 架构、生命周期、流式、前端
- [docs/API.md](docs/API.md) — HTTP 接口、校验与错误语义
- [docs/SECURITY.md](docs/SECURITY.md) — API Key、路径约束、CSP/XSS、原子配置
- [docs/BATCH_API.md](docs/BATCH_API.md) / [docs/OPENAI_API.md](docs/OPENAI_API.md)
- [docs/G2P.md](docs/G2P.md) — G2P、自定义词典、参考 G2P、BERT 对齐
- [docs/QUALITY.md](docs/QUALITY.md) — QualityGuard、边界设置、测试与基准门禁
- [docs/CONVERTER.md](docs/CONVERTER.md) — V1 转换器、验证器、manifest、Web 任务
- [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md) — 情感控制
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md) / [docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md)

## 许可与致谢

MIT License。原始工作 © 2026 Blackwood416；分支修改 © 2026 YRwuhu。

SolTTS Fork 自 [AstraTTS](https://github.com/Blackwood416/AstraTTS)，架构与算法参考 [Genie-TTS](https://github.com/High-Logic/Genie-TTS) 与 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)。
