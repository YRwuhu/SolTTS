# SolTTS

<p align="center">
  <img src="images/banner.png" alt="SolTTS" width="640">
</p>

[English](README.md) | 简体中文

SolTTS 是一个基于 ONNX Runtime 和 .NET 10 的本地语音合成（TTS）引擎，运行转换后的 GPT-SoVITS v2ProPlus ONNX 模型，推理阶段不依赖 Python 环境。项目提供 WebUI、HTTP API、命令行工具和可嵌入的 C# SDK。

## 界面展示

<p align="center">
  <img src="images/webui_dark_theme.png" alt="SolTTS WebUI 仪表盘（深色）" width="720">
</p>

<p align="center">
  <img src="images/synthesis_lab_dark_theme.png" alt="SolTTS WebUI 合成实验室" width="720">
</p>

<table>
  <tr>
    <td><img src="images/webui_light_theme.png" alt="浅色主题仪表盘" width="360"></td>
    <td><img src="images/voice_manager_dark_theme.png" alt="音色库" width="360"></td>
  </tr>
  <tr>
    <td><img src="images/control_center_dark_theme.png" alt="控制中心" width="360"></td>
    <td><img src="images/model_converter_dark_theme.png" alt="模型转换" width="360"></td>
  </tr>
</table>

WebUI 内置 SolTTS 应用图标（favicon、PWA manifest 与 Windows 可执行文件图标）、深浅色主题以及中英文切换。

## 功能特性

- **音色克隆**：通过一段简短的参考音频及其对应文本，克隆指定音色。
- **低延迟流式合成**：支持通过 HTTP（`audio/pcm`，32 kHz 单声道 `f32le`）或本地播放器流式输出音频。
- **多语种混读**：支持中英、中日混合文本的 G2P 处理与连读。
- **情感控制**：基于说话人嵌入空间方向向量（`τ`）的 19 类情感引导，无需准备对应情绪的参考音频，支持加权混合（如 `happy:0.6,shy:0.4`）与可选语速联动。详见 [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md)。
- **混合 GPU 加速**：通过 [onnxruntime-ggml](https://github.com/thewh1teagle/onnxruntime-ggml) 将 VITS 声码器卸载至 GPU（Windows/Linux 走 Vulkan，macOS 走 Metal），不可用时自动回退 CPU。
- **开箱即用的工具链**：内置 WebUI（合成实验室、音色与参考音频管理、参数配置、GPT-SoVITS v2ProPlus 模型转换）以及 Scalar OpenAPI 接口文档。

> 当前仅提供 V1（ONNX）推理。旧配置中的 V2 标记会被忽略；macOS 同样使用 V1。

## 快速开始

### Windows 预编译包

可在 [Releases](https://github.com/YRwuhu/SolTTS/releases) 下载自包含的 Windows 整合包，无需预先安装 .NET 运行时。

1. 解压压缩包，保持 `resources/` 目录与可执行文件位于同一目录。
2. 启动服务：

```powershell
.\sol-server.exe
```

3. 浏览器访问 <http://localhost:5000> 使用 WebUI，交互式 API 文档位于 <http://localhost:5000/scalar>。

### 命令行（CLI）

```bash
# 合成并保存为 WAV 文件
sol-cli.exe -O out.wav -- "今天天气真好。"

# 直接流式播放到默认音频设备
sol-cli.exe -s -- "今天天气真好。"

# 指定情感或加权混合（同时支持英文 ID、中文名和兼容别名）
sol-cli.exe -e happy -a 0.35 -O happy.wav -- "今天天气真好呀。"
sol-cli.exe -e "happy:0.6,shy:0.4" -a 0.35 -O blend.wav -- "能和你一起走真开心。"
```

不传文本参数直接运行 `sol-cli.exe` 会进入交互模式，可通过 `/avatar`、`/ref`、`/emotion happy 0.3`、`/langs zh,en`、`/stream` 等命令动态切换参数。完整参数见 `sol-cli.exe --help`。

### HTTP API

所有接口位于 `/api/tts` 下，完整字段定义可访问 `/scalar` 查看。

```bash
# 整句合成（返回 audio/wav）
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气真好。","emotionId":"happy","emotionAlpha":0.3}' \
  -o out.wav

# 情感加权混合
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"才、才不是特意等你的呢！","emotionId":"angry:0.4,shy:0.6","emotionAlpha":0.35}' \
  -o blend.wav

# 流式合成（返回 32 kHz 单声道 float32 PCM，可直接交由 ffplay 播放）
ffplay -f f32le -ar 32000 -ac 1 \
  "http://localhost:5000/api/tts/predict-stream?text=今天天气真好&emotionId=happy&emotionAlpha=0.3"

# 查询当前已加载的 19 类情感及可用状态
curl http://localhost:5000/api/tts/emotions
```

浏览器端如需通过 JSON 请求体发起流式合成，可使用两段式会话接口：`POST /api/tts/stream/create` 创建会话，再通过 `GET /api/tts/stream/{sessionId}` 拉取音频流。

## 配置说明

运行参数由 `config.yaml` 控制（模板见 [`config.template.yaml`](config.template.yaml)），启动 `sol-server` 或 `sol-cli` 时均可通过 `-c <路径>` 指定配置文件。

常用配置项：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `ResourcesDir` | `./resources` | 模型、G2P 词典、音色参考音频及情感向量的根目录 |
| `DefaultAvatarId` | `atri` | 请求未指定 `avatarId` 时使用的默认音色 |
| `UseVocoderGgml` | `true` | 通过 `onnxruntime_ggml` 将 `vits.onnx` 放到 GPU 运行，不可用时自动回退 CPU |
| `UseNativeKvLayout` | `true` | 优先加载原生 KV 布局解码器（`*_kvlayout.onnx`） |
| `ParallelSentenceDegree` | `3` | 非流式多句合成的最大并行解码句数（设为 `1` 关闭） |
| `VocoderRetriggerFactor` | `4.0` | 流式声码器重触发阈值增长因子（`1.2`–`4.0`），越高越能减少重复计算 |
| `UseEmotionControl` | `true` | 启用情感向量注入（配合 `EmotionVectorPath`、`EmotionAlpha`、`UseEmotionProsodyPresets`） |
| `UseNativeAudio` | `false` | 启用可选的 Rust `sol_audio` 库处理 CLI 实时播放环形缓冲与 DSP |
| `G2P.Languages` | `["zh", "ja"]` | 启用的语种组合（从 `zh`、`en`、`ja` 中任选两种） |

完整配置项和调优注释见 [`config.template.yaml`](config.template.yaml)。

## 从源码构建

需要 [.NET 10 SDK](https://dotnet.microsoft.com/download)。

```bash
dotnet build SolTTS.sln -c Release
```

仓库提供了各平台的自包含发布脚本：

```bash
./publish.ps1        # Windows (win-x64 -> publish/)
./publish-linux.sh   # Linux (linux-x64 -> publish-linux/)
./publish-mac.sh     # macOS (自动识别 arm64/x64 -> publish-mac-<arch>/)
```

### 附加组件说明

- **模型资源**：ONNX 权重文件不纳入 Git 跟踪。可从 Release 压缩包复制 `resources/`，或通过 WebUI 的模型转换功能从 GPT-SoVITS v2ProPlus 权重（`.ckpt` / `.pth`）自行转换。
- **模型转换环境（Linux / macOS）**：仅在使用模型转换器时需要 Python。运行一次 `./init-env.sh`（Linux）或 `./init-env-mac.sh`（macOS）即可创建 `tools/converter/.venv`。
- **GPU 声码器插件**：Windows 构建默认携带 `SolTTS.Core/third_party/onnxruntime_ggml.dll`；Linux/macOS 下载方式和环境变量配置见 [SolTTS.Core/third_party/README.md](SolTTS.Core/third_party/README.md)。
- **可选 Rust 音频库**：如需开启 `UseNativeAudio: true`，需先用 Cargo 编译 `native/sol_audio`，见 [native/sol_audio/README.md](native/sol_audio/README.md)。
- **Docker**：根目录提供多阶段构建的 `Dockerfile`（构建上下文需包含 `resources-minimal/`，默认暴露 `5000` 端口）。

## 性能数据

以下为 Ryzen 5 5500（6C/12T）+ Radeon RX 5500 XT 上开启并行句解码、原生 KV 布局与 Vulkan GPU 声码器后的实测中位数：

| 场景 | 中位数耗时 |
|---|---|
| 单条短句（约 4 秒音频） | ~2.0 s |
| 三句连续文本（非流式） | ~2.4 s |
| 流式首包出声延迟（TTFB） | ~0.55–0.59 s |
| 冷启动模型加载 | ~7 s |

完整的优化记录、解码器瓶颈分析与对照实验见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md) 和 [docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md)。

## 目录结构

```text
SolTTS.Core/          V1 推理引擎、G2P/BERT 前端、情感控制与 C# SDK
SolTTS.Web/           ASP.NET Core 服务端、Scalar OpenAPI 文档与 WebUI 前端
SolTTS.CLI/           命令行与交互式合成客户端
SolTTS.Tests/         单元测试（G2P、变调、情感控制、Native Audio）
native/sol_audio/     可选 Rust 动态库，提供实时音频环形缓冲与 DSP 原语
tools/                模型转换脚本、情感向量提取工具与性能基准工具
docs/                 技术文档与性能/实验报告
```

## 相关文档

- [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md) — 情感控制原理、19 类标签说明、混合与去相关、向量提取流程
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md) — 性能基准汇总、已落地优化与未采纳方案记录
- [docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md) — V1 语义解码器算子剖析、KV 布局重写与 CPU/GPU 对比
- [docs/GPU_TRACK_PLAN.md](docs/GPU_TRACK_PLAN.md) — 解码器 GPU 常驻与多 Token 验证方案的可行性分析与分阶段设计
- [docs/ATRI_EMOTION_REPORT.md](docs/ATRI_EMOTION_REPORT.md) — ATRI 语料标注与 19 类情感方向向量评估报告
- [native/sol_audio/README.md](native/sol_audio/README.md) — Rust 实时音频原语库构建与启用说明

## 许可证与致谢

本项目基于 [MIT License](LICENSE) 开源。原始代码版权归 © 2026 Blackwood416，Fork 修改部分版权归 © 2026 YRwuhu。

SolTTS Fork 自 [AstraTTS](https://github.com/Blackwood416/AstraTTS)，架构与算法参考了 [Genie-TTS](https://github.com/High-Logic/Genie-TTS) 与 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)。
