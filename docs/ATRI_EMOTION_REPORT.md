# ATRI 19 类情感语料标注与方向向量评估报告

本报告记录 SolTTS 内置 19 类情感方向向量（`resources/emotion_vectors/`）的语料标注统计、单说话人差分提取结果、留出验证指标以及主成分去相关处理效果。情感控制的运行时用法见 [EMOTION_CONTROL.md](EMOTION_CONTROL.md)。

- **语料规模**：ATRI 单说话人日语语料，2,222 条 48 kHz 单声道 WAV（总时长约 2 小时 26 分钟）
- **标签体系**：`tools/emotion_annotation/emotions.json`（v1.0.0，19 类，以 `calm` 为基线）
- **向量维度**：20,480 维 `speaker_encoder.onnx` 说话人嵌入（`sv_emb`）

## 1. 语料标注统计

标注流程由 `tools/emotion_annotation/` 下的可断点续跑管线完成，使用多模态模型（`qwen3.8-omni-flash` 903 条、`qwen3-omni-flash` 868 条、`qwen3.5-omni-plus` 451 条）对原始音频直接打标。

| 指标 | 数值 |
|---|---:|
| 总样本数 | 2,222 |
| 已标注 | 2,222（100%） |
| 标记待复核 | 301（13.5%） |
| 无可辨认人声 | 62 |
| 使用日文转写辅助上下文 | 1,130（50.9%） |

在引入日文台词转写（`esd.list`）作为辅助上下文时，提示词明确规定：**台词仅用于理解语境与意图，情绪类别与强弱以声音表现为准，声文冲突时以声音为准**。该约束使平静基线样本从早期无转写时的 15 条提升至 277 条，显著改善了差分基线的稳定性。

### 类别分布

| 类别 | ID | 样本数 | 占比 |
|---|---|---:|---:|
| 高兴 | `happy` | 353 | 15.9% |
| 害羞 | `shy` | 288 | 13.0% |
| 平静（基线） | `calm` | 277 | 12.5% |
| 调皮 | `playful` | 166 | 7.5% |
| 惊讶 | `surprised` | 161 | 7.2% |
| 无奈 | `helpless` | 149 | 6.7% |
| 心动 | `lovestruck` | 147 | 6.6% |
| 兴奋 | `excited` | 132 | 5.9% |
| 疑惑 | `confused` | 100 | 4.5% |
| 哭泣 | `crying` | 94 | 4.2% |
| 担心 | `worried` | 81 | 3.6% |
| 自信 | `confident` | 54 | 2.4% |
| 认真 | `serious` | 48 | 2.2% |
| 慌张 | `flustered` | 45 | 2.0% |
| 生气 | `angry` | 43 | 1.9% |
| 紧张 | `nervous` | 41 | 1.8% |
| 厌恶 | `disgust` | 22 | 1.0% |
| 害怕 | `fearful` | 13 | 0.6% |
| 难为情 | `embarrassed` | 8 | 0.4% |

## 2. 方向向量提取与稳定性评估

使用 `tools/emotion/extract_tau_atri.py` 按单说话人基线差分提取 18 个非平静方向向量：

```text
τ_e = mean_i(x_e^i) − mean_j(x_calm^j)
```

评估采用**按章节分组的留出验证**（避免同一剧情场景相邻台词泄漏）与 **40 轮 Bootstrap 稳定性检验**。样本过少或方向一致性过低的类别自动标记为 `experimental`。

| 类别 | 参与提取样本 | 状态 | 留出余弦 | Bootstrap | 备注 |
|---|---:|---|---:|---:|---|
| `happy` | 242 | `ready` | 0.922 | 0.99 | — |
| `shy` | 194 | `ready` | 0.908 | 0.99 | — |
| `playful` | 137 | `ready` | 0.868 | 0.99 | — |
| `lovestruck` | 129 | `ready` | 0.614 | 0.99 | — |
| `excited` | 96 | `ready` | 0.943 | 1.00 | — |
| `helpless` | 80 | `experimental` | 0.769 | 0.98 | 方向一致性偏低（0.30） |
| `confused` | 74 | `ready` | 0.587 | 0.98 | — |
| `crying` | 70 | `ready` | 0.906 | 1.00 | — |
| `surprised` | 58 | `ready` | 0.944 | 0.99 | — |
| `worried` | 57 | `ready` | 0.751 | 0.98 | — |
| `confident` | 42 | `ready` | 0.798 | 0.98 | — |
| `serious` | 38 | `experimental` | 0.353 | 0.92 | 方向一致性偏低（0.23） |
| `angry` | 37 | `ready` | — | 0.99 | 章节分布集中，未计算留出 |
| `flustered` | 37 | `ready` | 0.871 | 0.99 | — |
| `nervous` | 28 | `ready` | 0.727 | 0.98 | — |
| `disgust` | 14 | `experimental` | — | 0.94 | 低样本量 |
| `fearful` | 7 | `experimental` | — | 0.97 | 低样本量 |
| `embarrassed` | 5 | `experimental` | — | 0.97 | 低样本量 |

最终 19 类全部可加载：1 个基线（`calm`）、13 个 `ready`、5 个 `experimental`。

### 数据规模对留出余弦的影响

同一套提取脚本在不同标注阶段下的留出余弦对比：

| 类别 | 903 条 | 1,680 条 | 2,222 条 |
|---|---:|---:|---:|
| `happy` | 0.539 | 0.914 | 0.922 |
| `excited` | 0.718 | 0.949 | 0.943 |
| `shy` | 0.131 | 0.903 | 0.908 |
| `confused` | 0.395 | 0.260 | 0.587 |
| `serious` | — | 0.466 | 0.353 |

样本量增加显著提升了多数情绪的跨章节泛化能力；但 `serious` 这类在声学上与“平静 / 自信”高度重叠的类别，单纯扩充样本仍难以收敛出独立方向。

## 3. 方向共线性与 PC1 去相关

原始单说话人方向向量在说话人嵌入空间中共享一个强烈的唤醒度/响度主轴：13 个 `ready` 类别的第一主成分（PC1）解释了 **75.6%** 的能量，两两平均余弦相似度高达 **+0.673**：

| 方向对 | 原始余弦 |
|---|---:|
| `flustered` ~ `excited` | 0.973 |
| `happy` ~ `playful` | 0.957 |
| `shy` ~ `lovestruck` | 0.940 |
| `happy` ~ `excited` | 0.939 |
| `excited` ~ `playful` | 0.936 |
| `flustered` ~ `playful` | 0.931 |
| `happy` ~ `crying` | 0.736 |

通过 `tools/emotion/decorrelate_tau.py` 对 `ready` 类别拟合 PC1 并在 `β = 0.70` 强度下衰减该公共主轴、重新单位化后：

- 13 个 `ready` 类别的平均两两余弦由 **+0.673** 降至 **+0.175**；
- `happy` ~ `crying` 余弦由 **+0.736** 降至 **−0.084**；
- 端到端合成（`α = 0.3`）的声学差分相关性同步分离：`happy`–`crying` 由 +0.758 降至 +0.379，`crying`–`excited` 由 +0.774 降至 +0.366，同时音色相似度维持在 `0.87`–`0.93`。

当前发布的 `resources/emotion_vectors/` 使用 `β = 0.70` 去相关版本。

## 4. 已知局限与后续方向

1. **相近高唤醒类仍有重叠**：`β = 0.70` 衰减改善了整体区分度，但未强行正交化（避免损伤单一情绪强度），语义接近的类别（如 `excited` / `flustered` / `playful`）在听感上仍存在相近之处。
2. **单说话人迁移未验证**：方向向量全部来自 ATRI 单一音色，缺少跨说话人配对来剥离说话人特有习惯，迁移到其他音色时需单独测试并调整 `α`。
3. **缺少系统主观盲听**：目前验证覆盖了向量加载、`ge` 注入敏感度、F0/时长变化及跨章节留出稳定性，尚未进行大规模双盲主观听测。
4. **稀缺类别样本不足**：`fearful`（7）、`embarrassed`（5）、`disgust`（14）受限于原语料分布，可靠性有限，已在 API 中标记为 `experimental`。

## 5. 相关工具路径

| 路径 | 用途 |
|---|---|
| `tools/emotion_annotation/` | 19 类标注 Schema、多模态标注脚本与断点续跑驱动 |
| `tools/emotion/extract_tau_atri.py` | ATRI 单说话人基线差分提取与留出/Bootstrap 验证 |
| `tools/emotion/decorrelate_tau.py` | PC1 主轴衰减去相关（`β = 0.70`） |
| `tools/emotion/install_emotion_vectors.py` | 候选向量包校验与安装脚本 |
| `resources/emotion_vectors/` | 当前随包发布的 19 类方向向量与 `manifest.json` |
