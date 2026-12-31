# Performance & Optimization Log

All benchmarks in this document are medians measured on the following reference environment unless noted otherwise:

- **CPU / GPU**: AMD Ryzen 5 5500 (6C/12T), AMD Radeon RX 5500 XT 4 GB (Vulkan 1.3)
- **OS / Runtime**: Windows 10.0.26100, .NET 10, ONNX Runtime 1.31.1, `onnxruntime-ggml` 0.2.0

For detailed V1 semantic decoder profiling, kernel breakdowns, and GPU offload analysis, see [DECODER_BASELINE.md](DECODER_BASELINE.md) and [GPU_TRACK_PLAN.md](GPU_TRACK_PLAN.md).

## End-to-End Baseline

With the default V1 configuration (Vulkan GPU vocoder, native KV layout, parallel sentence decoding, `VocoderRetriggerFactor: 4.0`):

| Workload | Median |
|---|---|
| Single short sentence (~4 s audio) | ~2.0 s |
| 3 sentences, non-streaming | ~2.4 s |
| 3 sentences, streaming total | ~2.54 s |
| Streaming time to first audio (TTFB) | ~0.55–0.59 s |
| Cold-start model load | ~7.0 s |

## Applied Optimizations

### Vocoder & Streaming

| Optimization | Config / Implementation | Measured Impact |
|---|---|---|
| GPU vocoder via ggml/Vulkan | `UseVocoderGgml: true` | `vits.onnx` kernels ~5× faster; ~25% faster non-streaming end-to-end (RTF 0.77 → 0.52), ~2× faster streaming |
| Higher streaming retrigger factor | `VocoderRetriggerFactor: 4.0` (was `1.5`) | 3-sentence streaming total 3343 → 2539 ms (−24%), single-sentence TTFB 855 → 592 ms, vocoder calls 48 → 34 (vocoder time 9823 → 6599 ms) |
| Cross-sentence streaming overlap | `TtsEngineV1` pipeline | Starts decoding sentence *N+1* while sentence *N*'s vocoder runs; ~10% off multi-sentence streaming total |
| Event-driven vocoder wakeup | Semaphore signaling in streaming consumer | Replaces 5 ms `Task.Delay` polling loop, eliminating up to 5 ms of wakeup jitter per audio chunk |

### Semantic Decoder & Runtime

| Optimization | Config / Implementation | Measured Impact |
|---|---|---|
| Native KV cache layout | `UseNativeKvLayout: true` (`tools/converter/fuse_kv_layout.py`) | Cuts layout ops from 369 → 273 nodes; **1.16×** at `(iy=48, kv=96)`, **1.23×** at `(96, 160)`, **1.36×** at `(160, 320)` on the ATRI decoders (1.07–1.13× on earlier exports). Bit-identical logits, `y_emb`, all 48 KV caches (`maxdiff = 0.00e+00`), and rendered audio. Falls back automatically if `*_kvlayout.onnx` files are absent |
| ORT full graph optimization | `GraphOptimizationLevel: 2` | Fuses decoder graph from 1300 → 696 nodes (`DynamicQuantizeMatMul`, `SkipLayerNormalization`, `FusedMatMul`); identical token sequence across a 95-step rollout |
| Inter-op & spin-wait tuning | `InterOpNumThreads: 1`, `IntraOpAllowSpinning: true` | Measured on the native-KV decoder (12 interleaved rounds): `InterOpNumThreads=1` is ~4% faster than `0` (12.73 vs 13.29 ms); spin-wait is ~10% faster at `kv=160` (11.59 vs 12.83 ms) |
| Parallel sentence decoding | `ParallelSentenceDegree: 3` | 3-sentence non-streaming total ~3.5 s → ~2.4 s |
| Cached output tensor indices | `InferenceEngineV1` decode loop | Resolves output tensor indices once per session instead of ~50 linear `First(r => r.Name == …)` scans per decode step (~2,500 scans per sentence) |
| Retry & empty-output handling | `RunT2S` (`Inference.MaxRetries`) | Respects configured `MaxRetries` (previously hard-coded to 10), separates first-token EOS sampling noise (cap 12) from the formal budget, and retains the longest attempt so a late bad draw cannot collapse output to `0.00 s` |

### Frontend, Caching & Audio

| Optimization | Config / Implementation | Measured Impact |
|---|---|---|
| BERT feature cache | `UseBertCache: true` | Reuses aligned BERT features (256-entry FIFO cache), avoiding a ~280–390 ms forward pass on repeated text |
| Single-flatten BERT layout | `TtsEngineV1` frontend | Removes two array round-trip copies per request (`float[,] → 1-D` for reference BERT and `1-D → 2-D → 1-D` per sentence); reference BERT is flattened once and cached |
| Emotion `ge` cache | `(emotion, α) → (ge, ge_advanced)` cache | Skips `prompt_encoder` when switching back to a previously evaluated emotion/α |

## Investigated & Rejected Approaches

These experiments were benchmarked and intentionally left disabled or unshipped:

| Approach | Result | Reason |
|---|---|---|
| INT8 quantization of decoders | No-op | Shipped V1 decoders already use INT8 weights (`MatMulInteger` + `DynamicQuantizeLinear`) |
| INT4 weight-only quantization (`MatMulNBits`) | ~0.1× (9× slower) | ORT's CPU `MatMulNBits` kernel runs 100–112 ms/step vs 9–14 ms for INT8 on single-token matvecs |
| Whole-graph GPU decoder (ggml/Vulkan) | 0.2–0.3× | Claiming all 1301 nodes (via `ArgMax → TopK`) yields 25–43 ms/step vs 8–12 ms on CPU due to per-step KV host↔device copies and graph rebuilds |
| Partial GPU decoder (ggml `partial=1`) | ~0.93× (14.63 vs 15.71 ms) | Marginal step change; not worth the extra VRAM and copy complexity |
| DirectML GPU decoder | 0.2–0.4× | 24–60 ms/step vs 7–14 ms CPU; fixed launch overhead dominates single-token matvecs |
| `weights=q8_0` on GPU-offloaded decoder | Still slower than CPU | Reduces flush time (13.1 → 9.4 ms at `kv=32`) but does not close the gap |
| BERT on GPU (`UseBertGgml: true`) | 0.32× (294.0 vs 93.7 ms CPU) | `onnxruntime-ggml` v0.2.0 claims 0 nodes (`Gelu` ×22, `CastLike` ×66, `Sum` ×22 unsupported), adding plugin overhead on top of CPU execution |
| `roberta_noloop.py` on shipped BERT | Not applicable | Shipped `roberta.onnx` already uses vectorized `CumSum`/`Where`/`Slice` with no `Loop`/`SplitToSequence` nodes (93.7 ms CPU median) |
| CoreML on macOS (`UseCoreML: true`) | Slower than CPU | Subgraph partitioning and ANE↔CPU transfer overhead outweigh kernel gains for GPT-SoVITS graphs |
| Merging decode steps into ONNX `Loop` | 1.02× / 0.98× | Within measurement noise; loop overhead is not the bottleneck |
| Shortening decoder `iy` input | 15.36 → 15.25 ms | Within noise; the transformer only attends to the final query position |
| Incremental vocoding (new tokens only) | Infeasible | VITS `enc_p` attention and normalizing flow depend on the full semantic token sequence |
| `QLinearMatMul` fusion | Numerically invalid | `int8` output saturates the ±20,000 `int32` accumulators |
| Manual QKV `Split` fusion (`UseFusedQkvDecoder`) | Redundant at GOL 2 | ORT performs the same fusion automatically (both optimize to 696 nodes); script kept for GOL 0/1 only |
| High `IntraOpNumThreads` (8 or 12) | 0.71–0.85× | Thread fan-out overhead hurts small single-token matvecs; leave `IntraOpNumThreads: 0` |

## Bottleneck Summary

Single-sentence synthesis spends roughly 85% of its wall time in the autoregressive T2S decoder (~95 steps per sentence). On the shipped flat-KV graph, ORT profiling attributes **37.1%** of step time to `DynamicQuantizeMatMul` and **38.7%** to layout operators (`Transpose`, `Concat`, `Reshape`, `Unsqueeze`).

After eliminating 48 per-layer KV layout chains via `fuse_kv_layout.py`, a CPU decode step runs within ~10% of single-core DRAM read bandwidth for the 72.5 MiB weight set (~7.4 ms floor at `kv=1`, plus up to ~6 ms of KV streaming at `kv=320`). Because each step consists of 97 small single-token matvecs and crosses a 48-tensor KV boundary, neither additional CPU threads nor naive GPU offload improves latency. Further substantial speedups require either device-resident KV caches (eliminating per-step host↔device transfers) or multi-token verification per forward pass — both are analyzed in [DECODER_BASELINE.md](DECODER_BASELINE.md) and [GPU_TRACK_PLAN.md](GPU_TRACK_PLAN.md).

## ONNX Runtime 1.31.1 Upgrade (2026-12-31)

- `Microsoft.ML.OnnxRuntime` upgraded `1.30.0` → `1.31.1` (package-only; no DirectML package or per-graph thread default changes).
- `onnxruntime_ggml` v0.2.0 remains compatible: `tools/ggml_probe` on `resources/models_v1/atri/vits.onnx` reported a Vulkan GPU device (`Radeon RX 5500 XT`, `Vulkan0`), `1907/1907` nodes claimed and GPU-resident weights, with session ready in ~1.2 s and p50 step ~36.5 ms in the probe workload. No silent CPU fallback was observed in the plugin logs.
- Defaults (`IntraOpNumThreads: 0`, `InterOpNumThreads: 1`, `GraphOptimizationLevel: 2`, `UseVocoderGgml: true`) are unchanged.

## Streaming Retest Matrix

`tools/latency_bench` repeats and interleaves the current configuration with a chunk-size × vocoder-retrigger grid. It writes raw per-run first-chunk latency, p50/p95 inter-chunk interval, total time, audio duration, RTF and real-time rate to CSV, then reports p50/p95 summaries:

```powershell
dotnet run --project tools/latency_bench -c Release -- `
  --resources resources --n 10 `
  --chunk-sizes 12,16,22,32 --vfs 1.5,2,3,4 `
  --out artifacts/stream_bench.csv
```

The WebUI's `StreamingPreBufferChunks` is a client playback setting. Its stream panel counts playback gaps, so compare it with the same text, voice, server configuration and browser device. Backend chunk metrics and browser playback-gap counts measure different stages. No controlled browser pre-buffer comparison is recorded yet.

### Re-test (2026-12-05)

The V1 ATRI models were available on the reference PC (Ryzen 5 5500, RX 5500 XT 4 GB, Vulkan). The same Japanese text was synthesized in eight interleaved repetitions per setting. The gap column below is the p95 across each run's p95 inter-chunk interval; total time and RTF are per-run medians.

| Chunk / retrigger | First chunk p50 / p95 | Gap p95 | Median RTF | Median total |
|---|---:|---:|---:|---:|
| **22 / 4 (current)** | 847 / 1,162 ms | 2,134 ms | 0.595 | 5,471 ms |
| 22 / 2 | 814 / 1,140 ms | 1,278 ms | **0.565** | **4,900 ms** |
| 12 / 4 | **467** / 1,110 ms | 1,262 ms | 0.611 | 5,157 ms |
| 12 / 2 | 660 / **931** ms | **1,099** ms | 0.658 | 6,116 ms |

On this run, `(22,2)` improved every listed metric against the current setting, while `(12,4)` had the lowest median first-chunk latency and `(12,2)` had the lowest first-chunk p95 and gap p95 but a slower median RTF and total time. Treat `(22,2)` as the most promising next candidate, not a confirmed replacement: eight runs are still a small sample, and no controlled browser playback-gap or blind listening comparison has been completed. Raw per-run data is in [`artifacts/stream_retest.csv`](../artifacts/stream_retest.csv); earlier exploratory runs are retained as `stream_baseline.csv`, `stream_grid.csv`, and `stream_confirm.csv`.

Keep `StreamingChunkSize`, `VocoderRetriggerFactor`, and pre-buffer defaults unchanged until stable repeated baseline/candidate results meet the text-accuracy gate and the blind listening review improves the weighted score. The recorded backend matrix does not measure playback gaps in a browser, and therefore does not evaluate pre-buffer settings.
