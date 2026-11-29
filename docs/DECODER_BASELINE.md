# V1 Semantic Decoder Baseline & Bottleneck Analysis

This document records reproducible measurements for the V1 autoregressive T2S decoder (`t2s_stage_decoder`), covering CPU kernel profiles, the native KV-cache layout rewrite, GPU offload experiments (ggml/Vulkan and DirectML), and a Rust AVX2 matvec ceiling study.

- **Hardware**: AMD Ryzen 5 5500 (6C/12T), AMD Radeon RX 5500 XT 4 GB (Vulkan 1.3)
- **Software**: Windows 10.0.26100, .NET 10.0.401, ONNX Runtime 1.30.0 (CPU EP), `onnxruntime-ggml` 0.2.0 (Vulkan), DirectML tested on ORT 1.23

## Executive Summary

1. **CPU step time is dominated by quantized matvecs and layout operators.** On the stock flat-KV decoder, ORT profiling attributes **37.1%** of kernel time to `DynamicQuantizeMatMul` (97 per step) and **38.7%** to layout operators (`Transpose`, `Concat`, `Reshape`, `Unsqueeze`).
2. **Native KV layout delivers 1.07–1.36× on CPU with bit-identical outputs.** Storing `past_k_*` as `[1,16,32,S]` and `past_v_*` as `[1,16,S,32]` eliminates 48 per-layer `Reshape`+`Transpose` chains (`369 → 273` layout ops). It is enabled by default (`UseNativeKvLayout: true`) and falls back automatically when `*_kvlayout.onnx` files are absent.
3. **Naive GPU offload is 2–4× slower than CPU.** Rewriting 2 `ArgMax` nodes to `TopK(k=1)` lets `onnxruntime-ggml` claim 1301/1301 nodes (147.6 MiB resident weights), yet step latency is 25–43 ms (ggml) and 24–60 ms (DirectML) vs 7–14 ms on CPU. The GPU kernels themselves take ~3.8–4.5 ms; the rest is host-sampler flushes, graph rebuilds, and per-step host↔device copies across 48 KV tensors.
4. **Device-resident KV changes the GPU equation.** Dropping the 48 `present_*` host readbacks cuts the single-flush 2-output ggml body from 24–43 ms down to 7.8–8.9 ms (4.45 ms actual GPU compute). Reaching ~4–6 ms requires a Vulkan allocator + IOBinding in the plugin (see [GPU_TRACK_PLAN.md](GPU_TRACK_PLAN.md)).
5. **CPU alternatives have narrow ceilings.** After the native-KV rewrite, CPU sits within ~10% of single-core DRAM read bandwidth (~7.4 ms floor for 72.5 MiB INT8 weights at `kv=1`). ORT thread/arena sweeps yield no net gain on the flat decoder, INT4 `MatMulNBits` is 9× slower on single-token matvecs, and a full Rust AVX2 rewrite caps out at 1.05–1.3× realistic end-to-end speedup.

## Reproducing the Measurements

```bash
dotnet build SolTTS.sln -c Release

# Generate native-KV decoders (run once per voice directory)
python tools/converter/fuse_kv_layout.py \
  resources/models_v1/atri/t2s_stage_decoder.onnx \
  resources/models_v1/atri/t2s_stage_decoder_kvlayout.onnx
python tools/converter/fuse_kv_layout.py \
  resources/models_v1/atri/t2s_first_stage_decoder.onnx \
  resources/models_v1/atri/t2s_first_stage_decoder_kvlayout.onnx
python tools/converter/verify_kv_layout.py \
  resources/models_v1/atri/t2s_stage_decoder.onnx \
  resources/models_v1/atri/t2s_stage_decoder_kvlayout.onnx

# CPU / GPU single-step latency across KV lengths
dotnet run --project tools/decoder_bench -c Release -- \
  --model resources/models_v1/atri/t2s_stage_decoder.onnx --steps 60

# ORT kernel profile (writes onnxruntime_profile_*.json in cwd)
dotnet run --project tools/decoder_profile -c Release -- --kv 96 --iy 2 --steps 20

# ggml plugin graph-claim coverage and unsupported ops
dotnet run --project tools/ggml_probe -c Release -- \
  resources/models_v1/atri/t2s_stage_decoder.onnx 1

# Per-tensor host/device transfer cost at the KV boundary
dotnet run --project tools/xfer_probe -c Release
```

Converter utilities in `tools/converter/`:
- `fuse_kv_layout.py` & `verify_kv_layout.py`: production native-KV rewrite and verification.
- `rewrite_argmax_as_topk.py`, `export_decoder_body.py`, `drop_noop_layout.py`: experiment utilities kept to reproduce the GPU and layout studies.

## CPU Single-Step Baseline

Measured with `tools/decoder_bench` (60 steps after 8 warmup, GraphOptimizationLevel 2, 696 fused nodes):

| KV length | p50 (ms) | p95 (ms) |
|---|---:|---:|
| 32 | 8.05 | 9.73 |
| 96 | 9.45 | 10.99 |
| 160 | 10.72 | 13.24 |

In a full sentence rollout (KV 100–300, `iy` growing up to ~40), the average step reaches ~11–15.7 ms.

### Kernel Profile

`tools/decoder_profile` at `kv=96`, `iy=2`, 20 steps (ORT profiler serializes kernels, so percentages reflect relative share rather than unprofiled wall time):

| Kernel | Share | Calls / Step |
|---|---:|---:|
| `DynamicQuantizeMatMul` | 37.1% | 97 |
| `Transpose` | 14.3% | 121 |
| `Concat` | 10.5% | 51 |
| `Reshape` | 8.7% | 122 |
| `Unsqueeze` | 5.2% | 75 |
| `FusedMatMul` | 4.6% | 24 |
| `MatMul` | 3.8% | 24 |
| `SkipLayerNormalization` | 2.6% | 24 |
| `Split` | 2.5% | 24 |
| `LayerNormalization` | 2.2% | 24 |
| `Softmax` | 1.9% | 25 |
| `Add` | 1.9% | 25 |
| `Relu` | 1.8% | 24 |

The 97 `DynamicQuantizeMatMul` calls come from the 24-layer transformer's INT8 weight projections; layout ops (`Transpose` + `Concat` + `Reshape` + `Unsqueeze`) account for 38.7%.

### Session Option & Thread Sweeps

Measured on the flat-KV graph with `tools/runtime_ab` (10 interleaved rounds × 30 steps, median of per-round medians):

| Variant | Median (ms) | Relative |
|---|---:|---:|
| Baseline (`IntraOpNumThreads=0`) | 10.46 | 1.00× |
| `IntraOpNumThreads=3` | 10.40 | 1.01× |
| `IntraOpNumThreads=6` | 10.60 | 0.99× |
| `allow_spinning=1` | 10.41 | 1.01× |
| `no cpu arena` | 10.70 | 0.98× |
| `no memory pattern` | 11.29 | 0.93× |
| `allow_spinning=0` | 12.38 | 0.85× |

In 5-round sweeps, `IntraOpNumThreads=8` (0.85×) and `12` (0.71×) actively regress performance due to thread fan-out overhead on small matvecs. On the native-KV decoder (12 interleaved rounds at `kv=160`), `IntraOpAllowSpinning: true` yields ~10% improvement (11.59 vs 12.83 ms) and `InterOpNumThreads: 1` yields ~4% over `0` (12.73 vs 13.29 ms); both are now the defaults in `config.template.yaml`.

## Native KV-Cache Layout (`fuse_kv_layout.py`)

The exported decoder exchanges KV tensors in flat `[S, 1, 512]` form and reshapes/transposes them on every layer. `tools/converter/fuse_kv_layout.py` keeps the cache in attention-native layout (`past_k_*` as `[1, 16, 32, S]`, `past_v_*` as `[1, 16, S, 32]`):

| Model | Total Nodes | `Transpose` | `Unsqueeze` | Layout Ops Total |
|---|---:|---:|---:|---:|
| Flat KV (`_qkv`) | 1252 | 121 | 75 | 369 |
| Native KV (`_kvlayout`) | 1156 | 73 | 27 | 273 |

Because `InferenceEngineV1` feeds each step's `present_*` directly back as the next step's `past_*`, rewriting both `t2s_first_stage_decoder` and `t2s_stage_decoder` requires no host-side layout conversion.

Interleaved A/B comparison via `tools/kv_layout_ab` (7 rounds × 25 steps, median and per-round range, earlier flat export):

| Position | Flat p50 (ms) | Native p50 (ms) | Speedup |
|---|---:|---:|---:|
| `iy=2, kv=32` | 10.10 (9.0–11.5) | 8.91 (7.8–12.1) | 1.13× |
| `iy=16, kv=96` | 9.82 (9.5–9.9) | 8.68 (8.3–8.8) | 1.13× |
| `iy=48, kv=160` | 12.60 (12.2–14.4) | 11.22 (10.8–12.6) | 1.12× |
| `iy=96, kv=320` | 15.95 (15.8–19.8) | 14.94 (14.3–16.1) | 1.07× |

On the shipped ATRI decoders (which use a simplified `Reshape → Transpose` K chain without `Unsqueeze`), measured speedups are **1.16×** at `(iy=48, kv=96)`, **1.23×** at `(96, 160)`, and **1.36×** at `(160, 320)`.

Numerical equivalence (verified by `tools/converter/verify_kv_layout.py` and seeded `tools/audio_cmp`):
- Logits, `y_emb`, and all 48 KV caches: `maxdiff = 0.00e+00` across all tested `(seq, iy)` combinations.
- Full seeded synthesis: bit-identical audio (cosine `1.0`, max abs delta `0`, identical sample count).

### Post-Rewrite CPU Cost Breakdown

After removing the KV layout chains, step latency breaks down into three terms:

| Component | Cost | Source |
|---|---:|---|
| 72.5 MiB INT8 weights | 7.4–7.9 ms | `kv=1` step (`72.5 MiB / 7.4 ms ≈ 9.8 GB/s`) |
| KV cache stream (`kv=320`) | +6.1 ms | `tools/kv_traffic` |
| Dispatch & remaining layout | ~1–2 ms | Residual above bandwidth floor |

## GPU Offload Experiments

### Full-Graph Claim & Side-by-Side Latency

`tools/ggml_probe` shows that only 2 `ArgMax` nodes block whole-graph claiming in `onnxruntime-ggml` (`TopK`, `RandomNormalLike`, `ScatterElements`, and `GatherElements` already have host implementations in the plugin). Rewriting `ArgMax(x, axis, keepdims=0)` to `Squeeze(TopK(x, k=1, axis).indices, axes=[axis])` (`tools/converter/rewrite_argmax_as_topk.py`, verified exact with max diff `0.0`) achieves a full `1301/1301` claim (`147.6 MiB` resident weights).

Single-step p50 latency across providers (INT8 decoder, synthetic inputs):

| KV length | CPU (ORT 1.30) | ggml / Vulkan (full claim) | DirectML (ORT 1.23) |
|---|---:|---:|---:|
| 1 | 7.27 ms | — | 23.96 ms |
| 32 | 7.32 ms | 21.7 ms | 42.42 ms |
| 96 | 9.97 ms | 33.7 ms | 47.24 ms |
| 160 | 11.58 ms | 30.6 ms | 50.41 ms |
| 320 | 14.37 ms | 46.9 ms | 60.53 ms |

Notes:
- **DirectML** incurs 24 ms even at `kv=1` due to fixed dispatch overhead on 97 small single-token matvecs.
- **ggml full-graph** executes 4 host flushes per step because the sampling tail runs on host (`GatherElements`, `ScatterElements`, `Less`, `TopK`), forcing repeated graph rebuilds (`emit_ms`), `ggml_gallocr_alloc_graph`, and host readbacks.
- **ggml `partial=1`** (20–32 ms) and **`weights=q8_0`** (13.1 → 9.4 ms per flush at `kv=32`) remain slower than CPU.
- **ONNX `Loop` model** (`t2s_stage_decoder_loop.onnx`) runs 1.02×/0.98× on CPU and does not help GPU because `onnxruntime-ggml` executes `Loop` bodies via its host interpreter.

### Transfer & Readback Decomposition

Transfer overhead scales with tensor count as well as bytes (`tools/xfer_probe`, 15.7 MB each way through the ggml plugin):

| Shape | p50 |
|---|---:|
| Single `[48, 160, 1, 512]` tensor | 12.33 ms |
| 48 separate `[160, 1, 512]` tensors | 26.24 ms |

Packing 48 KV tensors into one tensor is **not** a shortcut on ORT's own CPU path (`tools/kv_pack_probe`: 0.70–0.92× slower at `kv=96..320`), because ORT already amortizes graph I/O while packing adds copy overhead.

However, removing the sampler (`tools/converter/export_decoder_body.py`, 1 flush/step) and omitting the 48 `present_*` host readbacks isolates the true GPU compute floor:

| Body Variant (ggml/Vulkan) | KV=32 | KV=96 | KV=160 | KV=320 |
|---|---:|---:|---:|---:|
| 50 outputs (30.4 MiB KV readback) | 24.7 ms | 37.4 ms | 34.0 ms | 43.2 ms |
| 2 outputs (324 KiB readback) | 10.7 ms | 16.3 ms | 7.8 ms | 8.9 ms |

Breakdown of the 8.9 ms 2-output step (native KV):

| Component | Time (ms) | Mitigation |
|---|---:|---|
| ggml kernel execution | 4.45 | Compute floor for 1-token forward |
| `ggml_gallocr_alloc_graph` | 1.45 | Persistent allocations (Stage C/D) |
| ORT kernel-context + dispatch | 1.42 | IOBinding (partial) |
| ggml graph emit (per `Run`) | 1.25 | Cached `ggml_cgraph` / command buffer (Stage D) |
| KV upload (sticky hit, 640 B) | 0.32 | Device-resident buffers (Stage C) |
| ORT `ReadInputs`/`WriteOutputs` | 0.08 | IOBinding |

Eliminating the 14–34 ms KV bus traffic via a plugin Vulkan allocator + `OrtIoBinding` is therefore the primary prerequisite for a competitive GPU decoder (estimated 4–6 ms/step). See [GPU_TRACK_PLAN.md](GPU_TRACK_PLAN.md) for the full design.

## Other Evaluated Alternatives

### Hand-Written Rust AVX2 Matvecs (`tools/rust_probe`)

Benchmarking 97 INT8 matvecs of the exact decoder dimensions (72.5 MiB weights) in Rust AVX2 vs ORT:

| Implementation | p50 | Effective Bandwidth |
|---|---:|---:|
| ORT INT8 (full decoder step) | 7.40 ms | 9.8 GB/s |
| Rust AVX2 matvecs (1 thread) | 4.89 ms | 14.5 GB/s |
| Rust AVX2 matvecs (12 threads) | 8.05 ms | 8.8 GB/s |

Single-threaded AVX2 runs the matvecs ~1.5× faster, while multi-threading degrades performance (confirming single-core DRAM saturation). Because matvecs represent ~66% of a step and the remaining ~2.5 ms covers LayerNorm, Softmax, RoPE, QKV splitting, KV concat, activation quantization, and sampling, a full Rust decoder rewrite lands at **1.05–1.3×** end-to-end — insufficient return for maintaining a second inference engine.

### INT4 Weight-Only Quantization (`tools/nbits_probe`)

ORT's CPU `MatMulNBits` kernel runs at **100–112 ms/step** across the 97 single-token matvecs (~9× slower than INT8).

### Summary of Tracks

| Track | Measured / Estimated Ceiling | Status |
|---|---|---|
| Native KV cache layout | 1.07–1.36× | **Shipped** (`UseNativeKvLayout: true`) |
| Device-resident GPU decoder (IOBinding + fixed KV) | ~1.3–2.5× (4–6 ms est.) | Designed in [GPU_TRACK_PLAN.md](GPU_TRACK_PLAN.md) |
| Multi-token verification (CPU/GPU) | 1.8–2.4× at 50–70% acceptance | Blocked on per-tensor `DynamicQuantizeLinear` scale drift |
| Full Rust decoder rewrite | 1.05–1.3× | Not pursued |
| Naive GPU offload (ggml / DirectML) | 0.2–0.4× | Rejected |
| INT4 weights (`MatMulNBits`) | ~0.1× | Rejected |
| Static activation quantization (`QLinearMatMul`) | 1.05×, numerically wrong | Rejected |
| Identity transpose removal (`drop_noop_layout.py`) | 1.00–1.02× (noise) | Not pursued |

## Verification & Harness Notes

- **Always pin `RandomNormalLike` seeds across fresh sessions.** An unseeded A-vs-A comparison of the same model produces cosine similarity ~0.86. Use `tools/audio_cmp` (which creates a fresh `InferenceSession` per render) and verify a bit-identical A-vs-A control before evaluating A-vs-B changes. Do not use `tools/audio_regression` as a deterministic gate.
- **Verify EP graph claim counts.** When changing input tensor ranks (e.g. flat vs native KV), confirm `claimed N of N` in `ORT_GGML_LOG=debug` before trusting GPU timings; a rank mismatch causes ORT to fall back silently to CPU.
- **Check values, not just shapes, in layout passes.** A `(2,1,0)` transpose on equal-extent axes preserves tensor shape while reordering data (`drop_noop_layout.py` validates values). Similarly, `ArgMax → Squeeze(TopK)` must pin the squeeze axis explicitly.
