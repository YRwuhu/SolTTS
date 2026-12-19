# GPU Decoder Offload & Multi-Token Verification: Design & Feasibility

This document specifies the staged engineering plan and blocking constraints for two decoder optimization tracks:

1. **Device-resident GPU decoder** (eliminating per-step KV host↔device copies via fixed-shape KV + Vulkan allocator + `OrtIoBinding`).
2. **Multi-token verification** (amortizing weight reads and GPU launch overhead across `K` positions per forward).

Every benchmark below is labeled **measured** or **estimated**. Each stage defines a hard verification gate before committing to the next stage.

- **Hardware / Software**: Ryzen 5 5500, Radeon RX 5500 XT 4 GB (Vulkan 1.3), Windows 10.0.26100, .NET 10.0.401, ONNX Runtime 1.30.0, `onnxruntime-ggml` 0.2.0 (ORT headers `v1.29.0`, ggml `v0.22.0`).

## 1. Baseline Measurements & Constraints

| Metric | Value | Source |
|---|---|---|
| ggml kernel execution (1-token 2-output body, native KV) | **4.0–5.0 ms** | `ORT_GGML_LOG=debug` `compute_ms` (measured) |
| Same graph: `emit_ms` + `alloc_ms` per step | **1.1–3.5 + 1.4–3.6 ms** | Debug log (measured) |
| Same graph: end-to-end | **7.6–7.8 ms** plugin / 10.5 ms wall | Debug log (measured) |
| 50-output body (30.4 MiB KV readback) | **45–52 ms** | Debug log (measured) |
| KV upload penalty when content changes every step | **+4 ms** at `kv=160` (15.8 vs 11.9 ms) | Interleaved bench (measured) |
| `sticky` cache threshold (`MIN_BYTES = 256 KiB`) | `kv=96`: 0 hits (50 uploads, 9.2 MiB); `kv=128`: 49 hits (1 upload) | Debug log (measured) |
| Multi-token verify, `K=1 / 2 / 4` logits-only, CPU (`kv=96`) | **7.93 / 8.14 / 8.60 ms** (1.00× / 1.04–1.05× / 1.07–1.09× interleaved) | Interleaved bench (measured) |
| Multi-token verify, `K=1 / 2 / 4` logits-only, GPU (`kv=96`) | **18.26 / 18.86 / 19.75 ms** (`compute_ms`: 5.64 / 6.65 / 6.90 ms) | Interleaved bench + debug log (measured) |
| Production native-KV decoder under ggml | Claims 0 nodes (blocked by 2 `ArgMax`) | `tools/ggml_probe` (measured) |
| Sampler-free body under ggml | Claims 1270/1270 nodes, 147.6 MiB resident | `tools/ggml_probe` (measured) |

Four architectural constraints follow directly from these measurements:

1. **The exported decoder is single-position by construction.** `/Slice_1` (`starts=[-1]`) slices the transformer input to `[1, 1, 512]` regardless of `iy`, and `/Gather` (axis 1, index `-1`) slices the input to `ar_predict_layer`. `tools/iy_sweep` therefore measures history concatenation cost, not multi-position forward cost.
2. **There is no causal attention mask in the graph.** Attention is plain `MatMul → Softmax → MatMul` over `past_*` plus one query row. Multi-position inference requires inserting an explicit causal mask.
3. **Per-tensor `DynamicQuantizeLinear` breaks batch invariance.** Activation quantization computes `scale = max|x| / 255` across the entire tensor (measured `0.1646` for 1 row vs `0.2609` for the same row inside a `K=4` batch). This shifts logits by O(1) even at position 0 (which does not depend on the causal mask) and causes argmax divergence by position 3.
4. **ggml's `sticky` cache cannot hold a live KV cache.** `sticky` only activates for tensors ≥ 256 KiB (so `kv < 128` benchmarks pay upload costs absent at `kv ≥ 128`), and it fingerprints host bytes — marking every changing `present_*` tensor volatile in a real decode loop.

## 2. Staged Roadmap

Work is ordered so cheap go/no-go probes precede multi-week plugin changes:

```text
Stage 0a (Multi-token exactness) ──▶ Stage 0b (CPU acceptance rate)
Stage A  (C# sampler + body graph)   [independent of Stage 0]
Stage C0 (ORT allocator API probe) ──▶ Stage B (Fixed KV) ──▶ Stage C1–C4 (Vulkan allocator + IOBinding) ──▶ Stage D (Persistent graph)
```

### Stage 0 — Multi-Token Correctness & Acceptance

#### 0a. Reproducing Single-Token Logits for `K ≥ 2`

Shipped inference paths must remain numerically consistent with the production `t2s_stage_decoder_kvlayout.onnx` (GOL 2). Current status of `tools/converter/export_multiposition.py`:

- Known defects to fix first:
  1. Remove the final `/Gather` (axis 1, index `-1`) before `ar_predict_layer` so `logits` has shape `[1, K, 1025]`.
  2. Do not rewrite the attention-output `[-1, 1, 512]` reshape target while leaving `Transpose_6` at `(1, 0, 2)` (which breaks layer 1 with shape `{4, 4, 512}` vs `{1, 16, 32, 4}`).
  3. Extend `--verify` to compare per-position logits against `K` sequential single-token runs (currently it only checks `y_emb` and `present_*`).
- Insert the causal mask and isolate quantization drift by testing `K=2` with fixed K=1 scales. If quantization accounts for the drift, cost the two candidate fixes:
  - **Per-row activation quantization** (extra reduction + wider dynamic range per `MatMulInteger`), or
  - **FP32 body** (~590 MiB vs 147.6 MiB INT8 — verify VRAM budget alongside the 250 MB vocoder on 4 GB GPUs).
- **Gate**: `maxdiff ≤ 1e-4` on logits and 100% argmax agreement at every position across ≥ 8 `(kv, iy)` pairs from real renders, with `K=1` matching the GOL 2 baseline (`≤ 2e-6`). Abort the multi-token track if `K=2` cannot meet this within ~1.3× single-step cost.

#### 0b. Semantic Token Acceptance Rate (CPU)

Only proceed if 0a passes. Because CPU batching costs only 1.07–1.09× for `K=4`, measure acceptance on CPU first using an n-gram draft lookup over ≥ 20 real sentences, recording the full distribution (`P(accept ≥ 1..3)`).

- **Gate**: `E[accepted] ≥ 1.5` at `K=4` on CPU.

---

### Stage A — External C# Sampler & Body Graph

Moves sampling out of the ONNX graph so the GPU executes **1 flush per step** instead of 4.

1. Update `tools/converter/export_decoder_body.py` (and `export_multiposition_body.py`) to emit native-KV `present_*` shapes (`[1, 16, 32, S]` / `[1, 16, S, 32]`) so `onnx.checker` passes on `t2s_stage_decoder_kvlayout.onnx`.
2. Replicate the exact in-graph sampler chain (nodes 1272–1293 of `t2s_stage_decoder.onnx`) in C#:
   ```text
   GatherElements(logits, iy_tokens)            # all history tokens in iy, per occurrence
   Where(v < 0, v * 1.35, v / 1.35)             # repetition penalty = 1.35
   ScatterElements(logits, iy_tokens, penalised)
   TopK(k=15) -> threshold -> Where(< threshold, -inf)
   Softmax(axis=-1)
   Div(softmax, RandomNormalLike(softmax))      # Gumbel-style draw (not uniform sampling)
   ArgMax(axis=-1, keepdims=1)
   ```
3. Assemble `y = Concat(iy, token)` and `y_emb = Concat(iy_emb, embedding[token])` in C# using `ar_audio_embedding.word_embeddings.weight` (`[1025, 512]` f32, 2.1 MB).
4. Compute `stop_condition` in C#: `(greedy_argmax == 1024) || (sampled_token == 1024)`.

- **Gate**: Identical token sequences vs the in-graph sampler on CPU (seeded per fresh `InferenceSession`, since ONNX `RandomNormalLike` continues its RNG stream within a single session) and `flushes=1` in ggml debug logs.

---

### Stage B — Fixed-Shape KV with In-Graph Positional Update

Fixed-shape caches (`MAX` buckets `{64, 128, 256, 512}`) have no standalone speed benefit (a `MAX=512` cache is 48 MiB vs ~30 MiB at `kv=320`); their purpose is enabling persistent device buffers in Stage C.

In ggml `v0.22.0`, `GGML_OP_SET_ROWS` (`ggml_set_rows`) is already implemented on the Vulkan backend (`pipeline_set_rows_i32/i64`, supporting F32/F16 sources and I32/I64 indices). The missing piece is lowering single-axis `ScatterElements` from `HOST_OPS` to a device emitter in `onnxruntime-ggml` (`exec/ops_extra.rs`), with `Where(pos_mask, new, cache)` as a fallback. Attention reads `Slice(cache, 0, past_len + 1)` via `ggml_view_slice` (zero-copy) driven by a scalar `pos` input.

- **Gate**: `maxdiff = 0` over 48 consecutive steps vs `Concat`; zero buffer reallocations across a sentence in `ORT_GGML_LOG=debug`; `sticky` disabled for KV inputs; CPU path unaffected.

---

### Stage C — Plugin Vulkan Allocator & `OrtIoBinding`

Targets the 14–34 ms/step KV readback + 4 ms/step upload penalty.

| Configuration (kv=160) | p50 | Bus Traffic |
|---|---:|---|
| 50-output body (KV read back) | 45–52 ms | 30.4 MiB readback |
| 2-output body (KV changes each step) | 15.8 ms | 68 KiB readback + 15 MiB upload |
| 2-output body (resident KV target) | 7.6–7.8 ms (pre-Stage D) | 68 KiB |

1. **C-0 (API probe — must run first)**: Currently `onnxruntime-ggml` registers on the CPU hardware device with no `EpDevice_AddAllocatorInfo` and returns null from `create_allocator`, `create_data_transfer`, `create_sync_stream`, and `default_memory_device`. Register a stub allocator and confirm ORT 1.30 invokes `CreateAllocator` and forwards a device-bound `OrtValue` (≥ 1 MiB) to the provider without host copying. (Managed `OrtIoBinding` APIs are already present in ORT 1.30.) **Abort Stage C if C-0 fails.**
2. **C-1 (Vulkan allocator)**: Implement `OrtAllocator` backed by `ggml_backend_buft_alloc_buffer` (`ggml_backend_vk_get_default_buffer_type`), thread-safe `HashMap<*mut u8, Buffer>` for cross-thread `Free`, `EpDevice_AddAllocatorInfo` (`DEFAULT` and `HOST_ACCESSIBLE`), and `CreateDataTransfer`.
3. **C-2 (Zero-copy device tensors)**: Update `exec/runtime.rs`, `exec/transfer.rs`, and `ep/compute.rs` to detect bound ggml device buffers, skip `HostTensor` uploads/readbacks, and assert zero device-bound `memcpy`s in `flush`.
4. **C-3 (Persistent KV ping-pong)**: Bind 48 persistent device buffers per engine instance (explicit buffer identity, not `sticky` content hashing). `TtsEnginePool` with `PoolCapacity > 1` requires per-engine device state or serialized decoder access.
5. **C-4 (Reproducible build)**: Maintain changes as a pinned patch set against `onnxruntime-ggml` `v0.2.0` so `SolTTS.Core/third_party/onnxruntime_ggml.dll` is reproducibly rebuildable.

#### C-0 status (2026-12-05)

- The packaged Vulkan provider still initializes a GPU session on the reference PC: `prompt_encoder.onnx` opened in 350 ms and ggml selected the Radeon RX 5500 XT. This confirms the current GPU path, but does not test device-bound `OrtValue` input or allocator copies.
- The isolated CPU-only provider reached ORT's `CreateAllocator` and `Info` callbacks with a host-backed stub, then access-violated during session initialization before `Alloc` was called. The same failure occurred when registering a CPU allocator, so this stub is not a valid C-0 proof and C-0 remains **not passed**.
- The GPU-mode probe registered GPU `OrtEpDevice`s and reached `CreateEp`; the CPU-only build then returned the expected “no GPU backend” error. Building the modified provider against the pinned Vulkan library with the installed VS 2017 linker fails on newer MSVC runtime symbols (including `__std_find_trivial_2` and `__CxxFrameHandler4`). A probe built with a matching Vulkan toolchain is still required before C-1.
- No default provider, model, or integration-package file was changed for this investigation.

- **Gate**: Per-step host↔device traffic `< 1 MiB`, logits cosine `≥ 0.99999`, step `≤ 6 ms` at `kv=160`, bit-identical audio via `tools/audio_cmp`. Stop if step remains `> 8 ms` after C-1 + C-2.
- **Ceiling note**: At 4.0–5.0 ms GPU compute vs 7.9–8.6 ms CPU, a zero-overhead 1-token GPU decoder caps at ~1.7–2.1× speedup.

---

### Stage D — Persistent Graph & Command Buffers (Only After Stage C)

Targets the remaining `emit_ms` (1.1–1.6 ms) + `alloc_ms` (1.4–1.6 ms) = 2.5–3.2 ms/step by caching `ggml_cgraph`, retaining `gallocr` reservations, and updating push constants on a persistent Vulkan command buffer.

- **Gate**: Step `≤ 5 ms` at `kv=160`, `maxdiff = 0`. Do not attempt before Stage C, as it only addresses ~25% of a host-bound step vs ~55% once KV traffic is removed.

## 3. Open Questions

1. Does per-row activation quantization restore `K=2` exactness, or are there secondary discrepancies in the causal mask / RoPE indexing? (Stage 0a)
2. What is the real-world `E[accepted]` distribution for TTS semantic tokens under n-gram drafting? (Stage 0b)
3. Does ORT 1.30 invoke `CreateAllocator` on a plugin EP once `EpDevice_AddAllocatorInfo` is registered? (Stage C-0)
4. After Stages C + D, is the 4.0–5.0 ms GPU compute floor still launch-bound (requiring multi-token batching to scale further)? (Stage D)
5. If Stage 0a requires an FP32 decoder body (~590 MiB), does it fit comfortably alongside the 250 MB vocoder on 4 GB GPUs?

## 4. Technical Caveats & Out-of-Scope Items

**Implementation caveats verified during prototyping:**
- `Reshape([1, K, 512] → [1, 16, 32, K])` is only valid for `K=1`; `K > 1` requires `Reshape` + `Transpose`.
- `RandomNormalLike` honors the ONNX `seed` attribute only across fresh `InferenceSession` instances, not across calls inside one session.
- Always measure GPU timings at `kv ≥ 128` (above `sticky`'s 256 KiB floor) and confirm `claimed N of N` in `ORT_GGML_LOG=debug`.

**Out of scope (previously measured and rejected):**
- Full Rust decoder rewrite (1.05–1.3× realistic ceiling), INT4 `MatMulNBits` (9× slower), ORT thread/arena sweeps on the flat decoder (no net gain), `sticky`-based KV residency (incompatible with per-step mutations), single-tensor KV packing (slower on ORT's path), and any inference path that alters logits or audio distribution.

## 5. Reference Tooling in This Repository

| Path | Purpose |
|---|---|
| `docs/DECODER_BASELINE.md` | Full CPU/GPU baseline, kernel profiles, and transfer measurements |
| `tools/decoder_bench` | Single-step latency (`--kv-layout flat\|native`, `--provider cpu\|ggml`) |
| `tools/ggml_probe` | Plugin graph-claim coverage and unsupported-op listing |
| `tools/xfer_probe`, `tools/kv_pack_probe`, `tools/kv_traffic` | KV transfer, packing, and memory-traffic probes |
| `tools/audio_cmp` | Fresh-session seeded A-vs-A / A-vs-B audio comparison |
| `tools/dml_probe`, `tools/rust_probe`, `tools/nbits_probe`, `tools/runtime_ab` | Negative-result benchmark harnesses |
| `tools/converter/fuse_kv_layout.py`, `verify_kv_layout.py` | Shipped native-KV layout converter and verifier |
| `tools/converter/export_decoder_body.py`, `export_multiposition.py` | Sampler-free and multi-position experimental exporters |
| `tools/converter/rewrite_argmax_as_topk.py`, `drop_noop_layout.py` | Experiment converters for GPU claim and value-checked layout passes |
