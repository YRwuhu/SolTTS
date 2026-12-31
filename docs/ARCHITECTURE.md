# Architecture

SolTTS is a **V1-only** GPT-SoVITS ONNX Runtime inference engine. There is exactly one engine type (`TtsEngineV1`) and one inference backend (`InferenceEngineV1`); no non-V1 native inference, safetensors runtime, or Vulkan decoder backend exists in this repository.

## Layers

```text
SolTTS.Web / SolTTS.CLI / SDK callers
        │
        ▼
SolTtsSdk (option cloning, serialized config apply/reload, batch APIs)
        │
        ▼
TtsEnginePool (serialized init, lease counting, deferred dispose, optional priority queue)
        │  EngineLease
        ▼
TtsEngineV1 (immutable per-request reference snapshots, frontend prefetch, streaming pipeline)
        │  V1SharedResources (reference-counted sessions, BERT, G2P, emotion vectors)
        ▼
InferenceEngineV1 (ONNX Runtime sessions: T2S encoder, first-stage/stage decoder, prompt encoder, HuBERT, SV, VITS vocoder)
```

## Core lifecycle

- **Pool**: `InitializeAsync` is serialized by an async lock, loads once, and rolls back partially loaded engines on failure. `PoolCapacity` is clamped to at least 1. Disposing a pool while leases are outstanding marks it disposed, rejects new leases, cancels queued waiters with `ObjectDisposedException`, and defers engine disposal until the last lease returns.
- **Priority queue**: `LeaseAsync(EngineLeasePriority, ct)` supports Normal/High priorities. Streaming requests use High priority. When `MaxQueueDepth > 0`, a full lane throws `TtsQueueFullException` (HTTP 429); `QueueTimeoutMs > 0` throws `TtsQueueTimeoutException` (HTTP 503). With defaults (`0`), queueing is unbounded and waits indefinitely, preserving single-user behavior.
- **SDK**: `SolTtsSdk` clones caller `TtsOptions` (never mutates them), serializes `ApplyConfigAsync`/`ReloadConfigAsync`, builds the replacement pool before swapping it in, and releases the old pool with deferred disposal so in-flight leases keep working. `Dispose` is idempotent and checks disposed state.
- **Shared resources**: `V1SharedResources` reference-counts the ONNX engine, BERT extractor, G2P frontends, and emotion controller. Each pooled engine releases its reference exactly once; the underlying sessions/BERT are disposed when the last reference is released. This fixes double disposal of shared BERT and SessionOptions leaks.
- **Per-request snapshots**: `TtsEngineV1` stores reference audio/embedding/BERT/G2P outputs in immutable `ReferenceSnapshot` objects. Concurrent requests keep using their own snapshot while another request switches voice or emotion.

## Frontend

- All non-thread-safe frontend work (G2P, Jieba, OpenJTalk, tokenizer) is serialized through a shared `FrontendLock`.
- `RobertaFeatureExtractor` is split into `Prepare(text, word2ph, spans)` (tokenizer + offset alignment + sliding windows) and `ExtractPrepared` (thread-safe ONNX inference). Inputs longer than 512 positions are split into windows of 510 content tokens with 128-token overlap.
- `BertFeatureCache` keys include text, `word2ph`, and explicit `PhoneSpan` arrays.
- Prefetch concurrency is bounded by `ParallelSentenceDegree`.
- Reference audio G2P uses a dedicated `ReferenceG2PPreprocessor` path that is independent of request `Options.Languages`.

## Streaming pipeline

- Bounded `Channel`s carry token chunks and audio chunks; slow consumers apply backpressure all the way to decoding instead of growing memory without bound.
- T2S/vocoder tasks are owned by the iterator and cancelled/awaited in `finally` before the engine lease is returned. Early consumer break, exceptions, and HTTP aborts all tear down background work.
- `AudioBoundaryStitcher` performs optional float-domain sentence pauses/fades (`SentencePauseMs`, `BoundaryFadeMs`). Defaults are `0/0` (passthrough) for byte-compatible legacy output; upstream recommends `200/10`.

## Audio and quality

- `AudioPipeline` preserves all input samples across chunk boundaries and resets both crossfade and high-pass filter state on `Reset()`.
- `LockFreeWaveProvider` tracks dropped bytes/chunks on overflow and cumulative padding bytes on underrun.
- `QualityGuard` provides conservative token-loop, first-chunk silence/noise, and high-frequency tail checks. Default behavior only logs; `QualityGuardAutoRetry` opts into token retries.

## Web layer

Middleware order: exception mapping → security headers/CSP → shutdown guard + API key auth → static files → controllers. See [API.md](API.md) and [SECURITY.md](SECURITY.md).

## Converter

`tools/converter/v1_converter.py` embeds checkpoint weights into V1 ONNX shells in a staging directory, validates shapes/required tensors/embedded data, writes a sha256 manifest, and publishes atomically. `tools/converter/verify_model_dir.py` validates the V1 model directory and resources. See [CONVERTER.md](CONVERTER.md).
