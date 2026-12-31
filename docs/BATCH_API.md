# Batch API

## `POST /api/tts/batch`

Request:

```json
{
  "items": [
    { "text": "第一句", "avatarId": "atri" },
    { "text": "Second sentence", "speed": 1.1 },
    { "text": "第三句", "emotionId": "happy", "emotionAlpha": 0.3 }
  ]
}
```

Rules:

- Up to **128 items** per request; each item is validated with the same rules as `/api/tts/predict`.
- Invalid items are isolated: they return `success: false` with an error message while other items still run.
- Output order matches input order.
- Response is compact JSON (`camelCase`, no indentation):

```json
{
  "items": [
    {
      "index": 0,
      "success": true,
      "error": null,
      "tokenCount": 42,
      "sampleRate": 32000,
      "durationSec": 2.15,
      "audioBase64": "<RIFF...wav bytes, base64>"
    }
  ]
}
```

- Queue backpressure (`TtsQueueFullException` / `TtsQueueTimeoutException`) fails the whole batch with HTTP 429/503 so the caller can retry.
- Batch concurrency is capped by `MaxBatchConcurrency` (default: `PoolCapacity`).

## `POST /api/tts/batch/stream`

Same request body. Response is `application/x-ndjson`: one compact JSON object per line, emitted as each item finishes (completion order, not input order). Each line uses the same object shape with its original input `index`. Invalid items are emitted as error lines; per-item synthesis failures are isolated too.

## Performance boundary

V1 has **no native batched inference kernel**. Batch processing parallelizes across the engine pool and the existing per-sentence parallel decoding (`ParallelSentenceDegree`). With `PoolCapacity: 1` items share one engine serially; with `PoolCapacity > 1` and `ReuseMemory: true` engines share model sessions. Do not set very large pools: ONNX decoder sessions contend for CPU cores and memory. A reasonable high-throughput configuration on a multi-core CPU is `PoolCapacity: 1..2` with `ParallelSentenceDegree: 3` plus client-side concurrency limits. Use `MaxQueueDepth` / `QueueTimeoutMs` to reject overload early.
