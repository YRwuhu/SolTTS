# HTTP API

Base URL: `http://localhost:5000`. OpenAPI/Scalar UI: `/scalar`.

## Error semantics

| Condition | Status |
|---|---|
| Validation failure (`TtsValidationException`, invalid request fields/paths) | `400` |
| Engine pool full / ffmpeg queue full / max stream sessions reached | `429` (+ `Retry-After`) |
| Engine pool queue timeout / engine not ready or disposed | `503` (+ `Retry-After`) |
| Unexpected server error | `500` (generic message; details only in server logs) |
| Client abort | `499` if headers not sent; connection aborted otherwise |

Error JSON (non-OpenAI): `{ "success": false, "error": "...", "message": "...", "type": "..." }`.
OpenAI routes use `{ "error": { "message", "type", "param", "code" } }`.

Once a streaming response has started, errors abort the connection rather than writing a second response.

## Health & status

| Method | Path | Description |
|---|---|---|
| GET | `/healthz` | Liveness probe (always 200) |
| GET | `/readyz` | 200 when SDK + pool initialized, else 503 |
| GET | `/api/tts/status` | Pool leases/queue, sanitized model info, ggml EP registration, per-stage `PerfStats` snapshot |
| GET | `/api/tts/info` | Engine info (`V1`, sampling rate, avatars) |
| GET | `/api/tts/emotions` | Emotion catalog + readiness |

## Synthesis

### `POST /api/tts/predict`

Request body (`TtsRequest`): `text` (required, ≤ 20000 chars), `avatarId`, `referenceId`, `emotionId`, `emotionAlpha` (0–1.5), `speed` (0.5–2.0), `noiseScale` (0–1.5), `temperature` ((0,3]), `topK` (1–200), `streamingChunkSize` (1–400), `g2pPriorityMode` (0–2), `sentencePauseMs` (0–5000), `boundaryFadeMs` (0–200), `languages` (≤ 2 of `zh`, `en`, `ja`).

Returns `audio/wav` with `X-Synthesis-Time`, `X-Audio-Duration`, `X-RTF`, `X-Token-Count`.

### `GET /api/tts/predict-stream`

Query parameters mirror the request fields. Returns raw 32 kHz mono float32 little-endian PCM (`audio/pcm`, `X-Audio-Sample-Rate`, `X-Audio-Format: f32le`). Headers are written only after the first audio chunk is ready, so validation and pre-first-chunk engine errors return normal HTTP error responses.

### Streaming sessions

1. `POST /api/tts/stream/create` with a `TtsRequest` body → returns `sessionId`, capability `token`, `streamUrl` (includes token), sample rate/format.
2. `GET /api/tts/stream/{sessionId}?token=...` (or `X-Session-Token` header) streams PCM. A session can be started once; repeated starts return 409. Invalid/missing token returns 404.
3. `DELETE /api/tts/stream/{sessionId}` cancels the session.
4. `GET /api/tts/stream/sessions` lists active sessions.

Sessions expire after `StreamSessionTtlSeconds`; at most `MaxStreamSessions` sessions may exist. Request abort cancels the session's background work.

## Batch

See [BATCH_API.md](BATCH_API.md). `POST /api/tts/batch`, `POST /api/tts/batch/stream`.

## OpenAI-compatible

See [OPENAI_API.md](OPENAI_API.md). `POST /v1/audio/speech`, `GET /v1/models`, `GET /v1/models/{model}`.

## Voices & references

| Method | Path | Notes |
|---|---|---|
| GET | `/api/tts/avatars` | List voices |
| GET | `/api/tts/avatars/{avatarId}` | Voice details + references |
| GET | `/api/tts/avatars/{avatarId}/refs` | References |
| POST | `/api/tts/avatars` | Admin; add/update voice (validated IDs/paths) |
| DELETE | `/api/tts/avatars/{id}` | Admin; remove voice |
| POST | `/api/tts/avatars/{avatarId}/references` | Admin; add/update reference |
| DELETE | `/api/tts/avatars/{avatarId}/references/{refId}` | Admin |

Avatar/reference IDs must match `[A-Za-z0-9_.-]+` (no `..`, no separators). Reference `AudioPath` must resolve under `resources/avatars/{avatarId}/references`.

## Configuration

| Method | Path | Notes |
|---|---|---|
| GET | `/api/tts/config` | Admin; secrets (`TtsApiKey`, `AdminApiKey`, `OpenAIApiKey`) are returned masked as `***`; `ResourcesDir` is returned as configured (relative when configured relative) |
| POST | `/api/tts/config` | Admin; validates ranges, atomically saves (temp + parse check + backup), reloads; restores old config if reload fails |
| POST | `/api/tts/config/reset` | Admin; copies `config.template.yaml` atomically and reloads |
| POST | `/api/tts/reload` | Admin; reload from disk |

## Filesystem (admin, confined to `ResourcesDir`)

- `GET /api/tts/fs/avatars` — voice directories + model presence.
- `GET /api/tts/fs/avatars/{avatarId}/references` — audio filenames.
- `GET /api/tts/fs/browse?path=&pattern=` — browse within `ResourcesDir`; paths are relative; absolute paths/`..`/symlink escapes are rejected; `pattern` is allowlisted (`*.ext` or safe filename).
- `POST /api/tts/fs/copy-file?sourcePath=&targetDir=` — copy within `ResourcesDir` (leading `resources/` accepted and stripped).

## Converter jobs (admin)

See [CONVERTER.md](CONVERTER.md).

| Method | Path | Notes |
|---|---|---|
| GET | `/api/tts/converter/status` | Availability flags only (no host paths) |
| POST | `/api/tts/converter/jobs` | Start job `{avatarId, ckpt, pth, simplify, quantize, clean}` → `{jobId, status}` |
| GET | `/api/tts/converter/jobs` | List jobs |
| GET | `/api/tts/converter/jobs/{jobId}` | Status + bounded/redacted logs |
| GET | `/api/tts/converter/jobs/{jobId}/events` | SSE log stream |
| POST | `/api/tts/converter/jobs/{jobId}/cancel` | Cancel job (kills process tree) |
| GET | `/api/tts/converter/run` | Legacy SSE wrapper; cancels job when client disconnects |

## Authentication

Optional API keys are checked before controllers: see [SECURITY.md](SECURITY.md). Health probes are unauthenticated.
