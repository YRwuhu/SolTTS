# OpenAI-Compatible API (V1)

All routes live under `/v1`. Stable model IDs: `soltts-v1` and each configured avatar ID.

## `POST /v1/audio/speech`

Request fields:

| Field | Description |
|---|---|
| `model` | `soltts-v1` or an avatar ID (if an avatar ID, it is used as the voice). |
| `input` | Text to synthesize (required, ≤ 20000 chars). |
| `voice` | Avatar ID, or any OpenAI voice name (unknown names map to the default avatar for compatibility). |
| `response_format` | `wav` (default), `pcm`, `mp3`, `opus`/`ogg`, `flac`. |
| `speed` | 0.5 – 2.0 (default 1.0). |

Responses:

- `wav`: `audio/wav` (32 kHz mono PCM16).
- `pcm`: raw signed 16-bit little-endian mono at the engine sample rate (`X-Sample-Rate` header, currently 32000).
- `mp3` / `opus` / `flac`: converted with a controlled ffmpeg subprocess (bounded concurrency default 2, 60 s timeout). If ffmpeg is unavailable, returns HTTP 400 for that format. Configure `SOLTTS_FFMPEG` to point to ffmpeg explicitly.

Example:

```bash
curl -X POST http://localhost:5000/v1/audio/speech \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"soltts-v1","voice":"atri","input":"こんにちは","response_format":"wav"}' \
  -o speech.wav
```

## `GET /v1/models` and `GET /v1/models/{model}`

Returns OpenAI-style model objects (`object: "model"`, `owned_by: "soltts"`). Unknown model IDs return an OpenAI error:

```json
{ "error": { "message": "...", "type": "invalid_request_error", "param": "model", "code": "model_not_found" } }
```

## Authentication & errors

If `OpenAIApiKey` (or env `SOLTTS_OPENAI_API_KEY`) is configured, requests must send `Authorization: Bearer <key>` or `X-API-Key`; otherwise they return HTTP 401 with an OpenAI error body. If no OpenAI key is set, `TtsApiKey` is used; if neither is set the endpoint is open. Errors from validation, queue limits and internal failures use the OpenAI `{ "error": ... }` envelope.
