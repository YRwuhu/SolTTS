# Security

## API keys

Keys resolve in this order (first non-empty): environment variable, then live `config.yaml` value. Environment variables are read per request so config reloads take effect without restart.

| Purpose | Env var | Config key | Header accepted |
|---|---|---|---|
| General `/api/*` | `SOLTTS_API_KEY` | `TtsApiKey` | `X-API-Key` or `Authorization: Bearer ...` |
| Admin endpoints | `SOLTTS_ADMIN_API_KEY` | `AdminApiKey` (falls back to `TtsApiKey`) | same |
| OpenAI `/v1/*` | `SOLTTS_OPENAI_API_KEY` | `OpenAIApiKey` (falls back to `TtsApiKey`) | same |

- Comparisons use `CryptographicOperations.FixedTimeEquals` over UTF-8 bytes.
- Missing/invalid keys return `401` (`403` for admin requests from non-loopback when no admin/TTS key is configured).
- Admin endpoints include: config read/write/reset/reload, avatar/reference mutations, all `/api/tts/fs/*`, all `/api/tts/converter/*`, and stream session listing.
- Health probes (`/healthz`, `/readyz`) and static WebUI assets do not require a key.

## Loopback & proxy policy

When no admin/TTS key is configured, admin endpoints are allowed only from loopback (`127.0.0.1`, `::1`, IPv4-mapped loopback, or in-process). `X-Forwarded-For` / `X-Real-IP` are **ignored unless `TrustForwardedHeaders: true`** is explicitly configured for a trusted reverse proxy.

## Resource path confinement

`ResourcePathSecurity` enforces:

- Resource IDs (`avatarId`, `referenceId`, etc.) match `[A-Za-z0-9_.-]+`, max 128 chars, and cannot be `.`, `..`, or contain `..`.
- Relative paths are rejected if absolute, drive-qualified, contain NUL, contain `..` segments, or escape the root lexically or via symlinks/junctions.
- Avatar/reference resolution stays inside `avatars/{avatarId}/references`.
- Filesystem browsing/copy endpoints are confined to `ResourcesDir`; returned paths are relative.
- Converter inputs (`ckpt`, `pth`) must resolve inside `ResourcesDir`; converter output directories are confined under `models_v1/{avatarId}`.
- Converter processes use `ProcessStartInfo.ArgumentList` (no shell/string interpolation injection).

## WebUI

- No dynamic HTML string concatenation (`innerHTML`) remains in `wwwroot/js`; all dynamic UI is built with DOM APIs (`textContent`, `createElement`).
- Security headers are applied to every response: `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cross-Origin-Resource-Policy: same-origin`.
- The removed `/api/tts/fs/open-folder` call has been deleted from the frontend.
- Config/API responses never expose API keys (`***`), absolute `ResourcesDir`, or host error stacks. Converter logs are redacted for known host roots.

## Configuration integrity

- `TTSConfig.Load` throws `InvalidDataException` on parse errors instead of silently reverting to defaults.
- `TTSConfig.Save` writes a temp file in the same directory, parses it back, validates ranges, backs up the existing file, and only then replaces it. Controller reload failures restore the previous file content and reload the old configuration.
- `Config.ValidateOrThrow()` enforces ranges for pool capacity, queue settings, synthesis parameters, `G2P` languages/mode, emotion alpha, sentence pause/fade, and stream session limits.

## Converter hardening

- Fail closed on shape mismatch, missing required initializer, unpatched external tensor, invalid ONNX graph, or onnx checker rejection.
- Staging directory + post-build verification + sha256 manifest; target output is only touched after validation passes and is rolled back per-file on publish failure.
- Web job manager: single concurrent job, 30-minute timeout, bounded logs, process-tree kill on cancel/timeout/shutdown, SSE disconnect cancels legacy `/converter/run` jobs.

## Process limits

- Streaming sessions: max count + TTL cleanup; single-start per session; capability token required.
- Engine pool: optional bounded queues, queue timeout, high/low priority fairness (`MaxConsecutiveHighPriorityLeases`).
- ffmpeg (OpenAI formats): bounded concurrency (`SOLTTS_FFMPEG_MAX_CONCURRENCY`, default 2), bounded queue wait, 60 s timeout, process-tree kill on abort.
