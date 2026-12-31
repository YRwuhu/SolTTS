# Quality Guard & Regression Gates

## QualityGuard (V1)

`SolTTS.Core/Core/QualityGuard.cs` exposes conservative checks used by the V1 engine:

- `CheckTokens(tokens)` — detects repeated token periods at the end, long identical runs, dominant-token windows, and repeated 3-grams.
- `CheckAudioChunk(samples)` — detects silent first chunks, clipping, non-finite samples, and high-frequency noise.
- `CheckAudioTail(samples, sampleRate)` — detects harsh/high-frequency or clipped sentence tails.

Integration:

- `InferenceEngineV1.RunT2S` and `RunT2SStreamingTokens` call `CheckTokens`. Detections are logged as `[QualityGuard] ...`.
- `TtsEngineV1` checks the first emitted streaming chunk and the final stitched utterance tail.
- By default (`QualityGuardAutoRetry: false`) detection is **log-only** and behavior is unchanged. Setting `QualityGuardAutoRetry: true` allows up to `QualityGuardMaxRetries` (default 1) token-generation retries; the existing longest-valid-attempt and KV cleanup logic still applies.

## Audio boundary settings

`SentencePauseMs` (0–5000) and `BoundaryFadeMs` (0–200) are supported in config, `TtsOptions`, and `TtsRequest` (with per-request overrides). Defaults are `0/0`, which selects the zero-overhead passthrough path and preserves legacy output exactly. Upstream's recommended values are `200/10`. The streaming pipeline no longer appends unconditional 200 ms silence to the final chunk; trailing boundary behavior is controlled solely by the stitcher settings.

## Compatibility invariants

- Emotion `α = 0` / `calm` keeps `sv_emb` and `prompt_encoder` outputs bit-identical to the no-emotion path.
- Reference snapshots are immutable per request; concurrent voice/emotion switches cannot mix state.
- Non-streaming and streaming paths share the same `AudioBoundaryStitcher` state machine.

## Test & benchmark gates

- Unit suites: `SolTTS.Tests`, `SolTTS.Web.Tests`, `SolTTS.CLI.Tests` (run in CI on Windows/Linux/macOS).
- Model-dependent tests use `SkippableFact` + `G2PTestResources.RequireOrSkip`; set `SOLTTS_REQUIRE_G2P_RESOURCES=1` (or CI with resources) to fail instead of skip.
- Converter/verifier tests: `python -m unittest discover -s tools/converter/tests -v` (or pytest).
- Local benchmark gate: `tools/run_benchmarks.sh` (or invoke `tools/latency_bench`, `tools/stream_stress`, `tools/audio_regression`, `tools/emotion_eval`, `tools/decoder_bench`). Any regression beyond the documented baseline should be reported, not hidden by changing defaults. The `(StreamingChunkSize, VocoderRetriggerFactor)` matrix candidate `(22,2)` remains unconfirmed; defaults stay `22/4.0` until text-accuracy and repeated benchmark gates pass.
