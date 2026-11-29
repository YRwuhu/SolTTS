# sol_audio

Optional Rust `cdylib` providing low-latency audio primitives for SolTTS's real-time playback path via a C ABI.

| Export | Managed Counterpart | Notes |
|---|---|---|
| `sol_ring_create/write/read/available/clear/destroy` | `LockFreeWaveProvider` | SPSC byte ring buffer (capacity rounded up to next power of two) |
| `sol_hpf_process` | `HighPassFilter.Process` | First-order high-pass filter; caller-owned state, bit-exact |
| `sol_crossfade` / `sol_fade_out` | `AudioPipeline` overlap-add loops | 20 ms crossfade and fade-out |
| `sol_f32_to_i16` | `AudioPipeline` float → PCM16 | Truncates toward zero to match C# `(short)` |
| `sol_audio_version` | — | ABI handshake (`major<<16 \| minor<<8 \| patch`), currently `0x000100` |

Inference (ONNX Runtime, ggml EP, WASAPI) stays entirely in C#; this crate has no ML dependencies.

## Building

Requires a Rust toolchain (`cargo`):

```bash
cd native/sol_audio
cargo build --release
```

Build outputs:
- Windows: `target/release/sol_audio.dll`
- Linux: `target/release/libsol_audio.so`
- macOS: `target/release/libsol_audio.dylib`

`SolTTS.Core.csproj` copies the compiled library to the output directory automatically when present. If absent, the build still succeeds, `NativeAudio.IsAvailable` returns `false`, and SolTTS falls back to the managed C# implementation.

## Enabling

Set `UseNativeAudio: true` in `config.yaml` (default `false`). Missing libraries, ABI version mismatches, or unsupported platforms fall back silently to C#.

## Verification & Benchmarks

`SolTTS.Tests/NativeAudioTests.cs` verifies byte/bit equivalence against the managed implementations (ring buffer wraparound and drop behavior, high-pass filter via `SingleToInt32Bits`, crossfade/fade-out, float→PCM16, full `AudioPipeline`, and 2,000-block concurrent SPSC transfers). Tests are skipped automatically (`SkippableFact`) when the native library is not built.

Measured on Ryzen 5 5500 (6C/12T), 32 kHz, 1,024 samples/block, zero managed allocations:

| Operation | Managed C# | Native Rust |
|---|---:|---:|
| `AudioPipeline` mean | 12.1 µs | 3.3 µs |
| `AudioPipeline` p99 | 27.0 µs | 4.1 µs |
| Ring buffer write + read (1024 B) | 0.92 µs | 0.047 µs |

Reproduce with:

```bash
dotnet run --project tools/audio_bench -c Release
```

## Notes

- **SPSC contract**: single producer thread and single consumer thread, matching the managed ring buffer.
- **Non-blocking overflow**: if free capacity is smaller than the incoming block, the entire block is dropped and `0` is returned; callers handle backpressure/rate limiting.
- **ABI version**: bumping the crate ABI version requires updating `NativeAudio.ExpectedVersion` in `SolTTS.Core/Core/NativeAudio.cs`, otherwise the managed fallback is selected.
