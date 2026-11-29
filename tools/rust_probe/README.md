# rust_probe

Microbenchmark measuring an AVX2 INT8 matvec kernel against ONNX Runtime's CPU decoder step at the exact V1 decoder dimensions (97 matvecs, 72.5 MiB INT8 weights).

Measured on Ryzen 5 5500: **4.89 ms** single-threaded (14.5 GB/s) vs **7.40 ms** (9.8 GB/s) for a full ORT step. Adding threads degrades performance (8.05 ms at 12 threads). Because matvecs account for ~66% of a decode step, a full Rust decoder rewrite has a realistic ceiling of 1.05–1.3× end-to-end.

```bash
cargo run --release --offline
```

See [docs/DECODER_BASELINE.md](../../docs/DECODER_BASELINE.md) for the full comparison.
