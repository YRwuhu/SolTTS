#!/usr/bin/env bash
# Local/CI benchmark gate for V1 performance. Run from the repository root.
# Usage: tools/run_benchmarks.sh [--config config.yaml] [--resources resources]
set -euo pipefail
CONFIG="${1:-config.yaml}"
if [ ! -d resources ]; then
  echo "Benchmarks require resources/ (models + shared resources); skipping." >&2
  exit 0
fi
echo "=== Single short sentence ==="
dotnet run --project tools/latency_bench -c Release -- --config "$CONFIG" --mode single
echo "=== 3 sentences non-streaming ==="
dotnet run --project tools/latency_bench -c Release -- --config "$CONFIG" --mode 3sentence
echo "=== Streaming stress/TTFB ==="
dotnet run --project tools/stream_stress -c Release -- --config "$CONFIG"
echo "=== Audio regression (alpha=0 baseline) ==="
dotnet run --project tools/audio_regression -c Release -- --config "$CONFIG"
