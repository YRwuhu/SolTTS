# V1 Model Converter & Verifier

Only the V1 ONNX converter is shipped (`tools/converter/v1_converter.py`). There are no non-V1 converters.

## Conversion workflow

```bash
python tools/converter/v1_converter.py \
  --ckpt gpt.ckpt --pth sovits.pth \
  --shells tools/converter/templates \
  --out resources/models_v1/<avatar> \
  [--simplify] [--quantize] [--clean]
```

Fail-closed guarantees:

- Missing shell template, missing/invalid weight file, missing required external tensor, shape mismatch, unpatched external tensor, byte-length mismatch, or ONNX checker rejection raise `ConverterError` and exit non-zero.
- All outputs are written to a temporary staging directory next to the target. Only after all five models (`t2s_encoder.onnx`, `t2s_first_stage_decoder.onnx`, `t2s_stage_decoder.onnx`, `vits.onnx`, `prompt_encoder.onnx`) pass structural/IO checks is the manifest written and staged files published.
- Publishing backs up existing target files and rolls back on failure; the target directory is not modified when conversion fails.
- `model_manifest.json` records schema `soltts-v1-model-manifest-v1`, model version, timestamp, source `.ckpt`/`.pth` SHA-256, options, and each output file's size + SHA-256.

After conversion, optional KV-layout/fusion scripts can be run in the target directory:

- `fuse_kv_layout.py` generates `t2s_first_stage_decoder_kvlayout.onnx` + `t2s_stage_decoder_kvlayout.onnx` (both must exist as a pair; the engine only uses them as a matched pair).
- `fuse_qkv_split.py`, `fuse_qlinearmatmul.py`, `stage_decoder_loop.py`, `roberta_noloop.py`, `verify_kv_layout.py`, and related helpers remain available for local experiments.

## Verifier

```bash
python tools/converter/verify_model_dir.py resources/models_v1/<avatar> [--resources resources] [--json]
```

Checks (exit 0 valid, 1 errors; warnings allowed):

- Required ONNX graphs and expected inputs/outputs; no external-data initializers; FLOAT initializer byte lengths; `onnx.checker`.
- Optional KV-layout pair completeness; optional loop models load.
- `model_manifest.json` integrity (schema, version, listed files, sizes, SHA-256) when present.
- Optional `model_config.json` sanity (`model_version=v1`, `sample_rate=32000`).
- Tokenizer/BERT/HuBERT/speaker encoder and G2P dictionary resources when a resources directory is provided or inferred (`resources/models_v1/<avatar>` → `resources/`).

## Web converter jobs

Endpoints are admin-protected and confined to `ResourcesDir` (see [API.md](API.md)):

- `POST /api/tts/converter/jobs` starts a job (`avatarId`, `ckpt`, `pth`, `simplify`, `quantize`, `clean`); one job runs at a time (additional starts return 429).
- Output directory is `models_v1/<avatarId>`; on success `avatars/<avatarId>/references` is created.
- Logs are bounded (2000 lines / 256 KB) and host path roots are redacted (`<resources>`, `<converter>`, `<app>`).
- `GET /api/tts/converter/jobs/{id}/events` streams SSE events; `POST .../cancel` kills the process tree; jobs time out after 30 minutes.
- Legacy `GET /api/tts/converter/run` wraps the job manager and cancels the job when the SSE client disconnects.
- Arguments are passed via `ArgumentList`; inputs must resolve inside `ResourcesDir`, and `avatarId` must be a safe resource ID.

## Docker & release packaging

- Docker copies all V1 converter/verifier `.py` scripts and templates, plus `GGML_README.md`; it does not copy non-V1 tooling.
- Docker requires a resources bundle at build time (`--build-arg RESOURCES_DIR=resources-minimal`), runs as non-root user `soltts` (uid 10001), exposes `/healthz` via `HEALTHCHECK`, and declares `/app/resources` as a volume.
- `publish*.sh` / `publish.ps1` copy `tools/converter/*.py`, `templates/`, and the ggml README into the release directory.
