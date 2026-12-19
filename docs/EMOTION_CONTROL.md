# Emotion Control

SolTTS supports guiding speech emotion without providing separate emotional reference recordings. At inference time, a pre-extracted unit direction vector (`τ̂`) is added to the reference speaker embedding before computing the VITS style condition.

> Scope: V1 engine only. Enabled by default in the shipped configuration (`UseEmotionControl: true`). Emotion selection is explicit; SolTTS does not infer emotions from text.

## Architecture

```text
ref_wav (16 kHz) ──▶ speaker_encoder.onnx ──▶ sv_emb [20480]
                                                   │
                                   x_new = x_base + α · ||x_base|| · τ̂
                                                   │
ref_wav (32 kHz) ──────────────────────────▶ prompt_encoder.onnx ──▶ ge [1024], ge_advanced [512]
                                                                           │
                                                                       vits.onnx
```

- `speaker_encoder.onnx` outputs a 20,480-dimensional speaker embedding (`sv_emb`), which feeds `prompt_encoder.onnx` alongside the 32 kHz reference spectrogram to produce `ge` and `ge_advanced` for `vits.onnx`.
- `t2s_encoder.onnx` (the GPT branch) takes no speaker embedding input; injection acts strictly on the `sv_emb → prompt_encoder → vits` timbre/style branch.
- `x_new = x_base + α · ||x_base|| · τ̂`, where `τ̂` is L2-normalized (`||τ̂|| = 1`) and `α` controls guidance strength relative to the base embedding norm.
- When `emotionId` is omitted, set to `calm` (or aliases `neutral`/`none`/`off`), or `α <= 0`, injection is bypassed and `sv_emb` is passed unchanged.
- Evaluated `(emotion, α) → (ge, ge_advanced)` pairs are cached per engine instance so repeated switches skip `prompt_encoder`.

## Design References

The control and evaluation direction is informed by [CosyVoice](https://github.com/QwenAudio/CosyVoice) and [Fish Speech](https://github.com/fishaudio/fish-speech): both document explicit speech direction and streamed audio output. SolTTS keeps its V1 contract deliberately narrower: callers select a catalog emotion with `emotionId` and tune its strength with `emotionAlpha`; there is no automatic emotion inference, free-form instruction field, or sub-sentence emotion tagging. Their models, runtimes, and protocol implementations are not included.

For streaming, the useful comparison is observable behavior at the API and playback boundary: first PCM arrival, gaps between chunks, real-time factor, and browser playback gaps. These measurements remain separate so a fast API stream is not mistaken for uninterrupted playback.

## Emotion Taxonomy

The canonical 19-label catalog is defined in [`SolTTS.Core/Core/EmotionCatalog.cs`](../SolTTS.Core/Core/EmotionCatalog.cs). Shipped vectors in `resources/emotion_vectors/` are extracted from the annotated ATRI corpus (2,222 utterances; see [ATRI_EMOTION_REPORT.md](ATRI_EMOTION_REPORT.md)) and decorrelated with PC1 attenuation (`β = 0.70`).

| ID | Chinese | Readiness | Samples | Speed Preset | Common Aliases |
|---|---|---|---|---|---|
| `calm` | 平静 | `baseline` | 277 | `1.00×` | `neutral`, `none`, `off`, `calmness` |
| `happy` | 高兴 | `ready` | 242 | `1.03×` | `joy` |
| `shy` | 害羞 | `ready` | 194 | `0.97×` | `shyness` |
| `playful` | 调皮 | `ready` | 137 | `1.03×` | `playfulness` |
| `lovestruck` | 心动 | `ready` | 129 | `1.00×` | `love` |
| `excited` | 兴奋 | `ready` | 96 | `1.06×` | `excitement` |
| `confused` | 疑惑 | `ready` | 74 | `1.00×` | `confusion` |
| `crying` | 哭泣 | `ready` | 70 | `0.95×` | `sad`, `sadness` |
| `surprised` | 惊讶 | `ready` | 58 | `1.00×` | `surprise` |
| `worried` | 担心 | `ready` | 57 | `0.95×` | `worry` |
| `confident` | 自信 | `ready` | 42 | `1.00×` | — |
| `angry` | 生气 | `ready` | 37 | `1.03×` | — |
| `flustered` | 慌张 | `ready` | 37 | `1.06×` | — |
| `nervous` | 紧张 | `ready` | 28 | `0.97×` | `nervousness` |
| `helpless` | 无奈 | `experimental` | 80 | `0.95×` | `helplessness` (low coherence 0.30) |
| `serious` | 认真 | `experimental` | 38 | `1.00×` | (low coherence 0.23) |
| `disgust` | 厌恶 | `experimental` | 14 | `1.00×` | `disgusted` (low sample count) |
| `fearful` | 害怕 | `experimental` | 7 | `0.95×` | `fear` (low sample count) |
| `embarrassed` | 难为情 | `experimental` | 5 | `0.97×` | `embarrassment` (low sample count) |

All endpoints and CLI options accept canonical IDs, Chinese names, English display names, and legacy aliases. Unknown labels, unavailable directions, or out-of-range `α` (`< 0` or `> 1.5`) return HTTP 400 / throw `ArgumentException` rather than silently falling back to neutral speech.

## Usage

### Configuration (`config.yaml`)

```yaml
UseEmotionControl: true
EmotionVectorPath: emotion_vectors   # Relative to ResourcesDir
EmotionAlpha: 0.3                    # Default α (accepted range: 0.0–1.5)
UseEmotionProsodyPresets: false      # Optional speaking-rate nudge per emotion
```

Each emotion entry in the vector manifest may set `default_alpha_multiplier`. When a request omits `emotionAlpha`, the engine uses `EmotionAlpha × default_alpha_multiplier` (capped at the supported maximum of 1.5). A request that explicitly supplies `emotionAlpha` uses that exact value and bypasses the manifest multiplier. For a weighted blend, default multipliers are averaged using the blend weights. Existing manifests without this field use `1.0`; both shipped ATRI manifests currently set every label to `1.0` until audio and ASR evaluation supports per-label calibration.

The WebUI starts with the calibrated label default and only sends an explicit `emotionAlpha` after the user changes the slider. **Use label default** clears that override.

### Weighted Blending

`emotionId` accepts either a single label or a weighted linear blend. Component vectors are summed by weight and re-normalized to unit length before scaling by `α`:

```text
happy:0.6,shy:0.4        happy+shy        高兴:0.7,害羞:0.3
```

- Both `+` and `,` are accepted as separators; `:weight` defaults to `1` when omitted.
- Weights must be finite and `> 0`. The baseline (`calm`/`neutral`) may appear in a blend and contributes zero vector.
- Duplicate terms are merged by summing their weights.

### Speaking-Rate Presets (`UseEmotionProsodyPresets`)

Because V1's T2S decoder does not consume `sv_emb`, `τ` affects timbre/vocal style rather than token pacing. Setting `UseEmotionProsodyPresets: true` applies a small speaking-rate multiplier (listed in the table above: `+6%` for `excited`/`flustered`, `+3%` for `happy`/`playful`/`angry`, `−5%` for `crying`/`helpless`/`worried`/`fearful`, `−3%` for `shy`/`embarrassed`/`nervous`). Blends interpolate the offset by weight, scaled by `min(α / 0.3, 1.2)`. This is a heuristic and is disabled by default.

### HTTP API

```bash
# Single emotion
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气真好","emotionId":"happy","emotionAlpha":0.3}' \
  -o happy.wav

# Weighted blend
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"才、才不是特意等你的呢！","emotionId":"angry:0.4,shy:0.6","emotionAlpha":0.35}' \
  -o blend.wav

# Streaming with emotion
ffplay -f f32le -ar 32000 -ac 1 \
  "http://localhost:5000/api/tts/predict-stream?text=今天天气真好&emotionId=happy&emotionAlpha=0.3"

# Query loaded catalog and readiness metadata
curl http://localhost:5000/api/tts/emotions
```

### CLI & WebUI

```bash
# One-shot
sol-cli -e happy -a 0.3 -O happy.wav -- "今天天气真好。"
sol-cli -e "happy:0.6,shy:0.4" -a 0.35 -O blend.wav -- "能和你一起走真开心。"

# Interactive mode
/emotion happy 0.3
/emotion 高兴:0.7,害羞:0.3 0.35
/emotion calm
```

In the WebUI Synthesis Lab, the emotion dropdown is populated dynamically from `GET /api/tts/emotions` alongside an `α` slider. Selecting `平静` (`calm`) disables injection.

## Choosing α

Increasing `α` strengthens emotional inflection while gradually shifting timbre away from the neutral reference. Across single-utterance sweeps (32 kHz output, autocorrelation median F0):

| Setting | Speaker Similarity (vs. baseline) | Median F0 (Hz) |
|---|---|---|
| baseline (`α = 0`) | 1.000 | 227 |
| `happy`, `α = 0.1` | 0.948 | 230 |
| `happy`, `α = 0.3` | 0.915 | 251 |
| `happy`, `α = 0.5` | 0.842 | 269 |
| `angry`, `α = 0.1` | 0.925 | 229 |
| `angry`, `α = 0.3` | 0.893 | 266 |
| `angry`, `α = 0.5` | 0.786 | 271 |

- **Recommended range**: `0.2`–`0.4` balances noticeable emotional shift with speaker similarity (~0.89–0.92). Values around `0.5` yield stronger expression with more timbre drift.
- Because the T2S decoder uses `RandomNormalLike` sampling, two unseeded runs with identical settings typically have speaker similarity around `0.95`–`0.96`; evaluate similarity drops relative to that baseline.

## Direction Vector Decorrelation

Raw direction vectors extracted from single-speaker speech share a strong dominant arousal/loudness axis: across the 13 `ready` ATRI labels, the first principal component (PC1) accounts for **75.6%** of directional energy, giving an average pairwise cosine similarity of **+0.673** (e.g. `flustered`–`excited` 0.973, `happy`–`playful` 0.957, `happy`–`crying` 0.736).

`tools/emotion/decorrelate_tau.py` attenuates that shared PC1 component by factor `β` and re-normalizes each vector:

```bash
python tools/emotion/decorrelate_tau.py \
  --in <raw_tau_dir> \
  --out <decorr_tau_dir> --beta 0.70 --fit-ready-only

python tools/emotion/install_emotion_vectors.py \
  --candidate <decorr_tau_dir> --apply
```

At `β = 0.70`:
- Mean pairwise cosine across `ready` labels drops from **+0.673** to **+0.175** (`happy`–`crying` drops from +0.736 to −0.084).
- End-to-end acoustic delta correlation at `α = 0.3` separates accordingly (`happy`–`crying` +0.758 → +0.379; `crying`–`excited` +0.774 → +0.366) while speaker similarity remains in the `0.87`–`0.93` range.

The shipped vectors in `resources/emotion_vectors/` use `β = 0.70`.

## Extracting Custom Direction Vectors

Two extraction workflows are included in `tools/emotion/`:

### Single-Speaker Corpus (Baseline Difference)

For an annotated single-speaker corpus with a `calm` baseline (`τ_e = mean(x_e) − mean(x_calm)`):

```bash
python tools/emotion/extract_tau_atri.py --help
```

This script runs chapter-grouped holdout validation and 40-round bootstrap stability checks, writes `manifest.json` (format version 2), `diagnostics.json`, and 20,480-d little-endian `float32` `tau_<id>.f32` files, and automatically marks low-sample or low-coherence labels as `experimental`.

### Multi-Speaker Corpus (Paired Difference)

When extracting from a multi-speaker dataset such as [CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS), compute within-speaker differences before averaging across speakers so `τ` does not absorb speaker identity:

```text
τ_e = mean_{s,i}( x_e^{s,i} − x_neutral^s )
```

```bash
python tools/emotion/extract_tau.py \
  --parquet-dir <shard-dir> \
  --resources <SolTTS/resources> \
  --out <output-dir> \
  --per-speaker-emotion 20 --device dml --threads 2
```

## Verification & Testing

```bash
# Unit tests: catalog, aliases, blend parsing, vector loading, legacy V2 config compatibility
dotnet test SolTTS.Tests --filter "EmotionDirection|EmotionAlphaMultiplier"

# Fixed Chinese, English and Japanese suite; all 18 directional labels against calm, repeated α grid
dotnet run --project tools/emotion_eval -c Release -- \
  --config config.yaml --resources resources --out _emotion_eval --suite --alphas 0.1,0.2,0.3,0.4,0.5 --repeats 2 \
  --whisper-cli whisper-cli --whisper-model <local-model.bin> --blind-pairs 20 --seed 20261129

# Objective acoustic metrics (speaker similarity, F0, energy)
python tools/emotion/analyze_eval.py --eval-dir _emotion_eval --resources resources
```

The suite writes `summary.csv`, per-language CER/WER and hard-gate results in `text_gate.csv`, and randomized baseline/candidate pairs plus a rating sheet under `blind_review/`. Chinese and Japanese WER use character tokens; English WER uses words. The answer key is separate from the rating sheet and includes the text to replay in Stream mode. Run the same command with `--tau emotion_vectors_atri19_candidate` and a separate `--out` directory to compare the ATRI candidate vectors.

Verified runtime invariants:
- `EmotionDirectionController` validates exact 20,480-d vector length, finite values, non-zero unit norm, manifest integrity, and rejects path-traversal filenames.
- `α = 0` or `calm` leaves `sv_emb` and `prompt_encoder` outputs bit-identical (`max|Δge| = 0.000e+00`, verified by `tools/emotion/verify_injection.py`).
- If the configured vector directory is missing, the controller marks itself unloaded and normal synthesis continues unaffected.

## Known Limitations

- **Cross-voice transfer**: The shipped vectors are extracted from a single Japanese voice (ATRI). Transfer to unrelated voices is not systematically verified and may require adjusting `α` or re-extracting vectors.
- **Residual inter-label overlap**: Even after `β = 0.70` PC1 attenuation, closely related high-arousal emotions (e.g. `happy`, `playful`, `excited`) remain partially correlated in speaker-embedding space.
- **No direct T2S prosody control**: Because `t2s_encoder` ignores `sv_emb`, phrasing and pauses are not directly steered by `τ` (only partially approximated via `UseEmotionProsodyPresets`).
- **Reference loudness sensitivity**: Extraction applies DC removal and 0.9 peak normalization, whereas runtime `AudioHelper.ReadWav` loads raw WAV levels. Large loudness differences in reference audio slightly perturb `sv_emb` (measured cosine `0.986` between raw and normalized input).
- **Low-sample labels**: `fearful` (7), `embarrassed` (5), and `disgust` (14) remain `experimental`.

## Related Files

| Path | Role |
|---|---|
| `SolTTS.Core/Core/EmotionCatalog.cs` | 19-label definitions, aliases, blend parser, speed presets |
| `SolTTS.Core/Core/EmotionDirectionController.cs` | `τ` loader, strict validation, vector injection and blending |
| `SolTTS.Core/Core/TtsEngineV1.cs` | `PrepareReference` injection hook, `ge` cache, speed preset integration |
| `SolTTS.Web/Services/TtsRequestValidator.cs` | Request validation prior to streaming response headers |
| `SolTTS.Web/Controllers/TtsController.cs` | `GET /api/tts/emotions` and emotion parameter passthrough |
| `SolTTS.CLI/Program.cs` | `-e`/`--emotion`, `-a`/`--emotion-alpha`, `/emotion` interactive command |
| `tools/emotion/` | Extraction (`extract_tau_atri.py`, `extract_tau.py`), decorrelation (`decorrelate_tau.py`), installation, and verification scripts |
| `tools/emotion_annotation/` | Resumable batch annotation pipeline for 19-label corpora |
| `SolTTS.Tests/EmotionDirectionTests.cs` | Unit tests for catalog, loading, blending, and α=0 invariants |
| `SolTTS.Tests/EmotionAlphaMultiplierTests.cs` | Per-label strength defaults and legacy V2 config compatibility |

## ATRI 19-Label Evaluation (2026-12-05)

The current vectors and the decorrelated candidate were evaluated with the same fixed Chinese, English, and Japanese sentences. Each language has one calm baseline and 18 emotion labels at α = 0.1, 0.2, 0.3, 0.4, and 0.5 (273 generated samples per vector set). A local `whisper.cpp` multilingual base model (`ggml-base.bin`, repository commit `79b1191`) transcribed each sample. The text gate passes a sample only when both CER and WER are no worse than that language's calm baseline.

| Vector set | Chinese | English | Japanese |
|---|---:|---:|---:|
| Current `resources/emotion_vectors` | 54/90 | 46/90 | 41/90 |
| Candidate `resources/emotion_vectors_atri19_candidate` | 58/90 | 41/90 | 25/90 |

The candidate does not show a consistent improvement across languages, so it remains experimental. The label multipliers in both manifests remain `1.0`; no default emotion strength has changed. These results are a screening signal rather than proof of recognized word errors: there is one short sentence and one synthesis per language/label/α combination, the Japanese corpus is a single voice, and ASR can vary with T2S sampling. Inspect `summary.csv` and `text_gate.csv` in [`artifacts/emotion_eval_current`](../artifacts/emotion_eval_current/) and [`artifacts/emotion_eval_candidate`](../artifacts/emotion_eval_candidate/) for per-sample data.

The candidate's `blind_review/` set contains 20 randomized calm/emotion pairs selected from text-gate-passing candidates. It helps assess whether the requested emotion is audible; its rating sheet is still blank.

To compare the candidate directly with the shipped vectors, [`artifacts/vector_comparison_blind_review`](../artifacts/vector_comparison_blind_review/) contains 20 matched pairs sampled from the 68 same-language/emotion/α combinations that passed the text gate under both vector sets. Each pair uses the same sentence and request settings, with current and candidate vector versions hidden in randomized A/B order; the set is balanced across English (7), Japanese (7), and Chinese (6). Follow its `PLAYBACK_ORDER.txt`, use `playback_guide.csv`, and leave `answer_key.csv` closed while scoring naturalness, emotion clarity, voice identity, and pronunciation stability. Then reveal the mapping and replay both vector paths in WebUI Stream mode to score streaming experience. The five dimensions have equal 20% weight. These human ratings and browser playback-gap measurements remain outstanding, so neither the candidate vectors nor new stream/pre-buffer values should become defaults yet.
