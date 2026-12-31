# G2P, Normalization & BERT Frontend

The G2P and text-normalization code was backported from upstream AstraTTS and covers the Chinese, English, Japanese and mixed-language hardening commits referenced in the update plan:

- **Chinese**: normalization, tone sandhi guards, A-not-A three-token merge, compound numerals/ordinal dates, unit ranges/fractions/yen, punctuation sanitization, dictionary precedence.
- **English**: normalizer passes, G2P lookup and digit fallback, POS tagger rules, compound segmentation gated on dictionary matches, quote/possessive handling, hyphen/punctuation mapping.
- **Japanese**: range/Fahrenheit/slash-date/fraction normalization, iteration marks and punctuation classification, OpenJTalk lifecycle.
- **Mixed/infrastructure**: language routing, numeric preservation, yen routing, punctuation absorption, abbreviation periods in sentence splitting, language tag whitelisting, native phoneme blocks, shared custom dictionary parser, Jieba phrase registration, crash guards, `TtsValidationException` for language restrictions.

## Custom dictionary (`resources/shared/custom_dict.txt`)

- 2 columns: `word<TAB>phonemes` — auto-filtered by the target language's phoneme set.
- 3 columns: `lang<TAB>word<TAB>phonemes` where `lang` is `zh`, `en`, or `ja`.
- Section markers: `# [zh]`, `# [en]`, `# [ja]`, `# [all]` / `# [default]`. Entries under a different language section are ignored for that language.
- Entries are validated per language (Chinese pinyin sequence / English phonemes / Japanese labels) and invalid entries are skipped with a single log message.

## Reference audio G2P decoupling

`ReferenceG2PPreprocessor` (in `SolTTS.Core/Core/ReferenceG2PPreprocessor.cs`) prepares reference text with:

- the same normalization logic as target text,
- language hint normalization (`jp`→`ja`, `chs`→`zh`),
- kana/々/long-vowel Japanese detection (without misclassifying Chinese `「」`/`・`),
- a dedicated reference `MixedLanguageG2P` that always includes `zh`/`en` and includes `ja` when the Japanese frontend is loaded,
- `padShortInput: false` so short references keep exact phoneme alignment.

Request `Options.Languages` never filters the reference text.

## BERT feature extraction

`RobertaFeatureExtractor`:

- `Prepare(text, word2ph, spans)` runs tokenization under a tokenizer lock, aligns tokens to `PhoneSpan` ranges using tokenizer character offsets (with UTF-8 byte→UTF-16 char conversion for Rust tokenizers), and splits sequences longer than 512 positions into windows of 510 content tokens with 128-token overlap.
- `ExtractPrepared(input, ct)` runs ONNX inference without holding the frontend/tokenizer lock; pooled engines overlap BERT inference subject to `BertMaxConcurrency` (default 1).
- `BertFeatureCache` keys include text, `word2ph`, and explicit phone spans; cached arrays are read-only.

## Regression tests

`SolTTS.Tests/TestData/g2p_hardcases.jsonl` contains 360 bilingual/multilingual hard cases (polyphone, place names, numbers, dates, units/currency, mixed language, punctuation). `SolTTS.Tests/G2PHardcaseRegressionTests.cs` validates:

- corpus size/category/uniqueness invariants,
- zero exceptions / zero UNK / aligned `word2ph` / golden normalized/phone assertions when resources are available (skipped explicitly via `SkippableFact` otherwise).

Run tests with `dotnet test SolTTS.Tests --filter "FullyQualifiedName~G2P"`.
