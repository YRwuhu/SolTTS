using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using SolTTS.Core.Config;
using SolTTS.Core.Frontend.BERT;
using SolTTS.Core.Frontend.G2P;
using SolTTS.Core.Frontend.G2P.Common;
using SolTTS.Core.Frontend.G2P.Chinese;
using SolTTS.Core.Frontend.G2P.English;
using SolTTS.Core.Frontend.G2P.Japanese;
using SolTTS.Core.Frontend.TextNorm;
using SolTTS.Core.Utils;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// V1 inference engine implementation (GPT-SoVITS v2ProPlus architecture, ONNX Runtime).
    /// </summary>
    public class TtsEngineV1 : ITtsEngine
    {
        private V1SharedResources? _shared;
        private InferenceEngineV1 _engine = new();
        private TTSConfig? _config;

        // Per-request reference snapshots are immutable; switching voices/emotions swaps the whole
        // snapshot atomically so concurrent Predict/PredictStream calls never observe mixed state.
        private sealed class ReferenceSnapshot
        {
            public string? AvatarId;
            public string? ReferenceId;
            public float[] RefAudio16k = Array.Empty<float>();
            public float[] RefAudio32k = Array.Empty<float>();
            public float[] SslContent = Array.Empty<float>();
            public float[] SvEmb = Array.Empty<float>();
            public float[] Ge = Array.Empty<float>();
            public float[] GeAdvanced = Array.Empty<float>();
            public long[] RefPhoneIds = Array.Empty<long>();
            public float[] RefBertFlat = Array.Empty<float>();
            public string? EmotionId;
            public float EmotionAlpha;
            public bool Valid;

            public static ReferenceSnapshot Empty => new();
        }

        /// <summary>
        /// "Heavy" preprocessing results derived from the reference audio/voice. These depend only on
        /// the reference audio itself, not on emotion; reuse them across emotion/α changes to avoid re-inference.
        /// Guarded by <see cref="_referenceLock"/>.
        /// </summary>
        private sealed class ReferenceCache
        {
            public string? AvatarId;
            public string? ReferenceId;
            public string RefPath = string.Empty;
            public float[] RefAudio16k = Array.Empty<float>();
            public float[] RefAudio32k = Array.Empty<float>();
            public float[] SslContent = Array.Empty<float>();
            public float[] SvEmbBase = Array.Empty<float>();
            public long[] RefPhoneIds = Array.Empty<long>();
            public float[] RefBertFlat = Array.Empty<float>();
            public readonly Dictionary<(string EmotionKey, float Alpha), (float[] Ge, float[] GeAdvanced)> EmotionPromptCache = new();
            public bool Valid;
        }

        private ReferenceSnapshot _snapshot = ReferenceSnapshot.Empty;
        private ReferenceCache? _refCache;
        private readonly object _referenceLock = new();

        public int SamplingRate => 32000;

        public IReadOnlyList<EmotionInfo>? GetEmotionCatalog() => _shared?.Emotion?.Catalog();

        public Task LoadAsync(TTSConfig config) => LoadAsync(config, CancellationToken.None);

        public async Task LoadAsync(TTSConfig config, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!Directory.Exists(config.V1TtsDir))
            {
                throw new DirectoryNotFoundException(
                    $"V1 TTS model directory not found: '{config.V1TtsDir}'. " +
                    "Ensure resources/models_v1 contains the selected voice model.");
            }

            var engine = new InferenceEngineV1();
            RobertaFeatureExtractor? bert = null;
            ChineseG2P? chineseG2p = null;
            EnglishG2P? englishG2p = null;
            JapaneseG2P? japaneseG2p = null;
            EmotionDirectionController? emotion = null;
            MixedLanguageG2P? mixedG2p = null;
            MixedLanguageG2P? refG2p = null;

            try
            {
                await Task.Run(() =>
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    using var bertOptions = engine.GetSessionOptions(config);
                    var parallelOptions = new ParallelOptions { CancellationToken = cancellationToken };
                    Parallel.Invoke(
                        parallelOptions,
                        () =>
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            engine.LoadModels(config.V1TtsDir, config, config.HubertPath, config.SpeakerEncoderPath);
                        },
                        () =>
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            if (File.Exists(config.EffectiveBertModelPath) && File.Exists(config.TokenizerJsonPath))
                            {
                                bert = config.UseBertGgml
                                    ? RobertaFeatureExtractor.CreateWithGpuFallback(
                                        config.EffectiveBertModelPath, config.TokenizerJsonPath, bertOptions, config.UseBertCache,
                                        () => GgmlExecutionProvider.TryCreateSessionOptions(device: "gpu", gpuMinWeightMb: 0, partial: false))
                                    : new RobertaFeatureExtractor(config.EffectiveBertModelPath, config.TokenizerJsonPath, bertOptions, config.UseBertCache);
                            }
                        },
                        () =>
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            chineseG2p = new ChineseG2P(config.ChineseG2PDict, config.PinyinDict, config.CustomDictFullPath ?? "", config.PolyphonicJson, config.JiebaDictDir);
                        },
                        () =>
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            englishG2p = new EnglishG2P(config.CmuDict, config.NeuralG2PModel, config.CustomDictFullPath,
                                config.EnglishPosTaggerDir, config.EnglishWordSegmentDir, config.EnglishSpecialDict, config.G2P.PriorityMode);
                        },
                        () =>
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            if (Directory.Exists(config.JapaneseDictDir))
                            {
                                japaneseG2p = new JapaneseG2P(config.JapaneseDictDir, config.CustomDictFullPath);
                            }
                            else
                            {
                                Console.WriteLine($"[TtsEngineV1] Warning: Japanese dictionary not found at: {config.JapaneseDictDir}");
                            }
                        }
                    );
                }, cancellationToken).ConfigureAwait(false);

                cancellationToken.ThrowIfCancellationRequested();
                if (chineseG2p == null || englishG2p == null)
                    throw new Exception("G2P core initialization failed");

                englishG2p.DebugMode = config.DebugMode;
                if (japaneseG2p != null) japaneseG2p.DebugMode = config.DebugMode;
                if (bert != null) bert.DebugMode = config.DebugMode;

                mixedG2p = new MixedLanguageG2P(chineseG2p, englishG2p, japaneseG2p, config.G2P.Languages);
                mixedG2p.DebugMode = config.DebugMode;

                // Reference G2P is independent from request language filters.
                refG2p = ReferenceG2PPreprocessor.CreateReferenceG2P(chineseG2p, englishG2p, japaneseG2p, config.DebugMode);

                if (config.UseEmotionControl)
                {
                    emotion = new EmotionDirectionController(config.EffectiveEmotionVectorPath);
                    if (emotion.Loaded)
                        Console.WriteLine($"[Emotion] Loaded {emotion.Emotions.Count} emotion direction vectors (dim={emotion.Dim}): {string.Join(", ", emotion.Emotions)}");
                    else
                        Console.WriteLine($"[Emotion] Warning: emotion direction vectors not found, emotion control disabled (path={config.EffectiveEmotionVectorPath})");
                }

                int bertConcurrency = config.BertMaxConcurrency > 0 ? config.BertMaxConcurrency : 1;
                var shared = new V1SharedResources(
                    config, engine, bert, chineseG2p, englishG2p, japaneseG2p, mixedG2p, refG2p, emotion, bertConcurrency);

                // Prepare the default reference inside the new shared resource bundle.
                var previousShared = _shared;
                var previousConfig = _config;
                var previousEngine = _engine;
                _shared = shared;
                _config = config;
                _engine = engine;
                try
                {
                    var snapshot = PrepareReference(null, null, null, 0f);
                    lock (_referenceLock)
                    {
                        _snapshot = snapshot;
                        _refCache = _refCache;
                    }
                }
                catch
                {
                    _shared = previousShared;
                    _config = previousConfig;
                    _engine = previousEngine;
                    shared.Dispose();
                    throw;
                }

                previousShared?.Dispose();
            }
            catch
            {
                try { bert?.Dispose(); } catch { }
                try { japaneseG2p?.Dispose(); } catch { }
                try { engine.Dispose(); } catch { }
                throw;
            }
        }

        /// <summary>
        /// Share core resources from another engine instance (used for memory-reuse pooling mode).
        /// Only thread-safe/immutable resources owned by <see cref="V1SharedResources"/> are shared;
        /// each engine keeps its own immutable reference snapshot and switching state.
        /// </summary>
        public void ShareResourcesFrom(TtsEngineV1 other)
        {
            if (other == null) throw new ArgumentNullException(nameof(other));
            var shared = other._shared ?? throw new InvalidOperationException("Source engine is not loaded.");
            shared.AddRef();
            var old = Interlocked.Exchange(ref _shared, shared);
            old?.Dispose();
            _engine = shared.Engine;
            _config = other._config;
            _snapshot = ReferenceSnapshot.Empty;
            _refCache = null;
        }

        private (string? Id, float[]? Tau, string? Error) ResolveEmotionRequest(string? emotionId)
        {
            if (string.IsNullOrWhiteSpace(emotionId))
                return (null, null, null);

            var emotion = _shared?.Emotion;
            if (emotion == null || !emotion.Loaded)
                return (null, null,
                    $"emotion control is not available: no emotion vectors loaded from '{_config?.EffectiveEmotionVectorPath}'");

            return emotion.Resolve(emotionId);
        }

        private float ResolveAlpha(float? emotionAlpha, string? emotionId = null)
        {
            float alpha = emotionAlpha.HasValue
                ? emotionAlpha.Value
                : Math.Min(MaxEmotionAlpha, (_config?.EmotionAlpha ?? 0.3f)
                    * (_shared?.Emotion?.GetDefaultAlphaMultiplier(emotionId) ?? 1f));
            if (!float.IsFinite(alpha))
                throw new ArgumentOutOfRangeException(nameof(emotionAlpha), "emotion alpha must be a finite number");
            if (alpha < 0f)
                throw new ArgumentOutOfRangeException(nameof(emotionAlpha), "emotion alpha must be >= 0");
            if (alpha > MaxEmotionAlpha)
                throw new ArgumentOutOfRangeException(nameof(emotionAlpha),
                    $"emotion alpha {alpha} exceeds the supported maximum {MaxEmotionAlpha}");
            return alpha;
        }

        /// <summary>Upper bound for α. Above this the speaker identity degrades severely.</summary>
        public const float MaxEmotionAlpha = 1.5f;

        private float ResolveEffectiveSpeed(float requestedSpeed, ReferenceSnapshot snapshot)
        {
            if (_config?.UseEmotionProsodyPresets != true
                || string.IsNullOrEmpty(snapshot.EmotionId)
                || snapshot.EmotionAlpha <= 0f)
                return requestedSpeed;

            if (!EmotionCatalog.TryParseBlend(snapshot.EmotionId, out var components, out _, out _)
                || components.Count == 0)
                return requestedSpeed;

            float wSum = 0f, fSum = 0f;
            foreach (var (id, w) in components)
            {
                wSum += w;
                fSum += w * EmotionCatalog.GetRecommendedSpeedFactor(id);
            }
            if (wSum <= 0f) return requestedSpeed;

            float targetFactor = fSum / wSum;
            float scale = Math.Clamp(snapshot.EmotionAlpha / 0.3f, 0f, 1.2f);
            float effectiveFactor = 1f + (targetFactor - 1f) * scale;
            return Math.Clamp(requestedSpeed * effectiveFactor, 0.5f, 2.0f);
        }

        private static string? DetectReferenceLanguage(string? refText, string? explicitLanguage)
        {
            if (!string.IsNullOrWhiteSpace(explicitLanguage))
            {
                var lower = explicitLanguage.Trim().ToLowerInvariant();
                return lower switch { "jp" => "ja", "chs" => "zh", _ => lower };
            }
            if (string.IsNullOrWhiteSpace(refText)) return null;

            bool hasKana = refText.Any(c => (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF));
            if (hasKana) return "ja";
            var mode = LanguageDetector.DetectMode(refText);
            return mode == LanguageDetector.LanguageMode.Japanese ? "ja" : null;
        }

        /// <summary>
        /// Ensure the current reference snapshot matches the request. Returns an immutable snapshot
        /// that the caller must use for the whole request (even if another request switches voice later).
        /// </summary>
        private ReferenceSnapshot EnsureReferenceLoaded(string? avatarId, string? referenceId, string? emotionId, float? emotionAlpha)
        {
            if (_config == null || _shared == null)
                throw new InvalidOperationException("TtsEngineV1 is not loaded.");

            avatarId ??= _config.DefaultAvatarId;
            var avatar = _config.Avatars.Find(a => a.Id == avatarId);
            if (avatar == null)
            {
                Console.WriteLine($"Warning: voice '{avatarId}' not found, keeping the current voice.");
                var existing = Volatile.Read(ref _snapshot);
                if (existing.Valid) return existing;
                throw new InvalidOperationException($"Voice '{avatarId}' not found.");
            }

            var reference = avatar.GetReference(referenceId);
            string effectiveRefId = reference?.Id ?? "default";

            // Resolve/normalize emotion first so unknown labels fail deterministically.
            string? effectiveEmotion = null;
            float effectiveAlpha = 0f;
            if (!string.IsNullOrWhiteSpace(emotionId))
            {
                var (resolvedId, tau, error) = ResolveEmotionRequest(emotionId);
                if (error != null)
                    throw new InvalidOperationException(error);

                if (resolvedId != null && tau != null)
                {
                    float alpha = ResolveAlpha(emotionAlpha, resolvedId);
                    if (alpha > 0f)
                    {
                        effectiveEmotion = resolvedId;
                        effectiveAlpha = alpha;
                    }
                }
            }

            lock (_referenceLock)
            {
                var current = _snapshot;
                bool sameAvatarRef = avatarId == current.AvatarId && effectiveRefId == current.ReferenceId;
                bool sameEmotion = string.Equals(effectiveEmotion, current.EmotionId, StringComparison.OrdinalIgnoreCase)
                    && effectiveAlpha == current.EmotionAlpha;
                if (current.Valid && sameAvatarRef && sameEmotion)
                    return current;

                if (current.Valid && sameAvatarRef && _refCache != null && _refCache.Valid)
                {
                    Console.WriteLine($"🔄 Switching emotion: {avatarId}/{effectiveRefId} → {effectiveEmotion ?? "neutral"}" +
                                      (effectiveEmotion != null ? $" (α={effectiveAlpha:0.###})" : ""));
                    var updated = BuildEmotionSnapshot(_refCache, effectiveEmotion, effectiveAlpha);
                    _snapshot = updated;
                    return updated;
                }

                Console.WriteLine($"🔄 Switching voice: {avatarId}/{effectiveRefId}" +
                                  (effectiveEmotion != null ? $" [emotion={effectiveEmotion}, α={effectiveAlpha:0.###}]" : ""));
                var prepared = PrepareReference(avatarId, referenceId, effectiveEmotion, effectiveAlpha);
                _snapshot = prepared;
                return prepared;
            }
        }

        /// <summary>
        /// Full reference preprocessing (HuBERT, speaker encoder, prompt encoder, reference G2P/BERT).
        /// Must be called under <see cref="_referenceLock"/> (or during LoadAsync before publication).
        /// </summary>
        private ReferenceSnapshot PrepareReference(string? avatarId, string? referenceId, string? effectiveEmotion, float effectiveAlpha)
        {
            if (_config == null || _shared == null)
                throw new InvalidOperationException("TtsEngineV1 is not loaded.");

            avatarId ??= _config.DefaultAvatarId;
            var avatar = _config.Avatars.Find(a => a.Id == avatarId);
            if (avatar == null)
                throw new InvalidOperationException($"Voice '{avatarId}' not found.");

            string refPath;
            string refText;
            string? refLanguage;
            string resolvedRefId = "default";
            var reference = avatar.GetReference(referenceId);
            if (reference != null)
            {
                refPath = reference.GetFullAudioPath(_config.AvatarsDir, avatarId);
                refText = reference.Text;
                refLanguage = DetectReferenceLanguage(reference.Text, reference.Language);
                resolvedRefId = reference.Id ?? "default";
            }
            else
            {
                throw new InvalidOperationException($"Reference audio '{referenceId}' not found for voice '{avatarId}'.");
            }

            if (!File.Exists(refPath))
                throw new FileNotFoundException($"Reference audio file not found: {refPath}. Check the Avatars configuration.");

            var refAudio16k = AudioHelper.ReadWav(refPath, 16000);
            var refAudio32k = AudioHelper.ReadWav(refPath, 32000);

            var sslContent = _engine.GetHubertContent(refAudio16k);
            var svEmbBase = _engine.GetSpeakerEmbedding(refAudio16k);

            var svEmb = svEmbBase;
            float appliedAlpha = 0f;
            string? canonicalEmotion = null;
            if (!string.IsNullOrWhiteSpace(effectiveEmotion) && effectiveAlpha > 0f)
            {
                var (resolvedId, tau, error) = ResolveEmotionRequest(effectiveEmotion);
                if (error != null)
                    throw new InvalidOperationException(error);
                if (resolvedId != null && tau != null)
                {
                    if (tau.Length != svEmbBase.Length)
                        throw new InvalidOperationException(
                            $"Emotion '{resolvedId}' has τ dimension {tau.Length} but the speaker embedding is {svEmbBase.Length}-dimensional.");
                    svEmb = EmotionDirectionController.Apply(svEmbBase, tau, effectiveAlpha);
                    canonicalEmotion = resolvedId;
                    appliedAlpha = effectiveAlpha;
                    Console.WriteLine($"[Emotion] Injected {resolvedId}: α={appliedAlpha:0.###}, ||x_base||={Math.Sqrt(svEmbBase.Sum(v => (double)v * v)):0.##}");
                }
            }

            var (ge, geAdvanced) = _engine.GetPromptEmbedding(refAudio32k, svEmb);

            G2PResult res;
            lock (_shared.FrontendLock)
            {
                res = ReferenceG2PPreprocessor.Process(
                    _shared.ChineseG2p, _shared.EnglishG2p, _shared.JapaneseG2p,
                    _shared.ReferenceG2p, refText, refLanguage, _config?.DebugMode ?? false);
            }
            var refPhoneIds = res.PhoneIds;

            float[] refBertFlat;
            if (_shared.Bert != null)
            {
                float[] pooledBert = ExtractBertOptimal(res);
                try
                {
                    int len = refPhoneIds.Length * 1024;
                    refBertFlat = new float[len];
                    Array.Copy(pooledBert, 0, refBertFlat, 0, len);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(pooledBert);
                }
            }
            else
            {
                refBertFlat = new float[refPhoneIds.Length * 1024];
            }

            if (sslContent == null || sslContent.Length == 0)
                throw new InvalidOperationException("Failed to extract SSL features from the reference audio. Ensure the hubert model files are complete and the audio is readable.");
            if (refPhoneIds == null || refPhoneIds.Length == 0)
                throw new InvalidOperationException("Failed to process reference audio text (G2P failure). Check the RefText configuration.");

            var cache = new ReferenceCache
            {
                AvatarId = avatarId,
                ReferenceId = resolvedRefId,
                RefPath = refPath,
                RefAudio16k = refAudio16k,
                RefAudio32k = refAudio32k,
                SslContent = sslContent,
                SvEmbBase = svEmbBase,
                RefPhoneIds = refPhoneIds,
                RefBertFlat = refBertFlat,
                Valid = true
            };
            cache.EmotionPromptCache[(canonicalEmotion ?? string.Empty, appliedAlpha)] = (ge, geAdvanced);
            _refCache = cache;

            return new ReferenceSnapshot
            {
                AvatarId = avatarId,
                ReferenceId = resolvedRefId,
                RefAudio16k = refAudio16k,
                RefAudio32k = refAudio32k,
                SslContent = sslContent,
                SvEmb = svEmb,
                Ge = ge,
                GeAdvanced = geAdvanced,
                RefPhoneIds = refPhoneIds,
                RefBertFlat = refBertFlat,
                EmotionId = canonicalEmotion,
                EmotionAlpha = appliedAlpha,
                Valid = true
            };
        }

        private ReferenceSnapshot BuildEmotionSnapshot(ReferenceCache cache, string? emotionId, float alpha)
        {
            string cacheEmotion = string.Empty;
            float effectiveAlpha = 0f;
            string? canonical = null;
            if (!string.IsNullOrWhiteSpace(emotionId) && alpha > 0f)
            {
                var (resolvedId, tau, error) = ResolveEmotionRequest(emotionId);
                if (error != null)
                    throw new InvalidOperationException(error);
                if (resolvedId != null && tau != null)
                {
                    if (tau.Length != cache.SvEmbBase.Length)
                        throw new InvalidOperationException(
                            $"Emotion '{resolvedId}' has τ dimension {tau.Length} but the speaker embedding is {cache.SvEmbBase.Length}-dimensional.");
                    canonical = resolvedId;
                    cacheEmotion = resolvedId;
                    effectiveAlpha = alpha;
                }
            }

            if (cache.EmotionPromptCache.TryGetValue((cacheEmotion, effectiveAlpha), out var cached))
            {
                return CreateSnapshotFromCache(cache, cached.Ge, cached.GeAdvanced, canonical, effectiveAlpha);
            }

            float[] svEmb = cache.SvEmbBase;
            if (effectiveAlpha > 0f && canonical != null)
            {
                var (_, tau, _) = ResolveEmotionRequest(canonical);
                if (tau != null)
                {
                    svEmb = EmotionDirectionController.Apply(cache.SvEmbBase, tau, effectiveAlpha);
                    Console.WriteLine($"[Emotion] Injected {canonical}: α={effectiveAlpha:0.###} (lightweight recompute)");
                }
            }

            var (ge, geAdvanced) = _engine.GetPromptEmbedding(cache.RefAudio32k, svEmb);
            if (cache.EmotionPromptCache.Count >= 32)
                cache.EmotionPromptCache.Clear();
            cache.EmotionPromptCache[(cacheEmotion, effectiveAlpha)] = (ge, geAdvanced);
            return CreateSnapshotFromCache(cache, ge, geAdvanced, canonical, effectiveAlpha, svEmb);
        }

        private static ReferenceSnapshot CreateSnapshotFromCache(
            ReferenceCache cache, float[] ge, float[] geAdvanced, string? emotionId, float alpha, float[]? svEmb = null)
        {
            return new ReferenceSnapshot
            {
                AvatarId = cache.AvatarId,
                ReferenceId = cache.ReferenceId,
                RefAudio16k = cache.RefAudio16k,
                RefAudio32k = cache.RefAudio32k,
                SslContent = cache.SslContent,
                SvEmb = svEmb ?? cache.SvEmbBase,
                Ge = ge,
                GeAdvanced = geAdvanced,
                RefPhoneIds = cache.RefPhoneIds,
                RefBertFlat = cache.RefBertFlat,
                EmotionId = emotionId,
                EmotionAlpha = alpha,
                Valid = true
            };
        }

        internal class SentenceContext
        {
            public string Text { get; set; } = string.Empty;
            public G2PResult? G2p { get; set; }
            public float[]? BertFeat { get; set; } // Rented from ArrayPool
            public Task? PreprocessTask { get; set; }
        }

        private void StartPrefetch(List<SentenceContext> contexts, TtsOptions options, string? globalLangHint, int degree, CancellationToken cancellationToken)
        {
            // Keep the gate alive until all prefetch tasks finish (they hold the only strong reference).
            var gate = new SemaphoreSlim(Math.Max(1, degree), Math.Max(1, degree));
            foreach (var ctx in contexts)
            {
                var captured = ctx;
                captured.PreprocessTask = Task.Run(async () =>
                {
                    await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
                    try
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        var (res, bertFeat) = ProcessFrontendOptimal(captured.Text, options, globalLangHint, cancellationToken);
                        captured.G2p = res;
                        captured.BertFeat = bertFeat;
                    }
                    finally
                    {
                        gate.Release();
                    }
                }, cancellationToken);
            }
            // Note: `gate` is intentionally kept alive by closures; it is only disposed after all tasks
            // complete, which the caller guarantees before returning (or cancellation aborts them).
        }

        public Task<TtsResult> PredictAsync(string text, TtsOptions options)
            => PredictAsync(text, options, CancellationToken.None);

        public async Task<TtsResult> PredictAsync(string text, TtsOptions options, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var snapshot = EnsureReferenceLoaded(options.AvatarId, options.ReferenceId, options.EmotionId, options.EmotionAlpha);
            var effectiveOptions = ResolveOptions(options);
            var (sentencePauseMs, boundaryFadeMs) = AudioBoundaryStitcher.ResolveSettings(effectiveOptions, _config);
            var stats = new InferenceStats { TotalMs = 0 };
            var totalSw = Stopwatch.StartNew();

            var overallMode = LanguageDetector.DetectMode(text);
            string? globalLangHint = overallMode == LanguageDetector.LanguageMode.Japanese ? "ja" : null;

            string normalized = LanguageDetector.NormalizePunctuation(text);
            var sentences = LanguageDetector.SplitSentences(normalized);
            if (sentences.Count == 0)
                return new TtsResult { Audio = Array.Empty<float>(), SampleRate = SamplingRate, Stats = stats };

            var contexts = sentences.Select(s => new SentenceContext { Text = s }).ToList();
            int degree = Math.Clamp(_config?.ParallelSentenceDegree ?? 1, 1, Math.Max(1, contexts.Count));
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var ct = linkedCts.Token;
            StartPrefetch(contexts, effectiveOptions, globalLangHint, degree, ct);

            var audioUnits = new List<(float[] Audio, AudioBoundaryKind BoundaryBefore)>();
            int totalTokens = 0;
            var vocoderChain = Task.CompletedTask;
            var pendingAudio = new List<Task<(float[] audio, int tokens)>>();
            using var decodeGate = new SemaphoreSlim(degree, degree);
            var t2sTasks = new List<Task<(long[] tokens, G2PResult res)>>();

            try
            {
                foreach (var ctx in contexts)
                {
                    var captured = ctx;
                    t2sTasks.Add(Task.Run(async () =>
                    {
                        if (captured.PreprocessTask != null) await captured.PreprocessTask.ConfigureAwait(false);
                        if (captured.G2p == null || captured.BertFeat == null) return (Array.Empty<long>(), default);

                        G2PResult res = captured.G2p.Value;
                        float[] bertFeat = captured.BertFeat!;
                        try
                        {
                            await decodeGate.WaitAsync(ct).ConfigureAwait(false);
                            try
                            {
                                ct.ThrowIfCancellationRequested();
                                var decodeSw = PerfStats.Enabled ? Stopwatch.StartNew() : null;
                                var pred = _engine.RunT2S(
                                    res.PhoneIds, bertFeat, res.PhoneIds.Length,
                                    snapshot.RefPhoneIds, snapshot.RefBertFlat, snapshot.RefPhoneIds.Length,
                                    snapshot.SslContent, res.LanguageTags, effectiveOptions, ct);
                                if (decodeSw != null) stats.DecodeMs += decodeSw.Elapsed.TotalMilliseconds;
                                return (pred, res);
                            }
                            finally
                            {
                                decodeGate.Release();
                            }
                        }
                        finally
                        {
                            ArrayPool<float>.Shared.Return(bertFeat);
                            captured.BertFeat = null;
                        }
                    }, CancellationToken.None));
                }

                for (int sentenceIndex = 0; sentenceIndex < t2sTasks.Count; sentenceIndex++)
                {
                    var (predSemantic, res) = await t2sTasks[sentenceIndex].ConfigureAwait(false);
                    if (predSemantic.Length == 0) continue;

                    var phoneIds = res.PhoneIds;
                    var refAudio = snapshot.RefAudio32k;
                    var ge = snapshot.Ge;
                    var geAdvanced = snapshot.GeAdvanced;
                    var speed = ResolveEffectiveSpeed(effectiveOptions.Speed, snapshot);
                    var sentenceOrdinal = sentenceIndex;
                    var prev = vocoderChain;
                    var next = Task.Run(async () =>
                    {
                        await prev.ConfigureAwait(false);
                        ct.ThrowIfCancellationRequested();
                        var vocSw = PerfStats.Enabled ? Stopwatch.StartNew() : null;
                        var audio = _engine.RunVocoder(phoneIds, predSemantic, refAudio, out int audioLen, ge, geAdvanced, speed, ct);
                        if (vocSw != null) stats.VocoderMs += vocSw.Elapsed.TotalMilliseconds;
                        try
                        {
                            var audioData = new float[audioLen];
                            Array.Copy(audio, 0, audioData, 0, audioLen);
                            if (PerfStats.Enabled) PerfStats.AddSentence(sentenceOrdinal, predSemantic.Length, audioLen);
                            return (audioData, predSemantic.Length);
                        }
                        finally
                        {
                            _engine.ReturnAudioBuffer(audio);
                        }
                    }, CancellationToken.None);
                    vocoderChain = next;
                    pendingAudio.Add(next);
                }

                foreach (var t in pendingAudio)
                {
                    var (audioData, tokens) = await t.ConfigureAwait(false);
                    if (audioData.Length > 0)
                    {
                        audioUnits.Add((audioData, audioUnits.Count == 0 ? AudioBoundaryKind.None : AudioBoundaryKind.Sentence));
                    }
                    totalTokens += tokens;
                }
                stats.Sentences = contexts.Count;
                stats.Tokens = totalTokens;
                totalSw.Stop();
                stats.TotalMs = totalSw.Elapsed.TotalMilliseconds;
            }
            catch
            {
                linkedCts.Cancel();
                throw;
            }
            finally
            {
                foreach (var t in t2sTasks)
                {
                    if (!t.IsCompleted)
                    {
                        try { await t.ConfigureAwait(false); } catch { }
                    }
                }
                foreach (var t in pendingAudio)
                {
                    if (!t.IsCompleted)
                    {
                        try { await t.ConfigureAwait(false); } catch { }
                    }
                }
                foreach (var ctx in contexts)
                {
                    if (ctx.PreprocessTask != null)
                    {
                        try { await ctx.PreprocessTask.ConfigureAwait(false); } catch { }
                    }
                    if (ctx.BertFeat != null)
                    {
                        ArrayPool<float>.Shared.Return(ctx.BertFeat);
                        ctx.BertFeat = null;
                    }
                }
            }

            float[] stitchedAudio = AudioBoundaryStitcher.StitchBatch(
                audioUnits, SamplingRate, sentencePauseMs, boundaryFadeMs);
            var tailCheck = QualityGuard.CheckAudioTail(stitchedAudio, SamplingRate);
            if (tailCheck.AnyIssue)
                Console.WriteLine($"[QualityGuard] Audio tail check: {tailCheck.Reason}");
            return new TtsResult
            {
                Audio = stitchedAudio,
                TokenCount = totalTokens,
                SampleRate = SamplingRate,
                Stats = stats
            };
        }

        public async IAsyncEnumerable<float[]> PredictStreamAsync(
            string text, TtsOptions options,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var snapshot = EnsureReferenceLoaded(options.AvatarId, options.ReferenceId, options.EmotionId, options.EmotionAlpha);
            var effectiveOptions = ResolveOptions(options);
            var (sentencePauseMs, boundaryFadeMs) = AudioBoundaryStitcher.ResolveSettings(effectiveOptions, _config);
            var stitcher = new AudioBoundaryStitcher(SamplingRate, sentencePauseMs, boundaryFadeMs);

            string normalized = LanguageDetector.NormalizePunctuation(text);
            var sentencesText = LanguageDetector.SplitSentences(normalized);
            if (sentencesText.Count == 0) yield break;

            var contexts = sentencesText.Select(s => new SentenceContext { Text = s }).ToList();
            var overallMode = LanguageDetector.DetectMode(normalized);
            string? globalLangHint = overallMode == LanguageDetector.LanguageMode.Japanese ? "ja" : null;
            int prefetchDegree = Math.Clamp(_config?.ParallelSentenceDegree ?? 1, 1, Math.Max(1, contexts.Count));
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var ct = linkedCts.Token;
            StartPrefetch(contexts, effectiveOptions, globalLangHint, prefetchDegree, ct);
            var mainChannel = Channel.CreateBounded<float[]>(new BoundedChannelOptions(32)
            {
                SingleReader = true,
                SingleWriter = false,
                FullMode = BoundedChannelFullMode.Wait
            });

            var producer = Task.Run(async () =>
            {
                Task audioChain = Task.CompletedTask;
                bool firstAudioChecked = false;
                bool previousProduced = false;
                try
                {
                    for (int sentenceIdx = 0; sentenceIdx < contexts.Count; sentenceIdx++)
                    {
                        var ctx = contexts[sentenceIdx];
                        ct.ThrowIfCancellationRequested();
                        if (ctx.PreprocessTask != null) await ctx.PreprocessTask.ConfigureAwait(false);
                        if (ctx.G2p == null || ctx.BertFeat == null) continue;

                        G2PResult res = ctx.G2p.Value;
                        float[] bertFeat = ctx.BertFeat!;
                        var prevAudio = audioChain;
                        float speed = ResolveEffectiveSpeed(effectiveOptions.Speed, snapshot);

                        int lastAudioLength = 0;
                        var tokenChannel = Channel.CreateBounded<(long[] tokens, bool isFinal)>(new BoundedChannelOptions(16)
                        {
                            SingleReader = true,
                            SingleWriter = true,
                            FullMode = BoundedChannelFullMode.Wait
                        });
                        int nextVocoderThreshold = effectiveOptions.StreamingChunkSize;

                        // The audio task is chained after the previous sentence's audio task so vocoder
                        // calls and boundaries stay ordered, while the producer can immediately start
                        // decoding the next sentence (cross-sentence overlap).
                        var thisAudio = Task.Run(async () =>
                        {
                            bool producedHere = false;
                            try
                            {
                                await prevAudio.ConfigureAwait(false);
                                ct.ThrowIfCancellationRequested();

                                // Emit the boundary between the previous sentence and this one only
                                // after the previous audio has actually been produced.
                                if (previousProduced)
                                {
                                    float[] boundaryChunk = stitcher.CompleteUnit(AudioBoundaryKind.Sentence);
                                    if (boundaryChunk.Length > 0)
                                        await mainChannel.Writer.WriteAsync(boundaryChunk, ct).ConfigureAwait(false);
                                }

                                await foreach (var item in tokenChannel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
                                {
                                    ct.ThrowIfCancellationRequested();
                                    var (tokens, isFinal) = item;
                                    float[] fullAudio = _engine.RunVocoder(
                                        res.PhoneIds, tokens, snapshot.RefAudio32k, out int currentTotalLen,
                                        snapshot.Ge, snapshot.GeAdvanced, speed, ct);
                                    try
                                    {
                                        int newSamplesToPush = currentTotalLen - lastAudioLength;
                                        if (newSamplesToPush > 0)
                                        {
                                            producedHere = true;
                                            var newSlice = fullAudio.AsSpan(currentTotalLen - newSamplesToPush, newSamplesToPush);
                                            float[] ready = stitcher.WriteChunk(newSlice, holdBackTail: true);
                                            lastAudioLength = currentTotalLen;
                                            if (!firstAudioChecked && ready.Length > 0)
                                            {
                                                firstAudioChecked = true;
                                                var firstCheck = QualityGuard.CheckAudioChunk(ready);
                                                if (firstCheck.AnyIssue)
                                                    Console.WriteLine($"[QualityGuard] First streaming chunk check: {firstCheck.Reason}");
                                            }
                                            if (ready.Length > 0)
                                                await mainChannel.Writer.WriteAsync(ready, ct).ConfigureAwait(false);
                                        }
                                    }
                                    finally
                                    {
                                        _engine.ReturnAudioBuffer(fullAudio);
                                    }
                                }

                                previousProduced = producedHere;
                            }
                            catch (Exception ex)
                            {
                                mainChannel.Writer.TryComplete(ex);
                                throw;
                            }
                        }, CancellationToken.None);
                        audioChain = thisAudio;

                        try
                        {
                            _engine.RunT2SStreamingTokens(
                                res.PhoneIds, bertFeat, res.PhoneIds.Length,
                                snapshot.RefPhoneIds, snapshot.RefBertFlat, snapshot.RefPhoneIds.Length,
                                snapshot.SslContent,
                                chunkSize: effectiveOptions.StreamingChunkSize,
                                onTokenChunk: (tokens, isFinal) =>
                                {
                                    if (isFinal || tokens.Length >= nextVocoderThreshold)
                                    {
                                        tokenChannel.Writer.WriteAsync((tokens, isFinal), ct).AsTask().GetAwaiter().GetResult();
                                        float factor = effectiveOptions.VocoderRetriggerFactor > 1.05f ? effectiveOptions.VocoderRetriggerFactor : 1.5f;
                                        nextVocoderThreshold = Math.Max((int)(nextVocoderThreshold * factor), tokens.Length + effectiveOptions.StreamingChunkSize);
                                    }
                                },
                                onRetry: () =>
                                {
                                    while (tokenChannel.Reader.TryRead(out _)) { }
                                    nextVocoderThreshold = effectiveOptions.StreamingChunkSize;
                                    PerfStats.AddRetry();
                                    if (_config?.DebugMode == true) Console.WriteLine("[TtsEngineV1] T2S retry triggered, watermark preserved.");
                                },
                                languageTags: res.LanguageTags,
                                options: effectiveOptions,
                                cancellationToken: ct);
                        }
                        finally
                        {
                            tokenChannel.Writer.TryComplete();
                            if (ctx.BertFeat != null)
                            {
                                ArrayPool<float>.Shared.Return(ctx.BertFeat);
                                ctx.BertFeat = null;
                            }
                        }
                    }

                    // Wait for all chained audio tasks and flush any withheld tail without a trailing pause.
                    await audioChain.ConfigureAwait(false);
                    float[] finalBoundary = stitcher.CompleteUnit(AudioBoundaryKind.None);
                    if (finalBoundary.Length > 0)
                        await mainChannel.Writer.WriteAsync(finalBoundary, ct).ConfigureAwait(false);
                    mainChannel.Writer.TryComplete();
                }
                catch (Exception ex)
                {
                    mainChannel.Writer.TryComplete(ex);
                }
                finally
                {
                    // Ensure every chained vocoder task is observed even on cancellation/error.
                    try { await audioChain.ConfigureAwait(false); } catch { }
                }
            }, CancellationToken.None);

            try
            {
                await foreach (var chunk in mainChannel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                    yield return chunk;
            }
            finally
            {
                try { linkedCts.Cancel(); } catch { }
                try { await producer.ConfigureAwait(false); } catch { }
                foreach (var ctx in contexts)
                {
                    if (ctx.PreprocessTask != null)
                    {
                        try { await ctx.PreprocessTask.ConfigureAwait(false); } catch { }
                    }
                    if (ctx.BertFeat != null)
                    {
                        ArrayPool<float>.Shared.Return(ctx.BertFeat);
                        ctx.BertFeat = null;
                    }
                }
            }
        }

        private TtsOptions ResolveOptions(TtsOptions options)
        {
            // Apply per-call defaults without mutating the caller's object.
            return new TtsOptions
            {
                Speed = options.Speed,
                NoiseScale = options.NoiseScale,
                Temperature = options.Temperature,
                TopK = options.TopK,
                StreamingChunkSize = options.StreamingChunkSize,
                VocoderRetriggerFactor = options.VocoderRetriggerFactor,
                AvatarId = options.AvatarId,
                ReferenceId = options.ReferenceId,
                EmotionId = options.EmotionId,
                EmotionAlpha = options.EmotionAlpha,
                G2PPriorityMode = options.G2PPriorityMode,
                MaxRetries = options.MaxRetries,
                MinTokenMultiplierChinese = options.MinTokenMultiplierChinese,
                MinTokenMultiplierJapanese = options.MinTokenMultiplierJapanese,
                MinTokenMultiplierEnglish = options.MinTokenMultiplierEnglish,
                MinTokenMultiplierOther = options.MinTokenMultiplierOther,
                DebugMode = options.DebugMode,
                Languages = options.Languages != null ? new List<string>(options.Languages) : null,
                SentencePauseMs = options.SentencePauseMs,
                BoundaryFadeMs = options.BoundaryFadeMs
            };
        }

        private (G2PResult res, float[] bertFeat) ProcessFrontendOptimal(
            string text, TtsOptions options, string? explicitLanguage = null, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var shared = _shared ?? throw new InvalidOperationException("TtsEngineV1 is not loaded.");
            var phaseSw = PerfStats.Enabled ? Stopwatch.StartNew() : null;
            var frontendStart = PerfStats.Enabled ? Stopwatch.StartNew() : null;
            try
            {
                string normalized = LanguageDetector.NormalizePunctuation(text);

                G2PResult res;
                var g2pSw = PerfStats.Enabled ? Stopwatch.StartNew() : null;
                lock (shared.FrontendLock)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    MixedLanguageG2P g2p = shared.MixedG2p;
                    if (options.Languages != null && options.Languages.Count > 0)
                    {
                        g2p = new MixedLanguageG2P(shared.ChineseG2p, shared.EnglishG2p, shared.JapaneseG2p, options.Languages)
                        {
                            DebugMode = _config?.DebugMode ?? false
                        };
                    }
                    res = g2p.Process(normalized, explicitLanguage, options.G2PPriorityMode);
                }
                if (g2pSw != null)
                {
                    g2pSw.Stop();
                    PerfStats.AddG2P(g2pSw);
                }

                var bertFeat = ExtractBertOptimal(res, cancellationToken);
                return (res, bertFeat);
            }
            finally
            {
                if (phaseSw != null) PerfStats.AddFrontend(phaseSw);
            }
        }

        private float[] ExtractBertOptimal(G2PResult res, CancellationToken cancellationToken = default)
            => ExtractMixedBertOptimal(res, cancellationToken);

        internal float[] ExtractMixedBertOptimal(G2PResult res, CancellationToken cancellationToken = default)
        {
            float[] final = ArrayPool<float>.Shared.Rent(res.PhoneIds.Length * 1024);
            Array.Clear(final, 0, final.Length);

            var shared = _shared;
            var bert = shared?.Bert;
            if (shared == null || bert == null || res.Segments == null) return final;

            foreach (var seg in res.Segments)
            {
                cancellationToken.ThrowIfCancellationRequested();
                bool isSupported = seg.Language == PhoneLanguage.Chinese;
                if (isSupported && !string.IsNullOrWhiteSpace(seg.Text) && seg.Word2Ph.Length > 0)
                {
                    try
                    {
                        string bertText = seg.Text;
                        int[] bertWord2Ph = seg.Word2Ph;
                        PhoneSpan[]? spans = seg.PhoneSpans;

                        // Legacy fallback for segments without explicit phone spans: strip spaces
                        // (the BERT tokenizer ignores them while ChineseG2P emits SP phonemes for them).
                        if (spans == null)
                        {
                            var cleanChars = new List<char>();
                            var cleanW2P = new List<int>();
                            int charIdx = 0;
                            for (int w = 0; w < bertWord2Ph.Length && charIdx < bertText.Length; w++)
                            {
                                char c = bertText[charIdx];
                                if (char.IsWhiteSpace(c))
                                {
                                    charIdx++;
                                    continue;
                                }
                                cleanChars.Add(c);
                                cleanW2P.Add(bertWord2Ph[w]);
                                charIdx++;
                            }
                            bertText = new string(cleanChars.ToArray());
                            bertWord2Ph = cleanW2P.ToArray();
                        }

                        if (bertWord2Ph.Length > 0 && !string.IsNullOrEmpty(bertText))
                        {
                            float[,]? feat;
                            string cacheKey = bert.MakeCacheKey(bertText, bertWord2Ph, spans);
                            if (bert.TryGetCached(cacheKey, out var cached))
                            {
                                feat = cached;
                            }
                            else
                            {
                                // Tokenization under the shared frontend lock; ONNX inference outside it
                                // (bounded by BertConcurrencyGate) so pooled engines can overlap BERT runs.
                                RobertaFeatureExtractor.BertInput? prepared = null;
                                lock (shared.FrontendLock)
                                {
                                    if (!bert.TryGetCached(cacheKey, out cached))
                                        prepared = bert.Prepare(bertText, bertWord2Ph, spans);
                                    else
                                        feat = cached;
                                }

                                if (prepared != null)
                                {
                                    bool entered = false;
                                    try
                                    {
                                        shared.BertConcurrencyGate.Wait(cancellationToken);
                                        entered = true;
                                        var bertSw = PerfStats.Enabled ? Stopwatch.StartNew() : null;
                                        var computed = bert.ExtractPrepared(prepared, cancellationToken);
                                        if (bertSw != null) PerfStats.AddBert(bertSw);
                                        lock (shared.FrontendLock)
                                        {
                                            bert.PutCached(cacheKey, computed);
                                        }
                                        feat = computed;
                                    }
                                    finally
                                    {
                                        if (entered) shared.BertConcurrencyGate.Release();
                                    }
                                }
                                else
                                {
                                    feat = cached;
                                }
                            }

                            int rows = Math.Min(feat!.GetLength(0), seg.PhoneCount);
                            rows = Math.Min(rows, res.PhoneIds.Length - seg.StartPhoneIndex);

                            if (rows > 0)
                            {
                                int offset = seg.StartPhoneIndex * 1024;
                                Buffer.BlockCopy(feat, 0, final, offset * sizeof(float), rows * 1024 * sizeof(float));
                            }
                        }
                    }
                    catch (OperationCanceledException)
                    {
                        throw;
                    }
                    catch (Exception ex)
                    {
                        if (_config?.DebugMode == true)
                            Console.WriteLine($"[TtsEngineV1] Mixed BERT extraction failed for segment: {ex.Message}");
                    }
                }
            }
            return final;
        }

        public void Dispose()
        {
            var shared = Interlocked.Exchange(ref _shared, null);
            shared?.Dispose();
            lock (_referenceLock)
            {
                _snapshot = ReferenceSnapshot.Empty;
                _refCache = null;
            }
        }
    }
}
