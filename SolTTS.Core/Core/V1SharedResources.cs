using System;
using System.Collections.Generic;
using System.Threading;
using SolTTS.Core.Config;
using SolTTS.Core.Frontend.BERT;
using SolTTS.Core.Frontend.G2P;
using SolTTS.Core.Frontend.G2P.Chinese;
using SolTTS.Core.Frontend.G2P.English;
using SolTTS.Core.Frontend.G2P.Japanese;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// Explicitly reference-counted owner of the heavy, shareable V1 resources: ONNX sessions
    /// (via <see cref="InferenceEngineV1"/>), BERT extractor, G2P frontends and emotion controller.
    /// Multiple pooled <see cref="TtsEngineV1"/> instances can lease the same resource bundle; the
    /// bundle is disposed exactly once when the last lease is released. This fixes the previous
    /// double-dispose of the shared BERT extractor and leaks of SessionOptions.
    /// </summary>
    internal sealed class V1SharedResources : IDisposable
    {
        private readonly object _lock = new();
        private int _refCount;
        private bool _disposed;

        public TTSConfig Config { get; }
        public InferenceEngineV1 Engine { get; }
        public RobertaFeatureExtractor? Bert { get; }
        public ChineseG2P ChineseG2p { get; }
        public EnglishG2P EnglishG2p { get; }
        public JapaneseG2P? JapaneseG2p { get; }
        public MixedLanguageG2P MixedG2p { get; }
        public MixedLanguageG2P ReferenceG2p { get; }
        public EmotionDirectionController? Emotion { get; }

        /// <summary>Serializes all non-thread-safe frontend operations (G2P, Jieba, OpenJTalk, tokenizer).</summary>
        public object FrontendLock { get; } = new();

        /// <summary>Limits concurrent BERT ONNX inference sessions when pooling is enabled.</summary>
        public SemaphoreSlim BertConcurrencyGate { get; }

        public V1SharedResources(
            TTSConfig config,
            InferenceEngineV1 engine,
            RobertaFeatureExtractor? bert,
            ChineseG2P chineseG2p,
            EnglishG2P englishG2p,
            JapaneseG2P? japaneseG2p,
            MixedLanguageG2P mixedG2p,
            MixedLanguageG2P referenceG2p,
            EmotionDirectionController? emotion,
            int bertConcurrency)
        {
            Config = config;
            Engine = engine;
            Bert = bert;
            ChineseG2p = chineseG2p;
            EnglishG2p = englishG2p;
            JapaneseG2p = japaneseG2p;
            MixedG2p = mixedG2p;
            ReferenceG2p = referenceG2p;
            Emotion = emotion;
            _refCount = 1;
            BertConcurrencyGate = new SemaphoreSlim(Math.Max(1, bertConcurrency), Math.Max(1, bertConcurrency));
        }

        public void AddRef()
        {
            lock (_lock)
            {
                if (_disposed)
                    throw new ObjectDisposedException(nameof(V1SharedResources));
                _refCount++;
            }
        }

        public void Dispose()
        {
            lock (_lock)
            {
                if (_disposed) return;
                if (_refCount > 0)
                {
                    _refCount--;
                    if (_refCount > 0) return;
                }
                _disposed = true;
            }

            try { Bert?.Dispose(); } catch { }
            try { JapaneseG2p?.Dispose(); } catch { }
            try { Engine.Dispose(); } catch { }
            try { BertConcurrencyGate.Dispose(); } catch { }
        }
    }
}
