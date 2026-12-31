using System;
using System.Collections.Generic;
using System.Linq;
using NAudio.Wave;
using SolTTS.Core.Core;
using SolTTS.Core.Utils;
using Xunit;

namespace SolTTS.Tests
{
    public sealed class AudioPipelineAndGuardTests
    {
        [Fact]
        public void AudioPipelinePreservesTotalSampleCountAcrossBoundaries()
        {
            using var pipeline = new AudioPipeline(32000, 20, 20);
            int totalOut = 0;
            var chunks = new[] { 1000, 300, 50, 2000, 640, 128 };
            for (int c = 0; c < chunks.Length; c++)
            {
                var input = Enumerable.Repeat(0.25f, chunks[c]).ToArray();
                var (buf, len) = pipeline.ProcessChunk(input, chunks[c], isFinal: c == chunks.Length - 1);
                totalOut += len / 2;
                System.Buffers.ArrayPool<byte>.Shared.Return(buf);
            }
            Assert.Equal(chunks.Sum(), totalOut);
        }

        [Fact]
        public void ResetClearsHighPassState()
        {
            var hp = new HighPassFilter(32000, 20);
            var samples = Enumerable.Repeat(1f, 100).ToArray();
            hp.Process(samples);
            hp.Reset();
            var fresh = new HighPassFilter(32000, 20);
            var a = Enumerable.Repeat(0.5f, 16).ToArray();
            var b = Enumerable.Repeat(0.5f, 16).ToArray();
            hp.Process(a);
            fresh.Process(b);
            Assert.Equal(b, a);

            using var pipeline = new AudioPipeline(32000, 20, 20);
            var (p1, l1) = pipeline.ProcessChunk(new float[1000], 1000, false);
            System.Buffers.ArrayPool<byte>.Shared.Return(p1);
            pipeline.Reset();
            var (p2, l2) = pipeline.ProcessChunk(Enumerable.Repeat(0.2f, 1000).ToArray(), 1000, true);
            System.Buffers.ArrayPool<byte>.Shared.Return(p2);
        }

        [Fact]
        public void LockFreeWaveProviderTracksDropsAndPadding()
        {
            var provider = new LockFreeWaveProvider(new WaveFormat(32000, 16, 1), 32);
            // 16 bytes = 8 samples; write 20 bytes then 20 more -> second drops
            provider.AddSamples(new byte[20], 0, 20);
            provider.AddSamples(new byte[20], 0, 20);
            Assert.Equal(20, provider.DroppedBytes);
            Assert.Equal(1, provider.DroppedChunks);

            var read = new byte[40];
            int n = provider.Read(read, 0, 40);
            Assert.Equal(40, n); // 20 data + 20 silence padding
            Assert.Equal(20, provider.PaddingBytes);
        }

        [Fact]
        public void QualityGuardDetectsTokenLoopsButNotNormalText()
        {
            var loop = new List<long>();
            for (int i = 0; i < 8; i++) { loop.Add(10); loop.Add(20); loop.Add(30); }
            Assert.True(QualityGuard.CheckTokens(loop).TokenLoopDetected);

            var constant = Enumerable.Repeat(5L, 20).ToList();
            Assert.True(QualityGuard.CheckTokens(constant).TokenLoopDetected);

            var normal = Enumerable.Range(100, 40).Select(i => (long)i).ToList();
            Assert.False(QualityGuard.CheckTokens(normal).TokenLoopDetected);
        }

        [Fact]
        public void QualityGuardDetectsSilentNoisyAndHarshTail()
        {
            var silent = new float[3200];
            Assert.True(QualityGuard.CheckAudioChunk(silent).FirstChunkSilent);

            var clipped = Enumerable.Repeat(1.0f, 3200).ToArray();
            Assert.True(QualityGuard.CheckAudioChunk(clipped).FirstChunkNoisy);

            var noisy = new float[3200];
            for (int i = 0; i < noisy.Length; i++) noisy[i] = (i % 2 == 0 ? 0.8f : -0.8f);
            Assert.True(QualityGuard.CheckAudioChunk(noisy).AnyIssue);

            var tail = new float[32000 * 2];
            for (int i = 0; i < tail.Length; i++) tail[i] = 0.02f * MathF.Sin(i * 0.01f);
            int start = tail.Length - 32000 * 120 / 1000;
            for (int i = start; i < tail.Length; i++) tail[i] = (i % 2 == 0 ? 0.8f : -0.8f);
            Assert.True(QualityGuard.CheckAudioTail(tail, 32000).HighFrequencyTail);
        }

        [Fact]
        public void BertCacheKeyIncludesTextAlignmentAndSpans()
        {
            int[] w2p = { 1, 2 };
            var spanA = new[] { new SolTTS.Core.Frontend.G2P.Common.PhoneSpan(0, 1, 0, 1) };
            var spanB = new[] { new SolTTS.Core.Frontend.G2P.Common.PhoneSpan(0, 1, 0, 2) };
            string a = SolTTS.Core.Frontend.BERT.BertFeatureCache.MakeKey("你好", w2p, spanA);
            string b = SolTTS.Core.Frontend.BERT.BertFeatureCache.MakeKey("你好", w2p, spanB);
            string c = SolTTS.Core.Frontend.BERT.BertFeatureCache.MakeKey("你好", w2p, null);
            Assert.NotEqual(a, b);
            Assert.NotEqual(a, c);
            var cache = new SolTTS.Core.Frontend.BERT.BertFeatureCache(2);
            var feat = new float[1, 2];
            cache.Set(a, feat);
            Assert.True(cache.TryGet(a, out var got));
            Assert.Same(feat, got);
            Assert.False(cache.TryGet(b, out _));
        }
    }
}
