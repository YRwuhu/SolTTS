using System;
using System.Collections.Generic;
using System.Linq;
using SolTTS.Core.Config;
using SolTTS.Core.Core;
using Xunit;

namespace SolTTS.Tests
{
    public sealed class BoundaryStitcherTests
    {
        [Fact]
        public void PassthroughPreservesLengths()
        {
            var units = new List<(float[], AudioBoundaryKind)>
            {
                (Enumerable.Repeat(0.1f, 100).ToArray(), AudioBoundaryKind.None),
                (Enumerable.Repeat(0.2f, 50).ToArray(), AudioBoundaryKind.Sentence)
            };
            var result = AudioBoundaryStitcher.StitchBatch(units, 32000, 0, 0);
            Assert.Equal(150, result.Length);
            Assert.Equal(0.1f, result[0]);
            Assert.Equal(0.2f, result[149]);
        }

        [Fact]
        public void PauseAndFadeAddBoundarySamples()
        {
            var units = new List<(float[], AudioBoundaryKind)>
            {
                (Enumerable.Repeat(0.5f, 1000).ToArray(), AudioBoundaryKind.None),
                (Enumerable.Repeat(0.5f, 1000).ToArray(), AudioBoundaryKind.Sentence)
            };
            var result = AudioBoundaryStitcher.StitchBatch(units, 32000, 200, 10);
            int pause = 32000 * 200 / 1000;
            int fade = 32000 * 10 / 1000;
            // tail withheld (fade) is emitted within the first unit boundary, plus pause; total = 2000 + pause
            Assert.Equal(2000 + pause, result.Length);
            Assert.Contains(0f, result.Skip(1000).Take(pause));
            Assert.Equal(0, AudioBoundaryStitcher.ValidateSettings(200, 10) == null ? 0 : 1);
            Assert.NotNull(AudioBoundaryStitcher.ValidateSettings(-1, 10));
        }

        [Fact]
        public void StitcherWriteAndCompleteDoesNotLoseSamples()
        {
            var stitcher = new AudioBoundaryStitcher(32000, 100, 0);
            var all = new List<float>();
            var chunk = Enumerable.Range(0, 1000).Select(i => i * 0.001f).ToArray();
            all.AddRange(stitcher.WriteChunk(chunk, holdBackTail: true));
            all.AddRange(stitcher.CompleteUnit(AudioBoundaryKind.None));
            Assert.Equal(1000, all.Count);
        }
    }
}
