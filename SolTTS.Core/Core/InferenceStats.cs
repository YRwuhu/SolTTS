using System;
using System.Collections.Generic;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// Per-request stage timing statistics for the V1 pipeline. Populated on a best-effort basis
    /// when <see cref="PerfStats.Enabled"/> is on (or always for coarse totals in the SDK).
    /// </summary>
    public sealed class InferenceStats
    {
        public double QueueWaitMs { get; set; }
        public double FrontendMs { get; set; }
        public double G2pMs { get; set; }
        public double BertMs { get; set; }
        public double DecodeMs { get; set; }
        public double VocoderMs { get; set; }
        public double TotalMs { get; set; }
        public int Sentences { get; set; }
        public int Tokens { get; set; }
        public int Retries { get; set; }
        public int QualityRetries { get; set; }

        /// <summary>Merge another stats object into this one (used when aggregating per-sentence timings).</summary>
        public void Merge(InferenceStats other)
        {
            QueueWaitMs += other.QueueWaitMs;
            FrontendMs += other.FrontendMs;
            G2pMs += other.G2pMs;
            BertMs += other.BertMs;
            DecodeMs += other.DecodeMs;
            VocoderMs += other.VocoderMs;
            Sentences += other.Sentences;
            Tokens += other.Tokens;
            Retries += other.Retries;
            QualityRetries += other.QualityRetries;
        }

        public IReadOnlyDictionary<string, object> ToDictionary() => new Dictionary<string, object>
        {
            ["queueWaitMs"] = Math.Round(QueueWaitMs, 2),
            ["frontendMs"] = Math.Round(FrontendMs, 2),
            ["g2pMs"] = Math.Round(G2pMs, 2),
            ["bertMs"] = Math.Round(BertMs, 2),
            ["decodeMs"] = Math.Round(DecodeMs, 2),
            ["vocoderMs"] = Math.Round(VocoderMs, 2),
            ["totalMs"] = Math.Round(TotalMs, 2),
            ["sentences"] = Sentences,
            ["tokens"] = Tokens,
            ["retries"] = Retries,
            ["qualityRetries"] = QualityRetries
        };
    }
}
