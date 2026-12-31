using System;
using System.Collections.Generic;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// Result of a lightweight V1 quality guard check.
    /// </summary>
    public readonly record struct QualityGuardResult(
        bool TokenLoopDetected,
        bool FirstChunkSilent,
        bool FirstChunkNoisy,
        bool HighFrequencyTail,
        string? Reason)
    {
        public bool AnyIssue => TokenLoopDetected || FirstChunkSilent || FirstChunkNoisy || HighFrequencyTail;
        public static QualityGuardResult Ok => new(false, false, false, false, null);
    }

    /// <summary>
    /// Heuristic quality guard adapted for the V1 engine:
    ///  - semantic token repetition / loop detection;
    ///  - first audio chunk silence / noise detection;
    ///  - high-frequency tail detection.
    /// Detection is side-effect free; callers decide whether to only log or retry.
    /// </summary>
    public static class QualityGuard
    {
        /// <summary>
        /// Detect degenerate semantic-token loops. Conservative thresholds avoid flagging normal speech.
        /// </summary>
        public static QualityGuardResult CheckTokens(IReadOnlyList<long>? tokens)
        {
            if (tokens == null || tokens.Count < 12)
                return QualityGuardResult.Ok;

            // 1. Repeated short period at the end: e.g. [a,b,a,b,a,b,a,b] or constant token runs.
            int maxPeriod = Math.Min(12, tokens.Count / 4);
            for (int period = 1; period <= maxPeriod; period++)
            {
                if (tokens.Count < period * 4) continue;
                int matches = 0;
                int start = tokens.Count - period * 4;
                for (int i = start + period; i < tokens.Count; i++)
                {
                    if (tokens[i] == tokens[i - period]) matches++;
                }
                if (matches >= period * 3)
                {
                    return new QualityGuardResult(true, false, false, false,
                        $"repeated token period {period} in trailing {period * 4} tokens");
                }
            }

            // 2. Dominant token runs over the trailing window.
            int window = Math.Min(tokens.Count, 64);
            var counts = new Dictionary<long, int>(window);
            int run = 1, maxRun = 1;
            for (int i = tokens.Count - window; i < tokens.Count; i++)
            {
                counts.TryGetValue(tokens[i], out int c);
                counts[tokens[i]] = c + 1;
                if (i > tokens.Count - window && tokens[i] == tokens[i - 1])
                {
                    run++;
                    if (run > maxRun) maxRun = run;
                }
                else
                {
                    run = 1;
                }
            }
            if (maxRun >= 16)
                return new QualityGuardResult(true, false, false, false, $"token run of length {maxRun}");
            int maxCount = 0;
            foreach (var kv in counts)
                if (kv.Value > maxCount) maxCount = kv.Value;
            if (window >= 24 && maxCount >= (int)(window * 0.75))
                return new QualityGuardResult(true, false, false, false, $"dominant token ({maxCount}/{window})");

            // 3. Repeated 3-gram loops in the trailing window.
            if (tokens.Count >= 30)
            {
                var ngrams = new Dictionary<(long, long, long), int>();
                int scanStart = Math.Max(0, tokens.Count - 60);
                for (int i = scanStart; i + 2 < tokens.Count; i++)
                {
                    var key = (tokens[i], tokens[i + 1], tokens[i + 2]);
                    ngrams.TryGetValue(key, out int c);
                    ngrams[key] = c + 1;
                    if (c + 1 >= 8)
                        return new QualityGuardResult(true, false, false, false,
                            $"3-gram repeated {c + 1} times in trailing window");
                }
            }

            return QualityGuardResult.Ok;
        }

        /// <summary>Check a streaming audio chunk for silence or harsh noise/clipping.</summary>
        public static QualityGuardResult CheckAudioChunk(float[]? samples, int validLength = -1)
        {
            if (samples == null) return QualityGuardResult.Ok;
            int len = validLength < 0 ? samples.Length : Math.Min(validLength, samples.Length);
            if (len <= 0) return QualityGuardResult.Ok;

            double sumSq = 0;
            int clipped = 0;
            int nanCount = 0;
            double diffSq = 0;
            float prev = len > 0 ? samples[0] : 0f;
            for (int i = 0; i < len; i++)
            {
                float s = samples[i];
                if (float.IsNaN(s) || float.IsInfinity(s)) { nanCount++; s = 0f; }
                sumSq += (double)s * s;
                if (Math.Abs(s) >= 0.999f) clipped++;
                if (i > 0)
                {
                    double d = s - prev;
                    diffSq += d * d;
                }
                prev = s;
            }

            if (nanCount > 0)
                return new QualityGuardResult(false, false, true, false, $"audio chunk contains {nanCount} non-finite sample(s)");

            double rms = Math.Sqrt(sumSq / len);
            if (rms < 1e-5)
                return new QualityGuardResult(false, true, false, false, $"first audio chunk is silent (rms={rms:E2})");

            double clipRatio = (double)clipped / len;
            if (clipRatio > 0.05)
                return new QualityGuardResult(false, false, true, false, $"audio chunk clipping ratio {clipRatio:P1}");

            double diffRms = len > 1 ? Math.Sqrt(diffSq / (len - 1)) : 0;
            if (diffRms > 0.5 && rms > 0.05)
                return new QualityGuardResult(false, false, true, false, $"audio chunk high-frequency noise (diffRms={diffRms:F3})");

            return QualityGuardResult.Ok;
        }

        /// <summary>Check the tail of a rendered utterance for high-frequency noise / clipped ringing.</summary>
        public static QualityGuardResult CheckAudioTail(float[]? samples, int sampleRate, int tailMs = 120)
        {
            if (samples == null || samples.Length == 0 || sampleRate <= 0) return QualityGuardResult.Ok;
            int tailLen = Math.Min(samples.Length, Math.Max(1, sampleRate * tailMs / 1000));
            int start = samples.Length - tailLen;
            double sumSq = 0, diffSq = 0;
            int clipped = 0;
            for (int i = start; i < samples.Length; i++)
            {
                float s = samples[i];
                if (!float.IsFinite(s)) { clipped++; continue; }
                sumSq += (double)s * s;
                if (Math.Abs(s) >= 0.999f) clipped++;
                if (i > start)
                {
                    double d = samples[i] - samples[i - 1];
                    diffSq += d * d;
                }
            }
            double rms = Math.Sqrt(sumSq / tailLen);
            double diffRms = tailLen > 1 ? Math.Sqrt(diffSq / (tailLen - 1)) : 0;
            if (rms > 0.08 && diffRms / Math.Max(rms, 1e-9) > 1.6)
                return new QualityGuardResult(false, false, false, true,
                    $"high-frequency tail (rms={rms:F3}, diffRms={diffRms:F3})");
            if ((double)clipped / tailLen > 0.2)
                return new QualityGuardResult(false, false, false, true, "tail contains sustained clipping");
            return QualityGuardResult.Ok;
        }
    }
}
