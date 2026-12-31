using System;
using System.Buffers;
using System.Runtime.InteropServices;
using SolTTS.Core.Utils;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// Audio post-processing pipeline: high-pass filtering, crossfade boundary smoothing and PCM16 conversion.
    /// </summary>
    public class AudioPipeline : IDisposable
    {
        private readonly int _sampleRate;
        private readonly int _crossFadeSamples;
        private readonly HighPassFilter _hpFilter;

        // Withheld tail from the last processed chunk (up to _crossFadeSamples).
        private float[]? _prevChunkTail;
        private int _prevTailLen;

        private readonly object _lock = new();

        public AudioPipeline(int sampleRate = 32000, int crossFadeMs = 20, int hpCutoff = 20)
        {
            if (sampleRate <= 0) throw new ArgumentOutOfRangeException(nameof(sampleRate));
            _sampleRate = sampleRate;
            _crossFadeSamples = Math.Max(0, (sampleRate * crossFadeMs) / 1000);
            _hpFilter = new HighPassFilter(sampleRate, hpCutoff);

            _prevChunkTail = ArrayPool<float>.Shared.Rent(Math.Max(1, _crossFadeSamples));
            _prevTailLen = 0;
        }

        /// <summary>
        /// Process one audio chunk.
        /// Every input sample is preserved exactly once in the output stream (except for the intended
        /// fade-in/fade-out windows): the tail withheld from one chunk is emitted together with the next.
        /// </summary>
        /// <param name="input">Input audio (float[])</param>
        /// <param name="length">Number of valid samples in input</param>
        /// <param name="isFinal">Whether this is the last chunk</param>
        /// <returns>Rented byte[] buffer (PCM16). The caller must return it to ArrayPool.</returns>
        public (byte[] pcmBuffer, int pcmLength) ProcessChunk(float[] input, int length, bool isFinal)
        {
            lock (_lock)
            {
                if (length < 0) length = 0;
                if (length > input.Length) length = input.Length;

                // 1. Apply high-pass filtering (in place) on the new samples.
                if (length > 0)
                    _hpFilter.Process(input.AsSpan(0, length));

                // 2. Assemble the stream: withheld tail + new input.
                int tailLen = _prevTailLen;
                int totalLen = tailLen + length;
                float[]? combined = null;
                float[] work;
                try
                {
                    if (tailLen == 0)
                    {
                        work = input;
                    }
                    else
                    {
                        combined = ArrayPool<float>.Shared.Rent(Math.Max(1, totalLen));
                        Array.Copy(_prevChunkTail!, 0, combined, 0, tailLen);
                        if (length > 0)
                            Array.Copy(input, 0, combined, tailLen, length);
                        work = combined;
                    }

                    // 3. Smooth the boundary between the old tail and the new input (if both exist).
                    if (tailLen > 0 && length > 0 && _crossFadeSamples > 0)
                    {
                        int w = Math.Min(_crossFadeSamples, Math.Min(tailLen, length));
                        if (w > 0)
                        {
                            // Fade out the last w tail samples and fade in the first w input samples.
                            int tailStart = tailLen - w;
                            for (int i = 0; i < w; i++)
                            {
                                float t = (i + 1f) / (w + 1f);
                                work[tailStart + i] *= (1f - t);
                                work[tailLen + i] *= t;
                            }
                        }
                    }

                    int emitLen;
                    int newTailLen;
                    if (isFinal)
                    {
                        emitLen = totalLen;
                        newTailLen = 0;
                        // Fade out the final chunk end.
                        if (_crossFadeSamples > 0 && emitLen > 0)
                        {
                            int fade = Math.Min(_crossFadeSamples, emitLen);
                            int start = emitLen - fade;
                            for (int i = 0; i < fade; i++)
                            {
                                float gain = 1f - (i + 1f) / (fade + 1f);
                                work[start + i] *= gain;
                            }
                        }
                    }
                    else
                    {
                        newTailLen = Math.Min(_crossFadeSamples, totalLen);
                        emitLen = totalLen - newTailLen;
                    }

                    // 4. Save the new tail (before conversion; work may alias input/combined).
                    if (newTailLen > 0)
                    {
                        if (_prevChunkTail!.Length < newTailLen)
                            Array.Resize(ref _prevChunkTail, newTailLen);
                        Array.Copy(work, emitLen, _prevChunkTail, 0, newTailLen);
                    }
                    _prevTailLen = newTailLen;

                    // 5. Convert emitted samples to PCM16.
                    byte[] pcmBuf = ArrayPool<byte>.Shared.Rent(Math.Max(1, emitLen * 2));
                    if (emitLen > 0)
                    {
                        var pcmShorts = MemoryMarshal.Cast<byte, short>(pcmBuf.AsSpan(0, emitLen * 2));
                        for (int i = 0; i < emitLen; i++)
                        {
                            pcmShorts[i] = (short)(Math.Clamp(work[i], -1f, 1f) * 32767);
                        }
                    }
                    return (pcmBuf, emitLen * 2);
                }
                finally
                {
                    if (combined != null)
                        ArrayPool<float>.Shared.Return(combined);
                }
            }
        }

        /// <summary>Clear all internal filter and crossfade state.</summary>
        public void Reset()
        {
            lock (_lock)
            {
                _prevTailLen = 0;
                _hpFilter.Reset();
            }
        }

        public void Dispose()
        {
            lock (_lock)
            {
                if (_prevChunkTail != null)
                {
                    ArrayPool<float>.Shared.Return(_prevChunkTail);
                    _prevChunkTail = null;
                }
            }
        }
    }
}
