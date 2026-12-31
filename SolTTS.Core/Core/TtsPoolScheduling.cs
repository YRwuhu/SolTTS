using System;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// Priority used when leasing an engine from <see cref="TtsEnginePool"/>.
    /// </summary>
    public enum EngineLeasePriority
    {
        /// <summary>Normal priority (non-streaming synthesis, batch jobs).</summary>
        Normal = 0,

        /// <summary>High priority (interactive streaming synthesis).</summary>
        High = 1
    }

    /// <summary>
    /// Thrown when an engine pool wait queue is full (maps to HTTP 429).
    /// </summary>
    public sealed class TtsQueueFullException : InvalidOperationException
    {
        public int MaxQueueDepth { get; }
        public int RetryAfterSeconds { get; }
        public EngineLeasePriority? Priority { get; }

        public TtsQueueFullException(
            int maxQueueDepth,
            int retryAfterSeconds = 1,
            EngineLeasePriority? priority = null,
            string? message = null)
            : base(message ?? (priority.HasValue
                ? $"Engine pool {priority.Value} wait queue is full (max queue depth: {maxQueueDepth})."
                : $"Engine pool wait queue is full (max queue depth: {maxQueueDepth})."))
        {
            MaxQueueDepth = maxQueueDepth;
            RetryAfterSeconds = Math.Max(1, retryAfterSeconds);
            Priority = priority;
        }
    }

    /// <summary>
    /// Thrown when waiting for an engine lease times out (maps to HTTP 503).
    /// </summary>
    public sealed class TtsQueueTimeoutException : TimeoutException
    {
        public int TimeoutMs { get; }

        public TtsQueueTimeoutException(int timeoutMs, string? message = null)
            : base(message ?? $"Timed out waiting for an available engine after {timeoutMs} ms.")
        {
            TimeoutMs = timeoutMs;
        }
    }
}
