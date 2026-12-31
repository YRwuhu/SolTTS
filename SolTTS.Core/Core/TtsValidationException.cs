using System;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// Request parameter / input text validation failure (maps to HTTP 400).
    /// Distinct from internal engine state errors (InvalidOperationException / model not loaded).
    /// </summary>
    public sealed class TtsValidationException : InvalidOperationException
    {
        public TtsValidationException(string message) : base(message) { }
    }
}
