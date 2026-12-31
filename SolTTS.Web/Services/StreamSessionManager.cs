using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using SolTTS.Core.Core;

namespace SolTTS.Web.Services
{
    public class StreamSession : IDisposable
    {
        public string SessionId { get; set; } = string.Empty;
        internal string Token { get; set; } = string.Empty;
        public string Text { get; set; } = string.Empty;
        public string? AvatarId { get; set; }
        public string? ReferenceId { get; set; }
        public string? EmotionId { get; set; }
        public float? EmotionAlpha { get; set; }
        public float Speed { get; set; }
        public float NoiseScale { get; set; }
        public float Temperature { get; set; }
        public int TopK { get; set; }
        public int StreamingChunkSize { get; set; }
        public int? G2PPriorityMode { get; set; }
        public int? SentencePauseMs { get; set; }
        public int? BoundaryFadeMs { get; set; }
        public List<string>? Languages { get; set; }
        public DateTime CreatedAt { get; set; }
        public DateTime LastActivityUtc { get; set; }
        public bool IsCompleted => Volatile.Read(ref _completed) != 0;
        public bool IsCancelled => _cts.IsCancellationRequested;
        public bool IsRemoved => Volatile.Read(ref _removed) != 0;
        public CancellationToken CancellationToken => _cts.Token;

        private readonly CancellationTokenSource _cts = new();
        private int _started;
        private int _completed;
        private int _removed;
        private int _readers;
        private int _disposed;

        internal void EnterReader() => Interlocked.Increment(ref _readers);

        internal void ExitReader()
        {
            if (Interlocked.Decrement(ref _readers) <= 0)
                TryDispose();
        }

        internal bool TryMarkStarted()
        {
            if (Volatile.Read(ref _removed) != 0 || IsCompleted) return false;
            return Interlocked.CompareExchange(ref _started, 1, 0) == 0;
        }

        internal bool IsStarted => Volatile.Read(ref _started) != 0;

        internal void MarkCompleted() => Interlocked.Exchange(ref _completed, 1);

        internal void MarkRemoved() => Interlocked.Exchange(ref _removed, 1);

        internal void Touch() => LastActivityUtc = DateTime.UtcNow;

        public void Cancel()
        {
            try { _cts.Cancel(); }
            catch (ObjectDisposedException) { }
        }

        internal void TryDispose()
        {
            if (Volatile.Read(ref _removed) == 0) return;
            if (Volatile.Read(ref _readers) > 0) return;
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
            {
                try { _cts.Dispose(); } catch { }
            }
        }

        public void Dispose() => TryDispose();
    }

    public readonly record struct CreatedStreamSession(string SessionId, string Token);

    /// <summary>
    /// Thread-safe streaming session lifecycle manager with per-session capability tokens,
    /// atomic single-start, max-session cap, TTL cleanup and cancellation.
    /// </summary>
    public class StreamSessionManager
    {
        private readonly ConcurrentDictionary<string, StreamSession> _sessions = new();
        private readonly SolTtsSdk? _sdk;
        private readonly int _defaultMaxSessions;
        private readonly TimeSpan _defaultTtl;

        public StreamSessionManager()
            : this(null, 256, TimeSpan.FromMinutes(5))
        {
        }

        public StreamSessionManager(SolTtsSdk sdk)
            : this(sdk, 256, TimeSpan.FromMinutes(5))
        {
        }

        internal StreamSessionManager(SolTtsSdk? sdk, int maxSessions, TimeSpan ttl)
        {
            _sdk = sdk;
            _defaultMaxSessions = Math.Max(1, maxSessions);
            _defaultTtl = ttl;
        }

        private int MaxSessions => _sdk?.Config.MaxStreamSessions ?? _defaultMaxSessions;
        private TimeSpan Ttl => _sdk != null ? TimeSpan.FromSeconds(_sdk.Config.StreamSessionTtlSeconds) : _defaultTtl;

        public int ActiveCount => _sessions.Count;

        public string CreateSession(string text, string? avatarId, string? referenceId,
            float speed, float noiseScale, float temperature, int topK,
            int streamingChunkSize, int? priorityMode, List<string>? languages,
            string? emotionId = null, float? emotionAlpha = null,
            int? sentencePauseMs = null, int? boundaryFadeMs = null)
        {
            return CreateSessionWithToken(text, avatarId, referenceId, speed, noiseScale, temperature, topK,
                streamingChunkSize, priorityMode, languages, emotionId, emotionAlpha,
                sentencePauseMs, boundaryFadeMs).SessionId;
        }

        public CreatedStreamSession CreateSessionWithToken(string text, string? avatarId, string? referenceId,
            float speed, float noiseScale, float temperature, int topK,
            int streamingChunkSize, int? priorityMode, List<string>? languages,
            string? emotionId = null, float? emotionAlpha = null,
            int? sentencePauseMs = null, int? boundaryFadeMs = null)
        {
            CleanupOldSessions(Ttl);
            if (_sessions.Count >= MaxSessions)
            {
                CleanupOldSessions(Ttl);
                if (_sessions.Count >= MaxSessions)
                    throw new TtsQueueFullException(MaxSessions, 1, null, "Too many active streaming sessions.");
            }

            var sessionId = Guid.NewGuid().ToString("N");
            var token = Convert.ToBase64String(RandomNumberGenerator.GetBytes(24))
                .Replace('+', '-').Replace('/', '_').TrimEnd('=');
            var now = DateTime.UtcNow;
            var session = new StreamSession
            {
                SessionId = sessionId,
                Token = token,
                Text = text,
                AvatarId = avatarId,
                ReferenceId = referenceId,
                EmotionId = emotionId,
                EmotionAlpha = emotionAlpha,
                Speed = speed,
                NoiseScale = noiseScale,
                Temperature = temperature,
                TopK = topK,
                StreamingChunkSize = streamingChunkSize,
                G2PPriorityMode = priorityMode,
                SentencePauseMs = sentencePauseMs,
                BoundaryFadeMs = boundaryFadeMs,
                Languages = languages,
                CreatedAt = now,
                LastActivityUtc = now
            };

            if (!_sessions.TryAdd(sessionId, session))
                throw new InvalidOperationException("Failed to register streaming session.");
            return new CreatedStreamSession(sessionId, token);
        }

        public StreamSession? GetSession(string sessionId)
        {
            if (string.IsNullOrEmpty(sessionId)) return null;
            return _sessions.TryGetValue(sessionId, out var session) && !session.IsRemoved ? session : null;
        }

        /// <summary>
        /// Atomically claim a session for its single streaming GET. Validates the capability token.
        /// </summary>
        public bool TryStartSession(string sessionId, string? token, out StreamSession? session, out string? error)
        {
            session = null;
            error = null;
            if (!_sessions.TryGetValue(sessionId, out var candidate) || candidate.IsRemoved)
            {
                error = "Session not found.";
                return false;
            }
            if (!ApiKeyService.FixedTimeEquals(token, candidate.Token))
            {
                error = "Session not found."; // do not leak token validity
                return false;
            }
            if (candidate.IsCompleted)
            {
                error = "Session already completed.";
                return false;
            }
            if (!candidate.TryMarkStarted())
            {
                error = "Session is already being streamed.";
                return false;
            }
            candidate.EnterReader();
            candidate.Touch();
            session = candidate;
            return true;
        }

        public void CompleteSession(string sessionId)
        {
            if (_sessions.TryGetValue(sessionId, out var session))
            {
                session.MarkCompleted();
                session.Touch();
            }
        }

        public void CancelSession(string sessionId)
        {
            if (_sessions.TryGetValue(sessionId, out var session))
                session.Cancel();
        }

        public void RemoveSession(string sessionId)
        {
            if (_sessions.TryRemove(sessionId, out var session))
            {
                session.MarkRemoved();
                session.Cancel();
                session.TryDispose();
            }
        }

        /// <summary>Called by the streaming response after it finishes reading.</summary>
        public void FinishSession(string sessionId)
        {
            if (_sessions.TryRemove(sessionId, out var session))
            {
                session.MarkRemoved();
                session.ExitReader();
                session.TryDispose();
            }
        }

        public void FinishSession(string sessionId, StreamSession? session)
        {
            if (session == null)
            {
                FinishSession(sessionId);
                return;
            }
            _sessions.TryRemove(sessionId, out _);
            session.MarkRemoved();
            session.ExitReader();
            session.TryDispose();
        }

        public void CleanupOldSessions(TimeSpan maxAge)
        {
            var cutoff = DateTime.UtcNow - maxAge;
            foreach (var kv in _sessions)
            {
                var session = kv.Value;
                if (session.CreatedAt < cutoff || session.LastActivityUtc < cutoff)
                {
                    if (_sessions.TryRemove(kv.Key, out var removed))
                    {
                        removed.MarkRemoved();
                        removed.Cancel();
                        removed.TryDispose();
                    }
                }
            }
        }

        public void CancelAllSessions()
        {
            foreach (var kv in _sessions)
            {
                if (_sessions.TryRemove(kv.Key, out var session))
                {
                    session.Cancel();
                    session.MarkRemoved();
                    session.TryDispose();
                }
            }
        }

        public IEnumerable<StreamSession> GetAllSessions()
        {
            return _sessions.Values.Where(s => !s.IsRemoved).ToArray();
        }
    }
}
