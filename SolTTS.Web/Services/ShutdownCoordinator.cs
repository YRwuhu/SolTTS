using SolTTS.Core.Core;

namespace SolTTS.Web.Services
{
    /// <summary>Process-wide shutdown flag consulted by the request pipeline.</summary>
    public sealed class ShutdownState
    {
        private volatile bool _stopping;
        public bool IsStopping => _stopping;
        public void BeginShutdown() => _stopping = true;
    }

    /// <summary>
    /// Stops accepting new requests, cancels active streaming sessions, waits for in-flight
    /// leases to drain, and then releases the SDK/pool in an orderly fashion.
    /// Registered after the other hosted services so StopAsync runs first.
    /// </summary>
    public sealed class GracefulShutdownService : IHostedService
    {
        private readonly SolTtsSdk _sdk;
        private readonly StreamSessionManager _sessions;
        private readonly ShutdownState _state;
        private readonly ILogger<GracefulShutdownService> _logger;

        public GracefulShutdownService(
            SolTtsSdk sdk, StreamSessionManager sessions, ShutdownState state, ILogger<GracefulShutdownService> logger)
        {
            _sdk = sdk;
            _sessions = sessions;
            _state = state;
            _logger = logger;
        }

        public Task StartAsync(CancellationToken cancellationToken) => Task.CompletedTask;

        public async Task StopAsync(CancellationToken cancellationToken)
        {
            _state.BeginShutdown();
            _sessions.CancelAllSessions();

            var deadline = DateTime.UtcNow.AddSeconds(15);
            while (DateTime.UtcNow < deadline && !cancellationToken.IsCancellationRequested)
            {
                int activeLeases;
                try { activeLeases = _sdk.IsDisposed ? 0 : _sdk.ActiveLeases; }
                catch (ObjectDisposedException) { activeLeases = 0; }
                int activeSessions = _sessions.ActiveCount;
                if (activeLeases == 0 && activeSessions == 0) break;
                try { await Task.Delay(100, cancellationToken).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }

            try
            {
                _sdk.Dispose();
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Error disposing SDK during shutdown");
            }
        }
    }
}
