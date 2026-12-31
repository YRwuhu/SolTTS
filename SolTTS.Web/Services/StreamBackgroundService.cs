using SolTTS.Core.Core;

namespace SolTTS.Web.Services
{
    public class StreamBackgroundService : BackgroundService
    {
        private readonly StreamSessionManager _sessionManager;
        private readonly SolTtsSdk _sdk;
        private readonly ILogger<StreamBackgroundService> _logger;

        public StreamBackgroundService(StreamSessionManager sessionManager, SolTtsSdk sdk, ILogger<StreamBackgroundService> logger)
        {
            _sessionManager = sessionManager;
            _sdk = sdk;
            _logger = logger;
        }

        protected override async Task ExecuteAsync(CancellationToken stoppingToken)
        {
            while (!stoppingToken.IsCancellationRequested)
            {
                try
                {
                    await Task.Delay(1000, stoppingToken);
                    TimeSpan ttl;
                    try
                    {
                        ttl = TimeSpan.FromSeconds(Math.Max(1, _sdk.Config.StreamSessionTtlSeconds));
                    }
                    catch (ObjectDisposedException)
                    {
                        break;
                    }
                    _sessionManager.CleanupOldSessions(ttl);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch (ObjectDisposedException)
                {
                    break;
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "Error in StreamBackgroundService");
                }
            }
        }
    }
}
