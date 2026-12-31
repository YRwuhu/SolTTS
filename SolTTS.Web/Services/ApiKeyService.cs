using System.Net;
using System.Security.Cryptography;
using System.Text;
using SolTTS.Core.Config;
using SolTTS.Core.Core;

namespace SolTTS.Web.Services
{
    /// <summary>
    /// Resolves API keys from environment variables (highest priority) and the live configuration,
    /// and performs constant-time key comparisons.
    /// </summary>
    public sealed class ApiKeyService
    {
        private readonly SolTtsSdk _sdk;

        public ApiKeyService(SolTtsSdk sdk)
        {
            _sdk = sdk;
        }

        public string? TtsApiKey => FirstNonEmpty(Environment.GetEnvironmentVariable("SOLTTS_API_KEY"), SafeConfig()?.TtsApiKey);
        public string? AdminApiKey => FirstNonEmpty(Environment.GetEnvironmentVariable("SOLTTS_ADMIN_API_KEY"), SafeConfig()?.AdminApiKey);
        public string? OpenAIApiKey => FirstNonEmpty(Environment.GetEnvironmentVariable("SOLTTS_OPENAI_API_KEY"), SafeConfig()?.OpenAIApiKey);

        /// <summary>Effective key required for general /api endpoints (null = open).</summary>
        public string? EffectiveTtsKey => TtsApiKey;

        /// <summary>Effective key required for admin endpoints (null = loopback-only).</summary>
        public string? EffectiveAdminKey => FirstNonEmpty(AdminApiKey, TtsApiKey);

        /// <summary>Effective key required for OpenAI-compatible endpoints (null = open).</summary>
        public string? EffectiveOpenAIKey => FirstNonEmpty(OpenAIApiKey, TtsApiKey);

        private TTSConfig? SafeConfig()
        {
            try { return _sdk.Config; }
            catch (ObjectDisposedException) { return null; }
        }

        private static string? FirstNonEmpty(params string?[] values)
        {
            foreach (var v in values)
                if (!string.IsNullOrEmpty(v)) return v;
            return null;
        }

        public static bool FixedTimeEquals(string? provided, string? expected)
        {
            if (string.IsNullOrEmpty(provided) || string.IsNullOrEmpty(expected)) return false;
            byte[] a = Encoding.UTF8.GetBytes(provided);
            byte[] b = Encoding.UTF8.GetBytes(expected);
            return CryptographicOperations.FixedTimeEquals(a, b);
        }

        public static string? ExtractProvidedKey(HttpContext context)
        {
            if (context.Request.Headers.TryGetValue("X-API-Key", out var xKey) && !string.IsNullOrEmpty(xKey))
                return xKey.ToString();
            if (context.Request.Headers.TryGetValue("Authorization", out var auth))
            {
                string value = auth.ToString();
                const string prefix = "Bearer ";
                if (value.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                    return value[prefix.Length..].Trim();
            }
            return null;
        }

        /// <summary>
        /// Determine whether the request originates from loopback. Forwarded headers are honored
        /// ONLY when TTSConfig.TrustForwardedHeaders is explicitly enabled.
        /// </summary>
        public bool IsLoopbackRequest(HttpContext context)
        {
            IPAddress? remote = context.Connection.RemoteIpAddress;
            var config = SafeConfig();
            if (config?.TrustForwardedHeaders == true)
            {
                string? forwarded = null;
                if (context.Request.Headers.TryGetValue("X-Forwarded-For", out var xff) && !string.IsNullOrEmpty(xff))
                    forwarded = xff.ToString().Split(',')[0].Trim();
                else if (context.Request.Headers.TryGetValue("X-Real-IP", out var xri) && !string.IsNullOrEmpty(xri))
                    forwarded = xri.ToString().Trim();
                if (!string.IsNullOrEmpty(forwarded) && IPAddress.TryParse(forwarded, out var parsed))
                    remote = parsed;
            }

            if (remote == null) return true; // in-process/TestServer
            if (IPAddress.IsLoopback(remote)) return true;
            return remote.IsIPv4MappedToIPv6 && IPAddress.IsLoopback(remote.MapToIPv4());
        }
    }
}
