using System.Text.Json;
using SolTTS.Web.Services;

namespace SolTTS.Web.Middleware
{
    /// <summary>Adds baseline browser security headers including a Content-Security-Policy.</summary>
    public sealed class SecurityHeadersMiddleware
    {
        private readonly RequestDelegate _next;
        public SecurityHeadersMiddleware(RequestDelegate next) => _next = next;

        public async Task InvokeAsync(HttpContext context)
        {
            context.Response.OnStarting(() =>
            {
                var headers = context.Response.Headers;
                headers["X-Content-Type-Options"] = "nosniff";
                headers["X-Frame-Options"] = "DENY";
                headers["Referrer-Policy"] = "no-referrer";
                headers["Cross-Origin-Resource-Policy"] = "same-origin";
                if (!headers.ContainsKey("Content-Security-Policy"))
                {
                    headers["Content-Security-Policy"] =
                        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; " +
                        "img-src 'self' data: blob:; media-src 'self' blob: data:; connect-src 'self'; " +
                        "object-src 'none'; base-uri 'self'; frame-ancestors 'none'";
                }
                return Task.CompletedTask;
            });
            await _next(context);
        }
    }

    /// <summary>
    /// Enforces API key / loopback policy for /api/* and /v1/* endpoints.
    /// </summary>
    public sealed class ApiKeyMiddleware
    {
        private readonly RequestDelegate _next;
        public ApiKeyMiddleware(RequestDelegate next) => _next = next;

        public async Task InvokeAsync(HttpContext context, ApiKeyService keys, ShutdownState shutdown)
        {
            string path = context.Request.Path.Value ?? string.Empty;

            if (shutdown.IsStopping && !path.Equals("/healthz", StringComparison.OrdinalIgnoreCase) &&
                !path.Equals("/readyz", StringComparison.OrdinalIgnoreCase))
            {
                if (!context.Response.HasStarted)
                {
                    context.Response.StatusCode = 503;
                    context.Response.ContentType = "application/json; charset=utf-8";
                    context.Response.Headers["Retry-After"] = "1";
                    await context.Response.WriteAsync("{\"success\":false,\"error\":\"Server is shutting down.\"}");
                }
                return;
            }

            // Health probes never require auth.
            if (path.Equals("/healthz", StringComparison.OrdinalIgnoreCase) ||
                path.Equals("/readyz", StringComparison.OrdinalIgnoreCase))
            {
                await _next(context);
                return;
            }

            bool isOpenAi = path.StartsWith("/v1/", StringComparison.OrdinalIgnoreCase);
            bool isApi = path.StartsWith("/api/", StringComparison.OrdinalIgnoreCase);

            if (isOpenAi)
            {
                string? expected = keys.EffectiveOpenAIKey;
                if (expected != null)
                {
                    string? provided = ApiKeyService.ExtractProvidedKey(context);
                    if (!ApiKeyService.FixedTimeEquals(provided, expected))
                    {
                        await WriteOpenAiErrorAsync(context, 401, "Incorrect API key provided.", "invalid_request_error", "invalid_api_key");
                        return;
                    }
                }
                await _next(context);
                return;
            }

            if (!isApi)
            {
                await _next(context);
                return;
            }

            bool isAdmin = IsAdminPath(context);
            if (isAdmin)
            {
                string? adminKey = keys.EffectiveAdminKey;
                if (adminKey != null)
                {
                    string? provided = ApiKeyService.ExtractProvidedKey(context);
                    if (!ApiKeyService.FixedTimeEquals(provided, adminKey))
                    {
                        await WriteJsonErrorAsync(context, 401, "Invalid or missing admin API key.");
                        return;
                    }
                }
                else if (!keys.IsLoopbackRequest(context))
                {
                    await WriteJsonErrorAsync(context, 403, "Admin endpoints are restricted to loopback requests unless AdminApiKey/TtsApiKey is configured.");
                    return;
                }
            }
            else
            {
                string? ttsKey = keys.EffectiveTtsKey;
                if (ttsKey != null)
                {
                    string? provided = ApiKeyService.ExtractProvidedKey(context);
                    if (!ApiKeyService.FixedTimeEquals(provided, ttsKey))
                    {
                        await WriteJsonErrorAsync(context, 401, "Invalid or missing API key.");
                        return;
                    }
                }
            }

            await _next(context);
        }

        private static bool IsAdminPath(HttpContext context)
        {
            string path = context.Request.Path.Value?.ToLowerInvariant() ?? string.Empty;
            string method = context.Request.Method.ToUpperInvariant();
            if (path.StartsWith("/api/tts/fs/")) return true;
            if (path.StartsWith("/api/tts/converter/")) return true;
            if (path.Equals("/api/tts/reload")) return true;
            if (path.StartsWith("/api/tts/config")) return true;
            if (path.StartsWith("/api/tts/avatars") && (method == "POST" || method == "DELETE" || method == "PUT" || method == "PATCH"))
                return true;
            if (path.StartsWith("/api/tts/stream/sessions")) return true;
            return false;
        }

        private static async Task WriteJsonErrorAsync(HttpContext context, int status, string message)
        {
            if (context.Response.HasStarted)
            {
                context.Abort();
                return;
            }
            context.Response.StatusCode = status;
            context.Response.ContentType = "application/json; charset=utf-8";
            await context.Response.WriteAsync(JsonSerializer.Serialize(new { success = false, error = message }));
        }

        private static async Task WriteOpenAiErrorAsync(HttpContext context, int status, string message, string type, string code)
        {
            if (context.Response.HasStarted)
            {
                context.Abort();
                return;
            }
            context.Response.StatusCode = status;
            context.Response.ContentType = "application/json; charset=utf-8";
            var body = new
            {
                error = new
                {
                    message,
                    type,
                    param = (string?)null,
                    code
                }
            };
            await context.Response.WriteAsync(JsonSerializer.Serialize(body));
        }
    }
}
