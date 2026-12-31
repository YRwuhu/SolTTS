using System.Net;
using System.Text.Json;
using SolTTS.Core.Core;

namespace SolTTS.Web.Middleware
{
    /// <summary>
    /// Maps core-layer exceptions to deterministic HTTP status codes:
    /// validation -> 400, queue full -> 429, queue timeout/engine state -> 503, unexpected -> 500.
    /// Internal details are never leaked for 500 responses.
    /// </summary>
    public class TtsExceptionMiddleware
    {
        private readonly RequestDelegate _next;
        private readonly ILogger<TtsExceptionMiddleware> _logger;

        public TtsExceptionMiddleware(RequestDelegate next, ILogger<TtsExceptionMiddleware> logger)
        {
            _next = next;
            _logger = logger;
        }

        public async Task InvokeAsync(HttpContext context)
        {
            try
            {
                await _next(context);
            }
            catch (Exception ex)
            {
                await HandleExceptionAsync(context, ex);
            }
        }

        private async Task HandleExceptionAsync(HttpContext context, Exception exception)
        {
            HttpStatusCode code;
            string message;
            string? retryAfter = null;

            switch (exception)
            {
                case OperationCanceledException:
                    code = (HttpStatusCode)499;
                    message = "Request cancelled.";
                    break;
                case TtsQueueFullException queueFull:
                    code = HttpStatusCode.TooManyRequests;
                    message = "Engine pool is busy; please retry later.";
                    retryAfter = queueFull.RetryAfterSeconds.ToString();
                    _logger.LogWarning("[SolTTS.Web] Queue full: {Message}", queueFull.Message);
                    break;
                case TtsQueueTimeoutException timeout:
                    code = HttpStatusCode.ServiceUnavailable;
                    message = "Timed out waiting for an available engine.";
                    retryAfter = "1";
                    _logger.LogWarning("[SolTTS.Web] Queue timeout: {Message}", timeout.Message);
                    break;
                case TtsValidationException validation:
                    code = HttpStatusCode.BadRequest;
                    message = validation.Message;
                    _logger.LogWarning("[SolTTS.Web] Validation: {Message}", validation.Message);
                    break;
                case ArgumentException argument:
                    code = HttpStatusCode.BadRequest;
                    message = argument.Message;
                    _logger.LogWarning("[SolTTS.Web] Invalid argument: {Message}", argument.Message);
                    break;
                case ObjectDisposedException:
                    code = HttpStatusCode.ServiceUnavailable;
                    message = "Engine is shutting down or not ready.";
                    _logger.LogWarning("[SolTTS.Web] Engine disposed during request");
                    break;
                case InvalidOperationException invalid:
                    code = HttpStatusCode.ServiceUnavailable;
                    message = "Engine is not in a valid state to process this request.";
                    _logger.LogWarning("[SolTTS.Web] Engine state error: {Message}", invalid.Message);
                    break;
                default:
                    code = HttpStatusCode.InternalServerError;
                    message = "Internal server error.";
                    _logger.LogError(exception, "[SolTTS.Web] Unhandled Exception");
                    break;
            }

            if (context.Response.HasStarted)
            {
                _logger.LogWarning("[SolTTS.Web] Response already started; cannot write error body ({Code}): {Message}. Aborting connection.",
                    (int)code, exception.Message);
                context.Abort();
                return;
            }

            bool isOpenAi = context.Request.Path.Value?.StartsWith("/v1/", StringComparison.OrdinalIgnoreCase) == true;
            context.Response.StatusCode = (int)code;
            context.Response.ContentType = "application/json; charset=utf-8";
            if (retryAfter != null)
                context.Response.Headers["Retry-After"] = retryAfter;

            string result;
            if (isOpenAi)
            {
                var type = code switch
                {
                    HttpStatusCode.BadRequest => "invalid_request_error",
                    HttpStatusCode.TooManyRequests => "rate_limit_error",
                    HttpStatusCode.ServiceUnavailable => "server_error",
                    _ => "server_error"
                };
                result = JsonSerializer.Serialize(new
                {
                    error = new
                    {
                        message,
                        type,
                        param = (string?)null,
                        code = ((int)code).ToString()
                    }
                });
            }
            else
            {
                result = JsonSerializer.Serialize(new
                {
                    success = false,
                    error = message,
                    message,
                    type = exception.GetType().Name
                });
            }

            await context.Response.WriteAsync(result);
        }
    }
}
