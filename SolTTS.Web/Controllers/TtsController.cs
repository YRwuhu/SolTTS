using System.Buffers;
using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading.Channels;
using Microsoft.AspNetCore.Mvc;
using SolTTS.Core.Config;
using SolTTS.Core.Core;
using SolTTS.Core.Utils;
using SolTTS.Web.Models;
using SolTTS.Web.Services;

namespace SolTTS.Web.Controllers
{
    /// <summary>
    /// V1 TTS HTTP API: synthesis (full/stream/batch), streaming sessions, voice/config management,
    /// resource browsing, converter job lifecycle, health/readiness/status and OpenAI-compatible routes.
    /// </summary>
    [ApiController]
    [Route("api/tts")]
    public class TtsController : ControllerBase
    {
        private readonly SolTtsSdk _sdk;
        private readonly StreamSessionManager _sessionManager;
        private readonly ConverterJobManager _converter;
        private readonly FfmpegService _ffmpeg;
        private readonly ILogger<TtsController> _logger;

        private static readonly JsonSerializerOptions CompactJson = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            WriteIndented = false
        };

        private static readonly Regex SafePatternRegex = new(@"^(\*\.[A-Za-z0-9]{1,10}|[A-Za-z0-9._-]{1,128})$", RegexOptions.Compiled);

        public TtsController(
            SolTtsSdk sdk,
            StreamSessionManager sessionManager,
            ConverterJobManager converter,
            FfmpegService ffmpeg,
            ILogger<TtsController> logger)
        {
            _sdk = sdk;
            _sessionManager = sessionManager;
            _converter = converter;
            _ffmpeg = ffmpeg;
            _logger = logger;
        }

        // ============================================================
        // Synthesis endpoints
        // ============================================================

        [HttpPost("predict")]
        public async Task<IActionResult> Predict([FromBody] TtsRequest request)
        {
            var options = TtsRequestValidator.ValidateAndBuildOptions(request, _sdk);
            var sw = Stopwatch.StartNew();
            var result = await _sdk.PredictAsync(request.Text, options, request.AvatarId, request.ReferenceId, HttpContext.RequestAborted);
            sw.Stop();

            int sampleRate = result.SampleRate > 0 ? result.SampleRate : _sdk.SamplingRate;
            var elapsedMs = sw.Elapsed.TotalMilliseconds;
            var audioDurationSec = (double)result.Audio.Length / sampleRate;
            var rtf = audioDurationSec > 0 ? elapsedMs / 1000.0 / audioDurationSec : 0;

            Response.Headers.Append("X-Synthesis-Time", elapsedMs.ToString("F2"));
            Response.Headers.Append("X-Audio-Duration", audioDurationSec.ToString("F3"));
            Response.Headers.Append("X-RTF", rtf.ToString("F3"));
            Response.Headers.Append("X-Token-Count", result.TokenCount.ToString());

            using var ms = new MemoryStream();
            AudioHelper.SaveWav(ms, result.Audio, sampleRate);
            return File(ms.ToArray(), "audio/wav", "output.wav");
        }

        /// <summary>
        /// Streaming synthesis (GET, raw PCM Float32). Headers are sent only after the first chunk
        /// is available so pre-first-chunk failures return a normal HTTP error response.
        /// </summary>
        [HttpGet("predict-stream")]
        public async Task PredictStream(
            [FromQuery] string text,
            [FromQuery] string? avatarId = null,
            [FromQuery] string? referenceId = null,
            [FromQuery] float? speed = null,
            [FromQuery] float? noiseScale = null,
            [FromQuery] float? temperature = null,
            [FromQuery] int? topK = null,
            [FromQuery] int? chunkSize = null,
            [FromQuery] List<string>? languages = null,
            [FromQuery] string? emotionId = null,
            [FromQuery] float? emotionAlpha = null,
            [FromQuery] int? g2pPriorityMode = null,
            [FromQuery] int? sentencePauseMs = null,
            [FromQuery] int? boundaryFadeMs = null)
        {
            var request = new TtsRequest
            {
                Text = text,
                AvatarId = string.IsNullOrWhiteSpace(avatarId) ? null : avatarId,
                ReferenceId = string.IsNullOrWhiteSpace(referenceId) ? null : referenceId,
                Speed = speed,
                NoiseScale = noiseScale,
                Temperature = temperature,
                TopK = topK,
                StreamingChunkSize = chunkSize,
                Languages = languages != null && languages.Count > 0 ? languages : null,
                EmotionId = emotionId,
                EmotionAlpha = emotionAlpha,
                G2PPriorityMode = g2pPriorityMode,
                SentencePauseMs = sentencePauseMs,
                BoundaryFadeMs = boundaryFadeMs
            };
            var options = TtsRequestValidator.ValidateAndBuildOptions(request, _sdk);

            using var pcmWriter = new PooledPcmWriter();
            await using var enumerator = _sdk.PredictStreamAsync(
                request.Text, options, request.AvatarId, request.ReferenceId, HttpContext.RequestAborted)
                .GetAsyncEnumerator(HttpContext.RequestAborted);
            bool hasChunk;
            try
            {
                hasChunk = await enumerator.MoveNextAsync();
            }
            catch (OperationCanceledException) when (HttpContext.RequestAborted.IsCancellationRequested)
            {
                return;
            }

            WritePcmHeaders(Response, "stream.pcm");
            if (!hasChunk)
            {
                await Response.Body.FlushAsync(HttpContext.RequestAborted);
                return;
            }

            try
            {
                float[]? chunk = enumerator.Current;
                while (true)
                {
                    if (HttpContext.RequestAborted.IsCancellationRequested) break;
                    await pcmWriter.WriteAsync(Response.Body, chunk, HttpContext.RequestAborted);
                    await Response.Body.FlushAsync(HttpContext.RequestAborted);
                    if (!await enumerator.MoveNextAsync()) break;
                    chunk = enumerator.Current;
                }
            }
            catch (OperationCanceledException) when (HttpContext.RequestAborted.IsCancellationRequested)
            {
                // Client disconnected; response already started.
            }
        }

        private void WritePcmHeaders(HttpResponse response, string fileName)
        {
            response.StatusCode = 200;
            response.ContentType = "audio/pcm";
            response.Headers.Append("Content-Disposition", $"inline; filename=\"{fileName}\"");
            response.Headers.Append("X-Audio-Sample-Rate", _sdk.SamplingRate.ToString());
            response.Headers.Append("X-Audio-Channels", "1");
            response.Headers.Append("X-Audio-Format", "f32le");
        }

        // ============================================================
        // Streaming sessions
        // ============================================================

        [HttpPost("stream/create")]
        public IActionResult CreateStreamSession([FromBody] TtsRequest request)
        {
            var options = TtsRequestValidator.ValidateAndBuildOptions(request, _sdk);
            var created = _sessionManager.CreateSessionWithToken(
                request.Text,
                request.AvatarId,
                request.ReferenceId,
                options.Speed,
                options.NoiseScale,
                options.Temperature,
                options.TopK,
                options.StreamingChunkSize,
                options.G2PPriorityMode,
                options.Languages,
                options.EmotionId,
                options.EmotionAlpha,
                options.SentencePauseMs,
                options.BoundaryFadeMs);

            var streamUrl = $"/api/tts/stream/{created.SessionId}?token={Uri.EscapeDataString(created.Token)}";
            return Ok(new
            {
                sessionId = created.SessionId,
                token = created.Token,
                streamUrl,
                contentType = "audio/pcm",
                sampleRate = _sdk.SamplingRate,
                channels = 1,
                format = "f32le"
            });
        }

        [HttpGet("stream/{sessionId}")]
        public async Task GetStream(string sessionId, [FromQuery] string? token = null)
        {
            string? capability = token;
            if (string.IsNullOrEmpty(capability) &&
                Request.Headers.TryGetValue("X-Session-Token", out var headerToken))
            {
                capability = headerToken.ToString();
            }

            if (!_sessionManager.TryStartSession(sessionId, capability, out var session, out var error) || session == null)
            {
                Response.StatusCode = error != null && error.Contains("already", StringComparison.OrdinalIgnoreCase) ? 409 : 404;
                Response.ContentType = "application/json; charset=utf-8";
                await Response.WriteAsync(JsonSerializer.Serialize(new { success = false, error = error ?? "Session not found." }));
                return;
            }

            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(HttpContext.RequestAborted, session.CancellationToken);
            var ct = linkedCts.Token;
            var options = new TtsOptions
            {
                Speed = session.Speed,
                NoiseScale = session.NoiseScale,
                Temperature = session.Temperature,
                TopK = session.TopK,
                StreamingChunkSize = session.StreamingChunkSize,
                VocoderRetriggerFactor = _sdk.Config.VocoderRetriggerFactor,
                G2PPriorityMode = session.G2PPriorityMode,
                Languages = session.Languages,
                EmotionId = session.EmotionId,
                EmotionAlpha = session.EmotionAlpha,
                SentencePauseMs = session.SentencePauseMs,
                BoundaryFadeMs = session.BoundaryFadeMs
            };

            using var pcmWriter = new PooledPcmWriter();
            try
            {
                await using var enumerator = _sdk.PredictStreamAsync(
                    session.Text, options, session.AvatarId, session.ReferenceId, ct).GetAsyncEnumerator(ct);
                bool hasChunk;
                try
                {
                    hasChunk = await enumerator.MoveNextAsync();
                }
                catch (OperationCanceledException)
                {
                    return;
                }

                WritePcmHeaders(Response, $"{sessionId}.pcm");
                if (!hasChunk)
                {
                    await Response.Body.FlushAsync(ct);
                    _sessionManager.CompleteSession(sessionId);
                    return;
                }

                try
                {
                    float[]? chunk = enumerator.Current;
                    while (true)
                    {
                        await pcmWriter.WriteAsync(Response.Body, chunk, ct);
                        await Response.Body.FlushAsync(ct);
                        if (!await enumerator.MoveNextAsync()) break;
                        chunk = enumerator.Current;
                    }
                    _sessionManager.CompleteSession(sessionId);
                }
                catch (OperationCanceledException)
                {
                    // client or explicit cancellation
                }
            }
            finally
            {
                _sessionManager.FinishSession(sessionId, session);
            }
        }

        [HttpDelete("stream/{sessionId}")]
        public IActionResult CancelStreamSession(string sessionId)
        {
            var session = _sessionManager.GetSession(sessionId);
            if (session == null)
                return NotFound(new { error = "Session not found" });

            _sessionManager.CancelSession(sessionId);
            _sessionManager.RemoveSession(sessionId);
            return Ok(new { message = "Session cancelled" });
        }

        [HttpGet("stream/sessions")]
        public IActionResult GetStreamSessions()
        {
            var sessions = _sessionManager.GetAllSessions()
                .Select(s => new
                {
                    s.SessionId,
                    s.Text,
                    s.AvatarId,
                    s.ReferenceId,
                    s.Speed,
                    s.CreatedAt,
                    s.IsCompleted,
                    IsCancelled = s.IsCancelled,
                    Age = (DateTime.UtcNow - s.CreatedAt).TotalSeconds
                });
            return Ok(sessions);
        }

        private sealed class PooledPcmWriter : IDisposable
        {
            private byte[]? _buffer;

            public async Task WriteAsync(Stream destination, float[] samples, CancellationToken cancellationToken)
            {
                int byteCount = checked(samples.Length * sizeof(float));
                if (_buffer == null || _buffer.Length < byteCount)
                {
                    var replacement = ArrayPool<byte>.Shared.Rent(Math.Max(1, byteCount));
                    if (_buffer != null)
                        ArrayPool<byte>.Shared.Return(_buffer);
                    _buffer = replacement;
                }
                if (byteCount > 0)
                    Buffer.BlockCopy(samples, 0, _buffer, 0, byteCount);
                await destination.WriteAsync(_buffer.AsMemory(0, byteCount), cancellationToken);
            }

            public void Dispose()
            {
                if (_buffer == null) return;
                ArrayPool<byte>.Shared.Return(_buffer);
                _buffer = null;
            }
        }

        // ============================================================
        // Batch endpoints
        // ============================================================

        private const int MaxBatchItems = 128;

        private sealed class PreparedBatch
        {
            public required List<TtsBatchRequestItem> ValidItems { get; init; }
            public required List<int> OriginalIndices { get; init; }
            public required Dictionary<int, string> Errors { get; init; }
            public required int TotalCount { get; init; }
        }

        private PreparedBatch PrepareBatch(BatchTtsRequest request)
        {
            if (request?.Items == null)
                throw new TtsValidationException("items is required.");
            if (request.Items.Count > MaxBatchItems)
                throw new TtsValidationException($"A batch may contain at most {MaxBatchItems} items.");

            var valid = new List<TtsBatchRequestItem>();
            var indices = new List<int>();
            var errors = new Dictionary<int, string>();
            for (int i = 0; i < request.Items.Count; i++)
            {
                var raw = request.Items[i];
                if (raw == null)
                {
                    errors[i] = "Item is null.";
                    continue;
                }
                try
                {
                    var options = TtsRequestValidator.ValidateAndBuildOptions(raw, _sdk);
                    valid.Add(new TtsBatchRequestItem
                    {
                        Text = raw.Text,
                        Options = options,
                        AvatarId = raw.AvatarId,
                        ReferenceId = raw.ReferenceId
                    });
                    indices.Add(i);
                }
                catch (TtsValidationException ex)
                {
                    errors[i] = ex.Message;
                }
                catch (ArgumentException ex)
                {
                    errors[i] = ex.Message;
                }
            }
            return new PreparedBatch
            {
                ValidItems = valid,
                OriginalIndices = indices,
                Errors = errors,
                TotalCount = request.Items.Count
            };
        }

        private object BuildBatchResultObject(int index, string text, TtsBatchItemResult result)
        {
            if (!result.Success || result.Result == null)
            {
                return new
                {
                    index,
                    success = false,
                    error = result.Error ?? "Synthesis failed.",
                    tokenCount = 0,
                    sampleRate = _sdk.SamplingRate,
                    durationSec = 0.0,
                    audioBase64 = (string?)null
                };
            }

            int sampleRate = result.Result.SampleRate > 0 ? result.Result.SampleRate : _sdk.SamplingRate;
            using var ms = new MemoryStream();
            AudioHelper.SaveWav(ms, result.Result.Audio, sampleRate);
            return new
            {
                index,
                success = true,
                error = (string?)null,
                tokenCount = result.Result.TokenCount,
                sampleRate,
                durationSec = Math.Round((double)result.Result.Audio.Length / sampleRate, 4),
                audioBase64 = Convert.ToBase64String(ms.ToArray())
            };
        }

        [HttpPost("batch")]
        public async Task<IActionResult> Batch([FromBody] BatchTtsRequest request)
        {
            var prepared = PrepareBatch(request);
            var resultObjects = new object[prepared.TotalCount];
            foreach (var (index, error) in prepared.Errors)
                resultObjects[index] = new
                {
                    index,
                    success = false,
                    error,
                    tokenCount = 0,
                    sampleRate = _sdk.SamplingRate,
                    durationSec = 0.0,
                    audioBase64 = (string?)null
                };

            if (prepared.ValidItems.Count > 0)
            {
                var results = await _sdk.PredictBatchAsync(prepared.ValidItems, HttpContext.RequestAborted);
                foreach (var r in results)
                {
                    if (r.Index >= 0 && r.Index < prepared.OriginalIndices.Count)
                    {
                        int originalIndex = prepared.OriginalIndices[r.Index];
                        resultObjects[originalIndex] = BuildBatchResultObject(originalIndex, r.Text, r);
                    }
                }
            }

            return Content(JsonSerializer.Serialize(new { items = resultObjects }, CompactJson), "application/json; charset=utf-8");
        }

        [HttpPost("batch/stream")]
        public async Task BatchStream([FromBody] BatchTtsRequest request)
        {
            var prepared = PrepareBatch(request);
            Response.StatusCode = 200;
            Response.ContentType = "application/x-ndjson; charset=utf-8";

            async Task WriteLineAsync(object payload)
            {
                string line = JsonSerializer.Serialize(payload, CompactJson) + "\n";
                await Response.Body.WriteAsync(Encoding.UTF8.GetBytes(line), HttpContext.RequestAborted);
                await Response.Body.FlushAsync(HttpContext.RequestAborted);
            }

            foreach (var (index, error) in prepared.Errors)
            {
                await WriteLineAsync(new
                {
                    index,
                    success = false,
                    error,
                    tokenCount = 0,
                    sampleRate = _sdk.SamplingRate,
                    durationSec = 0.0,
                    audioBase64 = (string?)null
                });
            }

            if (prepared.ValidItems.Count > 0)
            {
                await foreach (var r in _sdk.PredictBatchStreamAsync(prepared.ValidItems, HttpContext.RequestAborted))
                {
                    if (r.Index >= 0 && r.Index < prepared.OriginalIndices.Count)
                    {
                        int originalIndex = prepared.OriginalIndices[r.Index];
                        await WriteLineAsync(BuildBatchResultObject(originalIndex, r.Text, r));
                    }
                }
            }
        }

        // ============================================================
        // Health / status / info
        // ============================================================

        [HttpGet("/healthz")]
        public IActionResult Healthz()
        {
            return Ok(new { status = "ok" });
        }

        [HttpGet("/readyz")]
        public IActionResult Readyz()
        {
            try
            {
                var pool = _sdk.GetPoolStatus();
                bool ready = !_sdk.IsDisposed && pool.IsInitialized && !pool.IsDisposed;
                var body = new
                {
                    status = ready ? "ready" : "not_ready",
                    initialized = pool.IsInitialized,
                    disposed = pool.IsDisposed,
                    capacity = pool.Capacity
                };
                return ready ? Ok(body) : StatusCode(503, body);
            }
            catch (ObjectDisposedException)
            {
                return StatusCode(503, new { status = "not_ready", initialized = false, disposed = true });
            }
        }

        [HttpGet("status")]
        public IActionResult GetStatus()
        {
            var status = _sdk.GetPoolStatus();
            var pg = new
            {
                registered = GgmlExecutionProvider.IsRegistered,
                libraryPath = GgmlExecutionProvider.LibraryPath == null ? null : Path.GetFileName(GgmlExecutionProvider.LibraryPath),
                lastError = RedactHostPath(GgmlExecutionProvider.LastError)
            };
            return Ok(new
            {
                status = "Online",
                engine = "V1",
                timestamp = DateTime.UtcNow,
                initialized = status.IsInitialized,
                pool = new
                {
                    initialized = status.IsInitialized,
                    disposed = status.IsDisposed,
                    capacity = status.Capacity,
                    activeLeases = status.ActiveLeases,
                    available = status.Available,
                    highQueueDepth = status.HighQueueDepth,
                    normalQueueDepth = status.NormalQueueDepth,
                    totalEngines = status.TotalEngines
                },
                model = new
                {
                    baseDir = "models_v1",
                    defaultAvatarId = _sdk.Config.DefaultAvatarId,
                    samplingRate = _sdk.SamplingRate
                },
                device = new
                {
                    active = "ONNX Runtime",
                    ggml = pg
                },
                perfStats = PerfStats.ExtendedSnapshot()
            });
        }

        [HttpGet("info")]
        public IActionResult GetInfo()
        {
            return Ok(new
            {
                Engine = "V1 (Genie-TTS)",
                SamplingRate = _sdk.SamplingRate,
                Device = "ONNX Runtime",
                DefaultAvatarId = _sdk.Config.DefaultAvatarId,
                Avatars = _sdk.Avatars.Select(a => new { a.Id, a.Name })
            });
        }

        [HttpGet("emotions")]
        public IActionResult GetEmotions()
        {
            var catalog = _sdk.GetEmotionCatalog();
            var enabled = _sdk.Config.UseEmotionControl;

            return Ok(new
            {
                enabled,
                engine = "V1",
                baseline = EmotionCatalog.Baseline,
                maxAlpha = TtsRequestValidator.MaxEmotionAlpha,
                defaultAlpha = _sdk.Config.EmotionAlpha,
                emotions = EmotionCatalog.All.Select(def =>
                {
                    var info = catalog?.FirstOrDefault(e =>
                        string.Equals(e.Id, def.Id, StringComparison.OrdinalIgnoreCase));
                    var readiness = def.IsBaseline
                        ? EmotionReadiness.Baseline
                        : (info?.Readiness ?? EmotionReadiness.Unavailable);
                    return new
                    {
                        id = def.Id,
                        zhName = def.ZhName,
                        enName = def.EnName,
                        isBaseline = def.IsBaseline,
                        readiness = readiness.ToString().ToLowerInvariant(),
                        usable = readiness is EmotionReadiness.Baseline
                            or EmotionReadiness.Ready or EmotionReadiness.Experimental,
                        reason = info?.Reason,
                        sampleCount = info?.SampleCount,
                        consistency = info?.Consistency,
                        defaultAlphaMultiplier = info?.DefaultAlphaMultiplier ?? 1f,
                    };
                })
            });
        }

        // ============================================================
        // Config management
        // ============================================================

        private static TTSConfig CloneConfig(TTSConfig config)
        {
            string json = JsonSerializer.Serialize(config);
            return JsonSerializer.Deserialize<TTSConfig>(json, new JsonSerializerOptions
            {
                PropertyNameCaseInsensitive = true
            }) ?? new TTSConfig();
        }

        private static void MaskSecrets(TTSConfig config)
        {
            if (!string.IsNullOrEmpty(config.TtsApiKey)) config.TtsApiKey = "***";
            if (!string.IsNullOrEmpty(config.AdminApiKey)) config.AdminApiKey = "***";
            if (!string.IsNullOrEmpty(config.OpenAIApiKey)) config.OpenAIApiKey = "***";
        }

        private string RedactHostPath(string? message)
        {
            if (string.IsNullOrEmpty(message)) return message ?? string.Empty;
            string resources = _sdk.Config.ResourcesDir;
            string result = message;
            if (!string.IsNullOrEmpty(resources))
                result = result.Replace(resources, "<resources>", StringComparison.OrdinalIgnoreCase);
            string baseDir = Path.GetFullPath(AppContext.BaseDirectory);
            result = result.Replace(baseDir, "<app>", StringComparison.OrdinalIgnoreCase);
            return result;
        }

        private async Task SaveAndReloadAsync(TTSConfig newConfig, CancellationToken cancellationToken)
        {
            if (string.IsNullOrEmpty(TTSConfig.LoadedPath))
                throw new InvalidOperationException("No config file loaded.");
            newConfig.ValidateOrThrow();
            string path = TTSConfig.LoadedPath;
            string? oldContent = System.IO.File.Exists(path) ? System.IO.File.ReadAllText(path) : null;
            newConfig.Save(path);
            try
            {
                await _sdk.ReloadConfigAsync(cancellationToken);
            }
            catch (Exception ex)
            {
                // Preserve previous config on reload failure.
                try
                {
                    if (oldContent != null) System.IO.File.WriteAllText(path, oldContent);
                    else if (System.IO.File.Exists(path)) System.IO.File.Delete(path);
                    await _sdk.ReloadConfigAsync(CancellationToken.None);
                }
                catch { /* best effort restore */ }
                _logger.LogWarning(ex, "Configuration reload failed; previous configuration restored");
                throw new TtsValidationException("Configuration could not be applied (engine reload failed); previous configuration was restored.");
            }
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("config")]
        public IActionResult GetConfig()
        {
            var clone = CloneConfig(_sdk.Config);
            MaskSecrets(clone);
            return Ok(clone);
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("config")]
        public async Task<IActionResult> UpdateConfig([FromBody] TTSConfig newConfig)
        {
            if (newConfig == null) return BadRequest(new { success = false, message = "Configuration body is required." });
            var existing = _sdk.Config;
            // Preserve secrets when the client submits the masked placeholder.
            if (newConfig.TtsApiKey == "***") newConfig.TtsApiKey = existing.TtsApiKey;
            if (newConfig.AdminApiKey == "***") newConfig.AdminApiKey = existing.AdminApiKey;
            if (newConfig.OpenAIApiKey == "***") newConfig.OpenAIApiKey = existing.OpenAIApiKey;
            await SaveAndReloadAsync(newConfig, HttpContext.RequestAborted);
            return Ok(new { success = true, message = "Configuration updated and saved successfully." });
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("config/reset")]
        public async Task<IActionResult> ResetConfig()
        {
            if (string.IsNullOrEmpty(TTSConfig.LoadedPath))
                throw new InvalidOperationException("No config file loaded.");
            string path = TTSConfig.LoadedPath;
            string configDir = Path.GetDirectoryName(Path.GetFullPath(path)) ?? "";
            string templatePath = Path.Combine(configDir, "config.template.yaml");
            if (!System.IO.File.Exists(templatePath))
                return NotFound(new { success = false, message = "config.template.yaml not found." });

            var templateConfig = TTSConfig.Load(templatePath);
            templateConfig.ValidateOrThrow();
            string oldContent = System.IO.File.Exists(path) ? System.IO.File.ReadAllText(path) : "";
            string tempPath = path + ".reset-" + Guid.NewGuid().ToString("N");
            try
            {
                System.IO.File.Copy(templatePath, tempPath, overwrite: true);
                System.IO.File.Move(tempPath, path, overwrite: true);
                try
                {
                    await _sdk.ReloadConfigAsync(HttpContext.RequestAborted);
                }
                catch
                {
                    System.IO.File.WriteAllText(path, oldContent);
                    try { await _sdk.ReloadConfigAsync(CancellationToken.None); } catch { }
                    throw new TtsValidationException("Engine reload failed after reset; previous configuration restored.");
                }
            }
            finally
            {
                try { if (System.IO.File.Exists(tempPath)) System.IO.File.Delete(tempPath); } catch { }
            }
            return Ok(new { success = true, message = "Configuration reset to default successfully." });
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("reload")]
        public async Task<IActionResult> Reload()
        {
            await _sdk.ReloadConfigAsync(HttpContext.RequestAborted);
            return Ok(new { success = true, message = "Configuration reloaded successfully." });
        }

        // ============================================================
        // Avatars / references
        // ============================================================

        [HttpGet("avatars")]
        public IActionResult GetAvatars()
        {
            return Ok(_sdk.Avatars.Select(a => new { a.Id, a.Name, a.Description, ReferenceCount = a.References.Count }));
        }

        [HttpGet("avatars/{avatarId}")]
        public IActionResult GetAvatar(string avatarId)
        {
            if (!ResourcePathSecurity.IsValidResourceId(avatarId))
                throw new TtsValidationException("Invalid avatarId.");
            var avatar = _sdk.GetAvatar(avatarId);
            if (avatar == null)
                return NotFound(new { error = "Avatar not found." });

            return Ok(new
            {
                avatar.Id,
                avatar.Name,
                avatar.Description,
                avatar.DefaultReferenceId,
                References = avatar.References.Select(r => new
                {
                    r.Id,
                    r.Name,
                    r.Text,
                    r.Language,
                    r.AudioPath
                })
            });
        }

        [HttpGet("avatars/{avatarId}/refs")]
        public IActionResult GetAvatarReferences(string avatarId)
        {
            if (!ResourcePathSecurity.IsValidResourceId(avatarId))
                throw new TtsValidationException("Invalid avatarId.");
            var avatar = _sdk.GetAvatar(avatarId);
            if (avatar == null)
                return NotFound(new { error = "Avatar not found." });
            return Ok(avatar.References.Select(r => new { r.Id, r.Name, r.Text, r.Language, r.AudioPath }));
        }

        private void ValidateReference(TTSConfig config, string avatarId, ReferenceAudio reference)
        {
            if (reference == null) throw new TtsValidationException("Reference body is required.");
            if (!ResourcePathSecurity.IsValidResourceId(reference.Id))
                throw new TtsValidationException("Reference id contains invalid characters.");
            if (!ResourcePathSecurity.TryResolveReferenceAudioPath(config.AvatarsDir, avatarId, reference.AudioPath, out _, out var err))
                throw new TtsValidationException(err ?? "Invalid reference audio path.");
            if (reference.Language != null)
            {
                var lang = reference.Language.Trim().ToLowerInvariant();
                if (lang is not ("zh" or "en" or "ja" or "jp" or "chs"))
                    throw new TtsValidationException("Reference language must be zh, en or ja.");
            }
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("avatars")]
        public async Task<IActionResult> AddOrUpdateAvatar([FromBody] Avatar avatar)
        {
            if (avatar == null) throw new TtsValidationException("Avatar body is required.");
            if (!ResourcePathSecurity.IsValidResourceId(avatar.Id))
                throw new TtsValidationException("Avatar id contains invalid characters.");
            var clone = CloneConfig(_sdk.Config);
            foreach (var reference in avatar.References ?? new List<ReferenceAudio>())
                ValidateReference(clone, avatar.Id, reference);
            if (avatar.References == null) avatar.References = new List<ReferenceAudio>();
            var existing = clone.Avatars.Find(a => a.Id == avatar.Id);
            if (existing != null) clone.Avatars.Remove(existing);
            clone.Avatars.Add(avatar);
            await SaveAndReloadAsync(clone, HttpContext.RequestAborted);
            return Ok(new { success = true, message = "Changes saved and reloaded." });
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpDelete("avatars/{id}")]
        public async Task<IActionResult> DeleteAvatar(string id)
        {
            if (!ResourcePathSecurity.IsValidResourceId(id))
                throw new TtsValidationException("Invalid avatar id.");
            var clone = CloneConfig(_sdk.Config);
            var avatar = clone.Avatars.Find(a => a.Id == id);
            if (avatar == null) return NotFound(new { error = "Avatar not found." });
            clone.Avatars.Remove(avatar);
            if (clone.DefaultAvatarId == id)
                clone.DefaultAvatarId = clone.Avatars.FirstOrDefault()?.Id ?? "";
            await SaveAndReloadAsync(clone, HttpContext.RequestAborted);
            return Ok(new { success = true, message = "Changes saved and reloaded." });
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("avatars/{avatarId}/references")]
        public async Task<IActionResult> AddReference(string avatarId, [FromBody] ReferenceAudio reference)
        {
            if (!ResourcePathSecurity.IsValidResourceId(avatarId))
                throw new TtsValidationException("Invalid avatar id.");
            var clone = CloneConfig(_sdk.Config);
            var avatar = clone.Avatars.Find(a => a.Id == avatarId);
            if (avatar == null) return NotFound(new { error = "Avatar not found." });
            ValidateReference(clone, avatarId, reference);
            var existing = avatar.References.Find(r => r.Id == reference.Id);
            if (existing != null) avatar.References.Remove(existing);
            avatar.References.Add(reference);
            await SaveAndReloadAsync(clone, HttpContext.RequestAborted);
            return Ok(new { success = true, message = "Changes saved and reloaded." });
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpDelete("avatars/{avatarId}/references/{refId}")]
        public async Task<IActionResult> DeleteReference(string avatarId, string refId)
        {
            if (!ResourcePathSecurity.IsValidResourceId(avatarId) || !ResourcePathSecurity.IsValidResourceId(refId))
                throw new TtsValidationException("Invalid identifier.");
            var clone = CloneConfig(_sdk.Config);
            var avatar = clone.Avatars.Find(a => a.Id == avatarId);
            if (avatar == null) return NotFound(new { error = "Avatar not found." });
            var reference = avatar.References.Find(r => r.Id == refId);
            if (reference == null) return NotFound(new { error = "Reference not found." });
            avatar.References.Remove(reference);
            await SaveAndReloadAsync(clone, HttpContext.RequestAborted);
            return Ok(new { success = true, message = "Changes saved and reloaded." });
        }

        // ============================================================
        // Filesystem browsing / copy (confined to ResourcesDir)
        // ============================================================

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("fs/avatars")]
        public IActionResult ListAvatarDirectories()
        {
            var config = _sdk.Config;
            var modelIds = SafeListDirectories(config.ModelsV1BaseDir, ResourcePathSecurity.IsValidResourceId);
            var avatarIds = SafeListDirectories(config.AvatarsDir, ResourcePathSecurity.IsValidResourceId);
            var allIds = modelIds.Union(avatarIds).OrderBy(n => n);
            var result = allIds.Select(id => new
            {
                id,
                hasModel = modelIds.Contains(id),
                hasAvatar = avatarIds.Contains(id),
                valid = modelIds.Contains(id) && avatarIds.Contains(id)
            }).ToArray();
            return Ok(result);
        }

        private static HashSet<string> SafeListDirectories(string root, Func<string?, bool> predicate)
        {
            var set = new HashSet<string>(StringComparer.Ordinal);
            try
            {
                if (!Directory.Exists(root)) return set;
                foreach (var dir in Directory.EnumerateDirectories(root))
                {
                    string name = Path.GetFileName(dir);
                    if (predicate(name) && ResourcePathSecurity.IsPathWithinRoot(dir, root))
                        set.Add(name);
                }
            }
            catch { }
            return set;
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("fs/avatars/{avatarId}/references")]
        public IActionResult ListReferenceFiles(string avatarId)
        {
            if (!ResourcePathSecurity.TryResolveResourceDirectory(_sdk.Config.AvatarsDir, avatarId, out var avatarDir, out var err))
                throw new TtsValidationException(err ?? "Invalid avatar id.");
            var refsDir = Path.Combine(avatarDir, "references");
            if (!Directory.Exists(refsDir) || !ResourcePathSecurity.IsPathWithinRoot(refsDir, _sdk.Config.AvatarsDir))
                return Ok(Array.Empty<string>());
            var exts = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { ".wav", ".mp3", ".flac", ".ogg" };
            var files = Directory.EnumerateFiles(refsDir)
                .Where(f => exts.Contains(Path.GetExtension(f)))
                .Select(Path.GetFileName)
                .Where(n => !string.IsNullOrEmpty(n))
                .OrderBy(n => n)
                .ToArray();
            return Ok(files);
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("fs/browse")]
        public IActionResult BrowseFileSystem([FromQuery] string? path = null, [FromQuery] string? pattern = null)
        {
            if (!string.IsNullOrWhiteSpace(pattern) && !SafePatternRegex.IsMatch(pattern))
                throw new TtsValidationException("Invalid file pattern.");

            string root = _sdk.Config.ResourcesDir;
            string relative = (path ?? string.Empty).Replace('\\', '/').TrimStart('/');
            if (relative.Equals("resources", StringComparison.OrdinalIgnoreCase)) relative = "";
            else if (relative.StartsWith("resources/", StringComparison.OrdinalIgnoreCase)) relative = relative["resources/".Length..];
            string dirFull;
            if (string.IsNullOrEmpty(relative))
            {
                dirFull = Path.GetFullPath(root);
            }
            else if (!ResourcePathSecurity.TryResolveRelativePathWithinRoot(relative, root, out dirFull, out var err))
            {
                throw new TtsValidationException(err ?? "Invalid path.");
            }
            if (!Directory.Exists(dirFull))
                return BadRequest(new { error = "Directory does not exist." });

            var entries = new List<object>();
            try
            {
                var dirInfo = new DirectoryInfo(dirFull);
                foreach (var d in dirInfo.EnumerateDirectories().OrderBy(d => d.Name))
                {
                    if (!ResourcePathSecurity.IsPathWithinRoot(d.FullName, root)) continue;
                    entries.Add(new { name = d.Name, isDir = true, size = (long?)null });
                }
                IEnumerable<FileInfo> files = string.IsNullOrWhiteSpace(pattern)
                    ? dirInfo.EnumerateFiles()
                    : dirInfo.EnumerateFiles(pattern);
                foreach (var f in files.OrderBy(f => f.Name))
                {
                    if (!ResourcePathSecurity.IsPathWithinRoot(f.FullName, root)) continue;
                    entries.Add(new { name = f.Name, isDir = false, size = (long?)f.Length });
                }
            }
            catch (UnauthorizedAccessException)
            {
                return StatusCode(403, new { error = "Access denied." });
            }

            string normalized = Path.GetRelativePath(root, dirFull).Replace('\\', '/');
            if (normalized == ".") normalized = "";
            string? parent = null;
            if (!string.IsNullOrEmpty(normalized))
            {
                int idx = normalized.LastIndexOf('/');
                parent = idx > 0 ? normalized[..idx] : "";
            }
            return Ok(new { current = normalized, parent, entries });
        }

        [HttpPost("fs/copy-file")]
        public IActionResult CopyFile([FromQuery] string sourcePath, [FromQuery] string targetDir)
        {
            string root = _sdk.Config.ResourcesDir;
            string sourceFull = ResolveUnderRoot(root, sourcePath, "sourcePath");
            if (!System.IO.File.Exists(sourceFull))
                return BadRequest(new { error = "Source file does not exist." });

            string targetRelative = NormalizeResourceRelative(targetDir);
            if (!ResourcePathSecurity.TryResolveRelativePathWithinRoot(targetRelative, root, out string physicalTargetDir, out var err))
                throw new TtsValidationException(err ?? "Invalid targetDir.");
            if (!ResourcePathSecurity.IsPathWithinRoot(physicalTargetDir, root))
                throw new TtsValidationException("targetDir escapes the resources directory.");

            Directory.CreateDirectory(physicalTargetDir);
            string fileName = Path.GetFileName(sourceFull);
            if (string.IsNullOrEmpty(fileName))
                throw new TtsValidationException("Invalid source file name.");
            string destPath = Path.Combine(physicalTargetDir, fileName);
            if (!ResourcePathSecurity.IsPathWithinRoot(destPath, root))
                throw new TtsValidationException("Destination escapes the resources directory.");
            System.IO.File.Copy(sourceFull, destPath, overwrite: true);
            return Ok(new { success = true, fileName, destPath = Path.GetRelativePath(root, destPath).Replace('\\', '/') });
        }

        private static string NormalizeResourceRelative(string? path)
        {
            string p = (path ?? string.Empty).Replace('\\', '/').Trim();
            if (p.StartsWith("resources/", StringComparison.OrdinalIgnoreCase)) p = p["resources/".Length..];
            if (p.Equals("resources", StringComparison.OrdinalIgnoreCase)) p = "";
            return p;
        }

        private static string ResolveUnderRoot(string root, string? path, string paramName)
        {
            string p = (path ?? string.Empty).Trim();
            if (string.IsNullOrEmpty(p))
                throw new TtsValidationException($"{paramName} is required.");
            p = NormalizeResourceRelative(p);
            if (Path.IsPathRooted(p))
            {
                string full = Path.GetFullPath(p);
                if (!ResourcePathSecurity.IsPathWithinRoot(full, root))
                    throw new TtsValidationException($"{paramName} escapes the resources directory.");
                return full;
            }
            if (!ResourcePathSecurity.TryResolveRelativePathWithinRoot(p, root, out string resolved, out var err))
                throw new TtsValidationException(err ?? $"Invalid {paramName}.");
            return resolved;
        }

        // ============================================================
        // Converter status / jobs
        // ============================================================

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/status")]
        public IActionResult GetConverterStatus() => Ok(_converter.GetStatus());

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("converter/jobs")]
        public IActionResult CreateConverterJob([FromBody] ConverterJobRequest request)
        {
            if (request == null) throw new TtsValidationException("Request body is required.");
            var job = _converter.StartJob(request.AvatarId, request.Ckpt, request.Pth,
                request.Simplify ?? false, request.Quantize ?? false, request.Clean ?? true);
            return Ok(new { jobId = job.JobId, status = job.Status });
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/jobs")]
        public IActionResult ListConverterJobs() => Ok(_converter.ListJobs());

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/jobs/{jobId}")]
        public IActionResult GetConverterJob(string jobId)
        {
            var job = _converter.GetJob(jobId);
            if (job == null) return NotFound(new { error = "Job not found." });
            lock (job.Sync)
            {
                return Ok(new
                {
                    job.JobId,
                    job.AvatarId,
                    job.Status,
                    job.CreatedUtc,
                    job.StartedUtc,
                    job.EndedUtc,
                    job.ExitCode,
                    job.Error,
                    logs = job.Logs.ToArray()
                });
            }
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpPost("converter/jobs/{jobId}/cancel")]
        public IActionResult CancelConverterJob(string jobId)
        {
            if (!_converter.CancelJob(jobId)) return NotFound(new { error = "Job not found or already finished." });
            return Ok(new { success = true, message = "Cancellation requested." });
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/jobs/{jobId}/events")]
        public async Task ConverterJobEvents(string jobId)
        {
            var job = _converter.GetJob(jobId);
            if (job == null)
            {
                Response.StatusCode = 404;
                await Response.WriteAsync("Job not found.");
                return;
            }
            await StreamJobEventsAsync(job, cancelOnDisconnect: false);
        }

        [ApiExplorerSettings(IgnoreApi = true)]
        [HttpGet("converter/run")]
        public async Task ConverterRun(
            [FromQuery] string ckpt,
            [FromQuery] string pth,
            [FromQuery] string avatarId,
            [FromQuery] bool simplify = false,
            [FromQuery] bool quantize = false,
            [FromQuery] bool clean = true)
        {
            var job = _converter.StartJob(avatarId, ckpt, pth, simplify, quantize, clean);
            await StreamJobEventsAsync(job, cancelOnDisconnect: true);
        }

        private async Task StreamJobEventsAsync(ConverterJob job, bool cancelOnDisconnect)
        {
            Response.ContentType = "text/event-stream";
            Response.Headers.Append("Cache-Control", "no-cache");
            Response.Headers.Append("X-Accel-Buffering", "no");

            using var registration = cancelOnDisconnect
                ? HttpContext.RequestAborted.Register(() => _converter.CancelJob(job.JobId))
                : default;

            async Task SendEventAsync(string type, string data)
            {
                await Response.WriteAsync($"data: {JsonSerializer.Serialize(new { type, data })}\n\n", HttpContext.RequestAborted);
                await Response.Body.FlushAsync(HttpContext.RequestAborted);
            }

            await SendEventAsync("info", $"Job {job.JobId} started for avatar '{job.AvatarId}'.");
            var reader = _converter.Subscribe(job);
            try
            {
                await foreach (var evt in reader.ReadAllAsync(HttpContext.RequestAborted))
                {
                    await SendEventAsync(evt.Type, evt.Data);
                }
            }
            catch (OperationCanceledException)
            {
                if (cancelOnDisconnect) _converter.CancelJob(job.JobId);
            }
            finally
            {
                _converter.Unsubscribe(job, reader);
            }
        }

        // ============================================================
        // OpenAI-compatible endpoints
        // ============================================================

        public sealed class OpenAiSpeechRequest
        {
            public string? Model { get; set; }
            public string? Input { get; set; }
            public string? Voice { get; set; }
            public string? ResponseFormat { get; set; }
            public float? Speed { get; set; }
        }

        [HttpPost("/v1/audio/speech")]
        public async Task<IActionResult> OpenAiSpeech([FromBody] OpenAiSpeechRequest request)
        {
            if (request == null) throw new TtsValidationException("Request body is required.");
            string input = request.Input ?? string.Empty;
            TtsRequestValidator.ValidateText(input, "input");

            float speed = request.Speed ?? 1.0f;
            if (!float.IsFinite(speed) || speed < 0.5f || speed > 2.0f)
                throw new TtsValidationException("speed must be between 0.5 and 2.0.");

            var config = _sdk.Config;
            string? avatarId = null;
            if (!string.IsNullOrWhiteSpace(request.Voice) && config.Avatars.Any(a => a.Id == request.Voice))
                avatarId = request.Voice;
            else if (!string.IsNullOrWhiteSpace(request.Model) && config.Avatars.Any(a => a.Id == request.Model))
                avatarId = request.Model;

            var options = new TtsOptions
            {
                Speed = speed,
                NoiseScale = config.NoiseScale,
                Temperature = config.Temperature,
                TopK = config.TopK,
                StreamingChunkSize = config.StreamingChunkSize,
                Languages = config.G2P.Languages != null ? new List<string>(config.G2P.Languages) : null
            };

            var result = await _sdk.PredictAsync(input, options, avatarId, null, HttpContext.RequestAborted);
            int sampleRate = result.SampleRate > 0 ? result.SampleRate : _sdk.SamplingRate;
            using var wavStream = new MemoryStream();
            AudioHelper.SaveWav(wavStream, result.Audio, sampleRate);
            byte[] wav = wavStream.ToArray();

            string format = (request.ResponseFormat ?? "wav").Trim().ToLowerInvariant();
            byte[] payload;
            string contentType;
            switch (format)
            {
                case "wav":
                    payload = wav;
                    contentType = "audio/wav";
                    break;
                case "pcm":
                    payload = await _ffmpeg.ConvertWavAsync(wav, "pcm", sampleRate, HttpContext.RequestAborted);
                    contentType = "audio/pcm";
                    break;
                case "mp3":
                    payload = await _ffmpeg.ConvertWavAsync(wav, "mp3", sampleRate, HttpContext.RequestAborted);
                    contentType = "audio/mpeg";
                    break;
                case "opus":
                case "ogg":
                    payload = await _ffmpeg.ConvertWavAsync(wav, "opus", sampleRate, HttpContext.RequestAborted);
                    contentType = "audio/ogg";
                    break;
                case "flac":
                    payload = await _ffmpeg.ConvertWavAsync(wav, "flac", sampleRate, HttpContext.RequestAborted);
                    contentType = "audio/flac";
                    break;
                default:
                    throw new TtsValidationException("Unsupported response_format. Supported: wav, pcm, mp3, opus, flac.");
            }

            Response.Headers["X-Sample-Rate"] = sampleRate.ToString();
            return File(payload, contentType);
        }

        [HttpGet("/v1/models")]
        public IActionResult OpenAiListModels()
        {
            var data = new List<object>
            {
                BuildModelObject("soltts-v1")
            };
            foreach (var avatar in _sdk.Avatars)
                data.Add(BuildModelObject(avatar.Id));
            return Ok(new { @object = "list", data });
        }

        [HttpGet("/v1/models/{model}")]
        public IActionResult OpenAiGetModel(string model)
        {
            var known = model == "soltts-v1" || _sdk.Avatars.Any(a => a.Id == model);
            if (!known)
            {
                return NotFound(new
                {
                    error = new
                    {
                        message = $"The model '{model}' does not exist.",
                        type = "invalid_request_error",
                        param = "model",
                        code = "model_not_found"
                    }
                });
            }
            return Ok(BuildModelObject(model));
        }

        private static object BuildModelObject(string id) => new
        {
            id,
            @object = "model",
            created = 1735689600,
            owned_by = "soltts"
        };
    }

    public sealed class ConverterJobRequest
    {
        public string? AvatarId { get; set; }
        public string? Ckpt { get; set; }
        public string? Pth { get; set; }
        public bool? Simplify { get; set; }
        public bool? Quantize { get; set; }
        public bool? Clean { get; set; }
    }
}
