using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using SolTTS.Core.Config;
using SolTTS.Core.Core;
using SolTTS.Web.Controllers;
using SolTTS.Web.Middleware;
using SolTTS.Web.Models;
using SolTTS.Web.Services;
using Xunit;

namespace SolTTS.Web.Tests
{
    public sealed class WebSecurityAndValidationTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            public int SamplingRate => 32000;
            public Task LoadAsync(TTSConfig config) => Task.CompletedTask;
            public IReadOnlyList<EmotionInfo>? GetEmotionCatalog() => null;
            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => Task.FromResult(new TtsResult { Audio = new[] { 0.1f, 0.2f }, TokenCount = text.Length, SampleRate = 32000 });
            public async IAsyncEnumerable<float[]> PredictStreamAsync(string text, TtsOptions options,
                [EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                cancellationToken.ThrowIfCancellationRequested();
                yield return new[] { 0.1f, 0.2f };
                await Task.Yield();
                yield return new[] { 0.3f, 0.4f, 0.5f };
                await Task.Yield();
                yield return new[] { 0.6f };
            }
            public void Dispose() { }
        }

        private static (SolTtsSdk Sdk, TTSConfig Config, string Root) CreateSdk(int maxSessions = 8)
        {
            string root = Path.Combine(Path.GetTempPath(), "soltts-web-test-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(root);
            var cfg = new TTSConfig
            {
                ResourcesDir = root,
                PoolCapacity = 1,
                MaxStreamSessions = maxSessions,
                StreamSessionTtlSeconds = 60,
                TtsApiKey = "tts-secret",
                AdminApiKey = "admin-secret",
                OpenAIApiKey = "openai-secret",
                Avatars = new List<Avatar>
                {
                    new Avatar
                    {
                        Id = "atri",
                        Name = "ATRI",
                        References = new List<ReferenceAudio>
                        {
                            new ReferenceAudio { Id = "default", AudioPath = "a.wav", Text = "test", Language = "ja" }
                        }
                    }
                },
                DefaultAvatarId = "atri"
            };
            cfg.ValidateOrThrow();
            var sdk = new SolTtsSdk(cfg, c => new FakeEngine());
            sdk.InitializeAsync().GetAwaiter().GetResult();
            return (sdk, cfg, root);
        }

        [Fact]
        public void ValidatorRejectsInvalidValuesAndFindsUnknownIds()
        {
            var (sdk, cfg, root) = CreateSdk();
            try
            {
                var valid = new TtsRequest { Text = "hello", AvatarId = "atri", ReferenceId = "default", Speed = 1.0f };
                var options = TtsRequestValidator.ValidateAndBuildOptions(valid, sdk);
                Assert.Equal(1.0f, options.Speed);

                Assert.Throws<TtsValidationException>(() => TtsRequestValidator.ValidateAndBuildOptions(new TtsRequest { Text = "" }, sdk));
                Assert.Throws<TtsValidationException>(() => TtsRequestValidator.ValidateAndBuildOptions(new TtsRequest { Text = new string('a', 20001) }, sdk));
                Assert.Throws<TtsValidationException>(() => TtsRequestValidator.ValidateAndBuildOptions(new TtsRequest { Text = "x", Speed = 3f }, sdk));
                Assert.Throws<TtsValidationException>(() => TtsRequestValidator.ValidateAndBuildOptions(new TtsRequest { Text = "x", TopK = 0 }, sdk));
                Assert.Throws<TtsValidationException>(() => TtsRequestValidator.ValidateAndBuildOptions(new TtsRequest { Text = "x", AvatarId = "../evil" }, sdk));
                Assert.Throws<TtsValidationException>(() => TtsRequestValidator.ValidateAndBuildOptions(new TtsRequest { Text = "x", AvatarId = "missing" }, sdk));
                Assert.Throws<TtsValidationException>(() => TtsRequestValidator.ValidateAndBuildOptions(new TtsRequest { Text = "x", Languages = new List<string> { "zh", "en", "ja" } }, sdk));
                Assert.Throws<TtsValidationException>(() => TtsRequestValidator.ValidateAndBuildOptions(new TtsRequest { Text = "x", EmotionId = "happy" }, sdk));
            }
            finally
            {
                sdk.Dispose();
                Directory.Delete(root, true);
            }
        }

        [Fact]
        public void ResourcePathSecurityRejectsTraversalAndAbsolutePaths()
        {
            string root = Path.Combine(Path.GetTempPath(), "soltts-root-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(root);
            try
            {
                Assert.True(ResourcePathSecurity.IsValidResourceId("atri-01_x"));
                Assert.False(ResourcePathSecurity.IsValidResourceId("../evil"));
                Assert.False(ResourcePathSecurity.IsValidResourceId("a/b"));
                Assert.False(ResourcePathSecurity.IsValidResourceId(".."));

                Assert.False(ResourcePathSecurity.TryResolveRelativePathWithinRoot("../outside", root, out _, out _));
                Assert.False(ResourcePathSecurity.TryResolveRelativePathWithinRoot(Path.Combine(root, "abs"), root, out _, out _));
                Assert.True(ResourcePathSecurity.TryResolveRelativePathWithinRoot("sub/file.txt", root, out var resolved, out _));
                Assert.True(ResourcePathSecurity.IsPathWithinRoot(resolved, root));

                Assert.False(ResourcePathSecurity.TryResolveReferenceAudioPath(
                    Path.Combine(root, "avatars"), "atri", "../../secret.wav", out _, out _));
                Assert.True(ResourcePathSecurity.TryResolveReferenceAudioPath(
                    Path.Combine(root, "avatars"), "atri", "ok.wav", out _, out _));
            }
            finally
            {
                Directory.Delete(root, true);
            }
        }

        [Fact]
        public void StreamSessionsEnforceTokenSingleStartAndCleanup()
        {
            var (sdk, cfg, root) = CreateSdk(maxSessions: 1);
            try
            {
                var mgr = new StreamSessionManager(sdk);
                var created = mgr.CreateSessionWithToken("hello", "atri", null, 1f, 0.35f, 1f, 15, 22, null, new List<string> { "zh", "en" });

                Assert.False(mgr.TryStartSession(created.SessionId, "wrong", out _, out _));
                Assert.True(mgr.TryStartSession(created.SessionId, created.Token, out var session, out _));
                Assert.NotNull(session);
                Assert.False(mgr.TryStartSession(created.SessionId, created.Token, out _, out var err));
                Assert.Contains("already", err ?? "", StringComparison.OrdinalIgnoreCase);

                mgr.CompleteSession(created.SessionId);
                mgr.FinishSession(created.SessionId, session);
                Assert.Equal(0, mgr.ActiveCount);

                var second = mgr.CreateSessionWithToken("x", "atri", null, 1f, 0.35f, 1f, 15, 22, null, null);
                Assert.Throws<TtsQueueFullException>(() =>
                    mgr.CreateSessionWithToken("y", "atri", null, 1f, 0.35f, 1f, 15, 22, null, null));
                mgr.CancelSession(second.SessionId);
                Assert.True(mgr.GetSession(second.SessionId)?.IsCancelled == true);
                mgr.RemoveSession(second.SessionId);
                Assert.Equal(0, mgr.ActiveCount);
            }
            finally
            {
                sdk.Dispose();
                Directory.Delete(root, true);
            }
        }

        [Fact]
        public async Task ApiKeyMiddlewareEnforcesKeysAndLoopbackPolicy()
        {
            var (sdk, cfg, root) = CreateSdk();
            try
            {
                var keys = new ApiKeyService(sdk);
                var shutdown = new ShutdownState();
                int called = 0;
                var middleware = new ApiKeyMiddleware(ctx => { called++; return Task.CompletedTask; });

                async Task<int> Invoke(string path, string? key, bool includeKey = true, bool loopback = true)
                {
                    var context = new DefaultHttpContext();
                    context.Request.Path = path;
                    context.Connection.RemoteIpAddress = loopback ? System.Net.IPAddress.Loopback : System.Net.IPAddress.Parse("203.0.113.5");
                    if (includeKey && key != null) context.Request.Headers["X-API-Key"] = key;
                    await middleware.InvokeAsync(context, keys, shutdown);
                    return context.Response.StatusCode;
                }

                Assert.Equal(401, await Invoke("/api/tts/predict", null));
                Assert.Equal(200, await Invoke("/api/tts/predict", "tts-secret"));
                Assert.Equal(401, await Invoke("/v1/models", "wrong"));
                Assert.Equal(200, await Invoke("/v1/models", "openai-secret"));
                Assert.Equal(401, await Invoke("/api/tts/config", "tts-secret"));
                Assert.Equal(200, await Invoke("/api/tts/config", "admin-secret"));
                // Forwarded headers are ignored unless explicitly trusted.
                var ctxFwd = new DefaultHttpContext();
                ctxFwd.Request.Path = "/api/tts/config";
                ctxFwd.Connection.RemoteIpAddress = System.Net.IPAddress.Parse("203.0.113.5");
                ctxFwd.Request.Headers["X-Forwarded-For"] = "127.0.0.1";
                cfg.AdminApiKey = null;
                cfg.TtsApiKey = null;
                await middleware.InvokeAsync(ctxFwd, keys, shutdown);
                Assert.Equal(403, ctxFwd.Response.StatusCode);

                // Loopback admin request is allowed when no key is configured.
                cfg.AdminApiKey = null; cfg.TtsApiKey = null;
                Assert.Equal(200, await Invoke("/api/tts/config", null, loopback: true));

                shutdown.BeginShutdown();
                Assert.Equal(503, await Invoke("/api/tts/predict", null, loopback: true));
            }
            finally
            {
                sdk.Dispose();
                Directory.Delete(root, true);
            }
        }

        [Fact]
        public void ConfigAndStatusEndpointsDoNotLeakSecretsOrAbsolutePaths()
        {
            var (sdk, cfg, root) = CreateSdk();
            try
            {
                cfg.UseEmotionControl = false;
                var controller = new TtsController(sdk, new StreamSessionManager(sdk),
                    new ConverterJobManager(sdk, NullLogger<ConverterJobManager>.Instance),
                    new FfmpegService(), NullLogger<TtsController>.Instance);
                controller.ControllerContext = new ControllerContext { HttpContext = new DefaultHttpContext() };

                var configResult = Assert.IsType<OkObjectResult>(controller.GetConfig());
                var json = JsonSerializer.Serialize(configResult.Value);
                Assert.DoesNotContain("tts-secret", json);
                Assert.DoesNotContain("admin-secret", json);
                Assert.Contains("***", json);

                var statusResult = Assert.IsType<OkObjectResult>(controller.GetStatus());
                var statusJson = JsonSerializer.Serialize(statusResult.Value);
                Assert.Contains("perfStats", statusJson);
                Assert.DoesNotContain(root, statusJson.Replace("\\\\", "\\"));

                Assert.IsType<OkObjectResult>(controller.Healthz());
                Assert.IsType<OkObjectResult>(controller.Readyz());
            }
            finally
            {
                sdk.Dispose();
                Directory.Delete(root, true);
            }
        }

        [Fact]
        public async Task ControllerPredictStreamSessionAndBatchWorkWithFakeEngine()
        {
            var (sdk, cfg, root) = CreateSdk();
            try
            {
                var converter = new ConverterJobManager(sdk, NullLogger<ConverterJobManager>.Instance);
                var controller = new TtsController(sdk, new StreamSessionManager(sdk), converter,
                    new FfmpegService(), NullLogger<TtsController>.Instance);
                var context = new DefaultHttpContext();
                context.Response.Body = new MemoryStream();
                controller.ControllerContext = new ControllerContext { HttpContext = context };

                var create = controller.CreateStreamSession(new TtsRequest { Text = "hello", AvatarId = "atri" });
                var ok = Assert.IsType<OkObjectResult>(create);
                var json = JsonSerializer.Serialize(ok.Value);
                Assert.Contains("token", json, StringComparison.OrdinalIgnoreCase);

                var batch = await controller.Batch(new BatchTtsRequest
                {
                    Items = new List<TtsRequest>
                    {
                        new() { Text = "ok", AvatarId = "atri" },
                        new() { Text = "", AvatarId = "atri" },
                        new() { Text = "ok2", AvatarId = "atri" }
                    }
                });
                var content = Assert.IsType<ContentResult>(batch);
                using var doc = JsonDocument.Parse(content.Content!);
                var items = doc.RootElement.GetProperty("items");
                Assert.Equal(3, items.GetArrayLength());
                Assert.True(items[0].GetProperty("success").GetBoolean());
                Assert.False(items[1].GetProperty("success").GetBoolean());
                Assert.True(items[2].GetProperty("success").GetBoolean());
                Assert.False(string.IsNullOrEmpty(items[0].GetProperty("audioBase64").GetString()));
            }
            finally
            {
                sdk.Dispose();
                Directory.Delete(root, true);
            }
        }

        [Fact]
        public async Task StreamingEndpointsWriteEveryChunkNotJustTheFirst()
        {
            var (sdk, cfg, root) = CreateSdk();
            try
            {
                var manager = new StreamSessionManager(sdk);
                var controller = new TtsController(sdk, manager,
                    new ConverterJobManager(sdk, NullLogger<ConverterJobManager>.Instance),
                    new FfmpegService(), NullLogger<TtsController>.Instance);
                var context = new DefaultHttpContext();
                var body = new MemoryStream();
                context.Response.Body = body;
                controller.ControllerContext = new ControllerContext { HttpContext = context };

                await controller.PredictStream("hello", avatarId: "atri");
                var floats = ReadFloats(body.ToArray());
                Assert.Equal(new[] { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f }, floats);

                var created = manager.CreateSessionWithToken("hello", "atri", null, 1f, 0.35f, 1f, 15, 22, null, null);
                var ctx2 = new DefaultHttpContext();
                var body2 = new MemoryStream();
                ctx2.Response.Body = body2;
                ctx2.Request.QueryString = new QueryString($"?token={Uri.EscapeDataString(created.Token)}");
                controller.ControllerContext = new ControllerContext { HttpContext = ctx2 };
                await controller.GetStream(created.SessionId, created.Token);
                Assert.Equal(new[] { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f }, ReadFloats(body2.ToArray()));
                Assert.Equal(0, manager.ActiveCount);
            }
            finally
            {
                sdk.Dispose();
                Directory.Delete(root, true);
            }
        }

        private static float[] ReadFloats(byte[] bytes)
        {
            var result = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, result, 0, result.Length * 4);
            return result;
        }

        [Fact]
        public void ConverterJobValidationRejectsTraversalAndOutsideInputs()
        {
            var (sdk, cfg, root) = CreateSdk();
            try
            {
                var mgr = new ConverterJobManager(sdk, NullLogger<ConverterJobManager>.Instance);
                Assert.Throws<TtsValidationException>(() => mgr.StartJob("../evil", "a", "b", false, false, true));
                Assert.Throws<TtsValidationException>(() => mgr.StartJob("demo", "/etc/passwd", "b", false, false, true));
                var status = mgr.GetStatus();
                var json = JsonSerializer.Serialize(status);
                Assert.DoesNotContain(root, json);
            }
            finally
            {
                sdk.Dispose();
                Directory.Delete(root, true);
            }
        }
    }
}
