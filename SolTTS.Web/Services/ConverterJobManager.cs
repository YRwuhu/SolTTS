using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text;
using System.Threading.Channels;
using SolTTS.Core.Config;
using SolTTS.Core.Core;

namespace SolTTS.Web.Services
{
    public sealed class ConverterEvent
    {
        public string Type { get; init; } = "log";
        public string Data { get; init; } = string.Empty;
    }

    public sealed class ConverterJob
    {
        public string JobId { get; init; } = string.Empty;
        public string AvatarId { get; init; } = string.Empty;
        public string Status { get; set; } = "queued"; // queued/running/succeeded/failed/cancelled
        public DateTime CreatedUtc { get; init; }
        public DateTime? StartedUtc { get; set; }
        public DateTime? EndedUtc { get; set; }
        public int? ExitCode { get; set; }
        public string? Error { get; set; }
        public List<string> Logs { get; } = new();
        internal CancellationTokenSource? Cts { get; set; }
        internal Process? Process { get; set; }
        internal readonly object Sync = new();
        internal readonly List<Channel<ConverterEvent>> Subscribers = new();
        public const int MaxLogLines = 2000;
        public const int MaxLogChars = 256 * 1024;
        internal int _logChars;
        public bool IsTerminal => Status is "succeeded" or "failed" or "cancelled";
    }

    public sealed class ConverterJobManager : IDisposable
    {
        private readonly SolTtsSdk _sdk;
        private readonly ILogger<ConverterJobManager> _logger;
        private readonly ConcurrentDictionary<string, ConverterJob> _jobs = new();
        private readonly SemaphoreSlim _runGate = new(1, 1);
        private static readonly TimeSpan JobTimeout = TimeSpan.FromMinutes(30);
        private static readonly TimeSpan JobRetention = TimeSpan.FromHours(2);
        private int _disposed;

        public ConverterJobManager(SolTtsSdk sdk, ILogger<ConverterJobManager> logger)
        {
            _sdk = sdk;
            _logger = logger;
        }

        private string ResourcesDir => Path.GetFullPath(_sdk.Config.ResourcesDir);
        private string ConverterDir
        {
            get
            {
                // Prefer deployed tools/converter next to the app or sibling of resources.
                string sibling = Path.GetFullPath(Path.Combine(ResourcesDir, "..", "tools", "converter"));
                if (Directory.Exists(sibling)) return sibling;
                string appDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "tools", "converter"));
                return Directory.Exists(appDir) ? appDir : sibling;
            }
        }

        private string? ResolvePythonPath()
        {
            string converterDir = ConverterDir;
            if (OperatingSystem.IsWindows())
            {
                string bundled = Path.Combine(converterDir, "runtime", "python.exe");
                if (File.Exists(bundled)) return bundled;
                string pathPython = FindOnPath("python.exe") ?? FindOnPath("python3.exe");
                return pathPython;
            }
            string localVenv = Path.Combine(converterDir, ".venv", "bin", "python3");
            if (File.Exists(localVenv)) return localVenv;
            string dockerVenv = "/opt/venv/bin/python3";
            if (File.Exists(dockerVenv)) return dockerVenv;
            return FindOnPath("python3") ?? FindOnPath("python");
        }

        private static string? FindOnPath(string exe)
        {
            string? path = Environment.GetEnvironmentVariable("PATH");
            if (string.IsNullOrEmpty(path)) return null;
            foreach (var dir in path.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                try
                {
                    string candidate = Path.Combine(dir.Trim(), exe);
                    if (File.Exists(candidate)) return candidate;
                }
                catch { }
            }
            return null;
        }

        public object GetStatus()
        {
            string converterDir = ConverterDir;
            string? python = ResolvePythonPath();
            string script = Path.Combine(converterDir, "v1_converter.py");
            string templates = Path.Combine(converterDir, "templates");
            bool scriptPresent = File.Exists(script);
            bool templatesPresent = Directory.Exists(templates);
            bool pythonAvailable = !string.IsNullOrEmpty(python);
            return new
            {
                available = pythonAvailable && scriptPresent && templatesPresent,
                pythonAvailable,
                scriptPresent,
                templatesPresent,
                converterDirName = Path.GetFileName(converterDir) ?? "converter",
                maxConcurrentJobs = 1
            };
        }

        public ConverterJob StartJob(string? avatarId, string? ckpt, string? pth, bool simplify, bool quantize, bool clean)
        {
            if (Volatile.Read(ref _disposed) != 0)
                throw new ObjectDisposedException(nameof(ConverterJobManager));

            if (!ResourcePathSecurity.IsValidResourceId(avatarId))
                throw new TtsValidationException("avatarId contains invalid characters.");

            var config = _sdk.Config;
            if (!ResourcePathSecurity.TryResolveResourceDirectory(config.ModelsV1BaseDir, avatarId, out string outDir, out string? avatarErr))
                throw new TtsValidationException(avatarErr ?? "Invalid avatarId.");

            string ckptPath = ResolveInputFile(ckpt, "ckpt");
            string pthPath = ResolveInputFile(pth, "pth");

            if (!_runGate.Wait(0))
                throw new TtsQueueFullException(1, 2, null, "A conversion job is already running.");

            string jobId = Guid.NewGuid().ToString("N");
            var job = new ConverterJob
            {
                JobId = jobId,
                AvatarId = avatarId!,
                Status = "queued",
                CreatedUtc = DateTime.UtcNow
            };
            _jobs[jobId] = job;
            CleanupOldJobs();

            _ = Task.Run(() => RunJobAsync(job, outDir, ckptPath, pthPath, simplify, quantize, clean));
            return job;
        }

        private string ResolveInputFile(string? input, string name)
        {
            if (string.IsNullOrWhiteSpace(input))
                throw new TtsValidationException($"{name} path is required.");
            string resources = ResourcesDir;
            string full;
            if (Path.IsPathRooted(input))
            {
                full = Path.GetFullPath(input);
                if (!ResourcePathSecurity.IsPathWithinRoot(full, resources))
                    throw new TtsValidationException($"{name} must be located under the resources directory.");
            }
            else
            {
                if (!ResourcePathSecurity.TryResolveRelativePathWithinRoot(input, resources, out full, out var err))
                    throw new TtsValidationException(err ?? $"Invalid {name} path.");
            }
            if (!File.Exists(full))
                throw new TtsValidationException($"{name} file does not exist.");
            return full;
        }

        private async Task RunJobAsync(ConverterJob job, string outDir, string ckptPath, string pthPath, bool simplify, bool quantize, bool clean)
        {
            try
            {
                string converterDir = ConverterDir;
                string? pythonPath = ResolvePythonPath();
                string scriptPath = Path.Combine(converterDir, "v1_converter.py");
                string shellsDir = Path.Combine(converterDir, "templates");
                if (string.IsNullOrEmpty(pythonPath) || !File.Exists(scriptPath) || !Directory.Exists(shellsDir))
                {
                    Fail(job, "Converter environment is incomplete (Python or converter scripts missing).");
                    return;
                }

                var cts = new CancellationTokenSource(JobTimeout);
                lock (job.Sync)
                {
                    if (job.Status == "cancelled")
                    {
                        cts.Dispose();
                        return;
                    }
                    job.Cts = cts;
                    job.Status = "running";
                    job.StartedUtc = DateTime.UtcNow;
                }
                Publish(job, "info", $"Starting conversion for avatar '{job.AvatarId}'...");

                var psi = new ProcessStartInfo
                {
                    FileName = pythonPath,
                    WorkingDirectory = converterDir,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    StandardOutputEncoding = Encoding.UTF8,
                    StandardErrorEncoding = Encoding.UTF8
                };
                // Arguments are passed as an array (no shell parsing / command injection).
                psi.ArgumentList.Add(scriptPath);
                psi.ArgumentList.Add("--ckpt");
                psi.ArgumentList.Add(ckptPath);
                psi.ArgumentList.Add("--pth");
                psi.ArgumentList.Add(pthPath);
                psi.ArgumentList.Add("--shells");
                psi.ArgumentList.Add(shellsDir);
                psi.ArgumentList.Add("--out");
                psi.ArgumentList.Add(outDir);
                if (simplify) psi.ArgumentList.Add("--simplify");
                if (quantize) psi.ArgumentList.Add("--quantize");
                if (clean) psi.ArgumentList.Add("--clean");
                psi.Environment["PYTHONUNBUFFERED"] = "1";
                psi.Environment["PYTHONIOENCODING"] = "utf-8";

                using var process = new Process { StartInfo = psi };
                if (!process.Start())
                {
                    Fail(job, "Failed to start converter process.");
                    return;
                }
                lock (job.Sync) { job.Process = process; }

                var stdoutTask = ReadLinesAsync(process.StandardOutput, line => Publish(job, "log", line));
                var stderrTask = ReadLinesAsync(process.StandardError, line => Publish(job, "warn", line));
                using var cancelReg = cts.Token.Register(() =>
                {
                    try
                    {
                        if (!process.HasExited)
                            process.Kill(entireProcessTree: true);
                    }
                    catch { }
                });

                try
                {
                    await Task.WhenAll(stdoutTask, stderrTask).ConfigureAwait(false);
                    await process.WaitForExitAsync(CancellationToken.None).ConfigureAwait(false);
                }
                catch (Exception ex)
                {
                    try { if (!process.HasExited) process.Kill(entireProcessTree: true); } catch { }
                    _logger.LogWarning(ex, "Converter process terminated abnormally");
                }

                lock (job.Sync)
                {
                    job.ExitCode = SafeExitCode(process);
                    job.EndedUtc = DateTime.UtcNow;
                    if (cts.IsCancellationRequested)
                    {
                        job.Status = "cancelled";
                        job.Error = "Conversion was cancelled or timed out.";
                    }
                    else if (job.ExitCode == 0)
                    {
                        job.Status = "succeeded";
                        string refsDir = Path.Combine(_sdk.Config.AvatarsDir, job.AvatarId, "references");
                        try { Directory.CreateDirectory(refsDir); } catch { }
                    }
                    else
                    {
                        job.Status = "failed";
                        job.Error = $"Conversion failed with exit code {job.ExitCode}.";
                    }
                }

                if (job.Status == "succeeded")
                {
                    Publish(job, "success", "Conversion completed successfully.");
                    Publish(job, "done", "Process finished.");
                }
                else if (job.Status == "cancelled")
                {
                    Publish(job, "error", job.Error ?? "Conversion cancelled.");
                    Publish(job, "done", "Process finished.");
                }
                else
                {
                    Publish(job, "error", job.Error ?? "Conversion failed.");
                    Publish(job, "done", "Process finished.");
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Converter job {JobId} failed", job.JobId);
                Fail(job, "Conversion failed due to an internal error.");
            }
            finally
            {
                lock (job.Sync)
                {
                    job.Cts?.Dispose();
                    job.Cts = null;
                    job.Process = null;
                }
                try { _runGate.Release(); } catch { }
                CompleteSubscribers(job);
            }
        }

        private static int? SafeExitCode(Process p)
        {
            try { return p.HasExited ? p.ExitCode : null; } catch { return null; }
        }

        private static async Task ReadLinesAsync(StreamReader reader, Action<string> onLine)
        {
            while (await reader.ReadLineAsync().ConfigureAwait(false) is { } line)
            {
                onLine(line);
            }
        }

        private void Fail(ConverterJob job, string error)
        {
            lock (job.Sync)
            {
                job.Status = "failed";
                job.Error = error;
                job.EndedUtc = DateTime.UtcNow;
            }
            Publish(job, "error", error);
            Publish(job, "done", "Process finished with error.");
        }

        private void Publish(ConverterJob job, string type, string data)
        {
            string redacted = Redact(data);
            lock (job.Sync)
            {
                string line = $"[{type}] {redacted}";
                if (job.Logs.Count < ConverterJob.MaxLogLines && job._logChars < ConverterJob.MaxLogChars)
                {
                    job.Logs.Add(line);
                    job._logChars += line.Length;
                }
                else if (job.Logs.Count > 0)
                {
                    job.Logs[^1] = line; // keep the tail of the log bounded
                }

                foreach (var ch in job.Subscribers)
                    ch.Writer.TryWrite(new ConverterEvent { Type = type, Data = redacted });
            }
        }

        private string Redact(string message)
        {
            if (string.IsNullOrEmpty(message)) return message;
            try
            {
                string text = message;
                string resources = ResourcesDir;
                text = text.Replace(resources, "<resources>", StringComparison.OrdinalIgnoreCase);
                text = text.Replace(ConverterDir, "<converter>", StringComparison.OrdinalIgnoreCase);
                string baseDir = Path.GetFullPath(AppContext.BaseDirectory);
                text = text.Replace(baseDir, "<app>", StringComparison.OrdinalIgnoreCase);
                return text;
            }
            catch
            {
                return message;
            }
        }

        private static void CompleteSubscribers(ConverterJob job)
        {
            lock (job.Sync)
            {
                foreach (var ch in job.Subscribers)
                    ch.Writer.TryComplete();
                job.Subscribers.Clear();
            }
        }

        public ConverterJob? GetJob(string jobId)
        {
            return _jobs.TryGetValue(jobId, out var job) ? job : null;
        }

        public IReadOnlyList<object> ListJobs()
        {
            return _jobs.Values.OrderByDescending(j => j.CreatedUtc).Select(j => (object)new
            {
                j.JobId,
                j.AvatarId,
                j.Status,
                j.CreatedUtc,
                j.StartedUtc,
                j.EndedUtc,
                j.ExitCode,
                j.Error,
                logCount = j.Logs.Count
            }).ToList();
        }

        public ChannelReader<ConverterEvent> Subscribe(ConverterJob job)
        {
            var ch = Channel.CreateUnbounded<ConverterEvent>(new UnboundedChannelOptions
            {
                SingleReader = true,
                SingleWriter = false
            });
            lock (job.Sync)
            {
                if (job.IsTerminal)
                {
                    foreach (var line in job.Logs)
                    {
                        int idx = line.IndexOf(']');
                        string type = idx > 1 ? line[1..idx] : "log";
                        string data = idx >= 0 && idx + 2 <= line.Length ? line[(idx + 2)..] : line;
                        ch.Writer.TryWrite(new ConverterEvent { Type = type, Data = data });
                    }
                    ch.Writer.TryComplete();
                }
                else
                {
                    job.Subscribers.Add(ch);
                }
            }
            return ch.Reader;
        }

        public void Unsubscribe(ConverterJob job, ChannelReader<ConverterEvent> reader)
        {
            lock (job.Sync)
            {
                for (int i = job.Subscribers.Count - 1; i >= 0; i--)
                {
                    if (ReferenceEquals(job.Subscribers[i].Reader, reader))
                        job.Subscribers.RemoveAt(i);
                }
            }
        }

        public bool CancelJob(string jobId)
        {
            if (!_jobs.TryGetValue(jobId, out var job)) return false;
            lock (job.Sync)
            {
                if (job.IsTerminal) return false;
                job.Status = "cancelled";
                try { job.Cts?.Cancel(); } catch { }
                try
                {
                    if (job.Process != null && !job.Process.HasExited)
                        job.Process.Kill(entireProcessTree: true);
                }
                catch { }
            }
            return true;
        }

        private void CleanupOldJobs()
        {
            var cutoff = DateTime.UtcNow - JobRetention;
            foreach (var kv in _jobs)
            {
                if (kv.Value.IsTerminal && kv.Value.EndedUtc.HasValue && kv.Value.EndedUtc.Value < cutoff)
                    _jobs.TryRemove(kv.Key, out _);
            }
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            foreach (var job in _jobs.Values)
            {
                lock (job.Sync)
                {
                    try { job.Cts?.Cancel(); } catch { }
                    try { if (job.Process != null && !job.Process.HasExited) job.Process.Kill(entireProcessTree: true); } catch { }
                }
            }
            _runGate.Dispose();
        }
    }
}
