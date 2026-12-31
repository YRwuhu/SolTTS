using System.Diagnostics;
using System.Text;
using SolTTS.Core.Core;

namespace SolTTS.Web.Services
{
    /// <summary>
    /// Controlled ffmpeg wrapper used by the OpenAI-compatible speech endpoint for mp3/opus/flac.
    /// Concurrency and queue depth are bounded to prevent process storms.
    /// </summary>
    public sealed class FfmpegService : IDisposable
    {
        private readonly SemaphoreSlim _gate;
        private readonly int _maxConcurrent;
        private readonly string? _ffmpegPath;
        private readonly int _queueWaitMs;

        public FfmpegService()
        {
            _maxConcurrent = int.TryParse(Environment.GetEnvironmentVariable("SOLTTS_FFMPEG_MAX_CONCURRENCY"), out var n) && n > 0 ? n : 2;
            _queueWaitMs = int.TryParse(Environment.GetEnvironmentVariable("SOLTTS_FFMPEG_QUEUE_TIMEOUT_MS"), out var q) && q > 0 ? q : 15000;
            _gate = new SemaphoreSlim(_maxConcurrent, _maxConcurrent);
            _ffmpegPath = LocateFfmpeg();
        }

        private static string? LocateFfmpeg()
        {
            string? env = Environment.GetEnvironmentVariable("SOLTTS_FFMPEG");
            if (!string.IsNullOrWhiteSpace(env) && File.Exists(env)) return env;
            string exe = OperatingSystem.IsWindows() ? "ffmpeg.exe" : "ffmpeg";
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

        public bool IsAvailable => _ffmpegPath != null;

        public async Task<byte[]> ConvertWavAsync(byte[] wavBytes, string format, int sampleRate, CancellationToken cancellationToken)
        {
            format = (format ?? "wav").Trim().ToLowerInvariant();
            if (format == "wav")
                return wavBytes;

            if (format == "pcm")
                return ConvertWavToPcm(wavBytes);

            if (format is not ("mp3" or "opus" or "flac"))
                throw new TtsValidationException($"Unsupported response_format '{format}'. Supported: wav, pcm, mp3, opus, flac.");

            if (_ffmpegPath == null)
                throw new TtsValidationException($"response_format '{format}' requires ffmpeg, which is not available on this server.");

            if (!await _gate.WaitAsync(_queueWaitMs, cancellationToken).ConfigureAwait(false))
                throw new TtsQueueFullException(_maxConcurrent, 1, null, "ffmpeg conversion queue is full.");
            try
            {
                string tmpDir = Path.Combine(Path.GetTempPath(), "soltts-ffmpeg-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(tmpDir);
                try
                {
                    string inPath = Path.Combine(tmpDir, "input.wav");
                    string outPath = Path.Combine(tmpDir, "output." + (format == "opus" ? "ogg" : format));
                    await File.WriteAllBytesAsync(inPath, wavBytes, cancellationToken).ConfigureAwait(false);

                    var psi = new ProcessStartInfo
                    {
                        FileName = _ffmpegPath,
                        RedirectStandardError = true,
                        RedirectStandardOutput = true,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    };
                    psi.ArgumentList.Add("-hide_banner");
                    psi.ArgumentList.Add("-loglevel");
                    psi.ArgumentList.Add("error");
                    psi.ArgumentList.Add("-y");
                    psi.ArgumentList.Add("-i");
                    psi.ArgumentList.Add(inPath);
                    switch (format)
                    {
                        case "mp3":
                            psi.ArgumentList.Add("-codec:a");
                            psi.ArgumentList.Add("libmp3lame");
                            psi.ArgumentList.Add("-q:a");
                            psi.ArgumentList.Add("2");
                            break;
                        case "opus":
                            psi.ArgumentList.Add("-codec:a");
                            psi.ArgumentList.Add("libopus");
                            psi.ArgumentList.Add("-b:a");
                            psi.ArgumentList.Add("64k");
                            break;
                        case "flac":
                            psi.ArgumentList.Add("-codec:a");
                            psi.ArgumentList.Add("flac");
                            break;
                    }
                    psi.ArgumentList.Add(outPath);

                    using var process = new Process { StartInfo = psi };
                    if (!process.Start())
                        throw new InvalidOperationException("Failed to start ffmpeg process.");
                    using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                    timeoutCts.CancelAfter(TimeSpan.FromSeconds(60));
                    using var reg = timeoutCts.Token.Register(() =>
                    {
                        try { if (!process.HasExited) process.Kill(entireProcessTree: true); } catch { }
                    });
                    var stderrTask = process.StandardError.ReadToEndAsync();
                    try
                    {
                        await process.WaitForExitAsync(timeoutCts.Token).ConfigureAwait(false);
                    }
                    catch (OperationCanceledException)
                    {
                        if (!cancellationToken.IsCancellationRequested)
                            throw new TtsQueueTimeoutException(60000, "ffmpeg conversion timed out.");
                        throw;
                    }
                    string stderr = await stderrTask.ConfigureAwait(false);
                    if (process.ExitCode != 0 || !File.Exists(outPath))
                        throw new InvalidOperationException("ffmpeg conversion failed: " + FirstLine(stderr));
                    return await File.ReadAllBytesAsync(outPath, cancellationToken).ConfigureAwait(false);
                }
                finally
                {
                    try { Directory.Delete(tmpDir, recursive: true); } catch { }
                }
            }
            finally
            {
                _gate.Release();
            }
        }

        private static string FirstLine(string? text)
        {
            if (string.IsNullOrWhiteSpace(text)) return "unknown error";
            int idx = text.IndexOfAny(new[] { '\r', '\n' });
            return idx >= 0 ? text[..idx] : text;
        }

        private static byte[] ConvertWavToPcm(byte[] wavBytes)
        {
            // Parse RIFF/WAVE chunks and return the raw data payload (s16le mono expected from AudioHelper.SaveWav).
            if (wavBytes.Length < 44 || wavBytes[0] != 'R' || wavBytes[1] != 'I' || wavBytes[2] != 'F' || wavBytes[3] != 'F')
                throw new TtsValidationException("Invalid WAV payload.");
            int pos = 12;
            while (pos + 8 <= wavBytes.Length)
            {
                string id = Encoding.ASCII.GetString(wavBytes, pos, 4);
                int size = BitConverter.ToInt32(wavBytes, pos + 4);
                pos += 8;
                if (id == "data")
                {
                    int len = Math.Min(size, wavBytes.Length - pos);
                    if (len < 0) break;
                    var data = new byte[len];
                    Buffer.BlockCopy(wavBytes, pos, data, 0, len);
                    return data;
                }
                pos += size + (size & 1);
            }
            throw new TtsValidationException("WAV payload has no data chunk.");
        }

        public void Dispose() => _gate.Dispose();
    }
}
