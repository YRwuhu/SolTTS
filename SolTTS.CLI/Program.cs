using SolTTS.Core.Core;
using SolTTS.Core.Config;
using SolTTS.Core.Utils;
using System.Diagnostics;
using System.Buffers;
using System.Runtime.Versioning;
using NAudio.Wave;

namespace SolTTS.CLI
{
    public class Program
    {
        private static string? _currentAvatarId;
        private static string? _currentReferenceId;
        private static string? _outputPath;
        private static bool _streamingPlayback;
        private static int? _priorityMode;
        private static string? _emotionId;
        private static float? _emotionAlpha;
        private static WasapiLowLatencyHelper? _latencyHelper;
        private static bool _jsonOutput;
        private static float? _speed;
        private static float? _noiseScale;
        private static float? _temperature;
        private static int? _topK;
        private static int? _chunkSize;
        private static int? _sentencePauseMs;
        private static int? _boundaryFadeMs;

        private const int ExitOk = 0;
        private const int ExitError = 1;
        private const int ExitUsage = 2;
        private const int ExitCancelled = 130;

        private static void Info(string message)
        {
            if (_jsonOutput) Console.Error.WriteLine(message);
            else Console.WriteLine(message);
        }

        private static float? ParseFloatOption(string value, string flag, out bool ok)
        {
            ok = float.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float v);
            return ok ? v : null;
        }

        private static int? ParseIntOption(string value, string flag, out bool ok)
        {
            ok = int.TryParse(value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int v);
            return ok ? v : null;
        }

        [SupportedOSPlatform("windows")]
        public static async Task<int> Main(string[] args)
        {
            // Set console encoding to UTF-8 to support Chinese and Japanese input/output
            Console.InputEncoding = System.Text.Encoding.UTF8;
            Console.OutputEncoding = System.Text.Encoding.UTF8;
            bool jsonRequested = args.Any(a => a.Equals("--json", StringComparison.OrdinalIgnoreCase));
            if (!jsonRequested) PrintBanner();

            // Parse arguments
            string? configPath = null;
            bool? forceDebug = null;
            List<string> remainingArgs = new List<string>();
            bool stopParsingFlags = false;

            List<string>? langsOverride = null;
            for (int i = 0; i < args.Length; i++)
            {
                string arg = args[i];

                if (stopParsingFlags)
                {
                    remainingArgs.Add(arg);
                    continue;
                }

                if (arg == "--")
                {
                    stopParsingFlags = true;
                    continue;
                }

                if (arg.StartsWith("-"))
                {
                    string flag = arg;
                    string? value = null;

                    if (arg.Contains('='))
                    {
                        var parts = arg.Split('=', 2);
                        flag = parts[0];
                        value = parts[1];
                    }

                    switch (flag.ToLower())
                    {
                        case "-c":
                        case "--config":
                            if (value == null)
                            {
                                if (i + 1 < args.Length && !args[i + 1].StartsWith("-")) value = args[++i];
                                else { Console.WriteLine("Error: Missing value for config flag."); ShowUsage(); return ExitUsage; }
                            }
                            configPath = value;
                            break;

                        case "-o":
                        case "-O":
                        case "--output":
                            if (value == null)
                            {
                                if (i + 1 < args.Length && !args[i + 1].StartsWith("-")) value = args[++i];
                                else { Console.WriteLine("Error: Missing value for output flag."); ShowUsage(); return ExitUsage; }
                            }
                            _outputPath = value.Trim('\"');
                            break;

                        case "-s":
                        case "--stream":
                            _streamingPlayback = true;
                            break;

                        case "-p":
                        case "--priority":
                            if (value == null)
                            {
                                if (i + 1 < args.Length && !args[i + 1].StartsWith("-")) value = args[++i];
                                else { Console.WriteLine("Error: Missing value for priority flag."); ShowUsage(); return ExitUsage; }
                            }
                            if (int.TryParse(value, out int p) && p >= 0 && p <= 2) _priorityMode = p;
                            else { Console.WriteLine("Error: priority must be 0, 1 or 2."); ShowUsage(); return ExitUsage; }
                            break;

                        case "-h":
                        case "--help":
                        case "/?":
                            ShowUsage();
                            return ExitOk;

                        case "-L":
                        case "--langs":
                            if (value == null)
                            {
                                if (i + 1 < args.Length && !args[i + 1].StartsWith("-")) value = args[++i];
                                else { Console.WriteLine("Error: Missing value for langs flag."); ShowUsage(); return ExitUsage; }
                            }
                            langsOverride = value.Split(',').Select(s => s.Trim()).ToList();
                            break;

                        case "--debug":
                            forceDebug = true;
                            break;

                        case "-e":
                        case "--emotion":
                            if (value == null)
                            {
                                if (i + 1 < args.Length && !args[i + 1].StartsWith("-")) value = args[++i];
                                else { Console.WriteLine("Error: Missing value for emotion flag."); ShowUsage(); return ExitUsage; }
                            }
                            if (!EmotionCatalog.TryParseBlend(value, out var parsedComps, out var canonicalEmotion, out var parseErr))
                            {
                                Console.WriteLine($"Error: {parseErr ?? $"unknown emotion '{value}'"}. Known labels:");
                                PrintEmotionChoices();
                                return ExitUsage;
                            }
                            _emotionId = parsedComps.Count == 0 ? null : canonicalEmotion;
                            break;

                        case "-a":
                        case "--emotion-alpha":
                            if (value == null)
                            {
                                if (i + 1 < args.Length && !args[i + 1].StartsWith("-")) value = args[++i];
                                else { Console.WriteLine("Error: Missing value for emotion-alpha flag."); ShowUsage(); return ExitUsage; }
                            }
                            var alphaVal = ParseFloatOption(value, flag, out bool alphaOk);
                            if (!alphaOk || alphaVal.Value < 0f || alphaVal.Value > TtsEngineV1.MaxEmotionAlpha) { Console.WriteLine($"Error: invalid emotion alpha '{value}'."); ShowUsage(); return ExitUsage; }
                            _emotionAlpha = alphaVal;
                            break;

                        case "--json":
                            _jsonOutput = true;
                            break;

                        case "--speed":
                        case "--noise":
                        case "--noise-scale":
                        case "--temperature":
                        case "--top-k":
                        case "--chunk-size":
                        case "--sentence-pause-ms":
                        case "--boundary-fade-ms":
                            if (value == null)
                            {
                                if (i + 1 < args.Length && !args[i + 1].StartsWith("-")) value = args[++i];
                                else { Console.WriteLine($"Error: Missing value for {flag} flag."); ShowUsage(); return ExitUsage; }
                            }
                            if (flag is "--speed" or "--noise" or "--noise-scale" or "--temperature")
                            {
                                var fv = ParseFloatOption(value, flag, out bool fok);
                                if (!fok) { Console.WriteLine($"Error: invalid number '{value}' for {flag}."); return ExitUsage; }
                                switch (flag)
                                {
                                    case "--speed": _speed = fv; break;
                                    case "--temperature": _temperature = fv; break;
                                    default: _noiseScale = fv; break;
                                }
                            }
                            else
                            {
                                var iv = ParseIntOption(value, flag, out bool iok);
                                if (!iok) { Console.WriteLine($"Error: invalid integer '{value}' for {flag}."); return ExitUsage; }
                                switch (flag)
                                {
                                    case "--top-k": _topK = iv; break;
                                    case "--chunk-size": _chunkSize = iv; break;
                                    case "--sentence-pause-ms": _sentencePauseMs = iv; break;
                                    case "--boundary-fade-ms": _boundaryFadeMs = iv; break;
                                }
                            }
                            break;

                        default:
                            Console.WriteLine($"Error: Unknown flag '{flag}'");
                            ShowUsage();
                            return ExitUsage;
                    }
                }
                else
                {
                    remainingArgs.Add(arg);
                }
            }

            TTSConfig config;
            try
            {
                config = configPath != null ? TTSConfig.LoadOrCreate(configPath) : TTSConfig.Load();
                if (forceDebug.HasValue) config.DebugMode = forceDebug.Value;
                if (langsOverride != null) config.G2P.Languages = langsOverride;
                config.ValidateOrThrow();
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"Error: failed to load configuration: {ex.Message}");
                return ExitError;
            }
            Info($"Loading config from: {TTSConfig.LoadedPath}");

            // Validate CLI numeric options against engine bounds before loading models.
            try
            {
                var validation = new TtsOptions
                {
                    Speed = _speed ?? config.Speed,
                    NoiseScale = _noiseScale ?? config.NoiseScale,
                    Temperature = _temperature ?? config.Temperature,
                    TopK = _topK ?? config.TopK,
                    StreamingChunkSize = _chunkSize ?? config.StreamingChunkSize,
                    SentencePauseMs = _sentencePauseMs,
                    BoundaryFadeMs = _boundaryFadeMs
                };
                ValidateCliOptions(validation);
            }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine($"Error: {ex.Message}");
                ShowUsage();
                return ExitUsage;
            }

            // Unless streaming was forced on the command line (-s), follow the configuration file
            if (!_streamingPlayback)
                _streamingPlayback = config.StreamingMode;

            using var cts = new CancellationTokenSource();
            ConsoleCancelEventHandler cancelHandler = (_, e) =>
            {
                e.Cancel = true;
                cts.Cancel();
            };
            Console.CancelKeyPress += cancelHandler;

            // Try to enable low-latency mode (Windows only)
            if (System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows))
            {
                try
                {
                    _latencyHelper = new WasapiLowLatencyHelper();
                    _latencyHelper.EnableLowLatency();
                }
                catch (Exception ex)
                {
                    Info($"[Wasapi] Failed to enable low-latency helper: {ex.Message}");
                }
            }

            try
            {
                using var sdk = new SolTtsSdk(config);

                Info("Initializing SDK...");
                var sw = Stopwatch.StartNew();
                await sdk.InitializeAsync(cts.Token);
                sw.Stop();
                Info($"SDK Initialized in {sw.ElapsedMilliseconds}ms.");
                Info($"Sampling Rate: {sdk.SamplingRate}Hz");
                Info($"Available Avatars: {sdk.Avatars.Count}");

                // Set default avatar
                _currentAvatarId = config.DefaultAvatarId;

                if (remainingArgs.Count > 0)
                {
                    string text = string.Join(" ", remainingArgs);
                    return await RunOneShot(sdk, text, cts.Token);
                }
                else
                {
                    ShowUsage();
                    Info("\nEntering interactive mode...\n");
                    return await RunInteractive(sdk, cts.Token);
                }
            }
            catch (OperationCanceledException)
            {
                Console.Error.WriteLine("Cancelled.");
                return ExitCancelled;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"Error: {ex.Message}");
                return ExitError;
            }
            finally
            {
                Console.CancelKeyPress -= cancelHandler;
            }
        }

        static void ValidateCliOptions(TtsOptions o)
        {
            if (!float.IsFinite(o.Speed) || o.Speed < 0.5f || o.Speed > 2.0f) throw new ArgumentException("speed must be between 0.5 and 2.0.");
            if (!float.IsFinite(o.NoiseScale) || o.NoiseScale < 0f || o.NoiseScale > 1.5f) throw new ArgumentException("noiseScale must be between 0 and 1.5.");
            if (!float.IsFinite(o.Temperature) || o.Temperature <= 0f || o.Temperature > 3f) throw new ArgumentException("temperature must be in (0, 3].");
            if (o.TopK < 1 || o.TopK > 200) throw new ArgumentException("topK must be between 1 and 200.");
            if (o.StreamingChunkSize < 1 || o.StreamingChunkSize > 400) throw new ArgumentException("chunkSize must be between 1 and 400.");
            if (o.SentencePauseMs.HasValue && (o.SentencePauseMs.Value < 0 || o.SentencePauseMs.Value > 5000)) throw new ArgumentException("sentence-pause-ms must be between 0 and 5000.");
            if (o.BoundaryFadeMs.HasValue && (o.BoundaryFadeMs.Value < 0 || o.BoundaryFadeMs.Value > 200)) throw new ArgumentException("boundary-fade-ms must be between 0 and 200.");
        }

        static TtsOptions BuildOptions(SolTtsSdk sdk)
        {
            return new TtsOptions
            {
                Speed = _speed ?? sdk.Config.Speed,
                NoiseScale = _noiseScale ?? sdk.Config.NoiseScale,
                Temperature = _temperature ?? sdk.Config.Temperature,
                TopK = _topK ?? sdk.Config.TopK,
                StreamingChunkSize = _chunkSize ?? sdk.Config.StreamingChunkSize,
                VocoderRetriggerFactor = sdk.Config.VocoderRetriggerFactor,
                G2PPriorityMode = _priorityMode,
                EmotionId = _emotionId,
                EmotionAlpha = _emotionAlpha,
                SentencePauseMs = _sentencePauseMs,
                BoundaryFadeMs = _boundaryFadeMs
            };
        }

        static string GetDefaultOutputPath(string avatarId)
        {
            return $"{avatarId}_{DateTime.Now:yyyyMMdd_HHmmss}.wav";
        }

        static string GetEffectiveOutputPath(string? outputPath, string avatarId)
        {
            if (string.IsNullOrWhiteSpace(outputPath))
            {
                return Path.GetFullPath(GetDefaultOutputPath(avatarId));
            }

            string path = Path.GetFullPath(outputPath.Trim('\"'));

            // Determine whether the path is a directory or a file:
            // 1. It is an existing directory
            // 2. The path ends with a separator (e.g. "out/")
            // 3. The path has no extension (e.g. "results" -> treated as a directory)
            bool isExplicitDir = Directory.Exists(path) ||
                                 path.EndsWith(Path.DirectorySeparatorChar.ToString()) ||
                                 path.EndsWith(Path.AltDirectorySeparatorChar.ToString());

            bool hasExtension = Path.HasExtension(path);

            if (isExplicitDir || !hasExtension)
            {
                // Treat as a directory and append a timestamped filename
                return Path.Combine(path, GetDefaultOutputPath(avatarId));
            }

            // Treat as a specific filename
            return path;
        }

        static void EnsureDirectoryExists(string filePath)
        {
            string? dir = Path.GetDirectoryName(filePath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            {
                Directory.CreateDirectory(dir);
            }
        }

        static async Task<int> RunOneShot(SolTtsSdk sdk, string text, CancellationToken cancellationToken)
        {
            try
            {
                Info($"Synthesizing: {text}");

                if (_streamingPlayback)
                {
                    await RunStreamingPlayback(sdk, text, cancellationToken);
                    if (_jsonOutput)
                    {
                        string streamOut = GetEffectiveOutputPath(_outputPath, _currentAvatarId ?? "default");
                        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(new
                        {
                            ok = true,
                            streaming = true,
                            text,
                            output = streamOut,
                            sampleRate = sdk.SamplingRate
                        }));
                    }
                    return ExitOk;
                }
                else
                {
                    var sw = Stopwatch.StartNew();
                    var options = BuildOptions(sdk);
                    var result = await sdk.PredictAsync(text, options, _currentAvatarId, _currentReferenceId, cancellationToken);
                    sw.Stop();

                    string fileName = GetEffectiveOutputPath(_outputPath, _currentAvatarId ?? "default");
                    EnsureDirectoryExists(fileName);
                    AudioHelper.SaveWav(fileName, result.Audio, sdk.SamplingRate);
                    if (_jsonOutput)
                    {
                        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(new
                        {
                            ok = true,
                            text,
                            output = fileName,
                            elapsedMs = sw.ElapsedMilliseconds,
                            tokenCount = result.TokenCount,
                            sampleRate = sdk.SamplingRate,
                            audioDurationSec = Math.Round((double)result.Audio.Length / sdk.SamplingRate, 4)
                        }));
                    }
                    else
                    {
                        Console.WriteLine($"Saved to {fileName} (Time: {sw.ElapsedMilliseconds}ms)");
                    }
                    return ExitOk;
                }
            }
            catch (OperationCanceledException)
            {
                if (_jsonOutput)
                    Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(new { ok = false, cancelled = true, error = "Cancelled" }));
                else
                    Console.Error.WriteLine("Cancelled.");
                return ExitCancelled;
            }
            catch (Exception ex)
            {
                if (_jsonOutput)
                    Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(new { ok = false, error = ex.Message }));
                else
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.WriteLine($"\n[Error] Synthesis failed: {ex.Message}");
                    Console.ResetColor();
                }
                return ExitError;
            }
        }

        static async Task<int> RunInteractive(SolTtsSdk sdk, CancellationToken cancellationToken)
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                Console.Write("Input > ");
                string? input = Console.ReadLine()?.Trim();
                if (input == null) break;
                if (string.IsNullOrWhiteSpace(input)) continue;

                if (input.StartsWith("/"))
                {
                    if (input.ToLower() == "/exit")
                        return ExitOk;
                    await HandleCommand(sdk, input);
                    continue;
                }

                // Synthesize
                try
                {
                    if (_streamingPlayback)
                    {
                        await RunStreamingPlayback(sdk, input, cancellationToken);
                    }
                    else
                    {
                        var sw = Stopwatch.StartNew();
                        var options = BuildOptions(sdk);
                        var result = await sdk.PredictAsync(input, options, _currentAvatarId, _currentReferenceId, cancellationToken);
                        sw.Stop();

                        string fileName = GetEffectiveOutputPath(_outputPath, _currentAvatarId ?? "default");
                        EnsureDirectoryExists(fileName);
                        AudioHelper.SaveWav(fileName, result.Audio, sdk.SamplingRate);
                        if (_jsonOutput)
                        {
                            Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(new
                            {
                                ok = true,
                                text = input,
                                output = fileName,
                                elapsedMs = sw.ElapsedMilliseconds,
                                tokenCount = result.TokenCount,
                                sampleRate = sdk.SamplingRate
                            }));
                        }
                        else
                        {
                            Console.WriteLine($"Done in {sw.ElapsedMilliseconds}ms. Saved to {fileName}");
                        }
                    }
                }
                catch (OperationCanceledException)
                {
                    return ExitCancelled;
                }
                catch (Exception ex)
                {
                    if (_jsonOutput)
                        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(new { ok = false, error = ex.Message }));
                    else
                    {
                        Console.ForegroundColor = ConsoleColor.Red;
                        Console.WriteLine($"\n[Error] {ex.Message}");
                        Console.ResetColor();
                    }
                }
            }
            return ExitOk;
        }

        static async Task RunStreamingPlayback(SolTtsSdk sdk, string text, CancellationToken cancellationToken = default)
        {
            Console.WriteLine("🎵 Streaming playback...");
            var sw = Stopwatch.StartNew();

            var ttsFormat = new WaveFormat(sdk.SamplingRate, 16, 1);
            var lockFreeProvider = new LockFreeWaveProvider(ttsFormat, sdk.Config.LockFreeBufferSize)
            {
                ReadFully = true
            };

            // Setup audio output
            bool isWindows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows);
            IDisposable? waveOut = null;
            UnixAudioPlayer? unixPlayer = null;

            if (isWindows)
            {
                var wo = new WasapiOut(
                    sdk.Config.WasapiExclusiveMode
                        ? NAudio.CoreAudioApi.AudioClientShareMode.Exclusive
                        : NAudio.CoreAudioApi.AudioClientShareMode.Shared,
                    50);

                IWaveProvider audioSource = lockFreeProvider;
                if (sdk.Config.WasapiExclusiveMode)
                {
                    var targetFormat = new WaveFormat(48000, 16, 2);
                    var resampler = new MediaFoundationResampler(lockFreeProvider, targetFormat) { ResamplerQuality = 1 };
                    audioSource = resampler;
                }
                wo.Init(audioSource);
                waveOut = wo;
            }
            else
            {
                unixPlayer = new UnixAudioPlayer();
                unixPlayer.Init(sdk.SamplingRate);
                waveOut = unixPlayer;
            }

            using var pipeline = new AudioPipeline(sdk.SamplingRate, 20, 20);
            var options = BuildOptions(sdk);

            int chunkCount = 0;
            bool playbackStarted = false;
            int preBufferChunks = sdk.Config.StreamingPreBufferChunks;
            var allAudio = new List<float>();

            await foreach (var chunk in sdk.PredictStreamAsync(text, options, avatarId: _currentAvatarId, referenceId: _currentReferenceId, cancellationToken: cancellationToken))
            {
                chunkCount++;
                int samples = chunk.Length;

                // Process increments through the pipeline (CrossFade + HPF + PCM conversion)
                var (pcmBytes, pcmLen) = pipeline.ProcessChunk(chunk, samples, false);
                try
                {
                    if (isWindows)
                    {
                        lockFreeProvider.AddSamples(pcmBytes, 0, pcmLen);
                    }
                    else
                    {
                        unixPlayer?.AddSamples(pcmBytes, 0, pcmLen);
                    }
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(pcmBytes);
                }

                if (!playbackStarted && chunkCount >= preBufferChunks)
                {
                    if (isWindows) (waveOut as WasapiOut)?.Play();
                    else unixPlayer?.Play();
                    playbackStarted = true;
                }

                double bufSecs = isWindows ? lockFreeProvider.BufferedBytes / (double)(sdk.SamplingRate * 2) : 0;
                string bufInfo = isWindows ? $"(buf: {bufSecs:F1}s)" : "";
                Console.Write($"\r🔊 Chunk {chunkCount}: +{samples / (double)sdk.SamplingRate:F2}s {bufInfo}  ");

                allAudio.AddRange(chunk);
            }

            // Fade out the final chunk
            float[] silence = ArrayPool<float>.Shared.Rent(500);
            Array.Clear(silence, 0, 500);
            try
            {
                var (pcmBytes, pcmLen) = pipeline.ProcessChunk(silence, 500, true);
                try
                {
                    if (isWindows) lockFreeProvider.AddSamples(pcmBytes, 0, pcmLen);
                    else unixPlayer?.AddSamples(pcmBytes, 0, pcmLen);
                }
                finally { ArrayPool<byte>.Shared.Return(pcmBytes); }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(silence);
            }
            pipeline.Reset();

            if (!playbackStarted)
            {
                if (isWindows) (waveOut as WasapiOut)?.Play();
                else unixPlayer?.Play();
            }

            // Wait for playback to finish
            if (isWindows)
            {
                while (lockFreeProvider.BufferedBytes > 0) await Task.Delay(100);
            }
            else
            {
                unixPlayer?.WaitForFinish();
            }
            await Task.Delay(200);

            if (isWindows) (waveOut as WasapiOut)?.Stop();
            else unixPlayer?.Stop();

            waveOut?.Dispose();
            sw.Stop();

            Console.WriteLine();
            Console.WriteLine($"✅ Streaming complete | Chunks: {chunkCount} | Time: {sw.ElapsedMilliseconds}ms");

            string savePath = GetEffectiveOutputPath(_outputPath, _currentAvatarId ?? "default");
            EnsureDirectoryExists(savePath);
            AudioHelper.SaveWav(savePath, allAudio.ToArray(), sdk.SamplingRate);
            Console.WriteLine($"Saved to {savePath}");
        }

        /// <summary>
        /// Unix (Linux/macOS) audio player that invokes system players through a pipe.
        /// On macOS, falls back to an afplay file-caching scheme if ffplay/sox are unavailable.
        /// </summary>
        class UnixAudioPlayer : IDisposable
        {
            private Process? _process;
            private Stream? _stdin;
            private string _command = "aplay";
            private bool _isStarted = false;
            private bool _isMac = false;

            // afplay fallback mode: accumulate PCM into a temporary WAV and play it periodically
            private MemoryStream? _pcmBuffer;
            private int _sampleRate;
            private readonly object _bufLock = new();
            private string? _tempWavPath;

            public void Init(int sampleRate)
            {
                _sampleRate = sampleRate;
                _isMac = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX);

                // Probe for a player (prefer one that supports stdin)
                if (CanRun("ffplay")) _command = "ffplay";
                else if (CanRun("play")) _command = "play"; // sox
                else if (!_isMac && CanRun("pw-play")) _command = "pw-play";
                else if (!_isMac && CanRun("paplay")) _command = "paplay";
                else if (!_isMac && CanRun("aplay")) _command = "aplay";
                else if (_isMac && CanRun("afplay")) _command = "afplay"; // file fallback
                else _command = _isMac ? "afplay" : "aplay";

                // afplay does not support stdin; use file fallback mode
                if (_command == "afplay")
                {
                    _pcmBuffer = new MemoryStream();
                    _tempWavPath = Path.Combine(Path.GetTempPath(), $"soltts_stream_{Guid.NewGuid():N}.wav");
                    return;
                }

                var args = _command switch
                {
                    "ffplay" => $"-f s16le -ar {sampleRate} -ac 1 -nodisp -autoexit -loglevel quiet -i pipe:0",
                    "play" => $"-q -t raw -r {sampleRate} -e signed -b 16 -c 1 -",
                    "pw-play" => $"--format=s16 --rate={sampleRate} --channels=1 -",
                    "paplay" => $"--format=s16le --rate={sampleRate} --channels=1 --raw",
                    "aplay" => $"-q -f S16_LE -r {sampleRate} -c 1",
                    _ => ""
                };

                try
                {
                    _process = new Process
                    {
                        StartInfo = new ProcessStartInfo
                        {
                            FileName = _command,
                            Arguments = args,
                            RedirectStandardInput = true,
                            UseShellExecute = false,
                            CreateNoWindow = true
                        }
                    };
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[UnixAudio] Failed to initialize playback process ({_command}): {ex.Message}");
                }
            }

            private bool CanRun(string cmd)
            {
                try
                {
                    using var p = Process.Start(new ProcessStartInfo
                    {
                        FileName = "which",
                        Arguments = cmd,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    });
                    p?.WaitForExit();
                    return p?.ExitCode == 0;
                }
                catch { return false; }
            }

            public void Play()
            {
                if (_isStarted) return;
                if (_command == "afplay")
                {
                    // File fallback mode: play everything at once in WaitForFinish
                    _isStarted = true;
                    return;
                }
                try
                {
                    _process?.Start();
                    _stdin = _process?.StandardInput.BaseStream;
                    _isStarted = true;
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[UnixAudio] Failed to start playback: {ex.Message}");
                }
            }

            public void AddSamples(byte[] buffer, int offset, int count)
            {
                if (_command == "afplay")
                {
                    lock (_bufLock) { _pcmBuffer?.Write(buffer, offset, count); }
                    return;
                }
                try
                {
                    _stdin?.Write(buffer, offset, count);
                    _stdin?.Flush();
                }
                catch { /* the process may have exited */ }
            }

            public void WaitForFinish()
            {
                if (_command == "afplay")
                {
                    // Write the complete WAV file, then play it synchronously with afplay
                    try
                    {
                        if (_pcmBuffer == null || _tempWavPath == null) return;
                        byte[] pcm;
                        lock (_bufLock) { pcm = _pcmBuffer.ToArray(); }
                        WriteWavFile(_tempWavPath, pcm, _sampleRate);
                        var p = Process.Start(new ProcessStartInfo
                        {
                            FileName = "afplay",
                            Arguments = $"\"{_tempWavPath}\"",
                            UseShellExecute = false,
                            CreateNoWindow = true
                        });
                        p?.WaitForExit();
                    }
                    catch (Exception ex)
                    {
                        Console.WriteLine($"[UnixAudio] afplay playback failed: {ex.Message}");
                    }
                    return;
                }
                _stdin?.Close();
                _process?.WaitForExit(5000);
            }

            private static void WriteWavFile(string path, byte[] pcm, int sampleRate)
            {
                using var fs = File.Create(path);
                using var bw = new BinaryWriter(fs);
                int byteRate = sampleRate * 2; // 16-bit mono
                bw.Write(System.Text.Encoding.ASCII.GetBytes("RIFF"));
                bw.Write(36 + pcm.Length);
                bw.Write(System.Text.Encoding.ASCII.GetBytes("WAVE"));
                bw.Write(System.Text.Encoding.ASCII.GetBytes("fmt "));
                bw.Write(16);
                bw.Write((short)1);
                bw.Write((short)1);
                bw.Write(sampleRate);
                bw.Write(byteRate);
                bw.Write((short)2);
                bw.Write((short)16);
                bw.Write(System.Text.Encoding.ASCII.GetBytes("data"));
                bw.Write(pcm.Length);
                bw.Write(pcm);
            }

            public void Stop()
            {
                try
                {
                    if (_process != null && !_process.HasExited) _process.Kill();
                }
                catch { }
            }

            public void Dispose()
            {
                Stop();
                _process?.Dispose();
                if (_tempWavPath != null && File.Exists(_tempWavPath))
                {
                    try { File.Delete(_tempWavPath); } catch { }
                }
            }
        }

        static async Task HandleCommand(SolTtsSdk sdk, string input)
        {
            var parts = input.Split(' ', 2, StringSplitOptions.RemoveEmptyEntries);
            var rawCommand = parts[0].ToLower(); // e.g., "/out"
            var arg = parts.Length > 1 ? parts[1] : null;

            // Define all available commands and their handlers
            var commands = new (string Name, string Description, Func<Task> Handler)[]
            {
                ("/reload", "Reload configuration", async () => {
                    Console.WriteLine("Reloading configuration...");
                    var sw = Stopwatch.StartNew();
                    await sdk.ReloadConfigAsync();
                    sw.Stop();
                    // Sync CLI state with new config
                    _currentAvatarId = sdk.Config.DefaultAvatarId;
                    var avatar = sdk.GetAvatar(_currentAvatarId);
                    _currentReferenceId = avatar?.DefaultReferenceId;

                    Console.WriteLine($"Configuration reloaded in {sw.ElapsedMilliseconds}ms.");
                    Console.WriteLine($"Current Avatar: {_currentAvatarId} (Synced)");
                    Console.WriteLine($"Available Avatars: {sdk.Avatars.Count}");
                }),
                ("/avatars", "List all available avatars", async () => {
                    if (sdk.Avatars.Count == 0) Console.WriteLine("No avatars configured.");
                    else {
                        Console.WriteLine("Available Avatars:");
                        foreach (var avatar in sdk.Avatars) {
                            var marker = avatar.Id == _currentAvatarId ? " [*]" : "";
                            Console.WriteLine($"  - {avatar.Id}: {avatar.Name}{marker}");
                        }
                    }
                    await Task.CompletedTask;
                }),
                ("/avatar", "<id> - Switch to avatar", async () => {
                    if (string.IsNullOrEmpty(arg)) Console.WriteLine("Usage: /avatar <avatarId>");
                    else {
                        var avatar = sdk.GetAvatar(arg);
                        if (avatar == null) Console.WriteLine($"Avatar '{arg}' not found.");
                        else {
                            _currentAvatarId = arg;
                            _currentReferenceId = avatar.DefaultReferenceId;
                            Console.WriteLine($"Switched to avatar: {avatar.Name} (ID: {avatar.Id})");
                        }
                    }
                    await Task.CompletedTask;
                }),
                ("/refs", "List references for current avatar", async () => {
                    var avatar = sdk.GetAvatar(_currentAvatarId);
                    if (avatar == null) {
                        Console.WriteLine($"Current avatar '{_currentAvatarId}' not found.");
                    } else if (avatar.References.Count == 0) {
                        Console.WriteLine($"No references configured for avatar '{avatar.Name}'.");
                    } else {
                        Console.WriteLine($"References for '{avatar.Name}':");
                        foreach (var r in avatar.References) {
                            var marker = r.Id == _currentReferenceId ? " [*]" : "";
                            Console.WriteLine($"  - {r.Id}: {r.Name ?? r.AudioPath}{marker}");
                        }
                    }
                    await Task.CompletedTask;
                }),
                ("/ref", "<id> - Switch reference audio", async () => {
                    if (string.IsNullOrEmpty(arg)) Console.WriteLine("Usage: /ref <referenceId>");
                    else {
                        _currentReferenceId = arg;
                        Console.WriteLine($"Reference audio set to: {arg}");
                    }
                    await Task.CompletedTask;
                }),
                ("/emotion", "<id|中文名> [alpha] - Set emotion guide (calm to disable)", async () => {
                    if (string.IsNullOrEmpty(arg)) {
                        Console.WriteLine($"Current emotion: {(_emotionId ?? EmotionCatalog.Baseline)}" +
                                          (_emotionAlpha.HasValue ? $" (alpha={_emotionAlpha.Value:0.###})" : ""));
                        Console.WriteLine("Usage: /emotion <id or Chinese name> [alpha]");
                        PrintEmotionChoices();
                    } else {
                        var ea = arg.Split(' ', 2, StringSplitOptions.RemoveEmptyEntries);
                        var name = ea[0];
                        if (name is "off" or "none" or "-") name = EmotionCatalog.Baseline;
                        if (!EmotionCatalog.TryParseBlend(name, out var comps, out var canonical, out var parseErr)) {
                            Console.WriteLine($"{parseErr ?? $"Unknown emotion '{name}'"}. Known labels:");
                            PrintEmotionChoices();
                            await Task.CompletedTask;
                            return;
                        }
                        _emotionId = comps.Count == 0 ? null : canonical;
                        if (ea.Length > 1 && float.TryParse(ea[1], System.Globalization.NumberStyles.Float,
                                System.Globalization.CultureInfo.InvariantCulture, out float a))
                            _emotionAlpha = a;
                        Console.WriteLine($"Emotion guide set to: {(comps.Count == 0 ? EmotionCatalog.Baseline : canonical)}" +
                                          (_emotionAlpha.HasValue ? $" (alpha={_emotionAlpha.Value:0.###})" : ""));
                    }
                    await Task.CompletedTask;
                }),
                ("/stream", "- Toggle streaming playback", async () => {
                    _streamingPlayback = !_streamingPlayback;
                    Console.WriteLine($"Streaming playback: {(_streamingPlayback ? "ON" : "OFF")}");
                    await Task.CompletedTask;
                }),
                ("/output", "<path> - Set output file path", async () => {
                    if (string.IsNullOrEmpty(arg)) {
                        Console.WriteLine($"Current output path: {(_outputPath ?? "(Default/Not Set)")}");
                        Console.WriteLine("Usage: /output <path> | off | clear");
                    } else if (arg.ToLower() is "off" or "clear" or "none" or "-") {
                        _outputPath = null;
                        Console.WriteLine("Output path cleared. Will use default filename in current directory.");
                    } else {
                        _outputPath = arg.Trim('\"');
                        string effective = GetEffectiveOutputPath(_outputPath, _currentAvatarId ?? "default");
                        Console.WriteLine($"Output path base set to: {_outputPath}");
                        Console.WriteLine($"Example full path: {effective}");
                    }
                    await Task.CompletedTask;
                }),

                ("/priority", "<mode> - Set G2P priority (0=DictFirst, 1=DictOnly, 2=ModelFirst)", async () => {
                    if (string.IsNullOrEmpty(arg)) {
                        Console.WriteLine($"Current G2P Priority: {(_priorityMode?.ToString() ?? "Default (0)")}");
                        Console.WriteLine("Usage: /priority <0|1|2|default>");
                    } else if (arg.ToLower() == "default" || arg == "-1") {
                        _priorityMode = null;
                        Console.WriteLine("G2P Priority set to: Default (from config)");
                    } else if (int.TryParse(arg, out int p)) {
                        _priorityMode = p;
                        sdk.Config.G2P.PriorityMode = p; // Sync to SDK config so Apply uses a consistent value
                        await sdk.ApplyConfigAsync();
                        Console.WriteLine($"G2P Priority set to: {p}");
                    }
                    await Task.CompletedTask;
                }),
                ("/langs", "<l1,l2> - Set allowed languages (zh, en, ja)", async () => {
                    if (string.IsNullOrEmpty(arg)) {
                        Console.WriteLine($"Current Allowed Languages: {string.Join(", ", sdk.Config.G2P.Languages)}");
                        Console.WriteLine("Usage: /langs zh,en | zh,ja | en");
                    } else {
                        var newLangs = arg.Split(',').Select(s => s.Trim()).ToList();
                        sdk.Config.G2P.Languages = newLangs;
                        await sdk.ApplyConfigAsync(); // Reload to re-select MixedLanguageG2P under language constraints
                        Console.WriteLine($"Allowed Languages set to: {string.Join(", ", newLangs)}");
                    }
                    await Task.CompletedTask;
                }),
                ("/help", "- Show this help", async () => {
                    Console.WriteLine("Commands:");
                    // Variables are accessible directly here
                    await Task.CompletedTask; // Help output is handled separately below
                })
            };

            if (rawCommand == "/help" || rawCommand == "/?")
            {
                ShowUsage();
                return;
            }

            // Exact match first
            var exactMatch = commands.FirstOrDefault(c => c.Name.Equals(rawCommand, StringComparison.OrdinalIgnoreCase));
            if (exactMatch.Name != null)
            {
                await exactMatch.Handler();
                return;
            }

            // Fuzzy matching (prefix match)
            var matches = commands.Where(c => c.Name.StartsWith(rawCommand, StringComparison.OrdinalIgnoreCase)).ToList();

            if (matches.Count == 0)
            {
                Console.WriteLine($"Unknown command: {rawCommand}. Type /help for available commands.");
            }
            else if (matches.Count == 1)
            {
                var cmd = matches[0];
                Console.WriteLine($"[Fuzzy Match] Executing: {cmd.Name}");
                await cmd.Handler();
            }
            else
            {
                Console.WriteLine($"Ambiguous command '{rawCommand}'. Possible matches:");
                foreach (var m in matches)
                {
                    Console.WriteLine($"  {m.Name}");
                }
            }
        }
        /// <summary>Print the shared 19-label catalog (ids + Chinese names) from EmotionCatalog.</summary>
        static void PrintEmotionChoices()
        {
            var parts = EmotionCatalog.All.Select(e => e.IsBaseline ? $"{e.Id}({e.ZhName})" : $"{e.Id}({e.ZhName})");
            Console.WriteLine("  " + string.Join(", ", parts));
        }

        static void PrintBanner()
        {
            var version = typeof(Program).Assembly.GetName().Version?.ToString(3) ?? "1.5.0";
            Console.ForegroundColor = ConsoleColor.Blue;
            Console.WriteLine(" ____        _     _____ _____ ____ ");
            Console.WriteLine("/ ___|  ___ | |   |_   _|_   _/ ___|");
            Console.WriteLine("\\___ \\ / _ \\| |     | |   | | \\___ \\");
            Console.WriteLine(" ___) | (_) | |     | |   | |  ___) ");
            Console.WriteLine("|____/ \\___/|_|     |_|   |_| |____/");
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine($"  Local Voice. Your Expression.  v{version}");
            Console.WriteLine("  ----------------------------------------");
            Console.ResetColor();
        }

        static void ShowUsage()
        {
            Console.WriteLine("\nUsage: SolTTS.CLI [options] [text]");

            Console.WriteLine("\n[Options]");
            Console.WriteLine("  -c, --config <path>  Path to config.yaml (Default: config.yaml)");
            Console.WriteLine("  -O, --output <path>  Output file or directory path");
            Console.WriteLine("  -s, --stream         Enable real-time streaming playback");
            Console.WriteLine("  -p, --priority <0|1|2> G2P priority mode (0=DictFirst, 1=DictOnly, 2=ModelFirst)");
            Console.WriteLine("  -L, --langs <l1[,l2]>  Allowed languages (comma separated, e.g. zh,en)");
            Console.WriteLine("  -e, --emotion <name>   Emotion guide (id or Chinese name; calm = no injection)");
            Console.WriteLine("  -a, --emotion-alpha <f> Emotion strength alpha (default: config EmotionAlpha, e.g. 0.3)");
            Console.WriteLine("  --debug              Enable detailed debug logging");
            Console.WriteLine("  --json               Print machine-readable JSON result (one-shot / interactive)");
            Console.WriteLine("  --speed <f>          Speech speed override (0.5 - 2.0)");
            Console.WriteLine("  --noise <f>          Noise scale override (0 - 1.5)");
            Console.WriteLine("  --temperature <f>    Sampling temperature override (0 - 3)");
            Console.WriteLine("  --top-k <n>          Top-K override (1 - 200)");
            Console.WriteLine("  --chunk-size <n>     Streaming chunk size override (1 - 400)");
            Console.WriteLine("  --sentence-pause-ms <n>  Sentence boundary silence (0 - 5000)");
            Console.WriteLine("  --boundary-fade-ms <n>   Boundary fade window (0 - 200)");
            Console.WriteLine("  -h, --help           Show this help information");
            Console.WriteLine("  --                   Treat all following arguments as text");

            Console.WriteLine("\n[Interactive Commands]");
            Console.WriteLine("  /avatar <id>     Switch to a different voice");
            Console.WriteLine("  /avatars         List all available voices");
            Console.WriteLine("  /ref <id>        Switch reference audio within current voice");
            Console.WriteLine("  /refs            List all reference audios for current voice");
            Console.WriteLine("  /stream          Toggle streaming playback ON/OFF");
            Console.WriteLine("  /output <path>   Change output file or directory");
            Console.WriteLine("  /priority <0|1|2> Change G2P priority mode");
            Console.WriteLine("  /langs <l1[,l2]>   Change allowed languages (comma separated, e.g. zh,en)");
            Console.WriteLine("  /emotion <name> [a]  Set emotion guide (id or Chinese name; calm disables), optional alpha");
            Console.WriteLine("  /reload          Reload configuration and models");
            Console.WriteLine("  /help            Show this command list");
            Console.WriteLine("  /exit            Quit SolTTS CLI");
            Console.WriteLine("\n[Exit Codes] 0 = success, 1 = runtime error, 2 = invalid arguments, 130 = cancelled");
            Console.WriteLine();
        }
    }
}
