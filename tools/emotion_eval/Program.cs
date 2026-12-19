using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using SolTTS.Core.Config;
using SolTTS.Core.Core;
using SolTTS.Core.Utils;

namespace SolTTSEmotionEval;

internal static partial class Program
{
    private sealed record SampleResult(
        string Language,
        string Emotion,
        float? Alpha,
        string File,
        int Samples,
        double Milliseconds,
        int Repetition,
        double? Cer = null,
        double? Wer = null);

    private static readonly Dictionary<string, string> SuiteTexts = new()
    {
        ["zh"] = "今天天气真好，我们一起去公园散步吧。",
        ["en"] = "The weather is lovely today. Let's take a walk in the park together.",
        ["ja"] = "今日は天気がいいですね。一緒に公園を散歩しましょう。",
    };

    private static async Task<int> Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        Console.InputEncoding = Encoding.UTF8;

        var outDir = Path.GetFullPath(GetArg(args, "--out") ?? Path.Combine("artifacts", "emotion_eval"));
        var avatarId = GetArg(args, "--avatar") ?? "atri";
        var suite = HasArg(args, "--suite");
        var customText = GetArg(args, "--text");
        var languages = suite && customText == null
            ? (GetArg(args, "--languages") ?? "zh,en,ja").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(language => language.ToLowerInvariant()).ToArray()
            : new[] { (GetArg(args, "--language") ?? "zh").ToLowerInvariant() };
        var texts = languages.ToDictionary(
            language => language,
            language => customText ?? (SuiteTexts.TryGetValue(language, out var value)
                ? value
                : throw new ArgumentException($"No fixed suite text is defined for language '{language}'.")),
            StringComparer.OrdinalIgnoreCase);
        var emotions = (GetArg(args, "--emotions") ?? string.Join(',', EmotionCatalog.Directional.Select(e => e.Id)))
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var alphas = ParseFloats(GetArg(args, "--alphas") ?? "0.1,0.2,0.3,0.4,0.5");
        int repeats = ParseInt(GetArg(args, "--repeats"), 2);
        int blindPairs = ParseInt(GetArg(args, "--blind-pairs"), suite ? 20 : 0);
        int seed = ParseInt(GetArg(args, "--seed"), Environment.TickCount);
        string? blindSource = GetArg(args, "--blind-from-summary");
        string? configPath = GetArg(args, "--config");
        string? whisperCli = GetArg(args, "--whisper-cli");
        string? whisperModel = GetArg(args, "--whisper-model");

        if ((whisperCli == null) != (whisperModel == null))
            throw new ArgumentException("Pass both --whisper-cli and --whisper-model to enable CER/WER scoring.");
        if (repeats < 0 || blindPairs < 0)
            throw new ArgumentOutOfRangeException(nameof(args), "--repeats and --blind-pairs must be non-negative.");
        if (alphas.Length == 0 || alphas.Any(alpha => alpha < 0f || alpha > TtsEngineV1.MaxEmotionAlpha))
            throw new ArgumentOutOfRangeException(nameof(args), $"Alpha grid values must be within 0..{TtsEngineV1.MaxEmotionAlpha}.");

        Directory.CreateDirectory(outDir);
        if (blindSource != null)
        {
            var (savedResults, savedTexts) = ReadSummary(blindSource);
            CreateBlindReview(outDir, savedResults, savedTexts, blindPairs, seed);
            Console.WriteLine($"Blind review: {Path.Combine(outDir, "blind_review")}");
            return 0;
        }

        var config = configPath != null
            ? TTSConfig.Load(configPath)
            : TTSConfig.LoadOrCreate(Path.Combine(AppContext.BaseDirectory, "config.yaml"));
        config.PoolCapacity = 1;
        config.UseEmotionControl = true;
        // The suite evaluates each language separately; allow every requested
        // language in G2P even when the source config only enables a subset.
        config.G2P.Languages = languages.Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        if (GetArg(args, "--resources") is { } resources) config.ResourcesDir = Path.GetFullPath(resources);
        if (GetArg(args, "--tau") is { } vectorDirectory) config.EmotionVectorPath = vectorDirectory;

        Console.WriteLine($"ResourcesDir : {config.ResourcesDir}");
        Console.WriteLine($"EmotionPath  : {config.EmotionVectorFullPath}");
        Console.WriteLine($"Avatar       : {avatarId}");
        Console.WriteLine($"Languages    : {string.Join(", ", languages)}");
        Console.WriteLine($"Labels       : {emotions.Length} directional + calm baseline");
        Console.WriteLine($"Alpha grid   : {string.Join(", ", alphas.Select(a => a.ToString("0.##", CultureInfo.InvariantCulture)))}");

        using var sdk = new SolTtsSdk(config);
        var initWatch = Stopwatch.StartNew();
        await sdk.InitializeAsync();
        Console.WriteLine($"SDK initialized in {initWatch.ElapsedMilliseconds} ms (sampling={sdk.SamplingRate})");

        var results = new List<SampleResult>();
        var references = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        string asrDir = Path.Combine(outDir, "asr");
        if (whisperCli != null) Directory.CreateDirectory(asrDir);

        async Task<SampleResult> RunOne(string language, string emotion, float? alpha, int repetition)
        {
            var options = new TtsOptions
            {
                EmotionId = emotion == EmotionCatalog.Baseline ? null : emotion,
                EmotionAlpha = alpha,
                Languages = new List<string> { language },
            };
            var watch = Stopwatch.StartNew();
            var result = await sdk.PredictAsync(texts[language], options, avatarId, null);
            watch.Stop();

            var alphaTag = alpha.HasValue ? $"_a{alpha.Value.ToString("0.##", CultureInfo.InvariantCulture)}" : string.Empty;
            var repeatTag = repetition > 0 ? $"_r{repetition:00}" : string.Empty;
            var file = Path.Combine(outDir, $"{language}_{emotion}{alphaTag}{repeatTag}.wav");
            AudioHelper.SaveWav(file, result.Audio, sdk.SamplingRate);
            var duration = result.Audio.Length / (double)sdk.SamplingRate;
            Console.WriteLine($"  {language}/{emotion}{alphaTag}{repeatTag,-8} {duration,6:0.00}s {watch.ElapsedMilliseconds,6}ms tokens={result.TokenCount}");

            double? cer = null;
            double? wer = null;
            if (whisperCli != null && whisperModel != null && repetition == 0)
            {
                var recognized = await TranscribeAsync(whisperCli, whisperModel, language, file, asrDir);
                cer = ErrorRate(ToCharacters(texts[language]), ToCharacters(recognized));
                wer = ErrorRate(ToWords(texts[language], language), ToWords(recognized, language));
                File.WriteAllText(Path.Combine(asrDir, $"{language}_{emotion}{alphaTag}.txt"), recognized, Encoding.UTF8);
                Console.WriteLine($"    ASR CER={cer:P2} WER={wer:P2}");
            }

            var sample = new SampleResult(language, emotion, alpha, file, result.Audio.Length, watch.Elapsed.TotalMilliseconds, repetition, cer, wer);
            results.Add(sample);
            return sample;
        }

        foreach (var language in languages)
        {
            Console.WriteLine($"== {language}: calm baseline ==");
            var baseline = await RunOne(language, EmotionCatalog.Baseline, null, 0);
            for (int repetition = 1; repetition <= repeats; repetition++)
                await RunOne(language, EmotionCatalog.Baseline, null, repetition);

            foreach (var emotion in emotions)
            {
                if (string.Equals(emotion, EmotionCatalog.Baseline, StringComparison.OrdinalIgnoreCase)) continue;
                if (!EmotionCatalog.TryNormalize(emotion, out var canonical) || EmotionCatalog.IsBaseline(canonical))
                    throw new ArgumentException($"Unknown or non-directional emotion '{emotion}'.");

                foreach (var alpha in alphas)
                {
                    var candidate = await RunOne(language, canonical, alpha, 0);
                    if (whisperCli != null && baseline.Cer.HasValue && candidate.Cer.HasValue
                        && candidate.Cer.Value > baseline.Cer.Value + 1e-12)
                        Console.WriteLine($"    TEXT GATE FAIL: CER worsened by {(candidate.Cer.Value - baseline.Cer.Value):P2}");
                    for (int repetition = 1; repetition <= repeats; repetition++)
                        await RunOne(language, canonical, alpha, repetition);
                }
            }
        }

        WriteSummary(Path.Combine(outDir, "summary.csv"), results, texts);
        if (blindPairs > 0) CreateBlindReview(outDir, results, texts, blindPairs, seed);
        if (whisperCli != null) WriteTextGate(Path.Combine(outDir, "text_gate.csv"), results);

        Console.WriteLine($"\nSaved {results.Count} samples to {outDir}");
        Console.WriteLine($"Summary: {Path.Combine(outDir, "summary.csv")}");
        if (blindPairs > 0) Console.WriteLine($"Blind review: {Path.Combine(outDir, "blind_review")}");
        return 0;
    }

    private static async Task<string> TranscribeAsync(string executable, string model, string language, string audioPath, string outputDir)
    {
        var outputBase = Path.Combine(outputDir, Path.GetFileNameWithoutExtension(audioPath));
        var outputText = outputBase + ".txt";
        if (File.Exists(outputText)) File.Delete(outputText);

        var start = new ProcessStartInfo
        {
            FileName = executable,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
        };
        foreach (var argument in new[] { "-m", model, "-f", audioPath, "-l", language, "-otxt", "-of", outputBase, "-np", "-nt" })
            start.ArgumentList.Add(argument);

        using var process = Process.Start(start) ?? throw new InvalidOperationException($"Could not start whisper.cpp executable '{executable}'.");
        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        var output = await stdout;
        var error = await stderr;
        if (process.ExitCode != 0)
            throw new InvalidOperationException($"whisper.cpp failed for '{audioPath}' ({process.ExitCode}): {error}\n{output}");
        if (!File.Exists(outputText))
            throw new InvalidOperationException($"whisper.cpp produced no text file at '{outputText}'.");
        return File.ReadAllText(outputText, Encoding.UTF8).Trim();
    }

    private static void WriteSummary(string path, IReadOnlyList<SampleResult> results, IReadOnlyDictionary<string, string> texts)
    {
        using var writer = new StreamWriter(path, false, new UTF8Encoding(true));
        writer.WriteLine("language,emotion,alpha,repetition,file,samples,duration_seconds,wall_ms,cer,wer,reference_text");
        foreach (var result in results)
            writer.WriteLine(string.Join(',', new[]
            {
                Csv(result.Language), Csv(result.Emotion), Csv(result.Alpha?.ToString("0.###", CultureInfo.InvariantCulture)),
                result.Repetition.ToString(CultureInfo.InvariantCulture), Csv(result.File), result.Samples.ToString(CultureInfo.InvariantCulture),
                (result.Samples / 32000d).ToString("0.###", CultureInfo.InvariantCulture), result.Milliseconds.ToString("0.###", CultureInfo.InvariantCulture),
                result.Cer?.ToString("0.######", CultureInfo.InvariantCulture) ?? "", result.Wer?.ToString("0.######", CultureInfo.InvariantCulture) ?? "",
                Csv(texts[result.Language]),
            }));
    }

    private static void WriteTextGate(string path, IReadOnlyList<SampleResult> results)
    {
        using var writer = new StreamWriter(path, false, new UTF8Encoding(true));
        writer.WriteLine("language,emotion,alpha,baseline_cer,candidate_cer,cer_delta,baseline_wer,candidate_wer,wer_delta,text_gate");
        foreach (var languageGroup in results.Where(r => r.Repetition == 0).GroupBy(r => r.Language))
        {
            var baseline = languageGroup.First(r => r.Emotion == EmotionCatalog.Baseline);
            foreach (var candidate in languageGroup.Where(r => r.Emotion != EmotionCatalog.Baseline))
            {
                var cerDelta = candidate.Cer - baseline.Cer;
                var werDelta = candidate.Wer - baseline.Wer;
                var gate = cerDelta <= 1e-12 && werDelta <= 1e-12 ? "PASS" : "FAIL";
                writer.WriteLine(string.Join(',', new[]
                {
                    Csv(candidate.Language), Csv(candidate.Emotion), Csv(candidate.Alpha?.ToString("0.###", CultureInfo.InvariantCulture)),
                    baseline.Cer?.ToString("0.######", CultureInfo.InvariantCulture) ?? "", candidate.Cer?.ToString("0.######", CultureInfo.InvariantCulture) ?? "",
                    cerDelta?.ToString("0.######", CultureInfo.InvariantCulture) ?? "", baseline.Wer?.ToString("0.######", CultureInfo.InvariantCulture) ?? "",
                    candidate.Wer?.ToString("0.######", CultureInfo.InvariantCulture) ?? "", werDelta?.ToString("0.######", CultureInfo.InvariantCulture) ?? "", gate,
                }));
            }
        }
    }

    private static void CreateBlindReview(
        string outDir,
        IReadOnlyList<SampleResult> results,
        IReadOnlyDictionary<string, string> texts,
        int pairCount,
        int seed)
    {
        var baselines = results
            .Where(r => r.Repetition == 0 && r.Emotion == EmotionCatalog.Baseline)
            .ToDictionary(r => r.Language, StringComparer.OrdinalIgnoreCase);
        var eligibleCandidates = results
            .Where(r => r.Repetition == 0 && r.Emotion != EmotionCatalog.Baseline && File.Exists(r.File))
            .Where(candidate =>
            {
                if (!baselines.TryGetValue(candidate.Language, out var baseline)) return false;
                bool hasAsr = baseline.Cer.HasValue || baseline.Wer.HasValue || candidate.Cer.HasValue || candidate.Wer.HasValue;
                if (!hasAsr) return true;
                return baseline.Cer.HasValue && baseline.Wer.HasValue
                    && candidate.Cer.HasValue && candidate.Wer.HasValue
                    && candidate.Cer.Value <= baseline.Cer.Value
                    && candidate.Wer.Value <= baseline.Wer.Value;
            })
            .ToList();
        if (eligibleCandidates.Count == 0) return;

        var baselineByLanguage = baselines.ToDictionary(entry => entry.Key, entry => entry.Value.File, StringComparer.OrdinalIgnoreCase);
        var random = new Random(seed);
        var candidateGroups = eligibleCandidates
            .GroupBy(candidate => candidate.Language, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(group => group.Key, group => group.OrderBy(_ => random.Next()).ToList(), StringComparer.OrdinalIgnoreCase);
        var candidates = new List<SampleResult>();
        for (int round = 0; candidates.Count < pairCount; round++)
        {
            bool added = false;
            foreach (var language in candidateGroups.Keys.OrderBy(language => language, StringComparer.OrdinalIgnoreCase))
            {
                if (round >= candidateGroups[language].Count || candidates.Count >= pairCount) continue;
                candidates.Add(candidateGroups[language][round]);
                added = true;
            }
            if (!added) break;
        }
        int reviewCount = candidates.Count;

        var reviewDir = Path.Combine(outDir, "blind_review");
        Directory.CreateDirectory(reviewDir);
        using var ratings = new StreamWriter(Path.Combine(reviewDir, "ratings.csv"), false, new UTF8Encoding(true));
        using var key = new StreamWriter(Path.Combine(reviewDir, "answer_key.csv"), false, new UTF8Encoding(true));
        ratings.WriteLine("pair_id,naturalness_A_1_5,naturalness_B_1_5,emotion_clarity_A_1_5,emotion_clarity_B_1_5,voice_identity_A_1_5,voice_identity_B_1_5,pronunciation_stability_A_1_5,pronunciation_stability_B_1_5,streaming_experience_A_1_5,streaming_experience_B_1_5,preferred_a_b_tie,notes");
        key.WriteLine("pair_id,language,reference_text,emotion,alpha,baseline_side,random_seed");

        for (int index = 0; index < reviewCount; index++)
        {
            var candidate = candidates[index];
            if (!baselineByLanguage.TryGetValue(candidate.Language, out var baselineFile)) continue;
            string pairId = $"{index + 1:000}";
            string baselineSide = random.Next(2) == 0 ? "A" : "B";
            string pathA = Path.Combine(reviewDir, $"{pairId}_A.wav");
            string pathB = Path.Combine(reviewDir, $"{pairId}_B.wav");
            File.Copy(baselineSide == "A" ? baselineFile : candidate.File, pathA, true);
            File.Copy(baselineSide == "B" ? baselineFile : candidate.File, pathB, true);
            ratings.WriteLine(string.Join(',', new[] { pairId }.Concat(Enumerable.Repeat(string.Empty, 12))));
            key.WriteLine(string.Join(',', Csv(pairId), Csv(candidate.Language), Csv(texts[candidate.Language]), Csv(candidate.Emotion),
                Csv(candidate.Alpha?.ToString("0.###", CultureInfo.InvariantCulture)), baselineSide, seed.ToString(CultureInfo.InvariantCulture)));
        }
        File.WriteAllText(Path.Combine(reviewDir, "PLAYBACK_ORDER.txt"),
            "Pairs are balanced across languages when enough text-gate-passing candidates are available. Only candidates whose CER and WER do not exceed their same-language calm baseline are included. " +
            "Play pairs in numeric order, A then B, and rate each side separately for naturalness, emotion clarity, voice identity, and pronunciation stability. " +
            "After those four ratings are complete for all pairs, open answer_key.csv. For streaming-experience ratings, replay the same reference text in WebUI Stream mode twice: " +
            "once with calm/neutral and once with the listed emotion and alpha. Use baseline_side to map the hidden A/B order, then rate each side. Keep the answer key closed until the first four ratings are complete.\n", Encoding.UTF8);
    }

    private static (List<SampleResult> Results, Dictionary<string, string> Texts) ReadSummary(string path)
    {
        using var reader = new StreamReader(path, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        var headerLine = reader.ReadLine() ?? throw new InvalidDataException($"Summary file is empty: {path}");
        var headers = ParseCsvRow(headerLine);
        var indexes = headers.Select((name, index) => (name, index))
            .ToDictionary(pair => pair.name, pair => pair.index, StringComparer.OrdinalIgnoreCase);
        string[] required = ["language", "emotion", "alpha", "repetition", "file", "samples", "wall_ms", "cer", "wer", "reference_text"];
        foreach (var column in required)
            if (!indexes.ContainsKey(column)) throw new InvalidDataException($"Summary file is missing column '{column}': {path}");

        string Cell(IReadOnlyList<string> cells, string name)
            => indexes[name] < cells.Count ? cells[indexes[name]] : string.Empty;
        double? NullableDouble(string value)
            => double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var number) ? number : null;
        float? NullableFloat(string value)
            => float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var number) ? number : null;

        var results = new List<SampleResult>();
        var texts = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        while (reader.ReadLine() is { } line)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var cells = ParseCsvRow(line);
            string language = Cell(cells, "language");
            string text = Cell(cells, "reference_text");
            if (language.Length == 0 || text.Length == 0) continue;
            texts[language] = text;
            results.Add(new SampleResult(
                language,
                Cell(cells, "emotion"),
                NullableFloat(Cell(cells, "alpha")),
                Cell(cells, "file"),
                int.TryParse(Cell(cells, "samples"), NumberStyles.Integer, CultureInfo.InvariantCulture, out var samples) ? samples : 0,
                NullableDouble(Cell(cells, "wall_ms")) ?? 0d,
                int.TryParse(Cell(cells, "repetition"), NumberStyles.Integer, CultureInfo.InvariantCulture, out var repetition) ? repetition : 0,
                NullableDouble(Cell(cells, "cer")),
                NullableDouble(Cell(cells, "wer"))));
        }

        return (results, texts);
    }

    private static List<string> ParseCsvRow(string line)
    {
        var fields = new List<string>();
        var field = new StringBuilder();
        bool quoted = false;
        for (int index = 0; index < line.Length; index++)
        {
            char current = line[index];
            if (current == '"')
            {
                if (quoted && index + 1 < line.Length && line[index + 1] == '"')
                {
                    field.Append('"');
                    index++;
                }
                else
                {
                    quoted = !quoted;
                }
            }
            else if (current == ',' && !quoted)
            {
                fields.Add(field.ToString());
                field.Clear();
            }
            else
            {
                field.Append(current);
            }
        }
        fields.Add(field.ToString());
        return fields;
    }

    private static string[] ToCharacters(string text)
        => Regex.Matches(Normalize(text), @"[\p{L}\p{M}\p{N}]").Select(match => match.Value).ToArray();

    private static string[] ToWords(string text, string language)
    {
        var normalized = Normalize(text);
        if (string.Equals(language, "en", StringComparison.OrdinalIgnoreCase))
            return Regex.Matches(normalized, @"[\p{L}\p{M}\p{N}]+").Select(match => match.Value).ToArray();
        return ToCharacters(normalized);
    }

    private static string Normalize(string text) => text.Normalize(NormalizationForm.FormKC).ToLowerInvariant();

    private static double ErrorRate(IReadOnlyList<string> reference, IReadOnlyList<string> hypothesis)
    {
        if (reference.Count == 0) return hypothesis.Count == 0 ? 0d : 1d;
        var previous = Enumerable.Range(0, hypothesis.Count + 1).ToArray();
        for (int i = 1; i <= reference.Count; i++)
        {
            var current = new int[hypothesis.Count + 1];
            current[0] = i;
            for (int j = 1; j <= hypothesis.Count; j++)
            {
                int substitutionCost = reference[i - 1] == hypothesis[j - 1] ? 0 : 1;
                current[j] = Math.Min(Math.Min(current[j - 1] + 1, previous[j] + 1), previous[j - 1] + substitutionCost);
            }
            previous = current;
        }
        return previous[hypothesis.Count] / (double)reference.Count;
    }

    private static float[] ParseFloats(string value) => value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
        .Select(part => float.Parse(part, CultureInfo.InvariantCulture)).ToArray();

    private static int ParseInt(string? value, int fallback) => int.TryParse(value, out var parsed) ? parsed : fallback;

    private static bool HasArg(string[] args, string name) => args.Any(arg => string.Equals(arg, name, StringComparison.OrdinalIgnoreCase));

    private static string Csv(string? value) => $"\"{(value ?? string.Empty).Replace("\"", "\"\"")}\"";

    private static string? GetArg(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase)) return args[i + 1];
        return null;
    }
}
