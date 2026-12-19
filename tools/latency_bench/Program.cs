using System.Diagnostics;
using System.Globalization;
using SolTTS.Core.Config;
using SolTTS.Core.Core;

string resources = GetArg(args, "--resources") ?? "resources";
string outputPath = Path.GetFullPath(GetArg(args, "--out") ?? Path.Combine("artifacts", "stream_bench.csv"));
string text = GetArg(args, "--text") ?? "今天天气真好。我们一起去公园散步吧。晚上吃点什么好呢？明天也一起出去走走吧。";
int repeats = int.TryParse(GetArg(args, "--n"), out var parsedRepeats) ? parsedRepeats : 10;
int seed = int.TryParse(GetArg(args, "--seed"), out var parsedSeed) ? parsedSeed : Environment.TickCount;

var config = TTSConfig.Load();
config.ResourcesDir = Path.GetFullPath(resources);
config.PoolCapacity = 1;
int baselineChunk = config.StreamingChunkSize;
float baselineFactor = config.VocoderRetriggerFactor;
var chunkSizes = ParseInts(GetArg(args, "--chunk-sizes") ?? "12,16,22,32");
var factors = ParseFloats(GetArg(args, "--vfs") ?? "1.5,2,3,4");
var combinations = (from chunk in chunkSizes from factor in factors select (Chunk: chunk, Factor: factor)).ToList();
if (!combinations.Any(c => c.Chunk == baselineChunk && Math.Abs(c.Factor - baselineFactor) < 1e-6f))
    combinations.Insert(0, (baselineChunk, baselineFactor));
if (repeats < 1) throw new ArgumentOutOfRangeException(nameof(args), "--n must be at least 1.");
if (chunkSizes.Any(size => size <= 0) || factors.Any(value => value < 1.2f || value > 4f))
    throw new ArgumentOutOfRangeException(nameof(args), "Chunk sizes must be positive; retrigger factors must be within 1.2..4.0.");

Console.WriteLine($"[stream] baseline chunk={baselineChunk} factor={baselineFactor:0.##}");
Console.WriteLine($"[stream] grid chunk={string.Join(',', chunkSizes)} factor={string.Join(',', factors.Select(f => f.ToString("0.##", CultureInfo.InvariantCulture)))} repeats={repeats}");
Console.WriteLine($"[stream] playback pre-buffer is client-side; use the WebUI Stream mode to compare that setting and the displayed playback-gap count.");

using var sdk = new SolTtsSdk(config);
await sdk.InitializeAsync();
await foreach (var _ in sdk.PredictStreamAsync(text, new TtsOptions
{
    StreamingChunkSize = baselineChunk,
    VocoderRetriggerFactor = baselineFactor,
}, config.DefaultAvatarId, null)) { }

var random = new Random(seed);
var rows = new List<RunResult>();
for (int repetition = 1; repetition <= repeats; repetition++)
{
    var order = combinations.OrderBy(_ => random.Next()).ToList();
    foreach (var combination in order)
    {
        var watch = Stopwatch.StartNew();
        var gaps = new List<double>();
        double firstChunkMs = double.NaN;
        double lastArrivalMs = 0d;
        long samples = 0;
        int chunks = 0;
        await foreach (var chunk in sdk.PredictStreamAsync(text, new TtsOptions
        {
            StreamingChunkSize = combination.Chunk,
            VocoderRetriggerFactor = combination.Factor,
        }, config.DefaultAvatarId, null))
        {
            double arrival = watch.Elapsed.TotalMilliseconds;
            if (chunks == 0) firstChunkMs = arrival;
            else gaps.Add(arrival - lastArrivalMs);
            lastArrivalMs = arrival;
            chunks++;
            samples += chunk.Length;
        }
        watch.Stop();

        double duration = samples / (double)sdk.SamplingRate;
        double rtf = duration > 0 ? watch.Elapsed.TotalSeconds / duration : double.PositiveInfinity;
        rows.Add(new RunResult(
            combination.Chunk,
            combination.Factor,
            repetition,
            firstChunkMs,
            Percentile(gaps, 0.50),
            Percentile(gaps, 0.95),
            watch.Elapsed.TotalMilliseconds,
            duration,
            rtf,
            chunks,
            samples));

        Console.WriteLine($"[run] chunk={combination.Chunk,3} vf={combination.Factor,4:0.##} rep={repetition,2} " +
            $"first={rows[^1].FirstChunkMs,7:0.0}ms gap95={rows[^1].GapP95Ms,7:0.0}ms " +
            $"rtf={rtf,5:0.000} realtime={1d / rtf,5:0.00}x chunks={chunks}");
    }
}

Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);
using (var writer = new StreamWriter(outputPath, false, new System.Text.UTF8Encoding(true)))
{
    writer.WriteLine("chunk_size,vocoder_retrigger_factor,repetition,first_chunk_ms,gap_p50_ms,gap_p95_ms,total_ms,audio_seconds,rtf,realtime_rate,chunks,samples");
    foreach (var row in rows)
        writer.WriteLine(string.Join(',', new[]
        {
            row.Chunk.ToString(CultureInfo.InvariantCulture), row.Factor.ToString("0.###", CultureInfo.InvariantCulture),
            row.Repetition.ToString(CultureInfo.InvariantCulture), Format(row.FirstChunkMs), Format(row.GapP50Ms), Format(row.GapP95Ms),
            Format(row.TotalMs), Format(row.AudioSeconds), Format(row.Rtf), Format(1d / row.Rtf),
            row.Chunks.ToString(CultureInfo.InvariantCulture), row.Samples.ToString(CultureInfo.InvariantCulture),
        }));
}

Console.WriteLine("[summary] chunk vf n first_p50_ms first_p95_ms gap_p95_ms rtf_p50 realtime_p50 chunks_p50");
foreach (var group in rows.GroupBy(row => (row.Chunk, row.Factor)).OrderBy(group => group.Key.Chunk).ThenBy(group => group.Key.Factor))
{
    var values = group.ToArray();
    Console.WriteLine($"[summary] {group.Key.Chunk,5} {group.Key.Factor,4:0.##} {values.Length,2} " +
        $"{Percentile(values.Select(row => row.FirstChunkMs), .50),11:0.0} {Percentile(values.Select(row => row.FirstChunkMs), .95),11:0.0} " +
        $"{Percentile(values.Select(row => row.GapP95Ms), .95),11:0.0} {Percentile(values.Select(row => row.Rtf), .50),8:0.000} " +
        $"{Percentile(values.Select(row => 1d / row.Rtf), .50),13:0.00} {Percentile(values.Select(row => (double)row.Chunks), .50),10:0.0}");
}
Console.WriteLine($"[stream] wrote {outputPath}");

static string? GetArg(string[] args, string name)
{
    for (int i = 0; i < args.Length - 1; i++)
        if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase)) return args[i + 1];
    return null;
}

static int[] ParseInts(string values) => values.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
    .Select(value => int.Parse(value, CultureInfo.InvariantCulture)).ToArray();

static float[] ParseFloats(string values) => values.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
    .Select(value => float.Parse(value, CultureInfo.InvariantCulture)).ToArray();

static double Percentile(IEnumerable<double> values, double percentile)
{
    var sorted = values.Where(double.IsFinite).OrderBy(value => value).ToArray();
    if (sorted.Length == 0) return double.NaN;
    double position = Math.Clamp(percentile, 0d, 1d) * (sorted.Length - 1);
    int lower = (int)Math.Floor(position);
    int upper = (int)Math.Ceiling(position);
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

static string Format(double value) => value.ToString("0.######", CultureInfo.InvariantCulture);

sealed record RunResult(int Chunk, float Factor, int Repetition, double FirstChunkMs, double GapP50Ms,
    double GapP95Ms, double TotalMs, double AudioSeconds, double Rtf, int Chunks, long Samples);
