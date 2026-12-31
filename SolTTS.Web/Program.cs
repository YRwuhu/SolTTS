using SolTTS.Core.Config;
using SolTTS.Core.Core;
using SolTTS.Web;
using SolTTS.Web.Middleware;
using SolTTS.Web.Services;
using Scalar.AspNetCore;

var builder = WebApplication.CreateBuilder(args);

// Parse config path from args
string? configPath = null;
for (int i = 0; i < args.Length; i++)
{
    string arg = args[i];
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

        switch (flag.ToLowerInvariant())
        {
            case "-c":
            case "--config":
                if (value == null)
                {
                    if (i + 1 < args.Length && !args[i + 1].StartsWith("-")) value = args[++i];
                    else
                    {
                        Console.Error.WriteLine("Error: Missing value for config flag.");
                        Environment.ExitCode = 2;
                        return;
                    }
                }
                configPath = value;
                break;
            // Other arguments may be ASP.NET Core options (e.g. --urls, --environment).
        }
    }
}

TTSConfig config;
try
{
    config = configPath != null ? TTSConfig.LoadOrCreate(configPath) : TTSConfig.Load();
    config.ValidateOrThrow();
}
catch (Exception ex)
{
    Console.Error.WriteLine($"[SolTTS.Web] Failed to load configuration: {ex.Message}");
    Environment.ExitCode = 1;
    return;
}

Console.WriteLine($"[SolTTS.Web] Loading config from: {TTSConfig.LoadedPath}");

// Add services to the container.
builder.Services.AddControllers()
    .AddJsonOptions(options =>
    {
        options.JsonSerializerOptions.PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.CamelCase;
        options.JsonSerializerOptions.WriteIndented = false;
    });

builder.Services.AddSingleton<SolTtsSdk>(_ => new SolTtsSdk(config));
builder.Services.AddSingleton<ApiKeyService>();
builder.Services.AddSingleton<StreamSessionManager>(sp => new StreamSessionManager(sp.GetRequiredService<SolTtsSdk>()));
builder.Services.AddSingleton<ConverterJobManager>();
builder.Services.AddSingleton<FfmpegService>();
builder.Services.AddSingleton<ShutdownState>();
builder.Services.AddHostedService<TtsWarmupService>();
builder.Services.AddHostedService<StreamBackgroundService>();
// Registered last so its StopAsync runs first during shutdown.
builder.Services.AddHostedService<GracefulShutdownService>();

builder.Services.AddOpenApi();

var app = builder.Build();

// Pipeline: exception mapping outermost, then security headers, auth/shutdown guard, static files and APIs.
app.UseMiddleware<TtsExceptionMiddleware>();
app.UseMiddleware<SecurityHeadersMiddleware>();
app.UseMiddleware<ApiKeyMiddleware>();
app.UseDefaultFiles();
app.UseStaticFiles();

app.MapOpenApi();
app.MapScalarApiReference();
app.MapControllers();

app.Lifetime.ApplicationStarted.Register(() =>
{
    var addresses = app.Urls.Count > 0 ? string.Join(", ", app.Urls) : "http://localhost:5000";
    Console.WriteLine();
    Console.WriteLine($"  SolTTS v{typeof(Program).Assembly.GetName().Version?.ToString(3) ?? "1.5.1"} is ready");
    Console.WriteLine($"  WebUI:    {addresses}/");
    Console.WriteLine($"  API docs: {addresses}/scalar");
    Console.WriteLine("  Press Ctrl+C to stop.");
    Console.WriteLine();
});

app.Run();
