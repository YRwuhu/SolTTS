using SolTTS.Core.Config;
using SolTTS.Core.Core;
using SolTTS.Web.Models;

namespace SolTTS.Web.Services
{
    /// <summary>
    /// Shared request validation for TTS endpoints. All validation failures throw
    /// <see cref="TtsValidationException"/> (mapped to HTTP 400 before any response headers are sent).
    /// </summary>
    public static class TtsRequestValidator
    {
        public const int MaxTextLength = 20000;
        public const int MaxStreamingChunkSize = 400;
        public const int MaxTopK = 200;
        public const float MinSpeed = 0.5f;
        public const float MaxSpeed = 2.0f;
        public const float MaxNoiseScale = 1.5f;
        public const float MaxTemperature = 3.0f;
        public const float MaxEmotionAlpha = 1.5f;

        public readonly record struct EmotionValidation(string? EmotionId);

        public static void ValidateText(string? text, string paramName = "text")
        {
            if (string.IsNullOrWhiteSpace(text))
                throw new TtsValidationException($"{paramName} cannot be empty.");
            if (text.Length > MaxTextLength)
                throw new TtsValidationException($"{paramName} exceeds the maximum length of {MaxTextLength} characters.");
        }

        public static void ValidateLanguageList(List<string>? languages)
        {
            if (languages == null) return;
            if (languages.Count > 2)
                throw new TtsValidationException("languages may contain at most 2 entries.");
            foreach (var raw in languages)
            {
                var l = (raw ?? string.Empty).Trim().ToLowerInvariant();
                if (l != "zh" && l != "en" && l != "ja")
                    throw new TtsValidationException($"Unsupported language '{raw}'. Allowed: zh, en, ja.");
            }
        }

        public static void ValidateNumeric(
            float? speed, float? noiseScale, float? temperature, int? topK,
            int? streamingChunkSize, int? g2pPriorityMode, float? emotionAlpha,
            int? sentencePauseMs = null, int? boundaryFadeMs = null)
        {
            if (speed.HasValue)
            {
                float s = speed.Value;
                if (!float.IsFinite(s) || s < MinSpeed || s > MaxSpeed)
                    throw new TtsValidationException($"speed must be between {MinSpeed} and {MaxSpeed}.");
            }
            if (noiseScale.HasValue)
            {
                float n = noiseScale.Value;
                if (!float.IsFinite(n) || n < 0f || n > MaxNoiseScale)
                    throw new TtsValidationException($"noiseScale must be between 0 and {MaxNoiseScale}.");
            }
            if (temperature.HasValue)
            {
                float t = temperature.Value;
                if (!float.IsFinite(t) || t <= 0f || t > MaxTemperature)
                    throw new TtsValidationException($"temperature must be in (0, {MaxTemperature}].");
            }
            if (topK.HasValue && (topK.Value < 1 || topK.Value > MaxTopK))
                throw new TtsValidationException($"topK must be between 1 and {MaxTopK}.");
            if (streamingChunkSize.HasValue && (streamingChunkSize.Value < 1 || streamingChunkSize.Value > MaxStreamingChunkSize))
                throw new TtsValidationException($"streamingChunkSize must be between 1 and {MaxStreamingChunkSize}.");
            if (g2pPriorityMode.HasValue && (g2pPriorityMode.Value < 0 || g2pPriorityMode.Value > 2))
                throw new TtsValidationException("g2pPriorityMode must be 0, 1 or 2.");
            if (sentencePauseMs.HasValue && (sentencePauseMs.Value < 0 || sentencePauseMs.Value > 5000))
                throw new TtsValidationException("sentencePauseMs must be between 0 and 5000.");
            if (boundaryFadeMs.HasValue && (boundaryFadeMs.Value < 0 || boundaryFadeMs.Value > 200))
                throw new TtsValidationException("boundaryFadeMs must be between 0 and 200.");
            ValidateAlpha(emotionAlpha);
        }

        public static void ValidateIds(TTSConfig config, string? avatarId, string? referenceId)
        {
            if (!string.IsNullOrWhiteSpace(avatarId))
            {
                if (!ResourcePathSecurity.IsValidResourceId(avatarId))
                    throw new TtsValidationException("avatarId contains invalid characters.");
                var avatar = config.Avatars.Find(a => a.Id == avatarId);
                if (avatar == null)
                    throw new TtsValidationException($"Unknown avatarId '{avatarId}'.");

                if (!string.IsNullOrWhiteSpace(referenceId))
                {
                    if (!ResourcePathSecurity.IsValidResourceId(referenceId))
                        throw new TtsValidationException("referenceId contains invalid characters.");
                    if (!avatar.References.Any(r => r.Id == referenceId))
                        throw new TtsValidationException($"Unknown referenceId '{referenceId}' for avatar '{avatarId}'.");
                }
            }
            else if (!string.IsNullOrWhiteSpace(referenceId))
            {
                if (!ResourcePathSecurity.IsValidResourceId(referenceId))
                    throw new TtsValidationException("referenceId contains invalid characters.");
                var avatar = config.Avatars.Find(a => a.Id == config.DefaultAvatarId) ?? config.Avatars.FirstOrDefault();
                if (avatar != null && !avatar.References.Any(r => r.Id == referenceId))
                    throw new TtsValidationException($"Unknown referenceId '{referenceId}'.");
            }
        }

        /// <summary>
        /// Validate a TtsRequest end-to-end and return the effective TtsOptions.
        /// </summary>
        public static TtsOptions ValidateAndBuildOptions(TtsRequest request, SolTtsSdk sdk)
        {
            if (request == null) throw new TtsValidationException("Request body is required.");
            ValidateText(request.Text);
            var config = sdk.Config;
            ValidateIds(config, request.AvatarId, request.ReferenceId);
            ValidateLanguageList(request.Languages);
            ValidateNumeric(request.Speed, request.NoiseScale, request.Temperature, request.TopK,
                request.StreamingChunkSize, request.G2PPriorityMode, request.EmotionAlpha,
                request.SentencePauseMs, request.BoundaryFadeMs);

            var emotion = ValidateEmotion(config, sdk.GetEmotionCatalog(), request.EmotionId, request.EmotionAlpha);
            request.EmotionId = emotion.EmotionId;

            return new TtsOptions
            {
                Speed = request.Speed ?? config.Speed,
                NoiseScale = request.NoiseScale ?? config.NoiseScale,
                Temperature = request.Temperature ?? config.Temperature,
                TopK = request.TopK ?? config.TopK,
                StreamingChunkSize = request.StreamingChunkSize ?? config.StreamingChunkSize,
                VocoderRetriggerFactor = config.VocoderRetriggerFactor,
                G2PPriorityMode = request.G2PPriorityMode,
                Languages = request.Languages,
                EmotionId = request.EmotionId,
                EmotionAlpha = request.EmotionAlpha,
                SentencePauseMs = request.SentencePauseMs,
                BoundaryFadeMs = request.BoundaryFadeMs
            };
        }

        public static EmotionValidation ValidateEmotion(
            TTSConfig config,
            IReadOnlyList<EmotionInfo>? catalog,
            string? emotionId,
            float? emotionAlpha)
        {
            ValidateAlpha(emotionAlpha);

            if (string.IsNullOrWhiteSpace(emotionId))
                return new EmotionValidation(null);

            if (!EmotionCatalog.TryParseBlend(emotionId, out var components, out var canonicalExpr, out var parseErr))
            {
                throw new TtsValidationException(
                    $"{parseErr ?? $"Unknown emotion '{emotionId}'"}. Supported ids: " +
                    string.Join(", ", EmotionCatalog.All.Select(e => $"{e.Id}({e.ZhName})")));
            }

            if (components.Count == 0)
                return new EmotionValidation(null);

            if (catalog == null)
                throw new TtsValidationException(
                    "Emotion control is not available. Enable UseEmotionControl and load the configured emotion vectors.");

            if (!config.UseEmotionControl)
                throw new TtsValidationException(
                    "Emotion control is disabled (UseEmotionControl=false); enable it or omit emotionId.");

            foreach (var (compId, _) in components)
            {
                var info = catalog.FirstOrDefault(e =>
                    string.Equals(e.Id, compId, StringComparison.OrdinalIgnoreCase));

                if (info == null || info.Readiness == EmotionReadiness.Unavailable)
                {
                    var reason = info?.Reason;
                    throw new TtsValidationException(
                        $"Emotion '{compId}' ({info?.ZhName}) is not usable: " +
                        (string.IsNullOrEmpty(reason) ? "no direction vector is loaded" : reason));
                }
            }

            return new EmotionValidation(canonicalExpr);
        }

        public static void ValidateAlpha(float? emotionAlpha)
        {
            if (!emotionAlpha.HasValue) return;
            var a = emotionAlpha.Value;
            if (!float.IsFinite(a))
                throw new TtsValidationException("emotionAlpha must be a finite number");
            if (a < 0f)
                throw new TtsValidationException("emotionAlpha must be >= 0");
            if (a > MaxEmotionAlpha)
                throw new TtsValidationException($"emotionAlpha must be <= {MaxEmotionAlpha}");
        }
    }
}
