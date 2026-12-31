namespace SolTTS.Web.Models
{
    public class TtsRequest
    {
        /// <summary>Text to synthesize (max 20000 characters).</summary>
        public string Text { get; set; } = "";

        /// <summary>Voice ID. Uses the default voice if not specified.</summary>
        public string? AvatarId { get; set; }

        /// <summary>Reference audio ID. Uses the voice's default reference audio if not specified.</summary>
        public string? ReferenceId { get; set; }

        /// <summary>Emotion ID (optional, e.g. "happy"/"angry"/"sad"; "calm"/"neutral" = no injection).</summary>
        public string? EmotionId { get; set; }

        /// <summary>Emotion intensity α (0~1.5). Uses EmotionAlpha from config/config when not specified.</summary>
        public float? EmotionAlpha { get; set; }

        /// <summary>Speech rate (0.5 - 2.0).</summary>
        public float? Speed { get; set; }

        /// <summary>Noise scale (0 - 1.5).</summary>
        public float? NoiseScale { get; set; }

        /// <summary>Sampling temperature (0 - 3).</summary>
        public float? Temperature { get; set; }

        /// <summary>Top-K sampling (1 - 200).</summary>
        public int? TopK { get; set; }

        /// <summary>Streaming chunk size (1 - 400).</summary>
        public int? StreamingChunkSize { get; set; }

        /// <summary>G2P priority mode: 0 - dictionary first, 1 - dictionary only, 2 - model first.</summary>
        public int? G2PPriorityMode { get; set; }

        /// <summary>Sentence boundary silence in milliseconds (0 - 5000).</summary>
        public int? SentencePauseMs { get; set; }

        /// <summary>Boundary fade window in milliseconds (0 - 200).</summary>
        public int? BoundaryFadeMs { get; set; }

        /// <summary>List of allowed languages (zh/en/ja, at most 2).</summary>
        [System.Text.Json.Serialization.JsonPropertyName("languages")]
        public List<string>? Languages { get; set; }
    }
}
