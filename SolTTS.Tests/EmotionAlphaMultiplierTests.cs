using System.Text.Json;
using SolTTS.Core.Config;
using SolTTS.Core.Core;

namespace SolTTS.Tests;

public sealed class EmotionAlphaMultiplierTests
{
    [Fact]
    public void ManifestMultipliersApplyPerLabelAndBlendByRequestedWeights()
    {
        var directory = CreateTempDirectory();
        try
        {
            WriteVector(directory, "tau_happy.f32");
            WriteVector(directory, "tau_shy.f32");
            File.WriteAllText(Path.Combine(directory, "manifest.json"), JsonSerializer.Serialize(new
            {
                dim = EmotionDirectionController.ExpectedDim,
                emotions = new Dictionary<string, object>
                {
                    ["happy"] = new { file = "tau_happy.f32", default_alpha_multiplier = 1.2f },
                    ["shy"] = new { file = "tau_shy.f32", default_alpha_multiplier = 0.9f },
                }
            }));

            var controller = new EmotionDirectionController(directory);

            Assert.Equal(1.2f, controller.GetDefaultAlphaMultiplier("happy"), 3);
            Assert.Equal(0.9f, controller.GetDefaultAlphaMultiplier("害羞"), 3);
            Assert.Equal(1.125f, controller.GetDefaultAlphaMultiplier("happy:3,shy:1"), 3);
            Assert.Equal(1f, controller.GetDefaultAlphaMultiplier("calm"), 3);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Theory]
    [InlineData(".yaml")]
    [InlineData(".json")]
    public void LegacyV2FieldsAreIgnoredAndRemovedOnSave(string extension)
    {
        var directory = CreateTempDirectory();
        try
        {
            var inputPath = Path.Combine(directory, "legacy" + extension);
            var outputPath = Path.Combine(directory, "saved" + extension);
            var content = extension == ".yaml"
                ? "UseEngineV2: true\nAvatars:\n- Id: atri\n  UseEngineV2: true\n  References: []\n"
                : "{\"UseEngineV2\":true,\"Avatars\":[{\"Id\":\"atri\",\"UseEngineV2\":true,\"References\":[]}]}";
            File.WriteAllText(inputPath, content);

            var config = TTSConfig.Load(inputPath);
            config.Save(outputPath);

            Assert.Contains(config.Avatars, avatar => avatar.Id == "atri");
            Assert.DoesNotContain("UseEngineV2", File.ReadAllText(outputPath), StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static string CreateTempDirectory()
    {
        var path = Path.Combine(Path.GetTempPath(), "soltts-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void WriteVector(string directory, string fileName)
    {
        var vector = new float[EmotionDirectionController.ExpectedDim];
        vector[0] = 1f;
        var bytes = new byte[vector.Length * sizeof(float)];
        Buffer.BlockCopy(vector, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(Path.Combine(directory, fileName), bytes);
    }
}
