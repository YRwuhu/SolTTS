using System;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using Xunit;

namespace SolTTS.CLI.Tests
{
    public sealed class CliArgumentTests
    {
        [Fact]
        public async Task HelpReturnsZero()
        {
            int code = await SolTTS.CLI.Program.Main(new[] { "--help" });
            Assert.Equal(0, code);
        }

        [Fact]
        public async Task UnknownFlagReturnsUsageError()
        {
            int code = await SolTTS.CLI.Program.Main(new[] { "--definitely-unknown" });
            Assert.Equal(2, code);
        }

        [Fact]
        public async Task InvalidNumericOptionReturnsUsageError()
        {
            Assert.Equal(2, await SolTTS.CLI.Program.Main(new[] { "--speed", "9" }));
            Assert.Equal(2, await SolTTS.CLI.Program.Main(new[] { "--top-k", "0" }));
            Assert.Equal(2, await SolTTS.CLI.Program.Main(new[] { "--temperature", "abc" }));
        }

        [Fact]
        public async Task MissingOptionValueReturnsUsageError()
        {
            Assert.Equal(2, await SolTTS.CLI.Program.Main(new[] { "--speed" }));
            Assert.Equal(2, await SolTTS.CLI.Program.Main(new[] { "--output" }));
        }

        [Fact]
        public async Task MissingConfigPathWithInvalidResourcesReturnsRuntimeError()
        {
            string dir = Path.Combine(Path.GetTempPath(), "soltts-cli-test-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(dir);
            try
            {
                string cfg = Path.Combine(dir, "config.yaml");
                File.WriteAllText(cfg, $"ResourcesDir: \"{Path.Combine(dir, "missing-resources")}\"\nSamplingRate: 32000\n", Encoding.UTF8);
                int code = await SolTTS.CLI.Program.Main(new[] { "--config", cfg, "--json", "hello" });
                Assert.Equal(1, code);
            }
            finally
            {
                Directory.Delete(dir, true);
            }
        }
    }
}
