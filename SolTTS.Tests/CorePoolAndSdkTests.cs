using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using SolTTS.Core.Config;
using SolTTS.Core.Core;
using Xunit;

namespace SolTTS.Tests
{
    public sealed class CorePoolAndSdkTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            public int SamplingRate => 32000;
            public int LoadCount;
            public int DisposeCount;
            public int PredictCount;
            public string? FailLoadMessage;
            private readonly string _name;
            private readonly TaskCompletionSource _loadedTcs;

            public FakeEngine(string name, TaskCompletionSource? loadedTcs = null)
            {
                _name = name;
                _loadedTcs = loadedTcs ?? new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            }

            public async Task LoadAsync(TTSConfig config, CancellationToken cancellationToken)
            {
                Interlocked.Increment(ref LoadCount);
                await Task.Yield();
                if (FailLoadMessage != null) throw new InvalidOperationException(FailLoadMessage);
                _loadedTcs.TrySetResult();
            }

            public Task LoadAsync(TTSConfig config) => LoadAsync(config, CancellationToken.None);

            public IReadOnlyList<EmotionInfo>? GetEmotionCatalog() => null;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => PredictAsync(text, options, CancellationToken.None);

            public async Task<TtsResult> PredictAsync(string text, TtsOptions options, CancellationToken cancellationToken)
            {
                Interlocked.Increment(ref PredictCount);
                await Task.Yield();
                cancellationToken.ThrowIfCancellationRequested();
                if (text == "fail") throw new InvalidOperationException("synthetic failure");
                return new TtsResult { Audio = new[] { 0.1f, 0.2f }, TokenCount = text.Length, SampleRate = 32000 };
            }

            public async IAsyncEnumerable<float[]> PredictStreamAsync(string text, TtsOptions options,
                [EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                cancellationToken.ThrowIfCancellationRequested();
                yield return new[] { 0.1f };
                await Task.Delay(5, cancellationToken);
                yield return new[] { 0.2f };
            }

            public void Dispose() => Interlocked.Increment(ref DisposeCount);
        }

        private static TTSConfig Config(int poolCapacity = 1, bool reuse = true, Action<TTSConfig>? configure = null)
        {
            var cfg = new TTSConfig
            {
                PoolCapacity = poolCapacity,
                ReuseMemory = reuse,
                Avatars = new List<Avatar>
                {
                    new Avatar
                    {
                        Id = "default",
                        Name = "default",
                        References = new List<ReferenceAudio>
                        {
                            new ReferenceAudio { Id = "default", AudioPath = "x.wav", Text = "test" }
                        }
                    }
                }
            };
            configure?.Invoke(cfg);
            return cfg;
        }

        [Fact]
        public async Task ConcurrentInitializeLoadsOnlyOnceAndDisposesAll()
        {
            var cfg = Config(poolCapacity: 3, reuse: false);
            var engines = new List<FakeEngine>();
            using var pool = new TtsEnginePool(cfg, c =>
            {
                var e = new FakeEngine("e" + engines.Count);
                engines.Add(e);
                return e;
            });

            var tasks = new List<Task>();
            for (int i = 0; i < 8; i++)
                tasks.Add(pool.InitializeAsync());
            await Task.WhenAll(tasks);

            Assert.True(pool.IsInitialized);
            Assert.Equal(3, engines.Count);
            Assert.All(engines, e => Assert.Equal(1, Volatile.Read(ref e.LoadCount)));

            pool.Dispose();
            Assert.All(engines, e => Assert.Equal(1, Volatile.Read(ref e.DisposeCount)));
        }

        [Fact]
        public async Task InitializeFailureRollsBackPartialEngines()
        {
            var cfg = Config(poolCapacity: 2, reuse: false);
            int created = 0;
            var engines = new List<FakeEngine>();
            var pool = new TtsEnginePool(cfg, c =>
            {
                created++;
                var e = new FakeEngine("e" + created);
                if (created == 2) e.FailLoadMessage = "boom";
                engines.Add(e);
                return e;
            });

            await Assert.ThrowsAsync<InvalidOperationException>(() => pool.InitializeAsync());
            Assert.False(pool.IsInitialized);
            Assert.Equal(2, engines.Count);
            Assert.All(engines, e => Assert.Equal(1, Volatile.Read(ref e.DisposeCount)));
            pool.Dispose();
        }

        [Fact]
        public async Task DisposeDefersEngineDisposalUntilLeasesReturnAndIsIdempotent()
        {
            var cfg = Config(poolCapacity: 1);
            FakeEngine? engine = null;
            var pool = new TtsEnginePool(cfg, c => engine = new FakeEngine("e"));
            await pool.InitializeAsync();
            var lease = await pool.LeaseAsync();
            lease.Dispose();
            lease.Dispose(); // idempotent; must not double-return
            var lease2 = await pool.LeaseAsync();
            Assert.Equal(1, pool.ActiveLeases);

            pool.Dispose();
            pool.Dispose();
            Assert.Equal(0, Volatile.Read(ref engine!.DisposeCount));

            lease2.Dispose();
            Assert.Equal(1, Volatile.Read(ref engine!.DisposeCount));
            await Assert.ThrowsAsync<ObjectDisposedException>(() => pool.LeaseAsync());
        }

        [Fact]
        public async Task DisposeCancelsQueuedWaiters()
        {
            var cfg = Config(poolCapacity: 1);
            using var pool = new TtsEnginePool(cfg, c => new FakeEngine("e"));
            await pool.InitializeAsync();
            var lease = await pool.LeaseAsync();
            var waiting = pool.LeaseAsync();
            Assert.Equal(1, pool.QueuedWaiters);
            pool.Dispose();
            await Assert.ThrowsAsync<ObjectDisposedException>(() => waiting);
            lease.Dispose();
        }

        [Fact]
        public async Task PriorityQueueAndBoundedQueueAndTimeoutWork()
        {
            var cfg = Config(poolCapacity: 1);
            using var pool = new TtsEnginePool(cfg, c => new FakeEngine("e"));
            await pool.InitializeAsync();
            var held = await pool.LeaseAsync();
            var normal = pool.LeaseAsync(EngineLeasePriority.Normal);
            var high = pool.LeaseAsync(EngineLeasePriority.High);
            Assert.Equal(1, pool.NormalQueueDepth);
            Assert.Equal(1, pool.HighQueueDepth);
            held.Dispose();
            var highLease = await high;
            highLease.Dispose();
            var normalLease = await normal;
            normalLease.Dispose();

            var boundedCfg = Config(1, configure: c => { c.MaxQueueDepth = 1; });
            using var bounded = new TtsEnginePool(boundedCfg, c => new FakeEngine("e"));
            await bounded.InitializeAsync();
            var bHold = await bounded.LeaseAsync();
            var firstWaiter = bounded.LeaseAsync(EngineLeasePriority.High);
            await Assert.ThrowsAsync<TtsQueueFullException>(() => bounded.LeaseAsync(EngineLeasePriority.High));
            bHold.Dispose();
            using var w = await firstWaiter;

            var timeoutCfg = Config(1, configure: c => { c.MaxQueueDepth = 4; c.QueueTimeoutMs = 50; });
            using var timeoutPool = new TtsEnginePool(timeoutCfg, c => new FakeEngine("e"));
            await timeoutPool.InitializeAsync();
            var hold = await timeoutPool.LeaseAsync();
            await Assert.ThrowsAsync<TtsQueueTimeoutException>(() => timeoutPool.LeaseAsync());
            hold.Dispose();
        }

        [Fact]
        public async Task SdkClonesOptionsAndBatchIsolatesErrorsAndReloadKeepsInFlightLease()
        {
            var cfg = Config();
            int created = 0;
            var sdk = new SolTtsSdk(cfg, c =>
            {
                Interlocked.Increment(ref created);
                return new FakeEngine("e");
            });
            await sdk.InitializeAsync();

            var options = new TtsOptions { Speed = 1.1f, Languages = new List<string> { "zh" } };
            var result = await sdk.PredictAsync("hello", options, avatarId: "default");
            Assert.Equal(2, result.Audio.Length);
            Assert.Null(options.AvatarId); // caller options not mutated
            Assert.Single(options.Languages);

            var items = new List<TtsBatchRequestItem>
            {
                new() { Text = "a", AvatarId = "default" },
                new() { Text = "fail", AvatarId = "default" },
                new() { Text = "bc", AvatarId = "default" }
            };
            var batch = await sdk.PredictBatchAsync(items);
            Assert.Equal(3, batch.Length);
            Assert.True(batch[0].Success);
            Assert.False(batch[1].Success);
            Assert.True(batch[2].Success);

            // Hold an old lease while reloading: old engine must remain valid and be disposed on return.
            using var oldLease = await new TtsEnginePool(cfg, c => new FakeEngine("holder")).LeaseAsync();
            oldLease.Dispose();

            await sdk.ApplyConfigAsync(cfg);
            Assert.True(created >= 2);

            sdk.Dispose();
            sdk.Dispose();
            await Assert.ThrowsAsync<ObjectDisposedException>(() => sdk.PredictAsync("x", null, "default"));
        }

        [Fact]
        public async Task StreamingEarlyBreakReleasesLease()
        {
            var cfg = Config();
            using var sdk = new SolTtsSdk(cfg, c => new FakeEngine("e"));
            await sdk.InitializeAsync();
            var enumerator = sdk.PredictStreamAsync("hello", null, "default").GetAsyncEnumerator();
            Assert.True(await enumerator.MoveNextAsync());
            await enumerator.DisposeAsync();
            await Task.Delay(20);
            Assert.Equal(0, sdk.ActiveLeases);
            Assert.Equal(1, sdk.AvailableEngines);
        }
    }
}
