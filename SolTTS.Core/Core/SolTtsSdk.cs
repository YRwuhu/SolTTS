using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using SolTTS.Core.Config;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// SolTTS.Core SDK core class providing the high-level API.
    /// </summary>
    public class SolTtsSdk : IDisposable
    {
        private TtsEnginePool? _pool;
        private TTSConfig _config;
        private readonly Func<TTSConfig, ITtsEngine>? _engineFactory;
        private readonly object _lock = new();
        private readonly SemaphoreSlim _reloadLock = new(1, 1);
        private bool _disposed;

        /// <summary>Raised after a successful configuration reload/apply.</summary>
        public event Action<TTSConfig>? ConfigChanged;

        /// <summary>Get the sample rate.</summary>
        public int SamplingRate
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _pool!.SamplingRate;
                }
            }
        }

        /// <summary>Get the currently active configuration.</summary>
        public TTSConfig Config
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _config;
                }
            }
        }

        /// <summary>Get all available voices.</summary>
        public IReadOnlyList<Avatar> Avatars
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _config.Avatars;
                }
            }
        }

        /// <summary>Whether the engine pool has been initialized.</summary>
        public bool IsInitialized
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _pool!.IsInitialized;
                }
            }
        }

        /// <summary>Whether this SDK instance has been disposed.</summary>
        public bool IsDisposed => _disposed;

        /// <summary>Current pool capacity.</summary>
        public int PoolCapacity
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _pool!.Capacity;
                }
            }
        }

        /// <summary>Number of active engine leases.</summary>
        public int ActiveLeases
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _pool!.ActiveLeases;
                }
            }
        }

        /// <summary>Number of idle engines in the pool.</summary>
        public int AvailableEngines
        {
            get
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    return _pool!.Available;
                }
            }
        }

        /// <summary>Current pool status snapshot.</summary>
        public TtsPoolStatus GetPoolStatus()
        {
            lock (_lock)
            {
                ThrowIfDisposed();
                return _pool!.GetStatus();
            }
        }

        /// <summary>Active execution device description (V1 always reports ONNX Runtime).</summary>
        public string ActiveDevice => "ONNX Runtime";

        /// <summary>V1 engine does not use a Vulkan backend directly.</summary>
        public bool IsVulkanActive => false;

        /// <summary>
        /// Snapshot of the 19-emotion catalog with current readiness.
        /// Returns null when emotion control is disabled.
        /// </summary>
        public IReadOnlyList<EmotionInfo>? GetEmotionCatalog()
        {
            lock (_lock)
            {
                ThrowIfDisposed();
                if (!_config.UseEmotionControl) return null;
                return _pool!.GetEmotionCatalog();
            }
        }

        /// <summary>Initialize the SDK.</summary>
        public SolTtsSdk(TTSConfig? config = null)
            : this(config, null)
        {
        }

        /// <summary>
        /// Initialize the SDK with an optional injectable engine factory (used by tests).
        /// </summary>
        public SolTtsSdk(TTSConfig? config, Func<TTSConfig, ITtsEngine>? engineFactory)
        {
            _config = config ?? TTSConfig.Load();
            _engineFactory = engineFactory;
            _pool = CreatePool(_config);
        }

        private TtsEnginePool CreatePool(TTSConfig config)
            => _engineFactory != null ? new TtsEnginePool(config, _engineFactory) : new TtsEnginePool(config);

        /// <summary>Asynchronously initialize the engine. Concurrent calls only initialize once.</summary>
        public async Task InitializeAsync(CancellationToken cancellationToken = default)
        {
            TtsEnginePool pool;
            lock (_lock)
            {
                ThrowIfDisposed();
                pool = _pool!;
            }
            await pool.InitializeAsync(cancellationToken).ConfigureAwait(false);
        }

        /// <summary>Reload the configuration from disk and reinitialize the engine.</summary>
        public async Task ReloadConfigAsync(CancellationToken cancellationToken = default)
        {
            ThrowIfDisposed();
            await _reloadLock.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                ThrowIfDisposed();
                var newConfig = TTSConfig.Reload();
                await ApplyConfigCoreAsync(newConfig, cancellationToken).ConfigureAwait(false);
                Console.WriteLine("[SolTTS] Configuration reloaded successfully.");
            }
            finally
            {
                _reloadLock.Release();
            }
        }

        /// <summary>
        /// Apply the current (or specified) configuration to the engine directly.
        /// Does not reload the configuration file from disk. Serialized with reloads.
        /// </summary>
        public async Task ApplyConfigAsync(TTSConfig? config = null)
        {
            await ApplyConfigAsync(config, CancellationToken.None).ConfigureAwait(false);
        }

        public async Task ApplyConfigAsync(TTSConfig? config, CancellationToken cancellationToken)
        {
            ThrowIfDisposed();
            await _reloadLock.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                await ApplyConfigCoreAsync(config, cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                _reloadLock.Release();
            }
        }

        private async Task ApplyConfigCoreAsync(TTSConfig? config, CancellationToken cancellationToken)
        {
            TTSConfig targetConfig;
            lock (_lock)
            {
                ThrowIfDisposed();
                targetConfig = config ?? _config;
            }

            var newPool = CreatePool(targetConfig);
            try
            {
                await newPool.InitializeAsync(cancellationToken).ConfigureAwait(false);
            }
            catch
            {
                newPool.Dispose();
                throw;
            }

            TtsEnginePool oldPool;
            lock (_lock)
            {
                if (_disposed)
                {
                    newPool.Dispose();
                    throw new ObjectDisposedException(nameof(SolTtsSdk));
                }
                oldPool = _pool!;
                _pool = newPool;
                _config = targetConfig;
            }

            // Old pool marks itself disposed; engines still on lease are released when their lease returns.
            oldPool.Dispose();
            ConfigChanged?.Invoke(targetConfig);
        }

        /// <summary>Get the voice with the specified ID.</summary>
        public Avatar? GetAvatar(string? avatarId)
        {
            TTSConfig config;
            lock (_lock)
            {
                ThrowIfDisposed();
                config = _config;
            }

            if (string.IsNullOrEmpty(avatarId))
                avatarId = config.DefaultAvatarId;

            return config.Avatars.Find(a => a.Id == avatarId);
        }

        /// <summary>Synthesize the full audio.</summary>
        public Task<TtsResult> PredictAsync(string text, TtsOptions? options = null, string? avatarId = null, string? referenceId = null)
            => PredictAsync(text, options, avatarId, referenceId, CancellationToken.None);

        public async Task<TtsResult> PredictAsync(
            string text, TtsOptions? options, string? avatarId, string? referenceId, CancellationToken cancellationToken)
        {
            return await PredictCoreAsync(text, options, avatarId, referenceId, EngineLeasePriority.Normal, cancellationToken)
                .ConfigureAwait(false);
        }

        private async Task<TtsResult> PredictCoreAsync(
            string text, TtsOptions? options, string? avatarId, string? referenceId,
            EngineLeasePriority priority, CancellationToken cancellationToken)
        {
            if (string.IsNullOrWhiteSpace(text))
                throw new ArgumentException("Text cannot be empty.", nameof(text));
            cancellationToken.ThrowIfCancellationRequested();

            TtsEnginePool pool;
            TTSConfig config;
            lock (_lock)
            {
                ThrowIfDisposed();
                pool = _pool!;
                config = _config;
            }

            var opt = PrepareOptions(options, config, avatarId, referenceId);
            var waitSw = PerfStats.Enabled ? Stopwatch.StartNew() : null;
            using var lease = await pool.LeaseAsync(priority, cancellationToken).ConfigureAwait(false);
            if (waitSw != null)
            {
                PerfStats.AddQueueWait(waitSw);
            }
            cancellationToken.ThrowIfCancellationRequested();
            return await lease.Engine.PredictAsync(text, opt, cancellationToken).ConfigureAwait(false);
        }

        /// <summary>Synthesize audio in streaming mode.</summary>
        public async IAsyncEnumerable<float[]> PredictStreamAsync(
            string text, TtsOptions? options = null, string? avatarId = null, string? referenceId = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            if (string.IsNullOrWhiteSpace(text))
                throw new ArgumentException("Text cannot be empty.", nameof(text));
            cancellationToken.ThrowIfCancellationRequested();

            TtsEnginePool pool;
            TTSConfig config;
            lock (_lock)
            {
                ThrowIfDisposed();
                pool = _pool!;
                config = _config;
            }

            var opt = PrepareOptions(options, config, avatarId, referenceId);
            var waitSw = PerfStats.Enabled ? Stopwatch.StartNew() : null;
            using var lease = await pool.LeaseAsync(EngineLeasePriority.High, cancellationToken).ConfigureAwait(false);
            if (waitSw != null) PerfStats.AddQueueWait(waitSw);
            await foreach (var chunk in lease.Engine.PredictStreamAsync(text, opt, cancellationToken).ConfigureAwait(false))
            {
                yield return chunk;
            }
        }

        /// <summary>
        /// Run multiple requests concurrently, isolating per-item errors. Result order matches input order.
        /// Backpressure exceptions (<see cref="TtsQueueFullException"/> / <see cref="TtsQueueTimeoutException"/>)
        /// propagate so the HTTP layer can map them to 429/503.
        /// </summary>
        public async Task<TtsBatchItemResult[]> PredictBatchAsync(
            IReadOnlyList<TtsBatchRequestItem> items, CancellationToken cancellationToken = default)
        {
            if (items == null) throw new ArgumentNullException(nameof(items));
            if (items.Count == 0) return Array.Empty<TtsBatchItemResult>();
            for (int i = 0; i < items.Count; i++)
            {
                if (items[i] == null)
                    throw new ArgumentNullException(nameof(items), "batch item is null");
            }

            int maxConcurrency = ResolveBatchConcurrency();
            var results = new TtsBatchItemResult[items.Count];
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var ct = linkedCts.Token;
            Exception? backpressureFailure = null;
            int nextIndex = -1;
            int workerCount = Math.Min(maxConcurrency, items.Count);
            var workers = new Task[workerCount];
            for (int w = 0; w < workerCount; w++)
            {
                workers[w] = Task.Run(async () =>
                {
                    while (true)
                    {
                        int pos = Interlocked.Increment(ref nextIndex);
                        if (pos >= items.Count) break;
                        var item = items[pos];
                        try
                        {
                            results[pos] = await RunBatchItemAsync(pos, item, ct).ConfigureAwait(false);
                        }
                        catch (Exception ex) when (ex is TtsQueueFullException or TtsQueueTimeoutException)
                        {
                            Interlocked.CompareExchange(ref backpressureFailure, ex, null);
                            try { linkedCts.Cancel(); } catch { }
                            throw;
                        }
                    }
                }, CancellationToken.None);
            }

            try
            {
                await Task.WhenAll(workers).ConfigureAwait(false);
            }
            catch
            {
                if (backpressureFailure != null && !cancellationToken.IsCancellationRequested)
                    ExceptionDispatchInfo.Capture(backpressureFailure).Throw();
                throw;
            }

            // Defensive: fill any skipped results after cancellation.
            if (cancellationToken.IsCancellationRequested)
                cancellationToken.ThrowIfCancellationRequested();

            return results;
        }

        /// <summary>
        /// Stream batch item results as they complete (completion order, not input order).
        /// Per-item failures are isolated in <see cref="TtsBatchItemResult.Error"/>.
        /// </summary>
        public async IAsyncEnumerable<TtsBatchItemResult> PredictBatchStreamAsync(
            IReadOnlyList<TtsBatchRequestItem> items,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            if (items == null) throw new ArgumentNullException(nameof(items));
            if (items.Count == 0) yield break;
            for (int i = 0; i < items.Count; i++)
            {
                if (items[i] == null)
                    throw new ArgumentNullException(nameof(items), "batch item is null");
            }

            int maxConcurrency = ResolveBatchConcurrency();
            var channel = Channel.CreateUnbounded<TtsBatchItemResult>(new UnboundedChannelOptions
            {
                SingleReader = true,
                SingleWriter = false
            });
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var ct = linkedCts.Token;
            Exception? backpressureFailure = null;
            int nextIndex = -1;
            int workerCount = Math.Min(maxConcurrency, items.Count);
            var workers = new Task[workerCount];
            for (int w = 0; w < workerCount; w++)
            {
                workers[w] = Task.Run(async () =>
                {
                    while (!ct.IsCancellationRequested)
                    {
                        int pos = Interlocked.Increment(ref nextIndex);
                        if (pos >= items.Count) break;
                        var item = items[pos];
                        try
                        {
                            var result = await RunBatchItemAsync(pos, item, ct).ConfigureAwait(false);
                            channel.Writer.TryWrite(result);
                        }
                        catch (OperationCanceledException) when (ct.IsCancellationRequested)
                        {
                            break;
                        }
                        catch (Exception ex) when (ex is TtsQueueFullException or TtsQueueTimeoutException)
                        {
                            Interlocked.CompareExchange(ref backpressureFailure, ex, null);
                            try { linkedCts.Cancel(); } catch { }
                            break;
                        }
                        catch (Exception ex)
                        {
                            channel.Writer.TryWrite(new TtsBatchItemResult(pos, item.Text, false, null, ex.Message));
                        }
                    }
                }, CancellationToken.None);
            }

            var completion = Task.WhenAll(workers).ContinueWith(t =>
            {
                var bp = Volatile.Read(ref backpressureFailure);
                if (bp != null && !cancellationToken.IsCancellationRequested)
                    channel.Writer.TryComplete(bp);
                else if (t.IsCanceled || (cancellationToken.IsCancellationRequested && ct.IsCancellationRequested))
                    channel.Writer.TryComplete(new OperationCanceledException(ct));
                else if (t.IsFaulted)
                    channel.Writer.TryComplete(t.Exception!.GetBaseException());
                else
                    channel.Writer.TryComplete();
            }, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);

            try
            {
                await foreach (var result in channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                    yield return result;
            }
            finally
            {
                try { linkedCts.Cancel(); } catch { }
                try { await completion.ConfigureAwait(false); } catch { }
            }
        }

        private int ResolveBatchConcurrency()
        {
            lock (_lock)
            {
                ThrowIfDisposed();
                if (_config.MaxBatchConcurrency > 0)
                    return _config.MaxBatchConcurrency;
                return Math.Max(1, _pool!.Capacity);
            }
        }

        private async Task<TtsBatchItemResult> RunBatchItemAsync(int index, TtsBatchRequestItem item, CancellationToken ct)
        {
            try
            {
                ct.ThrowIfCancellationRequested();
                var result = await PredictAsync(item.Text, item.Options, item.AvatarId, item.ReferenceId, ct).ConfigureAwait(false);
                return new TtsBatchItemResult(index, item.Text, true, result, null);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch (TtsQueueFullException)
            {
                throw;
            }
            catch (TtsQueueTimeoutException)
            {
                throw;
            }
            catch (Exception ex)
            {
                return new TtsBatchItemResult(index, item.Text, false, null, ex.Message);
            }
        }

        private static TtsOptions PrepareOptions(TtsOptions? options, TTSConfig config, string? avatarId, string? referenceId)
        {
            // Clone caller options so concurrent reuse is safe and the caller's object is never mutated.
            var opt = CloneOptions(options) ?? CreateDefaultOptions(config);
            opt.AvatarId = avatarId ?? opt.AvatarId ?? config.DefaultAvatarId;
            opt.ReferenceId = referenceId ?? opt.ReferenceId;
            opt.Languages ??= config.G2P.Languages != null ? new List<string>(config.G2P.Languages) : null;
            return opt;
        }

        internal static TtsOptions? CloneOptions(TtsOptions? source)
        {
            if (source == null) return null;
            return new TtsOptions
            {
                Speed = source.Speed,
                NoiseScale = source.NoiseScale,
                Temperature = source.Temperature,
                TopK = source.TopK,
                StreamingChunkSize = source.StreamingChunkSize,
                VocoderRetriggerFactor = source.VocoderRetriggerFactor,
                AvatarId = source.AvatarId,
                ReferenceId = source.ReferenceId,
                EmotionId = source.EmotionId,
                EmotionAlpha = source.EmotionAlpha,
                G2PPriorityMode = source.G2PPriorityMode,
                MaxRetries = source.MaxRetries,
                MinTokenMultiplierChinese = source.MinTokenMultiplierChinese,
                MinTokenMultiplierJapanese = source.MinTokenMultiplierJapanese,
                MinTokenMultiplierEnglish = source.MinTokenMultiplierEnglish,
                MinTokenMultiplierOther = source.MinTokenMultiplierOther,
                DebugMode = source.DebugMode,
                Languages = source.Languages != null ? new List<string>(source.Languages) : null,
                SentencePauseMs = source.SentencePauseMs,
                BoundaryFadeMs = source.BoundaryFadeMs
            };
        }

        private static TtsOptions CreateDefaultOptions(TTSConfig config)
        {
            return new TtsOptions
            {
                Speed = config.Speed,
                NoiseScale = config.NoiseScale,
                Temperature = config.Temperature,
                TopK = config.TopK,
                StreamingChunkSize = config.StreamingChunkSize,
                VocoderRetriggerFactor = config.VocoderRetriggerFactor,
                Languages = config.G2P.Languages != null ? new List<string>(config.G2P.Languages) : null
            };
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(SolTtsSdk));
        }

        public void Dispose()
        {
            TtsEnginePool? pool;
            lock (_lock)
            {
                if (_disposed) return;
                _disposed = true;
                pool = _pool;
                _pool = null;
            }
            pool?.Dispose();
            _reloadLock.Dispose();
        }
    }
}
