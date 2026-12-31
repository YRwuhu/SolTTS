using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using SolTTS.Core.Config;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// Snapshot of engine pool runtime state, exposed by health/status APIs.
    /// </summary>
    public readonly record struct TtsPoolStatus(
        bool IsInitialized,
        bool IsDisposed,
        int Capacity,
        int ActiveLeases,
        int Available,
        int HighQueueDepth,
        int NormalQueueDepth,
        int TotalEngines);

    /// <summary>
    /// TTS engine pool managing concurrent inference instances.
    /// Supports an injectable engine factory, serialized initialization with rollback,
    /// deferred disposal of engines that are still leased, and an optional dual-priority
    /// bounded wait queue for streaming/interactive requests.
    /// </summary>
    public class TtsEnginePool : IDisposable
    {
        private sealed class LeaseWaiter
        {
            public LeaseWaiter(EngineLeasePriority priority)
            {
                Priority = priority;
                Tcs = new TaskCompletionSource<ITtsEngine>(TaskCreationOptions.RunContinuationsAsynchronously);
            }

            public EngineLeasePriority Priority { get; }
            public TaskCompletionSource<ITtsEngine> Tcs { get; }
            public LinkedListNode<LeaseWaiter>? Node { get; set; }
            public bool Completed { get; set; }
            public CancellationTokenRegistration CancelRegistration { get; set; }
            public Timer? TimeoutTimer { get; set; }
        }

        private readonly TTSConfig _config;
        private readonly Func<TTSConfig, ITtsEngine> _engineFactory;
        private readonly int _capacity;
        private readonly Stack<ITtsEngine> _pool = new();
        private readonly LinkedList<LeaseWaiter> _highQueue = new();
        private readonly LinkedList<LeaseWaiter> _normalQueue = new();
        private readonly SemaphoreSlim _initLock = new(1, 1);
        private readonly object _stateLock = new();
        private readonly object _disposeLock = new();
        private readonly List<ITtsEngine> _retired = new();
        private readonly List<ITtsEngine> _allEngines = new();
        private ITtsEngine? _templateEngine;
        private volatile bool _isInitialized;
        private volatile bool _disposed;
        private int _activeLeases;
        private int _consecutiveHighGrants;
        private long _leaseGeneration;

        public TtsEnginePool(TTSConfig config)
            : this(config, null)
        {
        }

        /// <summary>
        /// Construct a pool with an injectable engine factory (used by tests).
        /// </summary>
        public TtsEnginePool(TTSConfig config, Func<TTSConfig, ITtsEngine>? engineFactory)
        {
            _config = config ?? throw new ArgumentNullException(nameof(config));
            _engineFactory = engineFactory ?? CreateEngine;
            _capacity = Math.Max(1, config.PoolCapacity);
        }

        /// <summary>Configured pool capacity (always at least 1).</summary>
        public int Capacity => _capacity;

        /// <summary>Whether initialization completed successfully.</summary>
        public bool IsInitialized => _isInitialized;

        /// <summary>Whether this pool has been disposed.</summary>
        public bool IsDisposed => _disposed;

        /// <summary>Number of engines currently leased.</summary>
        public int ActiveLeases
        {
            get { lock (_stateLock) return _activeLeases; }
        }

        /// <summary>Number of idle engines.</summary>
        public int Available
        {
            get { lock (_stateLock) return _pool.Count; }
        }

        public int HighQueueDepth
        {
            get { lock (_stateLock) return _highQueue.Count; }
        }

        public int NormalQueueDepth
        {
            get { lock (_stateLock) return _normalQueue.Count; }
        }

        public int QueuedWaiters
        {
            get { lock (_stateLock) return _highQueue.Count + _normalQueue.Count; }
        }

        public TtsPoolStatus GetStatus()
        {
            lock (_stateLock)
            {
                return new TtsPoolStatus(
                    _isInitialized,
                    _disposed,
                    _capacity,
                    _activeLeases,
                    _pool.Count,
                    _highQueue.Count,
                    _normalQueue.Count,
                    _allEngines.Count);
            }
        }

        /// <summary>
        /// Initialize the pool. Loads the first engine as a template, then creates the remaining
        /// engines (sharing resources when <see cref="TTSConfig.ReuseMemory"/> is enabled).
        /// Concurrent calls are serialized and only load once. On failure all partially-created
        /// engines are disposed before the exception is rethrown.
        /// </summary>
        public async Task InitializeAsync(CancellationToken cancellationToken = default)
        {
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();
            if (_isInitialized) return;

            await _initLock.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                ThrowIfDisposed();
                cancellationToken.ThrowIfCancellationRequested();
                if (_isInitialized) return;

                var engines = new List<ITtsEngine>(_capacity);
                try
                {
                    var template = _engineFactory(_config);
                    engines.Add(template);
                    await template.LoadAsync(_config, cancellationToken).ConfigureAwait(false);
                    cancellationToken.ThrowIfCancellationRequested();

                    bool shareAllowed = _config.ReuseMemory;
                    for (int i = 1; i < _capacity; i++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        var engine = _engineFactory(_config);
                        engines.Add(engine);
                        if (shareAllowed)
                        {
                            ShareResources(engine, template);
                        }
                        else
                        {
                            await engine.LoadAsync(_config, cancellationToken).ConfigureAwait(false);
                            cancellationToken.ThrowIfCancellationRequested();
                        }
                    }

                    cancellationToken.ThrowIfCancellationRequested();
                    lock (_stateLock)
                    {
                        ThrowIfDisposed();
                        cancellationToken.ThrowIfCancellationRequested();
                        _templateEngine = template;
                        _allEngines.Clear();
                        foreach (var engine in engines)
                        {
                            _allEngines.Add(engine);
                            _pool.Push(engine);
                        }
                        engines.Clear();
                        _isInitialized = true;
                    }

                    Console.WriteLine($"[TtsEnginePool] Initialized with {_capacity} instances (ReuseMemory={_config.ReuseMemory})");
                }
                catch
                {
                    foreach (var engine in engines)
                    {
                        try { engine.Dispose(); } catch { /* best effort rollback */ }
                    }
                    throw;
                }
            }
            finally
            {
                _initLock.Release();
            }
        }

        private static ITtsEngine CreateEngine(TTSConfig config)
        {
            return new TtsEngineV1();
        }

        private static void ShareResources(ITtsEngine target, ITtsEngine source)
        {
            if (target is TtsEngineV1 v1Target && source is TtsEngineV1 v1Source)
            {
                v1Target.ShareResourcesFrom(v1Source);
            }
        }

        /// <summary>
        /// Lease an engine instance (normal priority). Dispose the returned lease when done.
        /// </summary>
        public Task<EngineLease> LeaseAsync(CancellationToken cancellationToken = default)
            => LeaseAsync(EngineLeasePriority.Normal, cancellationToken);

        /// <summary>
        /// Lease an engine instance with the requested priority. When the pool is idle this completes
        /// synchronously without queueing. When all engines are busy, waiters enter the priority queue
        /// subject to <see cref="TTSConfig.MaxQueueDepth"/> / <see cref="TTSConfig.QueueTimeoutMs"/>.
        /// </summary>
        public Task<EngineLease> LeaseAsync(EngineLeasePriority priority, CancellationToken cancellationToken = default)
        {
            if (_disposed)
                return Task.FromException<EngineLease>(new ObjectDisposedException(nameof(TtsEnginePool)));
            if (cancellationToken.IsCancellationRequested)
                return Task.FromCanceled<EngineLease>(cancellationToken);

            if (_isInitialized)
            {
                LeaseWaiter? waiter = null;
                ITtsEngine? immediateEngine = null;
                lock (_stateLock)
                {
                    if (_disposed)
                        return Task.FromException<EngineLease>(new ObjectDisposedException(nameof(TtsEnginePool)));
                    if (cancellationToken.IsCancellationRequested)
                        return Task.FromCanceled<EngineLease>(cancellationToken);

                    if (_pool.Count > 0)
                    {
                        immediateEngine = _pool.Pop();
                        _activeLeases++;
                        _leaseGeneration++;
                    }
                    else
                    {
                        var queue = priority == EngineLeasePriority.High ? _highQueue : _normalQueue;
                        int maxQueueDepth = ResolveLaneMaxQueueDepth(priority);
                        if (maxQueueDepth > 0 && queue.Count >= maxQueueDepth)
                        {
                            return Task.FromException<EngineLease>(
                                new TtsQueueFullException(maxQueueDepth, _config.QueueRetryAfterSeconds, priority));
                        }

                        waiter = new LeaseWaiter(priority);
                        waiter.Node = queue.AddLast(waiter);
                    }
                }

                if (immediateEngine != null)
                    return Task.FromResult(new EngineLease(this, immediateEngine));

                return WaitForLeaseAsync(waiter!, cancellationToken);
            }

            return LeaseAfterInitializeAsync(priority, cancellationToken);
        }

        private async Task<EngineLease> LeaseAfterInitializeAsync(EngineLeasePriority priority, CancellationToken cancellationToken)
        {
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();
            await InitializeAsync(cancellationToken).ConfigureAwait(false);
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();

            LeaseWaiter? waiter = null;
            ITtsEngine? immediateEngine = null;
            lock (_stateLock)
            {
                ThrowIfDisposed();
                cancellationToken.ThrowIfCancellationRequested();

                if (_pool.Count > 0)
                {
                    immediateEngine = _pool.Pop();
                    _activeLeases++;
                    _leaseGeneration++;
                }
                else
                {
                    var queue = priority == EngineLeasePriority.High ? _highQueue : _normalQueue;
                    int maxQueueDepth = ResolveLaneMaxQueueDepth(priority);
                    if (maxQueueDepth > 0 && queue.Count >= maxQueueDepth)
                        throw new TtsQueueFullException(maxQueueDepth, _config.QueueRetryAfterSeconds, priority);

                    waiter = new LeaseWaiter(priority);
                    waiter.Node = queue.AddLast(waiter);
                }
            }

            if (immediateEngine != null)
                return new EngineLease(this, immediateEngine);

            return await WaitForLeaseAsync(waiter!, cancellationToken).ConfigureAwait(false);
        }

        private async Task<EngineLease> WaitForLeaseAsync(LeaseWaiter waiter, CancellationToken cancellationToken)
        {
            try
            {
                if (cancellationToken.CanBeCanceled)
                {
                    waiter.CancelRegistration = cancellationToken.Register(static state =>
                    {
                        var (pool, w, ct) = ((TtsEnginePool, LeaseWaiter, CancellationToken))state!;
                        pool.CancelWaiter(w, ct);
                    }, (this, waiter, cancellationToken));
                }

                int timeoutMs = _config.QueueTimeoutMs;
                if (timeoutMs > 0)
                {
                    waiter.TimeoutTimer = new Timer(static state =>
                    {
                        var (pool, w) = ((TtsEnginePool, LeaseWaiter))state!;
                        pool.TimeoutWaiter(w);
                    }, (this, waiter), timeoutMs, Timeout.Infinite);
                }

                var engine = await waiter.Tcs.Task.ConfigureAwait(false);
                return new EngineLease(this, engine);
            }
            finally
            {
                waiter.CancelRegistration.Dispose();
                waiter.TimeoutTimer?.Dispose();
            }
        }

        internal void Return(ITtsEngine engine)
        {
            LeaseWaiter? nextWaiter = null;
            List<ITtsEngine>? toDispose = null;
            lock (_stateLock)
            {
                if (_disposed)
                {
                    if (_activeLeases > 0) _activeLeases--;
                    _retired.Add(engine);
                    if (_activeLeases == 0 && _retired.Count > 0)
                    {
                        toDispose = new List<ITtsEngine>(_retired);
                        _retired.Clear();
                    }
                }
                else
                {
                    nextWaiter = TryDequeueNextWaiterLocked();
                    if (nextWaiter == null)
                    {
                        if (_activeLeases > 0) _activeLeases--;
                        _pool.Push(engine);
                    }
                    else
                    {
                        // Direct hand-off: active lease count stays unchanged.
                        _leaseGeneration++;
                    }
                }
            }

            if (toDispose != null)
            {
                DisposeEngines(toDispose);
            }
            else if (nextWaiter != null)
            {
                if (!nextWaiter.Tcs.TrySetResult(engine))
                {
                    // Defensive: waiter was cancelled concurrently; return the engine again.
                    Return(engine);
                }
            }
        }

        private LeaseWaiter? TryDequeueNextWaiterLocked()
        {
            bool hasHigh = _highQueue.Count > 0;
            bool hasNormal = _normalQueue.Count > 0;
            if (!hasHigh && !hasNormal)
            {
                _consecutiveHighGrants = 0;
                return null;
            }

            int maxConsecutiveHigh = Math.Max(1, _config.MaxConsecutiveHighPriorityLeases);
            bool pickHigh;
            if (hasHigh && hasNormal)
                pickHigh = _consecutiveHighGrants < maxConsecutiveHigh;
            else
                pickHigh = hasHigh;

            var queue = pickHigh ? _highQueue : _normalQueue;
            var node = queue.First!;
            queue.RemoveFirst();
            var waiter = node.Value;
            waiter.Node = null;
            waiter.Completed = true;

            if (pickHigh)
                _consecutiveHighGrants = hasNormal ? _consecutiveHighGrants + 1 : 0;
            else
                _consecutiveHighGrants = 0;

            return waiter;
        }

        private void CancelWaiter(LeaseWaiter waiter, CancellationToken ct)
        {
            bool removed = false;
            lock (_stateLock)
            {
                if (!waiter.Completed)
                {
                    waiter.Completed = true;
                    RemoveWaiterLocked(waiter);
                    removed = true;
                }
            }
            if (removed)
                waiter.Tcs.TrySetCanceled(ct);
        }

        private void TimeoutWaiter(LeaseWaiter waiter)
        {
            bool removed = false;
            lock (_stateLock)
            {
                if (!waiter.Completed)
                {
                    waiter.Completed = true;
                    RemoveWaiterLocked(waiter);
                    removed = true;
                }
            }
            if (removed)
                waiter.Tcs.TrySetException(new TtsQueueTimeoutException(_config.QueueTimeoutMs));
        }

        private int ResolveLaneMaxQueueDepth(EngineLeasePriority priority)
        {
            if (priority == EngineLeasePriority.High)
            {
                if (_config.MaxHighQueueDepth.HasValue)
                    return _config.MaxHighQueueDepth.Value;

                int maxQueueDepth = _config.MaxQueueDepth;
                if (maxQueueDepth <= 0) return maxQueueDepth;
                if (maxQueueDepth == 1) return 1;
                return Math.Clamp(maxQueueDepth / 4, 1, maxQueueDepth - 1);
            }
            else
            {
                if (_config.MaxNormalQueueDepth.HasValue)
                    return _config.MaxNormalQueueDepth.Value;

                int maxQueueDepth = _config.MaxQueueDepth;
                if (maxQueueDepth <= 0) return maxQueueDepth;
                if (maxQueueDepth == 1) return 1;
                int highReserve = Math.Clamp(maxQueueDepth / 4, 1, maxQueueDepth - 1);
                return maxQueueDepth - highReserve;
            }
        }

        private void RemoveWaiterLocked(LeaseWaiter waiter)
        {
            var node = waiter.Node;
            if (node == null) return;
            var queue = waiter.Priority == EngineLeasePriority.High ? _highQueue : _normalQueue;
            if (node.List == queue)
                queue.Remove(node);
            waiter.Node = null;
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(TtsEnginePool));
        }

        private static void DisposeEngines(IEnumerable<ITtsEngine> engines)
        {
            foreach (var engine in engines)
            {
                try { engine.Dispose(); } catch { /* best effort */ }
            }
        }

        public void Dispose()
        {
            List<ITtsEngine>? toDispose = null;
            List<LeaseWaiter>? abortedWaiters = null;
            lock (_disposeLock)
            {
                lock (_stateLock)
                {
                    if (_disposed) return;
                    _disposed = true;
                    _isInitialized = false;
                    _templateEngine = null;
                    _allEngines.Clear();

                    if (_highQueue.Count > 0 || _normalQueue.Count > 0)
                    {
                        abortedWaiters = new List<LeaseWaiter>(_highQueue.Count + _normalQueue.Count);
                        DrainQueueLocked(_highQueue, abortedWaiters);
                        DrainQueueLocked(_normalQueue, abortedWaiters);
                    }

                    while (_pool.Count > 0)
                        _retired.Add(_pool.Pop());

                    if (_activeLeases == 0 && _retired.Count > 0)
                    {
                        toDispose = new List<ITtsEngine>(_retired);
                        _retired.Clear();
                    }
                }
            }

            if (abortedWaiters != null)
            {
                foreach (var waiter in abortedWaiters)
                    waiter.Tcs.TrySetException(new ObjectDisposedException(nameof(TtsEnginePool)));
            }

            if (toDispose != null)
                DisposeEngines(toDispose);
        }

        private static void DrainQueueLocked(LinkedList<LeaseWaiter> queue, List<LeaseWaiter> target)
        {
            while (queue.First != null)
            {
                var node = queue.First;
                queue.RemoveFirst();
                var waiter = node.Value;
                waiter.Node = null;
                waiter.Completed = true;
                target.Add(waiter);
            }
        }

        public int SamplingRate => _templateEngine?.SamplingRate ?? 32000;

        /// <summary>
        /// Emotion readiness snapshot from the template engine (all pooled engines share the same resources).
        /// Returns null when the engine has no emotion support.
        /// </summary>
        public IReadOnlyList<EmotionInfo>? GetEmotionCatalog() => _templateEngine?.GetEmotionCatalog();
    }

    /// <summary>
    /// Engine lease ensuring the engine is returned to the pool after use.
    /// </summary>
    public class EngineLease : IDisposable
    {
        private readonly TtsEnginePool _pool;
        private ITtsEngine? _engine;

        public ITtsEngine Engine => _engine ?? throw new ObjectDisposedException(nameof(EngineLease));

        internal EngineLease(TtsEnginePool pool, ITtsEngine engine)
        {
            _pool = pool;
            _engine = engine;
        }

        public void Dispose()
        {
            var engine = Interlocked.Exchange(ref _engine, null);
            if (engine != null)
                _pool.Return(engine);
        }
    }
}
