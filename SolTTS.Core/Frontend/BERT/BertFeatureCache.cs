using System;
using System.Collections.Generic;
using System.Text;
using SolTTS.Core.Frontend.G2P.Common;

namespace SolTTS.Core.Frontend.BERT
{
    /// <summary>
    /// FIFO implementation of a BERT feature cache (thread-safe).
    /// The cache key includes text, word2ph and explicit phone spans so different alignments
    /// cannot collide. Callers must treat returned float[,] instances as read-only.
    /// </summary>
    public sealed class BertFeatureCache
    {
        private readonly int _capacity;
        private readonly Dictionary<string, float[,]> _map;
        private readonly Queue<string> _order = new Queue<string>();
        private readonly object _lock = new object();

        private long _hits;
        private long _misses;

        public BertFeatureCache(int capacity = 256)
        {
            if (capacity < 1) capacity = 1;
            _capacity = capacity;
            _map = new Dictionary<string, float[,]>(capacity);
        }

        public int Capacity => _capacity;
        public long Hits => System.Threading.Interlocked.Read(ref _hits);
        public long Misses => System.Threading.Interlocked.Read(ref _misses);

        public static string MakeKey(string text, int[] word2ph)
            => MakeKey(text, word2ph, null);

        public static string MakeKey(string text, int[] word2ph, PhoneSpan[]? phoneSpans)
        {
            var sb = new StringBuilder();
            sb.Append(text ?? string.Empty);
            sb.Append('\u0001');
            if (word2ph != null)
            {
                for (int i = 0; i < word2ph.Length; i++)
                {
                    if (i > 0) sb.Append('\u0002');
                    sb.Append(word2ph[i]);
                }
            }
            sb.Append('\u0001');
            if (phoneSpans != null)
            {
                for (int i = 0; i < phoneSpans.Length; i++)
                {
                    if (i > 0) sb.Append('\u0002');
                    var s = phoneSpans[i];
                    sb.Append(s.CharStart).Append(',').Append(s.CharEnd).Append(',')
                      .Append(s.PhoneStart).Append(',').Append(s.PhoneCount)
                      .Append(',').Append(s.ZeroBert ? '1' : '0');
                }
            }
            return sb.ToString();
        }

        public bool TryGet(string key, out float[,] value)
        {
            lock (_lock)
            {
                if (_map.TryGetValue(key, out value!))
                {
                    System.Threading.Interlocked.Increment(ref _hits);
                    return true;
                }
            }
            value = null!;
            System.Threading.Interlocked.Increment(ref _misses);
            return false;
        }

        public void Set(string key, float[,] value)
        {
            lock (_lock)
            {
                if (_map.ContainsKey(key)) return;
                if (_map.Count >= _capacity)
                {
                    while (_order.Count > 0)
                    {
                        var oldest = _order.Dequeue();
                        if (_map.Remove(oldest)) break;
                    }
                }
                _map[key] = value;
                _order.Enqueue(key);
            }
        }

        public void Clear()
        {
            lock (_lock)
            {
                _map.Clear();
                _order.Clear();
            }
        }
    }
}
