using System;
using System.Runtime.InteropServices;
using System.Threading;
using NAudio.Wave;

namespace SolTTS.Core.Core
{
    /// <summary>
    /// A lock-free FIFO buffer for audio samples, supporting single-producer single-consumer.
    /// Uses Interlocked primitives to ensure thread safety without locks.
    /// </summary>
    public class LockFreeWaveProvider : IWaveProvider, IDisposable
    {
        private readonly byte[] _buffer;
        private readonly int _bufferSize;
        private readonly WaveFormat _waveFormat;
        
        private long _writePosition;
        private long _readPosition;
        private volatile bool _readFully = true; // If true, return silence when buffer is empty instead of returning 0

        public LockFreeWaveProvider(WaveFormat format, int bufferSize = 65536 * 32)
        {
            _waveFormat = format;
            _bufferSize = bufferSize;
            _buffer = new byte[bufferSize];
        }

        public WaveFormat WaveFormat => _waveFormat;
        
        public bool ReadFully 
        { 
            get => _readFully; 
            set => _readFully = value; 
        }
        
        // Track silence bytes padded due to buffer underrun, used to calibrate playback time
        public long PaddingBytes => Volatile.Read(ref _paddingBytes);
        private long _paddingBytes;

        /// <summary>Total bytes dropped because the ring buffer was full (producer overflow).</summary>
        public long DroppedBytes => Volatile.Read(ref _droppedBytes);
        private long _droppedBytes;

        /// <summary>Number of AddSamples calls that dropped audio because the buffer was full.</summary>
        public long DroppedChunks => Volatile.Read(ref _droppedChunks);
        private long _droppedChunks;

        public int BufferedBytes
        {
            get
            {
                return (int)(Volatile.Read(ref _writePosition) - Volatile.Read(ref _readPosition));
            }
        }

        /// <summary>Total buffer capacity (bytes), used by the producer to check for free space.</summary>
        public int Capacity => _bufferSize;

        /// <summary>
        /// Adds samples to the buffer. This must only be called by the producer thread.
        /// </summary>
        public void AddSamples(byte[] buffer, int offset, int count)
        {
            long writePos = _writePosition; 
            long readPos = Volatile.Read(ref _readPosition);

            if (writePos - readPos + count > _bufferSize)
            {
                Interlocked.Add(ref _droppedBytes, count);
                Interlocked.Increment(ref _droppedChunks);
                return;
            }

            int writeOffset = (int)(writePos % _bufferSize);
            int firstChunk = Math.Min(count, _bufferSize - writeOffset);
            
            // Optimization: Use Span for safe and fast memory copy
            var srcSpan = buffer.AsSpan(offset, count);
            var bufferSpan = _buffer.AsSpan();
            
            srcSpan.Slice(0, firstChunk).CopyTo(bufferSpan.Slice(writeOffset));
            if (firstChunk < count)
            {
                srcSpan.Slice(firstChunk).CopyTo(bufferSpan);
            }

            // Publish Write Position with memory barrier
            Volatile.Write(ref _writePosition, writePos + count);
        }

        /// <summary>
        /// Reads samples from the buffer. This must only be called by the consumer thread.
        /// </summary>
        public int Read(byte[] buffer, int offset, int count)
        {
            int toRead = ReadManaged(buffer, offset, count);

            // Fill the rest with silence if ReadFully is true
            if (toRead < count && _readFully)
            {
                int padding = count - toRead;
                buffer.AsSpan(offset + toRead, padding).Clear();
                Interlocked.Add(ref _paddingBytes, padding);
                return count;
            }

            return toRead;
        }

        private int ReadManaged(byte[] buffer, int offset, int count)
        {
            long writePos = Volatile.Read(ref _writePosition);
            long readPos = _readPosition;

            int available = (int)(writePos - readPos);
            int toRead = Math.Min(available, count);

            if (toRead > 0)
            {
                int readOffset = (int)(readPos % _bufferSize);
                int firstChunk = Math.Min(toRead, _bufferSize - readOffset);

                // Optimization: Use Span for safe and fast memory copy
                var destSpan = buffer.AsSpan(offset, toRead);
                var bufferSpan = _buffer.AsSpan();

                bufferSpan.Slice(readOffset, firstChunk).CopyTo(destSpan.Slice(0, firstChunk));
                if (firstChunk < toRead)
                {
                    bufferSpan.Slice(0, toRead - firstChunk).CopyTo(destSpan.Slice(firstChunk));
                }
                
                Volatile.Write(ref _readPosition, readPos + toRead);
            }

            return toRead;
        }
        
        /// <summary>
        /// Resets the buffer
        /// </summary>
        public void Clear()
        {
            // Resetting is tricky in lock-free if threads are active. Use with caution or when stopped.
            _writePosition = 0;
            _readPosition = 0;
            _buffer.AsSpan().Clear();
            Interlocked.Exchange(ref _paddingBytes, 0);
            Interlocked.Exchange(ref _droppedBytes, 0);
            Interlocked.Exchange(ref _droppedChunks, 0);
        }

        public void Dispose()
        {
        }
    }
}
