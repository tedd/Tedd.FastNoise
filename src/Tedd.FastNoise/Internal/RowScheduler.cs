using System;

namespace Tedd.FastNoise.Internal;

/// <summary>
/// Splits a fill into row ranges and runs them on one thread or across the L3-aware dynamic worker pool.
/// </summary>
internal static unsafe class RowScheduler
{
    /// <summary>Fills a contiguous run of rows.</summary>
    internal delegate void RowRange(Span<float> destination, int firstRow, int rowCount);

    private struct DelegateState
    {
        public float* Destination;
        public int Length;
    }

    private static void InvokeDelegate(object? target, nint statePtr, int firstRow, int rowCount)
    {
        ref DelegateState state = ref *(DelegateState*)statePtr;
        RowRange body = (RowRange)target!;
        body(new Span<float>(state.Destination, state.Length), firstRow, rowCount);
    }

    /// <summary>Runs every row on the calling thread.</summary>
    public static void Sequential(Span<float> destination, int totalRows, RowRange body)
        => body(destination, 0, totalRows);

    /// <summary>Splits rows across the L3-aware dynamic worker pool and blocks until all are done.</summary>
    public static void Parallel(Span<float> destination, int totalRows, RowRange body, long workUnits = 0)
    {
        if (totalRows <= 1 || destination.IsEmpty || HardwareTopology.Current.TotalLogicalThreads <= 1)
        {
            body(destination, 0, totalRows);
            return;
        }

        long estimatedWork = workUnits > 0 ? workUnits : (long)destination.Length * 4;
        fixed (float* origin = destination)
        {
            DelegateState state = new()
            {
                Destination = origin,
                Length = destination.Length,
            };

            NoiseWorkPool.Execute(totalRows, estimatedWork, &InvokeDelegate, body, (nint)(&state));
        }
    }

    /// <summary>
    /// Zero-allocation parallel row dispatch using a stack-allocated state struct and function pointer.
    /// </summary>
    public static void Run(
        Span<float> destination,
        int totalRows,
        bool parallel,
        long workUnits,
        delegate*<object?, nint, int, int, void> callback,
        object? target,
        nint statePtr,
        int minChunkSize = 1)
    {
        if (!parallel || totalRows <= 1 || destination.IsEmpty || HardwareTopology.Current.TotalLogicalThreads <= 1)
        {
            callback(target, statePtr, 0, totalRows);
            return;
        }

        NoiseWorkPool.Execute(totalRows, workUnits, callback, target, statePtr, minChunkSize);
    }

    /// <summary>Runs the rows sequentially or in parallel, as asked.</summary>
    public static void Run(Span<float> destination, int totalRows, bool parallel, RowRange body, long workUnits = 0)
    {
        if (parallel)
        {
            Parallel(destination, totalRows, body, workUnits);
        }
        else
        {
            Sequential(destination, totalRows, body);
        }
    }
}
