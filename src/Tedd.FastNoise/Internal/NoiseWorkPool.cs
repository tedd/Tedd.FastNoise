using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace Tedd.FastNoise.Internal;

/// <summary>
/// Zero-allocation, persistent, L3-cache-domain-aware parallel work executor with dynamic adaptation
/// to hardware topology, workload cost, concurrent callers, and external L3 contention.
/// </summary>
/// <remarks>
/// <para>
/// Replaces <see cref="System.Threading.Tasks.Parallel.For(int, int, Action{int})"/> on hot fill
/// paths, eliminating delegate/closure/Task allocations, <c>CheckTimeoutReached</c>/<c>TickCount64</c>
/// polling, ThreadPool wakeup jitter, Core 0 DPC interference, and cross-CCD Infinity Fabric coherence
/// bouncing.
/// </para>
/// <para>
/// Dedicated background shard threads are confined to the last L3 cache domain whenever
/// <c>BitOperations.PopCount(lastL3Mask) &gt;= shardCount</c> (preferring physical cores before SMT),
/// spill cleanly across additional L3 domains' physical cores (excluding Core 0) for heavy multi-CCD
/// workloads or when external CPU pressure saturates the last L3 domain, cancel unstarted straggler
/// workers lock-free once all work is complete, and dynamically partition workers across multiple
/// concurrent callers without falling back to single-threaded execution or oversubscribing cores.
/// </para>
/// </remarks>
internal static unsafe class NoiseWorkPool
{
    /// <summary>Estimated compute cost units per sample for work-aware shard sizing.</summary>
    internal static int EstimateKernelCost(NoiseType noiseType, int octaves, bool is3D)
    {
        int perOctave = noiseType switch
        {
            NoiseType.Value => is3D ? 2 : 1,
            NoiseType.Perlin => is3D ? 4 : 2,
            NoiseType.OpenSimplex2 => is3D ? 4 : 2,
            NoiseType.OpenSimplex2S => is3D ? 10 : 6,
            NoiseType.ValueCubic => is3D ? 14 : 5,
            NoiseType.Cellular => is3D ? 18 : 6,
            _ => 3,
        };
        return Math.Max(1, octaves) * perOctave;
    }

    private const int MaxJobSlots = 8;
    private const int MaxWorkers = 64;

    private const int WorkerSpinning = 0;
    private const int WorkerSleeping = 1;
    private const int WorkerWaking = 2;

    // 2-bit per-worker generation phase packed into GenState = (generation << 2) | phase.
    // Strictly monotonic 62-bit generation eliminates ABA and permits lock-free cancellation
    // of unstarted/preempted workers once all work chunks are claimed.
    private const long PhaseDispatched = 1;
    private const long PhaseRunning = 2;
    private const long PhaseDone = 3;

    /// <summary>
    /// Cache-line-isolated job descriptor (2 distinct 64-byte lines = 128 bytes) separating
    /// read-only dispatch metadata from the hot atomic work-claim cursor.
    /// </summary>
    [StructLayout(LayoutKind.Explicit, Size = 128)]
    private struct JobState
    {
        // Cache line 0: immutable during job execution
        [FieldOffset(0)] public delegate*<object?, nint, int, int, void> Callback;
        [FieldOffset(8)] public nint StatePtr;
        [FieldOffset(16)] public int TotalUnits;
        [FieldOffset(20)] public int ChunkSize;
        [FieldOffset(24)] public int Busy;

        // Cache line 1: hot work-stealing claim cursor (isolated from line 0)
        [FieldOffset(64)] public int NextUnit;
    }

    /// <summary>Cache-line-isolated per-worker dispatch, cancellation, and wakeup state (128 bytes).</summary>
    [StructLayout(LayoutKind.Explicit, Size = 128)]
    private struct WorkerWakeState
    {
        [FieldOffset(0)] public long GenState;
        [FieldOffset(8)] public int SleepState;
        [FieldOffset(12)] public int Started;
        [FieldOffset(16)] public int JobSlotIndex;
    }

    private sealed class WorkerEntry(int slotIndex, HardwareTopology.CoreSlot placement)
    {
        public readonly int SlotIndex = slotIndex;
        public readonly HardwareTopology.CoreSlot Placement = placement;
        public readonly AutoResetEvent WakeEvent = new(false);
        public Thread? Thread;
    }

    private static readonly HardwareTopology s_topology = HardwareTopology.Current;
    private static readonly WorkerEntry[] s_workers = CreateWorkers();
    private static readonly WorkerWakeState[] s_wakeStates = new WorkerWakeState[s_workers.Length];
    private static readonly JobState[] s_jobSlots = new JobState[MaxJobSlots];
    private static readonly object?[] s_jobTargets = new object?[MaxJobSlots];
    private static readonly Exception?[] s_jobExceptions = new Exception?[MaxJobSlots];
    private static readonly Lock s_startLock = new();

    // Bitmasks over s_workers indices [0 .. s_workers.Length - 1] for O(1) lock-free claiming.
    private static readonly ulong s_lastL3PhysicalMask = BuildMask(0, s_topology.LastL3PhysicalSlotCount);
    private static readonly ulong s_lastL3AllMask = BuildMask(0, s_topology.LastL3LogicalSlotCount);
    private static readonly ulong s_spillPhysicalNoCore0Mask = BuildSpillPhysicalNoCore0Mask();
    private static readonly ulong s_spillAllNoCore0Mask = BuildSpillAllNoCore0Mask();
    private static readonly ulong s_allNoCore0Mask = BuildAllNoCore0Mask();

    private static ulong s_busyWorkersMask;
    private static long s_generation;
    private static int s_activeCallers;
    private static int s_recentPeakCallers = 1;
    private static long s_recentPeakTimestamp;
    private static ulong s_startedWorkersMask;

    // Dynamic external-load contention tracking with hysteresis (prevents affinity/mode thrashing)
    private static int s_lastL3ContentionScore;
    private static volatile bool s_lastL3Contended;

    // Bounded spin window (~0.5 ms) before parking workers -> sub-us burst dispatch and 0% idle CPU.
    private static readonly long s_workerSpinTicks = Math.Max(1, Stopwatch.Frequency / 2000);
    // Genuine OS preemption threshold (~100 us) for contention feedback: well above normal chunk skew
    // (~3-15 us) yet sensitive enough to spill immediately when Last L3 is externally saturated.
    private static readonly long s_slowWaitTicks = Math.Max(1, Stopwatch.Frequency / 10_000);
    // Short concurrency-burst memory (~25 ms) so concurrent chunk generators share cores smoothly.
    private static readonly long s_callerDecayTicks = Math.Max(1, Stopwatch.Frequency / 40);

    private static WorkerEntry[] CreateWorkers()
    {
        int count = Math.Min(MaxWorkers, s_topology.WorkerSlots.Length);
        WorkerEntry[] entries = new WorkerEntry[count];
        for (int i = 0; i < count; i++)
        {
            entries[i] = new WorkerEntry(i, s_topology.WorkerSlots[i]);
        }
        return entries;
    }

    private static ulong BuildMask(int start, int count)
    {
        int end = Math.Min(MaxWorkers, Math.Min(s_topology.WorkerSlots.Length, start + count));
        ulong mask = 0;
        for (int i = start; i < end; i++)
        {
            mask |= 1UL << i;
        }
        return mask;
    }

    private static ulong BuildSpillPhysicalNoCore0Mask()
    {
        int start = s_topology.SpilloverPhysicalStartIndex;
        int end = Math.Min(MaxWorkers, Math.Min(s_topology.WorkerSlots.Length, start + s_topology.SpilloverPhysicalCount));
        ulong mask = 0;
        for (int i = start; i < end; i++)
        {
            if (!s_topology.WorkerSlots[i].IsCoreZero)
            {
                mask |= 1UL << i;
            }
        }
        return mask;
    }

    private static ulong BuildSpillAllNoCore0Mask()
    {
        int start = s_topology.SpilloverPhysicalStartIndex;
        int end = Math.Min(MaxWorkers, s_topology.WorkerSlots.Length);
        ulong mask = 0;
        for (int i = start; i < end; i++)
        {
            if (!s_topology.WorkerSlots[i].IsCoreZero)
            {
                mask |= 1UL << i;
            }
        }
        return mask;
    }

    private static ulong BuildAllNoCore0Mask()
    {
        int end = Math.Min(MaxWorkers, s_topology.WorkerSlots.Length);
        ulong mask = 0;
        for (int i = 0; i < end; i++)
        {
            if (!s_topology.WorkerSlots[i].IsCoreZero)
            {
                mask |= 1UL << i;
            }
        }
        return mask;
    }

    /// <summary>Diagnostic snapshot for verifying L3 topology confinement and dynamic adaptation.</summary>
    internal readonly record struct DispatchDecision(
        int TotalShards,
        bool ConfinedToLastL3,
        bool SpilloverTriggeredByContention,
        int ActiveCallers,
        int WorkerStartIndex,
        int WorkerEndIndex);

    /// <summary>
    /// Computes the hardware- and load-adapted shard placement for a fill of <paramref name="totalUnits"/>
    /// rows/groups and estimated <paramref name="workUnits"/> compute work.
    /// </summary>
    internal static DispatchDecision PlanDispatch(int totalUnits, long workUnits, int activeCallers)
    {
        HardwareTopology topo = s_topology;
        if (totalUnits <= 1 || topo.TotalLogicalThreads <= 1)
        {
            return new DispatchDecision(1, false, false, activeCallers, 0, 0);
        }

        // Leave Core 0 (DPCs/IRQs/background OS tasks) untouched on systems with >= 4 physical cores,
        // and prefer physical cores for AVX2 SIMD compute unless the fill is massive.
        int nonCore0Physical = topo.TotalPhysicalCores >= 4 ? topo.TotalPhysicalCores - 1 : topo.TotalPhysicalCores;
        int maxLogicalNoCore0 = topo.TotalLogicalThreads >= 4 ? topo.TotalLogicalThreads - 2 : topo.TotalLogicalThreads;

        // Dynamic caller-concurrency adaptation: divide available threads across concurrent callers
        // so parallel chunk generators all run wide in parallel without oversubscribing Core 0.
        int hardwareBudget = maxLogicalNoCore0;
        if (activeCallers > 1)
        {
            int perCaller = Math.Max(1, maxLogicalNoCore0 / activeCallers);
            if (perCaller <= 1)
            {
                return new DispatchDecision(1, false, false, activeCallers, 0, 0);
            }
            hardwareBudget = Math.Min(hardwareBudget, perCaller);
        }

        // Scale desired shards smoothly with work cost so tiny fills avoid unnecessary wakeups
        // while larger fills saturate available cores.
        const long WorkUnitsPerShard = 16_000;
        int desiredShards = (int)Math.Clamp(workUnits / WorkUnitsPerShard, 1, Math.Min(totalUnits, hardwareBudget));
        if (desiredShards <= 1)
        {
            return new DispatchDecision(1, false, false, activeCallers, 0, 0);
        }

        // Prefer physical cores (excluding Core 0) for single-caller fills to eliminate SMT straggler jitter
        // under host load; unlock SMT on massive multi-million-sample fills or multi-caller L3 slices.
        int physLimit = Math.Min(nonCore0Physical, hardwareBudget);
        const long SmtWorkThreshold = 4_000_000;
        if (workUnits < SmtWorkThreshold && activeCallers == 1 && desiredShards > physLimit)
        {
            desiredShards = physLimit;
        }

        // L3 Cache Domain Placement (PAR-05b):
        // Confine shard threads to the last L3 domain when it has enough logical threads
        // (BitOperations.PopCount(lastL3Mask) >= shardCount) and external load has not saturated it.
        int lastL3Physical = topo.LastL3PhysicalSlotCount;
        int lastL3Logical = topo.LastL3LogicalSlotCount;
        bool contended = s_lastL3Contended && topo.HasMultipleL3Domains;

        // Spill across L3 domains' physical cores when heavy multi-CCD compute exceeds one L3 domain's physical cores.
        bool multiL3HeavySpill = topo.HasMultipleL3Domains
            && desiredShards > lastL3Physical
            && workUnits >= 200_000;

        if (!contended && !multiL3HeavySpill && topo.CanConfineToLastL3(desiredShards))
        {
            int helpers = Math.Min(desiredShards - 1, Math.Min(lastL3Logical, physLimit));
            if (helpers <= 0)
            {
                return new DispatchDecision(1, true, false, activeCallers, 0, 0);
            }
            return new DispatchDecision(helpers + 1, ConfinedToLastL3: true, SpilloverTriggeredByContention: false, activeCallers, 0, helpers);
        }

        if (contended && !multiL3HeavySpill && topo.SpilloverPhysicalCount > 0)
        {
            // Last L3 is externally loaded on a moderate fill: spill cleanly onto unloaded spillover L3 (excluding Core 0).
            int start = topo.SpilloverPhysicalStartIndex;
            int spillAvail = BitOperations.PopCount(s_spillAllNoCore0Mask);
            int avail = Math.Min(Math.Max(1, spillAvail), desiredShards - 1);
            if (avail > 0)
            {
                return new DispatchDecision(avail + 1, ConfinedToLastL3: false, SpilloverTriggeredByContention: true, activeCallers, start, start + avail);
            }
        }

        int totalHelpers = Math.Min(desiredShards - 1, Math.Min(s_workers.Length, hardwareBudget - 1));
        return new DispatchDecision(
            totalHelpers + 1,
            ConfinedToLastL3: !topo.HasMultipleL3Domains,
            SpilloverTriggeredByContention: contended,
            activeCallers,
            0,
            totalHelpers);
    }

    /// <summary>
    /// Executes <paramref name="totalUnits"/> units of work across hardware- and load-adapted shards,
    /// blocking until every unit is complete. Zero heap allocations per call.
    /// </summary>
    public static void Execute(
        int totalUnits,
        long workUnits,
        delegate*<object?, nint, int, int, void> callback,
        object? target,
        nint statePtr,
        int minChunkSize = 1)
    {
        if (totalUnits <= 0)
        {
            return;
        }

        int effectiveMinChunk = Math.Max(1, minChunkSize);
        int maxChunks = effectiveMinChunk == 1 ? totalUnits : Math.Max(1, totalUnits / effectiveMinChunk);
        if (maxChunks <= 1 || s_topology.TotalLogicalThreads <= 1)
        {
            callback(target, statePtr, 0, totalUnits);
            return;
        }

        int callers = Interlocked.Increment(ref s_activeCallers);
        try
        {
            int effectiveCallers = UpdateAndReadEffectiveCallers(callers);
            DispatchDecision plan = PlanDispatch(maxChunks, workUnits, effectiveCallers);
            if (plan.TotalShards <= 1)
            {
                callback(target, statePtr, 0, totalUnits);
                return;
            }

            int slotIndex = TryAcquireJobSlot();
            if (slotIndex < 0)
            {
                callback(target, statePtr, 0, totalUnits);
                return;
            }

            try
            {
                ExecuteOnSlot(slotIndex, totalUnits, workUnits, plan, callback, target, statePtr, effectiveMinChunk);
            }
            finally
            {
                s_jobTargets[slotIndex] = null;
                Volatile.Write(ref s_jobSlots[slotIndex].Busy, 0);
            }
        }
        finally
        {
            Interlocked.Decrement(ref s_activeCallers);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int UpdateAndReadEffectiveCallers(int liveCallers)
    {
        int peak = Volatile.Read(ref s_recentPeakCallers);
        long now = Stopwatch.GetTimestamp();

        if (liveCallers >= peak)
        {
            if (liveCallers > peak)
            {
                Volatile.Write(ref s_recentPeakCallers, liveCallers);
            }
            Volatile.Write(ref s_recentPeakTimestamp, now);
            return liveCallers;
        }

        if (now - Volatile.Read(ref s_recentPeakTimestamp) >= s_callerDecayTicks)
        {
            Volatile.Write(ref s_recentPeakCallers, liveCallers);
            Volatile.Write(ref s_recentPeakTimestamp, now);
            return liveCallers;
        }

        return peak;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int TryAcquireJobSlot()
    {
        for (int i = 0; i < MaxJobSlots; i++)
        {
            if (Volatile.Read(ref s_jobSlots[i].Busy) == 0
                && Interlocked.CompareExchange(ref s_jobSlots[i].Busy, 1, 0) == 0)
            {
                return i;
            }
        }
        return -1;
    }

    /// <summary>
    /// Lock-free claims up to <paramref name="desiredHelpers"/> currently free worker slots in topology
    /// preference order: (1) Last L3 physical cores (when uncontended), (2) Spillover L3 physical cores
    /// (excluding Core 0), (3) Spillover L3 SMT / Last L3 SMT when needed.
    /// </summary>
    private static ulong ClaimWorkers(int desiredHelpers, DispatchDecision plan, long workUnits)
    {
        if (desiredHelpers <= 0 || s_workers.Length == 0)
        {
            return 0;
        }

        bool contended = plan.SpilloverTriggeredByContention;
        bool confinedLastL3 = plan.ConfinedToLastL3;
        bool concurrentMultiCaller = plan.ActiveCallers > 1;
        bool allowSmt = contended || concurrentMultiCaller || workUnits >= 4_000_000;

        while (true)
        {
            ulong busy = Volatile.Read(ref s_busyWorkersMask);
            ulong free = ~busy;
            ulong picked = 0;
            int remaining = desiredHelpers;

            if (contended)
            {
                // External load on Last L3: take unloaded spillover L3 physical first, then spillover SMT,
                // and for heavy multi-CCD fills still include remaining Last L3 physical cores for work-stealing.
                picked = PickLowBits(free & s_spillPhysicalNoCore0Mask, remaining, out int taken);
                remaining -= taken;
                if (remaining > 0)
                {
                    ulong extra = PickLowBits((free & s_spillAllNoCore0Mask) & ~picked, remaining, out taken);
                    picked |= extra;
                    remaining -= taken;
                }
                if (remaining > 0 && workUnits >= 200_000)
                {
                    ulong extra = PickLowBits((free & s_lastL3PhysicalMask) & ~picked, remaining, out taken);
                    picked |= extra;
                }
            }
            else if (confinedLastL3 && !concurrentMultiCaller)
            {
                // Strictly confined to Last L3 domain (physical first, then SMT if within LastL3 logical count).
                picked = PickLowBits(free & s_lastL3PhysicalMask, remaining, out int taken);
                remaining -= taken;
                if (remaining > 0)
                {
                    ulong extra = PickLowBits((free & s_lastL3AllMask) & ~picked, remaining, out taken);
                    picked |= extra;
                    remaining -= taken;
                }
            }
            else if (concurrentMultiCaller)
            {
                // Multiple concurrent chunk callers: keep each caller L3-local!
                // Prefer one L3 domain (physical cores first, then that domain's SMT siblings) before splitting across CCDs.
                ulong freeLastAll = free & s_lastL3AllMask;
                ulong freeSpillAll = free & s_spillAllNoCore0Mask;
                ulong freeLastPhys = free & s_lastL3PhysicalMask;
                ulong freeSpillPhys = free & s_spillPhysicalNoCore0Mask;

                if (BitOperations.PopCount(freeLastAll) >= remaining && BitOperations.PopCount(freeLastPhys) >= BitOperations.PopCount(freeSpillPhys))
                {
                    picked = PickLowBits(freeLastPhys, remaining, out int taken);
                    remaining -= taken;
                    if (remaining > 0)
                        picked |= PickLowBits(freeLastAll & ~picked, remaining, out _);
                }
                else if (BitOperations.PopCount(freeSpillAll) >= remaining)
                {
                    picked = PickLowBits(freeSpillPhys, remaining, out int taken);
                    remaining -= taken;
                    if (remaining > 0)
                        picked |= PickLowBits(freeSpillAll & ~picked, remaining, out _);
                }
                else
                {
                    picked = PickLowBits(freeLastPhys, remaining, out int taken);
                    remaining -= taken;
                    if (remaining > 0) { picked |= PickLowBits(freeSpillPhys, remaining, out taken); remaining -= taken; }
                    if (remaining > 0) { picked |= PickLowBits((free & s_allNoCore0Mask) & ~picked, remaining, out _); }
                }
            }
            else
            {
                // Heavy single-caller multi-CCD fill: take Last L3 physical + spillover L3 physical (no Core 0).
                picked = PickLowBits(free & s_lastL3PhysicalMask, remaining, out int taken);
                remaining -= taken;
                if (remaining > 0)
                {
                    ulong extra = PickLowBits(free & s_spillPhysicalNoCore0Mask, remaining, out taken);
                    picked |= extra;
                    remaining -= taken;
                }
                if (remaining > 0 && allowSmt)
                {
                    ulong extra = PickLowBits((free & s_allNoCore0Mask) & ~picked, remaining, out taken);
                    picked |= extra;
                }
            }

            if (picked == 0)
            {
                return 0;
            }

            if (Interlocked.CompareExchange(ref s_busyWorkersMask, busy | picked, busy) == busy)
            {
                return picked;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong PickLowBits(ulong available, int count, out int taken)
    {
        ulong result = 0;
        int n = 0;
        while (available != 0 && n < count)
        {
            ulong bit = available & (0UL - available);
            result |= bit;
            available ^= bit;
            n++;
        }
        taken = n;
        return result;
    }

    private static void ExecuteOnSlot(
        int slotIndex,
        int totalUnits,
        long workUnits,
        DispatchDecision plan,
        delegate*<object?, nint, int, int, void> callback,
        object? target,
        nint statePtr,
        int minChunkSize)
    {
        int desiredHelpers = plan.TotalShards - 1;
        ulong claimedMask = ClaimWorkers(desiredHelpers, plan, workUnits);
        if (claimedMask == 0)
        {
            callback(target, statePtr, 0, totalUnits);
            return;
        }

        int helperCount = BitOperations.PopCount(claimedMask);
        EnsureWorkersStarted(claimedMask);

        // Dynamic chunking (~8 chunks/shard when rows permit) minimizes tail straggler wait
        // while absorbing preemption and keeping atomic claim overhead negligible.
        // For stencil/halo band fills (minChunkSize > 1), use coarse balanced bands so each worker
        // amortizes Z-slab/Y-plane setup instead of recomputing halo planes every 1-2 rows.
        int shards = helperCount + 1;
        int chunkSize;
        if (minChunkSize > 1)
        {
            int targetChunks = totalUnits > shards * minChunkSize * 2 ? shards * 2 : shards;
            chunkSize = Math.Max(minChunkSize, (totalUnits + targetChunks - 1) / targetChunks);
        }
        else
        {
            int targetChunks = totalUnits >= shards * 16 ? shards * 8 : Math.Min(totalUnits, shards * 4);
            chunkSize = Math.Max(1, (totalUnits + targetChunks - 1) / targetChunks);
        }

        ref JobState job = ref s_jobSlots[slotIndex];
        s_jobExceptions[slotIndex] = null;
        s_jobTargets[slotIndex] = target;
        job.Callback = callback;
        job.StatePtr = statePtr;
        job.TotalUnits = totalUnits;
        job.ChunkSize = chunkSize;
        job.NextUnit = 0;

        long nextGen = Interlocked.Increment(ref s_generation);
        long dispatchedVal = (nextGen << 2) | PhaseDispatched;
        long doneVal = (nextGen << 2) | PhaseDone;

        // Dispatch strictly to our claimed workers using per-worker Dekker-fenced state words.
        ulong dispatchBits = claimedMask;
        while (dispatchBits != 0)
        {
            int w = BitOperations.TrailingZeroCount(dispatchBits);
            dispatchBits &= dispatchBits - 1;
            s_wakeStates[w].JobSlotIndex = slotIndex;
            DispatchWorker(w, dispatchedVal);
        }

        // Caller thread executes chunks alongside helpers (zero wasted caller thread).
        int callerUnits = 0;
        try
        {
            while (true)
            {
                int start = Interlocked.Add(ref job.NextUnit, chunkSize) - chunkSize;
                if (start >= totalUnits) break;
                int count = Math.Min(chunkSize, totalUnits - start);
                callback(target, statePtr, start, count);
                callerUnits += count;
            }
        }
        catch (Exception ex)
        {
            Interlocked.CompareExchange(ref s_jobExceptions[slotIndex], ex, null);
        }

        // Drain claimed workers: lock-free cancel any sleeping/preempted worker that never entered
        // the job, and wait WITHOUT Thread.Sleep(1) only for workers currently executing a chunk.
        int lastL3Dispatched = 0;
        int lastL3Cancelled = 0;
        int lastL3SlowWaits = 0;
        int spillSlowWaits = 0;

        ulong drainBits = claimedMask;
        while (drainBits != 0)
        {
            int w = BitOperations.TrailingZeroCount(drainBits);
            drainBits &= drainBits - 1;
            bool isLastL3 = ((1UL << w) & s_lastL3AllMask) != 0;
            if (isLastL3) lastL3Dispatched++;

            int status = DrainWorker(w, dispatchedVal, doneVal);
            if (status == 1)
            {
                if (isLastL3) lastL3Cancelled++;
            }
            else if (status == 2)
            {
                if (isLastL3) lastL3SlowWaits++;
                else spillSlowWaits++;
            }
        }

        // Release our claimed worker slots lock-free.
        Interlocked.And(ref s_busyWorkersMask, ~claimedMask);

        // Update dynamic external-load contention feedback with hysteresis (single-caller regime).
        if (s_topology.HasMultipleL3Domains && plan.ActiveCallers == 1 && helperCount >= 2 && totalUnits >= helperCount * 2)
        {
            UpdateContentionFeedback(plan, totalUnits, callerUnits, lastL3Dispatched, lastL3Cancelled, lastL3SlowWaits, spillSlowWaits);
        }

        Exception? captured = s_jobExceptions[slotIndex];
        if (captured is not null)
        {
            s_jobExceptions[slotIndex] = null;
            ExceptionDispatchInfo.Throw(captured);
        }
    }

    /// <returns>0 = completed cleanly, 1 = cancelled before starting, 2 = completed after prolonged wait (preempted/contended).</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int DrainWorker(int workerIndex, long dispatchedVal, long doneVal)
    {
        long cur = Volatile.Read(ref s_wakeStates[workerIndex].GenState);
        if (cur == doneVal)
        {
            return 0;
        }

        if (cur == dispatchedVal)
        {
            // Lock-free cancellation: if CAS succeeds, this worker never entered the job for this
            // generation and will never touch the stack-pinned state. Zero waiting!
            if (Interlocked.CompareExchange(ref s_wakeStates[workerIndex].GenState, doneVal, dispatchedVal) == dispatchedVal)
            {
                return 1;
            }
        }

        // Worker is actively executing a chunk: spin/yield without ever calling Thread.Sleep(1).
        SpinWait spin = default;
        int spins = 0;
        long waitStart = 0;
        while (Volatile.Read(ref s_wakeStates[workerIndex].GenState) != doneVal)
        {
            spin.SpinOnce(sleep1Threshold: -1);
            if (++spins == 64)
            {
                waitStart = Stopwatch.GetTimestamp();
            }
        }

        return waitStart != 0 && (Stopwatch.GetTimestamp() - waitStart) >= s_slowWaitTicks ? 2 : 0;
    }

    private static void UpdateContentionFeedback(
        DispatchDecision plan,
        int totalUnits,
        int callerUnits,
        int lastL3Dispatched,
        int lastL3Cancelled,
        int lastL3SlowWaits,
        int spillSlowWaits)
    {
        if (!plan.SpilloverTriggeredByContention && lastL3Dispatched >= 2)
        {
            bool starved = (lastL3Cancelled * 2 >= lastL3Dispatched)
                || (lastL3SlowWaits >= 3 && lastL3SlowWaits >= spillSlowWaits + 2)
                || (plan.ConfinedToLastL3 && lastL3Dispatched >= 3 && callerUnits * 2 > totalUnits);

            if (starved)
            {
                int score = Math.Min(12, s_lastL3ContentionScore + 2);
                s_lastL3ContentionScore = score;
                if (score >= 4)
                {
                    s_lastL3Contended = true;
                }
            }
            else if (s_lastL3ContentionScore > 0)
            {
                s_lastL3ContentionScore--;
            }
        }
        else if (plan.SpilloverTriggeredByContention)
        {
            int score = s_lastL3ContentionScore - 1;
            s_lastL3ContentionScore = Math.Max(0, score);
            if (score <= 0)
            {
                s_lastL3Contended = false;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DispatchWorker(int workerIndex, long dispatchedVal)
    {
        // Full store-load fence pairs with WorkerLoop's Interlocked.Exchange(SleepState, WorkerSleeping)
        // to make lost wakeups mathematically impossible.
        Interlocked.Exchange(ref s_wakeStates[workerIndex].GenState, dispatchedVal);

        if (Volatile.Read(ref s_wakeStates[workerIndex].SleepState) == WorkerSleeping)
        {
            if (Interlocked.CompareExchange(ref s_wakeStates[workerIndex].SleepState, WorkerWaking, WorkerSleeping) == WorkerSleeping)
            {
                s_workers[workerIndex].WakeEvent.Set();
            }
        }
    }

    private static void EnsureWorkersStarted(ulong claimedMask)
    {
        if ((Volatile.Read(ref s_startedWorkersMask) & claimedMask) == claimedMask)
        {
            return;
        }

        lock (s_startLock)
        {
            ulong missing = claimedMask & ~s_startedWorkersMask;
            while (missing != 0)
            {
                int i = BitOperations.TrailingZeroCount(missing);
                missing &= missing - 1;
                if (i >= s_workers.Length)
                {
                    break;
                }

                if (s_wakeStates[i].Started == 0)
                {
                    WorkerEntry entry = s_workers[i];
                    s_wakeStates[i].GenState = 0;
                    s_wakeStates[i].SleepState = WorkerSpinning;
                    Thread thread = new(WorkerLoop)
                    {
                        Name = $"FastNoise-L3D{entry.Placement.DomainIndex}-{(entry.Placement.IsPhysical ? "P" : "S")}{i}",
                        IsBackground = true,
                    };
                    entry.Thread = thread;
                    s_wakeStates[i].Started = 1;
                    thread.Start(entry);
                }

                s_startedWorkersMask |= 1UL << i;
            }
        }
    }

    private static void WorkerLoop(object? obj)
    {
        WorkerEntry entry = (WorkerEntry)obj!;
        int id = entry.SlotIndex;

        // Confine this dedicated background shard thread to its assigned L3 cache domain mask.
        if (s_topology.SupportsAffinity)
        {
            HardwareTopology.TrySetCurrentThreadAffinity(entry.Placement.Group, entry.Placement.AffinityMask);
        }

        long seenGen = 0;
        long lastWorkTimestamp = Stopwatch.GetTimestamp();
        int spinIters = 0;

        while (true)
        {
            long gs = Volatile.Read(ref s_wakeStates[id].GenState);
            long gen = gs >> 2;
            long phase = gs & 3;

            if (gen == seenGen || phase != PhaseDispatched)
            {
                if ((++spinIters & 15) != 0 || Stopwatch.GetTimestamp() - lastWorkTimestamp < s_workerSpinTicks)
                {
                    Thread.SpinWait(64);
                    continue;
                }

                // Full fence before re-checking GenState guarantees zero lost wakeups.
                Interlocked.Exchange(ref s_wakeStates[id].SleepState, WorkerSleeping);
                gs = Volatile.Read(ref s_wakeStates[id].GenState);
                gen = gs >> 2;
                phase = gs & 3;
                if (gen == seenGen || phase != PhaseDispatched)
                {
                    entry.WakeEvent.WaitOne();
                    Volatile.Write(ref s_wakeStates[id].SleepState, WorkerSpinning);
                    lastWorkTimestamp = Stopwatch.GetTimestamp();
                    spinIters = 0;
                    continue;
                }

                Volatile.Write(ref s_wakeStates[id].SleepState, WorkerSpinning);
            }

            long runningVal = (gen << 2) | PhaseRunning;
            if (Interlocked.CompareExchange(ref s_wakeStates[id].GenState, runningVal, gs) != gs)
            {
                // Caller already completed all work and cancelled this generation. Do not touch job state.
                seenGen = gen;
                spinIters = 0;
                continue;
            }

            seenGen = gen;
            lastWorkTimestamp = Stopwatch.GetTimestamp();
            spinIters = 0;

            int slotIndex = s_wakeStates[id].JobSlotIndex;
            ref JobState job = ref s_jobSlots[slotIndex];
            int totalUnits = job.TotalUnits;
            int chunkSize = job.ChunkSize;
            delegate*<object?, nint, int, int, void> callback = job.Callback;
            object? target = s_jobTargets[slotIndex];
            nint statePtr = job.StatePtr;

            try
            {
                while (true)
                {
                    int start = Interlocked.Add(ref job.NextUnit, chunkSize) - chunkSize;
                    if (start >= totalUnits) break;
                    int count = Math.Min(chunkSize, totalUnits - start);
                    callback(target, statePtr, start, count);
                }
            }
            catch (Exception ex)
            {
                Interlocked.CompareExchange(ref s_jobExceptions[slotIndex], ex, null);
            }
            finally
            {
                // Release store publishes every destination write before caller observes PhaseDone.
                Volatile.Write(ref s_wakeStates[id].GenState, (gen << 2) | PhaseDone);
            }
        }
    }
}
