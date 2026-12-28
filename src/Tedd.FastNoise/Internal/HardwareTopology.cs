using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Tedd.FastNoise.Internal;

/// <summary>
/// Runtime CPU cache and core topology discovered from the operating system.
/// </summary>
/// <remarks>
/// <para>
/// Discovers L3 (LLC) cache domains via Windows <c>GetLogicalProcessorInformationEx(RelationCache)</c>
/// (with <c>RelationProcessorCore</c> for physical cores, SMT siblings, and hybrid P/E-core efficiency
/// classes) or Linux <c>/sys/devices/system/cpu</c> sysfs topology, intersected with the process's
/// effective affinity mask.
/// </para>
/// <para>
/// Never hardcodes core counts or fixed masks; degrades cleanly to an unpinned single-domain fallback
/// when OS topology queries are unavailable or restricted.
/// </para>
/// </remarks>
internal sealed partial class HardwareTopology
{
    internal readonly record struct L3Domain(
        int Index,
        ushort Group,
        nuint LogicalMask,
        nuint PhysicalMask,
        nuint SmtMask,
        int LogicalCount,
        int PhysicalCount,
        uint CacheSizeBytes,
        bool ContainsCoreZero,
        byte MaxEfficiencyClass);

    internal readonly record struct CoreSlot(
        ushort Group,
        nuint AffinityMask,
        int DomainIndex,
        bool IsPhysical,
        bool IsCoreZero,
        byte EfficiencyClass);

    public static HardwareTopology Current { get; } = Discover();

    public L3Domain[] L3Domains { get; }

    public L3Domain LastL3 => L3Domains[^1];

    public int TotalLogicalThreads { get; }

    public int TotalPhysicalCores { get; }

    public bool SupportsAffinity { get; }

    public bool HasMultipleL3Domains => L3Domains.Length > 1;

    public bool IsHybrid { get; }

    public nuint ProcessAffinityMaskGroup0 { get; }

    /// <summary>
    /// Dedicated worker placement slots ordered for zero-syscall dynamic activation:
    /// slots <c>[0 .. LastL3.LogicalCount - 1]</c> live strictly inside <see cref="LastL3"/>
    /// (physical cores first, then SMT siblings), followed by other L3 domains' physical cores
    /// (excluding Core 0 first, Core 0 last), then other L3 domains' SMT siblings.
    /// </summary>
    public CoreSlot[] WorkerSlots { get; }

    /// <summary>Bitmask of slots belonging strictly to <see cref="LastL3"/> (physical + SMT).</summary>
    public int LastL3PhysicalSlotCount { get; }

    /// <summary>Total slots belonging strictly to <see cref="LastL3"/>.</summary>
    public int LastL3LogicalSlotCount { get; }

    /// <summary>Index in <see cref="WorkerSlots"/> where non-LastL3 physical slots start.</summary>
    public int SpilloverPhysicalStartIndex { get; }

    /// <summary>Number of non-LastL3 physical slots.</summary>
    public int SpilloverPhysicalCount { get; }

    private HardwareTopology(
        L3Domain[] domains,
        bool supportsAffinity,
        bool isHybrid,
        nuint processMaskGroup0)
    {
        L3Domains = domains;
        SupportsAffinity = supportsAffinity;
        IsHybrid = isHybrid;
        ProcessAffinityMaskGroup0 = processMaskGroup0;

        int totalLogical = 0;
        int totalPhysical = 0;
        for (int i = 0; i < domains.Length; i++)
        {
            totalLogical += domains[i].LogicalCount;
            totalPhysical += domains[i].PhysicalCount;
        }

        TotalLogicalThreads = Math.Max(1, totalLogical);
        TotalPhysicalCores = Math.Max(1, totalPhysical);

        // Build ordered placement slots.
        List<CoreSlot> slots = new(TotalLogicalThreads);
        L3Domain last = domains[^1];

        // 1. Last L3 physical cores (confined to last L3 physical mask: zero Core 0 DPCs, zero cross-CCD, zero SMT contention).
        nuint lastPhysMask = last.PhysicalMask != 0 ? last.PhysicalMask : last.LogicalMask;
        int lastPhysCount = last.PhysicalCount > 0 ? last.PhysicalCount : last.LogicalCount;
        for (int i = 0; i < lastPhysCount; i++)
        {
            slots.Add(new CoreSlot(last.Group, lastPhysMask, last.Index, IsPhysical: true, IsCoreZero: false, last.MaxEfficiencyClass));
        }

        LastL3PhysicalSlotCount = slots.Count;

        // 2. Last L3 SMT threads (confined to last L3 logical mask: still 100% within last L3 domain).
        int lastSmtCount = Math.Max(0, last.LogicalCount - lastPhysCount);
        for (int i = 0; i < lastSmtCount; i++)
        {
            slots.Add(new CoreSlot(last.Group, last.LogicalMask, last.Index, IsPhysical: false, IsCoreZero: false, last.MaxEfficiencyClass));
        }

        LastL3LogicalSlotCount = slots.Count;
        SpilloverPhysicalStartIndex = slots.Count;

        // 3. Other L3 domains' physical cores (highest domain index down to 0, excluding Core 0 first, Core 0 last).
        bool hasCoreZeroSlot = false;
        CoreSlot coreZeroSlot = default;

        for (int d = domains.Length - 2; d >= 0; d--)
        {
            L3Domain dom = domains[d];
            nuint physMask = dom.PhysicalMask != 0 ? dom.PhysicalMask : dom.LogicalMask;
            nuint physNoCore0 = dom.Group == 0 ? (physMask & ~(nuint)1) : physMask;
            int nonZeroCount = BitOperations.PopCount(physNoCore0);

            for (int i = 0; i < nonZeroCount; i++)
            {
                slots.Add(new CoreSlot(dom.Group, physNoCore0, dom.Index, IsPhysical: true, IsCoreZero: false, dom.MaxEfficiencyClass));
            }

            if (dom.Group == 0 && (physMask & 1) != 0)
            {
                hasCoreZeroSlot = true;
                coreZeroSlot = new CoreSlot(dom.Group, physMask, dom.Index, IsPhysical: true, IsCoreZero: true, dom.MaxEfficiencyClass);
            }
        }

        if (hasCoreZeroSlot)
        {
            slots.Add(coreZeroSlot);
        }

        SpilloverPhysicalCount = slots.Count - SpilloverPhysicalStartIndex;

        // 4. Other L3 domains' SMT siblings (confined to each domain's logical mask).
        for (int d = domains.Length - 2; d >= 0; d--)
        {
            L3Domain dom = domains[d];
            int smtCount = Math.Max(0, dom.LogicalCount - dom.PhysicalCount);
            nuint mask = dom.Group == 0 && (dom.LogicalMask & ~(nuint)1) != 0
                ? (dom.LogicalMask & ~(nuint)1)
                : dom.LogicalMask;

            for (int i = 0; i < smtCount; i++)
            {
                slots.Add(new CoreSlot(dom.Group, mask, dom.Index, IsPhysical: false, IsCoreZero: false, dom.MaxEfficiencyClass));
            }
        }

        WorkerSlots = slots.ToArray();
    }

    /// <summary>
    /// True when the last L3 domain has enough logical threads to host <paramref name="shardCount"/> shards
    /// without crossing into another L3 domain.
    /// </summary>
    public bool CanConfineToLastL3(int shardCount)
        => SupportsAffinity && BitOperations.PopCount(LastL3.LogicalMask) >= shardCount;

    /// <summary>Applies thread group affinity for a dedicated worker thread. Never call on ThreadPool or user threads.</summary>
    public static bool TrySetCurrentThreadAffinity(ushort group, nuint mask)
    {
        if (mask == 0)
        {
            return false;
        }

        if (OperatingSystem.IsWindows())
        {
            GROUP_AFFINITY aff = new() { Mask = mask, Group = group };
            return SetThreadGroupAffinity(GetCurrentThread(), in aff, out _);
        }

        if (OperatingSystem.IsLinux() && group == 0)
        {
            return TrySetLinuxThreadAffinity(mask);
        }

        return false;
    }

    private static HardwareTopology Discover()
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                HardwareTopology? win = TryDiscoverWindows();
                if (win is not null)
                {
                    return win;
                }
            }
            else if (OperatingSystem.IsLinux())
            {
                HardwareTopology? linux = TryDiscoverLinux();
                if (linux is not null)
                {
                    return linux;
                }
            }
        }
        catch
        {
            // Fall back cleanly on sandboxed or restricted environments.
        }

        return CreateFallback();
    }

    private static HardwareTopology CreateFallback()
    {
        int count = Math.Max(1, Environment.ProcessorCount);
        nuint mask = count >= IntPtr.Size * 8 ? ~((nuint)0) : (((nuint)1 << count) - 1);
        L3Domain fallback = new(
            Index: 0,
            Group: 0,
            LogicalMask: mask,
            PhysicalMask: mask,
            SmtMask: 0,
            LogicalCount: count,
            PhysicalCount: count,
            CacheSizeBytes: 0,
            ContainsCoreZero: true,
            MaxEfficiencyClass: 0);

        return new HardwareTopology([fallback], supportsAffinity: false, isHybrid: false, processMaskGroup0: mask);
    }

    // ---- Windows Discovery via GetLogicalProcessorInformationEx ----

    private const int RelationProcessorCore = 0;
    private const int RelationCache = 2;
    private const int ErrorInsufficientBuffer = 122;

    [StructLayout(LayoutKind.Sequential)]
    private struct GROUP_AFFINITY
    {
        public nuint Mask;
        public ushort Group;
        public ushort Reserved0;
        public ushort Reserved1;
        public ushort Reserved2;
    }

    private readonly record struct RawCore(ushort Group, nuint Mask, byte EfficiencyClass);
    private readonly record struct RawL3(ushort Group, nuint Mask, uint CacheSizeBytes);

    private static unsafe HardwareTopology? TryDiscoverWindows()
    {
        // Query process allowed affinity mask (group 0) and group count.
        nuint processMask0 = ~((nuint)0);
        bool singleGroup = true;
        ushort groupCount = 0;
        if (!GetProcessGroupAffinity(GetCurrentProcess(), ref groupCount, null) && groupCount > 1)
        {
            singleGroup = false;
        }

        if (singleGroup && GetProcessAffinityMask(GetCurrentProcess(), out nuint procMask, out _))
        {
            processMask0 = procMask;
        }

        List<RawCore> cores = ReadWindowsCores();
        List<RawL3> l3s = ReadWindowsL3Caches();

        if (l3s.Count == 0)
        {
            // Single unified domain synthesized from cores.
            if (cores.Count == 0)
            {
                return null;
            }

            Dictionary<ushort, nuint> groupMasks = [];
            foreach (RawCore c in cores)
            {
                nuint allowed = singleGroup && c.Group == 0 ? (c.Mask & processMask0) : c.Mask;
                if (allowed == 0) continue;
                groupMasks[c.Group] = groupMasks.TryGetValue(c.Group, out nuint cur) ? (cur | allowed) : allowed;
            }

            foreach (KeyValuePair<ushort, nuint> kv in groupMasks)
            {
                l3s.Add(new RawL3(kv.Key, kv.Value, 0));
            }
        }

        // Detect hybrid P-core / E-core topology (heterogeneous EfficiencyClass).
        byte globalMinEff = byte.MaxValue;
        byte globalMaxEff = 0;
        foreach (RawCore c in cores)
        {
            if (c.EfficiencyClass < globalMinEff) globalMinEff = c.EfficiencyClass;
            if (c.EfficiencyClass > globalMaxEff) globalMaxEff = c.EfficiencyClass;
        }
        bool isHybrid = cores.Count > 0 && globalMaxEff > globalMinEff;

        // Deduplicate and intersect L3 domains with process affinity.
        List<(ushort Group, nuint Mask, uint CacheSize)> uniqueL3 = [];
        HashSet<(ushort, nuint)> seen = [];
        foreach (RawL3 raw in l3s)
        {
            nuint effective = singleGroup && raw.Group == 0 ? (raw.Mask & processMask0) : raw.Mask;
            if (effective == 0)
            {
                continue;
            }

            if (seen.Add((raw.Group, effective)))
            {
                uniqueL3.Add((raw.Group, effective, raw.CacheSizeBytes));
            }
        }

        if (uniqueL3.Count == 0)
        {
            return null;
        }

        // Sort deterministically by (Group, lowest set bit) so index 0 holds Core 0 and index [^1] is the last L3 domain.
        uniqueL3.Sort(static (a, b) =>
        {
            int g = a.Group.CompareTo(b.Group);
            return g != 0 ? g : BitOperations.TrailingZeroCount(a.Mask).CompareTo(BitOperations.TrailingZeroCount(b.Mask));
        });

        L3Domain[] domains = new L3Domain[uniqueL3.Count];
        for (int i = 0; i < uniqueL3.Count; i++)
        {
            (ushort group, nuint logicalMask, uint cacheSize) = uniqueL3[i];

            // Compute physical mask within this L3 domain (prioritizing highest-efficiency P-cores on hybrid CPUs).
            byte domMaxEff = 0;
            bool hasHybridInDom = false;
            byte domMinEff = byte.MaxValue;

            foreach (RawCore core in cores)
            {
                if (core.Group != group) continue;
                if ((core.Mask & logicalMask) == 0) continue;
                if (core.EfficiencyClass > domMaxEff) domMaxEff = core.EfficiencyClass;
                if (core.EfficiencyClass < domMinEff) domMinEff = core.EfficiencyClass;
            }
            hasHybridInDom = domMaxEff > domMinEff;

            nuint physicalMask = 0;
            nuint smtMask = 0;
            nuint pCoreLogicalMask = 0;

            foreach (RawCore core in cores)
            {
                if (core.Group != group) continue;
                nuint overlap = core.Mask & logicalMask;
                if (overlap == 0) continue;

                // Lowest set bit of the core's overlap represents one physical core thread.
                nuint lowestBit = overlap & (nuint)(0 - (nint)overlap);
                nuint siblingBits = overlap & ~lowestBit;

                if (hasHybridInDom)
                {
                    if (core.EfficiencyClass == domMaxEff)
                    {
                        physicalMask |= lowestBit;
                        pCoreLogicalMask |= overlap;
                        smtMask |= siblingBits;
                    }
                    else
                    {
                        // E-cores treated as overflow threads after P-cores so compute shards never get pinned onto E-cores first.
                        smtMask |= overlap;
                    }
                }
                else
                {
                    physicalMask |= lowestBit;
                    smtMask |= siblingBits;
                }
            }

            if (physicalMask == 0)
            {
                physicalMask = logicalMask;
                smtMask = 0;
            }

            // On single-L3 hybrid CPUs, prefer P-cores for the primary mask while keeping full LogicalMask for spillover.
            nuint effectivePhysical = hasHybridInDom && uniqueL3.Count == 1 && (physicalMask & ~(nuint)1) != 0
                ? physicalMask
                : physicalMask;

            int logicalCount = BitOperations.PopCount(logicalMask);
            int physicalCount = BitOperations.PopCount(effectivePhysical);

            domains[i] = new L3Domain(
                Index: i,
                Group: group,
                LogicalMask: logicalMask,
                PhysicalMask: effectivePhysical,
                SmtMask: smtMask,
                LogicalCount: logicalCount,
                PhysicalCount: physicalCount,
                CacheSizeBytes: cacheSize,
                ContainsCoreZero: group == 0 && (logicalMask & 1) != 0,
                MaxEfficiencyClass: domMaxEff);
        }

        return new HardwareTopology(domains, supportsAffinity: true, isHybrid: isHybrid, processMaskGroup0: processMask0);
    }

    private static unsafe List<RawCore> ReadWindowsCores()
    {
        List<RawCore> result = [];
        uint len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, null, ref len);
        if (len == 0 || Marshal.GetLastPInvokeError() != ErrorInsufficientBuffer)
        {
            return result;
        }

        byte[] buffer = new byte[len];
        fixed (byte* root = buffer)
        {
            if (!GetLogicalProcessorInformationEx(RelationProcessorCore, root, ref len))
            {
                return result;
            }

            int groupAffinitySize = IntPtr.Size == 8 ? 16 : 12;
            uint offset = 0;
            while (offset + 32 <= len)
            {
                byte* entry = root + offset;
                int relationship = *(int*)entry;
                uint size = *(uint*)(entry + 4);
                if (size < 32 || offset + size > len) break;

                if (relationship == RelationProcessorCore)
                {
                    byte effClass = *(entry + 9);
                    ushort groupCount = *(ushort*)(entry + 30);
                    int count = Math.Max(1, (int)groupCount);
                    byte* groupPtr = entry + 32;
                    for (int g = 0; g < count && (uint)((groupPtr - entry) + groupAffinitySize) <= size; g++)
                    {
                        nuint mask = *(nuint*)groupPtr;
                        ushort group = *(ushort*)(groupPtr + IntPtr.Size);
                        if (mask != 0)
                        {
                            result.Add(new RawCore(group, mask, effClass));
                        }
                        groupPtr += groupAffinitySize;
                    }
                }

                offset += size;
            }
        }

        return result;
    }

    private static unsafe List<RawL3> ReadWindowsL3Caches()
    {
        List<RawL3> result = [];
        uint len = 0;
        GetLogicalProcessorInformationEx(RelationCache, null, ref len);
        if (len == 0 || Marshal.GetLastPInvokeError() != ErrorInsufficientBuffer)
        {
            return result;
        }

        byte[] buffer = new byte[len];
        fixed (byte* root = buffer)
        {
            if (!GetLogicalProcessorInformationEx(RelationCache, root, ref len))
            {
                return result;
            }

            int groupAffinitySize = IntPtr.Size == 8 ? 16 : 12;
            uint offset = 0;
            while (offset + 40 <= len)
            {
                byte* entry = root + offset;
                int relationship = *(int*)entry;
                uint size = *(uint*)(entry + 4);
                if (size < 40 || offset + size > len) break;

                if (relationship == RelationCache)
                {
                    byte level = *(entry + 8);
                    uint cacheSize = *(uint*)(entry + 12);
                    int cacheType = *(int*)(entry + 16); // 0=Unified, 2=Data
                    if (level == 3 && (cacheType == 0 || cacheType == 2))
                    {
                        ushort groupCount = *(ushort*)(entry + 38);
                        int count = groupCount == 0 ? 1 : (int)groupCount;
                        byte* groupPtr = entry + 40;
                        for (int g = 0; g < count && (uint)((groupPtr - entry) + groupAffinitySize) <= size; g++)
                        {
                            nuint mask = *(nuint*)groupPtr;
                            ushort group = *(ushort*)(groupPtr + IntPtr.Size);
                            if (mask != 0)
                            {
                                result.Add(new RawL3(group, mask, cacheSize));
                            }
                            groupPtr += groupAffinitySize;
                        }
                    }
                }

                offset += size;
            }
        }

        return result;
    }

    // ---- Linux Discovery via sysfs ----

    private static HardwareTopology? TryDiscoverLinux()
    {
        const string cpuRoot = "/sys/devices/system/cpu";
        if (!Directory.Exists(cpuRoot))
        {
            return null;
        }

        int maxCpus = Math.Min(IntPtr.Size * 8, Math.Max(1, Environment.ProcessorCount));
        HashSet<nuint> seenDomains = [];
        List<nuint> domainMasks = [];
        nuint physicalAll = 0;

        for (int cpu = 0; cpu < maxCpus; cpu++)
        {
            string l3Path = $"{cpuRoot}/cpu{cpu}/cache/index3/shared_cpu_list";
            if (File.Exists(l3Path))
            {
                nuint mask = ParseCpuList(File.ReadAllText(l3Path), maxCpus);
                if (mask != 0 && seenDomains.Add(mask))
                {
                    domainMasks.Add(mask);
                }
            }

            string sibPath = $"{cpuRoot}/cpu{cpu}/topology/thread_siblings_list";
            if (File.Exists(sibPath))
            {
                nuint sib = ParseCpuList(File.ReadAllText(sibPath), maxCpus);
                if (sib != 0)
                {
                    nuint lowest = sib & (nuint)(0 - (nint)sib);
                    physicalAll |= lowest;
                }
            }
        }

        if (domainMasks.Count == 0)
        {
            return null;
        }

        domainMasks.Sort(static (a, b) => BitOperations.TrailingZeroCount(a).CompareTo(BitOperations.TrailingZeroCount(b)));

        L3Domain[] domains = new L3Domain[domainMasks.Count];
        for (int i = 0; i < domainMasks.Count; i++)
        {
            nuint logical = domainMasks[i];
            nuint phys = (physicalAll & logical) != 0 ? (physicalAll & logical) : logical;
            nuint smt = logical & ~phys;
            domains[i] = new L3Domain(
                Index: i,
                Group: 0,
                LogicalMask: logical,
                PhysicalMask: phys,
                SmtMask: smt,
                LogicalCount: BitOperations.PopCount(logical),
                PhysicalCount: BitOperations.PopCount(phys),
                CacheSizeBytes: 0,
                ContainsCoreZero: (logical & 1) != 0,
                MaxEfficiencyClass: 0);
        }

        nuint fullMask = 0;
        foreach (L3Domain d in domains) fullMask |= d.LogicalMask;
        return new HardwareTopology(domains, supportsAffinity: true, isHybrid: false, processMaskGroup0: fullMask);
    }

    private static nuint ParseCpuList(string text, int maxBits)
    {
        nuint mask = 0;
        foreach (string part in text.Trim().Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            int dash = part.IndexOf('-');
            if (dash < 0)
            {
                if (int.TryParse(part, out int id) && id >= 0 && id < maxBits)
                    mask |= (nuint)1 << id;
            }
            else if (int.TryParse(part.AsSpan(0, dash), out int start) && int.TryParse(part.AsSpan(dash + 1), out int end))
            {
                for (int id = Math.Max(0, start); id <= end && id < maxBits; id++)
                    mask |= (nuint)1 << id;
            }
        }
        return mask;
    }

    private static unsafe bool TrySetLinuxThreadAffinity(nuint mask)
    {
        try
        {
            ulong raw = mask;
            return sched_setaffinity(0, (nuint)sizeof(ulong), &raw) == 0;
        }
        catch
        {
            return false;
        }
    }

    // ---- Native Imports ----

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static unsafe partial bool GetLogicalProcessorInformationEx(
        int relationshipType,
        byte* buffer,
        ref uint returnedLength);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GetProcessAffinityMask(
        nint hProcess,
        out nuint lpProcessAffinityMask,
        out nuint lpSystemAffinityMask);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static unsafe partial bool GetProcessGroupAffinity(
        nint hProcess,
        ref ushort groupCount,
        ushort* groupArray);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool SetThreadGroupAffinity(
        nint hThread,
        in GROUP_AFFINITY groupAffinity,
        out GROUP_AFFINITY previousGroupAffinity);

    [LibraryImport("kernel32.dll")]
    private static partial nint GetCurrentProcess();

    [LibraryImport("kernel32.dll")]
    private static partial nint GetCurrentThread();

    [LibraryImport("libc", SetLastError = true)]
    private static unsafe partial int sched_setaffinity(int pid, nuint cpusetsize, ulong* mask);
}
