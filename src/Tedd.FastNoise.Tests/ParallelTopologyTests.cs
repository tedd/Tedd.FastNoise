using System;
using System.Numerics;
using System.Threading.Tasks;
using Tedd.FastNoise.Internal;

namespace Tedd.FastNoise.Tests;

/// <summary>
/// Verifies runtime L3 cache topology discovery, last-L3 shard confinement rules,
/// dynamic load/caller-concurrency adaptation, and zero-allocation parallel dispatch.
/// </summary>
public sealed class ParallelTopologyTests
{
    [Fact]
    public void HardwareTopology_DiscoversConsistentL3Domains()
    {
        HardwareTopology topo = HardwareTopology.Current;

        Assert.NotEmpty(topo.L3Domains);
        Assert.True(topo.TotalLogicalThreads >= 1);
        Assert.True(topo.TotalPhysicalCores >= 1);
        Assert.True(topo.TotalLogicalThreads >= topo.TotalPhysicalCores);
        Assert.NotEmpty(topo.WorkerSlots);

        foreach (HardwareTopology.L3Domain domain in topo.L3Domains)
        {
            Assert.NotEqual((nuint)0, domain.LogicalMask);
            Assert.Equal(BitOperations.PopCount(domain.LogicalMask), domain.LogicalCount);
            Assert.True(domain.PhysicalCount >= 1 && domain.PhysicalCount <= domain.LogicalCount);
            Assert.Equal((nuint)0, domain.PhysicalMask & ~domain.LogicalMask);

            if (OperatingSystem.IsWindows() && domain.Group == 0 && topo.ProcessAffinityMaskGroup0 != 0)
            {
                Assert.Equal((nuint)0, domain.LogicalMask & ~topo.ProcessAffinityMaskGroup0);
            }
        }

        // Last L3 confinement rule: BitOperations.PopCount(lastL3Mask) >= shardCount
        int lastL3Logical = BitOperations.PopCount(topo.LastL3.LogicalMask);
        if (topo.SupportsAffinity)
        {
            Assert.True(topo.CanConfineToLastL3(1));
            Assert.True(topo.CanConfineToLastL3(lastL3Logical));
            Assert.False(topo.CanConfineToLastL3(lastL3Logical + 1));
        }

        // On multi-L3 systems, the last L3 domain avoids Core 0 when Core 0 belongs to domain 0.
        if (topo.HasMultipleL3Domains && topo.L3Domains[0].ContainsCoreZero)
        {
            Assert.False(topo.LastL3.ContainsCoreZero);
        }
    }

    [Fact]
    public void DynamicDispatch_ConfinesModerateWorkToLastL3AndThrottlesConcurrentCallers()
    {
        HardwareTopology topo = HardwareTopology.Current;
        if (topo.TotalLogicalThreads <= 1)
        {
            return;
        }

        // Tiny work stays inline on caller thread.
        var tiny = NoiseWorkPool.PlanDispatch(totalUnits: 64, workUnits: 1_000, activeCallers: 1);
        Assert.Equal(1, tiny.TotalShards);

        // Moderate work that fits inside LastL3 confines shard threads to LastL3 when affinity is supported.
        if (topo.SupportsAffinity && topo.LastL3LogicalSlotCount >= 2)
        {
            var moderate = NoiseWorkPool.PlanDispatch(totalUnits: 64, workUnits: 80_000, activeCallers: 1);
            Assert.True(moderate.TotalShards >= 2);
            Assert.True(moderate.TotalShards <= topo.LastL3LogicalSlotCount + 1);
            Assert.True(moderate.ConfinedToLastL3);
            Assert.True(moderate.WorkerEndIndex <= topo.LastL3LogicalSlotCount);
        }

        // High concurrent caller count dynamically throttles down to prevent nested oversubscription.
        var saturated = NoiseWorkPool.PlanDispatch(
            totalUnits: 256,
            workUnits: 2_000_000,
            activeCallers: Math.Max(2, topo.TotalPhysicalCores));
        Assert.Equal(1, saturated.TotalShards);
    }

    [Fact]
    public void ConcurrentCallers_ProduceBitIdenticalParallelFills()
    {
        const int callers = 8;
        NoiseGenerator noise = new(1337)
        {
            NoiseType = NoiseType.OpenSimplex2,
            FractalType = FractalType.FBm,
            Octaves = 4,
            Frequency = 0.02f,
            ParallelThreshold = 1,
        };

        GridRegion3D[] regions = new GridRegion3D[callers];
        float[][] expected = new float[callers][];
        float[][] actual = new float[callers][];

        for (int c = 0; c < callers; c++)
        {
            regions[c] = new GridRegion3D(c * 17f - 50f, 11.5f, -3.25f, 17, 32, 8, 1f);
            expected[c] = noise.Create(regions[c], NoiseBackend.Scalar);
            actual[c] = new float[regions[c].SampleCount];
        }

        Parallel.For(0, callers, c =>
        {
            for (int iter = 0; iter < 4; iter++)
            {
                noise.Fill(actual[c], regions[c], NoiseBackend.Auto);
            }
        });

        for (int c = 0; c < callers; c++)
        {
            for (int i = 0; i < expected[c].Length; i++)
            {
                Assert.Equal(
                    BitConverter.SingleToInt32Bits(expected[c][i]),
                    BitConverter.SingleToInt32Bits(actual[c][i]));
            }
        }
    }

    [Fact]
    public void LargePointBatchParallel_MatchesScalarBitForBit()
    {
        const int count = 20_003;
        NoiseGenerator noise = new(4242)
        {
            NoiseType = NoiseType.OpenSimplex2,
            FractalType = FractalType.FBm,
            Octaves = 3,
            Frequency = 0.015f,
            ParallelThreshold = 4096,
        };

        float[] x = new float[count];
        float[] y = new float[count];
        float[] z = new float[count];
        Random rng = new(99);
        for (int i = 0; i < count; i++)
        {
            x[i] = (float)((rng.NextDouble() - 0.5) * 1000);
            y[i] = (float)((rng.NextDouble() - 0.5) * 1000);
            z[i] = (float)((rng.NextDouble() - 0.5) * 1000);
        }

        float[] expected = new float[count];
        float[] actual = new float[count];
        noise.GetNoise(x, y, z, expected, NoiseBackend.Scalar);
        noise.GetNoise(x, y, z, actual, NoiseBackend.Parallel);

        for (int i = 0; i < count; i++)
        {
            Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
        }
    }

    [Fact]
    public void ParallelFill_SteadyStateAllocatesZeroBytesOnCallerThread()
    {
        NoiseGenerator noise = new(1337)
        {
            NoiseType = NoiseType.OpenSimplex2,
            FractalType = FractalType.FBm,
            Octaves = 4,
            Frequency = 0.02f,
            ParallelThreshold = 1,
        };
        GridRegion3D region = new(0f, 0f, 0f, 16, 64, 16, 1f);
        float[] buffer = new float[region.SampleCount];

        // Warm up workers and JIT.
        for (int i = 0; i < 4; i++)
        {
            noise.Fill(buffer, region, NoiseBackend.Parallel);
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 8; i++)
        {
            noise.Fill(buffer, region, NoiseBackend.Parallel);
        }
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.Equal(0, allocated);
    }
}
