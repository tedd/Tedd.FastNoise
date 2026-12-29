using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;
using Tedd.FastNoise2.Procedural;
using Tedd.FastNoise2.Voxtree;
using Tedd.Voxtree;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace Tedd.FastNoise2.Gpu.Tests;

public sealed class Gpu2FactAttribute : FactAttribute
{
    public Gpu2FactAttribute()
    {
        if (Environment.GetEnvironmentVariable("FASTNOISE_GPU_TESTS") != "1")
            Skip = "Set FASTNOISE_GPU_TESTS=1 to execute live Vulkan FastNoise2 tests.";
    }
}

public sealed class Gpu2TheoryAttribute : TheoryAttribute
{
    public Gpu2TheoryAttribute()
    {
        if (Environment.GetEnvironmentVariable("FASTNOISE_GPU_TESTS") != "1")
            Skip = "Set FASTNOISE_GPU_TESTS=1 to execute live Vulkan FastNoise2 tests.";
    }
}

internal sealed unsafe class HeadlessVulkanFixture2 : IDisposable
{
    public readonly Vk Vk = Vk.GetApi();
    public Instance Instance;
    public PhysicalDevice PhysicalDevice;
    public Device Device;
    public Queue Queue;
    public CommandPool Pool;
    public CommandBuffer Cmd;
    public string DeviceName = "";

    public HeadlessVulkanFixture2()
    {
        try
        {
            var app = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = Vk.Version11 };
            var instInfo = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &app };
            Check(Vk.CreateInstance(in instInfo, null, out Instance));

            uint devCount = 0;
            Check(Vk.EnumeratePhysicalDevices(Instance, ref devCount, null));
            var devs = new PhysicalDevice[devCount];
            fixed (PhysicalDevice* pDevs = devs) Check(Vk.EnumeratePhysicalDevices(Instance, ref devCount, pDevs));

            uint queueFamily = uint.MaxValue;
            foreach (var cand in devs)
            {
                uint famCount = 0;
                Vk.GetPhysicalDeviceQueueFamilyProperties(cand, ref famCount, null);
                var props = new QueueFamilyProperties[famCount];
                fixed (QueueFamilyProperties* pProps = props) Vk.GetPhysicalDeviceQueueFamilyProperties(cand, ref famCount, pProps);
                for (uint i = 0; i < famCount; i++)
                {
                    if ((props[i].QueueFlags & QueueFlags.ComputeBit) != 0)
                    {
                        PhysicalDevice = cand;
                        queueFamily = i;
                        break;
                    }
                }
                if (queueFamily != uint.MaxValue) break;
            }
            if (queueFamily == uint.MaxValue)
                throw new InvalidOperationException("No Vulkan compute queue found.");

            Vk.GetPhysicalDeviceProperties(PhysicalDevice, out var devProps);
            DeviceName = Marshal.PtrToStringUTF8((nint)devProps.DeviceName) ?? "Vulkan GPU";

            // Deliberately enable ZERO optional features (no shaderFloat64!) to prove pure-FP32 planetary portability!
            float prio = 1f;
            var qInfo = new DeviceQueueCreateInfo
            {
                SType = StructureType.DeviceQueueCreateInfo,
                QueueFamilyIndex = queueFamily,
                QueueCount = 1,
                PQueuePriorities = &prio
            };
            var emptyFeatures = new PhysicalDeviceFeatures();
            var devInfo = new DeviceCreateInfo
            {
                SType = StructureType.DeviceCreateInfo,
                QueueCreateInfoCount = 1,
                PQueueCreateInfos = &qInfo,
                PEnabledFeatures = &emptyFeatures
            };
            Check(Vk.CreateDevice(PhysicalDevice, in devInfo, null, out Device));
            Vk.GetDeviceQueue(Device, queueFamily, 0, out Queue);

            var poolInfo = new CommandPoolCreateInfo
            {
                SType = StructureType.CommandPoolCreateInfo,
                Flags = CommandPoolCreateFlags.ResetCommandBufferBit,
                QueueFamilyIndex = queueFamily
            };
            Check(Vk.CreateCommandPool(Device, in poolInfo, null, out Pool));

            var cmdAlloc = new CommandBufferAllocateInfo
            {
                SType = StructureType.CommandBufferAllocateInfo,
                CommandPool = Pool,
                Level = CommandBufferLevel.Primary,
                CommandBufferCount = 1
            };
            Check(Vk.AllocateCommandBuffers(Device, in cmdAlloc, out Cmd));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public HostBuffer AllocateHostBuffer(ulong sizeBytes, BufferUsageFlags usage)
    {
        var bInfo = new BufferCreateInfo
        {
            SType = StructureType.BufferCreateInfo,
            Size = sizeBytes,
            Usage = usage,
            SharingMode = SharingMode.Exclusive
        };
        Check(Vk.CreateBuffer(Device, in bInfo, null, out var buf));
        Vk.GetBufferMemoryRequirements(Device, buf, out var req);
        Vk.GetPhysicalDeviceMemoryProperties(PhysicalDevice, out var memProps);
        uint memType = uint.MaxValue;
        var want = MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit;
        for (uint i = 0; i < memProps.MemoryTypeCount; i++)
        {
            if ((req.MemoryTypeBits & (1u << (int)i)) != 0 && (memProps.MemoryTypes[(int)i].PropertyFlags & want) == want)
            {
                memType = i;
                break;
            }
        }
        if (memType == uint.MaxValue)
            throw new InvalidOperationException("No host-coherent memory type found.");

        var mAlloc = new MemoryAllocateInfo
        {
            SType = StructureType.MemoryAllocateInfo,
            AllocationSize = req.Size,
            MemoryTypeIndex = memType
        };
        Check(Vk.AllocateMemory(Device, in mAlloc, null, out var mem));
        Check(Vk.BindBufferMemory(Device, buf, mem, 0));
        void* mapped;
        Check(Vk.MapMemory(Device, mem, 0, req.Size, 0, &mapped));
        return new HostBuffer(Vk, Device, buf, mem, mapped, sizeBytes);
    }

    public void Execute(Action<CommandBuffer> record)
    {
        Check(Vk.ResetCommandBuffer(Cmd, 0));
        var begin = new CommandBufferBeginInfo
        {
            SType = StructureType.CommandBufferBeginInfo,
            Flags = CommandBufferUsageFlags.OneTimeSubmitBit
        };
        Check(Vk.BeginCommandBuffer(Cmd, in begin));
        record(Cmd);
        var hostBarrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit | AccessFlags.TransferWriteBit,
            DstAccessMask = AccessFlags.HostReadBit
        };
        Vk.CmdPipelineBarrier(Cmd, PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit,
            PipelineStageFlags.HostBit, 0, 1, in hostBarrier, 0, null, 0, null);
        Check(Vk.EndCommandBuffer(Cmd));
        var cmd = Cmd;
        var submit = new SubmitInfo { SType = StructureType.SubmitInfo, CommandBufferCount = 1, PCommandBuffers = &cmd };
        Check(Vk.QueueSubmit(Queue, 1, in submit, default));
        Check(Vk.QueueWaitIdle(Queue));
    }

    private static void Check(Result r)
    {
        if (r != Result.Success) throw new InvalidOperationException($"Vulkan test error: {r}");
    }

    public void Dispose()
    {
        if (Device.Handle != 0)
        {
            Vk.DeviceWaitIdle(Device);
            if (Pool.Handle != 0) Vk.DestroyCommandPool(Device, Pool, null);
            Vk.DestroyDevice(Device, null);
        }
        if (Instance.Handle != 0) Vk.DestroyInstance(Instance, null);
    }

    public sealed class HostBuffer : IDisposable
    {
        private readonly Vk _vk;
        private readonly Device _dev;
        public readonly Buffer Buffer;
        public readonly DeviceMemory Memory;
        public readonly void* Mapped;
        public readonly ulong SizeBytes;

        public HostBuffer(Vk vk, Device dev, Buffer buf, DeviceMemory mem, void* mapped, ulong size)
        {
            _vk = vk; _dev = dev; Buffer = buf; Memory = mem; Mapped = mapped; SizeBytes = size;
        }

        public Span<T> AsSpan<T>(int count) where T : unmanaged => new(Mapped, count);

        public void Dispose()
        {
            if (Memory.Handle != 0)
            {
                _vk.UnmapMemory(_dev, Memory);
                _vk.FreeMemory(_dev, Memory, null);
            }
            if (Buffer.Handle != 0) _vk.DestroyBuffer(_dev, Buffer, null);
        }
    }
}

public sealed unsafe class FastNoise2GpuTests
{
    private static CompiledGraph2 CreateTerrainAndCaveVolumeGraph()
    {
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var z = g.Input(2);

        var hills = g.Noise2D(new FastNoiseGenerator2(1337)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.018f, Octaves = 4
        }, x, z);
        var ridges = g.Noise2D(new FastNoiseGenerator2(2337)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.Ridged, Frequency = 0.03f, Octaves = 3
        }, x, z);
        var overhang = g.Noise3D(new FastNoiseGenerator2(3337)
        {
            NoiseType = NoiseType2.Simplex, FractalType = FractalType2.FBm, Frequency = 0.045f, Octaves = 2
        }, x, y, z) * g.Constant(5f);

        var surface = g.Constant(28f) + hills * g.Constant(14f) + ridges * g.Constant(8f) + overhang;

        var caveA = g.Noise3D(new FastNoiseGenerator2(4337) { NoiseType = NoiseType2.Gradient, Frequency = 0.06f }, x, y, z);
        var caveB = g.Noise3D(new FastNoiseGenerator2(5337) { NoiseType = NoiseType2.Gradient, Frequency = 0.06f }, x, y, z);
        var carved = g.And(g.LessThan(y, surface - g.Constant(4f)), g.LessThan(caveA * caveA + caveB * caveB, g.Constant(0.03f)));

        var solidMat = g.Select(g.GreaterThan(y, surface - g.Constant(3f)), g.Material(2), g.Material(1));
        var mat = g.Select(g.LessThanOrEqual(y, surface),
            g.Select(carved, g.Material(0), solidMat),
            g.Select(g.LessThanOrEqual(y, g.Constant(18f)), g.Material(5), g.Material(0)));
        return g.Compile(mat);
    }

    [Fact]
    public void PureFp32FieldTreeAndRayShadersCompileToValidSpirVWithoutADevice()
    {
        byte[] fieldSpv = VulkanNoiseProducer2.CompileFieldShader();
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(fieldSpv));

        byte[] raySpv = VulkanTree64RayTracer.CompileRayShader();
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(raySpv));

        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanTree64SceneRenderer.CompileSceneRayBatchShader()));
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanTree64SceneRenderer.CompileSceneCameraShader()));
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanTree64SceneRenderer.CompileSceneCameraFast64Shader()));

        var graph = CreateTerrainAndCaveVolumeGraph();
        string evalSrc = VulkanTree64Producer.GenerateEvalShaderSource(graph);
        Assert.DoesNotContain("GL_ARB_gpu_shader_fp64", evalSrc, StringComparison.Ordinal);
        Assert.DoesNotContain("precise", evalSrc, StringComparison.Ordinal);
        byte[] treeSpv = GlslCompiler2.CompileCompute(evalSrc, "test_eval.comp");
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(treeSpv));
    }

    [Gpu2Theory]
    [InlineData(NoiseType2.Gradient, FractalType2.FBm)]
    [InlineData(NoiseType2.Gradient, FractalType2.Ridged)]
    [InlineData(NoiseType2.Simplex, FractalType2.FBm)]
    [InlineData(NoiseType2.Value, FractalType2.Billow)]
    [InlineData(NoiseType2.Cellular, FractalType2.FBm)]
    public void GpuPureFp32FieldsMatchCpuSimdWithinToleranceEvenAtPlanetaryCoordinates(
        NoiseType2 noiseType, FractalType2 fractalType)
    {
        using var vk = new HeadlessVulkanFixture2();
        using var producer = new VulkanNoiseProducer2(vk.Vk, vk.Device);

        var gen = new FastNoiseGenerator2(7777)
        {
            NoiseType = noiseType,
            FractalType = fractalType,
            OctaveRotation = OctaveRotationMode.RotateOctaves,
            Frequency = 0.025f,
            Octaves = 4
        };

        var region = new WorldRegion3D(6_400_000.5, -128_000.25, 3_200_000.75, 16, 16, 16, Step: 1.25f);
        var cpu = new float[region.SampleCount];
        gen.Fill(cpu, region, NoiseBackend2.Simd);

        using var frameBuf = vk.AllocateHostBuffer(VulkanNoiseProducer2.RequiredFrameBufferBytes,
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var outBuf = vk.AllocateHostBuffer((ulong)region.SampleCount * sizeof(float),
            BufferUsageFlags.StorageBufferBit);
        using var binding = producer.Bind(frameBuf.Buffer, frameBuf.SizeBytes, outBuf.Buffer, outBuf.SizeBytes);

        vk.Execute(cmd => producer.RecordNoise3D(cmd, binding, gen, in region));

        var gpu = outBuf.AsSpan<float>(region.SampleCount);
        float maxDiff = 0f;
        for (int i = 0; i < cpu.Length; i++)
        {
            float d = MathF.Abs(cpu[i] - gpu[i]);
            if (d > maxDiff) maxDiff = d;
        }
        Assert.True(maxDiff < 1e-4f, $"{noiseType}/{fractalType} max CPU-GPU diff was {maxDiff} (budget < 1e-4)");
    }

    [Gpu2Fact]
    public void GpuTopDownIndirectTree64ProducerBuildsValidVoxtreeAndGpuRaytracerMatchesCpuRaycast()
    {
        using var vk = new HeadlessVulkanFixture2();
        var graph = CreateTerrainAndCaveVolumeGraph();

        using var treeProducer = new VulkanTree64Producer(vk.Vk, vk.Device, graph);
        using var rayTracer = new VulkanTree64RayTracer(vk.Vk, vk.Device);

        const int levels = 6; // 64x64x64 = 262,144 voxels
        double ox = 512.0, oy = 0.0, oz = -1024.0;

        ulong scratchBytes = VulkanTree64Producer.RequiredScratchBytes(levels, out _, out _);
        ulong outBytes = VulkanTree64Producer.RequiredOutputBytes(levels);

        using var frameBuf = vk.AllocateHostBuffer(treeProducer.RequiredFrameBytes,
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var scratchBuf = vk.AllocateHostBuffer(scratchBytes,
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.IndirectBufferBit);
        using var treeBuf = vk.AllocateHostBuffer(outBytes, BufferUsageFlags.StorageBufferBit);
        using var prodBind = treeProducer.Bind(
            frameBuf.Buffer, frameBuf.SizeBytes,
            scratchBuf.Buffer, scratchBuf.SizeBytes,
            treeBuf.Buffer, treeBuf.SizeBytes);

        // 1. Generate 64^3 Tree64<ushort> top-down directly on the GPU!
        vk.Execute(cmd => treeProducer.Record(cmd, prodBind, levels, ox, oy, oz, step: 1f, minLeafLevel: 0));

        var headerWords = treeBuf.AsSpan<uint>(4);
        int encodedByteLen = VulkanTree64Producer.ReadEncodedByteLength(headerWords);
        Assert.True(encodedByteLen > 16 && encodedByteLen < 450_000, $"Unexpected GPU Tree64 byte size: {encodedByteLen}");

        // Wrap the raw GPU memory bytes directly in Tedd.Voxtree.Tree64<ushort> with ZERO conversion!
        var gpuTree = Tree64<ushort>.FromEncoded(treeBuf.AsSpan<byte>(encodedByteLen));
        Assert.True(gpuTree.AsSpan().IsWellFormed());

        // Compare against CPU SIMD Voxtree64Compiler:
        var cpuTree = Voxtree64Compiler.CompileVolume(graph, levels, ox, oy, oz, step: 1f, minLeafLevel: 0);
        int matchCount = 0;
        int totalChecked = 0;
        for (int x = 0; x < 64; x += 2)
            for (int y = 0; y < 64; y += 2)
                for (int z = 0; z < 64; z += 2)
                {
                    totalChecked++;
                    if (cpuTree.Get(x, y, z) == gpuTree.Get(x, y, z))
                        matchCount++;
                }
        // >99.9% voxel agreement (only sub-1e-5 boundary voxels could ever differ under GPU fast-math)
        double agreement = (double)matchCount / totalChecked;
        Assert.True(agreement > 0.999, $"Expected >99.9% CPU/GPU voxel match, got {agreement:P4}");

        // 2. Trace 1,024 rays directly on the GPU against the GPU-generated Tree64<ushort> buffer!
        const int rayCount = 1024;
        using var rayBuf = vk.AllocateHostBuffer((ulong)(rayCount * sizeof(GpuRayQuery)), BufferUsageFlags.StorageBufferBit);
        using var hitBuf = vk.AllocateHostBuffer((ulong)(rayCount * sizeof(GpuRayHitResult)), BufferUsageFlags.StorageBufferBit);
        using var rayBind = rayTracer.Bind(
            treeBuf.Buffer, (ulong)encodedByteLen,
            rayBuf.Buffer, rayBuf.SizeBytes,
            hitBuf.Buffer, hitBuf.SizeBytes);

        var rays = rayBuf.AsSpan<GpuRayQuery>(rayCount);
        var rng = new Random(2026);
        for (int i = 0; i < rayCount; i++)
        {
            Vector3 origin = new(
                (float)(rng.NextDouble() * 80.0 - 8.0),
                (float)(38.0 + rng.NextDouble() * 32.0),
                (float)(rng.NextDouble() * 80.0 - 8.0));
            Vector3 target = new(
                (float)(rng.NextDouble() * 56.0 + 4.0),
                (float)(rng.NextDouble() * 24.0 + 4.0),
                (float)(rng.NextDouble() * 56.0 + 4.0));
            rays[i] = new GpuRayQuery
            {
                Origin = origin,
                MaxDistance = 200f,
                Direction = Vector3.Normalize(target - origin)
            };
        }

        vk.Execute(cmd => rayTracer.RecordRays(cmd, rayBind, rayCount));

        var gpuHits = hitBuf.AsSpan<GpuRayHitResult>(rayCount);
        int rayAgreements = 0;
        int validHits = 0;
        for (int i = 0; i < rayCount; i++)
        {
            bool cpuHitOk = gpuTree.Raycast(rays[i].Origin, rays[i].Direction, rays[i].MaxDistance, out var cpuHit);
            var gHit = gpuHits[i];
            if (cpuHitOk == gHit.Hit)
            {
                if (!cpuHitOk)
                {
                    rayAgreements++;
                }
                else
                {
                    validHits++;
                    if (cpuHit.Value == gHit.Material && MathF.Abs(cpuHit.Distance - gHit.Distance) < 1e-3f)
                        rayAgreements++;
                }
            }
        }
        Assert.True(validHits > 500, $"Expected >500 terrain ray hits, got {validHits}");
        Assert.True(rayAgreements >= rayCount - 2, $"Expected GPU raytracer to match CPU Tree64.Raycast, matched {rayAgreements}/{rayCount}");

        // 3. Verify empty sky chunk collapses to 16-byte Empty packet on GPU!
        vk.Execute(cmd => treeProducer.Record(cmd, prodBind, levels, ox, 500.0, oz, step: 1f, minLeafLevel: 0));
        Assert.Equal(16, VulkanTree64Producer.ReadEncodedByteLength(treeBuf.AsSpan<uint>(4)));
        var skyTree = Tree64<ushort>.FromEncoded(treeBuf.AsSpan<byte>(16));
        Assert.Equal(Tree64StorageKind.Empty, skyTree.AsSpan().StorageKind);

        // 4. Verify distant coarse LOD (minLeafLevel = 2 -> 4^3 blocks) builds valid compact Tree64 on GPU!
        vk.Execute(cmd => treeProducer.Record(cmd, prodBind, levels, ox, oy, oz, step: 1f, minLeafLevel: 2));
        int coarseLen = VulkanTree64Producer.ReadEncodedByteLength(treeBuf.AsSpan<uint>(4));
        Assert.True(coarseLen < encodedByteLen / 4);
        var gpuCoarseTree = Tree64<ushort>.FromEncoded(treeBuf.AsSpan<byte>(coarseLen));
        Assert.True(gpuCoarseTree.AsSpan().IsWellFormed());
    }

    [Fact]
    public void GpuSceneChunkEntryFromEncodedPacketComputesExactVoxelTightSubAabb()
    {
        var dense = new ushort[64 * 64 * 64];
        dense[(11 * 64 + 5) * 64 + 42] = 2;
        dense[(53 * 64 + 27) * 64 + 60] = 3;
        var tree = new Tree64<ushort>(levels: 6, dense, DenseVoxelLayout.Linear);
        ReadOnlySpan<uint> words = MemoryMarshal.Cast<byte, uint>(tree.Data.Span);

        var entry = GpuSceneChunkEntry.FromEncodedPacket(100u, words);
        Assert.Equal(100u, entry.WordOffsetOrUniform);
        Assert.Equal(11u, entry.BoundsMinPacked & 255u);
        Assert.Equal(5u, (entry.BoundsMinPacked >> 8) & 255u);
        Assert.Equal(42u, (entry.BoundsMinPacked >> 16) & 255u);
        Assert.Equal(53u, entry.BoundsMaxPacked & 255u);
        Assert.Equal(27u, (entry.BoundsMaxPacked >> 8) & 255u);
        Assert.Equal(60u, (entry.BoundsMaxPacked >> 16) & 255u);

        var emptyTree = new Tree64<ushort>(levels: 6, (ushort)0);
        var emptyEntry = GpuSceneChunkEntry.FromEncodedPacket(0u, MemoryMarshal.Cast<byte, uint>(emptyTree.Data.Span));
        Assert.Equal(GpuSceneChunkEntry.EmptySentinel, emptyEntry.WordOffsetOrUniform);
    }

    [Fact]
    public void GpuSceneChunkEntryAndReadHelpersSupportBinaryFormatV2Packets()
    {
        var dense = new ushort[64 * 64 * 64];
        dense[(11 * 64 + 5) * 64 + 42] = 2;
        dense[(53 * 64 + 27) * 64 + 60] = 3;
        var treeV2 = new Tree64<ushort>(levels: 6);
        treeV2.Build(dense, Tree64BuildOptions.FormatV2, DenseVoxelLayout.Linear);
        Assert.Equal(Tree64FormatVersion.V2, treeV2.EncodingVersion);

        ReadOnlySpan<uint> wordsV2 = treeV2.AsWords();
        Assert.Equal(treeV2.EncodedLength, VulkanTree64Producer.ReadEncodedByteLength(wordsV2[..4]));

        // Trusted O(1) readback helpers on V2 packets:
        Tree64Span<ushort> trustedSpan = VulkanTree64Producer.ReadTrustedSpan(wordsV2);
        Assert.Equal(Tree64FormatVersion.V2, trustedSpan.EncodingVersion);
        Assert.Equal((ushort)2, trustedSpan.Get(11, 5, 42));
        Assert.Equal((ushort)3, trustedSpan.Get(53, 27, 60));
        Assert.Equal((ushort)0, trustedSpan.Get(0, 0, 0));

        Tree64<ushort> trustedTree = VulkanTree64Producer.ReadTrustedTree(treeV2.Data.Span);
        Assert.Equal(Tree64FormatVersion.V2, trustedTree.EncodingVersion);
        Assert.Equal((ushort)2, trustedTree.Get(11, 5, 42));
        Assert.Equal((ushort)3, trustedTree.Get(53, 27, 60));

        // Exact tight sub-AABB + FormatV2Flag + packed internalNodeCount in BoundsMaxPacked >> 24:
        var entry = GpuSceneChunkEntry.FromEncodedPacket(200u, wordsV2);
        Assert.Equal(200u, entry.WordOffsetOrUniform);
        Assert.NotEqual(0u, entry.BoundsMinPacked & GpuSceneChunkEntry.FormatV2Flag);
        Assert.Equal(11u, entry.BoundsMinPacked & 255u);
        Assert.Equal(5u, (entry.BoundsMinPacked >> 8) & 255u);
        Assert.Equal(42u, (entry.BoundsMinPacked >> 16) & 255u);
        Assert.Equal(53u, entry.BoundsMaxPacked & 255u);
        Assert.Equal(27u, (entry.BoundsMaxPacked >> 8) & 255u);
        Assert.Equal(60u, (entry.BoundsMaxPacked >> 16) & 255u);
        Assert.Equal((uint)treeV2.AsSpan().InternalNodeCount, entry.BoundsMaxPacked >> 24);

        var hdrEntry = GpuSceneChunkEntry.FromEncodedHeader(200u, wordsV2[..8]);
        Assert.NotEqual(0u, hdrEntry.BoundsMinPacked & GpuSceneChunkEntry.FormatV2Flag);
        Assert.Equal((uint)treeV2.AsSpan().InternalNodeCount, hdrEntry.BoundsMaxPacked >> 24);

        // V2 Empty (32 B) and V2 Uniform (36 B):
        var emptyV2 = new Tree64<ushort>(levels: 6);
        emptyV2.Build(new ushort[64 * 64 * 64], Tree64BuildOptions.FormatV2);
        Assert.Equal(32, emptyV2.EncodedLength);
        Assert.Equal(32, VulkanTree64Producer.ReadEncodedByteLength(emptyV2.AsWords()[..4]));
        Assert.Equal(GpuSceneChunkEntry.EmptySentinel, GpuSceneChunkEntry.FromEncodedPacket(0u, emptyV2.AsWords()).WordOffsetOrUniform);

        var uniformDense = new ushort[64 * 64 * 64];
        Array.Fill(uniformDense, (ushort)9);
        var uniformV2 = new Tree64<ushort>(levels: 6);
        uniformV2.Build(uniformDense, Tree64BuildOptions.FormatV2);
        Assert.Equal(36, uniformV2.EncodedLength);
        Assert.Equal(36, VulkanTree64Producer.ReadEncodedByteLength(uniformV2.AsWords()[..4]));
        var uniEntry = GpuSceneChunkEntry.FromEncodedPacket(0u, uniformV2.AsWords());
        Assert.Equal(GpuSceneChunkEntry.UniformFlag | 9u, uniEntry.WordOffsetOrUniform);
    }

    [Gpu2Fact]
    public void GpuFormatV2ProducerRaytracerAndMixedSceneRendererMatchCpuOracle()
    {
        using var vk = new HeadlessVulkanFixture2();
        var graph = CreateTerrainAndCaveVolumeGraph();

        using var v1Producer = new VulkanTree64Producer(vk.Vk, vk.Device, graph, Tree64FormatVersion.V1);
        using var v2Producer = new VulkanTree64Producer(vk.Vk, vk.Device, graph, Tree64FormatVersion.V2, maxBindings: 16);
        using var rayTracer = new VulkanTree64RayTracer(vk.Vk, vk.Device);
        using var sceneRenderer = new VulkanTree64SceneRenderer(vk.Vk, vk.Device);
        Assert.Equal(Tree64FormatVersion.V1, v1Producer.FormatVersion);
        Assert.Equal(Tree64FormatVersion.V2, v2Producer.FormatVersion);

        const int levels = 6;
        double ox = 512.0, oy = 0.0, oz = -1024.0;
        ulong scratchBytes = VulkanTree64Producer.RequiredScratchBytes(levels, out _, out _);
        ulong outBytesV1 = VulkanTree64Producer.RequiredOutputBytes(levels, Tree64FormatVersion.V1);
        ulong outBytesV2 = VulkanTree64Producer.RequiredOutputBytes(levels, Tree64FormatVersion.V2);

        using var frameBuf = vk.AllocateHostBuffer(v2Producer.RequiredFrameBytes,
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var scratchBuf = vk.AllocateHostBuffer(scratchBytes,
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.IndirectBufferBit);
        using var outBufV1 = vk.AllocateHostBuffer(outBytesV1, BufferUsageFlags.StorageBufferBit);
        using var outBufV2 = vk.AllocateHostBuffer(outBytesV2, BufferUsageFlags.StorageBufferBit);
        using var bindV1 = v1Producer.Bind(frameBuf.Buffer, frameBuf.SizeBytes, scratchBuf.Buffer, scratchBuf.SizeBytes, outBufV1.Buffer, outBufV1.SizeBytes);
        using var bindV2 = v2Producer.Bind(frameBuf.Buffer, frameBuf.SizeBytes, scratchBuf.Buffer, scratchBuf.SizeBytes, outBufV2.Buffer, outBufV2.SizeBytes);

        // 1. Compare V1 vs V2 on the exact same 64^3 LOD0 chunk:
        vk.Execute(cmd => v1Producer.Record(cmd, bindV1, levels, ox, oy, oz, step: 1f, minLeafLevel: 0));
        vk.Execute(cmd => v2Producer.Record(cmd, bindV2, levels, ox, oy, oz, step: 1f, minLeafLevel: 0));

        int lenV1 = VulkanTree64Producer.ReadEncodedByteLength(outBufV1.AsSpan<uint>(4));
        int lenV2 = VulkanTree64Producer.ReadEncodedByteLength(outBufV2.AsSpan<uint>(4));
        Assert.True(lenV2 < lenV1, $"Expected Format V2 ({lenV2} B) to be smaller than Format V1 ({lenV1} B)");

        // Validate full untrusted V2 wire topology via Tedd.Voxtree's strict validator:
        var untrustedV2 = new Tree64Span<ushort>(outBufV2.AsSpan<byte>(lenV2));
        Assert.True(untrustedV2.IsWellFormed(), "GPU-emitted Format V2 packet failed Tree64Span.IsWellFormed()");
        Assert.Equal(Tree64FormatVersion.V2, untrustedV2.EncodingVersion);
        Assert.True(untrustedV2.InternalNodeCount > 0 && untrustedV2.LeafNodeCount > 0);

        // Verify O(1) ReadTrustedSpan & ReadTrustedTree match GPU V1 100% and CPU >99.9%:
        var trustedSpanV1 = VulkanTree64Producer.ReadTrustedSpan(outBufV1.AsSpan<uint>((int)(outBytesV1 >> 2)));
        var trustedSpanV2 = VulkanTree64Producer.ReadTrustedSpan(outBufV2.AsSpan<uint>((int)(outBytesV2 >> 2)));
        var gpuTreeV2 = VulkanTree64Producer.ReadTrustedTree(outBufV2.AsSpan<uint>((int)(outBytesV2 >> 2)));
        Assert.Equal(Tree64FormatVersion.V2, gpuTreeV2.EncodingVersion);

        var cpuTree = Voxtree64Compiler.CompileVolume(graph, levels, ox, oy, oz, step: 1f, minLeafLevel: 0);
        int cpuMatches = 0, total = 0;
        for (int x = 0; x < 64; x += 2)
            for (int y = 0; y < 64; y += 2)
                for (int z = 0; z < 64; z += 2)
                {
                    ushort m1 = trustedSpanV1.Get(x, y, z);
                    ushort m2 = trustedSpanV2.Get(x, y, z);
                    Assert.Equal(m1, m2);
                    Assert.Equal(m2, gpuTreeV2.Get(x, y, z));
                    total++;
                    if (cpuTree.Get(x, y, z) == m2) cpuMatches++;
                }
        Assert.True((double)cpuMatches / total > 0.999, $"V2 CPU parity {(double)cpuMatches / total:P4}");

        // 2. Trace 1,024 rays through VulkanTree64RayTracer against the Format V2 buffer (fast64 path):
        const int rayCount = 1024;
        using var rayBuf = vk.AllocateHostBuffer((ulong)(rayCount * sizeof(GpuRayQuery)), BufferUsageFlags.StorageBufferBit);
        using var hitBuf = vk.AllocateHostBuffer((ulong)(rayCount * sizeof(GpuRayHitResult)), BufferUsageFlags.StorageBufferBit);
        using var rayBind = rayTracer.Bind(outBufV2.Buffer, (ulong)lenV2, rayBuf.Buffer, rayBuf.SizeBytes, hitBuf.Buffer, hitBuf.SizeBytes);

        var rays = rayBuf.AsSpan<GpuRayQuery>(rayCount);
        var rng = new Random(2027);
        for (int i = 0; i < rayCount; i++)
        {
            Vector3 origin = new(
                (float)(rng.NextDouble() * 80.0 - 8.0),
                (float)(38.0 + rng.NextDouble() * 32.0),
                (float)(rng.NextDouble() * 80.0 - 8.0));
            Vector3 target = new(
                (float)(rng.NextDouble() * 56.0 + 4.0),
                (float)(rng.NextDouble() * 24.0 + 4.0),
                (float)(rng.NextDouble() * 56.0 + 4.0));
            rays[i] = new GpuRayQuery { Origin = origin, MaxDistance = 200f, Direction = Vector3.Normalize(target - origin) };
        }
        vk.Execute(cmd => rayTracer.RecordRays(cmd, rayBind, rayCount));

        var gpuHits = hitBuf.AsSpan<GpuRayHitResult>(rayCount);
        int rayMatches = 0, validHits = 0;
        for (int i = 0; i < rayCount; i++)
        {
            bool cpuOk = gpuTreeV2.Raycast(rays[i].Origin, rays[i].Direction, rays[i].MaxDistance, out var ch);
            var gh = gpuHits[i];
            if (cpuOk == gh.Hit)
            {
                if (!cpuOk) rayMatches++;
                else
                {
                    validHits++;
                    if (ch.Value == gh.Material && MathF.Abs(ch.Distance - gh.Distance) < 1e-3f)
                        rayMatches++;
                }
            }
        }
        Assert.True(validHits > 500, $"Expected >500 V2 ray hits, got {validHits}");
        Assert.True(rayMatches >= rayCount - 2, $"V2 raytracer matched {rayMatches}/{rayCount}");

        // 3. Empty sky chunk in V2 -> 32 bytes:
        vk.Execute(cmd => v2Producer.Record(cmd, bindV2, levels, ox, 500.0, oz, step: 1f, minLeafLevel: 0));
        Assert.Equal(32, VulkanTree64Producer.ReadEncodedByteLength(outBufV2.AsSpan<uint>(4)));
        var skyV2 = new Tree64Span<ushort>(outBufV2.AsSpan<byte>(32));
        Assert.True(skyV2.IsWellFormed());
        Assert.Equal(Tree64FormatVersion.V2, skyV2.EncodingVersion);
        Assert.Equal(Tree64StorageKind.Empty, skyV2.StorageKind);

        // 4. Coarse LOD (minLeafLevel = 2 -> 0 V2 leaf nodes, internal-only tree):
        vk.Execute(cmd => v2Producer.Record(cmd, bindV2, levels, ox, oy, oz, step: 1f, minLeafLevel: 2));
        int coarseV2Len = VulkanTree64Producer.ReadEncodedByteLength(outBufV2.AsSpan<uint>(4));
        var coarseV2 = new Tree64Span<ushort>(outBufV2.AsSpan<byte>(coarseV2Len));
        Assert.True(coarseV2.IsWellFormed());
        Assert.Equal(Tree64FormatVersion.V2, coarseV2.EncodingVersion);
        Assert.Equal(0, coarseV2.LeafNodeCount);
        Assert.True(coarseV2.InternalNodeCount > 0);

        // 5. Small levels=2 (4^3 single-leaf root: internalCount=0, leafCount=1) + generic V2 raytracer path:
        vk.Execute(cmd => v2Producer.Record(cmd, bindV2, levels: 2, ox, 26.0, oz, step: 1f, minLeafLevel: 0));
        int smallLen = VulkanTree64Producer.ReadEncodedByteLength(outBufV2.AsSpan<uint>(4));
        var smallSpan = new Tree64Span<ushort>(outBufV2.AsSpan<byte>(smallLen));
        Assert.True(smallSpan.IsWellFormed());
        Assert.Equal(Tree64FormatVersion.V2, smallSpan.EncodingVersion);
        if (smallSpan.StorageKind == Tree64StorageKind.Tree)
        {
            Assert.Equal(0, smallSpan.InternalNodeCount);
            Assert.Equal(1, smallSpan.LeafNodeCount);
        }
        var smallTree = VulkanTree64Producer.ReadTrustedTree(outBufV2.AsSpan<byte>(smallLen));
        using var smallRayBind = rayTracer.Bind(outBufV2.Buffer, (ulong)smallLen, rayBuf.Buffer, rayBuf.SizeBytes, hitBuf.Buffer, hitBuf.SizeBytes);
        for (int i = 0; i < 64; i++)
        {
            Vector3 ro = new((float)(rng.NextDouble() * 6.0 - 1.0), 5.0f, (float)(rng.NextDouble() * 6.0 - 1.0));
            Vector3 rd = Vector3.Normalize(new Vector3(2f, 1f, 2f) - ro);
            rays[i] = new GpuRayQuery { Origin = ro, MaxDistance = 20f, Direction = rd };
        }
        vk.Execute(cmd => rayTracer.RecordRays(cmd, smallRayBind, 64));
        int smallRayMatches = 0;
        for (int i = 0; i < 64; i++)
        {
            bool cpuOk = smallTree.Raycast(rays[i].Origin, rays[i].Direction, rays[i].MaxDistance, out var ch);
            var gh = hitBuf.AsSpan<GpuRayHitResult>(64)[i];
            if (cpuOk == gh.Hit && (!cpuOk || (ch.Value == gh.Material && MathF.Abs(ch.Distance - gh.Distance) < 1e-3f)))
                smallRayMatches++;
        }
        Assert.True(smallRayMatches >= 62, $"V2 levels=2 generic raytracer matched {smallRayMatches}/64");

        // 6. Multi-chunk V2 RecordBatch + mixed V1/V2 scene arena in VulkanTree64SceneRenderer:
        const int batchCount = 4;
        static ulong Align256(ulong n) => (n + 255ul) & ~255ul;
        ulong frameStride = Align256(v2Producer.RequiredFrameBytes);
        ulong scrStride = Align256(scratchBytes);
        ulong outStride = Align256(outBytesV2);

        using var bFrameBuf = vk.AllocateHostBuffer(frameStride * batchCount, BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var bScrBuf = vk.AllocateHostBuffer(scrStride * batchCount, BufferUsageFlags.StorageBufferBit | BufferUsageFlags.IndirectBufferBit);
        using var bOutBuf = vk.AllocateHostBuffer(outStride * batchCount, BufferUsageFlags.StorageBufferBit);

        var binds = new VulkanTree64Producer.Binding[batchCount];
        var reqs = new Tree64ChunkRequest[]
        {
            new(0.0, 0.0, 0.0, 1f, 0),
            new(64.0, 0.0, 0.0, 1f, 2),
            new(0.0, 500.0, 64.0, 1f, 0),
            new(64.0, 0.0, 64.0, 1f, 0),
        };
        try
        {
            for (int c = 0; c < batchCount; c++)
            {
                binds[c] = v2Producer.Bind(
                    bFrameBuf.Buffer, v2Producer.RequiredFrameBytes,
                    bScrBuf.Buffer, scratchBytes,
                    bOutBuf.Buffer, outBytesV2,
                    (ulong)c * frameStride, (ulong)c * scrStride, (ulong)c * outStride);
            }
            vk.Execute(cmd => v2Producer.RecordBatch(cmd, binds, reqs, levels));

            var cpuTrees = new Tree64<ushort>[batchCount];
            var dirEntries = new GpuSceneChunkEntry[batchCount];
            var arenaWords = new System.Collections.Generic.List<uint>(65536);

            for (int c = 0; c < batchCount; c++)
            {
                var sliceBytes = bOutBuf.AsSpan<byte>((int)(outStride * batchCount)).Slice((int)((ulong)c * outStride), (int)outBytesV2);
                var sliceWords = MemoryMarshal.Cast<byte, uint>(sliceBytes);
                int byteLen = VulkanTree64Producer.ReadEncodedByteLength(sliceWords[..4]);
                Assert.True(new Tree64Span<ushort>(sliceBytes[..byteLen]).IsWellFormed(), $"V2 batch chunk {c} malformed");

                // Mix chunk 3 as a V1 packet from CPU compiler to prove mixed V1+V2 arenas work seamlessly!
                if (c == 3)
                {
                    var v1Mix = Voxtree64Compiler.CompileVolume(graph, levels, 64.0, 0.0, 64.0, 1f, 0);
                    cpuTrees[c] = v1Mix;
                    var v1Words = v1Mix.AsWords();
                    uint baseW = (uint)arenaWords.Count;
                    dirEntries[c] = GpuSceneChunkEntry.FromEncodedPacket(baseW, v1Words);
                    Assert.Equal(0u, dirEntries[c].BoundsMinPacked & GpuSceneChunkEntry.FormatV2Flag);
                    foreach (uint w in v1Words) arenaWords.Add(w);
                    continue;
                }

                var tree = VulkanTree64Producer.ReadTrustedTree(sliceBytes[..byteLen]);
                Assert.Equal(Tree64FormatVersion.V2, tree.EncodingVersion);
                cpuTrees[c] = tree;

                var pktWords = sliceWords[..(byteLen >> 2)];
                if (tree.AsSpan().StorageKind == Tree64StorageKind.Empty)
                    dirEntries[c] = GpuSceneChunkEntry.Empty;
                else if (tree.AsSpan().StorageKind == Tree64StorageKind.Uniform)
                    dirEntries[c] = GpuSceneChunkEntry.FromEncodedPacket(0u, pktWords);
                else
                {
                    uint baseW = (uint)arenaWords.Count;
                    dirEntries[c] = GpuSceneChunkEntry.FromEncodedPacket(baseW, pktWords);
                    Assert.NotEqual(0u, dirEntries[c].BoundsMinPacked & GpuSceneChunkEntry.FormatV2Flag);
                    foreach (uint w in pktWords) arenaWords.Add(w);
                }
            }

            if (arenaWords.Count == 0) arenaWords.Add(0u);
            ulong dirBytes = (ulong)(dirEntries.Length * sizeof(GpuSceneChunkEntry));
            ulong arenaBytes = (ulong)(arenaWords.Count * sizeof(uint));
            using var dirBuf = vk.AllocateHostBuffer(dirBytes, BufferUsageFlags.StorageBufferBit);
            using var arenaBuf = vk.AllocateHostBuffer(arenaBytes, BufferUsageFlags.StorageBufferBit);
            dirEntries.AsSpan().CopyTo(dirBuf.AsSpan<GpuSceneChunkEntry>(dirEntries.Length));
            CollectionsMarshal.AsSpan(arenaWords).CopyTo(arenaBuf.AsSpan<uint>(arenaWords.Count));

            const int sceneRays = 256;
            using var sRayBind = sceneRenderer.BindRayBatch(dirBuf.Buffer, dirBytes, arenaBuf.Buffer, arenaBytes, rayBuf.Buffer, rayBuf.SizeBytes, hitBuf.Buffer, hitBuf.SizeBytes);
            for (int i = 0; i < sceneRays; i++)
            {
                Vector3 ro = new((float)(rng.NextDouble() * 140.0 - 6.0), (float)(42.0 + rng.NextDouble() * 30.0), (float)(rng.NextDouble() * 140.0 - 6.0));
                Vector3 tgt = new((float)(rng.NextDouble() * 120.0 + 4.0), (float)(rng.NextDouble() * 26.0 + 2.0), (float)(rng.NextDouble() * 120.0 + 4.0));
                rays[i] = new GpuRayQuery { Origin = ro, MaxDistance = 300f, Direction = Vector3.Normalize(tgt - ro) };
            }
            vk.Execute(cmd => sceneRenderer.RecordRayBatch(cmd, sRayBind, 2, 1, 2, 6, sceneRays));

            var sHits = hitBuf.AsSpan<GpuRayHitResult>(sceneRays);
            int sMatched = 0, sValid = 0;
            for (int i = 0; i < sceneRays; i++)
            {
                var q = rays[i];
                bool cpuOk = false;
                float bestDist = q.MaxDistance;
                ushort bestMat = 0;
                for (int cz = 0; cz < 2; cz++)
                    for (int cx = 0; cx < 2; cx++)
                    {
                        var t = cpuTrees[cx + 2 * cz];
                        if (t.AsSpan().StorageKind == Tree64StorageKind.Empty) continue;
                        if (t.Raycast(q.Origin - new Vector3(cx * 64f, 0f, cz * 64f), q.Direction, bestDist, out var ch))
                        {
                            cpuOk = true;
                            bestDist = ch.Distance;
                            bestMat = ch.Value;
                        }
                    }
                var gh = sHits[i];
                if (cpuOk == gh.Hit && (!cpuOk || (bestMat == gh.Material && MathF.Abs(bestDist - gh.Distance) < 1e-2f)))
                    sMatched++;
                if (cpuOk) sValid++;
            }
            Assert.True(sValid > 100, $"Expected >100 mixed V1/V2 scene hits, got {sValid}");
            Assert.True(sMatched >= sceneRays - 2, $"Mixed V1/V2 scene raybatch matched {sMatched}/{sceneRays}");

            // Camera render on V2 + mixed V1/V2 arena (both fast64 primary and shadowed general pipeline):
            const int imgW = 128, imgH = 72;
            ulong rgbaBytes = (ulong)(imgW * imgH * sizeof(uint));
            using var rgbaBuf = vk.AllocateHostBuffer(rgbaBytes, BufferUsageFlags.StorageBufferBit);
            using var camBind = sceneRenderer.BindCameraOutput(dirBuf.Buffer, dirBytes, arenaBuf.Buffer, arenaBytes, rgbaBuf.Buffer, rgbaBytes);

            Vector3 camOrigin = new(-18f, 76f, -18f);
            Vector3 fwd = Vector3.Normalize(new Vector3(56f, 20f, 56f) - camOrigin);
            Vector3 right = Vector3.Normalize(Vector3.Cross(fwd, Vector3.UnitY));
            Vector3 up = Vector3.Cross(right, fwd);
            var cam = new GpuSceneCamera
            {
                Origin = camOrigin, Forward = fwd, Right = right, Up = up,
                TanHalfFovY = 0.57735f, MaxDistance = 400f, Flags = 0u
            };
            vk.Execute(cmd => sceneRenderer.RecordRenderCamera(cmd, camBind, in cam, 2, 1, 2, 6, imgW, imgH));
            var primaryPx = rgbaBuf.AsSpan<uint>(imgW * imgH).ToArray();
            Assert.Contains(primaryPx, p => p != primaryPx[0]);

            cam.Flags = 1u;
            vk.Execute(cmd => sceneRenderer.RecordRenderCamera(cmd, camBind, in cam, 2, 1, 2, 6, imgW, imgH));
            var shadowPx = rgbaBuf.AsSpan<uint>(imgW * imgH);
            int diffPx = 0;
            for (int i = 0; i < primaryPx.Length; i++)
                if (primaryPx[i] != shadowPx[i]) diffPx++;
            Assert.True(diffPx > 50, $"Expected shadows on V2 scene render, diff={diffPx}");
        }
        finally
        {
            foreach (var b in binds) b?.Dispose();
        }
    }

    [Gpu2Fact]
    public void GpuBatchTree64ProducerAndMultiChunkSceneRendererMatchCpuOracle()
    {
        using var vk = new HeadlessVulkanFixture2();
        var graph = CreateTerrainAndCaveVolumeGraph();

        using var producer = new VulkanTree64Producer(vk.Vk, vk.Device, graph, maxBindings: 16);
        using var sceneRenderer = new VulkanTree64SceneRenderer(vk.Vk, vk.Device);

        const int levels = 6;
        const int batchCount = 4; // 2x1x2 world: chunk0=LOD0, chunk1=LOD2, chunk2=empty sky, chunk3=uniform deep stone
        static ulong Align256(ulong n) => (n + 255ul) & ~255ul;
        ulong frameBytes = producer.RequiredFrameBytes;
        ulong scrBytes = VulkanTree64Producer.RequiredScratchBytes(levels, out _, out _);
        ulong outBytes = VulkanTree64Producer.RequiredOutputBytes(levels);
        ulong frameStride = Align256(frameBytes);
        ulong scrStride = Align256(scrBytes);
        ulong outStride = Align256(outBytes);

        using var frameBuf = vk.AllocateHostBuffer(frameStride * batchCount, BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var scrBuf = vk.AllocateHostBuffer(scrStride * batchCount, BufferUsageFlags.StorageBufferBit | BufferUsageFlags.IndirectBufferBit);
        using var outBuf = vk.AllocateHostBuffer(outStride * batchCount, BufferUsageFlags.StorageBufferBit);

        var binds = new VulkanTree64Producer.Binding[batchCount];
        var reqs = new Tree64ChunkRequest[]
        {
            new(0.0, 0.0, 0.0, 1f, 0),       // detailed terrain + caves (LOD 0)
            new(64.0, 0.0, 0.0, 1f, 2),      // coarse distant terrain (LOD 2)
            new(0.0, 500.0, 64.0, 1f, 0),    // empty sky -> collapses to 16B Empty
            new(64.0, -500.0, 64.0, 1f, 0),  // deep solid rock (below caves? let's verify well-formed)
        };
        try
        {
            for (int c = 0; c < batchCount; c++)
            {
                binds[c] = producer.Bind(
                    frameBuf.Buffer, frameBytes,
                    scrBuf.Buffer, scrBytes,
                    outBuf.Buffer, outBytes,
                    frameOffset: (ulong)c * frameStride,
                    scratchOffset: (ulong)c * scrStride,
                    outputOffset: (ulong)c * outStride);
            }

            vk.Execute(cmd => producer.RecordBatch(cmd, binds, reqs, levels));

            var cpuTrees = new Tree64<ushort>[batchCount];
            var dirEntries = new GpuSceneChunkEntry[batchCount];
            var arenaWords = new System.Collections.Generic.List<uint>(65536);

            for (int c = 0; c < batchCount; c++)
            {
                var sliceBytes = outBuf.AsSpan<byte>((int)(outStride * batchCount)).Slice((int)((ulong)c * outStride), (int)outBytes);
                var sliceWords = MemoryMarshal.Cast<byte, uint>(sliceBytes);
                int byteLen = VulkanTree64Producer.ReadEncodedByteLength(sliceWords[..4]);
                var tree = Tree64<ushort>.FromEncoded(sliceBytes[..byteLen]);
                Assert.True(tree.AsSpan().IsWellFormed(), $"Chunk {c} not well-formed");
                cpuTrees[c] = tree;

                if (c == 2)
                {
                    Assert.Equal(16, byteLen);
                    Assert.Equal(Tree64StorageKind.Empty, tree.AsSpan().StorageKind);
                }
                if (c == 0)
                {
                    // Compacted LOD0 chunk must be significantly smaller than raw uncompacted (>350 KB)
                    Assert.True(byteLen < 250_000, $"Expected compacted GPU Tree64 < 250 KB, got {byteLen} B");
                    var refCpu = Voxtree64Compiler.CompileVolume(graph, levels, 0.0, 0.0, 0.0, 1f, 0);
                    int eq = 0, tot = 0;
                    for (int x = 0; x < 64; x += 4)
                        for (int y = 0; y < 64; y += 4)
                            for (int z = 0; z < 64; z += 4)
                            {
                                tot++;
                                if (refCpu.Get(x, y, z) == tree.Get(x, y, z)) eq++;
                            }
                    Assert.True((double)eq / tot > 0.999, $"Batch chunk 0 CPU parity {(double)eq / tot:P3}");
                }

                var pktWords = sliceWords[..(byteLen >> 2)];
                if (tree.AsSpan().StorageKind == Tree64StorageKind.Empty)
                    dirEntries[c] = GpuSceneChunkEntry.Empty;
                else if (tree.AsSpan().StorageKind == Tree64StorageKind.Uniform)
                    dirEntries[c] = GpuSceneChunkEntry.FromEncodedPacket(0u, pktWords);
                else
                {
                    uint baseW = (uint)arenaWords.Count;
                    dirEntries[c] = GpuSceneChunkEntry.FromEncodedPacket(baseW, pktWords);
                    foreach (uint w in pktWords) arenaWords.Add(w);
                }
            }

            // Pack 2x1x2 world grid into VRAM and test both RecordRayBatch and RecordRenderCamera (primary + shadowed):
            if (arenaWords.Count == 0) arenaWords.Add(0u);
            ulong dirBytes = (ulong)(dirEntries.Length * sizeof(GpuSceneChunkEntry));
            ulong arenaBytes = (ulong)(arenaWords.Count * sizeof(uint));
            using var dirBuf = vk.AllocateHostBuffer(dirBytes, BufferUsageFlags.StorageBufferBit);
            using var arenaBuf = vk.AllocateHostBuffer(arenaBytes, BufferUsageFlags.StorageBufferBit);
            dirEntries.AsSpan().CopyTo(dirBuf.AsSpan<GpuSceneChunkEntry>(dirEntries.Length));
            CollectionsMarshal.AsSpan(arenaWords).CopyTo(arenaBuf.AsSpan<uint>(arenaWords.Count));

            const int rayCount = 256;
            using var rayBuf = vk.AllocateHostBuffer((ulong)(rayCount * sizeof(GpuRayQuery)), BufferUsageFlags.StorageBufferBit);
            using var hitBuf = vk.AllocateHostBuffer((ulong)(rayCount * sizeof(GpuRayHitResult)), BufferUsageFlags.StorageBufferBit);
            using var rayBind = sceneRenderer.BindRayBatch(dirBuf.Buffer, dirBytes, arenaBuf.Buffer, arenaBytes, rayBuf.Buffer, rayBuf.SizeBytes, hitBuf.Buffer, hitBuf.SizeBytes);

            var rays = rayBuf.AsSpan<GpuRayQuery>(rayCount);
            var rng = new Random(9001);
            for (int i = 0; i < rayCount; i++)
            {
                Vector3 origin = new((float)(rng.NextDouble() * 140.0 - 6.0), (float)(42.0 + rng.NextDouble() * 30.0), (float)(rng.NextDouble() * 140.0 - 6.0));
                Vector3 target = new((float)(rng.NextDouble() * 120.0 + 4.0), (float)(rng.NextDouble() * 26.0 + 2.0), (float)(rng.NextDouble() * 120.0 + 4.0));
                rays[i] = new GpuRayQuery { Origin = origin, MaxDistance = 300f, Direction = Vector3.Normalize(target - origin) };
            }

            vk.Execute(cmd => sceneRenderer.RecordRayBatch(cmd, rayBind, gridX: 2, gridY: 1, gridZ: 2, chunkLevels: 6, rayCount: rayCount));

            var hits = hitBuf.AsSpan<GpuRayHitResult>(rayCount);
            int matched = 0, validHits = 0;
            for (int i = 0; i < rayCount; i++)
            {
                var q = rays[i];
                bool cpuHitOk = false;
                float bestDist = q.MaxDistance;
                ushort bestMat = 0;
                for (int cz = 0; cz < 2; cz++)
                    for (int cx = 0; cx < 2; cx++)
                    {
                        var t = cpuTrees[cx + 2 * cz];
                        if (t.AsSpan().StorageKind == Tree64StorageKind.Empty) continue;
                        if (t.Raycast(q.Origin - new Vector3(cx * 64f, 0f, cz * 64f), q.Direction, bestDist, out var ch))
                        {
                            cpuHitOk = true;
                            bestDist = ch.Distance;
                            bestMat = ch.Value;
                        }
                    }
                var gh = hits[i];
                if (cpuHitOk == gh.Hit && (!cpuHitOk || (bestMat == gh.Material && MathF.Abs(bestDist - gh.Distance) < 1e-2f)))
                    matched++;
                if (cpuHitOk) validHits++;
            }
            Assert.True(validHits > 100, $"Expected >100 multi-chunk hits, got {validHits}");
            Assert.True(matched >= rayCount - 2, $"Multi-chunk scene raybatch matched {matched}/{rayCount}");

            // Verify direct GPU camera rendering (both fast64 primary and shadowed general pipeline):
            const int imgW = 128, imgH = 72;
            ulong rgbaBytes = (ulong)(imgW * imgH * sizeof(uint));
            using var rgbaBuf = vk.AllocateHostBuffer(rgbaBytes, BufferUsageFlags.StorageBufferBit);
            using var camBind = sceneRenderer.BindCameraOutput(dirBuf.Buffer, dirBytes, arenaBuf.Buffer, arenaBytes, rgbaBuf.Buffer, rgbaBytes);

            Vector3 camOrigin = new(-18f, 76f, -18f);
            Vector3 fwd = Vector3.Normalize(new Vector3(56f, 20f, 56f) - camOrigin);
            Vector3 right = Vector3.Normalize(Vector3.Cross(fwd, Vector3.UnitY));
            Vector3 up = Vector3.Cross(right, fwd);
            var cam = new GpuSceneCamera
            {
                Origin = camOrigin, Forward = fwd, Right = right, Up = up,
                TanHalfFovY = 0.57735f, MaxDistance = 400f, Flags = 0u
            };
            vk.Execute(cmd => sceneRenderer.RecordRenderCamera(cmd, camBind, in cam, 2, 1, 2, 6, imgW, imgH));
            var primaryPx = rgbaBuf.AsSpan<uint>(imgW * imgH).ToArray();
            Assert.Contains(primaryPx, p => p != primaryPx[0]); // Non-trivial rendered image (sky + terrain)

            cam.Flags = 1u; // Enable directional sun shadows (general pipeline)
            vk.Execute(cmd => sceneRenderer.RecordRenderCamera(cmd, camBind, in cam, 2, 1, 2, 6, imgW, imgH));
            var shadowPx = rgbaBuf.AsSpan<uint>(imgW * imgH);
            int diffPx = 0;
            for (int i = 0; i < primaryPx.Length; i++)
                if (primaryPx[i] != shadowPx[i]) diffPx++;
            Assert.True(diffPx > 50, $"Expected directional shadows to darken terrain pixels, diff={diffPx}");
        }
        finally
        {
            foreach (var b in binds) b?.Dispose();
        }
    }
}
