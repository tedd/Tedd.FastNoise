using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;
using Tedd.FastNoise2.Procedural;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace Tedd.FastNoise2.Gpu;

/// <summary>
/// Startup-compiled pure-<c>float32</c> Vulkan compute producer for multi-layer, multi-output <see cref="CompiledGraph2"/>
/// kernels (including graphs compiled from <see cref="NoiseStack2"/>).
/// </summary>
/// <remarks>
/// <para>
/// Compiles the graph ONCE at startup into constant-baked, unrolled SPIR-V compute shaders where folded affine coordinate
/// matrices (<c>M_eff</c>), folded octave amplitudes, seeds, noise types, and fractal shapers are compile-time constants
/// (requiring no <c>shaderFloat64</c> while preserving planetary <see cref="double"/> precision through 32-byte per-octave
/// <c>Fn2OctaveOrigin</c> uploads).
/// </para>
/// <para>
/// Supports 2D/3D grids, single-dispatch multi-region batches (with automatic Y-tiled 2D-in-3D column hoisting on GPU),
/// arbitrary point-array batches, and both <see cref="GraphDataLayout2.Planar"/> and <see cref="GraphDataLayout2.Interleaved"/>
/// memory layouts.
/// </para>
/// </remarks>
public sealed unsafe class VulkanGraphProducer2 : IDisposable
{
    private const ulong MaxVkUpdateBytes = 65_536ul;

    private readonly Vk _vk;
    private readonly Device _device;
    private readonly CompiledGraph2 _graph;
    private readonly int _totalOriginSlots;
    private readonly bool _usesColumnHoisting;
    private readonly uint _yTileSize;
    private DescriptorSetLayout _setLayout;
    private DescriptorPool _pool;
    private PipelineLayout _layout;
    private Pipeline _gridPipeline;
    private Pipeline _pointsPipeline;
    private bool _disposed;

    [StructLayout(LayoutKind.Sequential, Size = 32)]
    private struct GpuGridChunkHeader
    {
        public float OriginXf, OriginYf, OriginZf, Step;
        public uint Width, Height, Depth, OutputElemOffset;
    }

    [StructLayout(LayoutKind.Sequential, Size = 32)]
    private struct PushParams
    {
        // For Grid: Raw0=chunkCount, Raw1=zSlicesPerChunk
        // For Points: F0..F2=worldOriginF, Raw4=sampleCount
        public float F0, F1, F2, F3;
        public uint U0, U1, U2, U3;
    }

    /// <summary>
    /// Compiles specialized SPIR-V compute pipelines for <paramref name="graph"/> once on an existing Vulkan device.
    /// </summary>
    public VulkanGraphProducer2(
        Vk vk,
        Device device,
        CompiledGraph2 graph,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar,
        GraphDataLayout2 pointInputLayout = GraphDataLayout2.Planar,
        uint maxBindings = 256)
    {
        ArgumentNullException.ThrowIfNull(vk);
        ArgumentNullException.ThrowIfNull(graph);
        ArgumentOutOfRangeException.ThrowIfZero(maxBindings);

        _vk = vk;
        _device = device;
        _graph = graph;
        OutputLayout = outputLayout;
        PointInputLayout = pointInputLayout;
        _totalOriginSlots = Math.Max(1, graph.TotalOctaveCount);

        try
        {
            DescriptorSetLayoutBinding* bindings = stackalloc DescriptorSetLayoutBinding[3]
            {
                new(0, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit),
                new(1, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit),
                new(2, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit)
            };
            var setInfo = new DescriptorSetLayoutCreateInfo
            {
                SType = StructureType.DescriptorSetLayoutCreateInfo,
                BindingCount = 3,
                PBindings = bindings
            };
            Check(vk.CreateDescriptorSetLayout(device, in setInfo, null, out _setLayout));

            var poolSize = new DescriptorPoolSize(DescriptorType.StorageBuffer, maxBindings * 3);
            var poolInfo = new DescriptorPoolCreateInfo
            {
                SType = StructureType.DescriptorPoolCreateInfo,
                MaxSets = maxBindings,
                Flags = DescriptorPoolCreateFlags.FreeDescriptorSetBit,
                PoolSizeCount = 1,
                PPoolSizes = &poolSize
            };
            Check(vk.CreateDescriptorPool(device, in poolInfo, null, out _pool));

            var setLayout = _setLayout;
            var pushRange = new PushConstantRange(ShaderStageFlags.ComputeBit, 0, (uint)sizeof(PushParams));
            var layoutInfo = new PipelineLayoutCreateInfo
            {
                SType = StructureType.PipelineLayoutCreateInfo,
                SetLayoutCount = 1,
                PSetLayouts = &setLayout,
                PushConstantRangeCount = 1,
                PPushConstantRanges = &pushRange
            };
            Check(vk.CreatePipelineLayout(device, in layoutInfo, null, out _layout));

            if (graph.InputCount <= 3)
            {
                string gridGlsl = FastNoise2GlslGenerator.GenerateGridBatchShader(
                    graph, outputLayout, out _usesColumnHoisting, out _yTileSize);
                _gridPipeline = BuildPipeline(gridGlsl, "fn2_graph_grid.comp");
            }

            string ptsGlsl = FastNoise2GlslGenerator.GeneratePointsBatchShader(graph, pointInputLayout, outputLayout);
            _pointsPipeline = BuildPipeline(ptsGlsl, "fn2_graph_points.comp");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Output memory layout compiled into this producer's shaders.</summary>
    public GraphDataLayout2 OutputLayout { get; }

    /// <summary>Input memory layout compiled into this producer's point-batch shader.</summary>
    public GraphDataLayout2 PointInputLayout { get; }

    /// <summary>Number of inputs required by the compiled graph.</summary>
    public int InputCount => _graph.InputCount;

    /// <summary>Number of outputs written per sample by the compiled graph.</summary>
    public int OutputCount => _graph.OutputCount;

    /// <summary>True when the 3D grid pipeline uses Y-tiled 2D-in-3D column hoisting in GPU registers.</summary>
    public bool UsesColumnHoisting => _usesColumnHoisting;

    /// <summary>Origin buffer bytes required for <paramref name="chunkCount"/> chunks/regions (32 bytes per octave slot).</summary>
    public ulong RequiredOriginBytes(int chunkCount = 1)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(chunkCount, 1);
        return checked((ulong)chunkCount * (ulong)_totalOriginSlots * (ulong)sizeof(OctaveOrigin));
    }

    /// <summary>Chunk descriptor header buffer bytes required for <paramref name="chunkCount"/> regions in a grid batch.</summary>
    public static ulong RequiredChunkHeaderBytes(int chunkCount = 1)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(chunkCount, 1);
        return checked((ulong)chunkCount * (ulong)sizeof(GpuGridChunkHeader));
    }

    /// <summary>Output buffer bytes required for <paramref name="totalSamples"/> across all outputs.</summary>
    public ulong RequiredOutputBytes(long totalSamples)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(totalSamples);
        return checked((ulong)Math.Max(1L, totalSamples) * (ulong)_graph.OutputCount * sizeof(float));
    }

    /// <summary>Point input buffer bytes required for <paramref name="sampleCount"/> multi-channel records.</summary>
    public ulong RequiredPointInputBytes(long sampleCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(sampleCount);
        return checked((ulong)Math.Max(1L, sampleCount * Math.Max(1, _graph.InputCount)) * sizeof(float));
    }

    /// <summary>Generates inspectable pure-FP32 GLSL source for the grid/batch compute shader (callable without a Vulkan device).</summary>
    public static string GenerateGridShaderSource(
        CompiledGraph2 graph, GraphDataLayout2 outputLayout = GraphDataLayout2.Planar) =>
        FastNoise2GlslGenerator.GenerateGridBatchShader(graph, outputLayout, out _, out _);

    /// <summary>Compiles the grid/batch SPIR-V shader offline without a Vulkan device.</summary>
    public static byte[] CompileGridShader(
        CompiledGraph2 graph, GraphDataLayout2 outputLayout = GraphDataLayout2.Planar) =>
        GlslCompiler2.CompileCompute(GenerateGridShaderSource(graph, outputLayout), "fn2_graph_grid.comp");

    /// <summary>Generates inspectable pure-FP32 GLSL source for the point-batch compute shader (callable without a Vulkan device).</summary>
    public static string GeneratePointsShaderSource(
        CompiledGraph2 graph,
        GraphDataLayout2 inputLayout = GraphDataLayout2.Planar,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar) =>
        FastNoise2GlslGenerator.GeneratePointsBatchShader(graph, inputLayout, outputLayout);

    /// <summary>Compiles the point-batch SPIR-V shader offline without a Vulkan device.</summary>
    public static byte[] CompilePointsShader(
        CompiledGraph2 graph,
        GraphDataLayout2 inputLayout = GraphDataLayout2.Planar,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar) =>
        GlslCompiler2.CompileCompute(GeneratePointsShaderSource(graph, inputLayout, outputLayout), "fn2_graph_points.comp");

    /// <summary>
    /// Binds buffers for 2D/3D grid or multi-region grid batch recording.
    /// <paramref name="originBuffer"/> and <paramref name="chunkHeaderBuffer"/> require <c>StorageBuffer | TransferDst</c>.
    /// </summary>
    public GridBinding BindGrid(
        Buffer originBuffer, ulong originCapacity,
        Buffer chunkHeaderBuffer, ulong chunkHeaderCapacity,
        Buffer outputBuffer, ulong outputCapacity,
        ulong originOffset = 0, ulong chunkHeaderOffset = 0, ulong outputOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_gridPipeline.Handle == 0)
            throw new InvalidOperationException($"Grid execution requires InputCount <= 3 (graph has {_graph.InputCount}).");

        DescriptorSet set = AllocateAndWriteSet(
            originBuffer, originOffset, originCapacity,
            chunkHeaderBuffer, chunkHeaderOffset, chunkHeaderCapacity,
            outputBuffer, outputOffset, outputCapacity);

        return new GridBinding(
            this, set,
            originBuffer, originOffset, originCapacity,
            chunkHeaderBuffer, chunkHeaderOffset, chunkHeaderCapacity,
            outputCapacity);
    }

    /// <summary>
    /// Binds buffers for arbitrary point-array batch recording.
    /// <paramref name="originBuffer"/> requires <c>StorageBuffer | TransferDst</c>.
    /// </summary>
    public PointsBinding BindPoints(
        Buffer originBuffer, ulong originCapacity,
        Buffer inputBuffer, ulong inputCapacity,
        Buffer outputBuffer, ulong outputCapacity,
        ulong originOffset = 0, ulong inputOffset = 0, ulong outputOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (originCapacity < RequiredOriginBytes(1))
            throw new ArgumentException($"Origin buffer requires at least {RequiredOriginBytes(1)} bytes.", nameof(originCapacity));

        DescriptorSet set = AllocateAndWriteSet(
            originBuffer, originOffset, originCapacity,
            inputBuffer, inputOffset, inputCapacity,
            outputBuffer, outputOffset, outputCapacity);

        return new PointsBinding(this, set, originBuffer, originOffset, originCapacity, inputCapacity, outputCapacity);
    }

    /// <summary>Records a single 2D grid fill onto <paramref name="cmd"/>.</summary>
    public void RecordGrid2D(CommandBuffer cmd, GridBinding binding, in WorldRegion2D region)
    {
        ReadOnlySpan<WorldRegion2D> one = MemoryMarshal.CreateReadOnlySpan(ref Unsafe.AsRef(in region), 1);
        RecordGridBatch2D(cmd, binding, one);
    }

    /// <summary>Records a single 3D grid fill onto <paramref name="cmd"/>.</summary>
    public void RecordGrid3D(CommandBuffer cmd, GridBinding binding, in WorldRegion3D region)
    {
        ReadOnlySpan<WorldRegion3D> one = MemoryMarshal.CreateReadOnlySpan(ref Unsafe.AsRef(in region), 1);
        RecordGridBatch3D(cmd, binding, one);
    }

    /// <summary>
    /// Records an entire multi-region 2D batch in a SINGLE GPU compute dispatch with one shared upload barrier.
    /// Each region's outputs are packed sequentially in <c>outputBuffer</c> starting at cumulative <c>SampleCount * OutputCount</c>.
    /// </summary>
    public void RecordGridBatch2D(CommandBuffer cmd, GridBinding binding, ReadOnlySpan<WorldRegion2D> regions)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(binding);
        if (_graph.InputCount > 2)
            throw new InvalidOperationException($"2D grid batch requires InputCount <= 2 (graph requires {_graph.InputCount}).");
        int count = regions.Length;
        if (count == 0) return;

        ulong needOrig = RequiredOriginBytes(count);
        ulong needHdr = RequiredChunkHeaderBytes(count);
        if (binding.OriginCapacity < needOrig)
            throw new ArgumentException($"Origin buffer requires {needOrig} bytes for {count} regions.", nameof(binding));
        if (binding.ChunkHeaderCapacity < needHdr)
            throw new ArgumentException($"Chunk header buffer requires {needHdr} bytes for {count} regions.", nameof(binding));

        int totalOrigins = checked(count * _totalOriginSlots);
        OctaveOrigin[] rentedOrigs = ArrayPool<OctaveOrigin>.Shared.Rent(totalOrigins);
        GpuGridChunkHeader[] rentedHdrs = ArrayPool<GpuGridChunkHeader>.Shared.Rent(count);
        try
        {
            uint maxW = 0, maxH = 0;
            ulong elemCursor = 0;
            for (int c = 0; c < count; c++)
            {
                ref readonly var r = ref regions[c];
                r.Validate(r.SampleCount);
                if ((uint)r.Width > maxW) maxW = (uint)r.Width;
                if ((uint)r.Height > maxH) maxH = (uint)r.Height;

                rentedHdrs[c] = new GpuGridChunkHeader
                {
                    OriginXf = (float)r.OriginX,
                    OriginYf = (float)r.OriginY,
                    OriginZf = 0f,
                    Step = r.Step,
                    Width = (uint)r.Width,
                    Height = (uint)r.Height,
                    Depth = 1u,
                    OutputElemOffset = checked((uint)elemCursor)
                };
                elemCursor = checked(elemCursor + (ulong)r.SampleCount * (ulong)_graph.OutputCount);

                Span<OctaveOrigin> slice = rentedOrigs.AsSpan(c * _totalOriginSlots, _totalOriginSlots);
                if (_graph.TotalOctaveCount > 0)
                    _graph.FillOctaveOrigins(r.OriginX, r.OriginY, 0.0, slice);
                else
                    slice[0] = default;
            }

            ulong needOut = checked(elemCursor * sizeof(float));
            if (binding.OutputCapacity < needOut)
                throw new ArgumentException($"Output buffer requires {needOut} bytes for batch.", nameof(binding));

            fixed (OctaveOrigin* pOrig = rentedOrigs)
                CmdUpdateBufferChunked(cmd, binding.OriginBuffer, binding.OriginOffset, pOrig, needOrig);
            fixed (GpuGridChunkHeader* pHdr = rentedHdrs)
                CmdUpdateBufferChunked(cmd, binding.ChunkHeaderBuffer, binding.ChunkHeaderOffset, pHdr, needHdr);

            Barrier(cmd, PipelineStageFlags.TransferBit, AccessFlags.TransferWriteBit,
                PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit);

            var pc = new PushParams { U0 = (uint)count, U1 = 1u };
            var set = binding.Set;
            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _gridPipeline);
            _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
            // Note: shader Push layout is uvec4 gridInfo at offset 0 -> pass &pc.U0!
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, 16u, &pc.U0);
            _vk.CmdDispatch(cmd, (maxW + 7u) / 8u, (maxH + 7u) / 8u, (uint)count);

            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit,
                AccessFlags.ShaderReadBit | AccessFlags.TransferReadBit);
        }
        finally
        {
            ArrayPool<OctaveOrigin>.Shared.Return(rentedOrigs);
            ArrayPool<GpuGridChunkHeader>.Shared.Return(rentedHdrs);
        }
    }

    /// <summary>
    /// Records an entire multi-region 3D batch in a SINGLE GPU compute dispatch with one shared upload barrier.
    /// Automatically uses Y-tiled 2D-in-3D column hoisting when the graph contains Y-invariant 2D layers.
    /// </summary>
    public void RecordGridBatch3D(CommandBuffer cmd, GridBinding binding, ReadOnlySpan<WorldRegion3D> regions)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(binding);
        if (_gridPipeline.Handle == 0)
            throw new InvalidOperationException($"3D grid batch requires InputCount <= 3 (graph requires {_graph.InputCount}).");
        int count = regions.Length;
        if (count == 0) return;

        ulong needOrig = RequiredOriginBytes(count);
        ulong needHdr = RequiredChunkHeaderBytes(count);
        if (binding.OriginCapacity < needOrig)
            throw new ArgumentException($"Origin buffer requires {needOrig} bytes for {count} regions.", nameof(binding));
        if (binding.ChunkHeaderCapacity < needHdr)
            throw new ArgumentException($"Chunk header buffer requires {needHdr} bytes for {count} regions.", nameof(binding));

        int totalOrigins = checked(count * _totalOriginSlots);
        OctaveOrigin[] rentedOrigs = ArrayPool<OctaveOrigin>.Shared.Rent(totalOrigins);
        GpuGridChunkHeader[] rentedHdrs = ArrayPool<GpuGridChunkHeader>.Shared.Rent(count);
        try
        {
            uint maxW = 0, maxH = 0, maxD = 0;
            ulong elemCursor = 0;
            for (int c = 0; c < count; c++)
            {
                ref readonly var r = ref regions[c];
                r.Validate(r.SampleCount);
                if ((uint)r.Width > maxW) maxW = (uint)r.Width;
                if ((uint)r.Height > maxH) maxH = (uint)r.Height;
                if ((uint)r.Depth > maxD) maxD = (uint)r.Depth;

                rentedHdrs[c] = new GpuGridChunkHeader
                {
                    OriginXf = (float)r.OriginX,
                    OriginYf = (float)r.OriginY,
                    OriginZf = (float)r.OriginZ,
                    Step = r.Step,
                    Width = (uint)r.Width,
                    Height = (uint)r.Height,
                    Depth = (uint)r.Depth,
                    OutputElemOffset = checked((uint)elemCursor)
                };
                elemCursor = checked(elemCursor + (ulong)r.SampleCount * (ulong)_graph.OutputCount);

                Span<OctaveOrigin> slice = rentedOrigs.AsSpan(c * _totalOriginSlots, _totalOriginSlots);
                if (_graph.TotalOctaveCount > 0)
                    _graph.FillOctaveOrigins(r.OriginX, r.OriginY, r.OriginZ, slice);
                else
                    slice[0] = default;
            }

            ulong needOut = checked(elemCursor * sizeof(float));
            if (binding.OutputCapacity < needOut)
                throw new ArgumentException($"Output buffer requires {needOut} bytes for batch.", nameof(binding));

            fixed (OctaveOrigin* pOrig = rentedOrigs)
                CmdUpdateBufferChunked(cmd, binding.OriginBuffer, binding.OriginOffset, pOrig, needOrig);
            fixed (GpuGridChunkHeader* pHdr = rentedHdrs)
                CmdUpdateBufferChunked(cmd, binding.ChunkHeaderBuffer, binding.ChunkHeaderOffset, pHdr, needHdr);

            Barrier(cmd, PipelineStageFlags.TransferBit, AccessFlags.TransferWriteBit,
                PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit);

            uint zSlicesPerChunk;
            uint gx, gy, gz;
            if (_usesColumnHoisting)
            {
                zSlicesPerChunk = (maxH + _yTileSize - 1u) / _yTileSize;
                gx = (maxW + 7u) / 8u;
                gy = (maxD + 7u) / 8u;
                gz = checked((uint)count * zSlicesPerChunk);
            }
            else
            {
                zSlicesPerChunk = maxD;
                gx = (maxW + 7u) / 8u;
                gy = (maxH + 7u) / 8u;
                gz = checked((uint)count * zSlicesPerChunk);
            }

            var pc = new PushParams { U0 = (uint)count, U1 = zSlicesPerChunk };
            var set = binding.Set;
            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _gridPipeline);
            _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, 16u, &pc.U0);
            _vk.CmdDispatch(cmd, gx, gy, gz);

            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit,
                AccessFlags.ShaderReadBit | AccessFlags.TransferReadBit);
        }
        finally
        {
            ArrayPool<OctaveOrigin>.Shared.Return(rentedOrigs);
            ArrayPool<GpuGridChunkHeader>.Shared.Return(rentedHdrs);
        }
    }

    /// <summary>
    /// Records an arbitrary point-array batch of <paramref name="sampleCount"/> records anchored at planetary world origin
    /// <c>(originX, originY, originZ)</c> onto <paramref name="cmd"/>.
    /// </summary>
    public void RecordPoints(
        CommandBuffer cmd,
        PointsBinding binding,
        int sampleCount,
        double originX = 0.0,
        double originY = 0.0,
        double originZ = 0.0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(binding);
        ArgumentOutOfRangeException.ThrowIfNegative(sampleCount);
        if (sampleCount == 0) return;

        ulong needIn = RequiredPointInputBytes(sampleCount);
        ulong needOut = RequiredOutputBytes(sampleCount);
        if (binding.InputCapacity < needIn)
            throw new ArgumentException($"Input buffer requires {needIn} bytes for {sampleCount} samples.", nameof(binding));
        if (binding.OutputCapacity < needOut)
            throw new ArgumentException($"Output buffer requires {needOut} bytes for {sampleCount} samples.", nameof(binding));

        ulong needOrig = RequiredOriginBytes(1);
        OctaveOrigin[] rentedOrigs = ArrayPool<OctaveOrigin>.Shared.Rent(_totalOriginSlots);
        try
        {
            Span<OctaveOrigin> slice = rentedOrigs.AsSpan(0, _totalOriginSlots);
            if (_graph.TotalOctaveCount > 0)
                _graph.FillOctaveOrigins(originX, originY, originZ, slice);
            else
                slice[0] = default;

            fixed (OctaveOrigin* pOrig = rentedOrigs)
                CmdUpdateBufferChunked(cmd, binding.OriginBuffer, binding.OriginOffset, pOrig, needOrig);

            Barrier(cmd, PipelineStageFlags.TransferBit, AccessFlags.TransferWriteBit,
                PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit);

            var pc = new PushParams
            {
                F0 = (float)originX,
                F1 = (float)originY,
                F2 = (float)originZ,
                F3 = 0f,
                U0 = (uint)sampleCount
            };
            var set = binding.Set;
            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _pointsPipeline);
            _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(PushParams), &pc);
            _vk.CmdDispatch(cmd, ((uint)sampleCount + 63u) / 64u, 1u, 1u);

            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit,
                AccessFlags.ShaderReadBit | AccessFlags.TransferReadBit);
        }
        finally
        {
            ArrayPool<OctaveOrigin>.Shared.Return(rentedOrigs);
        }
    }

    private DescriptorSet AllocateAndWriteSet(
        Buffer b0, ulong off0, ulong cap0,
        Buffer b1, ulong off1, ulong cap1,
        Buffer b2, ulong off2, ulong cap2)
    {
        var layout = _setLayout;
        var alloc = new DescriptorSetAllocateInfo
        {
            SType = StructureType.DescriptorSetAllocateInfo,
            DescriptorPool = _pool,
            DescriptorSetCount = 1,
            PSetLayouts = &layout
        };
        Check(_vk.AllocateDescriptorSets(_device, in alloc, out var set));

        DescriptorBufferInfo* infos = stackalloc DescriptorBufferInfo[3]
        {
            new(b0, off0, cap0),
            new(b1, off1, cap1),
            new(b2, off2, cap2)
        };
        WriteDescriptorSet* writes = stackalloc WriteDescriptorSet[3];
        for (uint i = 0; i < 3; i++)
        {
            writes[i] = new WriteDescriptorSet
            {
                SType = StructureType.WriteDescriptorSet,
                DstSet = set,
                DstBinding = i,
                DescriptorCount = 1,
                DescriptorType = DescriptorType.StorageBuffer,
                PBufferInfo = infos + i
            };
        }
        _vk.UpdateDescriptorSets(_device, 3, writes, 0, null);
        return set;
    }

    private void CmdUpdateBufferChunked(CommandBuffer cmd, Buffer buffer, ulong offset, void* data, ulong totalBytes)
    {
        byte* src = (byte*)data;
        ulong done = 0;
        while (done < totalBytes)
        {
            ulong chunk = Math.Min(MaxVkUpdateBytes, totalBytes - done);
            _vk.CmdUpdateBuffer(cmd, buffer, offset + done, chunk, src + done);
            done += chunk;
        }
    }

    private Pipeline BuildPipeline(string glsl, string name)
    {
        byte[] spirv = GlslCompiler2.CompileCompute(glsl, name);
        fixed (byte* pCode = spirv)
        {
            var modInfo = new ShaderModuleCreateInfo
            {
                SType = StructureType.ShaderModuleCreateInfo,
                CodeSize = (nuint)spirv.Length,
                PCode = (uint*)pCode
            };
            Check(_vk.CreateShaderModule(_device, in modInfo, null, out var module));
            try
            {
                byte* entry = stackalloc byte[] { (byte)'m', (byte)'a', (byte)'i', (byte)'n', 0 };
                var stage = new PipelineShaderStageCreateInfo
                {
                    SType = StructureType.PipelineShaderStageCreateInfo,
                    Stage = ShaderStageFlags.ComputeBit,
                    Module = module,
                    PName = entry
                };
                var pipeInfo = new ComputePipelineCreateInfo
                {
                    SType = StructureType.ComputePipelineCreateInfo,
                    Stage = stage,
                    Layout = _layout
                };
                Check(_vk.CreateComputePipelines(_device, default, 1, in pipeInfo, null, out var pipeline));
                return pipeline;
            }
            finally
            {
                _vk.DestroyShaderModule(_device, module, null);
            }
        }
    }

    private void Barrier(
        CommandBuffer cmd,
        PipelineStageFlags srcStage, AccessFlags srcAccess,
        PipelineStageFlags dstStage, AccessFlags dstAccess)
    {
        var b = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = srcAccess,
            DstAccessMask = dstAccess
        };
        _vk.CmdPipelineBarrier(cmd, srcStage, dstStage, 0, 1, in b, 0, null, 0, null);
    }

    private static void Check(Result r)
    {
        if (r != Result.Success) throw new InvalidOperationException($"Vulkan error: {r}");
    }

    /// <summary>Releases compiled Vulkan pipelines and descriptor resources.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_gridPipeline.Handle != 0) _vk.DestroyPipeline(_device, _gridPipeline, null);
        if (_pointsPipeline.Handle != 0) _vk.DestroyPipeline(_device, _pointsPipeline, null);
        if (_layout.Handle != 0) _vk.DestroyPipelineLayout(_device, _layout, null);
        if (_pool.Handle != 0) _vk.DestroyDescriptorPool(_device, _pool, null);
        if (_setLayout.Handle != 0) _vk.DestroyDescriptorSetLayout(_device, _setLayout, null);
    }

    /// <summary>Descriptor binding for 2D/3D grid and multi-region batch execution.</summary>
    public sealed class GridBinding : IDisposable
    {
        internal readonly VulkanGraphProducer2 Owner;
        internal readonly DescriptorSet Set;
        internal readonly Buffer OriginBuffer;
        internal readonly ulong OriginOffset;
        internal readonly ulong OriginCapacity;
        internal readonly Buffer ChunkHeaderBuffer;
        internal readonly ulong ChunkHeaderOffset;
        internal readonly ulong ChunkHeaderCapacity;
        internal readonly ulong OutputCapacity;
        private bool _disposed;

        internal GridBinding(
            VulkanGraphProducer2 owner, DescriptorSet set,
            Buffer originBuffer, ulong originOffset, ulong originCapacity,
            Buffer chunkHeaderBuffer, ulong chunkHeaderOffset, ulong chunkHeaderCapacity,
            ulong outputCapacity)
        {
            Owner = owner; Set = set;
            OriginBuffer = originBuffer; OriginOffset = originOffset; OriginCapacity = originCapacity;
            ChunkHeaderBuffer = chunkHeaderBuffer; ChunkHeaderOffset = chunkHeaderOffset; ChunkHeaderCapacity = chunkHeaderCapacity;
            OutputCapacity = outputCapacity;
        }

        /// <summary>Frees the descriptor set.</summary>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (!Owner._disposed)
            {
                var set = Set;
                Check(Owner._vk.FreeDescriptorSets(Owner._device, Owner._pool, 1, in set));
            }
        }
    }

    /// <summary>Descriptor binding for arbitrary point-array batch execution.</summary>
    public sealed class PointsBinding : IDisposable
    {
        internal readonly VulkanGraphProducer2 Owner;
        internal readonly DescriptorSet Set;
        internal readonly Buffer OriginBuffer;
        internal readonly ulong OriginOffset;
        internal readonly ulong OriginCapacity;
        internal readonly ulong InputCapacity;
        internal readonly ulong OutputCapacity;
        private bool _disposed;

        internal PointsBinding(
            VulkanGraphProducer2 owner, DescriptorSet set,
            Buffer originBuffer, ulong originOffset, ulong originCapacity,
            ulong inputCapacity, ulong outputCapacity)
        {
            Owner = owner; Set = set;
            OriginBuffer = originBuffer; OriginOffset = originOffset; OriginCapacity = originCapacity;
            InputCapacity = inputCapacity; OutputCapacity = outputCapacity;
        }

        /// <summary>Frees the descriptor set.</summary>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (!Owner._disposed)
            {
                var set = Set;
                Check(Owner._vk.FreeDescriptorSets(Owner._device, Owner._pool, 1, in set));
            }
        }
    }
}
