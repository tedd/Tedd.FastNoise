using System;
using System.Buffers;
using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Tedd.FastNoise2.Internal;
using Tedd.FastNoise2.Procedural;
using Tedd.Voxtree;

namespace Tedd.FastNoise2.Voxtree;

/// <summary>
/// Compiles procedural terrain and 3D volumetric recipes top-down directly into word-aligned
/// <see cref="Tree64{T}"/> sparse voxel trees without allocating or evaluating a dense voxel array.
/// </summary>
/// <remarks>
/// <para>
/// Supports two high-throughput pipelines built on <see cref="ITree64FastSampler{T}"/> and
/// <see cref="Tree64{T}.BuildTopDownFastParallel{TSampler}(TSampler)"/>:
/// </para>
/// <list type="number">
/// <item><description>
/// <b>Staged Column + 3D Voxel Graph (<see cref="CompileTerrain"/> / <see cref="TryCompileTerrain(CompiledGraph2, CompiledGraph2, int, double, double, double, Span{byte}, out int, float, int, bool)"/>):</b>
/// Evaluates a 2D/horizontal column graph once across <c>side x side</c> columns in AVX2 SIMD, builds a <c>2x2</c>
/// min/max interval pyramid over every column output, and propagates exact spatial intervals through the 3D voxel/cave
/// material graph top-down via Tedd.Voxtree's L3-aware parallel builder. Empty sky, solid deep rock, and uniform ocean
/// blocks collapse at <c>64^3</c>, <c>16^3</c>, or <c>4^3</c> with zero 3D voxel evaluation.
/// </description></item>
/// <item><description>
/// <b>Pure 3D Volumetric Graph (<see cref="CompileVolume"/> / <see cref="TryCompileVolume(CompiledGraph2, int, double, double, double, Span{byte}, out int, float, int, bool)"/>):</b>
/// Propagates 3D spatial intervals directly through any <see cref="CompiledGraph2"/> material graph with O(1) whole-chunk
/// collapse via <see cref="ITree64FastSampler{T}.TryClassifySubcube"/>, evaluating only surface-crossing <c>4x4x4</c>
/// leaf bricks directly into compacted <see cref="Tree64{T}"/> value storage.
/// </description></item>
/// </list>
/// <para>
/// Set <c>minLeafLevel &gt; 0</c> (e.g. <c>2</c> for <c>4^3</c> leaves or <c>4</c> for <c>16^3</c> leaves) to generate
/// distant chunks at coarser LOD directly inside the same <see cref="Tree64{T}"/> binary layout.
/// </para>
/// </remarks>
public static class Voxtree64Compiler
{
    /// <summary>
    /// Compiles a pure 3D volumetric material graph (inputs 0=X, 1=Y, 2=Z; output 0 = <see cref="ushort"/> material ID, 0 = air)
    /// top-down into a word-aligned <see cref="Tree64{T}"/> of <see cref="ushort"/>.
    /// </summary>
    public static Tree64<ushort> CompileVolume(
        CompiledGraph2 materialGraph,
        int levels,
        double originX,
        double originY,
        double originZ,
        float step = 1f,
        int minLeafLevel = 0)
    {
        ValidateVolumeArgs(materialGraph, levels, step, minLeafLevel);

        if (levels >= 3 && levels <= 9 && (levels - minLeafLevel) >= 1
            && materialGraph.TryGetColumnHoistPlan(out var colGraph, out var voxGraph))
        {
            return CompileHoistedVolume(materialGraph, colGraph, voxGraph, levels, originX, originY, originZ, step, minLeafLevel);
        }

        var ctx = materialGraph.CreateChunkContext(originX, originY, originZ);
        var state = VolumeSamplerState.Acquire(materialGraph, ctx, step, levels, minLeafLevel, out bool ownsCached);
        try
        {
            var sampler = new VolumeTopDownSampler(state);
            var tree = new Tree64<ushort>(levels);
            if (levels >= 5 && Environment.ProcessorCount > 1)
                tree.BuildTopDownFastParallel(sampler);
            else
                tree.BuildTopDownFast(ref sampler);
            return tree;
        }
        finally
        {
            VolumeSamplerState.Release(state, ownsCached);
        }
    }

    /// <summary>
    /// Compiles a pure 3D volumetric material graph top-down directly into a caller-owned byte buffer
    /// (zero result-array allocation).
    /// </summary>
    public static bool TryCompileVolume(
        CompiledGraph2 materialGraph,
        int levels,
        double originX,
        double originY,
        double originZ,
        Span<byte> destination,
        out int bytesWritten,
        float step = 1f,
        int minLeafLevel = 0,
        bool parallel = true)
    {
        ValidateVolumeArgs(materialGraph, levels, step, minLeafLevel);

        if (levels >= 3 && levels <= 9 && (levels - minLeafLevel) >= 1
            && materialGraph.TryGetColumnHoistPlan(out var colGraph, out var voxGraph))
        {
            return TryCompileHoistedVolume(
                materialGraph, colGraph, voxGraph, levels, originX, originY, originZ,
                destination, out bytesWritten, step, minLeafLevel, parallel);
        }

        var ctx = materialGraph.CreateChunkContext(originX, originY, originZ);
        var state = VolumeSamplerState.Acquire(materialGraph, ctx, step, levels, minLeafLevel, out bool ownsCached);
        try
        {
            var sampler = new VolumeTopDownSampler(state);
            if (parallel && levels >= 5 && Environment.ProcessorCount > 1)
                return Tree64<ushort>.TryBuildTopDownFastParallel(levels, sampler, destination, out bytesWritten);
            return Tree64<ushort>.TryBuildTopDownFast(levels, ref sampler, destination, out bytesWritten);
        }
        finally
        {
            VolumeSamplerState.Release(state, ownsCached);
        }
    }

    [SkipLocalsInit]
    private static bool TryClassifyWholeVolumeChunk(
        CompiledGraph2 materialGraph,
        double originX, double originY, double originZ,
        int side, float step, out ushort uniformMaterial)
    {
        var fullCtx = materialGraph.CreateChunkContext(originX, originY, originZ);
        int n = materialGraph.Nodes.Count;
        Span<FloatInterval> regs = n <= 64
            ? stackalloc FloatInterval[n]
            : SamplerThreadScratch.GetIntervals(n);
        Span<FloatInterval> localIn = stackalloc FloatInterval[3];
        float extent = MathF.Max(0f, (side - 1) * step);
        localIn[0] = new FloatInterval(0f, extent);
        localIn[1] = new FloatInterval(0f, extent);
        localIn[2] = new FloatInterval(0f, extent);
        fullCtx.EvaluateIntervalsCore(localIn, regs);
        FloatInterval matRange = regs[materialGraph.Outputs[0]];
        int minMat = ClampMaterial(matRange.Min);
        int maxMat = ClampMaterial(matRange.Max);
        if (minMat == maxMat && matRange.Max - matRange.Min < 0.5f)
        {
            uniformMaterial = (ushort)minMat;
            return true;
        }
        uniformMaterial = 0;
        return false;
    }

    private static Tree64<ushort> CompileHoistedVolume(
        CompiledGraph2 materialGraph,
        CompiledGraph2 colGraph,
        CompiledGraph2 voxGraph,
        int levels,
        double originX, double originY, double originZ,
        float step, int minLeafLevel)
    {
        int k = colGraph.OutputCount;
        int side = 1 << levels;
        if (TryClassifyWholeVolumeChunk(materialGraph, originX, originY, originZ, side, step, out ushort uniformMat))
            return new Tree64<ushort>(levels, uniformMat);

        int colStep = 1 << minLeafLevel;
        int gridSide = Math.Max(1, side >> minLeafLevel);
        float colWorldStep = step * colStep;
        float halfOffset = (colStep - 1) * 0.5f * step;

        // Hoisted ColumnGraph takes (X, Y=0, Z) at inputs (0, 1, 2).
        var colCtx = colGraph.CreateChunkContext(originX + halfOffset, originY, originZ + halfOffset);
        var voxCtx = voxGraph.CreateChunkContext(originX, originY, originZ);

        int colTotal = gridSide * gridSide;
        float[] colValues = ArrayPool<float>.Shared.Rent(colTotal * k);
        try
        {
            EvaluateColumnGridSimd(colGraph, colCtx, gridSide, colWorldStep, k, colValues, columnIs3D: true, parallel: true);
            using var pyramid = new ColumnIntervalPyramid(colValues, gridSide, minLeafLevel, levels, k);

            var state = StagedTerrainSamplerState.Acquire(
                voxGraph, voxCtx, in pyramid, colValues, gridSide, levels, minLeafLevel, k, step, out bool ownsCached);
            try
            {
                var sampler = new StagedTerrainTopDownSampler(state);
                var tree = new Tree64<ushort>(levels);
                if (levels >= 5 && Environment.ProcessorCount > 1)
                    tree.BuildTopDownFastParallel(sampler);
                else
                    tree.BuildTopDownFast(ref sampler);
                return tree;
            }
            finally
            {
                StagedTerrainSamplerState.Release(state, ownsCached);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colValues);
        }
    }

    private static bool TryCompileHoistedVolume(
        CompiledGraph2 materialGraph,
        CompiledGraph2 colGraph,
        CompiledGraph2 voxGraph,
        int levels,
        double originX, double originY, double originZ,
        Span<byte> destination,
        out int bytesWritten,
        float step, int minLeafLevel, bool parallel)
    {
        int k = colGraph.OutputCount;
        int side = 1 << levels;
        if (TryClassifyWholeVolumeChunk(materialGraph, originX, originY, originZ, side, step, out ushort uniformMat))
            return Tree64<ushort>.TryBuildUniform(uniformMat, levels, destination, out bytesWritten);

        int colStep = 1 << minLeafLevel;
        int gridSide = Math.Max(1, side >> minLeafLevel);
        float colWorldStep = step * colStep;
        float halfOffset = (colStep - 1) * 0.5f * step;

        var colCtx = colGraph.CreateChunkContext(originX + halfOffset, originY, originZ + halfOffset);
        var voxCtx = voxGraph.CreateChunkContext(originX, originY, originZ);

        int colTotal = gridSide * gridSide;
        float[] colValues = ArrayPool<float>.Shared.Rent(colTotal * k);
        try
        {
            EvaluateColumnGridSimd(colGraph, colCtx, gridSide, colWorldStep, k, colValues, columnIs3D: true, parallel: parallel);
            using var pyramid = new ColumnIntervalPyramid(colValues, gridSide, minLeafLevel, levels, k);

            var state = StagedTerrainSamplerState.Acquire(
                voxGraph, voxCtx, in pyramid, colValues, gridSide, levels, minLeafLevel, k, step, out bool ownsCached);
            try
            {
                var sampler = new StagedTerrainTopDownSampler(state);
                if (parallel && levels >= 5 && Environment.ProcessorCount > 1)
                    return Tree64<ushort>.TryBuildTopDownFastParallel(levels, sampler, destination, out bytesWritten);
                return Tree64<ushort>.TryBuildTopDownFast(levels, ref sampler, destination, out bytesWritten);
            }
            finally
            {
                StagedTerrainSamplerState.Release(state, ownsCached);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colValues);
        }
    }

    /// <summary>
    /// Compiles a pure 3D volumetric material graph top-down directly into a caller-owned 32-bit word buffer
    /// (such as a mapped Vulkan storage buffer) with zero result-array allocation.
    /// </summary>
    public static bool TryCompileVolume(
        CompiledGraph2 materialGraph,
        int levels,
        double originX,
        double originY,
        double originZ,
        Span<uint> destinationWords,
        out int wordsWritten,
        float step = 1f,
        int minLeafLevel = 0,
        bool parallel = true)
    {
        bool ok = TryCompileVolume(
            materialGraph, levels, originX, originY, originZ,
            MemoryMarshal.AsBytes(destinationWords), out int bytesWritten,
            step, minLeafLevel, parallel);
        wordsWritten = bytesWritten >> 2;
        return ok;
    }

    /// <summary>
    /// Compiles a staged 2D column graph + 3D voxel material graph top-down into a word-aligned <see cref="Tree64{T}"/> of <see cref="ushort"/>.
    /// </summary>
    public static Tree64<ushort> CompileTerrain(
        CompiledGraph2 columnGraph,
        CompiledGraph2 voxelGraph,
        int levels,
        double originX,
        double originY,
        double originZ,
        float step = 1f,
        int minLeafLevel = 0)
    {
        ValidateTerrainArgs(columnGraph, voxelGraph, levels, step, minLeafLevel);

        int k = columnGraph.OutputCount;
        int side = 1 << levels;
        int colStep = 1 << minLeafLevel;
        int gridSide = Math.Max(1, side >> minLeafLevel);

        float colWorldStep = step * colStep;
        float halfOffset = (colStep - 1) * 0.5f * step;
        var colCtx = columnGraph.CreateChunkContext(originX + halfOffset, originZ + halfOffset, 0.0);
        var voxCtx = voxelGraph.CreateChunkContext(originX, originY, originZ);

        // 0. O(1) whole-chunk coarse interval early-exit (ALG-05): collapse sky, deep rock, and uniform ocean
        // before evaluating any 2D columns or constructing the interval pyramid.
        if (TryClassifyWholeTerrainChunk(columnGraph, colCtx, voxelGraph, voxCtx, side, gridSide, step, colWorldStep, k, out ushort uniformMat))
            return new Tree64<ushort>(levels, uniformMat);

        // 1. Evaluate the 2D column graph once across the (gridSide x gridSide) horizontal grid in AVX2 SIMD.
        int colTotal = gridSide * gridSide;
        float[] colValues = ArrayPool<float>.Shared.Rent(colTotal * k);
        try
        {
            EvaluateColumnGridSimd(columnGraph, colCtx, gridSide, colWorldStep, k, colValues, parallel: true);

            // 2. Build exact 2D min/max interval pyramid over each of the K column outputs for O(1) box queries.
            using var pyramid = new ColumnIntervalPyramid(colValues, gridSide, minLeafLevel, levels, k);

            var state = StagedTerrainSamplerState.Acquire(
                voxelGraph, voxCtx, in pyramid, colValues, gridSide, levels, minLeafLevel, k, step, out bool ownsCached);
            try
            {
                var sampler = new StagedTerrainTopDownSampler(state);
                var tree = new Tree64<ushort>(levels);
                if (levels >= 5 && Environment.ProcessorCount > 1)
                    tree.BuildTopDownFastParallel(sampler);
                else
                    tree.BuildTopDownFast(ref sampler);
                return tree;
            }
            finally
            {
                StagedTerrainSamplerState.Release(state, ownsCached);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colValues);
        }
    }

    /// <summary>
    /// Compiles a staged 2D column graph + 3D voxel material graph top-down directly into a caller-owned byte buffer
    /// (zero result-array allocation).
    /// </summary>
    public static bool TryCompileTerrain(
        CompiledGraph2 columnGraph,
        CompiledGraph2 voxelGraph,
        int levels,
        double originX,
        double originY,
        double originZ,
        Span<byte> destination,
        out int bytesWritten,
        float step = 1f,
        int minLeafLevel = 0,
        bool parallel = true)
    {
        ValidateTerrainArgs(columnGraph, voxelGraph, levels, step, minLeafLevel);

        int k = columnGraph.OutputCount;
        int side = 1 << levels;
        int colStep = 1 << minLeafLevel;
        int gridSide = Math.Max(1, side >> minLeafLevel);

        float colWorldStep = step * colStep;
        float halfOffset = (colStep - 1) * 0.5f * step;
        var colCtx = columnGraph.CreateChunkContext(originX + halfOffset, originZ + halfOffset, 0.0);
        var voxCtx = voxelGraph.CreateChunkContext(originX, originY, originZ);

        if (TryClassifyWholeTerrainChunk(columnGraph, colCtx, voxelGraph, voxCtx, side, gridSide, step, colWorldStep, k, out ushort uniformMat))
            return Tree64<ushort>.TryBuildUniform(uniformMat, levels, destination, out bytesWritten);

        int colTotal = gridSide * gridSide;
        float[] colValues = ArrayPool<float>.Shared.Rent(colTotal * k);
        try
        {
            EvaluateColumnGridSimd(columnGraph, colCtx, gridSide, colWorldStep, k, colValues, parallel: parallel);
            using var pyramid = new ColumnIntervalPyramid(colValues, gridSide, minLeafLevel, levels, k);

            var state = StagedTerrainSamplerState.Acquire(
                voxelGraph, voxCtx, in pyramid, colValues, gridSide, levels, minLeafLevel, k, step, out bool ownsCached);
            try
            {
                var sampler = new StagedTerrainTopDownSampler(state);
                if (parallel && levels >= 5 && Environment.ProcessorCount > 1)
                    return Tree64<ushort>.TryBuildTopDownFastParallel(levels, sampler, destination, out bytesWritten);
                return Tree64<ushort>.TryBuildTopDownFast(levels, ref sampler, destination, out bytesWritten);
            }
            finally
            {
                StagedTerrainSamplerState.Release(state, ownsCached);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colValues);
        }
    }

    [SkipLocalsInit]
    private static bool TryClassifyWholeTerrainChunk(
        CompiledGraph2 columnGraph,
        CompiledGraph2.ChunkGraphContext colCtx,
        CompiledGraph2 voxelGraph,
        CompiledGraph2.ChunkGraphContext voxCtx,
        int side,
        int gridSide,
        float step,
        float colWorldStep,
        int k,
        out ushort uniformMaterial)
    {
        int colNodes = columnGraph.Nodes.Count;
        Span<FloatInterval> colRegs = colNodes <= 64
            ? stackalloc FloatInterval[colNodes]
            : SamplerThreadScratch.GetIntervals(colNodes);
        Span<FloatInterval> colIn = stackalloc FloatInterval[2];
        float colExtent = MathF.Max(0f, (gridSide - 1) * colWorldStep);
        colIn[0] = new FloatInterval(0f, colExtent);
        colIn[1] = new FloatInterval(0f, colExtent);
        colCtx.EvaluateIntervalsCore(colIn, colRegs);

        int voxNodes = voxelGraph.Nodes.Count;
        Span<FloatInterval> voxRegs = voxNodes <= 64
            ? stackalloc FloatInterval[voxNodes]
            : SamplerThreadScratch.GetIntervals(voxNodes);
        Span<FloatInterval> voxIn = (3 + k) <= 16
            ? stackalloc FloatInterval[3 + k]
            : new FloatInterval[3 + k];
        float voxExtent = MathF.Max(0f, (side - 1) * step);
        voxIn[0] = new FloatInterval(0f, voxExtent);
        voxIn[1] = new FloatInterval(0f, voxExtent);
        voxIn[2] = new FloatInterval(0f, voxExtent);
        var colOuts = columnGraph.Outputs;
        for (int c = 0; c < k; c++)
            voxIn[3 + c] = colRegs[colOuts[c]];

        voxCtx.EvaluateIntervalsCore(voxIn, voxRegs);
        FloatInterval matRange = voxRegs[voxelGraph.Outputs[0]];
        int minMat = ClampMaterial(matRange.Min);
        int maxMat = ClampMaterial(matRange.Max);
        if (minMat == maxMat && matRange.Max - matRange.Min < 0.5f)
        {
            uniformMaterial = (ushort)minMat;
            return true;
        }

        uniformMaterial = 0;
        return false;
    }

    /// <summary>
    /// Compiles a staged 2D column graph + 3D voxel material graph top-down directly into a caller-owned 32-bit word buffer
    /// (such as a mapped Vulkan storage buffer) with zero result-array allocation.
    /// </summary>
    public static bool TryCompileTerrain(
        CompiledGraph2 columnGraph,
        CompiledGraph2 voxelGraph,
        int levels,
        double originX,
        double originY,
        double originZ,
        Span<uint> destinationWords,
        out int wordsWritten,
        float step = 1f,
        int minLeafLevel = 0,
        bool parallel = true)
    {
        bool ok = TryCompileTerrain(
            columnGraph, voxelGraph, levels, originX, originY, originZ,
            MemoryMarshal.AsBytes(destinationWords), out int bytesWritten,
            step, minLeafLevel, parallel);
        wordsWritten = bytesWritten >> 2;
        return ok;
    }

    private static void ValidateVolumeArgs(CompiledGraph2 materialGraph, int levels, float step, int minLeafLevel)
    {
        ArgumentNullException.ThrowIfNull(materialGraph);
        if (materialGraph.InputCount > 3 || materialGraph.OutputCount != 1)
            throw new ArgumentException("Volume material graph must take at most 3 inputs (X, Y, Z) and return 1 material output.");
        if ((uint)levels > Tree64<ushort>.MaxLevels)
            throw new ArgumentOutOfRangeException(nameof(levels));
        if (minLeafLevel < 0 || minLeafLevel > levels)
            throw new ArgumentOutOfRangeException(nameof(minLeafLevel));
        if (!float.IsFinite(step) || step <= 0f)
            throw new ArgumentOutOfRangeException(nameof(step));
    }

    private static void ValidateTerrainArgs(
        CompiledGraph2 columnGraph, CompiledGraph2 voxelGraph, int levels, float step, int minLeafLevel)
    {
        ArgumentNullException.ThrowIfNull(columnGraph);
        ArgumentNullException.ThrowIfNull(voxelGraph);
        if (columnGraph.InputCount > 2 || columnGraph.OutputCount < 1)
            throw new ArgumentException("Column graph must take at most 2 inputs (X, Z) and produce >= 1 column outputs.");
        int k = columnGraph.OutputCount;
        if (voxelGraph.InputCount > 3 + k || voxelGraph.OutputCount != 1)
            throw new ArgumentException($"Voxel graph must take at most {3 + k} inputs (X, Y, Z, then {k} column outputs) and return 1 material output.");
        if ((uint)levels > 9)
            throw new ArgumentOutOfRangeException(nameof(levels), "Staged column terrain supports levels 0..9 (up to 512^3 per chunk).");
        if (minLeafLevel < 0 || minLeafLevel > levels)
            throw new ArgumentOutOfRangeException(nameof(minLeafLevel));
        if (!float.IsFinite(step) || step <= 0f)
            throw new ArgumentOutOfRangeException(nameof(step));
    }

    private static class SamplerThreadScratch
    {
        [ThreadStatic] private static Vector256<float>[]? t_avxRegs;
        [ThreadStatic] private static Vector<float>[]? t_simdRegs;
        [ThreadStatic] private static float[]? t_scalarRegs;
        [ThreadStatic] private static FloatInterval[]? t_intervalRegs;
        [ThreadStatic] private static float[]? t_leafInputs;

        [MethodImpl(MethodImplOptions.NoInlining)]
        public static Span<Vector256<float>> GetAvx(int n)
        {
            var a = t_avxRegs;
            if (a is null || a.Length < n)
                t_avxRegs = a = new Vector256<float>[n];
            return a.AsSpan(0, n);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public static Vector<float>[] GetSimd(int n)
        {
            var a = t_simdRegs;
            if (a is null || a.Length < n)
                t_simdRegs = a = new Vector<float>[n];
            return a;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public static Span<float> GetScalar(int n)
        {
            var a = t_scalarRegs;
            if (a is null || a.Length < n)
                t_scalarRegs = a = new float[n];
            return a.AsSpan(0, n);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public static Span<FloatInterval> GetIntervals(int n)
        {
            var a = t_intervalRegs;
            if (a is null || a.Length < n)
                t_intervalRegs = a = new FloatInterval[n];
            return a.AsSpan(0, n);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float[] GetLeafInputs(int n)
        {
            var a = t_leafInputs;
            if (a is null || a.Length < n)
                t_leafInputs = a = new float[n];
            return a;
        }
    }

    // 2 KiB L1D-resident SIMD-12 stream-compaction lookup table (8 packed byte lane indices per 8-bit mask).
    private static readonly ulong[] s_compressPerm8 = CreateCompressPerm8();

    private static ulong[] CreateCompressPerm8()
    {
        var table = new ulong[256];
        for (int m = 0; m < 256; m++)
        {
            ulong packed = 0UL;
            int outLane = 0;
            for (int bit = 0; bit < 8; bit++)
            {
                if ((m & (1 << bit)) != 0)
                {
                    packed |= (ulong)(uint)bit << (outLane << 3);
                    outLane++;
                }
            }
            table[m] = packed;
        }
        return table;
    }

    [DoesNotReturn]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowLeafDestinationTooSmall() =>
        throw new ArgumentException("Compacted leaf destination span must have length >= 64.");

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void FillLeafCoords64Avx2(
        float* pX, float* pY, float* pZ,
        int parentX, int parentY, int parentZ, int blockVoxels, float step, float half)
    {
        float x0 = parentX * step + half;
        float x1 = (parentX + blockVoxels) * step + half;
        float x2 = (parentX + (blockVoxels << 1)) * step + half;
        float x3 = (parentX + blockVoxels * 3) * step + half;

        float y0 = parentY * step + half;
        float y1 = (parentY + blockVoxels) * step + half;
        float y2 = (parentY + (blockVoxels << 1)) * step + half;
        float y3 = (parentY + blockVoxels * 3) * step + half;

        float z0 = parentZ * step + half;
        float z1 = (parentZ + blockVoxels) * step + half;
        float z2 = (parentZ + (blockVoxels << 1)) * step + half;
        float z3 = (parentZ + blockVoxels * 3) * step + half;

        Vector256<float> vx0 = Vector256.Create(x0);
        Vector256<float> vx1 = Vector256.Create(x1);
        Vector256<float> vx2 = Vector256.Create(x2);
        Vector256<float> vx3 = Vector256.Create(x3);
        Avx.Store(pX + 0, vx0);  Avx.Store(pX + 8, vx0);
        Avx.Store(pX + 16, vx1); Avx.Store(pX + 24, vx1);
        Avx.Store(pX + 32, vx2); Avx.Store(pX + 40, vx2);
        Avx.Store(pX + 48, vx3); Avx.Store(pX + 56, vx3);

        Vector256<float> vyLo = Vector256.Create(Vector128.Create(y0), Vector128.Create(y1));
        Vector256<float> vyHi = Vector256.Create(Vector128.Create(y2), Vector128.Create(y3));
        Avx.Store(pY + 0, vyLo);  Avx.Store(pY + 8, vyHi);
        Avx.Store(pY + 16, vyLo); Avx.Store(pY + 24, vyHi);
        Avx.Store(pY + 32, vyLo); Avx.Store(pY + 40, vyHi);
        Avx.Store(pY + 48, vyLo); Avx.Store(pY + 56, vyHi);

        Vector128<float> vz4 = Vector128.Create(z0, z1, z2, z3);
        Vector256<float> vz = Vector256.Create(vz4, vz4);
        Avx.Store(pZ + 0, vz);  Avx.Store(pZ + 8, vz);
        Avx.Store(pZ + 16, vz); Avx.Store(pZ + 24, vz);
        Avx.Store(pZ + 32, vz); Avx.Store(pZ + 40, vz);
        Avx.Store(pZ + 48, vz); Avx.Store(pZ + 56, vz);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe ulong CompactMaterials64Avx2(float* outFloats, Span<ushort> compactedLeafValues)
    {
        if (compactedLeafValues.Length < 64)
            ThrowLeafDestinationTooSmall();

        Vector256<float> vZero = Vector256<float>.Zero;
        Vector256<float> vHalf = Vector256.Create(0.5f);
        Vector256<float> vMaxMat = Vector256.Create(65535f);
        Vector256<int> vZeroI = Vector256<int>.Zero;

        ref ulong permTable = ref MemoryMarshal.GetArrayDataReference(s_compressPerm8);
        ref ushort dstRef = ref MemoryMarshal.GetReference(compactedLeafValues);
        ulong leafMask = 0UL;
        nuint leafOut = 0;

        for (int v = 0; v < 8; v++)
        {
            Vector256<float> raw = Avx.LoadVector256(outFloats + (v << 3));
            // VMAXPS(raw, 0) maps negatives & NaN to 0; VMINPS(..., 65535) maps >= 65535 & +Inf to 65535.
            Vector256<float> clamped = Avx.Min(Avx.Max(raw, vZero), vMaxMat);
            Vector256<int> mats = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(clamped, vHalf));

            Vector256<int> isZero = Avx2.CompareEqual(mats, vZeroI);
            uint nzMask = (uint)~Avx.MoveMask(isZero.AsSingle()) & 0xFFu;
            if (nzMask == 0u)
                continue;

            leafMask |= (ulong)nzMask << (v << 3);

            Vector256<int> packedInts;
            if (nzMask == 0xFFu)
            {
                packedInts = mats;
            }
            else
            {
                ulong perm = Unsafe.Add(ref permTable, (nuint)nzMask);
                Vector256<int> permIdx = Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(perm).AsByte());
                packedInts = Avx2.PermuteVar8x32(mats, permIdx);
            }

            Vector128<ushort> packedU16 = Sse41.PackUnsignedSaturate(packedInts.GetLower(), packedInts.GetUpper());
            packedU16.StoreUnsafe(ref dstRef, leafOut);
            leafOut += (nuint)(uint)BitOperations.PopCount(nzMask);
        }

        return leafMask;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ClassifyIntervals64Avx2(
        float* lo64, float* hi64,
        out ulong subdivideMask, out ulong leafMask, Span<ushort> compactedLeafValues)
    {
        if (compactedLeafValues.Length < 64)
            ThrowLeafDestinationTooSmall();

        Vector256<float> vZero = Vector256<float>.Zero;
        Vector256<float> vHalf = Vector256.Create(0.5f);
        Vector256<float> vMaxMat = Vector256.Create(65535f);
        Vector256<int> vZeroI = Vector256<int>.Zero;

        ref ulong permTable = ref MemoryMarshal.GetArrayDataReference(s_compressPerm8);
        ref ushort dstRef = ref MemoryMarshal.GetReference(compactedLeafValues);
        ulong subMask = 0UL;
        ulong lMask = 0UL;
        nuint leafOut = 0;

        for (int v = 0; v < 8; v++)
        {
            Vector256<float> lo = Avx.LoadVector256(lo64 + (v << 3));
            Vector256<float> hi = Avx.LoadVector256(hi64 + (v << 3));

            Vector256<float> clampedLo = Avx.Min(Avx.Max(lo, vZero), vMaxMat);
            Vector256<float> clampedHi = Avx.Min(Avx.Max(hi, vZero), vMaxMat);
            Vector256<int> minMats = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(clampedLo, vHalf));
            Vector256<int> maxMats = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(clampedHi, vHalf));

            Vector256<float> sameMat = Avx2.CompareEqual(minMats, maxMats).AsSingle();
            Vector256<float> narrow = Avx.CompareLessThan(Avx.Subtract(hi, lo), vHalf);
            uint prunedBits = (uint)Avx.MoveMask(Avx.And(sameMat, narrow)) & 0xFFu;
            uint subBits = (~prunedBits) & 0xFFu;
            if (subBits != 0u)
                subMask |= (ulong)subBits << (v << 3);

            uint nzBits = (uint)~Avx.MoveMask(Avx2.CompareEqual(minMats, vZeroI).AsSingle()) & 0xFFu;
            uint leafBits = prunedBits & nzBits;
            if (leafBits != 0u)
            {
                lMask |= (ulong)leafBits << (v << 3);
                Vector256<int> packedInts;
                if (leafBits == 0xFFu)
                {
                    packedInts = minMats;
                }
                else
                {
                    ulong perm = Unsafe.Add(ref permTable, (nuint)leafBits);
                    Vector256<int> permIdx = Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(perm).AsByte());
                    packedInts = Avx2.PermuteVar8x32(minMats, permIdx);
                }

                Vector128<ushort> packedU16 = Sse41.PackUnsignedSaturate(packedInts.GetLower(), packedInts.GetUpper());
                packedU16.StoreUnsafe(ref dstRef, leafOut);
                leafOut += (nuint)(uint)BitOperations.PopCount(leafBits);
            }
        }

        subdivideMask = subMask;
        leafMask = lMask;
    }

    private static unsafe void EvaluateColumnGridSimd(
        CompiledGraph2 colGraph,
        CompiledGraph2.ChunkGraphContext colCtx,
        int gridSide,
        float colStep,
        int k,
        float[] colValues,
        bool columnIs3D = false,
        bool parallel = true)
    {
        int colTotal = gridSide * gridSide;
        // Coarse-strip parallel dispatch from 64x64 (4,096 columns) upward (PAR-05):
        // 8 strips of 8 contiguous rows (2 KiB / 32 cache lines per strip, zero false sharing).
        if (parallel && colTotal >= 4_096 && gridSide >= 64 && Environment.ProcessorCount > 1)
        {
            EvaluateColumnGridParallel(colGraph, colCtx, gridSide, colStep, k, colValues, columnIs3D);
            return;
        }

        if (colCtx.HasCompiledGridRowKernel && gridSide >= 8 && k <= 16)
        {
            int vecs = gridSide >> 3;
            int tailStart = vecs << 3;
            fixed (float* colBase = colValues)
            {
                float** rowPtrs = stackalloc float*[16];
                for (int gz = 0; gz < gridSide; gz++)
                {
                    nuint rowOff = (nuint)(uint)(gz * gridSide);
                    for (int c = 0; c < k; c++)
                        rowPtrs[c] = colBase + (nuint)(uint)(c * colTotal) + rowOff;

                    float rowCoord = gz * colStep;
                    if (columnIs3D)
                        colCtx.EvaluateCompiledGridRowAvx2(0f, colStep, 0f, rowCoord, rowPtrs, vecs);
                    else
                        colCtx.EvaluateCompiledGridRowAvx2(0f, colStep, rowCoord, 0f, rowPtrs, vecs);

                    if (tailStart < gridSide)
                        EvaluateColumnRowScalarTail(colGraph, colCtx, gridSide, colTotal, colStep, k, colValues, gz, tailStart, columnIs3D);
                }
            }
            return;
        }

        for (int gz = 0; gz < gridSide; gz++)
            EvaluateColumnRowFallback(colGraph, colCtx, gridSide, colTotal, colStep, k, colValues, gz, columnIs3D);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe void EvaluateColumnGridParallel(
        CompiledGraph2 colGraph,
        CompiledGraph2.ChunkGraphContext colCtx,
        int gridSide,
        float colStep,
        int k,
        float[] colValues,
        bool columnIs3D)
    {
        int colTotal = gridSide * gridSide;
        bool useCompiled = colCtx.HasCompiledGridRowKernel && gridSide >= 8 && k <= 16;
        int vecs = gridSide >> 3;
        int tailStart = vecs << 3;
        int maxStrips = Math.Min(16, Environment.ProcessorCount);
        int stripCount = Math.Clamp(gridSide >> 3, 2, Math.Max(2, maxStrips));
        int rowsPerStrip = (gridSide + stripCount - 1) / stripCount;

        Parallel.For(0, stripCount, strip =>
        {
            int zStart = strip * rowsPerStrip;
            int zEnd = Math.Min(gridSide, zStart + rowsPerStrip);
            if (zStart >= zEnd) return;

            if (useCompiled)
            {
                fixed (float* colBase = colValues)
                {
                    float** rowPtrs = stackalloc float*[16];
                    for (int gz = zStart; gz < zEnd; gz++)
                    {
                        nuint rowOff = (nuint)(uint)(gz * gridSide);
                        for (int c = 0; c < k; c++)
                            rowPtrs[c] = colBase + (nuint)(uint)(c * colTotal) + rowOff;
                        float rowCoord = gz * colStep;
                        if (columnIs3D)
                            colCtx.EvaluateCompiledGridRowAvx2(0f, colStep, 0f, rowCoord, rowPtrs, vecs);
                        else
                            colCtx.EvaluateCompiledGridRowAvx2(0f, colStep, rowCoord, 0f, rowPtrs, vecs);

                        if (tailStart < gridSide)
                            EvaluateColumnRowScalarTail(colGraph, colCtx, gridSide, colTotal, colStep, k, colValues, gz, tailStart, columnIs3D);
                    }
                }
            }
            else
            {
                for (int gz = zStart; gz < zEnd; gz++)
                    EvaluateColumnRowFallback(colGraph, colCtx, gridSide, colTotal, colStep, k, colValues, gz, columnIs3D);
            }
        });
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void EvaluateColumnRowScalarTail(
        CompiledGraph2 colGraph,
        CompiledGraph2.ChunkGraphContext colCtx,
        int gridSide,
        int colTotal,
        float colStep,
        int k,
        float[] colValues,
        int gz,
        int startGx,
        bool columnIs3D)
    {
        int nodeCount = colGraph.Nodes.Count;
        var outIds = colGraph.Outputs;
        Span<float> sRegs = nodeCount <= 64
            ? stackalloc float[nodeCount]
            : SamplerThreadScratch.GetScalar(nodeCount);
        Span<float> sIn = stackalloc float[3];
        if (columnIs3D) { sIn[1] = 0f; sIn[2] = gz * colStep; }
        else { sIn[1] = gz * colStep; sIn[2] = 0f; }
        int rowOff = gz * gridSide;

        for (int gx = startGx; gx < gridSide; gx++)
        {
            sIn[0] = gx * colStep;
            colCtx.EvaluateGeneric<ScalarOps2, float, int>(sIn, sRegs);
            int idx = rowOff + gx;
            for (int c = 0; c < k; c++)
                colValues[c * colTotal + idx] = sRegs[outIds[c]];
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe void EvaluateColumnRowFallback(
        CompiledGraph2 colGraph,
        CompiledGraph2.ChunkGraphContext colCtx,
        int gridSide,
        int colTotal,
        float colStep,
        int k,
        float[] colValues,
        int gz,
        bool columnIs3D)
    {
        int nodeCount = colGraph.Nodes.Count;
        var outIds = colGraph.Outputs;
        float lz = gz * colStep;
        int gx = 0;
        int rowOff = gz * gridSide;

        if (colCtx.HasCompiledGridRowKernel && gridSide >= 8)
        {
            int vecs = gridSide >> 3;
            fixed (float* colBase = colValues)
            {
                float** rowPtrs = stackalloc float*[k];
                for (int c = 0; c < k; c++)
                    rowPtrs[c] = colBase + (nuint)(uint)(c * colTotal + rowOff);
                if (columnIs3D)
                    colCtx.EvaluateCompiledGridRowAvx2(0f, colStep, 0f, lz, rowPtrs, vecs);
                else
                    colCtx.EvaluateCompiledGridRowAvx2(0f, colStep, lz, 0f, rowPtrs, vecs);
            }
            gx = vecs << 3;
        }
        else if (Avx2Kernels2.IsSupported && gridSide >= 8)
        {
            Span<Vector256<float>> aRegs = nodeCount <= 48
                ? stackalloc Vector256<float>[nodeCount]
                : SamplerThreadScratch.GetAvx(nodeCount);
            Span<Vector256<float>> aIn = stackalloc Vector256<float>[3];
            if (columnIs3D) { aIn[1] = Vector256<float>.Zero; aIn[2] = Vector256.Create(lz); }
            else { aIn[1] = Vector256.Create(lz); aIn[2] = Vector256<float>.Zero; }
            Vector256<float> vLx = Avx2Kernels2.Ramp(0f, colStep);
            Vector256<float> vStep8 = Vector256.Create(8f * colStep);
            ref float colRef = ref MemoryMarshal.GetArrayDataReference(colValues);

            for (; gx + 8 <= gridSide; gx += 8)
            {
                aIn[0] = vLx;
                colCtx.EvaluateAvx2(aIn, aRegs);
                nuint idx = (nuint)(uint)(rowOff + gx);
                for (int c = 0; c < k; c++)
                    aRegs[outIds[c]].StoreUnsafe(ref colRef, (nuint)(uint)(c * colTotal) + idx);
                vLx = Avx.Add(vLx, vStep8);
            }
        }
        else if (Vector.IsHardwareAccelerated && gridSide >= VectorOps2.Count)
        {
            int lanes = VectorOps2.Count;
            Vector<float>[] vRegs = SamplerThreadScratch.GetSimd(nodeCount);
            Span<Vector<float>> vIn = stackalloc Vector<float>[3];
            if (columnIs3D) { vIn[1] = Vector<float>.Zero; vIn[2] = VectorOps2.F(lz); }
            else { vIn[1] = VectorOps2.F(lz); vIn[2] = Vector<float>.Zero; }
            Vector<float> vLx = VectorOps2.Ramp(0f, colStep);
            Vector<float> vStepLanes = VectorOps2.F(lanes * colStep);

            for (; gx + lanes <= gridSide; gx += lanes)
            {
                vIn[0] = vLx;
                colCtx.EvaluateGeneric<VectorOps2, Vector<float>, Vector<int>>(vIn, vRegs);
                int idx = rowOff + gx;
                for (int c = 0; c < k; c++)
                    vRegs[outIds[c]].CopyTo(colValues, c * colTotal + idx);
                vLx += vStepLanes;
            }
        }

        if (gx < gridSide)
            EvaluateColumnRowScalarTail(colGraph, colCtx, gridSide, colTotal, colStep, k, colValues, gz, gx, columnIs3D);
    }

    [InlineArray(10)]
    private struct Int10
    {
        private int _e0;
    }

    // Zero-allocation planar 2D min/max interval pyramid:
    // Mip 0 directly aliases planar X-contiguous colValues[c * colTotal + gz * gridSide + gx];
    // Mips 1..N live in one single rented float[] slab [mipOff + (2*c)*cells .. min, +(2*c+1)*cells .. max].
    private readonly struct ColumnIntervalPyramid : IDisposable
    {
        private readonly float[] _baseCols;
        private readonly float[]? _mipSlab;
        private readonly Int10 _mipSides;
        private readonly Int10 _mipOffsets;
        private readonly int _baseShift;
        private readonly int _k;

        public unsafe ColumnIntervalPyramid(float[] baseCols, int gridSide, int minLeafShift, int maxLevels, int k)
        {
            _baseCols = baseCols;
            _baseShift = minLeafShift;
            _k = k;
            int mipCount = (maxLevels - minLeafShift) + 1;

            Int10 sides = default;
            Int10 offsets = default;
            sides[0] = gridSide;
            offsets[0] = 0;

            int totalSlabFloats = 0;
            for (int m = 1; m < mipCount; m++)
            {
                int curSide = Math.Max(1, sides[m - 1] >> 1);
                sides[m] = curSide;
                offsets[m] = totalSlabFloats;
                totalSlabFloats += 2 * k * curSide * curSide;
            }

            _mipSides = sides;
            _mipOffsets = offsets;

            if (totalSlabFloats == 0)
            {
                _mipSlab = null;
                return;
            }

            float[] slab = ArrayPool<float>.Shared.Rent(totalSlabFloats);
            _mipSlab = slab;

            fixed (float* basePtr = baseCols)
            fixed (float* slabPtr = slab)
            {
                for (int m = 1; m < mipCount; m++)
                {
                    int prevSide = sides[m - 1];
                    int curSide = sides[m];
                    int prevCells = prevSide * prevSide;
                    int curCells = curSide * curSide;
                    int curOff = offsets[m];
                    bool fromBase = m == 1;
                    int prevOff = fromBase ? 0 : offsets[m - 1];

                    for (int c = 0; c < k; c++)
                    {
                        float* dstMin = slabPtr + curOff + (2 * c) * curCells;
                        float* dstMax = slabPtr + curOff + (2 * c + 1) * curCells;

                        if (fromBase)
                        {
                            float* src = basePtr + c * prevCells;
                            ReduceMipFromBase(src, dstMin, dstMax, prevSide, curSide);
                        }
                        else
                        {
                            float* srcMin = slabPtr + prevOff + (2 * c) * prevCells;
                            float* srcMax = slabPtr + prevOff + (2 * c + 1) * prevCells;
                            ReduceMipFromMinMax(srcMin, srcMax, dstMin, dstMax, prevSide, curSide);
                        }
                    }
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void ReduceMipFromBase(float* src, float* dstMin, float* dstMax, int prevSide, int curSide)
        {
            if (Avx2.IsSupported && curSide >= 8 && prevSide == (curSide << 1))
            {
                for (int z = 0; z < curSide; z++)
                {
                    float* r0 = src + (z << 1) * prevSide;
                    float* r1 = r0 + prevSide;
                    float* dMin = dstMin + z * curSide;
                    float* dMax = dstMax + z * curSide;
                    for (int x = 0; x < curSide; x += 8)
                    {
                        int px = x << 1;
                        Vector256<float> a0 = Avx.LoadVector256(r0 + px);
                        Vector256<float> a1 = Avx.LoadVector256(r0 + px + 8);
                        Vector256<float> b0 = Avx.LoadVector256(r1 + px);
                        Vector256<float> b1 = Avx.LoadVector256(r1 + px + 8);

                        Vector256<float> lo0 = Avx.Min(a0, b0);
                        Vector256<float> lo1 = Avx.Min(a1, b1);
                        Vector256<float> minRaw = Avx.Min(Avx.Shuffle(lo0, lo1, 0x88), Avx.Shuffle(lo0, lo1, 0xDD));
                        Avx.Store(dMin + x, Avx2.Permute4x64(minRaw.AsDouble(), 0xD8).AsSingle());

                        Vector256<float> hi0 = Avx.Max(a0, b0);
                        Vector256<float> hi1 = Avx.Max(a1, b1);
                        Vector256<float> maxRaw = Avx.Max(Avx.Shuffle(hi0, hi1, 0x88), Avx.Shuffle(hi0, hi1, 0xDD));
                        Avx.Store(dMax + x, Avx2.Permute4x64(maxRaw.AsDouble(), 0xD8).AsSingle());
                    }
                }
                return;
            }

            for (int z = 0; z < curSide; z++)
            {
                int pz0 = z << 1;
                int pz1 = Math.Min(prevSide - 1, pz0 + 1);
                float* r0 = src + pz0 * prevSide;
                float* r1 = src + pz1 * prevSide;
                float* dMin = dstMin + z * curSide;
                float* dMax = dstMax + z * curSide;
                for (int x = 0; x < curSide; x++)
                {
                    int px0 = x << 1;
                    int px1 = Math.Min(prevSide - 1, px0 + 1);
                    float v00 = r0[px0], v10 = r0[px1], v01 = r1[px0], v11 = r1[px1];
                    dMin[x] = MathF.Min(MathF.Min(v00, v10), MathF.Min(v01, v11));
                    dMax[x] = MathF.Max(MathF.Max(v00, v10), MathF.Max(v01, v11));
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void ReduceMipFromMinMax(
            float* srcMin, float* srcMax, float* dstMin, float* dstMax, int prevSide, int curSide)
        {
            if (Avx2.IsSupported && curSide >= 8 && prevSide == (curSide << 1))
            {
                for (int z = 0; z < curSide; z++)
                {
                    int row0 = (z << 1) * prevSide;
                    float* r0Min = srcMin + row0;
                    float* r1Min = r0Min + prevSide;
                    float* r0Max = srcMax + row0;
                    float* r1Max = r0Max + prevSide;
                    float* dMin = dstMin + z * curSide;
                    float* dMax = dstMax + z * curSide;
                    for (int x = 0; x < curSide; x += 8)
                    {
                        int px = x << 1;
                        Vector256<float> lo0 = Avx.Min(Avx.LoadVector256(r0Min + px), Avx.LoadVector256(r1Min + px));
                        Vector256<float> lo1 = Avx.Min(Avx.LoadVector256(r0Min + px + 8), Avx.LoadVector256(r1Min + px + 8));
                        Vector256<float> minRaw = Avx.Min(Avx.Shuffle(lo0, lo1, 0x88), Avx.Shuffle(lo0, lo1, 0xDD));
                        Avx.Store(dMin + x, Avx2.Permute4x64(minRaw.AsDouble(), 0xD8).AsSingle());

                        Vector256<float> hi0 = Avx.Max(Avx.LoadVector256(r0Max + px), Avx.LoadVector256(r1Max + px));
                        Vector256<float> hi1 = Avx.Max(Avx.LoadVector256(r0Max + px + 8), Avx.LoadVector256(r1Max + px + 8));
                        Vector256<float> maxRaw = Avx.Max(Avx.Shuffle(hi0, hi1, 0x88), Avx.Shuffle(hi0, hi1, 0xDD));
                        Avx.Store(dMax + x, Avx2.Permute4x64(maxRaw.AsDouble(), 0xD8).AsSingle());
                    }
                }
                return;
            }

            for (int z = 0; z < curSide; z++)
            {
                int pz0 = z << 1;
                int pz1 = Math.Min(prevSide - 1, pz0 + 1);
                float* r0Min = srcMin + pz0 * prevSide;
                float* r1Min = srcMin + pz1 * prevSide;
                float* r0Max = srcMax + pz0 * prevSide;
                float* r1Max = srcMax + pz1 * prevSide;
                float* dMin = dstMin + z * curSide;
                float* dMax = dstMax + z * curSide;
                for (int x = 0; x < curSide; x++)
                {
                    int px0 = x << 1;
                    int px1 = Math.Min(prevSide - 1, px0 + 1);
                    dMin[x] = MathF.Min(MathF.Min(r0Min[px0], r0Min[px1]), MathF.Min(r1Min[px0], r1Min[px1]));
                    dMax[x] = MathF.Max(MathF.Max(r0Max[px0], r0Max[px1]), MathF.Max(r1Max[px0], r1Max[px1]));
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void GetColumnIntervals(int voxelX, int voxelZ, int childShift, Span<FloatInterval> dst)
        {
            int mip = childShift - _baseShift;
            if (mip < 0) mip = 0;
            int shift = childShift > _baseShift ? childShift : _baseShift;
            int side = _mipSides[mip];
            int cells = side * side;
            int cellIdx = (voxelZ >> shift) * side + (voxelX >> shift);
            int k = _k;

            if (mip == 0)
            {
                ref float bRef = ref MemoryMarshal.GetArrayDataReference(_baseCols);
                for (int c = 0; c < k; c++)
                {
                    float v = Unsafe.Add(ref bRef, (nuint)(uint)(c * cells + cellIdx));
                    dst[c] = new FloatInterval(v, v);
                }
                return;
            }

            ref float sRef = ref MemoryMarshal.GetArrayDataReference(_mipSlab!);
            int mipOff = _mipOffsets[mip];
            for (int c = 0; c < k; c++)
            {
                int planeBase = mipOff + (c << 1) * cells + cellIdx;
                float lo = Unsafe.Add(ref sRef, (nuint)(uint)planeBase);
                float hi = Unsafe.Add(ref sRef, (nuint)(uint)(planeBase + cells));
                dst[c] = new FloatInterval(lo, hi);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public unsafe bool TryFillColumnIntervals16Avx2(
            int parentX, int parentZ, int childShift, float* colMinDstBase, float* colMaxDstBase)
        {
            int mip = childShift - _baseShift;
            if (mip < 1 || _mipSlab is null)
                return false;
            int side = _mipSides[mip];
            int gx0 = parentX >> childShift;
            int gz0 = parentZ >> childShift;
            if ((uint)(gx0 + 3) >= (uint)side || (uint)(gz0 + 3) >= (uint)side)
                return false;

            int cells = side * side;
            int mipOff = _mipOffsets[mip];
            nuint row0 = (nuint)(uint)(gz0 * side + gx0);
            nuint row1 = row0 + (nuint)(uint)side;
            nuint row2 = row1 + (nuint)(uint)side;
            nuint row3 = row2 + (nuint)(uint)side;
            ref float sRef = ref MemoryMarshal.GetArrayDataReference(_mipSlab);
            int k = _k;

            for (nuint c = 0; c < (nuint)(uint)k; c++)
            {
                nuint minPlane = (nuint)(uint)(mipOff + ((int)c << 1) * cells);
                nuint maxPlane = minPlane + (nuint)(uint)cells;

                Transpose4x4Store(ref sRef, minPlane, row0, row1, row2, row3, colMinDstBase + (c << 4));
                Transpose4x4Store(ref sRef, maxPlane, row0, row1, row2, row3, colMaxDstBase + (c << 4));
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void Transpose4x4Store(
            ref float srcRef, nuint planeOff, nuint row0, nuint row1, nuint row2, nuint row3, float* dst16)
        {
            Vector128<float> r0 = Vector128.LoadUnsafe(ref srcRef, planeOff + row0);
            Vector128<float> r1 = Vector128.LoadUnsafe(ref srcRef, planeOff + row1);
            Vector128<float> r2 = Vector128.LoadUnsafe(ref srcRef, planeOff + row2);
            Vector128<float> r3 = Vector128.LoadUnsafe(ref srcRef, planeOff + row3);

            Vector128<float> t0 = Sse.UnpackLow(r0, r1);
            Vector128<float> t1 = Sse.UnpackHigh(r0, r1);
            Vector128<float> t2 = Sse.UnpackLow(r2, r3);
            Vector128<float> t3 = Sse.UnpackHigh(r2, r3);

            Sse.Store(dst16 + 0, Sse.Shuffle(t0, t2, 0x44));
            Sse.Store(dst16 + 4, Sse.Shuffle(t0, t2, 0xEE));
            Sse.Store(dst16 + 8, Sse.Shuffle(t1, t3, 0x44));
            Sse.Store(dst16 + 12, Sse.Shuffle(t1, t3, 0xEE));
        }

        public void Dispose()
        {
            if (_mipSlab is not null)
                ArrayPool<float>.Shared.Return(_mipSlab);
        }
    }

    private sealed class VolumeSamplerState
    {
        [ThreadStatic] private static VolumeSamplerState? t_cached;
        public bool InUse;
        public CompiledGraph2 Graph = null!;
        public CompiledGraph2.ChunkGraphContext Ctx = null!;
        public float Step;
        public int RootLevels;
        public int MinLeafShift;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static VolumeSamplerState Acquire(
            CompiledGraph2 graph, CompiledGraph2.ChunkGraphContext ctx,
            float step, int rootLevels, int minLeafShift, out bool ownsCached)
        {
            var s = t_cached ??= new VolumeSamplerState();
            if (!s.InUse)
            {
                s.InUse = true;
                ownsCached = true;
            }
            else
            {
                s = new VolumeSamplerState();
                ownsCached = false;
            }
            s.Graph = graph;
            s.Ctx = ctx;
            s.Step = step;
            s.RootLevels = rootLevels;
            s.MinLeafShift = minLeafShift;
            return s;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Release(VolumeSamplerState s, bool ownsCached)
        {
            s.Graph = null!;
            s.Ctx = null!;
            if (ownsCached)
                s.InUse = false;
        }
    }

    private readonly struct VolumeTopDownSampler : ITree64FastSampler<ushort>
    {
        private readonly VolumeSamplerState _s;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public VolumeTopDownSampler(VolumeSamplerState state) => _s = state;

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Tree64SubcubeClassification TryClassifySubcube(int x, int y, int z, int shift, out ushort uniformValue)
        {
            var s = _s;
            // Parent ClassifyNodeCompact already interval-checked every subdivided child; only run O(1) collapse at the root.
            if (shift != s.RootLevels)
            {
                uniformValue = 0;
                return Tree64SubcubeClassification.Mixed;
            }

            int n = s.Graph.Nodes.Count;
            Span<FloatInterval> intervalRegs = n <= 64
                ? stackalloc FloatInterval[n]
                : SamplerThreadScratch.GetIntervals(n);
            Span<FloatInterval> localIn = stackalloc FloatInterval[3];
            float extent = MathF.Max(0f, ((1 << shift) - 1) * s.Step);
            localIn[0] = new FloatInterval(0f, extent);
            localIn[1] = new FloatInterval(0f, extent);
            localIn[2] = new FloatInterval(0f, extent);

            s.Ctx.EvaluateIntervalsCore(localIn, intervalRegs);
            FloatInterval matRange = intervalRegs[s.Graph.Outputs[0]];

            int minMat = ClampMaterial(matRange.Min);
            int maxMat = ClampMaterial(matRange.Max);
            if (minMat == maxMat && matRange.Max - matRange.Min < 0.5f)
            {
                uniformValue = (ushort)minMat;
                return minMat == 0 ? Tree64SubcubeClassification.Empty : Tree64SubcubeClassification.Uniform;
            }

            uniformValue = 0;
            return Tree64SubcubeClassification.Mixed;
        }

        [SkipLocalsInit]
        public void ClassifyNodeCompact(
            int parentX, int parentY, int parentZ,
            int childShift, ulong activeSlotsMask,
            out ulong subdivideMask, out ulong leafMask, Span<ushort> compactedLeafValues)
        {
            var s = _s;
            subdivideMask = 0;
            leafMask = 0;
            int blockVoxels = 1 << childShift;

            if (childShift <= s.MinLeafShift || childShift == 0)
            {
                EvaluateLeafSlotsSimd(s, parentX, parentY, parentZ, blockVoxels, activeSlotsMask, out leafMask, compactedLeafValues);
                return;
            }

            if (Avx2Kernels2.IsSupported && Sse41.IsSupported && activeSlotsMask == ulong.MaxValue && s.Ctx.HasCompiledIntervalBrick64Kernel)
            {
                ClassifyVolumeIntervalsAvx2(s, parentX, parentY, parentZ, blockVoxels, out subdivideMask, out leafMask, compactedLeafValues);
                return;
            }

            int n = s.Graph.Nodes.Count;
            int outNode = s.Graph.Outputs[0];
            float step = s.Step;
            var ctx = s.Ctx;
            Span<FloatInterval> intervalRegs = n <= 64
                ? stackalloc FloatInterval[n]
                : SamplerThreadScratch.GetIntervals(n);
            Span<FloatInterval> localIn = stackalloc FloatInterval[3];
            float extent = MathF.Max(0f, (blockVoxels - 1) * step);
            int leafOut = 0;

            ulong rem = activeSlotsMask;
            while (rem != 0UL)
            {
                int b = BitOperations.TrailingZeroCount(rem);
                rem &= rem - 1UL;

                int vx = parentX + ((b >> 4) & 3) * blockVoxels;
                int vy = parentY + ((b >> 2) & 3) * blockVoxels;
                int vz = parentZ + (b & 3) * blockVoxels;

                float lx0 = vx * step;
                float ly0 = vy * step;
                float lz0 = vz * step;
                localIn[0] = new FloatInterval(lx0, lx0 + extent);
                localIn[1] = new FloatInterval(ly0, ly0 + extent);
                localIn[2] = new FloatInterval(lz0, lz0 + extent);

                ctx.EvaluateIntervalsCore(localIn, intervalRegs);
                FloatInterval matRange = intervalRegs[outNode];

                int minMat = ClampMaterial(matRange.Min);
                int maxMat = ClampMaterial(matRange.Max);
                if (minMat == maxMat && matRange.Max - matRange.Min < 0.5f)
                {
                    if (minMat != 0)
                    {
                        leafMask |= 1UL << b;
                        compactedLeafValues[leafOut++] = (ushort)minMat;
                    }
                }
                else
                {
                    subdivideMask |= 1UL << b;
                }
            }
        }

        [SkipLocalsInit]
        private static unsafe void ClassifyVolumeIntervalsAvx2(
            VolumeSamplerState s,
            int parentX, int parentY, int parentZ, int blockVoxels,
            out ulong subdivideMask, out ulong leafMask, Span<ushort> compactedLeafValues)
        {
            float step = s.Step;
            float extent = MathF.Max(0f, (blockVoxels - 1) * step);
            float* outLo = stackalloc float[64];
            float* outHi = stackalloc float[64];
            s.Ctx.EvaluateCompiledIntervalBrick64Avx2(
                parentX * step, parentY * step, parentZ * step,
                blockVoxels * step, extent,
                null, null, outLo, outHi);
            ClassifyIntervals64Avx2(outLo, outHi, out subdivideMask, out leafMask, compactedLeafValues);
        }

        [SkipLocalsInit]
        private static unsafe void EvaluateLeafSlotsSimd(
            VolumeSamplerState s,
            int parentX, int parentY, int parentZ, int blockVoxels,
            ulong activeSlotsMask, out ulong leafMask, Span<ushort> compactedLeafValues)
        {
            if (Avx2Kernels2.IsSupported && Sse41.IsSupported && activeSlotsMask == ulong.MaxValue)
            {
                float step = s.Step;
                float half = (blockVoxels - 1) * 0.5f * step;
                if (s.Ctx.HasCompiledBrick64Kernel)
                {
                    float* outBuf = stackalloc float[64];
                    s.Ctx.EvaluateCompiledBrick64Avx2(
                        parentX * step + half, parentY * step + half, parentZ * step + half,
                        blockVoxels * step, null, outBuf);
                    leafMask = CompactMaterials64Avx2(outBuf, compactedLeafValues);
                    return;
                }
                if (s.Ctx.HasCompiledPointsKernel)
                {
                    float* inBuf = stackalloc float[3 * 64];
                    float* outBuf = stackalloc float[64];
                    FillLeafCoords64Avx2(inBuf, inBuf + 64, inBuf + 128, parentX, parentY, parentZ, blockVoxels, step, half);
                    float** inPtrs = stackalloc float*[3] { inBuf, inBuf + 64, inBuf + 128 };
                    s.Ctx.EvaluateCompiledPointsAvx2(inPtrs, outBuf, 8);
                    leafMask = CompactMaterials64Avx2(outBuf, compactedLeafValues);
                    return;
                }
            }

            EvaluateLeafSlotsFallback(s, parentX, parentY, parentZ, blockVoxels, activeSlotsMask, out leafMask, compactedLeafValues);
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe void EvaluateLeafSlotsFallback(
            VolumeSamplerState s,
            int parentX, int parentY, int parentZ, int blockVoxels,
            ulong activeSlotsMask, out ulong leafMask, Span<ushort> compactedLeafValues)
        {
            leafMask = 0;
            float step = s.Step;
            float half = (blockVoxels - 1) * 0.5f * step;
            int n = s.Graph.Nodes.Count;
            int outNode = s.Graph.Outputs[0];
            var ctx = s.Ctx;
            int leafOut = 0;

            if (Avx2Kernels2.IsSupported && Sse41.IsSupported && activeSlotsMask == ulong.MaxValue)
            {
                Span<Vector256<float>> avxRegs = n <= 48
                    ? stackalloc Vector256<float>[n]
                    : SamplerThreadScratch.GetAvx(n);
                float* inBuf = stackalloc float[3 * 64];
                float* outBuf = stackalloc float[64];
                FillLeafCoords64Avx2(inBuf, inBuf + 64, inBuf + 128, parentX, parentY, parentZ, blockVoxels, step, half);

                Span<Vector256<float>> aIn = stackalloc Vector256<float>[3];
                for (int baseB = 0; baseB < 64; baseB += 8)
                {
                    aIn[0] = Avx.LoadVector256(inBuf + baseB);
                    aIn[1] = Avx.LoadVector256(inBuf + 64 + baseB);
                    aIn[2] = Avx.LoadVector256(inBuf + 128 + baseB);
                    ctx.EvaluateAvx2(aIn, avxRegs);
                    Avx.Store(outBuf + baseB, avxRegs[outNode]);
                }
                leafMask = CompactMaterials64Avx2(outBuf, compactedLeafValues);
                return;
            }

            int lanes = VectorOps2.Count;
            if (Vector.IsHardwareAccelerated && activeSlotsMask == ulong.MaxValue && lanes is 4 or 8 or 16)
            {
                Vector<float>[] simdRegs = SamplerThreadScratch.GetSimd(n);
                Span<float> xs = stackalloc float[64];
                Span<float> ys = stackalloc float[64];
                Span<float> zs = stackalloc float[64];
                for (int b = 0; b < 64; b++)
                {
                    xs[b] = (parentX + ((b >> 4) & 3) * blockVoxels) * step + half;
                    ys[b] = (parentY + ((b >> 2) & 3) * blockVoxels) * step + half;
                    zs[b] = (parentZ + (b & 3) * blockVoxels) * step + half;
                }

                Span<Vector<float>> vIn = stackalloc Vector<float>[3];
                Span<float> outLanes = stackalloc float[lanes];
                for (int baseB = 0; baseB < 64; baseB += lanes)
                {
                    vIn[0] = new Vector<float>(xs.Slice(baseB, lanes));
                    vIn[1] = new Vector<float>(ys.Slice(baseB, lanes));
                    vIn[2] = new Vector<float>(zs.Slice(baseB, lanes));
                    ctx.EvaluateGeneric<VectorOps2, Vector<float>, Vector<int>>(vIn, simdRegs);
                    simdRegs[outNode].CopyTo(outLanes);
                    for (int l = 0; l < lanes; l++)
                    {
                        ushort mat = (ushort)ClampMaterial(outLanes[l]);
                        if (mat != 0)
                        {
                            leafMask |= 1UL << (baseB + l);
                            compactedLeafValues[leafOut++] = mat;
                        }
                    }
                }
                return;
            }

            Span<float> scalarRegs = n <= 64
                ? stackalloc float[n]
                : SamplerThreadScratch.GetScalar(n);
            Span<float> sIn = stackalloc float[3];
            ulong rem = activeSlotsMask;
            while (rem != 0UL)
            {
                int b = BitOperations.TrailingZeroCount(rem);
                rem &= rem - 1UL;
                sIn[0] = (parentX + ((b >> 4) & 3) * blockVoxels) * step + half;
                sIn[1] = (parentY + ((b >> 2) & 3) * blockVoxels) * step + half;
                sIn[2] = (parentZ + (b & 3) * blockVoxels) * step + half;
                ctx.EvaluateGeneric<ScalarOps2, float, int>(sIn, scalarRegs);
                ushort mat = (ushort)ClampMaterial(scalarRegs[outNode]);
                if (mat != 0)
                {
                    leafMask |= 1UL << b;
                    compactedLeafValues[leafOut++] = mat;
                }
            }
        }
    }

    private sealed class StagedTerrainSamplerState
    {
        [ThreadStatic] private static StagedTerrainSamplerState? t_cached;
        public bool InUse;
        public CompiledGraph2 VoxelGraph = null!;
        public CompiledGraph2.ChunkGraphContext VoxCtx = null!;
        public ColumnIntervalPyramid Pyramid;
        public float[] ColValues = null!;
        public int GridSide;
        public int RootLevels;
        public int MinLeafShift;
        public int K;
        public float Step;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static StagedTerrainSamplerState Acquire(
            CompiledGraph2 voxelGraph,
            CompiledGraph2.ChunkGraphContext voxCtx,
            in ColumnIntervalPyramid pyramid,
            float[] colValues,
            int gridSide,
            int rootLevels,
            int minLeafShift,
            int k,
            float step,
            out bool ownsCached)
        {
            var s = t_cached ??= new StagedTerrainSamplerState();
            if (!s.InUse)
            {
                s.InUse = true;
                ownsCached = true;
            }
            else
            {
                s = new StagedTerrainSamplerState();
                ownsCached = false;
            }
            s.VoxelGraph = voxelGraph;
            s.VoxCtx = voxCtx;
            s.Pyramid = pyramid;
            s.ColValues = colValues;
            s.GridSide = gridSide;
            s.RootLevels = rootLevels;
            s.MinLeafShift = minLeafShift;
            s.K = k;
            s.Step = step;
            return s;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Release(StagedTerrainSamplerState s, bool ownsCached)
        {
            s.VoxelGraph = null!;
            s.VoxCtx = null!;
            s.Pyramid = default;
            s.ColValues = null!;
            if (ownsCached)
                s.InUse = false;
        }
    }

    // 8-byte single-register handle (JIT-06): eliminates 152-byte BulkMoveWithWriteBarrier copies in parallel workers!
    private readonly struct StagedTerrainTopDownSampler : ITree64FastSampler<ushort>
    {
        private readonly StagedTerrainSamplerState _s;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public StagedTerrainTopDownSampler(StagedTerrainSamplerState state) => _s = state;

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Tree64SubcubeClassification TryClassifySubcube(int x, int y, int z, int shift, out ushort uniformValue)
        {
            var s = _s;
            // Parent ClassifyNodeCompact already interval-checked every subdivided child; only run O(1) collapse at the root.
            if (shift != s.RootLevels)
            {
                uniformValue = 0;
                return Tree64SubcubeClassification.Mixed;
            }

            int n = s.VoxelGraph.Nodes.Count;
            int k = s.K;
            Span<FloatInterval> intervalRegs = n <= 64
                ? stackalloc FloatInterval[n]
                : SamplerThreadScratch.GetIntervals(n);
            Span<FloatInterval> localIn = stackalloc FloatInterval[3 + k];
            float extent = MathF.Max(0f, ((1 << shift) - 1) * s.Step);
            localIn[0] = new FloatInterval(0f, extent);
            localIn[1] = new FloatInterval(0f, extent);
            localIn[2] = new FloatInterval(0f, extent);
            s.Pyramid.GetColumnIntervals(0, 0, shift, localIn.Slice(3, k));

            s.VoxCtx.EvaluateIntervalsCore(localIn, intervalRegs);
            FloatInterval matRange = intervalRegs[s.VoxelGraph.Outputs[0]];

            int minMat = ClampMaterial(matRange.Min);
            int maxMat = ClampMaterial(matRange.Max);
            if (minMat == maxMat && matRange.Max - matRange.Min < 0.5f)
            {
                uniformValue = (ushort)minMat;
                return minMat == 0 ? Tree64SubcubeClassification.Empty : Tree64SubcubeClassification.Uniform;
            }

            uniformValue = 0;
            return Tree64SubcubeClassification.Mixed;
        }

        [SkipLocalsInit]
        public void ClassifyNodeCompact(
            int parentX, int parentY, int parentZ,
            int childShift, ulong activeSlotsMask,
            out ulong subdivideMask, out ulong leafMask, Span<ushort> compactedLeafValues)
        {
            var s = _s;
            subdivideMask = 0;
            leafMask = 0;
            int blockVoxels = 1 << childShift;

            if (childShift <= s.MinLeafShift || childShift == 0)
            {
                EvaluateStagedLeafSimd(s, parentX, parentY, parentZ, blockVoxels, activeSlotsMask, out leafMask, compactedLeafValues);
                return;
            }

            if (Avx2Kernels2.IsSupported && Sse41.IsSupported && activeSlotsMask == ulong.MaxValue && s.K <= 8 && s.VoxCtx.HasCompiledIntervalBrick64Kernel)
            {
                if (TryClassifyStagedIntervalsAvx2(s, parentX, parentY, parentZ, childShift, blockVoxels, out subdivideMask, out leafMask, compactedLeafValues))
                    return;
            }

            int n = s.VoxelGraph.Nodes.Count;
            int outNode = s.VoxelGraph.Outputs[0];
            int k = s.K;
            float step = s.Step;
            var voxCtx = s.VoxCtx;
            Span<FloatInterval> intervalRegs = n <= 64
                ? stackalloc FloatInterval[n]
                : SamplerThreadScratch.GetIntervals(n);
            Span<FloatInterval> localIn = stackalloc FloatInterval[3 + k];
            float extent = MathF.Max(0f, (blockVoxels - 1) * step);
            int leafOut = 0;

            ulong rem = activeSlotsMask;
            while (rem != 0UL)
            {
                int b = BitOperations.TrailingZeroCount(rem);
                rem &= rem - 1UL;

                int vx = parentX + ((b >> 4) & 3) * blockVoxels;
                int vy = parentY + ((b >> 2) & 3) * blockVoxels;
                int vz = parentZ + (b & 3) * blockVoxels;

                float lx0 = vx * step;
                float ly0 = vy * step;
                float lz0 = vz * step;
                localIn[0] = new FloatInterval(lx0, lx0 + extent);
                localIn[1] = new FloatInterval(ly0, ly0 + extent);
                localIn[2] = new FloatInterval(lz0, lz0 + extent);
                s.Pyramid.GetColumnIntervals(vx, vz, childShift, localIn.Slice(3, k));

                voxCtx.EvaluateIntervalsCore(localIn, intervalRegs);
                FloatInterval matRange = intervalRegs[outNode];

                int minMat = ClampMaterial(matRange.Min);
                int maxMat = ClampMaterial(matRange.Max);
                if (minMat == maxMat && matRange.Max - matRange.Min < 0.5f)
                {
                    if (minMat != 0)
                    {
                        leafMask |= 1UL << b;
                        compactedLeafValues[leafOut++] = (ushort)minMat;
                    }
                }
                else
                {
                    subdivideMask |= 1UL << b;
                }
            }
        }

        [SkipLocalsInit]
        private static unsafe bool TryClassifyStagedIntervalsAvx2(
            StagedTerrainSamplerState s,
            int parentX, int parentY, int parentZ, int childShift, int blockVoxels,
            out ulong subdivideMask, out ulong leafMask, Span<ushort> compactedLeafValues)
        {
            int k = s.K;
            float* colMinBuf = stackalloc float[8 * 16];
            float* colMaxBuf = stackalloc float[8 * 16];
            if (!s.Pyramid.TryFillColumnIntervals16Avx2(parentX, parentZ, childShift, colMinBuf, colMaxBuf))
            {
                subdivideMask = 0;
                leafMask = 0;
                return false;
            }

            float** minPtrs = stackalloc float*[8];
            float** maxPtrs = stackalloc float*[8];
            for (nuint c = 0; c < (nuint)(uint)k; c++)
            {
                minPtrs[c] = colMinBuf + (c << 4);
                maxPtrs[c] = colMaxBuf + (c << 4);
            }

            float step = s.Step;
            float extent = MathF.Max(0f, (blockVoxels - 1) * step);
            float* outLo = stackalloc float[64];
            float* outHi = stackalloc float[64];
            s.VoxCtx.EvaluateCompiledIntervalBrick64Avx2(
                parentX * step, parentY * step, parentZ * step,
                blockVoxels * step, extent,
                minPtrs, maxPtrs, outLo, outHi);
            ClassifyIntervals64Avx2(outLo, outHi, out subdivideMask, out leafMask, compactedLeafValues);
            return true;
        }

        [SkipLocalsInit]
        private static unsafe void EvaluateStagedLeafSimd(
            StagedTerrainSamplerState s,
            int parentX, int parentY, int parentZ, int blockVoxels,
            ulong activeSlotsMask, out ulong leafMask, Span<ushort> compactedLeafValues)
        {
            int k = s.K;
            if (Avx2Kernels2.IsSupported && Sse41.IsSupported && activeSlotsMask == ulong.MaxValue && k <= 8)
            {
                float step = s.Step;
                float half = (blockVoxels - 1) * 0.5f * step;
                if (s.VoxCtx.HasCompiledBrick64Kernel)
                {
                    // Compact 16-float per-channel column tile (4x smaller stack frame, zero X/Y/Z coordinate buffer!).
                    float* colBuf = stackalloc float[8 * 16];
                    float* outBuf = stackalloc float[64];
                    FillStagedColumns16Avx2(s, colBuf, parentX, parentZ, blockVoxels);

                    float** colPtrs = stackalloc float*[8];
                    for (nuint c = 0; c < (nuint)(uint)k; c++)
                        colPtrs[c] = colBuf + (c << 4);

                    s.VoxCtx.EvaluateCompiledBrick64Avx2(
                        parentX * step + half, parentY * step + half, parentZ * step + half,
                        blockVoxels * step, colPtrs, outBuf);
                    leafMask = CompactMaterials64Avx2(outBuf, compactedLeafValues);
                    return;
                }
                if (s.VoxCtx.HasCompiledPointsKernel && (3 + k) <= 8)
                {
                    float* inBuf = stackalloc float[8 * 64];
                    float* outBuf = stackalloc float[64];
                    FillLeafCoords64Avx2(inBuf, inBuf + 64, inBuf + 128, parentX, parentY, parentZ, blockVoxels, step, half);
                    FillStagedColumns64Avx2(s, inBuf + 192, parentX, parentZ, blockVoxels);

                    float** inPtrs = stackalloc float*[8];
                    for (nuint ch = 0; ch < (nuint)(uint)(3 + k); ch++)
                        inPtrs[ch] = inBuf + (ch << 6);

                    s.VoxCtx.EvaluateCompiledPointsAvx2(inPtrs, outBuf, 8);
                    leafMask = CompactMaterials64Avx2(outBuf, compactedLeafValues);
                    return;
                }
            }

            EvaluateStagedLeafFallback(s, parentX, parentY, parentZ, blockVoxels, activeSlotsMask, out leafMask, compactedLeafValues);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void FillStagedColumns16Avx2(
            StagedTerrainSamplerState s, float* colDstBase, int parentX, int parentZ, int blockVoxels)
        {
            int k = s.K;
            int gridSide = s.GridSide;
            int colTotal = gridSide * gridSide;
            int shift = s.MinLeafShift;
            ref float colRef = ref MemoryMarshal.GetArrayDataReference(s.ColValues);

            if (blockVoxels == (1 << shift))
            {
                int gx0 = parentX >> shift;
                int gz0 = parentZ >> shift;
                nuint row0 = (nuint)(uint)(gz0 * gridSide + gx0);
                nuint row1 = row0 + (nuint)(uint)gridSide;
                nuint row2 = row1 + (nuint)(uint)gridSide;
                nuint row3 = row2 + (nuint)(uint)gridSide;

                for (nuint c = 0; c < (nuint)(uint)k; c++)
                {
                    nuint planeOff = c * (nuint)(uint)colTotal;
                    Vector128<float> r0 = Vector128.LoadUnsafe(ref colRef, planeOff + row0);
                    Vector128<float> r1 = Vector128.LoadUnsafe(ref colRef, planeOff + row1);
                    Vector128<float> r2 = Vector128.LoadUnsafe(ref colRef, planeOff + row2);
                    Vector128<float> r3 = Vector128.LoadUnsafe(ref colRef, planeOff + row3);

                    Vector128<float> t0 = Sse.UnpackLow(r0, r1);
                    Vector128<float> t1 = Sse.UnpackHigh(r0, r1);
                    Vector128<float> t2 = Sse.UnpackLow(r2, r3);
                    Vector128<float> t3 = Sse.UnpackHigh(r2, r3);

                    float* dst = colDstBase + (c << 4);
                    Sse.Store(dst + 0, Sse.Shuffle(t0, t2, 0x44));
                    Sse.Store(dst + 4, Sse.Shuffle(t0, t2, 0xEE));
                    Sse.Store(dst + 8, Sse.Shuffle(t1, t3, 0x44));
                    Sse.Store(dst + 12, Sse.Shuffle(t1, t3, 0xEE));
                }
                return;
            }

            int gz0g = (parentZ >> shift) * gridSide;
            int gz1g = ((parentZ + blockVoxels) >> shift) * gridSide;
            int gz2g = ((parentZ + (blockVoxels << 1)) >> shift) * gridSide;
            int gz3g = ((parentZ + blockVoxels * 3) >> shift) * gridSide;

            for (int cx = 0; cx < 4; cx++)
            {
                int gx = (parentX + cx * blockVoxels) >> shift;
                nuint i0 = (nuint)(uint)(gz0g + gx);
                nuint i1 = (nuint)(uint)(gz1g + gx);
                nuint i2 = (nuint)(uint)(gz2g + gx);
                nuint i3 = (nuint)(uint)(gz3g + gx);
                nuint dstOff = (nuint)(uint)(cx << 2);

                for (nuint c = 0; c < (nuint)(uint)k; c++)
                {
                    nuint planeOff = c * (nuint)(uint)colTotal;
                    Vector128<float> v4 = Vector128.Create(
                        Unsafe.Add(ref colRef, planeOff + i0),
                        Unsafe.Add(ref colRef, planeOff + i1),
                        Unsafe.Add(ref colRef, planeOff + i2),
                        Unsafe.Add(ref colRef, planeOff + i3));
                    Sse.Store(colDstBase + (c << 4) + dstOff, v4);
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void FillStagedColumns64Avx2(
            StagedTerrainSamplerState s, float* colDstBase, int parentX, int parentZ, int blockVoxels)
        {
            int k = s.K;
            int gridSide = s.GridSide;
            int colTotal = gridSide * gridSide;
            int shift = s.MinLeafShift;
            ref float colRef = ref MemoryMarshal.GetArrayDataReference(s.ColValues);

            if (blockVoxels == (1 << shift))
            {
                // Planar X-contiguous fast path: 4 contiguous Vector128 loads + 4x4 SSE transpose per channel!
                int gx0 = parentX >> shift;
                int gz0 = parentZ >> shift;
                nuint row0 = (nuint)(uint)(gz0 * gridSide + gx0);
                nuint row1 = row0 + (nuint)(uint)gridSide;
                nuint row2 = row1 + (nuint)(uint)gridSide;
                nuint row3 = row2 + (nuint)(uint)gridSide;

                for (nuint c = 0; c < (nuint)(uint)k; c++)
                {
                    nuint planeOff = c * (nuint)(uint)colTotal;
                    Vector128<float> r0 = Vector128.LoadUnsafe(ref colRef, planeOff + row0);
                    Vector128<float> r1 = Vector128.LoadUnsafe(ref colRef, planeOff + row1);
                    Vector128<float> r2 = Vector128.LoadUnsafe(ref colRef, planeOff + row2);
                    Vector128<float> r3 = Vector128.LoadUnsafe(ref colRef, planeOff + row3);

                    Vector128<float> t0 = Sse.UnpackLow(r0, r1);
                    Vector128<float> t1 = Sse.UnpackHigh(r0, r1);
                    Vector128<float> t2 = Sse.UnpackLow(r2, r3);
                    Vector128<float> t3 = Sse.UnpackHigh(r2, r3);

                    Vector128<float> c0 = Sse.Shuffle(t0, t2, 0x44);
                    Vector128<float> c1 = Sse.Shuffle(t0, t2, 0xEE);
                    Vector128<float> c2 = Sse.Shuffle(t1, t3, 0x44);
                    Vector128<float> c3 = Sse.Shuffle(t1, t3, 0xEE);

                    Vector256<float> v0 = Vector256.Create(c0, c0);
                    Vector256<float> v1 = Vector256.Create(c1, c1);
                    Vector256<float> v2 = Vector256.Create(c2, c2);
                    Vector256<float> v3 = Vector256.Create(c3, c3);

                    float* dst = colDstBase + (c << 6);
                    Avx.Store(dst + 0, v0);  Avx.Store(dst + 8, v0);
                    Avx.Store(dst + 16, v1); Avx.Store(dst + 24, v1);
                    Avx.Store(dst + 32, v2); Avx.Store(dst + 40, v2);
                    Avx.Store(dst + 48, v3); Avx.Store(dst + 56, v3);
                }
                return;
            }

            int gz0g = (parentZ >> shift) * gridSide;
            int gz1g = ((parentZ + blockVoxels) >> shift) * gridSide;
            int gz2g = ((parentZ + (blockVoxels << 1)) >> shift) * gridSide;
            int gz3g = ((parentZ + blockVoxels * 3) >> shift) * gridSide;

            for (int cx = 0; cx < 4; cx++)
            {
                int gx = (parentX + cx * blockVoxels) >> shift;
                nuint i0 = (nuint)(uint)(gz0g + gx);
                nuint i1 = (nuint)(uint)(gz1g + gx);
                nuint i2 = (nuint)(uint)(gz2g + gx);
                nuint i3 = (nuint)(uint)(gz3g + gx);
                nuint dstOff = (nuint)(uint)(cx << 4);

                for (nuint c = 0; c < (nuint)(uint)k; c++)
                {
                    nuint planeOff = c * (nuint)(uint)colTotal;
                    Vector128<float> v4 = Vector128.Create(
                        Unsafe.Add(ref colRef, planeOff + i0),
                        Unsafe.Add(ref colRef, planeOff + i1),
                        Unsafe.Add(ref colRef, planeOff + i2),
                        Unsafe.Add(ref colRef, planeOff + i3));
                    Vector256<float> v8 = Vector256.Create(v4, v4);
                    float* dst = colDstBase + (c << 6) + dstOff;
                    Avx.Store(dst, v8);
                    Avx.Store(dst + 8, v8);
                }
            }
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe void EvaluateStagedLeafFallback(
            StagedTerrainSamplerState s,
            int parentX, int parentY, int parentZ, int blockVoxels,
            ulong activeSlotsMask, out ulong leafMask, Span<ushort> compactedLeafValues)
        {
            leafMask = 0;
            float step = s.Step;
            float half = (blockVoxels - 1) * 0.5f * step;
            int n = s.VoxelGraph.Nodes.Count;
            int outNode = s.VoxelGraph.Outputs[0];
            int k = s.K;
            int chCount = 3 + k;
            int gridSide = s.GridSide;
            int colTotal = gridSide * gridSide;
            int minLeafShift = s.MinLeafShift;
            var colValues = s.ColValues;
            var voxCtx = s.VoxCtx;
            int leafOut = 0;

            if (Avx2Kernels2.IsSupported && Sse41.IsSupported && activeSlotsMask == ulong.MaxValue)
            {
                float[] inArr = SamplerThreadScratch.GetLeafInputs(chCount * 64);
                float* outBuf = stackalloc float[64];
                fixed (float* inBuf = inArr)
                {
                    FillLeafCoords64Avx2(inBuf, inBuf + 64, inBuf + 128, parentX, parentY, parentZ, blockVoxels, step, half);
                    FillStagedColumns64Avx2(s, inBuf + 192, parentX, parentZ, blockVoxels);

                    if (voxCtx.HasCompiledPointsKernel)
                    {
                        float** inPtrs = stackalloc float*[chCount];
                        for (int ch = 0; ch < chCount; ch++)
                            inPtrs[ch] = inBuf + (ch << 6);
                        voxCtx.EvaluateCompiledPointsAvx2(inPtrs, outBuf, 8);
                    }
                    else
                    {
                        Span<Vector256<float>> avxRegs = n <= 48
                            ? stackalloc Vector256<float>[n]
                            : SamplerThreadScratch.GetAvx(n);
                        Span<Vector256<float>> aIn = stackalloc Vector256<float>[chCount];
                        for (int baseB = 0; baseB < 64; baseB += 8)
                        {
                            for (int ch = 0; ch < chCount; ch++)
                                aIn[ch] = Avx.LoadVector256(inBuf + (ch << 6) + baseB);
                            voxCtx.EvaluateAvx2(aIn, avxRegs);
                            Avx.Store(outBuf + baseB, avxRegs[outNode]);
                        }
                    }
                }
                leafMask = CompactMaterials64Avx2(outBuf, compactedLeafValues);
                return;
            }

            int lanes = VectorOps2.Count;
            if (Vector.IsHardwareAccelerated && activeSlotsMask == ulong.MaxValue && lanes is 4 or 8 or 16)
            {
                Vector<float>[] simdRegs = SamplerThreadScratch.GetSimd(n);
                Span<float> inCols = stackalloc float[chCount * 64];
                for (int b = 0; b < 64; b++)
                {
                    int vx = parentX + ((b >> 4) & 3) * blockVoxels;
                    int vy = parentY + ((b >> 2) & 3) * blockVoxels;
                    int vz = parentZ + (b & 3) * blockVoxels;
                    inCols[0 * 64 + b] = vx * step + half;
                    inCols[1 * 64 + b] = vy * step + half;
                    inCols[2 * 64 + b] = vz * step + half;

                    int gx = vx >> minLeafShift;
                    int gz = vz >> minLeafShift;
                    int cellIdx = gz * gridSide + gx;
                    for (int c = 0; c < k; c++)
                        inCols[(3 + c) * 64 + b] = colValues[c * colTotal + cellIdx];
                }

                Span<Vector<float>> vIn = stackalloc Vector<float>[chCount];
                Span<float> outLanes = stackalloc float[lanes];
                for (int baseB = 0; baseB < 64; baseB += lanes)
                {
                    for (int ch = 0; ch < chCount; ch++)
                        vIn[ch] = new Vector<float>(inCols.Slice(ch * 64 + baseB, lanes));

                    voxCtx.EvaluateGeneric<VectorOps2, Vector<float>, Vector<int>>(vIn, simdRegs);
                    simdRegs[outNode].CopyTo(outLanes);
                    for (int l = 0; l < lanes; l++)
                    {
                        ushort mat = (ushort)ClampMaterial(outLanes[l]);
                        if (mat != 0)
                        {
                            leafMask |= 1UL << (baseB + l);
                            compactedLeafValues[leafOut++] = mat;
                        }
                    }
                }
                return;
            }

            Span<float> scalarRegs = n <= 64
                ? stackalloc float[n]
                : SamplerThreadScratch.GetScalar(n);
            Span<float> sIn = stackalloc float[chCount];
            ulong rem = activeSlotsMask;
            while (rem != 0UL)
            {
                int b = BitOperations.TrailingZeroCount(rem);
                rem &= rem - 1UL;
                int vx = parentX + ((b >> 4) & 3) * blockVoxels;
                int vy = parentY + ((b >> 2) & 3) * blockVoxels;
                int vz = parentZ + (b & 3) * blockVoxels;
                sIn[0] = vx * step + half;
                sIn[1] = vy * step + half;
                sIn[2] = vz * step + half;

                int gx = vx >> minLeafShift;
                int gz = vz >> minLeafShift;
                int cellIdx = gz * gridSide + gx;
                for (int c = 0; c < k; c++)
                    sIn[3 + c] = colValues[c * colTotal + cellIdx];

                voxCtx.EvaluateGeneric<ScalarOps2, float, int>(sIn, scalarRegs);
                ushort mat = (ushort)ClampMaterial(scalarRegs[outNode]);
                if (mat != 0)
                {
                    leafMask |= 1UL << b;
                    compactedLeafValues[leafOut++] = mat;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ClampMaterial(float v)
    {
        if (!(v >= 0f)) return 0;
        if (v >= 65535f) return 65535;
        return (int)(v + 0.5f);
    }
}
