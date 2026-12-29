using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Concurrent;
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
/// Supports two high-throughput pipelines:
/// </para>
/// <list type="number">
/// <item><description>
/// <b>Staged Column + 3D Voxel Graph (<see cref="CompileTerrain"/>):</b> Evaluates a 2D/horizontal column graph once across
/// <c>side x side</c> columns in AVX2 SIMD, builds a <c>2x2</c> min/max interval pyramid over every column output in microseconds,
/// and propagates exact spatial intervals through the 3D voxel/cave material graph top-down in parallel across root subtrees.
/// Empty sky, solid deep rock, and uniform ocean blocks collapse at <c>64^3</c>, <c>16^3</c>, or <c>4^3</c> with zero 3D voxel evaluation.
/// </description></item>
/// <item><description>
/// <b>Pure 3D Volumetric Graph (<see cref="CompileVolume"/>):</b> Propagates 3D spatial intervals directly through any
/// <see cref="CompiledGraph2"/> material graph, pruning empty and uniform subtrees top-down and evaluating only surface-crossing
/// <c>4x4x4</c> leaf bricks in 8-lane SIMD batches across CPU cores.
/// </description></item>
/// </list>
/// <para>
/// Set <c>minLeafLevel &gt; 0</c> (e.g. <c>2</c> for <c>4^3</c> leaves or <c>4</c> for <c>16^3</c> leaves) to generate
/// distant chunks at coarser LOD directly inside the same <see cref="Tree64{T}"/> binary layout.
/// </para>
/// </remarks>
public static class Voxtree64Compiler
{
    private const ulong OddRootActiveMask = 0x0000_0000_0033_0033UL;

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
        ArgumentNullException.ThrowIfNull(materialGraph);
        if (materialGraph.InputCount > 3 || materialGraph.OutputCount != 1)
            throw new ArgumentException("Volume material graph must take at most 3 inputs (X, Y, Z) and return 1 material output.");
        if ((uint)levels > Tree64<ushort>.MaxLevels)
            throw new ArgumentOutOfRangeException(nameof(levels));
        if (minLeafLevel < 0 || minLeafLevel > levels)
            throw new ArgumentOutOfRangeException(nameof(minLeafLevel));
        if (!float.IsFinite(step) || step <= 0f)
            throw new ArgumentOutOfRangeException(nameof(step));

        var ctx = materialGraph.CreateChunkContext(originX, originY, originZ);
        var rootSampler = new VolumeTopDownSampler(materialGraph, ctx, step, minLeafLevel, 0, 0, 0);

        int rootShift = GetRootShift(levels);
        if (levels >= 4 && rootShift > minLeafLevel && Environment.ProcessorCount > 1)
        {
            ulong rootActiveMask = GetRootActiveMask(levels);
            Span<ushort> rootLeafVals = stackalloc ushort[64];
            rootSampler.ClassifyNode(0, 0, 0, rootShift, rootActiveMask, out ulong subMask, out ulong leafMask, rootLeafVals);
            subMask &= rootActiveMask;
            leafMask &= rootActiveMask & ~subMask;

            int subCount = BitOperations.PopCount(subMask);
            if (subCount == 0)
                return BuildCollapsedOrSingleNodeRoot(levels, rootActiveMask, leafMask, rootLeafVals);

            if (subCount >= 2)
            {
                int[] subSlots = new int[subCount];
                FillSetBits(subMask, subSlots);
                var subTrees = new Tree64<ushort>[subCount];
                Parallel.ForEach(Partitioner.Create(0, subCount, 1), range =>
                {
                    for (int idx = range.Item1; idx < range.Item2; idx++)
                    {
                        int b = subSlots[idx];
                        int bx = ((b >> 4) & 3) << rootShift;
                        int by = ((b >> 2) & 3) << rootShift;
                        int bz = (b & 3) << rootShift;
                        var subSampler = new VolumeTopDownSampler(materialGraph, ctx, step, minLeafLevel, bx, by, bz);
                        var subTree = new Tree64<ushort>(rootShift);
                        subTree.BuildTopDown(ref subSampler);
                        subTrees[idx] = subTree;
                    }
                });
                return StitchRootSubtrees(levels, rootActiveMask, subMask, leafMask, rootLeafVals, subSlots, subTrees);
            }
        }

        var tree = new Tree64<ushort>(levels);
        tree.BuildTopDown(ref rootSampler);
        return tree;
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

        int side = 1 << levels;
        int colStep = 1 << minLeafLevel;
        int gridSide = Math.Max(1, side >> minLeafLevel);

        // 1. Evaluate the 2D column graph once across the (gridSide x gridSide) horizontal grid in AVX2 SIMD!
        float colWorldStep = step * colStep;
        float halfOffset = (colStep - 1) * 0.5f * step;
        var colCtx = columnGraph.CreateChunkContext(originX + halfOffset, originZ + halfOffset, 0.0);

        int colTotal = gridSide * gridSide;
        float[] colValues = ArrayPool<float>.Shared.Rent(colTotal * k);
        try
        {
            EvaluateColumnGridSimd(columnGraph, colCtx, gridSide, colWorldStep, k, colValues);

            // 2. Build exact 2D min/max interval pyramid over each of the K column outputs for O(1) box queries.
            using var pyramid = new ColumnIntervalPyramid(colValues, gridSide, minLeafLevel, levels, k);

            var voxCtx = voxelGraph.CreateChunkContext(originX, originY, originZ);
            var rootSampler = new StagedTerrainTopDownSampler(
                voxelGraph, voxCtx, pyramid, colValues, gridSide, minLeafLevel, k, step, 0, 0, 0);

            int rootShift = GetRootShift(levels);
            if (levels >= 4 && rootShift > minLeafLevel)
            {
                ulong rootActiveMask = GetRootActiveMask(levels);
                Span<ushort> rootLeafVals = stackalloc ushort[64];
                rootSampler.ClassifyNode(0, 0, 0, rootShift, rootActiveMask, out ulong subMask, out ulong leafMask, rootLeafVals);
                subMask &= rootActiveMask;
                leafMask &= rootActiveMask & ~subMask;

                int subCount = BitOperations.PopCount(subMask);
                if (subCount == 0)
                    return BuildCollapsedOrSingleNodeRoot(levels, rootActiveMask, leafMask, rootLeafVals);

                if (subCount >= 2 && Environment.ProcessorCount > 1)
                {
                    int[] subSlots = new int[subCount];
                    FillSetBits(subMask, subSlots);
                    var subTrees = new Tree64<ushort>[subCount];
                    var sharedPyramid = pyramid;
                    var sharedCols = colValues;
                    Parallel.ForEach(Partitioner.Create(0, subCount, 1), range =>
                    {
                        for (int idx = range.Item1; idx < range.Item2; idx++)
                        {
                            int b = subSlots[idx];
                            int bx = ((b >> 4) & 3) << rootShift;
                            int by = ((b >> 2) & 3) << rootShift;
                            int bz = (b & 3) << rootShift;
                            var subSampler = new StagedTerrainTopDownSampler(
                                voxelGraph, voxCtx, sharedPyramid, sharedCols, gridSide, minLeafLevel, k, step, bx, by, bz);
                            var subTree = new Tree64<ushort>(rootShift);
                            subTree.BuildTopDown(ref subSampler);
                            subTrees[idx] = subTree;
                        }
                    });
                    return StitchRootSubtrees(levels, rootActiveMask, subMask, leafMask, rootLeafVals, subSlots, subTrees);
                }
            }

            var tree = new Tree64<ushort>(levels);
            tree.BuildTopDown(ref rootSampler);
            return tree;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colValues);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int GetRootShift(int levels) => levels <= 1 ? 0 : ((levels - 1) & ~1);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong GetRootActiveMask(int levels) =>
        levels == 0 ? 1UL : ((levels & 1) != 0 ? OddRootActiveMask : ulong.MaxValue);

    private static void FillSetBits(ulong mask, Span<int> dst)
    {
        int i = 0;
        while (mask != 0)
        {
            dst[i++] = BitOperations.TrailingZeroCount(mask);
            mask &= mask - 1UL;
        }
    }

    private static Tree64<ushort> BuildCollapsedOrSingleNodeRoot(
        int levels, ulong rootActiveMask, ulong leafMask, ReadOnlySpan<ushort> slotValues)
    {
        ulong chk = leafMask;
        while (chk != 0)
        {
            int b = BitOperations.TrailingZeroCount(chk);
            chk &= chk - 1UL;
            if (slotValues[b] == 0)
                leafMask &= ~(1UL << b);
        }

        if (leafMask == 0)
            return new Tree64<ushort>(levels, 0);

        if (leafMask == rootActiveMask)
        {
            int first = BitOperations.TrailingZeroCount(rootActiveMask);
            ushort v0 = slotValues[first];
            bool allSame = true;
            ulong rem = rootActiveMask & (rootActiveMask - 1UL);
            while (rem != 0)
            {
                int b = BitOperations.TrailingZeroCount(rem);
                rem &= rem - 1UL;
                if (slotValues[b] != v0) { allSame = false; break; }
            }
            if (allSame)
                return new Tree64<ushort>(levels, v0);
        }

        int leafCount = BitOperations.PopCount(leafMask);
        int valuesOffset = 16 + 24;
        int totalBytes = (valuesOffset + leafCount * 2 + 3) & ~3;
        var encoded = new byte[totalBytes];
        WriteTree64U16Header(encoded, levels, nodeCount: 1u, valueCount: (uint)leafCount, valuesOffset: (uint)valuesOffset);

        var nodes = MemoryMarshal.Cast<byte, Tree64Node>(encoded.AsSpan(16, 24));
        nodes[0] = new Tree64Node(0UL, leafMask, 0u, 0u);

        var vals = MemoryMarshal.Cast<byte, ushort>(encoded.AsSpan(valuesOffset, leafCount * 2));
        int vc = 0;
        ulong rl = leafMask;
        while (rl != 0)
        {
            int b = BitOperations.TrailingZeroCount(rl);
            rl &= rl - 1UL;
            vals[vc++] = slotValues[b];
        }
        return Tree64<ushort>.FromEncoded(encoded);
    }

    private static Tree64<ushort> StitchRootSubtrees(
        int levels,
        ulong rootActiveMask,
        ulong initSubMask,
        ulong initLeafMask,
        ReadOnlySpan<ushort> initLeafValues,
        int[] subSlots,
        Tree64<ushort>[] subTrees)
    {
        ulong finalChildMask = 0;
        ulong finalLeafMask = initLeafMask & rootActiveMask & ~initSubMask;
        Span<ushort> finalSlotValues = stackalloc ushort[64];
        initLeafValues.Slice(0, 64).CopyTo(finalSlotValues);

        ulong chk = finalLeafMask;
        while (chk != 0)
        {
            int b = BitOperations.TrailingZeroCount(chk);
            chk &= chk - 1UL;
            if (finalSlotValues[b] == 0)
                finalLeafMask &= ~(1UL << b);
        }

        for (int i = 0; i < subSlots.Length; i++)
        {
            int b = subSlots[i];
            var subSpan = subTrees[i].AsSpan();
            switch (subSpan.StorageKind)
            {
                case Tree64StorageKind.Empty:
                    break;
                case Tree64StorageKind.Uniform:
                {
                    ushort u = subSpan.Get(0, 0, 0);
                    if (u != 0)
                    {
                        finalLeafMask |= 1UL << b;
                        finalSlotValues[b] = u;
                    }
                    break;
                }
                case Tree64StorageKind.Tree:
                    finalChildMask |= 1UL << b;
                    break;
            }
        }

        if (finalChildMask == 0)
            return BuildCollapsedOrSingleNodeRoot(levels, rootActiveMask, finalLeafMask, finalSlotValues);

        int rootChildCount = BitOperations.PopCount(finalChildMask);
        int rootLeafCount = BitOperations.PopCount(finalLeafMask);
        int totalNodes = 1 + rootChildCount;
        int totalValues = rootLeafCount;

        for (int i = 0; i < subSlots.Length; i++)
        {
            if ((finalChildMask & (1UL << subSlots[i])) == 0)
                continue;
            var sp = subTrees[i].AsSpan();
            totalNodes += sp.NodeCount - 1;
            totalValues += sp.ValueCount;
        }

        int valuesOffset = 16 + totalNodes * 24;
        int totalBytes = (valuesOffset + totalValues * 2 + 3) & ~3;
        var encoded = new byte[totalBytes];
        WriteTree64U16Header(encoded, levels, (uint)totalNodes, (uint)totalValues, (uint)valuesOffset);

        var dstNodes = MemoryMarshal.Cast<byte, Tree64Node>(encoded.AsSpan(16, totalNodes * 24));
        var dstValues = MemoryMarshal.Cast<byte, ushort>(encoded.AsSpan(valuesOffset, totalValues * 2));

        dstNodes[0] = new Tree64Node(finalChildMask, finalLeafMask, firstChildIndex: 1u, firstValueIndex: 0u);

        int valCursor = 0;
        ulong rl = finalLeafMask;
        while (rl != 0)
        {
            int b = BitOperations.TrailingZeroCount(rl);
            rl &= rl - 1UL;
            dstValues[valCursor++] = finalSlotValues[b];
        }

        int childSlotIdx = 0;
        int descNodeCursor = 1 + rootChildCount;

        for (int i = 0; i < subSlots.Length; i++)
        {
            if ((finalChildMask & (1UL << subSlots[i])) == 0)
                continue;

            var subSpan = subTrees[i].AsSpan();
            ReadOnlySpan<byte> subBytes = subSpan.Data;
            int subNodesLen = subSpan.NodeCount;
            int subValsLen = subSpan.ValueCount;
            int subValsOff = subSpan.ValuesByteOffset;

            var srcNodes = MemoryMarshal.Cast<byte, Tree64Node>(subBytes.Slice(16, subNodesLen * 24));
            var srcVals = MemoryMarshal.Cast<byte, ushort>(subBytes.Slice(subValsOff, subValsLen * 2));

            uint nodeDelta = (uint)(descNodeCursor - 1);
            uint valDelta = (uint)valCursor;

            dstNodes[1 + childSlotIdx] = RelocateNode(in srcNodes[0], nodeDelta, valDelta);
            for (int m = 1; m < subNodesLen; m++)
                dstNodes[descNodeCursor + (m - 1)] = RelocateNode(in srcNodes[m], nodeDelta, valDelta);
            descNodeCursor += subNodesLen - 1;

            if (subValsLen > 0)
            {
                srcVals.CopyTo(dstValues.Slice(valCursor, subValsLen));
                valCursor += subValsLen;
            }

            childSlotIdx++;
        }

        return Tree64<ushort>.FromEncoded(encoded);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Tree64Node RelocateNode(in Tree64Node n, uint nodeDelta, uint valDelta)
    {
        uint fc = n.ChildMask != 0 ? n.FirstChildIndex + nodeDelta : 0u;
        uint fv = n.LeafMask != 0 ? n.FirstValueIndex + valDelta : 0u;
        return new Tree64Node(n.ChildMask, n.LeafMask, fc, fv);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteTree64U16Header(Span<byte> dst, int levels, uint nodeCount, uint valueCount, uint valuesOffset)
    {
        // Magic = 0x56 ('V'), FormatVersion = 1, SizeCode(ushort = 2B) = 1 -> byte1 = 0x11
        uint word0 = 0x56u | (0x11u << 8) | ((uint)(byte)levels << 16) | ((uint)Tree64StorageKind.Tree << 24);
        BinaryPrimitives.WriteUInt32LittleEndian(dst, word0);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(4, 4), nodeCount);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(8, 4), valueCount);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(12, 4), valuesOffset);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EvaluateColumnGridSimd(
        CompiledGraph2 colGraph,
        CompiledGraph2.ChunkGraphContext colCtx,
        int gridSide,
        float colStep,
        int k,
        float[] colValues)
    {
        int nodeCount = colGraph.Nodes.Count;
        var outIds = colGraph.Outputs;
        bool useAvx2 = Avx2Kernels2.IsSupported && gridSide >= 8;
        int lanes = VectorOps2.Count;
        bool useVec = !useAvx2 && Vector.IsHardwareAccelerated && gridSide >= lanes;

        void EvalRow(int gz)
        {
            float lz = gz * colStep;
            int gx = 0;

            if (useAvx2)
            {
                Span<Vector256<float>> aRegs = nodeCount <= 64
                    ? stackalloc Vector256<float>[nodeCount]
                    : new Vector256<float>[nodeCount];
                Span<Vector256<float>> aIn = stackalloc Vector256<float>[2];
                aIn[1] = Vector256.Create(lz);
                Vector256<float> vLx = Avx2Kernels2.Ramp(0f, colStep);
                Vector256<float> vStep8 = Vector256.Create(8f * colStep);
                Span<float> laneScratch = stackalloc float[8];
                ref float scratchRef = ref MemoryMarshal.GetReference(laneScratch);

                for (; gx + 8 <= gridSide; gx += 8)
                {
                    aIn[0] = vLx;
                    colCtx.EvaluateAvx2(aIn, aRegs);
                    for (int c = 0; c < k; c++)
                    {
                        Vector256.StoreUnsafe(aRegs[outIds[c]], ref scratchRef);
                        for (int l = 0; l < 8; l++)
                            colValues[((gx + l) * gridSide + gz) * k + c] = laneScratch[l];
                    }
                    vLx = Avx.Add(vLx, vStep8);
                }
            }
            else if (useVec)
            {
                Vector<float>[] vRegs = new Vector<float>[nodeCount];
                Span<Vector<float>> vIn = stackalloc Vector<float>[2];
                vIn[1] = VectorOps2.F(lz);
                Vector<float> vLx = VectorOps2.Ramp(0f, colStep);
                Vector<float> vStepLanes = VectorOps2.F(lanes * colStep);
                Span<float> laneScratch = stackalloc float[lanes];

                for (; gx + lanes <= gridSide; gx += lanes)
                {
                    vIn[0] = vLx;
                    colCtx.EvaluateGeneric<VectorOps2, Vector<float>, Vector<int>>(vIn, vRegs);
                    for (int c = 0; c < k; c++)
                    {
                        vRegs[outIds[c]].CopyTo(laneScratch);
                        for (int l = 0; l < lanes; l++)
                            colValues[((gx + l) * gridSide + gz) * k + c] = laneScratch[l];
                    }
                    vLx += vStepLanes;
                }
            }

            if (gx < gridSide)
            {
                Span<float> sRegs = stackalloc float[nodeCount];
                Span<float> sIn = stackalloc float[2];
                sIn[1] = lz;
                for (; gx < gridSide; gx++)
                {
                    sIn[0] = gx * colStep;
                    colCtx.EvaluateGeneric<ScalarOps2, float, int>(sIn, sRegs);
                    int baseIdx = (gx * gridSide + gz) * k;
                    for (int c = 0; c < k; c++)
                        colValues[baseIdx + c] = sRegs[outIds[c]];
                }
            }
        }

        // Only pay thread-pool barrier cost when the 2D column grid exceeds 128x128 (16,384 columns).
        if (gridSide * gridSide >= 16_384 && Environment.ProcessorCount > 1)
            Parallel.For(0, gridSide, EvalRow);
        else
            for (int gz = 0; gz < gridSide; gz++) EvalRow(gz);
    }

    private sealed class ColumnIntervalPyramid : IDisposable
    {
        private readonly FloatInterval[][] _mips;
        private readonly int[] _mipSides;
        private readonly int _baseShift;
        private readonly int _k;

        public ColumnIntervalPyramid(float[] baseCols, int gridSide, int minLeafShift, int maxLevels, int k)
        {
            _baseShift = minLeafShift;
            _k = k;
            int mipCount = (maxLevels - minLeafShift) + 1;
            _mips = new FloatInterval[mipCount][];
            _mipSides = new int[mipCount];

            _mipSides[0] = gridSide;
            var mip0 = ArrayPool<FloatInterval>.Shared.Rent(gridSide * gridSide * k);
            _mips[0] = mip0;
            int total0 = gridSide * gridSide * k;
            for (int i = 0; i < total0; i++)
            {
                float v = baseCols[i];
                mip0[i] = new FloatInterval(v, v);
            }

            for (int m = 1; m < mipCount; m++)
            {
                int prevSide = _mipSides[m - 1];
                int curSide = Math.Max(1, prevSide >> 1);
                _mipSides[m] = curSide;
                var prev = _mips[m - 1];
                var cur = ArrayPool<FloatInterval>.Shared.Rent(curSide * curSide * k);
                _mips[m] = cur;

                for (int x = 0; x < curSide; x++)
                {
                    int px0 = x * 2;
                    int px1 = Math.Min(prevSide - 1, px0 + 1);
                    for (int z = 0; z < curSide; z++)
                    {
                        int pz0 = z * 2;
                        int pz1 = Math.Min(prevSide - 1, pz0 + 1);
                        int dstBase = (x * curSide + z) * k;
                        int s00 = (px0 * prevSide + pz0) * k;
                        int s10 = (px1 * prevSide + pz0) * k;
                        int s01 = (px0 * prevSide + pz1) * k;
                        int s11 = (px1 * prevSide + pz1) * k;

                        for (int c = 0; c < k; c++)
                        {
                            float lo = MathF.Min(MathF.Min(prev[s00 + c].Min, prev[s10 + c].Min),
                                                 MathF.Min(prev[s01 + c].Min, prev[s11 + c].Min));
                            float hi = MathF.Max(MathF.Max(prev[s00 + c].Max, prev[s10 + c].Max),
                                                 MathF.Max(prev[s01 + c].Max, prev[s11 + c].Max));
                            cur[dstBase + c] = new FloatInterval(lo, hi);
                        }
                    }
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void GetColumnIntervals(int voxelX, int voxelZ, int childShift, Span<FloatInterval> dst)
        {
            int mip = Math.Max(0, childShift - _baseShift);
            int side = _mipSides[mip];
            int gx = voxelX >> Math.Max(_baseShift, childShift);
            int gz = voxelZ >> Math.Max(_baseShift, childShift);
            int baseIdx = (gx * side + gz) * _k;
            var arr = _mips[mip];
            for (int c = 0; c < _k; c++)
                dst[c] = arr[baseIdx + c];
        }

        public void Dispose()
        {
            for (int i = 0; i < _mips.Length; i++)
            {
                if (_mips[i] is not null)
                {
                    ArrayPool<FloatInterval>.Shared.Return(_mips[i]);
                    _mips[i] = null!;
                }
            }
        }
    }

    private struct VolumeTopDownSampler : ITree64Sampler<ushort>
    {
        private readonly CompiledGraph2 _graph;
        private readonly CompiledGraph2.ChunkGraphContext _ctx;
        private readonly float _step;
        private readonly int _minLeafShift;
        private readonly int _offsetVx, _offsetVy, _offsetVz;
        private readonly Vector256<float>[] _avxRegs;
        private readonly Vector<float>[] _simdRegs;
        private readonly float[] _scalarRegs;
        private readonly FloatInterval[] _intervalRegs;

        public VolumeTopDownSampler(
            CompiledGraph2 graph,
            CompiledGraph2.ChunkGraphContext ctx,
            float step, int minLeafShift,
            int offsetVx, int offsetVy, int offsetVz)
        {
            _graph = graph;
            _ctx = ctx;
            _step = step;
            _minLeafShift = minLeafShift;
            _offsetVx = offsetVx;
            _offsetVy = offsetVy;
            _offsetVz = offsetVz;
            int n = graph.Nodes.Count;
            _avxRegs = Avx2Kernels2.IsSupported ? new Vector256<float>[n] : Array.Empty<Vector256<float>>();
            _simdRegs = !Avx2Kernels2.IsSupported ? new Vector<float>[n] : Array.Empty<Vector<float>>();
            _scalarRegs = new float[n];
            _intervalRegs = new FloatInterval[n];
        }

        public void ClassifyNode(
            int parentX, int parentY, int parentZ,
            int childShift, ulong activeSlotsMask,
            out ulong subdivideMask, out ulong leafMask, Span<ushort> slotValues)
        {
            parentX += _offsetVx;
            parentY += _offsetVy;
            parentZ += _offsetVz;

            subdivideMask = 0;
            leafMask = 0;
            int blockVoxels = 1 << childShift;
            int outNode = _graph.Outputs[0];

            if (childShift <= _minLeafShift || childShift == 0)
            {
                EvaluateLeafSlotsSimd(parentX, parentY, parentZ, blockVoxels, activeSlotsMask, out leafMask, slotValues);
                return;
            }

            Span<FloatInterval> localIn = stackalloc FloatInterval[3];
            float extent = MathF.Max(0f, (blockVoxels - 1) * _step);
            ulong rem = activeSlotsMask;
            while (rem != 0)
            {
                int b = BitOperations.TrailingZeroCount(rem);
                rem &= rem - 1UL;

                int vx = parentX + ((b >> 4) & 3) * blockVoxels;
                int vy = parentY + ((b >> 2) & 3) * blockVoxels;
                int vz = parentZ + (b & 3) * blockVoxels;

                float lx0 = vx * _step;
                float ly0 = vy * _step;
                float lz0 = vz * _step;
                localIn[0] = new FloatInterval(lx0, lx0 + extent);
                localIn[1] = new FloatInterval(ly0, ly0 + extent);
                localIn[2] = new FloatInterval(lz0, lz0 + extent);

                _ctx.EvaluateIntervalsCore(localIn, _intervalRegs);
                FloatInterval matRange = _intervalRegs[outNode];

                int minMat = ClampMaterial(matRange.Min);
                int maxMat = ClampMaterial(matRange.Max);
                if (minMat == maxMat && matRange.Max - matRange.Min < 0.5f)
                {
                    if (minMat != 0)
                    {
                        leafMask |= 1UL << b;
                        slotValues[b] = (ushort)minMat;
                    }
                }
                else
                {
                    subdivideMask |= 1UL << b;
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void EvaluateLeafSlotsSimd(
            int parentX, int parentY, int parentZ, int blockVoxels,
            ulong activeSlotsMask, out ulong leafMask, Span<ushort> slotValues)
        {
            leafMask = 0;
            float half = (blockVoxels - 1) * 0.5f * _step;
            int outNode = _graph.Outputs[0];

            if (Avx2Kernels2.IsSupported && activeSlotsMask == ulong.MaxValue)
            {
                Span<float> xs = stackalloc float[64];
                Span<float> ys = stackalloc float[64];
                Span<float> zs = stackalloc float[64];
                for (int b = 0; b < 64; b++)
                {
                    xs[b] = (parentX + ((b >> 4) & 3) * blockVoxels) * _step + half;
                    ys[b] = (parentY + ((b >> 2) & 3) * blockVoxels) * _step + half;
                    zs[b] = (parentZ + (b & 3) * blockVoxels) * _step + half;
                }

                ref float xsRef = ref MemoryMarshal.GetReference(xs);
                ref float ysRef = ref MemoryMarshal.GetReference(ys);
                ref float zsRef = ref MemoryMarshal.GetReference(zs);
                Span<Vector256<float>> aIn = stackalloc Vector256<float>[3];
                Span<float> outLanes = stackalloc float[8];
                ref float outRef = ref MemoryMarshal.GetReference(outLanes);

                for (int baseB = 0; baseB < 64; baseB += 8)
                {
                    aIn[0] = Vector256.LoadUnsafe(ref xsRef, (nuint)baseB);
                    aIn[1] = Vector256.LoadUnsafe(ref ysRef, (nuint)baseB);
                    aIn[2] = Vector256.LoadUnsafe(ref zsRef, (nuint)baseB);
                    _ctx.EvaluateAvx2(aIn, _avxRegs);
                    Vector256.StoreUnsafe(_avxRegs[outNode], ref outRef);
                    for (int l = 0; l < 8; l++)
                    {
                        ushort mat = (ushort)ClampMaterial(outLanes[l]);
                        if (mat != 0)
                        {
                            int slot = baseB + l;
                            leafMask |= 1UL << slot;
                            slotValues[slot] = mat;
                        }
                    }
                }
                return;
            }

            int lanes = VectorOps2.Count;
            if (Vector.IsHardwareAccelerated && activeSlotsMask == ulong.MaxValue && lanes is 4 or 8 or 16)
            {
                Span<float> xs = stackalloc float[64];
                Span<float> ys = stackalloc float[64];
                Span<float> zs = stackalloc float[64];
                for (int b = 0; b < 64; b++)
                {
                    xs[b] = (parentX + ((b >> 4) & 3) * blockVoxels) * _step + half;
                    ys[b] = (parentY + ((b >> 2) & 3) * blockVoxels) * _step + half;
                    zs[b] = (parentZ + (b & 3) * blockVoxels) * _step + half;
                }

                Span<Vector<float>> vIn = stackalloc Vector<float>[3];
                Span<float> outLanes = stackalloc float[lanes];
                for (int baseB = 0; baseB < 64; baseB += lanes)
                {
                    vIn[0] = new Vector<float>(xs.Slice(baseB, lanes));
                    vIn[1] = new Vector<float>(ys.Slice(baseB, lanes));
                    vIn[2] = new Vector<float>(zs.Slice(baseB, lanes));
                    _ctx.EvaluateGeneric<VectorOps2, Vector<float>, Vector<int>>(vIn, _simdRegs);
                    _simdRegs[outNode].CopyTo(outLanes);
                    for (int l = 0; l < lanes; l++)
                    {
                        ushort mat = (ushort)ClampMaterial(outLanes[l]);
                        if (mat != 0)
                        {
                            int slot = baseB + l;
                            leafMask |= 1UL << slot;
                            slotValues[slot] = mat;
                        }
                    }
                }
                return;
            }

            Span<float> sIn = stackalloc float[3];
            ulong rem = activeSlotsMask;
            while (rem != 0)
            {
                int b = BitOperations.TrailingZeroCount(rem);
                rem &= rem - 1UL;
                sIn[0] = (parentX + ((b >> 4) & 3) * blockVoxels) * _step + half;
                sIn[1] = (parentY + ((b >> 2) & 3) * blockVoxels) * _step + half;
                sIn[2] = (parentZ + (b & 3) * blockVoxels) * _step + half;
                _ctx.EvaluateGeneric<ScalarOps2, float, int>(sIn, _scalarRegs);
                ushort mat = (ushort)ClampMaterial(_scalarRegs[outNode]);
                if (mat != 0)
                {
                    leafMask |= 1UL << b;
                    slotValues[b] = mat;
                }
            }
        }
    }

    private struct StagedTerrainTopDownSampler : ITree64Sampler<ushort>
    {
        private readonly CompiledGraph2 _voxelGraph;
        private readonly CompiledGraph2.ChunkGraphContext _voxCtx;
        private readonly ColumnIntervalPyramid _pyramid;
        private readonly float[] _colValues;
        private readonly int _gridSide;
        private readonly int _minLeafShift;
        private readonly int _k;
        private readonly float _step;
        private readonly int _offsetVx, _offsetVy, _offsetVz;
        private readonly Vector256<float>[] _avxRegs;
        private readonly Vector<float>[] _simdRegs;
        private readonly float[] _scalarRegs;
        private readonly FloatInterval[] _intervalRegs;

        public StagedTerrainTopDownSampler(
            CompiledGraph2 voxelGraph,
            CompiledGraph2.ChunkGraphContext voxCtx,
            ColumnIntervalPyramid pyramid,
            float[] colValues,
            int gridSide,
            int minLeafShift,
            int k,
            float step,
            int offsetVx, int offsetVy, int offsetVz)
        {
            _voxelGraph = voxelGraph;
            _voxCtx = voxCtx;
            _pyramid = pyramid;
            _colValues = colValues;
            _gridSide = gridSide;
            _minLeafShift = minLeafShift;
            _k = k;
            _step = step;
            _offsetVx = offsetVx;
            _offsetVy = offsetVy;
            _offsetVz = offsetVz;
            int n = voxelGraph.Nodes.Count;
            _avxRegs = Avx2Kernels2.IsSupported ? new Vector256<float>[n] : Array.Empty<Vector256<float>>();
            _simdRegs = !Avx2Kernels2.IsSupported ? new Vector<float>[n] : Array.Empty<Vector<float>>();
            _scalarRegs = new float[n];
            _intervalRegs = new FloatInterval[n];
        }

        public void ClassifyNode(
            int parentX, int parentY, int parentZ,
            int childShift, ulong activeSlotsMask,
            out ulong subdivideMask, out ulong leafMask, Span<ushort> slotValues)
        {
            parentX += _offsetVx;
            parentY += _offsetVy;
            parentZ += _offsetVz;

            subdivideMask = 0;
            leafMask = 0;
            int blockVoxels = 1 << childShift;
            int outNode = _voxelGraph.Outputs[0];

            if (childShift <= _minLeafShift || childShift == 0)
            {
                EvaluateStagedLeafSimd(parentX, parentY, parentZ, blockVoxels, activeSlotsMask, out leafMask, slotValues);
                return;
            }

            Span<FloatInterval> localIn = stackalloc FloatInterval[3 + _k];
            float extent = MathF.Max(0f, (blockVoxels - 1) * _step);
            ulong rem = activeSlotsMask;
            while (rem != 0)
            {
                int b = BitOperations.TrailingZeroCount(rem);
                rem &= rem - 1UL;

                int vx = parentX + ((b >> 4) & 3) * blockVoxels;
                int vy = parentY + ((b >> 2) & 3) * blockVoxels;
                int vz = parentZ + (b & 3) * blockVoxels;

                float lx0 = vx * _step;
                float ly0 = vy * _step;
                float lz0 = vz * _step;
                localIn[0] = new FloatInterval(lx0, lx0 + extent);
                localIn[1] = new FloatInterval(ly0, ly0 + extent);
                localIn[2] = new FloatInterval(lz0, lz0 + extent);
                _pyramid.GetColumnIntervals(vx, vz, childShift, localIn.Slice(3, _k));

                _voxCtx.EvaluateIntervalsCore(localIn, _intervalRegs);
                FloatInterval matRange = _intervalRegs[outNode];

                int minMat = ClampMaterial(matRange.Min);
                int maxMat = ClampMaterial(matRange.Max);
                if (minMat == maxMat && matRange.Max - matRange.Min < 0.5f)
                {
                    if (minMat != 0)
                    {
                        leafMask |= 1UL << b;
                        slotValues[b] = (ushort)minMat;
                    }
                }
                else
                {
                    subdivideMask |= 1UL << b;
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void EvaluateStagedLeafSimd(
            int parentX, int parentY, int parentZ, int blockVoxels,
            ulong activeSlotsMask, out ulong leafMask, Span<ushort> slotValues)
        {
            leafMask = 0;
            float half = (blockVoxels - 1) * 0.5f * _step;
            int outNode = _voxelGraph.Outputs[0];

            if (Avx2Kernels2.IsSupported && activeSlotsMask == ulong.MaxValue)
            {
                Span<float> inCols = stackalloc float[(3 + _k) * 64];
                for (int b = 0; b < 64; b++)
                {
                    int vx = parentX + ((b >> 4) & 3) * blockVoxels;
                    int vy = parentY + ((b >> 2) & 3) * blockVoxels;
                    int vz = parentZ + (b & 3) * blockVoxels;
                    inCols[0 * 64 + b] = vx * _step + half;
                    inCols[1 * 64 + b] = vy * _step + half;
                    inCols[2 * 64 + b] = vz * _step + half;

                    int gx = vx >> _minLeafShift;
                    int gz = vz >> _minLeafShift;
                    int colBase = (gx * _gridSide + gz) * _k;
                    for (int c = 0; c < _k; c++)
                        inCols[(3 + c) * 64 + b] = _colValues[colBase + c];
                }

                ref float inRef = ref MemoryMarshal.GetReference(inCols);
                Span<Vector256<float>> aIn = stackalloc Vector256<float>[3 + _k];
                Span<float> outLanes = stackalloc float[8];
                ref float outRef = ref MemoryMarshal.GetReference(outLanes);

                for (int baseB = 0; baseB < 64; baseB += 8)
                {
                    for (int ch = 0; ch < 3 + _k; ch++)
                        aIn[ch] = Vector256.LoadUnsafe(ref inRef, (nuint)(ch * 64 + baseB));

                    _voxCtx.EvaluateAvx2(aIn, _avxRegs);
                    Vector256.StoreUnsafe(_avxRegs[outNode], ref outRef);
                    for (int l = 0; l < 8; l++)
                    {
                        ushort mat = (ushort)ClampMaterial(outLanes[l]);
                        if (mat != 0)
                        {
                            int slot = baseB + l;
                            leafMask |= 1UL << slot;
                            slotValues[slot] = mat;
                        }
                    }
                }
                return;
            }

            int lanes = VectorOps2.Count;
            if (Vector.IsHardwareAccelerated && activeSlotsMask == ulong.MaxValue && lanes is 4 or 8 or 16)
            {
                Span<float> inCols = stackalloc float[(3 + _k) * 64];
                for (int b = 0; b < 64; b++)
                {
                    int vx = parentX + ((b >> 4) & 3) * blockVoxels;
                    int vy = parentY + ((b >> 2) & 3) * blockVoxels;
                    int vz = parentZ + (b & 3) * blockVoxels;
                    inCols[0 * 64 + b] = vx * _step + half;
                    inCols[1 * 64 + b] = vy * _step + half;
                    inCols[2 * 64 + b] = vz * _step + half;

                    int gx = vx >> _minLeafShift;
                    int gz = vz >> _minLeafShift;
                    int colBase = (gx * _gridSide + gz) * _k;
                    for (int c = 0; c < _k; c++)
                        inCols[(3 + c) * 64 + b] = _colValues[colBase + c];
                }

                Span<Vector<float>> vIn = stackalloc Vector<float>[3 + _k];
                Span<float> outLanes = stackalloc float[lanes];
                for (int baseB = 0; baseB < 64; baseB += lanes)
                {
                    for (int ch = 0; ch < 3 + _k; ch++)
                        vIn[ch] = new Vector<float>(inCols.Slice(ch * 64 + baseB, lanes));

                    _voxCtx.EvaluateGeneric<VectorOps2, Vector<float>, Vector<int>>(vIn, _simdRegs);
                    _simdRegs[outNode].CopyTo(outLanes);
                    for (int l = 0; l < lanes; l++)
                    {
                        ushort mat = (ushort)ClampMaterial(outLanes[l]);
                        if (mat != 0)
                        {
                            int slot = baseB + l;
                            leafMask |= 1UL << slot;
                            slotValues[slot] = mat;
                        }
                    }
                }
                return;
            }

            Span<float> sIn = stackalloc float[3 + _k];
            ulong rem = activeSlotsMask;
            while (rem != 0)
            {
                int b = BitOperations.TrailingZeroCount(rem);
                rem &= rem - 1UL;
                int vx = parentX + ((b >> 4) & 3) * blockVoxels;
                int vy = parentY + ((b >> 2) & 3) * blockVoxels;
                int vz = parentZ + (b & 3) * blockVoxels;
                sIn[0] = vx * _step + half;
                sIn[1] = vy * _step + half;
                sIn[2] = vz * _step + half;

                int gx = vx >> _minLeafShift;
                int gz = vz >> _minLeafShift;
                int colBase = (gx * _gridSide + gz) * _k;
                for (int c = 0; c < _k; c++)
                    sIn[3 + c] = _colValues[colBase + c];

                _voxCtx.EvaluateGeneric<ScalarOps2, float, int>(sIn, _scalarRegs);
                ushort mat = (ushort)ClampMaterial(_scalarRegs[outNode]);
                if (mat != 0)
                {
                    leafMask |= 1UL << b;
                    slotValues[b] = mat;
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
