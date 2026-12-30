using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Tedd.FastNoise2.Internal;

namespace Tedd.FastNoise2.Procedural;

public sealed partial class CompiledGraph2
{
    private GraphKernelCompiler2.Avx2GridRowKernel? _gridRowKernel;
    private GraphKernelCompiler2.Avx2PointsKernel? _pointsKernel;
    private GraphKernelCompiler2.Avx2PlanarPointsKernel? _planarPointsKernel;
    private GraphKernelCompiler2.Avx2Brick64Kernel? _brick64Kernel;
    private GraphKernelCompiler2.Avx2IntervalBrick64Kernel? _intervalBrick64Kernel;
    private ColumnHoistPlan? _hoistPlan;

    private sealed class ColumnHoistPlan
    {
        public readonly CompiledGraph2 ColumnGraph;
        public readonly CompiledGraph2 VoxelGraph;
        public readonly int FrontierCount;

        public ColumnHoistPlan(CompiledGraph2 columnGraph, CompiledGraph2 voxelGraph, int frontierCount)
        {
            ColumnGraph = columnGraph;
            VoxelGraph = voxelGraph;
            FrontierCount = frontierCount;
        }
    }

    /// <summary>True when startup-compiled AVX2+FMA IL batch kernels are active on this CPU.</summary>
    public bool UsesCompiledAvx2Kernel => _gridRowKernel is not null;

    /// <summary>True when 3D grid fills automatically hoist Y-invariant 2D noise subgraphs out of the Y loop.</summary>
    public bool UsesColumnHoisting => _hoistPlan is not null;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool TryGetColumnHoistPlan(out CompiledGraph2 columnGraph, out CompiledGraph2 voxelGraph)
    {
        if (_hoistPlan is { } plan)
        {
            columnGraph = plan.ColumnGraph;
            voxelGraph = plan.VoxelGraph;
            return true;
        }
        columnGraph = null!;
        voxelGraph = null!;
        return false;
    }

    partial void InitializeCompiledKernelsAndHoistPlan(bool buildHoistPlan)
    {
        if (GraphKernelCompiler2.CanCompile(this))
        {
            (_gridRowKernel, _pointsKernel, _planarPointsKernel, _brick64Kernel, _intervalBrick64Kernel) = GraphKernelCompiler2.CompileAll(this);
        }

        if (buildHoistPlan && InputCount <= 3)
        {
            _hoistPlan = TryBuildColumnHoistPlan();
        }
    }

    private ColumnHoistPlan? TryBuildColumnHoistPlan()
    {
        int len = _nodes.Length;
        if (len == 0) return null;

        var isYInv = new bool[len];
        var hasExpensive = new bool[len];
        bool anyYInvNoise = false;

        for (int i = 0; i < len; i++)
        {
            isYInv[i] = (_nodeDeps[i] & (DepY | DepOther)) == 0;
            var n = _nodes[i];
            bool exp = n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D;
            if (!exp)
            {
                if (n.A >= 0 && hasExpensive[n.A]) exp = true;
                else if (n.B >= 0 && hasExpensive[n.B]) exp = true;
                else if (n.C >= 0 && hasExpensive[n.C]) exp = true;
            }
            hasExpensive[i] = exp;
            if (isYInv[i] && n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D)
                anyYInvNoise = true;
        }

        if (!anyYInvNoise)
            return null;

        var usedByYDep = new bool[len];
        for (int i = 0; i < len; i++)
        {
            if (isYInv[i]) continue;
            var n = _nodes[i];
            if (n.A >= 0 && isYInv[n.A]) usedByYDep[n.A] = true;
            if (n.B >= 0 && isYInv[n.B]) usedByYDep[n.B] = true;
            if (n.C >= 0 && isYInv[n.C]) usedByYDep[n.C] = true;
        }

        var isOutput = new bool[len];
        for (int i = 0; i < _outputs.Length; i++)
            isOutput[_outputs[i]] = true;

        var frontier = new List<int>(8);
        var frontierSlot = new int[len];
        Array.Fill(frontierSlot, -1);

        for (int i = 0; i < len; i++)
        {
            if (isYInv[i] && hasExpensive[i] && (usedByYDep[i] || isOutput[i]))
            {
                frontierSlot[i] = frontier.Count;
                frontier.Add(i);
            }
        }

        if (frontier.Count == 0 || frontier.Count > 16)
            return null;

        // Build compact ColumnGraph producing all frontier nodes from (X, Y=0, Z):
        var colRemap = new int[len];
        Array.Fill(colRemap, -1);
        var colNodes = new List<GraphNode2>(len);
        int VisitCol(int oldId)
        {
            if (colRemap[oldId] >= 0) return colRemap[oldId];
            var n = _nodes[oldId];
            int na = n.A >= 0 ? VisitCol(n.A) : -1;
            int nb = n.B >= 0 ? VisitCol(n.B) : -1;
            int nc = n.C >= 0 ? VisitCol(n.C) : -1;
            int id = colNodes.Count;
            colNodes.Add(new GraphNode2(id, n.Op, na, nb, nc, n.Constant, n.InputIndex, n.Noise));
            colRemap[oldId] = id;
            return id;
        }
        var colOuts = new int[frontier.Count];
        for (int m = 0; m < frontier.Count; m++)
            colOuts[m] = VisitCol(frontier[m]);

        // Build compact VoxelGraph replacing each frontier[m] with Input(3 + m):
        var voxRemap = new int[len];
        Array.Fill(voxRemap, -1);
        var voxNodes = new List<GraphNode2>(len);
        int VisitVox(int oldId)
        {
            if (voxRemap[oldId] >= 0) return voxRemap[oldId];
            int fSlot = frontierSlot[oldId];
            if (fSlot >= 0)
            {
                int id = voxNodes.Count;
                voxNodes.Add(new GraphNode2(id, GraphOp2.Input, inputIndex: 3 + fSlot));
                voxRemap[oldId] = id;
                return id;
            }
            var n = _nodes[oldId];
            int na = n.A >= 0 ? VisitVox(n.A) : -1;
            int nb = n.B >= 0 ? VisitVox(n.B) : -1;
            int nc = n.C >= 0 ? VisitVox(n.C) : -1;
            int newId = voxNodes.Count;
            voxNodes.Add(new GraphNode2(newId, n.Op, na, nb, nc, n.Constant, n.InputIndex, n.Noise));
            voxRemap[oldId] = newId;
            return newId;
        }
        var voxOuts = new int[_outputs.Length];
        for (int o = 0; o < _outputs.Length; o++)
            voxOuts[o] = VisitVox(_outputs[o]);

        var colGraph = new CompiledGraph2(colNodes.ToArray(), colOuts, inputCount: 3, buildHoistPlan: false);
        var voxGraph = new CompiledGraph2(voxNodes.ToArray(), voxOuts, inputCount: 3 + frontier.Count, buildHoistPlan: false);
        return new ColumnHoistPlan(colGraph, voxGraph, frontier.Count);
    }

    // -------------------------------------------------------------------------
    // 2D Grid Fills (Single-Output, Planar, Interleaved)
    // -------------------------------------------------------------------------

    /// <summary>Fills a 2D grid in X-fastest order (single output, or planar layout for multi-output graphs).</summary>
    public void Fill(Span<float> destination, in WorldRegion2D region, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        Fill(destination, in region, GraphDataLayout2.Planar, backend);

    /// <summary>Fills a 2D grid in X-fastest order into a flat destination span using the requested multi-output layout.</summary>
    public void Fill(Span<float> destination, in WorldRegion2D region, GraphDataLayout2 outputLayout, NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (InputCount > 2)
            throw new InvalidOperationException($"2D grid fill requires a graph with at most 2 inputs (graph requires {InputCount}).");
        region.Validate(region.SampleCount);
        int sampleCount = region.SampleCount;
        int k = _outputs.Length;
        int required = checked(sampleCount * k);
        if (destination.Length < required)
            throw new ArgumentException($"Destination span requires at least {required} floats.", nameof(destination));

        unsafe
        {
            fixed (float* dstBase = destination)
            {
                if (outputLayout == GraphDataLayout2.Planar)
                {
                    float** planePtrs = stackalloc float*[k];
                    for (int c = 0; c < k; c++)
                        planePtrs[c] = dstBase + (nint)c * sampleCount;
                    Fill2DCore(planePtrs, null, in region, backend);
                }
                else
                {
                    Fill2DCore(null, dstBase, in region, backend);
                }
            }
        }
    }

    /// <summary>Fills a 2D grid in sample-major interleaved layout (<c>[sample * OutputCount + channel]</c>).</summary>
    public void FillInterleaved(Span<float> destination, in WorldRegion2D region, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        Fill(destination, in region, GraphDataLayout2.Interleaved, backend);

    /// <summary>Fills a 2D grid into separate per-output buffers (planar / SoA).</summary>
    public void FillPlanar(ReadOnlySpan<Memory<float>> destinations, in WorldRegion2D region, NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (InputCount > 2)
            throw new InvalidOperationException($"2D grid fill requires a graph with at most 2 inputs (graph requires {InputCount}).");
        region.Validate(region.SampleCount);
        int k = _outputs.Length;
        if (destinations.Length < k)
            throw new ArgumentException($"Expected at least {k} output buffers.", nameof(destinations));
        for (int c = 0; c < k; c++)
        {
            if (destinations[c].Length < region.SampleCount)
                throw new ArgumentException($"Output buffer {c} requires at least {region.SampleCount} floats.", nameof(destinations));
        }

        var handles = new MemoryHandle[k];
        try
        {
            unsafe
            {
                float** planePtrs = stackalloc float*[k];
                for (int c = 0; c < k; c++)
                {
                    handles[c] = destinations[c].Pin();
                    planePtrs[c] = (float*)handles[c].Pointer;
                }
                Fill2DCore(planePtrs, null, in region, backend);
            }
        }
        finally
        {
            for (int c = 0; c < k; c++)
                handles[c].Dispose();
        }
    }

    /// <summary>Zero-allocation 2-output planar 2D grid fill.</summary>
    public void FillPlanar(Span<float> output0, Span<float> output1, in WorldRegion2D region, NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (_outputs.Length != 2)
            throw new InvalidOperationException($"This overload requires a 2-output graph (graph has {_outputs.Length}).");
        if (InputCount > 2)
            throw new InvalidOperationException($"2D grid fill requires a graph with at most 2 inputs (graph requires {InputCount}).");
        region.Validate(output0.Length);
        region.Validate(output1.Length);

        unsafe
        {
            fixed (float* p0 = output0)
            fixed (float* p1 = output1)
            {
                float** planePtrs = stackalloc float*[2] { p0, p1 };
                Fill2DCore(planePtrs, null, in region, backend);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3D Grid Fills (Single-Output, Planar, Interleaved + 2D-in-3D Hoisting)
    // -------------------------------------------------------------------------

    /// <summary>Fills a 3D grid in X-fastest (<c>x + width * (y + height * z)</c>) order (planar layout for multi-output graphs).</summary>
    public void Fill(Span<float> destination, in WorldRegion3D region, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        Fill(destination, in region, GraphDataLayout2.Planar, backend);

    /// <summary>Fills a 3D grid in X-fastest order into a flat destination span using the requested multi-output layout.</summary>
    public void Fill(Span<float> destination, in WorldRegion3D region, GraphDataLayout2 outputLayout, NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (InputCount > 3)
            throw new InvalidOperationException($"3D grid fill requires a graph with at most 3 inputs (graph requires {InputCount}).");
        region.Validate(region.SampleCount);
        int sampleCount = region.SampleCount;
        int k = _outputs.Length;
        int required = checked(sampleCount * k);
        if (destination.Length < required)
            throw new ArgumentException($"Destination span requires at least {required} floats.", nameof(destination));

        unsafe
        {
            fixed (float* dstBase = destination)
            {
                if (outputLayout == GraphDataLayout2.Planar)
                {
                    float** planePtrs = stackalloc float*[k];
                    for (int c = 0; c < k; c++)
                        planePtrs[c] = dstBase + (nint)c * sampleCount;
                    Fill3DCore(planePtrs, null, in region, backend);
                }
                else
                {
                    Fill3DCore(null, dstBase, in region, backend);
                }
            }
        }
    }

    /// <summary>Fills a 3D grid in sample-major interleaved layout (<c>[sample * OutputCount + channel]</c>).</summary>
    public void FillInterleaved(Span<float> destination, in WorldRegion3D region, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        Fill(destination, in region, GraphDataLayout2.Interleaved, backend);

    /// <summary>Fills a 3D grid into separate per-output buffers (planar / SoA).</summary>
    public void FillPlanar(ReadOnlySpan<Memory<float>> destinations, in WorldRegion3D region, NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (InputCount > 3)
            throw new InvalidOperationException($"3D grid fill requires a graph with at most 3 inputs (graph requires {InputCount}).");
        region.Validate(region.SampleCount);
        int k = _outputs.Length;
        if (destinations.Length < k)
            throw new ArgumentException($"Expected at least {k} output buffers.", nameof(destinations));
        for (int c = 0; c < k; c++)
        {
            if (destinations[c].Length < region.SampleCount)
                throw new ArgumentException($"Output buffer {c} requires at least {region.SampleCount} floats.", nameof(destinations));
        }

        var handles = new MemoryHandle[k];
        try
        {
            unsafe
            {
                float** planePtrs = stackalloc float*[k];
                for (int c = 0; c < k; c++)
                {
                    handles[c] = destinations[c].Pin();
                    planePtrs[c] = (float*)handles[c].Pointer;
                }
                Fill3DCore(planePtrs, null, in region, backend);
            }
        }
        finally
        {
            for (int c = 0; c < k; c++)
                handles[c].Dispose();
        }
    }

    /// <summary>Zero-allocation 2-output planar 3D grid fill.</summary>
    public void FillPlanar(Span<float> output0, Span<float> output1, in WorldRegion3D region, NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (_outputs.Length != 2)
            throw new InvalidOperationException($"This overload requires a 2-output graph (graph has {_outputs.Length}).");
        if (InputCount > 3)
            throw new InvalidOperationException($"3D grid fill requires a graph with at most 3 inputs (graph requires {InputCount}).");
        region.Validate(output0.Length);
        region.Validate(output1.Length);

        unsafe
        {
            fixed (float* p0 = output0)
            fixed (float* p1 = output1)
            {
                float** planePtrs = stackalloc float*[2] { p0, p1 };
                Fill3DCore(planePtrs, null, in region, backend);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Multi-Region / Multi-Chunk Batches (2D & 3D)
    // -------------------------------------------------------------------------

    /// <summary>Fills multiple 2D regions/chunks in a single parallel batch reusing the compiled kernel.</summary>
    public void FillBatch(
        ReadOnlySpan<WorldRegion2D> regions,
        ReadOnlySpan<Memory<float>> destinations,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (regions.Length != destinations.Length)
            throw new ArgumentException("Regions and destinations spans must have equal length.", nameof(destinations));
        if (regions.IsEmpty) return;

        bool useParallel = backend == NoiseBackend2.Parallel
            || (backend == NoiseBackend2.Auto && Environment.ProcessorCount > 1 && regions.Length >= 2);
        NoiseBackend2 innerBackend = useParallel
            ? (backend == NoiseBackend2.Scalar ? NoiseBackend2.Scalar : NoiseBackend2.Simd)
            : backend;

        if (!useParallel)
        {
            for (int i = 0; i < regions.Length; i++)
                Fill(destinations[i].Span, in regions[i], outputLayout, innerBackend);
            return;
        }

        var regArr = regions.ToArray();
        var dstArr = destinations.ToArray();
        Parallel.For(0, regArr.Length, i =>
            Fill(dstArr[i].Span, in regArr[i], outputLayout, innerBackend));
    }

    /// <summary>Fills multiple 3D regions/chunks in a single parallel batch reusing the compiled kernel.</summary>
    public void FillBatch(
        ReadOnlySpan<WorldRegion3D> regions,
        ReadOnlySpan<Memory<float>> destinations,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (regions.Length != destinations.Length)
            throw new ArgumentException("Regions and destinations spans must have equal length.", nameof(destinations));
        if (regions.IsEmpty) return;

        bool useParallel = backend == NoiseBackend2.Parallel
            || (backend == NoiseBackend2.Auto && Environment.ProcessorCount > 1 && regions.Length >= 2);
        NoiseBackend2 innerBackend = useParallel
            ? (backend == NoiseBackend2.Scalar ? NoiseBackend2.Scalar : NoiseBackend2.Simd)
            : backend;

        if (!useParallel)
        {
            for (int i = 0; i < regions.Length; i++)
                Fill(destinations[i].Span, in regions[i], outputLayout, innerBackend);
            return;
        }

        var regArr = regions.ToArray();
        var dstArr = destinations.ToArray();
        Parallel.For(0, regArr.Length, i =>
            Fill(dstArr[i].Span, in regArr[i], outputLayout, innerBackend));
    }

    // -------------------------------------------------------------------------
    // Arbitrary Point Array Fills (2D/3D float, planetary double, general M-ch)
    // -------------------------------------------------------------------------

    /// <summary>Evaluates a batch of arbitrary 2D local float points relative to planetary origin <c>(originX, originY)</c>.</summary>
    public void FillPoints2D(
        ReadOnlySpan<float> xs,
        ReadOnlySpan<float> ys,
        Span<float> destination,
        double originX = 0.0,
        double originY = 0.0,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (InputCount > 2)
            throw new InvalidOperationException($"2D point batch requires a graph with at most 2 inputs (graph requires {InputCount}).");
        int count = xs.Length;
        if (ys.Length < count)
            throw new ArgumentException("ys span is shorter than xs.", nameof(ys));
        int k = _outputs.Length;
        int required = checked(count * k);
        if (destination.Length < required)
            throw new ArgumentException($"Destination span requires at least {required} floats.", nameof(destination));
        if (count == 0) return;

        unsafe
        {
            fixed (float* px = xs)
            fixed (float* py = ys)
            fixed (float* dstBase = destination)
            {
                float** inPtrs = stackalloc float*[2] { px, py };
                if (outputLayout == GraphDataLayout2.Planar)
                {
                    float** outPtrs = stackalloc float*[k];
                    for (int c = 0; c < k; c++)
                        outPtrs[c] = dstBase + (nint)c * count;
                    FillPointsCore(inPtrs, null, 2, outPtrs, null, count, originX, originY, 0.0, backend);
                }
                else
                {
                    FillPointsCore(inPtrs, null, 2, null, dstBase, count, originX, originY, 0.0, backend);
                }
            }
        }
    }

    /// <summary>Evaluates a batch of planetary double-precision 2D points using chunk-anchored pure-FP32 SIMD.</summary>
    public void FillPoints2D(
        ReadOnlySpan<double> xs,
        ReadOnlySpan<double> ys,
        Span<float> destination,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (InputCount > 2)
            throw new InvalidOperationException($"2D point batch requires a graph with at most 2 inputs (graph requires {InputCount}).");
        int count = xs.Length;
        if (ys.Length < count)
            throw new ArgumentException("ys span is shorter than xs.", nameof(ys));
        int k = _outputs.Length;
        int required = checked(count * k);
        if (destination.Length < required)
            throw new ArgumentException($"Destination span requires at least {required} floats.", nameof(destination));
        if (count == 0) return;

        double minX = xs[0], maxX = xs[0], minY = ys[0], maxY = ys[0];
        for (int i = 1; i < count; i++)
        {
            double vx = xs[i], vy = ys[i];
            if (vx < minX) minX = vx; else if (vx > maxX) maxX = vx;
            if (vy < minY) minY = vy; else if (vy > maxY) maxY = vy;
        }

        if ((maxX - minX) <= 65_536.0 && (maxY - minY) <= 65_536.0)
        {
            float[] lx = ArrayPool<float>.Shared.Rent(count);
            float[] ly = ArrayPool<float>.Shared.Rent(count);
            try
            {
                for (int i = 0; i < count; i++)
                {
                    lx[i] = (float)(xs[i] - minX);
                    ly[i] = (float)(ys[i] - minY);
                }
                FillPoints2D(lx.AsSpan(0, count), ly.AsSpan(0, count), destination, minX, minY, outputLayout, backend);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(lx);
                ArrayPool<float>.Shared.Return(ly);
            }
            return;
        }

        // Widely scattered planetary points: evaluate per-point with exact double origins.
        Span<double> ptIn = stackalloc double[2];
        Span<float> ptOut = k <= 16 ? stackalloc float[k] : new float[k];
        for (int i = 0; i < count; i++)
        {
            ptIn[0] = xs[i];
            ptIn[1] = ys[i];
            Evaluate(ptIn, ptOut);
            if (outputLayout == GraphDataLayout2.Planar)
            {
                for (int c = 0; c < k; c++)
                    destination[c * count + i] = ptOut[c];
            }
            else
            {
                for (int c = 0; c < k; c++)
                    destination[i * k + c] = ptOut[c];
            }
        }
    }

    /// <summary>Evaluates a batch of arbitrary 3D local float points relative to planetary origin <c>(originX, originY, originZ)</c>.</summary>
    public void FillPoints3D(
        ReadOnlySpan<float> xs,
        ReadOnlySpan<float> ys,
        ReadOnlySpan<float> zs,
        Span<float> destination,
        double originX = 0.0,
        double originY = 0.0,
        double originZ = 0.0,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (InputCount > 3)
            throw new InvalidOperationException($"3D point batch requires a graph with at most 3 inputs (graph requires {InputCount}).");
        int count = xs.Length;
        if (ys.Length < count)
            throw new ArgumentException("ys span is shorter than xs.", nameof(ys));
        if (zs.Length < count)
            throw new ArgumentException("zs span is shorter than xs.", nameof(zs));
        int k = _outputs.Length;
        int required = checked(count * k);
        if (destination.Length < required)
            throw new ArgumentException($"Destination span requires at least {required} floats.", nameof(destination));
        if (count == 0) return;

        unsafe
        {
            fixed (float* px = xs)
            fixed (float* py = ys)
            fixed (float* pz = zs)
            fixed (float* dstBase = destination)
            {
                float** inPtrs = stackalloc float*[3] { px, py, pz };
                if (outputLayout == GraphDataLayout2.Planar)
                {
                    float** outPtrs = stackalloc float*[k];
                    for (int c = 0; c < k; c++)
                        outPtrs[c] = dstBase + (nint)c * count;
                    FillPointsCore(inPtrs, null, 3, outPtrs, null, count, originX, originY, originZ, backend);
                }
                else
                {
                    FillPointsCore(inPtrs, null, 3, null, dstBase, count, originX, originY, originZ, backend);
                }
            }
        }
    }

    /// <summary>Evaluates a batch of planetary double-precision 3D points using chunk-anchored pure-FP32 SIMD.</summary>
    public void FillPoints3D(
        ReadOnlySpan<double> xs,
        ReadOnlySpan<double> ys,
        ReadOnlySpan<double> zs,
        Span<float> destination,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (InputCount > 3)
            throw new InvalidOperationException($"3D point batch requires a graph with at most 3 inputs (graph requires {InputCount}).");
        int count = xs.Length;
        if (ys.Length < count)
            throw new ArgumentException("ys span is shorter than xs.", nameof(ys));
        if (zs.Length < count)
            throw new ArgumentException("zs span is shorter than xs.", nameof(zs));
        int k = _outputs.Length;
        int required = checked(count * k);
        if (destination.Length < required)
            throw new ArgumentException($"Destination span requires at least {required} floats.", nameof(destination));
        if (count == 0) return;

        double minX = xs[0], maxX = xs[0], minY = ys[0], maxY = ys[0], minZ = zs[0], maxZ = zs[0];
        for (int i = 1; i < count; i++)
        {
            double vx = xs[i], vy = ys[i], vz = zs[i];
            if (vx < minX) minX = vx; else if (vx > maxX) maxX = vx;
            if (vy < minY) minY = vy; else if (vy > maxY) maxY = vy;
            if (vz < minZ) minZ = vz; else if (vz > maxZ) maxZ = vz;
        }

        if ((maxX - minX) <= 65_536.0 && (maxY - minY) <= 65_536.0 && (maxZ - minZ) <= 65_536.0)
        {
            float[] lx = ArrayPool<float>.Shared.Rent(count);
            float[] ly = ArrayPool<float>.Shared.Rent(count);
            float[] lz = ArrayPool<float>.Shared.Rent(count);
            try
            {
                for (int i = 0; i < count; i++)
                {
                    lx[i] = (float)(xs[i] - minX);
                    ly[i] = (float)(ys[i] - minY);
                    lz[i] = (float)(zs[i] - minZ);
                }
                FillPoints3D(lx.AsSpan(0, count), ly.AsSpan(0, count), lz.AsSpan(0, count), destination, minX, minY, minZ, outputLayout, backend);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(lx);
                ArrayPool<float>.Shared.Return(ly);
                ArrayPool<float>.Shared.Return(lz);
            }
            return;
        }

        Span<double> ptIn = stackalloc double[3];
        Span<float> ptOut = k <= 16 ? stackalloc float[k] : new float[k];
        for (int i = 0; i < count; i++)
        {
            ptIn[0] = xs[i];
            ptIn[1] = ys[i];
            ptIn[2] = zs[i];
            Evaluate(ptIn, ptOut);
            if (outputLayout == GraphDataLayout2.Planar)
            {
                for (int c = 0; c < k; c++)
                    destination[c * count + i] = ptOut[c];
            }
            else
            {
                for (int c = 0; c < k; c++)
                    destination[i * k + c] = ptOut[c];
            }
        }
    }

    /// <summary>
    /// Evaluates <paramref name="sampleCount"/> arbitrary multi-channel records from a flat float input buffer into a flat float output buffer,
    /// supporting any combination of planar (SoA) or interleaved (AoS) input and output layouts.
    /// </summary>
    public void FillPoints(
        ReadOnlySpan<float> inputs,
        Span<float> outputs,
        int sampleCount,
        GraphDataLayout2 inputLayout = GraphDataLayout2.Planar,
        GraphDataLayout2 outputLayout = GraphDataLayout2.Planar,
        double originX = 0.0,
        double originY = 0.0,
        double originZ = 0.0,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(sampleCount);
        int inCh = InputCount;
        int outCh = _outputs.Length;
        int reqIn = checked(sampleCount * inCh);
        int reqOut = checked(sampleCount * outCh);
        if (inputs.Length < reqIn)
            throw new ArgumentException($"Input buffer requires at least {reqIn} floats.", nameof(inputs));
        if (outputs.Length < reqOut)
            throw new ArgumentException($"Output buffer requires at least {reqOut} floats.", nameof(outputs));
        if (inputs.Overlaps(outputs))
            throw new ArgumentException("Input and output buffers must not overlap.", nameof(outputs));
        if (sampleCount == 0) return;

        unsafe
        {
            fixed (float* inBase = inputs)
            fixed (float* outBase = outputs)
            {
                float** inPtrs = null;
                if (inputLayout == GraphDataLayout2.Planar)
                {
                    float** tmpIn = stackalloc float*[Math.Max(1, inCh)];
                    for (int c = 0; c < inCh; c++)
                        tmpIn[c] = inBase + (nint)c * sampleCount;
                    inPtrs = tmpIn;
                }

                float** outPtrs = null;
                if (outputLayout == GraphDataLayout2.Planar)
                {
                    float** tmpOut = stackalloc float*[outCh];
                    for (int c = 0; c < outCh; c++)
                        tmpOut[c] = outBase + (nint)c * sampleCount;
                    outPtrs = tmpOut;
                }

                FillPointsCore(
                    inPtrs, inputLayout == GraphDataLayout2.Interleaved ? inBase : null, inCh,
                    outPtrs, outputLayout == GraphDataLayout2.Interleaved ? outBase : null,
                    sampleCount, originX, originY, originZ, backend);
            }
        }
    }

    /// <summary>Evaluates <paramref name="sampleCount"/> records from separate per-channel input buffers into separate per-output buffers.</summary>
    public void FillPointsPlanar(
        ReadOnlySpan<ReadOnlyMemory<float>> inputs,
        ReadOnlySpan<Memory<float>> outputs,
        int sampleCount,
        double originX = 0.0,
        double originY = 0.0,
        double originZ = 0.0,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(sampleCount);
        int inCh = InputCount;
        int outCh = _outputs.Length;
        if (inputs.Length < inCh)
            throw new ArgumentException($"Expected at least {inCh} input buffers.", nameof(inputs));
        if (outputs.Length < outCh)
            throw new ArgumentException($"Expected at least {outCh} output buffers.", nameof(outputs));
        for (int c = 0; c < inCh; c++)
            if (inputs[c].Length < sampleCount)
                throw new ArgumentException($"Input buffer {c} requires at least {sampleCount} floats.", nameof(inputs));
        for (int c = 0; c < outCh; c++)
            if (outputs[c].Length < sampleCount)
                throw new ArgumentException($"Output buffer {c} requires at least {sampleCount} floats.", nameof(outputs));
        if (sampleCount == 0) return;

        var inHandles = new MemoryHandle[inCh];
        var outHandles = new MemoryHandle[outCh];
        try
        {
            unsafe
            {
                float** inPtrs = stackalloc float*[Math.Max(1, inCh)];
                for (int c = 0; c < inCh; c++)
                {
                    inHandles[c] = inputs[c].Pin();
                    inPtrs[c] = (float*)inHandles[c].Pointer;
                }
                float** outPtrs = stackalloc float*[outCh];
                for (int c = 0; c < outCh; c++)
                {
                    outHandles[c] = outputs[c].Pin();
                    outPtrs[c] = (float*)outHandles[c].Pointer;
                }
                FillPointsCore(inPtrs, null, inCh, outPtrs, null, sampleCount, originX, originY, originZ, backend);
            }
        }
        finally
        {
            for (int c = 0; c < inCh; c++) inHandles[c].Dispose();
            for (int c = 0; c < outCh; c++) outHandles[c].Dispose();
        }
    }

    // -------------------------------------------------------------------------
    // Core Grid & Point Execution Engines
    // -------------------------------------------------------------------------

    /// <summary>Largest octave count whose origins are held on the stack (32 bytes each).</summary>
    private const int StackOctaveLimit = 64;

    private unsafe void Fill2DCore(float** planePtrs, float* interleavedBase, in WorldRegion2D region, NoiseBackend2 backend)
    {
        int w = region.Width, h = region.Height;
        float step = region.Step;
        float oxF = (float)region.OriginX, oyF = (float)region.OriginY;
        bool useParallel = backend == NoiseBackend2.Parallel
            || (backend == NoiseBackend2.Auto && region.SampleCount >= ParallelThreshold && Environment.ProcessorCount > 1 && h >= 4);
        bool useSimd = backend != NoiseBackend2.Scalar && Vector.IsHardwareAccelerated;

        int octLen = _octaves.Length;
        // Why: callers fill short runs at a high rate, so origins stay on the stack and only the Parallel methods capture.
        Span<OctaveOrigin> origins = octLen <= StackOctaveLimit ? stackalloc OctaveOrigin[octLen] : new OctaveOrigin[octLen];
        FillOctaveOrigins(region.OriginX, region.OriginY, 0.0, origins);

        int k = _outputs.Length;
        fixed (OctaveOrigin* pOrigins = origins)
        {
            OctaveOrigin* origPtr = pOrigins;
            if (useParallel)
            {
                Fill2DParallel(origPtr, planePtrs, interleavedBase, oxF, oyF, w, h, step, useSimd);
                return;
            }

            float** seqPlanesBuf = stackalloc float*[k];
            float** seqPlanes = planePtrs != null ? seqPlanesBuf : null;
            for (int y = 0; y < h; y++)
            {
                nint rowElemOff = (nint)y * w;
                if (seqPlanes != null)
                {
                    for (int c = 0; c < k; c++) seqPlanes[c] = planePtrs[c] + rowElemOff;
                }
                float* rowInter = interleavedBase != null ? interleavedBase + rowElemOff * k : null;
                FillGridRow(origPtr, oxF, oyF, 0f, y * step, 0f, w, step, null, seqPlanes, rowInter, useSimd);
            }
        }
    }

    private unsafe void Fill2DParallel(
        OctaveOrigin* origPtr, float** planePtrs, float* interleavedBase,
        float oxF, float oyF, int w, int h, float step, bool useSimd)
    {
        int k = _outputs.Length;
        nint planePtrInt = (nint)planePtrs;
        nint interPtrInt = (nint)interleavedBase;
        nint origPtrInt = (nint)origPtr;
        int shards = Math.Min(h, Environment.ProcessorCount);
        Parallel.For(0, shards, s =>
        {
            int y0 = (s * h) / shards;
            int y1 = ((s + 1) * h) / shards;
            float** rowPlanesBuf = stackalloc float*[k];
            float** rowPlanes = planePtrInt != 0 ? rowPlanesBuf : null;
            for (int y = y0; y < y1; y++)
            {
                nint rowElemOff = (nint)y * w;
                if (rowPlanes != null)
                {
                    float** srcPlanes = (float**)planePtrInt;
                    for (int c = 0; c < k; c++) rowPlanes[c] = srcPlanes[c] + rowElemOff;
                }
                float* rowInter = interPtrInt != 0 ? ((float*)interPtrInt) + rowElemOff * k : null;
                FillGridRow((OctaveOrigin*)origPtrInt, oxF, oyF, 0f, y * step, 0f, w, step, null, rowPlanes, rowInter, useSimd);
            }
        });
    }

    private unsafe void Fill3DCore(float** planePtrs, float* interleavedBase, in WorldRegion3D region, NoiseBackend2 backend)
    {
        int w = region.Width, h = region.Height, d = region.Depth;
        float step = region.Step;
        float oxF = (float)region.OriginX, oyF = (float)region.OriginY, ozF = (float)region.OriginZ;
        int totalRows = h * d;
        bool useParallel = backend == NoiseBackend2.Parallel
            || (backend == NoiseBackend2.Auto && region.SampleCount >= ParallelThreshold && Environment.ProcessorCount > 1 && totalRows >= 4);
        bool useSimd = backend != NoiseBackend2.Scalar && Vector.IsHardwareAccelerated;
        int k = _outputs.Length;

        // Automatic 2D-in-3D column hoisting: evaluate Y-invariant 2D layers ONCE per Z-slice into L1 cache!
        if (_hoistPlan is { } plan && h >= 4)
        {
            Fill3DHoisted(plan, planePtrs, interleavedBase, in region, useParallel, useSimd);
            return;
        }

        // Standard 3D fill (no hoistable 2D subgraphs, or h < 4):
        int octLen = _octaves.Length;
        Span<OctaveOrigin> origins = octLen <= StackOctaveLimit ? stackalloc OctaveOrigin[octLen] : new OctaveOrigin[octLen];
        FillOctaveOrigins(region.OriginX, region.OriginY, region.OriginZ, origins);

        fixed (OctaveOrigin* pOrigins = origins)
        {
            OctaveOrigin* origPtr = pOrigins;
            if (useParallel)
            {
                Fill3DParallel(origPtr, planePtrs, interleavedBase, oxF, oyF, ozF, w, h, totalRows, step, useSimd);
                return;
            }

            float** seqPlanesBuf = stackalloc float*[k];
            float** seqPlanes = planePtrs != null ? seqPlanesBuf : null;
            for (int z = 0; z < d; z++)
            {
                float lz = z * step;
                for (int y = 0; y < h; y++)
                {
                    nint rowElemOff = ((nint)z * h + y) * w;
                    if (seqPlanes != null)
                    {
                        for (int c = 0; c < k; c++) seqPlanes[c] = planePtrs[c] + rowElemOff;
                    }
                    float* rowInter = interleavedBase != null ? interleavedBase + rowElemOff * k : null;
                    FillGridRow(origPtr, oxF, oyF, ozF, y * step, lz, w, step, null, seqPlanes, rowInter, useSimd);
                }
            }
        }
    }

    private unsafe void Fill3DHoisted(
        ColumnHoistPlan plan, float** planePtrs, float* interleavedBase,
        in WorldRegion3D region, bool useParallel, bool useSimd)
    {
        int w = region.Width, h = region.Height, d = region.Depth;
        float step = region.Step;
        float oxF = (float)region.OriginX, oyF = (float)region.OriginY, ozF = (float)region.OriginZ;
        int k = _outputs.Length;
        var colOrigs = plan.ColumnGraph._octaves.Length > 0 ? new OctaveOrigin[plan.ColumnGraph._octaves.Length] : Array.Empty<OctaveOrigin>();
        var voxOrigs = plan.VoxelGraph._octaves.Length > 0 ? new OctaveOrigin[plan.VoxelGraph._octaves.Length] : Array.Empty<OctaveOrigin>();
        plan.ColumnGraph.FillOctaveOrigins(region.OriginX, region.OriginY, region.OriginZ, colOrigs);
        plan.VoxelGraph.FillOctaveOrigins(region.OriginX, region.OriginY, region.OriginZ, voxOrigs);
        int fCount = plan.FrontierCount;

        fixed (OctaveOrigin* pColOrig = colOrigs)
        fixed (OctaveOrigin* pVoxOrig = voxOrigs)
        {
            nint colOrigInt = (nint)pColOrig;
            nint voxOrigInt = (nint)pVoxOrig;
            nint planePtrInt = (nint)planePtrs;
            nint interPtrInt = (nint)interleavedBase;

            void ProcessZRange(int z0, int z1)
            {
                float[] hoistBuf = ArrayPool<float>.Shared.Rent(fCount * w);
                try
                {
                    fixed (float* hoistBase = hoistBuf)
                    {
                        float** hoistPtrs = stackalloc float*[fCount];
                        for (int f = 0; f < fCount; f++)
                            hoistPtrs[f] = hoistBase + (nint)f * w;

                        float** rowPlanesBuf = stackalloc float*[k];
                float** rowPlanes = planePtrInt != 0 ? rowPlanesBuf : null;
                        float** srcPlanes = (float**)planePtrInt;
                        float* srcInter = (float*)interPtrInt;

                        for (int z = z0; z < z1; z++)
                        {
                            float lz = z * step;
                            // 1. Evaluate 2D Y-invariant frontier ONCE for this Z slice:
                            plan.ColumnGraph.FillGridRow(
                                (OctaveOrigin*)colOrigInt, oxF, oyF, ozF, 0f, lz, w, step,
                                null, hoistPtrs, null, useSimd);

                            // 2. Reuse L1-hot hoisted row across all Y = 0..h-1:
                            for (int y = 0; y < h; y++)
                            {
                                nint rowElemOff = ((nint)z * h + y) * w;
                                if (rowPlanes != null)
                                {
                                    for (int c = 0; c < k; c++) rowPlanes[c] = srcPlanes[c] + rowElemOff;
                                }
                                float* rowInter = srcInter != null ? srcInter + rowElemOff * k : null;
                                plan.VoxelGraph.FillGridRow(
                                    (OctaveOrigin*)voxOrigInt, oxF, oyF, ozF, y * step, lz, w, step,
                                    hoistPtrs, rowPlanes, rowInter, useSimd);
                            }
                        }
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(hoistBuf);
                }
            }

            if (useParallel && d >= 2)
            {
                int shards = Math.Min(d, Environment.ProcessorCount);
                Parallel.For(0, shards, s =>
                {
                    int z0 = (s * d) / shards;
                    int z1 = ((s + 1) * d) / shards;
                    if (z1 > z0) ProcessZRange(z0, z1);
                });
            }
            else
            {
                ProcessZRange(0, d);
            }
        }
    }

    private unsafe void Fill3DParallel(
        OctaveOrigin* origPtr, float** planePtrs, float* interleavedBase,
        float oxF, float oyF, float ozF, int w, int h, int totalRows, float step, bool useSimd)
    {
        int k = _outputs.Length;
        nint planePtrInt = (nint)planePtrs;
        nint interPtrInt = (nint)interleavedBase;
        nint origPtrInt = (nint)origPtr;
        int shards = Math.Min(totalRows, Environment.ProcessorCount);
        Parallel.For(0, shards, s =>
        {
            int r0 = (s * totalRows) / shards;
            int r1 = ((s + 1) * totalRows) / shards;
            float** rowPlanesBuf = stackalloc float*[k];
            float** rowPlanes = planePtrInt != 0 ? rowPlanesBuf : null;
            float** srcPlanes = (float**)planePtrInt;
            float* srcInter = (float*)interPtrInt;
            for (int rowIdx = r0; rowIdx < r1; rowIdx++)
            {
                int z = rowIdx / h;
                int y = rowIdx - z * h;
                nint rowElemOff = (nint)rowIdx * w;
                if (rowPlanes != null)
                {
                    for (int c = 0; c < k; c++) rowPlanes[c] = srcPlanes[c] + rowElemOff;
                }
                float* rowInter = srcInter != null ? srcInter + rowElemOff * k : null;
                FillGridRow((OctaveOrigin*)origPtrInt, oxF, oyF, ozF, y * step, z * step, w, step, null, rowPlanes, rowInter, useSimd);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void FillGridRow(
        OctaveOrigin* origins,
        float oxF, float oyF, float ozF,
        float ly, float lz,
        int width, float step,
        float** extraInPtrs,
        float** planarOutPtrs,
        float* interleavedOut,
        bool useSimd)
    {
        int x = 0;
        int k = _outputs.Length;

        if (useSimd && _gridRowKernel is { } compiled && width >= 8)
        {
            int vecs = width >> 3;
            compiled(origins, oxF, oyF, ozF, 0f, step, ly, lz, extraInPtrs, planarOutPtrs, interleavedOut, vecs);
            x = vecs << 3;
        }
        else if (useSimd && Avx2Kernels2.IsSupported && width >= 8)
        {
            int vecs = width >> 3;
            int inCnt = Math.Max(3, InputCount);
            Span<Vector256<float>> aIn = inCnt <= 20 ? stackalloc Vector256<float>[inCnt] : new Vector256<float>[inCnt];
            Span<Vector256<float>> aRegs = _nodes.Length <= 64 ? stackalloc Vector256<float>[_nodes.Length] : new Vector256<float>[_nodes.Length];
            aIn[1] = Vector256.Create(ly);
            aIn[2] = Vector256.Create(lz);
            Vector256<float> vLx = Avx2Kernels2.Ramp(0f, step);
            Vector256<float> vStep8 = Vector256.Create(8f * step);
            var origSpan = new ReadOnlySpan<OctaveOrigin>(origins, _octaves.Length);
            float* laneTmp = stackalloc float[8];

            for (int v = 0; v < vecs; v++)
            {
                int baseX = v << 3;
                aIn[0] = vLx;
                if (extraInPtrs != null)
                {
                    for (int ch = 3; ch < InputCount; ch++)
                        aIn[ch] = Avx.LoadVector256(extraInPtrs[ch - 3] + baseX);
                }
                EvaluateAvx2Core(origSpan, oxF, oyF, ozF, aIn, aRegs);
                if (planarOutPtrs != null)
                {
                    for (int c = 0; c < k; c++)
                        Avx.Store(planarOutPtrs[c] + baseX, aRegs[_outputs[c]]);
                }
                else
                {
                    for (int c = 0; c < k; c++)
                    {
                        Avx.Store(laneTmp, aRegs[_outputs[c]]);
                        for (int l = 0; l < 8; l++)
                            interleavedOut[(baseX + l) * k + c] = laneTmp[l];
                    }
                }
                vLx = Avx.Add(vLx, vStep8);
            }
            x = vecs << 3;
        }
        else if (useSimd && Vector.IsHardwareAccelerated && width >= VectorOps2.Count)
        {
            int lanes = VectorOps2.Count;
            int inCnt = Math.Max(3, InputCount);
            Span<Vector<float>> vIn = stackalloc Vector<float>[inCnt];
            Vector<float>[] vRegs = new Vector<float>[_nodes.Length];
            vIn[1] = VectorOps2.F(ly);
            vIn[2] = VectorOps2.F(lz);
            Vector<float> vLx = VectorOps2.Ramp(0f, step);
            Vector<float> vStepL = VectorOps2.F(lanes * step);
            var origSpan = new ReadOnlySpan<OctaveOrigin>(origins, _octaves.Length);
            Span<float> laneTmp = stackalloc float[lanes];

            for (; x + lanes <= width; x += lanes)
            {
                vIn[0] = vLx;
                if (extraInPtrs != null)
                {
                    for (int ch = 3; ch < InputCount; ch++)
                        vIn[ch] = new Vector<float>(new ReadOnlySpan<float>(extraInPtrs[ch - 3] + x, lanes));
                }
                EvaluateGenericCore<VectorOps2, Vector<float>, Vector<int>>(origSpan, oxF, oyF, ozF, vIn, vRegs);
                for (int c = 0; c < k; c++)
                {
                    vRegs[_outputs[c]].CopyTo(laneTmp);
                    if (planarOutPtrs != null)
                    {
                        for (int l = 0; l < lanes; l++)
                            planarOutPtrs[c][x + l] = laneTmp[l];
                    }
                    else
                    {
                        for (int l = 0; l < lanes; l++)
                            interleavedOut[(x + l) * k + c] = laneTmp[l];
                    }
                }
                vLx += vStepL;
            }
        }

        if (x < width)
        {
            int inCnt = Math.Max(3, InputCount);
            Span<float> sIn = inCnt <= 20 ? stackalloc float[inCnt] : new float[inCnt];
            Span<float> sRegs = _nodes.Length <= 128 ? stackalloc float[_nodes.Length] : new float[_nodes.Length];
            sIn[1] = ly;
            sIn[2] = lz;
            var origSpan = new ReadOnlySpan<OctaveOrigin>(origins, _octaves.Length);

            for (; x < width; x++)
            {
                sIn[0] = x * step;
                if (extraInPtrs != null)
                {
                    for (int ch = 3; ch < InputCount; ch++)
                        sIn[ch] = extraInPtrs[ch - 3][x];
                }
                EvaluateGenericCore<ScalarOps2, float, int>(origSpan, oxF, oyF, ozF, sIn, sRegs);
                if (planarOutPtrs != null)
                {
                    for (int c = 0; c < k; c++)
                        planarOutPtrs[c][x] = sRegs[_outputs[c]];
                }
                else
                {
                    for (int c = 0; c < k; c++)
                        interleavedOut[x * k + c] = sRegs[_outputs[c]];
                }
            }
        }
    }

    private unsafe void FillPointsCore(
        float** planarInPtrs, float* interleavedIn, int providedInCh,
        float** planarOutPtrs, float* interleavedOut,
        int sampleCount,
        double originX, double originY, double originZ,
        NoiseBackend2 backend)
    {
        float oxF = (float)originX, oyF = (float)originY, ozF = (float)originZ;
        bool useParallel = backend == NoiseBackend2.Parallel
            || (backend == NoiseBackend2.Auto && sampleCount >= ParallelThreshold && Environment.ProcessorCount > 1);
        bool useSimd = backend != NoiseBackend2.Scalar && Vector.IsHardwareAccelerated;
        int k = _outputs.Length;

        int octLen = _octaves.Length;
        Span<OctaveOrigin> origins = octLen <= StackOctaveLimit ? stackalloc OctaveOrigin[octLen] : new OctaveOrigin[octLen];
        FillOctaveOrigins(originX, originY, originZ, origins);

        fixed (OctaveOrigin* pOrigins = origins)
        {
            if (useParallel)
            {
                int lanes = useSimd ? (Avx2Kernels2.IsSupported ? 8 : VectorOps2.Count) : 1;
                int groups = Math.Max(1, sampleCount / lanes);
                int shards = Math.Min(groups, Environment.ProcessorCount);
                if (shards >= 2)
                {
                    FillPointsParallel(
                        pOrigins, oxF, oyF, ozF,
                        planarInPtrs, interleavedIn, providedInCh,
                        planarOutPtrs, interleavedOut, sampleCount, lanes, groups, shards, useSimd);
                    return;
                }
            }

            FillPointsSlice(
                pOrigins, oxF, oyF, ozF,
                planarInPtrs, interleavedIn, providedInCh,
                planarOutPtrs, interleavedOut, sampleCount, useSimd);
        }
    }

    private unsafe void FillPointsParallel(
        OctaveOrigin* pOrigins, float oxF, float oyF, float ozF,
        float** planarInPtrs, float* interleavedIn, int providedInCh,
        float** planarOutPtrs, float* interleavedOut,
        int sampleCount, int lanes, int groups, int shards, bool useSimd)
    {
        int k = _outputs.Length;
        nint origInt = (nint)pOrigins;
        nint pInInt = (nint)planarInPtrs;
        nint iInInt = (nint)interleavedIn;
        nint pOutInt = (nint)planarOutPtrs;
        nint iOutInt = (nint)interleavedOut;

        Parallel.For(0, shards, s =>
        {
            int g0 = (s * groups) / shards;
            int g1 = ((s + 1) * groups) / shards;
            int start = g0 * lanes;
            int end = s == shards - 1 ? sampleCount : g1 * lanes;
            int len = end - start;
            if (len <= 0) return;

            float** subInBuf = stackalloc float*[Math.Max(1, providedInCh)];
            float** subIn = pInInt != 0 ? subInBuf : null;
            if (subIn != null)
            {
                float** srcIn = (float**)pInInt;
                for (int c = 0; c < providedInCh; c++) subIn[c] = srcIn[c] + start;
            }
            float* subInterIn = iInInt != 0 ? ((float*)iInInt) + (nint)start * providedInCh : null;

            float** subOutBuf = stackalloc float*[k];
            float** subOut = pOutInt != 0 ? subOutBuf : null;
            if (subOut != null)
            {
                float** srcOut = (float**)pOutInt;
                for (int c = 0; c < k; c++) subOut[c] = srcOut[c] + start;
            }
            float* subInterOut = iOutInt != 0 ? ((float*)iOutInt) + (nint)start * k : null;

            FillPointsSlice(
                (OctaveOrigin*)origInt, oxF, oyF, ozF,
                subIn, subInterIn, providedInCh,
                subOut, subInterOut, len, useSimd);
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void FillPointsSlice(
        OctaveOrigin* origins,
        float oxF, float oyF, float ozF,
        float** planarInPtrs, float* interleavedIn, int providedInCh,
        float** planarOutPtrs, float* interleavedOut,
        int count,
        bool useSimd)
    {
        int i = 0;
        int k = _outputs.Length;
        int inCh = InputCount;

        if (useSimd && _pointsKernel is { } compiled && count >= 8)
        {
            int vecs = count >> 3;
            compiled(origins, oxF, oyF, ozF, planarInPtrs, interleavedIn, planarOutPtrs, interleavedOut, vecs);
            i = vecs << 3;
        }
        else if (useSimd && Avx2Kernels2.IsSupported && count >= 8)
        {
            int vecs = count >> 3;
            int inArrLen = Math.Max(3, inCh);
            Span<Vector256<float>> aIn = inArrLen <= 20 ? stackalloc Vector256<float>[inArrLen] : new Vector256<float>[inArrLen];
            Span<Vector256<float>> aRegs = _nodes.Length <= 64 ? stackalloc Vector256<float>[_nodes.Length] : new Vector256<float>[_nodes.Length];
            var origSpan = new ReadOnlySpan<OctaveOrigin>(origins, _octaves.Length);
            float* laneTmp = stackalloc float[8];

            for (int v = 0; v < vecs; v++)
            {
                int baseI = v << 3;
                for (int ch = 0; ch < inCh; ch++)
                {
                    if (planarInPtrs != null)
                    {
                        aIn[ch] = Avx.LoadVector256(planarInPtrs[ch] + baseI);
                    }
                    else
                    {
                        for (int l = 0; l < 8; l++)
                            laneTmp[l] = interleavedIn[(baseI + l) * providedInCh + ch];
                        aIn[ch] = Avx.LoadVector256(laneTmp);
                    }
                }
                EvaluateAvx2Core(origSpan, oxF, oyF, ozF, aIn, aRegs);
                if (planarOutPtrs != null)
                {
                    for (int c = 0; c < k; c++)
                        Avx.Store(planarOutPtrs[c] + baseI, aRegs[_outputs[c]]);
                }
                else
                {
                    for (int c = 0; c < k; c++)
                    {
                        Avx.Store(laneTmp, aRegs[_outputs[c]]);
                        for (int l = 0; l < 8; l++)
                            interleavedOut[(baseI + l) * k + c] = laneTmp[l];
                    }
                }
            }
            i = vecs << 3;
        }
        else if (useSimd && Vector.IsHardwareAccelerated && count >= VectorOps2.Count)
        {
            int lanes = VectorOps2.Count;
            int inArrLen = Math.Max(3, inCh);
            Span<Vector<float>> vIn = stackalloc Vector<float>[inArrLen];
            Vector<float>[] vRegs = new Vector<float>[_nodes.Length];
            var origSpan = new ReadOnlySpan<OctaveOrigin>(origins, _octaves.Length);
            Span<float> laneTmp = stackalloc float[lanes];

            for (; i + lanes <= count; i += lanes)
            {
                for (int ch = 0; ch < inCh; ch++)
                {
                    if (planarInPtrs != null)
                    {
                        vIn[ch] = new Vector<float>(new ReadOnlySpan<float>(planarInPtrs[ch] + i, lanes));
                    }
                    else
                    {
                        for (int l = 0; l < lanes; l++)
                            laneTmp[l] = interleavedIn[(i + l) * providedInCh + ch];
                        vIn[ch] = new Vector<float>(laneTmp);
                    }
                }
                EvaluateGenericCore<VectorOps2, Vector<float>, Vector<int>>(origSpan, oxF, oyF, ozF, vIn, vRegs);
                for (int c = 0; c < k; c++)
                {
                    vRegs[_outputs[c]].CopyTo(laneTmp);
                    if (planarOutPtrs != null)
                    {
                        for (int l = 0; l < lanes; l++)
                            planarOutPtrs[c][i + l] = laneTmp[l];
                    }
                    else
                    {
                        for (int l = 0; l < lanes; l++)
                            interleavedOut[(i + l) * k + c] = laneTmp[l];
                    }
                }
            }
        }

        if (i < count)
        {
            int inArrLen = Math.Max(3, inCh);
            Span<float> sIn = inArrLen <= 20 ? stackalloc float[inArrLen] : new float[inArrLen];
            Span<float> sRegs = _nodes.Length <= 128 ? stackalloc float[_nodes.Length] : new float[_nodes.Length];
            var origSpan = new ReadOnlySpan<OctaveOrigin>(origins, _octaves.Length);

            for (; i < count; i++)
            {
                for (int ch = 0; ch < inCh; ch++)
                    sIn[ch] = planarInPtrs != null ? planarInPtrs[ch][i] : interleavedIn[i * providedInCh + ch];
                EvaluateGenericCore<ScalarOps2, float, int>(origSpan, oxF, oyF, ozF, sIn, sRegs);
                if (planarOutPtrs != null)
                {
                    for (int c = 0; c < k; c++)
                        planarOutPtrs[c][i] = sRegs[_outputs[c]];
                }
                else
                {
                    for (int c = 0; c < k; c++)
                        interleavedOut[i * k + c] = sRegs[_outputs[c]];
                }
            }
        }
    }
}
