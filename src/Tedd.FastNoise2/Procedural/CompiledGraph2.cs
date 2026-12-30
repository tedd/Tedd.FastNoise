using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.FastNoise2.Internal;

namespace Tedd.FastNoise2.Procedural;

/// <summary>
/// Immutable compiled procedural DAG supporting startup-compiled pure-<c>float32</c> AVX2+FMA batched execution,
/// folded affine coordinate matrices and octave amplitudes, automatic 2D-in-3D column hoisting,
/// spatial <see cref="FloatInterval"/> range-bound propagation for top-down tree pruning, and GPU GLSL compilation.
/// </summary>
public sealed partial class CompiledGraph2
{
    internal const byte DepX = 1;
    internal const byte DepY = 2;
    internal const byte DepZ = 4;
    internal const byte DepOther = 8;

    internal readonly struct FlatInst
    {
        public readonly GraphOp2 Op;
        public readonly NoiseType2 NoiseType;
        public readonly FractalType2 FractalType;
        public readonly bool IsAffineFolded;
        public readonly short A;
        public readonly short B;
        public readonly short C;
        public readonly short InputIndex;
        public readonly int FirstOctave;
        public readonly int OctaveCount;
        public readonly float Constant;
        public readonly float ErosionStrength;
        public readonly ulong SkipWhenAllZero;
        public readonly ulong SkipWhenAllNonZero;

        public FlatInst(GraphNode2 n, int firstOctave, int octaveCount, ulong skipZero, ulong skipNonZero)
        {
            Op = n.Op;
            A = (short)n.A;
            B = (short)n.B;
            C = (short)n.C;
            InputIndex = (short)n.InputIndex;
            FirstOctave = firstOctave;
            OctaveCount = octaveCount;
            Constant = n.Constant;
            SkipWhenAllZero = skipZero;
            SkipWhenAllNonZero = skipNonZero;
            if (n.Noise is { } s)
            {
                NoiseType = s.NoiseType;
                FractalType = s.FractalType;
                ErosionStrength = s.ErosionStrength;
                IsAffineFolded = s.AffineTransform.HasValue;
            }
            else
            {
                NoiseType = default;
                FractalType = default;
                ErosionStrength = 0f;
                IsAffineFolded = false;
            }
        }
    }

    private readonly GraphNode2[] _nodes;
    private readonly FlatInst[] _flat;
    private readonly int[] _outputs;
    private readonly GraphOctaveTemplate[] _octaves;
    private readonly byte[] _nodeDeps;

    internal CompiledGraph2(GraphNode2[] nodes, int[] outputs, int inputCount, bool buildHoistPlan = true)
    {
        _nodes = nodes;
        _outputs = outputs;
        InputCount = inputCount;

        var octList = new List<GraphOctaveTemplate>();
        var firstOct = new int[nodes.Length];
        var octCount = new int[nodes.Length];

        for (int i = 0; i < nodes.Length; i++)
        {
            var n = nodes[i];
            if (n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D && n.Noise is { } spec)
            {
                firstOct[i] = octList.Count;
                var built = GraphOctaveTemplate.BuildForNode(i, n.Op == GraphOp2.Noise3D, in spec);
                octCount[i] = built.Length;
                octList.AddRange(built);
            }
        }

        _octaves = octList.ToArray();
        _flat = BuildFlatInstructions(nodes, outputs, firstOct, octCount);
        _nodeDeps = ComputeNodeDependencies(nodes);

        InitializeCompiledKernelsAndHoistPlan(buildHoistPlan);
    }

    partial void InitializeCompiledKernelsAndHoistPlan(bool buildHoistPlan);

    private static byte[] ComputeNodeDependencies(GraphNode2[] nodes)
    {
        var deps = new byte[nodes.Length];
        for (int i = 0; i < nodes.Length; i++)
        {
            var n = nodes[i];
            byte d = 0;
            switch (n.Op)
            {
                case GraphOp2.Constant:
                    break;
                case GraphOp2.Input:
                    d = n.InputIndex < 3 ? (byte)(1 << n.InputIndex) : DepOther;
                    break;
                case GraphOp2.Noise2D:
                case GraphOp2.Noise3D:
                    if (n.Noise is { AffineTransform: { } tf })
                    {
                        d = tf.AxisMask;
                    }
                    else
                    {
                        if (n.A >= 0) d |= deps[n.A];
                        if (n.B >= 0) d |= deps[n.B];
                        if (n.C >= 0) d |= deps[n.C];
                    }
                    break;
                default:
                    if (n.A >= 0) d |= deps[n.A];
                    if (n.B >= 0) d |= deps[n.B];
                    if (n.C >= 0) d |= deps[n.C];
                    break;
            }
            deps[i] = d;
        }
        return deps;
    }

    private static FlatInst[] BuildFlatInstructions(
        GraphNode2[] nodes, int[] outputs, int[] firstOct, int[] octCount)
    {
        int len = nodes.Length;
        var skipZero = new ulong[len];
        var skipNonZero = new ulong[len];

        if (len <= 64)
        {
            var isGuard = new bool[len];
            for (int i = 0; i < len; i++)
            {
                var n = nodes[i];
                if (n.Op is GraphOp2.Select or GraphOp2.And or GraphOp2.Or && n.A >= 0)
                    isGuard[n.A] = true;
            }

            ulong allNodesMask = len == 64 ? ulong.MaxValue : ((1UL << len) - 1UL);
            for (int g = 0; g < len; g++)
            {
                if (!isGuard[g]) continue;
                ulong higherMask = g == 63 ? 0UL : (allNodesMask & ~((1UL << (g + 1)) - 1UL));
                skipZero[g] = higherMask & ~ComputeLiveMask(nodes, outputs, g, guardIsNonZero: false);
                skipNonZero[g] = higherMask & ~ComputeLiveMask(nodes, outputs, g, guardIsNonZero: true);
            }
        }

        var flat = new FlatInst[len];
        for (int i = 0; i < len; i++)
            flat[i] = new FlatInst(nodes[i], firstOct[i], octCount[i], skipZero[i], skipNonZero[i]);
        return flat;
    }

    private static ulong ComputeLiveMask(GraphNode2[] nodes, int[] outputs, int guardId, bool guardIsNonZero)
    {
        ulong live = 0UL;
        void Mark(int u)
        {
            ulong bit = 1UL << u;
            if ((live & bit) != 0) return;
            live |= bit;
            var n = nodes[u];
            if (n.Op == GraphOp2.Select && n.A == guardId)
            {
                Mark(n.A);
                Mark(guardIsNonZero ? n.B : n.C);
                return;
            }
            if (n.Op == GraphOp2.And && n.A == guardId && !guardIsNonZero)
            {
                Mark(n.A);
                return;
            }
            if (n.Op == GraphOp2.Or && n.A == guardId && guardIsNonZero)
            {
                Mark(n.A);
                return;
            }
            if (n.A >= 0) Mark(n.A);
            if (n.B >= 0) Mark(n.B);
            if (n.C >= 0) Mark(n.C);
        }

        for (int o = 0; o < outputs.Length; o++)
            Mark(outputs[o]);
        return live;
    }

    /// <summary>Ordered DAG nodes in topological execution order.</summary>
    public IReadOnlyList<GraphNode2> Nodes => _nodes;

    /// <summary>Node indices producing each graph output.</summary>
    public IReadOnlyList<int> Outputs => _outputs;

    /// <summary>Number of input channels required by this graph.</summary>
    public int InputCount { get; }

    /// <summary>Number of outputs produced by this graph.</summary>
    public int OutputCount => _outputs.Length;

    /// <summary>Total prebaked noise octave slots across all noise nodes in this compiled graph.</summary>
    public int TotalOctaveCount => _octaves.Length;

    /// <summary>Sample count threshold from which <see cref="NoiseBackend2.Auto"/> dispatches fills across CPU threads.</summary>
    public int ParallelThreshold { get; init; } = 16_384;

    internal ReadOnlySpan<GraphOctaveTemplate> OctaveTemplates => _octaves;
    internal ReadOnlySpan<FlatInst> FlatInstructions => _flat;
    internal ReadOnlySpan<byte> NodeDependencies => _nodeDeps;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void FillOctaveOrigins(double ox, double oy, double oz, Span<OctaveOrigin> dst)
    {
        var templates = _octaves;
        for (int i = 0; i < templates.Length; i++)
            templates[i].FillOrigin(ox, oy, oz, out dst[i]);
    }

    /// <summary>
    /// Prepares chunk-relative <c>float32</c> octave origins anchored at <c>(worldOriginX, worldOriginY, worldOriginZ)</c>
    /// so subsequent SIMD and scalar evaluations inside that chunk run in pure <c>float32</c> without <c>double</c> overhead.
    /// </summary>
    internal ChunkGraphContext CreateChunkContext(double worldOriginX, double worldOriginY, double worldOriginZ) =>
        new(this, worldOriginX, worldOriginY, worldOriginZ);

    /// <summary>Evaluates the graph at a single point in world coordinates with zero heap allocations for typical graphs.</summary>
    public void Evaluate(ReadOnlySpan<double> inputs, Span<float> outputs)
    {
        if (inputs.Length < InputCount)
            throw new ArgumentException($"Expected at least {InputCount} inputs.", nameof(inputs));
        if (outputs.Length < _outputs.Length)
            throw new ArgumentException($"Expected at least {_outputs.Length} outputs.", nameof(outputs));

        double ox = inputs.Length > 0 ? inputs[0] : 0.0;
        double oy = inputs.Length > 1 ? inputs[1] : 0.0;
        double oz = inputs.Length > 2 ? inputs[2] : 0.0;

        Span<OctaveOrigin> origins = _octaves.Length <= 64
            ? stackalloc OctaveOrigin[Math.Max(1, _octaves.Length)]
            : new OctaveOrigin[_octaves.Length];
        FillOctaveOrigins(ox, oy, oz, origins);

        Span<float> localIn = InputCount <= 16
            ? stackalloc float[Math.Max(3, InputCount)]
            : new float[Math.Max(3, InputCount)];
        localIn[0] = 0f;
        localIn[1] = 0f;
        localIn[2] = 0f;
        for (int i = 3; i < InputCount; i++)
            localIn[i] = (float)inputs[i];

        Span<float> regs = _nodes.Length <= 128
            ? stackalloc float[_nodes.Length]
            : new float[_nodes.Length];

        EvaluateGenericCore<ScalarOps2, float, int>(
            origins, (float)ox, (float)oy, (float)oz, localIn, regs);
        for (int i = 0; i < _outputs.Length; i++)
            outputs[i] = regs[_outputs[i]];
    }

    /// <summary>
    /// Propagates guaranteed <see cref="FloatInterval"/> min/max bounds through every node of the graph over a spatial box.
    /// </summary>
    public void EvaluateBoxIntervals(
        double worldOriginX,
        double worldOriginY,
        double worldOriginZ,
        ReadOnlySpan<FloatInterval> localInputIntervals,
        Span<FloatInterval> outputIntervals)
    {
        if (localInputIntervals.Length < InputCount)
            throw new ArgumentException($"Expected at least {InputCount} input intervals.", nameof(localInputIntervals));
        if (outputIntervals.Length < _outputs.Length)
            throw new ArgumentException($"Expected at least {_outputs.Length} output intervals.", nameof(outputIntervals));

        Span<OctaveOrigin> origins = _octaves.Length <= 64
            ? stackalloc OctaveOrigin[Math.Max(1, _octaves.Length)]
            : new OctaveOrigin[_octaves.Length];
        FillOctaveOrigins(worldOriginX, worldOriginY, worldOriginZ, origins);

        Span<FloatInterval> regs = _nodes.Length <= 256
            ? stackalloc FloatInterval[_nodes.Length]
            : new FloatInterval[_nodes.Length];

        EvaluateIntervalsStatic(
            origins, (float)worldOriginX, (float)worldOriginY, (float)worldOriginZ,
            localInputIntervals, regs);
        for (int i = 0; i < _outputs.Length; i++)
            outputIntervals[i] = regs[_outputs[i]];
    }

    internal static FloatInterval ShapeUnshapedInterval(FloatInterval raw, FractalType2 ft, bool zeroMeanSub, float octAmp)
    {
        FloatInterval shaped;
        if (ft == FractalType2.Ridged)
        {
            float absLo = (raw.Min <= 0f && raw.Max >= 0f) ? 0f : MathF.Min(MathF.Abs(raw.Min), MathF.Abs(raw.Max));
            float absHi = MathF.Max(MathF.Abs(raw.Min), MathF.Abs(raw.Max));
            float bias = zeroMeanSub ? FastKernels2.RidgedZeroMeanBias : 0f;
            shaped = new FloatInterval((1f - bias) - 2f * absHi, (1f - bias) - 2f * absLo);
        }
        else if (ft == FractalType2.Billow)
        {
            float absLo = (raw.Min <= 0f && raw.Max >= 0f) ? 0f : MathF.Min(MathF.Abs(raw.Min), MathF.Abs(raw.Max));
            float absHi = MathF.Max(MathF.Abs(raw.Min), MathF.Abs(raw.Max));
            float bias = zeroMeanSub ? FastKernels2.RidgedZeroMeanBias : 0f;
            shaped = new FloatInterval(2f * absLo - 1f + bias, 2f * absHi - 1f + bias);
        }
        else
        {
            shaped = raw;
        }
        return shaped * octAmp;
    }

    internal static FloatInterval EvaluateFramesBounds3D(
        ReadOnlySpan<OctaveFrame3D> frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        float erosionStrength,
        float lcx,
        float lcy,
        float lcz,
        float boxSpan)
    {
        if (frames.IsEmpty)
            return new FloatInterval(0f, 0f);

        float halfSide = boxSpan * 0.5f;
        float radius = boxSpan * 0.866025404f;
        float hardAmp = FastKernels2.HardMaxAmplitude3D(noiseType);
        float hardLip = FastKernels2.HardLipschitz3D(noiseType);
        float halfHessian = noiseType switch
        {
            NoiseType2.Gradient => 32.0f,
            NoiseType2.Simplex => 44.0f,
            NoiseType2.Value => 12.0f,
            _ => 0f
        };
        bool canUseTaylor = erosionStrength <= 0f && noiseType != NoiseType2.Cellular;
        FloatInterval total = new(0f, 0f);

        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            float lipSwing = hardLip * f.Frequency * radius;
            float fr = f.Frequency * radius;
            float quadRem = halfHessian * fr * fr;
            FloatInterval raw;
            if ((lipSwing >= hardAmp && (!canUseTaylor || quadRem >= 0.45f * hardAmp)) || erosionStrength > 0f)
            {
                raw = new FloatInterval(-hardAmp, hardAmp);
            }
            else if (canUseTaylor && quadRem < 0.45f * hardAmp)
            {
                FastNoiseGenerator2.SampleSingleFrame3DWithDeriv<ScalarOps2, float, int>(
                    in f, noiseType, FractalType2.None, false, lcx, lcy, lcz,
                    out float cVal, out float wx, out float wy, out float wz);
                float taylorSwing = (MathF.Abs(wx) + MathF.Abs(wy) + MathF.Abs(wz)) * halfSide + quadRem;
                float swing = MathF.Min(lipSwing, taylorSwing);
                raw = new FloatInterval(MathF.Max(-hardAmp, cVal - swing), MathF.Min(hardAmp, cVal + swing));
            }
            else
            {
                float ux = !f.IsRotated ? MathF.FusedMultiplyAdd(lcx, f.M00, f.FracX)
                    : MathF.FusedMultiplyAdd(lcx, f.M00, MathF.FusedMultiplyAdd(lcy, f.M01, MathF.FusedMultiplyAdd(lcz, f.M02, f.FracX)));
                float uy = !f.IsRotated ? MathF.FusedMultiplyAdd(lcy, f.M11, f.FracY)
                    : MathF.FusedMultiplyAdd(lcx, f.M10, MathF.FusedMultiplyAdd(lcy, f.M11, MathF.FusedMultiplyAdd(lcz, f.M12, f.FracY)));
                float uz = !f.IsRotated ? MathF.FusedMultiplyAdd(lcz, f.M22, f.FracZ)
                    : MathF.FusedMultiplyAdd(lcx, f.M20, MathF.FusedMultiplyAdd(lcy, f.M21, MathF.FusedMultiplyAdd(lcz, f.M22, f.FracZ)));
                float cVal = noiseType switch
                {
                    NoiseType2.Gradient => FastKernels2.SampleGradient3<ScalarOps2, float, int>(f.Seed, f.BasePrimedX, f.BasePrimedY, f.BasePrimedZ, ux, uy, uz, f.UseHermite),
                    NoiseType2.Simplex => FastKernels2.SampleSimplex3<ScalarOps2, float, int>(f.Seed, f.BasePrimedX, f.BasePrimedY, f.BasePrimedZ, ux, uy, uz),
                    NoiseType2.Value => FastKernels2.SampleValue3<ScalarOps2, float, int>(f.Seed, f.BasePrimedX, f.BasePrimedY, f.BasePrimedZ, ux, uy, uz),
                    NoiseType2.Cellular => FastKernels2.SampleCellular3<ScalarOps2, float, int>(f.Seed, f.BasePrimedX, f.BasePrimedY, f.BasePrimedZ, ux, uy, uz),
                    _ => 0f
                };
                raw = new FloatInterval(MathF.Max(-hardAmp, cVal - lipSwing), MathF.Min(hardAmp, cVal + lipSwing));
            }
            total += ShapeUnshapedInterval(raw, fractalType, o > 0, f.Amplitude);
        }

        float pad = 2e-4f + MathF.Max(MathF.Abs(total.Min), MathF.Abs(total.Max)) * 1e-4f;
        return new FloatInterval(total.Min - pad, total.Max + pad);
    }

    private static FloatInterval EvaluateTemplateBounds2D(
        ReadOnlySpan<GraphOctaveTemplate> templates,
        ReadOnlySpan<OctaveOrigin> origins,
        int first, int count,
        NoiseType2 noiseType, FractalType2 fractalType,
        FloatInterval ix, FloatInterval iy, FloatInterval iz)
    {
        if (count == 0)
            return new FloatInterval(0f, 0f);

        float cx = 0.5f * (ix.Min + ix.Max), cy = 0.5f * (iy.Min + iy.Max), cz = 0.5f * (iz.Min + iz.Max);
        float hx = 0.5f * ix.Span, hy = 0.5f * iy.Span, hz = 0.5f * iz.Span;
        float hardAmp = FastKernels2.HardMaxAmplitude2D(noiseType);
        float hardLip = FastKernels2.HardLipschitz2D(noiseType);
        FloatInterval total = new(0f, 0f);

        for (int o = 0; o < count; o++)
        {
            ref readonly var t = ref templates[first + o];
            ref readonly var orig = ref origins[first + o];
            float dp0 = MathF.Abs(t.Pre00) * hx + MathF.Abs(t.Pre01) * hy + MathF.Abs(t.Pre02) * hz;
            float dp1 = MathF.Abs(t.Pre10) * hx + MathF.Abs(t.Pre11) * hy + MathF.Abs(t.Pre12) * hz;
            float rLat = MathF.Sqrt(dp0 * dp0 + dp1 * dp1);
            float swing = hardLip * rLat;
            FloatInterval raw;
            if (swing >= hardAmp)
            {
                raw = new FloatInterval(-hardAmp, hardAmp);
            }
            else
            {
                float ux = MathF.FusedMultiplyAdd(cx, t.M00, MathF.FusedMultiplyAdd(cy, t.M01, MathF.FusedMultiplyAdd(cz, t.M02, orig.FracX)));
                float uy = MathF.FusedMultiplyAdd(cx, t.M10, MathF.FusedMultiplyAdd(cy, t.M11, MathF.FusedMultiplyAdd(cz, t.M12, orig.FracY)));
                float cVal = noiseType switch
                {
                    NoiseType2.Gradient => FastKernels2.SampleGradient2<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, ux, uy, t.UseHermite),
                    NoiseType2.Simplex => FastKernels2.SampleSimplex2<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, ux, uy),
                    NoiseType2.Value => FastKernels2.SampleValue2<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, ux, uy),
                    NoiseType2.Cellular => FastKernels2.SampleCellular2<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, ux, uy),
                    _ => 0f
                };
                raw = new FloatInterval(MathF.Max(-hardAmp, cVal - swing), MathF.Min(hardAmp, cVal + swing));
            }
            total += ShapeUnshapedInterval(raw, fractalType, t.ZeroMeanSub, t.Amplitude);
        }

        float pad = 2e-4f + MathF.Max(MathF.Abs(total.Min), MathF.Abs(total.Max)) * 1e-4f;
        return new FloatInterval(total.Min - pad, total.Max + pad);
    }

    private static FloatInterval EvaluateTemplateBounds3D(
        ReadOnlySpan<GraphOctaveTemplate> templates,
        ReadOnlySpan<OctaveOrigin> origins,
        int first, int count,
        NoiseType2 noiseType, FractalType2 fractalType, float erosionStrength,
        FloatInterval ix, FloatInterval iy, FloatInterval iz)
    {
        if (count == 0)
            return new FloatInterval(0f, 0f);

        float cx = 0.5f * (ix.Min + ix.Max), cy = 0.5f * (iy.Min + iy.Max), cz = 0.5f * (iz.Min + iz.Max);
        float hx = 0.5f * ix.Span, hy = 0.5f * iy.Span, hz = 0.5f * iz.Span;
        float hardAmp = FastKernels2.HardMaxAmplitude3D(noiseType);
        float hardLip = FastKernels2.HardLipschitz3D(noiseType);
        float halfHessian = noiseType switch
        {
            NoiseType2.Gradient => 32.0f,
            NoiseType2.Simplex => 44.0f,
            NoiseType2.Value => 12.0f,
            _ => 0f
        };
        bool canUseTaylor = erosionStrength <= 0f && noiseType != NoiseType2.Cellular;
        FloatInterval total = new(0f, 0f);

        for (int o = 0; o < count; o++)
        {
            ref readonly var t = ref templates[first + o];
            ref readonly var orig = ref origins[first + o];
            float dp0 = MathF.Abs(t.Pre00) * hx + MathF.Abs(t.Pre01) * hy + MathF.Abs(t.Pre02) * hz;
            float dp1 = MathF.Abs(t.Pre10) * hx + MathF.Abs(t.Pre11) * hy + MathF.Abs(t.Pre12) * hz;
            float dp2 = MathF.Abs(t.Pre20) * hx + MathF.Abs(t.Pre21) * hy + MathF.Abs(t.Pre22) * hz;
            float rLat2 = dp0 * dp0 + dp1 * dp1 + dp2 * dp2;
            float rLat = MathF.Sqrt(rLat2);
            float lipSwing = hardLip * rLat;
            float quadRem = halfHessian * rLat2;

            FloatInterval raw;
            if ((lipSwing >= hardAmp && (!canUseTaylor || quadRem >= 0.45f * hardAmp)) || erosionStrength > 0f)
            {
                raw = new FloatInterval(-hardAmp, hardAmp);
            }
            else if (canUseTaylor && quadRem < 0.45f * hardAmp)
            {
                float ux = MathF.FusedMultiplyAdd(cx, t.M00, MathF.FusedMultiplyAdd(cy, t.M01, MathF.FusedMultiplyAdd(cz, t.M02, orig.FracX)));
                float uy = MathF.FusedMultiplyAdd(cx, t.M10, MathF.FusedMultiplyAdd(cy, t.M11, MathF.FusedMultiplyAdd(cz, t.M12, orig.FracY)));
                float uz = MathF.FusedMultiplyAdd(cx, t.M20, MathF.FusedMultiplyAdd(cy, t.M21, MathF.FusedMultiplyAdd(cz, t.M22, orig.FracZ)));
                float cVal, dlx, dly, dlz;
                switch (noiseType)
                {
                    case NoiseType2.Gradient:
                        FastKernels2.SampleGradient3WithDeriv<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, orig.BasePz, ux, uy, uz, t.UseHermite, out cVal, out dlx, out dly, out dlz);
                        break;
                    case NoiseType2.Simplex:
                        FastKernels2.SampleSimplex3WithDeriv<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, orig.BasePz, ux, uy, uz, out cVal, out dlx, out dly, out dlz);
                        break;
                    default:
                        FastKernels2.SampleValue3WithDeriv<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, orig.BasePz, ux, uy, uz, out cVal, out dlx, out dly, out dlz);
                        break;
                }
                float wx = dlx * t.M00 + dly * t.M10 + dlz * t.M20;
                float wy = dlx * t.M01 + dly * t.M11 + dlz * t.M21;
                float wz = dlx * t.M02 + dly * t.M12 + dlz * t.M22;
                float taylorSwing = MathF.Abs(wx) * hx + MathF.Abs(wy) * hy + MathF.Abs(wz) * hz + quadRem;
                float swing = MathF.Min(lipSwing, taylorSwing);
                raw = new FloatInterval(MathF.Max(-hardAmp, cVal - swing), MathF.Min(hardAmp, cVal + swing));
            }
            else
            {
                float ux = MathF.FusedMultiplyAdd(cx, t.M00, MathF.FusedMultiplyAdd(cy, t.M01, MathF.FusedMultiplyAdd(cz, t.M02, orig.FracX)));
                float uy = MathF.FusedMultiplyAdd(cx, t.M10, MathF.FusedMultiplyAdd(cy, t.M11, MathF.FusedMultiplyAdd(cz, t.M12, orig.FracY)));
                float uz = MathF.FusedMultiplyAdd(cx, t.M20, MathF.FusedMultiplyAdd(cy, t.M21, MathF.FusedMultiplyAdd(cz, t.M22, orig.FracZ)));
                float cVal = noiseType switch
                {
                    NoiseType2.Gradient => FastKernels2.SampleGradient3<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, orig.BasePz, ux, uy, uz, t.UseHermite),
                    NoiseType2.Simplex => FastKernels2.SampleSimplex3<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, orig.BasePz, ux, uy, uz),
                    NoiseType2.Value => FastKernels2.SampleValue3<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, orig.BasePz, ux, uy, uz),
                    NoiseType2.Cellular => FastKernels2.SampleCellular3<ScalarOps2, float, int>(t.Seed, orig.BasePx, orig.BasePy, orig.BasePz, ux, uy, uz),
                    _ => 0f
                };
                raw = new FloatInterval(MathF.Max(-hardAmp, cVal - lipSwing), MathF.Min(hardAmp, cVal + lipSwing));
            }
            total += ShapeUnshapedInterval(raw, fractalType, t.ZeroMeanSub, t.Amplitude);
        }

        float pad = 2e-4f + MathF.Max(MathF.Abs(total.Min), MathF.Abs(total.Max)) * 1e-4f;
        return new FloatInterval(total.Min - pad, total.Max + pad);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void EvaluateIntervalsStatic(
        ReadOnlySpan<OctaveOrigin> origins,
        float originXf, float originYf, float originZf,
        ReadOnlySpan<FloatInterval> localInputs,
        Span<FloatInterval> regs)
    {
        var flat = _flat;
        var templates = _octaves;
        bool useSkip = flat.Length <= 64;
        ulong skipMask = 0UL;

        for (int i = 0; i < flat.Length; i++)
        {
            if (useSkip && (skipMask & (1UL << i)) != 0)
                continue;

            ref readonly FlatInst n = ref flat[i];
            FloatInterval res;
            switch (n.Op)
            {
                case GraphOp2.Constant:
                    res = new FloatInterval(n.Constant, n.Constant);
                    break;
                case GraphOp2.Input:
                {
                    var loc = localInputs[n.InputIndex];
                    if (n.InputIndex < 3)
                    {
                        float baseF = n.InputIndex == 0 ? originXf : (n.InputIndex == 1 ? originYf : originZf);
                        res = new FloatInterval(baseF + loc.Min, baseF + loc.Max);
                    }
                    else res = loc;
                    break;
                }
                case GraphOp2.Add: res = regs[n.A] + regs[n.B]; break;
                case GraphOp2.Subtract: res = (n.A == n.B) ? new FloatInterval(0f, 0f) : (regs[n.A] - regs[n.B]); break;
                case GraphOp2.Multiply:
                    if (n.A == n.B)
                    {
                        var a = regs[n.A];
                        float m1 = a.Min * a.Min, m2 = a.Max * a.Max;
                        res = new FloatInterval((a.Min <= 0f && a.Max >= 0f) ? 0f : MathF.Min(m1, m2), MathF.Max(m1, m2));
                    }
                    else res = regs[n.A] * regs[n.B];
                    break;
                case GraphOp2.MultiplyAdd:
                {
                    FloatInterval prod;
                    if (n.A == n.B)
                    {
                        var a = regs[n.A];
                        float m1 = a.Min * a.Min, m2 = a.Max * a.Max;
                        prod = new FloatInterval((a.Min <= 0f && a.Max >= 0f) ? 0f : MathF.Min(m1, m2), MathF.Max(m1, m2));
                    }
                    else prod = regs[n.A] * regs[n.B];
                    res = prod + regs[n.C];
                    break;
                }
                case GraphOp2.Divide:
                {
                    var a = regs[n.A]; var b = regs[n.B];
                    res = (b.Min <= 0f && b.Max >= 0f) ? new FloatInterval(-1e12f, 1e12f) : a * new FloatInterval(1f / b.Max, 1f / b.Min);
                    break;
                }
                case GraphOp2.Negate: res = new FloatInterval(-regs[n.A].Max, -regs[n.A].Min); break;
                case GraphOp2.Abs:
                {
                    var a = regs[n.A];
                    float m1 = MathF.Abs(a.Min), m2 = MathF.Abs(a.Max);
                    res = new FloatInterval((a.Min <= 0f && a.Max >= 0f) ? 0f : MathF.Min(m1, m2), MathF.Max(m1, m2));
                    break;
                }
                case GraphOp2.Min: res = new FloatInterval(MathF.Min(regs[n.A].Min, regs[n.B].Min), MathF.Min(regs[n.A].Max, regs[n.B].Max)); break;
                case GraphOp2.Max: res = new FloatInterval(MathF.Max(regs[n.A].Min, regs[n.B].Min), MathF.Max(regs[n.A].Max, regs[n.B].Max)); break;
                case GraphOp2.Floor: res = new FloatInterval(MathF.Floor(regs[n.A].Min), MathF.Floor(regs[n.A].Max)); break;
                case GraphOp2.Sqrt: res = new FloatInterval(MathF.Sqrt(MathF.Max(0f, regs[n.A].Min)), MathF.Sqrt(MathF.Max(0f, regs[n.A].Max))); break;
                case GraphOp2.LessThan:
                {
                    var a = regs[n.A]; var b = regs[n.B];
                    res = a.Max < b.Min ? new FloatInterval(1f, 1f) : (a.Min >= b.Max ? new FloatInterval(0f, 0f) : new FloatInterval(0f, 1f));
                    break;
                }
                case GraphOp2.LessThanOrEqual:
                {
                    var a = regs[n.A]; var b = regs[n.B];
                    res = a.Max <= b.Min ? new FloatInterval(1f, 1f) : (a.Min > b.Max ? new FloatInterval(0f, 0f) : new FloatInterval(0f, 1f));
                    break;
                }
                case GraphOp2.GreaterThan:
                {
                    var a = regs[n.A]; var b = regs[n.B];
                    res = a.Min > b.Max ? new FloatInterval(1f, 1f) : (a.Max <= b.Min ? new FloatInterval(0f, 0f) : new FloatInterval(0f, 1f));
                    break;
                }
                case GraphOp2.GreaterThanOrEqual:
                {
                    var a = regs[n.A]; var b = regs[n.B];
                    res = a.Min >= b.Max ? new FloatInterval(1f, 1f) : (a.Max < b.Min ? new FloatInterval(0f, 0f) : new FloatInterval(0f, 1f));
                    break;
                }
                case GraphOp2.And:
                {
                    var a = regs[n.A];
                    if ((a.Min == 0f && a.Max == 0f) || (useSkip && (skipMask & (1UL << n.B)) != 0))
                    {
                        res = new FloatInterval(0f, 0f);
                    }
                    else
                    {
                        var b = regs[n.B];
                        bool aT = a.Min > 0f || a.Max < 0f, bT = b.Min > 0f || b.Max < 0f;
                        bool bF = b.Min == 0f && b.Max == 0f;
                        res = bF ? new FloatInterval(0f, 0f) : ((aT && bT) ? new FloatInterval(1f, 1f) : new FloatInterval(0f, 1f));
                    }
                    break;
                }
                case GraphOp2.Or:
                {
                    var a = regs[n.A];
                    if ((a.Min > 0f || a.Max < 0f) || (useSkip && (skipMask & (1UL << n.B)) != 0))
                    {
                        res = new FloatInterval(1f, 1f);
                    }
                    else
                    {
                        var b = regs[n.B];
                        bool bT = b.Min > 0f || b.Max < 0f;
                        bool aF = a.Min == 0f && a.Max == 0f, bF = b.Min == 0f && b.Max == 0f;
                        res = bT ? new FloatInterval(1f, 1f) : ((aF && bF) ? new FloatInterval(0f, 0f) : new FloatInterval(0f, 1f));
                    }
                    break;
                }
                case GraphOp2.Not:
                {
                    var a = regs[n.A];
                    bool aT = a.Min > 0f || a.Max < 0f, aF = a.Min == 0f && a.Max == 0f;
                    res = aT ? new FloatInterval(0f, 0f) : (aF ? new FloatInterval(1f, 1f) : new FloatInterval(0f, 1f));
                    break;
                }
                case GraphOp2.Select:
                {
                    var cond = regs[n.A];
                    if (cond.Min > 0f || cond.Max < 0f) res = regs[n.B];
                    else if (cond.Min == 0f && cond.Max == 0f) res = regs[n.C];
                    else res = new FloatInterval(MathF.Min(regs[n.B].Min, regs[n.C].Min), MathF.Max(regs[n.B].Max, regs[n.C].Max));
                    break;
                }
                case GraphOp2.Noise2D:
                {
                    FloatInterval ia, ib, ic;
                    if (n.IsAffineFolded)
                    {
                        ia = localInputs.Length > 0 ? localInputs[0] : default;
                        ib = localInputs.Length > 1 ? localInputs[1] : default;
                        ic = localInputs.Length > 2 ? localInputs[2] : default;
                    }
                    else
                    {
                        ia = regs[n.A];
                        ib = regs[n.B];
                        ic = default;
                    }
                    res = EvaluateTemplateBounds2D(templates, origins, n.FirstOctave, n.OctaveCount, n.NoiseType, n.FractalType, ia, ib, ic);
                    break;
                }
                default: // Noise3D
                {
                    FloatInterval ia, ib, ic;
                    if (n.IsAffineFolded)
                    {
                        ia = localInputs.Length > 0 ? localInputs[0] : default;
                        ib = localInputs.Length > 1 ? localInputs[1] : default;
                        ic = localInputs.Length > 2 ? localInputs[2] : default;
                    }
                    else
                    {
                        ia = regs[n.A];
                        ib = regs[n.B];
                        ic = regs[n.C];
                    }
                    res = EvaluateTemplateBounds3D(templates, origins, n.FirstOctave, n.OctaveCount, n.NoiseType, n.FractalType, n.ErosionStrength, ia, ib, ic);
                    break;
                }
            }

            regs[i] = res;
            if (useSkip && (n.SkipWhenAllZero | n.SkipWhenAllNonZero) != 0)
            {
                if (res.Min == 0f && res.Max == 0f)
                    skipMask |= n.SkipWhenAllZero;
                else if (res.Min > 0f || res.Max < 0f)
                    skipMask |= n.SkipWhenAllNonZero;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void EvaluateAvx2Core(
        ReadOnlySpan<OctaveOrigin> origins,
        float originXf, float originYf, float originZf,
        ReadOnlySpan<Vector256<float>> inputs,
        Span<Vector256<float>> regs)
    {
        var flat = _flat;
        var templates = _octaves;
        bool useSkip = flat.Length <= 64;
        ulong skipMask = 0UL;
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> one = Vector256.Create(1f);

        for (int i = 0; i < flat.Length; i++)
        {
            if (useSkip && (skipMask & (1UL << i)) != 0)
                continue;

            ref readonly FlatInst n = ref flat[i];
            Vector256<float> res;
            switch (n.Op)
            {
                case GraphOp2.Constant: res = Vector256.Create(n.Constant); break;
                case GraphOp2.Input:
                    res = n.InputIndex switch
                    {
                        0 => Avx.Add(Vector256.Create(originXf), inputs[0]),
                        1 => Avx.Add(Vector256.Create(originYf), inputs[1]),
                        2 => Avx.Add(Vector256.Create(originZf), inputs[2]),
                        _ => inputs[n.InputIndex]
                    };
                    break;
                case GraphOp2.Add: res = Avx.Add(regs[n.A], regs[n.B]); break;
                case GraphOp2.Subtract: res = Avx.Subtract(regs[n.A], regs[n.B]); break;
                case GraphOp2.Multiply: res = Avx.Multiply(regs[n.A], regs[n.B]); break;
                case GraphOp2.MultiplyAdd: res = Fma.MultiplyAdd(regs[n.A], regs[n.B], regs[n.C]); break;
                case GraphOp2.Divide: res = Avx.Divide(regs[n.A], regs[n.B]); break;
                case GraphOp2.Negate: res = Avx.Xor(regs[n.A], Vector256.Create(-0.0f)); break;
                case GraphOp2.Abs: res = Avx.AndNot(Vector256.Create(-0.0f), regs[n.A]); break;
                case GraphOp2.Min: res = Avx.Min(regs[n.A], regs[n.B]); break;
                case GraphOp2.Max: res = Avx.Max(regs[n.A], regs[n.B]); break;
                case GraphOp2.Floor: res = Avx.Floor(regs[n.A]); break;
                case GraphOp2.Sqrt: res = Avx.Sqrt(Avx.Max(zero, regs[n.A])); break;
                case GraphOp2.LessThan: res = Avx.And(Avx.CompareLessThan(regs[n.A], regs[n.B]), one); break;
                case GraphOp2.LessThanOrEqual: res = Avx.And(Avx.CompareLessThanOrEqual(regs[n.A], regs[n.B]), one); break;
                case GraphOp2.GreaterThan: res = Avx.And(Avx.CompareGreaterThan(regs[n.A], regs[n.B]), one); break;
                case GraphOp2.GreaterThanOrEqual: res = Avx.And(Avx.CompareGreaterThanOrEqual(regs[n.A], regs[n.B]), one); break;
                case GraphOp2.And:
                {
                    if (useSkip && (skipMask & (1UL << n.B)) != 0)
                    {
                        res = zero;
                    }
                    else
                    {
                        Vector256<float> ma = Avx.CompareNotEqual(regs[n.A], zero);
                        Vector256<float> mb = Avx.CompareNotEqual(regs[n.B], zero);
                        res = Avx.And(Avx.And(ma, mb), one);
                    }
                    break;
                }
                case GraphOp2.Or:
                {
                    if (useSkip && (skipMask & (1UL << n.B)) != 0)
                    {
                        res = one;
                    }
                    else
                    {
                        Vector256<float> ma = Avx.CompareNotEqual(regs[n.A], zero);
                        Vector256<float> mb = Avx.CompareNotEqual(regs[n.B], zero);
                        res = Avx.And(Avx.Or(ma, mb), one);
                    }
                    break;
                }
                case GraphOp2.Not:
                    res = Avx.And(Avx.CompareEqual(regs[n.A], zero), one);
                    break;
                case GraphOp2.Select:
                {
                    if (useSkip && (skipMask & (1UL << n.C)) != 0)
                        res = regs[n.B];
                    else if (useSkip && (skipMask & (1UL << n.B)) != 0)
                        res = regs[n.C];
                    else
                        res = Avx.BlendVariable(regs[n.C], regs[n.B], Avx.CompareNotEqual(regs[n.A], zero));
                    break;
                }
                case GraphOp2.Noise2D:
                {
                    Vector256<float> cx = n.IsAffineFolded ? (inputs.Length > 0 ? inputs[0] : zero) : regs[n.A];
                    Vector256<float> cy = n.IsAffineFolded ? (inputs.Length > 1 ? inputs[1] : zero) : regs[n.B];
                    Vector256<float> cz = n.IsAffineFolded && inputs.Length > 2 ? inputs[2] : zero;
                    res = EvalTemplates2DAvx2(templates, origins, n.FirstOctave, n.OctaveCount, n.NoiseType, n.FractalType, cx, cy, cz);
                    break;
                }
                default: // Noise3D
                {
                    Vector256<float> cx = n.IsAffineFolded ? (inputs.Length > 0 ? inputs[0] : zero) : regs[n.A];
                    Vector256<float> cy = n.IsAffineFolded ? (inputs.Length > 1 ? inputs[1] : zero) : regs[n.B];
                    Vector256<float> cz = n.IsAffineFolded ? (inputs.Length > 2 ? inputs[2] : zero) : regs[n.C];
                    if (n.OctaveCount == 0)
                        res = zero;
                    else if (n.ErosionStrength > 0f)
                        res = EvalErosionAvx2Fallback(templates, origins, n.FirstOctave, n.OctaveCount, n.NoiseType, n.FractalType, n.ErosionStrength, cx, cy, cz);
                    else
                        res = EvalTemplates3DAvx2(templates, origins, n.FirstOctave, n.OctaveCount, n.NoiseType, n.FractalType, cx, cy, cz);
                    break;
                }
            }

            regs[i] = res;
            if (useSkip && (n.SkipWhenAllZero | n.SkipWhenAllNonZero) != 0)
            {
                int mm = Avx.MoveMask(Avx.CompareNotEqual(res, zero));
                if (mm == 0)
                    skipMask |= n.SkipWhenAllZero;
                else if (mm == 0xFF)
                    skipMask |= n.SkipWhenAllNonZero;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> EvalTemplates2DAvx2(
        GraphOctaveTemplate[] templates, ReadOnlySpan<OctaveOrigin> origins,
        int first, int count, NoiseType2 nt, FractalType2 ft,
        Vector256<float> lx, Vector256<float> ly, Vector256<float> lz)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < count; o++)
        {
            ref readonly var t = ref templates[first + o];
            ref readonly var orig = ref origins[first + o];

            Vector256<float> ux = Vector256.Create(orig.FracX);
            if (t.M02 != 0f) ux = Fma.MultiplyAdd(lz, Vector256.Create(t.M02), ux);
            if (t.M01 != 0f) ux = Fma.MultiplyAdd(ly, Vector256.Create(t.M01), ux);
            if (t.M00 != 0f) ux = Fma.MultiplyAdd(lx, Vector256.Create(t.M00), ux);

            Vector256<float> uy = Vector256.Create(orig.FracY);
            if (t.M12 != 0f) uy = Fma.MultiplyAdd(lz, Vector256.Create(t.M12), uy);
            if (t.M11 != 0f) uy = Fma.MultiplyAdd(ly, Vector256.Create(t.M11), uy);
            if (t.M10 != 0f) uy = Fma.MultiplyAdd(lx, Vector256.Create(t.M10), uy);

            var vSeed = Vector256.Create(t.Seed);
            var vBpx = Vector256.Create(orig.BasePx);
            var vBpy = Vector256.Create(orig.BasePy);

            Vector256<float> v = nt switch
            {
                NoiseType2.Gradient => Avx2Kernels2.SampleGradient2(vSeed, vBpx, vBpy, ux, uy, t.UseHermite),
                NoiseType2.Simplex => Avx2Kernels2.SampleSimplex2(vSeed, vBpx, vBpy, ux, uy),
                NoiseType2.Value => Avx2Kernels2.SampleValue2(vSeed, vBpx, vBpy, ux, uy),
                NoiseType2.Cellular => Avx2Kernels2.SampleCellular2(vSeed, vBpx, vBpy, ux, uy),
                _ => Vector256<float>.Zero
            };
            sum = Fma.MultiplyAdd(Avx2Kernels2.Shape(v, ft, t.ZeroMeanSub), Vector256.Create(t.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> EvalTemplates3DAvx2(
        GraphOctaveTemplate[] templates, ReadOnlySpan<OctaveOrigin> origins,
        int first, int count, NoiseType2 nt, FractalType2 ft,
        Vector256<float> lx, Vector256<float> ly, Vector256<float> lz)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < count; o++)
        {
            ref readonly var t = ref templates[first + o];
            ref readonly var orig = ref origins[first + o];

            Vector256<float> ux = Vector256.Create(orig.FracX);
            if (t.M02 != 0f) ux = Fma.MultiplyAdd(lz, Vector256.Create(t.M02), ux);
            if (t.M01 != 0f) ux = Fma.MultiplyAdd(ly, Vector256.Create(t.M01), ux);
            if (t.M00 != 0f) ux = Fma.MultiplyAdd(lx, Vector256.Create(t.M00), ux);

            Vector256<float> uy = Vector256.Create(orig.FracY);
            if (t.M12 != 0f) uy = Fma.MultiplyAdd(lz, Vector256.Create(t.M12), uy);
            if (t.M11 != 0f) uy = Fma.MultiplyAdd(ly, Vector256.Create(t.M11), uy);
            if (t.M10 != 0f) uy = Fma.MultiplyAdd(lx, Vector256.Create(t.M10), uy);

            Vector256<float> uz = Vector256.Create(orig.FracZ);
            if (t.M22 != 0f) uz = Fma.MultiplyAdd(lz, Vector256.Create(t.M22), uz);
            if (t.M21 != 0f) uz = Fma.MultiplyAdd(ly, Vector256.Create(t.M21), uz);
            if (t.M20 != 0f) uz = Fma.MultiplyAdd(lx, Vector256.Create(t.M20), uz);

            var vSeed = Vector256.Create(t.Seed);
            var vBpx = Vector256.Create(orig.BasePx);
            var vBpy = Vector256.Create(orig.BasePy);
            var vBpz = Vector256.Create(orig.BasePz);

            Vector256<float> v = nt switch
            {
                NoiseType2.Gradient => Avx2Kernels2.SampleGradient3(vSeed, vBpx, vBpy, vBpz, ux, uy, uz, t.UseHermite),
                NoiseType2.Simplex => Avx2Kernels2.SampleSimplex3(vSeed, vBpx, vBpy, vBpz, ux, uy, uz),
                NoiseType2.Value => Avx2Kernels2.SampleValue3(vSeed, vBpx, vBpy, vBpz, ux, uy, uz),
                NoiseType2.Cellular => Avx2Kernels2.SampleCellular3(vSeed, vBpx, vBpy, vBpz, ux, uy, uz),
                _ => Vector256<float>.Zero
            };
            sum = Fma.MultiplyAdd(Avx2Kernels2.Shape(v, ft, t.ZeroMeanSub), Vector256.Create(t.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector256<float> EvalErosionAvx2Fallback(
        GraphOctaveTemplate[] templates, ReadOnlySpan<OctaveOrigin> origins,
        int first, int count, NoiseType2 nt, FractalType2 ft, float erosion,
        Vector256<float> cx, Vector256<float> cy, Vector256<float> cz)
    {
        Vector<float> vx = cx.AsVector(), vy = cy.AsVector(), vz = cz.AsVector();
        Vector<float> vRes = EvalTemplates3DWithErosion<VectorOps2, Vector<float>, Vector<int>>(
            templates, origins, first, count, nt, ft, erosion, vx, vy, vz);
        return vRes.AsVector256();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void EvaluateGenericCore<TOps, TF, TI>(
        ReadOnlySpan<OctaveOrigin> origins,
        float originXf, float originYf, float originZf,
        ReadOnlySpan<TF> inputs,
        Span<TF> regs)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        var flat = _flat;
        var templates = _octaves;
        TF zero = TOps.F(0f);
        TF one = TOps.F(1f);

        for (int i = 0; i < flat.Length; i++)
        {
            ref readonly FlatInst n = ref flat[i];
            switch (n.Op)
            {
                case GraphOp2.Constant:
                    regs[i] = TOps.F(n.Constant);
                    break;
                case GraphOp2.Input:
                    regs[i] = n.InputIndex switch
                    {
                        0 => TOps.Add(TOps.F(originXf), inputs[0]),
                        1 => TOps.Add(TOps.F(originYf), inputs[1]),
                        2 => TOps.Add(TOps.F(originZf), inputs[2]),
                        _ => inputs[n.InputIndex]
                    };
                    break;
                case GraphOp2.Add:
                    regs[i] = TOps.Add(regs[n.A], regs[n.B]);
                    break;
                case GraphOp2.Subtract:
                    regs[i] = TOps.Sub(regs[n.A], regs[n.B]);
                    break;
                case GraphOp2.Multiply:
                    regs[i] = TOps.Mul(regs[n.A], regs[n.B]);
                    break;
                case GraphOp2.MultiplyAdd:
                    regs[i] = TOps.Fma(regs[n.A], regs[n.B], regs[n.C]);
                    break;
                case GraphOp2.Divide:
                    regs[i] = TOps.Div(regs[n.A], regs[n.B]);
                    break;
                case GraphOp2.Negate:
                    regs[i] = TOps.Neg(regs[n.A]);
                    break;
                case GraphOp2.Abs:
                    regs[i] = TOps.Abs(regs[n.A]);
                    break;
                case GraphOp2.Min:
                    regs[i] = TOps.Min(regs[n.A], regs[n.B]);
                    break;
                case GraphOp2.Max:
                    regs[i] = TOps.Max(regs[n.A], regs[n.B]);
                    break;
                case GraphOp2.Floor:
                    regs[i] = TOps.Floor(regs[n.A]);
                    break;
                case GraphOp2.Sqrt:
                    regs[i] = TOps.Sqrt(TOps.Max(zero, regs[n.A]));
                    break;
                case GraphOp2.LessThan:
                    regs[i] = TOps.SelectF(TOps.LessThanF(regs[n.A], regs[n.B]), one, zero);
                    break;
                case GraphOp2.LessThanOrEqual:
                    regs[i] = TOps.SelectF(TOps.GreaterThanF(regs[n.A], regs[n.B]), zero, one);
                    break;
                case GraphOp2.GreaterThan:
                    regs[i] = TOps.SelectF(TOps.GreaterThanF(regs[n.A], regs[n.B]), one, zero);
                    break;
                case GraphOp2.GreaterThanOrEqual:
                    regs[i] = TOps.SelectF(TOps.GreaterThanOrEqualF(regs[n.A], regs[n.B]), one, zero);
                    break;
                case GraphOp2.And:
                {
                    TI ma = TOps.OrI(TOps.GreaterThanF(regs[n.A], zero), TOps.LessThanF(regs[n.A], zero));
                    TI mb = TOps.OrI(TOps.GreaterThanF(regs[n.B], zero), TOps.LessThanF(regs[n.B], zero));
                    regs[i] = TOps.SelectF(TOps.AndI(ma, mb), one, zero);
                    break;
                }
                case GraphOp2.Or:
                {
                    TI ma = TOps.OrI(TOps.GreaterThanF(regs[n.A], zero), TOps.LessThanF(regs[n.A], zero));
                    TI mb = TOps.OrI(TOps.GreaterThanF(regs[n.B], zero), TOps.LessThanF(regs[n.B], zero));
                    regs[i] = TOps.SelectF(TOps.OrI(ma, mb), one, zero);
                    break;
                }
                case GraphOp2.Not:
                {
                    TI ma = TOps.OrI(TOps.GreaterThanF(regs[n.A], zero), TOps.LessThanF(regs[n.A], zero));
                    regs[i] = TOps.SelectF(ma, zero, one);
                    break;
                }
                case GraphOp2.Select:
                {
                    TI mc = TOps.OrI(TOps.GreaterThanF(regs[n.A], zero), TOps.LessThanF(regs[n.A], zero));
                    regs[i] = TOps.SelectF(mc, regs[n.B], regs[n.C]);
                    break;
                }
                case GraphOp2.Noise2D:
                {
                    TF cx = n.IsAffineFolded ? (inputs.Length > 0 ? inputs[0] : zero) : regs[n.A];
                    TF cy = n.IsAffineFolded ? (inputs.Length > 1 ? inputs[1] : zero) : regs[n.B];
                    TF cz = n.IsAffineFolded && inputs.Length > 2 ? inputs[2] : zero;
                    regs[i] = EvalTemplates2DGeneric<TOps, TF, TI>(templates, origins, n.FirstOctave, n.OctaveCount, n.NoiseType, n.FractalType, cx, cy, cz);
                    break;
                }
                case GraphOp2.Noise3D:
                {
                    TF cx = n.IsAffineFolded ? (inputs.Length > 0 ? inputs[0] : zero) : regs[n.A];
                    TF cy = n.IsAffineFolded ? (inputs.Length > 1 ? inputs[1] : zero) : regs[n.B];
                    TF cz = n.IsAffineFolded ? (inputs.Length > 2 ? inputs[2] : zero) : regs[n.C];
                    if (n.OctaveCount == 0)
                        regs[i] = zero;
                    else if (n.ErosionStrength > 0f)
                        regs[i] = EvalTemplates3DWithErosion<TOps, TF, TI>(templates, origins, n.FirstOctave, n.OctaveCount, n.NoiseType, n.FractalType, n.ErosionStrength, cx, cy, cz);
                    else
                        regs[i] = EvalTemplates3DGeneric<TOps, TF, TI>(templates, origins, n.FirstOctave, n.OctaveCount, n.NoiseType, n.FractalType, cx, cy, cz);
                    break;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TF EvalTemplates2DGeneric<TOps, TF, TI>(
        GraphOctaveTemplate[] templates, ReadOnlySpan<OctaveOrigin> origins,
        int first, int count, NoiseType2 nt, FractalType2 ft,
        TF lx, TF ly, TF lz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF sum = TOps.F(0f);
        for (int o = 0; o < count; o++)
        {
            ref readonly var t = ref templates[first + o];
            ref readonly var orig = ref origins[first + o];

            TF ux = TOps.F(orig.FracX);
            if (t.M02 != 0f) ux = TOps.Fma(lz, TOps.F(t.M02), ux);
            if (t.M01 != 0f) ux = TOps.Fma(ly, TOps.F(t.M01), ux);
            if (t.M00 != 0f) ux = TOps.Fma(lx, TOps.F(t.M00), ux);

            TF uy = TOps.F(orig.FracY);
            if (t.M12 != 0f) uy = TOps.Fma(lz, TOps.F(t.M12), uy);
            if (t.M11 != 0f) uy = TOps.Fma(ly, TOps.F(t.M11), uy);
            if (t.M10 != 0f) uy = TOps.Fma(lx, TOps.F(t.M10), uy);

            TI seed = TOps.I(t.Seed);
            TI bpx = TOps.I(orig.BasePx);
            TI bpy = TOps.I(orig.BasePy);
            TF v = nt switch
            {
                NoiseType2.Gradient => FastKernels2.SampleGradient2<TOps, TF, TI>(seed, bpx, bpy, ux, uy, t.UseHermite),
                NoiseType2.Simplex => FastKernels2.SampleSimplex2<TOps, TF, TI>(seed, bpx, bpy, ux, uy),
                NoiseType2.Value => FastKernels2.SampleValue2<TOps, TF, TI>(seed, bpx, bpy, ux, uy),
                NoiseType2.Cellular => FastKernels2.SampleCellular2<TOps, TF, TI>(seed, bpx, bpy, ux, uy),
                _ => TOps.F(0f)
            };
            v = FastKernels2.ShapeOctave<TOps, TF, TI>(v, ft, t.ZeroMeanSub);
            sum = TOps.Fma(v, TOps.F(t.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TF EvalTemplates3DGeneric<TOps, TF, TI>(
        GraphOctaveTemplate[] templates, ReadOnlySpan<OctaveOrigin> origins,
        int first, int count, NoiseType2 nt, FractalType2 ft,
        TF lx, TF ly, TF lz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF sum = TOps.F(0f);
        for (int o = 0; o < count; o++)
        {
            ref readonly var t = ref templates[first + o];
            ref readonly var orig = ref origins[first + o];

            TF ux = TOps.F(orig.FracX);
            if (t.M02 != 0f) ux = TOps.Fma(lz, TOps.F(t.M02), ux);
            if (t.M01 != 0f) ux = TOps.Fma(ly, TOps.F(t.M01), ux);
            if (t.M00 != 0f) ux = TOps.Fma(lx, TOps.F(t.M00), ux);

            TF uy = TOps.F(orig.FracY);
            if (t.M12 != 0f) uy = TOps.Fma(lz, TOps.F(t.M12), uy);
            if (t.M11 != 0f) uy = TOps.Fma(ly, TOps.F(t.M11), uy);
            if (t.M10 != 0f) uy = TOps.Fma(lx, TOps.F(t.M10), uy);

            TF uz = TOps.F(orig.FracZ);
            if (t.M22 != 0f) uz = TOps.Fma(lz, TOps.F(t.M22), uz);
            if (t.M21 != 0f) uz = TOps.Fma(ly, TOps.F(t.M21), uz);
            if (t.M20 != 0f) uz = TOps.Fma(lx, TOps.F(t.M20), uz);

            TI seed = TOps.I(t.Seed);
            TI bpx = TOps.I(orig.BasePx);
            TI bpy = TOps.I(orig.BasePy);
            TI bpz = TOps.I(orig.BasePz);
            TF v = nt switch
            {
                NoiseType2.Gradient => FastKernels2.SampleGradient3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz, t.UseHermite),
                NoiseType2.Simplex => FastKernels2.SampleSimplex3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz),
                NoiseType2.Value => FastKernels2.SampleValue3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz),
                NoiseType2.Cellular => FastKernels2.SampleCellular3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz),
                _ => TOps.F(0f)
            };
            v = FastKernels2.ShapeOctave<TOps, TF, TI>(v, ft, t.ZeroMeanSub);
            sum = TOps.Fma(v, TOps.F(t.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TF EvalTemplates3DWithErosion<TOps, TF, TI>(
        GraphOctaveTemplate[] templates, ReadOnlySpan<OctaveOrigin> origins,
        int first, int count, NoiseType2 nt, FractalType2 ft, float erosionStrength,
        TF lx, TF ly, TF lz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF sum = TOps.F(0f);
        TF slopeAccX = TOps.F(0f), slopeAccY = TOps.F(0f), slopeAccZ = TOps.F(0f);
        TF kErosion = TOps.F(erosionStrength);

        for (int o = 0; o < count; o++)
        {
            ref readonly var t = ref templates[first + o];
            ref readonly var orig = ref origins[first + o];

            TF ux = TOps.F(orig.FracX);
            if (t.M02 != 0f) ux = TOps.Fma(lz, TOps.F(t.M02), ux);
            if (t.M01 != 0f) ux = TOps.Fma(ly, TOps.F(t.M01), ux);
            if (t.M00 != 0f) ux = TOps.Fma(lx, TOps.F(t.M00), ux);

            TF uy = TOps.F(orig.FracY);
            if (t.M12 != 0f) uy = TOps.Fma(lz, TOps.F(t.M12), uy);
            if (t.M11 != 0f) uy = TOps.Fma(ly, TOps.F(t.M11), uy);
            if (t.M10 != 0f) uy = TOps.Fma(lx, TOps.F(t.M10), uy);

            TF uz = TOps.F(orig.FracZ);
            if (t.M22 != 0f) uz = TOps.Fma(lz, TOps.F(t.M22), uz);
            if (t.M21 != 0f) uz = TOps.Fma(ly, TOps.F(t.M21), uz);
            if (t.M20 != 0f) uz = TOps.Fma(lx, TOps.F(t.M20), uz);

            TI seed = TOps.I(t.Seed);
            TI bpx = TOps.I(orig.BasePx);
            TI bpy = TOps.I(orig.BasePy);
            TI bpz = TOps.I(orig.BasePz);

            TF val, dlx, dly, dlz;
            switch (nt)
            {
                case NoiseType2.Gradient:
                    FastKernels2.SampleGradient3WithDeriv<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz, t.UseHermite, out val, out dlx, out dly, out dlz);
                    break;
                case NoiseType2.Simplex:
                    FastKernels2.SampleSimplex3WithDeriv<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz, out val, out dlx, out dly, out dlz);
                    break;
                case NoiseType2.Value:
                    FastKernels2.SampleValue3WithDeriv<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz, out val, out dlx, out dly, out dlz);
                    break;
                default:
                    FastKernels2.SampleCellular3WithDeriv<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz, out val, out dlx, out dly, out dlz);
                    break;
            }

            FastKernels2.ShapeOctaveWithDeriv<TOps, TF, TI>(ref val, ref dlx, ref dly, ref dlz, ft, t.ZeroMeanSub);

            TF wx = TOps.Fma(dlx, TOps.F(t.M00), TOps.Fma(dly, TOps.F(t.M10), TOps.Mul(dlz, TOps.F(t.M20))));
            TF wy = TOps.Fma(dlx, TOps.F(t.M01), TOps.Fma(dly, TOps.F(t.M11), TOps.Mul(dlz, TOps.F(t.M21))));
            TF wz = TOps.Fma(dlx, TOps.F(t.M02), TOps.Fma(dly, TOps.F(t.M12), TOps.Mul(dlz, TOps.F(t.M22))));

            slopeAccX = TOps.Add(slopeAccX, wx);
            slopeAccY = TOps.Add(slopeAccY, wy);
            slopeAccZ = TOps.Add(slopeAccZ, wz);
            TF slope2 = TOps.Fma(slopeAccX, slopeAccX, TOps.Fma(slopeAccY, slopeAccY, TOps.Mul(slopeAccZ, slopeAccZ)));
            TF damp = TOps.Div(TOps.F(1f), TOps.Fma(kErosion, slope2, TOps.F(1f)));
            sum = TOps.Fma(val, TOps.Mul(TOps.F(t.Amplitude), damp), sum);
        }

        return sum;
    }

    internal sealed class ChunkGraphContext
    {
        public readonly CompiledGraph2 Graph;
        public readonly OctaveOrigin[] Origins;
        public readonly float OriginXf, OriginYf, OriginZf;

        public ChunkGraphContext(CompiledGraph2 graph, double ox, double oy, double oz)
        {
            Graph = graph;
            OriginXf = (float)ox;
            OriginYf = (float)oy;
            OriginZf = (float)oz;
            Origins = new OctaveOrigin[graph._octaves.Length];
            graph.FillOctaveOrigins(ox, oy, oz, Origins);
        }

        internal bool HasCompiledPointsKernel
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Graph._planarPointsKernel is not null || Graph._pointsKernel is not null;
        }

        internal bool HasCompiledBrick64Kernel
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Graph._brick64Kernel is not null;
        }

        internal bool HasCompiledIntervalBrick64Kernel
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Graph._intervalBrick64Kernel is not null;
        }

        internal bool HasCompiledGridRowKernel
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Graph._gridRowKernel is not null;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal unsafe void EvaluateCompiledBrick64Avx2(
            float bx0, float by0, float bz0, float vStep, float** extraCol16Ptrs, float* out64)
        {
            fixed (GraphOctaveTemplate* pTemplates = Graph._octaves)
            fixed (OctaveOrigin* pOrigins = Origins)
            {
                Graph._brick64Kernel!(pTemplates, pOrigins, OriginXf, OriginYf, OriginZf, bx0, by0, bz0, vStep, extraCol16Ptrs, out64);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal unsafe void EvaluateCompiledIntervalBrick64Avx2(
            float bx0, float by0, float bz0, float childStep, float extent,
            float** extraColMin16Ptrs, float** extraColMax16Ptrs,
            float* outLo64, float* outHi64)
        {
            fixed (GraphOctaveTemplate* pTemplates = Graph._octaves)
            fixed (OctaveOrigin* pOrigins = Origins)
            {
                Graph._intervalBrick64Kernel!(
                    pTemplates, pOrigins, OriginXf, OriginYf, OriginZf,
                    bx0, by0, bz0, childStep, extent,
                    extraColMin16Ptrs, extraColMax16Ptrs, outLo64, outHi64);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal unsafe void EvaluateCompiledPointsAvx2(float** planarInPtrs, float* singleOutPtr, int vectorCount)
        {
            fixed (OctaveOrigin* pOrigins = Origins)
            {
                if (Graph._planarPointsKernel is { } planarKernel)
                    planarKernel(pOrigins, OriginXf, OriginYf, OriginZf, planarInPtrs, singleOutPtr, vectorCount);
                else
                    Graph._pointsKernel!(pOrigins, OriginXf, OriginYf, OriginZf, planarInPtrs, null, null, singleOutPtr, vectorCount);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal unsafe void EvaluateCompiledGridRowAvx2(
            float lxStart, float step, float ly, float lz, float** planarOutPtrs, int vectorCount)
        {
            fixed (OctaveOrigin* pOrigins = Origins)
            {
                Graph._gridRowKernel!(pOrigins, OriginXf, OriginYf, OriginZf, lxStart, step, ly, lz, null, planarOutPtrs, null, vectorCount);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void EvaluateIntervalsCore(ReadOnlySpan<FloatInterval> localInputs, Span<FloatInterval> regs) =>
            Graph.EvaluateIntervalsStatic(Origins, OriginXf, OriginYf, OriginZf, localInputs, regs);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void EvaluateAvx2(ReadOnlySpan<Vector256<float>> inputs, Span<Vector256<float>> regs) =>
            Graph.EvaluateAvx2Core(Origins, OriginXf, OriginYf, OriginZf, inputs, regs);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void EvaluateGeneric<TOps, TF, TI>(ReadOnlySpan<TF> inputs, Span<TF> regs)
            where TOps : ISimdOps2<TF, TI>
            where TF : struct
            where TI : struct =>
            Graph.EvaluateGenericCore<TOps, TF, TI>(Origins, OriginXf, OriginYf, OriginZf, inputs, regs);
    }
}
