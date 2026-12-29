using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.FastNoise2.Internal;

namespace Tedd.FastNoise2.Procedural;

/// <summary>
/// Immutable compiled procedural DAG supporting chunk-local pure-<c>float32</c> SIMD execution,
/// automatic spatial <see cref="FloatInterval"/> range-bound propagation for top-down tree pruning,
/// and GPU GLSL code generation.
/// </summary>
public sealed class CompiledGraph2
{
    internal readonly struct FlatInst
    {
        public readonly GraphOp2 Op;
        public readonly NoiseType2 NoiseType;
        public readonly FractalType2 FractalType;
        public readonly short A;
        public readonly short B;
        public readonly short C;
        public readonly short InputIndex;
        public readonly float Constant;
        public readonly float ErosionStrength;
        public readonly ulong SkipWhenAllZero;
        public readonly ulong SkipWhenAllNonZero;

        public FlatInst(GraphNode2 n, ulong skipZero, ulong skipNonZero)
        {
            Op = n.Op;
            A = (short)n.A;
            B = (short)n.B;
            C = (short)n.C;
            InputIndex = (short)n.InputIndex;
            Constant = n.Constant;
            SkipWhenAllZero = skipZero;
            SkipWhenAllNonZero = skipNonZero;
            if (n.Noise is { } s)
            {
                NoiseType = s.NoiseType;
                FractalType = s.FractalType;
                ErosionStrength = s.ErosionStrength;
            }
            else
            {
                NoiseType = default;
                FractalType = default;
                ErosionStrength = 0f;
            }
        }
    }

    private readonly GraphNode2[] _nodes;
    private readonly FlatInst[] _flat;
    private readonly int[] _outputs;

    internal CompiledGraph2(GraphNode2[] nodes, int[] outputs, int inputCount)
    {
        _nodes = nodes;
        _outputs = outputs;
        InputCount = inputCount;
        _flat = BuildFlatInstructions(nodes, outputs);
    }

    private static FlatInst[] BuildFlatInstructions(GraphNode2[] nodes, int[] outputs)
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
            flat[i] = new FlatInst(nodes[i], skipZero[i], skipNonZero[i]);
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

    private static FastNoiseGenerator2 CreateGeneratorFromSpec(in GraphNoiseSpec2 spec) => new(spec.Seed)
    {
        NoiseType = spec.NoiseType,
        FractalType = spec.FractalType,
        OctaveRotation = spec.OctaveRotation,
        Frequency = spec.Frequency,
        Octaves = Math.Max(1, spec.ActiveOctaves),
        Lacunarity = spec.Lacunarity,
        Gain = spec.Gain,
        ErosionStrength = spec.ErosionStrength,
        Lod = LodPolicy2.Disabled // Already LOD-resolved in GraphNoiseSpec2!
    };

    /// <summary>
    /// Prepares chunk-relative <c>float32</c> octave frames anchored at <c>(worldOriginX, worldOriginY, worldOriginZ)</c>
    /// so subsequent SIMD and scalar evaluations inside that chunk run in pure <c>float32</c> without <c>double</c> overhead.
    /// </summary>
    internal ChunkGraphContext CreateChunkContext(double worldOriginX, double worldOriginY, double worldOriginZ) =>
        new(this, worldOriginX, worldOriginY, worldOriginZ);

    /// <summary>Evaluates the graph at a single point in world coordinates.</summary>
    public void Evaluate(ReadOnlySpan<double> inputs, Span<float> outputs)
    {
        if (inputs.Length < InputCount)
            throw new ArgumentException($"Expected at least {InputCount} inputs.", nameof(inputs));
        if (outputs.Length < _outputs.Length)
            throw new ArgumentException($"Expected at least {_outputs.Length} outputs.", nameof(outputs));

        double ox = inputs.Length > 0 ? inputs[0] : 0.0;
        double oy = inputs.Length > 1 ? inputs[1] : 0.0;
        double oz = inputs.Length > 2 ? inputs[2] : 0.0;
        var ctx = CreateChunkContext(ox, oy, oz);

        Span<float> localIn = stackalloc float[Math.Max(3, InputCount)];
        localIn[0] = 0f;
        localIn[1] = 0f;
        localIn[2] = 0f;
        for (int i = 3; i < InputCount; i++)
            localIn[i] = (float)inputs[i];

        Span<float> regs = stackalloc float[_nodes.Length];
        ctx.EvaluateGeneric<ScalarOps2, float, int>(localIn, regs);
        for (int i = 0; i < _outputs.Length; i++)
            outputs[i] = regs[_outputs[i]];
    }

    /// <summary>
    /// Propagates guaranteed <see cref="FloatInterval"/> min/max bounds through every node of the graph over a spatial box.
    /// </summary>
    /// <remarks>
    /// <paramref name="localInputIntervals"/> channels <c>0..min(2, InputCount-1)</c> hold chunk-local coordinate intervals
    /// <c>[lx .. lx + extent]</c> relative to <c>(worldOriginX, worldOriginY, worldOriginZ)</c>; channels <c>3+</c> hold
    /// pre-evaluated auxiliary/column intervals. When an output interval satisfies <c>Min == Max</c>, the output is
    /// mathematically proven constant across the entire box.
    /// </remarks>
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

        Span<FloatInterval> regs = _nodes.Length <= 256
            ? stackalloc FloatInterval[_nodes.Length]
            : new FloatInterval[_nodes.Length];

        var ctx = CreateChunkContext(worldOriginX, worldOriginY, worldOriginZ);
        ctx.EvaluateIntervalsCore(localInputIntervals, regs);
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

    internal static FloatInterval EvaluateFramesBounds2D(
        ReadOnlySpan<OctaveFrame2D> frames, in GraphNoiseSpec2 spec, float lcx, float lcy, float boxSpan)
    {
        if (frames.IsEmpty)
            return new FloatInterval(0f, 0f);

        float radius = boxSpan * 0.70710678f;
        float hardAmp = FastKernels2.HardMaxAmplitude2D(spec.NoiseType);
        float hardLip = FastKernels2.HardLipschitz2D(spec.NoiseType);
        FloatInterval total = new(0f, 0f);

        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            float swing = hardLip * f.Frequency * radius;
            FloatInterval raw;
            if (swing >= hardAmp)
            {
                raw = new FloatInterval(-hardAmp, hardAmp);
            }
            else
            {
                float ux = !f.IsRotated ? MathF.FusedMultiplyAdd(lcx, f.M00, f.FracX)
                    : MathF.FusedMultiplyAdd(lcx, f.M00, MathF.FusedMultiplyAdd(lcy, f.M01, f.FracX));
                float uy = !f.IsRotated ? MathF.FusedMultiplyAdd(lcy, f.M11, f.FracY)
                    : MathF.FusedMultiplyAdd(lcx, f.M10, MathF.FusedMultiplyAdd(lcy, f.M11, f.FracY));
                float cVal = spec.NoiseType switch
                {
                    NoiseType2.Gradient => FastKernels2.SampleGradient2<ScalarOps2, float, int>(f.Seed, f.BasePrimedX, f.BasePrimedY, ux, uy, f.UseHermite),
                    NoiseType2.Simplex => FastKernels2.SampleSimplex2<ScalarOps2, float, int>(f.Seed, f.BasePrimedX, f.BasePrimedY, ux, uy),
                    NoiseType2.Value => FastKernels2.SampleValue2<ScalarOps2, float, int>(f.Seed, f.BasePrimedX, f.BasePrimedY, ux, uy),
                    NoiseType2.Cellular => FastKernels2.SampleCellular2<ScalarOps2, float, int>(f.Seed, f.BasePrimedX, f.BasePrimedY, ux, uy),
                    _ => 0f
                };
                raw = new FloatInterval(MathF.Max(-hardAmp, cVal - swing), MathF.Min(hardAmp, cVal + swing));
            }
            total += ShapeUnshapedInterval(raw, spec.FractalType, o > 0, f.Amplitude);
        }

        float pad = 2e-4f + MathF.Max(MathF.Abs(total.Min), MathF.Abs(total.Max)) * 1e-4f;
        return new FloatInterval(total.Min - pad, total.Max + pad);
    }

    internal static FloatInterval EvaluateFramesBounds3D(
        ReadOnlySpan<OctaveFrame3D> frames, in GraphNoiseSpec2 spec, float lcx, float lcy, float lcz, float boxSpan) =>
        EvaluateFramesBounds3D(frames, spec.NoiseType, spec.FractalType, spec.ErosionStrength, lcx, lcy, lcz, boxSpan);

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
        // Rigorous Gershgorin upper bound on 0.5 * ||Hessian||_2 in lattice space for 2nd-order Taylor remainder:
        float halfHessian = noiseType switch
        {
            NoiseType2.Gradient => 32.0f,
            NoiseType2.Simplex => 44.0f,
            NoiseType2.Value => 12.0f,
            _ => 0f
        };
        float simplexFacePad = noiseType == NoiseType2.Simplex ? 1.5e-4f : 0f;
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
                float taylorSwing = (MathF.Abs(wx) + MathF.Abs(wy) + MathF.Abs(wz)) * halfSide + quadRem + simplexFacePad;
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

    internal sealed class ChunkGraphContext
    {
        public readonly CompiledGraph2 Graph;
        public readonly OctaveFrame2D[]?[] Frames2D;
        public readonly OctaveFrame3D[]?[] Frames3D;
        public readonly float OriginXf, OriginYf, OriginZf;

        public ChunkGraphContext(CompiledGraph2 graph, double ox, double oy, double oz)
        {
            Graph = graph;
            OriginXf = (float)ox;
            OriginYf = (float)oy;
            OriginZf = (float)oz;
            var nodes = graph._nodes;
            Frames2D = new OctaveFrame2D[]?[nodes.Length];
            Frames3D = new OctaveFrame3D[]?[nodes.Length];

            for (int i = 0; i < nodes.Length; i++)
            {
                var n = nodes[i];
                if (n.Op == GraphOp2.Noise2D)
                {
                    var spec = n.Noise!.Value;
                    double ax = ResolveAxisOrigin(nodes[n.A], ox, oy, oz);
                    double ay = ResolveAxisOrigin(nodes[n.B], ox, oy, oz);
                    Frames2D[i] = BuildSpecFrames2D(in spec, ax, ay);
                }
                else if (n.Op == GraphOp2.Noise3D)
                {
                    var spec = n.Noise!.Value;
                    double ax = ResolveAxisOrigin(nodes[n.A], ox, oy, oz);
                    double ay = ResolveAxisOrigin(nodes[n.B], ox, oy, oz);
                    double az = ResolveAxisOrigin(nodes[n.C], ox, oy, oz);
                    Frames3D[i] = BuildSpecFrames3D(in spec, ax, ay, az);
                }
            }
        }

        private static double ResolveAxisOrigin(GraphNode2 coordNode, double ox, double oy, double oz)
        {
            if (coordNode.Op == GraphOp2.Input)
            {
                return coordNode.InputIndex switch
                {
                    0 => ox,
                    1 => oy,
                    2 => oz,
                    _ => 0.0
                };
            }
            return 0.0;
        }

        internal static OctaveFrame2D[] BuildSpecFrames2D(in GraphNoiseSpec2 spec, double ox, double oy)
        {
            if (spec.LastOctaveFade <= 0f && spec.ActiveOctaves <= 1)
                return Array.Empty<OctaveFrame2D>();
            var arr = new OctaveFrame2D[spec.ActiveOctaves];
            bool rot = spec.OctaveRotation == OctaveRotationMode.RotateOctaves && spec.FractalType != FractalType2.None;
            float amp = spec.FractalBounding;
            double freq = spec.Frequency;
            for (int o = 0; o < spec.ActiveOctaves; o++)
            {
                float oa = (o == spec.ActiveOctaves - 1) ? amp * spec.LastOctaveFade : amp;
                arr[o] = OctaveFrame2D.Create(spec.Seed, o, freq, oa, ox, oy, rot, spec.NoiseType);
                freq *= spec.Lacunarity;
                amp *= spec.Gain;
            }
            return arr;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void EvaluateIntervalsCore(ReadOnlySpan<FloatInterval> localInputs, Span<FloatInterval> regs)
        {
            var flat = Graph._flat;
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
                            float baseF = n.InputIndex == 0 ? OriginXf : (n.InputIndex == 1 ? OriginYf : OriginZf);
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
                        var spec = Graph._nodes[i].Noise!.Value;
                        var ia = (flat[n.A].Op == GraphOp2.Input && flat[n.A].InputIndex < 3) ? localInputs[flat[n.A].InputIndex] : regs[n.A];
                        var ib = (flat[n.B].Op == GraphOp2.Input && flat[n.B].InputIndex < 3) ? localInputs[flat[n.B].InputIndex] : regs[n.B];
                        res = EvaluateFramesBounds2D(Frames2D[i]!, in spec, 0.5f * (ia.Min + ia.Max), 0.5f * (ib.Min + ib.Max), MathF.Max(ia.Span, ib.Span));
                        break;
                    }
                    default: // Noise3D
                    {
                        var ia = (flat[n.A].Op == GraphOp2.Input && flat[n.A].InputIndex < 3) ? localInputs[flat[n.A].InputIndex] : regs[n.A];
                        var ib = (flat[n.B].Op == GraphOp2.Input && flat[n.B].InputIndex < 3) ? localInputs[flat[n.B].InputIndex] : regs[n.B];
                        var ic = (flat[n.C].Op == GraphOp2.Input && flat[n.C].InputIndex < 3) ? localInputs[flat[n.C].InputIndex] : regs[n.C];
                        res = EvaluateFramesBounds3D(Frames3D[i]!, n.NoiseType, n.FractalType, n.ErosionStrength,
                            0.5f * (ia.Min + ia.Max), 0.5f * (ib.Min + ib.Max), 0.5f * (ic.Min + ic.Max),
                            MathF.Max(ia.Span, MathF.Max(ib.Span, ic.Span)));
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

        /// <summary>Flat non-recursive <see cref="Vector256{T}"/> AVX2+FMA evaluation with precomputed 8-lane <c>vmovmskps</c> skip bitmasks.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void EvaluateAvx2(ReadOnlySpan<Vector256<float>> inputs, Span<Vector256<float>> regs)
        {
            var flat = Graph._flat;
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
                            0 => Avx.Add(Vector256.Create(OriginXf), inputs[0]),
                            1 => Avx.Add(Vector256.Create(OriginYf), inputs[1]),
                            2 => Avx.Add(Vector256.Create(OriginZf), inputs[2]),
                            _ => inputs[n.InputIndex]
                        };
                        break;
                    case GraphOp2.Add: res = Avx.Add(regs[n.A], regs[n.B]); break;
                    case GraphOp2.Subtract: res = Avx.Subtract(regs[n.A], regs[n.B]); break;
                    case GraphOp2.Multiply: res = Avx.Multiply(regs[n.A], regs[n.B]); break;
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
                        var f2 = Frames2D[i]!;
                        Vector256<float> cx = (flat[n.A].Op == GraphOp2.Input && flat[n.A].InputIndex < 3) ? inputs[flat[n.A].InputIndex] : regs[n.A];
                        Vector256<float> cy = (flat[n.B].Op == GraphOp2.Input && flat[n.B].InputIndex < 3) ? inputs[flat[n.B].InputIndex] : regs[n.B];
                        res = f2.Length == 0 ? zero : Avx2Kernels2.EvaluateFrames2D(f2, n.NoiseType, n.FractalType, cx, cy);
                        break;
                    }
                    default: // Noise3D
                    {
                        var f3 = Frames3D[i]!;
                        Vector256<float> cx = (flat[n.A].Op == GraphOp2.Input && flat[n.A].InputIndex < 3) ? inputs[flat[n.A].InputIndex] : regs[n.A];
                        Vector256<float> cy = (flat[n.B].Op == GraphOp2.Input && flat[n.B].InputIndex < 3) ? inputs[flat[n.B].InputIndex] : regs[n.B];
                        Vector256<float> cz = (flat[n.C].Op == GraphOp2.Input && flat[n.C].InputIndex < 3) ? inputs[flat[n.C].InputIndex] : regs[n.C];
                        if (f3.Length == 0)
                        {
                            res = zero;
                        }
                        else if (n.ErosionStrength > 0f)
                        {
                            res = EvalErosionFallback(f3, n.NoiseType, n.FractalType, n.ErosionStrength, cx, cy, cz);
                        }
                        else
                        {
                            res = Avx2Kernels2.EvaluateFrames3D(f3, n.NoiseType, n.FractalType, cx, cy, cz);
                        }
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

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static Vector256<float> EvalErosionFallback(
            OctaveFrame3D[] f3, NoiseType2 nt, FractalType2 ft, float erosion,
            Vector256<float> cx, Vector256<float> cy, Vector256<float> cz)
        {
            Vector<float> vx = cx.AsVector(), vy = cy.AsVector(), vz = cz.AsVector();
            FastNoiseGenerator2.EvaluateFrames3DWithDeriv<VectorOps2, Vector<float>, Vector<int>>(
                f3, nt, ft, erosion, vx, vy, vz, out Vector<float> vRes, out _, out _, out _);
            return vRes.AsVector256();
        }

        internal static OctaveFrame3D[] BuildSpecFrames3D(in GraphNoiseSpec2 spec, double ox, double oy, double oz)
        {
            if (spec.LastOctaveFade <= 0f && spec.ActiveOctaves <= 1)
                return Array.Empty<OctaveFrame3D>();
            var arr = new OctaveFrame3D[spec.ActiveOctaves];
            bool rot = spec.OctaveRotation == OctaveRotationMode.RotateOctaves && spec.FractalType != FractalType2.None;
            float amp = spec.FractalBounding;
            double freq = spec.Frequency;
            for (int o = 0; o < spec.ActiveOctaves; o++)
            {
                float oa = (o == spec.ActiveOctaves - 1) ? amp * spec.LastOctaveFade : amp;
                arr[o] = OctaveFrame3D.Create(spec.Seed, o, freq, oa, ox, oy, oz, rot, spec.NoiseType);
                freq *= spec.Lacunarity;
                amp *= spec.Gain;
            }
            return arr;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void EvaluateGeneric<TOps, TF, TI>(ReadOnlySpan<TF> inputs, Span<TF> regs)
            where TOps : ISimdOps2<TF, TI>
            where TF : struct
            where TI : struct
        {
            var nodes = Graph._nodes;
            TF zero = TOps.F(0f);
            TF one = TOps.F(1f);

            for (int i = 0; i < nodes.Length; i++)
            {
                var n = nodes[i];
                switch (n.Op)
                {
                    case GraphOp2.Constant:
                        regs[i] = TOps.F(n.Constant);
                        break;
                    case GraphOp2.Input:
                        regs[i] = n.InputIndex switch
                        {
                            0 => TOps.Add(TOps.F(OriginXf), inputs[0]),
                            1 => TOps.Add(TOps.F(OriginYf), inputs[1]),
                            2 => TOps.Add(TOps.F(OriginZf), inputs[2]),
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
                        var spec = n.Noise!.Value;
                        var f2 = Frames2D[i]!;
                        TF cx = (nodes[n.A].Op == GraphOp2.Input && nodes[n.A].InputIndex < 3) ? inputs[nodes[n.A].InputIndex] : regs[n.A];
                        TF cy = (nodes[n.B].Op == GraphOp2.Input && nodes[n.B].InputIndex < 3) ? inputs[nodes[n.B].InputIndex] : regs[n.B];
                        regs[i] = f2.Length == 0
                            ? zero
                            : FastNoiseGenerator2.EvaluateFrames2D<TOps, TF, TI>(f2, spec.NoiseType, spec.FractalType, cx, cy);
                        break;
                    }
                    case GraphOp2.Noise3D:
                    {
                        var spec = n.Noise!.Value;
                        var f3 = Frames3D[i]!;
                        TF cx = (nodes[n.A].Op == GraphOp2.Input && nodes[n.A].InputIndex < 3) ? inputs[nodes[n.A].InputIndex] : regs[n.A];
                        TF cy = (nodes[n.B].Op == GraphOp2.Input && nodes[n.B].InputIndex < 3) ? inputs[nodes[n.B].InputIndex] : regs[n.B];
                        TF cz = (nodes[n.C].Op == GraphOp2.Input && nodes[n.C].InputIndex < 3) ? inputs[nodes[n.C].InputIndex] : regs[n.C];
                        if (f3.Length == 0)
                        {
                            regs[i] = zero;
                        }
                        else if (spec.ErosionStrength > 0f)
                        {
                            FastNoiseGenerator2.EvaluateFrames3DWithDeriv<TOps, TF, TI>(
                                f3, spec.NoiseType, spec.FractalType, spec.ErosionStrength,
                                cx, cy, cz, out regs[i], out _, out _, out _);
                        }
                        else
                        {
                            regs[i] = FastNoiseGenerator2.EvaluateFrames3D<TOps, TF, TI>(
                                f3, spec.NoiseType, spec.FractalType, cx, cy, cz);
                        }
                        break;
                    }
                }
            }
        }
    }
}
