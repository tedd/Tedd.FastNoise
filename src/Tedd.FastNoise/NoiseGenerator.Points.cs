using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.FastNoise.Internal;
using Tedd.FastNoise.Internal.Kernels;

namespace Tedd.FastNoise;

public sealed partial class NoiseGenerator
{
    /// <summary>Samples the noise at many independent 2D points in one call.</summary>
    /// <param name="x">World X of every point.</param>
    /// <param name="y">World Y of every point. Must be as long as <paramref name="x"/>.</param>
    /// <param name="destination">Receives one value per point, in input order. May be longer.</param>
    /// <param name="backend">
    /// <see cref="NoiseBackend.Scalar"/> forces the portable path; every other value uses SIMD on
    /// the calling thread where available. Point batches are never partitioned across cores or
    /// sent to an accelerator: they exist for callers whose batches are small and frequent.
    /// </param>
    /// <remarks>
    /// Every output is bit-identical to <see cref="GetNoise(float, float)"/> for the same
    /// coordinates, on every backend. As with single-point sampling, <see cref="Lod"/> is not
    /// consulted: there is no sample spacing to reason about.
    /// </remarks>
    /// <exception cref="ArgumentException">The coordinate spans differ in length, or <paramref name="destination"/> is too small.</exception>
    public void GetNoise(
        ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> destination, NoiseBackend backend = NoiseBackend.Auto)
    {
        ValidatePoints(x.Length, y.Length, x.Length, destination.Length);

        if (_noiseType == NoiseType.OpenSimplex2S)
        {
            FastNoiseLiteCore core = Core();
            if (UseWidePoints(backend) && Avx2.IsSupported && Vector<float>.Count == 8
                && _fractalType is FractalType.None or FractalType.FBm or FractalType.Ridged or FractalType.PingPong)
            {
                PointFill.OpenSimplex2SPoints2(core, BuildFractalConfig(), _seed, _frequency, _octaves, x, y, destination.Slice(0, x.Length));
                return;
            }

            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = core.GetNoise(x[i], y[i]);
            }

            return;
        }

        KernelConfig kernel = BuildKernelConfig();
        FractalConfig fractal = BuildFractalConfig();
        Span<float> output = destination.Slice(0, x.Length);

        if (UseWidePoints(backend))
        {
            PointFill.Points2<VectorOps, Vector<float>, Vector<int>>(kernel, fractal, _seed, _frequency, _octaves, x, y, output);
        }
        else
        {
            PointFill.Points2<ScalarOps, float, int>(kernel, fractal, _seed, _frequency, _octaves, x, y, output);
        }
    }

    /// <summary>Samples the noise at many independent 3D points in one call.</summary>
    /// <param name="x">World X of every point.</param>
    /// <param name="y">World Y of every point. Must be as long as <paramref name="x"/>.</param>
    /// <param name="z">World Z of every point. Must be as long as <paramref name="x"/>.</param>
    /// <param name="destination">Receives one value per point, in input order. May be longer.</param>
    /// <param name="backend">
    /// <see cref="NoiseBackend.Scalar"/> forces the portable path; every other value uses SIMD on
    /// the calling thread where available. Point batches are never partitioned across cores or
    /// sent to an accelerator: they exist for callers whose batches are small and frequent.
    /// </param>
    /// <remarks>
    /// <para>
    /// Every output is bit-identical to <see cref="GetNoise(float, float, float)"/> for the same
    /// coordinates, on every backend. As with single-point sampling, <see cref="Lod"/> is not
    /// consulted: there is no sample spacing to reason about.
    /// </para>
    /// <para>
    /// Use this where the points do not form a regular grid, or where they must match coordinates
    /// the caller computes with its own arithmetic: a voxel run along an arbitrary axis, a scaled
    /// axis, positions converted from integers. A <see cref="GridRegion3D"/> fill derives its
    /// coordinates from an origin and a step and remains the better choice for whole volumes.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">The coordinate spans differ in length, or <paramref name="destination"/> is too small.</exception>
    public unsafe void GetNoise(
        ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z, Span<float> destination,
        NoiseBackend backend = NoiseBackend.Auto)
    {
        ValidatePoints(x.Length, y.Length, z.Length, destination.Length);

        if (_noiseType == NoiseType.OpenSimplex2S)
        {
            FastNoiseLiteCore core = Core();
            if (UseWidePoints(backend) && Avx2.IsSupported && Vector<float>.Count == 8
                && _fractalType is FractalType.None or FractalType.FBm or FractalType.Ridged or FractalType.PingPong)
            {
                PointFill.OpenSimplex2SPoints3(core, BuildKernelConfig(), BuildFractalConfig(), _seed, _frequency, _octaves, x, y, z, destination.Slice(0, x.Length));
                return;
            }

            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = core.GetNoise(x[i], y[i], z[i]);
            }

            return;
        }

        KernelConfig kernel = BuildKernelConfig();
        FractalConfig fractal = BuildFractalConfig();
        Span<float> output = destination.Slice(0, x.Length);

        if (UseWidePoints(backend))
        {
            if (backend == NoiseBackend.Parallel
                && x.Length >= ParallelThreshold
                && x.Length >= Vector<float>.Count * 2
                && HardwareTopology.Current.TotalLogicalThreads > 1
                && !x.Overlaps(output) && !y.Overlaps(output) && !z.Overlaps(output))
            {
                Points3Parallel(kernel, fractal, _seed, _frequency, _octaves, x, y, z, output);
                return;
            }

            if (_noiseType == NoiseType.OpenSimplex2)
            {
                if (Avx.IsSupported && Vector<float>.Count == Vector256<float>.Count &&
                    x.Length > 0 && x.Length < Vector256<float>.Count)
                {
                    ShortOpenSimplex3(kernel, fractal, _seed, _frequency, _octaves, x, y, z, output);
                    return;
                }

                PointFill.OpenSimplexPoints3(kernel, fractal, _seed, _frequency, _octaves, x, y, z, output);
            }
            else
            {
                PointFill.Points3<VectorOps, Vector<float>, Vector<int>>(kernel, fractal, _seed, _frequency, _octaves, x, y, z, output);
            }
        }
        else
        {
            PointFill.Points3<ScalarOps, float, int>(kernel, fractal, _seed, _frequency, _octaves, x, y, z, output);
        }
    }

    private unsafe struct Points3State
    {
        public KernelConfig Kernel;
        public FractalConfig Fractal;
        public float* X;
        public float* Y;
        public float* Z;
        public float* Destination;
        public int Seed;
        public float Frequency;
        public int Octaves;
        public int Lanes;
        public int TotalGroups;
        public int Count;
    }

    private static unsafe void ExecutePoints3Groups(object? _, nint statePtr, int firstGroup, int groupCount)
    {
        ref Points3State s = ref *(Points3State*)statePtr;
        int first = firstGroup * s.Lanes;
        int len = (firstGroup + groupCount == s.TotalGroups) ? (s.Count - first) : (groupCount * s.Lanes);
        ReadOnlySpan<float> sx = new(s.X + first, len);
        ReadOnlySpan<float> sy = new(s.Y + first, len);
        ReadOnlySpan<float> sz = new(s.Z + first, len);
        Span<float> dst = new(s.Destination + first, len);

        if (s.Kernel.NoiseType == NoiseType.OpenSimplex2)
        {
            PointFill.OpenSimplexPoints3(s.Kernel, s.Fractal, s.Seed, s.Frequency, s.Octaves, sx, sy, sz, dst);
        }
        else
        {
            PointFill.Points3<VectorOps, Vector<float>, Vector<int>>(s.Kernel, s.Fractal, s.Seed, s.Frequency, s.Octaves, sx, sy, sz, dst);
        }
    }

    private static unsafe void Points3Parallel(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency, int octaves,
        ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z, Span<float> destination)
    {
        int lanes = Vector<float>.Count;
        int groups = x.Length / lanes;
        long workUnits = (long)x.Length * NoiseWorkPool.EstimateKernelCost(kernel.NoiseType, fractal.Type == FractalType.None ? 1 : octaves, is3D: true);

        fixed (float* px = x, py = y, pz = z, pd = destination)
        {
            Points3State state = new()
            {
                Kernel = kernel,
                Fractal = fractal,
                X = px,
                Y = py,
                Z = pz,
                Destination = pd,
                Seed = seed,
                Frequency = frequency,
                Octaves = octaves,
                Lanes = lanes,
                TotalGroups = groups,
                Count = x.Length,
            };

            NoiseWorkPool.Execute(groups, workUnits, &ExecutePoints3Groups, null, (nint)(&state));
        }
    }

    /// <summary>Whether a point batch runs on the wide kernels.</summary>
    private static bool UseWidePoints(NoiseBackend backend)
        => backend != NoiseBackend.Scalar && Vector.IsHardwareAccelerated && Vector<float>.Count > 1;

    private static void ValidatePoints(int x, int y, int z, int destination)
    {
        if (y != x || z != x)
        {
            throw new ArgumentException("Every coordinate span must hold the same number of points.");
        }

        if (destination < x)
        {
            throw new ArgumentException("The destination is too small for the supplied points.", nameof(destination));
        }
    }

    // The caller guarantees 1..7 points. Masked lanes neither read past a coordinate
    // slice nor overwrite the next field in a shared output buffer.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe void ShortOpenSimplex3(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency, int octaves,
        ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z, Span<float> destination)
    {
        Vector256<float> mask = Vector256.LessThan(Vector256<int>.Indices, Vector256.Create(x.Length)).AsSingle();
        Vector<float> vx, vy, vz;
        fixed (float* px = x, py = y, pz = z)
        {
            vx = Avx.MaskLoad(px, mask).AsVector();
            vy = Avx.MaskLoad(py, mask).AsVector();
            vz = Avx.MaskLoad(pz, mask).AsVector();
        }

        NoisePipeline.Transform3<VectorOps, Vector<float>, Vector<int>>(kernel.Transform3D, frequency, ref vx, ref vy, ref vz);
        Vector<float> value = FractalKernel.OpenSimplex3<ProceduralVectorOps, Vector<float>, Vector<int>>(
            kernel, fractal, seed, vx, vy, vz, octaves, 1f);

        fixed (float* output = destination)
        {
            Avx.MaskStore(output, mask, value.AsVector256());
        }
    }
}
