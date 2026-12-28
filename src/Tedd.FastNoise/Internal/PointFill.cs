using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using Tedd.FastNoise.Internal.Kernels;

namespace Tedd.FastNoise.Internal;

/// <summary>
/// Bulk sampling at caller-supplied coordinates rather than over a regular grid.
/// </summary>
internal static class PointFill
{
    /// <summary>Samples 2D noise at each coordinate pair.</summary>
    public static void Points2<TOps, TF, TI>(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        Span<float> destination)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        switch (kernel.NoiseType)
        {
            case NoiseType.OpenSimplex2:
                Points2Core<TOps, TF, TI, OpenSimplex2Policy2D<TOps, TF, TI>>(default, kernel, fractal, seed, frequency, octaves, x, y, destination);
                break;
            case NoiseType.Perlin:
                Points2Core<TOps, TF, TI, PerlinPolicy2D<TOps, TF, TI>>(default, kernel, fractal, seed, frequency, octaves, x, y, destination);
                break;
            case NoiseType.Value:
                Points2Core<TOps, TF, TI, ValuePolicy2D<TOps, TF, TI>>(default, kernel, fractal, seed, frequency, octaves, x, y, destination);
                break;
            case NoiseType.ValueCubic:
                Points2Core<TOps, TF, TI, ValueCubicPolicy2D<TOps, TF, TI>>(default, kernel, fractal, seed, frequency, octaves, x, y, destination);
                break;
            case NoiseType.Cellular:
                Points2Core<TOps, TF, TI, CellularPolicy2D<TOps, TF, TI>>(
                    new(kernel.CellularDistance, kernel.CellularReturn, kernel.CellularJitter), kernel, fractal, seed, frequency, octaves, x, y, destination);
                break;
        }
    }

    private static void Points2Core<TOps, TF, TI, TKernel>(
        TKernel kernelPolicy,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        Span<float> destination)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int count = x.Length;
        if (count < lanes)
        {
            Points2Tail(kernel, fractal, seed, frequency, octaves, x, y, destination);
            return;
        }

        int index = 0;
        while (index < count)
        {
            if (index + lanes > count)
            {
                index = count - lanes;
            }

            TF vx = TOps.Load(x.Slice(index));
            TF vy = TOps.Load(y.Slice(index));

            NoisePipeline.Transform2<TOps, TF, TI>(kernel.NoiseType, frequency, ref vx, ref vy);
            TF value = FractalKernel.Evaluate2<TOps, TF, TI, TKernel>(kernelPolicy, fractal, seed, vx, vy, octaves, 1f);

            TOps.Store(value, destination, index);
            index += lanes;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Points2Tail(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency, int octaves,
        ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> destination)
    {
        for (int i = 0; i < x.Length; i++)
        {
            float px = x[i];
            float py = y[i];
            NoisePipeline.Transform2<ScalarOps, float, int>(kernel.NoiseType, frequency, ref px, ref py);
            destination[i] = FractalKernel.Fractal2<ScalarOps, float, int>(kernel, fractal, seed, px, py, octaves, 1f);
        }
    }

    /// <summary>Samples 3D noise at each coordinate triple.</summary>
    public static void Points3<TOps, TF, TI>(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        ReadOnlySpan<float> z,
        Span<float> destination)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        switch (kernel.NoiseType)
        {
            case NoiseType.OpenSimplex2:
                Points3Core<TOps, TF, TI, OpenSimplex2Policy3D<TOps, TF, TI>>(default, kernel, fractal, seed, frequency, octaves, x, y, z, destination);
                break;
            case NoiseType.Perlin:
                Points3Core<TOps, TF, TI, PerlinPolicy3D<TOps, TF, TI>>(default, kernel, fractal, seed, frequency, octaves, x, y, z, destination);
                break;
            case NoiseType.Value:
                Points3Core<TOps, TF, TI, ValuePolicy3D<TOps, TF, TI>>(default, kernel, fractal, seed, frequency, octaves, x, y, z, destination);
                break;
            case NoiseType.ValueCubic:
                Points3Core<TOps, TF, TI, ValueCubicPolicy3D<TOps, TF, TI>>(default, kernel, fractal, seed, frequency, octaves, x, y, z, destination);
                break;
            case NoiseType.Cellular:
                Points3Core<TOps, TF, TI, CellularPolicy3D<TOps, TF, TI>>(
                    new(kernel.CellularDistance, kernel.CellularReturn, kernel.CellularJitter), kernel, fractal, seed, frequency, octaves, x, y, z, destination);
                break;
        }
    }

    private static void Points3Core<TOps, TF, TI, TKernel>(
        TKernel kernelPolicy,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        ReadOnlySpan<float> z,
        Span<float> destination)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int count = x.Length;
        if (count < lanes)
        {
            Points3Tail(kernel, fractal, seed, frequency, octaves, x, y, z, destination);
            return;
        }

        int index = 0;
        while (index < count)
        {
            if (index + lanes > count)
            {
                index = count - lanes;
            }

            TF vx = TOps.Load(x.Slice(index));
            TF vy = TOps.Load(y.Slice(index));
            TF vz = TOps.Load(z.Slice(index));

            NoisePipeline.Transform3<TOps, TF, TI>(kernel.Transform3D, frequency, ref vx, ref vy, ref vz);
            TF value = FractalKernel.Evaluate3<TOps, TF, TI, TKernel>(kernelPolicy, fractal, seed, vx, vy, vz, octaves, 1f);

            TOps.Store(value, destination, index);
            index += lanes;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Points3Tail(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency, int octaves,
        ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z, Span<float> destination)
    {
        for (int i = 0; i < x.Length; i++)
        {
            float px = x[i];
            float py = y[i];
            float pz = z[i];
            NoisePipeline.Transform3<ScalarOps, float, int>(kernel.Transform3D, frequency, ref px, ref py, ref pz);
            destination[i] = FractalKernel.Fractal3<ScalarOps, float, int>(kernel, fractal, seed, px, py, pz, octaves, 1f);
        }
    }

    /// <summary>Samples 3D OpenSimplex2 noise at each coordinate triple on the wide kernel.</summary>
    public static void OpenSimplexPoints3(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        ReadOnlySpan<float> z,
        Span<float> destination)
    {
        Points3Core<ProceduralVectorOps, Vector<float>, Vector<int>, OpenSimplex2Policy3D<ProceduralVectorOps, Vector<float>, Vector<int>>>(
            default, kernel, fractal, seed, frequency, octaves, x, y, z, destination);
    }

    /// <summary>Samples 2D OpenSimplex2S noise at each coordinate pair using AVX2.</summary>
    public static void OpenSimplex2SPoints2(
        FastNoiseLiteCore core,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        Span<float> destination)
    {
        int count = x.Length;
        OpenSimplex2SPolicy2D policy = default;
        int index = 0;
        for (; index + 8 <= count; index += 8)
        {
            Vector<float> vx = VectorOps.Load(x.Slice(index));
            Vector<float> vy = VectorOps.Load(y.Slice(index));
            NoisePipeline.Transform2<VectorOps, Vector<float>, Vector<int>>(NoiseType.OpenSimplex2S, frequency, ref vx, ref vy);
            Vector<float> value = fractal.Type switch
            {
                FractalType.FBm => FractalKernel.EvaluateFBm2<VectorOps, Vector<float>, Vector<int>, OpenSimplex2SPolicy2D>(policy, fractal, seed, vx, vy, octaves, 1f),
                FractalType.Ridged => FractalKernel.EvaluateRidged2<VectorOps, Vector<float>, Vector<int>, OpenSimplex2SPolicy2D>(policy, fractal, seed, vx, vy, octaves, 1f),
                FractalType.PingPong => FractalKernel.EvaluatePingPong2<VectorOps, Vector<float>, Vector<int>, OpenSimplex2SPolicy2D>(policy, fractal, seed, vx, vy, octaves, 1f),
                _ => policy.Sample(VectorOps.I(seed), vx, vy),
            };
            VectorOps.Store(value, destination, index);
        }

        for (; index < count; index++)
        {
            destination[index] = core.GetNoise(x[index], y[index]);
        }
    }

    /// <summary>Samples 3D OpenSimplex2S noise at each coordinate triple using AVX2.</summary>
    public static void OpenSimplex2SPoints3(
        FastNoiseLiteCore core,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        ReadOnlySpan<float> z,
        Span<float> destination)
    {
        int count = x.Length;
        OpenSimplex2SPolicy3D policy = default;
        int index = 0;
        for (; index + 8 <= count; index += 8)
        {
            Vector<float> vx = VectorOps.Load(x.Slice(index));
            Vector<float> vy = VectorOps.Load(y.Slice(index));
            Vector<float> vz = VectorOps.Load(z.Slice(index));
            NoisePipeline.Transform3<VectorOps, Vector<float>, Vector<int>>(kernel.Transform3D, frequency, ref vx, ref vy, ref vz);
            Vector<float> value = fractal.Type switch
            {
                FractalType.FBm => FractalKernel.EvaluateFBm3<VectorOps, Vector<float>, Vector<int>, OpenSimplex2SPolicy3D>(policy, fractal, seed, vx, vy, vz, octaves, 1f),
                FractalType.Ridged => FractalKernel.EvaluateRidged3<VectorOps, Vector<float>, Vector<int>, OpenSimplex2SPolicy3D>(policy, fractal, seed, vx, vy, vz, octaves, 1f),
                FractalType.PingPong => FractalKernel.EvaluatePingPong3<VectorOps, Vector<float>, Vector<int>, OpenSimplex2SPolicy3D>(policy, fractal, seed, vx, vy, vz, octaves, 1f),
                _ => policy.Sample(VectorOps.I(seed), vx, vy, vz),
            };
            VectorOps.Store(value, destination, index);
        }

        for (; index < count; index++)
        {
            destination[index] = core.GetNoise(x[index], y[index], z[index]);
        }
    }
}
