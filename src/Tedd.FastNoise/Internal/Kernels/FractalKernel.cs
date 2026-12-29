using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Tedd.FastNoise.Internal.Kernels;

/// <summary>Zero-cost static-dispatch 2D noise kernel policy (JIT-05).</summary>
internal interface INoiseKernel2D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    TF Sample(TI seed, TF x, TF y);
}

/// <summary>Zero-cost static-dispatch 3D noise kernel policy (JIT-05).</summary>
internal interface INoiseKernel3D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    TF Sample(TI seed, TF x, TF y, TF z);
}

internal readonly struct OpenSimplex2Policy2D<TOps, TF, TI> : INoiseKernel2D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y) => OpenSimplex2Kernel.Sample2<TOps, TF, TI>(seed, x, y);
}

internal readonly struct PerlinPolicy2D<TOps, TF, TI> : INoiseKernel2D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y) => PerlinKernel.Sample2<TOps, TF, TI>(seed, x, y);
}

internal readonly struct ValuePolicy2D<TOps, TF, TI> : INoiseKernel2D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y) => ValueKernel.Sample2<TOps, TF, TI>(seed, x, y);
}

internal readonly struct ValueCubicPolicy2D<TOps, TF, TI> : INoiseKernel2D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y) => ValueCubicKernel.Sample2<TOps, TF, TI>(seed, x, y);
}

internal readonly struct CellularPolicy2D<TOps, TF, TI>(
    CellularDistanceFunction distance,
    CellularReturnType returnType,
    float jitter) : INoiseKernel2D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y) => CellularKernel.Sample2<TOps, TF, TI>(seed, x, y, distance, returnType, jitter);
}

internal readonly struct OpenSimplex2Policy3D<TOps, TF, TI> : INoiseKernel3D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y, TF z) => OpenSimplex2Kernel.Sample3<TOps, TF, TI>(seed, x, y, z);
}

internal readonly struct PerlinPolicy3D<TOps, TF, TI> : INoiseKernel3D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y, TF z) => PerlinKernel.Sample3<TOps, TF, TI>(seed, x, y, z);
}

internal readonly struct ValuePolicy3D<TOps, TF, TI> : INoiseKernel3D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y, TF z) => ValueKernel.Sample3<TOps, TF, TI>(seed, x, y, z);
}

internal readonly struct ValueCubicPolicy3D<TOps, TF, TI> : INoiseKernel3D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y, TF z) => ValueCubicKernel.Sample3<TOps, TF, TI>(seed, x, y, z);
}

internal readonly struct CellularPolicy3D<TOps, TF, TI>(
    CellularDistanceFunction distance,
    CellularReturnType returnType,
    float jitter) : INoiseKernel3D<TOps, TF, TI>
    where TOps : ISimdOps<TF, TI>
    where TF : struct
    where TI : struct
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TF Sample(TI seed, TF x, TF y, TF z) => CellularKernel.Sample3<TOps, TF, TI>(seed, x, y, z, distance, returnType, jitter);
}

/// <summary>Everything the octave loop needs. Copied into fills, never mutated during one.</summary>
internal readonly struct FractalConfig
{
    /// <summary>How octaves combine, or <see cref="FractalType.None"/> for a single octave.</summary>
    public required FractalType Type { get; init; }

    /// <summary>Number of octaves at full detail. Fills may run fewer; see <c>LodPolicy</c>.</summary>
    public required int Octaves { get; init; }

    /// <summary>Frequency multiplier between octaves. 2.0 doubles the frequency each step.</summary>
    public required float Lacunarity { get; init; }

    /// <summary>Amplitude multiplier between octaves. 0.5 halves the contribution each step.</summary>
    public required float Gain { get; init; }

    /// <summary>Biases later octaves toward the peaks of earlier ones, roughening high ground and smoothing low.</summary>
    public float WeightedStrength { get; init; }

    /// <summary>Number of folds per octave for <see cref="FractalType.PingPong"/>.</summary>
    public float PingPongStrength { get; init; }

    /// <summary>
    /// Reciprocal of the summed octave amplitudes, so the result stays inside [-1, 1].
    /// </summary>
    /// <remarks>
    /// Computed from the full octave count and deliberately not recomputed when level of detail
    /// drops octaves. Renormalising would make the coarse rendering of a landscape a different
    /// height from the fine one -- terrain would visibly breathe as you flew toward it.
    /// </remarks>
    public required float Bounding { get; init; }
}

/// <summary>
/// The octave loop: sample the base noise repeatedly at rising frequency and falling amplitude.
/// </summary>
/// <remarks>
/// Ported from FastNoiseLite 1.1.1 by Jordan Peck (MIT); see THIRD-PARTY-NOTICES.md.
/// The small inconsistencies between the 2D and 3D weighting are the reference's, kept for
/// compatibility rather than tidied.
/// </remarks>
[SkipLocalsInit]
internal static class FractalKernel
{
    /// <summary>Runs <paramref name="octaves"/> octaves in 2D using a statically-dispatched kernel policy.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF Evaluate2<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
    {
        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            TF single = kernel.Sample(TOps.I(seed), x, y);
            TF shaped = fractal.Type == FractalType.None ? single : ShapeSingle<TOps, TF, TI>(fractal, single);
            return lastOctaveFade == 1f ? shaped : TOps.Mul(shaped, TOps.F(lastOctaveFade));
        }

        return fractal.Type switch
        {
            FractalType.Ridged => EvaluateRidged2<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, octaves, lastOctaveFade),
            FractalType.PingPong => EvaluatePingPong2<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, octaves, lastOctaveFade),
            _ => EvaluateFBm2<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, octaves, lastOctaveFade),
        };
    }

    /// <summary>Runs <paramref name="octaves"/> octaves in 3D using a statically-dispatched kernel policy.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF Evaluate3<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
    {
        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            TF single = kernel.Sample(TOps.I(seed), x, y, z);
            TF shaped = fractal.Type == FractalType.None ? single : ShapeSingle<TOps, TF, TI>(fractal, single);
            return lastOctaveFade == 1f ? shaped : TOps.Mul(shaped, TOps.F(lastOctaveFade));
        }

        return fractal.Type switch
        {
            FractalType.Ridged => EvaluateRidged3<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade),
            FractalType.PingPong => EvaluatePingPong3<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade),
            _ => EvaluateFBm3<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade),
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF EvaluateFBm2<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
    {
        TF sum = TOps.F(0f);
        TF amp = TOps.F(fractal.Bounding);
        TF lacunarity = TOps.F(fractal.Lacunarity);
        TF gain = TOps.F(fractal.Gain);
        float weightedStrength = fractal.WeightedStrength;
        TF weighted = TOps.F(weightedStrength);
        TF one = TOps.F(1f);
        TF two = TOps.F(2f);
        TF half = TOps.F(0.5f);
        TI seedVec = TOps.I(seed);
        TI iOne = TOps.I(1);
        int last = octaves - 1;

        for (int octave = 0; ; octave++)
        {
            if (lastOctaveFade != 1f && octave == last)
            {
                amp = TOps.Mul(amp, TOps.F(lastOctaveFade));
            }

            TF noise = kernel.Sample(seedVec, x, y);
            sum = TOps.Add(sum, TOps.Mul(noise, amp));

            if (octave == last)
            {
                break;
            }

            if (weightedStrength != 0f)
            {
                // 2D clamps the weight to 2 before halving; 3D does not. The reference's asymmetry.
                TF weight = TOps.Mul(TOps.Min(TOps.Add(noise, one), two), half);
                amp = TOps.Mul(amp, NoiseMath.Lerp<TOps, TF, TI>(one, weight, weighted));
            }

            seedVec = TOps.AddI(seedVec, iOne);
            x = TOps.Mul(x, lacunarity);
            y = TOps.Mul(y, lacunarity);
            amp = TOps.Mul(amp, gain);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF EvaluateRidged2<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
    {
        TF sum = TOps.F(0f);
        TF amp = TOps.F(fractal.Bounding);
        TF lacunarity = TOps.F(fractal.Lacunarity);
        TF gain = TOps.F(fractal.Gain);
        float weightedStrength = fractal.WeightedStrength;
        TF weighted = TOps.F(weightedStrength);
        TF one = TOps.F(1f);
        TF negTwo = TOps.F(-2f);
        TI seedVec = TOps.I(seed);
        TI iOne = TOps.I(1);
        int last = octaves - 1;

        for (int octave = 0; ; octave++)
        {
            if (lastOctaveFade != 1f && octave == last)
            {
                amp = TOps.Mul(amp, TOps.F(lastOctaveFade));
            }

            TF noise = TOps.Abs(kernel.Sample(seedVec, x, y));
            sum = TOps.Add(sum, TOps.Mul(TOps.Add(TOps.Mul(noise, negTwo), one), amp));

            if (octave == last)
            {
                break;
            }

            if (weightedStrength != 0f)
            {
                TF weight = TOps.Sub(one, noise);
                amp = TOps.Mul(amp, NoiseMath.Lerp<TOps, TF, TI>(one, weight, weighted));
            }

            seedVec = TOps.AddI(seedVec, iOne);
            x = TOps.Mul(x, lacunarity);
            y = TOps.Mul(y, lacunarity);
            amp = TOps.Mul(amp, gain);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF EvaluatePingPong2<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
    {
        TF sum = TOps.F(0f);
        TF amp = TOps.F(fractal.Bounding);
        TF lacunarity = TOps.F(fractal.Lacunarity);
        TF gain = TOps.F(fractal.Gain);
        float weightedStrength = fractal.WeightedStrength;
        TF weighted = TOps.F(weightedStrength);
        TF pingPongStrength = TOps.F(fractal.PingPongStrength);
        TF one = TOps.F(1f);
        TF two = TOps.F(2f);
        TF half = TOps.F(0.5f);
        TI seedVec = TOps.I(seed);
        TI iOne = TOps.I(1);
        int last = octaves - 1;

        for (int octave = 0; ; octave++)
        {
            if (lastOctaveFade != 1f && octave == last)
            {
                amp = TOps.Mul(amp, TOps.F(lastOctaveFade));
            }

            TF noise = NoiseMath.PingPong<TOps, TF, TI>(TOps.Mul(TOps.Add(kernel.Sample(seedVec, x, y), one), pingPongStrength));
            sum = TOps.Add(sum, TOps.Mul(TOps.Mul(TOps.Sub(noise, half), two), amp));

            if (octave == last)
            {
                break;
            }

            if (weightedStrength != 0f)
            {
                amp = TOps.Mul(amp, NoiseMath.Lerp<TOps, TF, TI>(one, noise, weighted));
            }

            seedVec = TOps.AddI(seedVec, iOne);
            x = TOps.Mul(x, lacunarity);
            y = TOps.Mul(y, lacunarity);
            amp = TOps.Mul(amp, gain);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF EvaluateFBm3<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
    {
        if (Avx2.IsSupported
            && typeof(TKernel) == typeof(OpenSimplex2Policy3D<TOps, TF, TI>)
            && typeof(TF) == typeof(Vector<float>)
            && Vector<float>.Count == Vector256<float>.Count
            && (typeof(TOps) == typeof(VectorOps) || typeof(TOps) == typeof(ProceduralVectorOps))
            && fractal.WeightedStrength == 0f
            && lastOctaveFade == 1f)
        {
            Vector256<float> res = GridFillOpenSimplex2.EvaluateFBm3Avx2(
                seed, fractal.Bounding, fractal.Lacunarity, fractal.Gain,
                Unsafe.As<TF, Vector256<float>>(ref x),
                Unsafe.As<TF, Vector256<float>>(ref y),
                Unsafe.As<TF, Vector256<float>>(ref z),
                octaves);
            return Unsafe.As<Vector256<float>, TF>(ref res);
        }

        TF sum = TOps.F(0f);
        TF amp = TOps.F(fractal.Bounding);
        TF lacunarity = TOps.F(fractal.Lacunarity);
        TF gain = TOps.F(fractal.Gain);
        float weightedStrength = fractal.WeightedStrength;
        TF weighted = TOps.F(weightedStrength);
        TF one = TOps.F(1f);
        TF half = TOps.F(0.5f);
        TI seedVec = TOps.I(seed);
        TI iOne = TOps.I(1);
        int last = octaves - 1;

        for (int octave = 0; ; octave++)
        {
            if (lastOctaveFade != 1f && octave == last)
            {
                amp = TOps.Mul(amp, TOps.F(lastOctaveFade));
            }

            TF noise = kernel.Sample(seedVec, x, y, z);
            sum = TOps.Add(sum, TOps.Mul(noise, amp));

            if (octave == last)
            {
                break;
            }

            if (weightedStrength != 0f)
            {
                TF weight = TOps.Mul(TOps.Add(noise, one), half);
                amp = TOps.Mul(amp, NoiseMath.Lerp<TOps, TF, TI>(one, weight, weighted));
            }

            seedVec = TOps.AddI(seedVec, iOne);
            x = TOps.Mul(x, lacunarity);
            y = TOps.Mul(y, lacunarity);
            z = TOps.Mul(z, lacunarity);
            amp = TOps.Mul(amp, gain);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF EvaluateRidged3<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
    {
        if (Avx2.IsSupported
            && typeof(TKernel) == typeof(OpenSimplex2Policy3D<TOps, TF, TI>)
            && typeof(TF) == typeof(Vector<float>)
            && Vector<float>.Count == Vector256<float>.Count
            && (typeof(TOps) == typeof(VectorOps) || typeof(TOps) == typeof(ProceduralVectorOps))
            && fractal.WeightedStrength == 0f
            && lastOctaveFade == 1f)
        {
            Vector256<float> res = GridFillOpenSimplex2.EvaluateRidged3Avx2(
                seed, fractal.Bounding, fractal.Lacunarity, fractal.Gain,
                Unsafe.As<TF, Vector256<float>>(ref x),
                Unsafe.As<TF, Vector256<float>>(ref y),
                Unsafe.As<TF, Vector256<float>>(ref z),
                octaves);
            return Unsafe.As<Vector256<float>, TF>(ref res);
        }

        TF sum = TOps.F(0f);
        TF amp = TOps.F(fractal.Bounding);
        TF lacunarity = TOps.F(fractal.Lacunarity);
        TF gain = TOps.F(fractal.Gain);
        float weightedStrength = fractal.WeightedStrength;
        TF weighted = TOps.F(weightedStrength);
        TF one = TOps.F(1f);
        TF negTwo = TOps.F(-2f);
        TI seedVec = TOps.I(seed);
        TI iOne = TOps.I(1);
        int last = octaves - 1;

        for (int octave = 0; ; octave++)
        {
            if (lastOctaveFade != 1f && octave == last)
            {
                amp = TOps.Mul(amp, TOps.F(lastOctaveFade));
            }

            TF noise = TOps.Abs(kernel.Sample(seedVec, x, y, z));
            sum = TOps.Add(sum, TOps.Mul(TOps.Add(TOps.Mul(noise, negTwo), one), amp));

            if (octave == last)
            {
                break;
            }

            if (weightedStrength != 0f)
            {
                TF weight = TOps.Sub(one, noise);
                amp = TOps.Mul(amp, NoiseMath.Lerp<TOps, TF, TI>(one, weight, weighted));
            }

            seedVec = TOps.AddI(seedVec, iOne);
            x = TOps.Mul(x, lacunarity);
            y = TOps.Mul(y, lacunarity);
            z = TOps.Mul(z, lacunarity);
            amp = TOps.Mul(amp, gain);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF EvaluatePingPong3<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
    {
        TF sum = TOps.F(0f);
        TF amp = TOps.F(fractal.Bounding);
        TF lacunarity = TOps.F(fractal.Lacunarity);
        TF gain = TOps.F(fractal.Gain);
        float weightedStrength = fractal.WeightedStrength;
        TF weighted = TOps.F(weightedStrength);
        TF pingPongStrength = TOps.F(fractal.PingPongStrength);
        TF one = TOps.F(1f);
        TF two = TOps.F(2f);
        TF half = TOps.F(0.5f);
        TI seedVec = TOps.I(seed);
        TI iOne = TOps.I(1);
        int last = octaves - 1;

        for (int octave = 0; ; octave++)
        {
            if (lastOctaveFade != 1f && octave == last)
            {
                amp = TOps.Mul(amp, TOps.F(lastOctaveFade));
            }

            TF noise = NoiseMath.PingPong<TOps, TF, TI>(TOps.Mul(TOps.Add(kernel.Sample(seedVec, x, y, z), one), pingPongStrength));
            sum = TOps.Add(sum, TOps.Mul(TOps.Mul(TOps.Sub(noise, half), two), amp));

            if (octave == last)
            {
                break;
            }

            if (weightedStrength != 0f)
            {
                amp = TOps.Mul(amp, NoiseMath.Lerp<TOps, TF, TI>(one, noise, weighted));
            }

            seedVec = TOps.AddI(seedVec, iOne);
            x = TOps.Mul(x, lacunarity);
            y = TOps.Mul(y, lacunarity);
            z = TOps.Mul(z, lacunarity);
            amp = TOps.Mul(amp, gain);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Sample2OpenSimplex2Scalar(int seed, float x, float y)
        => OpenSimplex2Kernel.Sample2<ScalarOps, float, int>(seed, x, y);

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Sample2PerlinScalar(int seed, float x, float y)
        => PerlinKernel.Sample2<ScalarOps, float, int>(seed, x, y);

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Sample2ValueScalar(int seed, float x, float y)
        => ValueKernel.Sample2<ScalarOps, float, int>(seed, x, y);

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Sample2ValueCubicScalar(int seed, float x, float y)
        => ValueCubicKernel.Sample2<ScalarOps, float, int>(seed, x, y);

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Sample3OpenSimplex2Scalar(int seed, float x, float y, float z)
        => OpenSimplex2Kernel.Sample3<ScalarOps, float, int>(seed, x, y, z);

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Sample3PerlinScalar(int seed, float x, float y, float z)
        => PerlinKernel.Sample3<ScalarOps, float, int>(seed, x, y, z);

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Sample3ValueScalar(int seed, float x, float y, float z)
        => ValueKernel.Sample3<ScalarOps, float, int>(seed, x, y, z);

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Sample3ValueCubicScalar(int seed, float x, float y, float z)
        => ValueCubicKernel.Sample3<ScalarOps, float, int>(seed, x, y, z);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static TF EvaluateDispatch2<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
    {
        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            TF single = kernel.Sample(TOps.I(seed), x, y);
            TF shaped = fractal.Type == FractalType.None ? single : ShapeSingle<TOps, TF, TI>(fractal, single);
            return lastOctaveFade == 1f ? shaped : TOps.Mul(shaped, TOps.F(lastOctaveFade));
        }

        return fractal.Type switch
        {
            FractalType.Ridged => EvaluateRidged2NoInline<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, octaves, lastOctaveFade),
            FractalType.PingPong => EvaluatePingPong2NoInline<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, octaves, lastOctaveFade),
            _ => EvaluateFBm2NoInline<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, octaves, lastOctaveFade),
        };
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static TF EvaluateFBm2NoInline<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
        => EvaluateFBm2<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, octaves, lastOctaveFade);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static TF EvaluateRidged2NoInline<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
        => EvaluateRidged2<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, octaves, lastOctaveFade);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static TF EvaluatePingPong2NoInline<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
        => EvaluatePingPong2<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, octaves, lastOctaveFade);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static TF EvaluateDispatch3<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
    {
        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            TF single = kernel.Sample(TOps.I(seed), x, y, z);
            TF shaped = fractal.Type == FractalType.None ? single : ShapeSingle<TOps, TF, TI>(fractal, single);
            return lastOctaveFade == 1f ? shaped : TOps.Mul(shaped, TOps.F(lastOctaveFade));
        }

        return fractal.Type switch
        {
            FractalType.Ridged => EvaluateRidged3NoInline<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade),
            FractalType.PingPong => EvaluatePingPong3NoInline<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade),
            _ => EvaluateFBm3NoInline<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade),
        };
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static TF EvaluateFBm3NoInline<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
        => EvaluateFBm3<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static TF EvaluateRidged3NoInline<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
        => EvaluateRidged3<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static TF EvaluatePingPong3NoInline<TOps, TF, TI, TKernel>(
        TKernel kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
        => EvaluatePingPong3<TOps, TF, TI, TKernel>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade);

    /// <summary>Runs <paramref name="octaves"/> octaves in 2D over already-transformed coordinates.</summary>
    public static TF Fractal2<TOps, TF, TI>(
        in KernelConfig kernel, in FractalConfig fractal, int seed, TF x, TF y, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        => kernel.NoiseType switch
        {
            NoiseType.OpenSimplex2 => EvaluateDispatch2<TOps, TF, TI, OpenSimplex2Policy2D<TOps, TF, TI>>(default, fractal, seed, x, y, octaves, lastOctaveFade),
            NoiseType.Perlin => EvaluateDispatch2<TOps, TF, TI, PerlinPolicy2D<TOps, TF, TI>>(default, fractal, seed, x, y, octaves, lastOctaveFade),
            NoiseType.Value => EvaluateDispatch2<TOps, TF, TI, ValuePolicy2D<TOps, TF, TI>>(default, fractal, seed, x, y, octaves, lastOctaveFade),
            NoiseType.ValueCubic => EvaluateDispatch2<TOps, TF, TI, ValueCubicPolicy2D<TOps, TF, TI>>(default, fractal, seed, x, y, octaves, lastOctaveFade),
            NoiseType.Cellular => EvaluateDispatch2<TOps, TF, TI, CellularPolicy2D<TOps, TF, TI>>(
                new(kernel.CellularDistance, kernel.CellularReturn, kernel.CellularJitter), fractal, seed, x, y, octaves, lastOctaveFade),
            _ => TOps.F(0f),
        };

    /// <summary>Runs <paramref name="octaves"/> octaves in 3D over already-transformed coordinates.</summary>
    public static TF Fractal3<TOps, TF, TI>(
        in KernelConfig kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        => kernel.NoiseType switch
        {
            NoiseType.OpenSimplex2 => EvaluateDispatch3<TOps, TF, TI, OpenSimplex2Policy3D<TOps, TF, TI>>(default, fractal, seed, x, y, z, octaves, lastOctaveFade),
            NoiseType.Perlin => EvaluateDispatch3<TOps, TF, TI, PerlinPolicy3D<TOps, TF, TI>>(default, fractal, seed, x, y, z, octaves, lastOctaveFade),
            NoiseType.Value => EvaluateDispatch3<TOps, TF, TI, ValuePolicy3D<TOps, TF, TI>>(default, fractal, seed, x, y, z, octaves, lastOctaveFade),
            NoiseType.ValueCubic => EvaluateDispatch3<TOps, TF, TI, ValueCubicPolicy3D<TOps, TF, TI>>(default, fractal, seed, x, y, z, octaves, lastOctaveFade),
            NoiseType.Cellular => EvaluateDispatch3<TOps, TF, TI, CellularPolicy3D<TOps, TF, TI>>(
                new(kernel.CellularDistance, kernel.CellularReturn, kernel.CellularJitter), fractal, seed, x, y, z, octaves, lastOctaveFade),
            _ => TOps.F(0f),
        };

    /// <summary>Direct 3D OpenSimplex2 fractal entry point for procedural graphs and point batches.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF OpenSimplex3<TOps, TF, TI>(
        in KernelConfig kernel, in FractalConfig fractal, int seed, TF x, TF y, TF z, int octaves, float lastOctaveFade)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        => Evaluate3<TOps, TF, TI, OpenSimplex2Policy3D<TOps, TF, TI>>(default, fractal, seed, x, y, z, octaves, lastOctaveFade);

    /// <summary>Applies a fractal's per-octave shaping to a single octave.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF ShapeSingle<TOps, TF, TI>(in FractalConfig fractal, TF noise)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF amp = TOps.F(fractal.Bounding);

        switch (fractal.Type)
        {
            case FractalType.Ridged:
                return TOps.Mul(TOps.Add(TOps.Mul(TOps.Abs(noise), TOps.F(-2f)), TOps.F(1f)), amp);

            case FractalType.PingPong:
            {
                TF folded = NoiseMath.PingPong<TOps, TF, TI>(
                    TOps.Mul(TOps.Add(noise, TOps.F(1f)), TOps.F(fractal.PingPongStrength)));
                return TOps.Mul(TOps.Mul(TOps.Sub(folded, TOps.F(0.5f)), TOps.F(2f)), amp);
            }

            default:
                return TOps.Mul(noise, amp);
        }
    }
}
