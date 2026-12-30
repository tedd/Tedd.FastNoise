using System;
using System.Runtime.CompilerServices;

namespace Tedd.FastNoise2.Internal;

/// <summary>
/// Precomputed per-octave chunk-relative coordinate frame.
/// Decomposes planetary <see cref="double"/> world coordinates into exact 32-bit modular primed lattice cells
/// plus <c>[0, 1)</c> <see cref="float"/> fractional offsets so every CPU SIMD lane and GPU shader runs in pure <c>float32</c>.
/// </summary>
internal readonly struct OctaveFrame2D
{
    public readonly int Seed;
    public readonly int BasePrimedX;
    public readonly int BasePrimedY;
    public readonly float FracX;
    public readonly float FracY;
    // Linear transform from chunk-local world offset (lx, ly) into lattice space:
    public readonly float M00, M01;
    public readonly float M10, M11;
    public readonly float Amplitude;
    public readonly float Frequency;
    public readonly bool IsRotated;
    public readonly bool UseHermite;

    internal static void ComputeMatrix(
        int octaveIndex,
        double frequency,
        bool rotateOctave,
        NoiseType2 noiseType,
        out double m00, out double m01,
        out double m10, out double m11)
    {
        // Exact Pythagorean 2D orthonormal rotation: [0.8, -0.6; 0.6, 0.8] (det = 1.0 exactly).
        double r00 = 1.0, r01 = 0.0, r10 = 0.0, r11 = 1.0;
        if (rotateOctave && octaveIndex > 0)
        {
            for (int k = 0; k < octaveIndex; k++)
            {
                double n00 = r00 * 0.8 - r10 * 0.6;
                double n01 = r01 * 0.8 - r11 * 0.6;
                double n10 = r00 * 0.6 + r10 * 0.8;
                double n11 = r01 * 0.6 + r11 * 0.8;
                r00 = n00; r01 = n01; r10 = n10; r11 = n11;
            }
        }

        m00 = r00 * frequency; m01 = r01 * frequency;
        m10 = r10 * frequency; m11 = r11 * frequency;

        if (noiseType == NoiseType2.Simplex)
        {
            const double f2 = 0.36602540378443864676; // 0.5 * (sqrt(3) - 1)
            double s0 = (m00 + m10) * f2;
            double s1 = (m01 + m11) * f2;
            m00 += s0; m01 += s1;
            m10 += s0; m11 += s1;
        }
    }

    public static OctaveFrame2D Create(
        int baseSeed,
        int octaveIndex,
        double frequency,
        float amplitude,
        double worldOriginX,
        double worldOriginY,
        bool rotateOctave,
        NoiseType2 noiseType = NoiseType2.Gradient)
    {
        ComputeMatrix(octaveIndex, frequency, rotateOctave, noiseType, out double m00, out double m01, out double m10, out double m11);

        double ux0 = m00 * worldOriginX + m01 * worldOriginY;
        double uy0 = m10 * worldOriginX + m11 * worldOriginY;

        long cx0 = (long)Math.Floor(ux0);
        long cy0 = (long)Math.Floor(uy0);

        return new OctaveFrame2D(
            seed: unchecked(baseSeed + octaveIndex * 1013),
            basePrimedX: unchecked((int)(cx0 * FastKernels2.PrimeX)),
            basePrimedY: unchecked((int)(cy0 * FastKernels2.PrimeY)),
            fracX: (float)(ux0 - cx0),
            fracY: (float)(uy0 - cy0),
            m00: (float)m00, m01: (float)m01,
            m10: (float)m10, m11: (float)m11,
            amplitude: amplitude,
            frequency: (float)frequency,
            isRotated: (rotateOctave && octaveIndex > 0) || noiseType == NoiseType2.Simplex,
            useHermite: octaveIndex >= 2);
    }

    private OctaveFrame2D(
        int seed, int basePrimedX, int basePrimedY,
        float fracX, float fracY,
        float m00, float m01, float m10, float m11,
        float amplitude, float frequency, bool isRotated, bool useHermite)
    {
        Seed = seed;
        BasePrimedX = basePrimedX;
        BasePrimedY = basePrimedY;
        FracX = fracX;
        FracY = fracY;
        M00 = m00; M01 = m01;
        M10 = m10; M11 = m11;
        Amplitude = amplitude;
        Frequency = frequency;
        IsRotated = isRotated;
        UseHermite = useHermite;
    }
}

/// <summary>Precomputed per-octave 3D chunk-relative coordinate frame.</summary>
internal readonly struct OctaveFrame3D
{
    public readonly int Seed;
    public readonly int BasePrimedX;
    public readonly int BasePrimedY;
    public readonly int BasePrimedZ;
    public readonly float FracX;
    public readonly float FracY;
    public readonly float FracZ;
    public readonly float M00, M01, M02;
    public readonly float M10, M11, M12;
    public readonly float M20, M21, M22;
    public readonly float Amplitude;
    public readonly float Frequency;
    public readonly bool IsRotated;
    public readonly bool UseHermite;

    internal static void ComputeMatrix(
        int octaveIndex,
        double frequency,
        bool rotateOctave,
        NoiseType2 noiseType,
        out double m00, out double m01, out double m02,
        out double m10, out double m11, out double m12,
        out double m20, out double m21, out double m22)
    {
        // Exact rational 3x3 Pythagorean orthonormal rotation (1/9 * [4,-7,4; 8,4,-1; -1,4,8], det = +1, R^T * R = I).
        double r00 = 1, r01 = 0, r02 = 0;
        double r10 = 0, r11 = 1, r12 = 0;
        double r20 = 0, r21 = 0, r22 = 1;
        const double inv9 = 1.0 / 9.0;

        if (rotateOctave && octaveIndex > 0)
        {
            for (int k = 0; k < octaveIndex; k++)
            {
                double n00 = (4 * r00 - 7 * r10 + 4 * r20) * inv9;
                double n01 = (4 * r01 - 7 * r11 + 4 * r21) * inv9;
                double n02 = (4 * r02 - 7 * r12 + 4 * r22) * inv9;

                double n10 = (8 * r00 + 4 * r10 - 1 * r20) * inv9;
                double n11 = (8 * r01 + 4 * r11 - 1 * r21) * inv9;
                double n12 = (8 * r02 + 4 * r12 - 1 * r22) * inv9;

                double n20 = (-1 * r00 + 4 * r10 + 8 * r20) * inv9;
                double n21 = (-1 * r01 + 4 * r11 + 8 * r21) * inv9;
                double n22 = (-1 * r02 + 4 * r12 + 8 * r22) * inv9;

                r00 = n00; r01 = n01; r02 = n02;
                r10 = n10; r11 = n11; r12 = n12;
                r20 = n20; r21 = n21; r22 = n22;
            }
        }

        m00 = r00 * frequency; m01 = r01 * frequency; m02 = r02 * frequency;
        m10 = r10 * frequency; m11 = r11 * frequency; m12 = r12 * frequency;
        m20 = r20 * frequency; m21 = r21 * frequency; m22 = r22 * frequency;

        // Pre-fold Simplex skew matrix so integer lattice wrap (Floor) happens in skewed simplex cell space!
        if (noiseType == NoiseType2.Simplex)
        {
            const double f3 = 1.0 / 3.0;
            double s0 = (m00 + m10 + m20) * f3;
            double s1 = (m01 + m11 + m21) * f3;
            double s2 = (m02 + m12 + m22) * f3;
            m00 += s0; m01 += s1; m02 += s2;
            m10 += s0; m11 += s1; m12 += s2;
            m20 += s0; m21 += s1; m22 += s2;
        }
    }

    public static OctaveFrame3D Create(
        int baseSeed,
        int octaveIndex,
        double frequency,
        float amplitude,
        double worldOriginX,
        double worldOriginY,
        double worldOriginZ,
        bool rotateOctave,
        NoiseType2 noiseType = NoiseType2.Gradient)
    {
        ComputeMatrix(octaveIndex, frequency, rotateOctave, noiseType,
            out double m00, out double m01, out double m02,
            out double m10, out double m11, out double m12,
            out double m20, out double m21, out double m22);

        double ux0 = m00 * worldOriginX + m01 * worldOriginY + m02 * worldOriginZ;
        double uy0 = m10 * worldOriginX + m11 * worldOriginY + m12 * worldOriginZ;
        double uz0 = m20 * worldOriginX + m21 * worldOriginY + m22 * worldOriginZ;

        long cx0 = (long)Math.Floor(ux0);
        long cy0 = (long)Math.Floor(uy0);
        long cz0 = (long)Math.Floor(uz0);

        return new OctaveFrame3D(
            seed: unchecked(baseSeed + octaveIndex * 1013),
            basePrimedX: unchecked((int)(cx0 * FastKernels2.PrimeX)),
            basePrimedY: unchecked((int)(cy0 * FastKernels2.PrimeY)),
            basePrimedZ: unchecked((int)(cz0 * FastKernels2.PrimeZ)),
            fracX: (float)(ux0 - cx0),
            fracY: (float)(uy0 - cy0),
            fracZ: (float)(uz0 - cz0),
            m00: (float)m00, m01: (float)m01, m02: (float)m02,
            m10: (float)m10, m11: (float)m11, m12: (float)m12,
            m20: (float)m20, m21: (float)m21, m22: (float)m22,
            amplitude: amplitude,
            frequency: (float)frequency,
            isRotated: (rotateOctave && octaveIndex > 0) || noiseType == NoiseType2.Simplex,
            useHermite: octaveIndex >= 2);
    }

    private OctaveFrame3D(
        int seed, int basePrimedX, int basePrimedY, int basePrimedZ,
        float fracX, float fracY, float fracZ,
        float m00, float m01, float m02,
        float m10, float m11, float m12,
        float m20, float m21, float m22,
        float amplitude, float frequency, bool isRotated, bool useHermite)
    {
        Seed = seed;
        BasePrimedX = basePrimedX;
        BasePrimedY = basePrimedY;
        BasePrimedZ = basePrimedZ;
        FracX = fracX;
        FracY = fracY;
        FracZ = fracZ;
        M00 = m00; M01 = m01; M02 = m02;
        M10 = m10; M11 = m11; M12 = m12;
        M20 = m20; M21 = m21; M22 = m22;
        Amplitude = amplitude;
        Frequency = frequency;
        IsRotated = isRotated;
        UseHermite = useHermite;
    }
}

/// <summary>
/// Table-free, FMA-accelerated 2D and 3D noise kernels with analytical derivatives and rigorous range/Lipschitz bounds.
/// Identical math is emitted into GLSL by <c>Tedd.FastNoise2.Gpu</c> for ~1e-4 CPU/GPU equivalence.
/// </summary>
internal static class FastKernels2
{
    public const int PrimeX = 501125321;
    public const int PrimeY = 1136930381;
    public const int PrimeZ = 1720413743;
    public const int Mixer1 = 0x27D4EB2D;
    public const int Mixer2 = unchecked((int)0x85EBCA6Bu);

    private const float IntToUnit = 1f / 2147483648f; // [-1, 1)
    private const float GradScale2D = 1.41421356f;
    private const float GradScale3D = 1.15470054f;

    // 2D Simplex skew/unskew
    private const float F2 = 0.3660254037844386f; // 0.5 * (sqrt(3) - 1)
    private const float G2 = 0.2113248654051871f; // (3 - sqrt(3)) / 6
    private const float SimplexScale2D = 70.148058f;

    // 3D Tetrahedral Simplex skew/unskew (C^2 cubic falloff with exact r^2 = 0.5 tetrahedron altitude radius)
    private const float F3 = 1f / 3f;
    private const float G3 = 1f / 6f;
    private const float SimplexScale3D = 27.32f;

    // Zero-mean DC offsets for Ridged (1 - 2*|n| - Mean) and Billow (2*|n| - 1 + Mean)
    // so dropping/fading fine octaves at coarse tree LODs preserves exact average terrain height.
    public const float RidgedZeroMeanBias = 0.34f;

    /// <summary>Guaranteed hard maximum <c>|n(x)|</c> of one unshaped octave in lattice space.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HardMaxAmplitude2D(NoiseType2 type) => type switch
    {
        NoiseType2.Gradient => 1.4142136f, // exact global max = 1.0 * sqrt(2)
        NoiseType2.Simplex => 1.25f,
        NoiseType2.Value => 1.0f,
        NoiseType2.Cellular => 1.0f,
        _ => 1.5f
    };

    /// <summary>Guaranteed hard maximum <c>|n(x)|</c> of one unshaped 3D octave.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HardMaxAmplitude3D(NoiseType2 type) => type switch
    {
        NoiseType2.Gradient => 1.7320509f, // exact global max = 1.5 * (2 / sqrt(3)) = sqrt(3)
        NoiseType2.Simplex => 1.30f,       // exact global worst-case max = 1.2506 for (0.5 - r^2)^3 * 27.32
        NoiseType2.Value => 1.0f,
        NoiseType2.Cellular => 1.0f,
        _ => 1.75f
    };

    /// <summary>Guaranteed Euclidean Lipschitz constant <c>max ||grad_lattice(n)||</c> per unit lattice step.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HardLipschitz2D(NoiseType2 type) => type switch
    {
        NoiseType2.Gradient => 4.8f,
        NoiseType2.Simplex => 5.2f,
        NoiseType2.Value => 4.3f,
        NoiseType2.Cellular => 2.75f,
        _ => 5.5f
    };

    /// <summary>Guaranteed Euclidean 3D Lipschitz constant <c>max ||grad_lattice(n)||</c> per unit lattice step.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HardLipschitz3D(NoiseType2 type) => type switch
    {
        NoiseType2.Gradient => 6.6f,
        NoiseType2.Simplex => 7.6f,        // exact global worst-case ||grad||_2 = 7.509 for (0.5 - r^2)^3 * 27.32
        NoiseType2.Value => 5.3f,
        NoiseType2.Cellular => 2.75f,
        _ => 7.6f
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TI FastFloor<TOps, TF, TI>(TF x)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct => TOps.ToInt(TOps.Floor(x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF Lerp<TOps, TF, TI>(TF a, TF b, TF t)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct => TOps.Fma(t, TOps.Sub(b, a), a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SmoothCurve<TOps, TF, TI>(TF t, bool useHermite)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        if (useHermite)
        {
            // t^2 * (3 - 2t)
            return TOps.Mul(TOps.Mul(t, t), TOps.Fnma(t, TOps.F(2f), TOps.F(3f)));
        }
        // t^3 * (t * (t * 6 - 15) + 10)
        TF t2 = TOps.Mul(t, t);
        TF poly = TOps.Fma(t, TOps.Fma(t, TOps.F(6f), TOps.F(-15f)), TOps.F(10f));
        return TOps.Mul(TOps.Mul(t2, t), poly);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SmoothCurveWithDeriv<TOps, TF, TI>(TF t, bool useHermite, out TF u, out TF du)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        if (useHermite)
        {
            TF t2 = TOps.Mul(t, t);
            u = TOps.Mul(t2, TOps.Fnma(t, TOps.F(2f), TOps.F(3f)));
            du = TOps.Mul(TOps.F(6f), TOps.Sub(t, t2));
            return;
        }
        TF sq = TOps.Mul(t, t);
        u = TOps.Mul(TOps.Mul(sq, t), TOps.Fma(t, TOps.Fma(t, TOps.F(6f), TOps.F(-15f)), TOps.F(10f)));
        // 30 * t^2 * (t * (t - 2) + 1)
        du = TOps.Mul(TOps.Mul(TOps.F(30f), sq), TOps.Fma(t, TOps.Sub(t, TOps.F(2f)), TOps.F(1f)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TI Hash2<TOps, TF, TI>(TI seed, TI xp, TI yp)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI h = TOps.MulI(TOps.XorI(TOps.XorI(seed, xp), yp), TOps.I(Mixer1));
        h = TOps.XorI(h, TOps.ShiftRightLogical(h, 15));
        h = TOps.MulI(h, TOps.I(Mixer2));
        return TOps.XorI(h, TOps.ShiftRightLogical(h, 13));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TI Hash3<TOps, TF, TI>(TI seed, TI xp, TI yp, TI zp)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI h = TOps.MulI(TOps.XorI(TOps.XorI(TOps.XorI(seed, xp), yp), zp), TOps.I(Mixer1));
        h = TOps.XorI(h, TOps.ShiftRightLogical(h, 15));
        h = TOps.MulI(h, TOps.I(Mixer2));
        return TOps.XorI(h, TOps.ShiftRightLogical(h, 13));
    }

    /// <summary>Table-free 2D sign-bit gradient dot product <c>(±xd ± yd)</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF GradDot2<TOps, TF, TI>(TI seed, TI xp, TI yp, TF xd, TF yd)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI h = Hash2<TOps, TF, TI>(seed, xp, yp);
        return TOps.Add(
            TOps.FlipSign(xd, h),
            TOps.FlipSign(yd, TOps.ShiftLeft(h, 1)));
    }

    /// <summary>Table-free 3D sign-bit gradient dot product <c>(±xd ± yd ± zd)</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF GradDot3<TOps, TF, TI>(TI seed, TI xp, TI yp, TI zp, TF xd, TF yd, TF zd)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI h = Hash3<TOps, TF, TI>(seed, xp, yp, zp);
        return TOps.Add(
            TOps.Add(TOps.FlipSign(xd, h), TOps.FlipSign(yd, TOps.ShiftLeft(h, 1))),
            TOps.FlipSign(zd, TOps.ShiftLeft(h, 2)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void GradVecAndDot3<TOps, TF, TI>(
        TI seed, TI xp, TI yp, TI zp, TF xd, TF yd, TF zd,
        out TF gx, out TF gy, out TF gz, out TF dot)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI h = Hash3<TOps, TF, TI>(seed, xp, yp, zp);
        TF one = TOps.F(1f);
        TI h1 = TOps.ShiftLeft(h, 1);
        TI h2 = TOps.ShiftLeft(h, 2);
        gx = TOps.FlipSign(one, h);
        gy = TOps.FlipSign(one, h1);
        gz = TOps.FlipSign(one, h2);
        dot = TOps.Add(TOps.Add(TOps.FlipSign(xd, h), TOps.FlipSign(yd, h1)), TOps.FlipSign(zd, h2));
    }

    // =========================================================================
    // 2D Kernels
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleGradient2<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TF ux, TF uy, bool useHermite)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fx = TOps.Floor(ux);
        TF fy = TOps.Floor(uy);
        TI ix = TOps.ToInt(fx);
        TI iy = TOps.ToInt(fy);

        TF xd0 = TOps.Sub(ux, fx);
        TF yd0 = TOps.Sub(uy, fy);
        TF xd1 = TOps.Sub(xd0, TOps.F(1f));
        TF yd1 = TOps.Sub(yd0, TOps.F(1f));

        TF sx = SmoothCurve<TOps, TF, TI>(xd0, useHermite);
        TF sy = SmoothCurve<TOps, TF, TI>(yd0, useHermite);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI x0 = TOps.AddI(basePx, TOps.MulI(ix, px));
        TI y0 = TOps.AddI(basePy, TOps.MulI(iy, py));
        TI x1 = TOps.AddI(x0, px);
        TI y1 = TOps.AddI(y0, py);

        TF xf0 = Lerp<TOps, TF, TI>(
            GradDot2<TOps, TF, TI>(seed, x0, y0, xd0, yd0),
            GradDot2<TOps, TF, TI>(seed, x1, y0, xd1, yd0), sx);
        TF xf1 = Lerp<TOps, TF, TI>(
            GradDot2<TOps, TF, TI>(seed, x0, y1, xd0, yd1),
            GradDot2<TOps, TF, TI>(seed, x1, y1, xd1, yd1), sx);

        return TOps.Mul(Lerp<TOps, TF, TI>(xf0, xf1, sy), TOps.F(GradScale2D));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleValue2<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TF ux, TF uy)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fx = TOps.Floor(ux);
        TF fy = TOps.Floor(uy);
        TI ix = TOps.ToInt(fx);
        TI iy = TOps.ToInt(fy);

        TF sx = SmoothCurve<TOps, TF, TI>(TOps.Sub(ux, fx), useHermite: true);
        TF sy = SmoothCurve<TOps, TF, TI>(TOps.Sub(uy, fy), useHermite: true);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI x0 = TOps.AddI(basePx, TOps.MulI(ix, px));
        TI y0 = TOps.AddI(basePy, TOps.MulI(iy, py));
        TI x1 = TOps.AddI(x0, px);
        TI y1 = TOps.AddI(y0, py);
        TF scale = TOps.F(IntToUnit);

        TF v00 = TOps.Mul(TOps.ToFloat(Hash2<TOps, TF, TI>(seed, x0, y0)), scale);
        TF v10 = TOps.Mul(TOps.ToFloat(Hash2<TOps, TF, TI>(seed, x1, y0)), scale);
        TF v01 = TOps.Mul(TOps.ToFloat(Hash2<TOps, TF, TI>(seed, x0, y1)), scale);
        TF v11 = TOps.Mul(TOps.ToFloat(Hash2<TOps, TF, TI>(seed, x1, y1)), scale);

        TF xf0 = Lerp<TOps, TF, TI>(v00, v10, sx);
        TF xf1 = Lerp<TOps, TF, TI>(v01, v11, sx);
        return Lerp<TOps, TF, TI>(xf0, xf1, sy);
    }

    /// <summary>2D Simplex on pre-skewed coordinates <c>(xs, ys)</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleSimplex2<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TF xs, TF ys)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fi = TOps.Floor(xs);
        TF fj = TOps.Floor(ys);
        TI i = TOps.ToInt(fi);
        TI j = TOps.ToInt(fj);

        TF xi = TOps.Sub(xs, fi);
        TF yi = TOps.Sub(ys, fj);
        TF t = TOps.Mul(TOps.Add(xi, yi), TOps.F(G2));
        TF x0 = TOps.Sub(xi, t);
        TF y0 = TOps.Sub(yi, t);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI i0 = TOps.AddI(basePx, TOps.MulI(i, px));
        TI j0 = TOps.AddI(basePy, TOps.MulI(j, py));

        TI xGeY = TOps.GreaterThanOrEqualF(x0, y0);
        TF x1 = TOps.Add(TOps.Sub(x0, TOps.SelectF(xGeY, TOps.F(1f), TOps.F(0f))), TOps.F(G2));
        TF y1 = TOps.Add(TOps.Sub(y0, TOps.SelectF(xGeY, TOps.F(0f), TOps.F(1f))), TOps.F(G2));
        TI i1 = TOps.AddI(i0, TOps.AndI(xGeY, px));
        TI j1 = TOps.AddI(j0, TOps.SelectI(xGeY, TOps.I(0), py));

        TF x2 = TOps.Add(x0, TOps.F(2f * G2 - 1f));
        TF y2 = TOps.Add(y0, TOps.F(2f * G2 - 1f));

        TF half = TOps.F(0.5f);
        TF zero = TOps.F(0f);

        TF a0 = TOps.Max(zero, TOps.Fnma(y0, y0, TOps.Fnma(x0, x0, half)));
        TF a0_2 = TOps.Mul(a0, a0);
        TF n0 = TOps.Mul(TOps.Mul(a0_2, a0_2), GradDot2<TOps, TF, TI>(seed, i0, j0, x0, y0));

        TF a1 = TOps.Max(zero, TOps.Fnma(y1, y1, TOps.Fnma(x1, x1, half)));
        TF a1_2 = TOps.Mul(a1, a1);
        TF n1 = TOps.Mul(TOps.Mul(a1_2, a1_2), GradDot2<TOps, TF, TI>(seed, i1, j1, x1, y1));

        TF a2 = TOps.Max(zero, TOps.Fnma(y2, y2, TOps.Fnma(x2, x2, half)));
        TF a2_2 = TOps.Mul(a2, a2);
        TF n2 = TOps.Mul(TOps.Mul(a2_2, a2_2), GradDot2<TOps, TF, TI>(seed, TOps.AddI(i0, px), TOps.AddI(j0, py), x2, y2));

        return TOps.Mul(TOps.Add(TOps.Add(n0, n1), n2), TOps.F(SimplexScale2D));
    }

    /// <summary>Exact seam-free 2x2 half-cell jittered 2D Cellular Worley distance field in <c>[-1, 1]</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleCellular2<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TF ux, TF uy)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF sx = TOps.Sub(ux, TOps.F(0.5f));
        TF sy = TOps.Sub(uy, TOps.F(0.5f));
        TF fx = TOps.Floor(sx);
        TF fy = TOps.Floor(sy);
        TI ix = TOps.ToInt(fx);
        TI iy = TOps.ToInt(fy);
        TF rx = TOps.Sub(sx, fx);
        TF ry = TOps.Sub(sy, fy);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI x0 = TOps.AddI(basePx, TOps.MulI(ix, px));
        TI y0 = TOps.AddI(basePy, TOps.MulI(iy, py));
        TI x1 = TOps.AddI(x0, px);
        TI y1 = TOps.AddI(y0, py);

        TF minD2 = TOps.F(4f);
        CellDist2<TOps, TF, TI>(seed, x0, y0, TOps.F(0f), TOps.F(0f), rx, ry, ref minD2);
        CellDist2<TOps, TF, TI>(seed, x1, y0, TOps.F(1f), TOps.F(0f), rx, ry, ref minD2);
        CellDist2<TOps, TF, TI>(seed, x0, y1, TOps.F(0f), TOps.F(1f), rx, ry, ref minD2);
        CellDist2<TOps, TF, TI>(seed, x1, y1, TOps.F(1f), TOps.F(1f), rx, ry, ref minD2);

        // Jitter <= 0.25 ensures any unvisited neighbor cell is at distance >= 0.75, so clamping at 0.75 is 100% C0 seam-free.
        TF dist = TOps.Min(TOps.F(0.75f), TOps.Sqrt(minD2));
        return TOps.Fma(dist, TOps.F(2f / 0.75f), TOps.F(-1f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CellDist2<TOps, TF, TI>(
        TI seed, TI xp, TI yp, TF cx, TF cy, TF rx, TF ry, ref TF minD2)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI h = Hash2<TOps, TF, TI>(seed, xp, yp);
        TI hy = TOps.MulI(h, TOps.I(Mixer1));
        TF jx = TOps.Fma(TOps.ToFloat(h), TOps.F(0.25f * IntToUnit), cx);
        TF jy = TOps.Fma(TOps.ToFloat(hy), TOps.F(0.25f * IntToUnit), cy);
        TF dx = TOps.Sub(jx, rx);
        TF dy = TOps.Sub(jy, ry);
        minD2 = TOps.Min(minD2, TOps.Fma(dx, dx, TOps.Mul(dy, dy)));
    }

    // =========================================================================
    // 3D Kernels (Value-Only + Analytical Derivative Forms)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleGradient3<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TI basePz, TF ux, TF uy, TF uz, bool useHermite)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fx = TOps.Floor(ux);
        TF fy = TOps.Floor(uy);
        TF fz = TOps.Floor(uz);
        TI ix = TOps.ToInt(fx);
        TI iy = TOps.ToInt(fy);
        TI iz = TOps.ToInt(fz);

        TF xd0 = TOps.Sub(ux, fx);
        TF yd0 = TOps.Sub(uy, fy);
        TF zd0 = TOps.Sub(uz, fz);
        TF xd1 = TOps.Sub(xd0, TOps.F(1f));
        TF yd1 = TOps.Sub(yd0, TOps.F(1f));
        TF zd1 = TOps.Sub(zd0, TOps.F(1f));

        TF sx = SmoothCurve<TOps, TF, TI>(xd0, useHermite);
        TF sy = SmoothCurve<TOps, TF, TI>(yd0, useHermite);
        TF sz = SmoothCurve<TOps, TF, TI>(zd0, useHermite);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI pz = TOps.I(PrimeZ);
        TI x0 = TOps.AddI(basePx, TOps.MulI(ix, px));
        TI y0 = TOps.AddI(basePy, TOps.MulI(iy, py));
        TI z0 = TOps.AddI(basePz, TOps.MulI(iz, pz));
        TI x1 = TOps.AddI(x0, px);
        TI y1 = TOps.AddI(y0, py);
        TI z1 = TOps.AddI(z0, pz);

        TF xf00 = Lerp<TOps, TF, TI>(
            GradDot3<TOps, TF, TI>(seed, x0, y0, z0, xd0, yd0, zd0),
            GradDot3<TOps, TF, TI>(seed, x1, y0, z0, xd1, yd0, zd0), sx);
        TF xf10 = Lerp<TOps, TF, TI>(
            GradDot3<TOps, TF, TI>(seed, x0, y1, z0, xd0, yd1, zd0),
            GradDot3<TOps, TF, TI>(seed, x1, y1, z0, xd1, yd1, zd0), sx);
        TF xf01 = Lerp<TOps, TF, TI>(
            GradDot3<TOps, TF, TI>(seed, x0, y0, z1, xd0, yd0, zd1),
            GradDot3<TOps, TF, TI>(seed, x1, y0, z1, xd1, yd0, zd1), sx);
        TF xf11 = Lerp<TOps, TF, TI>(
            GradDot3<TOps, TF, TI>(seed, x0, y1, z1, xd0, yd1, zd1),
            GradDot3<TOps, TF, TI>(seed, x1, y1, z1, xd1, yd1, zd1), sx);

        TF yf0 = Lerp<TOps, TF, TI>(xf00, xf10, sy);
        TF yf1 = Lerp<TOps, TF, TI>(xf01, xf11, sy);
        return TOps.Mul(Lerp<TOps, TF, TI>(yf0, yf1, sz), TOps.F(GradScale3D));
    }

    /// <summary>Row-hoisted 3D Gradient sample where Y/Z lattice cells, distances, and smooth weights are precomputed once per row.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleGradient3RowHoisted<TOps, TF, TI>(
        int seedScalar, int basePxScalar,
        int y0Scalar, int y1Scalar, int z0Scalar, int z1Scalar,
        float yd0Scalar, float yd1Scalar, float zd0Scalar, float zd1Scalar,
        float syScalar, float szScalar,
        TF ux, bool useHermite)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fx = TOps.Floor(ux);
        TI ix = TOps.ToInt(fx);
        TF xd0 = TOps.Sub(ux, fx);
        TF xd1 = TOps.Sub(xd0, TOps.F(1f));
        TF sx = SmoothCurve<TOps, TF, TI>(xd0, useHermite);

        TI px = TOps.I(PrimeX);
        TI x0 = TOps.AddI(TOps.I(basePxScalar), TOps.MulI(ix, px));
        TI x1 = TOps.AddI(x0, px);

        TI seed = TOps.I(seedScalar);
        TI y0 = TOps.I(y0Scalar), y1 = TOps.I(y1Scalar);
        TI z0 = TOps.I(z0Scalar), z1 = TOps.I(z1Scalar);
        TF yd0 = TOps.F(yd0Scalar), yd1 = TOps.F(yd1Scalar);
        TF zd0 = TOps.F(zd0Scalar), zd1 = TOps.F(zd1Scalar);
        TF sy = TOps.F(syScalar), sz = TOps.F(szScalar);

        TF xf00 = Lerp<TOps, TF, TI>(
            GradDot3<TOps, TF, TI>(seed, x0, y0, z0, xd0, yd0, zd0),
            GradDot3<TOps, TF, TI>(seed, x1, y0, z0, xd1, yd0, zd0), sx);
        TF xf10 = Lerp<TOps, TF, TI>(
            GradDot3<TOps, TF, TI>(seed, x0, y1, z0, xd0, yd1, zd0),
            GradDot3<TOps, TF, TI>(seed, x1, y1, z0, xd1, yd1, zd0), sx);
        TF xf01 = Lerp<TOps, TF, TI>(
            GradDot3<TOps, TF, TI>(seed, x0, y0, z1, xd0, yd0, zd1),
            GradDot3<TOps, TF, TI>(seed, x1, y0, z1, xd1, yd0, zd1), sx);
        TF xf11 = Lerp<TOps, TF, TI>(
            GradDot3<TOps, TF, TI>(seed, x0, y1, z1, xd0, yd1, zd1),
            GradDot3<TOps, TF, TI>(seed, x1, y1, z1, xd1, yd1, zd1), sx);

        TF yf0 = Lerp<TOps, TF, TI>(xf00, xf10, sy);
        TF yf1 = Lerp<TOps, TF, TI>(xf01, xf11, sy);
        return TOps.Mul(Lerp<TOps, TF, TI>(yf0, yf1, sz), TOps.F(GradScale3D));
    }

    /// <summary>Row-hoisted 3D Value sample where Y/Z lattice cells and smooth weights are precomputed once per row.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleValue3RowHoisted<TOps, TF, TI>(
        int seedScalar, int basePxScalar,
        int y0Scalar, int y1Scalar, int z0Scalar, int z1Scalar,
        float syScalar, float szScalar,
        TF ux)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fx = TOps.Floor(ux);
        TI ix = TOps.ToInt(fx);
        TF sx = SmoothCurve<TOps, TF, TI>(TOps.Sub(ux, fx), useHermite: true);

        TI px = TOps.I(PrimeX);
        TI x0 = TOps.AddI(TOps.I(basePxScalar), TOps.MulI(ix, px));
        TI x1 = TOps.AddI(x0, px);

        TI seed = TOps.I(seedScalar);
        TI y0 = TOps.I(y0Scalar), y1 = TOps.I(y1Scalar);
        TI z0 = TOps.I(z0Scalar), z1 = TOps.I(z1Scalar);
        TF sy = TOps.F(syScalar), sz = TOps.F(szScalar);
        TF scale = TOps.F(IntToUnit);

        TF xf00 = Lerp<TOps, TF, TI>(
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y0, z0)), scale),
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y0, z0)), scale), sx);
        TF xf10 = Lerp<TOps, TF, TI>(
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y1, z0)), scale),
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y1, z0)), scale), sx);
        TF xf01 = Lerp<TOps, TF, TI>(
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y0, z1)), scale),
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y0, z1)), scale), sx);
        TF xf11 = Lerp<TOps, TF, TI>(
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y1, z1)), scale),
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y1, z1)), scale), sx);

        return Lerp<TOps, TF, TI>(
            Lerp<TOps, TF, TI>(xf00, xf10, sy),
            Lerp<TOps, TF, TI>(xf01, xf11, sy), sz);
    }

    /// <summary>3D sign-bit Gradient noise returning BOTH value and exact analytical lattice derivatives.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SampleGradient3WithDeriv<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TI basePz, TF ux, TF uy, TF uz, bool useHermite,
        out TF value, out TF dlx, out TF dly, out TF dlz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fx = TOps.Floor(ux);
        TF fy = TOps.Floor(uy);
        TF fz = TOps.Floor(uz);
        TI ix = TOps.ToInt(fx);
        TI iy = TOps.ToInt(fy);
        TI iz = TOps.ToInt(fz);

        TF xd0 = TOps.Sub(ux, fx);
        TF yd0 = TOps.Sub(uy, fy);
        TF zd0 = TOps.Sub(uz, fz);
        TF xd1 = TOps.Sub(xd0, TOps.F(1f));
        TF yd1 = TOps.Sub(yd0, TOps.F(1f));
        TF zd1 = TOps.Sub(zd0, TOps.F(1f));

        SmoothCurveWithDeriv<TOps, TF, TI>(xd0, useHermite, out TF sx, out TF dsx);
        SmoothCurveWithDeriv<TOps, TF, TI>(yd0, useHermite, out TF sy, out TF dsy);
        SmoothCurveWithDeriv<TOps, TF, TI>(zd0, useHermite, out TF sz, out TF dsz);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI pz = TOps.I(PrimeZ);
        TI x0 = TOps.AddI(basePx, TOps.MulI(ix, px));
        TI y0 = TOps.AddI(basePy, TOps.MulI(iy, py));
        TI z0 = TOps.AddI(basePz, TOps.MulI(iz, pz));
        TI x1 = TOps.AddI(x0, px);
        TI y1 = TOps.AddI(y0, py);
        TI z1 = TOps.AddI(z0, pz);

        GradVecAndDot3<TOps, TF, TI>(seed, x0, y0, z0, xd0, yd0, zd0, out TF gx000, out TF gy000, out TF gz000, out TF c000);
        GradVecAndDot3<TOps, TF, TI>(seed, x1, y0, z0, xd1, yd0, zd0, out TF gx100, out TF gy100, out TF gz100, out TF c100);
        GradVecAndDot3<TOps, TF, TI>(seed, x0, y1, z0, xd0, yd1, zd0, out TF gx010, out TF gy010, out TF gz010, out TF c010);
        GradVecAndDot3<TOps, TF, TI>(seed, x1, y1, z0, xd1, yd1, zd0, out TF gx110, out TF gy110, out TF gz110, out TF c110);
        GradVecAndDot3<TOps, TF, TI>(seed, x0, y0, z1, xd0, yd0, zd1, out TF gx001, out TF gy001, out TF gz001, out TF c001);
        GradVecAndDot3<TOps, TF, TI>(seed, x1, y0, z1, xd1, yd0, zd1, out TF gx101, out TF gy101, out TF gz101, out TF c101);
        GradVecAndDot3<TOps, TF, TI>(seed, x0, y1, z1, xd0, yd1, zd1, out TF gx011, out TF gy011, out TF gz011, out TF c011);
        GradVecAndDot3<TOps, TF, TI>(seed, x1, y1, z1, xd1, yd1, zd1, out TF gx111, out TF gy111, out TF gz111, out TF c111);

        TF dc00 = TOps.Sub(c100, c000);
        TF dc10 = TOps.Sub(c110, c010);
        TF dc01 = TOps.Sub(c101, c001);
        TF dc11 = TOps.Sub(c111, c011);

        TF xf00 = TOps.Fma(sx, dc00, c000);
        TF xf10 = TOps.Fma(sx, dc10, c010);
        TF xf01 = TOps.Fma(sx, dc01, c001);
        TF xf11 = TOps.Fma(sx, dc11, c011);

        TF dy0 = TOps.Sub(xf10, xf00);
        TF dy1 = TOps.Sub(xf11, xf01);

        TF yf0 = TOps.Fma(sy, dy0, xf00);
        TF yf1 = TOps.Fma(sy, dy1, xf01);
        TF dz = TOps.Sub(yf1, yf0);

        TF scale = TOps.F(GradScale3D);
        value = TOps.Mul(TOps.Fma(sz, dz, yf0), scale);

        // Interpolated gradient vector + interpolation-weight derivative terms:
        TF igx = Lerp<TOps, TF, TI>(
            Lerp<TOps, TF, TI>(Lerp<TOps, TF, TI>(gx000, gx100, sx), Lerp<TOps, TF, TI>(gx010, gx110, sx), sy),
            Lerp<TOps, TF, TI>(Lerp<TOps, TF, TI>(gx001, gx101, sx), Lerp<TOps, TF, TI>(gx011, gx111, sx), sy), sz);
        TF igy = Lerp<TOps, TF, TI>(
            Lerp<TOps, TF, TI>(Lerp<TOps, TF, TI>(gy000, gy100, sx), Lerp<TOps, TF, TI>(gy010, gy110, sx), sy),
            Lerp<TOps, TF, TI>(Lerp<TOps, TF, TI>(gy001, gy101, sx), Lerp<TOps, TF, TI>(gy011, gy111, sx), sy), sz);
        TF igz = Lerp<TOps, TF, TI>(
            Lerp<TOps, TF, TI>(Lerp<TOps, TF, TI>(gz000, gz100, sx), Lerp<TOps, TF, TI>(gz010, gz110, sx), sy),
            Lerp<TOps, TF, TI>(Lerp<TOps, TF, TI>(gz001, gz101, sx), Lerp<TOps, TF, TI>(gz011, gz111, sx), sy), sz);

        TF dcx = Lerp<TOps, TF, TI>(Lerp<TOps, TF, TI>(dc00, dc10, sy), Lerp<TOps, TF, TI>(dc01, dc11, sy), sz);
        TF dcy = Lerp<TOps, TF, TI>(dy0, dy1, sz);

        dlx = TOps.Mul(TOps.Fma(dsx, dcx, igx), scale);
        dly = TOps.Mul(TOps.Fma(dsy, dcy, igy), scale);
        dlz = TOps.Mul(TOps.Fma(dsz, dz, igz), scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleValue3<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TI basePz, TF ux, TF uy, TF uz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fx = TOps.Floor(ux);
        TF fy = TOps.Floor(uy);
        TF fz = TOps.Floor(uz);
        TI ix = TOps.ToInt(fx);
        TI iy = TOps.ToInt(fy);
        TI iz = TOps.ToInt(fz);

        TF sx = SmoothCurve<TOps, TF, TI>(TOps.Sub(ux, fx), useHermite: true);
        TF sy = SmoothCurve<TOps, TF, TI>(TOps.Sub(uy, fy), useHermite: true);
        TF sz = SmoothCurve<TOps, TF, TI>(TOps.Sub(uz, fz), useHermite: true);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI pz = TOps.I(PrimeZ);
        TI x0 = TOps.AddI(basePx, TOps.MulI(ix, px));
        TI y0 = TOps.AddI(basePy, TOps.MulI(iy, py));
        TI z0 = TOps.AddI(basePz, TOps.MulI(iz, pz));
        TI x1 = TOps.AddI(x0, px);
        TI y1 = TOps.AddI(y0, py);
        TI z1 = TOps.AddI(z0, pz);
        TF scale = TOps.F(IntToUnit);

        TF xf00 = Lerp<TOps, TF, TI>(
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y0, z0)), scale),
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y0, z0)), scale), sx);
        TF xf10 = Lerp<TOps, TF, TI>(
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y1, z0)), scale),
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y1, z0)), scale), sx);
        TF xf01 = Lerp<TOps, TF, TI>(
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y0, z1)), scale),
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y0, z1)), scale), sx);
        TF xf11 = Lerp<TOps, TF, TI>(
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y1, z1)), scale),
            TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y1, z1)), scale), sx);

        return Lerp<TOps, TF, TI>(
            Lerp<TOps, TF, TI>(xf00, xf10, sy),
            Lerp<TOps, TF, TI>(xf01, xf11, sy), sz);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SampleValue3WithDeriv<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TI basePz, TF ux, TF uy, TF uz,
        out TF value, out TF dlx, out TF dly, out TF dlz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fx = TOps.Floor(ux);
        TF fy = TOps.Floor(uy);
        TF fz = TOps.Floor(uz);
        TI ix = TOps.ToInt(fx);
        TI iy = TOps.ToInt(fy);
        TI iz = TOps.ToInt(fz);

        SmoothCurveWithDeriv<TOps, TF, TI>(TOps.Sub(ux, fx), useHermite: true, out TF sx, out TF dsx);
        SmoothCurveWithDeriv<TOps, TF, TI>(TOps.Sub(uy, fy), useHermite: true, out TF sy, out TF dsy);
        SmoothCurveWithDeriv<TOps, TF, TI>(TOps.Sub(uz, fz), useHermite: true, out TF sz, out TF dsz);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI pz = TOps.I(PrimeZ);
        TI x0 = TOps.AddI(basePx, TOps.MulI(ix, px));
        TI y0 = TOps.AddI(basePy, TOps.MulI(iy, py));
        TI z0 = TOps.AddI(basePz, TOps.MulI(iz, pz));
        TI x1 = TOps.AddI(x0, px);
        TI y1 = TOps.AddI(y0, py);
        TI z1 = TOps.AddI(z0, pz);
        TF scale = TOps.F(IntToUnit);

        TF v000 = TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y0, z0)), scale);
        TF v100 = TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y0, z0)), scale);
        TF v010 = TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y1, z0)), scale);
        TF v110 = TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y1, z0)), scale);
        TF v001 = TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y0, z1)), scale);
        TF v101 = TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y0, z1)), scale);
        TF v011 = TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x0, y1, z1)), scale);
        TF v111 = TOps.Mul(TOps.ToFloat(Hash3<TOps, TF, TI>(seed, x1, y1, z1)), scale);

        TF dx00 = TOps.Sub(v100, v000);
        TF dx10 = TOps.Sub(v110, v010);
        TF dx01 = TOps.Sub(v101, v001);
        TF dx11 = TOps.Sub(v111, v011);

        TF xf00 = TOps.Fma(sx, dx00, v000);
        TF xf10 = TOps.Fma(sx, dx10, v010);
        TF xf01 = TOps.Fma(sx, dx01, v001);
        TF xf11 = TOps.Fma(sx, dx11, v011);

        TF dy0 = TOps.Sub(xf10, xf00);
        TF dy1 = TOps.Sub(xf11, xf01);
        TF yf0 = TOps.Fma(sy, dy0, xf00);
        TF yf1 = TOps.Fma(sy, dy1, xf01);
        TF dz = TOps.Sub(yf1, yf0);

        value = TOps.Fma(sz, dz, yf0);
        dlx = TOps.Mul(dsx, Lerp<TOps, TF, TI>(Lerp<TOps, TF, TI>(dx00, dx10, sy), Lerp<TOps, TF, TI>(dx01, dx11, sy), sz));
        dly = TOps.Mul(dsy, Lerp<TOps, TF, TI>(dy0, dy1, sz));
        dlz = TOps.Mul(dsz, dz);
    }

    /// <summary>Branchless 4-corner 3D Tetrahedral Simplex noise on pre-skewed coordinates <c>(xs, ys, zs)</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleSimplex3<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TI basePz, TF xs, TF ys, TF zs)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fi = TOps.Floor(xs);
        TF fj = TOps.Floor(ys);
        TF fk = TOps.Floor(zs);
        TI i = TOps.ToInt(fi);
        TI j = TOps.ToInt(fj);
        TI k = TOps.ToInt(fk);

        TF xi = TOps.Sub(xs, fi);
        TF yi = TOps.Sub(ys, fj);
        TF zi = TOps.Sub(zs, fk);
        TF t = TOps.Mul(TOps.Add(TOps.Add(xi, yi), zi), TOps.F(G3));

        TF x0 = TOps.Sub(xi, t);
        TF y0 = TOps.Sub(yi, t);
        TF z0 = TOps.Sub(zi, t);

        TI xGeY = TOps.GreaterThanOrEqualF(x0, y0);
        TI yGeZ = TOps.GreaterThanOrEqualF(y0, z0);
        TI xGeZ = TOps.GreaterThanOrEqualF(x0, z0);

        // First simplex step (largest coordinate):
        TI i1m = TOps.AndI(xGeY, xGeZ);
        TI j1m = TOps.AndI(TOps.XorI(xGeY, TOps.I(-1)), yGeZ);
        TI k1m = TOps.XorI(TOps.OrI(i1m, j1m), TOps.I(-1));

        // Second simplex step (top two coordinates):
        TI i2m = TOps.OrI(xGeY, xGeZ);
        TI j2m = TOps.OrI(TOps.XorI(xGeY, TOps.I(-1)), yGeZ);
        TI k2m = TOps.OrI(TOps.XorI(xGeZ, TOps.I(-1)), TOps.XorI(yGeZ, TOps.I(-1)));

        TF one = TOps.F(1f);
        TF g3 = TOps.F(G3);
        TF g3_2 = TOps.F(2f * G3);

        TF x1 = TOps.Add(TOps.Sub(x0, TOps.AndF(i1m, one)), g3);
        TF y1 = TOps.Add(TOps.Sub(y0, TOps.AndF(j1m, one)), g3);
        TF z1 = TOps.Add(TOps.Sub(z0, TOps.AndF(k1m, one)), g3);

        TF x2 = TOps.Add(TOps.Sub(x0, TOps.AndF(i2m, one)), g3_2);
        TF y2 = TOps.Add(TOps.Sub(y0, TOps.AndF(j2m, one)), g3_2);
        TF z2 = TOps.Add(TOps.Sub(z0, TOps.AndF(k2m, one)), g3_2);

        TF x3 = TOps.Add(x0, TOps.F(3f * G3 - 1f));
        TF y3 = TOps.Add(y0, TOps.F(3f * G3 - 1f));
        TF z3 = TOps.Add(z0, TOps.F(3f * G3 - 1f));

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI pz = TOps.I(PrimeZ);
        TI p0x = TOps.AddI(basePx, TOps.MulI(i, px));
        TI p0y = TOps.AddI(basePy, TOps.MulI(j, py));
        TI p0z = TOps.AddI(basePz, TOps.MulI(k, pz));

        TF n0 = SimplexCorner3<TOps, TF, TI>(seed, p0x, p0y, p0z, x0, y0, z0);
        TF n1 = SimplexCorner3<TOps, TF, TI>(seed,
            TOps.AddI(p0x, TOps.AndI(i1m, px)),
            TOps.AddI(p0y, TOps.AndI(j1m, py)),
            TOps.AddI(p0z, TOps.AndI(k1m, pz)), x1, y1, z1);
        TF n2 = SimplexCorner3<TOps, TF, TI>(seed,
            TOps.AddI(p0x, TOps.AndI(i2m, px)),
            TOps.AddI(p0y, TOps.AndI(j2m, py)),
            TOps.AddI(p0z, TOps.AndI(k2m, pz)), x2, y2, z2);
        TF n3 = SimplexCorner3<TOps, TF, TI>(seed,
            TOps.AddI(p0x, px), TOps.AddI(p0y, py), TOps.AddI(p0z, pz), x3, y3, z3);

        return TOps.Mul(TOps.Add(TOps.Add(n0, n1), TOps.Add(n2, n3)), TOps.F(SimplexScale3D));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TF SimplexCorner3<TOps, TF, TI>(
        TI seed, TI xp, TI yp, TI zp, TF dx, TF dy, TF dz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF a = TOps.Max(TOps.F(0f), TOps.Fnma(dz, dz, TOps.Fnma(dy, dy, TOps.Fnma(dx, dx, TOps.F(0.5f)))));
        TF a2 = TOps.Mul(a, a);
        return TOps.Mul(TOps.Mul(a2, a), GradDot3<TOps, TF, TI>(seed, xp, yp, zp, dx, dy, dz));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SampleSimplex3WithDeriv<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TI basePz, TF xs, TF ys, TF zs,
        out TF value, out TF dlx, out TF dly, out TF dlz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF fi = TOps.Floor(xs);
        TF fj = TOps.Floor(ys);
        TF fk = TOps.Floor(zs);
        TI i = TOps.ToInt(fi);
        TI j = TOps.ToInt(fj);
        TI k = TOps.ToInt(fk);

        TF xi = TOps.Sub(xs, fi);
        TF yi = TOps.Sub(ys, fj);
        TF zi = TOps.Sub(zs, fk);
        TF t = TOps.Mul(TOps.Add(TOps.Add(xi, yi), zi), TOps.F(G3));

        TF x0 = TOps.Sub(xi, t);
        TF y0 = TOps.Sub(yi, t);
        TF z0 = TOps.Sub(zi, t);

        TI xGeY = TOps.GreaterThanOrEqualF(x0, y0);
        TI yGeZ = TOps.GreaterThanOrEqualF(y0, z0);
        TI xGeZ = TOps.GreaterThanOrEqualF(x0, z0);

        TI i1m = TOps.AndI(xGeY, xGeZ);
        TI j1m = TOps.AndI(TOps.XorI(xGeY, TOps.I(-1)), yGeZ);
        TI k1m = TOps.XorI(TOps.OrI(i1m, j1m), TOps.I(-1));

        TI i2m = TOps.OrI(xGeY, xGeZ);
        TI j2m = TOps.OrI(TOps.XorI(xGeY, TOps.I(-1)), yGeZ);
        TI k2m = TOps.OrI(TOps.XorI(xGeZ, TOps.I(-1)), TOps.XorI(yGeZ, TOps.I(-1)));

        TF one = TOps.F(1f);
        TF g3 = TOps.F(G3);
        TF g3_2 = TOps.F(2f * G3);

        TF x1 = TOps.Add(TOps.Sub(x0, TOps.AndF(i1m, one)), g3);
        TF y1 = TOps.Add(TOps.Sub(y0, TOps.AndF(j1m, one)), g3);
        TF z1 = TOps.Add(TOps.Sub(z0, TOps.AndF(k1m, one)), g3);

        TF x2 = TOps.Add(TOps.Sub(x0, TOps.AndF(i2m, one)), g3_2);
        TF y2 = TOps.Add(TOps.Sub(y0, TOps.AndF(j2m, one)), g3_2);
        TF z2 = TOps.Add(TOps.Sub(z0, TOps.AndF(k2m, one)), g3_2);

        TF x3 = TOps.Add(x0, TOps.F(3f * G3 - 1f));
        TF y3 = TOps.Add(y0, TOps.F(3f * G3 - 1f));
        TF z3 = TOps.Add(z0, TOps.F(3f * G3 - 1f));

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI pz = TOps.I(PrimeZ);
        TI p0x = TOps.AddI(basePx, TOps.MulI(i, px));
        TI p0y = TOps.AddI(basePy, TOps.MulI(j, py));
        TI p0z = TOps.AddI(basePz, TOps.MulI(k, pz));

        TF val = TOps.F(0f), dx = TOps.F(0f), dy = TOps.F(0f), dz = TOps.F(0f);
        SimplexCorner3Deriv<TOps, TF, TI>(seed, p0x, p0y, p0z, x0, y0, z0, ref val, ref dx, ref dy, ref dz);
        SimplexCorner3Deriv<TOps, TF, TI>(seed,
            TOps.AddI(p0x, TOps.AndI(i1m, px)),
            TOps.AddI(p0y, TOps.AndI(j1m, py)),
            TOps.AddI(p0z, TOps.AndI(k1m, pz)), x1, y1, z1, ref val, ref dx, ref dy, ref dz);
        SimplexCorner3Deriv<TOps, TF, TI>(seed,
            TOps.AddI(p0x, TOps.AndI(i2m, px)),
            TOps.AddI(p0y, TOps.AndI(j2m, py)),
            TOps.AddI(p0z, TOps.AndI(k2m, pz)), x2, y2, z2, ref val, ref dx, ref dy, ref dz);
        SimplexCorner3Deriv<TOps, TF, TI>(seed,
            TOps.AddI(p0x, px), TOps.AddI(p0y, py), TOps.AddI(p0z, pz), x3, y3, z3, ref val, ref dx, ref dy, ref dz);

        // Chain rule from unskewed offset d(x0,y0,z0) back to pre-skewed input d(xs,ys,zs): J = I - G3 * 1*1^T
        TF unskew = TOps.Mul(TOps.Add(TOps.Add(dx, dy), dz), g3);
        TF sc = TOps.F(SimplexScale3D);
        value = TOps.Mul(val, sc);
        dlx = TOps.Mul(TOps.Sub(dx, unskew), sc);
        dly = TOps.Mul(TOps.Sub(dy, unskew), sc);
        dlz = TOps.Mul(TOps.Sub(dz, unskew), sc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SimplexCorner3Deriv<TOps, TF, TI>(
        TI seed, TI xp, TI yp, TI zp, TF qx, TF qy, TF qz,
        ref TF val, ref TF dx, ref TF dy, ref TF dz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF a = TOps.Max(TOps.F(0f), TOps.Fnma(qz, qz, TOps.Fnma(qy, qy, TOps.Fnma(qx, qx, TOps.F(0.5f)))));
        TF a2 = TOps.Mul(a, a);
        TF a3 = TOps.Mul(a2, a);
        GradVecAndDot3<TOps, TF, TI>(seed, xp, yp, zp, qx, qy, qz, out TF gx, out TF gy, out TF gz, out TF dot);
        val = TOps.Fma(a3, dot, val);
        TF k = TOps.Mul(TOps.F(-6f), TOps.Mul(a2, dot));
        dx = TOps.Fma(a3, gx, TOps.Fma(k, qx, dx));
        dy = TOps.Fma(a3, gy, TOps.Fma(k, qy, dy));
        dz = TOps.Fma(a3, gz, TOps.Fma(k, qz, dz));
    }

    /// <summary>Exact seam-free 2x2x2 half-cell jittered 3D Cellular Worley distance field in <c>[-1, 1]</c> (8 cells instead of 27).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF SampleCellular3<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TI basePz, TF ux, TF uy, TF uz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF sx = TOps.Sub(ux, TOps.F(0.5f));
        TF sy = TOps.Sub(uy, TOps.F(0.5f));
        TF sz = TOps.Sub(uz, TOps.F(0.5f));
        TF fx = TOps.Floor(sx);
        TF fy = TOps.Floor(sy);
        TF fz = TOps.Floor(sz);
        TI ix = TOps.ToInt(fx);
        TI iy = TOps.ToInt(fy);
        TI iz = TOps.ToInt(fz);
        TF rx = TOps.Sub(sx, fx);
        TF ry = TOps.Sub(sy, fy);
        TF rz = TOps.Sub(sz, fz);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI pz = TOps.I(PrimeZ);
        TI x0 = TOps.AddI(basePx, TOps.MulI(ix, px));
        TI y0 = TOps.AddI(basePy, TOps.MulI(iy, py));
        TI z0 = TOps.AddI(basePz, TOps.MulI(iz, pz));
        TI x1 = TOps.AddI(x0, px);
        TI y1 = TOps.AddI(y0, py);
        TI z1 = TOps.AddI(z0, pz);

        TF minD2 = TOps.F(4f);
        CellDist3<TOps, TF, TI>(seed, x0, y0, z0, TOps.F(0f), TOps.F(0f), TOps.F(0f), rx, ry, rz, ref minD2);
        CellDist3<TOps, TF, TI>(seed, x1, y0, z0, TOps.F(1f), TOps.F(0f), TOps.F(0f), rx, ry, rz, ref minD2);
        CellDist3<TOps, TF, TI>(seed, x0, y1, z0, TOps.F(0f), TOps.F(1f), TOps.F(0f), rx, ry, rz, ref minD2);
        CellDist3<TOps, TF, TI>(seed, x1, y1, z0, TOps.F(1f), TOps.F(1f), TOps.F(0f), rx, ry, rz, ref minD2);
        CellDist3<TOps, TF, TI>(seed, x0, y0, z1, TOps.F(0f), TOps.F(0f), TOps.F(1f), rx, ry, rz, ref minD2);
        CellDist3<TOps, TF, TI>(seed, x1, y0, z1, TOps.F(1f), TOps.F(0f), TOps.F(1f), rx, ry, rz, ref minD2);
        CellDist3<TOps, TF, TI>(seed, x0, y1, z1, TOps.F(0f), TOps.F(1f), TOps.F(1f), rx, ry, rz, ref minD2);
        CellDist3<TOps, TF, TI>(seed, x1, y1, z1, TOps.F(1f), TOps.F(1f), TOps.F(1f), rx, ry, rz, ref minD2);

        TF dist = TOps.Min(TOps.F(0.75f), TOps.Sqrt(minD2));
        return TOps.Fma(dist, TOps.F(2f / 0.75f), TOps.F(-1f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CellDist3<TOps, TF, TI>(
        TI seed, TI xp, TI yp, TI zp, TF cx, TF cy, TF cz, TF rx, TF ry, TF rz, ref TF minD2)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hx = Hash3<TOps, TF, TI>(seed, xp, yp, zp);
        TI hy = TOps.MulI(hx, TOps.I(Mixer1));
        TI hz = TOps.MulI(hy, TOps.I(Mixer2));
        TF jit = TOps.F(0.25f * IntToUnit);
        TF dx = TOps.Sub(TOps.Fma(TOps.ToFloat(hx), jit, cx), rx);
        TF dy = TOps.Sub(TOps.Fma(TOps.ToFloat(hy), jit, cy), ry);
        TF dz = TOps.Sub(TOps.Fma(TOps.ToFloat(hz), jit, cz), rz);
        minD2 = TOps.Min(minD2, TOps.Fma(dx, dx, TOps.Fma(dy, dy, TOps.Mul(dz, dz))));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SampleCellular3WithDeriv<TOps, TF, TI>(
        TI seed, TI basePx, TI basePy, TI basePz, TF ux, TF uy, TF uz,
        out TF value, out TF dlx, out TF dly, out TF dlz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF sx = TOps.Sub(ux, TOps.F(0.5f));
        TF sy = TOps.Sub(uy, TOps.F(0.5f));
        TF sz = TOps.Sub(uz, TOps.F(0.5f));
        TF fx = TOps.Floor(sx);
        TF fy = TOps.Floor(sy);
        TF fz = TOps.Floor(sz);
        TI ix = TOps.ToInt(fx);
        TI iy = TOps.ToInt(fy);
        TI iz = TOps.ToInt(fz);
        TF rx = TOps.Sub(sx, fx);
        TF ry = TOps.Sub(sy, fy);
        TF rz = TOps.Sub(sz, fz);

        TI px = TOps.I(PrimeX);
        TI py = TOps.I(PrimeY);
        TI pz = TOps.I(PrimeZ);
        TI x0 = TOps.AddI(basePx, TOps.MulI(ix, px));
        TI y0 = TOps.AddI(basePy, TOps.MulI(iy, py));
        TI z0 = TOps.AddI(basePz, TOps.MulI(iz, pz));
        TI x1 = TOps.AddI(x0, px);
        TI y1 = TOps.AddI(y0, py);
        TI z1 = TOps.AddI(z0, pz);

        TF minD2 = TOps.F(4f);
        TF bestDx = TOps.F(0f), bestDy = TOps.F(0f), bestDz = TOps.F(0f);

        CellDist3Deriv<TOps, TF, TI>(seed, x0, y0, z0, TOps.F(0f), TOps.F(0f), TOps.F(0f), rx, ry, rz, ref minD2, ref bestDx, ref bestDy, ref bestDz);
        CellDist3Deriv<TOps, TF, TI>(seed, x1, y0, z0, TOps.F(1f), TOps.F(0f), TOps.F(0f), rx, ry, rz, ref minD2, ref bestDx, ref bestDy, ref bestDz);
        CellDist3Deriv<TOps, TF, TI>(seed, x0, y1, z0, TOps.F(0f), TOps.F(1f), TOps.F(0f), rx, ry, rz, ref minD2, ref bestDx, ref bestDy, ref bestDz);
        CellDist3Deriv<TOps, TF, TI>(seed, x1, y1, z0, TOps.F(1f), TOps.F(1f), TOps.F(0f), rx, ry, rz, ref minD2, ref bestDx, ref bestDy, ref bestDz);
        CellDist3Deriv<TOps, TF, TI>(seed, x0, y0, z1, TOps.F(0f), TOps.F(0f), TOps.F(1f), rx, ry, rz, ref minD2, ref bestDx, ref bestDy, ref bestDz);
        CellDist3Deriv<TOps, TF, TI>(seed, x1, y0, z1, TOps.F(1f), TOps.F(0f), TOps.F(1f), rx, ry, rz, ref minD2, ref bestDx, ref bestDy, ref bestDz);
        CellDist3Deriv<TOps, TF, TI>(seed, x0, y1, z1, TOps.F(0f), TOps.F(1f), TOps.F(1f), rx, ry, rz, ref minD2, ref bestDx, ref bestDy, ref bestDz);
        CellDist3Deriv<TOps, TF, TI>(seed, x1, y1, z1, TOps.F(1f), TOps.F(1f), TOps.F(1f), rx, ry, rz, ref minD2, ref bestDx, ref bestDy, ref bestDz);

        TF rawDist = TOps.Sqrt(minD2);
        TI clamped = TOps.GreaterThanOrEqualF(rawDist, TOps.F(0.75f));
        TF dist = TOps.Min(TOps.F(0.75f), rawDist);
        value = TOps.Fma(dist, TOps.F(2f / 0.75f), TOps.F(-1f));
        TF invDist = TOps.SelectF(clamped, TOps.F(0f), TOps.Div(TOps.F(2f / 0.75f), TOps.Max(rawDist, TOps.F(1e-5f))));
        dlx = TOps.Mul(bestDx, invDist);
        dly = TOps.Mul(bestDy, invDist);
        dlz = TOps.Mul(bestDz, invDist);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CellDist3Deriv<TOps, TF, TI>(
        TI seed, TI xp, TI yp, TI zp, TF cx, TF cy, TF cz, TF rx, TF ry, TF rz,
        ref TF minD2, ref TF bestDx, ref TF bestDy, ref TF bestDz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hx = Hash3<TOps, TF, TI>(seed, xp, yp, zp);
        TI hy = TOps.MulI(hx, TOps.I(Mixer1));
        TI hz = TOps.MulI(hy, TOps.I(Mixer2));
        TF jit = TOps.F(0.25f * IntToUnit);
        TF dx = TOps.Sub(rx, TOps.Fma(TOps.ToFloat(hx), jit, cx));
        TF dy = TOps.Sub(ry, TOps.Fma(TOps.ToFloat(hy), jit, cy));
        TF dz = TOps.Sub(rz, TOps.Fma(TOps.ToFloat(hz), jit, cz));
        TF d2 = TOps.Fma(dx, dx, TOps.Fma(dy, dy, TOps.Mul(dz, dz)));
        TI better = TOps.LessThanF(d2, minD2);
        minD2 = TOps.SelectF(better, d2, minD2);
        bestDx = TOps.SelectF(better, dx, bestDx);
        bestDy = TOps.SelectF(better, dy, bestDy);
        bestDz = TOps.SelectF(better, dz, bestDz);
    }

    // =========================================================================
    // Zero-Mean Fractal Shaping
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF ShapeOctave<TOps, TF, TI>(TF n, FractalType2 fractal, bool zeroMeanSubOctave)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        return fractal switch
        {
            FractalType2.Ridged => TOps.Fnma(
                TOps.Abs(n),
                TOps.F(2f),
                TOps.F(zeroMeanSubOctave ? 1f - RidgedZeroMeanBias : 1f)),
            FractalType2.Billow => TOps.Fma(
                TOps.Abs(n),
                TOps.F(2f),
                TOps.F(zeroMeanSubOctave ? -1f + RidgedZeroMeanBias : -1f)),
            _ => n
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void ShapeOctaveWithDeriv<TOps, TF, TI>(
        ref TF n, ref TF dx, ref TF dy, ref TF dz, FractalType2 fractal, bool zeroMeanSubOctave)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        if (fractal == FractalType2.Ridged)
        {
            // d/dx (1 - 2*|n|) = -2 * sign(n) * dn/dx
            TF factor = TOps.FlipSign(TOps.F(-2f), TOps.AsInt(n));
            n = TOps.Fnma(TOps.Abs(n), TOps.F(2f), TOps.F(zeroMeanSubOctave ? 1f - RidgedZeroMeanBias : 1f));
            dx = TOps.Mul(dx, factor);
            dy = TOps.Mul(dy, factor);
            dz = TOps.Mul(dz, factor);
        }
        else if (fractal == FractalType2.Billow)
        {
            TF factor = TOps.FlipSign(TOps.F(2f), TOps.AsInt(n));
            n = TOps.Fma(TOps.Abs(n), TOps.F(2f), TOps.F(zeroMeanSubOctave ? -1f + RidgedZeroMeanBias : -1f));
            dx = TOps.Mul(dx, factor);
            dy = TOps.Mul(dy, factor);
            dz = TOps.Mul(dz, factor);
        }
    }
}
