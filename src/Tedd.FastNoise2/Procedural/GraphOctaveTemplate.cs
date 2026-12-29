using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Tedd.FastNoise2.Internal;

namespace Tedd.FastNoise2.Procedural;

/// <summary>
/// Compact 32-byte per-octave chunk origin state (<c>BasePrimed + Frac</c>).
/// Matches GPU <c>Fn2OctaveOrigin</c> (<c>uvec4 basePrimed; vec4 frac;</c>) byte-for-byte.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 32)]
internal struct OctaveOrigin
{
    public int BasePx;
    public int BasePy;
    public int BasePz;
    public int Pad0;
    public float FracX;
    public float FracY;
    public float FracZ;
    public float Pad1;
}

/// <summary>
/// Compile-time prebaked per-octave template with folded affine coordinate matrix (<c>M_eff = M_octave * A</c>)
/// and folded layer amplitude (<c>Amplitude * AmplitudeScale</c>). Shared by CPU SIMD/JIT kernels, interval bounds,
/// and GPU constant-baked GLSL shaders.
/// </summary>
internal readonly struct GraphOctaveTemplate
{
    public readonly int NodeId;
    public readonly int OctaveIndex;
    public readonly int Seed;
    public readonly NoiseType2 NoiseType;
    public readonly FractalType2 FractalType;
    public readonly bool Is3D;
    public readonly bool IsAffineFolded;
    public readonly bool IsRotated;
    public readonly bool UseHermite;
    public readonly bool ZeroMeanSub;
    public readonly float Amplitude;
    public readonly float Frequency;
    public readonly byte AxisMask; // bit0=X, bit1=Y, bit2=Z

    // Effective post-skew double matrix for exact planetary double origin -> (BasePrimed, Frac):
    public readonly double D00, D01, D02, DT0;
    public readonly double D10, D11, D12, DT1;
    public readonly double D20, D21, D22, DT2;

    // Effective pre-skew float matrix (R_oct * freq * A) for rigorous anisotropic Lipschitz / Taylor bounds:
    public readonly float Pre00, Pre01, Pre02;
    public readonly float Pre10, Pre11, Pre12;
    public readonly float Pre20, Pre21, Pre22;

    // Effective post-skew float32 matrix for inner SIMD & GPU loops:
    public readonly float M00, M01, M02;
    public readonly float M10, M11, M12;
    public readonly float M20, M21, M22;

    public GraphOctaveTemplate(
        int nodeId, int octaveIndex, int seed,
        NoiseType2 noiseType, FractalType2 fractalType,
        bool is3D, bool isAffineFolded, bool isRotated, bool useHermite, bool zeroMeanSub,
        float amplitude, float frequency, byte axisMask,
        double d00, double d01, double d02, double dt0,
        double d10, double d11, double d12, double dt1,
        double d20, double d21, double d22, double dt2,
        float pre00, float pre01, float pre02,
        float pre10, float pre11, float pre12,
        float pre20, float pre21, float pre22)
    {
        NodeId = nodeId;
        OctaveIndex = octaveIndex;
        Seed = seed;
        NoiseType = noiseType;
        FractalType = fractalType;
        Is3D = is3D;
        IsAffineFolded = isAffineFolded;
        IsRotated = isRotated;
        UseHermite = useHermite;
        ZeroMeanSub = zeroMeanSub;
        Amplitude = amplitude;
        Frequency = frequency;
        AxisMask = axisMask;

        D00 = d00; D01 = d01; D02 = d02; DT0 = dt0;
        D10 = d10; D11 = d11; D12 = d12; DT1 = dt1;
        D20 = d20; D21 = d21; D22 = d22; DT2 = dt2;

        Pre00 = pre00; Pre01 = pre01; Pre02 = pre02;
        Pre10 = pre10; Pre11 = pre11; Pre12 = pre12;
        Pre20 = pre20; Pre21 = pre21; Pre22 = pre22;

        M00 = (float)d00; M01 = (float)d01; M02 = (float)d02;
        M10 = (float)d10; M11 = (float)d11; M12 = (float)d12;
        M20 = (float)d20; M21 = (float)d21; M22 = (float)d22;
    }

    public static GraphOctaveTemplate[] BuildForNode(int nodeId, bool is3D, in GraphNoiseSpec2 spec)
    {
        if (spec.AmplitudeScale == 0f || (spec.LastOctaveFade <= 0f && spec.ActiveOctaves <= 1))
            return Array.Empty<GraphOctaveTemplate>();

        int count = spec.ActiveOctaves;
        var arr = new GraphOctaveTemplate[count];
        bool rotate = spec.OctaveRotation == OctaveRotationMode.RotateOctaves && spec.FractalType != FractalType2.None;
        float amp = spec.FractalBounding;
        double freq = spec.Frequency;
        bool hasAffine = spec.AffineTransform.HasValue;
        GraphAffineTransform tf = hasAffine ? spec.AffineTransform!.Value : default;

        for (int o = 0; o < count; o++)
        {
            float oa = ((o == count - 1) ? amp * spec.LastOctaveFade : amp) * spec.AmplitudeScale;
            int seed = unchecked(spec.Seed + o * 1013);
            bool useHermite = o >= 2;
            bool zm = o > 0;

            if (!is3D)
            {
                OctaveFrame2D.ComputeMatrix(o, freq, rotate, NoiseType2.Gradient,
                    out double p00, out double p01, out double p10, out double p11);
                OctaveFrame2D.ComputeMatrix(o, freq, rotate, spec.NoiseType,
                    out double r00, out double r01, out double r10, out double r11);

                if (hasAffine)
                {
                    double d00 = r00 * tf.A00 + r01 * tf.A10;
                    double d01 = r00 * tf.A01 + r01 * tf.A11;
                    double d02 = r00 * tf.A02 + r01 * tf.A12;
                    double dt0 = r00 * tf.T0 + r01 * tf.T1;

                    double d10 = r10 * tf.A00 + r11 * tf.A10;
                    double d11 = r10 * tf.A01 + r11 * tf.A11;
                    double d12 = r10 * tf.A02 + r11 * tf.A12;
                    double dt1 = r10 * tf.T0 + r11 * tf.T1;

                    float pre00 = (float)(p00 * tf.A00 + p01 * tf.A10);
                    float pre01 = (float)(p00 * tf.A01 + p01 * tf.A11);
                    float pre02 = (float)(p00 * tf.A02 + p01 * tf.A12);
                    float pre10 = (float)(p10 * tf.A00 + p11 * tf.A10);
                    float pre11 = (float)(p10 * tf.A01 + p11 * tf.A11);
                    float pre12 = (float)(p10 * tf.A02 + p11 * tf.A12);

                    bool isRot = (d01 != 0.0 || d02 != 0.0 || d10 != 0.0 || d12 != 0.0);
                    arr[o] = new GraphOctaveTemplate(
                        nodeId, o, seed, spec.NoiseType, spec.FractalType,
                        is3D: false, isAffineFolded: true, isRotated: isRot, useHermite: useHermite, zeroMeanSub: zm,
                        amplitude: oa, frequency: (float)freq, axisMask: tf.AxisMask,
                        d00, d01, d02, dt0,
                        d10, d11, d12, dt1,
                        0.0, 0.0, 0.0, 0.0,
                        pre00, pre01, pre02,
                        pre10, pre11, pre12,
                        0f, 0f, 0f);
                }
                else
                {
                    bool isRot = (rotate && o > 0) || spec.NoiseType == NoiseType2.Simplex;
                    arr[o] = new GraphOctaveTemplate(
                        nodeId, o, seed, spec.NoiseType, spec.FractalType,
                        is3D: false, isAffineFolded: false, isRotated: isRot, useHermite: useHermite, zeroMeanSub: zm,
                        amplitude: oa, frequency: (float)freq, axisMask: 0,
                        r00, r01, 0.0, 0.0,
                        r10, r11, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0,
                        (float)p00, (float)p01, 0f,
                        (float)p10, (float)p11, 0f,
                        0f, 0f, 0f);
                }
            }
            else
            {
                OctaveFrame3D.ComputeMatrix(o, freq, rotate, NoiseType2.Gradient,
                    out double p00, out double p01, out double p02,
                    out double p10, out double p11, out double p12,
                    out double p20, out double p21, out double p22);
                OctaveFrame3D.ComputeMatrix(o, freq, rotate, spec.NoiseType,
                    out double r00, out double r01, out double r02,
                    out double r10, out double r11, out double r12,
                    out double r20, out double r21, out double r22);

                if (hasAffine)
                {
                    double d00 = r00 * tf.A00 + r01 * tf.A10 + r02 * tf.A20;
                    double d01 = r00 * tf.A01 + r01 * tf.A11 + r02 * tf.A21;
                    double d02 = r00 * tf.A02 + r01 * tf.A12 + r02 * tf.A22;
                    double dt0 = r00 * tf.T0 + r01 * tf.T1 + r02 * tf.T2;

                    double d10 = r10 * tf.A00 + r11 * tf.A10 + r12 * tf.A20;
                    double d11 = r10 * tf.A01 + r11 * tf.A11 + r12 * tf.A21;
                    double d12 = r10 * tf.A02 + r11 * tf.A12 + r12 * tf.A22;
                    double dt1 = r10 * tf.T0 + r11 * tf.T1 + r12 * tf.T2;

                    double d20 = r20 * tf.A00 + r21 * tf.A10 + r22 * tf.A20;
                    double d21 = r20 * tf.A01 + r21 * tf.A11 + r22 * tf.A21;
                    double d22 = r20 * tf.A02 + r21 * tf.A12 + r22 * tf.A22;
                    double dt2 = r20 * tf.T0 + r21 * tf.T1 + r22 * tf.T2;

                    float pre00 = (float)(p00 * tf.A00 + p01 * tf.A10 + p02 * tf.A20);
                    float pre01 = (float)(p00 * tf.A01 + p01 * tf.A11 + p02 * tf.A21);
                    float pre02 = (float)(p00 * tf.A02 + p01 * tf.A12 + p02 * tf.A22);

                    float pre10 = (float)(p10 * tf.A00 + p11 * tf.A10 + p12 * tf.A20);
                    float pre11 = (float)(p10 * tf.A01 + p11 * tf.A11 + p12 * tf.A21);
                    float pre12 = (float)(p10 * tf.A02 + p11 * tf.A12 + p12 * tf.A22);

                    float pre20 = (float)(p20 * tf.A00 + p21 * tf.A10 + p22 * tf.A20);
                    float pre21 = (float)(p20 * tf.A01 + p21 * tf.A11 + p22 * tf.A21);
                    float pre22 = (float)(p20 * tf.A02 + p21 * tf.A12 + p22 * tf.A22);

                    bool isRot = (d01 != 0.0 || d02 != 0.0 || d10 != 0.0 || d12 != 0.0 || d20 != 0.0 || d21 != 0.0);
                    arr[o] = new GraphOctaveTemplate(
                        nodeId, o, seed, spec.NoiseType, spec.FractalType,
                        is3D: true, isAffineFolded: true, isRotated: isRot, useHermite: useHermite, zeroMeanSub: zm,
                        amplitude: oa, frequency: (float)freq, axisMask: tf.AxisMask,
                        d00, d01, d02, dt0,
                        d10, d11, d12, dt1,
                        d20, d21, d22, dt2,
                        pre00, pre01, pre02,
                        pre10, pre11, pre12,
                        pre20, pre21, pre22);
                }
                else
                {
                    bool isRot = (rotate && o > 0) || spec.NoiseType == NoiseType2.Simplex;
                    arr[o] = new GraphOctaveTemplate(
                        nodeId, o, seed, spec.NoiseType, spec.FractalType,
                        is3D: true, isAffineFolded: false, isRotated: isRot, useHermite: useHermite, zeroMeanSub: zm,
                        amplitude: oa, frequency: (float)freq, axisMask: 0,
                        r00, r01, r02, 0.0,
                        r10, r11, r12, 0.0,
                        r20, r21, r22, 0.0,
                        (float)p00, (float)p01, (float)p02,
                        (float)p10, (float)p11, (float)p12,
                        (float)p20, (float)p21, (float)p22);
                }
            }

            freq *= spec.Lacunarity;
            amp *= spec.Gain;
        }

        return arr;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void FillOrigin(double ox, double oy, double oz, out OctaveOrigin dst)
    {
        dst = default;
        if (!IsAffineFolded)
            return;

        double ux0 = D00 * ox + D01 * oy + D02 * oz + DT0;
        double uy0 = D10 * ox + D11 * oy + D12 * oz + DT1;
        long cx0 = (long)Math.Floor(ux0);
        long cy0 = (long)Math.Floor(uy0);
        dst.BasePx = unchecked((int)(cx0 * FastKernels2.PrimeX));
        dst.BasePy = unchecked((int)(cy0 * FastKernels2.PrimeY));
        dst.FracX = (float)(ux0 - cx0);
        dst.FracY = (float)(uy0 - cy0);

        if (Is3D)
        {
            double uz0 = D20 * ox + D21 * oy + D22 * oz + DT2;
            long cz0 = (long)Math.Floor(uz0);
            dst.BasePz = unchecked((int)(cz0 * FastKernels2.PrimeZ));
            dst.FracZ = (float)(uz0 - cz0);
        }
    }
}
