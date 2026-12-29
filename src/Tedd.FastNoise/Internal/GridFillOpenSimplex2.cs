using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.FastNoise.Internal.Kernels;

namespace Tedd.FastNoise.Internal;

/// <summary>
/// Direct AVX2 <see cref="Vector256{T}"/> OpenSimplex2 2D and 3D row loops and multi-octave
/// evaluators.
/// <para>
/// In 2D, processes L1-resident 256-float row tiles octave-by-octave (MEM-11 / JIT-11): low-frequency
/// octaves cache all 4 simplex-cell gradients across consecutive 8-lane vectors (single <c>VPTEST</c>
/// hit = zero hashes and zero table loads), medium-frequency octaves use a branchless X-straddle
/// scalar-gradient kernel, and high-frequency octaves run pure branchless vector gradients.
/// </para>
/// <para>
/// In 3D, keeps the branchless compact 2-pass lattice loop directly inside the octave loop so RyuJIT
/// emits zero per-octave calls, zero <see cref="Vector{T}"/> stack-ABI copies, and zero hot
/// <c>vzeroupper</c> instructions (SIMD-18 / JIT-03b / JIT-13).
/// </para>
/// </summary>
internal static class GridFillOpenSimplex2
{
    private const float Sqrt3 = 1.7320508075688772935274463415059f;
    private const float F2 = 0.5f * (Sqrt3 - 1f);
    private const float G2 = (3f - Sqrt3) / 6f;
    private const float C1 = 2f * (1f - 2f * G2) * (1f / G2 - 2f);
    private const float C2 = -2f * (1f - 2f * G2) * (1f - 2f * G2);
    private const float Scale2D = 99.83685446303647f;
    private const float Scale3D = 32.69428253173828125f;
    private const float R3 = 2f / 3f;
    private const int Mixer = 0x27D4EB2D;
    private const int TileWidth = 256;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Hash2Idx(int seed, int xp, int yp)
    {
        int h = unchecked(((seed ^ xp) ^ yp) * Mixer);
        h ^= h >> 15;
        return h & (127 << 1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Grad2(
        Vector256<int> seed, Vector256<int> xp, Vector256<int> yp,
        Vector256<float> xd, Vector256<float> yd)
    {
        Vector256<int> h = Avx2.MultiplyLow(Avx2.Xor(Avx2.Xor(seed, xp), yp), Vector256.Create(Mixer));
        h = Avx2.Xor(h, Avx2.ShiftRightArithmetic(h, 15));
        return Hashing.GradCoord2Avx2(h, xd, yd);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Grad3(
        Vector256<int> seed, Vector256<int> xp, Vector256<int> yp, Vector256<int> zp,
        Vector256<float> xd, Vector256<float> yd, Vector256<float> zd)
    {
        Vector256<int> h = Avx2.MultiplyLow(Avx2.Xor(Avx2.Xor(Avx2.Xor(seed, xp), yp), zp), Vector256.Create(Mixer));
        h = Avx2.Xor(h, Avx2.ShiftRightArithmetic(h, 15));
        return Hashing.GradCoord3Avx2(h, xd, yd, zd);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> Sample2Avx2(Vector256<int> seed, Vector256<float> x, Vector256<float> y)
        => Sample2Avx2General(seed.GetElement(0), x, y);

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> Sample2Avx2General(int seedScalar, Vector256<float> x, Vector256<float> y)
    {
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<int> i = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(x), Avx.CompareLessThan(x, zero).AsInt32());
        Vector256<int> j = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(y), Avx.CompareLessThan(y, zero).AsInt32());

        Vector256<float> xi = Avx.Subtract(x, Avx.ConvertToVector256Single(i));
        Vector256<float> yi = Avx.Subtract(y, Avx.ConvertToVector256Single(j));

        Vector256<int> seed = Vector256.Create(seedScalar);
        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> py = Vector256.Create(Hashing.PrimeY);
        i = Avx2.MultiplyLow(i, px);
        j = Avx2.MultiplyLow(j, py);

        Vector256<float> t = Avx.Multiply(Avx.Add(xi, yi), Vector256.Create(G2));
        Vector256<float> x0 = Avx.Subtract(xi, t);
        Vector256<float> y0 = Avx.Subtract(yi, t);

        Vector256<float> half = Vector256.Create(0.5f);

        Vector256<float> a = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0));
        Vector256<float> a2 = Avx.Multiply(a, a);
        Vector256<float> n0 = Avx.And(
            Avx.CompareGreaterThan(a, zero),
            Avx.Multiply(Avx.Multiply(a2, a2), Grad2(seed, i, j, x0, y0)));

        Vector256<float> c = Avx.Add(Avx.Multiply(Vector256.Create(C1), t), Avx.Add(Vector256.Create(C2), a));
        Vector256<float> step2 = Vector256.Create(2f * G2 - 1f);
        Vector256<float> c2 = Avx.Multiply(c, c);
        Vector256<float> n2 = Avx.And(
            Avx.CompareGreaterThan(c, zero),
            Avx.Multiply(Avx.Multiply(c2, c2), Grad2(seed, Avx2.Add(i, px), Avx2.Add(j, py), Avx.Add(x0, step2), Avx.Add(y0, step2))));

        Vector256<float> upper = Avx.CompareGreaterThan(y0, x0);
        Vector256<float> vG2 = Vector256.Create(G2);
        Vector256<float> vG2M1 = Vector256.Create(G2 - 1f);
        Vector256<float> x1 = Avx.Add(x0, Avx.BlendVariable(vG2M1, vG2, upper));
        Vector256<float> y1 = Avx.Add(y0, Avx.BlendVariable(vG2, vG2M1, upper));

        Vector256<int> i1 = Avx2.Add(i, Avx2.AndNot(upper.AsInt32(), px));
        Vector256<int> j1 = Avx2.Add(j, Avx2.And(upper.AsInt32(), py));

        Vector256<float> b = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x1, x1)), Avx.Multiply(y1, y1));
        Vector256<float> b2 = Avx.Multiply(b, b);
        Vector256<float> n1 = Avx.And(
            Avx.CompareGreaterThan(b, zero),
            Avx.Multiply(Avx.Multiply(b2, b2), Grad2(seed, i1, j1, x1, y1)));

        return Avx.Multiply(Avx.Add(Avx.Add(n0, n1), n2), Vector256.Create(Scale2D));
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Sample2Avx2InlineGeneral(Vector256<int> seed, Vector256<float> x, Vector256<float> y)
    {
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<int> i = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(x), Avx.CompareLessThan(x, zero).AsInt32());
        Vector256<int> j = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(y), Avx.CompareLessThan(y, zero).AsInt32());

        Vector256<float> xi = Avx.Subtract(x, Avx.ConvertToVector256Single(i));
        Vector256<float> yi = Avx.Subtract(y, Avx.ConvertToVector256Single(j));

        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> py = Vector256.Create(Hashing.PrimeY);
        i = Avx2.MultiplyLow(i, px);
        j = Avx2.MultiplyLow(j, py);

        Vector256<float> t = Avx.Multiply(Avx.Add(xi, yi), Vector256.Create(G2));
        Vector256<float> x0 = Avx.Subtract(xi, t);
        Vector256<float> y0 = Avx.Subtract(yi, t);

        Vector256<float> half = Vector256.Create(0.5f);

        Vector256<float> a = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0));
        Vector256<float> a2 = Avx.Multiply(a, a);
        Vector256<float> n0 = Avx.And(
            Avx.CompareGreaterThan(a, zero),
            Avx.Multiply(Avx.Multiply(a2, a2), Grad2(seed, i, j, x0, y0)));

        Vector256<float> c = Avx.Add(Avx.Multiply(Vector256.Create(C1), t), Avx.Add(Vector256.Create(C2), a));
        Vector256<float> step2 = Vector256.Create(2f * G2 - 1f);
        Vector256<float> c2 = Avx.Multiply(c, c);
        Vector256<float> n2 = Avx.And(
            Avx.CompareGreaterThan(c, zero),
            Avx.Multiply(Avx.Multiply(c2, c2), Grad2(seed, Avx2.Add(i, px), Avx2.Add(j, py), Avx.Add(x0, step2), Avx.Add(y0, step2))));

        Vector256<float> upper = Avx.CompareGreaterThan(y0, x0);
        Vector256<float> vG2 = Vector256.Create(G2);
        Vector256<float> vG2M1 = Vector256.Create(G2 - 1f);
        Vector256<float> x1 = Avx.Add(x0, Avx.BlendVariable(vG2M1, vG2, upper));
        Vector256<float> y1 = Avx.Add(y0, Avx.BlendVariable(vG2, vG2M1, upper));

        Vector256<int> i1 = Avx2.Add(i, Avx2.AndNot(upper.AsInt32(), px));
        Vector256<int> j1 = Avx2.Add(j, Avx2.And(upper.AsInt32(), py));

        Vector256<float> b = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x1, x1)), Avx.Multiply(y1, y1));
        Vector256<float> b2 = Avx.Multiply(b, b);
        Vector256<float> n1 = Avx.And(
            Avx.CompareGreaterThan(b, zero),
            Avx.Multiply(Avx.Multiply(b2, b2), Grad2(seed, i1, j1, x1, y1)));

        return Avx.Multiply(Avx.Add(Avx.Add(n0, n1), n2), Vector256.Create(Scale2D));
    }

    /// <summary>
    /// Compact 2-pass branchless AVX2 3D OpenSimplex2 sample matching <see cref="OpenSimplex2Kernel"/>
    /// bit-for-bit without per-pass unrolling bloat.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    internal static Vector256<float> Sample3Avx2(
        Vector256<int> seed, Vector256<float> x, Vector256<float> y, Vector256<float> z)
    {
        Vector256<float> signBit = Vector256.Create(-0.0f);
        Vector256<float> half = Vector256.Create(0.5f);

        Vector256<int> i = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(x, Avx.Xor(half, Avx.And(x, signBit))));
        Vector256<int> j = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(y, Avx.Xor(half, Avx.And(y, signBit))));
        Vector256<int> k = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(z, Avx.Xor(half, Avx.And(z, signBit))));

        Vector256<float> x0 = Avx.Subtract(x, Avx.ConvertToVector256Single(i));
        Vector256<float> y0 = Avx.Subtract(y, Avx.ConvertToVector256Single(j));
        Vector256<float> z0 = Avx.Subtract(z, Avx.ConvertToVector256Single(k));

        Vector256<float> negOne = Vector256.Create(-1f);
        Vector256<int> oneI = Vector256.Create(1);
        Vector256<int> xNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, x0)), oneI);
        Vector256<int> yNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, y0)), oneI);
        Vector256<int> zNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, z0)), oneI);

        Vector256<float> xNSignF = Avx.ConvertToVector256Single(xNSign);
        Vector256<float> yNSignF = Avx.ConvertToVector256Single(yNSign);
        Vector256<float> zNSignF = Avx.ConvertToVector256Single(zNSign);

        Vector256<float> ax0 = Avx.Multiply(xNSignF, Avx.Xor(x0, signBit));
        Vector256<float> ay0 = Avx.Multiply(yNSignF, Avx.Xor(y0, signBit));
        Vector256<float> az0 = Avx.Multiply(zNSignF, Avx.Xor(z0, signBit));

        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> py = Vector256.Create(Hashing.PrimeY);
        Vector256<int> pz = Vector256.Create(Hashing.PrimeZ);
        i = Avx2.MultiplyLow(i, px);
        j = Avx2.MultiplyLow(j, py);
        k = Avx2.MultiplyLow(k, pz);

        Vector256<int> xNSignPx = Avx2.MultiplyLow(xNSign, px);
        Vector256<int> yNSignPy = Avx2.MultiplyLow(yNSign, py);
        Vector256<int> zNSignPz = Avx2.MultiplyLow(zNSign, pz);

        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> oneF = Vector256.Create(1f);
        Vector256<float> value = zero;
        Vector256<float> a = Avx.Subtract(
            Avx.Subtract(Vector256.Create(0.6f), Avx.Multiply(x0, x0)),
            Avx.Add(Avx.Multiply(y0, y0), Avx.Multiply(z0, z0)));

        for (int pass = 0; ; pass++)
        {
            {
                Vector256<float> a2 = Avx.Multiply(a, a);
                value = Avx.Add(value, Avx.And(Avx.CompareGreaterThan(a, zero), Avx.Multiply(Avx.Multiply(a2, a2), Grad3(seed, i, j, k, x0, y0, z0))));
            }

            {
                Vector256<float> leanX = Avx.And(Avx.CompareNotLessThan(ax0, ay0), Avx.CompareNotLessThan(ax0, az0));
                Vector256<float> leanY = Avx.And(Avx.CompareGreaterThan(ay0, ax0), Avx.CompareNotLessThan(ay0, az0));
                Vector256<float> leanXY = Avx.Or(leanX, leanY);

                Vector256<float> axis = Avx.BlendVariable(Avx.BlendVariable(az0, ay0, leanY), ax0, leanX);
                Vector256<float> b = Avx.Subtract(Avx.Add(Avx.Add(a, axis), axis), oneF);

                Vector256<int> ni = Avx2.Subtract(i, Avx2.And(leanX.AsInt32(), xNSignPx));
                Vector256<int> nj = Avx2.Subtract(j, Avx2.And(leanY.AsInt32(), yNSignPy));
                Vector256<int> nk = Avx2.Subtract(k, Avx2.AndNot(leanXY.AsInt32(), zNSignPz));

                Vector256<float> nx = Avx.Add(x0, Avx.And(leanX, xNSignF));
                Vector256<float> ny = Avx.Add(y0, Avx.And(leanY, yNSignF));
                Vector256<float> nz = Avx.Add(z0, Avx.AndNot(leanXY, zNSignF));

                Vector256<float> b2 = Avx.Multiply(b, b);
                value = Avx.Add(value, Avx.And(Avx.CompareGreaterThan(b, zero), Avx.Multiply(Avx.Multiply(b2, b2), Grad3(seed, ni, nj, nk, nx, ny, nz))));
            }

            if (pass == 1)
            {
                break;
            }

            ax0 = Avx.Subtract(half, ax0);
            ay0 = Avx.Subtract(half, ay0);
            az0 = Avx.Subtract(half, az0);

            x0 = Avx.Multiply(xNSignF, ax0);
            y0 = Avx.Multiply(yNSignF, ay0);
            z0 = Avx.Multiply(zNSignF, az0);

            a = Avx.Add(a, Avx.Subtract(Avx.Subtract(Vector256.Create(0.75f), ax0), Avx.Add(ay0, az0)));

            i = Avx2.Add(i, Avx2.And(Avx2.ShiftRightArithmetic(xNSign, 1), px));
            j = Avx2.Add(j, Avx2.And(Avx2.ShiftRightArithmetic(yNSign, 1), py));
            k = Avx2.Add(k, Avx2.And(Avx2.ShiftRightArithmetic(zNSign, 1), pz));

            Vector256<int> zeroI = Vector256<int>.Zero;
            xNSign = Avx2.Subtract(zeroI, xNSign);
            yNSign = Avx2.Subtract(zeroI, yNSign);
            zNSign = Avx2.Subtract(zeroI, zNSign);
            xNSignF = Avx.Xor(xNSignF, signBit);
            yNSignF = Avx.Xor(yNSignF, signBit);
            zNSignF = Avx.Xor(zNSignF, signBit);
            xNSignPx = Avx2.Subtract(zeroI, xNSignPx);
            yNSignPy = Avx2.Subtract(zeroI, yNSignPy);
            zNSignPz = Avx2.Subtract(zeroI, zNSignPz);

            seed = Avx2.Xor(seed, Vector256.Create(-1));
        }

        return Avx.Multiply(value, Vector256.Create(Scale3D));
    }

    /// <summary>
    /// Evaluates unweighted, unfaded 3D OpenSimplex2 fBm in one method call with the compact 2-pass
    /// branchless lattice loop directly inside the octave loop (zero per-octave calls).
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static Vector256<float> EvaluateFBm3Avx2(
        int seed, float bounding, float lacunarity, float gain,
        Vector256<float> vx, Vector256<float> vy, Vector256<float> vz, int octaves)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        Vector256<float> amp = Vector256.Create(bounding);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> vGain = Vector256.Create(gain);
        Vector256<int> vSeed = Vector256.Create(seed);
        Vector256<int> vOneI = Vector256.Create(1);
        Vector256<float> signBit = Vector256.Create(-0.0f);
        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> negOne = Vector256.Create(-1f);
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> oneF = Vector256.Create(1f);
        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> py = Vector256.Create(Hashing.PrimeY);
        Vector256<int> pz = Vector256.Create(Hashing.PrimeZ);
        int last = octaves - 1;

        for (int octave = 0; ; octave++)
        {
            Vector256<int> s = vSeed;
            Vector256<int> i = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(vx, Avx.Xor(half, Avx.And(vx, signBit))));
            Vector256<int> j = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(vy, Avx.Xor(half, Avx.And(vy, signBit))));
            Vector256<int> k = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(vz, Avx.Xor(half, Avx.And(vz, signBit))));

            Vector256<float> x0 = Avx.Subtract(vx, Avx.ConvertToVector256Single(i));
            Vector256<float> y0 = Avx.Subtract(vy, Avx.ConvertToVector256Single(j));
            Vector256<float> z0 = Avx.Subtract(vz, Avx.ConvertToVector256Single(k));

            Vector256<int> xNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, x0)), vOneI);
            Vector256<int> yNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, y0)), vOneI);
            Vector256<int> zNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, z0)), vOneI);

            Vector256<float> xNSignF = Avx.ConvertToVector256Single(xNSign);
            Vector256<float> yNSignF = Avx.ConvertToVector256Single(yNSign);
            Vector256<float> zNSignF = Avx.ConvertToVector256Single(zNSign);

            Vector256<float> ax0 = Avx.Multiply(xNSignF, Avx.Xor(x0, signBit));
            Vector256<float> ay0 = Avx.Multiply(yNSignF, Avx.Xor(y0, signBit));
            Vector256<float> az0 = Avx.Multiply(zNSignF, Avx.Xor(z0, signBit));

            i = Avx2.MultiplyLow(i, px);
            j = Avx2.MultiplyLow(j, py);
            k = Avx2.MultiplyLow(k, pz);

            Vector256<int> xNSignPx = Avx2.MultiplyLow(xNSign, px);
            Vector256<int> yNSignPy = Avx2.MultiplyLow(yNSign, py);
            Vector256<int> zNSignPz = Avx2.MultiplyLow(zNSign, pz);

            Vector256<float> value = zero;
            Vector256<float> a = Avx.Subtract(
                Avx.Subtract(Vector256.Create(0.6f), Avx.Multiply(x0, x0)),
                Avx.Add(Avx.Multiply(y0, y0), Avx.Multiply(z0, z0)));

            for (int pass = 0; ; pass++)
            {
                {
                    Vector256<float> a2 = Avx.Multiply(a, a);
                    value = Avx.Add(value, Avx.And(Avx.CompareGreaterThan(a, zero), Avx.Multiply(Avx.Multiply(a2, a2), Grad3(s, i, j, k, x0, y0, z0))));
                }
                {
                    Vector256<float> leanX = Avx.And(Avx.CompareNotLessThan(ax0, ay0), Avx.CompareNotLessThan(ax0, az0));
                    Vector256<float> leanY = Avx.And(Avx.CompareGreaterThan(ay0, ax0), Avx.CompareNotLessThan(ay0, az0));
                    Vector256<float> leanXY = Avx.Or(leanX, leanY);

                    Vector256<float> axis = Avx.BlendVariable(Avx.BlendVariable(az0, ay0, leanY), ax0, leanX);
                    Vector256<float> b = Avx.Subtract(Avx.Add(Avx.Add(a, axis), axis), oneF);

                    Vector256<int> ni = Avx2.Subtract(i, Avx2.And(leanX.AsInt32(), xNSignPx));
                    Vector256<int> nj = Avx2.Subtract(j, Avx2.And(leanY.AsInt32(), yNSignPy));
                    Vector256<int> nk = Avx2.Subtract(k, Avx2.AndNot(leanXY.AsInt32(), zNSignPz));

                    Vector256<float> nx = Avx.Add(x0, Avx.And(leanX, xNSignF));
                    Vector256<float> ny = Avx.Add(y0, Avx.And(leanY, yNSignF));
                    Vector256<float> nz = Avx.Add(z0, Avx.AndNot(leanXY, zNSignF));

                    Vector256<float> b2 = Avx.Multiply(b, b);
                    value = Avx.Add(value, Avx.And(Avx.CompareGreaterThan(b, zero), Avx.Multiply(Avx.Multiply(b2, b2), Grad3(s, ni, nj, nk, nx, ny, nz))));
                }

                if (pass == 1) break;

                ax0 = Avx.Subtract(half, ax0);
                ay0 = Avx.Subtract(half, ay0);
                az0 = Avx.Subtract(half, az0);

                x0 = Avx.Multiply(xNSignF, ax0);
                y0 = Avx.Multiply(yNSignF, ay0);
                z0 = Avx.Multiply(zNSignF, az0);

                a = Avx.Add(a, Avx.Subtract(Avx.Subtract(Vector256.Create(0.75f), ax0), Avx.Add(ay0, az0)));

                i = Avx2.Add(i, Avx2.And(Avx2.ShiftRightArithmetic(xNSign, 1), px));
                j = Avx2.Add(j, Avx2.And(Avx2.ShiftRightArithmetic(yNSign, 1), py));
                k = Avx2.Add(k, Avx2.And(Avx2.ShiftRightArithmetic(zNSign, 1), pz));

                Vector256<int> zeroI = Vector256<int>.Zero;
                xNSign = Avx2.Subtract(zeroI, xNSign);
                yNSign = Avx2.Subtract(zeroI, yNSign);
                zNSign = Avx2.Subtract(zeroI, zNSign);
                xNSignF = Avx.Xor(xNSignF, signBit);
                yNSignF = Avx.Xor(yNSignF, signBit);
                zNSignF = Avx.Xor(zNSignF, signBit);
                xNSignPx = Avx2.Subtract(zeroI, xNSignPx);
                yNSignPy = Avx2.Subtract(zeroI, yNSignPy);
                zNSignPz = Avx2.Subtract(zeroI, zNSignPz);
                s = Avx2.Xor(s, Vector256.Create(-1));
            }

            Vector256<float> noise = Avx.Multiply(value, Vector256.Create(Scale3D));
            sum = Avx.Add(sum, Avx.Multiply(noise, amp));
            if (octave == last) break;

            vSeed = Avx2.Add(vSeed, vOneI);
            vx = Avx.Multiply(vx, vLac);
            vy = Avx.Multiply(vy, vLac);
            vz = Avx.Multiply(vz, vLac);
            amp = Avx.Multiply(amp, vGain);
        }

        return sum;
    }

    /// <summary>
    /// Evaluates unweighted, unfaded 3D OpenSimplex2 ridged fractal noise in one method call with
    /// the compact 2-pass branchless lattice loop directly inside the octave loop (zero per-octave calls).
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static Vector256<float> EvaluateRidged3Avx2(
        int seed, float bounding, float lacunarity, float gain,
        Vector256<float> vx, Vector256<float> vy, Vector256<float> vz, int octaves)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        Vector256<float> amp = Vector256.Create(bounding);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> vGain = Vector256.Create(gain);
        Vector256<int> vSeed = Vector256.Create(seed);
        Vector256<int> vOneI = Vector256.Create(1);
        Vector256<float> signBit = Vector256.Create(-0.0f);
        Vector256<float> absMask = Vector256.Create(0x7FFF_FFFF).AsSingle();
        Vector256<float> vNegTwo = Vector256.Create(-2f);
        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> negOne = Vector256.Create(-1f);
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> oneF = Vector256.Create(1f);
        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> py = Vector256.Create(Hashing.PrimeY);
        Vector256<int> pz = Vector256.Create(Hashing.PrimeZ);
        int last = octaves - 1;

        for (int octave = 0; ; octave++)
        {
            Vector256<int> s = vSeed;
            Vector256<int> i = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(vx, Avx.Xor(half, Avx.And(vx, signBit))));
            Vector256<int> j = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(vy, Avx.Xor(half, Avx.And(vy, signBit))));
            Vector256<int> k = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(vz, Avx.Xor(half, Avx.And(vz, signBit))));

            Vector256<float> x0 = Avx.Subtract(vx, Avx.ConvertToVector256Single(i));
            Vector256<float> y0 = Avx.Subtract(vy, Avx.ConvertToVector256Single(j));
            Vector256<float> z0 = Avx.Subtract(vz, Avx.ConvertToVector256Single(k));

            Vector256<int> xNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, x0)), vOneI);
            Vector256<int> yNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, y0)), vOneI);
            Vector256<int> zNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, z0)), vOneI);

            Vector256<float> xNSignF = Avx.ConvertToVector256Single(xNSign);
            Vector256<float> yNSignF = Avx.ConvertToVector256Single(yNSign);
            Vector256<float> zNSignF = Avx.ConvertToVector256Single(zNSign);

            Vector256<float> ax0 = Avx.Multiply(xNSignF, Avx.Xor(x0, signBit));
            Vector256<float> ay0 = Avx.Multiply(yNSignF, Avx.Xor(y0, signBit));
            Vector256<float> az0 = Avx.Multiply(zNSignF, Avx.Xor(z0, signBit));

            i = Avx2.MultiplyLow(i, px);
            j = Avx2.MultiplyLow(j, py);
            k = Avx2.MultiplyLow(k, pz);

            Vector256<int> xNSignPx = Avx2.MultiplyLow(xNSign, px);
            Vector256<int> yNSignPy = Avx2.MultiplyLow(yNSign, py);
            Vector256<int> zNSignPz = Avx2.MultiplyLow(zNSign, pz);

            Vector256<float> value = zero;
            Vector256<float> a = Avx.Subtract(
                Avx.Subtract(Vector256.Create(0.6f), Avx.Multiply(x0, x0)),
                Avx.Add(Avx.Multiply(y0, y0), Avx.Multiply(z0, z0)));

            for (int pass = 0; ; pass++)
            {
                {
                    Vector256<float> a2 = Avx.Multiply(a, a);
                    value = Avx.Add(value, Avx.And(Avx.CompareGreaterThan(a, zero), Avx.Multiply(Avx.Multiply(a2, a2), Grad3(s, i, j, k, x0, y0, z0))));
                }
                {
                    Vector256<float> leanX = Avx.And(Avx.CompareNotLessThan(ax0, ay0), Avx.CompareNotLessThan(ax0, az0));
                    Vector256<float> leanY = Avx.And(Avx.CompareGreaterThan(ay0, ax0), Avx.CompareNotLessThan(ay0, az0));
                    Vector256<float> leanXY = Avx.Or(leanX, leanY);

                    Vector256<float> axis = Avx.BlendVariable(Avx.BlendVariable(az0, ay0, leanY), ax0, leanX);
                    Vector256<float> b = Avx.Subtract(Avx.Add(Avx.Add(a, axis), axis), oneF);

                    Vector256<int> ni = Avx2.Subtract(i, Avx2.And(leanX.AsInt32(), xNSignPx));
                    Vector256<int> nj = Avx2.Subtract(j, Avx2.And(leanY.AsInt32(), yNSignPy));
                    Vector256<int> nk = Avx2.Subtract(k, Avx2.AndNot(leanXY.AsInt32(), zNSignPz));

                    Vector256<float> nx = Avx.Add(x0, Avx.And(leanX, xNSignF));
                    Vector256<float> ny = Avx.Add(y0, Avx.And(leanY, yNSignF));
                    Vector256<float> nz = Avx.Add(z0, Avx.AndNot(leanXY, zNSignF));

                    Vector256<float> b2 = Avx.Multiply(b, b);
                    value = Avx.Add(value, Avx.And(Avx.CompareGreaterThan(b, zero), Avx.Multiply(Avx.Multiply(b2, b2), Grad3(s, ni, nj, nk, nx, ny, nz))));
                }

                if (pass == 1) break;

                ax0 = Avx.Subtract(half, ax0);
                ay0 = Avx.Subtract(half, ay0);
                az0 = Avx.Subtract(half, az0);

                x0 = Avx.Multiply(xNSignF, ax0);
                y0 = Avx.Multiply(yNSignF, ay0);
                z0 = Avx.Multiply(zNSignF, az0);

                a = Avx.Add(a, Avx.Subtract(Avx.Subtract(Vector256.Create(0.75f), ax0), Avx.Add(ay0, az0)));

                i = Avx2.Add(i, Avx2.And(Avx2.ShiftRightArithmetic(xNSign, 1), px));
                j = Avx2.Add(j, Avx2.And(Avx2.ShiftRightArithmetic(yNSign, 1), py));
                k = Avx2.Add(k, Avx2.And(Avx2.ShiftRightArithmetic(zNSign, 1), pz));

                Vector256<int> zeroI = Vector256<int>.Zero;
                xNSign = Avx2.Subtract(zeroI, xNSign);
                yNSign = Avx2.Subtract(zeroI, yNSign);
                zNSign = Avx2.Subtract(zeroI, zNSign);
                xNSignF = Avx.Xor(xNSignF, signBit);
                yNSignF = Avx.Xor(yNSignF, signBit);
                zNSignF = Avx.Xor(zNSignF, signBit);
                xNSignPx = Avx2.Subtract(zeroI, xNSignPx);
                yNSignPy = Avx2.Subtract(zeroI, yNSignPy);
                zNSignPz = Avx2.Subtract(zeroI, zNSignPz);
                s = Avx2.Xor(s, Vector256.Create(-1));
            }

            Vector256<float> noise = Avx.And(Avx.Multiply(value, Vector256.Create(Scale3D)), absMask);
            sum = Avx.Add(sum, Avx.Multiply(Avx.Add(Avx.Multiply(noise, vNegTwo), oneF), amp));
            if (octave == last) break;

            vSeed = Avx2.Add(vSeed, vOneI);
            vx = Avx.Multiply(vx, vLac);
            vy = Avx.Multiply(vy, vLac);
            vz = Avx.Multiply(vz, vLac);
            amp = Avx.Multiply(amp, vGain);
        }

        return sum;
    }

    /// <summary>Direct single-call 3D OpenSimplex2 (DefaultOpenSimplex2) single-octave evaluator for compiled procedural graphs.</summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static Vector<float> EvalDefaultSingle3(
        int seed, float frequency, Vector<float> x, Vector<float> y, Vector<float> z)
    {
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vx = Avx.Multiply(x.AsVector256(), vFreq);
        Vector256<float> vy = Avx.Multiply(y.AsVector256(), vFreq);
        Vector256<float> vz = Avx.Multiply(z.AsVector256(), vFreq);
        Vector256<float> r = Avx.Multiply(Avx.Add(Avx.Add(vx, vy), vz), Vector256.Create(R3));
        return Sample3Avx2(Vector256.Create(seed), Avx.Subtract(r, vx), Avx.Subtract(r, vy), Avx.Subtract(r, vz)).AsVector();
    }

    /// <summary>Direct single-call 3D OpenSimplex2 (DefaultOpenSimplex2) fBm evaluator for compiled procedural graphs.</summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static Vector<float> EvalDefaultFBm3(
        int seed, float frequency, float bounding, float lacunarity, float gain,
        Vector<float> x, Vector<float> y, Vector<float> z, int octaves)
    {
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vx = Avx.Multiply(x.AsVector256(), vFreq);
        Vector256<float> vy = Avx.Multiply(y.AsVector256(), vFreq);
        Vector256<float> vz = Avx.Multiply(z.AsVector256(), vFreq);
        Vector256<float> r = Avx.Multiply(Avx.Add(Avx.Add(vx, vy), vz), Vector256.Create(R3));
        return EvaluateFBm3Avx2(seed, bounding, lacunarity, gain, Avx.Subtract(r, vx), Avx.Subtract(r, vy), Avx.Subtract(r, vz), octaves).AsVector();
    }

    /// <summary>Direct single-call 3D OpenSimplex2 (DefaultOpenSimplex2) ridged evaluator for compiled procedural graphs.</summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static Vector<float> EvalDefaultRidged3(
        int seed, float frequency, float bounding, float lacunarity, float gain,
        Vector<float> x, Vector<float> y, Vector<float> z, int octaves)
    {
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vx = Avx.Multiply(x.AsVector256(), vFreq);
        Vector256<float> vy = Avx.Multiply(y.AsVector256(), vFreq);
        Vector256<float> vz = Avx.Multiply(z.AsVector256(), vFreq);
        Vector256<float> r = Avx.Multiply(Avx.Add(Avx.Add(vx, vy), vz), Vector256.Create(R3));
        return EvaluateRidged3Avx2(seed, bounding, lacunarity, gain, Avx.Subtract(r, vx), Avx.Subtract(r, vy), Avx.Subtract(r, vz), octaves).AsVector();
    }

    private interface IOctaveAccum2D
    {
        static abstract bool IsFirst { get; }
        static abstract bool IsRidged { get; }
    }

    private readonly struct FirstFBmAccum : IOctaveAccum2D { public static bool IsFirst => true; public static bool IsRidged => false; }
    private readonly struct AddFBmAccum : IOctaveAccum2D { public static bool IsFirst => false; public static bool IsRidged => false; }
    private readonly struct FirstRidgedAccum : IOctaveAccum2D { public static bool IsFirst => true; public static bool IsRidged => true; }
    private readonly struct AddRidgedAccum : IOctaveAccum2D { public static bool IsFirst => false; public static bool IsRidged => true; }

    /// <summary>Direct AVX2 2D OpenSimplex2 row fill for unweighted, unfaded fills.</summary>
    public static bool TryRows2(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        if (!Avx2.IsSupported
            || Vector<float>.Count != 8
            || kernel.NoiseType != NoiseType.OpenSimplex2
            || region.Width < 8
            || fractal.WeightedStrength != 0f
            || lastOctaveFade != 1f)
        {
            return false;
        }

        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            Rows2Single(kernel, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount, destRowBase);
            return true;
        }

        switch (fractal.Type)
        {
            case FractalType.FBm:
                Rows2Tiled<FirstFBmAccum, AddFBmAccum>(kernel, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount, destRowBase);
                return true;
            case FractalType.Ridged:
                Rows2Tiled<FirstRidgedAccum, AddRidgedAccum>(kernel, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount, destRowBase);
                return true;
            default:
                return false;
        }
    }

    /// <summary>
    /// Evaluates one octave across an L1-resident tile of skewed <c>(vx, vy)</c> vectors using a
    /// cached-cell 0-hash fast path (when all 8 lanes match the previous cell), refreshing the 4
    /// cell gradients only on cell entry and falling back to <see cref="Sample2Avx2General"/> only
    /// on cell-boundary crossings.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EvalTileCachedCell<TAccum>(
        ref float vxRef, ref float vyRef, ref float sumRef, ref float grad2Ref,
        int vecLen, int seed, float amp, float lac, bool advanceCoords)
        where TAccum : struct, IOctaveAccum2D
    {
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> vG2 = Vector256.Create(G2);
        Vector256<float> vG2M1 = Vector256.Create(G2 - 1f);
        Vector256<float> vStep2 = Vector256.Create(2f * G2 - 1f);
        Vector256<float> vC1 = Vector256.Create(C1);
        Vector256<float> vC2 = Vector256.Create(C2);
        Vector256<float> vScale = Vector256.Create(Scale2D);
        Vector256<float> vAmp = Vector256.Create(amp);
        Vector256<float> vLac = Vector256.Create(lac);

        Vector256<int> cachedI = Vector256.Create(int.MinValue);
        Vector256<int> cachedJ = Vector256.Create(int.MinValue);
        Vector256<float> gx0 = zero, gy0 = zero, gx2 = zero, gy2 = zero;
        Vector256<float> gx1Lo = zero, gy1Lo = zero, gx1Hi = zero, gy1Hi = zero;

        for (nuint c = 0; c < (nuint)(uint)vecLen; c += 8)
        {
            Vector256<float> vx = Vector256.LoadUnsafe(ref vxRef, c);
            Vector256<float> vy = Vector256.LoadUnsafe(ref vyRef, c);
            if (advanceCoords)
            {
                Avx.Multiply(vx, vLac).StoreUnsafe(ref vxRef, c);
                Avx.Multiply(vy, vLac).StoreUnsafe(ref vyRef, c);
            }

            Vector256<int> i = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(vx), Avx.CompareLessThan(vx, zero).AsInt32());
            Vector256<int> j = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(vy), Avx.CompareLessThan(vy, zero).AsInt32());

            Vector256<int> diff = Avx2.Or(Avx2.Xor(i, cachedI), Avx2.Xor(j, cachedJ));
            Vector256<float> val;
            if (!Avx.TestZ(diff, diff))
            {
                int i0 = i.GetElement(0);
                int j0 = j.GetElement(0);
                Vector256<int> vi0 = Vector256.Create(i0);
                Vector256<int> vj0 = Vector256.Create(j0);
                Vector256<int> udiff = Avx2.Or(Avx2.Xor(i, vi0), Avx2.Xor(j, vj0));
                if (!Avx.TestZ(udiff, udiff))
                {
                    val = Sample2Avx2General(seed, vx, vy);
                    goto Accumulate;
                }

                cachedI = vi0;
                cachedJ = vj0;
                int is0 = unchecked(i0 * Hashing.PrimeX);
                int is1 = unchecked(is0 + Hashing.PrimeX);
                int js0 = unchecked(j0 * Hashing.PrimeY);
                int js1 = unchecked(js0 + Hashing.PrimeY);

                int h00 = Hash2Idx(seed, is0, js0);
                int h11 = Hash2Idx(seed, is1, js1);
                int h10 = Hash2Idx(seed, is1, js0);
                int h01 = Hash2Idx(seed, is0, js1);

                gx0 = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h00));
                gy0 = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h00 | 1)));
                gx2 = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h11));
                gy2 = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h11 | 1)));
                gx1Lo = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h10));
                gy1Lo = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h10 | 1)));
                gx1Hi = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h01));
                gy1Hi = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h01 | 1)));
            }

            {
                Vector256<float> xi = Avx.Subtract(vx, Avx.ConvertToVector256Single(i));
                Vector256<float> yi = Avx.Subtract(vy, Avx.ConvertToVector256Single(j));
                Vector256<float> t = Avx.Multiply(Avx.Add(xi, yi), vG2);
                Vector256<float> x0 = Avx.Subtract(xi, t);
                Vector256<float> y0 = Avx.Subtract(yi, t);

                Vector256<float> a = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0));
                Vector256<float> a2 = Avx.Multiply(a, a);
                Vector256<float> n0 = Avx.And(
                    Avx.CompareGreaterThan(a, zero),
                    Avx.Multiply(Avx.Multiply(a2, a2), Avx.Add(Avx.Multiply(x0, gx0), Avx.Multiply(y0, gy0))));

                Vector256<float> cVal = Avx.Add(Avx.Multiply(vC1, t), Avx.Add(vC2, a));
                Vector256<float> c2 = Avx.Multiply(cVal, cVal);
                Vector256<float> n2 = Avx.And(
                    Avx.CompareGreaterThan(cVal, zero),
                    Avx.Multiply(Avx.Multiply(c2, c2), Avx.Add(Avx.Multiply(Avx.Add(x0, vStep2), gx2), Avx.Multiply(Avx.Add(y0, vStep2), gy2))));

                Vector256<float> upper = Avx.CompareGreaterThan(y0, x0);
                Vector256<float> x1 = Avx.Add(x0, Avx.BlendVariable(vG2M1, vG2, upper));
                Vector256<float> y1 = Avx.Add(y0, Avx.BlendVariable(vG2, vG2M1, upper));
                Vector256<float> b = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x1, x1)), Avx.Multiply(y1, y1));
                Vector256<float> b2 = Avx.Multiply(b, b);
                Vector256<float> n1 = Avx.And(
                    Avx.CompareGreaterThan(b, zero),
                    Avx.Multiply(
                        Avx.Multiply(b2, b2),
                        Avx.Add(
                            Avx.Multiply(x1, Avx.BlendVariable(gx1Lo, gx1Hi, upper)),
                            Avx.Multiply(y1, Avx.BlendVariable(gy1Lo, gy1Hi, upper)))));

                val = Avx.Multiply(Avx.Add(Avx.Add(n0, n1), n2), vScale);
            }

        Accumulate:
            if (TAccum.IsRidged)
            {
                Vector256<float> absVal = Avx.And(val, Vector256.Create(0x7FFF_FFFF).AsSingle());
                val = Avx.Add(Avx.Multiply(absVal, Vector256.Create(-2f)), Vector256.Create(1f));
            }

            Vector256<float> term = Avx.Multiply(val, vAmp);
            Vector256<float> nextSum = TAccum.IsFirst
                ? Avx.Add(zero, term)
                : Avx.Add(Vector256.LoadUnsafe(ref sumRef, c), term);
            nextSum.StoreUnsafe(ref sumRef, c);
        }
    }

    /// <summary>
    /// Evaluates a medium-frequency octave across an L1-resident tile using the branchless X-straddle
    /// scalar-gradient kernel (zero <c>GradCoord2Avx2</c> permute work whenever all 8 lanes share <c>j0</c>
    /// and span at most 2 <c>i</c> cells).
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EvalTileXStraddle<TAccum>(
        ref float vxRef, ref float vyRef, ref float sumRef, ref float grad2Ref,
        int vecLen, int seed, float amp, float lac, bool advanceCoords)
        where TAccum : struct, IOctaveAccum2D
    {
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> vG2 = Vector256.Create(G2);
        Vector256<float> vG2M1 = Vector256.Create(G2 - 1f);
        Vector256<float> vStep2 = Vector256.Create(2f * G2 - 1f);
        Vector256<float> vC1 = Vector256.Create(C1);
        Vector256<float> vC2 = Vector256.Create(C2);
        Vector256<float> vScale = Vector256.Create(Scale2D);
        Vector256<float> vAmp = Vector256.Create(amp);
        Vector256<float> vLac = Vector256.Create(lac);

        for (nuint c = 0; c < (nuint)(uint)vecLen; c += 8)
        {
            Vector256<float> vx = Vector256.LoadUnsafe(ref vxRef, c);
            Vector256<float> vy = Vector256.LoadUnsafe(ref vyRef, c);
            if (advanceCoords)
            {
                Avx.Multiply(vx, vLac).StoreUnsafe(ref vxRef, c);
                Avx.Multiply(vy, vLac).StoreUnsafe(ref vyRef, c);
            }

            Vector256<int> i = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(vx), Avx.CompareLessThan(vx, zero).AsInt32());
            Vector256<int> j = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(vy), Avx.CompareLessThan(vy, zero).AsInt32());

            int i0 = i.GetElement(0);
            int j0 = j.GetElement(0);
            Vector256<int> di = Avx2.Subtract(i, Vector256.Create(i0));
            Vector256<int> bad = Avx2.Or(Avx2.Xor(j, Vector256.Create(j0)), Avx2.And(di, Vector256.Create(~1)));

            Vector256<float> val;
            if (!Avx.TestZ(bad, bad))
            {
                val = Sample2Avx2General(seed, vx, vy);
            }
            else
            {
                Vector256<float> xi = Avx.Subtract(vx, Avx.ConvertToVector256Single(i));
                Vector256<float> yi = Avx.Subtract(vy, Avx.ConvertToVector256Single(j));
                Vector256<float> t = Avx.Multiply(Avx.Add(xi, yi), vG2);
                Vector256<float> x0 = Avx.Subtract(xi, t);
                Vector256<float> y0 = Avx.Subtract(yi, t);
                Vector256<float> mI = Avx2.ShiftLeftLogical(di, 31).AsSingle();

                int is0 = unchecked(i0 * Hashing.PrimeX);
                int is1 = unchecked(is0 + Hashing.PrimeX);
                int is2 = unchecked(is1 + Hashing.PrimeX);
                int js0 = unchecked(j0 * Hashing.PrimeY);
                int js1 = unchecked(js0 + Hashing.PrimeY);

                int h00 = Hash2Idx(seed, is0, js0);
                int h10 = Hash2Idx(seed, is1, js0);
                int h11 = Hash2Idx(seed, is1, js1);

                Vector256<float> gx0 = Avx.BlendVariable(
                    Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h00)),
                    Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h10)),
                    mI);
                Vector256<float> gy0 = Avx.BlendVariable(
                    Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h00 | 1))),
                    Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h10 | 1))),
                    mI);
                Vector256<float> a = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0));
                Vector256<float> a2 = Avx.Multiply(a, a);
                Vector256<float> n0 = Avx.And(
                    Avx.CompareGreaterThan(a, zero),
                    Avx.Multiply(Avx.Multiply(a2, a2), Avx.Add(Avx.Multiply(x0, gx0), Avx.Multiply(y0, gy0))));

                int h21 = Hash2Idx(seed, is2, js1);
                Vector256<float> gx2 = Avx.BlendVariable(
                    Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h11)),
                    Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h21)),
                    mI);
                Vector256<float> gy2 = Avx.BlendVariable(
                    Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h11 | 1))),
                    Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h21 | 1))),
                    mI);
                Vector256<float> cVal = Avx.Add(Avx.Multiply(vC1, t), Avx.Add(vC2, a));
                Vector256<float> c2 = Avx.Multiply(cVal, cVal);
                Vector256<float> n2 = Avx.And(
                    Avx.CompareGreaterThan(cVal, zero),
                    Avx.Multiply(Avx.Multiply(c2, c2), Avx.Add(Avx.Multiply(Avx.Add(x0, vStep2), gx2), Avx.Multiply(Avx.Add(y0, vStep2), gy2))));

                Vector256<float> upper = Avx.CompareGreaterThan(y0, x0);
                Vector256<float> x1 = Avx.Add(x0, Avx.BlendVariable(vG2M1, vG2, upper));
                Vector256<float> y1 = Avx.Add(y0, Avx.BlendVariable(vG2, vG2M1, upper));

                int h20 = Hash2Idx(seed, is2, js0);
                int h01 = Hash2Idx(seed, is0, js1);
                Vector256<float> gx1 = Avx.BlendVariable(
                    Avx.BlendVariable(
                        Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h10)),
                        Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h20)),
                        mI),
                    Avx.BlendVariable(
                        Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h01)),
                        Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h11)),
                        mI),
                    upper);
                Vector256<float> gy1 = Avx.BlendVariable(
                    Avx.BlendVariable(
                        Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h10 | 1))),
                        Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h20 | 1))),
                        mI),
                    Avx.BlendVariable(
                        Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h01 | 1))),
                        Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h11 | 1))),
                        mI),
                    upper);

                Vector256<float> b = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x1, x1)), Avx.Multiply(y1, y1));
                Vector256<float> b2 = Avx.Multiply(b, b);
                Vector256<float> n1 = Avx.And(
                    Avx.CompareGreaterThan(b, zero),
                    Avx.Multiply(Avx.Multiply(b2, b2), Avx.Add(Avx.Multiply(x1, gx1), Avx.Multiply(y1, gy1))));

                val = Avx.Multiply(Avx.Add(Avx.Add(n0, n1), n2), vScale);
            }

            if (TAccum.IsRidged)
            {
                Vector256<float> absVal = Avx.And(val, Vector256.Create(0x7FFF_FFFF).AsSingle());
                val = Avx.Add(Avx.Multiply(absVal, Vector256.Create(-2f)), Vector256.Create(1f));
            }

            Vector256<float> term = Avx.Multiply(val, vAmp);
            Vector256<float> nextSum = TAccum.IsFirst
                ? Avx.Add(zero, term)
                : Avx.Add(Vector256.LoadUnsafe(ref sumRef, c), term);
            nextSum.StoreUnsafe(ref sumRef, c);
        }
    }

    /// <summary>Branchless general AVX2 octave pass for high-frequency octaves (zero branches, zero calls).</summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EvalTileGeneral<TAccum>(
        ref float vxRef, ref float vyRef, ref float sumRef,
        int vecLen, int seed, float amp, float lac, bool advanceCoords)
        where TAccum : struct, IOctaveAccum2D
    {
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<int> vSeed = Vector256.Create(seed);
        Vector256<float> vAmp = Vector256.Create(amp);
        Vector256<float> vLac = Vector256.Create(lac);

        for (nuint c = 0; c < (nuint)(uint)vecLen; c += 8)
        {
            Vector256<float> vx = Vector256.LoadUnsafe(ref vxRef, c);
            Vector256<float> vy = Vector256.LoadUnsafe(ref vyRef, c);
            if (advanceCoords)
            {
                Avx.Multiply(vx, vLac).StoreUnsafe(ref vxRef, c);
                Avx.Multiply(vy, vLac).StoreUnsafe(ref vyRef, c);
            }

            Vector256<float> val = Sample2Avx2InlineGeneral(vSeed, vx, vy);
            if (TAccum.IsRidged)
            {
                Vector256<float> absVal = Avx.And(val, Vector256.Create(0x7FFF_FFFF).AsSingle());
                val = Avx.Add(Avx.Multiply(absVal, Vector256.Create(-2f)), Vector256.Create(1f));
            }

            Vector256<float> term = Avx.Multiply(val, vAmp);
            Vector256<float> nextSum = TAccum.IsFirst
                ? Avx.Add(zero, term)
                : Avx.Add(Vector256.LoadUnsafe(ref sumRef, c), term);
            nextSum.StoreUnsafe(ref sumRef, c);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows2Single(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        int width = region.Width;
        int vecEnd = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vF2 = Vector256.Create(F2);
        Vector256<float> stepOffsets = Avx.Multiply(Vector256.Create(step), Vector256.Create(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f));
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> vG2 = Vector256.Create(G2);
        Vector256<float> vG2M1 = Vector256.Create(G2 - 1f);
        Vector256<float> vStep2 = Vector256.Create(2f * G2 - 1f);
        Vector256<float> vC1 = Vector256.Create(C1);
        Vector256<float> vC2 = Vector256.Create(C2);
        Vector256<float> vScale = Vector256.Create(Scale2D);
        bool hasShape = fractal.Type != FractalType.None;
        bool useCache = MathF.Abs(step * frequency) * (7f * (1f + 2f * F2)) < 0.55f;
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        ref float grad2Ref = ref MemoryMarshal.GetReference(Tables.Gradients2D);
        int endRow = firstRow + rowCount;

        Vector256<int> cachedI = Vector256.Create(int.MinValue);
        Vector256<int> cachedJ = Vector256.Create(int.MinValue);
        Vector256<float> gx0 = zero, gy0 = zero, gx2 = zero, gy2 = zero;
        Vector256<float> gx1Lo = zero, gy1Lo = zero, gx1Hi = zero, gy1Hi = zero;
        Vector256<int> vSeed = Vector256.Create(seed);

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (row * step);
            Vector256<float> rowY = Vector256.Create(worldY * frequency);
            int rowStart = (row - destRowBase) * width;

            if (useCache)
            {
                for (int col = 0; col < vecEnd; col += 8)
                {
                    Vector256<float> vx = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                    Vector256<float> tSkew = Avx.Multiply(Avx.Add(vx, rowY), vF2);
                    vx = Avx.Add(vx, tSkew);
                    Vector256<float> vy = Avx.Add(rowY, tSkew);

                    Vector256<int> i = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(vx), Avx.CompareLessThan(vx, zero).AsInt32());
                    Vector256<int> j = Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(vy), Avx.CompareLessThan(vy, zero).AsInt32());

                    Vector256<int> diff = Avx2.Or(Avx2.Xor(i, cachedI), Avx2.Xor(j, cachedJ));
                    Vector256<float> val;
                    if (!Avx.TestZ(diff, diff))
                    {
                        int i0 = i.GetElement(0);
                        int j0 = j.GetElement(0);
                        Vector256<int> vi0 = Vector256.Create(i0);
                        Vector256<int> vj0 = Vector256.Create(j0);
                        Vector256<int> udiff = Avx2.Or(Avx2.Xor(i, vi0), Avx2.Xor(j, vj0));
                        if (!Avx.TestZ(udiff, udiff))
                        {
                            val = Sample2Avx2General(seed, vx, vy);
                            goto StoreSingle;
                        }

                        cachedI = vi0;
                        cachedJ = vj0;
                        int is0 = unchecked(i0 * Hashing.PrimeX);
                        int is1 = unchecked(is0 + Hashing.PrimeX);
                        int js0 = unchecked(j0 * Hashing.PrimeY);
                        int js1 = unchecked(js0 + Hashing.PrimeY);

                        int h00 = Hash2Idx(seed, is0, js0);
                        int h11 = Hash2Idx(seed, is1, js1);
                        int h10 = Hash2Idx(seed, is1, js0);
                        int h01 = Hash2Idx(seed, is0, js1);

                        gx0 = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h00));
                        gy0 = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h00 | 1)));
                        gx2 = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h11));
                        gy2 = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h11 | 1)));
                        gx1Lo = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h10));
                        gy1Lo = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h10 | 1)));
                        gx1Hi = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h01));
                        gy1Hi = Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h01 | 1)));
                    }

                    {
                        Vector256<float> xi = Avx.Subtract(vx, Avx.ConvertToVector256Single(i));
                        Vector256<float> yi = Avx.Subtract(vy, Avx.ConvertToVector256Single(j));
                        Vector256<float> t = Avx.Multiply(Avx.Add(xi, yi), vG2);
                        Vector256<float> x0 = Avx.Subtract(xi, t);
                        Vector256<float> y0 = Avx.Subtract(yi, t);

                        Vector256<float> a = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0));
                        Vector256<float> a2 = Avx.Multiply(a, a);
                        Vector256<float> n0 = Avx.And(
                            Avx.CompareGreaterThan(a, zero),
                            Avx.Multiply(Avx.Multiply(a2, a2), Avx.Add(Avx.Multiply(x0, gx0), Avx.Multiply(y0, gy0))));

                        Vector256<float> cVal = Avx.Add(Avx.Multiply(vC1, t), Avx.Add(vC2, a));
                        Vector256<float> c2 = Avx.Multiply(cVal, cVal);
                        Vector256<float> n2 = Avx.And(
                            Avx.CompareGreaterThan(cVal, zero),
                            Avx.Multiply(Avx.Multiply(c2, c2), Avx.Add(Avx.Multiply(Avx.Add(x0, vStep2), gx2), Avx.Multiply(Avx.Add(y0, vStep2), gy2))));

                        Vector256<float> upper = Avx.CompareGreaterThan(y0, x0);
                        Vector256<float> x1 = Avx.Add(x0, Avx.BlendVariable(vG2M1, vG2, upper));
                        Vector256<float> y1 = Avx.Add(y0, Avx.BlendVariable(vG2, vG2M1, upper));
                        Vector256<float> b = Avx.Subtract(Avx.Subtract(half, Avx.Multiply(x1, x1)), Avx.Multiply(y1, y1));
                        Vector256<float> b2 = Avx.Multiply(b, b);
                        Vector256<float> n1 = Avx.And(
                            Avx.CompareGreaterThan(b, zero),
                            Avx.Multiply(
                                Avx.Multiply(b2, b2),
                                Avx.Add(
                                    Avx.Multiply(x1, Avx.BlendVariable(gx1Lo, gx1Hi, upper)),
                                    Avx.Multiply(y1, Avx.BlendVariable(gy1Lo, gy1Hi, upper)))));

                        val = Avx.Multiply(Avx.Add(Avx.Add(n0, n1), n2), vScale);
                    }

                StoreSingle:
                    if (hasShape)
                    {
                        Vector<float> shaped = FractalKernel.ShapeSingle<VectorOps, Vector<float>, Vector<int>>(fractal, val.AsVector());
                        val = shaped.AsVector256();
                    }
                    val.StoreUnsafe(ref dstRef, (nuint)(uint)(rowStart + col));
                }
            }
            else
            {
                for (int col = 0; col < vecEnd; col += 8)
                {
                    Vector256<float> vx = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                    Vector256<float> tSkew = Avx.Multiply(Avx.Add(vx, rowY), vF2);
                    Vector256<float> val = Sample2Avx2InlineGeneral(vSeed, Avx.Add(vx, tSkew), Avx.Add(rowY, tSkew));
                    if (hasShape)
                    {
                        Vector<float> shaped = FractalKernel.ShapeSingle<VectorOps, Vector<float>, Vector<int>>(fractal, val.AsVector());
                        val = shaped.AsVector256();
                    }
                    val.StoreUnsafe(ref dstRef, (nuint)(uint)(rowStart + col));
                }
            }

            if (vecEnd < width)
            {
                FillTail2(kernel, fractal, seed, frequency, originX, worldY, step, octaves, destination, rowStart, vecEnd, width);
            }
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows2Tiled<TFirst, TAdd>(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, Span<float> destination, int firstRow, int rowCount, int destRowBase)
        where TFirst : struct, IOctaveAccum2D
        where TAdd : struct, IOctaveAccum2D
    {
        int width = region.Width;
        int vecEnd = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float lac = fractal.Lacunarity;
        float gain = fractal.Gain;
        float bounding = fractal.Bounding;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vF2 = Vector256.Create(F2);
        Vector256<float> stepOffsets = Avx.Multiply(Vector256.Create(step), Vector256.Create(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f));
        int last = octaves - 1;
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        ref float grad2Ref = ref MemoryMarshal.GetReference(Tables.Gradients2D);
        int endRow = firstRow + rowCount;

        Span<float> vxBuf = stackalloc float[TileWidth];
        Span<float> vyBuf = stackalloc float[TileWidth];
        ref float vxRef = ref MemoryMarshal.GetReference(vxBuf);
        ref float vyRef = ref MemoryMarshal.GetReference(vyBuf);

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (row * step);
            Vector256<float> rowY = Vector256.Create(worldY * frequency);
            int rowStart = (row - destRowBase) * width;

            for (int tileCol = 0; tileCol < vecEnd; tileCol += TileWidth)
            {
                int tileLen = Math.Min(TileWidth, vecEnd - tileCol);
                ref float sumRef = ref Unsafe.Add(ref dstRef, (nint)(uint)(rowStart + tileCol));

                for (int c = 0; c < tileLen; c += 8)
                {
                    Vector256<float> vx = Avx.Multiply(Avx.Add(Vector256.Create(originX + ((tileCol + c) * step)), stepOffsets), vFreq);
                    Vector256<float> tSkew = Avx.Multiply(Avx.Add(vx, rowY), vF2);
                    Avx.Add(vx, tSkew).StoreUnsafe(ref vxRef, (nuint)(uint)c);
                    Avx.Add(rowY, tSkew).StoreUnsafe(ref vyRef, (nuint)(uint)c);
                }

                float octFreq = frequency;
                float amp = bounding;
                int octSeed = seed;

                for (int octave = 0; octave < octaves; octave++)
                {
                    bool advance = octave < last;
                    float absStepFreq = MathF.Abs(step * octFreq);
                    float cellSpan = absStepFreq * (7f * (1f + 2f * F2));
                    float xSpan = absStepFreq * (7f * (1f + F2));

                    if (octave == 0)
                    {
                        if (cellSpan < 0.30f)
                            EvalTileCachedCell<TFirst>(ref vxRef, ref vyRef, ref sumRef, ref grad2Ref, tileLen, octSeed, amp, lac, advance);
                        else if (xSpan < 0.95f)
                            EvalTileXStraddle<TFirst>(ref vxRef, ref vyRef, ref sumRef, ref grad2Ref, tileLen, octSeed, amp, lac, advance);
                        else
                            EvalTileGeneral<TFirst>(ref vxRef, ref vyRef, ref sumRef, tileLen, octSeed, amp, lac, advance);
                    }
                    else
                    {
                        if (cellSpan < 0.30f)
                            EvalTileCachedCell<TAdd>(ref vxRef, ref vyRef, ref sumRef, ref grad2Ref, tileLen, octSeed, amp, lac, advance);
                        else if (xSpan < 0.95f)
                            EvalTileXStraddle<TAdd>(ref vxRef, ref vyRef, ref sumRef, ref grad2Ref, tileLen, octSeed, amp, lac, advance);
                        else
                            EvalTileGeneral<TAdd>(ref vxRef, ref vyRef, ref sumRef, tileLen, octSeed, amp, lac, advance);
                    }

                    octSeed++;
                    octFreq *= lac;
                    amp *= gain;
                }
            }

            if (vecEnd < width)
            {
                FillTail2(kernel, fractal, seed, frequency, originX, worldY, step, octaves, destination, rowStart, vecEnd, width);
            }
        }
    }

    /// <summary>Direct AVX2 3D OpenSimplex2 row fill for unweighted, unfaded fills.</summary>
    public static bool TryRows3(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        if (!Avx2.IsSupported
            || Vector<float>.Count != 8
            || kernel.NoiseType != NoiseType.OpenSimplex2
            || region.Width < 8
            || fractal.WeightedStrength != 0f
            || lastOctaveFade != 1f)
        {
            return false;
        }

        switch (kernel.Transform3D)
        {
            case TransformType3D.DefaultOpenSimplex2:
                return TryRows3WithTransform<DefaultTransform3D>(kernel, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount, destRowBase);
            case TransformType3D.ImproveXYPlanes:
                return TryRows3WithTransform<ImproveXYTransform3D>(kernel, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount, destRowBase);
            case TransformType3D.ImproveXZPlanes:
                return TryRows3WithTransform<ImproveXZTransform3D>(kernel, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount, destRowBase);
            default:
                return TryRows3WithTransform<IdentityTransform3D>(kernel, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount, destRowBase);
        }
    }

    private interface IAvxTransform3D
    {
        void Apply(ref Vector256<float> x, ref Vector256<float> y, ref Vector256<float> z);
    }

    private readonly struct DefaultTransform3D : IAvxTransform3D
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Apply(ref Vector256<float> x, ref Vector256<float> y, ref Vector256<float> z)
        {
            Vector256<float> r = Avx.Multiply(Avx.Add(Avx.Add(x, y), z), Vector256.Create(R3));
            x = Avx.Subtract(r, x);
            y = Avx.Subtract(r, y);
            z = Avx.Subtract(r, z);
        }
    }

    private readonly struct ImproveXYTransform3D : IAvxTransform3D
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Apply(ref Vector256<float> x, ref Vector256<float> y, ref Vector256<float> z)
        {
            Vector256<float> xy = Avx.Add(x, y);
            Vector256<float> s2 = Avx.Multiply(xy, Vector256.Create(-0.211324865405187f));
            z = Avx.Multiply(z, Vector256.Create(0.577350269189626f));
            x = Avx.Add(x, Avx.Subtract(s2, z));
            y = Avx.Subtract(Avx.Add(y, s2), z);
            z = Avx.Add(z, Avx.Multiply(xy, Vector256.Create(0.577350269189626f)));
        }
    }

    private readonly struct ImproveXZTransform3D : IAvxTransform3D
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Apply(ref Vector256<float> x, ref Vector256<float> y, ref Vector256<float> z)
        {
            Vector256<float> xz = Avx.Add(x, z);
            Vector256<float> s2 = Avx.Multiply(xz, Vector256.Create(-0.211324865405187f));
            y = Avx.Multiply(y, Vector256.Create(0.577350269189626f));
            x = Avx.Add(x, Avx.Subtract(s2, y));
            z = Avx.Add(z, Avx.Subtract(s2, y));
            y = Avx.Add(y, Avx.Multiply(xz, Vector256.Create(0.577350269189626f)));
        }
    }

    private readonly struct IdentityTransform3D : IAvxTransform3D
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Apply(ref Vector256<float> x, ref Vector256<float> y, ref Vector256<float> z) { }
    }

    private static bool TryRows3WithTransform<TTransform>(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
        where TTransform : struct, IAvxTransform3D
    {
        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            Rows3Single<TTransform>(kernel, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount, destRowBase);
            return true;
        }

        if (fractal.Type == FractalType.FBm)
        {
            Rows3FBm<TTransform>(kernel, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount, destRowBase);
            return true;
        }

        return false;
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows3Single<TTransform>(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, Span<float> destination, int firstRow, int rowCount, int destRowBase)
        where TTransform : struct, IAvxTransform3D
    {
        int width = region.Width;
        int height = region.Height;
        int vecEnd = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> stepOffsets = Avx.Multiply(Vector256.Create(step), Vector256.Create(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f));
        Vector256<int> vSeed = Vector256.Create(seed);
        bool hasShape = fractal.Type != FractalType.None;
        TTransform transform = default;
        ref float dstRef = ref MemoryMarshal.GetReference(destination);

        int z = Math.DivRem(firstRow, height, out int y);
        float worldZ = originZ + (z * step);
        Vector256<float> rowZ = Vector256.Create(worldZ * frequency);
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (y * step);
            Vector256<float> rowY = Vector256.Create(worldY * frequency);
            int rowStart = (row - destRowBase) * width;

            for (int col = 0; col < vecEnd; col += 8)
            {
                Vector256<float> vx = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                Vector256<float> vy = rowY;
                Vector256<float> vz = rowZ;
                transform.Apply(ref vx, ref vy, ref vz);

                Vector256<float> val = Sample3Avx2(vSeed, vx, vy, vz);
                if (hasShape)
                {
                    Vector<float> shaped = FractalKernel.ShapeSingle<VectorOps, Vector<float>, Vector<int>>(fractal, val.AsVector());
                    val = shaped.AsVector256();
                }
                val.StoreUnsafe(ref dstRef, (nuint)(uint)(rowStart + col));
            }

            if (vecEnd < width)
            {
                FillTail3(kernel, fractal, seed, frequency, originX, worldY, worldZ, step, octaves, destination, rowStart, vecEnd, width);
            }

            if (++y == height)
            {
                y = 0;
                z++;
                worldZ = originZ + (z * step);
                rowZ = Vector256.Create(worldZ * frequency);
            }
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows3FBm<TTransform>(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, Span<float> destination, int firstRow, int rowCount, int destRowBase)
        where TTransform : struct, IAvxTransform3D
    {
        int width = region.Width;
        int height = region.Height;
        int vecEnd = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> stepOffsets = Avx.Multiply(Vector256.Create(step), Vector256.Create(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f));
        Vector256<float> vBounding = Vector256.Create(fractal.Bounding);
        Vector256<float> vLac = Vector256.Create(fractal.Lacunarity);
        Vector256<float> vGain = Vector256.Create(fractal.Gain);
        Vector256<int> vSeedInit = Vector256.Create(seed);
        Vector256<int> vOneI = Vector256.Create(1);
        Vector256<float> signBit = Vector256.Create(-0.0f);
        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> negOne = Vector256.Create(-1f);
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> oneF = Vector256.Create(1f);
        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> py = Vector256.Create(Hashing.PrimeY);
        Vector256<int> pz = Vector256.Create(Hashing.PrimeZ);
        int last = octaves - 1;
        TTransform transform = default;
        ref float dstRef = ref MemoryMarshal.GetReference(destination);

        int z = Math.DivRem(firstRow, height, out int y);
        float worldZ = originZ + (z * step);
        Vector256<float> rowZ = Vector256.Create(worldZ * frequency);
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (y * step);
            Vector256<float> rowY = Vector256.Create(worldY * frequency);
            int rowStart = (row - destRowBase) * width;

            for (int col = 0; col < vecEnd; col += 8)
            {
                Vector256<float> vx = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                Vector256<float> vy = rowY;
                Vector256<float> vz = rowZ;
                transform.Apply(ref vx, ref vy, ref vz);

                Vector256<float> sum = zero;
                Vector256<float> amp = vBounding;
                Vector256<int> vSeed = vSeedInit;

                for (int octave = 0; ; octave++)
                {
                    Vector256<int> s = vSeed;
                    Vector256<int> i = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(vx, Avx.Xor(half, Avx.And(vx, signBit))));
                    Vector256<int> j = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(vy, Avx.Xor(half, Avx.And(vy, signBit))));
                    Vector256<int> k = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(vz, Avx.Xor(half, Avx.And(vz, signBit))));

                    Vector256<float> x0 = Avx.Subtract(vx, Avx.ConvertToVector256Single(i));
                    Vector256<float> y0 = Avx.Subtract(vy, Avx.ConvertToVector256Single(j));
                    Vector256<float> z0 = Avx.Subtract(vz, Avx.ConvertToVector256Single(k));

                    Vector256<int> xNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, x0)), vOneI);
                    Vector256<int> yNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, y0)), vOneI);
                    Vector256<int> zNSign = Avx2.Or(Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negOne, z0)), vOneI);

                    Vector256<float> xNSignF = Avx.ConvertToVector256Single(xNSign);
                    Vector256<float> yNSignF = Avx.ConvertToVector256Single(yNSign);
                    Vector256<float> zNSignF = Avx.ConvertToVector256Single(zNSign);

                    Vector256<float> ax0 = Avx.Multiply(xNSignF, Avx.Xor(x0, signBit));
                    Vector256<float> ay0 = Avx.Multiply(yNSignF, Avx.Xor(y0, signBit));
                    Vector256<float> az0 = Avx.Multiply(zNSignF, Avx.Xor(z0, signBit));

                    i = Avx2.MultiplyLow(i, px);
                    j = Avx2.MultiplyLow(j, py);
                    k = Avx2.MultiplyLow(k, pz);

                    Vector256<int> xNSignPx = Avx2.MultiplyLow(xNSign, px);
                    Vector256<int> yNSignPy = Avx2.MultiplyLow(yNSign, py);
                    Vector256<int> zNSignPz = Avx2.MultiplyLow(zNSign, pz);

                    Vector256<float> value = zero;
                    Vector256<float> a = Avx.Subtract(
                        Avx.Subtract(Vector256.Create(0.6f), Avx.Multiply(x0, x0)),
                        Avx.Add(Avx.Multiply(y0, y0), Avx.Multiply(z0, z0)));

                    for (int pass = 0; ; pass++)
                    {
                        {
                            Vector256<float> a2 = Avx.Multiply(a, a);
                            value = Avx.Add(value, Avx.And(Avx.CompareGreaterThan(a, zero), Avx.Multiply(Avx.Multiply(a2, a2), Grad3(s, i, j, k, x0, y0, z0))));
                        }
                        {
                            Vector256<float> leanX = Avx.And(Avx.CompareNotLessThan(ax0, ay0), Avx.CompareNotLessThan(ax0, az0));
                            Vector256<float> leanY = Avx.And(Avx.CompareGreaterThan(ay0, ax0), Avx.CompareNotLessThan(ay0, az0));
                            Vector256<float> leanXY = Avx.Or(leanX, leanY);

                            Vector256<float> axis = Avx.BlendVariable(Avx.BlendVariable(az0, ay0, leanY), ax0, leanX);
                            Vector256<float> b = Avx.Subtract(Avx.Add(Avx.Add(a, axis), axis), oneF);

                            Vector256<int> ni = Avx2.Subtract(i, Avx2.And(leanX.AsInt32(), xNSignPx));
                            Vector256<int> nj = Avx2.Subtract(j, Avx2.And(leanY.AsInt32(), yNSignPy));
                            Vector256<int> nk = Avx2.Subtract(k, Avx2.AndNot(leanXY.AsInt32(), zNSignPz));

                            Vector256<float> nx = Avx.Add(x0, Avx.And(leanX, xNSignF));
                            Vector256<float> ny = Avx.Add(y0, Avx.And(leanY, yNSignF));
                            Vector256<float> nz = Avx.Add(z0, Avx.AndNot(leanXY, zNSignF));

                            Vector256<float> b2 = Avx.Multiply(b, b);
                            value = Avx.Add(value, Avx.And(Avx.CompareGreaterThan(b, zero), Avx.Multiply(Avx.Multiply(b2, b2), Grad3(s, ni, nj, nk, nx, ny, nz))));
                        }

                        if (pass == 1) break;

                        ax0 = Avx.Subtract(half, ax0);
                        ay0 = Avx.Subtract(half, ay0);
                        az0 = Avx.Subtract(half, az0);

                        x0 = Avx.Multiply(xNSignF, ax0);
                        y0 = Avx.Multiply(yNSignF, ay0);
                        z0 = Avx.Multiply(zNSignF, az0);

                        a = Avx.Add(a, Avx.Subtract(Avx.Subtract(Vector256.Create(0.75f), ax0), Avx.Add(ay0, az0)));

                        i = Avx2.Add(i, Avx2.And(Avx2.ShiftRightArithmetic(xNSign, 1), px));
                        j = Avx2.Add(j, Avx2.And(Avx2.ShiftRightArithmetic(yNSign, 1), py));
                        k = Avx2.Add(k, Avx2.And(Avx2.ShiftRightArithmetic(zNSign, 1), pz));

                        Vector256<int> zeroI = Vector256<int>.Zero;
                        xNSign = Avx2.Subtract(zeroI, xNSign);
                        yNSign = Avx2.Subtract(zeroI, yNSign);
                        zNSign = Avx2.Subtract(zeroI, zNSign);
                        xNSignF = Avx.Xor(xNSignF, signBit);
                        yNSignF = Avx.Xor(yNSignF, signBit);
                        zNSignF = Avx.Xor(zNSignF, signBit);
                        xNSignPx = Avx2.Subtract(zeroI, xNSignPx);
                        yNSignPy = Avx2.Subtract(zeroI, yNSignPy);
                        zNSignPz = Avx2.Subtract(zeroI, zNSignPz);
                        s = Avx2.Xor(s, Vector256.Create(-1));
                    }

                    Vector256<float> noise = Avx.Multiply(value, Vector256.Create(Scale3D));
                    sum = Avx.Add(sum, Avx.Multiply(noise, amp));
                    if (octave == last) break;

                    vSeed = Avx2.Add(vSeed, vOneI);
                    vx = Avx.Multiply(vx, vLac);
                    vy = Avx.Multiply(vy, vLac);
                    vz = Avx.Multiply(vz, vLac);
                    amp = Avx.Multiply(amp, vGain);
                }

                sum.StoreUnsafe(ref dstRef, (nuint)(uint)(rowStart + col));
            }

            if (vecEnd < width)
            {
                FillTail3(kernel, fractal, seed, frequency, originX, worldY, worldZ, step, octaves, destination, rowStart, vecEnd, width);
            }

            if (++y == height)
            {
                y = 0;
                z++;
                worldZ = originZ + (z * step);
                rowZ = Vector256.Create(worldZ * frequency);
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FillTail2(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        float originX, float worldY, float step, int octaves,
        Span<float> destination, int rowStart, int column, int width)
    {
        for (; column < width; column++)
        {
            float x = originX + (column * step);
            float y = worldY;
            NoisePipeline.Transform2<ScalarOps, float, int>(kernel.NoiseType, frequency, ref x, ref y);
            destination[rowStart + column] = FractalKernel.Fractal2<ScalarOps, float, int>(kernel, fractal, seed, x, y, octaves, 1f);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FillTail3(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        float originX, float worldY, float worldZ, float step, int octaves,
        Span<float> destination, int rowStart, int column, int width)
    {
        for (; column < width; column++)
        {
            float x = originX + (column * step);
            float y = worldY;
            float z = worldZ;
            NoisePipeline.Transform3<ScalarOps, float, int>(kernel.Transform3D, frequency, ref x, ref y, ref z);
            destination[rowStart + column] = FractalKernel.Fractal3<ScalarOps, float, int>(kernel, fractal, seed, x, y, z, octaves, 1f);
        }
    }
}
