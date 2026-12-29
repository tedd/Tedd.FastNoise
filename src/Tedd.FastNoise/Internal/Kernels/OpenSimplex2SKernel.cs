using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Tedd.FastNoise.Internal.Kernels;

/// <summary>
/// AVX2 vectorized OpenSimplex2S (2D and 3D) kernels and direct <see cref="Vector256{T}"/> row
/// fillers matching the vendored FastNoiseLite 1.1.1 reference bit-for-bit.
/// </summary>
/// <remarks>
/// <para>
/// 2D uses an octave-outer L1-resident 256-float tile loop with an 8-gradient cell cache
/// (single <c>VPTEST</c> hit = zero hashes and zero <see cref="Hashing.GradCoord2Avx2"/> permutes)
/// on low-frequency octaves and a direct inline branchless vector pass on high-frequency octaves.
/// </para>
/// <para>
/// 3D uses a direct <see cref="Vector256{T}"/> octave loop with a uniform-octant scalar-lattice fast
/// path on low-frequency octaves (collapsing 20+ integer lattice/mask vectors into scalar <c>int</c>s
/// and scalar-hashed 3D gradients) plus a low-spill general kernel that derives <c>AFlipMask1</c>,
/// <c>iNot0</c>, and <c>i2Mask</c> lazily inside <c>VPTEST</c>-gated corner blocks.
/// </para>
/// </remarks>
internal static class OpenSimplex2SKernel
{
    private const float Sqrt3 = 1.7320508075688772935274463415059f;
    private const float F2 = 0.5f * (Sqrt3 - 1f);
    private const float G2 = (3f - Sqrt3) / 6f;
    private const float R3 = 2f / 3f;
    private const float TwoThirds = 2.0f / 3.0f;
    private const float C1 = (float)(2 * (1 - 2 * G2) * (1 / G2 - 2));
    private const float C2 = (float)(-2 * (1 - 2 * G2) * (1 - 2 * G2));
    private const float OneMinus2G2 = (float)(1 - 2 * G2);
    private const float G2Minus1 = (float)(G2 - 1);
    private const float OneMinusG2 = (float)(1 - G2);
    private const float ThreeG2Minus2 = (float)(3 * G2 - 2);
    private const float ThreeG2Minus1 = (float)(3 * G2 - 1);
    private const float Scale2D = 18.24196194486065f;
    private const float Scale3D = 9.046026385208288f;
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
    private static Vector256<float> Grad3Scalar(
        ref float grad3Ref, int seed, int xp, int yp, int zp,
        Vector256<float> xd, Vector256<float> yd, Vector256<float> zd)
    {
        int h = unchecked((((seed ^ xp) ^ yp) ^ zp) * Mixer);
        h ^= h >> 15;
        h &= 63 << 2;
        float gx = Unsafe.Add(ref grad3Ref, (nint)(uint)h);
        float gy = Unsafe.Add(ref grad3Ref, (nint)(uint)(h | 1));
        float gz = Unsafe.Add(ref grad3Ref, (nint)(uint)(h | 2));
        Vector256<float> sum = Avx.Add(
            Avx.Add(Avx.Multiply(xd, Vector256.Create(gx)), Avx.Multiply(yd, Vector256.Create(gy))),
            Avx.Multiply(zd, Vector256.Create(gz)));
        return Avx.Add(sum, Vector256<float>.Zero);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> FastFloor256(Vector256<float> a)
        => Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(a), Avx.CompareLessThan(a, Vector256<float>.Zero).AsInt32());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Grad2(Vector256<int> seed, Vector256<int> xp, Vector256<int> yp, Vector256<float> xd, Vector256<float> yd)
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
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static Vector256<float> Sample2Avx2(Vector256<int> seed, Vector256<float> x, Vector256<float> y)
    {
        Vector256<int> i = FastFloor256(x);
        Vector256<int> j = FastFloor256(y);

        Vector256<float> xi = Avx.Subtract(x, Avx.ConvertToVector256Single(i));
        Vector256<float> yi = Avx.Subtract(y, Avx.ConvertToVector256Single(j));

        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> py = Vector256.Create(Hashing.PrimeY);
        i = Avx2.MultiplyLow(i, px);
        j = Avx2.MultiplyLow(j, py);

        Vector256<float> vG2 = Vector256.Create(G2);
        Vector256<float> t = Avx.Multiply(Avx.Add(xi, yi), vG2);
        Vector256<float> x0 = Avx.Subtract(xi, t);
        Vector256<float> y0 = Avx.Subtract(yi, t);

        Vector256<float> vTwoThirds = Vector256.Create(TwoThirds);
        Vector256<float> zero = Vector256<float>.Zero;

        Vector256<float> a0 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0));
        Vector256<float> a0Sq = Avx.Multiply(a0, a0);
        Vector256<float> value = Avx.Multiply(Avx.Multiply(a0Sq, a0Sq), Grad2(seed, i, j, x0, y0));

        Vector256<float> a1 = Avx.Add(Avx.Multiply(Vector256.Create(C1), t), Avx.Add(Vector256.Create(C2), a0));
        Vector256<float> vStep1 = Vector256.Create(OneMinus2G2);
        Vector256<float> x1 = Avx.Subtract(x0, vStep1);
        Vector256<float> y1 = Avx.Subtract(y0, vStep1);
        Vector256<float> a1Sq = Avx.Multiply(a1, a1);
        value = Avx.Add(value, Avx.Multiply(Avx.Multiply(a1Sq, a1Sq), Grad2(seed, Avx2.Add(i, px), Avx2.Add(j, py), x1, y1)));

        Vector256<float> xmyi = Avx.Subtract(xi, yi);
        Vector256<float> mT = Avx.CompareGreaterThan(t, vG2);

        Vector256<float> vG2M1 = Vector256.Create(G2Minus1);
        Vector256<float> vNegG2 = Vector256.Create(-G2);
        Vector256<float> v3G2M2 = Vector256.Create(ThreeG2Minus2);
        Vector256<float> v3G2M1 = Vector256.Create(ThreeG2Minus1);
        Vector256<int> zeroI = Vector256<int>.Zero;

        // Corner 2
        {
            Vector256<float> xiPlusXmyi = Avx.Add(xi, xmyi);
            Vector256<float> mHi = Avx.CompareGreaterThan(xiPlusXmyi, Vector256.Create(1f));
            Vector256<float> mLo = Avx.CompareLessThan(xiPlusXmyi, zero);

            Vector256<float> dxHi = Avx.BlendVariable(vG2, v3G2M2, mHi);
            Vector256<float> dyHi = Avx.BlendVariable(vG2M1, v3G2M1, mHi);
            Vector256<float> diHi = Avx.BlendVariable(zeroI.AsSingle(), Vector256.Create(unchecked(Hashing.PrimeX << 1)).AsSingle(), mHi);

            Vector256<float> dxLo = Avx.BlendVariable(vG2M1, Vector256.Create(OneMinusG2), mLo);
            Vector256<float> dyLo = Avx.BlendVariable(vG2, vNegG2, mLo);
            Vector256<float> diLo = Avx.BlendVariable(px.AsSingle(), Vector256.Create(unchecked(-Hashing.PrimeX)).AsSingle(), mLo);

            Vector256<float> x2 = Avx.Add(x0, Avx.BlendVariable(dxLo, dxHi, mT));
            Vector256<float> y2 = Avx.Add(y0, Avx.BlendVariable(dyLo, dyHi, mT));
            Vector256<int> i2 = Avx2.Add(i, Avx.BlendVariable(diLo, diHi, mT).AsInt32());
            Vector256<int> j2 = Avx2.Add(j, Avx2.And(mT.AsInt32(), py));

            Vector256<float> a2 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x2, x2)), Avx.Multiply(y2, y2));
            Vector256<float> mA2 = Avx.CompareGreaterThan(a2, zero);
            if (!Avx.TestZ(mA2, mA2))
            {
                Vector256<float> a2Sq = Avx.Multiply(a2, a2);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(a2Sq, a2Sq), Grad2(seed, i2, j2, x2, y2));
                value = Avx.BlendVariable(value, Avx.Add(value, contrib), mA2);
            }
        }

        // Corner 3
        {
            Vector256<float> mHi = Avx.CompareGreaterThan(Avx.Subtract(yi, xmyi), Vector256.Create(1f));
            Vector256<float> mLo = Avx.CompareLessThan(yi, xmyi);

            Vector256<float> dxHi = Avx.BlendVariable(vG2M1, v3G2M1, mHi);
            Vector256<float> dyHi = Avx.BlendVariable(vG2, v3G2M2, mHi);
            Vector256<float> djHi = Avx.BlendVariable(zeroI.AsSingle(), Vector256.Create(unchecked(Hashing.PrimeY << 1)).AsSingle(), mHi);

            Vector256<float> dxLo = Avx.BlendVariable(vG2, vNegG2, mLo);
            Vector256<float> dyLo = Avx.BlendVariable(vG2M1, Vector256.Create(-G2Minus1), mLo);
            Vector256<float> djLo = Avx.BlendVariable(py.AsSingle(), Vector256.Create(unchecked(-Hashing.PrimeY)).AsSingle(), mLo);

            Vector256<float> x3 = Avx.Add(x0, Avx.BlendVariable(dxLo, dxHi, mT));
            Vector256<float> y3 = Avx.Add(y0, Avx.BlendVariable(dyLo, dyHi, mT));
            Vector256<int> i3 = Avx2.Add(i, Avx2.And(mT.AsInt32(), px));
            Vector256<int> j3 = Avx2.Add(j, Avx.BlendVariable(djLo, djHi, mT).AsInt32());

            Vector256<float> a3 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x3, x3)), Avx.Multiply(y3, y3));
            Vector256<float> mA3 = Avx.CompareGreaterThan(a3, zero);
            if (!Avx.TestZ(mA3, mA3))
            {
                Vector256<float> a3Sq = Avx.Multiply(a3, a3);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(a3Sq, a3Sq), Grad2(seed, i3, j3, x3, y3));
                value = Avx.BlendVariable(value, Avx.Add(value, contrib), mA3);
            }
        }

        return Avx.Multiply(value, Vector256.Create(Scale2D));
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> Sample2Avx2OutOfLine(int seed, Vector256<float> x, Vector256<float> y)
        => Sample2Avx2(Vector256.Create(seed), x, y);

    /// <summary>
    /// Low-spill AVX2 3D OpenSimplex2S kernel. Derives <c>AFlipMask1 = (-AFlipMask0) - 1f</c>,
    /// <c>iNot0 = i1 - (xNMask &amp; px)</c>, and <c>i2Mask = i0 + (xNMask &amp; px)</c> lazily inside
    /// <c>VPTEST</c>-gated blocks to eliminate ~15 precomputed spilled vectors and 9 integer-to-float
    /// conversions per octave.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static Vector256<float> Sample3Avx2(
        Vector256<int> seed, Vector256<float> x, Vector256<float> y, Vector256<float> z)
    {
        Vector256<int> i = FastFloor256(x);
        Vector256<int> j = FastFloor256(y);
        Vector256<int> k = FastFloor256(z);

        Vector256<float> xi = Avx.Subtract(x, Avx.ConvertToVector256Single(i));
        Vector256<float> yi = Avx.Subtract(y, Avx.ConvertToVector256Single(j));
        Vector256<float> zi = Avx.Subtract(z, Avx.ConvertToVector256Single(k));

        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> py = Vector256.Create(Hashing.PrimeY);
        Vector256<int> pz = Vector256.Create(Hashing.PrimeZ);
        i = Avx2.MultiplyLow(i, px);
        j = Avx2.MultiplyLow(j, py);
        k = Avx2.MultiplyLow(k, pz);
        Vector256<int> seed2 = Avx2.Add(seed, Vector256.Create(1293373));

        Vector256<float> negHalf = Vector256.Create(-0.5f);
        Vector256<int> xNMask = Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negHalf, xi));
        Vector256<int> yNMask = Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negHalf, yi));
        Vector256<int> zNMask = Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negHalf, zi));

        Vector256<float> negOne = Vector256.Create(-1.0f);
        Vector256<float> x0 = Avx.Add(xi, Avx.And(xNMask.AsSingle(), negOne));
        Vector256<float> y0 = Avx.Add(yi, Avx.And(yNMask.AsSingle(), negOne));
        Vector256<float> z0 = Avx.Add(zi, Avx.And(zNMask.AsSingle(), negOne));

        Vector256<int> i0 = Avx2.Add(i, Avx2.And(xNMask, px));
        Vector256<int> j0 = Avx2.Add(j, Avx2.And(yNMask, py));
        Vector256<int> k0 = Avx2.Add(k, Avx2.And(zNMask, pz));
        Vector256<int> i1 = Avx2.Add(i, px);
        Vector256<int> j1 = Avx2.Add(j, py);
        Vector256<int> k1 = Avx2.Add(k, pz);

        Vector256<float> v075 = Vector256.Create(0.75f);
        Vector256<float> a0 = Avx.Subtract(Avx.Subtract(Avx.Subtract(v075, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0)), Avx.Multiply(z0, z0));
        Vector256<float> a0Sq = Avx.Multiply(a0, a0);
        Vector256<float> value = Avx.Multiply(Avx.Multiply(a0Sq, a0Sq), Grad3(seed, i0, j0, k0, x0, y0, z0));

        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> x1 = Avx.Subtract(xi, half);
        Vector256<float> y1 = Avx.Subtract(yi, half);
        Vector256<float> z1 = Avx.Subtract(zi, half);

        Vector256<float> a1 = Avx.Subtract(Avx.Subtract(Avx.Subtract(v075, Avx.Multiply(x1, x1)), Avx.Multiply(y1, y1)), Avx.Multiply(z1, z1));
        Vector256<float> a1Sq = Avx.Multiply(a1, a1);
        value = Avx.Add(value, Avx.Multiply(Avx.Multiply(a1Sq, a1Sq), Grad3(seed2, i1, j1, k1, x1, y1, z1)));

        Vector256<float> signBit = Vector256.Create(-0.0f);
        Vector256<float> oneF = Vector256.Create(1.0f);
        Vector256<float> zero = Vector256<float>.Zero;

        Vector256<float> xSign = Avx.And(xNMask.AsSingle(), signBit);
        Vector256<float> ySign = Avx.And(yNMask.AsSingle(), signBit);
        Vector256<float> zSign = Avx.And(zNMask.AsSingle(), signBit);

        Vector256<float> xOr1F = Avx.Xor(oneF, xSign);
        Vector256<float> yOr1F = Avx.Xor(oneF, ySign);
        Vector256<float> zOr1F = Avx.Xor(oneF, zSign);

        Vector256<float> tx = Avx.Xor(x1, xSign);
        Vector256<float> ty = Avx.Xor(y1, ySign);
        Vector256<float> tz = Avx.Xor(z1, zSign);
        Vector256<float> xAFlipMask0 = Avx.Add(tx, tx);
        Vector256<float> yAFlipMask0 = Avx.Add(ty, ty);
        Vector256<float> zAFlipMask0 = Avx.Add(tz, tz);
        Vector256<float> xAFlipMask1 = Avx.Subtract(Avx.Xor(xAFlipMask0, signBit), oneF);
        Vector256<float> yAFlipMask1 = Avx.Subtract(Avx.Xor(yAFlipMask0, signBit), oneF);
        Vector256<float> zAFlipMask1 = Avx.Subtract(Avx.Xor(zAFlipMask0, signBit), oneF);

        Vector256<int> dxMask = Avx2.And(xNMask, px);
        Vector256<int> dyMask = Avx2.And(yNMask, py);
        Vector256<int> dzMask = Avx2.And(zNMask, pz);
        Vector256<int> iNot0 = Avx2.Subtract(i1, dxMask);
        Vector256<int> jNot0 = Avx2.Subtract(j1, dyMask);
        Vector256<int> kNot0 = Avx2.Subtract(k1, dzMask);
        Vector256<int> i2Mask = Avx2.Add(i0, dxMask);
        Vector256<int> j2Mask = Avx2.Add(j0, dyMask);
        Vector256<int> k2Mask = Avx2.Add(k0, dzMask);

        // Group X: corners 2, 3, 4 -> skip5
        Vector256<float> skip5 = zero;
        {
            Vector256<float> a2 = Avx.Add(xAFlipMask0, a0);
            Vector256<float> m2 = Avx.CompareGreaterThan(a2, zero);
            if (!Avx.TestZ(m2, m2))
            {
                Vector256<float> aSq = Avx.Multiply(a2, a2);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed, iNot0, j0, k0, Avx.Subtract(x0, xOr1F), y0, z0));
                value = Avx.Add(value, Avx.And(m2, contrib));
            }

            Vector256<float> notM2 = Avx.CompareLessThanOrEqual(a2, zero);
            if (!Avx.TestZ(notM2, notM2))
            {
                Vector256<float> a3 = Avx.Add(Avx.Add(yAFlipMask0, zAFlipMask0), a0);
                Vector256<float> m3 = Avx.And(notM2, Avx.CompareGreaterThan(a3, zero));
                if (!Avx.TestZ(m3, m3))
                {
                    Vector256<float> aSq = Avx.Multiply(a3, a3);
                    Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed, i0, jNot0, kNot0, x0, Avx.Subtract(y0, yOr1F), Avx.Subtract(z0, zOr1F)));
                    value = Avx.Add(value, Avx.And(m3, contrib));
                }

                Vector256<float> a4 = Avx.Add(xAFlipMask1, a1);
                Vector256<float> m4 = Avx.And(notM2, Avx.CompareGreaterThan(a4, zero));
                if (!Avx.TestZ(m4, m4))
                {
                    Vector256<float> aSq = Avx.Multiply(a4, a4);
                    Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i2Mask, j1, k1, Avx.Add(xOr1F, x1), y1, z1));
                    value = Avx.Add(value, Avx.And(m4, contrib));
                    skip5 = m4;
                }
            }
        }

        // Group Y: corners 6, 7, 8 -> skip9
        Vector256<float> skip9 = zero;
        {
            Vector256<float> a6 = Avx.Add(yAFlipMask0, a0);
            Vector256<float> m6 = Avx.CompareGreaterThan(a6, zero);
            if (!Avx.TestZ(m6, m6))
            {
                Vector256<float> aSq = Avx.Multiply(a6, a6);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed, i0, jNot0, k0, x0, Avx.Subtract(y0, yOr1F), z0));
                value = Avx.Add(value, Avx.And(m6, contrib));
            }

            Vector256<float> notM6 = Avx.CompareLessThanOrEqual(a6, zero);
            if (!Avx.TestZ(notM6, notM6))
            {
                Vector256<float> a7 = Avx.Add(Avx.Add(xAFlipMask0, zAFlipMask0), a0);
                Vector256<float> m7 = Avx.And(notM6, Avx.CompareGreaterThan(a7, zero));
                if (!Avx.TestZ(m7, m7))
                {
                    Vector256<float> aSq = Avx.Multiply(a7, a7);
                    Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed, iNot0, j0, kNot0, Avx.Subtract(x0, xOr1F), y0, Avx.Subtract(z0, zOr1F)));
                    value = Avx.Add(value, Avx.And(m7, contrib));
                }

                Vector256<float> a8 = Avx.Add(yAFlipMask1, a1);
                Vector256<float> m8 = Avx.And(notM6, Avx.CompareGreaterThan(a8, zero));
                if (!Avx.TestZ(m8, m8))
                {
                    Vector256<float> aSq = Avx.Multiply(a8, a8);
                    Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i1, j2Mask, k1, x1, Avx.Add(yOr1F, y1), z1));
                    value = Avx.Add(value, Avx.And(m8, contrib));
                    skip9 = m8;
                }
            }
        }

        // Group Z: corners A, B, C -> skipD
        Vector256<float> skipD = zero;
        {
            Vector256<float> aA = Avx.Add(zAFlipMask0, a0);
            Vector256<float> mA = Avx.CompareGreaterThan(aA, zero);
            if (!Avx.TestZ(mA, mA))
            {
                Vector256<float> aSq = Avx.Multiply(aA, aA);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed, i0, j0, kNot0, x0, y0, Avx.Subtract(z0, zOr1F)));
                value = Avx.Add(value, Avx.And(mA, contrib));
            }

            Vector256<float> notMA = Avx.CompareLessThanOrEqual(aA, zero);
            if (!Avx.TestZ(notMA, notMA))
            {
                Vector256<float> aB = Avx.Add(Avx.Add(xAFlipMask0, yAFlipMask0), a0);
                Vector256<float> mB = Avx.And(notMA, Avx.CompareGreaterThan(aB, zero));
                if (!Avx.TestZ(mB, mB))
                {
                    Vector256<float> aSq = Avx.Multiply(aB, aB);
                    Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed, iNot0, jNot0, k0, Avx.Subtract(x0, xOr1F), Avx.Subtract(y0, yOr1F), z0));
                    value = Avx.Add(value, Avx.And(mB, contrib));
                }

                Vector256<float> aC = Avx.Add(zAFlipMask1, a1);
                Vector256<float> mC = Avx.And(notMA, Avx.CompareGreaterThan(aC, zero));
                if (!Avx.TestZ(mC, mC))
                {
                    Vector256<float> aSq = Avx.Multiply(aC, aC);
                    Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i1, j1, k2Mask, x1, y1, Avx.Add(zOr1F, z1)));
                    value = Avx.Add(value, Avx.And(mC, contrib));
                    skipD = mC;
                }
            }
        }

        // Corners 5, 9, D
        {
            Vector256<float> a5 = Avx.Add(Avx.Add(yAFlipMask1, zAFlipMask1), a1);
            Vector256<float> m5 = Avx.AndNot(skip5, Avx.CompareGreaterThan(a5, zero));
            if (!Avx.TestZ(m5, m5))
            {
                Vector256<float> aSq = Avx.Multiply(a5, a5);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i1, j2Mask, k2Mask, x1, Avx.Add(yOr1F, y1), Avx.Add(zOr1F, z1)));
                value = Avx.Add(value, Avx.And(m5, contrib));
            }
        }

        {
            Vector256<float> a9 = Avx.Add(Avx.Add(xAFlipMask1, zAFlipMask1), a1);
            Vector256<float> m9 = Avx.AndNot(skip9, Avx.CompareGreaterThan(a9, zero));
            if (!Avx.TestZ(m9, m9))
            {
                Vector256<float> aSq = Avx.Multiply(a9, a9);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i2Mask, j1, k2Mask, Avx.Add(xOr1F, x1), y1, Avx.Add(zOr1F, z1)));
                value = Avx.Add(value, Avx.And(m9, contrib));
            }
        }

        {
            Vector256<float> aD = Avx.Add(Avx.Add(xAFlipMask1, yAFlipMask1), a1);
            Vector256<float> mD = Avx.AndNot(skipD, Avx.CompareGreaterThan(aD, zero));
            if (!Avx.TestZ(mD, mD))
            {
                Vector256<float> aSq = Avx.Multiply(aD, aD);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i2Mask, j2Mask, k1, Avx.Add(xOr1F, x1), Avx.Add(yOr1F, y1), z1));
                value = Avx.Add(value, Avx.And(mD, contrib));
            }
        }

        return Avx.Multiply(value, Vector256.Create(Scale3D));
    }

    /// <summary>
    /// Uniform-octant AVX2 3D OpenSimplex2S fast path: when all 8 lanes share the same
    /// <c>(i, j, k, xNMask, yNMask, zNMask)</c>, all 23 integer lattice/mask vectors collapse into
    /// scalar <c>int</c>s and every corner uses a 9-inst scalar-hash gradient (zero <c>vpmulld</c>,
    /// zero <c>vpermd</c>, zero <c>vpsrlvd</c>, and minimal YMM register pressure).
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> Sample3UniformOrGeneral(
        int seed, Vector256<float> x, Vector256<float> y, Vector256<float> z, ref float grad3Ref)
    {
        Vector256<int> i = FastFloor256(x);
        Vector256<int> j = FastFloor256(y);
        Vector256<int> k = FastFloor256(z);

        Vector256<float> xi = Avx.Subtract(x, Avx.ConvertToVector256Single(i));
        Vector256<float> yi = Avx.Subtract(y, Avx.ConvertToVector256Single(j));
        Vector256<float> zi = Avx.Subtract(z, Avx.ConvertToVector256Single(k));

        Vector256<float> negHalf = Vector256.Create(-0.5f);
        Vector256<int> xNMask = Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negHalf, xi));
        Vector256<int> yNMask = Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negHalf, yi));
        Vector256<int> zNMask = Avx.ConvertToVector256Int32WithTruncation(Avx.Subtract(negHalf, zi));

        int iS = i.GetElement(0);
        int jS = j.GetElement(0);
        int kS = k.GetElement(0);
        int xmS = xNMask.GetElement(0);
        int ymS = yNMask.GetElement(0);
        int zmS = zNMask.GetElement(0);

        Vector256<int> diff = Avx2.Or(
            Avx2.Or(Avx2.Xor(i, Vector256.Create(iS)), Avx2.Xor(j, Vector256.Create(jS))),
            Avx2.Or(
                Avx2.Xor(k, Vector256.Create(kS)),
                Avx2.Or(
                    Avx2.Xor(xNMask, Vector256.Create(xmS)),
                    Avx2.Or(Avx2.Xor(yNMask, Vector256.Create(ymS)), Avx2.Xor(zNMask, Vector256.Create(zmS))))));

        if (!Avx.TestZ(diff, diff))
        {
            return Sample3Avx2(Vector256.Create(seed), x, y, z);
        }

        int ip = unchecked(iS * Hashing.PrimeX);
        int jp = unchecked(jS * Hashing.PrimeY);
        int kp = unchecked(kS * Hashing.PrimeZ);
        int seed2 = unchecked(seed + 1293373);

        int i0 = unchecked(ip + (xmS & Hashing.PrimeX));
        int j0 = unchecked(jp + (ymS & Hashing.PrimeY));
        int k0 = unchecked(kp + (zmS & Hashing.PrimeZ));
        int i1 = unchecked(ip + Hashing.PrimeX);
        int j1 = unchecked(jp + Hashing.PrimeY);
        int k1 = unchecked(kp + Hashing.PrimeZ);
        int iNot0 = unchecked(ip + (~xmS & Hashing.PrimeX));
        int jNot0 = unchecked(jp + (~ymS & Hashing.PrimeY));
        int kNot0 = unchecked(kp + (~zmS & Hashing.PrimeZ));
        int i2M = unchecked(ip + (xmS & (Hashing.PrimeX * 2)));
        int j2M = unchecked(jp + (ymS & (Hashing.PrimeY << 1)));
        int k2M = unchecked(kp + (zmS & (Hashing.PrimeZ << 1)));

        Vector256<float> x0 = Avx.Add(xi, Vector256.Create((float)xmS));
        Vector256<float> y0 = Avx.Add(yi, Vector256.Create((float)ymS));
        Vector256<float> z0 = Avx.Add(zi, Vector256.Create((float)zmS));

        Vector256<float> v075 = Vector256.Create(0.75f);
        Vector256<float> a0 = Avx.Subtract(Avx.Subtract(Avx.Subtract(v075, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0)), Avx.Multiply(z0, z0));
        Vector256<float> a0Sq = Avx.Multiply(a0, a0);
        Vector256<float> value = Avx.Multiply(Avx.Multiply(a0Sq, a0Sq), Grad3Scalar(ref grad3Ref, seed, i0, j0, k0, x0, y0, z0));

        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> x1 = Avx.Subtract(xi, half);
        Vector256<float> y1 = Avx.Subtract(yi, half);
        Vector256<float> z1 = Avx.Subtract(zi, half);

        Vector256<float> a1 = Avx.Subtract(Avx.Subtract(Avx.Subtract(v075, Avx.Multiply(x1, x1)), Avx.Multiply(y1, y1)), Avx.Multiply(z1, z1));
        Vector256<float> a1Sq = Avx.Multiply(a1, a1);
        value = Avx.Add(value, Avx.Multiply(Avx.Multiply(a1Sq, a1Sq), Grad3Scalar(ref grad3Ref, seed2, i1, j1, k1, x1, y1, z1)));

        float xOr1S = xmS | 1;
        float yOr1S = ymS | 1;
        float zOr1S = zmS | 1;
        Vector256<float> xOr1F = Vector256.Create(xOr1S);
        Vector256<float> yOr1F = Vector256.Create(yOr1S);
        Vector256<float> zOr1F = Vector256.Create(zOr1S);

        Vector256<float> xAF0 = Avx.Multiply(Vector256.Create(xOr1S * 2f), x1);
        Vector256<float> yAF0 = Avx.Multiply(Vector256.Create(yOr1S * 2f), y1);
        Vector256<float> zAF0 = Avx.Multiply(Vector256.Create(zOr1S * 2f), z1);

        Vector256<float> signBit = Vector256.Create(-0.0f);
        Vector256<float> oneF = Vector256.Create(1.0f);
        Vector256<float> zero = Vector256<float>.Zero;

        // Group X
        Vector256<float> skip5 = zero;
        {
            Vector256<float> a2 = Avx.Add(xAF0, a0);
            Vector256<float> m2 = Avx.CompareGreaterThan(a2, zero);
            if (!Avx.TestZ(m2, m2))
            {
                Vector256<float> aSq = Avx.Multiply(a2, a2);
                value = Avx.Add(value, Avx.And(m2, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed, iNot0, j0, k0, Avx.Subtract(x0, xOr1F), y0, z0))));
            }
            Vector256<float> notM2 = Avx.CompareLessThanOrEqual(a2, zero);
            if (!Avx.TestZ(notM2, notM2))
            {
                Vector256<float> a3 = Avx.Add(Avx.Add(yAF0, zAF0), a0);
                Vector256<float> m3 = Avx.And(notM2, Avx.CompareGreaterThan(a3, zero));
                if (!Avx.TestZ(m3, m3))
                {
                    Vector256<float> aSq = Avx.Multiply(a3, a3);
                    value = Avx.Add(value, Avx.And(m3, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed, i0, jNot0, kNot0, x0, Avx.Subtract(y0, yOr1F), Avx.Subtract(z0, zOr1F)))));
                }
                Vector256<float> a4 = Avx.Add(Avx.Subtract(Avx.Xor(xAF0, signBit), oneF), a1);
                Vector256<float> m4 = Avx.And(notM2, Avx.CompareGreaterThan(a4, zero));
                if (!Avx.TestZ(m4, m4))
                {
                    Vector256<float> aSq = Avx.Multiply(a4, a4);
                    value = Avx.Add(value, Avx.And(m4, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed2, i2M, j1, k1, Avx.Add(xOr1F, x1), y1, z1))));
                    skip5 = m4;
                }
            }
        }

        // Group Y
        Vector256<float> skip9 = zero;
        {
            Vector256<float> a6 = Avx.Add(yAF0, a0);
            Vector256<float> m6 = Avx.CompareGreaterThan(a6, zero);
            if (!Avx.TestZ(m6, m6))
            {
                Vector256<float> aSq = Avx.Multiply(a6, a6);
                value = Avx.Add(value, Avx.And(m6, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed, i0, jNot0, k0, x0, Avx.Subtract(y0, yOr1F), z0))));
            }
            Vector256<float> notM6 = Avx.CompareLessThanOrEqual(a6, zero);
            if (!Avx.TestZ(notM6, notM6))
            {
                Vector256<float> a7 = Avx.Add(Avx.Add(xAF0, zAF0), a0);
                Vector256<float> m7 = Avx.And(notM6, Avx.CompareGreaterThan(a7, zero));
                if (!Avx.TestZ(m7, m7))
                {
                    Vector256<float> aSq = Avx.Multiply(a7, a7);
                    value = Avx.Add(value, Avx.And(m7, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed, iNot0, j0, kNot0, Avx.Subtract(x0, xOr1F), y0, Avx.Subtract(z0, zOr1F)))));
                }
                Vector256<float> a8 = Avx.Add(Avx.Subtract(Avx.Xor(yAF0, signBit), oneF), a1);
                Vector256<float> m8 = Avx.And(notM6, Avx.CompareGreaterThan(a8, zero));
                if (!Avx.TestZ(m8, m8))
                {
                    Vector256<float> aSq = Avx.Multiply(a8, a8);
                    value = Avx.Add(value, Avx.And(m8, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed2, i1, j2M, k1, x1, Avx.Add(yOr1F, y1), z1))));
                    skip9 = m8;
                }
            }
        }

        // Group Z
        Vector256<float> skipD = zero;
        {
            Vector256<float> aA = Avx.Add(zAF0, a0);
            Vector256<float> mA = Avx.CompareGreaterThan(aA, zero);
            if (!Avx.TestZ(mA, mA))
            {
                Vector256<float> aSq = Avx.Multiply(aA, aA);
                value = Avx.Add(value, Avx.And(mA, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed, i0, j0, kNot0, x0, y0, Avx.Subtract(z0, zOr1F)))));
            }
            Vector256<float> notMA = Avx.CompareLessThanOrEqual(aA, zero);
            if (!Avx.TestZ(notMA, notMA))
            {
                Vector256<float> aB = Avx.Add(Avx.Add(xAF0, yAF0), a0);
                Vector256<float> mB = Avx.And(notMA, Avx.CompareGreaterThan(aB, zero));
                if (!Avx.TestZ(mB, mB))
                {
                    Vector256<float> aSq = Avx.Multiply(aB, aB);
                    value = Avx.Add(value, Avx.And(mB, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed, iNot0, jNot0, k0, Avx.Subtract(x0, xOr1F), Avx.Subtract(y0, yOr1F), z0))));
                }
                Vector256<float> aC = Avx.Add(Avx.Subtract(Avx.Xor(zAF0, signBit), oneF), a1);
                Vector256<float> mC = Avx.And(notMA, Avx.CompareGreaterThan(aC, zero));
                if (!Avx.TestZ(mC, mC))
                {
                    Vector256<float> aSq = Avx.Multiply(aC, aC);
                    value = Avx.Add(value, Avx.And(mC, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed2, i1, j1, k2M, x1, y1, Avx.Add(zOr1F, z1)))));
                    skipD = mC;
                }
            }
        }

        Vector256<float> xAF1 = Avx.Subtract(Avx.Xor(xAF0, signBit), oneF);
        Vector256<float> yAF1 = Avx.Subtract(Avx.Xor(yAF0, signBit), oneF);
        Vector256<float> zAF1 = Avx.Subtract(Avx.Xor(zAF0, signBit), oneF);

        {
            Vector256<float> a5 = Avx.Add(Avx.Add(yAF1, zAF1), a1);
            Vector256<float> m5 = Avx.AndNot(skip5, Avx.CompareGreaterThan(a5, zero));
            if (!Avx.TestZ(m5, m5))
            {
                Vector256<float> aSq = Avx.Multiply(a5, a5);
                value = Avx.Add(value, Avx.And(m5, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed2, i1, j2M, k2M, x1, Avx.Add(yOr1F, y1), Avx.Add(zOr1F, z1)))));
            }
        }
        {
            Vector256<float> a9 = Avx.Add(Avx.Add(xAF1, zAF1), a1);
            Vector256<float> m9 = Avx.AndNot(skip9, Avx.CompareGreaterThan(a9, zero));
            if (!Avx.TestZ(m9, m9))
            {
                Vector256<float> aSq = Avx.Multiply(a9, a9);
                value = Avx.Add(value, Avx.And(m9, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed2, i2M, j1, k2M, Avx.Add(xOr1F, x1), y1, Avx.Add(zOr1F, z1)))));
            }
        }
        {
            Vector256<float> aD = Avx.Add(Avx.Add(xAF1, yAF1), a1);
            Vector256<float> mD = Avx.AndNot(skipD, Avx.CompareGreaterThan(aD, zero));
            if (!Avx.TestZ(mD, mD))
            {
                Vector256<float> aSq = Avx.Multiply(aD, aD);
                value = Avx.Add(value, Avx.And(mD, Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3Scalar(ref grad3Ref, seed2, i2M, j2M, k1, Avx.Add(xOr1F, x1), Avx.Add(yOr1F, y1), z1))));
            }
        }

        return Avx.Multiply(value, Vector256.Create(Scale3D));
    }

    private interface IOctaveAccum
    {
        static abstract bool IsFirst { get; }
        static abstract bool IsRidged { get; }
    }

    private readonly struct FirstFBm : IOctaveAccum { public static bool IsFirst => true; public static bool IsRidged => false; }
    private readonly struct AddFBm : IOctaveAccum { public static bool IsFirst => false; public static bool IsRidged => false; }
    private readonly struct FirstRidged : IOctaveAccum { public static bool IsFirst => true; public static bool IsRidged => true; }
    private readonly struct AddRidged : IOctaveAccum { public static bool IsFirst => false; public static bool IsRidged => true; }

    /// <summary>Direct AVX2 2D OpenSimplex2S L1-tiled row fill for unweighted None/FBm/Ridged.</summary>
    public static bool TryRows2(
        FastNoiseLiteCore core, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, Span<float> destination, int firstRow, int rowCount)
    {
        if (!Avx2.IsSupported || Vector<float>.Count != 8 || region.Width < 8 || fractal.WeightedStrength != 0f)
        {
            return false;
        }

        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            Rows2Single(core, fractal, seed, frequency, region, destination, firstRow, rowCount);
            return true;
        }

        if (fractal.Type == FractalType.FBm)
        {
            Rows2Tiled<FirstFBm, AddFBm>(core, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount);
            return true;
        }

        if (fractal.Type == FractalType.Ridged)
        {
            Rows2Tiled<FirstRidged, AddRidged>(core, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount);
            return true;
        }

        return false;
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EvalTile2CachedCell<TAccum>(
        ref float vxRef, ref float vyRef, ref float sumRef, ref float grad2Ref,
        int vecLen, int seed, float amp, float lac, bool advanceCoords)
        where TAccum : struct, IOctaveAccum
    {
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> vG2 = Vector256.Create(G2);
        Vector256<float> vTwoThirds = Vector256.Create(TwoThirds);
        Vector256<float> vC1 = Vector256.Create(C1);
        Vector256<float> vC2 = Vector256.Create(C2);
        Vector256<float> vStep1 = Vector256.Create(OneMinus2G2);
        Vector256<float> vG2M1 = Vector256.Create(G2Minus1);
        Vector256<float> vNegG2 = Vector256.Create(-G2);
        Vector256<float> v3G2M2 = Vector256.Create(ThreeG2Minus2);
        Vector256<float> v3G2M1 = Vector256.Create(ThreeG2Minus1);
        Vector256<float> vOneMinusG2 = Vector256.Create(OneMinusG2);
        Vector256<float> vNegG2M1 = Vector256.Create(-G2Minus1);
        Vector256<float> vOne = Vector256.Create(1f);
        Vector256<float> vScale = Vector256.Create(Scale2D);
        Vector256<float> vAmp = Vector256.Create(amp);
        Vector256<float> vLac = Vector256.Create(lac);

        Vector256<int> cachedI = Vector256.Create(int.MinValue);
        Vector256<int> cachedJ = Vector256.Create(int.MinValue);

        // 8 cached cell gradients in L1 stack cache line (64 B):
        // [0..1]=(0,0), [2..3]=(1,1), [4..5]=(1,0), [6..7]=(0,1),
        // [8..9]=(2,1), [10..11]=(-1,0), [12..13]=(1,2), [14..15]=(0,-1)
        Span<float> g = stackalloc float[16];
        ref float gRef = ref MemoryMarshal.GetReference(g);

        for (nuint c = 0; c < (nuint)(uint)vecLen; c += 8)
        {
            Vector256<float> vx = Vector256.LoadUnsafe(ref vxRef, c);
            Vector256<float> vy = Vector256.LoadUnsafe(ref vyRef, c);
            if (advanceCoords)
            {
                Avx.Multiply(vx, vLac).StoreUnsafe(ref vxRef, c);
                Avx.Multiply(vy, vLac).StoreUnsafe(ref vyRef, c);
            }

            Vector256<int> i = FastFloor256(vx);
            Vector256<int> j = FastFloor256(vy);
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
                    val = Sample2Avx2OutOfLine(seed, vx, vy);
                    goto Accumulate;
                }

                cachedI = vi0;
                cachedJ = vj0;
                int ip0 = unchecked(i0 * Hashing.PrimeX);
                int ip1 = unchecked(ip0 + Hashing.PrimeX);
                int ip2 = unchecked(ip1 + Hashing.PrimeX);
                int ipm1 = unchecked(ip0 - Hashing.PrimeX);
                int jp0 = unchecked(j0 * Hashing.PrimeY);
                int jp1 = unchecked(jp0 + Hashing.PrimeY);
                int jp2 = unchecked(jp1 + Hashing.PrimeY);
                int jpm1 = unchecked(jp0 - Hashing.PrimeY);

                int h00 = Hash2Idx(seed, ip0, jp0);
                int h11 = Hash2Idx(seed, ip1, jp1);
                int h10 = Hash2Idx(seed, ip1, jp0);
                int h01 = Hash2Idx(seed, ip0, jp1);
                int h21 = Hash2Idx(seed, ip2, jp1);
                int hm10 = Hash2Idx(seed, ipm1, jp0);
                int h12 = Hash2Idx(seed, ip1, jp2);
                int h0m1 = Hash2Idx(seed, ip0, jpm1);

                Unsafe.Add(ref gRef, 0) = Unsafe.Add(ref grad2Ref, (nint)(uint)h00);
                Unsafe.Add(ref gRef, 1) = Unsafe.Add(ref grad2Ref, (nint)(uint)(h00 | 1));
                Unsafe.Add(ref gRef, 2) = Unsafe.Add(ref grad2Ref, (nint)(uint)h11);
                Unsafe.Add(ref gRef, 3) = Unsafe.Add(ref grad2Ref, (nint)(uint)(h11 | 1));
                Unsafe.Add(ref gRef, 4) = Unsafe.Add(ref grad2Ref, (nint)(uint)h10);
                Unsafe.Add(ref gRef, 5) = Unsafe.Add(ref grad2Ref, (nint)(uint)(h10 | 1));
                Unsafe.Add(ref gRef, 6) = Unsafe.Add(ref grad2Ref, (nint)(uint)h01);
                Unsafe.Add(ref gRef, 7) = Unsafe.Add(ref grad2Ref, (nint)(uint)(h01 | 1));
                Unsafe.Add(ref gRef, 8) = Unsafe.Add(ref grad2Ref, (nint)(uint)h21);
                Unsafe.Add(ref gRef, 9) = Unsafe.Add(ref grad2Ref, (nint)(uint)(h21 | 1));
                Unsafe.Add(ref gRef, 10) = Unsafe.Add(ref grad2Ref, (nint)(uint)hm10);
                Unsafe.Add(ref gRef, 11) = Unsafe.Add(ref grad2Ref, (nint)(uint)(hm10 | 1));
                Unsafe.Add(ref gRef, 12) = Unsafe.Add(ref grad2Ref, (nint)(uint)h12);
                Unsafe.Add(ref gRef, 13) = Unsafe.Add(ref grad2Ref, (nint)(uint)(h12 | 1));
                Unsafe.Add(ref gRef, 14) = Unsafe.Add(ref grad2Ref, (nint)(uint)h0m1);
                Unsafe.Add(ref gRef, 15) = Unsafe.Add(ref grad2Ref, (nint)(uint)(h0m1 | 1));
            }

            {
                Vector256<float> xi = Avx.Subtract(vx, Avx.ConvertToVector256Single(i));
                Vector256<float> yi = Avx.Subtract(vy, Avx.ConvertToVector256Single(j));
                Vector256<float> t = Avx.Multiply(Avx.Add(xi, yi), vG2);
                Vector256<float> x0 = Avx.Subtract(xi, t);
                Vector256<float> y0 = Avx.Subtract(yi, t);

                // Corner 0 (unconditional)
                Vector256<float> a0 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0));
                Vector256<float> a0Sq = Avx.Multiply(a0, a0);
                Vector256<float> dot0 = Avx.Add(Avx.Multiply(x0, Vector256.Create(Unsafe.Add(ref gRef, 0))), Avx.Multiply(y0, Vector256.Create(Unsafe.Add(ref gRef, 1))));
                Vector256<float> acc = Avx.Multiply(Avx.Multiply(a0Sq, a0Sq), dot0);

                // Corner 1 (unconditional)
                Vector256<float> a1 = Avx.Add(Avx.Multiply(vC1, t), Avx.Add(vC2, a0));
                Vector256<float> x1 = Avx.Subtract(x0, vStep1);
                Vector256<float> y1 = Avx.Subtract(y0, vStep1);
                Vector256<float> a1Sq = Avx.Multiply(a1, a1);
                Vector256<float> dot1 = Avx.Add(Avx.Multiply(x1, Vector256.Create(Unsafe.Add(ref gRef, 2))), Avx.Multiply(y1, Vector256.Create(Unsafe.Add(ref gRef, 3))));
                acc = Avx.Add(acc, Avx.Multiply(Avx.Multiply(a1Sq, a1Sq), dot1));

                Vector256<float> xmyi = Avx.Subtract(xi, yi);
                Vector256<float> mT = Avx.CompareGreaterThan(t, vG2);

                // Corner 2
                {
                    Vector256<float> xiPlusXmyi = Avx.Add(xi, xmyi);
                    Vector256<float> mHi = Avx.CompareGreaterThan(xiPlusXmyi, vOne);
                    Vector256<float> mLo = Avx.CompareLessThan(xiPlusXmyi, zero);

                    Vector256<float> x2 = Avx.Add(x0, Avx.BlendVariable(Avx.BlendVariable(vG2M1, vOneMinusG2, mLo), Avx.BlendVariable(vG2, v3G2M2, mHi), mT));
                    Vector256<float> y2 = Avx.Add(y0, Avx.BlendVariable(Avx.BlendVariable(vG2, vNegG2, mLo), Avx.BlendVariable(vG2M1, v3G2M1, mHi), mT));
                    Vector256<float> a2 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x2, x2)), Avx.Multiply(y2, y2));
                    Vector256<float> mA2 = Avx.CompareGreaterThan(a2, zero);
                    if (!Avx.TestZ(mA2, mA2))
                    {
                        Vector256<float> gx2 = Avx.BlendVariable(
                            Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref gRef, 4)), Vector256.Create(Unsafe.Add(ref gRef, 10)), mLo),
                            Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref gRef, 6)), Vector256.Create(Unsafe.Add(ref gRef, 8)), mHi),
                            mT);
                        Vector256<float> gy2 = Avx.BlendVariable(
                            Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref gRef, 5)), Vector256.Create(Unsafe.Add(ref gRef, 11)), mLo),
                            Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref gRef, 7)), Vector256.Create(Unsafe.Add(ref gRef, 9)), mHi),
                            mT);
                        Vector256<float> a2Sq = Avx.Multiply(a2, a2);
                        Vector256<float> contrib = Avx.Multiply(Avx.Multiply(a2Sq, a2Sq), Avx.Add(Avx.Multiply(x2, gx2), Avx.Multiply(y2, gy2)));
                        acc = Avx.BlendVariable(acc, Avx.Add(acc, contrib), mA2);
                    }
                }

                // Corner 3
                {
                    Vector256<float> mHi = Avx.CompareGreaterThan(Avx.Subtract(yi, xmyi), vOne);
                    Vector256<float> mLo = Avx.CompareLessThan(yi, xmyi);

                    Vector256<float> x3 = Avx.Add(x0, Avx.BlendVariable(Avx.BlendVariable(vG2, vNegG2, mLo), Avx.BlendVariable(vG2M1, v3G2M1, mHi), mT));
                    Vector256<float> y3 = Avx.Add(y0, Avx.BlendVariable(Avx.BlendVariable(vG2M1, vNegG2M1, mLo), Avx.BlendVariable(vG2, v3G2M2, mHi), mT));
                    Vector256<float> a3 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x3, x3)), Avx.Multiply(y3, y3));
                    Vector256<float> mA3 = Avx.CompareGreaterThan(a3, zero);
                    if (!Avx.TestZ(mA3, mA3))
                    {
                        Vector256<float> gx3 = Avx.BlendVariable(
                            Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref gRef, 6)), Vector256.Create(Unsafe.Add(ref gRef, 14)), mLo),
                            Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref gRef, 4)), Vector256.Create(Unsafe.Add(ref gRef, 12)), mHi),
                            mT);
                        Vector256<float> gy3 = Avx.BlendVariable(
                            Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref gRef, 7)), Vector256.Create(Unsafe.Add(ref gRef, 15)), mLo),
                            Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref gRef, 5)), Vector256.Create(Unsafe.Add(ref gRef, 13)), mHi),
                            mT);
                        Vector256<float> a3Sq = Avx.Multiply(a3, a3);
                        Vector256<float> contrib = Avx.Multiply(Avx.Multiply(a3Sq, a3Sq), Avx.Add(Avx.Multiply(x3, gx3), Avx.Multiply(y3, gy3)));
                        acc = Avx.BlendVariable(acc, Avx.Add(acc, contrib), mA3);
                    }
                }

                val = Avx.Multiply(acc, vScale);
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
    /// Medium-frequency 2D OpenSimplex2S octave pass for X-straddling vectors (<c>j == j0</c> and
    /// <c>i in {i0, i0+1}</c>, ~80-90% hit rate on Octaves 2-3): replaces 4x 28-inst
    /// <see cref="Hashing.GradCoord2Avx2"/> permutes with scalar hashes and L1D gradient blends.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EvalTile2XStraddle<TAccum>(
        ref float vxRef, ref float vyRef, ref float sumRef, ref float grad2Ref,
        int vecLen, int seed, float amp, float lac, bool advanceCoords)
        where TAccum : struct, IOctaveAccum
    {
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> vG2 = Vector256.Create(G2);
        Vector256<float> vTwoThirds = Vector256.Create(TwoThirds);
        Vector256<float> vC1 = Vector256.Create(C1);
        Vector256<float> vC2 = Vector256.Create(C2);
        Vector256<float> vStep1 = Vector256.Create(OneMinus2G2);
        Vector256<float> vG2M1 = Vector256.Create(G2Minus1);
        Vector256<float> vNegG2 = Vector256.Create(-G2);
        Vector256<float> v3G2M2 = Vector256.Create(ThreeG2Minus2);
        Vector256<float> v3G2M1 = Vector256.Create(ThreeG2Minus1);
        Vector256<float> vOneMinusG2 = Vector256.Create(OneMinusG2);
        Vector256<float> vNegG2M1 = Vector256.Create(-G2Minus1);
        Vector256<float> vOne = Vector256.Create(1f);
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

            Vector256<int> i = FastFloor256(vx);
            Vector256<int> j = FastFloor256(vy);
            int i0 = i.GetElement(0);
            int j0 = j.GetElement(0);
            Vector256<int> di = Avx2.Subtract(i, Vector256.Create(i0));
            Vector256<int> bad = Avx2.Or(Avx2.Xor(j, Vector256.Create(j0)), Avx2.And(di, Vector256.Create(~1)));

            Vector256<float> val;
            if (!Avx.TestZ(bad, bad))
            {
                val = Sample2Avx2OutOfLine(seed, vx, vy);
            }
            else
            {
                Vector256<float> xi = Avx.Subtract(vx, Avx.ConvertToVector256Single(i));
                Vector256<float> yi = Avx.Subtract(vy, Avx.ConvertToVector256Single(j));
                Vector256<float> t = Avx.Multiply(Avx.Add(xi, yi), vG2);
                Vector256<float> x0 = Avx.Subtract(xi, t);
                Vector256<float> y0 = Avx.Subtract(yi, t);
                Vector256<float> mI = Avx2.ShiftLeftLogical(di, 31).AsSingle();

                int ip0 = unchecked(i0 * Hashing.PrimeX);
                int ip1 = unchecked(ip0 + Hashing.PrimeX);
                int ip2 = unchecked(ip1 + Hashing.PrimeX);
                int jp0 = unchecked(j0 * Hashing.PrimeY);
                int jp1 = unchecked(jp0 + Hashing.PrimeY);

                // Corner 0: (i, j0) -> blend (0,0) and (1,0)
                int h00 = Hash2Idx(seed, ip0, jp0);
                int h10 = Hash2Idx(seed, ip1, jp0);
                Vector256<float> gx0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h00)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h10)), mI);
                Vector256<float> gy0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h00 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h10 | 1))), mI);
                Vector256<float> a0 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0));
                Vector256<float> a0Sq = Avx.Multiply(a0, a0);
                Vector256<float> acc = Avx.Multiply(Avx.Multiply(a0Sq, a0Sq), Avx.Add(Avx.Multiply(x0, gx0), Avx.Multiply(y0, gy0)));

                // Corner 1: (i+1, j0+1) -> blend (1,1) and (2,1)
                int h11 = Hash2Idx(seed, ip1, jp1);
                int h21 = Hash2Idx(seed, ip2, jp1);
                Vector256<float> gx1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h11)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h21)), mI);
                Vector256<float> gy1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h11 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h21 | 1))), mI);
                Vector256<float> a1 = Avx.Add(Avx.Multiply(vC1, t), Avx.Add(vC2, a0));
                Vector256<float> x1 = Avx.Subtract(x0, vStep1);
                Vector256<float> y1 = Avx.Subtract(y0, vStep1);
                Vector256<float> a1Sq = Avx.Multiply(a1, a1);
                acc = Avx.Add(acc, Avx.Multiply(Avx.Multiply(a1Sq, a1Sq), Avx.Add(Avx.Multiply(x1, gx1), Avx.Multiply(y1, gy1))));

                Vector256<float> xmyi = Avx.Subtract(xi, yi);
                Vector256<float> mT = Avx.CompareGreaterThan(t, vG2);
                int h20 = Hash2Idx(seed, ip2, jp0);
                int h01 = Hash2Idx(seed, ip0, jp1);

                // Corner 2
                {
                    Vector256<float> xiPlusXmyi = Avx.Add(xi, xmyi);
                    Vector256<float> mHi = Avx.CompareGreaterThan(xiPlusXmyi, vOne);
                    Vector256<float> mLo = Avx.CompareLessThan(xiPlusXmyi, zero);

                    Vector256<float> x2 = Avx.Add(x0, Avx.BlendVariable(Avx.BlendVariable(vG2M1, vOneMinusG2, mLo), Avx.BlendVariable(vG2, v3G2M2, mHi), mT));
                    Vector256<float> y2 = Avx.Add(y0, Avx.BlendVariable(Avx.BlendVariable(vG2, vNegG2, mLo), Avx.BlendVariable(vG2M1, v3G2M1, mHi), mT));
                    Vector256<float> a2 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x2, x2)), Avx.Multiply(y2, y2));
                    Vector256<float> mA2 = Avx.CompareGreaterThan(a2, zero);
                    if (!Avx.TestZ(mA2, mA2))
                    {
                        int hm10 = Hash2Idx(seed, unchecked(ip0 - Hashing.PrimeX), jp0);
                        int h31 = Hash2Idx(seed, unchecked(ip2 + Hashing.PrimeX), jp1);
                        Vector256<float> gxLo0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h10)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h20)), mI);
                        Vector256<float> gxLo1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)hm10)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h00)), mI);
                        Vector256<float> gxHi0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h01)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h11)), mI);
                        Vector256<float> gxHi1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h21)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h31)), mI);
                        Vector256<float> gx2 = Avx.BlendVariable(Avx.BlendVariable(gxLo0, gxLo1, mLo), Avx.BlendVariable(gxHi0, gxHi1, mHi), mT);

                        Vector256<float> gyLo0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h10 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h20 | 1))), mI);
                        Vector256<float> gyLo1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(hm10 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h00 | 1))), mI);
                        Vector256<float> gyHi0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h01 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h11 | 1))), mI);
                        Vector256<float> gyHi1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h21 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h31 | 1))), mI);
                        Vector256<float> gy2 = Avx.BlendVariable(Avx.BlendVariable(gyLo0, gyLo1, mLo), Avx.BlendVariable(gyHi0, gyHi1, mHi), mT);

                        Vector256<float> a2Sq = Avx.Multiply(a2, a2);
                        Vector256<float> contrib = Avx.Multiply(Avx.Multiply(a2Sq, a2Sq), Avx.Add(Avx.Multiply(x2, gx2), Avx.Multiply(y2, gy2)));
                        acc = Avx.BlendVariable(acc, Avx.Add(acc, contrib), mA2);
                    }
                }

                // Corner 3
                {
                    Vector256<float> mHi = Avx.CompareGreaterThan(Avx.Subtract(yi, xmyi), vOne);
                    Vector256<float> mLo = Avx.CompareLessThan(yi, xmyi);

                    Vector256<float> x3 = Avx.Add(x0, Avx.BlendVariable(Avx.BlendVariable(vG2, vNegG2, mLo), Avx.BlendVariable(vG2M1, v3G2M1, mHi), mT));
                    Vector256<float> y3 = Avx.Add(y0, Avx.BlendVariable(Avx.BlendVariable(vG2M1, vNegG2M1, mLo), Avx.BlendVariable(vG2, v3G2M2, mHi), mT));
                    Vector256<float> a3 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x3, x3)), Avx.Multiply(y3, y3));
                    Vector256<float> mA3 = Avx.CompareGreaterThan(a3, zero);
                    if (!Avx.TestZ(mA3, mA3))
                    {
                        int jpm1 = unchecked(jp0 - Hashing.PrimeY);
                        int jp2 = unchecked(jp1 + Hashing.PrimeY);
                        int h0m1 = Hash2Idx(seed, ip0, jpm1);
                        int h1m1 = Hash2Idx(seed, ip1, jpm1);
                        int h12 = Hash2Idx(seed, ip1, jp2);
                        int h22 = Hash2Idx(seed, ip2, jp2);

                        Vector256<float> gxLo0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h01)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h11)), mI);
                        Vector256<float> gxLo1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h0m1)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h1m1)), mI);
                        Vector256<float> gxHi0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h10)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h20)), mI);
                        Vector256<float> gxHi1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h12)), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)h22)), mI);
                        Vector256<float> gx3 = Avx.BlendVariable(Avx.BlendVariable(gxLo0, gxLo1, mLo), Avx.BlendVariable(gxHi0, gxHi1, mHi), mT);

                        Vector256<float> gyLo0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h01 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h11 | 1))), mI);
                        Vector256<float> gyLo1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h0m1 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h1m1 | 1))), mI);
                        Vector256<float> gyHi0 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h10 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h20 | 1))), mI);
                        Vector256<float> gyHi1 = Avx.BlendVariable(Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h12 | 1))), Vector256.Create(Unsafe.Add(ref grad2Ref, (nint)(uint)(h22 | 1))), mI);
                        Vector256<float> gy3 = Avx.BlendVariable(Avx.BlendVariable(gyLo0, gyLo1, mLo), Avx.BlendVariable(gyHi0, gyHi1, mHi), mT);

                        Vector256<float> a3Sq = Avx.Multiply(a3, a3);
                        Vector256<float> contrib = Avx.Multiply(Avx.Multiply(a3Sq, a3Sq), Avx.Add(Avx.Multiply(x3, gx3), Avx.Multiply(y3, gy3)));
                        acc = Avx.BlendVariable(acc, Avx.Add(acc, contrib), mA3);
                    }
                }

                val = Avx.Multiply(acc, vScale);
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

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EvalTile2General<TAccum>(
        ref float vxRef, ref float vyRef, ref float sumRef,
        int vecLen, int seed, float amp, float lac, bool advanceCoords)
        where TAccum : struct, IOctaveAccum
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

            Vector256<float> val = Sample2Avx2(vSeed, vx, vy);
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
        FastNoiseLiteCore core, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, Span<float> destination, int firstRow, int rowCount)
    {
        int width = region.Width;
        int vecEnd = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vF2 = Vector256.Create(F2);
        Vector256<float> stepOffsets = Avx.Multiply(Vector256.Create(step), Vector256.Create(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f));
        bool useCache = MathF.Abs(step * frequency) * (7f * (1f + 2f * F2)) < 0.60f;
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
            int rowStart = row * width;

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

                if (useCache)
                    EvalTile2CachedCell<FirstFBm>(ref vxRef, ref vyRef, ref sumRef, ref grad2Ref, tileLen, seed, 1f, 1f, advanceCoords: false);
                else
                    EvalTile2General<FirstFBm>(ref vxRef, ref vyRef, ref sumRef, tileLen, seed, 1f, 1f, advanceCoords: false);
            }

            for (int column = vecEnd; column < width; column++)
            {
                destination[rowStart + column] = core.GetNoise(originX + (column * step), worldY);
            }
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows2Tiled<TFirst, TAdd>(
        FastNoiseLiteCore core, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, Span<float> destination, int firstRow, int rowCount)
        where TFirst : struct, IOctaveAccum
        where TAdd : struct, IOctaveAccum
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
            int rowStart = row * width;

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
                        if (cellSpan < 0.35f)
                            EvalTile2CachedCell<TFirst>(ref vxRef, ref vyRef, ref sumRef, ref grad2Ref, tileLen, octSeed, amp, lac, advance);
                        else if (xSpan < 0.95f)
                            EvalTile2XStraddle<TFirst>(ref vxRef, ref vyRef, ref sumRef, ref grad2Ref, tileLen, octSeed, amp, lac, advance);
                        else
                            EvalTile2General<TFirst>(ref vxRef, ref vyRef, ref sumRef, tileLen, octSeed, amp, lac, advance);
                    }
                    else
                    {
                        if (cellSpan < 0.35f)
                            EvalTile2CachedCell<TAdd>(ref vxRef, ref vyRef, ref sumRef, ref grad2Ref, tileLen, octSeed, amp, lac, advance);
                        else if (xSpan < 0.95f)
                            EvalTile2XStraddle<TAdd>(ref vxRef, ref vyRef, ref sumRef, ref grad2Ref, tileLen, octSeed, amp, lac, advance);
                        else
                            EvalTile2General<TAdd>(ref vxRef, ref vyRef, ref sumRef, tileLen, octSeed, amp, lac, advance);
                    }

                    octSeed++;
                    octFreq *= lac;
                    amp *= gain;
                }
            }

            for (int column = vecEnd; column < width; column++)
            {
                destination[rowStart + column] = core.GetNoise(originX + (column * step), worldY);
            }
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

    /// <summary>Direct AVX2 3D OpenSimplex2S row fill for unweighted None/FBm/Ridged.</summary>
    public static bool TryRows3(
        FastNoiseLiteCore core, in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, Span<float> destination, int firstRow, int rowCount)
    {
        if (!Avx2.IsSupported
            || Vector<float>.Count != 8
            || region.Width < 8
            || fractal.WeightedStrength != 0f
            || fractal.Type is not (FractalType.None or FractalType.FBm or FractalType.Ridged))
        {
            return false;
        }

        switch (kernel.Transform3D)
        {
            case TransformType3D.DefaultOpenSimplex2:
                Rows3WithTransform<DefaultTransform3D>(core, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount);
                return true;
            case TransformType3D.ImproveXYPlanes:
                Rows3WithTransform<ImproveXYTransform3D>(core, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount);
                return true;
            case TransformType3D.ImproveXZPlanes:
                Rows3WithTransform<ImproveXZTransform3D>(core, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount);
                return true;
            default:
                Rows3WithTransform<IdentityTransform3D>(core, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount);
                return true;
        }
    }

    private static void Rows3WithTransform<TTransform>(
        FastNoiseLiteCore core, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, Span<float> destination, int firstRow, int rowCount)
        where TTransform : struct, IAvxTransform3D
    {
        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            Rows3Core<TTransform, FirstFBm>(core, fractal, seed, frequency, region, 1, destination, firstRow, rowCount);
        }
        else if (fractal.Type == FractalType.FBm)
        {
            Rows3Core<TTransform, AddFBm>(core, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount);
        }
        else
        {
            Rows3Core<TTransform, AddRidged>(core, fractal, seed, frequency, region, octaves, destination, firstRow, rowCount);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows3Core<TTransform, TMode>(
        FastNoiseLiteCore core, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, Span<float> destination, int firstRow, int rowCount)
        where TTransform : struct, IAvxTransform3D
        where TMode : struct, IOctaveAccum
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
        Vector256<float> vBounding = TMode.IsFirst ? Vector256<float>.Zero : Vector256.Create(fractal.Bounding);
        Vector256<float> vLac = TMode.IsFirst ? Vector256<float>.Zero : Vector256.Create(fractal.Lacunarity);
        Vector256<float> vGain = TMode.IsFirst ? Vector256<float>.Zero : Vector256.Create(fractal.Gain);
        float lac = fractal.Lacunarity;
        int last = octaves - 1;
        TTransform transform = default;
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        ref float grad3Ref = ref MemoryMarshal.GetReference(Tables.Gradients3D);

        int z = Math.DivRem(firstRow, height, out int y);
        float worldZ = originZ + (z * step);
        Vector256<float> rowZ = Vector256.Create(worldZ * frequency);
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (y * step);
            Vector256<float> rowY = Vector256.Create(worldY * frequency);
            int rowStart = row * width;

            for (int col = 0; col < vecEnd; col += 8)
            {
                Vector256<float> vx = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                Vector256<float> vy = rowY;
                Vector256<float> vz = rowZ;
                transform.Apply(ref vx, ref vy, ref vz);

                if (TMode.IsFirst)
                {
                    Vector256<float> val = MathF.Abs(step * frequency) <= 0.025f
                        ? Sample3UniformOrGeneral(seed, vx, vy, vz, ref grad3Ref)
                        : Sample3Avx2(Vector256.Create(seed), vx, vy, vz);
                    val.StoreUnsafe(ref dstRef, (nuint)(uint)(rowStart + col));
                }
                else
                {
                    Vector256<float> sum = Vector256<float>.Zero;
                    Vector256<float> amp = vBounding;
                    int octSeed = seed;
                    float octFreq = frequency;

                    for (int octave = 0; ; octave++)
                    {
                        Vector256<float> noise = MathF.Abs(step * octFreq) <= 0.025f
                            ? Sample3UniformOrGeneral(octSeed, vx, vy, vz, ref grad3Ref)
                            : Sample3Avx2(Vector256.Create(octSeed), vx, vy, vz);

                        if (TMode.IsRidged)
                        {
                            Vector256<float> absN = Avx.And(noise, Vector256.Create(0x7FFF_FFFF).AsSingle());
                            noise = Avx.Add(Avx.Multiply(absN, Vector256.Create(-2f)), Vector256.Create(1f));
                        }

                        sum = Avx.Add(sum, Avx.Multiply(noise, amp));
                        if (octave == last) break;

                        octSeed++;
                        octFreq *= lac;
                        vx = Avx.Multiply(vx, vLac);
                        vy = Avx.Multiply(vy, vLac);
                        vz = Avx.Multiply(vz, vLac);
                        amp = Avx.Multiply(amp, vGain);
                    }

                    sum.StoreUnsafe(ref dstRef, (nuint)(uint)(rowStart + col));
                }
            }

            for (int column = vecEnd; column < width; column++)
            {
                destination[rowStart + column] = core.GetNoise(originX + (column * step), worldY, worldZ);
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
}

internal readonly struct OpenSimplex2SPolicy2D : INoiseKernel2D<VectorOps, Vector<float>, Vector<int>>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector<float> Sample(Vector<int> seed, Vector<float> x, Vector<float> y)
    {
        Vector256<float> res = OpenSimplex2SKernel.Sample2Avx2(
            Unsafe.As<Vector<int>, Vector256<int>>(ref seed),
            Unsafe.As<Vector<float>, Vector256<float>>(ref x),
            Unsafe.As<Vector<float>, Vector256<float>>(ref y));
        return Unsafe.As<Vector256<float>, Vector<float>>(ref res);
    }
}

internal readonly struct OpenSimplex2SPolicy3D : INoiseKernel3D<VectorOps, Vector<float>, Vector<int>>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector<float> Sample(Vector<int> seed, Vector<float> x, Vector<float> y, Vector<float> z)
    {
        Vector256<float> res = OpenSimplex2SKernel.Sample3Avx2(
            Unsafe.As<Vector<int>, Vector256<int>>(ref seed),
            Unsafe.As<Vector<float>, Vector256<float>>(ref x),
            Unsafe.As<Vector<float>, Vector256<float>>(ref y),
            Unsafe.As<Vector<float>, Vector256<float>>(ref z));
        return Unsafe.As<Vector256<float>, Vector<float>>(ref res);
    }
}
