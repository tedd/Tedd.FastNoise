using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Tedd.FastNoise.Internal.Kernels;

/// <summary>
/// AVX2 vectorized OpenSimplex2S (2D and 3D) kernels matching the vendored FastNoiseLite 1.1.1
/// reference bit-for-bit.
/// </summary>
/// <remarks>
/// <para>
/// 2D collapses the nested 4-arm corner selection into branchless coordinate/lattice blends feeding
/// four gather-free <see cref="Hashing.GradCoord2Avx2"/> evaluations.
/// </para>
/// <para>
/// 3D evaluates the two unconditional base corners plus up to 12 optional corners gated by
/// <c>Avx.TestZ</c> (<c>VPTEST</c>) so inactive corners across all 8 lanes are skipped
/// completely, while exact addition order and <c>Avx.BlendVariable</c> preserve bit-for-bit
/// IEEE-754 equality (including signed zero).
/// </para>
/// </remarks>
internal static class OpenSimplex2SKernel
{
    private const float Sqrt3 = 1.7320508075688772935274463415059f;
    private const float G2 = (3f - Sqrt3) / 6f;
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

        // Corner 0 (unconditional)
        Vector256<float> a0 = Avx.Subtract(Avx.Subtract(vTwoThirds, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0));
        Vector256<float> a0Sq = Avx.Multiply(a0, a0);
        Vector256<float> value = Avx.Multiply(Avx.Multiply(a0Sq, a0Sq), Grad2(seed, i, j, x0, y0));

        // Corner 1 (unconditional)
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

        // Corner 2: blend (dx, dy, di, dj) across the 4 mutually exclusive arms.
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

        // Corner 3: blend (dx, dy, di, dj) across the 4 mutually exclusive arms.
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

        Vector256<float> x0 = Avx.Add(xi, Avx.ConvertToVector256Single(xNMask));
        Vector256<float> y0 = Avx.Add(yi, Avx.ConvertToVector256Single(yNMask));
        Vector256<float> z0 = Avx.Add(zi, Avx.ConvertToVector256Single(zNMask));

        Vector256<int> i0 = Avx2.Add(i, Avx2.And(xNMask, px));
        Vector256<int> j0 = Avx2.Add(j, Avx2.And(yNMask, py));
        Vector256<int> k0 = Avx2.Add(k, Avx2.And(zNMask, pz));

        Vector256<float> v075 = Vector256.Create(0.75f);
        Vector256<float> a0 = Avx.Subtract(Avx.Subtract(Avx.Subtract(v075, Avx.Multiply(x0, x0)), Avx.Multiply(y0, y0)), Avx.Multiply(z0, z0));
        Vector256<float> a0Sq = Avx.Multiply(a0, a0);
        Vector256<float> value = Avx.Multiply(Avx.Multiply(a0Sq, a0Sq), Grad3(seed, i0, j0, k0, x0, y0, z0));

        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> x1 = Avx.Subtract(xi, half);
        Vector256<float> y1 = Avx.Subtract(yi, half);
        Vector256<float> z1 = Avx.Subtract(zi, half);
        Vector256<int> i1 = Avx2.Add(i, px);
        Vector256<int> j1 = Avx2.Add(j, py);
        Vector256<int> k1 = Avx2.Add(k, pz);

        Vector256<float> a1 = Avx.Subtract(Avx.Subtract(Avx.Subtract(v075, Avx.Multiply(x1, x1)), Avx.Multiply(y1, y1)), Avx.Multiply(z1, z1));
        Vector256<float> a1Sq = Avx.Multiply(a1, a1);
        value = Avx.Add(value, Avx.Multiply(Avx.Multiply(a1Sq, a1Sq), Grad3(seed2, i1, j1, k1, x1, y1, z1)));

        Vector256<int> oneI = Vector256.Create(1);
        Vector256<int> negTwoI = Vector256.Create(-2);
        Vector256<float> oneF = Vector256.Create(1.0f);
        Vector256<float> zero = Vector256<float>.Zero;

        Vector256<int> xOr1 = Avx2.Or(xNMask, oneI);
        Vector256<int> yOr1 = Avx2.Or(yNMask, oneI);
        Vector256<int> zOr1 = Avx2.Or(zNMask, oneI);
        Vector256<float> xOr1F = Avx.ConvertToVector256Single(xOr1);
        Vector256<float> yOr1F = Avx.ConvertToVector256Single(yOr1);
        Vector256<float> zOr1F = Avx.ConvertToVector256Single(zOr1);

        Vector256<float> xAFlipMask0 = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ShiftLeftLogical(xOr1, 1)), x1);
        Vector256<float> yAFlipMask0 = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ShiftLeftLogical(yOr1, 1)), y1);
        Vector256<float> zAFlipMask0 = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ShiftLeftLogical(zOr1, 1)), z1);
        Vector256<float> xAFlipMask1 = Avx.Subtract(Avx.Multiply(Avx.ConvertToVector256Single(Avx2.Subtract(negTwoI, Avx2.ShiftLeftLogical(xNMask, 2))), x1), oneF);
        Vector256<float> yAFlipMask1 = Avx.Subtract(Avx.Multiply(Avx.ConvertToVector256Single(Avx2.Subtract(negTwoI, Avx2.ShiftLeftLogical(yNMask, 2))), y1), oneF);
        Vector256<float> zAFlipMask1 = Avx.Subtract(Avx.Multiply(Avx.ConvertToVector256Single(Avx2.Subtract(negTwoI, Avx2.ShiftLeftLogical(zNMask, 2))), z1), oneF);

        Vector256<int> iNot0 = Avx2.Add(i, Avx2.AndNot(xNMask, px));
        Vector256<int> jNot0 = Avx2.Add(j, Avx2.AndNot(yNMask, py));
        Vector256<int> kNot0 = Avx2.Add(k, Avx2.AndNot(zNMask, pz));
        Vector256<int> i2Mask = Avx2.Add(i, Avx2.And(xNMask, Vector256.Create(unchecked(Hashing.PrimeX * 2))));
        Vector256<int> j2Mask = Avx2.Add(j, Avx2.And(yNMask, Vector256.Create(unchecked(Hashing.PrimeY << 1))));
        Vector256<int> k2Mask = Avx2.Add(k, Avx2.And(zNMask, Vector256.Create(unchecked(Hashing.PrimeZ << 1))));

        // Group X: corners 2, 3, 4 -> skip5
        Vector256<float> skip5 = zero;
        {
            Vector256<float> a2 = Avx.Add(xAFlipMask0, a0);
            Vector256<float> m2 = Avx.CompareGreaterThan(a2, zero);
            if (!Avx.TestZ(m2, m2))
            {
                Vector256<float> aSq = Avx.Multiply(a2, a2);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed, iNot0, j0, k0, Avx.Subtract(x0, xOr1F), y0, z0));
                value = Avx.BlendVariable(value, Avx.Add(value, contrib), m2);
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
                    value = Avx.BlendVariable(value, Avx.Add(value, contrib), m3);
                }

                Vector256<float> a4 = Avx.Add(xAFlipMask1, a1);
                Vector256<float> m4 = Avx.And(notM2, Avx.CompareGreaterThan(a4, zero));
                if (!Avx.TestZ(m4, m4))
                {
                    Vector256<float> aSq = Avx.Multiply(a4, a4);
                    Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i2Mask, j1, k1, Avx.Add(xOr1F, x1), y1, z1));
                    value = Avx.BlendVariable(value, Avx.Add(value, contrib), m4);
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
                value = Avx.BlendVariable(value, Avx.Add(value, contrib), m6);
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
                    value = Avx.BlendVariable(value, Avx.Add(value, contrib), m7);
                }

                Vector256<float> a8 = Avx.Add(yAFlipMask1, a1);
                Vector256<float> m8 = Avx.And(notM6, Avx.CompareGreaterThan(a8, zero));
                if (!Avx.TestZ(m8, m8))
                {
                    Vector256<float> aSq = Avx.Multiply(a8, a8);
                    Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i1, j2Mask, k1, x1, Avx.Add(yOr1F, y1), z1));
                    value = Avx.BlendVariable(value, Avx.Add(value, contrib), m8);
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
                value = Avx.BlendVariable(value, Avx.Add(value, contrib), mA);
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
                    value = Avx.BlendVariable(value, Avx.Add(value, contrib), mB);
                }

                Vector256<float> aC = Avx.Add(zAFlipMask1, a1);
                Vector256<float> mC = Avx.And(notMA, Avx.CompareGreaterThan(aC, zero));
                if (!Avx.TestZ(mC, mC))
                {
                    Vector256<float> aSq = Avx.Multiply(aC, aC);
                    Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i1, j1, k2Mask, x1, y1, Avx.Add(zOr1F, z1)));
                    value = Avx.BlendVariable(value, Avx.Add(value, contrib), mC);
                    skipD = mC;
                }
            }
        }

        // Corner 5
        {
            Vector256<float> a5 = Avx.Add(Avx.Add(yAFlipMask1, zAFlipMask1), a1);
            Vector256<float> m5 = Avx.AndNot(skip5, Avx.CompareGreaterThan(a5, zero));
            if (!Avx.TestZ(m5, m5))
            {
                Vector256<float> aSq = Avx.Multiply(a5, a5);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i1, j2Mask, k2Mask, x1, Avx.Add(yOr1F, y1), Avx.Add(zOr1F, z1)));
                value = Avx.BlendVariable(value, Avx.Add(value, contrib), m5);
            }
        }

        // Corner 9
        {
            Vector256<float> a9 = Avx.Add(Avx.Add(xAFlipMask1, zAFlipMask1), a1);
            Vector256<float> m9 = Avx.AndNot(skip9, Avx.CompareGreaterThan(a9, zero));
            if (!Avx.TestZ(m9, m9))
            {
                Vector256<float> aSq = Avx.Multiply(a9, a9);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i2Mask, j1, k2Mask, Avx.Add(xOr1F, x1), y1, Avx.Add(zOr1F, z1)));
                value = Avx.BlendVariable(value, Avx.Add(value, contrib), m9);
            }
        }

        // Corner D
        {
            Vector256<float> aD = Avx.Add(Avx.Add(xAFlipMask1, yAFlipMask1), a1);
            Vector256<float> mD = Avx.AndNot(skipD, Avx.CompareGreaterThan(aD, zero));
            if (!Avx.TestZ(mD, mD))
            {
                Vector256<float> aSq = Avx.Multiply(aD, aD);
                Vector256<float> contrib = Avx.Multiply(Avx.Multiply(aSq, aSq), Grad3(seed2, i2Mask, j2Mask, k1, Avx.Add(xOr1F, x1), Avx.Add(yOr1F, y1), z1));
                value = Avx.BlendVariable(value, Avx.Add(value, contrib), mD);
            }
        }

        return Avx.Multiply(value, Vector256.Create(Scale3D));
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
