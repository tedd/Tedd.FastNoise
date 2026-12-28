using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Tedd.FastNoise.Internal;

/// <summary>
/// The lattice hash, the value lookup and the gradient dot products every kernel is built from.
/// </summary>
/// <remarks>
/// <para>
/// Ported from FastNoiseLite 1.1.1 by Jordan Peck (MIT); see THIRD-PARTY-NOTICES.md. The constants,
/// the shift widths and the operation order are reproduced exactly, and the test suite asserts that
/// against a vendored copy of the original -- which is what makes the vectorising rewrites here
/// safe to have made. Changing any of it is allowed; changing it by accident is not.
/// </para>
/// <para>
/// What is not reproduced is the shape: everything here is generic over <see cref="ISimdOps{TF, TI}"/>,
/// so one body serves the scalar and the wide paths.
/// </para>
/// </remarks>
internal static class Hashing
{
    /// <summary>Odd multiplier decorrelating the X lattice axis.</summary>
    public const int PrimeX = 501125321;

    /// <summary>Odd multiplier decorrelating the Y lattice axis.</summary>
    public const int PrimeY = 1136930381;

    /// <summary>Odd multiplier decorrelating the Z lattice axis.</summary>
    public const int PrimeZ = 1720413743;

    /// <summary>Avalanche multiplier applied once the axes are combined.</summary>
    private const int Mixer = 0x27D4EB2D;

    /// <summary>Scales a full-range <see cref="int"/> to [-1, 1).</summary>
    private const float IntToUnit = 1f / 2147483648f;

    /// <summary>Multiplies an integer lattice coordinate by its axis prime.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TI Prime<TOps, TF, TI>(TI coordinate, int prime)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        => TOps.MulI(coordinate, TOps.I(prime));

    /// <summary>Hashes a 2D primed lattice coordinate.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TI Hash2<TOps, TF, TI>(TI seed, TI xPrimed, TI yPrimed)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        => TOps.MulI(TOps.XorI(TOps.XorI(seed, xPrimed), yPrimed), TOps.I(Mixer));

    /// <summary>Hashes a 3D primed lattice coordinate.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TI Hash3<TOps, TF, TI>(TI seed, TI xPrimed, TI yPrimed, TI zPrimed)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        => TOps.MulI(TOps.XorI(TOps.XorI(TOps.XorI(seed, xPrimed), yPrimed), zPrimed), TOps.I(Mixer));

    /// <summary>A pseudo-random value in [-1, 1) for a 2D lattice point.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF ValCoord2<TOps, TF, TI>(TI seed, TI xPrimed, TI yPrimed)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hash = Hash2<TOps, TF, TI>(seed, xPrimed, yPrimed);
        hash = TOps.MulI(hash, hash);
        hash = TOps.XorI(hash, TOps.ShiftLeft(hash, 19));
        return TOps.Mul(TOps.ToFloat(hash), TOps.F(IntToUnit));
    }

    /// <summary>A pseudo-random value in [-1, 1) for a 3D lattice point.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF ValCoord3<TOps, TF, TI>(TI seed, TI xPrimed, TI yPrimed, TI zPrimed)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hash = Hash3<TOps, TF, TI>(seed, xPrimed, yPrimed, zPrimed);
        hash = TOps.MulI(hash, hash);
        hash = TOps.XorI(hash, TOps.ShiftLeft(hash, 19));
        return TOps.Mul(TOps.ToFloat(hash), TOps.F(IntToUnit));
    }

    /// <summary>Dot product of the distance vector with the 2D gradient chosen by the lattice hash.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF GradCoord2<TOps, TF, TI>(TI seed, TI xPrimed, TI yPrimed, TF xd, TF yd)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hash = Hash2<TOps, TF, TI>(seed, xPrimed, yPrimed);
        hash = TOps.XorI(hash, TOps.ShiftRightArithmetic(hash, 15));

        if (Avx2.IsSupported
            && typeof(TF) == typeof(Vector<float>)
            && Vector<float>.Count == Vector256<float>.Count
            && (typeof(TOps) == typeof(VectorOps) || typeof(TOps) == typeof(ProceduralVectorOps)))
        {
            Vector256<int> h = Unsafe.As<TI, Vector256<int>>(ref hash);
            Vector256<float> xdv = Unsafe.As<TF, Vector256<float>>(ref xd);
            Vector256<float> ydv = Unsafe.As<TF, Vector256<float>>(ref yd);
            Vector256<float> res = GradCoord2Avx2(h, xdv, ydv);
            return Unsafe.As<Vector256<float>, TF>(ref res);
        }

        hash = TOps.AndI(hash, TOps.I(127 << 1));

        TF xg = TOps.Gather(Tables.Gradients2D, hash);
        TF yg = TOps.Gather(Tables.Gradients2D, TOps.OrI(hash, TOps.I(1)));

        return TOps.Add(TOps.Mul(xd, xg), TOps.Mul(yd, yg));
    }

    /// <summary>
    /// Gather-free AVX2 2D gradient dot product using the exact 6-magnitude / 24-direction symmetry
    /// of <see cref="Tables.Gradients2D"/> (zero memory traffic, bit-identical for all 128 pairs).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> GradCoord2Avx2(Vector256<int> hash, Vector256<float> xd, Vector256<float> yd)
    {
        // Pair index p = (hash >> 1) & 127 in [0..127].
        Vector256<int> p = Avx2.ShiftRightLogical(hash, 1) & Vector256.Create(127);

        // Exact integer division by 24 for p in [0..127]: div24 = (p * 43) >> 10.
        // For p in [0..119], rem = p % 24 in [0..23]; for p in [120..127], div24 == 5 and q = 3*(p-120)+1.
        Vector256<int> div24 = Avx2.ShiftRightLogical(Avx2.MultiplyLow(p, Vector256.Create(43)), 10);
        Vector256<int> mul24 = Avx2.Add(Avx2.ShiftLeftLogical(div24, 4), Avx2.ShiftLeftLogical(div24, 3));
        Vector256<int> rem = Avx2.Subtract(p, mul24);
        Vector256<int> isTail = Avx2.CompareEqual(div24, Vector256.Create(5));
        Vector256<int> q = Avx2.Add(rem, Avx2.And(isTail, Avx2.Add(Avx2.Add(rem, rem), Vector256.Create(1))));

        // Packed 24-entry table: byte0=q(0..7), byte1=q(8..15), byte2=q(16..23).
        // Each byte = (signY << 4) | (signX << 3) | magIdx (0..5).
        Vector256<uint> lut24 = Vector256.Create(
            0x001C1300u, 0x001D1201u, 0x000D1102u, 0x000C1003u,
            0x000B1804u, 0x000A1905u, 0x00091A15u, 0x00081B14u);
        Vector256<uint> selected = Avx2.PermuteVar8x32(lut24.AsInt32(), q).AsUInt32();
        Vector256<int> entry = Avx2.ShiftRightLogicalVariable(selected, (q & Vector256.Create(24)).AsUInt32()).AsInt32();

        Vector256<float> magsX = Vector256.Create(
            0.130526192220052f, 0.38268343236509f, 0.608761429008721f,
            0.793353340291235f, 0.923879532511287f, 0.99144486137381f, 0f, 0f);
        Vector256<float> magsY = Vector256.Create(
            0.99144486137381f, 0.923879532511287f, 0.793353340291235f,
            0.608761429008721f, 0.38268343236509f, 0.130526192220052f, 0f, 0f);

        Vector256<int> signMask = Vector256.Create(unchecked((int)0x8000_0000));
        Vector256<float> xg = Avx.Xor(
            Avx2.PermuteVar8x32(magsX, entry),
            (Avx2.ShiftLeftLogical(entry, 28) & signMask).AsSingle());
        Vector256<float> yg = Avx.Xor(
            Avx2.PermuteVar8x32(magsY, entry),
            (Avx2.ShiftLeftLogical(entry, 27) & signMask).AsSingle());

        return Avx.Add(Avx.Multiply(xd, xg), Avx.Multiply(yd, yg));
    }

    /// <summary>Dot product of the distance vector with the 3D gradient chosen by the lattice hash.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TF GradCoord3<TOps, TF, TI>(TI seed, TI xPrimed, TI yPrimed, TI zPrimed, TF xd, TF yd, TF zd)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hash = Hash3<TOps, TF, TI>(seed, xPrimed, yPrimed, zPrimed);
        hash = TOps.XorI(hash, TOps.ShiftRightArithmetic(hash, 15));

        if (Avx2.IsSupported
            && typeof(TF) == typeof(Vector<float>)
            && Vector<float>.Count == Vector256<float>.Count
            && (typeof(TOps) == typeof(VectorOps) || typeof(TOps) == typeof(ProceduralVectorOps)))
        {
            Vector256<int> h = Unsafe.As<TI, Vector256<int>>(ref hash);
            Vector256<float> xdv = Unsafe.As<TF, Vector256<float>>(ref xd);
            Vector256<float> ydv = Unsafe.As<TF, Vector256<float>>(ref yd);
            Vector256<float> zdv = Unsafe.As<TF, Vector256<float>>(ref zd);
            Vector256<float> res = GradCoord3Avx2(h, xdv, ydv, zdv);
            return Unsafe.As<Vector256<float>, TF>(ref res);
        }

        hash = TOps.AndI(hash, TOps.I(63 << 2));

        TI code = TOps.GatherI(Tables.GradientCodes3D, TOps.ShiftRightLogical(hash, 2));
        TI zeroAxis = TOps.AndI(code, TOps.I(3));
        TF zero = TOps.F(0f);

        TF xTerm = TOps.SelectF(
            TOps.EqualI(zeroAxis, TOps.I(0)), zero, TOps.FlipSign(xd, TOps.ShiftLeft(code, 29)));
        TF yTerm = TOps.SelectF(
            TOps.EqualI(zeroAxis, TOps.I(1)), zero, TOps.FlipSign(yd, TOps.ShiftLeft(code, 28)));
        TF zTerm = TOps.SelectF(
            TOps.EqualI(zeroAxis, TOps.I(2)), zero, TOps.FlipSign(zd, TOps.ShiftLeft(code, 27)));

        return TOps.Add(TOps.Add(xTerm, yTerm), zTerm);
    }

    /// <summary>
    /// Gather-free AVX2 3D gradient dot product: decodes all 64 3D gradients directly from one
    /// 256-bit register into two selected signed terms <c>(u + v) + +0.0f</c> (bit-identical to
    /// <c>(xTerm + yTerm) + zTerm</c> across all IEEE-754 float32 values including -0, Inf, qNaN, sNaN).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> GradCoord3Avx2(
        Vector256<int> hash, Vector256<float> xd, Vector256<float> yd, Vector256<float> zd)
    {
        Vector256<int> idx = Avx2.ShiftRightLogical(hash, 2);

        // 4-bit direct control nibble per entry [bit3=useYForV, bit2=useXForU, bit1=signV, bit0=signU].
        // Word r stores entries r, r+8, ..., r+56 (final four indices 60..63 map to ids 8,1,9,3 -> 0xC,0x1,0xD,0x3).
        Vector256<uint> words = Vector256.Create(
            0xC04C04C0u, 0xD15D15D1u, 0xE26E26E2u, 0xF37F37F3u,
            0xC4C04C04u, 0x15D15D15u, 0xD6E26E26u, 0x37F37F37u);
        Vector256<uint> selected = Avx2.PermuteVar8x32(words.AsInt32(), idx).AsUInt32();
        Vector256<uint> shift = (Avx2.ShiftRightLogical(idx, 1) & Vector256.Create(28)).AsUInt32();
        Vector256<int> code = Avx2.ShiftRightLogicalVariable(selected, shift).AsInt32();

        Vector256<float> u = Avx.BlendVariable(yd, xd, Avx2.ShiftLeftLogical(code, 29).AsSingle());
        Vector256<float> v = Avx.BlendVariable(zd, yd, Avx2.ShiftLeftLogical(code, 28).AsSingle());
        u = Avx.Xor(u, Avx2.ShiftLeftLogical(code, 31).AsSingle());
        v = Avx.Xor(v, (Avx2.ShiftLeftLogical(code, 30) & Vector256.Create(unchecked((int)0x8000_0000))).AsSingle());

        return Avx.Add(Avx.Add(u, v), Vector256<float>.Zero);
    }

    /// <summary>The 2D feature-point offset for a cellular lattice cell.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void GradCoordOut2<TOps, TF, TI>(TI seed, TI xPrimed, TI yPrimed, out TF xo, out TF yo)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hash = TOps.AndI(Hash2<TOps, TF, TI>(seed, xPrimed, yPrimed), TOps.I(255 << 1));
        xo = TOps.Gather(Tables.RandVecs2D, hash);
        yo = TOps.Gather(Tables.RandVecs2D, TOps.OrI(hash, TOps.I(1)));
    }

    /// <summary>The 3D feature-point offset for a cellular lattice cell.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void GradCoordOut3<TOps, TF, TI>(TI seed, TI xPrimed, TI yPrimed, TI zPrimed, out TF xo, out TF yo, out TF zo)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hash = TOps.AndI(Hash3<TOps, TF, TI>(seed, xPrimed, yPrimed, zPrimed), TOps.I(255 << 2));
        xo = TOps.Gather(Tables.RandVecs3D, hash);
        yo = TOps.Gather(Tables.RandVecs3D, TOps.OrI(hash, TOps.I(1)));
        zo = TOps.Gather(Tables.RandVecs3D, TOps.OrI(hash, TOps.I(2)));
    }

    /// <summary>
    /// The 2D gradient dot product and a feature-point direction from a single hash, for domain warping.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void GradCoordDual2<TOps, TF, TI>(TI seed, TI xPrimed, TI yPrimed, TF xd, TF yd, out TF xo, out TF yo)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hash = Hash2<TOps, TF, TI>(seed, xPrimed, yPrimed);
        TI index1 = TOps.AndI(hash, TOps.I(127 << 1));
        TI index2 = TOps.AndI(TOps.ShiftRightArithmetic(hash, 7), TOps.I(255 << 1));

        TF xg = TOps.Gather(Tables.Gradients2D, index1);
        TF yg = TOps.Gather(Tables.Gradients2D, TOps.OrI(index1, TOps.I(1)));
        TF value = TOps.Add(TOps.Mul(xd, xg), TOps.Mul(yd, yg));

        TF xgo = TOps.Gather(Tables.RandVecs2D, index2);
        TF ygo = TOps.Gather(Tables.RandVecs2D, TOps.OrI(index2, TOps.I(1)));

        xo = TOps.Mul(value, xgo);
        yo = TOps.Mul(value, ygo);
    }

    /// <summary>
    /// The 3D gradient dot product and a feature-point direction from a single hash, for domain warping.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void GradCoordDual3<TOps, TF, TI>(
        TI seed, TI xPrimed, TI yPrimed, TI zPrimed, TF xd, TF yd, TF zd, out TF xo, out TF yo, out TF zo)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TI hash = Hash3<TOps, TF, TI>(seed, xPrimed, yPrimed, zPrimed);
        TI index1 = TOps.AndI(hash, TOps.I(63 << 2));
        TI index2 = TOps.AndI(TOps.ShiftRightArithmetic(hash, 6), TOps.I(255 << 2));

        TF xg = TOps.Gather(Tables.Gradients3D, index1);
        TF yg = TOps.Gather(Tables.Gradients3D, TOps.OrI(index1, TOps.I(1)));
        TF zg = TOps.Gather(Tables.Gradients3D, TOps.OrI(index1, TOps.I(2)));
        TF value = TOps.Add(TOps.Add(TOps.Mul(xd, xg), TOps.Mul(yd, yg)), TOps.Mul(zd, zg));

        TF xgo = TOps.Gather(Tables.RandVecs3D, index2);
        TF ygo = TOps.Gather(Tables.RandVecs3D, TOps.OrI(index2, TOps.I(1)));
        TF zgo = TOps.Gather(Tables.RandVecs3D, TOps.OrI(index2, TOps.I(2)));

        xo = TOps.Mul(value, xgo);
        yo = TOps.Mul(value, ygo);
        zo = TOps.Mul(value, zgo);
    }
}
