using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Tedd.FastNoise2.Internal;

/// <summary>
/// FMA-first SIMD operation contract for <c>Tedd.FastNoise2</c>, instantiated over scalar <see cref="float"/>
/// and hardware-width <see cref="Vector{T}"/> (AVX-512, AVX2+FMA, SSE, ARM64 NEON).
/// </summary>
internal interface ISimdOps2<TF, TI>
    where TF : struct
    where TI : struct
{
    static abstract int Count { get; }
    static abstract TF F(float value);
    static abstract TI I(int value);
    static abstract TF Ramp(float start, float step);

    static abstract TF Add(TF a, TF b);
    static abstract TF Sub(TF a, TF b);
    static abstract TF Mul(TF a, TF b);
    static abstract TF Div(TF a, TF b);
    /// <summary><c>a * b + c</c> using hardware FMA where available.</summary>
    static abstract TF Fma(TF a, TF b, TF c);
    /// <summary><c>c - a * b</c> (<c>(-a) * b + c</c>) using hardware FNMA where available.</summary>
    static abstract TF Fnma(TF a, TF b, TF c);
    static abstract TF Neg(TF a);
    static abstract TF Abs(TF a);
    static abstract TF Min(TF a, TF b);
    static abstract TF Max(TF a, TF b);
    static abstract TF Sqrt(TF a);
    static abstract TF Floor(TF a);

    static abstract TI ToInt(TF a);
    static abstract TF ToFloat(TI a);
    static abstract TI AsInt(TF a);
    static abstract TF AsFloat(TI a);

    static abstract TI AddI(TI a, TI b);
    static abstract TI SubI(TI a, TI b);
    static abstract TI MulI(TI a, TI b);
    static abstract TI AndI(TI a, TI b);
    static abstract TI OrI(TI a, TI b);
    static abstract TI XorI(TI a, TI b);
    static abstract TI ShiftLeft(TI a, int count);
    static abstract TI ShiftRightArithmetic(TI a, int count);
    static abstract TI ShiftRightLogical(TI a, int count);

    static abstract TI GreaterThanOrEqualF(TF a, TF b);
    static abstract TI GreaterThanF(TF a, TF b);
    static abstract TI LessThanF(TF a, TF b);
    static abstract TF SelectF(TI mask, TF ifTrue, TF ifFalse);
    static abstract TI SelectI(TI mask, TI ifTrue, TI ifFalse);
    static abstract TF AndF(TI mask, TF value);
    static abstract TF FlipSign(TF value, TI signBitInMsb);

    static abstract void Store(TF value, Span<float> destination, int index);
}

internal readonly struct ScalarOps2 : ISimdOps2<float, int>
{
    public static int Count => 1;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float F(float value) => value;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int I(int value) => value;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Ramp(float start, float step) => start;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Add(float a, float b) => a + b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sub(float a, float b) => a - b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Mul(float a, float b) => a * b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Div(float a, float b) => a / b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Fma(float a, float b, float c) => MathF.FusedMultiplyAdd(a, b, c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Fnma(float a, float b, float c) => MathF.FusedMultiplyAdd(-a, b, c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Neg(float a) => -a;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Abs(float a) => MathF.Abs(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Min(float a, float b) => a < b ? a : b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Max(float a, float b) => a > b ? a : b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sqrt(float a) => MathF.Sqrt(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Floor(float a) => MathF.Floor(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ToInt(float a) => (int)a;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ToFloat(int a) => a;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int AsInt(float a) => BitConverter.SingleToInt32Bits(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float AsFloat(int a) => BitConverter.Int32BitsToSingle(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int AddI(int a, int b) => unchecked(a + b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SubI(int a, int b) => unchecked(a - b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int MulI(int a, int b) => unchecked(a * b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int AndI(int a, int b) => a & b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int OrI(int a, int b) => a | b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int XorI(int a, int b) => a ^ b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ShiftLeft(int a, int count) => a << count;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ShiftRightArithmetic(int a, int count) => a >> count;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ShiftRightLogical(int a, int count) => (int)((uint)a >> count);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int GreaterThanOrEqualF(float a, float b) => a >= b ? -1 : 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int GreaterThanF(float a, float b) => a > b ? -1 : 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int LessThanF(float a, float b) => a < b ? -1 : 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float SelectF(int mask, float ifTrue, float ifFalse) => mask != 0 ? ifTrue : ifFalse;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SelectI(int mask, int ifTrue, int ifFalse) => mask != 0 ? ifTrue : ifFalse;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float AndF(int mask, float value) => mask != 0 ? value : 0f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float FlipSign(float value, int signBitInMsb) =>
        BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(value) ^ (signBitInMsb & unchecked((int)0x8000_0000)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(float value, Span<float> destination, int index) => destination[index] = value;
}

internal readonly struct VectorOps2 : ISimdOps2<Vector<float>, Vector<int>>
{
    public static int Count
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Vector<float>.Count;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> F(float value) => new(value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> I(int value) => new(value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Ramp(float start, float step) =>
        Vector.FusedMultiplyAdd(Vector.ConvertToSingle(Vector<int>.Indices), new Vector<float>(step), new Vector<float>(start));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Add(Vector<float> a, Vector<float> b) => a + b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Sub(Vector<float> a, Vector<float> b) => a - b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Mul(Vector<float> a, Vector<float> b) => a * b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Div(Vector<float> a, Vector<float> b) => a / b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Fma(Vector<float> a, Vector<float> b, Vector<float> c) =>
        Vector.FusedMultiplyAdd(a, b, c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Fnma(Vector<float> a, Vector<float> b, Vector<float> c)
    {
        if (System.Runtime.Intrinsics.X86.Fma.IsSupported && Vector<float>.Count == Vector256<float>.Count)
        {
            Vector256<float> res = System.Runtime.Intrinsics.X86.Fma.MultiplyAddNegated(
                Unsafe.As<Vector<float>, Vector256<float>>(ref a),
                Unsafe.As<Vector<float>, Vector256<float>>(ref b),
                Unsafe.As<Vector<float>, Vector256<float>>(ref c));
            return Unsafe.As<Vector256<float>, Vector<float>>(ref res);
        }
        return Vector.FusedMultiplyAdd(-a, b, c);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Neg(Vector<float> a) => -a;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Abs(Vector<float> a) => Vector.Abs(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Min(Vector<float> a, Vector<float> b) => Vector.Min(a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Max(Vector<float> a, Vector<float> b) => Vector.Max(a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Sqrt(Vector<float> a) => Vector.SquareRoot(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Floor(Vector<float> a) => Vector.Floor(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ToInt(Vector<float> a)
    {
        if (Avx.IsSupported && Vector<float>.Count == Vector256<float>.Count)
        {
            Vector256<int> res = Avx.ConvertToVector256Int32WithTruncation(Unsafe.As<Vector<float>, Vector256<float>>(ref a));
            return Unsafe.As<Vector256<int>, Vector<int>>(ref res);
        }
        if (Sse2.IsSupported && Vector<float>.Count == Vector128<float>.Count)
        {
            Vector128<int> res = Sse2.ConvertToVector128Int32WithTruncation(Unsafe.As<Vector<float>, Vector128<float>>(ref a));
            return Unsafe.As<Vector128<int>, Vector<int>>(ref res);
        }
        return Vector.ConvertToInt32(a);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> ToFloat(Vector<int> a) => Vector.ConvertToSingle(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> AsInt(Vector<float> a) => Vector.AsVectorInt32(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> AsFloat(Vector<int> a) => Vector.AsVectorSingle(a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> AddI(Vector<int> a, Vector<int> b) => a + b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> SubI(Vector<int> a, Vector<int> b) => a - b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> MulI(Vector<int> a, Vector<int> b) => a * b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> AndI(Vector<int> a, Vector<int> b) => a & b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> OrI(Vector<int> a, Vector<int> b) => a | b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> XorI(Vector<int> a, Vector<int> b) => a ^ b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ShiftLeft(Vector<int> a, int count) => Vector.ShiftLeft(a, count);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ShiftRightArithmetic(Vector<int> a, int count) => Vector.ShiftRightArithmetic(a, count);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ShiftRightLogical(Vector<int> a, int count) => Vector.ShiftRightLogical(a, count);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> GreaterThanOrEqualF(Vector<float> a, Vector<float> b) =>
        Vector.AsVectorInt32(Vector.GreaterThanOrEqual(a, b));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> GreaterThanF(Vector<float> a, Vector<float> b) =>
        Vector.AsVectorInt32(Vector.GreaterThan(a, b));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> LessThanF(Vector<float> a, Vector<float> b) =>
        Vector.AsVectorInt32(Vector.LessThan(a, b));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> SelectF(Vector<int> mask, Vector<float> ifTrue, Vector<float> ifFalse)
    {
        if (Avx.IsSupported && Vector<float>.Count == Vector256<float>.Count)
        {
            Vector256<float> res = Avx.BlendVariable(
                Unsafe.As<Vector<float>, Vector256<float>>(ref ifFalse),
                Unsafe.As<Vector<float>, Vector256<float>>(ref ifTrue),
                Unsafe.As<Vector<int>, Vector256<float>>(ref mask));
            return Unsafe.As<Vector256<float>, Vector<float>>(ref res);
        }
        return Vector.ConditionalSelect(Vector.AsVectorSingle(mask), ifTrue, ifFalse);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> SelectI(Vector<int> mask, Vector<int> ifTrue, Vector<int> ifFalse)
    {
        if (Avx.IsSupported && Vector<int>.Count == Vector256<int>.Count)
        {
            Vector256<int> res = Avx.BlendVariable(
                Unsafe.As<Vector<int>, Vector256<float>>(ref ifFalse),
                Unsafe.As<Vector<int>, Vector256<float>>(ref ifTrue),
                Unsafe.As<Vector<int>, Vector256<float>>(ref mask)).AsInt32();
            return Unsafe.As<Vector256<int>, Vector<int>>(ref res);
        }
        return Vector.ConditionalSelect(mask, ifTrue, ifFalse);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> AndF(Vector<int> mask, Vector<float> value) =>
        Vector.BitwiseAnd(Vector.AsVectorSingle(mask), value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> FlipSign(Vector<float> value, Vector<int> signBitInMsb) =>
        Vector.AsVectorSingle(Vector.AsVectorInt32(value) ^ (signBitInMsb & new Vector<int>(unchecked((int)0x8000_0000))));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(Vector<float> value, Span<float> destination, int index) =>
        Unsafe.WriteUnaligned(
            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref MemoryMarshal.GetReference(destination), (nint)(uint)index)),
            value);
}
