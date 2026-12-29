// Compiles the procedural DAG into full-width SIMD expressions with two double vectors per float vector.
// Explicit Float32 nodes stay in float registers; binary64 nodes preserve precision without reducing noise lane count.
using System;
using System.Collections.Generic;
using System.Linq.Expressions;
using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.FastNoise.Internal;

namespace Tedd.FastNoise.Procedural;

internal readonly record struct DoublePair(Vector<double> Low, Vector<double> High)
{
    public static DoublePair operator +(DoublePair a, DoublePair b) => new(a.Low + b.Low, a.High + b.High);
    public static DoublePair operator -(DoublePair a, DoublePair b) => new(a.Low - b.Low, a.High - b.High);
    public static DoublePair operator *(DoublePair a, DoublePair b) => new(a.Low * b.Low, a.High * b.High);
    public static DoublePair operator /(DoublePair a, DoublePair b) => new(a.Low / b.Low, a.High / b.High);
    public static DoublePair operator -(DoublePair a) => new(-a.Low, -a.High);
}

internal static class ProceduralWideRuntime
{
    internal static Type ClrType(ProceduralType type) => type switch
    {
        ProceduralType.Float32 => typeof(Vector<float>), ProceduralType.Float64 => typeof(DoublePair),
        ProceduralType.UInt32 => typeof(Vector<uint>), _ => typeof(Vector<int>),
    };
    private static Expression Call(string name, params Expression[] args) => ProceduralRuntime.Call(typeof(ProceduralWideRuntime), name, args);
    internal static Expression Constant(double value, ProceduralType type) => type switch
    {
        ProceduralType.Float32 => Expression.Constant(new Vector<float>((float)value)),
        ProceduralType.Float64 => Expression.Constant(new DoublePair(new(value), new(value))),
        ProceduralType.Int32 => Expression.Constant(new Vector<int>(ProceduralRuntime.ToInt32(value))),
        ProceduralType.UInt32 => Expression.Constant(new Vector<uint>(ProceduralRuntime.ToUInt32(value))),
        ProceduralType.Bool => Expression.Constant(new Vector<int>(value != 0 ? -1 : 0)),
        _ => throw new ArgumentOutOfRangeException(nameof(type)),
    };
    internal static Expression Read(ParameterExpression inputs, int index, int stride, ProceduralType type)
        => Call("Read" + type, inputs, Expression.Constant(index), Expression.Constant(stride));
    internal static Expression ReadAt(ParameterExpression inputs, ParameterExpression baseOffset, int index, int stride, ProceduralType type)
        => Call("Read" + type + "At", inputs, baseOffset, Expression.Constant(index), Expression.Constant(stride));
    internal static Expression ToOutput(Expression value, ProceduralType type)
        => type == ProceduralType.Bool ? Call(nameof(BoolToDouble), value)
            : type == ProceduralType.Float64 ? value : Call(nameof(ToDouble), value);
    internal static Expression Emit(ProceduralNode node, Func<int, Expression> operand, Func<int, ProceduralType> operandType)
    {
        if (node.Operation == ProceduralOperation.Constant) return Constant(node.Constant, node.Type);
        var a = operand(node.A);
        Expression b() => operand(node.B);
        switch (node.Operation)
        {
            case ProceduralOperation.Add: return Expression.Add(a, b());
            case ProceduralOperation.Subtract: return Expression.Subtract(a, b());
            case ProceduralOperation.Multiply: return Expression.Multiply(a, b());
            case ProceduralOperation.Divide: return Expression.Divide(a, b());
            case ProceduralOperation.Negate: return Expression.Negate(a);
            case ProceduralOperation.Min: return Call(nameof(Min), a, b());
            case ProceduralOperation.Max: return Call(nameof(Max), a, b());
            case ProceduralOperation.Abs: return Call(nameof(Abs), a);
            case ProceduralOperation.Sqrt: return Call(nameof(Sqrt), a);
            case ProceduralOperation.Floor: return Call(nameof(Floor), a);
            case ProceduralOperation.Pow: return Call(nameof(Pow), a, b());
            case ProceduralOperation.LessThan: return Call(nameof(LessThan), a, b());
            case ProceduralOperation.LessThanOrEqual: return Call(nameof(LessThanOrEqual), a, b());
            case ProceduralOperation.GreaterThan: return Call(nameof(LessThan), b(), a);
            case ProceduralOperation.GreaterThanOrEqual: return Call(nameof(LessThanOrEqual), b(), a);
            case ProceduralOperation.Equal: return Call(nameof(Equal), a, b());
            case ProceduralOperation.NotEqual: return Expression.Not(Call(nameof(Equal), a, b()));
            case ProceduralOperation.And:
            case ProceduralOperation.BitAnd: return Expression.And(a, b());
            case ProceduralOperation.Or:
            case ProceduralOperation.BitOr: return Expression.Or(a, b());
            case ProceduralOperation.BitXor: return Expression.ExclusiveOr(a, b());
            case ProceduralOperation.Not: return Expression.Not(a);
            case ProceduralOperation.Select: return Call(nameof(Select), a, b(), operand(node.C));
            case ProceduralOperation.Convert:
                var sourceType = operandType(node.A);
                if (node.Type == ProceduralType.Bool) return Expression.Not(Call(nameof(Equal), a, Constant(0, sourceType)));
                if (sourceType == ProceduralType.Bool) return Call(nameof(Select), a, Constant(1, node.Type), Constant(0, node.Type));
                return Call("To" + node.Type, a);
            case ProceduralOperation.Hash: return Call(nameof(Hash), a);
            case ProceduralOperation.ShiftLeft: return Call(nameof(ShiftLeft), a, b());
            case ProceduralOperation.ShiftRight: return Call(nameof(ShiftRight), a, b());
            case ProceduralOperation.Lookup:
            {
                double[] tableArray = node.Table is double[] arr ? arr : [.. node.Table!];
                var lookup = Call(nameof(LookupArray), Expression.Constant(tableArray, typeof(double[])), a);
                return node.Type == ProceduralType.Float64 ? lookup
                    : node.Type == ProceduralType.Bool ? Expression.Not(Call(nameof(Equal), lookup, Constant(0, ProceduralType.Float64)))
                    : Call("To" + node.Type, lookup);
            }
            case ProceduralOperation.Noise2D:
                return Expression.Call(Expression.Constant(new ProceduralNoise(node.NoiseRequest!.Value)),
                    ProceduralRuntime.Method(typeof(ProceduralNoise), nameof(ProceduralNoise.Sample2Wide), typeof(Vector<float>), typeof(Vector<float>)), a, b());
            case ProceduralOperation.Noise3D:
            {
                NoiseFillRequest3D req = node.NoiseRequest!.Value;
                if (Avx2.IsSupported
                    && Vector<float>.Count == 8
                    && req.NoiseType == NoiseType.OpenSimplex2
                    && req.RotationType3D == RotationType3D.None
                    && req.WeightedStrength == 0f
                    && req.LastOctaveFade == 1f)
                {
                    if (req.FractalType == FractalType.None || (req.FractalType == FractalType.FBm && req.Octaves <= 1 && req.FractalBounding == 1f))
                    {
                        return Expression.Call(
                            typeof(GridFillOpenSimplex2).GetMethod(nameof(GridFillOpenSimplex2.EvalDefaultSingle3), BindingFlags.Static | BindingFlags.NonPublic)!,
                            Expression.Constant(req.Seed), Expression.Constant(req.Frequency), a, b(), operand(node.C));
                    }
                    if (req.FractalType == FractalType.FBm && req.Octaves > 1)
                    {
                        return Expression.Call(
                            typeof(GridFillOpenSimplex2).GetMethod(nameof(GridFillOpenSimplex2.EvalDefaultFBm3), BindingFlags.Static | BindingFlags.NonPublic)!,
                            Expression.Constant(req.Seed), Expression.Constant(req.Frequency),
                            Expression.Constant(req.FractalBounding), Expression.Constant(req.Lacunarity), Expression.Constant(req.Gain),
                            a, b(), operand(node.C), Expression.Constant(req.Octaves));
                    }
                    if (req.FractalType == FractalType.Ridged && req.Octaves > 1)
                    {
                        return Expression.Call(
                            typeof(GridFillOpenSimplex2).GetMethod(nameof(GridFillOpenSimplex2.EvalDefaultRidged3), BindingFlags.Static | BindingFlags.NonPublic)!,
                            Expression.Constant(req.Seed), Expression.Constant(req.Frequency),
                            Expression.Constant(req.FractalBounding), Expression.Constant(req.Lacunarity), Expression.Constant(req.Gain),
                            a, b(), operand(node.C), Expression.Constant(req.Octaves));
                    }
                }

                return Expression.Call(Expression.Constant(new ProceduralNoise(req)),
                    ProceduralRuntime.Method(typeof(ProceduralNoise),
                        req.NoiseType == NoiseType.OpenSimplex2 ? nameof(ProceduralNoise.SampleOpenSimplex3Wide) : nameof(ProceduralNoise.Sample3Wide),
                        typeof(Vector<float>), typeof(Vector<float>), typeof(Vector<float>)), a, b(), operand(node.C));
            }
            default: throw new NotSupportedException($"Unsupported SIMD operation {node.Operation}.");
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static DoublePair ReadFloat64(ReadOnlySpan<double> inputs, int index, int stride)
        => ReadFloat64At(inputs, 0, index, stride);

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static DoublePair ReadFloat64At(ReadOnlySpan<double> inputs, int baseOffset, int index, int stride)
    {
        ref double r = ref Unsafe.Add(ref MemoryMarshal.GetReference(inputs), (nint)(uint)(baseOffset + index));
        if (Vector<float>.Count == 8)
        {
            if (stride == 1)
            {
                return new(Vector256.LoadUnsafe(ref r).AsVector(), Vector256.LoadUnsafe(ref r, 4).AsVector());
            }

            nint s = stride;
            nint s2 = s + s;
            nint s3 = s2 + s;
            Vector256<double> lo = Vector256.Create(r, Unsafe.Add(ref r, s), Unsafe.Add(ref r, s2), Unsafe.Add(ref r, s3));
            ref double r4 = ref Unsafe.Add(ref r, s2 + s2);
            Vector256<double> hi = Vector256.Create(r4, Unsafe.Add(ref r4, s), Unsafe.Add(ref r4, s2), Unsafe.Add(ref r4, s3));
            return new(lo.AsVector(), hi.AsVector());
        }

        Span<double> lanes = stackalloc double[Vector<float>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = Unsafe.Add(ref r, (nint)(uint)(i * stride));
        return new(new(lanes), new(lanes[Vector<double>.Count..]));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Write(Span<double> outputs, int index, int stride, DoublePair value)
        => WriteAt(outputs, 0, index, stride, value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void WriteAt(Span<double> outputs, int baseOffset, int index, int stride, DoublePair value)
    {
        ref double r = ref Unsafe.Add(ref MemoryMarshal.GetReference(outputs), (nint)(uint)(baseOffset + index));
        if (Vector<float>.Count == 8)
        {
            Vector256<double> lo = value.Low.AsVector256();
            Vector256<double> hi = value.High.AsVector256();
            if (stride == 1)
            {
                lo.StoreUnsafe(ref r);
                hi.StoreUnsafe(ref r, 4);
                return;
            }

            nint s = stride;
            nint s2 = s + s;
            nint s3 = s2 + s;
            r = lo.GetElement(0);
            Unsafe.Add(ref r, s) = lo.GetElement(1);
            Unsafe.Add(ref r, s2) = lo.GetElement(2);
            Unsafe.Add(ref r, s3) = lo.GetElement(3);
            ref double r4 = ref Unsafe.Add(ref r, s2 + s2);
            r4 = hi.GetElement(0);
            Unsafe.Add(ref r4, s) = hi.GetElement(1);
            Unsafe.Add(ref r4, s2) = hi.GetElement(2);
            Unsafe.Add(ref r4, s3) = hi.GetElement(3);
            return;
        }

        for (int i = 0; i < Vector<double>.Count; i++)
        {
            Unsafe.Add(ref r, (nint)(uint)(i * stride)) = value.Low[i];
            Unsafe.Add(ref r, (nint)(uint)((i + Vector<double>.Count) * stride)) = value.High[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<float> ToFloat32(DoublePair value) => Vector.Narrow(value.Low, value.High);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<float> ToFloat32(Vector<int> value) => Vector.ConvertToSingle(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<float> ToFloat32(Vector<uint> value) => Vector.ConvertToSingle(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair ToFloat64(Vector<float> value) => ToDouble(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair ToFloat64(Vector<int> value) => ToDouble(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair ToFloat64(Vector<uint> value) => ToDouble(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair ToDouble(Vector<float> value) { Vector.Widen(value, out var low, out var high); return new(low, high); }
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair ToDouble(Vector<int> value) { Vector.Widen(value, out var low, out var high); return new(Vector.ConvertToDouble(low), Vector.ConvertToDouble(high)); }
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair ToDouble(Vector<uint> value) { Vector.Widen(value, out var low, out var high); return new(Vector.ConvertToDouble(low), Vector.ConvertToDouble(high)); }
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair BoolToDouble(Vector<int> value) => ToDouble(value & Vector<int>.One);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> ToInt32(Vector<uint> value) => Vector.AsVectorInt32(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<uint> ToUInt32(Vector<int> value) => Vector.AsVectorUInt32(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> ToInt32(Vector<float> value) => ToInt32(ToDouble(value));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<uint> ToUInt32(Vector<float> value) => ToUInt32(ToDouble(value));

    [SkipLocalsInit]
    public static Vector<int> ToInt32(DoublePair value)
    {
        if (Vector<int>.Count == 8)
        {
            Vector256<double> lo = value.Low.AsVector256();
            Vector256<double> hi = value.High.AsVector256();
            return Vector256.Create(
                ProceduralRuntime.ToInt32(lo.GetElement(0)),
                ProceduralRuntime.ToInt32(lo.GetElement(1)),
                ProceduralRuntime.ToInt32(lo.GetElement(2)),
                ProceduralRuntime.ToInt32(lo.GetElement(3)),
                ProceduralRuntime.ToInt32(hi.GetElement(0)),
                ProceduralRuntime.ToInt32(hi.GetElement(1)),
                ProceduralRuntime.ToInt32(hi.GetElement(2)),
                ProceduralRuntime.ToInt32(hi.GetElement(3))).AsVector();
        }

        Span<int> lanes = stackalloc int[Vector<int>.Count];
        for (int i = 0; i < Vector<double>.Count; i++)
        { lanes[i] = ProceduralRuntime.ToInt32(value.Low[i]); lanes[i + Vector<double>.Count] = ProceduralRuntime.ToInt32(value.High[i]); }
        return new(lanes);
    }

    [SkipLocalsInit]
    public static Vector<uint> ToUInt32(DoublePair value)
    {
        if (Vector<uint>.Count == 8)
        {
            Vector256<double> lo = value.Low.AsVector256();
            Vector256<double> hi = value.High.AsVector256();
            return Vector256.Create(
                ProceduralRuntime.ToUInt32(lo.GetElement(0)),
                ProceduralRuntime.ToUInt32(lo.GetElement(1)),
                ProceduralRuntime.ToUInt32(lo.GetElement(2)),
                ProceduralRuntime.ToUInt32(lo.GetElement(3)),
                ProceduralRuntime.ToUInt32(hi.GetElement(0)),
                ProceduralRuntime.ToUInt32(hi.GetElement(1)),
                ProceduralRuntime.ToUInt32(hi.GetElement(2)),
                ProceduralRuntime.ToUInt32(hi.GetElement(3))).AsVector();
        }

        Span<uint> lanes = stackalloc uint[Vector<uint>.Count];
        for (int i = 0; i < Vector<double>.Count; i++)
        { lanes[i] = ProceduralRuntime.ToUInt32(value.Low[i]); lanes[i + Vector<double>.Count] = ProceduralRuntime.ToUInt32(value.High[i]); }
        return new(lanes);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static DoublePair Select(Vector<int> mask, DoublePair yes, DoublePair no)
    {
        Vector.Widen(mask, out var low, out var high);
        return new(Vector.ConditionalSelect(low, yes.Low, no.Low), Vector.ConditionalSelect(high, yes.High, no.High));
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<float> Select(Vector<int> mask, Vector<float> yes, Vector<float> no) => Vector.ConditionalSelect(mask, yes, no);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> Select(Vector<int> mask, Vector<int> yes, Vector<int> no) => Vector.ConditionalSelect(mask, yes, no);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<uint> Select(Vector<int> mask, Vector<uint> yes, Vector<uint> no) => Vector.ConditionalSelect(Vector.AsVectorUInt32(mask), yes, no);

    // Hardware min/max do not agree uniformly on NaN and signed zero. Explicit selections retain Math/MathF semantics.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Min(Vector<float> a, Vector<float> b)
    {
        var equal = Vector.Equals(a, b);
        var result = Vector.ConditionalSelect(Vector.LessThan(a, b), a, b);
        result = Vector.ConditionalSelect(equal, Vector.BitwiseOr(a, b), result);
        return Vector.ConditionalSelect(Vector.Equals(a, a), result, a);
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Max(Vector<float> a, Vector<float> b)
    {
        var equal = Vector.Equals(a, b);
        var result = Vector.ConditionalSelect(Vector.GreaterThan(a, b), a, b);
        result = Vector.ConditionalSelect(equal, Vector.BitwiseAnd(a, b), result);
        return Vector.ConditionalSelect(Vector.Equals(a, a), result, a);
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<double> MinDouble(Vector<double> a, Vector<double> b)
    {
        var result = Vector.ConditionalSelect(Vector.LessThan(a, b), a, b);
        result = Vector.ConditionalSelect(Vector.Equals(a, b), Vector.BitwiseOr(a, b), result);
        return Vector.ConditionalSelect(Vector.Equals(a, a), result, a);
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<double> MaxDouble(Vector<double> a, Vector<double> b)
    {
        var result = Vector.ConditionalSelect(Vector.GreaterThan(a, b), a, b);
        result = Vector.ConditionalSelect(Vector.Equals(a, b), Vector.BitwiseAnd(a, b), result);
        return Vector.ConditionalSelect(Vector.Equals(a, a), result, a);
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair Min(DoublePair a, DoublePair b) => new(MinDouble(a.Low, b.Low), MinDouble(a.High, b.High));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair Max(DoublePair a, DoublePair b) => new(MaxDouble(a.Low, b.Low), MaxDouble(a.High, b.High));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<float> Abs(Vector<float> value) => Vector.Abs(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair Abs(DoublePair value) => new(Vector.Abs(value.Low), Vector.Abs(value.High));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> Abs(Vector<int> value) => Vector.Abs(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<uint> Abs(Vector<uint> value) => value;
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<float> Sqrt(Vector<float> value) => Vector.SquareRoot(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair Sqrt(DoublePair value) => new(Vector.SquareRoot(value.Low), Vector.SquareRoot(value.High));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<float> Floor(Vector<float> value) => Vector.Floor(value);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static DoublePair Floor(DoublePair value) => new(Vector.Floor(value.Low), Vector.Floor(value.High));
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<uint> Hash(Vector<uint> value)
    {
        value ^= value >> 16; value *= new Vector<uint>(0x7feb352d);
        value ^= value >> 15; value *= new Vector<uint>(0x846ca68b); return value ^ (value >> 16);
    }

    [SkipLocalsInit]
    public static DoublePair Lookup(IReadOnlyList<double> table, Vector<int> index)
    {
        Span<double> lanes = stackalloc double[Vector<int>.Count];
        int last = table.Count - 1;
        for (int i = 0; i < lanes.Length; i++) lanes[i] = table[Math.Clamp(index[i], 0, last)];
        return new(new(lanes), new(lanes[Vector<double>.Count..]));
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static DoublePair LookupArray(double[] table, Vector<int> index)
    {
        ref double tRef = ref MemoryMarshal.GetArrayDataReference(table);
        int last = table.Length - 1;
        if (Vector<int>.Count == 8)
        {
            Vector256<int> idx = Vector256.Max(Vector256<int>.Zero, Vector256.Min(index.AsVector256(), Vector256.Create(last)));
            Vector256<double> lo = Vector256.Create(
                Unsafe.Add(ref tRef, (nint)(uint)idx.GetElement(0)),
                Unsafe.Add(ref tRef, (nint)(uint)idx.GetElement(1)),
                Unsafe.Add(ref tRef, (nint)(uint)idx.GetElement(2)),
                Unsafe.Add(ref tRef, (nint)(uint)idx.GetElement(3)));
            Vector256<double> hi = Vector256.Create(
                Unsafe.Add(ref tRef, (nint)(uint)idx.GetElement(4)),
                Unsafe.Add(ref tRef, (nint)(uint)idx.GetElement(5)),
                Unsafe.Add(ref tRef, (nint)(uint)idx.GetElement(6)),
                Unsafe.Add(ref tRef, (nint)(uint)idx.GetElement(7)));
            return new(lo.AsVector(), hi.AsVector());
        }

        Span<double> lanes = stackalloc double[Vector<int>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = Unsafe.Add(ref tRef, (nint)(uint)Math.Clamp(index[i], 0, last));
        return new(new(lanes), new(lanes[Vector<double>.Count..]));
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> ReadFloat32(ReadOnlySpan<double> inputs, int index, int stride)
        => ReadFloat32At(inputs, 0, index, stride);

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> ReadFloat32At(ReadOnlySpan<double> inputs, int baseOffset, int index, int stride)
    {
        ref double r = ref Unsafe.Add(ref MemoryMarshal.GetReference(inputs), (nint)(uint)(baseOffset + index));
        if (Vector<float>.Count == 8)
        {
            if (stride == 1 && Avx.IsSupported)
            {
                Vector128<float> lo = Avx.ConvertToVector128Single(Vector256.LoadUnsafe(ref r));
                Vector128<float> hi = Avx.ConvertToVector128Single(Vector256.LoadUnsafe(ref r, 4));
                return Vector256.Create(lo, hi).AsVector();
            }

            nint s = stride;
            nint s2 = s + s;
            nint s3 = s2 + s;
            ref double r4 = ref Unsafe.Add(ref r, s2 + s2);
            return Vector256.Create(
                (float)r, (float)Unsafe.Add(ref r, s), (float)Unsafe.Add(ref r, s2), (float)Unsafe.Add(ref r, s3),
                (float)r4, (float)Unsafe.Add(ref r4, s), (float)Unsafe.Add(ref r4, s2), (float)Unsafe.Add(ref r4, s3)).AsVector();
        }

        Span<float> lanes = stackalloc float[Vector<float>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = (float)Unsafe.Add(ref r, (nint)(uint)(i * stride));
        return new(lanes);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ReadInt32(ReadOnlySpan<double> inputs, int index, int stride)
        => ReadInt32At(inputs, 0, index, stride);

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ReadInt32At(ReadOnlySpan<double> inputs, int baseOffset, int index, int stride)
    {
        ref double r = ref Unsafe.Add(ref MemoryMarshal.GetReference(inputs), (nint)(uint)(baseOffset + index));
        if (Vector<int>.Count == 8)
        {
            nint s = stride;
            nint s2 = s + s;
            nint s3 = s2 + s;
            ref double r4 = ref Unsafe.Add(ref r, s2 + s2);
            return Vector256.Create(
                ProceduralRuntime.ToInt32(r), ProceduralRuntime.ToInt32(Unsafe.Add(ref r, s)),
                ProceduralRuntime.ToInt32(Unsafe.Add(ref r, s2)), ProceduralRuntime.ToInt32(Unsafe.Add(ref r, s3)),
                ProceduralRuntime.ToInt32(r4), ProceduralRuntime.ToInt32(Unsafe.Add(ref r4, s)),
                ProceduralRuntime.ToInt32(Unsafe.Add(ref r4, s2)), ProceduralRuntime.ToInt32(Unsafe.Add(ref r4, s3))).AsVector();
        }

        Span<int> lanes = stackalloc int[Vector<int>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = ProceduralRuntime.ToInt32(Unsafe.Add(ref r, (nint)(uint)(i * stride)));
        return new(lanes);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<uint> ReadUInt32(ReadOnlySpan<double> inputs, int index, int stride)
        => ReadUInt32At(inputs, 0, index, stride);

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<uint> ReadUInt32At(ReadOnlySpan<double> inputs, int baseOffset, int index, int stride)
    {
        ref double r = ref Unsafe.Add(ref MemoryMarshal.GetReference(inputs), (nint)(uint)(baseOffset + index));
        if (Vector<uint>.Count == 8)
        {
            nint s = stride;
            nint s2 = s + s;
            nint s3 = s2 + s;
            ref double r4 = ref Unsafe.Add(ref r, s2 + s2);
            return Vector256.Create(
                ProceduralRuntime.ToUInt32(r), ProceduralRuntime.ToUInt32(Unsafe.Add(ref r, s)),
                ProceduralRuntime.ToUInt32(Unsafe.Add(ref r, s2)), ProceduralRuntime.ToUInt32(Unsafe.Add(ref r, s3)),
                ProceduralRuntime.ToUInt32(r4), ProceduralRuntime.ToUInt32(Unsafe.Add(ref r4, s)),
                ProceduralRuntime.ToUInt32(Unsafe.Add(ref r4, s2)), ProceduralRuntime.ToUInt32(Unsafe.Add(ref r4, s3))).AsVector();
        }

        Span<uint> lanes = stackalloc uint[Vector<uint>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = ProceduralRuntime.ToUInt32(Unsafe.Add(ref r, (nint)(uint)(i * stride)));
        return new(lanes);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ReadBool(ReadOnlySpan<double> inputs, int index, int stride)
        => ReadBoolAt(inputs, 0, index, stride);

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ReadBoolAt(ReadOnlySpan<double> inputs, int baseOffset, int index, int stride)
    {
        ref double r = ref Unsafe.Add(ref MemoryMarshal.GetReference(inputs), (nint)(uint)(baseOffset + index));
        if (Vector<int>.Count == 8)
        {
            nint s = stride;
            nint s2 = s + s;
            nint s3 = s2 + s;
            ref double r4 = ref Unsafe.Add(ref r, s2 + s2);
            return Vector256.Create(
                r != 0 ? -1 : 0, Unsafe.Add(ref r, s) != 0 ? -1 : 0,
                Unsafe.Add(ref r, s2) != 0 ? -1 : 0, Unsafe.Add(ref r, s3) != 0 ? -1 : 0,
                r4 != 0 ? -1 : 0, Unsafe.Add(ref r4, s) != 0 ? -1 : 0,
                Unsafe.Add(ref r4, s2) != 0 ? -1 : 0, Unsafe.Add(ref r4, s3) != 0 ? -1 : 0).AsVector();
        }

        Span<int> lanes = stackalloc int[Vector<int>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = Unsafe.Add(ref r, (nint)(uint)(i * stride)) != 0 ? -1 : 0;
        return new(lanes);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> LessThan(Vector<float> a, Vector<float> b) => Vector.LessThan(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> LessThan(Vector<int> a, Vector<int> b) => Vector.LessThan(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> LessThan(Vector<uint> a, Vector<uint> b) => Vector.AsVectorInt32(Vector.LessThan(a, b));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> LessThan(DoublePair a, DoublePair b) => Vector.Narrow(Vector.LessThan(a.Low, b.Low), Vector.LessThan(a.High, b.High));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> LessThanOrEqual(Vector<float> a, Vector<float> b) => Vector.LessThanOrEqual(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> LessThanOrEqual(Vector<int> a, Vector<int> b) => Vector.LessThanOrEqual(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> LessThanOrEqual(Vector<uint> a, Vector<uint> b) => Vector.AsVectorInt32(Vector.LessThanOrEqual(a, b));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> LessThanOrEqual(DoublePair a, DoublePair b) => Vector.Narrow(Vector.LessThanOrEqual(a.Low, b.Low), Vector.LessThanOrEqual(a.High, b.High));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> Equal(Vector<float> a, Vector<float> b) => Vector.Equals(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> Equal(Vector<int> a, Vector<int> b) => Vector.Equals(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> Equal(Vector<uint> a, Vector<uint> b) => Vector.AsVectorInt32(Vector.Equals(a, b));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> Equal(DoublePair a, DoublePair b) => Vector.Narrow(Vector.Equals(a.Low, b.Low), Vector.Equals(a.High, b.High));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> Min(Vector<int> a, Vector<int> b) => Vector.Min(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<uint> Min(Vector<uint> a, Vector<uint> b) => Vector.Min(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<int> Max(Vector<int> a, Vector<int> b) => Vector.Max(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector<uint> Max(Vector<uint> a, Vector<uint> b) => Vector.Max(a, b);

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ShiftLeft(Vector<int> value, Vector<int> count)
    {
        if (Avx2.IsSupported && Vector<int>.Count == 8)
        {
            return Avx2.ShiftLeftLogicalVariable(value.AsVector256(), (count.AsVector256() & Vector256.Create(31)).AsUInt32()).AsVector();
        }
        Span<int> lanes = stackalloc int[Vector<int>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = value[i] << (count[i] & 31);
        return new(lanes);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<uint> ShiftLeft(Vector<uint> value, Vector<int> count)
    {
        if (Avx2.IsSupported && Vector<uint>.Count == 8)
        {
            return Avx2.ShiftLeftLogicalVariable(value.AsVector256(), (count.AsVector256() & Vector256.Create(31)).AsUInt32()).AsVector();
        }
        Span<uint> lanes = stackalloc uint[Vector<uint>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = value[i] << (count[i] & 31);
        return new(lanes);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<int> ShiftRight(Vector<int> value, Vector<int> count)
    {
        if (Avx2.IsSupported && Vector<int>.Count == 8)
        {
            return Avx2.ShiftRightArithmeticVariable(value.AsVector256(), (count.AsVector256() & Vector256.Create(31)).AsUInt32()).AsVector();
        }
        Span<int> lanes = stackalloc int[Vector<int>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = value[i] >> (count[i] & 31);
        return new(lanes);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<uint> ShiftRight(Vector<uint> value, Vector<int> count)
    {
        if (Avx2.IsSupported && Vector<uint>.Count == 8)
        {
            return Avx2.ShiftRightLogicalVariable(value.AsVector256(), (count.AsVector256() & Vector256.Create(31)).AsUInt32()).AsVector();
        }
        Span<uint> lanes = stackalloc uint[Vector<uint>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = value[i] >> (count[i] & 31);
        return new(lanes);
    }

    [SkipLocalsInit]
    public static Vector<float> Pow(Vector<float> value, Vector<float> exponent)
    {
        Span<float> lanes = stackalloc float[Vector<float>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = MathF.Pow(value[i], exponent[i]);
        return new(lanes);
    }

    [SkipLocalsInit]
    public static DoublePair Pow(DoublePair value, DoublePair exponent)
    {
        Span<double> lanes = stackalloc double[Vector<float>.Count];
        for (int i = 0; i < Vector<double>.Count; i++)
        { lanes[i] = Math.Pow(value.Low[i], exponent.Low[i]); lanes[i + Vector<double>.Count] = Math.Pow(value.High[i], exponent.High[i]); }
        return new(new(lanes), new(lanes[Vector<double>.Count..]));
    }
}
