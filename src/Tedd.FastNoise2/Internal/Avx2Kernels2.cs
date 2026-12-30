using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Tedd.FastNoise2.Internal;

/// <summary>
/// Direct <see cref="Vector256{T}"/> AVX2 + FMA kernels with zero <see cref="System.Numerics.Vector{T}"/> stack-ABI copies
/// and zero generic interface dispatch in hot inner loops.
/// </summary>
internal static unsafe class Avx2Kernels2
{
    public static bool IsSupported
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Avx2.IsSupported && Fma.IsSupported;
    }

    private const int PrimeX = FastKernels2.PrimeX;
    private const int PrimeY = FastKernels2.PrimeY;
    private const int PrimeZ = FastKernels2.PrimeZ;
    private const int Mixer1 = FastKernels2.Mixer1;
    private const int Mixer2 = FastKernels2.Mixer2;
    private const float IntToUnit = 1f / 2147483648f;
    private const float GradScale2D = 1.41421356f;
    private const float GradScale3D = 1.15470054f;
    private const float G2 = 0.2113248654051871f;
    private const float SimplexScale2D = 70.148058f;
    private const float G3 = 1f / 6f;
    private const float SimplexScale3D = 27.32f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Ramp(float start, float step) =>
        Fma.MultiplyAdd(Vector256.Create(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f), Vector256.Create(step), Vector256.Create(start));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Lerp(Vector256<float> a, Vector256<float> b, Vector256<float> t) =>
        Fma.MultiplyAdd(t, Avx.Subtract(b, a), a);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> SmoothHermite(Vector256<float> t) =>
        Avx.Multiply(Avx.Multiply(t, t), Fma.MultiplyAddNegated(t, Vector256.Create(2f), Vector256.Create(3f)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> SmoothQuintic(Vector256<float> t)
    {
        Vector256<float> t2 = Avx.Multiply(t, t);
        Vector256<float> poly = Fma.MultiplyAdd(t, Fma.MultiplyAdd(t, Vector256.Create(6f), Vector256.Create(-15f)), Vector256.Create(10f));
        return Avx.Multiply(Avx.Multiply(t2, t), poly);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Hash2(Vector256<int> seed, Vector256<int> xp, Vector256<int> yp)
    {
        Vector256<int> h = Avx2.MultiplyLow(Avx2.Xor(Avx2.Xor(seed, xp), yp), Vector256.Create(Mixer1));
        h = Avx2.Xor(h, Avx2.ShiftRightLogical(h, 15));
        h = Avx2.MultiplyLow(h, Vector256.Create(Mixer2));
        return Avx2.Xor(h, Avx2.ShiftRightLogical(h, 13));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Hash3(Vector256<int> seed, Vector256<int> xp, Vector256<int> yp, Vector256<int> zp)
    {
        Vector256<int> h = Avx2.MultiplyLow(Avx2.Xor(Avx2.Xor(Avx2.Xor(seed, xp), yp), zp), Vector256.Create(Mixer1));
        h = Avx2.Xor(h, Avx2.ShiftRightLogical(h, 15));
        h = Avx2.MultiplyLow(h, Vector256.Create(Mixer2));
        return Avx2.Xor(h, Avx2.ShiftRightLogical(h, 13));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> FlipSign(Vector256<float> val, Vector256<int> signMsb)
    {
        Vector256<float> signMask = Vector256.Create(-0.0f);
        return Avx.Xor(val, Avx.And(signMsb.AsSingle(), signMask));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> GradDot2(Vector256<int> seed, Vector256<int> xp, Vector256<int> yp, Vector256<float> xd, Vector256<float> yd)
    {
        Vector256<int> h = Hash2(seed, xp, yp);
        return Avx.Add(FlipSign(xd, h), FlipSign(yd, Avx2.ShiftLeftLogical(h, 1)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> GradDot3(
        Vector256<int> seed, Vector256<int> xp, Vector256<int> yp, Vector256<int> zp,
        Vector256<float> xd, Vector256<float> yd, Vector256<float> zd)
    {
        Vector256<int> h = Hash3(seed, xp, yp, zp);
        return Avx.Add(
            Avx.Add(FlipSign(xd, h), FlipSign(yd, Avx2.ShiftLeftLogical(h, 1))),
            FlipSign(zd, Avx2.ShiftLeftLogical(h, 2)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Shape(Vector256<float> n, FractalType2 ft, bool zeroMeanSub)
    {
        if (ft == FractalType2.Ridged)
        {
            Vector256<float> absN = Avx.AndNot(Vector256.Create(-0.0f), n);
            float c = zeroMeanSub ? (1f - FastKernels2.RidgedZeroMeanBias) : 1f;
            return Fma.MultiplyAddNegated(absN, Vector256.Create(2f), Vector256.Create(c));
        }
        if (ft == FractalType2.Billow)
        {
            Vector256<float> absN = Avx.AndNot(Vector256.Create(-0.0f), n);
            float c = zeroMeanSub ? (-1f + FastKernels2.RidgedZeroMeanBias) : -1f;
            return Fma.MultiplyAdd(absN, Vector256.Create(2f), Vector256.Create(c));
        }
        return n;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> SampleGradient2(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy,
        Vector256<float> ux, Vector256<float> uy, bool useHermite)
    {
        Vector256<float> fx = Avx.Floor(ux);
        Vector256<float> fy = Avx.Floor(uy);
        Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
        Vector256<int> iy = Avx.ConvertToVector256Int32WithTruncation(fy);

        Vector256<float> xd0 = Avx.Subtract(ux, fx);
        Vector256<float> yd0 = Avx.Subtract(uy, fy);
        Vector256<float> one = Vector256.Create(1f);
        Vector256<float> xd1 = Avx.Subtract(xd0, one);
        Vector256<float> yd1 = Avx.Subtract(yd0, one);

        Vector256<float> sx = useHermite ? SmoothHermite(xd0) : SmoothQuintic(xd0);
        Vector256<float> sy = useHermite ? SmoothHermite(yd0) : SmoothQuintic(yd0);

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> x0 = Avx2.Add(bpx, Avx2.MultiplyLow(ix, px));
        Vector256<int> y0 = Avx2.Add(bpy, Avx2.MultiplyLow(iy, py));
        Vector256<int> x1 = Avx2.Add(x0, px);
        Vector256<int> y1 = Avx2.Add(y0, py);

        Vector256<float> xf0 = Lerp(GradDot2(seed, x0, y0, xd0, yd0), GradDot2(seed, x1, y0, xd1, yd0), sx);
        Vector256<float> xf1 = Lerp(GradDot2(seed, x0, y1, xd0, yd1), GradDot2(seed, x1, y1, xd1, yd1), sx);
        return Avx.Multiply(Lerp(xf0, xf1, sy), Vector256.Create(GradScale2D));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> SampleValue2(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy,
        Vector256<float> ux, Vector256<float> uy)
    {
        Vector256<float> fx = Avx.Floor(ux);
        Vector256<float> fy = Avx.Floor(uy);
        Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
        Vector256<int> iy = Avx.ConvertToVector256Int32WithTruncation(fy);

        Vector256<float> sx = SmoothHermite(Avx.Subtract(ux, fx));
        Vector256<float> sy = SmoothHermite(Avx.Subtract(uy, fy));

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> x0 = Avx2.Add(bpx, Avx2.MultiplyLow(ix, px));
        Vector256<int> y0 = Avx2.Add(bpy, Avx2.MultiplyLow(iy, py));
        Vector256<int> x1 = Avx2.Add(x0, px);
        Vector256<int> y1 = Avx2.Add(y0, py);
        Vector256<float> sc = Vector256.Create(IntToUnit);

        Vector256<float> xf0 = Lerp(
            Avx.Multiply(Avx.ConvertToVector256Single(Hash2(seed, x0, y0)), sc),
            Avx.Multiply(Avx.ConvertToVector256Single(Hash2(seed, x1, y0)), sc), sx);
        Vector256<float> xf1 = Lerp(
            Avx.Multiply(Avx.ConvertToVector256Single(Hash2(seed, x0, y1)), sc),
            Avx.Multiply(Avx.ConvertToVector256Single(Hash2(seed, x1, y1)), sc), sx);
        return Lerp(xf0, xf1, sy);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> SampleSimplex2(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy,
        Vector256<float> xs, Vector256<float> ys)
    {
        Vector256<float> fi = Avx.Floor(xs);
        Vector256<float> fj = Avx.Floor(ys);
        Vector256<int> i = Avx.ConvertToVector256Int32WithTruncation(fi);
        Vector256<int> j = Avx.ConvertToVector256Int32WithTruncation(fj);

        Vector256<float> xi = Avx.Subtract(xs, fi);
        Vector256<float> yi = Avx.Subtract(ys, fj);
        Vector256<float> t = Avx.Multiply(Avx.Add(xi, yi), Vector256.Create(G2));
        Vector256<float> x0 = Avx.Subtract(xi, t);
        Vector256<float> y0 = Avx.Subtract(yi, t);

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> i0 = Avx2.Add(bpx, Avx2.MultiplyLow(i, px));
        Vector256<int> j0 = Avx2.Add(bpy, Avx2.MultiplyLow(j, py));

        Vector256<float> xGeY = Avx.CompareGreaterThanOrEqual(x0, y0);
        Vector256<float> one = Vector256.Create(1f);
        Vector256<float> g2 = Vector256.Create(G2);
        Vector256<float> x1 = Avx.Add(Avx.Subtract(x0, Avx.And(xGeY, one)), g2);
        Vector256<float> y1 = Avx.Add(Avx.Subtract(y0, Avx.AndNot(xGeY, one)), g2);
        Vector256<int> i1 = Avx2.Add(i0, Avx2.And(xGeY.AsInt32(), px));
        Vector256<int> j1 = Avx2.Add(j0, Avx2.AndNot(xGeY.AsInt32(), py));

        Vector256<float> step2 = Vector256.Create(2f * G2 - 1f);
        Vector256<float> x2 = Avx.Add(x0, step2);
        Vector256<float> y2 = Avx.Add(y0, step2);

        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> zero = Vector256<float>.Zero;

        Vector256<float> a0 = Avx.Max(zero, Fma.MultiplyAddNegated(y0, y0, Fma.MultiplyAddNegated(x0, x0, half)));
        Vector256<float> a0_2 = Avx.Multiply(a0, a0);
        Vector256<float> n0 = Avx.Multiply(Avx.Multiply(a0_2, a0_2), GradDot2(seed, i0, j0, x0, y0));

        Vector256<float> a1 = Avx.Max(zero, Fma.MultiplyAddNegated(y1, y1, Fma.MultiplyAddNegated(x1, x1, half)));
        Vector256<float> a1_2 = Avx.Multiply(a1, a1);
        Vector256<float> n1 = Avx.Multiply(Avx.Multiply(a1_2, a1_2), GradDot2(seed, i1, j1, x1, y1));

        Vector256<float> a2 = Avx.Max(zero, Fma.MultiplyAddNegated(y2, y2, Fma.MultiplyAddNegated(x2, x2, half)));
        Vector256<float> a2_2 = Avx.Multiply(a2, a2);
        Vector256<float> n2 = Avx.Multiply(Avx.Multiply(a2_2, a2_2), GradDot2(seed, Avx2.Add(i0, px), Avx2.Add(j0, py), x2, y2));

        return Avx.Multiply(Avx.Add(Avx.Add(n0, n1), n2), Vector256.Create(SimplexScale2D));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> SampleCellular2(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy,
        Vector256<float> ux, Vector256<float> uy)
    {
        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> sx = Avx.Subtract(ux, half);
        Vector256<float> sy = Avx.Subtract(uy, half);
        Vector256<float> fx = Avx.Floor(sx);
        Vector256<float> fy = Avx.Floor(sy);
        Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
        Vector256<int> iy = Avx.ConvertToVector256Int32WithTruncation(fy);
        Vector256<float> rx = Avx.Subtract(sx, fx);
        Vector256<float> ry = Avx.Subtract(sy, fy);

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> x0 = Avx2.Add(bpx, Avx2.MultiplyLow(ix, px));
        Vector256<int> y0 = Avx2.Add(bpy, Avx2.MultiplyLow(iy, py));
        Vector256<int> x1 = Avx2.Add(x0, px);
        Vector256<int> y1 = Avx2.Add(y0, py);

        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> one = Vector256.Create(1f);
        Vector256<float> minD2 = Vector256.Create(4f);
        CellDist2(seed, x0, y0, zero, zero, rx, ry, ref minD2);
        CellDist2(seed, x1, y0, one, zero, rx, ry, ref minD2);
        CellDist2(seed, x0, y1, zero, one, rx, ry, ref minD2);
        CellDist2(seed, x1, y1, one, one, rx, ry, ref minD2);

        Vector256<float> dist = Avx.Min(Vector256.Create(0.75f), Avx.Sqrt(minD2));
        return Fma.MultiplyAdd(dist, Vector256.Create(2f / 0.75f), Vector256.Create(-1f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CellDist2(
        Vector256<int> seed, Vector256<int> xp, Vector256<int> yp,
        Vector256<float> cx, Vector256<float> cy, Vector256<float> rx, Vector256<float> ry,
        ref Vector256<float> minD2)
    {
        Vector256<int> h = Hash2(seed, xp, yp);
        Vector256<int> hy = Avx2.MultiplyLow(h, Vector256.Create(Mixer1));
        Vector256<float> jit = Vector256.Create(0.25f * IntToUnit);
        Vector256<float> dx = Avx.Subtract(Fma.MultiplyAdd(Avx.ConvertToVector256Single(h), jit, cx), rx);
        Vector256<float> dy = Avx.Subtract(Fma.MultiplyAdd(Avx.ConvertToVector256Single(hy), jit, cy), ry);
        minD2 = Avx.Min(minD2, Fma.MultiplyAdd(dx, dx, Avx.Multiply(dy, dy)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> SampleGradient3(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy, Vector256<int> bpz,
        Vector256<float> ux, Vector256<float> uy, Vector256<float> uz, bool useHermite)
    {
        Vector256<float> fx = Avx.Floor(ux);
        Vector256<float> fy = Avx.Floor(uy);
        Vector256<float> fz = Avx.Floor(uz);
        Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
        Vector256<int> iy = Avx.ConvertToVector256Int32WithTruncation(fy);
        Vector256<int> iz = Avx.ConvertToVector256Int32WithTruncation(fz);

        Vector256<float> xd0 = Avx.Subtract(ux, fx);
        Vector256<float> yd0 = Avx.Subtract(uy, fy);
        Vector256<float> zd0 = Avx.Subtract(uz, fz);
        Vector256<float> one = Vector256.Create(1f);
        Vector256<float> xd1 = Avx.Subtract(xd0, one);
        Vector256<float> yd1 = Avx.Subtract(yd0, one);
        Vector256<float> zd1 = Avx.Subtract(zd0, one);

        Vector256<float> sx = useHermite ? SmoothHermite(xd0) : SmoothQuintic(xd0);
        Vector256<float> sy = useHermite ? SmoothHermite(yd0) : SmoothQuintic(yd0);
        Vector256<float> sz = useHermite ? SmoothHermite(zd0) : SmoothQuintic(zd0);

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> pz = Vector256.Create(PrimeZ);
        Vector256<int> x0 = Avx2.Add(bpx, Avx2.MultiplyLow(ix, px));
        Vector256<int> y0 = Avx2.Add(bpy, Avx2.MultiplyLow(iy, py));
        Vector256<int> z0 = Avx2.Add(bpz, Avx2.MultiplyLow(iz, pz));
        Vector256<int> x1 = Avx2.Add(x0, px);
        Vector256<int> y1 = Avx2.Add(y0, py);
        Vector256<int> z1 = Avx2.Add(z0, pz);

        Vector256<float> xf00 = Lerp(GradDot3(seed, x0, y0, z0, xd0, yd0, zd0), GradDot3(seed, x1, y0, z0, xd1, yd0, zd0), sx);
        Vector256<float> xf10 = Lerp(GradDot3(seed, x0, y1, z0, xd0, yd1, zd0), GradDot3(seed, x1, y1, z0, xd1, yd1, zd0), sx);
        Vector256<float> xf01 = Lerp(GradDot3(seed, x0, y0, z1, xd0, yd0, zd1), GradDot3(seed, x1, y0, z1, xd1, yd0, zd1), sx);
        Vector256<float> xf11 = Lerp(GradDot3(seed, x0, y1, z1, xd0, yd1, zd1), GradDot3(seed, x1, y1, z1, xd1, yd1, zd1), sx);

        return Avx.Multiply(Lerp(Lerp(xf00, xf10, sy), Lerp(xf01, xf11, sy), sz), Vector256.Create(GradScale3D));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> SampleValue3(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy, Vector256<int> bpz,
        Vector256<float> ux, Vector256<float> uy, Vector256<float> uz)
    {
        Vector256<float> fx = Avx.Floor(ux);
        Vector256<float> fy = Avx.Floor(uy);
        Vector256<float> fz = Avx.Floor(uz);
        Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
        Vector256<int> iy = Avx.ConvertToVector256Int32WithTruncation(fy);
        Vector256<int> iz = Avx.ConvertToVector256Int32WithTruncation(fz);

        Vector256<float> sx = SmoothHermite(Avx.Subtract(ux, fx));
        Vector256<float> sy = SmoothHermite(Avx.Subtract(uy, fy));
        Vector256<float> sz = SmoothHermite(Avx.Subtract(uz, fz));

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> pz = Vector256.Create(PrimeZ);
        Vector256<int> x0 = Avx2.Add(bpx, Avx2.MultiplyLow(ix, px));
        Vector256<int> y0 = Avx2.Add(bpy, Avx2.MultiplyLow(iy, py));
        Vector256<int> z0 = Avx2.Add(bpz, Avx2.MultiplyLow(iz, pz));
        Vector256<int> x1 = Avx2.Add(x0, px);
        Vector256<int> y1 = Avx2.Add(y0, py);
        Vector256<int> z1 = Avx2.Add(z0, pz);
        Vector256<float> sc = Vector256.Create(IntToUnit);

        Vector256<float> xf00 = Lerp(
            Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x0, y0, z0)), sc),
            Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x1, y0, z0)), sc), sx);
        Vector256<float> xf10 = Lerp(
            Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x0, y1, z0)), sc),
            Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x1, y1, z0)), sc), sx);
        Vector256<float> xf01 = Lerp(
            Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x0, y0, z1)), sc),
            Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x1, y0, z1)), sc), sx);
        Vector256<float> xf11 = Lerp(
            Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x0, y1, z1)), sc),
            Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x1, y1, z1)), sc), sx);

        return Lerp(Lerp(xf00, xf10, sy), Lerp(xf01, xf11, sy), sz);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> SampleSimplex3(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy, Vector256<int> bpz,
        Vector256<float> xs, Vector256<float> ys, Vector256<float> zs)
    {
        Vector256<float> fi = Avx.Floor(xs);
        Vector256<float> fj = Avx.Floor(ys);
        Vector256<float> fk = Avx.Floor(zs);
        Vector256<int> i = Avx.ConvertToVector256Int32WithTruncation(fi);
        Vector256<int> j = Avx.ConvertToVector256Int32WithTruncation(fj);
        Vector256<int> k = Avx.ConvertToVector256Int32WithTruncation(fk);

        Vector256<float> xi = Avx.Subtract(xs, fi);
        Vector256<float> yi = Avx.Subtract(ys, fj);
        Vector256<float> zi = Avx.Subtract(zs, fk);
        Vector256<float> t = Avx.Multiply(Avx.Add(Avx.Add(xi, yi), zi), Vector256.Create(G3));

        Vector256<float> x0 = Avx.Subtract(xi, t);
        Vector256<float> y0 = Avx.Subtract(yi, t);
        Vector256<float> z0 = Avx.Subtract(zi, t);

        Vector256<float> xGeY = Avx.CompareGreaterThanOrEqual(x0, y0);
        Vector256<float> yGeZ = Avx.CompareGreaterThanOrEqual(y0, z0);
        Vector256<float> xGeZ = Avx.CompareGreaterThanOrEqual(x0, z0);

        Vector256<float> i1m = Avx.And(xGeY, xGeZ);
        Vector256<float> j1m = Avx.AndNot(xGeY, yGeZ);
        Vector256<float> allOnes = Vector256.Create(-1).AsSingle();
        Vector256<float> k1m = Avx.Xor(Avx.Or(i1m, j1m), allOnes);

        Vector256<float> i2m = Avx.Or(xGeY, xGeZ);
        Vector256<float> j2m = Avx.Or(Avx.Xor(xGeY, allOnes), yGeZ);
        Vector256<float> k2m = Avx.Or(Avx.Xor(xGeZ, allOnes), Avx.Xor(yGeZ, allOnes));

        Vector256<float> one = Vector256.Create(1f);
        Vector256<float> g3 = Vector256.Create(G3);
        Vector256<float> g3_2 = Vector256.Create(2f * G3);

        Vector256<float> x1 = Avx.Add(Avx.Subtract(x0, Avx.And(i1m, one)), g3);
        Vector256<float> y1 = Avx.Add(Avx.Subtract(y0, Avx.And(j1m, one)), g3);
        Vector256<float> z1 = Avx.Add(Avx.Subtract(z0, Avx.And(k1m, one)), g3);

        Vector256<float> x2 = Avx.Add(Avx.Subtract(x0, Avx.And(i2m, one)), g3_2);
        Vector256<float> y2 = Avx.Add(Avx.Subtract(y0, Avx.And(j2m, one)), g3_2);
        Vector256<float> z2 = Avx.Add(Avx.Subtract(z0, Avx.And(k2m, one)), g3_2);

        Vector256<float> step3 = Vector256.Create(3f * G3 - 1f);
        Vector256<float> x3 = Avx.Add(x0, step3);
        Vector256<float> y3 = Avx.Add(y0, step3);
        Vector256<float> z3 = Avx.Add(z0, step3);

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> pz = Vector256.Create(PrimeZ);
        Vector256<int> p0x = Avx2.Add(bpx, Avx2.MultiplyLow(i, px));
        Vector256<int> p0y = Avx2.Add(bpy, Avx2.MultiplyLow(j, py));
        Vector256<int> p0z = Avx2.Add(bpz, Avx2.MultiplyLow(k, pz));

        Vector256<float> n0 = SimplexCorner3(seed, p0x, p0y, p0z, x0, y0, z0);
        Vector256<float> n1 = SimplexCorner3(seed,
            Avx2.Add(p0x, Avx2.And(i1m.AsInt32(), px)),
            Avx2.Add(p0y, Avx2.And(j1m.AsInt32(), py)),
            Avx2.Add(p0z, Avx2.And(k1m.AsInt32(), pz)), x1, y1, z1);
        Vector256<float> n2 = SimplexCorner3(seed,
            Avx2.Add(p0x, Avx2.And(i2m.AsInt32(), px)),
            Avx2.Add(p0y, Avx2.And(j2m.AsInt32(), py)),
            Avx2.Add(p0z, Avx2.And(k2m.AsInt32(), pz)), x2, y2, z2);
        Vector256<float> n3 = SimplexCorner3(seed,
            Avx2.Add(p0x, px), Avx2.Add(p0y, py), Avx2.Add(p0z, pz), x3, y3, z3);

        return Avx.Multiply(Avx.Add(Avx.Add(n0, n1), Avx.Add(n2, n3)), Vector256.Create(SimplexScale3D));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> SimplexCorner3(
        Vector256<int> seed, Vector256<int> xp, Vector256<int> yp, Vector256<int> zp,
        Vector256<float> dx, Vector256<float> dy, Vector256<float> dz)
    {
        Vector256<float> a = Avx.Max(Vector256<float>.Zero,
            Fma.MultiplyAddNegated(dz, dz, Fma.MultiplyAddNegated(dy, dy, Fma.MultiplyAddNegated(dx, dx, Vector256.Create(0.5f)))));
        Vector256<float> a2 = Avx.Multiply(a, a);
        return Avx.Multiply(Avx.Multiply(a2, a), GradDot3(seed, xp, yp, zp, dx, dy, dz));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> SampleCellular3(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy, Vector256<int> bpz,
        Vector256<float> ux, Vector256<float> uy, Vector256<float> uz)
    {
        Vector256<float> half = Vector256.Create(0.5f);
        Vector256<float> sx = Avx.Subtract(ux, half);
        Vector256<float> sy = Avx.Subtract(uy, half);
        Vector256<float> sz = Avx.Subtract(uz, half);
        Vector256<float> fx = Avx.Floor(sx);
        Vector256<float> fy = Avx.Floor(sy);
        Vector256<float> fz = Avx.Floor(sz);
        Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
        Vector256<int> iy = Avx.ConvertToVector256Int32WithTruncation(fy);
        Vector256<int> iz = Avx.ConvertToVector256Int32WithTruncation(fz);
        Vector256<float> rx = Avx.Subtract(sx, fx);
        Vector256<float> ry = Avx.Subtract(sy, fy);
        Vector256<float> rz = Avx.Subtract(sz, fz);

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> pz = Vector256.Create(PrimeZ);
        Vector256<int> x0 = Avx2.Add(bpx, Avx2.MultiplyLow(ix, px));
        Vector256<int> y0 = Avx2.Add(bpy, Avx2.MultiplyLow(iy, py));
        Vector256<int> z0 = Avx2.Add(bpz, Avx2.MultiplyLow(iz, pz));
        Vector256<int> x1 = Avx2.Add(x0, px);
        Vector256<int> y1 = Avx2.Add(y0, py);
        Vector256<int> z1 = Avx2.Add(z0, pz);

        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> one = Vector256.Create(1f);
        Vector256<float> minD2 = Vector256.Create(4f);
        CellDist3(seed, x0, y0, z0, zero, zero, zero, rx, ry, rz, ref minD2);
        CellDist3(seed, x1, y0, z0, one, zero, zero, rx, ry, rz, ref minD2);
        CellDist3(seed, x0, y1, z0, zero, one, zero, rx, ry, rz, ref minD2);
        CellDist3(seed, x1, y1, z0, one, one, zero, rx, ry, rz, ref minD2);
        CellDist3(seed, x0, y0, z1, zero, zero, one, rx, ry, rz, ref minD2);
        CellDist3(seed, x1, y0, z1, one, zero, one, rx, ry, rz, ref minD2);
        CellDist3(seed, x0, y1, z1, zero, one, one, rx, ry, rz, ref minD2);
        CellDist3(seed, x1, y1, z1, one, one, one, rx, ry, rz, ref minD2);

        Vector256<float> dist = Avx.Min(Vector256.Create(0.75f), Avx.Sqrt(minD2));
        return Fma.MultiplyAdd(dist, Vector256.Create(2f / 0.75f), Vector256.Create(-1f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CellDist3(
        Vector256<int> seed, Vector256<int> xp, Vector256<int> yp, Vector256<int> zp,
        Vector256<float> cx, Vector256<float> cy, Vector256<float> cz,
        Vector256<float> rx, Vector256<float> ry, Vector256<float> rz,
        ref Vector256<float> minD2)
    {
        Vector256<int> hx = Hash3(seed, xp, yp, zp);
        Vector256<int> hy = Avx2.MultiplyLow(hx, Vector256.Create(Mixer1));
        Vector256<int> hz = Avx2.MultiplyLow(hy, Vector256.Create(Mixer2));
        Vector256<float> jit = Vector256.Create(0.25f * IntToUnit);
        Vector256<float> dx = Avx.Subtract(Fma.MultiplyAdd(Avx.ConvertToVector256Single(hx), jit, cx), rx);
        Vector256<float> dy = Avx.Subtract(Fma.MultiplyAdd(Avx.ConvertToVector256Single(hy), jit, cy), ry);
        Vector256<float> dz = Avx.Subtract(Fma.MultiplyAdd(Avx.ConvertToVector256Single(hz), jit, cz), rz);
        minD2 = Avx.Min(minD2, Fma.MultiplyAdd(dx, dx, Fma.MultiplyAdd(dy, dy, Avx.Multiply(dz, dz))));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static Vector256<float> EvaluateFrames2D(
        ReadOnlySpan<OctaveFrame2D> frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        Vector256<float> lx,
        Vector256<float> ly) =>
        noiseType switch
        {
            NoiseType2.Gradient => EvaluateFrames2DGrad(frames, fractalType, lx, ly),
            NoiseType2.Simplex => EvaluateFrames2DSimplex(frames, fractalType, lx, ly),
            NoiseType2.Value => EvaluateFrames2DValue(frames, fractalType, lx, ly),
            NoiseType2.Cellular => EvaluateFrames2DCell(frames, fractalType, lx, ly),
            _ => Vector256<float>.Zero
        };

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> EvaluateFrames2DGrad(ReadOnlySpan<OctaveFrame2D> frames, FractalType2 ft, Vector256<float> lx, Vector256<float> ly)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Vector256<float> ux = !f.IsRotated ? Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Vector256.Create(f.FracX))
                : Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Fma.MultiplyAdd(ly, Vector256.Create(f.M01), Vector256.Create(f.FracX)));
            Vector256<float> uy = !f.IsRotated ? Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Vector256.Create(f.FracY))
                : Fma.MultiplyAdd(lx, Vector256.Create(f.M10), Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Vector256.Create(f.FracY)));
            Vector256<float> n = SampleGradient2(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), ux, uy, f.UseHermite);
            sum = Fma.MultiplyAdd(Shape(n, ft, o > 0), Vector256.Create(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> EvaluateFrames2DSimplex(ReadOnlySpan<OctaveFrame2D> frames, FractalType2 ft, Vector256<float> lx, Vector256<float> ly)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Vector256<float> ux = !f.IsRotated ? Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Vector256.Create(f.FracX))
                : Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Fma.MultiplyAdd(ly, Vector256.Create(f.M01), Vector256.Create(f.FracX)));
            Vector256<float> uy = !f.IsRotated ? Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Vector256.Create(f.FracY))
                : Fma.MultiplyAdd(lx, Vector256.Create(f.M10), Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Vector256.Create(f.FracY)));
            Vector256<float> n = SampleSimplex2(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), ux, uy);
            sum = Fma.MultiplyAdd(Shape(n, ft, o > 0), Vector256.Create(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> EvaluateFrames2DValue(ReadOnlySpan<OctaveFrame2D> frames, FractalType2 ft, Vector256<float> lx, Vector256<float> ly)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Vector256<float> ux = !f.IsRotated ? Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Vector256.Create(f.FracX))
                : Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Fma.MultiplyAdd(ly, Vector256.Create(f.M01), Vector256.Create(f.FracX)));
            Vector256<float> uy = !f.IsRotated ? Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Vector256.Create(f.FracY))
                : Fma.MultiplyAdd(lx, Vector256.Create(f.M10), Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Vector256.Create(f.FracY)));
            Vector256<float> n = SampleValue2(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), ux, uy);
            sum = Fma.MultiplyAdd(Shape(n, ft, o > 0), Vector256.Create(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> EvaluateFrames2DCell(ReadOnlySpan<OctaveFrame2D> frames, FractalType2 ft, Vector256<float> lx, Vector256<float> ly)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Vector256<float> ux = !f.IsRotated ? Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Vector256.Create(f.FracX))
                : Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Fma.MultiplyAdd(ly, Vector256.Create(f.M01), Vector256.Create(f.FracX)));
            Vector256<float> uy = !f.IsRotated ? Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Vector256.Create(f.FracY))
                : Fma.MultiplyAdd(lx, Vector256.Create(f.M10), Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Vector256.Create(f.FracY)));
            Vector256<float> n = SampleCellular2(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), ux, uy);
            sum = Fma.MultiplyAdd(Shape(n, ft, o > 0), Vector256.Create(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static Vector256<float> EvaluateFrames3D(
        ReadOnlySpan<OctaveFrame3D> frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        Vector256<float> lx,
        Vector256<float> ly,
        Vector256<float> lz) =>
        noiseType switch
        {
            NoiseType2.Gradient => EvaluateFrames3DGrad(frames, fractalType, lx, ly, lz),
            NoiseType2.Simplex => EvaluateFrames3DSimplex(frames, fractalType, lx, ly, lz),
            NoiseType2.Value => EvaluateFrames3DValue(frames, fractalType, lx, ly, lz),
            NoiseType2.Cellular => EvaluateFrames3DCell(frames, fractalType, lx, ly, lz),
            _ => Vector256<float>.Zero
        };

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> EvaluateFrames3DGrad(ReadOnlySpan<OctaveFrame3D> frames, FractalType2 ft, Vector256<float> lx, Vector256<float> ly, Vector256<float> lz)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Transform3(in f, lx, ly, lz, out var ux, out var uy, out var uz);
            Vector256<float> n = SampleGradient3(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), Vector256.Create(f.BasePrimedZ), ux, uy, uz, f.UseHermite);
            sum = Fma.MultiplyAdd(Shape(n, ft, o > 0), Vector256.Create(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> EvaluateFrames3DSimplex(ReadOnlySpan<OctaveFrame3D> frames, FractalType2 ft, Vector256<float> lx, Vector256<float> ly, Vector256<float> lz)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Transform3(in f, lx, ly, lz, out var ux, out var uy, out var uz);
            Vector256<float> n = SampleSimplex3(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), Vector256.Create(f.BasePrimedZ), ux, uy, uz);
            sum = Fma.MultiplyAdd(Shape(n, ft, o > 0), Vector256.Create(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> EvaluateFrames3DValue(ReadOnlySpan<OctaveFrame3D> frames, FractalType2 ft, Vector256<float> lx, Vector256<float> ly, Vector256<float> lz)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Transform3(in f, lx, ly, lz, out var ux, out var uy, out var uz);
            Vector256<float> n = SampleValue3(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), Vector256.Create(f.BasePrimedZ), ux, uy, uz);
            sum = Fma.MultiplyAdd(Shape(n, ft, o > 0), Vector256.Create(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<float> EvaluateFrames3DCell(ReadOnlySpan<OctaveFrame3D> frames, FractalType2 ft, Vector256<float> lx, Vector256<float> ly, Vector256<float> lz)
    {
        Vector256<float> sum = Vector256<float>.Zero;
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Transform3(in f, lx, ly, lz, out var ux, out var uy, out var uz);
            Vector256<float> n = SampleCellular3(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), Vector256.Create(f.BasePrimedZ), ux, uy, uz);
            sum = Fma.MultiplyAdd(Shape(n, ft, o > 0), Vector256.Create(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transform3(
        in OctaveFrame3D f,
        Vector256<float> lx, Vector256<float> ly, Vector256<float> lz,
        out Vector256<float> ux, out Vector256<float> uy, out Vector256<float> uz)
    {
        if (!f.IsRotated)
        {
            ux = Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Vector256.Create(f.FracX));
            uy = Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Vector256.Create(f.FracY));
            uz = Fma.MultiplyAdd(lz, Vector256.Create(f.M22), Vector256.Create(f.FracZ));
        }
        else
        {
            ux = Fma.MultiplyAdd(lx, Vector256.Create(f.M00), Fma.MultiplyAdd(ly, Vector256.Create(f.M01), Fma.MultiplyAdd(lz, Vector256.Create(f.M02), Vector256.Create(f.FracX))));
            uy = Fma.MultiplyAdd(lx, Vector256.Create(f.M10), Fma.MultiplyAdd(ly, Vector256.Create(f.M11), Fma.MultiplyAdd(lz, Vector256.Create(f.M12), Vector256.Create(f.FracY))));
            uz = Fma.MultiplyAdd(lx, Vector256.Create(f.M20), Fma.MultiplyAdd(ly, Vector256.Create(f.M21), Fma.MultiplyAdd(lz, Vector256.Create(f.M22), Vector256.Create(f.FracZ))));
        }
    }

    public static bool CanCachePlanes3D(OctaveFrame3D[] frames, NoiseType2 noiseType, int width)
    {
        if ((width >> 3) <= 0 || width > 256 || (noiseType != NoiseType2.Value && noiseType != NoiseType2.Gradient))
            return false;
        for (int o = 0; o < frames.Length; o++)
            if (frames[o].IsRotated) return false;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FillRows3D(
        OctaveFrame3D[] frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        int width,
        int height,
        int rowStart,
        int rowCount,
        float step,
        float* dstBase)
    {
        if (noiseType == NoiseType2.Gradient)
        {
            FillRows3DGrad(frames, fractalType, width, height, rowStart, rowCount, step, dstBase);
            return;
        }
        if (noiseType == NoiseType2.Simplex)
        {
            FillRows3DSimplex(frames, fractalType, width, height, rowStart, rowCount, step, dstBase);
            return;
        }

        Vector256<float> vRamp = Ramp(0f, step);
        Vector256<float> vStep8 = Vector256.Create(8f * step);
        for (int rowIdx = rowStart; rowIdx < rowStart + rowCount; rowIdx++)
        {
            int z = rowIdx / height;
            int y = rowIdx - z * height;
            float lz = z * step;
            float ly = y * step;
            float* rowPtr = dstBase + (long)rowIdx * width;
            Vector256<float> vLy = Vector256.Create(ly), vLz = Vector256.Create(lz);
            int x = 0;
            Vector256<float> vLx = vRamp;
            for (; x + 8 <= width; x += 8)
            {
                Avx.Store(rowPtr + x, EvaluateFrames3D(frames, noiseType, fractalType, vLx, vLy, vLz));
                vLx = Avx.Add(vLx, vStep8);
            }
            if (x < width)
            {
                var tailSpan = new Span<float>(rowPtr, width);
                for (; x < width; x++)
                    tailSpan[x] = FastNoiseGenerator2.EvaluateFrames3D<ScalarOps2, float, int>(frames, noiseType, fractalType, x * step, ly, lz);
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void FillRows3DGrad(
        OctaveFrame3D[] frames, FractalType2 fractalType,
        int width, int height, int rowStart, int rowCount, float step, float* dstBase)
    {
        Vector256<float> vRamp = Ramp(0f, step);
        Vector256<float> vStep8 = Vector256.Create(8f * step);
        float* rbx = stackalloc float[16];
        float* rby = stackalloc float[16];
        float* rbz = stackalloc float[16];

        for (int rowIdx = rowStart; rowIdx < rowStart + rowCount; rowIdx++)
        {
            int z = rowIdx / height;
            int y = rowIdx - z * height;
            float lz = z * step;
            float ly = y * step;
            float* rowPtr = dstBase + (long)rowIdx * width;

            for (int o = 0; o < frames.Length; o++)
            {
                ref readonly var f = ref frames[o];
                if (!f.IsRotated)
                {
                    rbx[o] = f.FracX;
                    rby[o] = MathF.FusedMultiplyAdd(ly, f.M11, f.FracY);
                    rbz[o] = MathF.FusedMultiplyAdd(lz, f.M22, f.FracZ);
                }
                else
                {
                    rbx[o] = MathF.FusedMultiplyAdd(ly, f.M01, MathF.FusedMultiplyAdd(lz, f.M02, f.FracX));
                    rby[o] = MathF.FusedMultiplyAdd(ly, f.M11, MathF.FusedMultiplyAdd(lz, f.M12, f.FracY));
                    rbz[o] = MathF.FusedMultiplyAdd(ly, f.M21, MathF.FusedMultiplyAdd(lz, f.M22, f.FracZ));
                }
            }

            int x = 0;
            Vector256<float> vLx = vRamp;
            for (; x + 8 <= width; x += 8)
            {
                Vector256<float> sum = Vector256<float>.Zero;
                for (int o = 0; o < frames.Length; o++)
                {
                    ref readonly var f = ref frames[o];
                    Vector256<float> ux = Fma.MultiplyAdd(vLx, Vector256.Create(f.M00), Vector256.Create(rbx[o]));
                    Vector256<float> uy = f.IsRotated ? Fma.MultiplyAdd(vLx, Vector256.Create(f.M10), Vector256.Create(rby[o])) : Vector256.Create(rby[o]);
                    Vector256<float> uz = f.IsRotated ? Fma.MultiplyAdd(vLx, Vector256.Create(f.M20), Vector256.Create(rbz[o])) : Vector256.Create(rbz[o]);
                    Vector256<float> n = SampleGradient3(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), Vector256.Create(f.BasePrimedZ), ux, uy, uz, f.UseHermite);
                    sum = Fma.MultiplyAdd(Shape(n, fractalType, o > 0), Vector256.Create(f.Amplitude), sum);
                }
                Avx.Store(rowPtr + x, sum);
                vLx = Avx.Add(vLx, vStep8);
            }

            if (x < width)
            {
                var tailSpan = new Span<float>(rowPtr, width);
                for (; x < width; x++)
                    tailSpan[x] = FastNoiseGenerator2.EvaluateFrames3D<ScalarOps2, float, int>(frames, NoiseType2.Gradient, fractalType, x * step, ly, lz);
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void FillRows3DSimplex(
        OctaveFrame3D[] frames, FractalType2 fractalType,
        int width, int height, int rowStart, int rowCount, float step, float* dstBase)
    {
        Vector256<float> vRamp = Ramp(0f, step);
        Vector256<float> vStep8 = Vector256.Create(8f * step);
        float* rbx = stackalloc float[16];
        float* rby = stackalloc float[16];
        float* rbz = stackalloc float[16];

        for (int rowIdx = rowStart; rowIdx < rowStart + rowCount; rowIdx++)
        {
            int z = rowIdx / height;
            int y = rowIdx - z * height;
            float lz = z * step;
            float ly = y * step;
            float* rowPtr = dstBase + (long)rowIdx * width;

            for (int o = 0; o < frames.Length; o++)
            {
                ref readonly var f = ref frames[o];
                if (!f.IsRotated)
                {
                    rbx[o] = f.FracX;
                    rby[o] = MathF.FusedMultiplyAdd(ly, f.M11, f.FracY);
                    rbz[o] = MathF.FusedMultiplyAdd(lz, f.M22, f.FracZ);
                }
                else
                {
                    rbx[o] = MathF.FusedMultiplyAdd(ly, f.M01, MathF.FusedMultiplyAdd(lz, f.M02, f.FracX));
                    rby[o] = MathF.FusedMultiplyAdd(ly, f.M11, MathF.FusedMultiplyAdd(lz, f.M12, f.FracY));
                    rbz[o] = MathF.FusedMultiplyAdd(ly, f.M21, MathF.FusedMultiplyAdd(lz, f.M22, f.FracZ));
                }
            }

            int x = 0;
            Vector256<float> vLx = vRamp;
            for (; x + 8 <= width; x += 8)
            {
                Vector256<float> sum = Vector256<float>.Zero;
                for (int o = 0; o < frames.Length; o++)
                {
                    ref readonly var f = ref frames[o];
                    Vector256<float> ux = Fma.MultiplyAdd(vLx, Vector256.Create(f.M00), Vector256.Create(rbx[o]));
                    Vector256<float> uy = f.IsRotated ? Fma.MultiplyAdd(vLx, Vector256.Create(f.M10), Vector256.Create(rby[o])) : Vector256.Create(rby[o]);
                    Vector256<float> uz = f.IsRotated ? Fma.MultiplyAdd(vLx, Vector256.Create(f.M20), Vector256.Create(rbz[o])) : Vector256.Create(rbz[o]);
                    Vector256<float> n = SampleSimplex3(Vector256.Create(f.Seed), Vector256.Create(f.BasePrimedX), Vector256.Create(f.BasePrimedY), Vector256.Create(f.BasePrimedZ), ux, uy, uz);
                    sum = Fma.MultiplyAdd(Shape(n, fractalType, o > 0), Vector256.Create(f.Amplitude), sum);
                }
                Avx.Store(rowPtr + x, sum);
                vLx = Avx.Add(vLx, vStep8);
            }

            if (x < width)
            {
                var tailSpan = new Span<float>(rowPtr, width);
                for (; x < width; x++)
                    tailSpan[x] = FastNoiseGenerator2.EvaluateFrames3D<ScalarOps2, float, int>(frames, NoiseType2.Simplex, fractalType, x * step, ly, lz);
            }
        }
    }

    /// <summary>
    /// Specialized Z-slab + Y-band AVX2+FMA 3D grid filler.
    /// For axis-aligned <see cref="NoiseType2.Value"/> and <see cref="NoiseType2.Gradient"/>, caches X-interpolated
    /// lattice planes across consecutive Y rows and Z slices that share the same integer <c>(iy, iz)</c> cell!
    /// For rotated octaves, hoists Y/Z row terms out of the X loop and runs pure <see cref="Vector256{T}"/> in registers.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FillBand3D(
        OctaveFrame3D[] frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        int width,
        int height,
        int zStart,
        int zCount,
        float step,
        float* dstBase)
    {
        if (CanCachePlanes3D(frames, noiseType, width))
        {
            if (noiseType == NoiseType2.Value)
                FillBand3DValueCached(frames, fractalType, width, height, zStart, zCount, step, dstBase);
            else
                FillBand3DGradientCached(frames, fractalType, width, height, zStart, zCount, step, dstBase);
            return;
        }

        FillRows3D(frames, noiseType, fractalType, width, height, zStart * height, zCount * height, step, dstBase);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FillBand3DValueCached(
        OctaveFrame3D[] frames,
        FractalType2 fractalType,
        int width,
        int height,
        int zStart,
        int zCount,
        float step,
        float* dstBase)
    {
        int vecs = width >> 3;
        // Clear destination slice for octave-outer accumulation:
        long bandFloats = (long)zCount * height * width;
        new Span<float>(dstBase + (long)zStart * height * width, (int)bandFloats).Clear();

        Vector256<float>* x0Vec = stackalloc Vector256<float>[32];
        Vector256<int>* px0Vec = stackalloc Vector256<int>[32];
        Vector256<int>* px1Vec = stackalloc Vector256<int>[32];
        Vector256<float>* sxVec = stackalloc Vector256<float>[32];
        Vector256<float>* xf00 = stackalloc Vector256<float>[32];
        Vector256<float>* xf10 = stackalloc Vector256<float>[32];
        Vector256<float>* xf01 = stackalloc Vector256<float>[32];
        Vector256<float>* xf11 = stackalloc Vector256<float>[32];

        Vector256<float> vRamp = Ramp(0f, step);
        Vector256<float> vStep8 = Vector256.Create(8f * step);
        Vector256<int> vPx = Vector256.Create(PrimeX);
        Vector256<float> vScale = Vector256.Create(IntToUnit);

        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Vector256<int> vSeed = Vector256.Create(f.Seed);
            Vector256<int> vBpx = Vector256.Create(f.BasePrimedX);
            Vector256<float> vM00 = Vector256.Create(f.M00);
            Vector256<float> vFracX = Vector256.Create(f.FracX);
            Vector256<float> vAmp = Vector256.Create(f.Amplitude);
            bool zm = o > 0;

            // Precompute X lattice cells & Hermite weights once for the entire (zCount x height) 3D slab!
            Vector256<float> vLx = vRamp;
            for (int v = 0; v < vecs; v++)
            {
                Vector256<float> ux = Fma.MultiplyAdd(vLx, vM00, vFracX);
                Vector256<float> fx = Avx.Floor(ux);
                Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
                sxVec[v] = SmoothHermite(Avx.Subtract(ux, fx));
                Vector256<int> p0 = Avx2.Add(vBpx, Avx2.MultiplyLow(ix, vPx));
                px0Vec[v] = p0;
                px1Vec[v] = Avx2.Add(p0, vPx);
                vLx = Avx.Add(vLx, vStep8);
            }

            int cachedIy = int.MinValue, cachedIz = int.MinValue;
            for (int z = zStart; z < zStart + zCount; z++)
            {
                float uz = MathF.FusedMultiplyAdd(z * step, f.M22, f.FracZ);
                float fz = MathF.Floor(uz);
                int iz = (int)fz;
                float sz = uz - fz;
                sz = (sz * sz) * (3f - 2f * sz);
                Vector256<float> vSz = Vector256.Create(sz);
                int pz0 = unchecked(f.BasePrimedZ + iz * PrimeZ);
                int pz1 = unchecked(pz0 + PrimeZ);

                for (int y = 0; y < height; y++)
                {
                    float uy = MathF.FusedMultiplyAdd(y * step, f.M11, f.FracY);
                    float fy = MathF.Floor(uy);
                    int iy = (int)fy;
                    float sy = uy - fy;
                    sy = (sy * sy) * (3f - 2f * sy);
                    Vector256<float> vSy = Vector256.Create(sy);

                    if (iy != cachedIy || iz != cachedIz)
                    {
                        int py0 = unchecked(f.BasePrimedY + iy * PrimeY);
                        int py1 = unchecked(py0 + PrimeY);
                        Vector256<int> vY0 = Vector256.Create(py0), vY1 = Vector256.Create(py1);
                        Vector256<int> vZ0 = Vector256.Create(pz0), vZ1 = Vector256.Create(pz1);

                        if (iz == cachedIz && iy == cachedIy + 1)
                        {
                            // Slide Y+1 plane! Cuts remaining hash work in half!
                            for (int v = 0; v < vecs; v++)
                            {
                                xf00[v] = xf10[v];
                                xf01[v] = xf11[v];
                                Vector256<int> x0 = px0Vec[v], x1 = px1Vec[v];
                                Vector256<float> sx = sxVec[v];
                                xf10[v] = Lerp(
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x0, vY1, vZ0)), vScale),
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x1, vY1, vZ0)), vScale), sx);
                                xf11[v] = Lerp(
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x0, vY1, vZ1)), vScale),
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x1, vY1, vZ1)), vScale), sx);
                            }
                        }
                        else
                        {
                            for (int v = 0; v < vecs; v++)
                            {
                                Vector256<int> x0 = px0Vec[v], x1 = px1Vec[v];
                                Vector256<float> sx = sxVec[v];
                                xf00[v] = Lerp(
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x0, vY0, vZ0)), vScale),
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x1, vY0, vZ0)), vScale), sx);
                                xf10[v] = Lerp(
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x0, vY1, vZ0)), vScale),
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x1, vY1, vZ0)), vScale), sx);
                                xf01[v] = Lerp(
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x0, vY0, vZ1)), vScale),
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x1, vY0, vZ1)), vScale), sx);
                                xf11[v] = Lerp(
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x0, vY1, vZ1)), vScale),
                                    Avx.Multiply(Avx.ConvertToVector256Single(Hash3(vSeed, x1, vY1, vZ1)), vScale), sx);
                            }
                        }
                        cachedIy = iy;
                        cachedIz = iz;
                    }

                    float* rowPtr = dstBase + ((long)z * height + y) * width;
                    for (int v = 0; v < vecs; v++)
                    {
                        Vector256<float> yf0 = Lerp(xf00[v], xf10[v], vSy);
                        Vector256<float> yf1 = Lerp(xf01[v], xf11[v], vSy);
                        Vector256<float> n = Shape(Lerp(yf0, yf1, vSz), fractalType, zm);
                        Vector256<float> acc = Avx.LoadVector256(rowPtr + (v << 3));
                        Avx.Store(rowPtr + (v << 3), Fma.MultiplyAdd(n, vAmp, acc));
                    }

                    for (int x = vecs << 3; x < width; x++)
                    {
                        float uxS = MathF.FusedMultiplyAdd(x * step, f.M00, f.FracX);
                        float ns = FastKernels2.SampleValue3<ScalarOps2, float, int>(
                            f.Seed, f.BasePrimedX, f.BasePrimedY, f.BasePrimedZ, uxS, uy, uz);
                        ns = FastKernels2.ShapeOctave<ScalarOps2, float, int>(ns, fractalType, zm);
                        rowPtr[x] = MathF.FusedMultiplyAdd(ns, f.Amplitude, rowPtr[x]);
                    }
                }
            }
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FillBand3DGradientCached(
        OctaveFrame3D[] frames,
        FractalType2 fractalType,
        int width,
        int height,
        int zStart,
        int zCount,
        float step,
        float* dstBase)
    {
        int vecs = width >> 3;
        long bandFloats = (long)zCount * height * width;
        new Span<float>(dstBase + (long)zStart * height * width, (int)bandFloats).Clear();

        // Notice: dot = gx*xd + gy*yd + gz*zd is LINEAR in (yd, zd)!
        // Caching X-interpolated xPart (gx*xd), gyLerp, and gzLerp per (iy, iz) lets every row in the same cell
        // evaluate 3D Perlin/Gradient with ZERO hashes and ZERO sign extraction!
        Vector256<int>* px0Vec = stackalloc Vector256<int>[32];
        Vector256<int>* px1Vec = stackalloc Vector256<int>[32];
        Vector256<float>* xd0Vec = stackalloc Vector256<float>[32];
        Vector256<float>* xd1Vec = stackalloc Vector256<float>[32];
        Vector256<float>* sxVec = stackalloc Vector256<float>[32];

        // 4 edges (00, 10, 01, 11) x 3 linear coefficients (xTerm, gyLerp, gzLerp):
        Vector256<float>* xTerm00 = stackalloc Vector256<float>[32];
        Vector256<float>* gy00 = stackalloc Vector256<float>[32];
        Vector256<float>* gz00 = stackalloc Vector256<float>[32];

        Vector256<float>* xTerm10 = stackalloc Vector256<float>[32];
        Vector256<float>* gy10 = stackalloc Vector256<float>[32];
        Vector256<float>* gz10 = stackalloc Vector256<float>[32];

        Vector256<float>* xTerm01 = stackalloc Vector256<float>[32];
        Vector256<float>* gy01 = stackalloc Vector256<float>[32];
        Vector256<float>* gz01 = stackalloc Vector256<float>[32];

        Vector256<float>* xTerm11 = stackalloc Vector256<float>[32];
        Vector256<float>* gy11 = stackalloc Vector256<float>[32];
        Vector256<float>* gz11 = stackalloc Vector256<float>[32];

        Vector256<float> vRamp = Ramp(0f, step);
        Vector256<float> vStep8 = Vector256.Create(8f * step);
        Vector256<int> vPx = Vector256.Create(PrimeX);
        Vector256<float> vOne = Vector256.Create(1f);
        Vector256<float> vScale = Vector256.Create(GradScale3D);

        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            Vector256<int> vSeed = Vector256.Create(f.Seed);
            Vector256<int> vBpx = Vector256.Create(f.BasePrimedX);
            Vector256<float> vM00 = Vector256.Create(f.M00);
            Vector256<float> vFracX = Vector256.Create(f.FracX);
            Vector256<float> vAmp = Vector256.Create(f.Amplitude);
            bool hermite = f.UseHermite;
            bool zm = o > 0;

            Vector256<float> vLx = vRamp;
            for (int v = 0; v < vecs; v++)
            {
                Vector256<float> ux = Fma.MultiplyAdd(vLx, vM00, vFracX);
                Vector256<float> fx = Avx.Floor(ux);
                Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
                Vector256<float> xd0 = Avx.Subtract(ux, fx);
                xd0Vec[v] = xd0;
                xd1Vec[v] = Avx.Subtract(xd0, vOne);
                sxVec[v] = hermite ? SmoothHermite(xd0) : SmoothQuintic(xd0);
                Vector256<int> p0 = Avx2.Add(vBpx, Avx2.MultiplyLow(ix, vPx));
                px0Vec[v] = p0;
                px1Vec[v] = Avx2.Add(p0, vPx);
                vLx = Avx.Add(vLx, vStep8);
            }

            int cachedIy = int.MinValue, cachedIz = int.MinValue;
            for (int z = zStart; z < zStart + zCount; z++)
            {
                float uz = MathF.FusedMultiplyAdd(z * step, f.M22, f.FracZ);
                float fz = MathF.Floor(uz);
                int iz = (int)fz;
                float zd0S = uz - fz;
                float zd1S = zd0S - 1f;
                float szS = FastKernels2.SmoothCurve<ScalarOps2, float, int>(zd0S, hermite);
                Vector256<float> vZd0 = Vector256.Create(zd0S);
                Vector256<float> vZd1 = Vector256.Create(zd1S);
                Vector256<float> vSz = Vector256.Create(szS);
                int pz0 = unchecked(f.BasePrimedZ + iz * PrimeZ);
                int pz1 = unchecked(pz0 + PrimeZ);

                for (int y = 0; y < height; y++)
                {
                    float uy = MathF.FusedMultiplyAdd(y * step, f.M11, f.FracY);
                    float fy = MathF.Floor(uy);
                    int iy = (int)fy;
                    float yd0S = uy - fy;
                    float yd1S = yd0S - 1f;
                    float syS = FastKernels2.SmoothCurve<ScalarOps2, float, int>(yd0S, hermite);
                    Vector256<float> vYd0 = Vector256.Create(yd0S);
                    Vector256<float> vYd1 = Vector256.Create(yd1S);
                    Vector256<float> vSy = Vector256.Create(syS);

                    if (iy != cachedIy || iz != cachedIz)
                    {
                        int py0 = unchecked(f.BasePrimedY + iy * PrimeY);
                        int py1 = unchecked(py0 + PrimeY);
                        Vector256<int> vY0 = Vector256.Create(py0), vY1 = Vector256.Create(py1);
                        Vector256<int> vZ0 = Vector256.Create(pz0), vZ1 = Vector256.Create(pz1);

                        if (iz == cachedIz && iy == cachedIy + 1)
                        {
                            for (int v = 0; v < vecs; v++)
                            {
                                xTerm00[v] = xTerm10[v]; gy00[v] = gy10[v]; gz00[v] = gz10[v];
                                xTerm01[v] = xTerm11[v]; gy01[v] = gy11[v]; gz01[v] = gz11[v];
                                PrecomputeGradEdge(vSeed, px0Vec[v], px1Vec[v], vY1, vZ0, xd0Vec[v], xd1Vec[v], sxVec[v],
                                    out xTerm10[v], out gy10[v], out gz10[v]);
                                PrecomputeGradEdge(vSeed, px0Vec[v], px1Vec[v], vY1, vZ1, xd0Vec[v], xd1Vec[v], sxVec[v],
                                    out xTerm11[v], out gy11[v], out gz11[v]);
                            }
                        }
                        else
                        {
                            for (int v = 0; v < vecs; v++)
                            {
                                PrecomputeGradEdge(vSeed, px0Vec[v], px1Vec[v], vY0, vZ0, xd0Vec[v], xd1Vec[v], sxVec[v],
                                    out xTerm00[v], out gy00[v], out gz00[v]);
                                PrecomputeGradEdge(vSeed, px0Vec[v], px1Vec[v], vY1, vZ0, xd0Vec[v], xd1Vec[v], sxVec[v],
                                    out xTerm10[v], out gy10[v], out gz10[v]);
                                PrecomputeGradEdge(vSeed, px0Vec[v], px1Vec[v], vY0, vZ1, xd0Vec[v], xd1Vec[v], sxVec[v],
                                    out xTerm01[v], out gy01[v], out gz01[v]);
                                PrecomputeGradEdge(vSeed, px0Vec[v], px1Vec[v], vY1, vZ1, xd0Vec[v], xd1Vec[v], sxVec[v],
                                    out xTerm11[v], out gy11[v], out gz11[v]);
                            }
                        }
                        cachedIy = iy;
                        cachedIz = iz;
                    }

                    float* rowPtr = dstBase + ((long)z * height + y) * width;
                    for (int v = 0; v < vecs; v++)
                    {
                        Vector256<float> xf00 = Fma.MultiplyAdd(gy00[v], vYd0, Fma.MultiplyAdd(gz00[v], vZd0, xTerm00[v]));
                        Vector256<float> xf10 = Fma.MultiplyAdd(gy10[v], vYd1, Fma.MultiplyAdd(gz10[v], vZd0, xTerm10[v]));
                        Vector256<float> xf01 = Fma.MultiplyAdd(gy01[v], vYd0, Fma.MultiplyAdd(gz01[v], vZd1, xTerm01[v]));
                        Vector256<float> xf11 = Fma.MultiplyAdd(gy11[v], vYd1, Fma.MultiplyAdd(gz11[v], vZd1, xTerm11[v]));

                        Vector256<float> n = Avx.Multiply(Lerp(Lerp(xf00, xf10, vSy), Lerp(xf01, xf11, vSy), vSz), vScale);
                        n = Shape(n, fractalType, zm);
                        Vector256<float> acc = Avx.LoadVector256(rowPtr + (v << 3));
                        Avx.Store(rowPtr + (v << 3), Fma.MultiplyAdd(n, vAmp, acc));
                    }

                    for (int x = vecs << 3; x < width; x++)
                    {
                        float uxS = MathF.FusedMultiplyAdd(x * step, f.M00, f.FracX);
                        float ns = FastKernels2.SampleGradient3<ScalarOps2, float, int>(
                            f.Seed, f.BasePrimedX, f.BasePrimedY, f.BasePrimedZ, uxS, uy, uz, hermite);
                        ns = FastKernels2.ShapeOctave<ScalarOps2, float, int>(ns, fractalType, zm);
                        rowPtr[x] = MathF.FusedMultiplyAdd(ns, f.Amplitude, rowPtr[x]);
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PrecomputeGradEdge(
        Vector256<int> seed, Vector256<int> x0, Vector256<int> x1,
        Vector256<int> yp, Vector256<int> zp,
        Vector256<float> xd0, Vector256<float> xd1, Vector256<float> sx,
        out Vector256<float> xTerm, out Vector256<float> gyLerp, out Vector256<float> gzLerp)
    {
        Vector256<int> h0 = Hash3(seed, x0, yp, zp);
        Vector256<int> h1 = Hash3(seed, x1, yp, zp);
        Vector256<float> one = Vector256.Create(1f);

        xTerm = Lerp(FlipSign(xd0, h0), FlipSign(xd1, h1), sx);
        gyLerp = Lerp(FlipSign(one, Avx2.ShiftLeftLogical(h0, 1)), FlipSign(one, Avx2.ShiftLeftLogical(h1, 1)), sx);
        gzLerp = Lerp(FlipSign(one, Avx2.ShiftLeftLogical(h0, 2)), FlipSign(one, Avx2.ShiftLeftLogical(h1, 2)), sx);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Brick64ZVec(float bz0, float vStep)
    {
        Vector128<float> z4 = Fma.MultiplyAdd(
            Vector128.Create(0f, 1f, 2f, 3f), Vector128.Create(vStep), Vector128.Create(bz0));
        return Vector256.Create(z4, z4);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Brick64YLoVec(float by0, float vStep) =>
        Vector256.Create(Vector128.Create(by0), Vector128.Create(by0 + vStep));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Brick64YHiVec(float by0, float vStep) =>
        Vector256.Create(Vector128.Create(by0 + vStep * 2f), Vector128.Create(by0 + vStep * 3f));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> LoadBroadcast128(float* ptr) =>
        Avx.BroadcastVector128ToVector256(ptr);

    /// <summary>
    /// Evaluates all octaves of an unconditional affine-folded 3D Simplex noise node across an entire 4x4x4 brick
    /// (64 voxels in <c>(bx&lt;&lt;4)|(by&lt;&lt;2)|bz</c> layout) in one call with minimal YMM register pressure.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void EvalSimplex3NodeBrick64(
        Procedural.GraphOctaveTemplate* templates,
        Procedural.OctaveOrigin* origins,
        int octaveCount,
        float bx0, float by0, float bz0, float vStep,
        float* dst64)
    {
        for (int o = 0; o < octaveCount; o++)
        {
            ref readonly var t = ref templates[o];
            ref readonly var orig = ref origins[o];

            int seed = t.Seed;
            int bpx = orig.BasePx;
            int bpy = orig.BasePy;
            int bpz = orig.BasePz;
            float m00 = t.M00, m01 = t.M01, m02 = t.M02;
            float m10 = t.M10, m11 = t.M11, m12 = t.M12;
            float m20 = t.M20, m21 = t.M21, m22 = t.M22;
            float fracX = orig.FracX, fracY = orig.FracY, fracZ = orig.FracZ;
            float amp = t.Amplitude;
            FractalType2 ft = t.FractalType;
            bool zm = t.ZeroMeanSub;
            bool accum = o > 0;
            bool unitAmp = amp == 1f;

            for (int yHalf = 0; yHalf < 2; yHalf++)
            {
                Vector256<float> vz = Brick64ZVec(bz0, vStep);
                Vector256<float> vy = yHalf == 0 ? Brick64YLoVec(by0, vStep) : Brick64YHiVec(by0, vStep);
                Vector256<float> yzX = Fma.MultiplyAdd(vy, Vector256.Create(m01), Fma.MultiplyAdd(vz, Vector256.Create(m02), Vector256.Create(fracX)));
                Vector256<float> yzY = Fma.MultiplyAdd(vy, Vector256.Create(m11), Fma.MultiplyAdd(vz, Vector256.Create(m12), Vector256.Create(fracY)));
                Vector256<float> yzZ = Fma.MultiplyAdd(vy, Vector256.Create(m21), Fma.MultiplyAdd(vz, Vector256.Create(m22), Vector256.Create(fracZ)));

                float xCur = bx0;
                float* pOut = dst64 + (yHalf << 3);
                for (int bx = 0; bx < 4; bx++)
                {
                    Vector256<float> vx = Vector256.Create(xCur);
                    Vector256<float> xs = Fma.MultiplyAdd(vx, Vector256.Create(m00), yzX);
                    Vector256<float> ys = Fma.MultiplyAdd(vx, Vector256.Create(m10), yzY);
                    Vector256<float> zs = Fma.MultiplyAdd(vx, Vector256.Create(m20), yzZ);

                    Vector256<float> fi = Avx.Floor(xs);
                    Vector256<float> fj = Avx.Floor(ys);
                    Vector256<float> fk = Avx.Floor(zs);
                    Vector256<int> i = Avx.ConvertToVector256Int32WithTruncation(fi);
                    Vector256<int> j = Avx.ConvertToVector256Int32WithTruncation(fj);
                    Vector256<int> k = Avx.ConvertToVector256Int32WithTruncation(fk);

                    Vector256<float> xi = Avx.Subtract(xs, fi);
                    Vector256<float> yi = Avx.Subtract(ys, fj);
                    Vector256<float> zi = Avx.Subtract(zs, fk);
                    Vector256<float> s = Avx.Multiply(Avx.Add(Avx.Add(xi, yi), zi), Vector256.Create(G3));

                    Vector256<float> x0 = Avx.Subtract(xi, s);
                    Vector256<float> y0 = Avx.Subtract(yi, s);
                    Vector256<float> z0 = Avx.Subtract(zi, s);

                    Vector256<float> xGeY = Avx.CompareGreaterThanOrEqual(x0, y0);
                    Vector256<float> yGeZ = Avx.CompareGreaterThanOrEqual(y0, z0);
                    Vector256<float> xGeZ = Avx.CompareGreaterThanOrEqual(x0, z0);

                    Vector256<float> allOnes = Vector256.Create(-1).AsSingle();
                    Vector256<float> i1m = Avx.And(xGeY, xGeZ);
                    Vector256<float> j1m = Avx.AndNot(xGeY, yGeZ);
                    Vector256<float> k1m = Avx.Xor(Avx.Or(i1m, j1m), allOnes);

                    Vector256<float> i2m = Avx.Or(xGeY, xGeZ);
                    Vector256<float> j2m = Avx.Or(Avx.Xor(xGeY, allOnes), yGeZ);
                    Vector256<float> k2m = Avx.Or(Avx.Xor(xGeZ, allOnes), Avx.Xor(yGeZ, allOnes));

                    Vector256<int> vSeed = Vector256.Create(seed);
                    Vector256<int> vPx = Vector256.Create(PrimeX);
                    Vector256<int> vPy = Vector256.Create(PrimeY);
                    Vector256<int> vPz = Vector256.Create(PrimeZ);
                    Vector256<int> p0x = Avx2.Add(Vector256.Create(bpx), Avx2.MultiplyLow(i, vPx));
                    Vector256<int> p0y = Avx2.Add(Vector256.Create(bpy), Avx2.MultiplyLow(j, vPy));
                    Vector256<int> p0z = Avx2.Add(Vector256.Create(bpz), Avx2.MultiplyLow(k, vPz));

                    // Sequential corner accumulation: keeps peak live YMMs <= 10 instead of holding x1..z3 across all 4 corners!
                    Vector256<float> acc = SimplexCorner3(vSeed, p0x, p0y, p0z, x0, y0, z0);

                    Vector256<float> one = Vector256.Create(1f);
                    Vector256<float> g3 = Vector256.Create(G3);
                    acc = Avx.Add(acc, SimplexCorner3(vSeed,
                        Avx2.Add(p0x, Avx2.And(i1m.AsInt32(), vPx)),
                        Avx2.Add(p0y, Avx2.And(j1m.AsInt32(), vPy)),
                        Avx2.Add(p0z, Avx2.And(k1m.AsInt32(), vPz)),
                        Avx.Add(Avx.Subtract(x0, Avx.And(i1m, one)), g3),
                        Avx.Add(Avx.Subtract(y0, Avx.And(j1m, one)), g3),
                        Avx.Add(Avx.Subtract(z0, Avx.And(k1m, one)), g3)));

                    Vector256<float> g3_2 = Vector256.Create(2f * G3);
                    acc = Avx.Add(acc, SimplexCorner3(vSeed,
                        Avx2.Add(p0x, Avx2.And(i2m.AsInt32(), vPx)),
                        Avx2.Add(p0y, Avx2.And(j2m.AsInt32(), vPy)),
                        Avx2.Add(p0z, Avx2.And(k2m.AsInt32(), vPz)),
                        Avx.Add(Avx.Subtract(x0, Avx.And(i2m, one)), g3_2),
                        Avx.Add(Avx.Subtract(y0, Avx.And(j2m, one)), g3_2),
                        Avx.Add(Avx.Subtract(z0, Avx.And(k2m, one)), g3_2)));

                    Vector256<float> step3 = Vector256.Create(3f * G3 - 1f);
                    acc = Avx.Add(acc, SimplexCorner3(vSeed,
                        Avx2.Add(p0x, vPx), Avx2.Add(p0y, vPy), Avx2.Add(p0z, vPz),
                        Avx.Add(x0, step3), Avx.Add(y0, step3), Avx.Add(z0, step3)));

                    Vector256<float> n = Avx.Multiply(acc, Vector256.Create(SimplexScale3D));
                    if (ft != FractalType2.None && ft != FractalType2.FBm)
                        n = Shape(n, ft, zm);

                    if (!accum)
                        Avx.Store(pOut, unitAmp ? n : Avx.Multiply(n, Vector256.Create(amp)));
                    else
                        Avx.Store(pOut, Fma.MultiplyAdd(n, Vector256.Create(amp), Avx.LoadVector256(pOut)));

                    xCur += vStep;
                    pOut += 16;
                }
            }
        }
    }

    // =========================================================================
    // 8-Wide AVX2+FMA Analytical Derivatives & Batch Interval Noise Bounds
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SmoothCurveWithDeriv(
        Vector256<float> t, bool useHermite, out Vector256<float> u, out Vector256<float> du)
    {
        Vector256<float> t2 = Avx.Multiply(t, t);
        if (useHermite)
        {
            u = Avx.Multiply(t2, Fma.MultiplyAddNegated(t, Vector256.Create(2f), Vector256.Create(3f)));
            du = Avx.Multiply(Vector256.Create(6f), Avx.Subtract(t, t2));
            return;
        }
        Vector256<float> poly = Fma.MultiplyAdd(t, Fma.MultiplyAdd(t, Vector256.Create(6f), Vector256.Create(-15f)), Vector256.Create(10f));
        u = Avx.Multiply(Avx.Multiply(t2, t), poly);
        du = Avx.Multiply(Avx.Multiply(Vector256.Create(30f), t2), Fma.MultiplyAdd(t, Avx.Subtract(t, Vector256.Create(2f)), Vector256.Create(1f)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GradVecAndDot3(
        Vector256<int> seed, Vector256<int> xp, Vector256<int> yp, Vector256<int> zp,
        Vector256<float> xd, Vector256<float> yd, Vector256<float> zd,
        out Vector256<float> gx, out Vector256<float> gy, out Vector256<float> gz, out Vector256<float> dot)
    {
        Vector256<int> h = Hash3(seed, xp, yp, zp);
        Vector256<int> h1 = Avx2.ShiftLeftLogical(h, 1);
        Vector256<int> h2 = Avx2.ShiftLeftLogical(h, 2);
        Vector256<float> one = Vector256.Create(1f);
        gx = FlipSign(one, h);
        gy = FlipSign(one, h1);
        gz = FlipSign(one, h2);
        dot = Avx.Add(Avx.Add(FlipSign(xd, h), FlipSign(yd, h1)), FlipSign(zd, h2));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SampleGradient3WithDeriv(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy, Vector256<int> bpz,
        Vector256<float> ux, Vector256<float> uy, Vector256<float> uz, bool useHermite,
        out Vector256<float> value, out Vector256<float> dlx, out Vector256<float> dly, out Vector256<float> dlz)
    {
        Vector256<float> fx = Avx.Floor(ux);
        Vector256<float> fy = Avx.Floor(uy);
        Vector256<float> fz = Avx.Floor(uz);
        Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
        Vector256<int> iy = Avx.ConvertToVector256Int32WithTruncation(fy);
        Vector256<int> iz = Avx.ConvertToVector256Int32WithTruncation(fz);

        Vector256<float> xd0 = Avx.Subtract(ux, fx);
        Vector256<float> yd0 = Avx.Subtract(uy, fy);
        Vector256<float> zd0 = Avx.Subtract(uz, fz);
        Vector256<float> one = Vector256.Create(1f);
        Vector256<float> xd1 = Avx.Subtract(xd0, one);
        Vector256<float> yd1 = Avx.Subtract(yd0, one);
        Vector256<float> zd1 = Avx.Subtract(zd0, one);

        SmoothCurveWithDeriv(xd0, useHermite, out var sx, out var dsx);
        SmoothCurveWithDeriv(yd0, useHermite, out var sy, out var dsy);
        SmoothCurveWithDeriv(zd0, useHermite, out var sz, out var dsz);

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> pz = Vector256.Create(PrimeZ);
        Vector256<int> x0 = Avx2.Add(bpx, Avx2.MultiplyLow(ix, px));
        Vector256<int> y0 = Avx2.Add(bpy, Avx2.MultiplyLow(iy, py));
        Vector256<int> z0 = Avx2.Add(bpz, Avx2.MultiplyLow(iz, pz));
        Vector256<int> x1 = Avx2.Add(x0, px);
        Vector256<int> y1 = Avx2.Add(y0, py);
        Vector256<int> z1 = Avx2.Add(z0, pz);

        GradVecAndDot3(seed, x0, y0, z0, xd0, yd0, zd0, out var gx000, out var gy000, out var gz000, out var c000);
        GradVecAndDot3(seed, x1, y0, z0, xd1, yd0, zd0, out var gx100, out var gy100, out var gz100, out var c100);
        Vector256<float> dc00 = Avx.Subtract(c100, c000);
        Vector256<float> xf00 = Fma.MultiplyAdd(sx, dc00, c000);
        Vector256<float> gx00 = Lerp(gx000, gx100, sx);
        Vector256<float> gy00 = Lerp(gy000, gy100, sx);
        Vector256<float> gz00 = Lerp(gz000, gz100, sx);

        GradVecAndDot3(seed, x0, y1, z0, xd0, yd1, zd0, out var gx010, out var gy010, out var gz010, out var c010);
        GradVecAndDot3(seed, x1, y1, z0, xd1, yd1, zd0, out var gx110, out var gy110, out var gz110, out var c110);
        Vector256<float> dc10 = Avx.Subtract(c110, c010);
        Vector256<float> xf10 = Fma.MultiplyAdd(sx, dc10, c010);
        Vector256<float> dy0 = Avx.Subtract(xf10, xf00);
        Vector256<float> yf0 = Fma.MultiplyAdd(sy, dy0, xf00);
        Vector256<float> dcx0 = Lerp(dc00, dc10, sy);
        Vector256<float> gx0 = Lerp(gx00, Lerp(gx010, gx110, sx), sy);
        Vector256<float> gy0 = Lerp(gy00, Lerp(gy010, gy110, sx), sy);
        Vector256<float> gz0 = Lerp(gz00, Lerp(gz010, gz110, sx), sy);

        GradVecAndDot3(seed, x0, y0, z1, xd0, yd0, zd1, out var gx001, out var gy001, out var gz001, out var c001);
        GradVecAndDot3(seed, x1, y0, z1, xd1, yd0, zd1, out var gx101, out var gy101, out var gz101, out var c101);
        Vector256<float> dc01 = Avx.Subtract(c101, c001);
        Vector256<float> xf01 = Fma.MultiplyAdd(sx, dc01, c001);
        Vector256<float> gx01 = Lerp(gx001, gx101, sx);
        Vector256<float> gy01 = Lerp(gy001, gy101, sx);
        Vector256<float> gz01 = Lerp(gz001, gz101, sx);

        GradVecAndDot3(seed, x0, y1, z1, xd0, yd1, zd1, out var gx011, out var gy011, out var gz011, out var c011);
        GradVecAndDot3(seed, x1, y1, z1, xd1, yd1, zd1, out var gx111, out var gy111, out var gz111, out var c111);
        Vector256<float> dc11 = Avx.Subtract(c111, c011);
        Vector256<float> xf11 = Fma.MultiplyAdd(sx, dc11, c011);
        Vector256<float> dy1 = Avx.Subtract(xf11, xf01);
        Vector256<float> yf1 = Fma.MultiplyAdd(sy, dy1, xf01);
        Vector256<float> dcx1 = Lerp(dc01, dc11, sy);
        Vector256<float> gx1 = Lerp(gx01, Lerp(gx011, gx111, sx), sy);
        Vector256<float> gy1 = Lerp(gy01, Lerp(gy011, gy111, sx), sy);
        Vector256<float> gz1 = Lerp(gz01, Lerp(gz011, gz111, sx), sy);

        Vector256<float> dz = Avx.Subtract(yf1, yf0);
        Vector256<float> scale = Vector256.Create(GradScale3D);
        value = Avx.Multiply(Fma.MultiplyAdd(sz, dz, yf0), scale);
        dlx = Avx.Multiply(Fma.MultiplyAdd(dsx, Lerp(dcx0, dcx1, sz), Lerp(gx0, gx1, sz)), scale);
        dly = Avx.Multiply(Fma.MultiplyAdd(dsy, Lerp(dy0, dy1, sz), Lerp(gy0, gy1, sz)), scale);
        dlz = Avx.Multiply(Fma.MultiplyAdd(dsz, dz, Lerp(gz0, gz1, sz)), scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SampleValue3WithDeriv(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy, Vector256<int> bpz,
        Vector256<float> ux, Vector256<float> uy, Vector256<float> uz,
        out Vector256<float> value, out Vector256<float> dlx, out Vector256<float> dly, out Vector256<float> dlz)
    {
        Vector256<float> fx = Avx.Floor(ux);
        Vector256<float> fy = Avx.Floor(uy);
        Vector256<float> fz = Avx.Floor(uz);
        Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx);
        Vector256<int> iy = Avx.ConvertToVector256Int32WithTruncation(fy);
        Vector256<int> iz = Avx.ConvertToVector256Int32WithTruncation(fz);

        SmoothCurveWithDeriv(Avx.Subtract(ux, fx), useHermite: true, out var sx, out var dsx);
        SmoothCurveWithDeriv(Avx.Subtract(uy, fy), useHermite: true, out var sy, out var dsy);
        SmoothCurveWithDeriv(Avx.Subtract(uz, fz), useHermite: true, out var sz, out var dsz);

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> pz = Vector256.Create(PrimeZ);
        Vector256<int> x0 = Avx2.Add(bpx, Avx2.MultiplyLow(ix, px));
        Vector256<int> y0 = Avx2.Add(bpy, Avx2.MultiplyLow(iy, py));
        Vector256<int> z0 = Avx2.Add(bpz, Avx2.MultiplyLow(iz, pz));
        Vector256<int> x1 = Avx2.Add(x0, px);
        Vector256<int> y1 = Avx2.Add(y0, py);
        Vector256<int> z1 = Avx2.Add(z0, pz);
        Vector256<float> sc = Vector256.Create(IntToUnit);

        Vector256<float> v000 = Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x0, y0, z0)), sc);
        Vector256<float> v100 = Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x1, y0, z0)), sc);
        Vector256<float> dx00 = Avx.Subtract(v100, v000);
        Vector256<float> xf00 = Fma.MultiplyAdd(sx, dx00, v000);

        Vector256<float> v010 = Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x0, y1, z0)), sc);
        Vector256<float> v110 = Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x1, y1, z0)), sc);
        Vector256<float> dx10 = Avx.Subtract(v110, v010);
        Vector256<float> xf10 = Fma.MultiplyAdd(sx, dx10, v010);
        Vector256<float> dy0 = Avx.Subtract(xf10, xf00);
        Vector256<float> yf0 = Fma.MultiplyAdd(sy, dy0, xf00);
        Vector256<float> dcx0 = Lerp(dx00, dx10, sy);

        Vector256<float> v001 = Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x0, y0, z1)), sc);
        Vector256<float> v101 = Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x1, y0, z1)), sc);
        Vector256<float> dx01 = Avx.Subtract(v101, v001);
        Vector256<float> xf01 = Fma.MultiplyAdd(sx, dx01, v001);

        Vector256<float> v011 = Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x0, y1, z1)), sc);
        Vector256<float> v111 = Avx.Multiply(Avx.ConvertToVector256Single(Hash3(seed, x1, y1, z1)), sc);
        Vector256<float> dx11 = Avx.Subtract(v111, v011);
        Vector256<float> xf11 = Fma.MultiplyAdd(sx, dx11, v011);
        Vector256<float> dy1 = Avx.Subtract(xf11, xf01);
        Vector256<float> yf1 = Fma.MultiplyAdd(sy, dy1, xf01);
        Vector256<float> dcx1 = Lerp(dx01, dx11, sy);

        Vector256<float> dz = Avx.Subtract(yf1, yf0);
        value = Fma.MultiplyAdd(sz, dz, yf0);
        dlx = Avx.Multiply(dsx, Lerp(dcx0, dcx1, sz));
        dly = Avx.Multiply(dsy, Lerp(dy0, dy1, sz));
        dlz = Avx.Multiply(dsz, dz);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SimplexCorner3Deriv(
        Vector256<int> seed, Vector256<int> xp, Vector256<int> yp, Vector256<int> zp,
        Vector256<float> qx, Vector256<float> qy, Vector256<float> qz,
        ref Vector256<float> val, ref Vector256<float> dx, ref Vector256<float> dy, ref Vector256<float> dz)
    {
        Vector256<float> a = Avx.Max(Vector256<float>.Zero,
            Fma.MultiplyAddNegated(qz, qz, Fma.MultiplyAddNegated(qy, qy, Fma.MultiplyAddNegated(qx, qx, Vector256.Create(0.5f)))));
        Vector256<float> a2 = Avx.Multiply(a, a);
        Vector256<float> a3 = Avx.Multiply(a2, a);
        GradVecAndDot3(seed, xp, yp, zp, qx, qy, qz, out var gx, out var gy, out var gz, out var dot);
        val = Fma.MultiplyAdd(a3, dot, val);
        Vector256<float> k = Avx.Multiply(Vector256.Create(-6f), Avx.Multiply(a2, dot));
        dx = Fma.MultiplyAdd(a3, gx, Fma.MultiplyAdd(k, qx, dx));
        dy = Fma.MultiplyAdd(a3, gy, Fma.MultiplyAdd(k, qy, dy));
        dz = Fma.MultiplyAdd(a3, gz, Fma.MultiplyAdd(k, qz, dz));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SampleSimplex3WithDeriv(
        Vector256<int> seed, Vector256<int> bpx, Vector256<int> bpy, Vector256<int> bpz,
        Vector256<float> xs, Vector256<float> ys, Vector256<float> zs,
        out Vector256<float> value, out Vector256<float> dlx, out Vector256<float> dly, out Vector256<float> dlz)
    {
        Vector256<float> fi = Avx.Floor(xs);
        Vector256<float> fj = Avx.Floor(ys);
        Vector256<float> fk = Avx.Floor(zs);
        Vector256<int> i = Avx.ConvertToVector256Int32WithTruncation(fi);
        Vector256<int> j = Avx.ConvertToVector256Int32WithTruncation(fj);
        Vector256<int> k = Avx.ConvertToVector256Int32WithTruncation(fk);

        Vector256<float> xi = Avx.Subtract(xs, fi);
        Vector256<float> yi = Avx.Subtract(ys, fj);
        Vector256<float> zi = Avx.Subtract(zs, fk);
        Vector256<float> g3 = Vector256.Create(G3);
        Vector256<float> t = Avx.Multiply(Avx.Add(Avx.Add(xi, yi), zi), g3);

        Vector256<float> x0 = Avx.Subtract(xi, t);
        Vector256<float> y0 = Avx.Subtract(yi, t);
        Vector256<float> z0 = Avx.Subtract(zi, t);

        Vector256<float> xGeY = Avx.CompareGreaterThanOrEqual(x0, y0);
        Vector256<float> yGeZ = Avx.CompareGreaterThanOrEqual(y0, z0);
        Vector256<float> xGeZ = Avx.CompareGreaterThanOrEqual(x0, z0);

        Vector256<float> allOnes = Vector256.Create(-1).AsSingle();
        Vector256<float> i1m = Avx.And(xGeY, xGeZ);
        Vector256<float> j1m = Avx.AndNot(xGeY, yGeZ);
        Vector256<float> k1m = Avx.Xor(Avx.Or(i1m, j1m), allOnes);

        Vector256<float> i2m = Avx.Or(xGeY, xGeZ);
        Vector256<float> j2m = Avx.Or(Avx.Xor(xGeY, allOnes), yGeZ);
        Vector256<float> k2m = Avx.Or(Avx.Xor(xGeZ, allOnes), Avx.Xor(yGeZ, allOnes));

        Vector256<int> px = Vector256.Create(PrimeX);
        Vector256<int> py = Vector256.Create(PrimeY);
        Vector256<int> pz = Vector256.Create(PrimeZ);
        Vector256<int> p0x = Avx2.Add(bpx, Avx2.MultiplyLow(i, px));
        Vector256<int> p0y = Avx2.Add(bpy, Avx2.MultiplyLow(j, py));
        Vector256<int> p0z = Avx2.Add(bpz, Avx2.MultiplyLow(k, pz));

        Vector256<float> val = Vector256<float>.Zero, dx = Vector256<float>.Zero, dy = Vector256<float>.Zero, dz = Vector256<float>.Zero;
        SimplexCorner3Deriv(seed, p0x, p0y, p0z, x0, y0, z0, ref val, ref dx, ref dy, ref dz);

        Vector256<float> one = Vector256.Create(1f);
        SimplexCorner3Deriv(seed,
            Avx2.Add(p0x, Avx2.And(i1m.AsInt32(), px)),
            Avx2.Add(p0y, Avx2.And(j1m.AsInt32(), py)),
            Avx2.Add(p0z, Avx2.And(k1m.AsInt32(), pz)),
            Avx.Add(Avx.Subtract(x0, Avx.And(i1m, one)), g3),
            Avx.Add(Avx.Subtract(y0, Avx.And(j1m, one)), g3),
            Avx.Add(Avx.Subtract(z0, Avx.And(k1m, one)), g3),
            ref val, ref dx, ref dy, ref dz);

        Vector256<float> g3_2 = Vector256.Create(2f * G3);
        SimplexCorner3Deriv(seed,
            Avx2.Add(p0x, Avx2.And(i2m.AsInt32(), px)),
            Avx2.Add(p0y, Avx2.And(j2m.AsInt32(), py)),
            Avx2.Add(p0z, Avx2.And(k2m.AsInt32(), pz)),
            Avx.Add(Avx.Subtract(x0, Avx.And(i2m, one)), g3_2),
            Avx.Add(Avx.Subtract(y0, Avx.And(j2m, one)), g3_2),
            Avx.Add(Avx.Subtract(z0, Avx.And(k2m, one)), g3_2),
            ref val, ref dx, ref dy, ref dz);

        Vector256<float> step3 = Vector256.Create(3f * G3 - 1f);
        SimplexCorner3Deriv(seed,
            Avx2.Add(p0x, px), Avx2.Add(p0y, py), Avx2.Add(p0z, pz),
            Avx.Add(x0, step3), Avx.Add(y0, step3), Avx.Add(z0, step3),
            ref val, ref dx, ref dy, ref dz);

        Vector256<float> unskew = Avx.Multiply(Avx.Add(Avx.Add(dx, dy), dz), g3);
        Vector256<float> sc = Vector256.Create(SimplexScale3D);
        value = Avx.Multiply(val, sc);
        dlx = Avx.Multiply(Avx.Subtract(dx, unskew), sc);
        dly = Avx.Multiply(Avx.Subtract(dy, unskew), sc);
        dlz = Avx.Multiply(Avx.Subtract(dz, unskew), sc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateShapedIntervalAvx2(
        Vector256<float> rawLo, Vector256<float> rawHi,
        FractalType2 ft, bool zm, float octAmp,
        ref Vector256<float> totLo, ref Vector256<float> totHi)
    {
        Vector256<float> sLo, sHi;
        if (ft == FractalType2.Ridged)
        {
            Vector256<float> zero = Vector256<float>.Zero;
            Vector256<float> sign = Vector256.Create(-0.0f);
            Vector256<float> hasZero = Avx.And(Avx.CompareLessThanOrEqual(rawLo, zero), Avx.CompareGreaterThanOrEqual(rawHi, zero));
            Vector256<float> aLo = Avx.AndNot(sign, rawLo);
            Vector256<float> aHi = Avx.AndNot(sign, rawHi);
            Vector256<float> absLo = Avx.AndNot(hasZero, Avx.Min(aLo, aHi));
            Vector256<float> absHi = Avx.Max(aLo, aHi);
            Vector256<float> c = Vector256.Create(zm ? (1f - FastKernels2.RidgedZeroMeanBias) : 1f);
            Vector256<float> two = Vector256.Create(2f);
            sLo = Fma.MultiplyAddNegated(absHi, two, c);
            sHi = Fma.MultiplyAddNegated(absLo, two, c);
        }
        else if (ft == FractalType2.Billow)
        {
            Vector256<float> zero = Vector256<float>.Zero;
            Vector256<float> sign = Vector256.Create(-0.0f);
            Vector256<float> hasZero = Avx.And(Avx.CompareLessThanOrEqual(rawLo, zero), Avx.CompareGreaterThanOrEqual(rawHi, zero));
            Vector256<float> aLo = Avx.AndNot(sign, rawLo);
            Vector256<float> aHi = Avx.AndNot(sign, rawHi);
            Vector256<float> absLo = Avx.AndNot(hasZero, Avx.Min(aLo, aHi));
            Vector256<float> absHi = Avx.Max(aLo, aHi);
            Vector256<float> c = Vector256.Create(zm ? (-1f + FastKernels2.RidgedZeroMeanBias) : -1f);
            Vector256<float> two = Vector256.Create(2f);
            sLo = Fma.MultiplyAdd(absLo, two, c);
            sHi = Fma.MultiplyAdd(absHi, two, c);
        }
        else
        {
            sLo = rawLo;
            sHi = rawHi;
        }

        Vector256<float> vAmp = Vector256.Create(octAmp);
        if (octAmp >= 0f)
        {
            totLo = Fma.MultiplyAdd(sLo, vAmp, totLo);
            totHi = Fma.MultiplyAdd(sHi, vAmp, totHi);
        }
        else
        {
            totLo = Fma.MultiplyAdd(sHi, vAmp, totLo);
            totHi = Fma.MultiplyAdd(sLo, vAmp, totHi);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void EvalIntervalGrad3Affine8(
        Procedural.GraphOctaveTemplate* templates,
        Procedural.OctaveOrigin* origins,
        int octaveCount,
        Vector256<float> cx, Vector256<float> cy, Vector256<float> cz,
        float halfExtent,
        out Vector256<float> outLo, out Vector256<float> outHi)
    {
        if (octaveCount <= 0) { outLo = Vector256<float>.Zero; outHi = Vector256<float>.Zero; return; }
        FractalType2 fractalType = templates[0].FractalType;
        float hardAmp = FastKernels2.HardMaxAmplitude3D(NoiseType2.Gradient);
        float hardLip = FastKernels2.HardLipschitz3D(NoiseType2.Gradient);
        const float halfHessian = 32.0f;

        float constLo = 0f, constHi = 0f;
        bool anyVec = false;
        Vector256<float> totLo = Vector256<float>.Zero;
        Vector256<float> totHi = Vector256<float>.Zero;

        for (int o = 0; o < octaveCount; o++)
        {
            ref readonly var t = ref templates[o];
            ref readonly var orig = ref origins[o];

            float dp0 = (MathF.Abs(t.Pre00) + MathF.Abs(t.Pre01) + MathF.Abs(t.Pre02)) * halfExtent;
            float dp1 = (MathF.Abs(t.Pre10) + MathF.Abs(t.Pre11) + MathF.Abs(t.Pre12)) * halfExtent;
            float dp2 = (MathF.Abs(t.Pre20) + MathF.Abs(t.Pre21) + MathF.Abs(t.Pre22)) * halfExtent;
            float rLat2 = dp0 * dp0 + dp1 * dp1 + dp2 * dp2;
            float lipSwing = hardLip * MathF.Sqrt(rLat2);
            float quadRem = halfHessian * rLat2;

            if (lipSwing >= hardAmp && quadRem >= 0.45f * hardAmp)
            {
                var shaped = Procedural.CompiledGraph2.ShapeUnshapedInterval(
                    new FloatInterval(-hardAmp, hardAmp), fractalType, t.ZeroMeanSub, t.Amplitude);
                constLo += shaped.Min;
                constHi += shaped.Max;
                continue;
            }

            anyVec = true;
            Vector256<float> ux = Fma.MultiplyAdd(cx, Vector256.Create(t.M00),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M01),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M02), Vector256.Create(orig.FracX))));
            Vector256<float> uy = Fma.MultiplyAdd(cx, Vector256.Create(t.M10),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M11),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M12), Vector256.Create(orig.FracY))));
            Vector256<float> uz = Fma.MultiplyAdd(cx, Vector256.Create(t.M20),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M21),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M22), Vector256.Create(orig.FracZ))));

            Vector256<int> vSeed = Vector256.Create(t.Seed);
            Vector256<int> vBpx = Vector256.Create(orig.BasePx);
            Vector256<int> vBpy = Vector256.Create(orig.BasePy);
            Vector256<int> vBpz = Vector256.Create(orig.BasePz);

            Vector256<float> cVal, swing;
            if (quadRem < 0.45f * hardAmp)
            {
                SampleGradient3WithDeriv(vSeed, vBpx, vBpy, vBpz, ux, uy, uz, t.UseHermite, out cVal, out var dlx, out var dly, out var dlz);
                Vector256<float> wx = Fma.MultiplyAdd(dlx, Vector256.Create(t.M00),
                    Fma.MultiplyAdd(dly, Vector256.Create(t.M10), Avx.Multiply(dlz, Vector256.Create(t.M20))));
                Vector256<float> wy = Fma.MultiplyAdd(dlx, Vector256.Create(t.M01),
                    Fma.MultiplyAdd(dly, Vector256.Create(t.M11), Avx.Multiply(dlz, Vector256.Create(t.M21))));
                Vector256<float> wz = Fma.MultiplyAdd(dlx, Vector256.Create(t.M02),
                    Fma.MultiplyAdd(dly, Vector256.Create(t.M12), Avx.Multiply(dlz, Vector256.Create(t.M22))));
                Vector256<float> vSign = Vector256.Create(-0.0f);
                Vector256<float> gradL1 = Avx.Add(Avx.Add(Avx.AndNot(vSign, wx), Avx.AndNot(vSign, wy)), Avx.AndNot(vSign, wz));
                swing = Avx.Min(Vector256.Create(lipSwing), Fma.MultiplyAdd(gradL1, Vector256.Create(halfExtent), Vector256.Create(quadRem)));
            }
            else
            {
                cVal = SampleGradient3(vSeed, vBpx, vBpy, vBpz, ux, uy, uz, t.UseHermite);
                swing = Vector256.Create(lipSwing);
            }

            Vector256<float> rawLo = Avx.Max(Vector256.Create(-hardAmp), Avx.Subtract(cVal, swing));
            Vector256<float> rawHi = Avx.Min(Vector256.Create(hardAmp), Avx.Add(cVal, swing));
            AccumulateShapedIntervalAvx2(rawLo, rawHi, fractalType, t.ZeroMeanSub, t.Amplitude, ref totLo, ref totHi);
        }

        FinalizeIntervalBounds8(anyVec, constLo, constHi, totLo, totHi, out outLo, out outHi);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void EvalIntervalSimplex3Affine8(
        Procedural.GraphOctaveTemplate* templates,
        Procedural.OctaveOrigin* origins,
        int octaveCount,
        Vector256<float> cx, Vector256<float> cy, Vector256<float> cz,
        float halfExtent,
        out Vector256<float> outLo, out Vector256<float> outHi)
    {
        if (octaveCount <= 0) { outLo = Vector256<float>.Zero; outHi = Vector256<float>.Zero; return; }
        FractalType2 fractalType = templates[0].FractalType;
        float hardAmp = FastKernels2.HardMaxAmplitude3D(NoiseType2.Simplex);
        float hardLip = FastKernels2.HardLipschitz3D(NoiseType2.Simplex);
        const float halfHessian = 44.0f;

        float constLo = 0f, constHi = 0f;
        bool anyVec = false;
        Vector256<float> totLo = Vector256<float>.Zero;
        Vector256<float> totHi = Vector256<float>.Zero;

        for (int o = 0; o < octaveCount; o++)
        {
            ref readonly var t = ref templates[o];
            ref readonly var orig = ref origins[o];

            float dp0 = (MathF.Abs(t.Pre00) + MathF.Abs(t.Pre01) + MathF.Abs(t.Pre02)) * halfExtent;
            float dp1 = (MathF.Abs(t.Pre10) + MathF.Abs(t.Pre11) + MathF.Abs(t.Pre12)) * halfExtent;
            float dp2 = (MathF.Abs(t.Pre20) + MathF.Abs(t.Pre21) + MathF.Abs(t.Pre22)) * halfExtent;
            float rLat2 = dp0 * dp0 + dp1 * dp1 + dp2 * dp2;
            float lipSwing = hardLip * MathF.Sqrt(rLat2);
            float quadRem = halfHessian * rLat2;

            if (lipSwing >= hardAmp && quadRem >= 0.45f * hardAmp)
            {
                var shaped = Procedural.CompiledGraph2.ShapeUnshapedInterval(
                    new FloatInterval(-hardAmp, hardAmp), fractalType, t.ZeroMeanSub, t.Amplitude);
                constLo += shaped.Min;
                constHi += shaped.Max;
                continue;
            }

            anyVec = true;
            Vector256<float> ux = Fma.MultiplyAdd(cx, Vector256.Create(t.M00),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M01),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M02), Vector256.Create(orig.FracX))));
            Vector256<float> uy = Fma.MultiplyAdd(cx, Vector256.Create(t.M10),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M11),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M12), Vector256.Create(orig.FracY))));
            Vector256<float> uz = Fma.MultiplyAdd(cx, Vector256.Create(t.M20),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M21),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M22), Vector256.Create(orig.FracZ))));

            Vector256<int> vSeed = Vector256.Create(t.Seed);
            Vector256<int> vBpx = Vector256.Create(orig.BasePx);
            Vector256<int> vBpy = Vector256.Create(orig.BasePy);
            Vector256<int> vBpz = Vector256.Create(orig.BasePz);

            Vector256<float> cVal, swing;
            if (quadRem < 0.45f * hardAmp)
            {
                SampleSimplex3WithDeriv(vSeed, vBpx, vBpy, vBpz, ux, uy, uz, out cVal, out var dlx, out var dly, out var dlz);
                Vector256<float> wx = Fma.MultiplyAdd(dlx, Vector256.Create(t.M00),
                    Fma.MultiplyAdd(dly, Vector256.Create(t.M10), Avx.Multiply(dlz, Vector256.Create(t.M20))));
                Vector256<float> wy = Fma.MultiplyAdd(dlx, Vector256.Create(t.M01),
                    Fma.MultiplyAdd(dly, Vector256.Create(t.M11), Avx.Multiply(dlz, Vector256.Create(t.M21))));
                Vector256<float> wz = Fma.MultiplyAdd(dlx, Vector256.Create(t.M02),
                    Fma.MultiplyAdd(dly, Vector256.Create(t.M12), Avx.Multiply(dlz, Vector256.Create(t.M22))));
                Vector256<float> vSign = Vector256.Create(-0.0f);
                Vector256<float> gradL1 = Avx.Add(Avx.Add(Avx.AndNot(vSign, wx), Avx.AndNot(vSign, wy)), Avx.AndNot(vSign, wz));
                swing = Avx.Min(Vector256.Create(lipSwing), Fma.MultiplyAdd(gradL1, Vector256.Create(halfExtent), Vector256.Create(quadRem)));
            }
            else
            {
                cVal = SampleSimplex3(vSeed, vBpx, vBpy, vBpz, ux, uy, uz);
                swing = Vector256.Create(lipSwing);
            }

            Vector256<float> rawLo = Avx.Max(Vector256.Create(-hardAmp), Avx.Subtract(cVal, swing));
            Vector256<float> rawHi = Avx.Min(Vector256.Create(hardAmp), Avx.Add(cVal, swing));
            AccumulateShapedIntervalAvx2(rawLo, rawHi, fractalType, t.ZeroMeanSub, t.Amplitude, ref totLo, ref totHi);
        }

        FinalizeIntervalBounds8(anyVec, constLo, constHi, totLo, totHi, out outLo, out outHi);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FinalizeIntervalBounds8(
        bool anyVec, float constLo, float constHi,
        Vector256<float> totLo, Vector256<float> totHi,
        out Vector256<float> outLo, out Vector256<float> outHi)
    {
        if (!anyVec)
        {
            float pad = 2e-4f + MathF.Max(MathF.Abs(constLo), MathF.Abs(constHi)) * 1e-4f;
            outLo = Vector256.Create(constLo - pad);
            outHi = Vector256.Create(constHi + pad);
            return;
        }
        if (constLo != 0f || constHi != 0f)
        {
            totLo = Avx.Add(totLo, Vector256.Create(constLo));
            totHi = Avx.Add(totHi, Vector256.Create(constHi));
        }
        Vector256<float> vSign = Vector256.Create(-0.0f);
        Vector256<float> maxAbs = Avx.Max(Avx.AndNot(vSign, totLo), Avx.AndNot(vSign, totHi));
        Vector256<float> vPad = Fma.MultiplyAdd(maxAbs, Vector256.Create(1e-4f), Vector256.Create(2e-4f));
        outLo = Avx.Subtract(totLo, vPad);
        outHi = Avx.Add(totHi, vPad);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void EvalIntervalNoise3DAffine8(
        Procedural.GraphOctaveTemplate* templates,
        Procedural.OctaveOrigin* origins,
        int octaveCount,
        Vector256<float> cx, Vector256<float> cy, Vector256<float> cz,
        float halfExtent,
        out Vector256<float> outLo, out Vector256<float> outHi)
    {
        if (octaveCount <= 0)
        {
            outLo = Vector256<float>.Zero;
            outHi = Vector256<float>.Zero;
            return;
        }

        NoiseType2 noiseType = templates[0].NoiseType;
        FractalType2 fractalType = templates[0].FractalType;
        float hardAmp = FastKernels2.HardMaxAmplitude3D(noiseType);
        float hardLip = FastKernels2.HardLipschitz3D(noiseType);
        float halfHessian = noiseType == NoiseType2.Value ? 12.0f : 0f;
        bool canUseTaylor = noiseType == NoiseType2.Value;

        float constLo = 0f, constHi = 0f;
        bool anyVec = false;
        Vector256<float> totLo = Vector256<float>.Zero;
        Vector256<float> totHi = Vector256<float>.Zero;
        Vector256<float> vHardAmp = Vector256.Create(hardAmp);
        Vector256<float> vNegHardAmp = Vector256.Create(-hardAmp);
        Vector256<float> vSign = Vector256.Create(-0.0f);

        for (int o = 0; o < octaveCount; o++)
        {
            ref readonly var t = ref templates[o];
            ref readonly var orig = ref origins[o];

            float dp0 = (MathF.Abs(t.Pre00) + MathF.Abs(t.Pre01) + MathF.Abs(t.Pre02)) * halfExtent;
            float dp1 = (MathF.Abs(t.Pre10) + MathF.Abs(t.Pre11) + MathF.Abs(t.Pre12)) * halfExtent;
            float dp2 = (MathF.Abs(t.Pre20) + MathF.Abs(t.Pre21) + MathF.Abs(t.Pre22)) * halfExtent;
            float rLat2 = dp0 * dp0 + dp1 * dp1 + dp2 * dp2;
            float lipSwing = hardLip * MathF.Sqrt(rLat2);
            float quadRem = halfHessian * rLat2;

            if (lipSwing >= hardAmp && (!canUseTaylor || quadRem >= 0.45f * hardAmp))
            {
                var shaped = Procedural.CompiledGraph2.ShapeUnshapedInterval(
                    new FloatInterval(-hardAmp, hardAmp), fractalType, t.ZeroMeanSub, t.Amplitude);
                constLo += shaped.Min;
                constHi += shaped.Max;
                continue;
            }

            anyVec = true;
            Vector256<float> ux = Fma.MultiplyAdd(cx, Vector256.Create(t.M00),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M01),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M02), Vector256.Create(orig.FracX))));
            Vector256<float> uy = Fma.MultiplyAdd(cx, Vector256.Create(t.M10),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M11),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M12), Vector256.Create(orig.FracY))));
            Vector256<float> uz = Fma.MultiplyAdd(cx, Vector256.Create(t.M20),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M21),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M22), Vector256.Create(orig.FracZ))));

            Vector256<int> vSeed = Vector256.Create(t.Seed);
            Vector256<int> vBpx = Vector256.Create(orig.BasePx);
            Vector256<int> vBpy = Vector256.Create(orig.BasePy);
            Vector256<int> vBpz = Vector256.Create(orig.BasePz);

            Vector256<float> cVal, swing;
            if (canUseTaylor && quadRem < 0.45f * hardAmp)
            {
                SampleValue3WithDeriv(vSeed, vBpx, vBpy, vBpz, ux, uy, uz, out cVal, out var dlx, out var dly, out var dlz);
                Vector256<float> wx = Fma.MultiplyAdd(dlx, Vector256.Create(t.M00),
                    Fma.MultiplyAdd(dly, Vector256.Create(t.M10), Avx.Multiply(dlz, Vector256.Create(t.M20))));
                Vector256<float> wy = Fma.MultiplyAdd(dlx, Vector256.Create(t.M01),
                    Fma.MultiplyAdd(dly, Vector256.Create(t.M11), Avx.Multiply(dlz, Vector256.Create(t.M21))));
                Vector256<float> wz = Fma.MultiplyAdd(dlx, Vector256.Create(t.M02),
                    Fma.MultiplyAdd(dly, Vector256.Create(t.M12), Avx.Multiply(dlz, Vector256.Create(t.M22))));
                Vector256<float> gradL1 = Avx.Add(Avx.Add(Avx.AndNot(vSign, wx), Avx.AndNot(vSign, wy)), Avx.AndNot(vSign, wz));
                swing = Avx.Min(Vector256.Create(lipSwing), Fma.MultiplyAdd(gradL1, Vector256.Create(halfExtent), Vector256.Create(quadRem)));
            }
            else
            {
                cVal = noiseType == NoiseType2.Value
                    ? SampleValue3(vSeed, vBpx, vBpy, vBpz, ux, uy, uz)
                    : SampleCellular3(vSeed, vBpx, vBpy, vBpz, ux, uy, uz);
                swing = Vector256.Create(lipSwing);
            }

            Vector256<float> rawLo = Avx.Max(vNegHardAmp, Avx.Subtract(cVal, swing));
            Vector256<float> rawHi = Avx.Min(vHardAmp, Avx.Add(cVal, swing));
            AccumulateShapedIntervalAvx2(rawLo, rawHi, fractalType, t.ZeroMeanSub, t.Amplitude, ref totLo, ref totHi);
        }

        FinalizeIntervalBounds8(anyVec, constLo, constHi, totLo, totHi, out outLo, out outHi);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void EvalIntervalNoise2DAffine8(
        Procedural.GraphOctaveTemplate* templates,
        Procedural.OctaveOrigin* origins,
        int octaveCount,
        Vector256<float> cx, Vector256<float> cy, Vector256<float> cz,
        float halfExtent,
        out Vector256<float> outLo, out Vector256<float> outHi)
    {
        if (octaveCount <= 0)
        {
            outLo = Vector256<float>.Zero;
            outHi = Vector256<float>.Zero;
            return;
        }

        NoiseType2 noiseType = templates[0].NoiseType;
        FractalType2 fractalType = templates[0].FractalType;
        float hardAmp = FastKernels2.HardMaxAmplitude2D(noiseType);
        float hardLip = FastKernels2.HardLipschitz2D(noiseType);

        float constLo = 0f, constHi = 0f;
        bool anyVec = false;
        Vector256<float> totLo = Vector256<float>.Zero;
        Vector256<float> totHi = Vector256<float>.Zero;
        Vector256<float> vHardAmp = Vector256.Create(hardAmp);
        Vector256<float> vNegHardAmp = Vector256.Create(-hardAmp);
        Vector256<float> vSign = Vector256.Create(-0.0f);

        for (int o = 0; o < octaveCount; o++)
        {
            ref readonly var t = ref templates[o];
            ref readonly var orig = ref origins[o];

            float dp0 = (MathF.Abs(t.Pre00) + MathF.Abs(t.Pre01) + MathF.Abs(t.Pre02)) * halfExtent;
            float dp1 = (MathF.Abs(t.Pre10) + MathF.Abs(t.Pre11) + MathF.Abs(t.Pre12)) * halfExtent;
            float swing = hardLip * MathF.Sqrt(dp0 * dp0 + dp1 * dp1);
            if (swing >= hardAmp)
            {
                var shaped = Procedural.CompiledGraph2.ShapeUnshapedInterval(
                    new FloatInterval(-hardAmp, hardAmp), fractalType, t.ZeroMeanSub, t.Amplitude);
                constLo += shaped.Min;
                constHi += shaped.Max;
                continue;
            }

            anyVec = true;
            Vector256<float> ux = Fma.MultiplyAdd(cx, Vector256.Create(t.M00),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M01),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M02), Vector256.Create(orig.FracX))));
            Vector256<float> uy = Fma.MultiplyAdd(cx, Vector256.Create(t.M10),
                Fma.MultiplyAdd(cy, Vector256.Create(t.M11),
                    Fma.MultiplyAdd(cz, Vector256.Create(t.M12), Vector256.Create(orig.FracY))));

            Vector256<int> vSeed = Vector256.Create(t.Seed);
            Vector256<int> vBpx = Vector256.Create(orig.BasePx);
            Vector256<int> vBpy = Vector256.Create(orig.BasePy);
            Vector256<float> cVal = noiseType switch
            {
                NoiseType2.Gradient => SampleGradient2(vSeed, vBpx, vBpy, ux, uy, t.UseHermite),
                NoiseType2.Simplex => SampleSimplex2(vSeed, vBpx, vBpy, ux, uy),
                NoiseType2.Value => SampleValue2(vSeed, vBpx, vBpy, ux, uy),
                NoiseType2.Cellular => SampleCellular2(vSeed, vBpx, vBpy, ux, uy),
                _ => Vector256<float>.Zero
            };
            Vector256<float> vSwing = Vector256.Create(swing);
            Vector256<float> rawLo = Avx.Max(vNegHardAmp, Avx.Subtract(cVal, vSwing));
            Vector256<float> rawHi = Avx.Min(vHardAmp, Avx.Add(cVal, vSwing));
            AccumulateShapedIntervalAvx2(rawLo, rawHi, fractalType, t.ZeroMeanSub, t.Amplitude, ref totLo, ref totHi);
        }

        if (!anyVec)
        {
            float pad = 2e-4f + MathF.Max(MathF.Abs(constLo), MathF.Abs(constHi)) * 1e-4f;
            outLo = Vector256.Create(constLo - pad);
            outHi = Vector256.Create(constHi + pad);
            return;
        }

        if (constLo != 0f || constHi != 0f)
        {
            totLo = Avx.Add(totLo, Vector256.Create(constLo));
            totHi = Avx.Add(totHi, Vector256.Create(constHi));
        }
        Vector256<float> maxAbs = Avx.Max(Avx.AndNot(vSign, totLo), Avx.AndNot(vSign, totHi));
        Vector256<float> vPad = Fma.MultiplyAdd(maxAbs, Vector256.Create(1e-4f), Vector256.Create(2e-4f));
        outLo = Avx.Subtract(totLo, vPad);
        outHi = Avx.Add(totHi, vPad);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void IntervalMultiplyAvx2(
        Vector256<float> aLo, Vector256<float> aHi,
        Vector256<float> bLo, Vector256<float> bHi,
        out Vector256<float> rLo, out Vector256<float> rHi)
    {
        Vector256<float> p0 = Avx.Multiply(aLo, bLo);
        Vector256<float> p1 = Avx.Multiply(aLo, bHi);
        Vector256<float> p2 = Avx.Multiply(aHi, bLo);
        Vector256<float> p3 = Avx.Multiply(aHi, bHi);
        rLo = Avx.Min(Avx.Min(p0, p1), Avx.Min(p2, p3));
        rHi = Avx.Max(Avx.Max(p0, p1), Avx.Max(p2, p3));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void IntervalDivideAvx2(
        Vector256<float> aLo, Vector256<float> aHi,
        Vector256<float> bLo, Vector256<float> bHi,
        out Vector256<float> rLo, out Vector256<float> rHi)
    {
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> one = Vector256.Create(1f);
        Vector256<float> hasZero = Avx.And(Avx.CompareLessThanOrEqual(bLo, zero), Avx.CompareGreaterThanOrEqual(bHi, zero));
        Vector256<float> invLo = Avx.Divide(one, bHi);
        Vector256<float> invHi = Avx.Divide(one, bLo);
        IntervalMultiplyAvx2(aLo, aHi, invLo, invHi, out var qLo, out var qHi);
        rLo = Avx.BlendVariable(qLo, Vector256.Create(-1e12f), hasZero);
        rHi = Avx.BlendVariable(qHi, Vector256.Create(1e12f), hasZero);
    }
}
