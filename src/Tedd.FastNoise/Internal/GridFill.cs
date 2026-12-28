using System;
using System.Runtime.CompilerServices;
using Tedd.FastNoise.Internal.Kernels;

namespace Tedd.FastNoise.Internal;

/// <summary>
/// Bulk sampling over a grid or volume: the part of the library that actually goes fast.
/// </summary>
/// <remarks>
/// <para>
/// Rows run along X, and X is the axis whose coordinates differ within a SIMD register. That is
/// the whole trick: <c>Ramp</c> builds <c>origin, origin+step, origin+2*step, ...</c> in one
/// instruction, the other axes are broadcast constants, and the kernel then runs unchanged with
/// every lane doing useful work.
/// </para>
/// <para>
/// Dispatches once per fill onto specialized generic struct kernel and transform policies (JIT-05 /
/// JIT-11) so each compiled row loop contains only the active algorithm and fractal mode, avoiding
/// RyuJIT's local-variable cap and eliminating per-vector switches and per-row integer divisions.
/// </para>
/// </remarks>
internal static class GridFill
{
    private const float Sqrt3 = 1.7320508075688772935274463415059f;
    private const float F2 = 0.5f * (Sqrt3 - 1);
    private const float R3 = 2f / 3f;

    private interface ITransform2D<TOps, TF, TI>
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        void ApplyScaled(ref TF x, ref TF y);
    }

    private readonly struct IdentityTransform2D<TOps, TF, TI> : ITransform2D<TOps, TF, TI>
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void ApplyScaled(ref TF x, ref TF y) { }
    }

    private readonly struct OpenSimplex2Transform2D<TOps, TF, TI> : ITransform2D<TOps, TF, TI>
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void ApplyScaled(ref TF x, ref TF y)
        {
            TF t = TOps.Mul(TOps.Add(x, y), TOps.F(F2));
            x = TOps.Add(x, t);
            y = TOps.Add(y, t);
        }
    }

    private interface ITransform3D<TOps, TF, TI>
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        void ApplyScaled(ref TF x, ref TF y, ref TF z);
    }

    private readonly struct IdentityTransform3D<TOps, TF, TI> : ITransform3D<TOps, TF, TI>
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void ApplyScaled(ref TF x, ref TF y, ref TF z) { }
    }

    private readonly struct DefaultOpenSimplex2Transform3D<TOps, TF, TI> : ITransform3D<TOps, TF, TI>
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void ApplyScaled(ref TF x, ref TF y, ref TF z)
        {
            TF r = TOps.Mul(TOps.Add(TOps.Add(x, y), z), TOps.F(R3));
            x = TOps.Sub(r, x);
            y = TOps.Sub(r, y);
            z = TOps.Sub(r, z);
        }
    }

    private readonly struct ImproveXYTransform3D<TOps, TF, TI> : ITransform3D<TOps, TF, TI>
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void ApplyScaled(ref TF x, ref TF y, ref TF z)
        {
            TF xy = TOps.Add(x, y);
            TF s2 = TOps.Mul(xy, TOps.F(-0.211324865405187f));
            z = TOps.Mul(z, TOps.F(0.577350269189626f));
            x = TOps.Add(x, TOps.Sub(s2, z));
            y = TOps.Sub(TOps.Add(y, s2), z);
            z = TOps.Add(z, TOps.Mul(xy, TOps.F(0.577350269189626f)));
        }
    }

    private readonly struct ImproveXZTransform3D<TOps, TF, TI> : ITransform3D<TOps, TF, TI>
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void ApplyScaled(ref TF x, ref TF y, ref TF z)
        {
            TF xz = TOps.Add(x, z);
            TF s2 = TOps.Mul(xz, TOps.F(-0.211324865405187f));
            y = TOps.Mul(y, TOps.F(0.577350269189626f));
            x = TOps.Add(x, TOps.Sub(s2, y));
            z = TOps.Add(z, TOps.Sub(s2, y));
            y = TOps.Add(y, TOps.Mul(xz, TOps.F(0.577350269189626f)));
        }
    }

    /// <summary>Fills <paramref name="rowCount"/> rows of a 2D region, starting at <paramref name="firstRow"/>.</summary>
    public static void Rows2<TOps, TF, TI>(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion2D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        if (typeof(TOps) == typeof(VectorOps)
            && GridFillRowCache.TryRows2(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount))
        {
            return;
        }

        switch (kernel.NoiseType)
        {
            case NoiseType.OpenSimplex2:
                Rows2Dispatch<TOps, TF, TI, OpenSimplex2Policy2D<TOps, TF, TI>, OpenSimplex2Transform2D<TOps, TF, TI>>(
                    default, default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case NoiseType.Perlin:
                Rows2Dispatch<TOps, TF, TI, PerlinPolicy2D<TOps, TF, TI>, IdentityTransform2D<TOps, TF, TI>>(
                    default, default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case NoiseType.Value:
                Rows2Dispatch<TOps, TF, TI, ValuePolicy2D<TOps, TF, TI>, IdentityTransform2D<TOps, TF, TI>>(
                    default, default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case NoiseType.ValueCubic:
                Rows2Dispatch<TOps, TF, TI, ValueCubicPolicy2D<TOps, TF, TI>, IdentityTransform2D<TOps, TF, TI>>(
                    default, default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case NoiseType.Cellular:
                Rows2Dispatch<TOps, TF, TI, CellularPolicy2D<TOps, TF, TI>, IdentityTransform2D<TOps, TF, TI>>(
                    new(kernel.CellularDistance, kernel.CellularReturn, kernel.CellularJitter),
                    default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;
        }
    }

    private static void Rows2Dispatch<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion2D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
        where TTransform : struct, ITransform2D<TOps, TF, TI>
    {
        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            Rows2Single<TOps, TF, TI, TKernel, TTransform>(
                kernelPolicy, transform, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
            return;
        }

        switch (fractal.Type)
        {
            case FractalType.Ridged:
                Rows2Ridged<TOps, TF, TI, TKernel, TTransform>(
                    kernelPolicy, transform, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case FractalType.PingPong:
                Rows2PingPong<TOps, TF, TI, TKernel, TTransform>(
                    kernelPolicy, transform, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            default:
                Rows2FBm<TOps, TF, TI, TKernel, TTransform>(
                    kernelPolicy, transform, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;
        }
    }

    private static void Rows2Single<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion2D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
        where TTransform : struct, ITransform2D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int width = region.Width;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        TF vFreq = TOps.F(frequency);
        TI vSeed = TOps.I(seed);
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;
        bool hasShape = fractal.Type != FractalType.None;
        bool hasFade = lastOctaveFade != 1f;
        TF vFade = TOps.F(lastOctaveFade);

        int endRow = firstRow + rowCount;
        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (row * step);
            TF rowY = TOps.F(worldY * frequency);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF vx = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));
                vx = TOps.Mul(vx, vFreq);
                TF vy = rowY;
                transform.ApplyScaled(ref vx, ref vy);

                TF value = kernelPolicy.Sample(vSeed, vx, vy);
                if (hasShape)
                {
                    value = FractalKernel.ShapeSingle<TOps, TF, TI>(fractal, value);
                }
                if (hasFade)
                {
                    value = TOps.Mul(value, vFade);
                }

                TOps.Store(value, destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillRowTail2(kernel, fractal, seed, frequency, originX, worldY, step, octaves, lastOctaveFade, destination, rowStart, column, width);
            }
        }
    }

    private static void Rows2FBm<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion2D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
        where TTransform : struct, ITransform2D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int width = region.Width;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        TF vFreq = TOps.F(frequency);
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;

        int endRow = firstRow + rowCount;
        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (row * step);
            TF rowY = TOps.F(worldY * frequency);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF vx = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));
                vx = TOps.Mul(vx, vFreq);
                TF vy = rowY;
                transform.ApplyScaled(ref vx, ref vy);

                TF value = FractalKernel.EvaluateFBm2<TOps, TF, TI, TKernel>(kernelPolicy, fractal, seed, vx, vy, octaves, lastOctaveFade);
                TOps.Store(value, destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillRowTail2(kernel, fractal, seed, frequency, originX, worldY, step, octaves, lastOctaveFade, destination, rowStart, column, width);
            }
        }
    }

    private static void Rows2Ridged<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion2D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
        where TTransform : struct, ITransform2D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int width = region.Width;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        TF vFreq = TOps.F(frequency);
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;

        int endRow = firstRow + rowCount;
        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (row * step);
            TF rowY = TOps.F(worldY * frequency);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF vx = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));
                vx = TOps.Mul(vx, vFreq);
                TF vy = rowY;
                transform.ApplyScaled(ref vx, ref vy);

                TF value = FractalKernel.EvaluateRidged2<TOps, TF, TI, TKernel>(kernelPolicy, fractal, seed, vx, vy, octaves, lastOctaveFade);
                TOps.Store(value, destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillRowTail2(kernel, fractal, seed, frequency, originX, worldY, step, octaves, lastOctaveFade, destination, rowStart, column, width);
            }
        }
    }

    private static void Rows2PingPong<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion2D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel2D<TOps, TF, TI>
        where TTransform : struct, ITransform2D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int width = region.Width;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        TF vFreq = TOps.F(frequency);
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;

        int endRow = firstRow + rowCount;
        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (row * step);
            TF rowY = TOps.F(worldY * frequency);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF vx = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));
                vx = TOps.Mul(vx, vFreq);
                TF vy = rowY;
                transform.ApplyScaled(ref vx, ref vy);

                TF value = FractalKernel.EvaluatePingPong2<TOps, TF, TI, TKernel>(kernelPolicy, fractal, seed, vx, vy, octaves, lastOctaveFade);
                TOps.Store(value, destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillRowTail2(kernel, fractal, seed, frequency, originX, worldY, step, octaves, lastOctaveFade, destination, rowStart, column, width);
            }
        }
    }

    /// <summary>Fills <paramref name="rowCount"/> rows of a 3D region, starting at <paramref name="firstRow"/>.</summary>
    public static void Rows3<TOps, TF, TI>(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion3D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        if (typeof(TOps) == typeof(VectorOps)
            && GridFillRowCache.TryRows3(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount))
        {
            return;
        }

        switch (kernel.NoiseType)
        {
            case NoiseType.OpenSimplex2:
                Rows3TransformDispatch<TOps, TF, TI, OpenSimplex2Policy3D<TOps, TF, TI>>(
                    default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case NoiseType.Perlin:
                Rows3TransformDispatch<TOps, TF, TI, PerlinPolicy3D<TOps, TF, TI>>(
                    default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case NoiseType.Value:
                Rows3TransformDispatch<TOps, TF, TI, ValuePolicy3D<TOps, TF, TI>>(
                    default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case NoiseType.ValueCubic:
                Rows3TransformDispatch<TOps, TF, TI, ValueCubicPolicy3D<TOps, TF, TI>>(
                    default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case NoiseType.Cellular:
                Rows3TransformDispatch<TOps, TF, TI, CellularPolicy3D<TOps, TF, TI>>(
                    new(kernel.CellularDistance, kernel.CellularReturn, kernel.CellularJitter),
                    kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;
        }
    }

    private static void Rows3TransformDispatch<TOps, TF, TI, TKernel>(
        TKernel kernelPolicy,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion3D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
    {
        switch (kernel.Transform3D)
        {
            case TransformType3D.DefaultOpenSimplex2:
                Rows3FractalDispatch<TOps, TF, TI, TKernel, DefaultOpenSimplex2Transform3D<TOps, TF, TI>>(
                    kernelPolicy, default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case TransformType3D.ImproveXYPlanes:
                Rows3FractalDispatch<TOps, TF, TI, TKernel, ImproveXYTransform3D<TOps, TF, TI>>(
                    kernelPolicy, default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case TransformType3D.ImproveXZPlanes:
                Rows3FractalDispatch<TOps, TF, TI, TKernel, ImproveXZTransform3D<TOps, TF, TI>>(
                    kernelPolicy, default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            default:
                Rows3FractalDispatch<TOps, TF, TI, TKernel, IdentityTransform3D<TOps, TF, TI>>(
                    kernelPolicy, default, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;
        }
    }

    private static void Rows3FractalDispatch<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion3D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
        where TTransform : struct, ITransform3D<TOps, TF, TI>
    {
        if (fractal.Type == FractalType.None || octaves <= 1)
        {
            Rows3Single<TOps, TF, TI, TKernel, TTransform>(
                kernelPolicy, transform, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
            return;
        }

        switch (fractal.Type)
        {
            case FractalType.Ridged:
                Rows3Ridged<TOps, TF, TI, TKernel, TTransform>(
                    kernelPolicy, transform, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            case FractalType.PingPong:
                Rows3PingPong<TOps, TF, TI, TKernel, TTransform>(
                    kernelPolicy, transform, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;

            default:
                Rows3FBm<TOps, TF, TI, TKernel, TTransform>(
                    kernelPolicy, transform, kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount);
                break;
        }
    }

    private static void Rows3Single<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion3D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
        where TTransform : struct, ITransform3D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int width = region.Width;
        int height = region.Height;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        TF vFreq = TOps.F(frequency);
        TI vSeed = TOps.I(seed);
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;
        bool hasShape = fractal.Type != FractalType.None;
        bool hasFade = lastOctaveFade != 1f;
        TF vFade = TOps.F(lastOctaveFade);

        int z = Math.DivRem(firstRow, height, out int y);
        float worldZ = originZ + (z * step);
        TF rowZ = TOps.F(worldZ * frequency);
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (y * step);
            TF rowY = TOps.F(worldY * frequency);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF vx = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));
                vx = TOps.Mul(vx, vFreq);
                TF vy = rowY;
                TF vz = rowZ;
                transform.ApplyScaled(ref vx, ref vy, ref vz);

                TF value = kernelPolicy.Sample(vSeed, vx, vy, vz);
                if (hasShape)
                {
                    value = FractalKernel.ShapeSingle<TOps, TF, TI>(fractal, value);
                }
                if (hasFade)
                {
                    value = TOps.Mul(value, vFade);
                }

                TOps.Store(value, destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillRowTail3(kernel, fractal, seed, frequency, originX, worldY, worldZ, step, octaves, lastOctaveFade, destination, rowStart, column, width);
            }

            if (++y == height)
            {
                y = 0;
                z++;
                worldZ = originZ + (z * step);
                rowZ = TOps.F(worldZ * frequency);
            }
        }
    }

    private static void Rows3FBm<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion3D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
        where TTransform : struct, ITransform3D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int width = region.Width;
        int height = region.Height;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        TF vFreq = TOps.F(frequency);
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;

        int z = Math.DivRem(firstRow, height, out int y);
        float worldZ = originZ + (z * step);
        TF rowZ = TOps.F(worldZ * frequency);
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (y * step);
            TF rowY = TOps.F(worldY * frequency);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF vx = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));
                vx = TOps.Mul(vx, vFreq);
                TF vy = rowY;
                TF vz = rowZ;
                transform.ApplyScaled(ref vx, ref vy, ref vz);

                TF value = FractalKernel.EvaluateFBm3<TOps, TF, TI, TKernel>(kernelPolicy, fractal, seed, vx, vy, vz, octaves, lastOctaveFade);
                TOps.Store(value, destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillRowTail3(kernel, fractal, seed, frequency, originX, worldY, worldZ, step, octaves, lastOctaveFade, destination, rowStart, column, width);
            }

            if (++y == height)
            {
                y = 0;
                z++;
                worldZ = originZ + (z * step);
                rowZ = TOps.F(worldZ * frequency);
            }
        }
    }

    private static void Rows3Ridged<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion3D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
        where TTransform : struct, ITransform3D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int width = region.Width;
        int height = region.Height;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        TF vFreq = TOps.F(frequency);
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;

        int z = Math.DivRem(firstRow, height, out int y);
        float worldZ = originZ + (z * step);
        TF rowZ = TOps.F(worldZ * frequency);
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (y * step);
            TF rowY = TOps.F(worldY * frequency);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF vx = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));
                vx = TOps.Mul(vx, vFreq);
                TF vy = rowY;
                TF vz = rowZ;
                transform.ApplyScaled(ref vx, ref vy, ref vz);

                TF value = FractalKernel.EvaluateRidged3<TOps, TF, TI, TKernel>(kernelPolicy, fractal, seed, vx, vy, vz, octaves, lastOctaveFade);
                TOps.Store(value, destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillRowTail3(kernel, fractal, seed, frequency, originX, worldY, worldZ, step, octaves, lastOctaveFade, destination, rowStart, column, width);
            }

            if (++y == height)
            {
                y = 0;
                z++;
                worldZ = originZ + (z * step);
                rowZ = TOps.F(worldZ * frequency);
            }
        }
    }

    private static void Rows3PingPong<TOps, TF, TI, TKernel, TTransform>(
        TKernel kernelPolicy,
        TTransform transform,
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion3D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        where TKernel : struct, INoiseKernel3D<TOps, TF, TI>
        where TTransform : struct, ITransform3D<TOps, TF, TI>
    {
        int lanes = TOps.Count;
        int width = region.Width;
        int height = region.Height;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        TF vFreq = TOps.F(frequency);
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;

        int z = Math.DivRem(firstRow, height, out int y);
        float worldZ = originZ + (z * step);
        TF rowZ = TOps.F(worldZ * frequency);
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (y * step);
            TF rowY = TOps.F(worldY * frequency);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF vx = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));
                vx = TOps.Mul(vx, vFreq);
                TF vy = rowY;
                TF vz = rowZ;
                transform.ApplyScaled(ref vx, ref vy, ref vz);

                TF value = FractalKernel.EvaluatePingPong3<TOps, TF, TI, TKernel>(kernelPolicy, fractal, seed, vx, vy, vz, octaves, lastOctaveFade);
                TOps.Store(value, destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillRowTail3(kernel, fractal, seed, frequency, originX, worldY, worldZ, step, octaves, lastOctaveFade, destination, rowStart, column, width);
            }

            if (++y == height)
            {
                y = 0;
                z++;
                worldZ = originZ + (z * step);
                rowZ = TOps.F(worldZ * frequency);
            }
        }
    }

    /// <summary>
    /// Fills rows of a 2D region by calling the reference implementation once per sample.
    /// </summary>
    public static void ReferenceRows2(
        FastNoiseLiteCore core,
        in GridRegion2D region,
        Span<float> destination,
        int firstRow,
        int rowCount)
    {
        int width = region.Width;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (row * step);
            int rowStart = row * width;

            for (int column = 0; column < width; column++)
            {
                destination[rowStart + column] = core.GetNoise(originX + (column * step), worldY);
            }
        }
    }

    /// <summary>Fills rows of a 3D region by calling the reference implementation once per sample.</summary>
    public static void ReferenceRows3(
        FastNoiseLiteCore core,
        in GridRegion3D region,
        Span<float> destination,
        int firstRow,
        int rowCount)
    {
        int width = region.Width;
        int height = region.Height;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;

        int z = Math.DivRem(firstRow, height, out int y);
        float worldZ = originZ + (z * step);
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (y * step);
            int rowStart = row * width;

            for (int column = 0; column < width; column++)
            {
                destination[rowStart + column] = core.GetNoise(originX + (column * step), worldY, worldZ);
            }

            if (++y == height)
            {
                y = 0;
                z++;
                worldZ = originZ + (z * step);
            }
        }
    }

    /// <summary>Cold outlined scalar tail for non-vector-multiple 2D row widths (JIT-03b).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FillRowTail2(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        float originX, float worldY, float step, int octaves, float lastOctaveFade,
        Span<float> destination, int rowStart, int column, int width)
    {
        for (; column < width; column++)
        {
            float x = originX + (column * step);
            float y = worldY;
            NoisePipeline.Transform2<ScalarOps, float, int>(kernel.NoiseType, frequency, ref x, ref y);
            destination[rowStart + column] = FractalKernel.Fractal2<ScalarOps, float, int>(kernel, fractal, seed, x, y, octaves, lastOctaveFade);
        }
    }

    /// <summary>Cold outlined scalar tail for non-vector-multiple 3D row widths (JIT-03b).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FillRowTail3(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        float originX, float worldY, float worldZ, float step, int octaves, float lastOctaveFade,
        Span<float> destination, int rowStart, int column, int width)
    {
        for (; column < width; column++)
        {
            float x = originX + (column * step);
            float y = worldY;
            float z = worldZ;
            NoisePipeline.Transform3<ScalarOps, float, int>(kernel.Transform3D, frequency, ref x, ref y, ref z);
            destination[rowStart + column] = FractalKernel.Fractal3<ScalarOps, float, int>(kernel, fractal, seed, x, y, z, octaves, lastOctaveFade);
        }
    }
}
