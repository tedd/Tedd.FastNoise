using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.FastNoise.Internal.Kernels;

namespace Tedd.FastNoise.Internal;

/// <summary>One layer, with its level-of-detail budget already resolved for the fill in progress.</summary>
internal readonly struct ResolvedLayer
{
    /// <summary>Algorithm settings.</summary>
    public required KernelConfig Kernel { get; init; }

    /// <summary>Octave settings at full detail.</summary>
    public required FractalConfig Fractal { get; init; }

    /// <summary>Seed of the layer's first octave.</summary>
    public required int Seed { get; init; }

    /// <summary>Cycles per world unit for the layer's first octave.</summary>
    public required float Frequency { get; init; }

    /// <summary>How this layer folds into the accumulator.</summary>
    public required LayerBlend Blend { get; init; }

    /// <summary>Multiplier applied before blending.</summary>
    public required float Amplitude { get; init; }

    /// <summary>Constant added before blending.</summary>
    public required float Offset { get; init; }

    /// <summary>Interpolation weight for <see cref="LayerBlend.Lerp"/>.</summary>
    public required float BlendFactor { get; init; }

    /// <summary>Octaves to run for this fill, after level-of-detail culling.</summary>
    public required int Octaves { get; init; }

    /// <summary>Amplitude multiplier for the final octave, in (0, 1].</summary>
    public required float LastOctaveFade { get; init; }
}

/// <summary>
/// The fused multi-layer fill: every layer of a stack evaluated in L1-resident row slabs (or per
/// register vector on non-AVX2/scalar targets) so total DRAM traffic stays one write per sample
/// while every layer inherits the specialized, unswitched, and row-cached AVX2 grid kernels.
/// </summary>
internal static class StackFill
{
    private const int MaxSlabFloats = 2048; // 8 KiB scratch + 8 KiB acc = 16 KiB -> fits in half of 32 KiB L1D cache

    /// <summary>Fills rows of a 2D region with the whole stack.</summary>
    public static void Rows2<TOps, TF, TI>(
        ResolvedLayer[] layers,
        in GridRegion2D region,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        if (typeof(TOps) == typeof(VectorOps)
            && Avx2.IsSupported
            && Vector<float>.Count == 8
            && layers.Length > 0
            && region.Width >= 8
            && region.Width <= MaxSlabFloats
            && rowCount > 0)
        {
            Rows2L1Slabs(layers, region, destination, firstRow, rowCount);
            return;
        }

        int lanes = TOps.Count;
        int width = region.Width;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (row * step);
            TF baseY = TOps.F(worldY);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF baseX = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));

                TOps.Store(Evaluate2<TOps, TF, TI>(layers, baseX, baseY), destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillStackTail2(layers, originX, worldY, step, destination, rowStart, column, width);
            }
        }
    }

    /// <summary>Fills rows of a 3D region with the whole stack.</summary>
    public static void Rows3<TOps, TF, TI>(
        ResolvedLayer[] layers,
        in GridRegion3D region,
        Span<float> destination,
        int firstRow,
        int rowCount)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        if (typeof(TOps) == typeof(VectorOps)
            && Avx2.IsSupported
            && Vector<float>.Count == 8
            && layers.Length > 0
            && region.Width >= 8
            && region.Width <= MaxSlabFloats
            && rowCount > 0)
        {
            Rows3L1Slabs(layers, region, destination, firstRow, rowCount);
            return;
        }

        int lanes = TOps.Count;
        int width = region.Width;
        int height = region.Height;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        TF stepOffsets = TOps.Count > 1 ? TOps.Ramp(0f, step) : default;

        int z = Math.DivRem(firstRow, height, out int y);
        float worldZ = originZ + (z * step);
        TF baseZ = TOps.F(worldZ);
        int endRow = firstRow + rowCount;

        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (y * step);
            TF baseY = TOps.F(worldY);
            int rowStart = row * width;
            int column = 0;

            for (; column + lanes <= width; column += lanes)
            {
                TF baseX = TOps.Count > 1
                    ? TOps.Add(TOps.F(originX + (column * step)), stepOffsets)
                    : TOps.F(originX + (column * step));

                TOps.Store(Evaluate3<TOps, TF, TI>(layers, baseX, baseY, baseZ), destination, rowStart + column);
            }

            if (TOps.Count > 1 && column < width)
            {
                FillStackTail3(layers, originX, worldY, worldZ, step, destination, rowStart, column, width);
            }

            if (++y == height)
            {
                y = 0;
                z++;
                worldZ = originZ + (z * step);
                baseZ = TOps.F(worldZ);
            }
        }
    }

    [SkipLocalsInit]
    private static void Rows2L1Slabs(
        ResolvedLayer[] layers, in GridRegion2D region, Span<float> destination, int firstRow, int rowCount)
    {
        int width = region.Width;
        int slabRowCap = Math.Max(1, MaxSlabFloats / width);
        Span<float> scratch = stackalloc float[MaxSlabFloats];
        int endRow = firstRow + rowCount;

        for (int slabRow = firstRow; slabRow < endRow; slabRow += slabRowCap)
        {
            int slabRows = Math.Min(slabRowCap, endRow - slabRow);
            int slabCount = slabRows * width;
            Span<float> accSlice = destination.Slice(slabRow * width, slabCount);
            Span<float> layerScratch = scratch.Slice(0, slabCount);

            ref readonly ResolvedLayer layer0 = ref layers[0];
            GridFill.Rows2<VectorOps, Vector<float>, Vector<int>>(
                layer0.Kernel, layer0.Fractal, layer0.Seed, layer0.Frequency, region,
                layer0.Octaves, layer0.LastOctaveFade, destination, slabRow, slabRows, destRowBase: 0);
            ScaleOffsetInPlace(accSlice, layer0.Amplitude, layer0.Offset);

            for (int index = 1; index < layers.Length; index++)
            {
                ref readonly ResolvedLayer layer = ref layers[index];
                GridFill.Rows2<VectorOps, Vector<float>, Vector<int>>(
                    layer.Kernel, layer.Fractal, layer.Seed, layer.Frequency, region,
                    layer.Octaves, layer.LastOctaveFade, layerScratch, slabRow, slabRows, destRowBase: slabRow);
                BlendInPlace(accSlice, layerScratch, layer.Blend, layer.Amplitude, layer.Offset, layer.BlendFactor);
            }
        }
    }

    [SkipLocalsInit]
    private static void Rows3L1Slabs(
        ResolvedLayer[] layers, in GridRegion3D region, Span<float> destination, int firstRow, int rowCount)
    {
        int width = region.Width;
        int slabRowCap = Math.Max(1, MaxSlabFloats / width);
        Span<float> scratch = stackalloc float[MaxSlabFloats];
        int endRow = firstRow + rowCount;

        for (int slabRow = firstRow; slabRow < endRow; slabRow += slabRowCap)
        {
            int slabRows = Math.Min(slabRowCap, endRow - slabRow);
            int slabCount = slabRows * width;
            Span<float> accSlice = destination.Slice(slabRow * width, slabCount);
            Span<float> layerScratch = scratch.Slice(0, slabCount);

            ref readonly ResolvedLayer layer0 = ref layers[0];
            GridFill.Rows3<VectorOps, Vector<float>, Vector<int>>(
                layer0.Kernel, layer0.Fractal, layer0.Seed, layer0.Frequency, region,
                layer0.Octaves, layer0.LastOctaveFade, destination, slabRow, slabRows, destRowBase: 0);
            ScaleOffsetInPlace(accSlice, layer0.Amplitude, layer0.Offset);

            for (int index = 1; index < layers.Length; index++)
            {
                ref readonly ResolvedLayer layer = ref layers[index];
                GridFill.Rows3<VectorOps, Vector<float>, Vector<int>>(
                    layer.Kernel, layer.Fractal, layer.Seed, layer.Frequency, region,
                    layer.Octaves, layer.LastOctaveFade, layerScratch, slabRow, slabRows, destRowBase: slabRow);
                BlendInPlace(accSlice, layerScratch, layer.Blend, layer.Amplitude, layer.Offset, layer.BlendFactor);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleOffsetInPlace(Span<float> acc, float amplitude, float offset)
    {
        ref float r = ref MemoryMarshal.GetReference(acc);
        int len = acc.Length;
        Vector256<float> vAmp = Vector256.Create(amplitude);
        Vector256<float> vOff = Vector256.Create(offset);
        nuint i = 0;
        nuint vecEnd = (nuint)(len & ~7);

        for (; i < vecEnd; i += 8)
        {
            Vector256<float> v = Vector256.LoadUnsafe(ref r, i);
            Avx.Add(Avx.Multiply(v, vAmp), vOff).StoreUnsafe(ref r, i);
        }

        for (; i < (nuint)len; i++)
        {
            Unsafe.Add(ref r, i) = (Unsafe.Add(ref r, i) * amplitude) + offset;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void BlendInPlace(
        Span<float> acc, ReadOnlySpan<float> src, LayerBlend blend, float amplitude, float offset, float factor)
    {
        ref float aRef = ref MemoryMarshal.GetReference(acc);
        ref float sRef = ref MemoryMarshal.GetReference(src);
        int len = acc.Length;
        Vector256<float> vAmp = Vector256.Create(amplitude);
        Vector256<float> vOff = Vector256.Create(offset);
        nuint i = 0;
        nuint vecEnd = (nuint)(len & ~7);

        switch (blend)
        {
            case LayerBlend.Add:
                for (; i < vecEnd; i += 8)
                {
                    Vector256<float> val = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref sRef, i), vAmp), vOff);
                    Avx.Add(Vector256.LoadUnsafe(ref aRef, i), val).StoreUnsafe(ref aRef, i);
                }
                for (; i < (nuint)len; i++)
                    Unsafe.Add(ref aRef, i) += (Unsafe.Add(ref sRef, i) * amplitude) + offset;
                break;

            case LayerBlend.Subtract:
                for (; i < vecEnd; i += 8)
                {
                    Vector256<float> val = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref sRef, i), vAmp), vOff);
                    Avx.Subtract(Vector256.LoadUnsafe(ref aRef, i), val).StoreUnsafe(ref aRef, i);
                }
                for (; i < (nuint)len; i++)
                    Unsafe.Add(ref aRef, i) -= (Unsafe.Add(ref sRef, i) * amplitude) + offset;
                break;

            case LayerBlend.Multiply:
                for (; i < vecEnd; i += 8)
                {
                    Vector256<float> val = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref sRef, i), vAmp), vOff);
                    Avx.Multiply(Vector256.LoadUnsafe(ref aRef, i), val).StoreUnsafe(ref aRef, i);
                }
                for (; i < (nuint)len; i++)
                    Unsafe.Add(ref aRef, i) *= (Unsafe.Add(ref sRef, i) * amplitude) + offset;
                break;

            case LayerBlend.Min:
                for (; i < vecEnd; i += 8)
                {
                    Vector256<float> val = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref sRef, i), vAmp), vOff);
                    Vector<float> a = Vector256.LoadUnsafe(ref aRef, i).AsVector();
                    Vector.Min(a, val.AsVector()).AsVector256().StoreUnsafe(ref aRef, i);
                }
                for (; i < (nuint)len; i++)
                    Unsafe.Add(ref aRef, i) = MathF.Min(Unsafe.Add(ref aRef, i), (Unsafe.Add(ref sRef, i) * amplitude) + offset);
                break;

            case LayerBlend.Max:
                for (; i < vecEnd; i += 8)
                {
                    Vector256<float> val = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref sRef, i), vAmp), vOff);
                    Vector<float> a = Vector256.LoadUnsafe(ref aRef, i).AsVector();
                    Vector.Max(a, val.AsVector()).AsVector256().StoreUnsafe(ref aRef, i);
                }
                for (; i < (nuint)len; i++)
                    Unsafe.Add(ref aRef, i) = MathF.Max(Unsafe.Add(ref aRef, i), (Unsafe.Add(ref sRef, i) * amplitude) + offset);
                break;

            case LayerBlend.Replace:
                for (; i < vecEnd; i += 8)
                {
                    Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref sRef, i), vAmp), vOff).StoreUnsafe(ref aRef, i);
                }
                for (; i < (nuint)len; i++)
                    Unsafe.Add(ref aRef, i) = (Unsafe.Add(ref sRef, i) * amplitude) + offset;
                break;

            case LayerBlend.Lerp:
            {
                Vector256<float> vFac = Vector256.Create(factor);
                for (; i < vecEnd; i += 8)
                {
                    Vector256<float> a = Vector256.LoadUnsafe(ref aRef, i);
                    Vector256<float> val = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref sRef, i), vAmp), vOff);
                    Avx.Add(a, Avx.Multiply(vFac, Avx.Subtract(val, a))).StoreUnsafe(ref aRef, i);
                }
                for (; i < (nuint)len; i++)
                {
                    float a = Unsafe.Add(ref aRef, i);
                    float val = (Unsafe.Add(ref sRef, i) * amplitude) + offset;
                    Unsafe.Add(ref aRef, i) = a + (factor * (val - a));
                }
                break;
            }

            default:
                for (; i < vecEnd; i += 8)
                {
                    Vector256<float> val = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref sRef, i), vAmp), vOff);
                    Avx.Add(Vector256.LoadUnsafe(ref aRef, i), val).StoreUnsafe(ref aRef, i);
                }
                for (; i < (nuint)len; i++)
                    Unsafe.Add(ref aRef, i) += (Unsafe.Add(ref sRef, i) * amplitude) + offset;
                break;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FillStackTail2(
        ResolvedLayer[] layers, float originX, float worldY, float step,
        Span<float> destination, int rowStart, int column, int width)
    {
        for (; column < width; column++)
        {
            destination[rowStart + column] = Evaluate2<ScalarOps, float, int>(
                layers, originX + (column * step), worldY);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FillStackTail3(
        ResolvedLayer[] layers, float originX, float worldY, float worldZ, float step,
        Span<float> destination, int rowStart, int column, int width)
    {
        for (; column < width; column++)
        {
            destination[rowStart + column] = Evaluate3<ScalarOps, float, int>(
                layers, originX + (column * step), worldY, worldZ);
        }
    }

    /// <summary>Runs every layer against one set of 2D coordinates and returns the blended result.</summary>
    public static TF Evaluate2<TOps, TF, TI>(ResolvedLayer[] layers, TF worldX, TF worldY)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF accumulator = TOps.F(0f);

        for (int index = 0; index < layers.Length; index++)
        {
            ref readonly ResolvedLayer layer = ref layers[index];

            // Each layer reads the original coordinates; frequency and skew are per layer.
            TF x = worldX;
            TF y = worldY;
            NoisePipeline.Transform2<TOps, TF, TI>(layer.Kernel.NoiseType, layer.Frequency, ref x, ref y);

            TF value = FractalKernel.Fractal2<TOps, TF, TI>(
                layer.Kernel, layer.Fractal, layer.Seed, x, y, layer.Octaves, layer.LastOctaveFade);

            value = TOps.Add(TOps.Mul(value, TOps.F(layer.Amplitude)), TOps.F(layer.Offset));

            accumulator = index == 0
                ? value
                : Blend<TOps, TF, TI>(layer.Blend, accumulator, value, layer.BlendFactor);
        }

        return accumulator;
    }

    /// <summary>Runs every layer against one set of 3D coordinates and returns the blended result.</summary>
    public static TF Evaluate3<TOps, TF, TI>(ResolvedLayer[] layers, TF worldX, TF worldY, TF worldZ)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF accumulator = TOps.F(0f);

        for (int index = 0; index < layers.Length; index++)
        {
            ref readonly ResolvedLayer layer = ref layers[index];

            TF x = worldX;
            TF y = worldY;
            TF z = worldZ;
            NoisePipeline.Transform3<TOps, TF, TI>(layer.Kernel.Transform3D, layer.Frequency, ref x, ref y, ref z);

            TF value = FractalKernel.Fractal3<TOps, TF, TI>(
                layer.Kernel, layer.Fractal, layer.Seed, x, y, z, layer.Octaves, layer.LastOctaveFade);

            value = TOps.Add(TOps.Mul(value, TOps.F(layer.Amplitude)), TOps.F(layer.Offset));

            accumulator = index == 0
                ? value
                : Blend<TOps, TF, TI>(layer.Blend, accumulator, value, layer.BlendFactor);
        }

        return accumulator;
    }

    /// <summary>Folds one layer's value into the accumulator.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TF Blend<TOps, TF, TI>(LayerBlend blend, TF accumulator, TF value, float factor)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
        => blend switch
        {
            LayerBlend.Add => TOps.Add(accumulator, value),
            LayerBlend.Subtract => TOps.Sub(accumulator, value),
            LayerBlend.Multiply => TOps.Mul(accumulator, value),
            LayerBlend.Min => TOps.Min(accumulator, value),
            LayerBlend.Max => TOps.Max(accumulator, value),
            LayerBlend.Replace => value,
            LayerBlend.Lerp => NoiseMath.Lerp<TOps, TF, TI>(accumulator, value, TOps.F(factor)),
            _ => TOps.Add(accumulator, value),
        };
}
