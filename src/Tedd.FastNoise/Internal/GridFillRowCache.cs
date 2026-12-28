using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.FastNoise.Internal.Kernels;

namespace Tedd.FastNoise.Internal;

/// <summary>
/// AVX2 L1-tiled, row-invariant and uniform-cell cached grid kernels for regular Identity-transform
/// 2D and 3D fills (Value, ValueCubic, Perlin, Cellular).
/// </summary>
/// <remarks>
/// <para>
/// On regular grids without coordinate rotation, all X coordinates and X interpolation curves are
/// identical across every row in a tile, while Y (and Z in 3D) are row-invariant scalars that stay
/// inside the same integer lattice cell across many consecutive Y rows. Tiling rows into L1-resident
/// strips with octave-outer evaluation (when <see cref="FractalConfig.WeightedStrength"/> is zero)
/// caches X-interpolated lattice slices across consecutive rows in the same (yCell, zCell), slides
/// planes on yCell+1 transitions, and caches all 9/27 scalar Cellular feature points per cell.
/// </para>
/// <para>
/// Every floating-point operation preserves the exact IEEE-754 evaluation order of the generic
/// kernels and vendored FastNoiseLite reference, producing 100% bit-identical output.
/// </para>
/// </remarks>
internal static unsafe class GridFillRowCache
{
    private const int Mixer = 0x27D4EB2D;
    private const float IntToUnit = 1f / 2147483648f;
    private const float PerlinScale2D = 1.4247691104677813f;
    private const float PerlinScale3D = 0.964921414852142333984375f;
    private const float ValueCubicScale2D = 1f / (1.5f * 1.5f);
    private const float ValueCubicScale3D = 1f / (1.5f * 1.5f * 1.5f);
    private const float CellularJitter2D = 0.43701595f;
    private const float CellularJitter3D = 0.39614353f;
    private const int MaxTileRows = 256;

    /// <summary>Attempts to fill 2D rows using the AVX2 row-cached grid path.</summary>
    public static bool TryRows2(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion2D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount,
        int destRowBase = 0)
    {
        if (!Avx2.IsSupported || Vector<float>.Count != 8 || region.Width < 8 || rowCount <= 0)
        {
            return false;
        }

        if (fractal.Type != FractalType.None && octaves > 1 && fractal.WeightedStrength != 0f)
        {
            return false;
        }

        switch (kernel.NoiseType)
        {
            case NoiseType.Value:
                FillValue2D(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, destRowBase);
                return true;
            case NoiseType.ValueCubic:
                FillValueCubic2D(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, destRowBase);
                return true;
            case NoiseType.Perlin:
                FillPerlin2D(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, destRowBase);
                return true;
            case NoiseType.Cellular:
                FillCellular2D(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, destRowBase);
                return true;
            default:
                return false;
        }
    }

    /// <summary>Attempts to fill 3D rows using the AVX2 row-cached grid path.</summary>
    public static bool TryRows3(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        in GridRegion3D region,
        int octaves,
        float lastOctaveFade,
        Span<float> destination,
        int firstRow,
        int rowCount,
        int destRowBase = 0)
    {
        if (!Avx2.IsSupported || Vector<float>.Count != 8 || region.Width < 8 || rowCount <= 0)
        {
            return false;
        }

        if (kernel.Transform3D != TransformType3D.None)
        {
            return false;
        }

        if (fractal.Type != FractalType.None && octaves > 1 && fractal.WeightedStrength != 0f)
        {
            return false;
        }

        switch (kernel.NoiseType)
        {
            case NoiseType.Value:
                FillValue3D(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, destRowBase);
                return true;
            case NoiseType.ValueCubic:
                FillValueCubic3D(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, destRowBase);
                return true;
            case NoiseType.Perlin:
                FillPerlin3D(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, destRowBase);
                return true;
            case NoiseType.Cellular:
                FillCellular3D(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, destRowBase);
                return true;
            default:
                return false;
        }
    }

    // -------------------------------------------------------------------------
    // Shared scalar & AVX2 math primitives (exact IEEE-754 parity)
    // -------------------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FastFloorScalar(float a) => (int)a + (a < 0f ? -1 : 0);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FastRoundScalar(float a) => a >= 0f ? (int)(a + 0.5f) : (int)(a - 0.5f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float InterpHermiteScalar(float t) => (t * t) * (3f - (2f * t));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float InterpQuinticScalar(float t) => ((t * t) * t) * ((t * ((t * 6f) - 15f)) + 10f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> FastFloor256(Vector256<float> a)
        => Avx2.Add(Avx.ConvertToVector256Int32WithTruncation(a), Avx.CompareLessThan(a, Vector256<float>.Zero).AsInt32());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> FastRound256(Vector256<float> a)
    {
        Vector256<float> signMask = Vector256.Create(unchecked((int)0x8000_0000)).AsSingle();
        return Avx.ConvertToVector256Int32WithTruncation(Avx.Add(a, Avx.Xor(Vector256.Create(0.5f), Avx.And(a, signMask))));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> InterpHermite256(Vector256<float> t)
        => Avx.Multiply(Avx.Multiply(t, t), Avx.Subtract(Vector256.Create(3f), Avx.Multiply(Vector256.Create(2f), t)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> InterpQuintic256(Vector256<float> t)
    {
        Vector256<float> inner = Avx.Add(
            Avx.Multiply(t, Avx.Subtract(Avx.Multiply(t, Vector256.Create(6f)), Vector256.Create(15f))),
            Vector256.Create(10f));
        return Avx.Multiply(Avx.Multiply(Avx.Multiply(t, t), t), inner);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Lerp256(Vector256<float> a, Vector256<float> b, Vector256<float> t)
        => Avx.Add(a, Avx.Multiply(t, Avx.Subtract(b, a)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> CubicLerp256(
        Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d,
        Vector256<float> t, Vector256<float> t2, Vector256<float> t3)
    {
        Vector256<float> ab = Avx.Subtract(a, b);
        Vector256<float> p = Avx.Subtract(Avx.Subtract(d, c), ab);
        Vector256<float> sum = Avx.Multiply(t3, p);
        sum = Avx.Add(sum, Avx.Multiply(t2, Avx.Subtract(ab, p)));
        sum = Avx.Add(sum, Avx.Multiply(t, Avx.Subtract(c, a)));
        return Avx.Add(sum, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ValCoordScalar(int syz, int xPrimed)
    {
        int h = (syz ^ xPrimed) * Mixer;
        h *= h;
        h ^= h << 19;
        return h * IntToUnit;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ValCoordVec(int syz, Vector256<int> xPrimed)
    {
        Vector256<int> h = Avx2.MultiplyLow(Avx2.Xor(Vector256.Create(syz), xPrimed), Vector256.Create(Mixer));
        h = Avx2.MultiplyLow(h, h);
        h = Avx2.Xor(h, Avx2.ShiftLeftLogical(h, 19));
        return Avx.Multiply(Avx.ConvertToVector256Single(h), Vector256.Create(IntToUnit));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsUniformInt256(Vector256<int> v, out int scalar)
    {
        scalar = v.GetElement(0);
        return Avx2.MoveMask(Avx2.CompareEqual(v, Vector256.Create(scalar)).AsByte()) == -1;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> BuildStepOffsets(float step)
        => Avx.Multiply(Vector256.Create(step), Avx.ConvertToVector256Single(Vector256<int>.Indices));

    /// <summary>
    /// Applies fractal shaping/amplitude and writes (octave 0) or accumulates (octave &gt; 0)
    /// directly into the destination slot, preserving exact IEEE-754 signed-zero and rounding behavior.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteOrAccumulate(
        ref float dstRef,
        int offset,
        Vector256<float> noise,
        FractalType fractalType,
        bool isSingle,
        int octave,
        float octAmp,
        float lastOctaveFade,
        float pingPongStrength)
    {
        if (isSingle)
        {
            Vector256<float> value = noise;
            if (fractalType != FractalType.None)
            {
                Vector256<float> vAmp = Vector256.Create(octAmp);
                if (fractalType == FractalType.Ridged)
                {
                    Vector256<float> absN = Vector256.Abs(value);
                    value = Avx.Multiply(Avx.Add(Avx.Multiply(absN, Vector256.Create(-2f)), Vector256.Create(1f)), vAmp);
                }
                else if (fractalType == FractalType.PingPong)
                {
                    Vector256<float> folded = PingPong256(Avx.Multiply(Avx.Add(value, Vector256.Create(1f)), Vector256.Create(pingPongStrength)));
                    value = Avx.Multiply(Avx.Multiply(Avx.Subtract(folded, Vector256.Create(0.5f)), Vector256.Create(2f)), vAmp);
                }
                else
                {
                    value = Avx.Multiply(value, vAmp);
                }
            }

            if (lastOctaveFade != 1f)
            {
                value = Avx.Multiply(value, Vector256.Create(lastOctaveFade));
            }

            value.StoreUnsafe(ref dstRef, (nuint)(uint)offset);
            return;
        }

        Vector256<float> term;
        Vector256<float> ampVec = Vector256.Create(octAmp);
        if (fractalType == FractalType.Ridged)
        {
            Vector256<float> absN = Vector256.Abs(noise);
            term = Avx.Multiply(Avx.Add(Avx.Multiply(absN, Vector256.Create(-2f)), Vector256.Create(1f)), ampVec);
        }
        else if (fractalType == FractalType.PingPong)
        {
            Vector256<float> folded = PingPong256(Avx.Multiply(Avx.Add(noise, Vector256.Create(1f)), Vector256.Create(pingPongStrength)));
            term = Avx.Multiply(Avx.Multiply(Avx.Subtract(folded, Vector256.Create(0.5f)), Vector256.Create(2f)), ampVec);
        }
        else
        {
            term = Avx.Multiply(noise, ampVec);
        }

        if (octave == 0)
        {
            // Add to +0.0f so -0.0f matches FractalKernel's sum = 0f; sum += term.
            Avx.Add(Vector256<float>.Zero, term).StoreUnsafe(ref dstRef, (nuint)(uint)offset);
        }
        else
        {
            Vector256<float> prev = Vector256.LoadUnsafe(ref dstRef, (nuint)(uint)offset);
            Avx.Add(prev, term).StoreUnsafe(ref dstRef, (nuint)(uint)offset);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> PingPong256(Vector256<float> t)
    {
        Vector256<float> one = Vector256.Create(1f);
        Vector256<float> two = Vector256.Create(2f);
        Vector256<int> k = Avx.ConvertToVector256Int32WithTruncation(Avx.Multiply(t, Vector256.Create(0.5f)));
        Vector256<float> wrapped = Avx.Subtract(t, Avx.Multiply(Avx.ConvertToVector256Single(k), two));
        Vector256<float> lower = Avx.CompareLessThan(wrapped, one);
        return Avx.BlendVariable(Avx.Subtract(two, wrapped), wrapped, lower);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FillTailRows2(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int vecWidth, int destRowBase)
    {
        int width = region.Width;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        int endRow = firstRow + rowCount;
        for (int row = firstRow; row < endRow; row++)
        {
            float worldY = originY + (row * step);
            int rowStart = (row - destRowBase) * width;
            for (int col = vecWidth; col < width; col++)
            {
                float x = originX + (col * step);
                float y = worldY;
                NoisePipeline.Transform2<ScalarOps, float, int>(kernel.NoiseType, frequency, ref x, ref y);
                destination[rowStart + col] = FractalKernel.Fractal2<ScalarOps, float, int>(kernel, fractal, seed, x, y, octaves, lastOctaveFade);
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FillTailRows3(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int vecWidth, int destRowBase)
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
            int rowStart = (row - destRowBase) * width;
            for (int col = vecWidth; col < width; col++)
            {
                float x = originX + (col * step);
                float fy = worldY;
                float fz = worldZ;
                NoisePipeline.Transform3<ScalarOps, float, int>(kernel.Transform3D, frequency, ref x, ref fy, ref fz);
                destination[rowStart + col] = FractalKernel.Fractal3<ScalarOps, float, int>(kernel, fractal, seed, x, fy, fz, octaves, lastOctaveFade);
            }

            if (++y == height)
            {
                y = 0;
                z++;
                worldZ = originZ + (z * step);
            }
        }
    }

    // =========================================================================
    // 1. VALUE NOISE (2D & 3D)
    // =========================================================================

    [SkipLocalsInit]
    private static void FillValue2D(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        const int MaxStripVecs = 8; // 64 columns per strip
        int width = region.Width;
        int vecWidth = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        bool isSingle = fractal.Type == FractalType.None || octaves <= 1;
        int actualOctaves = isSingle ? 1 : octaves;
        int lastOctave = actualOctaves - 1;
        FractalType fType = fractal.Type;
        float lacunarity = fractal.Lacunarity;
        float gain = fractal.Gain;
        float ppStr = fractal.PingPongStrength;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> stepOffsets = BuildStepOffsets(step);
        ref float dstRef = ref MemoryMarshal.GetReference(destination);

        float* yBuf = stackalloc float[MaxTileRows];
        Vector256<float>* xBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<int>* x0Buf = stackalloc Vector256<int>[MaxStripVecs];
        int* x0ScalarBuf = stackalloc int[MaxStripVecs];
        Vector256<float>* xsBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xf0Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xf1Buf = stackalloc Vector256<float>[MaxStripVecs];

        int tileRowCap = Math.Clamp(4096 / Math.Max(vecWidth, 8), 1, MaxTileRows);
        int endRow = firstRow + rowCount;

        for (int tileRow = firstRow; tileRow < endRow; tileRow += tileRowCap)
        {
            int tileRows = Math.Min(tileRowCap, endRow - tileRow);

            for (int colBase = 0; colBase < vecWidth; colBase += MaxStripVecs * 8)
            {
                int stripVecs = Math.Min(MaxStripVecs, (vecWidth - colBase) >> 3);

                for (int r = 0; r < tileRows; r++)
                {
                    yBuf[r] = (originY + ((tileRow + r) * step)) * frequency;
                }

                for (int v = 0; v < stripVecs; v++)
                {
                    int col = colBase + (v << 3);
                    xBuf[v] = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                }

                float amp = fractal.Bounding;
                int octSeed = seed;

                for (int octave = 0; octave < actualOctaves; octave++)
                {
                    float octAmp = (!isSingle && lastOctaveFade != 1f && octave == lastOctave) ? amp * lastOctaveFade : amp;
                    uint uniformMask = 0;
                    for (int v = 0; v < stripVecs; v++)
                    {
                        Vector256<float> vx = xBuf[v];
                        Vector256<int> x0 = FastFloor256(vx);
                        x0Buf[v] = x0;
                        xsBuf[v] = InterpHermite256(Avx.Subtract(vx, Avx.ConvertToVector256Single(x0)));
                        if (IsUniformInt256(x0, out int xs0))
                        {
                            uniformMask |= 1u << v;
                            x0ScalarBuf[v] = xs0;
                        }
                    }

                    int cachedY0 = 0;
                    bool hasCache = false;

                    for (int r = 0; r < tileRows; r++)
                    {
                        float yk = yBuf[r];
                        int y0 = FastFloorScalar(yk);
                        float ys = InterpHermiteScalar(yk - y0);
                        Vector256<float> vYs = Vector256.Create(ys);

                        if (!hasCache || y0 != cachedY0)
                        {
                            int y0p = unchecked(y0 * Hashing.PrimeY);
                            int y1p = unchecked(y0p + Hashing.PrimeY);
                            if (hasCache && y0 == cachedY0 + 1)
                            {
                                // Slide y1 -> y0, compute only new y1 row.
                                int sy1 = octSeed ^ y1p;
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    xf0Buf[v] = xf1Buf[v];
                                    xf1Buf[v] = EvalValueRow(sy1, x0Buf[v], x0ScalarBuf[v], (uniformMask & (1u << v)) != 0, xsBuf[v]);
                                }
                            }
                            else
                            {
                                int sy0 = octSeed ^ y0p;
                                int sy1 = octSeed ^ y1p;
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    bool uni = (uniformMask & (1u << v)) != 0;
                                    xf0Buf[v] = EvalValueRow(sy0, x0Buf[v], x0ScalarBuf[v], uni, xsBuf[v]);
                                    xf1Buf[v] = EvalValueRow(sy1, x0Buf[v], x0ScalarBuf[v], uni, xsBuf[v]);
                                }
                            }

                            cachedY0 = y0;
                            hasCache = true;
                        }

                        int rowBase = ((tileRow - destRowBase + r) * width) + colBase;
                        for (int v = 0; v < stripVecs; v++)
                        {
                            Vector256<float> val = Lerp256(xf0Buf[v], xf1Buf[v], vYs);
                            WriteOrAccumulate(ref dstRef, rowBase + (v << 3), val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                        }
                    }

                    if (octave < lastOctave)
                    {
                        octSeed++;
                        amp *= gain;
                        for (int r = 0; r < tileRows; r++)
                        {
                            yBuf[r] *= lacunarity;
                        }
                        for (int v = 0; v < stripVecs; v++)
                        {
                            xBuf[v] = Avx.Multiply(xBuf[v], vLac);
                        }
                    }
                }
            }
        }

        if (vecWidth < width)
        {
            FillTailRows2(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, vecWidth, destRowBase);
        }
    }

    [SkipLocalsInit]
    private static void FillValue3D(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        const int MaxStripVecs = 8; // 64 columns per strip
        int width = region.Width;
        int height = region.Height;
        int vecWidth = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        bool isSingle = fractal.Type == FractalType.None || octaves <= 1;
        int actualOctaves = isSingle ? 1 : octaves;
        int lastOctave = actualOctaves - 1;
        FractalType fType = fractal.Type;
        float lacunarity = fractal.Lacunarity;
        float gain = fractal.Gain;
        float ppStr = fractal.PingPongStrength;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> stepOffsets = BuildStepOffsets(step);
        ref float dstRef = ref MemoryMarshal.GetReference(destination);

        float* yBuf = stackalloc float[MaxTileRows];
        Vector256<float>* xBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<int>* x0Buf = stackalloc Vector256<int>[MaxStripVecs];
        int* x0ScalarBuf = stackalloc int[MaxStripVecs];
        Vector256<float>* xsBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xf00Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xf10Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xf01Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xf11Buf = stackalloc Vector256<float>[MaxStripVecs];

        int tileRowCap = Math.Clamp(4096 / Math.Max(vecWidth, 8), 1, MaxTileRows);
        int z = Math.DivRem(firstRow, height, out int y);
        int remaining = rowCount;
        int curRow = firstRow;

        while (remaining > 0)
        {
            // Keep z constant across the entire 3D tile!
            int tileRows = Math.Min(Math.Min(tileRowCap, height - y), remaining);
            float baseZ = (originZ + (z * step)) * frequency;

            for (int colBase = 0; colBase < vecWidth; colBase += MaxStripVecs * 8)
            {
                int stripVecs = Math.Min(MaxStripVecs, (vecWidth - colBase) >> 3);

                for (int r = 0; r < tileRows; r++)
                {
                    yBuf[r] = (originY + ((y + r) * step)) * frequency;
                }

                for (int v = 0; v < stripVecs; v++)
                {
                    int col = colBase + (v << 3);
                    xBuf[v] = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                }

                float zk = baseZ;
                float amp = fractal.Bounding;
                int octSeed = seed;

                for (int octave = 0; octave < actualOctaves; octave++)
                {
                    float octAmp = (!isSingle && lastOctaveFade != 1f && octave == lastOctave) ? amp * lastOctaveFade : amp;
                    int z0 = FastFloorScalar(zk);
                    float zs = InterpHermiteScalar(zk - z0);
                    Vector256<float> vZs = Vector256.Create(zs);
                    int z0p = unchecked(z0 * Hashing.PrimeZ);
                    int z1p = unchecked(z0p + Hashing.PrimeZ);
                    int sz0 = octSeed ^ z0p;
                    int sz1 = octSeed ^ z1p;

                    uint uniformMask = 0;
                    for (int v = 0; v < stripVecs; v++)
                    {
                        Vector256<float> vx = xBuf[v];
                        Vector256<int> x0 = FastFloor256(vx);
                        x0Buf[v] = x0;
                        xsBuf[v] = InterpHermite256(Avx.Subtract(vx, Avx.ConvertToVector256Single(x0)));
                        if (IsUniformInt256(x0, out int xs0))
                        {
                            uniformMask |= 1u << v;
                            x0ScalarBuf[v] = xs0;
                        }
                    }

                    int cachedY0 = 0;
                    bool hasCache = false;

                    for (int r = 0; r < tileRows; r++)
                    {
                        float yk = yBuf[r];
                        int y0 = FastFloorScalar(yk);
                        float ys = InterpHermiteScalar(yk - y0);
                        Vector256<float> vYs = Vector256.Create(ys);

                        if (!hasCache || y0 != cachedY0)
                        {
                            int y0p = unchecked(y0 * Hashing.PrimeY);
                            int y1p = unchecked(y0p + Hashing.PrimeY);
                            if (hasCache && y0 == cachedY0 + 1)
                            {
                                int sy1z0 = sz0 ^ y1p;
                                int sy1z1 = sz1 ^ y1p;
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    bool uni = (uniformMask & (1u << v)) != 0;
                                    xf00Buf[v] = xf10Buf[v];
                                    xf01Buf[v] = xf11Buf[v];
                                    xf10Buf[v] = EvalValueRow(sy1z0, x0Buf[v], x0ScalarBuf[v], uni, xsBuf[v]);
                                    xf11Buf[v] = EvalValueRow(sy1z1, x0Buf[v], x0ScalarBuf[v], uni, xsBuf[v]);
                                }
                            }
                            else
                            {
                                int sy0z0 = sz0 ^ y0p;
                                int sy1z0 = sz0 ^ y1p;
                                int sy0z1 = sz1 ^ y0p;
                                int sy1z1 = sz1 ^ y1p;
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    bool uni = (uniformMask & (1u << v)) != 0;
                                    xf00Buf[v] = EvalValueRow(sy0z0, x0Buf[v], x0ScalarBuf[v], uni, xsBuf[v]);
                                    xf10Buf[v] = EvalValueRow(sy1z0, x0Buf[v], x0ScalarBuf[v], uni, xsBuf[v]);
                                    xf01Buf[v] = EvalValueRow(sy0z1, x0Buf[v], x0ScalarBuf[v], uni, xsBuf[v]);
                                    xf11Buf[v] = EvalValueRow(sy1z1, x0Buf[v], x0ScalarBuf[v], uni, xsBuf[v]);
                                }
                            }

                            cachedY0 = y0;
                            hasCache = true;
                        }

                        int rowBase = ((curRow - destRowBase + r) * width) + colBase;
                        for (int v = 0; v < stripVecs; v++)
                        {
                            Vector256<float> yf0 = Lerp256(xf00Buf[v], xf10Buf[v], vYs);
                            Vector256<float> yf1 = Lerp256(xf01Buf[v], xf11Buf[v], vYs);
                            Vector256<float> val = Lerp256(yf0, yf1, vZs);
                            WriteOrAccumulate(ref dstRef, rowBase + (v << 3), val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                        }
                    }

                    if (octave < lastOctave)
                    {
                        octSeed++;
                        amp *= gain;
                        zk *= lacunarity;
                        for (int r = 0; r < tileRows; r++)
                        {
                            yBuf[r] *= lacunarity;
                        }
                        for (int v = 0; v < stripVecs; v++)
                        {
                            xBuf[v] = Avx.Multiply(xBuf[v], vLac);
                        }
                    }
                }
            }

            curRow += tileRows;
            remaining -= tileRows;
            y += tileRows;
            if (y == height)
            {
                y = 0;
                z++;
            }
        }

        if (vecWidth < width)
        {
            FillTailRows3(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, vecWidth, destRowBase);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> EvalValueRow(int syz, Vector256<int> x0Vec, int x0Scalar, bool isUniform, Vector256<float> xs)
    {
        if (isUniform)
        {
            int xp0 = unchecked(x0Scalar * Hashing.PrimeX);
            float a = ValCoordScalar(syz, xp0);
            float b = ValCoordScalar(syz, unchecked(xp0 + Hashing.PrimeX));
            return Avx.Add(Vector256.Create(a), Avx.Multiply(xs, Vector256.Create(b - a)));
        }

        Vector256<int> xp0v = Avx2.MultiplyLow(x0Vec, Vector256.Create(Hashing.PrimeX));
        Vector256<int> xp1v = Avx2.Add(xp0v, Vector256.Create(Hashing.PrimeX));
        return Lerp256(ValCoordVec(syz, xp0v), ValCoordVec(syz, xp1v), xs);
    }

    // =========================================================================
    // 2. VALUE CUBIC NOISE (2D & 3D)
    // =========================================================================

    [SkipLocalsInit]
    private static void FillValueCubic2D(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        const int MaxStripVecs = 8;
        int width = region.Width;
        int vecWidth = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        bool isSingle = fractal.Type == FractalType.None || octaves <= 1;
        int actualOctaves = isSingle ? 1 : octaves;
        int lastOctave = actualOctaves - 1;
        FractalType fType = fractal.Type;
        float lacunarity = fractal.Lacunarity;
        float gain = fractal.Gain;
        float ppStr = fractal.PingPongStrength;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> vScale = Vector256.Create(ValueCubicScale2D);
        Vector256<float> stepOffsets = BuildStepOffsets(step);
        ref float dstRef = ref MemoryMarshal.GetReference(destination);

        float* yBuf = stackalloc float[MaxTileRows];
        Vector256<float>* xBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<int>* x1Buf = stackalloc Vector256<int>[MaxStripVecs];
        int* x1ScalarBuf = stackalloc int[MaxStripVecs];
        Vector256<float>* xsBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xs2Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xs3Buf = stackalloc Vector256<float>[MaxStripVecs];

        // 4 y-rows (r0..r3) + 4 precomputed cubic coeffs (p, q, c, b) per strip vector.
        Vector256<float>* r0Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* r1Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* r2Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* r3Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* pBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* qBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* cBuf = stackalloc Vector256<float>[MaxStripVecs];

        int tileRowCap = Math.Clamp(4096 / Math.Max(vecWidth, 8), 1, MaxTileRows);
        int endRow = firstRow + rowCount;

        for (int tileRow = firstRow; tileRow < endRow; tileRow += tileRowCap)
        {
            int tileRows = Math.Min(tileRowCap, endRow - tileRow);

            for (int colBase = 0; colBase < vecWidth; colBase += MaxStripVecs * 8)
            {
                int stripVecs = Math.Min(MaxStripVecs, (vecWidth - colBase) >> 3);

                for (int r = 0; r < tileRows; r++)
                {
                    yBuf[r] = (originY + ((tileRow + r) * step)) * frequency;
                }

                for (int v = 0; v < stripVecs; v++)
                {
                    int col = colBase + (v << 3);
                    xBuf[v] = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                }

                float amp = fractal.Bounding;
                int octSeed = seed;

                for (int octave = 0; octave < actualOctaves; octave++)
                {
                    float octAmp = (!isSingle && lastOctaveFade != 1f && octave == lastOctave) ? amp * lastOctaveFade : amp;
                    uint uniformMask = 0;
                    for (int v = 0; v < stripVecs; v++)
                    {
                        Vector256<float> vx = xBuf[v];
                        Vector256<int> x1 = FastFloor256(vx);
                        x1Buf[v] = x1;
                        Vector256<float> xs = Avx.Subtract(vx, Avx.ConvertToVector256Single(x1));
                        Vector256<float> xs2 = Avx.Multiply(xs, xs);
                        xsBuf[v] = xs;
                        xs2Buf[v] = xs2;
                        xs3Buf[v] = Avx.Multiply(xs2, xs);
                        if (IsUniformInt256(x1, out int x1s))
                        {
                            uniformMask |= 1u << v;
                            x1ScalarBuf[v] = x1s;
                        }
                    }

                    int cachedY1 = 0;
                    bool hasCache = false;

                    for (int r = 0; r < tileRows; r++)
                    {
                        float yk = yBuf[r];
                        int y1 = FastFloorScalar(yk);
                        float ys = yk - y1;
                        float ys2 = ys * ys;
                        float ys3 = ys2 * ys;
                        Vector256<float> vYs = Vector256.Create(ys);
                        Vector256<float> vYs2 = Vector256.Create(ys2);
                        Vector256<float> vYs3 = Vector256.Create(ys3);

                        if (!hasCache || y1 != cachedY1)
                        {
                            int y1p = unchecked(y1 * Hashing.PrimeY);
                            if (hasCache && y1 == cachedY1 + 1)
                            {
                                int sy3 = octSeed ^ unchecked(y1p + (Hashing.PrimeY * 2));
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    Vector256<float> a = r1Buf[v];
                                    Vector256<float> b = r2Buf[v];
                                    Vector256<float> c = r3Buf[v];
                                    Vector256<float> d = EvalCubicRow(sy3, x1Buf[v], x1ScalarBuf[v], (uniformMask & (1u << v)) != 0, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    r0Buf[v] = a; r1Buf[v] = b; r2Buf[v] = c; r3Buf[v] = d;
                                    Vector256<float> ab = Avx.Subtract(a, b);
                                    Vector256<float> p = Avx.Subtract(Avx.Subtract(d, c), ab);
                                    pBuf[v] = p;
                                    qBuf[v] = Avx.Subtract(ab, p);
                                    cBuf[v] = Avx.Subtract(c, a);
                                }
                            }
                            else
                            {
                                int sy0 = octSeed ^ unchecked(y1p - Hashing.PrimeY);
                                int sy1 = octSeed ^ y1p;
                                int sy2 = octSeed ^ unchecked(y1p + Hashing.PrimeY);
                                int sy3 = octSeed ^ unchecked(y1p + (Hashing.PrimeY * 2));
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    bool uni = (uniformMask & (1u << v)) != 0;
                                    Vector256<float> a = EvalCubicRow(sy0, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    Vector256<float> b = EvalCubicRow(sy1, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    Vector256<float> c = EvalCubicRow(sy2, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    Vector256<float> d = EvalCubicRow(sy3, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    r0Buf[v] = a; r1Buf[v] = b; r2Buf[v] = c; r3Buf[v] = d;
                                    Vector256<float> ab = Avx.Subtract(a, b);
                                    Vector256<float> p = Avx.Subtract(Avx.Subtract(d, c), ab);
                                    pBuf[v] = p;
                                    qBuf[v] = Avx.Subtract(ab, p);
                                    cBuf[v] = Avx.Subtract(c, a);
                                }
                            }

                            cachedY1 = y1;
                            hasCache = true;
                        }

                        int rowBase = ((tileRow - destRowBase + r) * width) + colBase;
                        for (int v = 0; v < stripVecs; v++)
                        {
                            Vector256<float> sum = Avx.Multiply(vYs3, pBuf[v]);
                            sum = Avx.Add(sum, Avx.Multiply(vYs2, qBuf[v]));
                            sum = Avx.Add(sum, Avx.Multiply(vYs, cBuf[v]));
                            sum = Avx.Add(sum, r1Buf[v]);
                            Vector256<float> val = Avx.Multiply(sum, vScale);
                            WriteOrAccumulate(ref dstRef, rowBase + (v << 3), val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                        }
                    }

                    if (octave < lastOctave)
                    {
                        octSeed++;
                        amp *= gain;
                        for (int r = 0; r < tileRows; r++)
                        {
                            yBuf[r] *= lacunarity;
                        }
                        for (int v = 0; v < stripVecs; v++)
                        {
                            xBuf[v] = Avx.Multiply(xBuf[v], vLac);
                        }
                    }
                }
            }
        }

        if (vecWidth < width)
        {
            FillTailRows2(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, vecWidth, destRowBase);
        }
    }

    [SkipLocalsInit]
    private static void FillValueCubic3D(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        const int MaxStripVecs = 4; // 32 columns per strip -> 4 KiB L1-resident cache
        int width = region.Width;
        int height = region.Height;
        int vecWidth = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        bool isSingle = fractal.Type == FractalType.None || octaves <= 1;
        int actualOctaves = isSingle ? 1 : octaves;
        int lastOctave = actualOctaves - 1;
        FractalType fType = fractal.Type;
        float lacunarity = fractal.Lacunarity;
        float gain = fractal.Gain;
        float ppStr = fractal.PingPongStrength;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> vScale = Vector256.Create(ValueCubicScale3D);
        Vector256<float> stepOffsets = BuildStepOffsets(step);
        ref float dstRef = ref MemoryMarshal.GetReference(destination);

        float* yBuf = stackalloc float[MaxTileRows];
        Vector256<float>* xBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<int>* x1Buf = stackalloc Vector256<int>[MaxStripVecs];
        int* x1ScalarBuf = stackalloc int[MaxStripVecs];
        Vector256<float>* xsBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xs2Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xs3Buf = stackalloc Vector256<float>[MaxStripVecs];

        // Layout: [v * 16 + zPlane * 4 + ySlot] for rBuf (64 vecs = 2 KiB)
        // Layout: [v * 16 + zPlane * 4 + coeff] (p, q, c, b) for coeffBuf (64 vecs = 2 KiB)
        Vector256<float>* rBuf = stackalloc Vector256<float>[MaxStripVecs * 16];
        Vector256<float>* coeffBuf = stackalloc Vector256<float>[MaxStripVecs * 16];

        int tileRowCap = Math.Clamp(4096 / Math.Max(vecWidth, 8), 1, MaxTileRows);
        int z = Math.DivRem(firstRow, height, out int y);
        int remaining = rowCount;
        int curRow = firstRow;

        while (remaining > 0)
        {
            int tileRows = Math.Min(Math.Min(tileRowCap, height - y), remaining);
            float baseZ = (originZ + (z * step)) * frequency;

            for (int colBase = 0; colBase < vecWidth; colBase += MaxStripVecs * 8)
            {
                int stripVecs = Math.Min(MaxStripVecs, (vecWidth - colBase) >> 3);

                for (int r = 0; r < tileRows; r++)
                {
                    yBuf[r] = (originY + ((y + r) * step)) * frequency;
                }

                for (int v = 0; v < stripVecs; v++)
                {
                    int col = colBase + (v << 3);
                    xBuf[v] = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                }

                float zk = baseZ;
                float amp = fractal.Bounding;
                int octSeed = seed;

                for (int octave = 0; octave < actualOctaves; octave++)
                {
                    float octAmp = (!isSingle && lastOctaveFade != 1f && octave == lastOctave) ? amp * lastOctaveFade : amp;
                    int z1 = FastFloorScalar(zk);
                    float zs = zk - z1;
                    float zs2 = zs * zs;
                    float zs3 = zs2 * zs;
                    Vector256<float> vZs = Vector256.Create(zs);
                    Vector256<float> vZs2 = Vector256.Create(zs2);
                    Vector256<float> vZs3 = Vector256.Create(zs3);

                    int z1p = unchecked(z1 * Hashing.PrimeZ);
                    int sz0 = octSeed ^ unchecked(z1p - Hashing.PrimeZ);
                    int sz1 = octSeed ^ z1p;
                    int sz2 = octSeed ^ unchecked(z1p + Hashing.PrimeZ);
                    int sz3 = octSeed ^ unchecked(z1p + (Hashing.PrimeZ * 2));

                    uint uniformMask = 0;
                    for (int v = 0; v < stripVecs; v++)
                    {
                        Vector256<float> vx = xBuf[v];
                        Vector256<int> x1 = FastFloor256(vx);
                        x1Buf[v] = x1;
                        Vector256<float> xs = Avx.Subtract(vx, Avx.ConvertToVector256Single(x1));
                        Vector256<float> xs2 = Avx.Multiply(xs, xs);
                        xsBuf[v] = xs;
                        xs2Buf[v] = xs2;
                        xs3Buf[v] = Avx.Multiply(xs2, xs);
                        if (IsUniformInt256(x1, out int x1s))
                        {
                            uniformMask |= 1u << v;
                            x1ScalarBuf[v] = x1s;
                        }
                    }

                    int cachedY1 = 0;
                    bool hasCache = false;

                    for (int r = 0; r < tileRows; r++)
                    {
                        float yk = yBuf[r];
                        int y1 = FastFloorScalar(yk);
                        float ys = yk - y1;
                        float ys2 = ys * ys;
                        float ys3 = ys2 * ys;
                        Vector256<float> vYs = Vector256.Create(ys);
                        Vector256<float> vYs2 = Vector256.Create(ys2);
                        Vector256<float> vYs3 = Vector256.Create(ys3);

                        if (!hasCache || y1 != cachedY1)
                        {
                            int y1p = unchecked(y1 * Hashing.PrimeY);
                            if (hasCache && y1 == cachedY1 + 1)
                            {
                                int y3p = unchecked(y1p + (Hashing.PrimeY * 2));
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    bool uni = (uniformMask & (1u << v)) != 0;
                                    int vb = v * 16;
                                    SlideCubicPlane(rBuf + vb + 0, coeffBuf + vb + 0, sz0 ^ y3p, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    SlideCubicPlane(rBuf + vb + 4, coeffBuf + vb + 4, sz1 ^ y3p, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    SlideCubicPlane(rBuf + vb + 8, coeffBuf + vb + 8, sz2 ^ y3p, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    SlideCubicPlane(rBuf + vb + 12, coeffBuf + vb + 12, sz3 ^ y3p, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                }
                            }
                            else
                            {
                                int y0p = unchecked(y1p - Hashing.PrimeY);
                                int y2p = unchecked(y1p + Hashing.PrimeY);
                                int y3p = unchecked(y1p + (Hashing.PrimeY * 2));
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    bool uni = (uniformMask & (1u << v)) != 0;
                                    int vb = v * 16;
                                    FillCubicPlane(rBuf + vb + 0, coeffBuf + vb + 0, sz0, y0p, y1p, y2p, y3p, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    FillCubicPlane(rBuf + vb + 4, coeffBuf + vb + 4, sz1, y0p, y1p, y2p, y3p, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    FillCubicPlane(rBuf + vb + 8, coeffBuf + vb + 8, sz2, y0p, y1p, y2p, y3p, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                    FillCubicPlane(rBuf + vb + 12, coeffBuf + vb + 12, sz3, y0p, y1p, y2p, y3p, x1Buf[v], x1ScalarBuf[v], uni, xsBuf[v], xs2Buf[v], xs3Buf[v]);
                                }
                            }

                            cachedY1 = y1;
                            hasCache = true;
                        }

                        int rowBase = ((curRow - destRowBase + r) * width) + colBase;
                        for (int v = 0; v < stripVecs; v++)
                        {
                            Vector256<float>* cb = coeffBuf + (v * 16);
                            Vector256<float> p0 = EvalCubicCoeffs(cb + 0, vYs, vYs2, vYs3);
                            Vector256<float> p1 = EvalCubicCoeffs(cb + 4, vYs, vYs2, vYs3);
                            Vector256<float> p2 = EvalCubicCoeffs(cb + 8, vYs, vYs2, vYs3);
                            Vector256<float> p3 = EvalCubicCoeffs(cb + 12, vYs, vYs2, vYs3);
                            Vector256<float> val = Avx.Multiply(CubicLerp256(p0, p1, p2, p3, vZs, vZs2, vZs3), vScale);
                            WriteOrAccumulate(ref dstRef, rowBase + (v << 3), val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                        }
                    }

                    if (octave < lastOctave)
                    {
                        octSeed++;
                        amp *= gain;
                        zk *= lacunarity;
                        for (int r = 0; r < tileRows; r++)
                        {
                            yBuf[r] *= lacunarity;
                        }
                        for (int v = 0; v < stripVecs; v++)
                        {
                            xBuf[v] = Avx.Multiply(xBuf[v], vLac);
                        }
                    }
                }
            }

            curRow += tileRows;
            remaining -= tileRows;
            y += tileRows;
            if (y == height)
            {
                y = 0;
                z++;
            }
        }

        if (vecWidth < width)
        {
            FillTailRows3(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, vecWidth, destRowBase);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> EvalCubicRow(
        int syz, Vector256<int> x1Vec, int x1Scalar, bool isUniform,
        Vector256<float> xs, Vector256<float> xs2, Vector256<float> xs3)
    {
        if (isUniform)
        {
            int xp1 = unchecked(x1Scalar * Hashing.PrimeX);
            float a = ValCoordScalar(syz, unchecked(xp1 - Hashing.PrimeX));
            float b = ValCoordScalar(syz, xp1);
            float c = ValCoordScalar(syz, unchecked(xp1 + Hashing.PrimeX));
            float d = ValCoordScalar(syz, unchecked(xp1 + (Hashing.PrimeX * 2)));
            float ab = a - b;
            float p = (d - c) - ab;
            float q = ab - p;
            float r = c - a;
            Vector256<float> sum = Avx.Multiply(xs3, Vector256.Create(p));
            sum = Avx.Add(sum, Avx.Multiply(xs2, Vector256.Create(q)));
            sum = Avx.Add(sum, Avx.Multiply(xs, Vector256.Create(r)));
            return Avx.Add(sum, Vector256.Create(b));
        }

        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> xp1v = Avx2.MultiplyLow(x1Vec, px);
        return CubicLerp256(
            ValCoordVec(syz, Avx2.Subtract(xp1v, px)),
            ValCoordVec(syz, xp1v),
            ValCoordVec(syz, Avx2.Add(xp1v, px)),
            ValCoordVec(syz, Avx2.Add(xp1v, Vector256.Create(unchecked(Hashing.PrimeX * 2)))),
            xs, xs2, xs3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FillCubicPlane(
        Vector256<float>* rSlot, Vector256<float>* cSlot,
        int sz, int y0p, int y1p, int y2p, int y3p,
        Vector256<int> x1Vec, int x1Scalar, bool isUniform,
        Vector256<float> xs, Vector256<float> xs2, Vector256<float> xs3)
    {
        Vector256<float> a = EvalCubicRow(sz ^ y0p, x1Vec, x1Scalar, isUniform, xs, xs2, xs3);
        Vector256<float> b = EvalCubicRow(sz ^ y1p, x1Vec, x1Scalar, isUniform, xs, xs2, xs3);
        Vector256<float> c = EvalCubicRow(sz ^ y2p, x1Vec, x1Scalar, isUniform, xs, xs2, xs3);
        Vector256<float> d = EvalCubicRow(sz ^ y3p, x1Vec, x1Scalar, isUniform, xs, xs2, xs3);
        rSlot[0] = a; rSlot[1] = b; rSlot[2] = c; rSlot[3] = d;
        Vector256<float> ab = Avx.Subtract(a, b);
        Vector256<float> p = Avx.Subtract(Avx.Subtract(d, c), ab);
        cSlot[0] = p;
        cSlot[1] = Avx.Subtract(ab, p);
        cSlot[2] = Avx.Subtract(c, a);
        cSlot[3] = b;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SlideCubicPlane(
        Vector256<float>* rSlot, Vector256<float>* cSlot,
        int sy3z, Vector256<int> x1Vec, int x1Scalar, bool isUniform,
        Vector256<float> xs, Vector256<float> xs2, Vector256<float> xs3)
    {
        Vector256<float> a = rSlot[1];
        Vector256<float> b = rSlot[2];
        Vector256<float> c = rSlot[3];
        Vector256<float> d = EvalCubicRow(sy3z, x1Vec, x1Scalar, isUniform, xs, xs2, xs3);
        rSlot[0] = a; rSlot[1] = b; rSlot[2] = c; rSlot[3] = d;
        Vector256<float> ab = Avx.Subtract(a, b);
        Vector256<float> p = Avx.Subtract(Avx.Subtract(d, c), ab);
        cSlot[0] = p;
        cSlot[1] = Avx.Subtract(ab, p);
        cSlot[2] = Avx.Subtract(c, a);
        cSlot[3] = b;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> EvalCubicCoeffs(
        Vector256<float>* cSlot, Vector256<float> t, Vector256<float> t2, Vector256<float> t3)
    {
        Vector256<float> sum = Avx.Multiply(t3, cSlot[0]);
        sum = Avx.Add(sum, Avx.Multiply(t2, cSlot[1]));
        sum = Avx.Add(sum, Avx.Multiply(t, cSlot[2]));
        return Avx.Add(sum, cSlot[3]);
    }

    // =========================================================================
    // 3. PERLIN NOISE (2D & 3D)
    // =========================================================================

    [SkipLocalsInit]
    private static void FillPerlin2D(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        const int MaxStripVecs = 8;
        int width = region.Width;
        int vecWidth = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        bool isSingle = fractal.Type == FractalType.None || octaves <= 1;
        int actualOctaves = isSingle ? 1 : octaves;
        int lastOctave = actualOctaves - 1;
        FractalType fType = fractal.Type;
        float lacunarity = fractal.Lacunarity;
        float gain = fractal.Gain;
        float ppStr = fractal.PingPongStrength;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> vOne = Vector256.Create(1f);
        Vector256<float> vScale = Vector256.Create(PerlinScale2D);
        Vector256<float> stepOffsets = BuildStepOffsets(step);
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        ReadOnlySpan<float> grad2 = Tables.Gradients2D;

        float* yBuf = stackalloc float[MaxTileRows];
        Vector256<float>* xBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<int>* x0Buf = stackalloc Vector256<int>[MaxStripVecs];
        int* x0ScalarBuf = stackalloc int[MaxStripVecs];
        Vector256<float>* xd0Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xd1Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xsBuf = stackalloc Vector256<float>[MaxStripVecs];

        // Cached per vector: [v * 8 + (0..7)] = tx00, yg00, tx10, yg10, tx01, yg01, tx11, yg11.
        Vector256<float>* edgeBuf = stackalloc Vector256<float>[MaxStripVecs * 8];

        int tileRowCap = Math.Clamp(4096 / Math.Max(vecWidth, 8), 1, MaxTileRows);
        int endRow = firstRow + rowCount;

        for (int tileRow = firstRow; tileRow < endRow; tileRow += tileRowCap)
        {
            int tileRows = Math.Min(tileRowCap, endRow - tileRow);

            for (int colBase = 0; colBase < vecWidth; colBase += MaxStripVecs * 8)
            {
                int stripVecs = Math.Min(MaxStripVecs, (vecWidth - colBase) >> 3);

                for (int r = 0; r < tileRows; r++)
                {
                    yBuf[r] = (originY + ((tileRow + r) * step)) * frequency;
                }

                for (int v = 0; v < stripVecs; v++)
                {
                    int col = colBase + (v << 3);
                    xBuf[v] = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                }

                float amp = fractal.Bounding;
                int octSeed = seed;

                for (int octave = 0; octave < actualOctaves; octave++)
                {
                    float octAmp = (!isSingle && lastOctaveFade != 1f && octave == lastOctave) ? amp * lastOctaveFade : amp;
                    uint uniformMask = 0;
                    for (int v = 0; v < stripVecs; v++)
                    {
                        Vector256<float> vx = xBuf[v];
                        Vector256<int> x0 = FastFloor256(vx);
                        Vector256<float> xd0 = Avx.Subtract(vx, Avx.ConvertToVector256Single(x0));
                        x0Buf[v] = x0;
                        xd0Buf[v] = xd0;
                        xd1Buf[v] = Avx.Subtract(xd0, vOne);
                        xsBuf[v] = InterpQuintic256(xd0);
                        if (IsUniformInt256(x0, out int x0s))
                        {
                            uniformMask |= 1u << v;
                            x0ScalarBuf[v] = x0s;
                        }
                    }

                    int cachedY0 = 0;
                    bool hasCache = false;

                    for (int r = 0; r < tileRows; r++)
                    {
                        float yk = yBuf[r];
                        int y0 = FastFloorScalar(yk);
                        float yd0 = yk - y0;
                        float yd1 = yd0 - 1f;
                        float ys = InterpQuinticScalar(yd0);
                        Vector256<float> vYd0 = Vector256.Create(yd0);
                        Vector256<float> vYd1 = Vector256.Create(yd1);
                        Vector256<float> vYs = Vector256.Create(ys);

                        if (!hasCache || y0 != cachedY0)
                        {
                            int y0p = unchecked(y0 * Hashing.PrimeY);
                            int y1p = unchecked(y0p + Hashing.PrimeY);
                            if (hasCache && y0 == cachedY0 + 1)
                            {
                                int sy1 = octSeed ^ y1p;
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    Vector256<float>* eb = edgeBuf + (v * 8);
                                    eb[0] = eb[4]; eb[1] = eb[5]; eb[2] = eb[6]; eb[3] = eb[7];
                                    FillPerlin2Edge(grad2, sy1, x0Buf[v], x0ScalarBuf[v], (uniformMask & (1u << v)) != 0, xd0Buf[v], xd1Buf[v], eb + 4);
                                }
                            }
                            else
                            {
                                int sy0 = octSeed ^ y0p;
                                int sy1 = octSeed ^ y1p;
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    bool uni = (uniformMask & (1u << v)) != 0;
                                    Vector256<float>* eb = edgeBuf + (v * 8);
                                    FillPerlin2Edge(grad2, sy0, x0Buf[v], x0ScalarBuf[v], uni, xd0Buf[v], xd1Buf[v], eb + 0);
                                    FillPerlin2Edge(grad2, sy1, x0Buf[v], x0ScalarBuf[v], uni, xd0Buf[v], xd1Buf[v], eb + 4);
                                }
                            }

                            cachedY0 = y0;
                            hasCache = true;
                        }

                        int rowBase = ((tileRow - destRowBase + r) * width) + colBase;
                        for (int v = 0; v < stripVecs; v++)
                        {
                            Vector256<float>* eb = edgeBuf + (v * 8);
                            Vector256<float> xs = xsBuf[v];
                            Vector256<float> g00 = Avx.Add(eb[0], Avx.Multiply(vYd0, eb[1]));
                            Vector256<float> g10 = Avx.Add(eb[2], Avx.Multiply(vYd0, eb[3]));
                            Vector256<float> g01 = Avx.Add(eb[4], Avx.Multiply(vYd1, eb[5]));
                            Vector256<float> g11 = Avx.Add(eb[6], Avx.Multiply(vYd1, eb[7]));
                            Vector256<float> xf0 = Lerp256(g00, g10, xs);
                            Vector256<float> xf1 = Lerp256(g01, g11, xs);
                            Vector256<float> val = Avx.Multiply(Lerp256(xf0, xf1, vYs), vScale);
                            WriteOrAccumulate(ref dstRef, rowBase + (v << 3), val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                        }
                    }

                    if (octave < lastOctave)
                    {
                        octSeed++;
                        amp *= gain;
                        for (int r = 0; r < tileRows; r++)
                        {
                            yBuf[r] *= lacunarity;
                        }
                        for (int v = 0; v < stripVecs; v++)
                        {
                            xBuf[v] = Avx.Multiply(xBuf[v], vLac);
                        }
                    }
                }
            }
        }

        if (vecWidth < width)
        {
            FillTailRows2(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, vecWidth, destRowBase);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FillPerlin2Edge(
        ReadOnlySpan<float> grad2, int sy, Vector256<int> x0Vec, int x0Scalar, bool isUniform,
        Vector256<float> xd0, Vector256<float> xd1, Vector256<float>* dst)
    {
        if (isUniform)
        {
            ref float gRef = ref MemoryMarshal.GetReference(grad2);
            int xp0 = unchecked(x0Scalar * Hashing.PrimeX);
            int h0 = unchecked((sy ^ xp0) * Mixer);
            h0 ^= h0 >> 15;
            h0 &= 127 << 1;
            int h1 = unchecked((sy ^ (xp0 + Hashing.PrimeX)) * Mixer);
            h1 ^= h1 >> 15;
            h1 &= 127 << 1;

            dst[0] = Avx.Multiply(xd0, Vector256.Create(Unsafe.Add(ref gRef, (nint)(uint)h0)));
            dst[1] = Vector256.Create(Unsafe.Add(ref gRef, (nint)(uint)(h0 | 1)));
            dst[2] = Avx.Multiply(xd1, Vector256.Create(Unsafe.Add(ref gRef, (nint)(uint)h1)));
            dst[3] = Vector256.Create(Unsafe.Add(ref gRef, (nint)(uint)(h1 | 1)));
            return;
        }

        Vector256<int> vSy = Vector256.Create(sy);
        Vector256<int> vMix = Vector256.Create(Mixer);
        Vector256<int> xp0v = Avx2.MultiplyLow(x0Vec, Vector256.Create(Hashing.PrimeX));
        Vector256<int> xp1v = Avx2.Add(xp0v, Vector256.Create(Hashing.PrimeX));

        Vector256<int> h0v = Avx2.MultiplyLow(Avx2.Xor(vSy, xp0v), vMix);
        h0v = Avx2.Xor(h0v, Avx2.ShiftRightArithmetic(h0v, 15));
        DecodeGrad2Components(h0v, out Vector256<float> xg0, out Vector256<float> yg0);
        dst[0] = Avx.Multiply(xd0, xg0);
        dst[1] = yg0;

        Vector256<int> h1v = Avx2.MultiplyLow(Avx2.Xor(vSy, xp1v), vMix);
        h1v = Avx2.Xor(h1v, Avx2.ShiftRightArithmetic(h1v, 15));
        DecodeGrad2Components(h1v, out Vector256<float> xg1, out Vector256<float> yg1);
        dst[2] = Avx.Multiply(xd1, xg1);
        dst[3] = yg1;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DecodeGrad2Components(Vector256<int> hash, out Vector256<float> xg, out Vector256<float> yg)
    {
        Vector256<int> p = Avx2.ShiftRightLogical(hash, 1) & Vector256.Create(127);
        Vector256<int> div24 = Avx2.ShiftRightLogical(Avx2.MultiplyLow(p, Vector256.Create(43)), 10);
        Vector256<int> mul24 = Avx2.Add(Avx2.ShiftLeftLogical(div24, 4), Avx2.ShiftLeftLogical(div24, 3));
        Vector256<int> rem = Avx2.Subtract(p, mul24);
        Vector256<int> isTail = Avx2.CompareEqual(div24, Vector256.Create(5));
        Vector256<int> q = Avx2.Add(rem, Avx2.And(isTail, Avx2.Add(Avx2.Add(rem, rem), Vector256.Create(1))));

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

        xg = Avx.Xor(Avx2.PermuteVar8x32(magsX, entry), (Avx2.ShiftLeftLogical(entry, 28) & signMask).AsSingle());
        yg = Avx.Xor(Avx2.PermuteVar8x32(magsY, entry), (Avx2.ShiftLeftLogical(entry, 27) & signMask).AsSingle());
    }

    [SkipLocalsInit]
    private static void FillPerlin3D(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        const int MaxStripVecs = 4; // 32 columns per strip -> 3 KiB L1-resident cache
        int width = region.Width;
        int height = region.Height;
        int vecWidth = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        bool isSingle = fractal.Type == FractalType.None || octaves <= 1;
        int actualOctaves = isSingle ? 1 : octaves;
        int lastOctave = actualOctaves - 1;
        FractalType fType = fractal.Type;
        float lacunarity = fractal.Lacunarity;
        float gain = fractal.Gain;
        float ppStr = fractal.PingPongStrength;
        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> vOne = Vector256.Create(1f);
        Vector256<float> vScale = Vector256.Create(PerlinScale3D);
        Vector256<float> stepOffsets = BuildStepOffsets(step);
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        ReadOnlySpan<float> grad3 = Tables.Gradients3D;
        ReadOnlySpan<int> gradCodes3 = Tables.GradientCodes3D;

        float* yBuf = stackalloc float[MaxTileRows];
        Vector256<float>* xBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<int>* x0Buf = stackalloc Vector256<int>[MaxStripVecs];
        int* x0ScalarBuf = stackalloc int[MaxStripVecs];
        Vector256<float>* xd0Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xd1Buf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* xsBuf = stackalloc Vector256<float>[MaxStripVecs];

        // 8 corners per vector * 3 vectors (xTerm, yg, zTermPlus0) = 24 vecs/stripVec (3 KiB total).
        // Slot order per vector (each corner = 3 vecs):
        //   y0 slab (0..11):  000(0..2), 100(3..5), 001(6..8), 101(9..11)
        //   y1 slab (12..23): 010(12..14), 110(15..17), 011(18..20), 111(21..23)
        Vector256<float>* cornerBuf = stackalloc Vector256<float>[MaxStripVecs * 24];

        int tileRowCap = Math.Clamp(4096 / Math.Max(vecWidth, 8), 1, MaxTileRows);
        int z = Math.DivRem(firstRow, height, out int y);
        int remaining = rowCount;
        int curRow = firstRow;

        while (remaining > 0)
        {
            int tileRows = Math.Min(Math.Min(tileRowCap, height - y), remaining);
            float baseZ = (originZ + (z * step)) * frequency;

            for (int colBase = 0; colBase < vecWidth; colBase += MaxStripVecs * 8)
            {
                int stripVecs = Math.Min(MaxStripVecs, (vecWidth - colBase) >> 3);

                for (int r = 0; r < tileRows; r++)
                {
                    yBuf[r] = (originY + ((y + r) * step)) * frequency;
                }

                for (int v = 0; v < stripVecs; v++)
                {
                    int col = colBase + (v << 3);
                    xBuf[v] = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                }

                float zk = baseZ;
                float amp = fractal.Bounding;
                int octSeed = seed;

                for (int octave = 0; octave < actualOctaves; octave++)
                {
                    float octAmp = (!isSingle && lastOctaveFade != 1f && octave == lastOctave) ? amp * lastOctaveFade : amp;
                    int z0 = FastFloorScalar(zk);
                    float zd0 = zk - z0;
                    float zd1 = zd0 - 1f;
                    float zs = InterpQuinticScalar(zd0);
                    Vector256<float> vZs = Vector256.Create(zs);
                    int z0p = unchecked(z0 * Hashing.PrimeZ);
                    int z1p = unchecked(z0p + Hashing.PrimeZ);
                    int sz0 = octSeed ^ z0p;
                    int sz1 = octSeed ^ z1p;

                    uint uniformMask = 0;
                    for (int v = 0; v < stripVecs; v++)
                    {
                        Vector256<float> vx = xBuf[v];
                        Vector256<int> x0 = FastFloor256(vx);
                        Vector256<float> xd0 = Avx.Subtract(vx, Avx.ConvertToVector256Single(x0));
                        x0Buf[v] = x0;
                        xd0Buf[v] = xd0;
                        xd1Buf[v] = Avx.Subtract(xd0, vOne);
                        xsBuf[v] = InterpQuintic256(xd0);
                        if (IsUniformInt256(x0, out int x0s))
                        {
                            uniformMask |= 1u << v;
                            x0ScalarBuf[v] = x0s;
                        }
                    }

                    int cachedY0 = 0;
                    bool hasCache = false;

                    for (int r = 0; r < tileRows; r++)
                    {
                        float yk = yBuf[r];
                        int y0 = FastFloorScalar(yk);
                        float yd0 = yk - y0;
                        float yd1 = yd0 - 1f;
                        float ys = InterpQuinticScalar(yd0);
                        Vector256<float> vYd0 = Vector256.Create(yd0);
                        Vector256<float> vYd1 = Vector256.Create(yd1);
                        Vector256<float> vYs = Vector256.Create(ys);

                        if (!hasCache || y0 != cachedY0)
                        {
                            int y0p = unchecked(y0 * Hashing.PrimeY);
                            int y1p = unchecked(y0p + Hashing.PrimeY);
                            if (hasCache && y0 == cachedY0 + 1)
                            {
                                int sy1z0 = sz0 ^ y1p;
                                int sy1z1 = sz1 ^ y1p;
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    bool uni = (uniformMask & (1u << v)) != 0;
                                    Vector256<float>* cb = cornerBuf + (v * 24);
                                    for (int k = 0; k < 12; k++) cb[k] = cb[k + 12];
                                    FillPerlin3Slab(grad3, gradCodes3, sy1z0, sy1z1, x0Buf[v], x0ScalarBuf[v], uni, xd0Buf[v], xd1Buf[v], zd0, zd1, cb + 12);
                                }
                            }
                            else
                            {
                                int sy0z0 = sz0 ^ y0p;
                                int sy0z1 = sz1 ^ y0p;
                                int sy1z0 = sz0 ^ y1p;
                                int sy1z1 = sz1 ^ y1p;
                                for (int v = 0; v < stripVecs; v++)
                                {
                                    bool uni = (uniformMask & (1u << v)) != 0;
                                    Vector256<float>* cb = cornerBuf + (v * 24);
                                    FillPerlin3Slab(grad3, gradCodes3, sy0z0, sy0z1, x0Buf[v], x0ScalarBuf[v], uni, xd0Buf[v], xd1Buf[v], zd0, zd1, cb + 0);
                                    FillPerlin3Slab(grad3, gradCodes3, sy1z0, sy1z1, x0Buf[v], x0ScalarBuf[v], uni, xd0Buf[v], xd1Buf[v], zd0, zd1, cb + 12);
                                }
                            }

                            cachedY0 = y0;
                            hasCache = true;
                        }

                        int rowBase = ((curRow - destRowBase + r) * width) + colBase;
                        for (int v = 0; v < stripVecs; v++)
                        {
                            Vector256<float>* cb = cornerBuf + (v * 24);
                            Vector256<float> xs = xsBuf[v];

                            Vector256<float> g000 = Avx.Add(Avx.Add(cb[0], Avx.Multiply(vYd0, cb[1])), cb[2]);
                            Vector256<float> g100 = Avx.Add(Avx.Add(cb[3], Avx.Multiply(vYd0, cb[4])), cb[5]);
                            Vector256<float> g001 = Avx.Add(Avx.Add(cb[6], Avx.Multiply(vYd0, cb[7])), cb[8]);
                            Vector256<float> g101 = Avx.Add(Avx.Add(cb[9], Avx.Multiply(vYd0, cb[10])), cb[11]);

                            Vector256<float> g010 = Avx.Add(Avx.Add(cb[12], Avx.Multiply(vYd1, cb[13])), cb[14]);
                            Vector256<float> g110 = Avx.Add(Avx.Add(cb[15], Avx.Multiply(vYd1, cb[16])), cb[17]);
                            Vector256<float> g011 = Avx.Add(Avx.Add(cb[18], Avx.Multiply(vYd1, cb[19])), cb[20]);
                            Vector256<float> g111 = Avx.Add(Avx.Add(cb[21], Avx.Multiply(vYd1, cb[22])), cb[23]);

                            Vector256<float> xf00 = Lerp256(g000, g100, xs);
                            Vector256<float> xf10 = Lerp256(g010, g110, xs);
                            Vector256<float> xf01 = Lerp256(g001, g101, xs);
                            Vector256<float> xf11 = Lerp256(g011, g111, xs);
                            Vector256<float> yf0 = Lerp256(xf00, xf10, vYs);
                            Vector256<float> yf1 = Lerp256(xf01, xf11, vYs);
                            Vector256<float> val = Avx.Multiply(Lerp256(yf0, yf1, vZs), vScale);
                            WriteOrAccumulate(ref dstRef, rowBase + (v << 3), val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                        }
                    }

                    if (octave < lastOctave)
                    {
                        octSeed++;
                        amp *= gain;
                        zk *= lacunarity;
                        for (int r = 0; r < tileRows; r++)
                        {
                            yBuf[r] *= lacunarity;
                        }
                        for (int v = 0; v < stripVecs; v++)
                        {
                            xBuf[v] = Avx.Multiply(xBuf[v], vLac);
                        }
                    }
                }
            }

            curRow += tileRows;
            remaining -= tileRows;
            y += tileRows;
            if (y == height)
            {
                y = 0;
                z++;
            }
        }

        if (vecWidth < width)
        {
            FillTailRows3(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, vecWidth, destRowBase);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FillPerlin3Slab(
        ReadOnlySpan<float> grad3, ReadOnlySpan<int> gradCodes3,
        int syz0, int syz1, Vector256<int> x0Vec, int x0Scalar, bool isUniform,
        Vector256<float> xd0, Vector256<float> xd1, float zd0, float zd1,
        Vector256<float>* dst)
    {
        if (isUniform)
        {
            ref float gRef = ref MemoryMarshal.GetReference(grad3);
            int xp0 = unchecked(x0Scalar * Hashing.PrimeX);
            int xp1 = unchecked(xp0 + Hashing.PrimeX);
            FillPerlin3CornerScalar(ref gRef, syz0, xp0, xd0, zd0, dst + 0);
            FillPerlin3CornerScalar(ref gRef, syz0, xp1, xd1, zd0, dst + 3);
            FillPerlin3CornerScalar(ref gRef, syz1, xp0, xd0, zd1, dst + 6);
            FillPerlin3CornerScalar(ref gRef, syz1, xp1, xd1, zd1, dst + 9);
            return;
        }

        Vector256<int> xp0v = Avx2.MultiplyLow(x0Vec, Vector256.Create(Hashing.PrimeX));
        Vector256<int> xp1v = Avx2.Add(xp0v, Vector256.Create(Hashing.PrimeX));
        fixed (int* codesPtr = gradCodes3)
        {
            FillPerlin3CornerVec(codesPtr, syz0, xp0v, xd0, zd0, dst + 0);
            FillPerlin3CornerVec(codesPtr, syz0, xp1v, xd1, zd0, dst + 3);
            FillPerlin3CornerVec(codesPtr, syz1, xp0v, xd0, zd1, dst + 6);
            FillPerlin3CornerVec(codesPtr, syz1, xp1v, xd1, zd1, dst + 9);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FillPerlin3CornerScalar(
        ref float gRef, int syz, int xp, Vector256<float> xd, float zd, Vector256<float>* dst)
    {
        int h = unchecked((syz ^ xp) * Mixer);
        h ^= h >> 15;
        h &= 63 << 2;
        float gx = Unsafe.Add(ref gRef, (nint)(uint)h);
        float gy = Unsafe.Add(ref gRef, (nint)(uint)(h | 1));
        float gz = Unsafe.Add(ref gRef, (nint)(uint)(h | 2));

        Vector256<float> signMask = Vector256.Create(unchecked((int)0x8000_0000)).AsSingle();
        dst[0] = gx == 0f ? Vector256<float>.Zero : (gx > 0f ? xd : Avx.Xor(xd, signMask));
        dst[1] = Vector256.Create(gy);
        float zt = gz == 0f ? 0f : (gz > 0f ? zd : -zd);
        dst[2] = Vector256.Create(zt + 0f);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FillPerlin3CornerVec(
        int* codesPtr, int syz, Vector256<int> xp, Vector256<float> xd, float zd, Vector256<float>* dst)
    {
        Vector256<int> h = Avx2.MultiplyLow(Avx2.Xor(Vector256.Create(syz), xp), Vector256.Create(Mixer));
        h = Avx2.Xor(h, Avx2.ShiftRightArithmetic(h, 15));
        Vector256<int> idx = Avx2.And(Avx2.ShiftRightLogical(h, 2), Vector256.Create(63));
        Vector256<int> code = Avx2.GatherVector256(codesPtr, idx, 4);
        Vector256<int> zeroAxis = Avx2.And(code, Vector256.Create(3));
        Vector256<int> signMask = Vector256.Create(unchecked((int)0x8000_0000));

        Vector256<float> xSign = Avx2.And(Avx2.ShiftLeftLogical(code, 29), signMask).AsSingle();
        Vector256<float> ySign = Avx2.And(Avx2.ShiftLeftLogical(code, 28), signMask).AsSingle();
        Vector256<float> zSign = Avx2.And(Avx2.ShiftLeftLogical(code, 27), signMask).AsSingle();

        dst[0] = Avx.AndNot(Avx2.CompareEqual(zeroAxis, Vector256<int>.Zero).AsSingle(), Avx.Xor(xd, xSign));
        dst[1] = Avx.AndNot(Avx2.CompareEqual(zeroAxis, Vector256.Create(1)).AsSingle(), Avx.Xor(Vector256.Create(1f), ySign));
        Vector256<float> zTerm = Avx.AndNot(Avx2.CompareEqual(zeroAxis, Vector256.Create(2)).AsSingle(), Avx.Xor(Vector256.Create(zd), zSign));
        dst[2] = Avx.Add(zTerm, Vector256<float>.Zero);
    }

    // =========================================================================
    // 4. CELLULAR NOISE (2D & 3D)
    // =========================================================================

    [SkipLocalsInit]
    private static void FillCellular2D(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion2D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        const int MaxStripVecs = 8;
        int width = region.Width;
        int vecWidth = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        bool isSingle = fractal.Type == FractalType.None || octaves <= 1;
        int actualOctaves = isSingle ? 1 : octaves;
        int lastOctave = actualOctaves - 1;
        FractalType fType = fractal.Type;
        float lacunarity = fractal.Lacunarity;
        float gain = fractal.Gain;
        float ppStr = fractal.PingPongStrength;
        CellularDistanceFunction distFunc = kernel.CellularDistance;
        CellularReturnType retType = kernel.CellularReturn;
        float jitterMod = kernel.CellularJitter;
        float jitter = CellularJitter2D * jitterMod;
        bool needsDist1 = retType >= CellularReturnType.Distance2;
        bool needsHash = retType == CellularReturnType.CellValue;

        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> stepOffsets = BuildStepOffsets(step);
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        ref float rand2Ref = ref MemoryMarshal.GetReference(Tables.RandVecs2D);

        float* yBuf = stackalloc float[MaxTileRows];
        Vector256<float>* xBuf = stackalloc Vector256<float>[MaxStripVecs];
        Vector256<float>* vx2Cache = stackalloc Vector256<float>[9];
        Vector256<float>* absXCache = stackalloc Vector256<float>[9];
        float* ryCache = stackalloc float[9];
        int* hashCache = stackalloc int[9];

        int tileRowCap = Math.Clamp(4096 / Math.Max(vecWidth, 8), 1, MaxTileRows);
        int endRow = firstRow + rowCount;

        for (int tileRow = firstRow; tileRow < endRow; tileRow += tileRowCap)
        {
            int tileRows = Math.Min(tileRowCap, endRow - tileRow);

            for (int colBase = 0; colBase < vecWidth; colBase += MaxStripVecs * 8)
            {
                int stripVecs = Math.Min(MaxStripVecs, (vecWidth - colBase) >> 3);

                for (int r = 0; r < tileRows; r++)
                {
                    yBuf[r] = (originY + ((tileRow + r) * step)) * frequency;
                }

                for (int v = 0; v < stripVecs; v++)
                {
                    int col = colBase + (v << 3);
                    xBuf[v] = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                }

                float amp = fractal.Bounding;
                int octSeed = seed;

                for (int octave = 0; octave < actualOctaves; octave++)
                {
                    float octAmp = (!isSingle && lastOctaveFade != 1f && octave == lastOctave) ? amp * lastOctaveFade : amp;
                    Vector<int> vSeedFallback = new(octSeed);

                    // Vector-outer, row-inner so xr is 100% constant down the column (zero cache thrashing!).
                    for (int v = 0; v < stripVecs; v++)
                    {
                        Vector256<float> vx = xBuf[v];
                        Vector256<int> xrVec = FastRound256(vx);
                        int colOff = colBase + (v << 3);

                        if (!IsUniformInt256(xrVec, out int xr))
                        {
                            FillCellular2DStraddling(
                                ref dstRef, ref rand2Ref, width, tileRow - destRowBase, tileRows, colOff, yBuf,
                                octSeed, vx, xrVec, distFunc, retType, jitter, jitterMod, needsDist1, needsHash,
                                fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                            continue;
                        }

                        float xiBase = xr - 1;
                        Vector256<float> vecXBase0 = Avx.Subtract(Vector256.Create(xiBase), vx);
                        Vector256<float> vecXBase1 = Avx.Subtract(Vector256.Create(xiBase + 1f), vx);
                        Vector256<float> vecXBase2 = Avx.Subtract(Vector256.Create(xiBase + 2f), vx);
                        int xp0 = unchecked((xr - 1) * Hashing.PrimeX);
                        int xp1 = unchecked(xp0 + Hashing.PrimeX);
                        int xp2 = unchecked(xp1 + Hashing.PrimeX);

                        int cachedYr = 0;
                        bool hasCache = false;

                        for (int r = 0; r < tileRows; r++)
                        {
                            float yk = yBuf[r];
                            int yr = FastRoundScalar(yk);

                            if (!hasCache || yr != cachedYr)
                            {
                                int yPrimedBase = unchecked((yr - 1) * Hashing.PrimeY);
                                int idx = 0;
                                for (int xo = 0; xo < 3; xo++)
                                {
                                    int xp = xo == 0 ? xp0 : (xo == 1 ? xp1 : xp2);
                                    Vector256<float> vxBase = xo == 0 ? vecXBase0 : (xo == 1 ? vecXBase1 : vecXBase2);
                                    int sx = octSeed ^ xp;
                                    int yp = yPrimedBase;
                                    for (int yo = 0; yo < 3; yo++)
                                    {
                                        int h = unchecked((sx ^ yp) * Mixer);
                                        int ti = h & (255 << 1);
                                        float rx = Unsafe.Add(ref rand2Ref, (nint)(uint)ti) * jitter;
                                        float ry = Unsafe.Add(ref rand2Ref, (nint)(uint)(ti | 1)) * jitter;
                                        Vector256<float> vecX = Avx.Add(vxBase, Vector256.Create(rx));
                                        if (distFunc != CellularDistanceFunction.Manhattan)
                                        {
                                            vx2Cache[idx] = Avx.Multiply(vecX, vecX);
                                        }
                                        if (distFunc == CellularDistanceFunction.Manhattan || distFunc == CellularDistanceFunction.Hybrid)
                                        {
                                            absXCache[idx] = Vector256.Abs(vecX);
                                        }
                                        ryCache[idx] = ry;
                                        hashCache[idx] = h;
                                        idx++;
                                        yp = unchecked(yp + Hashing.PrimeY);
                                    }
                                }
                                cachedYr = yr;
                                hasCache = true;
                            }

                            float yiBase = yr - 1;
                            float vyBase0 = yiBase - yk;
                            float vyBase1 = (yiBase + 1f) - yk;
                            float vyBase2 = (yiBase + 2f) - yk;

                            Vector256<float> val = EvalCellular2DCached(
                                vx2Cache, absXCache, ryCache, hashCache,
                                vyBase0, vyBase1, vyBase2, distFunc, retType, needsDist1, needsHash);
                            WriteOrAccumulate(ref dstRef, ((tileRow - destRowBase + r) * width) + colOff, val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                        }
                    }

                    if (octave < lastOctave)
                    {
                        octSeed++;
                        amp *= gain;
                        for (int r = 0; r < tileRows; r++)
                        {
                            yBuf[r] *= lacunarity;
                        }
                        for (int v = 0; v < stripVecs; v++)
                        {
                            xBuf[v] = Avx.Multiply(xBuf[v], vLac);
                        }
                    }
                }
            }
        }

        if (vecWidth < width)
        {
            FillTailRows2(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, vecWidth, destRowBase);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> EvalCellular2DCached(
        Vector256<float>* vx2, Vector256<float>* absX, float* ry, int* hashes,
        float vyBase0, float vyBase1, float vyBase2,
        CellularDistanceFunction distFunc, CellularReturnType retType,
        bool needsDist1, bool needsHash)
    {
        Vector256<float> dist0 = Vector256.Create(float.MaxValue);
        Vector256<float> dist1 = Vector256.Create(float.MaxValue);
        Vector256<int> closestHash = Vector256<int>.Zero;

        if (distFunc != CellularDistanceFunction.Manhattan && distFunc != CellularDistanceFunction.Hybrid)
        {
            // Fast path: Euclidean / EuclideanSq
            if (!needsDist1 && !needsHash)
            {
                for (int i = 0; i < 9; i += 3)
                {
                    float y0 = vyBase0 + ry[i];
                    float y1 = vyBase1 + ry[i + 1];
                    float y2 = vyBase2 + ry[i + 2];
                    dist0 = Avx.Min(Avx.Add(vx2[i], Vector256.Create(y0 * y0)), dist0);
                    dist0 = Avx.Min(Avx.Add(vx2[i + 1], Vector256.Create(y1 * y1)), dist0);
                    dist0 = Avx.Min(Avx.Add(vx2[i + 2], Vector256.Create(y2 * y2)), dist0);
                }
            }
            else
            {
                for (int i = 0; i < 9; i++)
                {
                    int yo = i % 3;
                    float vy = (yo == 0 ? vyBase0 : (yo == 1 ? vyBase1 : vyBase2)) + ry[i];
                    Vector256<float> d = Avx.Add(vx2[i], Vector256.Create(vy * vy));
                    UpdateCellularDistances(d, hashes[i], needsDist1, needsHash, ref dist0, ref dist1, ref closestHash);
                }
            }
        }
        else if (distFunc == CellularDistanceFunction.Manhattan)
        {
            for (int i = 0; i < 9; i++)
            {
                int yo = i % 3;
                float vy = (yo == 0 ? vyBase0 : (yo == 1 ? vyBase1 : vyBase2)) + ry[i];
                Vector256<float> d = Avx.Add(absX[i], Vector256.Create(MathF.Abs(vy)));
                UpdateCellularDistances(d, hashes[i], needsDist1, needsHash, ref dist0, ref dist1, ref closestHash);
            }
        }
        else
        {
            for (int i = 0; i < 9; i++)
            {
                int yo = i % 3;
                float vy = (yo == 0 ? vyBase0 : (yo == 1 ? vyBase1 : vyBase2)) + ry[i];
                Vector256<float> d = Avx.Add(
                    Avx.Add(absX[i], Vector256.Create(MathF.Abs(vy))),
                    Avx.Add(vx2[i], Vector256.Create(vy * vy)));
                UpdateCellularDistances(d, hashes[i], needsDist1, needsHash, ref dist0, ref dist1, ref closestHash);
            }
        }

        return FinishCellular256(dist0, dist1, closestHash, distFunc, retType);
    }

    [SkipLocalsInit]
    private static void FillCellular3D(
        in KernelConfig kernel, in FractalConfig fractal, int seed, float frequency,
        in GridRegion3D region, int octaves, float lastOctaveFade,
        Span<float> destination, int firstRow, int rowCount, int destRowBase)
    {
        const int MaxStripVecs = 8;
        int width = region.Width;
        int height = region.Height;
        int vecWidth = width & ~7;
        float step = region.Step;
        float originX = region.OriginX;
        float originY = region.OriginY;
        float originZ = region.OriginZ;
        bool isSingle = fractal.Type == FractalType.None || octaves <= 1;
        int actualOctaves = isSingle ? 1 : octaves;
        int lastOctave = actualOctaves - 1;
        FractalType fType = fractal.Type;
        float lacunarity = fractal.Lacunarity;
        float gain = fractal.Gain;
        float ppStr = fractal.PingPongStrength;
        CellularDistanceFunction distFunc = kernel.CellularDistance;
        CellularReturnType retType = kernel.CellularReturn;
        float jitterMod = kernel.CellularJitter;
        float jitter = CellularJitter3D * jitterMod;
        bool needsDist1 = retType >= CellularReturnType.Distance2;
        bool needsHash = retType == CellularReturnType.CellValue;

        Vector256<float> vFreq = Vector256.Create(frequency);
        Vector256<float> vLac = Vector256.Create(lacunarity);
        Vector256<float> stepOffsets = BuildStepOffsets(step);
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        ref float rand3Ref = ref MemoryMarshal.GetReference(Tables.RandVecs3D);

        float* yBuf = stackalloc float[MaxTileRows];
        Vector256<float>* xBuf = stackalloc Vector256<float>[MaxStripVecs];

        // 27 cached cells per (xr, yr, zr): vecX2 / absX (864 B each), ry, vz2, absZ, hash.
        Vector256<float>* vx2Cache = stackalloc Vector256<float>[27];
        Vector256<float>* absXCache = stackalloc Vector256<float>[27];
        float* ryCache = stackalloc float[27];
        float* vz2Cache = stackalloc float[27];
        float* absZCache = stackalloc float[27];
        int* hashCache = stackalloc int[27];

        int tileRowCap = Math.Clamp(4096 / Math.Max(vecWidth, 8), 1, MaxTileRows);
        int z = Math.DivRem(firstRow, height, out int y);
        int remaining = rowCount;
        int curRow = firstRow;

        while (remaining > 0)
        {
            int tileRows = Math.Min(Math.Min(tileRowCap, height - y), remaining);
            float baseZ = (originZ + (z * step)) * frequency;

            for (int colBase = 0; colBase < vecWidth; colBase += MaxStripVecs * 8)
            {
                int stripVecs = Math.Min(MaxStripVecs, (vecWidth - colBase) >> 3);

                for (int r = 0; r < tileRows; r++)
                {
                    yBuf[r] = (originY + ((y + r) * step)) * frequency;
                }

                for (int v = 0; v < stripVecs; v++)
                {
                    int col = colBase + (v << 3);
                    xBuf[v] = Avx.Multiply(Avx.Add(Vector256.Create(originX + (col * step)), stepOffsets), vFreq);
                }

                float zk = baseZ;
                float amp = fractal.Bounding;
                int octSeed = seed;

                for (int octave = 0; octave < actualOctaves; octave++)
                {
                    float octAmp = (!isSingle && lastOctaveFade != 1f && octave == lastOctave) ? amp * lastOctaveFade : amp;
                    int zr = FastRoundScalar(zk);
                    float ziBase = zr - 1;
                    float vzBase0 = ziBase - zk;
                    float vzBase1 = (ziBase + 1f) - zk;
                    float vzBase2 = (ziBase + 2f) - zk;
                    int zPrimedBase = unchecked((zr - 1) * Hashing.PrimeZ);
                    Vector<int> vSeedFallback = new(octSeed);
                    Vector<float> vzFallback = new(zk);

                    for (int v = 0; v < stripVecs; v++)
                    {
                        Vector256<float> vx = xBuf[v];
                        Vector256<int> xrVec = FastRound256(vx);
                        int colOff = colBase + (v << 3);

                        if (!IsUniformInt256(xrVec, out int xr))
                        {
                            FillCellular3DStraddling(
                                ref dstRef, ref rand3Ref, width, curRow - destRowBase, tileRows, colOff, yBuf,
                                octSeed, vx, xrVec, zk, zr, vzBase0, vzBase1, vzBase2, zPrimedBase,
                                distFunc, retType, jitter, jitterMod, needsDist1, needsHash,
                                fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                            continue;
                        }

                        float xiBase = xr - 1;
                        Vector256<float> vecXBase0 = Avx.Subtract(Vector256.Create(xiBase), vx);
                        Vector256<float> vecXBase1 = Avx.Subtract(Vector256.Create(xiBase + 1f), vx);
                        Vector256<float> vecXBase2 = Avx.Subtract(Vector256.Create(xiBase + 2f), vx);
                        int xp0 = unchecked((xr - 1) * Hashing.PrimeX);
                        int xp1 = unchecked(xp0 + Hashing.PrimeX);
                        int xp2 = unchecked(xp1 + Hashing.PrimeX);

                        int cachedYr = 0;
                        bool hasCache = false;

                        for (int r = 0; r < tileRows; r++)
                        {
                            float yk = yBuf[r];
                            int yr = FastRoundScalar(yk);

                            if (!hasCache || yr != cachedYr)
                            {
                                int yPrimedBase = unchecked((yr - 1) * Hashing.PrimeY);
                                bool slideY = hasCache && yr == cachedYr + 1;
                                for (int xo = 0; xo < 3; xo++)
                                {
                                    int xBaseIdx = xo * 9;
                                    int xp = xo == 0 ? xp0 : (xo == 1 ? xp1 : xp2);
                                    Vector256<float> vxBase = xo == 0 ? vecXBase0 : (xo == 1 ? vecXBase1 : vecXBase2);
                                    int sx = octSeed ^ xp;

                                    if (slideY)
                                    {
                                        // Slide yOffset 1,2 -> 0,1 (18 of 27 cells reused!)
                                        for (int k = 0; k < 6; k++)
                                        {
                                            int d = xBaseIdx + k;
                                            int s = d + 3;
                                            vx2Cache[d] = vx2Cache[s];
                                            absXCache[d] = absXCache[s];
                                            ryCache[d] = ryCache[s];
                                            vz2Cache[d] = vz2Cache[s];
                                            absZCache[d] = absZCache[s];
                                            hashCache[d] = hashCache[s];
                                        }

                                        int yp2 = unchecked(yPrimedBase + (Hashing.PrimeY * 2));
                                        FillCellular3ZColumn(
                                            ref rand3Ref, sx ^ yp2, zPrimedBase, vxBase, jitter,
                                            vzBase0, vzBase1, vzBase2, distFunc,
                                            vx2Cache + xBaseIdx + 6, absXCache + xBaseIdx + 6,
                                            ryCache + xBaseIdx + 6, vz2Cache + xBaseIdx + 6,
                                            absZCache + xBaseIdx + 6, hashCache + xBaseIdx + 6);
                                    }
                                    else
                                    {
                                        int yp = yPrimedBase;
                                        for (int yo = 0; yo < 3; yo++)
                                        {
                                            int off = xBaseIdx + (yo * 3);
                                            FillCellular3ZColumn(
                                                ref rand3Ref, sx ^ yp, zPrimedBase, vxBase, jitter,
                                                vzBase0, vzBase1, vzBase2, distFunc,
                                                vx2Cache + off, absXCache + off,
                                                ryCache + off, vz2Cache + off,
                                                absZCache + off, hashCache + off);
                                            yp = unchecked(yp + Hashing.PrimeY);
                                        }
                                    }
                                }

                                cachedYr = yr;
                                hasCache = true;
                            }

                            float yiBase = yr - 1;
                            float vyBase0 = yiBase - yk;
                            float vyBase1 = (yiBase + 1f) - yk;
                            float vyBase2 = (yiBase + 2f) - yk;

                            Vector256<float> val = EvalCellular3DCached(
                                vx2Cache, absXCache, ryCache, vz2Cache, absZCache, hashCache,
                                vyBase0, vyBase1, vyBase2, distFunc, retType, needsDist1, needsHash);
                            WriteOrAccumulate(ref dstRef, ((curRow - destRowBase + r) * width) + colOff, val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
                        }
                    }

                    if (octave < lastOctave)
                    {
                        octSeed++;
                        amp *= gain;
                        zk *= lacunarity;
                        for (int r = 0; r < tileRows; r++)
                        {
                            yBuf[r] *= lacunarity;
                        }
                        for (int v = 0; v < stripVecs; v++)
                        {
                            xBuf[v] = Avx.Multiply(xBuf[v], vLac);
                        }
                    }
                }
            }

            curRow += tileRows;
            remaining -= tileRows;
            y += tileRows;
            if (y == height)
            {
                y = 0;
                z++;
            }
        }

        if (vecWidth < width)
        {
            FillTailRows3(kernel, fractal, seed, frequency, region, octaves, lastOctaveFade, destination, firstRow, rowCount, vecWidth, destRowBase);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FillCellular3ZColumn(
        ref float rand3Ref, int sxy, int zPrimedBase, Vector256<float> vxBase, float jitter,
        float vzBase0, float vzBase1, float vzBase2, CellularDistanceFunction distFunc,
        Vector256<float>* vx2Out, Vector256<float>* absXOut,
        float* ryOut, float* vz2Out, float* absZOut, int* hashOut)
    {
        int zp = zPrimedBase;
        for (int zo = 0; zo < 3; zo++)
        {
            int h = unchecked((sxy ^ zp) * Mixer);
            int ti = h & (255 << 2);
            float rx = Unsafe.Add(ref rand3Ref, (nint)(uint)ti) * jitter;
            float ry = Unsafe.Add(ref rand3Ref, (nint)(uint)(ti | 1)) * jitter;
            float rz = Unsafe.Add(ref rand3Ref, (nint)(uint)(ti | 2)) * jitter;
            float vz = (zo == 0 ? vzBase0 : (zo == 1 ? vzBase1 : vzBase2)) + rz;

            Vector256<float> vecX = Avx.Add(vxBase, Vector256.Create(rx));
            if (distFunc != CellularDistanceFunction.Manhattan)
            {
                vx2Out[zo] = Avx.Multiply(vecX, vecX);
                vz2Out[zo] = vz * vz;
            }
            if (distFunc == CellularDistanceFunction.Manhattan || distFunc == CellularDistanceFunction.Hybrid)
            {
                absXOut[zo] = Vector256.Abs(vecX);
                absZOut[zo] = MathF.Abs(vz);
            }
            ryOut[zo] = ry;
            hashOut[zo] = h;
            zp = unchecked(zp + Hashing.PrimeZ);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> EvalCellular3DCached(
        Vector256<float>* vx2, Vector256<float>* absX, float* ry, float* vz2, float* absZ, int* hashes,
        float vyBase0, float vyBase1, float vyBase2,
        CellularDistanceFunction distFunc, CellularReturnType retType,
        bool needsDist1, bool needsHash)
    {
        Vector256<float> dist0 = Vector256.Create(float.MaxValue);
        Vector256<float> dist1 = Vector256.Create(float.MaxValue);
        Vector256<int> closestHash = Vector256<int>.Zero;

        if (distFunc != CellularDistanceFunction.Manhattan && distFunc != CellularDistanceFunction.Hybrid)
        {
            if (!needsDist1 && !needsHash)
            {
                for (int xo = 0; xo < 27; xo += 9)
                {
                    // yo = 0
                    Eval3EuclideanDistOnly(vx2 + xo + 0, ry + xo + 0, vz2 + xo + 0, vyBase0, ref dist0);
                    // yo = 1
                    Eval3EuclideanDistOnly(vx2 + xo + 3, ry + xo + 3, vz2 + xo + 3, vyBase1, ref dist0);
                    // yo = 2
                    Eval3EuclideanDistOnly(vx2 + xo + 6, ry + xo + 6, vz2 + xo + 6, vyBase2, ref dist0);
                }
            }
            else
            {
                for (int xo = 0; xo < 27; xo += 9)
                {
                    for (int yo = 0; yo < 3; yo++)
                    {
                        float vyb = yo == 0 ? vyBase0 : (yo == 1 ? vyBase1 : vyBase2);
                        int b = xo + (yo * 3);
                        for (int zo = 0; zo < 3; zo++)
                        {
                            int i = b + zo;
                            float vy = vyb + ry[i];
                            Vector256<float> d = Avx.Add(Avx.Add(vx2[i], Vector256.Create(vy * vy)), Vector256.Create(vz2[i]));
                            UpdateCellularDistances(d, hashes[i], needsDist1, needsHash, ref dist0, ref dist1, ref closestHash);
                        }
                    }
                }
            }
        }
        else if (distFunc == CellularDistanceFunction.Manhattan)
        {
            for (int xo = 0; xo < 27; xo += 9)
            {
                for (int yo = 0; yo < 3; yo++)
                {
                    float vyb = yo == 0 ? vyBase0 : (yo == 1 ? vyBase1 : vyBase2);
                    int b = xo + (yo * 3);
                    for (int zo = 0; zo < 3; zo++)
                    {
                        int i = b + zo;
                        float vy = vyb + ry[i];
                        Vector256<float> d = Avx.Add(Avx.Add(absX[i], Vector256.Create(MathF.Abs(vy))), Vector256.Create(absZ[i]));
                        UpdateCellularDistances(d, hashes[i], needsDist1, needsHash, ref dist0, ref dist1, ref closestHash);
                    }
                }
            }
        }
        else
        {
            for (int xo = 0; xo < 27; xo += 9)
            {
                for (int yo = 0; yo < 3; yo++)
                {
                    float vyb = yo == 0 ? vyBase0 : (yo == 1 ? vyBase1 : vyBase2);
                    int b = xo + (yo * 3);
                    for (int zo = 0; zo < 3; zo++)
                    {
                        int i = b + zo;
                        float vy = vyb + ry[i];
                        Vector256<float> d = Avx.Add(
                            Avx.Add(Avx.Add(absX[i], Vector256.Create(MathF.Abs(vy))), Vector256.Create(absZ[i])),
                            Avx.Add(Avx.Add(vx2[i], Vector256.Create(vy * vy)), Vector256.Create(vz2[i])));
                        UpdateCellularDistances(d, hashes[i], needsDist1, needsHash, ref dist0, ref dist1, ref closestHash);
                    }
                }
            }
        }

        return FinishCellular256(dist0, dist1, closestHash, distFunc, retType);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Eval3EuclideanDistOnly(
        Vector256<float>* vx2, float* ry, float* vz2, float vyBase, ref Vector256<float> dist0)
    {
        float y0 = vyBase + ry[0];
        float y1 = vyBase + ry[1];
        float y2 = vyBase + ry[2];
        Vector256<float> d0 = Avx.Add(Avx.Add(vx2[0], Vector256.Create(y0 * y0)), Vector256.Create(vz2[0]));
        Vector256<float> d1 = Avx.Add(Avx.Add(vx2[1], Vector256.Create(y1 * y1)), Vector256.Create(vz2[1]));
        Vector256<float> d2 = Avx.Add(Avx.Add(vx2[2], Vector256.Create(y2 * y2)), Vector256.Create(vz2[2]));
        dist0 = Avx.Min(d0, dist0);
        dist0 = Avx.Min(d1, dist0);
        dist0 = Avx.Min(d2, dist0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UpdateCellularDistances(
        Vector256<float> d, int hash, bool needsDist1, bool needsHash,
        ref Vector256<float> dist0, ref Vector256<float> dist1, ref Vector256<int> closestHash)
    {
        if (needsDist1)
        {
            dist1 = Avx.Max(Avx.Min(dist1, d), dist0);
        }

        if (needsHash)
        {
            Vector256<float> closer = Avx.CompareLessThan(d, dist0);
            dist0 = Avx.BlendVariable(dist0, d, closer);
            closestHash = Avx.BlendVariable(closestHash.AsSingle(), Vector256.Create(hash).AsSingle(), closer).AsInt32();
        }
        else
        {
            dist0 = Avx.Min(d, dist0);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UpdateCellularDistancesVec(
        Vector256<float> d, Vector256<int> hash, bool needsDist1, bool needsHash,
        ref Vector256<float> dist0, ref Vector256<float> dist1, ref Vector256<int> closestHash)
    {
        if (needsDist1)
        {
            dist1 = Avx.Max(Avx.Min(dist1, d), dist0);
        }

        if (needsHash)
        {
            Vector256<float> closer = Avx.CompareLessThan(d, dist0);
            dist0 = Avx.BlendVariable(dist0, d, closer);
            closestHash = Avx.BlendVariable(closestHash.AsSingle(), hash.AsSingle(), closer).AsInt32();
        }
        else
        {
            dist0 = Avx.Min(d, dist0);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    [SkipLocalsInit]
    private static void FillCellular2DStraddling(
        ref float dstRef, ref float rand2Ref, int width, int tileRow, int tileRows, int colOff, float* yBuf,
        int octSeed, Vector256<float> vx, Vector256<int> xrVec,
        CellularDistanceFunction distFunc, CellularReturnType retType, float jitter, float jitterMod,
        bool needsDist1, bool needsHash, FractalType fType, bool isSingle, int octave, float octAmp,
        float lastOctaveFade, float ppStr)
    {
        if (distFunc == CellularDistanceFunction.Manhattan || distFunc == CellularDistanceFunction.Hybrid)
        {
            Vector<int> vSeedFallback = new(octSeed);
            Vector<float> vxLegacy = Unsafe.As<Vector256<float>, Vector<float>>(ref vx);
            for (int r = 0; r < tileRows; r++)
            {
                Vector<float> res = CellularKernel.Sample2<VectorOps, Vector<float>, Vector<int>>(
                    vSeedFallback, vxLegacy, new Vector<float>(yBuf[r]), distFunc, retType, jitterMod);
                WriteOrAccumulate(
                    ref dstRef, ((tileRow + r) * width) + colOff,
                    Unsafe.As<Vector<float>, Vector256<float>>(ref res),
                    fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
            }
            return;
        }

        Vector256<float>* vx2Cache = stackalloc Vector256<float>[9];
        Vector256<float>* ryCache = stackalloc Vector256<float>[9];
        Vector256<int>* hashCache = stackalloc Vector256<int>[9];

        Vector256<int> one = Vector256.Create(1);
        Vector256<int> xrM1 = Avx2.Subtract(xrVec, one);
        Vector256<float> xiBase = Avx.ConvertToVector256Single(xrM1);
        Vector256<float> vxBase0 = Avx.Subtract(xiBase, vx);
        Vector256<float> vxBase1 = Avx.Subtract(Avx.Add(xiBase, Vector256.Create(1f)), vx);
        Vector256<float> vxBase2 = Avx.Subtract(Avx.Add(xiBase, Vector256.Create(2f)), vx);

        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> xp0 = Avx2.MultiplyLow(xrM1, px);
        Vector256<int> xp1 = Avx2.Add(xp0, px);
        Vector256<int> xp2 = Avx2.Add(xp1, px);
        Vector256<int> vMix = Vector256.Create(Mixer);
        Vector256<int> vMask = Vector256.Create(255 << 1);
        Vector256<float> vJit = Vector256.Create(jitter);
        float* rand2Ptr = (float*)Unsafe.AsPointer(ref rand2Ref);

        int cachedYr = 0;
        bool hasCache = false;

        for (int r = 0; r < tileRows; r++)
        {
            float yk = yBuf[r];
            int yr = FastRoundScalar(yk);

            if (!hasCache || yr != cachedYr)
            {
                int yPrimedBase = unchecked((yr - 1) * Hashing.PrimeY);
                bool slideY = hasCache && yr == cachedYr + 1;
                for (int xo = 0; xo < 3; xo++)
                {
                    int b = xo * 3;
                    Vector256<int> sx = Avx2.Xor(Vector256.Create(octSeed), xo == 0 ? xp0 : (xo == 1 ? xp1 : xp2));
                    Vector256<float> vxb = xo == 0 ? vxBase0 : (xo == 1 ? vxBase1 : vxBase2);
                    int yoStart = 0;
                    int yp = yPrimedBase;
                    if (slideY)
                    {
                        vx2Cache[b + 0] = vx2Cache[b + 1]; vx2Cache[b + 1] = vx2Cache[b + 2];
                        ryCache[b + 0] = ryCache[b + 1]; ryCache[b + 1] = ryCache[b + 2];
                        hashCache[b + 0] = hashCache[b + 1]; hashCache[b + 1] = hashCache[b + 2];
                        yoStart = 2;
                        yp = unchecked(yPrimedBase + (Hashing.PrimeY * 2));
                    }

                    for (int yo = yoStart; yo < 3; yo++)
                    {
                        Vector256<int> h = Avx2.MultiplyLow(Avx2.Xor(sx, Vector256.Create(yp)), vMix);
                        Vector256<int> ti = Avx2.And(h, vMask);
                        Vector256<float> rx = Avx.Multiply(Avx2.GatherVector256(rand2Ptr, ti, 4), vJit);
                        Vector256<float> ry = Avx.Multiply(Avx2.GatherVector256(rand2Ptr, Avx2.Or(ti, one), 4), vJit);
                        Vector256<float> vecX = Avx.Add(vxb, rx);
                        vx2Cache[b + yo] = Avx.Multiply(vecX, vecX);
                        ryCache[b + yo] = ry;
                        hashCache[b + yo] = h;
                        yp = unchecked(yp + Hashing.PrimeY);
                    }
                }
                cachedYr = yr;
                hasCache = true;
            }

            float yiBase = yr - 1;
            Vector256<float> vyBase0 = Vector256.Create(yiBase - yk);
            Vector256<float> vyBase1 = Vector256.Create((yiBase + 1f) - yk);
            Vector256<float> vyBase2 = Vector256.Create((yiBase + 2f) - yk);

            Vector256<float> dist0 = Vector256.Create(float.MaxValue);
            Vector256<float> dist1 = Vector256.Create(float.MaxValue);
            Vector256<int> closestHash = Vector256<int>.Zero;

            if (!needsDist1 && !needsHash)
            {
                for (int i = 0; i < 9; i += 3)
                {
                    Vector256<float> y0 = Avx.Add(vyBase0, ryCache[i]);
                    Vector256<float> y1 = Avx.Add(vyBase1, ryCache[i + 1]);
                    Vector256<float> y2 = Avx.Add(vyBase2, ryCache[i + 2]);
                    dist0 = Avx.Min(Avx.Add(vx2Cache[i], Avx.Multiply(y0, y0)), dist0);
                    dist0 = Avx.Min(Avx.Add(vx2Cache[i + 1], Avx.Multiply(y1, y1)), dist0);
                    dist0 = Avx.Min(Avx.Add(vx2Cache[i + 2], Avx.Multiply(y2, y2)), dist0);
                }
            }
            else
            {
                for (int i = 0; i < 9; i++)
                {
                    int yo = i % 3;
                    Vector256<float> vy = Avx.Add(yo == 0 ? vyBase0 : (yo == 1 ? vyBase1 : vyBase2), ryCache[i]);
                    Vector256<float> d = Avx.Add(vx2Cache[i], Avx.Multiply(vy, vy));
                    UpdateCellularDistancesVec(d, hashCache[i], needsDist1, needsHash, ref dist0, ref dist1, ref closestHash);
                }
            }

            Vector256<float> val = FinishCellular256(dist0, dist1, closestHash, distFunc, retType);
            WriteOrAccumulate(ref dstRef, ((tileRow + r) * width) + colOff, val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    [SkipLocalsInit]
    private static void FillCellular3DStraddling(
        ref float dstRef, ref float rand3Ref, int width, int curRow, int tileRows, int colOff, float* yBuf,
        int octSeed, Vector256<float> vx, Vector256<int> xrVec, float zk, int zr,
        float vzBase0, float vzBase1, float vzBase2, int zPrimedBase,
        CellularDistanceFunction distFunc, CellularReturnType retType, float jitter, float jitterMod,
        bool needsDist1, bool needsHash, FractalType fType, bool isSingle, int octave, float octAmp,
        float lastOctaveFade, float ppStr)
    {
        if (distFunc == CellularDistanceFunction.Manhattan || distFunc == CellularDistanceFunction.Hybrid)
        {
            Vector<int> vSeedFallback = new(octSeed);
            Vector<float> vzFallback = new(zk);
            Vector<float> vxLegacy = Unsafe.As<Vector256<float>, Vector<float>>(ref vx);
            for (int r = 0; r < tileRows; r++)
            {
                Vector<float> res = CellularKernel.Sample3<VectorOps, Vector<float>, Vector<int>>(
                    vSeedFallback, vxLegacy, new Vector<float>(yBuf[r]), vzFallback, distFunc, retType, jitterMod);
                WriteOrAccumulate(
                    ref dstRef, ((curRow + r) * width) + colOff,
                    Unsafe.As<Vector<float>, Vector256<float>>(ref res),
                    fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
            }
            return;
        }

        Vector256<float>* vx2Cache = stackalloc Vector256<float>[27];
        Vector256<float>* ryCache = stackalloc Vector256<float>[27];
        Vector256<float>* vz2Cache = stackalloc Vector256<float>[27];
        Vector256<int>* hashCache = stackalloc Vector256<int>[27];

        Vector256<int> one = Vector256.Create(1);
        Vector256<int> two = Vector256.Create(2);
        Vector256<int> xrM1 = Avx2.Subtract(xrVec, one);
        Vector256<float> xiBase = Avx.ConvertToVector256Single(xrM1);
        Vector256<float> vxBase0 = Avx.Subtract(xiBase, vx);
        Vector256<float> vxBase1 = Avx.Subtract(Avx.Add(xiBase, Vector256.Create(1f)), vx);
        Vector256<float> vxBase2 = Avx.Subtract(Avx.Add(xiBase, Vector256.Create(2f)), vx);

        Vector256<int> px = Vector256.Create(Hashing.PrimeX);
        Vector256<int> xp0 = Avx2.MultiplyLow(xrM1, px);
        Vector256<int> xp1 = Avx2.Add(xp0, px);
        Vector256<int> xp2 = Avx2.Add(xp1, px);
        Vector256<int> vMix = Vector256.Create(Mixer);
        Vector256<int> vMask = Vector256.Create(255 << 2);
        Vector256<float> vJit = Vector256.Create(jitter);
        Vector256<float> vVzBase0 = Vector256.Create(vzBase0);
        Vector256<float> vVzBase1 = Vector256.Create(vzBase1);
        Vector256<float> vVzBase2 = Vector256.Create(vzBase2);
        float* rand3Ptr = (float*)Unsafe.AsPointer(ref rand3Ref);

        int cachedYr = 0;
        bool hasCache = false;

        for (int r = 0; r < tileRows; r++)
        {
            float yk = yBuf[r];
            int yr = FastRoundScalar(yk);

            if (!hasCache || yr != cachedYr)
            {
                int yPrimedBase = unchecked((yr - 1) * Hashing.PrimeY);
                bool slideY = hasCache && yr == cachedYr + 1;
                for (int xo = 0; xo < 3; xo++)
                {
                    int xBaseIdx = xo * 9;
                    Vector256<int> sx = Avx2.Xor(Vector256.Create(octSeed), xo == 0 ? xp0 : (xo == 1 ? xp1 : xp2));
                    Vector256<float> vxb = xo == 0 ? vxBase0 : (xo == 1 ? vxBase1 : vxBase2);
                    int yoStart = 0;
                    int yp = yPrimedBase;
                    if (slideY)
                    {
                        for (int k = 0; k < 6; k++)
                        {
                            int d = xBaseIdx + k;
                            int s = d + 3;
                            vx2Cache[d] = vx2Cache[s];
                            ryCache[d] = ryCache[s];
                            vz2Cache[d] = vz2Cache[s];
                            hashCache[d] = hashCache[s];
                        }
                        yoStart = 2;
                        yp = unchecked(yPrimedBase + (Hashing.PrimeY * 2));
                    }

                    for (int yo = yoStart; yo < 3; yo++)
                    {
                        int off = xBaseIdx + (yo * 3);
                        Vector256<int> sxy = Avx2.Xor(sx, Vector256.Create(yp));
                        int zp = zPrimedBase;
                        for (int zo = 0; zo < 3; zo++)
                        {
                            Vector256<int> h = Avx2.MultiplyLow(Avx2.Xor(sxy, Vector256.Create(zp)), vMix);
                            Vector256<int> ti = Avx2.And(h, vMask);
                            Vector256<float> rx = Avx.Multiply(Avx2.GatherVector256(rand3Ptr, ti, 4), vJit);
                            Vector256<float> ry = Avx.Multiply(Avx2.GatherVector256(rand3Ptr, Avx2.Or(ti, one), 4), vJit);
                            Vector256<float> rz = Avx.Multiply(Avx2.GatherVector256(rand3Ptr, Avx2.Or(ti, two), 4), vJit);
                            Vector256<float> vecX = Avx.Add(vxb, rx);
                            Vector256<float> vecZ = Avx.Add(zo == 0 ? vVzBase0 : (zo == 1 ? vVzBase1 : vVzBase2), rz);
                            vx2Cache[off + zo] = Avx.Multiply(vecX, vecX);
                            ryCache[off + zo] = ry;
                            vz2Cache[off + zo] = Avx.Multiply(vecZ, vecZ);
                            hashCache[off + zo] = h;
                            zp = unchecked(zp + Hashing.PrimeZ);
                        }
                        yp = unchecked(yp + Hashing.PrimeY);
                    }
                }
                cachedYr = yr;
                hasCache = true;
            }

            float yiBase = yr - 1;
            Vector256<float> vyBase0 = Vector256.Create(yiBase - yk);
            Vector256<float> vyBase1 = Vector256.Create((yiBase + 1f) - yk);
            Vector256<float> vyBase2 = Vector256.Create((yiBase + 2f) - yk);

            Vector256<float> dist0 = Vector256.Create(float.MaxValue);
            Vector256<float> dist1 = Vector256.Create(float.MaxValue);
            Vector256<int> closestHash = Vector256<int>.Zero;

            if (!needsDist1 && !needsHash)
            {
                for (int xo = 0; xo < 27; xo += 9)
                {
                    Eval3EuclideanDistOnlyVec(vx2Cache + xo + 0, ryCache + xo + 0, vz2Cache + xo + 0, vyBase0, ref dist0);
                    Eval3EuclideanDistOnlyVec(vx2Cache + xo + 3, ryCache + xo + 3, vz2Cache + xo + 3, vyBase1, ref dist0);
                    Eval3EuclideanDistOnlyVec(vx2Cache + xo + 6, ryCache + xo + 6, vz2Cache + xo + 6, vyBase2, ref dist0);
                }
            }
            else
            {
                for (int xo = 0; xo < 27; xo += 9)
                {
                    for (int yo = 0; yo < 3; yo++)
                    {
                        Vector256<float> vyb = yo == 0 ? vyBase0 : (yo == 1 ? vyBase1 : vyBase2);
                        int b = xo + (yo * 3);
                        for (int zo = 0; zo < 3; zo++)
                        {
                            int i = b + zo;
                            Vector256<float> vy = Avx.Add(vyb, ryCache[i]);
                            Vector256<float> d = Avx.Add(Avx.Add(vx2Cache[i], Avx.Multiply(vy, vy)), vz2Cache[i]);
                            UpdateCellularDistancesVec(d, hashCache[i], needsDist1, needsHash, ref dist0, ref dist1, ref closestHash);
                        }
                    }
                }
            }

            Vector256<float> val = FinishCellular256(dist0, dist1, closestHash, distFunc, retType);
            WriteOrAccumulate(ref dstRef, ((curRow + r) * width) + colOff, val, fType, isSingle, octave, octAmp, lastOctaveFade, ppStr);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Eval3EuclideanDistOnlyVec(
        Vector256<float>* vx2, Vector256<float>* ry, Vector256<float>* vz2,
        Vector256<float> vyBase, ref Vector256<float> dist0)
    {
        Vector256<float> y0 = Avx.Add(vyBase, ry[0]);
        Vector256<float> y1 = Avx.Add(vyBase, ry[1]);
        Vector256<float> y2 = Avx.Add(vyBase, ry[2]);
        Vector256<float> d0 = Avx.Add(Avx.Add(vx2[0], Avx.Multiply(y0, y0)), vz2[0]);
        Vector256<float> d1 = Avx.Add(Avx.Add(vx2[1], Avx.Multiply(y1, y1)), vz2[1]);
        Vector256<float> d2 = Avx.Add(Avx.Add(vx2[2], Avx.Multiply(y2, y2)), vz2[2]);
        dist0 = Avx.Min(d0, dist0);
        dist0 = Avx.Min(d1, dist0);
        dist0 = Avx.Min(d2, dist0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> FinishCellular256(
        Vector256<float> distance0, Vector256<float> distance1, Vector256<int> closestHash,
        CellularDistanceFunction distanceFunction, CellularReturnType returnType)
    {
        if (distanceFunction == CellularDistanceFunction.Euclidean && returnType >= CellularReturnType.Distance)
        {
            distance0 = Avx.Sqrt(distance0);
            if (returnType >= CellularReturnType.Distance2)
            {
                distance1 = Avx.Sqrt(distance1);
            }
        }

        Vector256<float> one = Vector256.Create(1f);
        return returnType switch
        {
            CellularReturnType.CellValue => Avx.Multiply(Avx.ConvertToVector256Single(closestHash), Vector256.Create(IntToUnit)),
            CellularReturnType.Distance => Avx.Subtract(distance0, one),
            CellularReturnType.Distance2 => Avx.Subtract(distance1, one),
            CellularReturnType.Distance2Add => Avx.Subtract(Avx.Multiply(Avx.Add(distance1, distance0), Vector256.Create(0.5f)), one),
            CellularReturnType.Distance2Sub => Avx.Subtract(Avx.Subtract(distance1, distance0), one),
            CellularReturnType.Distance2Mul => Avx.Subtract(Avx.Multiply(Avx.Multiply(distance1, distance0), Vector256.Create(0.5f)), one),
            CellularReturnType.Distance2Div => Avx.Subtract(Avx.Divide(distance0, distance1), one),
            _ => Vector256<float>.Zero,
        };
    }
}
