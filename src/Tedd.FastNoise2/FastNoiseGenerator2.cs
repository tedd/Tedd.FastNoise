using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Tedd.FastNoise2.Internal;

namespace Tedd.FastNoise2;

/// <summary>
/// High-throughput FMA/SIMD procedural noise generator for real-time raytraced voxel terrain.
/// </summary>
/// <remarks>
/// <para>
/// Unlike <c>Tedd.FastNoise</c> (which prioritizes bit-for-bit FastNoiseLite 1.1.1 reproduction),
/// <see cref="FastNoiseGenerator2"/> prioritizes throughput, planetary-scale pure-<c>float32</c> chunk-local evaluation,
/// zero-mean LOD stability across sparse voxel tree depths, analytical derivatives, and guaranteed interval bounds
/// for top-down tree pruning.
/// </para>
/// </remarks>
public sealed class FastNoiseGenerator2
{
    private int _octaves = 4;
    private float _frequency = 0.01f;
    private float _lacunarity = 2.0f;
    private float _gain = 0.5f;
    private float _fractalBounding = ComputeBounding(4, 0.5f);
    private float _erosionStrength;

    /// <summary>Creates a generator with the specified seed.</summary>
    public FastNoiseGenerator2(int seed = 1337) => Seed = seed;

    /// <summary>Base seed.</summary>
    public int Seed { get; set; }

    /// <summary>Base noise primitive (defaults to <see cref="NoiseType2.Gradient"/>).</summary>
    public NoiseType2 NoiseType { get; set; } = NoiseType2.Gradient;

    /// <summary>Fractal combination mode (defaults to <see cref="FractalType2.None"/>).</summary>
    public FractalType2 FractalType { get; set; } = FractalType2.None;

    /// <summary>Per-octave rotation policy (defaults to <see cref="OctaveRotationMode.RotateOctaves"/> to eliminate cubic grid lines).</summary>
    public OctaveRotationMode OctaveRotation { get; set; } = OctaveRotationMode.RotateOctaves;

    /// <summary>Level-of-detail octave culling and smooth fade policy.</summary>
    public LodPolicy2 Lod { get; set; } = LodPolicy2.Automatic;

    /// <summary>Minimum sample count before <see cref="NoiseBackend2.Auto"/> dispatches across CPU threads.</summary>
    public int ParallelThreshold { get; set; } = 16_384;

    /// <summary>Base frequency in cycles per world unit.</summary>
    public float Frequency
    {
        get => _frequency;
        set
        {
            if (!float.IsFinite(value) || value <= 0f)
                throw new ArgumentOutOfRangeException(nameof(value), "Frequency must be finite and positive.");
            _frequency = value;
        }
    }

    /// <summary>Octave count at finest detail (<c>1..16</c>).</summary>
    public int Octaves
    {
        get => _octaves;
        set
        {
            if (value is < 1 or > 16)
                throw new ArgumentOutOfRangeException(nameof(value), "Octaves must be between 1 and 16.");
            _octaves = value;
            _fractalBounding = ComputeBounding(_octaves, _gain);
        }
    }

    /// <summary>Frequency multiplier between consecutive octaves (<c>&gt; 1</c>).</summary>
    public float Lacunarity
    {
        get => _lacunarity;
        set
        {
            if (!float.IsFinite(value) || value <= 1f)
                throw new ArgumentOutOfRangeException(nameof(value), "Lacunarity must be finite and > 1.");
            _lacunarity = value;
        }
    }

    /// <summary>Amplitude multiplier between consecutive octaves.</summary>
    public float Gain
    {
        get => _gain;
        set
        {
            if (!float.IsFinite(value) || value <= 0f)
                throw new ArgumentOutOfRangeException(nameof(value), "Gain must be finite and positive.");
            _gain = value;
            _fractalBounding = ComputeBounding(_octaves, _gain);
        }
    }

    /// <summary>
    /// Optional analytical-gradient ridge erosion strength in <c>[0, 2]</c>.
    /// Zero disables slope damping; positive values damp high-frequency detail on steep slopes (<c>1 / (1 + k * |grad|^2)</c>).
    /// </summary>
    public float ErosionStrength
    {
        get => _erosionStrength;
        set
        {
            if (!float.IsFinite(value) || value < 0f)
                throw new ArgumentOutOfRangeException(nameof(value), "ErosionStrength must be finite and >= 0.");
            _erosionStrength = value;
        }
    }

    /// <summary>Normalization factor computed from full-detail <see cref="Octaves"/> and <see cref="Gain"/> (kept invariant across LODs).</summary>
    public float FractalBounding => _fractalBounding;

    private static float ComputeBounding(int octaves, float gain)
    {
        float amp = MathF.Abs(gain);
        float ampFractal = 1.0f;
        for (int i = 1; i < octaves; i++)
        {
            ampFractal += amp;
            amp *= MathF.Abs(gain);
        }
        return 1.0f / ampFractal;
    }

    internal (int ActiveOctaves, float LastFade) ResolveLod(float step)
    {
        if (FractalType == FractalType2.None)
            return Lod.CullOctaves ? Lod.Resolve(_frequency, 2f, 1, step) : (1, 1f);
        return Lod.Resolve(_frequency, _lacunarity, _octaves, step);
    }

    internal int BuildFrames2D(double originX, double originY, float step, Span<OctaveFrame2D> frames)
    {
        var (count, lastFade) = ResolveLod(step);
        if (lastFade <= 0f && count <= 1)
            return 0;

        bool rotate = OctaveRotation == OctaveRotationMode.RotateOctaves && FractalType != FractalType2.None;
        float amp = FractalType == FractalType2.None ? 1f : _fractalBounding;
        double freq = _frequency;

        for (int o = 0; o < count; o++)
        {
            float octAmp = (o == count - 1) ? amp * lastFade : amp;
            frames[o] = OctaveFrame2D.Create(Seed, o, freq, octAmp, originX, originY, rotate, NoiseType);
            freq *= _lacunarity;
            amp *= _gain;
        }
        return count;
    }

    internal int BuildFrames3D(double originX, double originY, double originZ, float step, Span<OctaveFrame3D> frames)
    {
        var (count, lastFade) = ResolveLod(step);
        if (lastFade <= 0f && count <= 1)
            return 0;

        bool rotate = OctaveRotation == OctaveRotationMode.RotateOctaves && FractalType != FractalType2.None;
        float amp = FractalType == FractalType2.None ? 1f : _fractalBounding;
        double freq = _frequency;

        for (int o = 0; o < count; o++)
        {
            float octAmp = (o == count - 1) ? amp * lastFade : amp;
            frames[o] = OctaveFrame3D.Create(Seed, o, freq, octAmp, originX, originY, originZ, rotate, NoiseType);
            freq *= _lacunarity;
            amp *= _gain;
        }
        return count;
    }

    /// <summary>Samples one 2D world point at full detail (<c>step = 0</c>). For LOD-scaled 2D sampling, call <see cref="GetNoise2D"/>.</summary>
    public float GetNoise(double x, double y) => GetNoise2D(x, y, step: 0f);

    /// <summary>Samples one 2D world point at the given LOD step.</summary>
    public float GetNoise2D(double x, double y, float step = 0f)
    {
        Span<OctaveFrame2D> frames = stackalloc OctaveFrame2D[16];
        int count = BuildFrames2D(x, y, step, frames);
        if (count == 0) return 0f;
        return EvaluateFrames2D<ScalarOps2, float, int>(frames.Slice(0, count), NoiseType, FractalType, 0f, 0f);
    }

    /// <summary>Samples one 3D world point at the given LOD step.</summary>
    public float GetNoise(double x, double y, double z, float step = 0f) => GetNoise3D(x, y, z, step);

    /// <summary>Samples one 3D world point at the given LOD step.</summary>
    public float GetNoise3D(double x, double y, double z, float step = 0f)
    {
        if (_erosionStrength > 0f)
            return GetNoiseWithDerivatives(x, y, z, step).Value;

        Span<OctaveFrame3D> frames = stackalloc OctaveFrame3D[16];
        int count = BuildFrames3D(x, y, z, step, frames);
        if (count == 0) return 0f;
        return EvaluateFrames3D<ScalarOps2, float, int>(frames.Slice(0, count), NoiseType, FractalType, 0f, 0f, 0f);
    }

    /// <summary>Samples one 3D world point together with its exact analytical world-space gradient <c>(Value, Dx, Dy, Dz)</c>.</summary>
    public NoiseSample3D GetNoiseWithDerivatives(double x, double y, double z, float step = 0f)
    {
        Span<OctaveFrame3D> frames = stackalloc OctaveFrame3D[16];
        int count = BuildFrames3D(x, y, z, step, frames);
        if (count == 0) return default;
        EvaluateFrames3DWithDeriv<ScalarOps2, float, int>(
            frames.Slice(0, count), NoiseType, FractalType, _erosionStrength,
            0f, 0f, 0f, out float val, out float dx, out float dy, out float dz);
        return new NoiseSample3D(val, dx, dy, dz);
    }

    /// <summary>
    /// Computes a guaranteed <c>[Min, Max]</c> range of this noise generator over a 3D cube centered at
    /// <c>(centerX, centerY, centerZ)</c> with side <paramref name="boxSide"/> (evaluated at <paramref name="evalStep"/>).
    /// </summary>
    /// <remarks>
    /// Evaluates coarse octaves (wavelength &gt; <paramref name="boxSide"/>) at the cube center with analytical derivatives
    /// and bounds their variation across the cube, while bounding finer active octaves directly by their hard amplitude envelope.
    /// Used by top-down sparse voxel tree compilers to prune empty air and uniform solid subtrees in O(1).
    /// </remarks>
    public FloatInterval EvaluateBoxBounds3D(double centerX, double centerY, double centerZ, float boxSide, float evalStep = 1f)
    {
        Span<OctaveFrame3D> frames = stackalloc OctaveFrame3D[16];
        int count = BuildFrames3D(centerX, centerY, centerZ, evalStep, frames);
        if (count == 0)
            return new FloatInterval(0f, 0f);

        if (_erosionStrength <= 0f)
        {
            return Procedural.CompiledGraph2.EvaluateFramesBounds3D(
                frames.Slice(0, count), NoiseType, FractalType, 0f, 0f, 0f, 0f, boxSide);
        }

        float radius = boxSide * 0.866025404f; // half-diagonal = (sqrt(3)/2) * boxSide
        float hardAmp = FastKernels2.HardMaxAmplitude3D(NoiseType);
        float hardLip = FastKernels2.HardLipschitz3D(NoiseType);
        if (FractalType is FractalType2.Ridged or FractalType2.Billow)
            hardLip *= 2f;

        float centerSum = 0f;
        float maxVariation = 0f;
        float gradAccX = 0f, gradAccY = 0f, gradAccZ = 0f;

        for (int o = 0; o < count; o++)
        {
            ref readonly var f = ref frames[o];
            float octMaxAmp = OctaveHardMaxMagnitude(hardAmp, FractalType, o > 0) * MathF.Abs(f.Amplitude);
            float octLipWorld = hardLip * f.Frequency * MathF.Abs(f.Amplitude);

            SampleSingleFrame3DWithDeriv<ScalarOps2, float, int>(
                in f, NoiseType, FractalType, o > 0, 0f, 0f, 0f,
                out float val, out float wx, out float wy, out float wz);

            gradAccX += wx; gradAccY += wy; gradAccZ += wz;
            float damping = 1f / (1f + _erosionStrength * (gradAccX * gradAccX + gradAccY * gradAccY + gradAccZ * gradAccZ));

            centerSum += val * f.Amplitude * damping;
            float lipSwing = MathF.Max(octLipWorld * radius, octMaxAmp * 2f);
            maxVariation += MathF.Min(lipSwing, octMaxAmp * 2f);
        }

        float pad = 2e-4f + MathF.Abs(centerSum) * 1e-4f;
        return new FloatInterval(centerSum - maxVariation - pad, centerSum + maxVariation + pad);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float OctaveHardMaxMagnitude(float baseHardAmp, FractalType2 fractal, bool zeroMeanSubOctave) =>
        fractal switch
        {
            FractalType2.Ridged => MathF.Max(
                MathF.Abs(1f - (zeroMeanSubOctave ? FastKernels2.RidgedZeroMeanBias : 0f)),
                MathF.Abs(1f - 2f * baseHardAmp - (zeroMeanSubOctave ? FastKernels2.RidgedZeroMeanBias : 0f))),
            FractalType2.Billow => MathF.Max(
                MathF.Abs(-1f + (zeroMeanSubOctave ? FastKernels2.RidgedZeroMeanBias : 0f)),
                MathF.Abs(2f * baseHardAmp - 1f + (zeroMeanSubOctave ? FastKernels2.RidgedZeroMeanBias : 0f))),
            _ => baseHardAmp
        };

    /// <summary>Fills a 2D world grid in X-fastest order using FMA SIMD and optional multi-core parallelism.</summary>
    public void Fill(Span<float> destination, in WorldRegion2D region, NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        region.Validate(destination.Length);
        Span<OctaveFrame2D> frames = stackalloc OctaveFrame2D[16];
        int count = BuildFrames2D(region.OriginX, region.OriginY, region.Step, frames);
        if (count == 0)
        {
            destination.Slice(0, region.SampleCount).Clear();
            return;
        }

        var active = frames.Slice(0, count).ToArray();
        bool useParallel = backend == NoiseBackend2.Parallel
            || (backend == NoiseBackend2.Auto && region.SampleCount >= ParallelThreshold && Environment.ProcessorCount > 1 && region.Height >= 4);
        bool useSimd = backend != NoiseBackend2.Scalar && Vector.IsHardwareAccelerated;

        if (useParallel)
        {
            unsafe
            {
                fixed (float* dstPtr = destination)
                {
                    float* basePtr = dstPtr;
                    int w = region.Width, h = region.Height;
                    float step = region.Step;
                    var nt = NoiseType;
                    var ft = FractalType;
                    Parallel.For(0, h, y =>
                    {
                        var rowSpan = new Span<float>(basePtr + (long)y * w, w);
                        FillRow2D(active, nt, ft, y * step, w, step, rowSpan, useSimd);
                    });
                }
            }
            return;
        }

        for (int y = 0; y < region.Height; y++)
        {
            FillRow2D(active, NoiseType, FractalType, y * region.Step, region.Width, region.Step,
                destination.Slice(y * region.Width, region.Width), useSimd);
        }
    }

    private static void FillRow2D(
        OctaveFrame2D[] frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        float ly,
        int width,
        float step,
        Span<float> rowDst,
        bool useSimd)
    {
        int x = 0;
        if (useSimd && Avx2Kernels2.IsSupported)
        {
            var vLy = System.Runtime.Intrinsics.Vector256.Create(ly);
            var vLx = Avx2Kernels2.Ramp(0f, step);
            var vStep8 = System.Runtime.Intrinsics.Vector256.Create(8f * step);
            ref float dstRef = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(rowDst);

            for (; x + 8 <= width; x += 8)
            {
                var val = Avx2Kernels2.EvaluateFrames2D(frames, noiseType, fractalType, vLx, vLy);
                System.Runtime.Intrinsics.Vector256.StoreUnsafe(val, ref dstRef, (nuint)x);
                vLx = System.Runtime.Intrinsics.X86.Avx.Add(vLx, vStep8);
            }
        }
        else if (useSimd)
        {
            int lanes = VectorOps2.Count;
            Vector<float> vLy = VectorOps2.F(ly);
            Vector<float> vRamp = VectorOps2.Ramp(0f, step);
            Vector<float> vStepLanes = VectorOps2.F(lanes * step);
            Vector<float> vLx = vRamp;

            for (; x + lanes <= width; x += lanes)
            {
                Vector<float> val = EvaluateFrames2D<VectorOps2, Vector<float>, Vector<int>>(
                    frames, noiseType, fractalType, vLx, vLy);
                VectorOps2.Store(val, rowDst, x);
                vLx += vStepLanes;
            }
        }

        for (; x < width; x++)
        {
            rowDst[x] = EvaluateFrames2D<ScalarOps2, float, int>(frames, noiseType, fractalType, x * step, ly);
        }
    }

    /// <summary>Fills a 3D world grid in X-fastest (<c>x + width * (y + height * z)</c>) order using FMA SIMD and optional parallelism.</summary>
    public void Fill(Span<float> destination, in WorldRegion3D region, NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        region.Validate(destination.Length);
        Span<OctaveFrame3D> frames = stackalloc OctaveFrame3D[16];
        int count = BuildFrames3D(region.OriginX, region.OriginY, region.OriginZ, region.Step, frames);
        if (count == 0)
        {
            destination.Slice(0, region.SampleCount).Clear();
            return;
        }

        var active = frames.Slice(0, count).ToArray();
        int totalRows = region.Height * region.Depth;
        bool useParallel = backend == NoiseBackend2.Parallel
            || (backend == NoiseBackend2.Auto && region.SampleCount >= ParallelThreshold && Environment.ProcessorCount > 1 && totalRows >= 4);
        bool useSimd = backend != NoiseBackend2.Scalar && Vector.IsHardwareAccelerated;
        float erosion = _erosionStrength;

        if (useSimd && Avx2Kernels2.IsSupported && erosion <= 0f)
        {
            unsafe
            {
                fixed (float* dstPtr = destination)
                {
                    float* basePtr = dstPtr;
                    int w = region.Width, h = region.Height, d = region.Depth;
                    float step = region.Step;
                    var nt = NoiseType;
                    var ft = FractalType;

                    if (useParallel && Avx2Kernels2.CanCachePlanes3D(active, nt, w) && d >= 4)
                    {
                        int shards = Math.Min(d, Environment.ProcessorCount);
                        Parallel.For(0, shards, s =>
                        {
                            int z0 = (s * d) / shards;
                            int z1 = ((s + 1) * d) / shards;
                            if (z1 > z0)
                                Avx2Kernels2.FillBand3D(active, nt, ft, w, h, z0, z1 - z0, step, basePtr);
                        });
                    }
                    else if (useParallel)
                    {
                        int shards = Math.Min(totalRows, Environment.ProcessorCount);
                        Parallel.For(0, shards, s =>
                        {
                            int r0 = (s * totalRows) / shards;
                            int r1 = ((s + 1) * totalRows) / shards;
                            if (r1 > r0)
                                Avx2Kernels2.FillRows3D(active, nt, ft, w, h, r0, r1 - r0, step, basePtr);
                        });
                    }
                    else
                    {
                        Avx2Kernels2.FillBand3D(active, nt, ft, w, h, 0, d, step, basePtr);
                    }
                }
            }
            return;
        }

        if (useParallel)
        {
            unsafe
            {
                fixed (float* dstPtr = destination)
                {
                    float* basePtr = dstPtr;
                    int w = region.Width, h = region.Height;
                    float step = region.Step;
                    var nt = NoiseType;
                    var ft = FractalType;
                    Parallel.For(0, totalRows, rowIdx =>
                    {
                        int z = rowIdx / h;
                        int y = rowIdx - z * h;
                        var rowSpan = new Span<float>(basePtr + (long)rowIdx * w, w);
                        FillRow3D(active, nt, ft, erosion, y * step, z * step, w, step, rowSpan, useSimd);
                    });
                }
            }
            return;
        }

        for (int z = 0; z < region.Depth; z++)
        {
            float lz = z * region.Step;
            for (int y = 0; y < region.Height; y++)
            {
                int rowOffset = (z * region.Height + y) * region.Width;
                FillRow3D(active, NoiseType, FractalType, erosion, y * region.Step, lz,
                    region.Width, region.Step, destination.Slice(rowOffset, region.Width), useSimd);
            }
        }
    }

    private readonly struct PreparedRowOctave3D
    {
        public readonly int Seed, BasePx, BasePy, BasePz;
        public readonly int Y0, Y1, Z0, Z1;
        public readonly float Yd0, Yd1, Zd0, Zd1, Sy, Sz;
        public readonly float RowBaseUx, RowBaseUy, RowBaseUz;
        public readonly float M00, M10, M20, Amplitude;
        public readonly bool IsRotated, UseHermite;

        public PreparedRowOctave3D(in OctaveFrame3D f, float ly, float lz, NoiseType2 noiseType)
        {
            Seed = f.Seed;
            BasePx = f.BasePrimedX;
            BasePy = f.BasePrimedY;
            BasePz = f.BasePrimedZ;
            M00 = f.M00;
            M10 = f.M10;
            M20 = f.M20;
            Amplitude = f.Amplitude;
            IsRotated = f.IsRotated;
            UseHermite = f.UseHermite;

            if (!f.IsRotated)
            {
                RowBaseUx = f.FracX;
                RowBaseUy = MathF.FusedMultiplyAdd(ly, f.M11, f.FracY);
                RowBaseUz = MathF.FusedMultiplyAdd(lz, f.M22, f.FracZ);

                float fy = MathF.Floor(RowBaseUy);
                float fz = MathF.Floor(RowBaseUz);
                int iy = (int)fy;
                int iz = (int)fz;
                Yd0 = RowBaseUy - fy;
                Zd0 = RowBaseUz - fz;
                Yd1 = Yd0 - 1f;
                Zd1 = Zd0 - 1f;
                bool hermite = noiseType == NoiseType2.Value || f.UseHermite;
                Sy = FastKernels2.SmoothCurve<ScalarOps2, float, int>(Yd0, hermite);
                Sz = FastKernels2.SmoothCurve<ScalarOps2, float, int>(Zd0, hermite);
                Y0 = unchecked(f.BasePrimedY + iy * FastKernels2.PrimeY);
                Y1 = unchecked(Y0 + FastKernels2.PrimeY);
                Z0 = unchecked(f.BasePrimedZ + iz * FastKernels2.PrimeZ);
                Z1 = unchecked(Z0 + FastKernels2.PrimeZ);
            }
            else
            {
                RowBaseUx = MathF.FusedMultiplyAdd(ly, f.M01, MathF.FusedMultiplyAdd(lz, f.M02, f.FracX));
                RowBaseUy = MathF.FusedMultiplyAdd(ly, f.M11, MathF.FusedMultiplyAdd(lz, f.M12, f.FracY));
                RowBaseUz = MathF.FusedMultiplyAdd(ly, f.M21, MathF.FusedMultiplyAdd(lz, f.M22, f.FracZ));
                Y0 = Y1 = Z0 = Z1 = 0;
                Yd0 = Yd1 = Zd0 = Zd1 = Sy = Sz = 0f;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FillRow3D(
        OctaveFrame3D[] frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        float erosion,
        float ly,
        float lz,
        int width,
        float step,
        Span<float> rowDst,
        bool useSimd)
    {
        int x = 0;
        if (erosion <= 0f)
        {
            Span<PreparedRowOctave3D> prep = stackalloc PreparedRowOctave3D[frames.Length];
            for (int o = 0; o < frames.Length; o++)
                prep[o] = new PreparedRowOctave3D(in frames[o], ly, lz, noiseType);

            if (useSimd)
            {
                int lanes = VectorOps2.Count;
                Vector<float> vLx = VectorOps2.Ramp(0f, step);
                Vector<float> vStepLanes = VectorOps2.F(lanes * step);

                for (; x + lanes <= width; x += lanes)
                {
                    Vector<float> val = EvaluatePreparedRow3D<VectorOps2, Vector<float>, Vector<int>>(
                        prep, noiseType, fractalType, vLx);
                    VectorOps2.Store(val, rowDst, x);
                    vLx += vStepLanes;
                }
            }

            for (; x < width; x++)
            {
                rowDst[x] = EvaluatePreparedRow3D<ScalarOps2, float, int>(
                    prep, noiseType, fractalType, x * step);
            }
            return;
        }

        if (useSimd)
        {
            int lanes = VectorOps2.Count;
            Vector<float> vLy = VectorOps2.F(ly);
            Vector<float> vLz = VectorOps2.F(lz);
            Vector<float> vLx = VectorOps2.Ramp(0f, step);
            Vector<float> vStepLanes = VectorOps2.F(lanes * step);

            for (; x + lanes <= width; x += lanes)
            {
                EvaluateFrames3DWithDeriv<VectorOps2, Vector<float>, Vector<int>>(
                    frames, noiseType, fractalType, erosion, vLx, vLy, vLz,
                    out Vector<float> val, out _, out _, out _);
                VectorOps2.Store(val, rowDst, x);
                vLx += vStepLanes;
            }
        }

        for (; x < width; x++)
        {
            EvaluateFrames3DWithDeriv<ScalarOps2, float, int>(
                frames, noiseType, fractalType, erosion, x * step, ly, lz,
                out float val, out _, out _, out _);
            rowDst[x] = val;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TF EvaluatePreparedRow3D<TOps, TF, TI>(
        ReadOnlySpan<PreparedRowOctave3D> prep,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        TF lx)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF sum = TOps.F(0f);
        for (int o = 0; o < prep.Length; o++)
        {
            ref readonly var p = ref prep[o];
            TF ux = TOps.Fma(lx, TOps.F(p.M00), TOps.F(p.RowBaseUx));
            TF n;

            if (!p.IsRotated && noiseType == NoiseType2.Gradient)
            {
                n = FastKernels2.SampleGradient3RowHoisted<TOps, TF, TI>(
                    p.Seed, p.BasePx, p.Y0, p.Y1, p.Z0, p.Z1,
                    p.Yd0, p.Yd1, p.Zd0, p.Zd1, p.Sy, p.Sz, ux, p.UseHermite);
            }
            else if (!p.IsRotated && noiseType == NoiseType2.Value)
            {
                n = FastKernels2.SampleValue3RowHoisted<TOps, TF, TI>(
                    p.Seed, p.BasePx, p.Y0, p.Y1, p.Z0, p.Z1, p.Sy, p.Sz, ux);
            }
            else
            {
                TF uy = p.IsRotated ? TOps.Fma(lx, TOps.F(p.M10), TOps.F(p.RowBaseUy)) : TOps.F(p.RowBaseUy);
                TF uz = p.IsRotated ? TOps.Fma(lx, TOps.F(p.M20), TOps.F(p.RowBaseUz)) : TOps.F(p.RowBaseUz);
                TI seed = TOps.I(p.Seed);
                TI bpx = TOps.I(p.BasePx), bpy = TOps.I(p.BasePy), bpz = TOps.I(p.BasePz);
                n = noiseType switch
                {
                    NoiseType2.Gradient => FastKernels2.SampleGradient3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz, p.UseHermite),
                    NoiseType2.Simplex => FastKernels2.SampleSimplex3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz),
                    NoiseType2.Value => FastKernels2.SampleValue3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz),
                    NoiseType2.Cellular => FastKernels2.SampleCellular3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz),
                    _ => TOps.F(0f)
                };
            }

            n = FastKernels2.ShapeOctave<TOps, TF, TI>(n, fractalType, zeroMeanSubOctave: o > 0);
            sum = TOps.Fma(n, TOps.F(p.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF EvaluateFrames2D<TOps, TF, TI>(
        ReadOnlySpan<OctaveFrame2D> frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        TF lx,
        TF ly)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF sum = TOps.F(0f);
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            TF ux, uy;
            if (!f.IsRotated)
            {
                ux = TOps.Fma(lx, TOps.F(f.M00), TOps.F(f.FracX));
                uy = TOps.Fma(ly, TOps.F(f.M11), TOps.F(f.FracY));
            }
            else
            {
                ux = TOps.Fma(lx, TOps.F(f.M00), TOps.Fma(ly, TOps.F(f.M01), TOps.F(f.FracX)));
                uy = TOps.Fma(lx, TOps.F(f.M10), TOps.Fma(ly, TOps.F(f.M11), TOps.F(f.FracY)));
            }

            TI seed = TOps.I(f.Seed);
            TI bpx = TOps.I(f.BasePrimedX);
            TI bpy = TOps.I(f.BasePrimedY);

            TF n = noiseType switch
            {
                NoiseType2.Gradient => FastKernels2.SampleGradient2<TOps, TF, TI>(seed, bpx, bpy, ux, uy, f.UseHermite),
                NoiseType2.Simplex => FastKernels2.SampleSimplex2<TOps, TF, TI>(seed, bpx, bpy, ux, uy),
                NoiseType2.Value => FastKernels2.SampleValue2<TOps, TF, TI>(seed, bpx, bpy, ux, uy),
                NoiseType2.Cellular => FastKernels2.SampleCellular2<TOps, TF, TI>(seed, bpx, bpy, ux, uy),
                _ => TOps.F(0f)
            };

            n = FastKernels2.ShapeOctave<TOps, TF, TI>(n, fractalType, zeroMeanSubOctave: o > 0);
            sum = TOps.Fma(n, TOps.F(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static TF EvaluateFrames3D<TOps, TF, TI>(
        ReadOnlySpan<OctaveFrame3D> frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        TF lx,
        TF ly,
        TF lz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF sum = TOps.F(0f);
        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            TF ux, uy, uz;
            if (!f.IsRotated)
            {
                ux = TOps.Fma(lx, TOps.F(f.M00), TOps.F(f.FracX));
                uy = TOps.Fma(ly, TOps.F(f.M11), TOps.F(f.FracY));
                uz = TOps.Fma(lz, TOps.F(f.M22), TOps.F(f.FracZ));
            }
            else
            {
                ux = TOps.Fma(lx, TOps.F(f.M00), TOps.Fma(ly, TOps.F(f.M01), TOps.Fma(lz, TOps.F(f.M02), TOps.F(f.FracX))));
                uy = TOps.Fma(lx, TOps.F(f.M10), TOps.Fma(ly, TOps.F(f.M11), TOps.Fma(lz, TOps.F(f.M12), TOps.F(f.FracY))));
                uz = TOps.Fma(lx, TOps.F(f.M20), TOps.Fma(ly, TOps.F(f.M21), TOps.Fma(lz, TOps.F(f.M22), TOps.F(f.FracZ))));
            }

            TI seed = TOps.I(f.Seed);
            TI bpx = TOps.I(f.BasePrimedX);
            TI bpy = TOps.I(f.BasePrimedY);
            TI bpz = TOps.I(f.BasePrimedZ);

            TF n = noiseType switch
            {
                NoiseType2.Gradient => FastKernels2.SampleGradient3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz, f.UseHermite),
                NoiseType2.Simplex => FastKernels2.SampleSimplex3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz),
                NoiseType2.Value => FastKernels2.SampleValue3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz),
                NoiseType2.Cellular => FastKernels2.SampleCellular3<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz),
                _ => TOps.F(0f)
            };

            n = FastKernels2.ShapeOctave<TOps, TF, TI>(n, fractalType, zeroMeanSubOctave: o > 0);
            sum = TOps.Fma(n, TOps.F(f.Amplitude), sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void SampleSingleFrame3DWithDeriv<TOps, TF, TI>(
        in OctaveFrame3D f,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        bool zeroMeanSubOctave,
        TF lx, TF ly, TF lz,
        out TF shapedValue, out TF worldDx, out TF worldDy, out TF worldDz)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        TF ux, uy, uz;
        if (!f.IsRotated)
        {
            ux = TOps.Fma(lx, TOps.F(f.M00), TOps.F(f.FracX));
            uy = TOps.Fma(ly, TOps.F(f.M11), TOps.F(f.FracY));
            uz = TOps.Fma(lz, TOps.F(f.M22), TOps.F(f.FracZ));
        }
        else
        {
            ux = TOps.Fma(lx, TOps.F(f.M00), TOps.Fma(ly, TOps.F(f.M01), TOps.Fma(lz, TOps.F(f.M02), TOps.F(f.FracX))));
            uy = TOps.Fma(lx, TOps.F(f.M10), TOps.Fma(ly, TOps.F(f.M11), TOps.Fma(lz, TOps.F(f.M12), TOps.F(f.FracY))));
            uz = TOps.Fma(lx, TOps.F(f.M20), TOps.Fma(ly, TOps.F(f.M21), TOps.Fma(lz, TOps.F(f.M22), TOps.F(f.FracZ))));
        }

        TI seed = TOps.I(f.Seed);
        TI bpx = TOps.I(f.BasePrimedX);
        TI bpy = TOps.I(f.BasePrimedY);
        TI bpz = TOps.I(f.BasePrimedZ);

        TF dlx, dly, dlz;
        switch (noiseType)
        {
            case NoiseType2.Gradient:
                FastKernels2.SampleGradient3WithDeriv<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz, f.UseHermite,
                    out shapedValue, out dlx, out dly, out dlz);
                break;
            case NoiseType2.Simplex:
                FastKernels2.SampleSimplex3WithDeriv<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz,
                    out shapedValue, out dlx, out dly, out dlz);
                break;
            case NoiseType2.Value:
                FastKernels2.SampleValue3WithDeriv<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz,
                    out shapedValue, out dlx, out dly, out dlz);
                break;
            default:
                FastKernels2.SampleCellular3WithDeriv<TOps, TF, TI>(seed, bpx, bpy, bpz, ux, uy, uz,
                    out shapedValue, out dlx, out dly, out dlz);
                break;
        }

        FastKernels2.ShapeOctaveWithDeriv<TOps, TF, TI>(ref shapedValue, ref dlx, ref dly, ref dlz, fractalType, zeroMeanSubOctave);

        // Chain rule: grad_world = M^T * grad_lattice
        if (!f.IsRotated)
        {
            TF freq = TOps.F(f.M00);
            worldDx = TOps.Mul(dlx, freq);
            worldDy = TOps.Mul(dly, freq);
            worldDz = TOps.Mul(dlz, freq);
        }
        else
        {
            worldDx = TOps.Fma(dlx, TOps.F(f.M00), TOps.Fma(dly, TOps.F(f.M10), TOps.Mul(dlz, TOps.F(f.M20))));
            worldDy = TOps.Fma(dlx, TOps.F(f.M01), TOps.Fma(dly, TOps.F(f.M11), TOps.Mul(dlz, TOps.F(f.M21))));
            worldDz = TOps.Fma(dlx, TOps.F(f.M02), TOps.Fma(dly, TOps.F(f.M12), TOps.Mul(dlz, TOps.F(f.M22))));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void EvaluateFrames3DWithDeriv<TOps, TF, TI>(
        ReadOnlySpan<OctaveFrame3D> frames,
        NoiseType2 noiseType,
        FractalType2 fractalType,
        float erosionStrength,
        TF lx, TF ly, TF lz,
        out TF sum, out TF gradX, out TF gradY, out TF gradZ)
        where TOps : ISimdOps2<TF, TI>
        where TF : struct
        where TI : struct
    {
        sum = TOps.F(0f);
        gradX = TOps.F(0f);
        gradY = TOps.F(0f);
        gradZ = TOps.F(0f);
        TF slopeAccX = TOps.F(0f), slopeAccY = TOps.F(0f), slopeAccZ = TOps.F(0f);
        bool useErosion = erosionStrength > 0f;
        TF kErosion = TOps.F(erosionStrength);

        for (int o = 0; o < frames.Length; o++)
        {
            ref readonly var f = ref frames[o];
            SampleSingleFrame3DWithDeriv<TOps, TF, TI>(
                in f, noiseType, fractalType, o > 0, lx, ly, lz,
                out TF n, out TF wx, out TF wy, out TF wz);

            TF amp = TOps.F(f.Amplitude);
            if (useErosion)
            {
                slopeAccX = TOps.Add(slopeAccX, wx);
                slopeAccY = TOps.Add(slopeAccY, wy);
                slopeAccZ = TOps.Add(slopeAccZ, wz);
                TF slope2 = TOps.Fma(slopeAccX, slopeAccX, TOps.Fma(slopeAccY, slopeAccY, TOps.Mul(slopeAccZ, slopeAccZ)));
                TF damp = TOps.Div(TOps.F(1f), TOps.Fma(kErosion, slope2, TOps.F(1f)));
                amp = TOps.Mul(amp, damp);
            }

            sum = TOps.Fma(n, amp, sum);
            gradX = TOps.Fma(wx, amp, gradX);
            gradY = TOps.Fma(wy, amp, gradY);
            gradZ = TOps.Fma(wz, amp, gradZ);
        }
    }
}
