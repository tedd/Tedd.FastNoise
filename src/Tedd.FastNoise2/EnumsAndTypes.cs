using System;
using System.Runtime.CompilerServices;

[module: SkipLocalsInit]

namespace Tedd.FastNoise2;

/// <summary>Core procedural noise primitives in <c>Tedd.FastNoise2</c>, designed for FMA SIMD, GPU fast-math, and analytical bounds.</summary>
public enum NoiseType2 : byte
{
    /// <summary>Table-free sign-bit cubic gradient noise (Perlin-style) with optional per-octave 3D orthogonal rotation.</summary>
    Gradient = 0,
    /// <summary>Single-pass radial simplex gradient noise with C³ quartic (2D) / C² cubic (3D) <c>r² = 0.5</c> falloffs and table-free sign-bit gradients.</summary>
    Simplex = 1,
    /// <summary>Ultra-fast integer-hash trilinear value noise.</summary>
    Value = 2,
    /// <summary>Fast <c>2x2x2</c> / <c>2x2</c> half-cell jittered Worley cellular distance field (<c>[-1, 1]</c>, great for caves and cracks).</summary>
    Cellular = 3
}

/// <summary>Zero-mean, LOD-stable fractal combination modes.</summary>
public enum FractalType2 : byte
{
    /// <summary>Single octave.</summary>
    None = 0,
    /// <summary>Fractional Brownian motion (zero-mean across all octaves).</summary>
    FBm = 1,
    /// <summary>Sharp mountain ridges (<c>1 - 2*|n|</c>) with DC bias removed so coarse LODs preserve exact mean terrain elevation.</summary>
    Ridged = 2,
    /// <summary>Rounded billowy hills (<c>2*|n| - 1</c>) with DC bias removed for LOD elevation stability.</summary>
    Billow = 3
}

/// <summary>Controls octave decorrelation and grid-artifact elimination.</summary>
public enum OctaveRotationMode : byte
{
    /// <summary>Keep axes aligned (fastest on regular axis-aligned grids).</summary>
    None = 0,
    /// <summary>Apply an irrational 2D/3D orthogonal rotation between consecutive octaves to eliminate cubic axis alignment.</summary>
    RotateOctaves = 1
}

/// <summary>Memory layout for multi-channel graph inputs and multi-output graph results.</summary>
public enum GraphDataLayout2 : byte
{
    /// <summary>Structure-of-arrays (one contiguous float buffer/span per channel: <c>channel * sampleCount + sampleIndex</c>). Fastest for SIMD stores.</summary>
    Planar = 0,
    /// <summary>Array-of-structures (sample-major interleaved channels: <c>sampleIndex * channelCount + channel</c>).</summary>
    Interleaved = 1
}

/// <summary>Execution backend selection for <see cref="FastNoiseGenerator2"/> fills and tree builders.</summary>
public enum NoiseBackend2 : byte
{
    /// <summary>Multi-core adaptive work pool when volume size warrants it, otherwise SIMD.</summary>
    Auto = 0,
    /// <summary>Single-threaded scalar evaluation.</summary>
    Scalar = 1,
    /// <summary>Single-threaded hardware SIMD (AVX2 / AVX-512 / ARM NEON).</summary>
    Simd = 2,
    /// <summary>Multi-threaded SIMD across CPU cores.</summary>
    Parallel = 3
}

/// <summary>A 2D noise sample paired with its analytical first derivatives <c>(dValue/dX, dValue/dY)</c> in world units.</summary>
public readonly record struct NoiseSample2D(float Value, float Dx, float Dy);

/// <summary>A 3D noise sample paired with its analytical first derivatives <c>(dValue/dX, dValue/dY, dValue/dZ)</c> in world units.</summary>
public readonly record struct NoiseSample3D(float Value, float Dx, float Dy, float Dz)
{
    /// <summary>Euclidean magnitude of the gradient vector.</summary>
    public float GradientLength
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => MathF.Sqrt(Dx * Dx + Dy * Dy + Dz * Dz);
    }
}

/// <summary>Guaranteed minimum and maximum values of a procedural expression over a spatial region.</summary>
public readonly record struct FloatInterval(float Min, float Max)
{
    /// <summary>Width of the interval (<c>Max - Min</c>).</summary>
    public float Span => Max - Min;

    /// <summary>True when every value in the interval is strictly negative (<c>Max &lt; 0</c>).</summary>
    public bool AlwaysNegative => Max < 0f;

    /// <summary>True when every value in the interval is strictly positive (<c>Min &gt; 0</c>).</summary>
    public bool AlwaysPositive => Min > 0f;

    /// <summary>Adds two intervals.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatInterval operator +(FloatInterval a, FloatInterval b) => new(a.Min + b.Min, a.Max + b.Max);

    /// <summary>Subtracts two intervals.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatInterval operator -(FloatInterval a, FloatInterval b) => new(a.Min - b.Max, a.Max - b.Min);

    /// <summary>Multiplies an interval by a constant scalar.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatInterval operator *(FloatInterval a, float scale) =>
        scale >= 0f ? new(a.Min * scale, a.Max * scale) : new(a.Max * scale, a.Min * scale);

    /// <summary>Multiplies two intervals.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatInterval operator *(FloatInterval a, FloatInterval b)
    {
        float p0 = a.Min * b.Min;
        float p1 = a.Min * b.Max;
        float p2 = a.Max * b.Min;
        float p3 = a.Max * b.Max;
        return new(
            MathF.Min(MathF.Min(p0, p1), MathF.Min(p2, p3)),
            MathF.Max(MathF.Max(p0, p1), MathF.Max(p2, p3)));
    }
}

/// <summary>Defines a 2D world-space sample grid using double-precision world origin for planetary-scale accuracy.</summary>
public readonly record struct WorldRegion2D(double OriginX, double OriginY, int Width, int Height, float Step = 1f)
{
    /// <summary>Total sample count (<c>Width * Height</c>).</summary>
    public int SampleCount => checked(Width * Height);

    internal void Validate(int destinationLength)
    {
        if (Width <= 0 || Height <= 0)
            throw new ArgumentOutOfRangeException(nameof(Width), "Region dimensions must be positive.");
        if (!double.IsFinite(OriginX) || !double.IsFinite(OriginY) || !float.IsFinite(Step) || Step <= 0f)
            throw new ArgumentOutOfRangeException(nameof(Step), "Origin must be finite and Step must be finite and positive.");
        if (destinationLength < SampleCount)
            throw new ArgumentException("Destination span is shorter than Region.SampleCount.");
    }
}

/// <summary>Defines a 3D world-space sample grid using double-precision world origin for planetary-scale accuracy.</summary>
public readonly record struct WorldRegion3D(double OriginX, double OriginY, double OriginZ, int Width, int Height, int Depth, float Step = 1f)
{
    /// <summary>Total sample count (<c>Width * Height * Depth</c>).</summary>
    public int SampleCount => checked(Width * Height * Depth);

    internal void Validate(int destinationLength)
    {
        if (Width <= 0 || Height <= 0 || Depth <= 0)
            throw new ArgumentOutOfRangeException(nameof(Width), "Region dimensions must be positive.");
        if (!double.IsFinite(OriginX) || !double.IsFinite(OriginY) || !double.IsFinite(OriginZ) || !float.IsFinite(Step) || Step <= 0f)
            throw new ArgumentOutOfRangeException(nameof(Step), "Origin must be finite and Step must be finite and positive.");
        if (destinationLength < SampleCount)
            throw new ArgumentException("Destination span is shorter than Region.SampleCount.");
    }
}

/// <summary>Controls automatic Nyquist octave culling and smooth fade-out across sparse voxel tree LOD levels.</summary>
public readonly record struct LodPolicy2
{
    /// <summary>Evaluate all configured octaves regardless of sample spacing.</summary>
    public static LodPolicy2 Disabled => default;

    /// <summary>Automatically drop octaves finer than the Nyquist limit of the voxel step and smoothly fade the last octave.</summary>
    public static LodPolicy2 Automatic => new()
    {
        CullOctaves = true,
        NyquistFactor = 2f,
        FadeLastOctave = true
    };

    /// <summary>Whether to drop octaves whose wavelength falls below <c>NyquistFactor * step</c>.</summary>
    public bool CullOctaves { get; init; }

    /// <summary>Samples required per wavelength for an octave to remain active (default <c>2.0</c>).</summary>
    public float NyquistFactor { get; init; }

    /// <summary>Smoothly ramp the finest surviving octave's amplitude across the cull threshold to eliminate LOD popping.</summary>
    public bool FadeLastOctave { get; init; }

    /// <summary>When true, <see cref="NoiseStack2"/> skips layers whose <c>FeatureSize</c> is finer than <c>NyquistFactor * step</c>.</summary>
    public bool CullLayers { get; init; }

    /// <summary>Returns whether a layer with the given <paramref name="featureSize"/> should be evaluated at sample spacing <paramref name="step"/>.</summary>
    public bool ShouldEvaluateLayer(float featureSize, float step)
    {
        if (!CullLayers || featureSize <= 0f || step <= 0f || !float.IsFinite(step))
            return true;
        float nyquist = NyquistFactor > 0f ? NyquistFactor : 2f;
        return featureSize >= nyquist * step;
    }

    /// <summary>Resolves the active octave count and final-octave fade multiplier for a given voxel spacing.</summary>
    public (int ActiveOctaves, float LastOctaveFade) Resolve(float baseFrequency, float lacunarity, int octaves, float step)
    {
        if (!CullOctaves || lacunarity <= 1f || baseFrequency <= 0f || step <= 0f || !float.IsFinite(step))
            return (octaves, 1f);

        float nyquist = NyquistFactor > 0f ? NyquistFactor : 2f;
        float limit = 1f / (nyquist * step * baseFrequency);
        float exact = (MathF.Log(limit) / MathF.Log(lacunarity)) + 1f;

        if (exact >= octaves)
            return (octaves, 1f);

        if (!FadeLastOctave)
            return (Math.Clamp((int)MathF.Floor(exact), 1, octaves), 1f);

        if (exact <= 0f)
            return (1, 0f);

        int usable = Math.Clamp((int)MathF.Ceiling(exact), 1, octaves);
        float fade = exact - (usable - 1);
        return (usable, Math.Clamp(fade, 0f, 1f));
    }
}
