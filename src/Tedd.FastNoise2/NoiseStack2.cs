using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Threading.Tasks;
using Tedd.FastNoise2.Procedural;

namespace Tedd.FastNoise2;

/// <summary>How a <see cref="NoiseLayer2"/> combines with the layers stacked below it.</summary>
public enum LayerBlend2 : byte
{
    /// <summary>Add to the accumulator.</summary>
    Add = 0,
    /// <summary>Subtract from the accumulator.</summary>
    Subtract = 1,
    /// <summary>Multiply into the accumulator.</summary>
    Multiply = 2,
    /// <summary>Keep the smaller value.</summary>
    Min = 3,
    /// <summary>Keep the larger value.</summary>
    Max = 4,
    /// <summary>Replace the accumulator with this layer.</summary>
    Replace = 5,
    /// <summary>Linearly interpolate toward this layer by <see cref="NoiseLayer2.BlendFactor"/>.</summary>
    Lerp = 6
}

/// <summary>
/// One noise source in a <see cref="NoiseStack2"/>, with amplitude, offset, blend mode, optional LOD feature size,
/// and optional affine coordinate transform (folded directly into the compiled octave matrices at compile time).
/// </summary>
public sealed class NoiseLayer2
{
    /// <summary>Noise generator contributing this layer.</summary>
    public required FastNoiseGenerator2 Source { get; init; }

    /// <summary>How this layer combines with layers below it. Ignored on the first surviving layer.</summary>
    public LayerBlend2 Blend { get; init; } = LayerBlend2.Add;

    /// <summary>Scalar multiplier folded directly into this layer's compiled octave amplitudes.</summary>
    public float Amplitude { get; init; } = 1f;

    /// <summary>Constant added after <see cref="Amplitude"/> and before blending.</summary>
    public float Offset { get; init; }

    /// <summary>Interpolation factor for <see cref="LayerBlend2.Lerp"/> (<c>0</c> = accumulator, <c>1</c> = this layer).</summary>
    public float BlendFactor { get; init; } = 0.5f;

    /// <summary>Smallest feature size in world units for <see cref="LodPolicy2.CullLayers"/>, or <c>0</c> to always evaluate.</summary>
    public float FeatureSize { get; init; }

    /// <summary>
    /// When true in a 3D stack, evaluates this layer in 2D <c>(X, Z)</c> so <see cref="CompiledGraph2"/> automatically
    /// hoists it out of the vertical <c>Y</c> loop on both CPU and GPU.
    /// </summary>
    public bool Is2D { get; init; }

    /// <summary>
    /// Optional 3D affine coordinate transform (<c>[x, y, z, 1] * Transform</c>) folded directly into each octave's
    /// matrix and double-precision planetary origin at compile time (zero runtime coordinate math).
    /// </summary>
    public Matrix4x4? Transform { get; init; }

    /// <summary>Optional diagnostic name.</summary>
    public string? Name { get; init; }

    /// <summary>Returns a copy of this layer with a new amplitude.</summary>
    public NoiseLayer2 WithAmplitude(float amplitude) => new()
    {
        Source = Source,
        Blend = Blend,
        Amplitude = amplitude,
        Offset = Offset,
        BlendFactor = BlendFactor,
        FeatureSize = FeatureSize,
        Is2D = Is2D,
        Transform = Transform,
        Name = Name
    };

    /// <inheritdoc />
    public override string ToString()
        => $"{Name ?? Source.NoiseType.ToString()} [{Blend} x{Amplitude:0.###}"
            + (FeatureSize > 0f ? $", features >= {FeatureSize:0.###}]" : "]");
}

/// <summary>
/// Convenience multi-layer builder that compiles directly into a folded, startup-compiled <see cref="CompiledGraph2"/>
/// usable on both CPU (AVX2+FMA batched fills) and GPU (<c>VulkanGraphProducer2</c> / <c>VulkanTree64Producer</c>).
/// </summary>
public sealed class NoiseStack2
{
    private readonly List<NoiseLayer2> _layers = [];
    private CompiledNoiseStack2? _compiled;
    private LodPolicy2 _lod = LodPolicy2.Automatic;

    /// <summary>Ordered layers in this stack.</summary>
    public IReadOnlyList<NoiseLayer2> Layers => _layers;

    /// <summary>Level-of-detail policy applied to all layers and <see cref="NoiseLayer2.FeatureSize"/> culling.</summary>
    public LodPolicy2 Lod
    {
        get => _lod;
        set
        {
            _lod = value;
            _compiled = null;
        }
    }

    /// <summary>Sample count threshold from which <see cref="NoiseBackend2.Auto"/> uses multiple CPU threads.</summary>
    public int ParallelThreshold { get; set; } = 16_384;

    /// <summary>Appends a layer.</summary>
    public NoiseStack2 Add(NoiseLayer2 layer)
    {
        ArgumentNullException.ThrowIfNull(layer);
        ArgumentNullException.ThrowIfNull(layer.Source);
        _layers.Add(layer);
        _compiled = null;
        return this;
    }

    /// <summary>Appends a generator as an additive layer.</summary>
    public NoiseStack2 Add(FastNoiseGenerator2 source, float amplitude = 1f, float featureSize = 0f, string? name = null) =>
        Add(new NoiseLayer2
        {
            Source = source,
            Amplitude = amplitude,
            FeatureSize = featureSize,
            Name = name
        });

    /// <summary>Removes all layers.</summary>
    public void Clear()
    {
        _layers.Clear();
        _compiled = null;
    }

    /// <summary>Compiles an immutable, thread-safe snapshot of this stack with per-step compiled graph caching.</summary>
    public CompiledNoiseStack2 Compile()
    {
        if (_layers.Count == 0)
            throw new InvalidOperationException("A noise stack requires at least one layer before compilation.");
        return new CompiledNoiseStack2(_layers, _lod, ParallelThreshold);
    }

    /// <summary>Compiles this stack directly into a 2D <see cref="CompiledGraph2"/> specialized for sample spacing <paramref name="step"/>.</summary>
    public CompiledGraph2 CompileGraph2D(float step = 1f) => Compile().GetGraph2D(step);

    /// <summary>Compiles this stack directly into a 3D <see cref="CompiledGraph2"/> specialized for sample spacing <paramref name="step"/>.</summary>
    public CompiledGraph2 CompileGraph3D(float step = 1f) => Compile().GetGraph3D(step);

    private CompiledNoiseStack2 Cached() => _compiled ??= Compile();

    /// <summary>Samples one 2D world point at unit LOD spacing (<c>step = 1</c>). For custom LOD spacing, call <see cref="GetNoise2D"/>.</summary>
    public float GetNoise(double x, double y) => Cached().GetNoise2D(x, y, step: 1f);

    /// <summary>Samples one 2D world point at LOD spacing <paramref name="step"/>.</summary>
    public float GetNoise2D(double x, double y, float step = 1f) => Cached().GetNoise2D(x, y, step);

    /// <summary>Samples one 3D world point at LOD spacing <paramref name="step"/>.</summary>
    public float GetNoise(double x, double y, double z, float step = 1f) => Cached().GetNoise3D(x, y, z, step);

    /// <summary>Samples one 3D world point at LOD spacing <paramref name="step"/>.</summary>
    public float GetNoise3D(double x, double y, double z, float step = 1f) => Cached().GetNoise3D(x, y, z, step);

    /// <summary>Fills a 2D region using the compiled stack.</summary>
    public void Fill(Span<float> destination, in WorldRegion2D region, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        Cached().Fill(destination, in region, backend);

    /// <summary>Fills a 3D region using the compiled stack.</summary>
    public void Fill(Span<float> destination, in WorldRegion3D region, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        Cached().Fill(destination, in region, backend);

    /// <inheritdoc />
    public override string ToString() =>
        $"NoiseStack2 [{string.Join(" | ", _layers.Select(static l => l.ToString()))}]";
}

/// <summary>
/// Immutable, thread-safe compiled multi-layer noise stack backed by startup-compiled <see cref="CompiledGraph2"/>
/// kernels (with folded affine matrices, folded octave amplitudes, FMA fusion, and 2D-in-3D column hoisting).
/// </summary>
public sealed class CompiledNoiseStack2
{
    private readonly record struct LayerSnapshot(
        int Seed,
        NoiseType2 NoiseType,
        FractalType2 FractalType,
        OctaveRotationMode OctaveRotation,
        float Frequency,
        int Octaves,
        float Lacunarity,
        float Gain,
        float ErosionStrength,
        LayerBlend2 Blend,
        float Amplitude,
        float Offset,
        float BlendFactor,
        float FeatureSize,
        bool Is2D,
        Matrix4x4? Transform,
        string? Name);

    private readonly LayerSnapshot[] _layers;
    private readonly LodPolicy2 _lod;
    private readonly ConcurrentDictionary<float, CompiledGraph2> _graphs2D = new();
    private readonly ConcurrentDictionary<float, CompiledGraph2> _graphs3D = new();

    internal CompiledNoiseStack2(IReadOnlyList<NoiseLayer2> layers, LodPolicy2 lod, int parallelThreshold)
    {
        _lod = lod;
        ParallelThreshold = parallelThreshold;
        _layers = new LayerSnapshot[layers.Count];
        for (int i = 0; i < layers.Count; i++)
        {
            var l = layers[i];
            var s = l.Source;
            _layers[i] = new LayerSnapshot(
                s.Seed, s.NoiseType, s.FractalType, s.OctaveRotation,
                s.Frequency, s.Octaves, s.Lacunarity, s.Gain, s.ErosionStrength,
                l.Blend, l.Amplitude, l.Offset, l.BlendFactor, l.FeatureSize,
                l.Is2D, l.Transform, l.Name);
        }
    }

    /// <summary>Number of configured layers prior to LOD culling.</summary>
    public int LayerCount => _layers.Length;

    /// <summary>Sample count threshold from which <see cref="NoiseBackend2.Auto"/> dispatches across CPU threads.</summary>
    public int ParallelThreshold { get; }

    /// <summary>Gets or compiles the 2D <see cref="CompiledGraph2"/> specialized for sample spacing <paramref name="step"/> (reusable on CPU and GPU).</summary>
    public CompiledGraph2 GetGraph2D(float step = 1f)
    {
        float key = NormalizeStep(step);
        return _graphs2D.GetOrAdd(key, static (s, self) => self.BuildGraph(is3D: false, s), this);
    }

    /// <summary>Gets or compiles the 3D <see cref="CompiledGraph2"/> specialized for sample spacing <paramref name="step"/> (reusable on CPU and GPU).</summary>
    public CompiledGraph2 GetGraph3D(float step = 1f)
    {
        float key = NormalizeStep(step);
        return _graphs3D.GetOrAdd(key, static (s, self) => self.BuildGraph(is3D: true, s), this);
    }

    /// <summary>Describes which layers survive LOD culling at <paramref name="step"/> and their active octave counts.</summary>
    public IReadOnlyList<string> DescribeActiveLayers(float step)
    {
        var names = new List<string>(_layers.Length);
        foreach (ref readonly var layer in _layers.AsSpan())
        {
            if (!_lod.ShouldEvaluateLayer(layer.FeatureSize, step))
                continue;
            if (layer.Blend == LayerBlend2.Replace)
                names.Clear();

            var (octs, fade) = layer.FractalType == FractalType2.None
                ? (_lod.CullOctaves ? _lod.Resolve(layer.Frequency, 2f, 1, step) : (1, 1f))
                : _lod.Resolve(layer.Frequency, layer.Lacunarity, layer.Octaves, step);

            string name = layer.Name ?? layer.NoiseType.ToString();
            string detail = fade switch
            {
                <= 0f => "silent, below the sample grid",
                < 1f => $"{octs}/{layer.Octaves} octaves, finest at {fade:P0}",
                _ => $"{octs}/{layer.Octaves} octaves"
            };
            names.Add($"{name} ({detail})");
        }
        return names;
    }

    private CompiledGraph2 BuildGraph(bool is3D, float step)
    {
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var z = is3D ? g.Input(2) : default;

        bool hasAcc = false;
        GraphValue2 acc = default;

        foreach (ref readonly var layer in _layers.AsSpan())
        {
            if (!_lod.ShouldEvaluateLayer(layer.FeatureSize, step))
                continue;

            var gen = new FastNoiseGenerator2(layer.Seed)
            {
                NoiseType = layer.NoiseType,
                FractalType = layer.FractalType,
                OctaveRotation = layer.OctaveRotation,
                Frequency = layer.Frequency,
                Octaves = layer.Octaves,
                Lacunarity = layer.Lacunarity,
                Gain = layer.Gain,
                ErosionStrength = layer.ErosionStrength,
                Lod = _lod
            };

            GraphValue2 sample;
            if (!is3D)
            {
                GraphValue2 sx = x, sy = y;
                if (layer.Transform is { } m)
                {
                    (sx, sy) = g.Transform2D(x, y, m.M11, m.M21, m.M41, m.M12, m.M22, m.M42);
                }
                sample = g.Noise2D(gen, sx, sy, step);
            }
            else if (layer.Is2D)
            {
                GraphValue2 sx = x, sz = z;
                if (layer.Transform is { } m)
                {
                    // Project 3D transform's X/Z plane cleanly while preserving Y-invariance!
                    (sx, sz) = g.Transform2D(x, z, m.M11, m.M31, m.M41, m.M13, m.M33, m.M43);
                }
                sample = g.Noise2D(gen, sx, sz, step);
            }
            else
            {
                GraphValue2 sx = x, sy = y, sz = z;
                if (layer.Transform is { } m)
                {
                    (sx, sy, sz) = g.Transform3D(x, y, z, in m);
                }
                sample = g.Noise3D(gen, sx, sy, sz, step);
            }

            if (layer.Amplitude != 1f)
                sample *= g.Constant(layer.Amplitude);
            if (layer.Offset != 0f)
                sample += g.Constant(layer.Offset);

            if (!hasAcc || layer.Blend == LayerBlend2.Replace)
            {
                acc = sample;
                hasAcc = true;
            }
            else
            {
                acc = layer.Blend switch
                {
                    LayerBlend2.Add => acc + sample,
                    LayerBlend2.Subtract => acc - sample,
                    LayerBlend2.Multiply => acc * sample,
                    LayerBlend2.Min => g.Min(acc, sample),
                    LayerBlend2.Max => g.Max(acc, sample),
                    LayerBlend2.Lerp => g.Lerp(acc, sample, g.Constant(layer.BlendFactor)),
                    _ => acc + sample
                };
            }
        }

        if (!hasAcc)
            acc = g.Constant(0f);

        return g.Compile(acc);
    }

    /// <summary>Samples one 2D world point at unit LOD spacing (<c>step = 1</c>). For custom LOD spacing, call <see cref="GetNoise2D"/>.</summary>
    public float GetNoise(double x, double y) => GetNoise2D(x, y, step: 1f);

    /// <summary>Samples one 2D world point at LOD spacing <paramref name="step"/>.</summary>
    public float GetNoise2D(double x, double y, float step = 1f)
    {
        Span<double> inp = stackalloc double[2] { x, y };
        Span<float> outp = stackalloc float[1];
        GetGraph2D(step).Evaluate(inp, outp);
        return outp[0];
    }

    /// <summary>Samples one 3D world point at LOD spacing <paramref name="step"/>.</summary>
    public float GetNoise(double x, double y, double z, float step = 1f) => GetNoise3D(x, y, z, step);

    /// <summary>Samples one 3D world point at LOD spacing <paramref name="step"/>.</summary>
    public float GetNoise3D(double x, double y, double z, float step = 1f)
    {
        Span<double> inp = stackalloc double[3] { x, y, z };
        Span<float> outp = stackalloc float[1];
        GetGraph3D(step).Evaluate(inp, outp);
        return outp[0];
    }

    /// <summary>Fills a 2D region using the compiled graph for <c>region.Step</c>.</summary>
    public void Fill(Span<float> destination, in WorldRegion2D region, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        GetGraph2D(region.Step).Fill(destination, in region, ResolveBackend(backend, region.SampleCount));

    /// <summary>Fills a 3D region using the compiled graph for <c>region.Step</c>.</summary>
    public void Fill(Span<float> destination, in WorldRegion3D region, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        GetGraph3D(region.Step).Fill(destination, in region, ResolveBackend(backend, region.SampleCount));

    /// <summary>Fills multiple 2D regions (including mixed LOD steps) in parallel.</summary>
    public void FillBatch(
        ReadOnlySpan<WorldRegion2D> regions,
        ReadOnlySpan<Memory<float>> destinations,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (regions.Length != destinations.Length)
            throw new ArgumentException("Regions and destinations spans must have equal length.", nameof(destinations));
        if (regions.IsEmpty) return;

        bool useParallel = backend == NoiseBackend2.Parallel
            || (backend == NoiseBackend2.Auto && Environment.ProcessorCount > 1 && regions.Length >= 2);
        NoiseBackend2 inner = useParallel
            ? (backend == NoiseBackend2.Scalar ? NoiseBackend2.Scalar : NoiseBackend2.Simd)
            : backend;

        if (!useParallel)
        {
            for (int i = 0; i < regions.Length; i++)
                GetGraph2D(regions[i].Step).Fill(destinations[i].Span, in regions[i], inner);
            return;
        }

        var regArr = regions.ToArray();
        var dstArr = destinations.ToArray();
        Parallel.For(0, regArr.Length, i =>
            GetGraph2D(regArr[i].Step).Fill(dstArr[i].Span, in regArr[i], inner));
    }

    /// <summary>Fills multiple 3D regions (including mixed LOD steps) in parallel.</summary>
    public void FillBatch(
        ReadOnlySpan<WorldRegion3D> regions,
        ReadOnlySpan<Memory<float>> destinations,
        NoiseBackend2 backend = NoiseBackend2.Auto)
    {
        if (regions.Length != destinations.Length)
            throw new ArgumentException("Regions and destinations spans must have equal length.", nameof(destinations));
        if (regions.IsEmpty) return;

        bool useParallel = backend == NoiseBackend2.Parallel
            || (backend == NoiseBackend2.Auto && Environment.ProcessorCount > 1 && regions.Length >= 2);
        NoiseBackend2 inner = useParallel
            ? (backend == NoiseBackend2.Scalar ? NoiseBackend2.Scalar : NoiseBackend2.Simd)
            : backend;

        if (!useParallel)
        {
            for (int i = 0; i < regions.Length; i++)
                GetGraph3D(regions[i].Step).Fill(destinations[i].Span, in regions[i], inner);
            return;
        }

        var regArr = regions.ToArray();
        var dstArr = destinations.ToArray();
        Parallel.For(0, regArr.Length, i =>
            GetGraph3D(regArr[i].Step).Fill(dstArr[i].Span, in regArr[i], inner));
    }

    /// <summary>Evaluates a batch of arbitrary 2D local float points at LOD spacing <paramref name="step"/>.</summary>
    public void FillPoints2D(
        ReadOnlySpan<float> xs, ReadOnlySpan<float> ys, Span<float> destination,
        double originX = 0.0, double originY = 0.0, float step = 1f, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        GetGraph2D(step).FillPoints2D(xs, ys, destination, originX, originY, GraphDataLayout2.Planar, ResolveBackend(backend, xs.Length));

    /// <summary>Evaluates a batch of planetary double-precision 2D points at LOD spacing <paramref name="step"/>.</summary>
    public void FillPoints2D(
        ReadOnlySpan<double> xs, ReadOnlySpan<double> ys, Span<float> destination,
        float step = 1f, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        GetGraph2D(step).FillPoints2D(xs, ys, destination, GraphDataLayout2.Planar, ResolveBackend(backend, xs.Length));

    /// <summary>Evaluates a batch of arbitrary 3D local float points at LOD spacing <paramref name="step"/>.</summary>
    public void FillPoints3D(
        ReadOnlySpan<float> xs, ReadOnlySpan<float> ys, ReadOnlySpan<float> zs, Span<float> destination,
        double originX = 0.0, double originY = 0.0, double originZ = 0.0, float step = 1f, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        GetGraph3D(step).FillPoints3D(xs, ys, zs, destination, originX, originY, originZ, GraphDataLayout2.Planar, ResolveBackend(backend, xs.Length));

    /// <summary>Evaluates a batch of planetary double-precision 3D points at LOD spacing <paramref name="step"/>.</summary>
    public void FillPoints3D(
        ReadOnlySpan<double> xs, ReadOnlySpan<double> ys, ReadOnlySpan<double> zs, Span<float> destination,
        float step = 1f, NoiseBackend2 backend = NoiseBackend2.Auto) =>
        GetGraph3D(step).FillPoints3D(xs, ys, zs, destination, GraphDataLayout2.Planar, ResolveBackend(backend, xs.Length));

    private NoiseBackend2 ResolveBackend(NoiseBackend2 backend, int samples)
    {
        if (backend != NoiseBackend2.Auto) return backend;
        return samples >= ParallelThreshold && Environment.ProcessorCount > 1
            ? NoiseBackend2.Parallel
            : NoiseBackend2.Simd;
    }

    private static float NormalizeStep(float step) =>
        !float.IsFinite(step) || step <= 0f ? 0f : step;
}
