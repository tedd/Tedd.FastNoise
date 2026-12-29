using System;
using System.Numerics;
using System.Runtime.Intrinsics.X86;
using Tedd.FastNoise.Internal;
using Tedd.FastNoise.Internal.Kernels;

namespace Tedd.FastNoise;

public sealed partial class NoiseGenerator
{
    /// <summary>Captures a validated, LOD-resolved request for a device-resident 2D producer.</summary>
    public NoiseFillRequest2D CreateRequest(in GridRegion2D region)
    {
        region.Validate(checked(region.Width * region.Height));
        (int octaves, float fade) = Lod.Resolve(_frequency, _lacunarity, _octaves, region.Step);
        return BuildRequest2D(region, octaves, fade);
    }

    /// <summary>Captures a validated, LOD-resolved request for a device-resident 3D producer.</summary>
    public NoiseFillRequest3D CreateRequest(in GridRegion3D region)
    {
        region.Validate(checked(region.Width * region.Height * region.Depth));
        (int octaves, float fade) = Lod.Resolve(_frequency, _lacunarity, _octaves, region.Step);
        return BuildRequest3D(region, octaves, fade);
    }

    /// <summary>
    /// Sample count from which <see cref="NoiseBackend.Auto"/> starts using every core.
    /// </summary>
    /// <remarks>
    /// A fill has to be big enough to pay for waking the thread pool. The default is roughly a
    /// 128x128 tile, which is comfortably past break-even for every kernel here on typical
    /// hardware, and small enough that a 16x16x256 voxel column still goes parallel. Lower it if
    /// your fills are small but frequent and you have cores idle; raise it if you are already
    /// saturating the pool with chunk-level parallelism of your own, where nested parallelism just
    /// adds scheduling noise.
    /// </remarks>
    public int ParallelThreshold { get; set; } = 16384;

    /// <summary>Fills <paramref name="destination"/> with 2D noise over <paramref name="region"/>.</summary>
    /// <param name="destination">Receives <c>region.SampleCount</c> values, X-fastest. May be longer.</param>
    /// <param name="region">Where to sample and how densely.</param>
    /// <param name="backend">Execution strategy. <see cref="NoiseBackend.Auto"/> picks per call.</param>
    /// <exception cref="ArgumentException"><paramref name="destination"/> is too small.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="region"/> has a non-positive dimension or step.</exception>
    public unsafe void Fill(Span<float> destination, in GridRegion2D region, NoiseBackend backend = NoiseBackend.Auto)
    {
        region.Validate(destination.Length);

        (int octaves, float fade) = Lod.Resolve(_frequency, _lacunarity, _octaves, region.Step);
        FillPlan plan = PlanFill(backend, region.SampleCount);

        if (plan.TryAccelerator is { } accelerator
            && accelerator.TryFill2D(destination, BuildRequest2D(region, octaves, fade)))
        {
            return;
        }

        KernelConfig kernel = BuildKernelConfig();
        FractalConfig fractal = BuildFractalConfig();
        long workUnits = (long)region.SampleCount * NoiseWorkPool.EstimateKernelCost(_noiseType, _fractalType == FractalType.None ? 1 : octaves, is3D: false);

        if (_noiseType == NoiseType.OpenSimplex2S)
        {
            FastNoiseLiteCore core = ReferenceCore();
            bool useAvx2Os2S = backend != NoiseBackend.Scalar
                && Avx2.IsSupported
                && Vector<float>.Count == 8
                && _fractalType is FractalType.None or FractalType.FBm or FractalType.Ridged or FractalType.PingPong;

            if (!plan.Parallel || region.Height <= 1)
            {
                if (useAvx2Os2S)
                {
                    GridFill.OpenSimplex2SRows2(core, fractal, _seed, _frequency, region, _octaves, destination, 0, region.Height);
                }
                else
                {
                    GridFill.ReferenceRows2(core, region, destination, 0, region.Height);
                }
                return;
            }

            fixed (float* destPtr = destination)
            {
                if (useAvx2Os2S)
                {
                    Fill2State state = new()
                    {
                        Kernel = kernel,
                        Fractal = fractal,
                        Seed = _seed,
                        Frequency = _frequency,
                        Region = region,
                        Octaves = _octaves,
                        Fade = 1f,
                        Destination = destPtr,
                        Length = destination.Length,
                    };
                    RowScheduler.Run(destination, region.Height, true, workUnits, &ExecuteAvx2Os2SRows2, core, (nint)(&state));
                }
                else
                {
                    RefFill2State state = new() { Region = region, Destination = destPtr, Length = destination.Length };
                    RowScheduler.Run(destination, region.Height, true, workUnits, &ExecuteRefRows2, core, (nint)(&state));
                }
            }
            return;
        }

        if (!plan.Parallel || region.Height <= 1)
        {
            if (plan.Wide)
            {
                GridFill.Rows2<VectorOps, Vector<float>, Vector<int>>(kernel, fractal, _seed, _frequency, region, octaves, fade, destination, 0, region.Height);
            }
            else
            {
                GridFill.Rows2<ScalarOps, float, int>(kernel, fractal, _seed, _frequency, region, octaves, fade, destination, 0, region.Height);
            }
            return;
        }

        fixed (float* destPtr = destination)
        {
            Fill2State state = new()
            {
                Kernel = kernel,
                Fractal = fractal,
                Seed = _seed,
                Frequency = _frequency,
                Region = region,
                Octaves = octaves,
                Fade = fade,
                Destination = destPtr,
                Length = destination.Length,
            };

            delegate*<object?, nint, int, int, void> cb = plan.Wide ? &ExecuteWideRows2 : &ExecuteScalarRows2;
            RowScheduler.Run(destination, region.Height, true, workUnits, cb, null, (nint)(&state));
        }
    }

    /// <summary>Fills <paramref name="destination"/> with 3D noise over <paramref name="region"/>.</summary>
    /// <param name="destination">Receives <c>region.SampleCount</c> values, X-fastest then Y then Z. May be longer.</param>
    /// <param name="region">Where to sample and how densely.</param>
    /// <param name="backend">Execution strategy. <see cref="NoiseBackend.Auto"/> picks per call.</param>
    /// <exception cref="ArgumentException"><paramref name="destination"/> is too small.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="region"/> has a non-positive dimension or step.</exception>
    public unsafe void Fill(Span<float> destination, in GridRegion3D region, NoiseBackend backend = NoiseBackend.Auto)
    {
        region.Validate(destination.Length);

        (int octaves, float fade) = Lod.Resolve(_frequency, _lacunarity, _octaves, region.Step);
        FillPlan plan = PlanFill(backend, region.SampleCount);

        if (plan.TryAccelerator is { } accelerator
            && accelerator.TryFill3D(destination, BuildRequest3D(region, octaves, fade)))
        {
            return;
        }

        KernelConfig kernel = BuildKernelConfig();
        FractalConfig fractal = BuildFractalConfig();
        int totalRows = region.Height * region.Depth;
        long workUnits = (long)region.SampleCount * NoiseWorkPool.EstimateKernelCost(_noiseType, _fractalType == FractalType.None ? 1 : octaves, is3D: true);

        if (_noiseType == NoiseType.OpenSimplex2S)
        {
            FastNoiseLiteCore core = ReferenceCore();
            bool useAvx2Os2S = backend != NoiseBackend.Scalar
                && Avx2.IsSupported
                && Vector<float>.Count == 8
                && _fractalType is FractalType.None or FractalType.FBm or FractalType.Ridged or FractalType.PingPong;

            if (!plan.Parallel || totalRows <= 1)
            {
                if (useAvx2Os2S)
                {
                    GridFill.OpenSimplex2SRows3(core, kernel, fractal, _seed, _frequency, region, _octaves, destination, 0, totalRows);
                }
                else
                {
                    GridFill.ReferenceRows3(core, region, destination, 0, totalRows);
                }
                return;
            }

            fixed (float* destPtr = destination)
            {
                if (useAvx2Os2S)
                {
                    Fill3State state = new()
                    {
                        Kernel = kernel,
                        Fractal = fractal,
                        Seed = _seed,
                        Frequency = _frequency,
                        Region = region,
                        Octaves = _octaves,
                        Fade = 1f,
                        Destination = destPtr,
                        Length = destination.Length,
                    };
                    RowScheduler.Run(destination, totalRows, true, workUnits, &ExecuteAvx2Os2SRows3, core, (nint)(&state));
                }
                else
                {
                    RefFill3State state = new() { Region = region, Destination = destPtr, Length = destination.Length };
                    RowScheduler.Run(destination, totalRows, true, workUnits, &ExecuteRefRows3, core, (nint)(&state));
                }
            }
            return;
        }

        if (!plan.Parallel || totalRows <= 1)
        {
            if (plan.Wide)
            {
                GridFill.Rows3<VectorOps, Vector<float>, Vector<int>>(kernel, fractal, _seed, _frequency, region, octaves, fade, destination, 0, totalRows);
            }
            else
            {
                GridFill.Rows3<ScalarOps, float, int>(kernel, fractal, _seed, _frequency, region, octaves, fade, destination, 0, totalRows);
            }
            return;
        }

        fixed (float* destPtr = destination)
        {
            Fill3State state = new()
            {
                Kernel = kernel,
                Fractal = fractal,
                Seed = _seed,
                Frequency = _frequency,
                Region = region,
                Octaves = octaves,
                Fade = fade,
                Destination = destPtr,
                Length = destination.Length,
            };

            // Partition 3D regular-grid fills by Y-bands (each worker owns [firstY, yCount) across ALL Z slices)
            // whenever each Y-row is >= 64 B (Width >= 16, zero false sharing) and Height >= 16, so every
            // worker amortizes 3D Z-slabs across the full volume depth instead of recomputing Z planes per row.
            if (plan.Wide
                && region.Width >= 16
                && region.Height >= 16
                && GridFillRowCache.SupportsBands3(kernel, fractal, region, octaves))
            {
                // ValueCubic builds a 4-plane Y-stencil (3 halo planes per band boundary), so coarser
                // Y-bands amortize halo planes across consecutive Y rows; other 3D kernels keep fine
                // dynamic work-stealing chunks to absorb host preemption.
                int minBandRows = kernel.NoiseType == NoiseType.ValueCubic ? 4 : 1;
                RowScheduler.Run(destination, region.Height, true, workUnits, &ExecuteWideBands3, null, (nint)(&state), minChunkSize: minBandRows);
                return;
            }

            delegate*<object?, nint, int, int, void> cb = plan.Wide ? &ExecuteWideRows3 : &ExecuteScalarRows3;
            RowScheduler.Run(destination, totalRows, true, workUnits, cb, null, (nint)(&state));
        }
    }

    private unsafe struct Fill2State
    {
        public KernelConfig Kernel;
        public FractalConfig Fractal;
        public GridRegion2D Region;
        public float* Destination;
        public int Seed;
        public float Frequency;
        public int Octaves;
        public float Fade;
        public int Length;
    }

    private unsafe struct Fill3State
    {
        public KernelConfig Kernel;
        public FractalConfig Fractal;
        public GridRegion3D Region;
        public float* Destination;
        public int Seed;
        public float Frequency;
        public int Octaves;
        public float Fade;
        public int Length;
    }

    private unsafe struct RefFill2State
    {
        public GridRegion2D Region;
        public float* Destination;
        public int Length;
    }

    private unsafe struct RefFill3State
    {
        public GridRegion3D Region;
        public float* Destination;
        public int Length;
    }

    private static unsafe void ExecuteWideRows2(object? _, nint statePtr, int first, int count)
    {
        ref Fill2State s = ref *(Fill2State*)statePtr;
        GridFill.Rows2<VectorOps, Vector<float>, Vector<int>>(s.Kernel, s.Fractal, s.Seed, s.Frequency, s.Region, s.Octaves, s.Fade, new Span<float>(s.Destination, s.Length), first, count);
    }

    private static unsafe void ExecuteScalarRows2(object? _, nint statePtr, int first, int count)
    {
        ref Fill2State s = ref *(Fill2State*)statePtr;
        GridFill.Rows2<ScalarOps, float, int>(s.Kernel, s.Fractal, s.Seed, s.Frequency, s.Region, s.Octaves, s.Fade, new Span<float>(s.Destination, s.Length), first, count);
    }

    private static unsafe void ExecuteWideRows3(object? _, nint statePtr, int first, int count)
    {
        ref Fill3State s = ref *(Fill3State*)statePtr;
        GridFill.Rows3<VectorOps, Vector<float>, Vector<int>>(s.Kernel, s.Fractal, s.Seed, s.Frequency, s.Region, s.Octaves, s.Fade, new Span<float>(s.Destination, s.Length), first, count);
    }

    private static unsafe void ExecuteWideBands3(object? _, nint statePtr, int firstY, int yCount)
    {
        ref Fill3State s = ref *(Fill3State*)statePtr;
        GridFillRowCache.FillBands3(s.Kernel, s.Fractal, s.Seed, s.Frequency, s.Region, s.Octaves, s.Fade, new Span<float>(s.Destination, s.Length), firstY, yCount);
    }

    private static unsafe void ExecuteScalarRows3(object? _, nint statePtr, int first, int count)
    {
        ref Fill3State s = ref *(Fill3State*)statePtr;
        GridFill.Rows3<ScalarOps, float, int>(s.Kernel, s.Fractal, s.Seed, s.Frequency, s.Region, s.Octaves, s.Fade, new Span<float>(s.Destination, s.Length), first, count);
    }

    private static unsafe void ExecuteRefRows2(object? target, nint statePtr, int first, int count)
    {
        ref RefFill2State s = ref *(RefFill2State*)statePtr;
        GridFill.ReferenceRows2((FastNoiseLiteCore)target!, s.Region, new Span<float>(s.Destination, s.Length), first, count);
    }

    private static unsafe void ExecuteRefRows3(object? target, nint statePtr, int first, int count)
    {
        ref RefFill3State s = ref *(RefFill3State*)statePtr;
        GridFill.ReferenceRows3((FastNoiseLiteCore)target!, s.Region, new Span<float>(s.Destination, s.Length), first, count);
    }

    private static unsafe void ExecuteAvx2Os2SRows2(object? target, nint statePtr, int first, int count)
    {
        ref Fill2State s = ref *(Fill2State*)statePtr;
        GridFill.OpenSimplex2SRows2((FastNoiseLiteCore)target!, s.Fractal, s.Seed, s.Frequency, s.Region, s.Octaves, new Span<float>(s.Destination, s.Length), first, count);
    }

    private static unsafe void ExecuteAvx2Os2SRows3(object? target, nint statePtr, int first, int count)
    {
        ref Fill3State s = ref *(Fill3State*)statePtr;
        GridFill.OpenSimplex2SRows3((FastNoiseLiteCore)target!, s.Kernel, s.Fractal, s.Seed, s.Frequency, s.Region, s.Octaves, new Span<float>(s.Destination, s.Length), first, count);
    }

    /// <summary>Allocates an array and fills it with 2D noise over <paramref name="region"/>.</summary>
    /// <param name="region">Where to sample and how densely.</param>
    /// <param name="backend">Execution strategy.</param>
    /// <returns>A new array of <c>region.SampleCount</c> values.</returns>
    public float[] Create(in GridRegion2D region, NoiseBackend backend = NoiseBackend.Auto)
    {
        float[] result = new float[region.SampleCount];
        Fill(result, region, backend);
        return result;
    }

    /// <summary>Allocates an array and fills it with 3D noise over <paramref name="region"/>.</summary>
    /// <param name="region">Where to sample and how densely.</param>
    /// <param name="backend">Execution strategy.</param>
    /// <returns>A new array of <c>region.SampleCount</c> values.</returns>
    public float[] Create(in GridRegion3D region, NoiseBackend backend = NoiseBackend.Auto)
    {
        float[] result = new float[region.SampleCount];
        Fill(result, region, backend);
        return result;
    }

    /// <summary>How one fill will actually be executed, after every fallback has been applied.</summary>
    private readonly record struct FillPlan(bool Wide, bool Parallel, INoiseAccelerator? TryAccelerator);

    /// <summary>Turns a requested backend into a plan the hardware and the noise type can honour.</summary>
    private FillPlan PlanFill(NoiseBackend requested, int sampleCount)
    {
        INoiseAccelerator? accelerator = requested == NoiseBackend.Gpu ? NoiseAccelerator.For(sampleCount) : null;

        // OpenSimplex2S has no wide kernel; nothing goes wide without hardware vectors either.
        bool canGoWide = Vector.IsHardwareAccelerated
            && Vector<float>.Count > 1
            && NoisePipeline.HasWideKernel(_noiseType);

        bool wide = requested != NoiseBackend.Scalar && canGoWide;

        bool parallel = requested switch
        {
            NoiseBackend.Scalar or NoiseBackend.Simd => false,
            NoiseBackend.Parallel => sampleCount >= ParallelThreshold,

            // Auto and a declined GPU both land on the same size heuristic.
            _ => sampleCount >= ParallelThreshold,
        };

        return new FillPlan(wide, parallel, accelerator);
    }

    /// <summary>Flattens this generator plus a region into a self-contained accelerator request.</summary>
    private NoiseFillRequest2D BuildRequest2D(in GridRegion2D region, int octaves, float lastOctaveFade) => new()
    {
        Seed = _seed,
        Frequency = _frequency,
        NoiseType = _noiseType,
        FractalType = _fractalType,
        Octaves = octaves,
        Lacunarity = _lacunarity,
        Gain = _gain,
        WeightedStrength = _weightedStrength,
        PingPongStrength = _pingPongStrength,
        FractalBounding = _fractalBounding,
        CellularDistance = _cellularDistanceFunction,
        CellularReturn = _cellularReturnType,
        CellularJitter = _cellularJitter,
        LastOctaveFade = lastOctaveFade,
        Region = region,
    };

    /// <summary>Flattens this generator plus a region into a self-contained accelerator request.</summary>
    private NoiseFillRequest3D BuildRequest3D(in GridRegion3D region, int octaves, float lastOctaveFade) => new()
    {
        Seed = _seed,
        Frequency = _frequency,
        NoiseType = _noiseType,
        RotationType3D = _rotationType3D,
        FractalType = _fractalType,
        Octaves = octaves,
        Lacunarity = _lacunarity,
        Gain = _gain,
        WeightedStrength = _weightedStrength,
        PingPongStrength = _pingPongStrength,
        FractalBounding = _fractalBounding,
        CellularDistance = _cellularDistanceFunction,
        CellularReturn = _cellularReturnType,
        CellularJitter = _cellularJitter,
        LastOctaveFade = lastOctaveFade,
        Region = region,
    };
}
