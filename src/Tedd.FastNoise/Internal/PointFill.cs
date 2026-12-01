using System;
using System.Numerics;
using Tedd.FastNoise.Internal.Kernels;

namespace Tedd.FastNoise.Internal;

/// <summary>
/// Bulk sampling at caller-supplied coordinates rather than over a regular grid.
/// </summary>
/// <remarks>
/// <para>
/// A grid fill derives every coordinate from an origin and a step, which is the right shape for a
/// height map and the wrong one for a caller whose points follow its own arithmetic: a voxel column
/// along an arbitrary axis, a scaled axis, coordinates converted from integers. Such callers fall
/// back to one scalar call per point and lose the wide kernels entirely. This entry point takes
/// the coordinates as given, in structure-of-arrays form, so each lane holds exactly the value the
/// scalar call would have received.
/// </para>
/// <para>
/// The kernels are lane-independent and bit-identical between lane widths, so every output equals
/// the single-point result for its coordinates. That also makes the tail cheap: a batch that is
/// not a whole number of vectors finishes with one overlapping vector, which recomputes a few
/// samples to the same bits instead of dropping to scalar code.
/// </para>
/// </remarks>
internal static class PointFill
{
    /// <summary>Samples 2D noise at each coordinate pair.</summary>
    public static void Points2<TOps, TF, TI>(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        Span<float> destination)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        int lanes = TOps.Count;
        int count = x.Length;
        int index = 0;

        while (index < count)
        {
            if (index + lanes > count)
            {
                if (count < lanes)
                {
                    break;
                }

                index = count - lanes;
            }

            TF vx = TOps.Load(x.Slice(index));
            TF vy = TOps.Load(y.Slice(index));

            NoisePipeline.Transform2<TOps, TF, TI>(kernel.NoiseType, frequency, ref vx, ref vy);
            TF value = FractalKernel.Fractal2<TOps, TF, TI>(kernel, fractal, seed, vx, vy, octaves, 1f);

            TOps.Store(value, destination, index);
            index += lanes;
        }

        // Only a batch shorter than one vector reaches this loop.
        for (; index < count; index++)
        {
            float px = x[index];
            float py = y[index];

            NoisePipeline.Transform2<ScalarOps, float, int>(kernel.NoiseType, frequency, ref px, ref py);
            destination[index] = FractalKernel.Fractal2<ScalarOps, float, int>(kernel, fractal, seed, px, py, octaves, 1f);
        }
    }

    /// <summary>Samples 3D noise at each coordinate triple.</summary>
    public static void Points3<TOps, TF, TI>(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        ReadOnlySpan<float> z,
        Span<float> destination)
        where TOps : ISimdOps<TF, TI>
        where TF : struct
        where TI : struct
    {
        int lanes = TOps.Count;
        int count = x.Length;
        int index = 0;

        while (index < count)
        {
            if (index + lanes > count)
            {
                if (count < lanes)
                {
                    break;
                }

                index = count - lanes;
            }

            TF vx = TOps.Load(x.Slice(index));
            TF vy = TOps.Load(y.Slice(index));
            TF vz = TOps.Load(z.Slice(index));

            NoisePipeline.Transform3<TOps, TF, TI>(kernel.Transform3D, frequency, ref vx, ref vy, ref vz);
            TF value = FractalKernel.Fractal3<TOps, TF, TI>(kernel, fractal, seed, vx, vy, vz, octaves, 1f);

            TOps.Store(value, destination, index);
            index += lanes;
        }

        // Only a batch shorter than one vector reaches this loop.
        for (; index < count; index++)
        {
            float px = x[index];
            float py = y[index];
            float pz = z[index];

            NoisePipeline.Transform3<ScalarOps, float, int>(kernel.Transform3D, frequency, ref px, ref py, ref pz);
            destination[index] = FractalKernel.Fractal3<ScalarOps, float, int>(kernel, fractal, seed, px, py, pz, octaves, 1f);
        }
    }

    /// <summary>Samples 3D OpenSimplex2 noise at each coordinate triple on the wide kernel.</summary>
    /// <remarks>
    /// The same direct algorithm selection and in-register gradient decode the compiled graphs use.
    /// A point batch is a new entry point with no established callers to regress, and its typical
    /// caller samples several short batches of this one algorithm per voxel run, so it takes the
    /// specialised kernel rather than the general dispatch. Outputs are the same bits either way.
    /// </remarks>
    public static void OpenSimplexPoints3(
        in KernelConfig kernel,
        in FractalConfig fractal,
        int seed,
        float frequency,
        int octaves,
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        ReadOnlySpan<float> z,
        Span<float> destination)
    {
        int lanes = Vector<float>.Count;
        int count = x.Length;
        int index = 0;

        while (index < count)
        {
            if (index + lanes > count)
            {
                if (count < lanes)
                {
                    break;
                }

                index = count - lanes;
            }

            Vector<float> vx = VectorOps.Load(x.Slice(index));
            Vector<float> vy = VectorOps.Load(y.Slice(index));
            Vector<float> vz = VectorOps.Load(z.Slice(index));

            NoisePipeline.Transform3<VectorOps, Vector<float>, Vector<int>>(kernel.Transform3D, frequency, ref vx, ref vy, ref vz);
            Vector<float> value = FractalKernel.OpenSimplex3<ProceduralVectorOps, Vector<float>, Vector<int>>(
                kernel, fractal, seed, vx, vy, vz, octaves, 1f);

            VectorOps.Store(value, destination, index);
            index += lanes;
        }

        // Only a batch shorter than one vector reaches this loop.
        for (; index < count; index++)
        {
            float px = x[index];
            float py = y[index];
            float pz = z[index];

            NoisePipeline.Transform3<ScalarOps, float, int>(kernel.Transform3D, frequency, ref px, ref py, ref pz);
            destination[index] = FractalKernel.OpenSimplex3<ScalarOps, float, int>(kernel, fractal, seed, px, py, pz, octaves, 1f);
        }
    }
}
