using System;

namespace Tedd.FastNoise.Tests;

/// <summary>
/// A point batch must return, for every point, the bits single-point sampling returns.
/// </summary>
/// <remarks>
/// The batch exists so that callers with irregular coordinates can leave the scalar path without
/// changing a single terrain decision. That only holds if the wide kernels, the overlapping tail
/// vector and the short batches all agree with <c>GetNoise</c> exactly, for every noise
/// and fractal type, at every batch length around the vector width.
/// </remarks>
public class PointBatchTests
{
    private static readonly NoiseBackend[] Backends =
    [
        NoiseBackend.Scalar,
        NoiseBackend.Simd,
        NoiseBackend.Parallel,
        NoiseBackend.Auto,
    ];

    /// <summary>Lengths below, at and around one and two vectors of every supported width.</summary>
    private static readonly int[] Lengths = [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 67];

    [Fact]
    public void ShortOpenSimplexRun_CanReplaceInputInPlace()
    {
        NoiseGenerator noise = new(int.MaxValue) { NoiseType = NoiseType.OpenSimplex2, FractalType = FractalType.FBm, Octaves = 2 };
        float[] x = [-0f, float.NaN, float.PositiveInfinity, float.MinValue, 0f, -19.25f, 123.75f];
        float[] y = [0f, -2f, 3f, 4f, -0f, 6f, 7f];
        float[] z = [1f, 2f, 3f, 4f, 5f, 6f, 7f];

        for (int count = 1; count <= x.Length && count < System.Numerics.Vector<float>.Count; count++)
        {
            float[] actual = x[..count];
            float[] expected = new float[count];
            for (int i = 0; i < count; i++)
            {
                expected[i] = noise.GetNoise(x[i], y[i], z[i]);
            }

            noise.GetNoise(actual, y.AsSpan(0, count), z.AsSpan(0, count), actual);
            AssertIdentical(expected, actual, $"In-place length {count}");
        }
    }

    // Forcecraft's UndergroundNoiseRun samples a field lazily from its first use to the
    // end of a 32-voxel column. The cheese field stretches world Y before sampling.
    [Theory]
    [InlineData(80000, 0.028f, 2, 1f)]
    [InlineData(80101, 0.031f, 2, 1f)]
    [InlineData(80202, 0.012f, 2, 1.6f)]
    [InlineData(80303, 0.020f, 1, 1f)]
    public void UndergroundRun_EverySuffixMatchesScalar(int seedOffset, float frequency, int octaves, float scaleY)
    {
        const int side = 32;
        NoiseGenerator noise = new(1337 + seedOffset)
        {
            NoiseType = NoiseType.OpenSimplex2,
            Frequency = frequency,
            FractalType = octaves == 1 ? FractalType.None : FractalType.FBm,
            Octaves = octaves,
            Gain = 0.5f,
            Lacunarity = 2f,
        };

        float[] x = new float[side], y = new float[side], z = new float[side];
        float[] expected = new float[side], actual = new float[side + 2];
        for (int i = 0; i < side; i++)
        {
            x[i] = -1731;
            y[i] = (i - 937) * scaleY;
            z[i] = 418;
            expected[i] = noise.GetNoise(x[i], y[i], z[i]);
        }

        for (int start = 0; start <= side; start++)
        {
            Array.Fill(actual, float.NaN);
            noise.GetNoise(x.AsSpan(start), y.AsSpan(start), z.AsSpan(start), actual.AsSpan(start + 1));

            Assert.True(actual.AsSpan(0, start + 1).IndexOfAnyExcept(float.NaN) < 0);
            AssertIdentical(expected[start..], actual[(start + 1)..], $"First voxel {start}");
        }
    }

    [Theory]
    [MemberData(nameof(NoiseCases.NoiseAndFractalTypes), MemberType = typeof(NoiseCases))]
    public void Points3D_MatchSinglePointSampling(NoiseType noiseType, FractalType fractalType)
    {
        NoiseGenerator noise = new(24) { NoiseType = noiseType, FractalType = fractalType, Octaves = 3, Frequency = 0.021f };
        Random random = new(7);

        foreach (int length in Lengths)
        {
            float[] x = new float[length], y = new float[length], z = new float[length];

            for (int i = 0; i < length; i++)
            {
                // Irregular spacing, mixed signs and one scaled axis: nothing a grid could express.
                x[i] = (float)((random.NextDouble() - 0.5) * 4096);
                y[i] = (i - 9) * 1.6f;
                z[i] = random.Next(-500000, 500000);
            }

            float[] expected = new float[length];
            for (int i = 0; i < length; i++)
            {
                expected[i] = noise.GetNoise(x[i], y[i], z[i]);
            }

            foreach (NoiseBackend backend in Backends)
            {
                // A sentinel past the batch proves the overlapping tail vector stays inside it.
                float[] actual = new float[length + 3];
                Array.Fill(actual, float.NaN);
                noise.GetNoise(x, y, z, actual, backend);

                AssertIdentical(expected, actual, $"{noiseType}/{fractalType} length {length} via {backend}");
            }
        }
    }

    [Theory]
    [MemberData(nameof(NoiseCases.NoiseAndFractalTypes), MemberType = typeof(NoiseCases))]
    public void Points2D_MatchSinglePointSampling(NoiseType noiseType, FractalType fractalType)
    {
        NoiseGenerator noise = new(90210) { NoiseType = noiseType, FractalType = fractalType, Octaves = 4, Frequency = 0.013f };
        Random random = new(11);

        foreach (int length in Lengths)
        {
            float[] x = new float[length], y = new float[length];

            for (int i = 0; i < length; i++)
            {
                x[i] = (float)((random.NextDouble() - 0.5) * 4096);
                y[i] = random.Next(-500000, 500000) * 0.75f;
            }

            float[] expected = new float[length];
            for (int i = 0; i < length; i++)
            {
                expected[i] = noise.GetNoise(x[i], y[i]);
            }

            foreach (NoiseBackend backend in Backends)
            {
                float[] actual = new float[length + 3];
                Array.Fill(actual, float.NaN);
                noise.GetNoise(x, y, actual, backend);

                AssertIdentical(expected, actual, $"{noiseType}/{fractalType} length {length} via {backend}");
            }
        }
    }

    [Fact]
    public void Points_RejectMismatchedSpans()
    {
        NoiseGenerator noise = new(1);

        Assert.Throws<ArgumentException>(() => noise.GetNoise(new float[4], new float[3], new float[4], new float[4]));
        Assert.Throws<ArgumentException>(() => noise.GetNoise(new float[4], new float[4], new float[5], new float[4]));
        Assert.Throws<ArgumentException>(() => noise.GetNoise(new float[4], new float[4], new float[4], new float[3]));
        Assert.Throws<ArgumentException>(() => noise.GetNoise(new float[4], new float[3], new float[4]));
        Assert.Throws<ArgumentException>(() => noise.GetNoise(new float[4], new float[4], new float[3]));
    }

    private static void AssertIdentical(float[] expected, float[] actual, string because)
    {
        for (int index = 0; index < expected.Length; index++)
        {
            if (BitConverter.SingleToInt32Bits(expected[index]) != BitConverter.SingleToInt32Bits(actual[index]))
            {
                Assert.Fail($"{because}: sample {index} differs. Expected {expected[index]:R}, got {actual[index]:R}.");
            }
        }

        for (int index = expected.Length; index < actual.Length; index++)
        {
            Assert.True(float.IsNaN(actual[index]), $"{because}: wrote past the batch at {index}.");
        }
    }
}
