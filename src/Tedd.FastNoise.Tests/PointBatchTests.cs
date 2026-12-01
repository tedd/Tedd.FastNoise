using System;

namespace Tedd.FastNoise.Tests;

/// <summary>
/// A point batch must return, for every point, the bits single-point sampling returns.
/// </summary>
/// <remarks>
/// The batch exists so that callers with irregular coordinates can leave the scalar path without
/// changing a single terrain decision. That only holds if the wide kernels, the overlapping tail
/// vector and the short-batch scalar loop all agree with <c>GetNoise</c> exactly, for every noise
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
