using System;
using System.Numerics;
using Tedd.FastNoise2.Procedural;
using Tedd.FastNoise2.Voxtree;
using Tedd.Voxtree;

namespace Tedd.FastNoise2.Tests;

public sealed class FastNoise2CoreAndTreeTests
{
    [Theory]
    [InlineData(NoiseType2.Gradient, FractalType2.None, OctaveRotationMode.None)]
    [InlineData(NoiseType2.Gradient, FractalType2.FBm, OctaveRotationMode.RotateOctaves)]
    [InlineData(NoiseType2.Gradient, FractalType2.Ridged, OctaveRotationMode.RotateOctaves)]
    [InlineData(NoiseType2.Simplex, FractalType2.FBm, OctaveRotationMode.RotateOctaves)]
    [InlineData(NoiseType2.Value, FractalType2.Billow, OctaveRotationMode.None)]
    [InlineData(NoiseType2.Cellular, FractalType2.FBm, OctaveRotationMode.RotateOctaves)]
    public void ScalarSimdAndParallelFillsAgreeEvenAtPlanetaryCoordinates(
        NoiseType2 noiseType, FractalType2 fractalType, OctaveRotationMode rot)
    {
        var gen = new FastNoiseGenerator2(1337)
        {
            NoiseType = noiseType,
            FractalType = fractalType,
            OctaveRotation = rot,
            Frequency = 0.023f,
            Octaves = 4,
            ParallelThreshold = 64
        };

        // Planetary world origin (5 million blocks from origin)
        var region3 = new WorldRegion3D(5_123_456.25, -204_812.5, 8_765_432.75, 19, 12, 9, Step: 0.75f);
        var scalar = new float[region3.SampleCount];
        var simd = new float[region3.SampleCount];
        var parallel = new float[region3.SampleCount];

        gen.Fill(scalar, region3, NoiseBackend2.Scalar);
        gen.Fill(simd, region3, NoiseBackend2.Simd);
        gen.Fill(parallel, region3, NoiseBackend2.Parallel);

        for (int i = 0; i < scalar.Length; i++)
        {
            Assert.Equal(scalar[i], simd[i], 1e-5f);
            Assert.Equal(scalar[i], parallel[i], 1e-5f);
        }

        // Verify single-point GetNoise matches Fill
        float pt = gen.GetNoise(
            region3.OriginX + 5 * region3.Step,
            region3.OriginY + 3 * region3.Step,
            region3.OriginZ + 2 * region3.Step,
            region3.Step);
        int idx = 5 + region3.Width * (3 + region3.Height * 2);
        Assert.Equal(scalar[idx], pt, 1e-5f);

        // Also verify 2D Scalar / SIMD / Parallel fill agreement
        var region2 = new WorldRegion2D(5_123_456.25, 8_765_432.75, 29, 17, Step: 0.75f);
        var s2 = new float[region2.SampleCount];
        var v2 = new float[region2.SampleCount];
        var p2 = new float[region2.SampleCount];
        gen.Fill(s2, region2, NoiseBackend2.Scalar);
        gen.Fill(v2, region2, NoiseBackend2.Simd);
        gen.Fill(p2, region2, NoiseBackend2.Parallel);
        for (int i = 0; i < s2.Length; i++)
        {
            Assert.Equal(s2[i], v2[i], 1e-5f);
            Assert.Equal(s2[i], p2[i], 1e-5f);
        }
    }

    [Theory]
    [InlineData(NoiseType2.Gradient, FractalType2.FBm)]
    [InlineData(NoiseType2.Gradient, FractalType2.Ridged)]
    [InlineData(NoiseType2.Simplex, FractalType2.FBm)]
    [InlineData(NoiseType2.Value, FractalType2.FBm)]
    [InlineData(NoiseType2.Cellular, FractalType2.None)]
    public void AnalyticalDerivativesMatchCentralFiniteDifferences(NoiseType2 noiseType, FractalType2 fractalType)
    {
        var gen = new FastNoiseGenerator2(4242)
        {
            NoiseType = noiseType,
            FractalType = fractalType,
            OctaveRotation = OctaveRotationMode.RotateOctaves,
            Frequency = 0.05f,
            Octaves = 3,
            Lod = LodPolicy2.Disabled
        };

        const double h = 1e-3;
        var rng = new Random(77);
        int checkedPoints = 0;

        for (int i = 0; i < 80; i++)
        {
            double x = rng.NextDouble() * 200.0 - 100.0;
            double y = rng.NextDouble() * 200.0 - 100.0;
            double z = rng.NextDouble() * 200.0 - 100.0;

            var s = gen.GetNoiseWithDerivatives(x, y, z);
            // Skip right on a Ridged |n| == 0 crease or Cellular Voronoi equidistant seam
            float fxp = gen.GetNoise(x + h, y, z);
            float fxm = gen.GetNoise(x - h, y, z);
            float fyp = gen.GetNoise(x, y + h, z);
            float fym = gen.GetNoise(x, y - h, z);
            float fzp = gen.GetNoise(x, y, z + h);
            float fzm = gen.GetNoise(x, y, z - h);

            // Second difference filter for non-differentiable ridge/voronoi kinks
            if (MathF.Abs(fxp - 2f * s.Value + fxm) > 1e-3f ||
                MathF.Abs(fyp - 2f * s.Value + fym) > 1e-3f ||
                MathF.Abs(fzp - 2f * s.Value + fzm) > 1e-3f)
                continue;

            float ndx = (float)((fxp - fxm) / (2.0 * h));
            float ndy = (float)((fyp - fym) / (2.0 * h));
            float ndz = (float)((fzp - fzm) / (2.0 * h));

            Assert.Equal(ndx, s.Dx, 1.5e-2f);
            Assert.Equal(ndy, s.Dy, 1.5e-2f);
            Assert.Equal(ndz, s.Dz, 1.5e-2f);
            checkedPoints++;
        }

        Assert.True(checkedPoints >= 40);
    }

    [Theory]
    [InlineData(NoiseType2.Gradient, FractalType2.FBm)]
    [InlineData(NoiseType2.Gradient, FractalType2.Ridged)]
    [InlineData(NoiseType2.Simplex, FractalType2.Billow)]
    [InlineData(NoiseType2.Value, FractalType2.FBm)]
    [InlineData(NoiseType2.Cellular, FractalType2.FBm)]
    public void BoxIntervalBoundsNeverUnderestimateTrueMinOrMax(NoiseType2 noiseType, FractalType2 fractalType)
    {
        var gen = new FastNoiseGenerator2(9001)
        {
            NoiseType = noiseType,
            FractalType = fractalType,
            OctaveRotation = OctaveRotationMode.RotateOctaves,
            Frequency = 0.03f,
            Octaves = 4
        };

        var rng = new Random(999);
        foreach (float boxSide in new[] { 1f, 3f, 8f, 32f })
        {
            for (int trial = 0; trial < 40; trial++)
            {
                double cx = rng.NextDouble() * 1000.0 - 500.0;
                double cy = rng.NextDouble() * 1000.0 - 500.0;
                double cz = rng.NextDouble() * 1000.0 - 500.0;

                FloatInterval bounds = gen.EvaluateBoxBounds3D(cx, cy, cz, boxSide, evalStep: 1f);

                for (int sx = 0; sx < 4; sx++)
                    for (int sy = 0; sy < 4; sy++)
                        for (int sz = 0; sz < 4; sz++)
                        {
                            double px = cx + (sx / 3.0 - 0.5) * boxSide;
                            double py = cy + (sy / 3.0 - 0.5) * boxSide;
                            double pz = cz + (sz / 3.0 - 0.5) * boxSide;
                            float v = gen.GetNoise(px, py, pz, step: 1f);
                            Assert.True(v >= bounds.Min && v <= bounds.Max,
                                $"{noiseType}/{fractalType} side={boxSide}: sample {v} outside [{bounds.Min}, {bounds.Max}]");
                        }
            }
        }
    }

    [Fact]
    public void ZeroMeanRidgedFractalPreservesMeanElevationAcrossAllTreeLods()
    {
        var gen = new FastNoiseGenerator2(2026)
        {
            NoiseType = NoiseType2.Gradient,
            FractalType = FractalType2.Ridged,
            Frequency = 0.004f,
            Octaves = 6,
            Lod = LodPolicy2.Automatic
        };

        double MeanAtStep(float step)
        {
            var region = new WorldRegion2D(-2048, -2048, 64, 64, Step: 64f);
            double sum = 0;
            for (int z = 0; z < 64; z++)
                for (int x = 0; x < 64; x++)
                    sum += gen.GetNoise(-2048 + x * 64.0, -2048 + z * 64.0, step) * 120.0;
            return sum / (64 * 64);
        }

        double fineMean = MeanAtStep(1f);   // All 6 octaves active
        double midMean = MeanAtStep(16f);   // 3 octaves active
        double coarseMean = MeanAtStep(64f);// 1 octave active

        // Within ~2.5 blocks out of 120-block mountain relief (vs ~35-block drop without zero-mean bias removal!)
        Assert.True(Math.Abs(fineMean - midMean) < 4.0, $"fine={fineMean:F2}, mid={midMean:F2}");
        Assert.True(Math.Abs(fineMean - coarseMean) < 5.0, $"fine={fineMean:F2}, coarse={coarseMean:F2}");
    }

    [Fact]
    public void TopDownVoxtree64CompilerMatchesBruteForcePointGraph100PercentOnStagedTerrainAnd3DCaves()
    {
        // Build a rich staged terrain + 3D overhang + 3D tunnel cave recipe:
        var col = new ProceduralGraph2();
        var cx = col.Input(0);
        var cz = col.Input(1);
        var continents = col.Noise2D(new FastNoiseGenerator2(100)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.012f, Octaves = 4
        }, cx, cz);
        var ridges = col.Noise2D(new FastNoiseGenerator2(200)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.Ridged, Frequency = 0.025f, Octaves = 3
        }, cx, cz);
        var moisture = col.Noise2D(new FastNoiseGenerator2(300)
        {
            NoiseType = NoiseType2.Value, FractalType = FractalType2.FBm, Frequency = 0.02f, Octaves = 2
        }, cx, cz);
        var surfaceHeight = col.Constant(26f) + continents * col.Constant(12f) + ridges * col.Constant(8f);
        var colGraph = col.Compile(surfaceHeight, moisture);

        var vox = new ProceduralGraph2();
        var vx = vox.Input(0);
        var vy = vox.Input(1);
        var vz = vox.Input(2);
        var surf = vox.Input(3);
        var wet = vox.Input(4);

        var overhang = vox.Noise3D(new FastNoiseGenerator2(400)
        {
            NoiseType = NoiseType2.Simplex, FractalType = FractalType2.FBm, Frequency = 0.05f, Octaves = 2
        }, vx, vy, vz) * vox.Constant(4f);

        var caveA = vox.Noise3D(new FastNoiseGenerator2(500)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.None, Frequency = 0.06f
        }, vx, vy, vz);
        var caveB = vox.Noise3D(new FastNoiseGenerator2(501)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.None, Frequency = 0.06f
        }, vx, vy, vz);
        var isCarved = vox.And(
            vox.LessThan(vy, surf - vox.Constant(5f)),
            vox.LessThan(caveA * caveA + caveB * caveB, vox.Constant(0.035f)));

        var effectiveSurf = surf + overhang;
        var topMat = vox.Select(vox.LessThan(wet, vox.Constant(0f)), vox.Material(3), vox.Material(2)); // Sand or Grass
        var solidMat = vox.Select(vox.GreaterThan(vy, effectiveSurf - vox.Constant(3f)), topMat, vox.Material(1)); // Stone
        var finalMat = vox.Select(vox.LessThanOrEqual(vy, effectiveSurf),
            vox.Select(isCarved, vox.Material(0), solidMat),
            vox.Select(vox.LessThanOrEqual(vy, vox.Constant(20f)), vox.Material(5), vox.Material(0))); // Water below Y=20, else Air
        var voxGraph = vox.Compile(finalMat);

        // Compile 32^3 chunk at non-zero world origin:
        double ox = 128.0, oy = 4.0, oz = -256.0;
        Tree64<ushort> tree = Voxtree64Compiler.CompileTerrain(colGraph, voxGraph, levels: 5, ox, oy, oz, step: 1f, minLeafLevel: 0);
        Assert.True(tree.AsSpan().IsWellFormed());
        // Should be significantly smaller than raw dense 32^3 * 2B = 65,536 bytes!
        Assert.True(tree.EncodedLength < 40_000, $"Expected sparse compression, got {tree.EncodedLength} bytes");

        // Verify EVERY SINGLE VOXEL against direct scalar evaluation!
        Span<double> colIn = stackalloc double[2];
        Span<float> colOut = stackalloc float[2];
        Span<double> voxIn = stackalloc double[5];
        Span<float> voxOut = stackalloc float[1];

        for (int x = 0; x < 32; x++)
        {
            for (int z = 0; z < 32; z++)
            {
                colIn[0] = ox + x;
                colIn[1] = oz + z;
                colGraph.Evaluate(colIn, colOut);

                for (int y = 0; y < 32; y++)
                {
                    voxIn[0] = ox + x;
                    voxIn[1] = oy + y;
                    voxIn[2] = oz + z;
                    voxIn[3] = colOut[0];
                    voxIn[4] = colOut[1];
                    voxGraph.Evaluate(voxIn, voxOut);
                    ushort expected = (ushort)Math.Clamp((int)(voxOut[0] + 0.5f), 0, 65535);
                    ushort actual = tree.Get(x, y, z);
                    Assert.Equal(expected, actual);
                }
            }
        }

        // Verify coarse LOD (minLeafLevel = 2 -> 4^3 bricks) builds cleanly into the exact same Tree64 format and raycasts!
        Tree64<ushort> coarseTree = Voxtree64Compiler.CompileTerrain(colGraph, voxGraph, levels: 5, ox, oy, oz, step: 1f, minLeafLevel: 2);
        Assert.True(coarseTree.AsSpan().IsWellFormed());
        Assert.True(coarseTree.EncodedLength < tree.EncodedLength / 4);
        Assert.True(coarseTree.Raycast(new Vector3(16f, 31.5f, 16f), new Vector3(0f, -1f, 0f), 64f, out var hit));
        Assert.True(hit.LodLevel >= 2);
        Assert.NotEqual((ushort)0, hit.Value);

        // Verify 64^3 (even-depth 64-way parallel root stitching) and empty sky-chunk collapse (16 bytes):
        Tree64<ushort> tree64 = Voxtree64Compiler.CompileTerrain(colGraph, voxGraph, levels: 6, ox, oy, oz, step: 1f, minLeafLevel: 0);
        Assert.True(tree64.AsSpan().IsWellFormed());
        for (int x = 0; x < 32; x += 3)
            for (int y = 0; y < 32; y += 3)
                for (int z = 0; z < 32; z += 3)
                    Assert.Equal(tree.Get(x, y, z), tree64.Get(x, y, z));

        Tree64<ushort> skyTree = Voxtree64Compiler.CompileTerrain(colGraph, voxGraph, levels: 6, ox, 250.0, oz, step: 1f, minLeafLevel: 0);
        Assert.Equal(Tree64StorageKind.Empty, skyTree.AsSpan().StorageKind);
        Assert.Equal(16, skyTree.EncodedLength);
    }
}
