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
                    sum += gen.GetNoise2D(-2048 + x * 64.0, -2048 + z * 64.0, step) * 120.0;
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

    [Fact]
    public void TryCompileTerrainAndVolumeDirectBufferApisMatchOwnedCompileAndHandleEdgeCases()
    {
        var col = new ProceduralGraph2();
        var cx = col.Input(0);
        var cz = col.Input(1);
        var hills = col.Noise2D(new FastNoiseGenerator2(101)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.02f, Octaves = 3
        }, cx, cz);
        var colGraph = col.Compile(col.Constant(18f) + hills * col.Constant(10f));

        var vox = new ProceduralGraph2();
        var vx = vox.Input(0);
        var vy = vox.Input(1);
        var vz = vox.Input(2);
        var surf = vox.Input(3);
        var cave = vox.Noise3D(new FastNoiseGenerator2(202)
        {
            NoiseType = NoiseType2.Simplex, Frequency = 0.07f
        }, vx, vy, vz);
        var mat = vox.Select(vox.LessThanOrEqual(vy, surf),
            vox.Select(vox.GreaterThan(cave, vox.Constant(0.45f)), vox.Material(0),
                vox.Select(vox.GreaterThan(vy, surf - vox.Constant(2f)), vox.Material(2), vox.Material(1))),
            vox.Material(0));
        var voxGraph = vox.Compile(mat);

        // Pure solid uniform-below-surface terrain graph (no caves) to verify uniform whole-chunk collapse:
        var solidVox = new ProceduralGraph2();
        var svy = solidVox.Input(1);
        var sSurf = solidVox.Input(3);
        var solidVoxGraph = solidVox.Compile(
            solidVox.Select(solidVox.LessThanOrEqual(svy, sSurf), solidVox.Material(7), solidVox.Material(0)));

        // Pure 3D volume graph:
        var vol = new ProceduralGraph2();
        var gx = vol.Input(0);
        var gy = vol.Input(1);
        var gz = vol.Input(2);
        var gHills = vol.Noise2D(new FastNoiseGenerator2(303)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.025f, Octaves = 3
        }, gx, gz);
        var gSurf = vol.Constant(20f) + gHills * vol.Constant(9f);
        var volGraph = vol.Compile(vol.Select(vol.LessThanOrEqual(gy, gSurf), vol.Material(4), vol.Material(0)));

        var byteBuf = new byte[Tree64<ushort>.GetMaximumSize(6)];
        var wordBuf = new uint[Tree64<ushort>.GetMaximumWordCount(6)];

        foreach (int levels in new[] { 0, 1, 2, 4, 5, 6 })
        {
            int side = 1 << levels;
            int stride = Math.Max(1, side / 8);

            // Staged terrain: owned vs TryCompileTerrain (bytes, words, sequential & parallel)
            var ownedTerrain = Voxtree64Compiler.CompileTerrain(colGraph, voxGraph, levels, 32.0, 2.0, -64.0, step: 1f, minLeafLevel: 0);
            Assert.True(new Tree64Span<ushort>(ownedTerrain.Data.Span).IsWellFormed());

            Assert.True(Voxtree64Compiler.TryCompileTerrain(colGraph, voxGraph, levels, 32.0, 2.0, -64.0,
                byteBuf, out int tBytesPar, step: 1f, minLeafLevel: 0, parallel: true));
            Assert.True(Voxtree64Compiler.TryCompileTerrain(colGraph, voxGraph, levels, 32.0, 2.0, -64.0,
                wordBuf, out int tWordsSeq, step: 1f, minLeafLevel: 0, parallel: false));

            var tSpanPar = new Tree64Span<ushort>(byteBuf.AsSpan(0, tBytesPar));
            var tSpanSeq = new Tree64Span<ushort>(wordBuf.AsSpan(0, tWordsSeq));
            Assert.True(tSpanPar.IsWellFormed());
            Assert.True(tSpanSeq.IsWellFormed());

            for (int x = 0; x < side; x += stride)
                for (int y = 0; y < side; y += stride)
                    for (int z = 0; z < side; z += stride)
                    {
                        ushort expected = ownedTerrain.Get(x, y, z);
                        Assert.Equal(expected, tSpanPar.Get(x, y, z));
                        Assert.Equal(expected, tSpanSeq.Get(x, y, z));
                    }

            // Pure 3D volume: owned vs TryCompileVolume (bytes, words, sequential & parallel)
            var ownedVol = Voxtree64Compiler.CompileVolume(volGraph, levels, -48.0, 0.0, 96.0, step: 1f, minLeafLevel: 0);
            Assert.True(new Tree64Span<ushort>(ownedVol.Data.Span).IsWellFormed());

            Assert.True(Voxtree64Compiler.TryCompileVolume(volGraph, levels, -48.0, 0.0, 96.0,
                byteBuf, out int vBytesPar, step: 1f, minLeafLevel: 0, parallel: true));
            Assert.True(Voxtree64Compiler.TryCompileVolume(volGraph, levels, -48.0, 0.0, 96.0,
                wordBuf, out int vWordsSeq, step: 1f, minLeafLevel: 0, parallel: false));

            var vSpanPar = new Tree64Span<ushort>(byteBuf.AsSpan(0, vBytesPar));
            var vSpanSeq = new Tree64Span<ushort>(wordBuf.AsSpan(0, vWordsSeq));
            Assert.True(vSpanPar.IsWellFormed());
            Assert.True(vSpanSeq.IsWellFormed());

            for (int x = 0; x < side; x += stride)
                for (int y = 0; y < side; y += stride)
                    for (int z = 0; z < side; z += stride)
                    {
                        ushort expected = ownedVol.Get(x, y, z);
                        Assert.Equal(expected, vSpanPar.Get(x, y, z));
                        Assert.Equal(expected, vSpanSeq.Get(x, y, z));
                    }
        }

        // Undersized buffers must cleanly return false with 0 written:
        Span<byte> tinyBytes = stackalloc byte[8];
        Span<uint> tinyWords = stackalloc uint[2];
        Assert.False(Voxtree64Compiler.TryCompileTerrain(colGraph, voxGraph, 5, 32.0, 2.0, -64.0, tinyBytes, out int failB));
        Assert.Equal(0, failB);
        Assert.False(Voxtree64Compiler.TryCompileTerrain(colGraph, voxGraph, 5, 32.0, 2.0, -64.0, tinyWords, out int failW));
        Assert.Equal(0, failW);
        Assert.False(Voxtree64Compiler.TryCompileVolume(volGraph, 5, -48.0, 0.0, 96.0, tinyBytes, out failB));
        Assert.Equal(0, failB);
        Assert.False(Voxtree64Compiler.TryCompileVolume(volGraph, 5, -48.0, 0.0, 96.0, tinyWords, out failW));
        Assert.Equal(0, failW);

        // O(1) whole-chunk early-exit: empty sky (16 B) and uniform deep solid (20 B) on both terrain and volume:
        Assert.True(Voxtree64Compiler.TryCompileTerrain(colGraph, solidVoxGraph, 6, 0.0, 300.0, 0.0, byteBuf, out int skyLen));
        Assert.Equal(16, skyLen);
        Assert.Equal(Tree64StorageKind.Empty, new Tree64Span<ushort>(byteBuf.AsSpan(0, skyLen)).StorageKind);

        Assert.True(Voxtree64Compiler.TryCompileTerrain(colGraph, solidVoxGraph, 6, 0.0, -300.0, 0.0, byteBuf, out int solidLen));
        Assert.Equal(20, solidLen);
        var solidSpan = new Tree64Span<ushort>(byteBuf.AsSpan(0, solidLen));
        Assert.Equal(Tree64StorageKind.Uniform, solidSpan.StorageKind);
        Assert.Equal((ushort)7, solidSpan.Get(31, 31, 31));

        Assert.True(Voxtree64Compiler.TryCompileVolume(volGraph, 6, 0.0, 300.0, 0.0, byteBuf, out int volSkyLen));
        Assert.Equal(16, volSkyLen);
        Assert.Equal(Tree64StorageKind.Empty, new Tree64Span<ushort>(byteBuf.AsSpan(0, volSkyLen)).StorageKind);

        Assert.True(Voxtree64Compiler.TryCompileVolume(volGraph, 6, 0.0, -300.0, 0.0, byteBuf, out int volSolidLen));
        Assert.Equal(20, volSolidLen);
        var volSolidSpan = new Tree64Span<ushort>(byteBuf.AsSpan(0, volSolidLen));
        Assert.Equal(Tree64StorageKind.Uniform, volSolidSpan.StorageKind);
        Assert.Equal((ushort)4, volSolidSpan.Get(12, 34, 56));
    }

    [Fact]
    public void GetNoiseOverloadsBind3DUnambiguouslyForIntFloatAndDoubleCoordinates()
    {
        var gen = new FastNoiseGenerator2(1337)
        {
            NoiseType = NoiseType2.Simplex,
            FractalType = FractalType2.FBm,
            Frequency = 0.05f,
            Octaves = 3,
            Lod = LodPolicy2.Disabled
        };

        int ix = 17, iy = -23, iz = 41;
        float fx = ix, fy = iy, fz = iz;
        double dx = ix, dy = iy, dz = iz;

        float expected2D = gen.GetNoise2D(dx, dy);
        float expected3D = gen.GetNoise3D(dx, dy, dz);
        Assert.NotEqual(expected2D, expected3D);

        // 2-argument calls always bind to 2D:
        Assert.Equal(expected2D, gen.GetNoise(ix, iy));
        Assert.Equal(expected2D, gen.GetNoise(fx, fy));
        Assert.Equal(expected2D, gen.GetNoise(dx, dy));

        // 3-argument calls with int, float, mixed, or double always bind to 3D (never 2D with z as step!):
        Assert.Equal(expected3D, gen.GetNoise(ix, iy, iz));
        Assert.Equal(expected3D, gen.GetNoise(fx, fy, fz));
        Assert.Equal(expected3D, gen.GetNoise(dx, dy, iz));
        Assert.Equal(expected3D, gen.GetNoise(dx, dy, fz));
        Assert.Equal(expected3D, gen.GetNoise(dx, dy, dz));
        Assert.Equal(expected3D, gen.GetNoise(ix, iy, iz, 0f));

        // Explicit 2D LOD step still works via GetNoise2D:
        var lodGen = new FastNoiseGenerator2(1337)
        {
            NoiseType = NoiseType2.Gradient,
            FractalType = FractalType2.FBm,
            Frequency = 0.02f,
            Octaves = 6,
            Lod = LodPolicy2.Automatic
        };
        Assert.NotEqual(lodGen.GetNoise2D(dx, dy, step: 1f), lodGen.GetNoise2D(dx, dy, step: 64f));

        // Same overload safety on NoiseStack2 and CompiledNoiseStack2:
        var stack = new NoiseStack2 { Lod = LodPolicy2.Disabled }.Add(gen);
        var compiled = stack.Compile();

        float stack2D = stack.GetNoise2D(dx, dy);
        float stack3D = stack.GetNoise3D(dx, dy, dz);
        Assert.NotEqual(stack2D, stack3D);

        Assert.Equal(stack2D, stack.GetNoise(ix, iy));
        Assert.Equal(stack2D, stack.GetNoise(fx, fy));
        Assert.Equal(stack3D, stack.GetNoise(ix, iy, iz));
        Assert.Equal(stack3D, stack.GetNoise(fx, fy, fz));
        Assert.Equal(stack3D, stack.GetNoise(dx, dy, iz));
        Assert.Equal(stack3D, stack.GetNoise(dx, dy, fz));
        Assert.Equal(stack3D, stack.GetNoise(dx, dy, dz));
        Assert.Equal(stack3D, stack.GetNoise(ix, iy, iz, 0f));

        Assert.Equal(stack2D, compiled.GetNoise(ix, iy));
        Assert.Equal(stack2D, compiled.GetNoise(fx, fy));
        Assert.Equal(stack2D, compiled.GetNoise2D(dx, dy));
        Assert.Equal(stack3D, compiled.GetNoise(ix, iy, iz));
        Assert.Equal(stack3D, compiled.GetNoise(fx, fy, fz));
        Assert.Equal(stack3D, compiled.GetNoise(dx, dy, iz));
        Assert.Equal(stack3D, compiled.GetNoise(dx, dy, fz));
        Assert.Equal(stack3D, compiled.GetNoise(dx, dy, dz));
        Assert.Equal(stack3D, compiled.GetNoise(ix, iy, iz, 0f));
        Assert.Equal(stack3D, compiled.GetNoise3D(dx, dy, dz));
    }

    [Fact]
    public void Simplex3IsC2ContinuousAcrossTetrahedronFacesAndMatchesPointVsRunAnchoring()
    {
        // 1. Direct C^0/C^1 continuity across exact tetrahedron faces (x0==y0, y0==z0, x0==z0)
        // including the exact altitude foot (u=0.5, v=0 => d^2=0.5) where 0.6f jumped by up to 0.0056:
        const double eps = 1e-5;
        double[] faceTestsX = [0.5, 0.25, 0.75, 0.5, 0.0];
        double[] faceTestsY = [0.5, 0.25, 0.75, 0.0, 0.5];
        double[] faceTestsZ = [0.0, 0.5, 0.25, 0.5, 0.5];

        for (int seed = 1; seed <= 32; seed++)
        {
            var gen = new FastNoiseGenerator2(seed)
            {
                NoiseType = NoiseType2.Simplex,
                FractalType = FractalType2.None,
                Frequency = 1.0f,
                Lod = LodPolicy2.Disabled
            };

            for (int p = 0; p < faceTestsX.Length; p++)
            {
                // Unskew skewed coordinates (xi, yi, zi) into world coordinates (x, y, z) = (xi, yi, zi) - (xi+yi+zi)/6:
                double xi = faceTestsX[p], yi = faceTestsY[p], zi = faceTestsZ[p];
                double t = (xi + yi + zi) / 6.0;
                double wx = xi - t, wy = yi - t, wz = zi - t;

                // Perturb across all three internal face normals (1,-1,0), (0,1,-1), (1,0,-1):
                var sp = gen.GetNoiseWithDerivatives(wx + eps, wy - eps, wz);
                var sm = gen.GetNoiseWithDerivatives(wx - eps, wy + eps, wz);
                Assert.True(MathF.Abs(sp.Value - sm.Value) < 3e-4f,
                    $"Seed {seed} face pt {p}: value jump {MathF.Abs(sp.Value - sm.Value)} across x0==y0");
                Assert.True(MathF.Abs(sp.Dx - sm.Dx) < 5e-3f && MathF.Abs(sp.Dy - sm.Dy) < 5e-3f && MathF.Abs(sp.Dz - sm.Dz) < 5e-3f,
                    $"Seed {seed} face pt {p}: derivative jump ({sp.Dx - sm.Dx}, {sp.Dy - sm.Dy}, {sp.Dz - sm.Dz})");

                var sp2 = gen.GetNoiseWithDerivatives(wx + eps, wy, wz - eps);
                var sm2 = gen.GetNoiseWithDerivatives(wx - eps, wy, wz + eps);
                Assert.True(MathF.Abs(sp2.Value - sm2.Value) < 3e-4f,
                    $"Seed {seed} face pt {p}: value jump {MathF.Abs(sp2.Value - sm2.Value)} across x0==z0");

                // Also verify EvaluateBoxBounds3D centered directly on the tetrahedron face never underestimates:
                FloatInterval box = gen.EvaluateBoxBounds3D(wx, wy, wz, boxSide: 0.05f, evalStep: 0f);
                Assert.True(sp.Value >= box.Min && sp.Value <= box.Max);
                Assert.True(sm.Value >= box.Min && sm.Value <= box.Max);
                Assert.True(sp2.Value >= box.Min && sp2.Value <= box.Max);
                Assert.True(sm2.Value >= box.Min && sm2.Value <= box.Max);
            }
        }

        // 2. Exact Forcecraft voxel parity regression: (54, -499925, 4) with freq=0.02 where (wx - wz) * 0.02 == 1.0
        // lands directly on the x0 == z0 tetrahedron face; point-anchored GetNoise and run-anchored FillPoints3D / Fill must agree tightly.
        const int targetX = 54, targetY = -499_925, targetZ = 4;
        double[] runX = new double[64], runY = new double[64], runZ = new double[64];
        for (int i = 0; i < 64; i++)
        {
            runX[i] = targetX - 20 + i;
            runY[i] = targetY - 12 + (i % 24);
            runZ[i] = targetZ - 16 + (i % 32);
        }
        runX[20] = targetX;
        runY[20] = targetY;
        runZ[20] = targetZ;

        var batchOut = new float[64];
        var region = new WorldRegion3D(targetX - 4, targetY - 4, targetZ - 4, 9, 9, 9, Step: 1f);
        var gridOut = new float[region.SampleCount];
        int gridIdx = 4 + 9 * (4 + 9 * 4);

        for (int seed = 1; seed <= 128; seed++)
        {
            var gen = new FastNoiseGenerator2(seed)
            {
                NoiseType = NoiseType2.Simplex,
                FractalType = FractalType2.FBm,
                Octaves = 3,
                Frequency = 0.02f,
                Lod = LodPolicy2.Disabled
            };
            var g = new ProceduralGraph2();
            var compiled = g.Compile(g.Noise3D(gen, g.Input(0), g.Input(1), g.Input(2), step: 0f));

            float pointVal = gen.GetNoise(targetX, targetY, targetZ);
            compiled.FillPoints3D(runX, runY, runZ, batchOut, backend: NoiseBackend2.Simd);
            gen.Fill(gridOut, region, NoiseBackend2.Simd);

            Assert.True(MathF.Abs(pointVal - batchOut[20]) < 2e-5f,
                $"Seed {seed}: point={pointVal} vs FillPoints3D={batchOut[20]} (diff={MathF.Abs(pointVal - batchOut[20])})");
            Assert.True(MathF.Abs(pointVal - gridOut[gridIdx]) < 2e-5f,
                $"Seed {seed}: point={pointVal} vs Fill={gridOut[gridIdx]} (diff={MathF.Abs(pointVal - gridOut[gridIdx])})");
        }
    }
}
