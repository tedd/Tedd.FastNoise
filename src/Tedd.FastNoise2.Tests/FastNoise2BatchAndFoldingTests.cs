using System;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using Tedd.FastNoise2.Procedural;

namespace Tedd.FastNoise2.Tests;

public sealed class FastNoise2BatchAndFoldingTests
{
    [Fact]
    public void OptimizerFoldsAffineMatricesLayerAmplitudesCseAndFmaAtCompileTime()
    {
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var z = g.Input(2);

        var genA = new FastNoiseGenerator2(101)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.015f, Octaves = 3, Lod = LodPolicy2.Disabled
        };
        var genB = new FastNoiseGenerator2(202)
        {
            NoiseType = NoiseType2.Simplex, FractalType = FractalType2.Ridged, Frequency = 0.02f, Octaves = 3, Lod = LodPolicy2.Disabled
        };
        var genC = new FastNoiseGenerator2(303)
        {
            NoiseType = NoiseType2.Value, FractalType = FractalType2.FBm, Frequency = 0.03f, Octaves = 2, Lod = LodPolicy2.Disabled
        };

        // Chained 3D affine transforms (Scale -> RotateY -> Translate -> Matrix4x4) should fold into ONE octave matrix!
        var (sx, sy, sz) = g.Scale3D(x, y, z, 0.5f, 2.0f, 0.5f);
        var (rx, ry, rz) = g.RotateY(sx, sy, sz, 0.7f);
        var (tx, ty, tz) = g.Translate3D(rx, ry, rz, 12.5f, -4.25f, 33.0f);
        var n3 = g.Noise3D(genA, tx, ty, tz);

        // Two algebraically equivalent 2D affine transforms must CSE into ONE Noise2D node!
        var n2a = g.Noise2D(genC, (x + g.Constant(2f)) * g.Constant(3f), z * g.Constant(2f) - g.Constant(4f));
        var n2b = g.Noise2D(genC, x * g.Constant(3f) + g.Constant(6f), (z - g.Constant(2f)) * g.Constant(2f));

        // Constant Lerp weights (0.7 / 0.3) and chained scalar gains fold into octave amplitudes!
        var blended = g.Lerp(n3, g.Noise3D(genB, x, y, z), g.Constant(0.3f));
        var scaledChain = (blended * g.Constant(4f) / g.Constant(2f)) + g.Constant(5f) + g.Constant(7f);
        // Non-noise multiply+add fuses into GraphOp2.MultiplyAdd (FMA):
        var fmaOut = n2a * n2b + scaledChain;

        var compiled = g.Compile(fmaOut);

        // 1. Verify all noise nodes are affine-folded with zero leftover coordinate nodes:
        var noiseNodes = compiled.Nodes.Where(n => n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D).ToArray();
        Assert.Equal(3, noiseNodes.Length); // n2a & n2b deduplicated into ONE Noise2D!
        Assert.All(noiseNodes, n =>
        {
            Assert.True(n.Noise!.Value.AffineTransform.HasValue);
            Assert.Equal(-1, n.A);
            Assert.Equal(-1, n.B);
            Assert.Equal(-1, n.C);
        });

        // 2. Verify layer weights (0.7*2 = 1.4 and 0.3*2 = 0.6) folded directly into Noise3D amplitudes:
        var noise3Nodes = noiseNodes.Where(n => n.Op == GraphOp2.Noise3D).ToArray();
        Assert.Contains(noise3Nodes, n => MathF.Abs(n.Noise!.Value.AmplitudeScale - 1.4f) < 1e-5f);
        Assert.Contains(noise3Nodes, n => MathF.Abs(n.Noise!.Value.AmplitudeScale - 0.6f) < 1e-5f);

        // 3. Verify MultiplyAdd (FMA) fusion occurred:
        Assert.Contains(compiled.Nodes, n => n.Op == GraphOp2.MultiplyAdd);

        // 4. Verify numerical parity against manual double-precision transform at planetary coordinates!
        double ox = 5_123_456.25, oy = -102_400.5, oz = 7_654_321.75;
        var region = new WorldRegion3D(ox, oy, oz, 11, 5, 7, Step: 1.25f);
        var buf = new float[region.SampleCount];
        compiled.Fill(buf, region, NoiseBackend2.Simd);

        (float sinY, float cosY) = MathF.SinCos(0.7f);
        for (int zi = 0; zi < region.Depth; zi++)
        for (int yi = 0; yi < region.Height; yi++)
        for (int xi = 0; xi < region.Width; xi++)
        {
            double wx = ox + xi * region.Step;
            double wy = oy + yi * region.Step;
            double wz = oz + zi * region.Step;

            // Exact manual affine transform matching Scale3D -> RotateY -> Translate3D:
            double sxd = wx * 0.5, syd = wy * 2.0, szd = wz * 0.5;
            double rxd = sxd * cosY + szd * sinY + 12.5;
            double ryd = syd - 4.25;
            double rzd = -sxd * sinY + szd * cosY + 33.0;

            float expN3 = genA.GetNoise(rxd, ryd, rzd);
            float expNB = genB.GetNoise(wx, wy, wz);
            float expN2 = genC.GetNoise(wx * 3.0 + 6.0, wz * 2.0 - 4.0);
            float exp = expN2 * expN2 + ((expN3 * 0.7f + expNB * 0.3f) * 2f + 12f);

            int idx = xi + region.Width * (yi + region.Height * zi);
            Assert.Equal(exp, buf[idx], 2e-4f);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void CompiledGraph2GridFillsMatchSinglePointAcrossPlanarInterleavedAndBackends(int outputCount)
    {
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var z = g.Input(2);

        // Mix of 2D (X,Z) layers (triggers automatic 2D-in-3D hoisting!), 3D layers, Select guards, and transforms:
        var (rx, rz) = g.Rotate2D(x, z, 0.4f);
        var hills = g.Noise2D(new FastNoiseGenerator2(11) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.02f, Octaves = 3 }, rx, rz);
        var moisture = g.Noise2D(new FastNoiseGenerator2(22) { NoiseType = NoiseType2.Value, FractalType = FractalType2.Billow, Frequency = 0.025f, Octaves = 2 }, x, z);
        var caves = g.Noise3D(new FastNoiseGenerator2(33) { NoiseType = NoiseType2.Simplex, FractalType = FractalType2.Ridged, Frequency = 0.04f, Octaves = 2 }, x, y * g.Constant(1.5f), z);
        var cells = g.Noise3D(new FastNoiseGenerator2(44) { NoiseType = NoiseType2.Cellular, FractalType = FractalType2.None, Frequency = 0.05f }, x, y, z);

        var surface = g.Constant(24f) + hills * g.Constant(12f);
        var density = surface - y + caves * g.Constant(4f);
        var biome = g.Select(g.GreaterThan(moisture, g.Constant(0f)), g.Constant(2f), g.Constant(1f));
        var guarded = g.Select(g.LessThan(y, surface), cells * g.Constant(3f) + density, g.Constant(-10f));

        GraphValue2[] allOuts = [density, moisture, biome, guarded];
        var compiled = g.Compile(allOuts.AsSpan(0, outputCount));

        Assert.True(compiled.UsesColumnHoisting);

        // Non-multiple-of-8 width (19) exercises BOTH AVX2 8-lane loop and scalar tail!
        var region = new WorldRegion3D(4_000_128.5, -12.0, -3_000_256.25, Width: 19, Height: 9, Depth: 7, Step: 1.5f);
        int samples = region.SampleCount;

        var planarScalar = new float[samples * outputCount];
        var planarSimd = new float[samples * outputCount];
        var planarParallel = new float[samples * outputCount];
        var interleavedSimd = new float[samples * outputCount];
        var interleavedParallel = new float[samples * outputCount];

        compiled.Fill(planarScalar, region, GraphDataLayout2.Planar, NoiseBackend2.Scalar);
        compiled.Fill(planarSimd, region, GraphDataLayout2.Planar, NoiseBackend2.Simd);
        compiled.Fill(planarParallel, region, GraphDataLayout2.Planar, NoiseBackend2.Parallel);
        compiled.FillInterleaved(interleavedSimd, region, NoiseBackend2.Simd);
        compiled.FillInterleaved(interleavedParallel, region, NoiseBackend2.Parallel);

        // Also test separate-buffer FillPlanar(Memory<float>[]):
        var separateBufs = Enumerable.Range(0, outputCount).Select(_ => new float[samples]).ToArray();
        var separateMems = separateBufs.Select(b => b.AsMemory()).ToArray();
        compiled.FillPlanar(separateMems, region, NoiseBackend2.Simd);

        Span<double> ptIn = stackalloc double[3];
        Span<float> ptOut = stackalloc float[outputCount];

        for (int zi = 0; zi < region.Depth; zi++)
        for (int yi = 0; yi < region.Height; yi++)
        for (int xi = 0; xi < region.Width; xi++)
        {
            int idx = xi + region.Width * (yi + region.Height * zi);
            ptIn[0] = region.OriginX + xi * region.Step;
            ptIn[1] = region.OriginY + yi * region.Step;
            ptIn[2] = region.OriginZ + zi * region.Step;
            compiled.Evaluate(ptIn, ptOut);

            for (int c = 0; c < outputCount; c++)
            {
                int pIdx = c * samples + idx;
                int iIdx = idx * outputCount + c;
                Assert.Equal(ptOut[c], planarScalar[pIdx], 1e-4f);
                Assert.Equal(ptOut[c], planarSimd[pIdx], 1e-4f);
                Assert.Equal(ptOut[c], planarParallel[pIdx], 1e-4f);
                Assert.Equal(ptOut[c], separateBufs[c][idx], 1e-4f);
                Assert.Equal(ptOut[c], interleavedSimd[iIdx], 1e-4f);
                Assert.Equal(ptOut[c], interleavedParallel[iIdx], 1e-4f);
            }
        }
    }

    [Fact]
    public void CompiledGraph2Grid2DAndMultiChunkBatchesMatchSinglePoint()
    {
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var (tx, ty) = g.Transform2D(x, y, 0.8f, -0.6f, 15f, 0.6f, 0.8f, -9f);
        var a = g.Noise2D(new FastNoiseGenerator2(77) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.03f, Octaves = 3 }, tx, ty);
        var b = g.Noise2D(new FastNoiseGenerator2(88) { NoiseType = NoiseType2.Simplex, FractalType = FractalType2.Ridged, Frequency = 0.05f, Octaves = 2 }, x, y);
        var compiled = g.Compile(a + b * g.Constant(0.5f), a - b);

        var regions = new WorldRegion2D[]
        {
            new(0.0, 0.0, 17, 13, 1f),
            new(1_000_000.5, -500_000.25, 21, 9, 2f),
            new(-2_500_000.0, 3_000_000.0, 16, 16, 0.5f),
            new(64.0, 128.0, 11, 7, 1.25f)
        };
        var planarDst = regions.Select(r => new float[r.SampleCount * 2]).ToArray();
        var interDst = regions.Select(r => new float[r.SampleCount * 2]).ToArray();

        compiled.FillBatch(regions, planarDst.Select(d => d.AsMemory()).ToArray(), GraphDataLayout2.Planar, NoiseBackend2.Parallel);
        compiled.FillBatch(regions, interDst.Select(d => d.AsMemory()).ToArray(), GraphDataLayout2.Interleaved, NoiseBackend2.Parallel);

        // Also test 2-output Span overload on region[1]:
        var o0 = new float[regions[1].SampleCount];
        var o1 = new float[regions[1].SampleCount];
        compiled.FillPlanar(o0, o1, regions[1], NoiseBackend2.Simd);

        Span<double> ptIn = stackalloc double[2];
        Span<float> ptOut = stackalloc float[2];
        for (int r = 0; r < regions.Length; r++)
        {
            var reg = regions[r];
            for (int yi = 0; yi < reg.Height; yi++)
            for (int xi = 0; xi < reg.Width; xi++)
            {
                int idx = xi + reg.Width * yi;
                ptIn[0] = reg.OriginX + xi * reg.Step;
                ptIn[1] = reg.OriginY + yi * reg.Step;
                compiled.Evaluate(ptIn, ptOut);

                Assert.Equal(ptOut[0], planarDst[r][idx], 1e-4f);
                Assert.Equal(ptOut[1], planarDst[r][reg.SampleCount + idx], 1e-4f);
                Assert.Equal(ptOut[0], interDst[r][idx * 2], 1e-4f);
                Assert.Equal(ptOut[1], interDst[r][idx * 2 + 1], 1e-4f);
                if (r == 1)
                {
                    Assert.Equal(ptOut[0], o0[idx], 1e-4f);
                    Assert.Equal(ptOut[1], o1[idx], 1e-4f);
                }
            }
        }
    }

    [Fact]
    public void ArbitraryPointBatchesSupportFloatDoubleExtraChannelsDomainWarpAndBothLayouts()
    {
        // 5-input, 3-output graph including non-affine domain warp and extra input channels 3 & 4:
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var z = g.Input(2);
        var weight = g.Input(3);
        var bias = g.Input(4);

        var warp = g.Noise3D(new FastNoiseGenerator2(501) { NoiseType = NoiseType2.Value, Frequency = 0.04f }, x, y, z);
        var warpedNoise = g.Noise3D(new FastNoiseGenerator2(502) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.03f, Octaves = 2 },
            x + warp * g.Constant(5f), y, z - warp * g.Constant(5f));
        var affineNoise = g.Noise2D(new FastNoiseGenerator2(503) { NoiseType = NoiseType2.Simplex, FractalType = FractalType2.Ridged, Frequency = 0.02f, Octaves = 3 },
            x * g.Constant(0.5f) + g.Constant(10f), z * g.Constant(0.5f));

        var out0 = warpedNoise * weight + bias;
        var out1 = affineNoise + weight;
        var out2 = g.Select(g.GreaterThan(affineNoise, g.Constant(0f)), out0, out1);
        var compiled = g.Compile(out0, out1, out2);

        const int count = 137; // non-multiple of 8
        var rng = new Random(12345);
        var planarIn = new float[count * 5];
        var interIn = new float[count * 5];
        for (int i = 0; i < count; i++)
        {
            float px = (float)(rng.NextDouble() * 80.0 - 40.0);
            float py = (float)(rng.NextDouble() * 40.0 - 20.0);
            float pz = (float)(rng.NextDouble() * 80.0 - 40.0);
            float pw = (float)(rng.NextDouble() * 2.0 + 0.5);
            float pb = (float)(rng.NextDouble() * 10.0 - 5.0);

            planarIn[0 * count + i] = px;
            planarIn[1 * count + i] = py;
            planarIn[2 * count + i] = pz;
            planarIn[3 * count + i] = pw;
            planarIn[4 * count + i] = pb;

            interIn[i * 5 + 0] = px;
            interIn[i * 5 + 1] = py;
            interIn[i * 5 + 2] = pz;
            interIn[i * 5 + 3] = pw;
            interIn[i * 5 + 4] = pb;
        }

        var outPP = new float[count * 3];
        var outPI = new float[count * 3];
        var outIP = new float[count * 3];
        var outII = new float[count * 3];

        compiled.FillPoints(planarIn, outPP, count, GraphDataLayout2.Planar, GraphDataLayout2.Planar, 200.0, -50.0, 300.0, NoiseBackend2.Simd);
        compiled.FillPoints(planarIn, outPI, count, GraphDataLayout2.Planar, GraphDataLayout2.Interleaved, 200.0, -50.0, 300.0, NoiseBackend2.Simd);
        compiled.FillPoints(interIn, outIP, count, GraphDataLayout2.Interleaved, GraphDataLayout2.Planar, 200.0, -50.0, 300.0, NoiseBackend2.Parallel);
        compiled.FillPoints(interIn, outII, count, GraphDataLayout2.Interleaved, GraphDataLayout2.Interleaved, 200.0, -50.0, 300.0, NoiseBackend2.Parallel);

        Span<double> ptIn = stackalloc double[5];
        Span<float> ptOut = stackalloc float[3];
        for (int i = 0; i < count; i++)
        {
            ptIn[0] = 200.0 + planarIn[0 * count + i];
            ptIn[1] = -50.0 + planarIn[1 * count + i];
            ptIn[2] = 300.0 + planarIn[2 * count + i];
            ptIn[3] = planarIn[3 * count + i];
            ptIn[4] = planarIn[4 * count + i];
            compiled.Evaluate(ptIn, ptOut);

            for (int c = 0; c < 3; c++)
            {
                Assert.Equal(ptOut[c], outPP[c * count + i], 1e-4f);
                Assert.Equal(ptOut[c], outPI[i * 3 + c], 1e-4f);
                Assert.Equal(ptOut[c], outIP[c * count + i], 1e-4f);
                Assert.Equal(ptOut[c], outII[i * 3 + c], 1e-4f);
            }
        }

        // Also test planetary double-precision FillPoints3D (both clustered and planet-wide scattered!):
        var g3 = new ProceduralGraph2();
        var n3 = g3.Noise3D(new FastNoiseGenerator2(777) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.02f, Octaves = 3 },
            g3.Input(0), g3.Input(1), g3.Input(2));
        var c3 = g3.Compile(n3, n3 * g3.Constant(2f) + g3.Constant(1f));

        double[] dxs = new double[73], dys = new double[73], dzs = new double[73];
        for (int i = 0; i < 73; i++)
        {
            dxs[i] = 8_000_000.0 + i * 1.3;
            dys[i] = -250_000.0 + i * 0.7;
            dzs[i] = 4_500_000.0 - i * 1.1;
        }
        var dOut = new float[73 * 2];
        c3.FillPoints3D(dxs, dys, dzs, dOut, GraphDataLayout2.Interleaved, NoiseBackend2.Simd);
        Span<double> p3In = stackalloc double[3];
        Span<float> p3Out = stackalloc float[2];
        for (int i = 0; i < 73; i++)
        {
            p3In[0] = dxs[i]; p3In[1] = dys[i]; p3In[2] = dzs[i];
            c3.Evaluate(p3In, p3Out);
            Assert.Equal(p3Out[0], dOut[i * 2], 1e-4f);
            Assert.Equal(p3Out[1], dOut[i * 2 + 1], 1e-4f);
        }

        // Planet-wide scattered points (> 1,000,000 span):
        dxs[0] = -9_000_000.0; dxs[1] = 9_000_000.0;
        c3.FillPoints3D(dxs, dys, dzs, dOut, GraphDataLayout2.Planar, NoiseBackend2.Simd);
        for (int i = 0; i < 2; i++)
        {
            p3In[0] = dxs[i]; p3In[1] = dys[i]; p3In[2] = dzs[i];
            c3.Evaluate(p3In, p3Out);
            Assert.Equal(p3Out[0], dOut[i], 1e-4f);
            Assert.Equal(p3Out[1], dOut[73 + i], 1e-4f);
        }
    }

    [Fact]
    public void NoiseStack2CompilesFoldsTransformsCullsLodLayersAndMatchesReference()
    {
        var g1 = new FastNoiseGenerator2(1) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.005f, Octaves = 4 };
        var g2 = new FastNoiseGenerator2(2) { NoiseType = NoiseType2.Simplex, FractalType = FractalType2.Ridged, Frequency = 0.02f, Octaves = 3 };
        var g3 = new FastNoiseGenerator2(3) { NoiseType = NoiseType2.Value, FractalType = FractalType2.None, Frequency = 0.1f };

        var stack = new NoiseStack2
        {
            Lod = LodPolicy2.Automatic with { CullLayers = true }
        };
        stack.Add(new NoiseLayer2
        {
            Source = g1,
            Amplitude = 10f,
            Offset = 20f,
            FeatureSize = 400f,
            Is2D = true,
            Name = "continents"
        });
        stack.Add(new NoiseLayer2
        {
            Source = g2,
            Blend = LayerBlend2.Add,
            Amplitude = 4f,
            FeatureSize = 100f,
            Transform = Matrix4x4.CreateScale(1f, 2f, 1f) * Matrix4x4.CreateRotationY(0.5f),
            Name = "mountains"
        });
        stack.Add(new NoiseLayer2
        {
            Source = g3,
            Blend = LayerBlend2.Lerp,
            Amplitude = 2f,
            BlendFactor = 0.25f,
            FeatureSize = 8f,
            Name = "detail"
        });

        var compiled = stack.Compile();

        // Mutating builder/source after Compile() must not affect compiled snapshot:
        g1.Seed = 99999;
        stack.Clear();
        Assert.Equal(3, compiled.LayerCount);

        // LOD layer culling check:
        var fineLayers = compiled.DescribeActiveLayers(step: 1f);
        var coarseLayers = compiled.DescribeActiveLayers(step: 32f);
        Assert.Equal(3, fineLayers.Count);
        Assert.Equal(2, coarseLayers.Count); // "detail" (FeatureSize=8 < 2*32=64) culled!

        // 3D graph should hoist the Is2D continents layer and fold the mountains Matrix4x4:
        var graph3 = compiled.GetGraph3D(step: 1f);
        Assert.True(graph3.UsesColumnHoisting);

        var region = new WorldRegion3D(1024.0, 0.0, -512.0, 17, 8, 9, Step: 1f);
        var buf = new float[region.SampleCount];
        compiled.Fill(buf, region, NoiseBackend2.Simd);

        for (int z = 0; z < region.Depth; z += 2)
        for (int y = 0; y < region.Height; y += 2)
        for (int x = 0; x < region.Width; x += 2)
        {
            float pt = compiled.GetNoise(region.OriginX + x, region.OriginY + y, region.OriginZ + z, step: 1f);
            int idx = x + region.Width * (y + region.Height * z);
            Assert.Equal(pt, buf[idx], 1e-4f);
        }

        // Mixed-LOD FillBatch:
        var batchRegs = new WorldRegion3D[]
        {
            new(0, 0, 0, 12, 6, 6, Step: 1f),
            new(0, 0, 0, 12, 6, 6, Step: 32f)
        };
        var batchDsts = batchRegs.Select(r => new float[r.SampleCount]).ToArray();
        compiled.FillBatch(batchRegs, batchDsts.Select(b => b.AsMemory()).ToArray(), NoiseBackend2.Parallel);
        Assert.Equal(compiled.GetNoise(3, 2, 1, 1f), batchDsts[0][3 + 12 * (2 + 6 * 1)], 1e-4f);
        Assert.Equal(compiled.GetNoise(3 * 32, 2 * 32, 1 * 32, 32f), batchDsts[1][3 + 12 * (2 + 6 * 1)], 1e-4f);
    }

    [Fact]
    public void AffineFoldedIntervalBoundsNeverUnderestimateTrueRange()
    {
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var z = g.Input(2);
        var (tx, ty, tz) = g.Transform3D(x, y, z, Matrix4x4.CreateScale(0.5f, 2.5f, 1.25f) * Matrix4x4.CreateRotationY(0.9f));
        var n3 = g.Noise3D(new FastNoiseGenerator2(321) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.03f, Octaves = 3 }, tx, ty, tz);
        var n2 = g.Noise2D(new FastNoiseGenerator2(654) { NoiseType = NoiseType2.Simplex, FractalType = FractalType2.Ridged, Frequency = 0.025f, Octaves = 2 }, x * g.Constant(1.5f), z * g.Constant(0.75f));
        // Negative folded amplitude tests signed interval inversion too!
        var expr = n3 * g.Constant(-5f) + n2 * g.Constant(3f) + g.Constant(10f);
        var compiled = g.Compile(expr);

        Span<FloatInterval> localIn = stackalloc FloatInterval[3];
        Span<FloatInterval> boundsOut = stackalloc FloatInterval[1];
        Span<double> ptIn = stackalloc double[3];
        Span<float> ptOut = stackalloc float[1];

        var rng = new Random(888);
        for (int trial = 0; trial < 25; trial++)
        {
            double ox = rng.NextDouble() * 400.0 - 200.0;
            double oy = rng.NextDouble() * 400.0 - 200.0;
            double oz = rng.NextDouble() * 400.0 - 200.0;
            float side = (trial % 3) switch { 0 => 2f, 1 => 6f, _ => 16f };

            localIn[0] = new FloatInterval(0f, side);
            localIn[1] = new FloatInterval(0f, side);
            localIn[2] = new FloatInterval(0f, side);
            compiled.EvaluateBoxIntervals(ox, oy, oz, localIn, boundsOut);
            var b = boundsOut[0];

            for (int sx = 0; sx < 4; sx++)
            for (int sy = 0; sy < 4; sy++)
            for (int sz = 0; sz < 4; sz++)
            {
                ptIn[0] = ox + (sx / 3.0) * side;
                ptIn[1] = oy + (sy / 3.0) * side;
                ptIn[2] = oz + (sz / 3.0) * side;
                compiled.Evaluate(ptIn, ptOut);
                Assert.True(ptOut[0] >= b.Min && ptOut[0] <= b.Max,
                    $"Trial {trial} side={side}: {ptOut[0]} outside [{b.Min}, {b.Max}]");
            }
        }
    }
}
