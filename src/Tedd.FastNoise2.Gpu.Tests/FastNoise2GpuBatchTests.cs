using System;
using System.Linq;
using System.Numerics;
using Silk.NET.Vulkan;
using Tedd.FastNoise2.Procedural;

namespace Tedd.FastNoise2.Gpu.Tests;

public sealed unsafe class FastNoise2GpuBatchTests
{
    private static CompiledGraph2 CreateMultiOutput3DHoistedGraph()
    {
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var z = g.Input(2);

        // 2D rotated/scaled layers (hoisted on both CPU and GPU!)
        var (rx, rz) = g.Rotate2D(x, z, 0.55f);
        var hills = g.Noise2D(new FastNoiseGenerator2(101)
        {
            NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.018f, Octaves = 4
        }, rx, rz);
        var moisture = g.Noise2D(new FastNoiseGenerator2(202)
        {
            NoiseType = NoiseType2.Value, FractalType = FractalType2.Billow, Frequency = 0.024f, Octaves = 2
        }, x * g.Constant(0.75f) + g.Constant(12f), z * g.Constant(0.75f) - g.Constant(8f));

        // 3D anisotropic stretched + rotated layer
        var (cx, cy, cz) = g.Transform3D(x, y, z, Matrix4x4.CreateScale(0.8f, 1.6f, 0.8f) * Matrix4x4.CreateRotationY(0.35f));
        var caves = g.Noise3D(new FastNoiseGenerator2(303)
        {
            NoiseType = NoiseType2.Simplex, FractalType = FractalType2.Ridged, Frequency = 0.04f, Octaves = 3
        }, cx, cy, cz);

        var surface = g.Constant(26f) + hills * g.Constant(14f);
        var density = surface - y + caves * g.Constant(4.5f);
        var biomeScore = moisture * g.Constant(0.6f) + hills * g.Constant(0.4f);
        var isSolid = g.Select(g.GreaterThan(density, g.Constant(0f)), g.Constant(1f), g.Constant(0f));
        return g.Compile(density, biomeScore, isSolid);
    }

    [Fact]
    public void ConstantBakedGridAndPointsShadersCompileToValidPureFp32SpirVWithoutDevice()
    {
        var graph3 = CreateMultiOutput3DHoistedGraph();

        string gridPlanarGlsl = VulkanGraphProducer2.GenerateGridShaderSource(graph3, GraphDataLayout2.Planar);
        string gridInterGlsl = VulkanGraphProducer2.GenerateGridShaderSource(graph3, GraphDataLayout2.Interleaved);
        Assert.DoesNotContain("GL_ARB_gpu_shader_fp64", gridPlanarGlsl, StringComparison.Ordinal);
        Assert.DoesNotContain("precise", gridPlanarGlsl, StringComparison.Ordinal);
        Assert.Contains("Fn2OctaveOrigin", gridPlanarGlsl, StringComparison.Ordinal);
        Assert.Contains("Hoisted Y-invariant 2D subgraph", gridPlanarGlsl, StringComparison.Ordinal);
        Assert.Contains("fma(", gridPlanarGlsl, StringComparison.Ordinal);

        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanGraphProducer2.CompileGridShader(graph3, GraphDataLayout2.Planar)));
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanGraphProducer2.CompileGridShader(graph3, GraphDataLayout2.Interleaved)));

        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanGraphProducer2.CompilePointsShader(graph3, GraphDataLayout2.Planar, GraphDataLayout2.Planar)));
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanGraphProducer2.CompilePointsShader(graph3, GraphDataLayout2.Interleaved, GraphDataLayout2.Interleaved)));
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanGraphProducer2.CompilePointsShader(graph3, GraphDataLayout2.Planar, GraphDataLayout2.Interleaved)));
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanGraphProducer2.CompilePointsShader(graph3, GraphDataLayout2.Interleaved, GraphDataLayout2.Planar)));

        // Verify 2D graph + NoiseStack2 shader compilation as well:
        var stack = new NoiseStack2()
            .Add(new NoiseLayer2
            {
                Source = new FastNoiseGenerator2(7) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.01f, Octaves = 3 },
                Amplitude = 2f,
                Transform = Matrix4x4.CreateRotationZ(0.4f)
            })
            .Add(new NoiseLayer2
            {
                Source = new FastNoiseGenerator2(8) { NoiseType = NoiseType2.Cellular, Frequency = 0.04f },
                Blend = LayerBlend2.Lerp,
                BlendFactor = 0.3f
            });
        var stackGraph2 = stack.CompileGraph2D(1f);
        Assert.Equal(0x07230203u, BitConverter.ToUInt32(VulkanGraphProducer2.CompileGridShader(stackGraph2, GraphDataLayout2.Planar)));
    }

    [Gpu2Theory]
    [InlineData(GraphDataLayout2.Planar)]
    [InlineData(GraphDataLayout2.Interleaved)]
    public void GpuSingleDispatch3DHoistedGridBatchMatchesCpuAvx2AtPlanetaryCoordinates(GraphDataLayout2 outputLayout)
    {
        using var vk = new HeadlessVulkanFixture2();
        var graph = CreateMultiOutput3DHoistedGraph();
        using var producer = new VulkanGraphProducer2(vk.Vk, vk.Device, graph, outputLayout);
        Assert.True(producer.UsesColumnHoisting);

        var regions = new WorldRegion3D[]
        {
            new(5_123_456.25, -32.0, 7_654_321.75, 19, 20, 11, Step: 1.25f),
            new(-3_200_000.5, 0.0, 4_100_000.25, 16, 24, 9, Step: 2.0f),
            new(128.0, 16.0, -256.0, 13, 18, 7, Step: 1.0f),
            new(9_000_000.0, -10.0, -8_500_000.0, 15, 16, 8, Step: 0.75f)
        };

        long totalSamples = regions.Sum(r => (long)r.SampleCount);
        using var origBuf = vk.AllocateHostBuffer(producer.RequiredOriginBytes(regions.Length),
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var hdrBuf = vk.AllocateHostBuffer(VulkanGraphProducer2.RequiredChunkHeaderBytes(regions.Length),
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var outBuf = vk.AllocateHostBuffer(producer.RequiredOutputBytes(totalSamples),
            BufferUsageFlags.StorageBufferBit);
        using var bind = producer.BindGrid(
            origBuf.Buffer, origBuf.SizeBytes,
            hdrBuf.Buffer, hdrBuf.SizeBytes,
            outBuf.Buffer, outBuf.SizeBytes);

        // Single GPU dispatch evaluates all 4 heterogeneous planetary 3D chunks with 3 outputs each!
        vk.Execute(cmd => producer.RecordGridBatch3D(cmd, bind, regions));

        var gpuAll = outBuf.AsSpan<float>((int)(totalSamples * graph.OutputCount));
        var cpuChunks = regions.Select(r => new float[r.SampleCount * graph.OutputCount]).ToArray();
        graph.FillBatch(regions, cpuChunks.Select(c => c.AsMemory()).ToArray(), outputLayout, NoiseBackend2.Parallel);

        int elemOffset = 0;
        for (int r = 0; r < regions.Length; r++)
        {
            var cpu = cpuChunks[r];
            var gpu = gpuAll.Slice(elemOffset, cpu.Length);
            int samples = regions[r].SampleCount;
            int outCount = graph.OutputCount;

            int binaryMismatches = 0;
            float maxFloatDiff = 0f;
            for (int i = 0; i < samples; i++)
            {
                for (int c = 0; c < outCount; c++)
                {
                    int idx = outputLayout == GraphDataLayout2.Planar ? (c * samples + i) : (i * outCount + c);
                    float diff = MathF.Abs(cpu[idx] - gpu[idx]);
                    if (c == 2) // binary Select threshold (0 or 1): allow rare boundary flips at ~1e-5
                    {
                        if (diff > 0.5f) binaryMismatches++;
                    }
                    else if (diff > maxFloatDiff)
                    {
                        maxFloatDiff = diff;
                    }
                }
            }
            Assert.True(maxFloatDiff < 2e-3f, $"Region {r} ({outputLayout}) max continuous CPU-GPU diff was {maxFloatDiff}");
            Assert.True(binaryMismatches <= Math.Max(2, samples / 500),
                $"Region {r} ({outputLayout}) had {binaryMismatches}/{samples} binary threshold flips");
            elemOffset += cpu.Length;
        }
    }

    [Gpu2Theory]
    [InlineData(GraphDataLayout2.Planar)]
    [InlineData(GraphDataLayout2.Interleaved)]
    public void GpuSingleDispatch2DGridBatchMatchesCpuAvx2AtPlanetaryCoordinates(GraphDataLayout2 outputLayout)
    {
        using var vk = new HeadlessVulkanFixture2();
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var (tx, ty) = g.Transform2D(x, y, 0.8f, -0.6f, 25f, 0.6f, 0.8f, -15f);
        var a = g.Noise2D(new FastNoiseGenerator2(17) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.02f, Octaves = 3 }, tx, ty);
        var b = g.Noise2D(new FastNoiseGenerator2(29) { NoiseType = NoiseType2.Cellular, FractalType = FractalType2.FBm, Frequency = 0.03f, Octaves = 2 }, x, y);
        var graph = g.Compile(a * g.Constant(3f) + b, a - b * g.Constant(0.5f));

        using var producer = new VulkanGraphProducer2(vk.Vk, vk.Device, graph, outputLayout);
        Assert.False(producer.UsesColumnHoisting);

        var regions = new WorldRegion2D[]
        {
            new(6_000_000.5, -4_000_000.25, 29, 17, 1.5f),
            new(-2_000_000.0, 5_000_000.75, 24, 24, 0.75f),
            new(0.0, 0.0, 19, 13, 2.0f)
        };
        long totalSamples = regions.Sum(r => (long)r.SampleCount);

        using var origBuf = vk.AllocateHostBuffer(producer.RequiredOriginBytes(regions.Length),
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var hdrBuf = vk.AllocateHostBuffer(VulkanGraphProducer2.RequiredChunkHeaderBytes(regions.Length),
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var outBuf = vk.AllocateHostBuffer(producer.RequiredOutputBytes(totalSamples),
            BufferUsageFlags.StorageBufferBit);
        using var bind = producer.BindGrid(origBuf.Buffer, origBuf.SizeBytes, hdrBuf.Buffer, hdrBuf.SizeBytes, outBuf.Buffer, outBuf.SizeBytes);

        vk.Execute(cmd => producer.RecordGridBatch2D(cmd, bind, regions));

        var gpuAll = outBuf.AsSpan<float>((int)(totalSamples * graph.OutputCount));
        var cpuChunks = regions.Select(r => new float[r.SampleCount * graph.OutputCount]).ToArray();
        graph.FillBatch(regions, cpuChunks.Select(c => c.AsMemory()).ToArray(), outputLayout, NoiseBackend2.Simd);

        int elemOffset = 0;
        for (int r = 0; r < regions.Length; r++)
        {
            var cpu = cpuChunks[r];
            var gpu = gpuAll.Slice(elemOffset, cpu.Length);
            float maxDiff = 0f;
            for (int i = 0; i < cpu.Length; i++)
            {
                float d = MathF.Abs(cpu[i] - gpu[i]);
                if (d > maxDiff) maxDiff = d;
            }
            Assert.True(maxDiff < 5e-4f, $"2D batch region {r} ({outputLayout}) max diff {maxDiff}");
            elemOffset += cpu.Length;
        }
    }

    [Gpu2Theory]
    [InlineData(GraphDataLayout2.Planar, GraphDataLayout2.Planar)]
    [InlineData(GraphDataLayout2.Planar, GraphDataLayout2.Interleaved)]
    [InlineData(GraphDataLayout2.Interleaved, GraphDataLayout2.Planar)]
    [InlineData(GraphDataLayout2.Interleaved, GraphDataLayout2.Interleaved)]
    public void GpuArbitraryPointsBatchWithExtraChannelsAndDomainWarpMatchesCpu(
        GraphDataLayout2 inputLayout, GraphDataLayout2 outputLayout)
    {
        using var vk = new HeadlessVulkanFixture2();
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var z = g.Input(2);
        var amp = g.Input(3);
        var bias = g.Input(4);

        var warp = g.Noise3D(new FastNoiseGenerator2(701) { NoiseType = NoiseType2.Value, Frequency = 0.03f }, x, y, z);
        var warped = g.Noise3D(new FastNoiseGenerator2(702) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.025f, Octaves = 2 },
            x + warp * g.Constant(6f), y, z - warp * g.Constant(6f));
        var ridge = g.Noise2D(new FastNoiseGenerator2(703) { NoiseType = NoiseType2.Simplex, FractalType = FractalType2.Ridged, Frequency = 0.02f, Octaves = 3 },
            x * g.Constant(0.5f), z * g.Constant(0.5f));

        var graph = g.Compile(warped * amp + bias, ridge * amp, warped + ridge);
        using var producer = new VulkanGraphProducer2(vk.Vk, vk.Device, graph, outputLayout, inputLayout);

        const int count = 523;
        var rng = new Random(404);
        var inputs = new float[count * 5];
        for (int i = 0; i < count; i++)
        {
            float px = (float)(rng.NextDouble() * 120.0 - 60.0);
            float py = (float)(rng.NextDouble() * 60.0 - 30.0);
            float pz = (float)(rng.NextDouble() * 120.0 - 60.0);
            float pa = (float)(rng.NextDouble() * 2.5 + 0.5);
            float pb = (float)(rng.NextDouble() * 8.0 - 4.0);
            if (inputLayout == GraphDataLayout2.Planar)
            {
                inputs[0 * count + i] = px;
                inputs[1 * count + i] = py;
                inputs[2 * count + i] = pz;
                inputs[3 * count + i] = pa;
                inputs[4 * count + i] = pb;
            }
            else
            {
                inputs[i * 5 + 0] = px;
                inputs[i * 5 + 1] = py;
                inputs[i * 5 + 2] = pz;
                inputs[i * 5 + 3] = pa;
                inputs[i * 5 + 4] = pb;
            }
        }

        double ox = 1024.5, oy = -128.25, oz = 2048.75;
        var cpuOut = new float[count * 3];
        graph.FillPoints(inputs, cpuOut, count, inputLayout, outputLayout, ox, oy, oz, NoiseBackend2.Simd);

        using var origBuf = vk.AllocateHostBuffer(producer.RequiredOriginBytes(1),
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var inBuf = vk.AllocateHostBuffer(producer.RequiredPointInputBytes(count),
            BufferUsageFlags.StorageBufferBit);
        using var outBuf = vk.AllocateHostBuffer(producer.RequiredOutputBytes(count),
            BufferUsageFlags.StorageBufferBit);
        inputs.AsSpan().CopyTo(inBuf.AsSpan<float>(inputs.Length));

        using var bind = producer.BindPoints(origBuf.Buffer, origBuf.SizeBytes, inBuf.Buffer, inBuf.SizeBytes, outBuf.Buffer, outBuf.SizeBytes);
        vk.Execute(cmd => producer.RecordPoints(cmd, bind, count, ox, oy, oz));

        var gpuOut = outBuf.AsSpan<float>(count * 3);
        float maxDiff = 0f;
        for (int i = 0; i < cpuOut.Length; i++)
        {
            float d = MathF.Abs(cpuOut[i] - gpuOut[i]);
            if (d > maxDiff) maxDiff = d;
        }
        Assert.True(maxDiff < 5e-4f, $"Points ({inputLayout}->{outputLayout}) max CPU-GPU diff {maxDiff}");
    }

    [Gpu2Fact]
    public void GpuNoiseStack2WithMatrixTransformAndIs2DLayerMatchesCpu()
    {
        using var vk = new HeadlessVulkanFixture2();
        var stack = new NoiseStack2
        {
            Lod = LodPolicy2.Automatic with { CullLayers = true }
        };
        stack.Add(new NoiseLayer2
        {
            Source = new FastNoiseGenerator2(10) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.015f, Octaves = 3 },
            Amplitude = 12f,
            Offset = 10f,
            Is2D = true,
            Name = "base"
        });
        stack.Add(new NoiseLayer2
        {
            Source = new FastNoiseGenerator2(20) { NoiseType = NoiseType2.Simplex, FractalType = FractalType2.Ridged, Frequency = 0.03f, Octaves = 2 },
            Blend = LayerBlend2.Add,
            Amplitude = 5f,
            Transform = Matrix4x4.CreateScale(0.75f, 1.5f, 0.75f) * Matrix4x4.CreateRotationY(0.6f),
            Name = "ridges"
        });
        stack.Add(new NoiseLayer2
        {
            Source = new FastNoiseGenerator2(30) { NoiseType = NoiseType2.Value, Frequency = 0.05f },
            Blend = LayerBlend2.Lerp,
            BlendFactor = 0.2f,
            Name = "detail"
        });

        var compiledStack = stack.Compile();
        var graph = compiledStack.GetGraph3D(step: 1f);
        using var producer = new VulkanGraphProducer2(vk.Vk, vk.Device, graph, GraphDataLayout2.Planar);

        var region = new WorldRegion3D(4_000_000.0, 0.0, -4_000_000.0, 16, 20, 16, Step: 1f);
        var cpu = new float[region.SampleCount];
        compiledStack.Fill(cpu, region, NoiseBackend2.Parallel);

        using var origBuf = vk.AllocateHostBuffer(producer.RequiredOriginBytes(1), BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var hdrBuf = vk.AllocateHostBuffer(VulkanGraphProducer2.RequiredChunkHeaderBytes(1), BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var outBuf = vk.AllocateHostBuffer(producer.RequiredOutputBytes(region.SampleCount), BufferUsageFlags.StorageBufferBit);
        using var bind = producer.BindGrid(origBuf.Buffer, origBuf.SizeBytes, hdrBuf.Buffer, hdrBuf.SizeBytes, outBuf.Buffer, outBuf.SizeBytes);

        vk.Execute(cmd => producer.RecordGrid3D(cmd, bind, in region));

        var gpu = outBuf.AsSpan<float>(region.SampleCount);
        float maxDiff = 0f;
        for (int i = 0; i < cpu.Length; i++)
        {
            float d = MathF.Abs(cpu[i] - gpu[i]);
            if (d > maxDiff) maxDiff = d;
        }
        Assert.True(maxDiff < 1e-3f, $"NoiseStack2 GPU vs CPU max diff {maxDiff}");
    }

    [Gpu2Fact]
    public void GpuPure3DNonHoistedMultiOutputBatchMatchesCpu()
    {
        using var vk = new HeadlessVulkanFixture2();
        var g = new ProceduralGraph2();
        var x = g.Input(0);
        var y = g.Input(1);
        var z = g.Input(2);
        var a = g.Noise3D(new FastNoiseGenerator2(91) { NoiseType = NoiseType2.Gradient, FractalType = FractalType2.FBm, Frequency = 0.03f, Octaves = 3 }, x, y, z);
        var b = g.Noise3D(new FastNoiseGenerator2(92) { NoiseType = NoiseType2.Cellular, FractalType = FractalType2.None, Frequency = 0.04f }, x * g.Constant(1.5f), y * g.Constant(0.5f), z);
        var graph = g.Compile(a + b * g.Constant(0.5f), a * b);

        using var producer = new VulkanGraphProducer2(vk.Vk, vk.Device, graph, GraphDataLayout2.Interleaved);
        Assert.False(producer.UsesColumnHoisting);

        var regions = new WorldRegion3D[]
        {
            new(2_000_000.5, -500.0, 3_000_000.25, 13, 9, 11, Step: 1.25f),
            new(-1_500_000.0, 200.0, -2_500_000.5, 11, 10, 7, Step: 0.75f)
        };
        long totalSamples = regions.Sum(r => (long)r.SampleCount);

        using var origBuf = vk.AllocateHostBuffer(producer.RequiredOriginBytes(regions.Length), BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var hdrBuf = vk.AllocateHostBuffer(VulkanGraphProducer2.RequiredChunkHeaderBytes(regions.Length), BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit);
        using var outBuf = vk.AllocateHostBuffer(producer.RequiredOutputBytes(totalSamples), BufferUsageFlags.StorageBufferBit);
        using var bind = producer.BindGrid(origBuf.Buffer, origBuf.SizeBytes, hdrBuf.Buffer, hdrBuf.SizeBytes, outBuf.Buffer, outBuf.SizeBytes);

        vk.Execute(cmd => producer.RecordGridBatch3D(cmd, bind, regions));

        var gpuAll = outBuf.AsSpan<float>((int)(totalSamples * 2));
        var cpuChunks = regions.Select(r => new float[r.SampleCount * 2]).ToArray();
        graph.FillBatch(regions, cpuChunks.Select(c => c.AsMemory()).ToArray(), GraphDataLayout2.Interleaved, NoiseBackend2.Simd);

        int off = 0;
        for (int r = 0; r < regions.Length; r++)
        {
            float maxDiff = 0f;
            for (int i = 0; i < cpuChunks[r].Length; i++)
                maxDiff = MathF.Max(maxDiff, MathF.Abs(cpuChunks[r][i] - gpuAll[off + i]));
            Assert.True(maxDiff < 5e-4f, $"Pure-3D region {r} max diff {maxDiff}");
            off += cpuChunks[r].Length;
        }
    }
}
