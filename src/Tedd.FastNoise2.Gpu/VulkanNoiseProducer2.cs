using System;
using System.Runtime.InteropServices;
using System.Text;
using Silk.NET.Vulkan;
using Tedd.FastNoise2.Internal;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace Tedd.FastNoise2.Gpu;

/// <summary>
/// Pure-<c>float32</c> fast-math Vulkan compute producer for 2D and 3D noise fields.
/// Requires no <c>shaderFloat64</c> while supporting planetary <see cref="double"/> world coordinates.
/// </summary>
public sealed unsafe class VulkanNoiseProducer2 : IDisposable
{
    private const int MaxOctaves = 16;
    private readonly Vk _vk;
    private readonly Device _device;
    private DescriptorSetLayout _setLayout;
    private DescriptorPool _pool;
    private PipelineLayout _layout;
    private Pipeline _pipeline;
    private bool _disposed;

    [StructLayout(LayoutKind.Sequential)]
    private struct PushParams
    {
        public uint Width, Height, Depth, Mode; // Mode: 0=2D, 1=3D
        public uint NoiseType, FractalType, OctaveCount, Pad;
        public float Step, Pad1, Pad2, Pad3;
    }

    /// <summary>Compiles the pure-FP32 noise compute pipeline on an existing Vulkan device.</summary>
    public VulkanNoiseProducer2(Vk vk, Device device, uint maxBindings = 256)
    {
        ArgumentNullException.ThrowIfNull(vk);
        ArgumentOutOfRangeException.ThrowIfZero(maxBindings);
        _vk = vk;
        _device = device;
        try
        {
            DescriptorSetLayoutBinding* bindings = stackalloc DescriptorSetLayoutBinding[2]
            {
                new(0, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit),
                new(1, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit)
            };
            var setInfo = new DescriptorSetLayoutCreateInfo
            {
                SType = StructureType.DescriptorSetLayoutCreateInfo,
                BindingCount = 2,
                PBindings = bindings
            };
            Check(vk.CreateDescriptorSetLayout(device, in setInfo, null, out _setLayout));

            var poolSize = new DescriptorPoolSize(DescriptorType.StorageBuffer, maxBindings * 2);
            var poolInfo = new DescriptorPoolCreateInfo
            {
                SType = StructureType.DescriptorPoolCreateInfo,
                MaxSets = maxBindings,
                Flags = DescriptorPoolCreateFlags.FreeDescriptorSetBit,
                PoolSizeCount = 1,
                PPoolSizes = &poolSize
            };
            Check(vk.CreateDescriptorPool(device, in poolInfo, null, out _pool));

            var setLayout = _setLayout;
            var pushRange = new PushConstantRange(ShaderStageFlags.ComputeBit, 0, (uint)sizeof(PushParams));
            var layoutInfo = new PipelineLayoutCreateInfo
            {
                SType = StructureType.PipelineLayoutCreateInfo,
                SetLayoutCount = 1,
                PSetLayouts = &setLayout,
                PushConstantRangeCount = 1,
                PPushConstantRanges = &pushRange
            };
            Check(vk.CreatePipelineLayout(device, in layoutInfo, null, out _layout));

            byte[] spirv = CompileFieldShader();
            fixed (byte* pCode = spirv)
            {
                var modInfo = new ShaderModuleCreateInfo
                {
                    SType = StructureType.ShaderModuleCreateInfo,
                    CodeSize = (nuint)spirv.Length,
                    PCode = (uint*)pCode
                };
                Check(vk.CreateShaderModule(device, in modInfo, null, out var module));
                try
                {
                    byte* entry = stackalloc byte[] { (byte)'m', (byte)'a', (byte)'i', (byte)'n', 0 };
                    var stage = new PipelineShaderStageCreateInfo
                    {
                        SType = StructureType.PipelineShaderStageCreateInfo,
                        Stage = ShaderStageFlags.ComputeBit,
                        Module = module,
                        PName = entry
                    };
                    var pipeInfo = new ComputePipelineCreateInfo
                    {
                        SType = StructureType.ComputePipelineCreateInfo,
                        Stage = stage,
                        Layout = _layout
                    };
                    Check(vk.CreateComputePipelines(device, default, 1, in pipeInfo, null, out _pipeline));
                }
                finally
                {
                    vk.DestroyShaderModule(device, module, null);
                }
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Bytes required for the per-dispatch octave-frame uniform/storage buffer (<c>1,280</c> bytes).</summary>
    public static ulong RequiredFrameBufferBytes => (ulong)(MaxOctaves * sizeof(GpuOctaveFrameStd430));

    /// <summary>Compiles the standalone SPIR-V field compute shader (callable without a Vulkan device for validation).</summary>
    public static byte[] CompileFieldShader() => GlslCompiler2.CompileCompute(BuildFieldGlsl(), "fn2_field.comp");

    private static string BuildFieldGlsl()
    {
        var sb = new StringBuilder(8192);
        sb.AppendLine("#version 450");
        sb.AppendLine("layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;");
        sb.AppendLine(FastNoise2GlslGenerator.CoreKernelsGlsl);
        sb.AppendLine("layout(set = 0, binding = 0, std430) readonly buffer FrameBuffer { Fn2OctaveFrame frames[]; } frameBuf;");
        sb.AppendLine("layout(set = 0, binding = 1, std430) writeonly buffer OutputBuffer { float values[]; } outBuf;");
        sb.AppendLine("layout(push_constant) uniform Push { uvec4 dimsMode; uvec4 algo; vec4 stepPad; } pc;");
        sb.AppendLine("""
void main() {
    uvec3 c = gl_GlobalInvocationID;
    if (c.x >= pc.dimsMode.x || c.y >= pc.dimsMode.y || c.z >= pc.dimsMode.z) return;
    float lx = float(c.x) * pc.stepPad.x;
    float ly = float(c.y) * pc.stepPad.x;
    float lz = float(c.z) * pc.stepPad.x;
    float sum = 0.0;
    uint octs = pc.algo.z;
    if (pc.dimsMode.w == 0u) {
        for (uint o = 0u; o < octs; ++o) {
            Fn2OctaveFrame fr = frameBuf.frames[o];
            sum += fn2_sampleFrame2(fr, pc.algo.x, pc.algo.y, lx, ly) * fr.fracAmp.w;
        }
    } else {
        for (uint o = 0u; o < octs; ++o) {
            Fn2OctaveFrame fr = frameBuf.frames[o];
            sum += fn2_sampleFrame3(fr, pc.algo.x, pc.algo.y, lx, ly, lz) * fr.fracAmp.w;
        }
    }
    uint idx = c.x + pc.dimsMode.x * (c.y + pc.dimsMode.y * c.z);
    outBuf.values[idx] = sum;
}
""");
        return sb.ToString();
    }

    /// <summary>Binds a frame buffer (requires <c>StorageBuffer | TransferDst</c>) and a float32 output storage buffer.</summary>
    public Binding Bind(
        Buffer frameBuffer, ulong frameCapacity,
        Buffer outputBuffer, ulong outputCapacity,
        ulong frameOffset = 0, ulong outputOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (frameCapacity < RequiredFrameBufferBytes)
            throw new ArgumentException($"Frame buffer requires at least {RequiredFrameBufferBytes} bytes.", nameof(frameCapacity));

        var layout = _setLayout;
        var alloc = new DescriptorSetAllocateInfo
        {
            SType = StructureType.DescriptorSetAllocateInfo,
            DescriptorPool = _pool,
            DescriptorSetCount = 1,
            PSetLayouts = &layout
        };
        Check(_vk.AllocateDescriptorSets(_device, in alloc, out var set));

        var fInfo = new DescriptorBufferInfo(frameBuffer, frameOffset, RequiredFrameBufferBytes);
        var oInfo = new DescriptorBufferInfo(outputBuffer, outputOffset, outputCapacity);
        WriteDescriptorSet* writes = stackalloc WriteDescriptorSet[2]
        {
            new() { SType = StructureType.WriteDescriptorSet, DstSet = set, DstBinding = 0, DescriptorCount = 1, DescriptorType = DescriptorType.StorageBuffer, PBufferInfo = &fInfo },
            new() { SType = StructureType.WriteDescriptorSet, DstSet = set, DstBinding = 1, DescriptorCount = 1, DescriptorType = DescriptorType.StorageBuffer, PBufferInfo = &oInfo }
        };
        _vk.UpdateDescriptorSets(_device, 2, writes, 0, null);
        return new Binding(this, set, frameBuffer, frameOffset, outputCapacity);
    }

    /// <summary>Records a 3D float32 noise fill on the GPU using chunk-relative planetary coordinates.</summary>
    public void RecordNoise3D(CommandBuffer cmd, Binding binding, FastNoiseGenerator2 generator, in WorldRegion3D region)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(binding);
        ArgumentNullException.ThrowIfNull(generator);
        region.Validate(region.SampleCount);
        ulong neededBytes = checked((ulong)region.SampleCount * sizeof(float));
        if (binding.OutputCapacity < neededBytes)
            throw new ArgumentException("Output buffer capacity is smaller than region sample bytes.", nameof(binding));

        Span<OctaveFrame3D> cpuFrames = stackalloc OctaveFrame3D[MaxOctaves];
        int count = generator.BuildFrames3D(region.OriginX, region.OriginY, region.OriginZ, region.Step, cpuFrames);

        Span<GpuOctaveFrameStd430> gpuFrames = stackalloc GpuOctaveFrameStd430[Math.Max(1, count)];
        for (int o = 0; o < count; o++)
            gpuFrames[o] = GpuOctaveFrameStd430.From3D(in cpuFrames[o], zeroMeanSub: o > 0);

        fixed (GpuOctaveFrameStd430* pFrames = gpuFrames)
        {
            _vk.CmdUpdateBuffer(cmd, binding.FrameBuffer, binding.FrameOffset,
                (ulong)(gpuFrames.Length * sizeof(GpuOctaveFrameStd430)), pFrames);
        }

        var preBarrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.TransferWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit
        };
        _vk.CmdPipelineBarrier(cmd, PipelineStageFlags.TransferBit, PipelineStageFlags.ComputeShaderBit, 0, 1, in preBarrier, 0, null, 0, null);

        var pc = new PushParams
        {
            Width = (uint)region.Width,
            Height = (uint)region.Height,
            Depth = (uint)region.Depth,
            Mode = 1u,
            NoiseType = (uint)generator.NoiseType,
            FractalType = (uint)generator.FractalType,
            OctaveCount = (uint)count,
            Step = region.Step
        };

        var set = binding.Set;
        _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _pipeline);
        _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
        _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(PushParams), &pc);
        _vk.CmdDispatch(cmd, ((uint)region.Width + 7u) / 8u, ((uint)region.Height + 7u) / 8u, (uint)region.Depth);

        var postBarrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.TransferReadBit
        };
        _vk.CmdPipelineBarrier(cmd, PipelineStageFlags.ComputeShaderBit,
            PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit, 0, 1, in postBarrier, 0, null, 0, null);
    }

    private static void Check(Result r)
    {
        if (r != Result.Success) throw new InvalidOperationException($"Vulkan error: {r}");
    }

    /// <summary>Releases Vulkan pipeline and descriptor resources.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_pipeline.Handle != 0) _vk.DestroyPipeline(_device, _pipeline, null);
        if (_layout.Handle != 0) _vk.DestroyPipelineLayout(_device, _layout, null);
        if (_pool.Handle != 0) _vk.DestroyDescriptorPool(_device, _pool, null);
        if (_setLayout.Handle != 0) _vk.DestroyDescriptorSetLayout(_device, _setLayout, null);
    }

    /// <summary>Bound descriptor handle for <see cref="VulkanNoiseProducer2"/>.</summary>
    public sealed class Binding : IDisposable
    {
        internal readonly VulkanNoiseProducer2 Owner;
        internal readonly DescriptorSet Set;
        internal readonly Buffer FrameBuffer;
        internal readonly ulong FrameOffset;
        internal readonly ulong OutputCapacity;
        private bool _disposed;

        internal Binding(VulkanNoiseProducer2 owner, DescriptorSet set, Buffer frameBuffer, ulong frameOffset, ulong outputCapacity)
        {
            Owner = owner; Set = set; FrameBuffer = frameBuffer; FrameOffset = frameOffset; OutputCapacity = outputCapacity;
        }

        /// <summary>Frees the descriptor set.</summary>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (!Owner._disposed)
            {
                var set = Set;
                Check(Owner._vk.FreeDescriptorSets(Owner._device, Owner._pool, 1, in set));
            }
        }
    }
}
