using System;
using System.Runtime.InteropServices;
using System.Text;
using Silk.NET.Vulkan;
using Tedd.FastNoise2.Internal;
using Tedd.FastNoise2.Procedural;
using Tedd.Voxtree;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace Tedd.FastNoise2.Gpu;

/// <summary>
/// Compiles a <see cref="CompiledGraph2"/> into an indirect multi-level Vulkan compute pipeline that builds
/// a word-aligned <see cref="Tree64{T}"/> (<c>Tree64&lt;ushort&gt;</c>) top-down directly in GPU memory.
/// </summary>
/// <remarks>
/// <para>
/// Uses <c>vkCmdDispatchIndirect</c> at each tree depth (<c>rootShift, rootShift - 2, ..., minLeafShift</c>):
/// empty air and uniform solid sub-cubes are pruned on the GPU via generated GLSL interval arithmetic and never
/// enqueue child workgroups. The resulting GPU output buffer is a valid, self-contained <c>Tedd.Voxtree.Tree64&lt;ushort&gt;</c>
/// packet ready for immediate GPU raytracing (<see cref="VulkanTree64RayTracer"/>) or host persistence.
/// </para>
/// </remarks>
public sealed unsafe class VulkanTree64Producer : IDisposable
{
    private readonly Vk _vk;
    private readonly Device _device;
    private readonly CompiledGraph2 _graph;
    private readonly (int NodeId, int FirstFrameSlot, int FrameCount)[] _frameMap;
    private readonly int _totalFrameSlots;
    private DescriptorSetLayout _setLayout;
    private DescriptorPool _pool;
    private PipelineLayout _layout;
    private Pipeline _initAndStepPipeline;
    private Pipeline _evalLevelPipeline;
    private Pipeline _finalizePipeline;
    private bool _disposed;

    [StructLayout(LayoutKind.Sequential)]
    private struct TreePush
    {
        public float OriginXf, OriginYf, OriginZf, Step;
        public uint Levels, ChildShift, MinLeafShift, PingPong; // PingPong: 0 = read QueueA/write QueueB, 1 = read QueueB/write QueueA
        public uint ActiveMaskLo, ActiveMaskHi, MaxNodes, MaxValues;
        public uint SubMode, Pad1, Pad2, Pad3; // SubMode for init/step: 0 = init root, 1 = advance queue to indirect args
    }

    /// <summary>Compiles the specialized top-down GPU <see cref="Tree64{T}"/> compute pipelines for <paramref name="materialGraph"/>.</summary>
    public VulkanTree64Producer(Vk vk, Device device, CompiledGraph2 materialGraph, uint maxBindings = 128)
    {
        ArgumentNullException.ThrowIfNull(vk);
        ArgumentNullException.ThrowIfNull(materialGraph);
        if (materialGraph.InputCount > 3 || materialGraph.OutputCount != 1)
            throw new ArgumentException("Material graph must take at most 3 inputs (X, Y, Z) and return 1 material output.");

        _vk = vk;
        _device = device;
        _graph = materialGraph;

        string graphGlsl = FastNoise2GlslGenerator.GenerateGraphFunctions(
            materialGraph, out _frameMap, out _totalFrameSlots);

        try
        {
            DescriptorSetLayoutBinding* bindings = stackalloc DescriptorSetLayoutBinding[3]
            {
                new(0, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit),
                new(1, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit),
                new(2, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit)
            };
            var setInfo = new DescriptorSetLayoutCreateInfo
            {
                SType = StructureType.DescriptorSetLayoutCreateInfo,
                BindingCount = 3,
                PBindings = bindings
            };
            Check(vk.CreateDescriptorSetLayout(device, in setInfo, null, out _setLayout));

            var poolSize = new DescriptorPoolSize(DescriptorType.StorageBuffer, maxBindings * 3);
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
            var pushRange = new PushConstantRange(ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush));
            var layoutInfo = new PipelineLayoutCreateInfo
            {
                SType = StructureType.PipelineLayoutCreateInfo,
                SetLayoutCount = 1,
                PSetLayouts = &setLayout,
                PushConstantRangeCount = 1,
                PPushConstantRanges = &pushRange
            };
            Check(vk.CreatePipelineLayout(device, in layoutInfo, null, out _layout));

            _initAndStepPipeline = BuildPipeline(BuildInitAndStepGlsl(), "fn2_tree64_step.comp");
            _evalLevelPipeline = BuildPipeline(BuildEvalLevelGlsl(graphGlsl), "fn2_tree64_eval.comp");
            _finalizePipeline = BuildPipeline(BuildFinalizeGlsl(), "fn2_tree64_pack.comp");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Inspectable GLSL source for the specialized top-down node evaluation and interval-pruning shader.</summary>
    public static string GenerateEvalShaderSource(CompiledGraph2 materialGraph)
    {
        string g = FastNoise2GlslGenerator.GenerateGraphFunctions(materialGraph, out _, out _);
        return BuildEvalLevelGlsl(g);
    }

    /// <summary>Bytes required for the per-dispatch octave frame buffer.</summary>
    public ulong RequiredFrameBytes => (ulong)(_totalFrameSlots * sizeof(GpuOctaveFrameStd430));

    /// <summary>Scratch buffer capacity (requires <c>StorageBuffer | IndirectBuffer</c> usage).</summary>
    public static ulong RequiredScratchBytes(int levels, out uint maxNodes, out uint maxValues)
    {
        if (levels is < 1 or > 8)
            throw new ArgumentOutOfRangeException(nameof(levels), "GPU top-down Tree64 supports levels 1..8 (2^3 through 256^3).");

        // Compute worst-case total nodes across hierarchy:
        ulong nodes = 0;
        int rootShift = (levels - 1) & ~1;
        ulong cur = 1;
        for (int s = rootShift; s >= 0; s -= 2)
        {
            nodes += cur;
            bool oddRoot = (s == rootShift) && ((levels & 1) != 0);
            cur *= oddRoot ? 8ul : 64ul;
        }
        maxNodes = checked((uint)nodes);
        maxValues = checked(1u << (levels * 3));

        // Layout in uint32 words:
        // [0..7] = 8 header words (32B; IndirectDispatchArgs lives at byte offset 16 = word 4!)
        // QueueA: maxNodes * 4 words
        // QueueB: maxNodes * 4 words
        // TempNodes: maxNodes * 6 words
        // TempValues: maxValues * 1 word
        ulong totalWords = 8ul + (ulong)maxNodes * (4ul + 4ul + 6ul) + maxValues;
        return checked(totalWords * sizeof(uint));
    }

    /// <summary>Upper-bound output capacity in bytes for the resulting <c>Tree64&lt;ushort&gt;</c> packet.</summary>
    public static ulong RequiredOutputBytes(int levels) => (ulong)Tree64<ushort>.GetMaximumSize(levels);

    private Pipeline BuildPipeline(string glsl, string name)
    {
        byte[] spirv = GlslCompiler2.CompileCompute(glsl, name);
        fixed (byte* pCode = spirv)
        {
            var modInfo = new ShaderModuleCreateInfo
            {
                SType = StructureType.ShaderModuleCreateInfo,
                CodeSize = (nuint)spirv.Length,
                PCode = (uint*)pCode
            };
            Check(_vk.CreateShaderModule(_device, in modInfo, null, out var module));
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
                Check(_vk.CreateComputePipelines(_device, default, 1, in pipeInfo, null, out var pipeline));
                return pipeline;
            }
            finally
            {
                _vk.DestroyShaderModule(_device, module, null);
            }
        }
    }

    private const string ScratchAccessorsGlsl = """
// Scratch words layout:
// [0]=nodeCount, [1]=valueCount, [2]=curQueueCount, [3]=nextQueueCount, [4..6]=indirectDispatchXYZ, [7]=overflowFlag
// QueueA starts at word 8 (4 words per entry: nodeIdx, baseX, baseY, baseZ)
// QueueB starts at word 8 + maxNodes * 4
// TempNodes starts at word 8 + maxNodes * 8 (6 words per Tree64Node)
// TempValues starts at word 8 + maxNodes * 14 (1 word per ushort value)
uint queueABase(uint maxNodes) { return 8u; }
uint queueBBase(uint maxNodes) { return 8u + maxNodes * 4u; }
uint tempNodesBase(uint maxNodes) { return 8u + maxNodes * 8u; }
uint tempValuesBase(uint maxNodes) { return 8u + maxNodes * 14u; }
""";

    private static string BuildInitAndStepGlsl() => $$"""
#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer FrameBuffer { uint dummy[]; } frameBuf;
layout(set = 0, binding = 1, std430) buffer ScratchBuffer { uint s[]; } scratch;
layout(set = 0, binding = 2, std430) buffer OutputBuffer { uint outWords[]; } outputBuf;
layout(push_constant) uniform Push {
    vec4 originStep;
    uvec4 treeCfg;   // x=levels, y=childShift, z=minLeafShift, w=pingPong
    uvec4 maskLimits;// x=activeLo, y=activeHi, z=maxNodes, w=maxValues
    uvec4 subMode;   // x=0 init root, x=1 advance level queue
} pc;
{{ScratchAccessorsGlsl}}
void main() {
    if (pc.subMode.x == 0u) {
        scratch.s[0] = 1u; // nodeCount = 1 (root is node 0)
        scratch.s[1] = 0u; // valueCount = 0
        scratch.s[2] = 1u; // curQueueCount = 1
        scratch.s[3] = 0u; // nextQueueCount = 0
        scratch.s[4] = 1u; // indirect X = 1 workgroup for root
        scratch.s[5] = 1u; // indirect Y = 1
        scratch.s[6] = 1u; // indirect Z = 1
        scratch.s[7] = 0u;
        uint qa = queueABase(pc.maskLimits.z);
        scratch.s[qa + 0u] = 0u;
        scratch.s[qa + 1u] = 0u;
        scratch.s[qa + 2u] = 0u;
        scratch.s[qa + 3u] = 0u;
    } else {
        uint nextCnt = scratch.s[3];
        scratch.s[2] = nextCnt;
        scratch.s[3] = 0u;
        scratch.s[4] = nextCnt; // 0 workgroups if completely pruned!
        scratch.s[5] = 1u;
        scratch.s[6] = 1u;
    }
}
""";

    private static string BuildEvalLevelGlsl(string graphFunctions) => $$"""
#version 450
layout(local_size_x = 64) in;
{{FastNoise2GlslGenerator.CoreKernelsGlsl}}
layout(set = 0, binding = 0, std430) readonly buffer FrameBuffer { Fn2OctaveFrame frames[]; } frameBuf;
layout(set = 0, binding = 1, std430) buffer ScratchBuffer { uint s[]; } scratch;
layout(set = 0, binding = 2, std430) buffer OutputBuffer { uint outWords[]; } outputBuf;
layout(push_constant) uniform Push {
    vec4 originStep;
    uvec4 treeCfg;    // x=levels, y=childShift, z=minLeafShift, w=pingPong
    uvec4 maskLimits; // x=activeLo, y=activeHi, z=maxNodes, w=maxValues
    uvec4 subMode;
} pc;
{{ScratchAccessorsGlsl}}
{{graphFunctions}}

uint clampMaterial(float v) {
    if (!(v >= 0.0)) return 0u;
    if (v >= 65535.0) return 65535u;
    return uint(v + 0.5);
}

shared uint shSubLo;
shared uint shSubHi;
shared uint shLeafLo;
shared uint shLeafHi;
shared uint shFirstChild;
shared uint shFirstValue;
shared uint shNextQueueBase;

void main() {
    uint qIdx = gl_WorkGroupID.x;
    if (qIdx >= scratch.s[2]) return;

    uint b = gl_LocalInvocationID.x;
    if (b == 0u) {
        shSubLo = 0u; shSubHi = 0u;
        shLeafLo = 0u; shLeafHi = 0u;
    }
    barrier();

    uint maxNodes = pc.maskLimits.z;
    uint inQ = (pc.treeCfg.w == 0u ? queueABase(maxNodes) : queueBBase(maxNodes)) + qIdx * 4u;
    uint nodeIndex = scratch.s[inQ + 0u];
    uint parentX = scratch.s[inQ + 1u];
    uint parentY = scratch.s[inQ + 2u];
    uint parentZ = scratch.s[inQ + 3u];

    uint childShift = pc.treeCfg.y;
    uint minLeafShift = pc.treeCfg.z;
    uint blockVoxels = 1u << childShift;
    float step = pc.originStep.w;
    vec3 worldOriginF = pc.originStep.xyz;

    bool slotActive = (b < 32u)
        ? ((pc.maskLimits.x & (1u << b)) != 0u)
        : ((pc.maskLimits.y & (1u << (b - 32u))) != 0u);

    uint vx = parentX + ((b >> 4u) & 3u) * blockVoxels;
    uint vy = parentY + ((b >> 2u) & 3u) * blockVoxels;
    uint vz = parentZ + (b & 3u) * blockVoxels;

    bool doSub = false;
    bool doLeaf = false;
    uint mat = 0u;

    if (slotActive) {
        if (childShift <= minLeafShift || childShift == 0u) {
            float halfOff = float(blockVoxels - 1u) * 0.5 * step;
            vec3 lp = vec3(float(vx) * step + halfOff, float(vy) * step + halfOff, float(vz) * step + halfOff);
            mat = clampMaterial(evalGraphPoint(lp, worldOriginF));
            doLeaf = (mat != 0u);
        } else {
            float extent = float(blockVoxels - 1u) * step;
            float lx0 = float(vx) * step, ly0 = float(vy) * step, lz0 = float(vz) * step;
            vec2 matRange = evalGraphInterval(vec2(lx0, lx0 + extent), vec2(ly0, ly0 + extent), vec2(lz0, lz0 + extent), worldOriginF);
            uint minM = clampMaterial(matRange.x);
            uint maxM = clampMaterial(matRange.y);
            if (minM == maxM && (matRange.y - matRange.x) < 0.5) {
                mat = minM;
                doLeaf = (minM != 0u);
            } else {
                doSub = true;
            }
        }
    }

    if (doSub) {
        if (b < 32u) atomicOr(shSubLo, 1u << b);
        else atomicOr(shSubHi, 1u << (b - 32u));
    }
    if (doLeaf) {
        if (b < 32u) atomicOr(shLeafLo, 1u << b);
        else atomicOr(shLeafHi, 1u << (b - 32u));
    }
    barrier();

    uint subLo = shSubLo, subHi = shSubHi;
    uint leafLo = shLeafLo, leafHi = shLeafHi;

    if (b == 0u) {
        uint subCnt = uint(bitCount(subLo) + bitCount(subHi));
        uint leafCnt = uint(bitCount(leafLo) + bitCount(leafHi));
        shFirstChild = subCnt > 0u ? atomicAdd(scratch.s[0], subCnt) : 0u;
        shFirstValue = leafCnt > 0u ? atomicAdd(scratch.s[1], leafCnt) : 0u;
        shNextQueueBase = subCnt > 0u ? atomicAdd(scratch.s[3], subCnt) : 0u;

        uint tn = tempNodesBase(maxNodes) + nodeIndex * 6u;
        scratch.s[tn + 0u] = subLo;
        scratch.s[tn + 1u] = subHi;
        scratch.s[tn + 2u] = leafLo;
        scratch.s[tn + 3u] = leafHi;
        scratch.s[tn + 4u] = shFirstChild;
        scratch.s[tn + 5u] = shFirstValue;
    }
    barrier();

    if (doLeaf) {
        uint prefix = (b < 32u)
            ? uint(bitCount(leafLo & ((1u << b) - 1u)))
            : uint(bitCount(leafLo) + bitCount(leafHi & ((1u << (b - 32u)) - 1u)));
        scratch.s[tempValuesBase(maxNodes) + shFirstValue + prefix] = mat;
    }

    if (doSub) {
        uint prefix = (b < 32u)
            ? uint(bitCount(subLo & ((1u << b) - 1u)))
            : uint(bitCount(subLo) + bitCount(subHi & ((1u << (b - 32u)) - 1u)));
        uint outQ = (pc.treeCfg.w == 0u ? queueBBase(maxNodes) : queueABase(maxNodes)) + (shNextQueueBase + prefix) * 4u;
        scratch.s[outQ + 0u] = shFirstChild + prefix;
        scratch.s[outQ + 1u] = vx;
        scratch.s[outQ + 2u] = vy;
        scratch.s[outQ + 3u] = vz;
    }
}
""";

    private static string BuildFinalizeGlsl() => $$"""
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0, std430) readonly buffer FrameBuffer { uint dummy[]; } frameBuf;
layout(set = 0, binding = 1, std430) readonly buffer ScratchBuffer { uint s[]; } scratch;
layout(set = 0, binding = 2, std430) writeonly buffer OutputBuffer { uint outWords[]; } outputBuf;
layout(push_constant) uniform Push {
    vec4 originStep;
    uvec4 treeCfg;    // x=levels
    uvec4 maskLimits; // x=rootActiveLo, y=rootActiveHi, z=maxNodes, w=maxValues
    uvec4 subMode;
} pc;
{{ScratchAccessorsGlsl}}

// Magic 'V'=0x56, FormatVersion=1, SizeCode(ushort)=1 -> byte1 = 0x11
uint makeWord0(uint levels, uint kind) {
    return 0x56u | (0x11u << 8u) | ((levels & 0xFFu) << 16u) | (kind << 24u);
}

void main() {
    uint tid = gl_GlobalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * 256u;
    uint maxNodes = pc.maskLimits.z;
    uint nodeCount = scratch.s[0];
    uint valueCount = scratch.s[1];
    uint tnBase = tempNodesBase(maxNodes);
    uint tvBase = tempValuesBase(maxNodes);

    // Detect full-volume collapse when only root node exists:
    if (nodeCount == 1u) {
        uint sLo = scratch.s[tnBase + 0u], sHi = scratch.s[tnBase + 1u];
        uint lLo = scratch.s[tnBase + 2u], lHi = scratch.s[tnBase + 3u];
        if (sLo == 0u && sHi == 0u && lLo == 0u && lHi == 0u) {
            if (tid == 0u) {
                outputBuf.outWords[0] = makeWord0(pc.treeCfg.x, 0u); // Tree64StorageKind.Empty
                outputBuf.outWords[1] = 0u;
                outputBuf.outWords[2] = 0u;
                outputBuf.outWords[3] = 16u;
            }
            return;
        }
        if (sLo == 0u && sHi == 0u && lLo == pc.maskLimits.x && lHi == pc.maskLimits.y && valueCount > 0u) {
            uint v0 = scratch.s[tvBase];
            bool allSame = true;
            for (uint i = 1u; i < valueCount; ++i) {
                if (scratch.s[tvBase + i] != v0) { allSame = false; break; }
            }
            if (allSame) {
                if (tid == 0u) {
                    outputBuf.outWords[0] = makeWord0(pc.treeCfg.x, 1u); // Tree64StorageKind.Uniform
                    outputBuf.outWords[1] = 0u;
                    outputBuf.outWords[2] = 1u;
                    outputBuf.outWords[3] = 16u;
                    outputBuf.outWords[4] = v0 & 0xFFFFu;
                }
                return;
            }
        }
    }

    uint valuesByteOffset = 16u + nodeCount * 24u; // Always 4-byte aligned (alignment of ushort <= 4)
    uint valuesWordOffset = valuesByteOffset >> 2u;

    if (tid == 0u) {
        outputBuf.outWords[0] = makeWord0(pc.treeCfg.x, 2u); // Tree64StorageKind.Tree
        outputBuf.outWords[1] = nodeCount;
        outputBuf.outWords[2] = valueCount;
        outputBuf.outWords[3] = valuesByteOffset;
    }

    uint nodeWords = nodeCount * 6u;
    for (uint i = tid; i < nodeWords; i += stride) {
        outputBuf.outWords[4u + i] = scratch.s[tnBase + i];
    }

    uint packedValueWords = (valueCount + 1u) >> 1u;
    for (uint i = tid; i < packedValueWords; i += stride) {
        uint lo = scratch.s[tvBase + i * 2u] & 0xFFFFu;
        uint hi = (i * 2u + 1u < valueCount) ? (scratch.s[tvBase + i * 2u + 1u] & 0xFFFFu) : 0u;
        outputBuf.outWords[valuesWordOffset + i] = lo | (hi << 16u);
    }
}
""";

    /// <summary>
    /// Binds caller-owned frame (<c>StorageBuffer | TransferDst</c>), scratch (<c>StorageBuffer | IndirectBuffer</c>),
    /// and output (<c>StorageBuffer</c>) buffers.
    /// </summary>
    public Binding Bind(
        Buffer frameBuffer, ulong frameBytes,
        Buffer scratchBuffer, ulong scratchBytes,
        Buffer outputBuffer, ulong outputBytes,
        ulong frameOffset = 0, ulong scratchOffset = 0, ulong outputOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (frameBytes < RequiredFrameBytes)
            throw new ArgumentException($"Frame buffer requires at least {RequiredFrameBytes} bytes.", nameof(frameBytes));

        var layout = _setLayout;
        var alloc = new DescriptorSetAllocateInfo
        {
            SType = StructureType.DescriptorSetAllocateInfo,
            DescriptorPool = _pool,
            DescriptorSetCount = 1,
            PSetLayouts = &layout
        };
        Check(_vk.AllocateDescriptorSets(_device, in alloc, out var set));

        var fInfo = new DescriptorBufferInfo(frameBuffer, frameOffset, RequiredFrameBytes);
        var sInfo = new DescriptorBufferInfo(scratchBuffer, scratchOffset, scratchBytes);
        var oInfo = new DescriptorBufferInfo(outputBuffer, outputOffset, outputBytes);
        WriteDescriptorSet* writes = stackalloc WriteDescriptorSet[3]
        {
            new() { SType = StructureType.WriteDescriptorSet, DstSet = set, DstBinding = 0, DescriptorCount = 1, DescriptorType = DescriptorType.StorageBuffer, PBufferInfo = &fInfo },
            new() { SType = StructureType.WriteDescriptorSet, DstSet = set, DstBinding = 1, DescriptorCount = 1, DescriptorType = DescriptorType.StorageBuffer, PBufferInfo = &sInfo },
            new() { SType = StructureType.WriteDescriptorSet, DstSet = set, DstBinding = 2, DescriptorCount = 1, DescriptorType = DescriptorType.StorageBuffer, PBufferInfo = &oInfo }
        };
        _vk.UpdateDescriptorSets(_device, 3, writes, 0, null);
        return new Binding(this, set, frameBuffer, frameOffset, scratchBuffer, scratchOffset, scratchBytes, outputBytes);
    }

    /// <summary>
    /// Records the complete top-down indirect GPU <c>Tree64&lt;ushort&gt;</c> generation sequence onto <paramref name="cmd"/>.
    /// After execution, the valid encoded byte length of the <c>Tree64&lt;ushort&gt;</c> packet in <c>outputBuffer</c> is
    /// <c>16</c> (when <c>StorageKind == Empty</c>), <c>20</c> (when <c>Uniform</c>), or
    /// <c>AlignUp(valuesByteOffset + valueCount * 2, 4)</c> (when <c>Tree</c>).
    /// </summary>
    public void Record(
        CommandBuffer cmd,
        Binding binding,
        int levels,
        double originX,
        double originY,
        double originZ,
        float step = 1f,
        int minLeafLevel = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(binding);
        ulong needScratch = RequiredScratchBytes(levels, out uint maxNodes, out uint maxValues);
        ulong needOut = RequiredOutputBytes(levels);
        if (binding.ScratchCapacity < needScratch)
            throw new ArgumentException($"Scratch buffer needs {needScratch} bytes for levels={levels}.", nameof(binding));
        if (binding.OutputCapacity < needOut)
            throw new ArgumentException($"Output buffer needs {needOut} bytes for levels={levels}.", nameof(binding));
        if (minLeafLevel < 0 || minLeafLevel > levels)
            throw new ArgumentOutOfRangeException(nameof(minLeafLevel));
        if (!float.IsFinite(step) || step <= 0f)
            throw new ArgumentOutOfRangeException(nameof(step));

        // 1. Upload chunk-relative planetary octave frames inline:
        var ctx = _graph.CreateChunkContext(originX, originY, originZ);
        var gpuFrames = new GpuOctaveFrameStd430[_totalFrameSlots];
        foreach (var (nodeId, firstSlot, cnt) in _frameMap)
        {
            if (cnt == 0) continue;
            var node = _graph.Nodes[nodeId];
            if (node.Op == GraphOp2.Noise2D)
            {
                var arr = ctx.Frames2D[nodeId]!;
                for (int o = 0; o < cnt; o++)
                    gpuFrames[firstSlot + o] = GpuOctaveFrameStd430.From2D(in arr[o], o > 0);
            }
            else
            {
                var arr = ctx.Frames3D[nodeId]!;
                for (int o = 0; o < cnt; o++)
                    gpuFrames[firstSlot + o] = GpuOctaveFrameStd430.From3D(in arr[o], o > 0);
            }
        }

        fixed (GpuOctaveFrameStd430* pFrames = gpuFrames)
        {
            _vk.CmdUpdateBuffer(cmd, binding.FrameBuffer, binding.FrameOffset,
                (ulong)(gpuFrames.Length * sizeof(GpuOctaveFrameStd430)), pFrames);
        }

        Barrier(cmd, PipelineStageFlags.TransferBit, AccessFlags.TransferWriteBit,
            PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit);

        var set = binding.Set;
        _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);

        int rootShift = (levels - 1) & ~1;
        ulong rootMask = (levels & 1) != 0 ? 0x0000_0000_0033_0033UL : ulong.MaxValue;

        var pc = new TreePush
        {
            OriginXf = (float)originX,
            OriginYf = (float)originY,
            OriginZf = (float)originZ,
            Step = step,
            Levels = (uint)levels,
            ChildShift = (uint)rootShift,
            MinLeafShift = (uint)minLeafLevel,
            PingPong = 0u,
            ActiveMaskLo = (uint)rootMask,
            ActiveMaskHi = (uint)(rootMask >> 32),
            MaxNodes = maxNodes,
            MaxValues = maxValues,
            SubMode = 0u
        };

        // 2. Initialize root queue & counters:
        _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _initAndStepPipeline);
        _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
        _vk.CmdDispatch(cmd, 1, 1, 1);

        // 3. Top-down indirect level loop:
        uint pingPong = 0u;
        for (int s = rootShift; s >= 0; s -= 2)
        {
            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.DrawIndirectBit,
                AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit | AccessFlags.IndirectCommandReadBit);

            ulong activeMask = (s == rootShift) ? rootMask : ulong.MaxValue;
            pc.ChildShift = (uint)s;
            pc.PingPong = pingPong;
            pc.ActiveMaskLo = (uint)activeMask;
            pc.ActiveMaskHi = (uint)(activeMask >> 32);

            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _evalLevelPipeline);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
            // IndirectDispatchArgs sits at word 4 = byte offset 16 inside ScratchBuffer:
            _vk.CmdDispatchIndirect(cmd, binding.ScratchBuffer, binding.ScratchOffset + 16ul);

            pingPong ^= 1u;
            if (s <= minLeafLevel || s == 0)
                break;

            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit);

            pc.SubMode = 1u;
            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _initAndStepPipeline);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
            _vk.CmdDispatch(cmd, 1, 1, 1);
        }

        // 4. Finalize exact Tree64<ushort> packet in OutputBuffer:
        Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
            PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit);

        pc.ActiveMaskLo = (uint)rootMask;
        pc.ActiveMaskHi = (uint)(rootMask >> 32);
        _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _finalizePipeline);
        _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
        _vk.CmdDispatch(cmd, 64, 1, 1);

        Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
            PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.FragmentShaderBit | PipelineStageFlags.TransferBit,
            AccessFlags.ShaderReadBit | AccessFlags.TransferReadBit);
    }

    /// <summary>Computes the exact byte slice length of a GPU-written <c>Tree64&lt;ushort&gt;</c> packet from its first 4 header words.</summary>
    public static int ReadEncodedByteLength(ReadOnlySpan<uint> headerWords)
    {
        if (headerWords.Length < 4)
            throw new ArgumentException("At least 4 header words are required.", nameof(headerWords));
        uint kind = headerWords[0] >> 24;
        if (kind == (uint)Tree64StorageKind.Empty) return 16;
        if (kind == (uint)Tree64StorageKind.Uniform) return 20;
        uint valueCount = headerWords[2];
        uint valuesByteOffset = headerWords[3];
        return checked((int)((valuesByteOffset + valueCount * 2u + 3u) & ~3u));
    }

    private void Barrier(
        CommandBuffer cmd,
        PipelineStageFlags srcStage, AccessFlags srcAccess,
        PipelineStageFlags dstStage, AccessFlags dstAccess)
    {
        var b = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = srcAccess,
            DstAccessMask = dstAccess
        };
        _vk.CmdPipelineBarrier(cmd, srcStage, dstStage, 0, 1, in b, 0, null, 0, null);
    }

    private static void Check(Result r)
    {
        if (r != Result.Success) throw new InvalidOperationException($"Vulkan error: {r}");
    }

    /// <summary>Releases Vulkan pipelines and descriptor pool.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_initAndStepPipeline.Handle != 0) _vk.DestroyPipeline(_device, _initAndStepPipeline, null);
        if (_evalLevelPipeline.Handle != 0) _vk.DestroyPipeline(_device, _evalLevelPipeline, null);
        if (_finalizePipeline.Handle != 0) _vk.DestroyPipeline(_device, _finalizePipeline, null);
        if (_layout.Handle != 0) _vk.DestroyPipelineLayout(_device, _layout, null);
        if (_pool.Handle != 0) _vk.DestroyDescriptorPool(_device, _pool, null);
        if (_setLayout.Handle != 0) _vk.DestroyDescriptorSetLayout(_device, _setLayout, null);
    }

    /// <summary>Descriptor binding for <see cref="VulkanTree64Producer"/>.</summary>
    public sealed class Binding : IDisposable
    {
        internal readonly VulkanTree64Producer Owner;
        internal readonly DescriptorSet Set;
        internal readonly Buffer FrameBuffer;
        internal readonly ulong FrameOffset;
        internal readonly Buffer ScratchBuffer;
        internal readonly ulong ScratchOffset;
        internal readonly ulong ScratchCapacity;
        internal readonly ulong OutputCapacity;
        private bool _disposed;

        internal Binding(
            VulkanTree64Producer owner, DescriptorSet set,
            Buffer frameBuffer, ulong frameOffset,
            Buffer scratchBuffer, ulong scratchOffset, ulong scratchCapacity,
            ulong outputCapacity)
        {
            Owner = owner; Set = set;
            FrameBuffer = frameBuffer; FrameOffset = frameOffset;
            ScratchBuffer = scratchBuffer; ScratchOffset = scratchOffset; ScratchCapacity = scratchCapacity;
            OutputCapacity = outputCapacity;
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
