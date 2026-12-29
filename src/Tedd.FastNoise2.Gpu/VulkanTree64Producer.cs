using System;
using System.Buffers;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Silk.NET.Vulkan;
using Tedd.FastNoise2.Internal;
using Tedd.FastNoise2.Procedural;
using Tedd.Voxtree;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace Tedd.FastNoise2.Gpu;

/// <summary>Per-chunk generation request for <see cref="VulkanTree64Producer.RecordBatch"/>.</summary>
public readonly record struct Tree64ChunkRequest(
    double OriginX,
    double OriginY,
    double OriginZ,
    float Step = 1f,
    int MinLeafLevel = 0);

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
    private readonly CompiledGraph2 _materialGraph;
    private readonly Tree64FormatVersion _formatVersion;
    private readonly int _totalOriginSlots;
    private DescriptorSetLayout _setLayout;
    private DescriptorPool _pool;
    private PipelineLayout _layout;
    private Pipeline _initAndStepPipeline;
    private Pipeline _evalLevelPipeline;
    private Pipeline _collapseLevelPipeline;
    private Pipeline _compactLevelPipeline;
    private Pipeline _finalizePipeline;
    private bool _disposed;

    /// <summary>Gets the binary wire format version emitted by this producer (<see cref="Tree64FormatVersion.V1"/> or <see cref="Tree64FormatVersion.V2"/>).</summary>
    public Tree64FormatVersion FormatVersion => _formatVersion;

    [InlineArray(32)]
    private struct OriginInline32
    {
        private OctaveOrigin _element0;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct TreePush
    {
        public float OriginXf, OriginYf, OriginZf, Step;
        public uint Levels, ChildShift, MinLeafShift, PingPong; // PingPong: 0 = read QueueA/write QueueB, 1 = read QueueB/write QueueA
        public uint ActiveMaskLo, ActiveMaskHi, MaxNodes, MaxValues;
        public uint SubMode, DepthIdx, Pad2, Pad3; // SubMode: 0=init, 1=advanceEval
    }

    /// <summary>Compiles the specialized top-down GPU <see cref="Tree64{T}"/> compute pipelines for <paramref name="materialGraph"/> emitting Binary Format v1.</summary>
    public VulkanTree64Producer(Vk vk, Device device, CompiledGraph2 materialGraph, uint maxBindings = 128)
        : this(vk, device, materialGraph, Tree64FormatVersion.V1, maxBindings)
    {
    }

    /// <summary>Compiles the specialized top-down GPU <see cref="Tree64{T}"/> compute pipelines for <paramref name="materialGraph"/> emitting the requested binary wire format (<see cref="Tree64FormatVersion.V1"/> or <see cref="Tree64FormatVersion.V2"/>).</summary>
    public VulkanTree64Producer(
        Vk vk,
        Device device,
        CompiledGraph2 materialGraph,
        Tree64FormatVersion formatVersion,
        uint maxBindings = 128)
    {
        ArgumentNullException.ThrowIfNull(vk);
        ArgumentNullException.ThrowIfNull(materialGraph);
        if (materialGraph.InputCount > 3 || materialGraph.OutputCount != 1)
            throw new ArgumentException("Material graph must take at most 3 inputs (X, Y, Z) and return 1 material output.");
        if (formatVersion is not (Tree64FormatVersion.V1 or Tree64FormatVersion.V2))
            throw new ArgumentOutOfRangeException(nameof(formatVersion), formatVersion, "Format version must be V1 or V2.");

        _vk = vk;
        _device = device;
        _materialGraph = materialGraph;
        _formatVersion = formatVersion;
        bool isV2 = formatVersion == Tree64FormatVersion.V2;

        string graphGlsl = FastNoise2GlslGenerator.GenerateGraphFunctions(materialGraph, out _totalOriginSlots);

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

            _initAndStepPipeline = BuildPipeline(BuildInitAndStepGlsl(isV2), isV2 ? "fn2_tree64_step_v2.comp" : "fn2_tree64_step.comp");
            _evalLevelPipeline = BuildPipeline(BuildEvalLevelGlsl(graphGlsl), "fn2_tree64_eval.comp");
            _collapseLevelPipeline = BuildPipeline(BuildCollapseLevelGlsl(), "fn2_tree64_collapse.comp");
            _compactLevelPipeline = BuildPipeline(BuildCompactLevelGlsl(isV2), isV2 ? "fn2_tree64_compact_v2.comp" : "fn2_tree64_compact.comp");
            _finalizePipeline = BuildPipeline(isV2 ? BuildFinalizeV2Glsl() : BuildFinalizeGlsl(), isV2 ? "fn2_tree64_pack_v2.comp" : "fn2_tree64_pack.comp");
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
        string g = FastNoise2GlslGenerator.GenerateGraphFunctions(materialGraph, out _);
        return BuildEvalLevelGlsl(g);
    }

    /// <summary>Bytes required for the compact per-dispatch octave origin buffer (32 bytes per octave).</summary>
    public ulong RequiredFrameBytes => (ulong)(_totalOriginSlots * sizeof(OctaveOrigin));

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
        // [0..31] = 32 header words (128B; IndirectDispatchArgs lives at byte offset 16 = word 4!)
        // QueueA: maxNodes * 4 words
        // QueueB: maxNodes * 4 words
        // TempNodes: maxNodes * 6 words
        // NodeStatus: maxNodes * 1 word (0=Live, 1=Empty, 2|(mat<<2)=Uniform)
        // OutNodeMap: maxNodes * 1 word
        // CompactNodes: maxNodes * 6 words
        // TempValues: maxValues * 1 word
        // CompactValues: maxValues * 1 word
        ulong totalWords = 32ul + (ulong)maxNodes * 22ul + (ulong)maxValues * 2ul;
        return checked(totalWords * sizeof(uint));
    }

    /// <summary>Upper-bound output capacity in bytes for the resulting <c>Tree64&lt;ushort&gt;</c> Format v1 packet.</summary>
    public static ulong RequiredOutputBytes(int levels) => (ulong)Tree64<ushort>.GetMaximumSize(levels);

    /// <summary>Upper-bound output capacity in bytes for the resulting <c>Tree64&lt;ushort&gt;</c> packet in the specified wire format.</summary>
    public static ulong RequiredOutputBytes(int levels, Tree64FormatVersion formatVersion)
    {
        ulong v1 = (ulong)Tree64<ushort>.GetMaximumSize(levels);
        return formatVersion == Tree64FormatVersion.V2 ? v1 + 64ul : v1;
    }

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
// [0]=nodeCount, [1]=valueCount, [2]=curQueueCount, [3]=nextQueueCount,
// [4..6]=indirectEvalXYZ (byte offset 16), [7]=outNodeCount (V2: outInternalCount),
// [8]=outValueCount, [9]=outLeafCount (V2 only),
// [12..15]=levelStart[0..3],
// [16..27]=4 pre-baked VkDispatchIndirectCommand structs (levelCount[d], 1, 1) at byte offsets 64 + d*12
uint queueABase(uint maxNodes) { return 32u; }
uint queueBBase(uint maxNodes) { return 32u + maxNodes * 4u; }
uint tempNodesBase(uint maxNodes) { return 32u + maxNodes * 8u; }
uint nodeStatusBase(uint maxNodes) { return 32u + maxNodes * 14u; }
uint outNodeMapBase(uint maxNodes) { return 32u + maxNodes * 15u; }
uint compactNodesBase(uint maxNodes) { return 32u + maxNodes * 16u; }
uint tempValuesBase(uint maxNodes) { return 32u + maxNodes * 22u; }
uint compactValuesBase(uint maxNodes, uint maxValues) { return 32u + maxNodes * 22u + maxValues; }

uint popcntPrefix64(uint lo, uint hi, uint bit) {
    uint loMask = (bit < 32u) ? ((1u << bit) - 1u) : 0xFFFFFFFFu;
    uint hiMask = (bit < 32u) ? 0u : ((1u << (bit - 32u)) - 1u);
    return uint(bitCount(lo & loMask) + bitCount(hi & hiMask));
}
""";

    private static string BuildInitAndStepGlsl(bool isV2) => $$"""
#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer FrameBuffer { uint dummy[]; } frameBuf;
layout(set = 0, binding = 1, std430) buffer ScratchBuffer { uint s[]; } scratch;
layout(set = 0, binding = 2, std430) buffer OutputBuffer { uint outWords[]; } outputBuf;
layout(push_constant) uniform Push {
    vec4 originStep;
    uvec4 treeCfg;   // x=levels, y=childShift, z=minLeafShift, w=pingPong
    uvec4 maskLimits;// x=activeLo, y=activeHi, z=maxNodes, w=maxValues
    uvec4 subMode;   // x=mode (0=init, 1=advanceEval), y=depthIdx
} pc;
{{ScratchAccessorsGlsl}}
void main() {
    uint maxNodes = pc.maskLimits.z;
    if (pc.subMode.x == 0u) {
        scratch.s[0] = 1u; // nodeCount = 1 (root is node 0)
        scratch.s[1] = 0u; // valueCount = 0
        scratch.s[2] = 1u; // curQueueCount = 1
        scratch.s[3] = 0u; // nextQueueCount = 0
        scratch.s[4] = 1u; // indirectEval X
        scratch.s[5] = 1u;
        scratch.s[6] = 1u;
        {{(isV2
            ? """
        bool rootIsLeaf = (pc.treeCfg.y == 0u);
        scratch.s[7] = rootIsLeaf ? 0u : 1u; // outInternalCount
        scratch.s[8] = 0u;                   // outValueCount
        scratch.s[9] = rootIsLeaf ? 1u : 0u; // outLeafCount
"""
            : """
        scratch.s[7] = 1u; // outNodeCount starts at 1 (root maps to 0 if Live)
        scratch.s[8] = 0u; // outValueCount
        scratch.s[9] = 0u;
""")}}
        scratch.s[12] = 0u; scratch.s[13] = 0u; scratch.s[14] = 0u; scratch.s[15] = 0u;
        // Pre-baked VkDispatchIndirectCommand structs for depths 0..3:
        scratch.s[16] = 1u; scratch.s[17] = 1u; scratch.s[18] = 1u;
        scratch.s[19] = 0u; scratch.s[20] = 1u; scratch.s[21] = 1u;
        scratch.s[22] = 0u; scratch.s[23] = 1u; scratch.s[24] = 1u;
        scratch.s[25] = 0u; scratch.s[26] = 1u; scratch.s[27] = 1u;
        scratch.s[outNodeMapBase(maxNodes) + 0u] = 0u;
        uint qa = queueABase(maxNodes);
        scratch.s[qa + 0u] = 0u;
        scratch.s[qa + 1u] = 0u;
        scratch.s[qa + 2u] = 0u;
        scratch.s[qa + 3u] = 0u;
    } else {
        uint d = pc.subMode.y;
        uint nextCnt = scratch.s[3];
        uint nextStart = scratch.s[12u + d] + scratch.s[16u + d * 3u];
        scratch.s[12u + d + 1u] = nextStart;
        scratch.s[16u + (d + 1u) * 3u] = nextCnt;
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
layout(set = 0, binding = 0, std430) readonly buffer FrameBuffer { Fn2OctaveOrigin origins[]; } frameBuf;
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
shared uint shMinMat;
shared uint shMaxMat;
shared uint shNodeStatus;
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
        shMinMat = 0xFFFFFFFFu;
        shMaxMat = 0u;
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
        atomicMin(shMinMat, mat);
        atomicMax(shMaxMat, mat);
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
        uint status = 0u;
        if ((subLo | subHi) == 0u) {
            if (shMaxMat == 0u) {
                status = 1u; // Empty: all active slots are air
            } else if (shMinMat == shMaxMat) {
                status = 2u | (shMinMat << 2u); // Uniform: all active slots share one non-zero material
            }
        }
        shNodeStatus = status;
        scratch.s[nodeStatusBase(maxNodes) + nodeIndex] = status;

        if (status == 0u) {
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
    }
    barrier();

    if (shNodeStatus != 0u) return;

    if (doLeaf) {
        uint prefix = popcntPrefix64(leafLo, leafHi, b);
        scratch.s[tempValuesBase(maxNodes) + shFirstValue + prefix] = mat;
    }

    if (doSub) {
        uint prefix = popcntPrefix64(subLo, subHi, b);
        uint outQ = (pc.treeCfg.w == 0u ? queueBBase(maxNodes) : queueABase(maxNodes)) + (shNextQueueBase + prefix) * 4u;
        scratch.s[outQ + 0u] = shFirstChild + prefix;
        scratch.s[outQ + 1u] = vx;
        scratch.s[outQ + 2u] = vy;
        scratch.s[outQ + 3u] = vz;
    }
}
""";

    private static string BuildCollapseLevelGlsl() => $$"""
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) readonly buffer FrameBuffer { uint dummy[]; } frameBuf;
layout(set = 0, binding = 1, std430) buffer ScratchBuffer { uint s[]; } scratch;
layout(set = 0, binding = 2, std430) buffer OutputBuffer { uint outWords[]; } outputBuf;
layout(push_constant) uniform Push {
    vec4 originStep;
    uvec4 treeCfg;    // x=levels
    uvec4 maskLimits; // x=activeLo, y=activeHi, z=maxNodes, w=maxValues
    uvec4 subMode;    // y=depthIdx
} pc;
{{ScratchAccessorsGlsl}}

shared uint shAnyLiveSub;
shared uint shMinMat;
shared uint shMaxMat;

void main() {
    uint d = pc.subMode.y;
    uint levelCnt = scratch.s[16u + d * 3u];
    if (gl_WorkGroupID.x >= levelCnt) return;

    uint maxNodes = pc.maskLimits.z;
    uint nodeIdx = scratch.s[12u + d] + gl_WorkGroupID.x;
    if (scratch.s[nodeStatusBase(maxNodes) + nodeIdx] != 0u) return;

    uint tn = tempNodesBase(maxNodes) + nodeIdx * 6u;
    uint oldSubLo = scratch.s[tn + 0u];
    uint oldSubHi = scratch.s[tn + 1u];
    if ((oldSubLo | oldSubHi) == 0u) return;

    uint b = gl_LocalInvocationID.x;
    if (b == 0u) {
        shAnyLiveSub = 0u;
        shMinMat = 0xFFFFFFFFu;
        shMaxMat = 0u;
    }
    barrier();

    bool slotActive = (b < 32u)
        ? ((pc.maskLimits.x & (1u << b)) != 0u)
        : ((pc.maskLimits.y & (1u << (b - 32u))) != 0u);

    if (slotActive) {
        uint bitMask = 1u << (b & 31u);
        bool isSub = ((b < 32u ? oldSubLo : oldSubHi) & bitMask) != 0u;
        uint mat = 0u;
        if (isSub) {
            uint oldFirstChild = scratch.s[tn + 4u];
            uint childIdx = oldFirstChild + popcntPrefix64(oldSubLo, oldSubHi, b);
            uint cst = scratch.s[nodeStatusBase(maxNodes) + childIdx];
            if (cst == 0u) {
                shAnyLiveSub = 1u;
            } else if ((cst & 3u) == 2u) {
                mat = cst >> 2u;
            }
        } else {
            uint oldLeafLo = scratch.s[tn + 2u];
            uint oldLeafHi = scratch.s[tn + 3u];
            if (((b < 32u ? oldLeafLo : oldLeafHi) & bitMask) != 0u) {
                uint oldFirstVal = scratch.s[tn + 5u];
                mat = scratch.s[tempValuesBase(maxNodes) + oldFirstVal + popcntPrefix64(oldLeafLo, oldLeafHi, b)];
            }
        }
        atomicMin(shMinMat, mat);
        atomicMax(shMaxMat, mat);
    }
    barrier();

    if (b == 0u && shAnyLiveSub == 0u) {
        uint collapsed = 0u;
        if (shMaxMat == 0u) {
            collapsed = 1u;
        } else if (shMinMat == shMaxMat) {
            collapsed = 2u | (shMinMat << 2u);
        }
        if (collapsed != 0u) {
            scratch.s[nodeStatusBase(maxNodes) + nodeIdx] = collapsed;
            if (d == 0u) {
                // Root collapsed completely: zero out compact indirect counts so compactLevel(1..3) skip immediately!
                scratch.s[7] = 0u;
                scratch.s[9] = 0u;
                scratch.s[19] = 0u;
                scratch.s[22] = 0u;
                scratch.s[25] = 0u;
            }
        }
    }
}
""";

    private static string BuildCompactLevelGlsl(bool isV2) => $$"""
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) readonly buffer FrameBuffer { uint dummy[]; } frameBuf;
layout(set = 0, binding = 1, std430) buffer ScratchBuffer { uint s[]; } scratch;
layout(set = 0, binding = 2, std430) buffer OutputBuffer { uint outWords[]; } outputBuf;
layout(push_constant) uniform Push {
    vec4 originStep;
    uvec4 treeCfg;    // x=levels, y=childShift
    uvec4 maskLimits; // x=activeLo, y=activeHi, z=maxNodes, w=maxValues
    uvec4 subMode;    // y=depthIdx
} pc;
{{ScratchAccessorsGlsl}}

shared uint shNewSubLo;
shared uint shNewSubHi;
shared uint shNewLeafLo;
shared uint shNewLeafHi;
shared uint shNewFirstChild;
shared uint shNewFirstVal;

void main() {
    uint d = pc.subMode.y;
    uint levelCnt = scratch.s[16u + d * 3u];
    if (gl_WorkGroupID.x >= levelCnt) return;

    uint maxNodes = pc.maskLimits.z;
    uint maxValues = pc.maskLimits.w;
    uint nodeIdx = scratch.s[12u + d] + gl_WorkGroupID.x;
    if (scratch.s[nodeStatusBase(maxNodes) + nodeIdx] != 0u) return;

    uint b = gl_LocalInvocationID.x;
    if (b == 0u) {
        shNewSubLo = 0u; shNewSubHi = 0u;
        shNewLeafLo = 0u; shNewLeafHi = 0u;
    }
    barrier();

    uint tn = tempNodesBase(maxNodes) + nodeIdx * 6u;
    uint oldSubLo = scratch.s[tn + 0u];
    uint oldSubHi = scratch.s[tn + 1u];
    uint oldLeafLo = scratch.s[tn + 2u];
    uint oldLeafHi = scratch.s[tn + 3u];
    uint oldFirstChild = scratch.s[tn + 4u];
    uint oldFirstVal = scratch.s[tn + 5u];

    uint bitMask = 1u << (b & 31u);
    bool isOldSub = ((b < 32u ? oldSubLo : oldSubHi) & bitMask) != 0u;
    bool isOldLeaf = ((b < 32u ? oldLeafLo : oldLeafHi) & bitMask) != 0u;

    bool newSub = false;
    bool newLeaf = false;
    uint mat = 0u;
    uint oldChildIdx = 0u;

    if (isOldSub) {
        oldChildIdx = oldFirstChild + popcntPrefix64(oldSubLo, oldSubHi, b);
        uint cst = scratch.s[nodeStatusBase(maxNodes) + oldChildIdx];
        if (cst == 0u) {
            newSub = true;
        } else if ((cst & 3u) == 2u) {
            newLeaf = true;
            mat = cst >> 2u;
        }
    } else if (isOldLeaf) {
        newLeaf = true;
        mat = scratch.s[tempValuesBase(maxNodes) + oldFirstVal + popcntPrefix64(oldLeafLo, oldLeafHi, b)];
    }

    if (newSub) {
        if (b < 32u) atomicOr(shNewSubLo, bitMask);
        else atomicOr(shNewSubHi, bitMask);
    }
    if (newLeaf) {
        if (b < 32u) atomicOr(shNewLeafLo, bitMask);
        else atomicOr(shNewLeafHi, bitMask);
    }
    barrier();

    uint nSubLo = shNewSubLo, nSubHi = shNewSubHi;
    uint nLeafLo = shNewLeafLo, nLeafHi = shNewLeafHi;

    if (b == 0u) {
        uint subCnt = uint(bitCount(nSubLo) + bitCount(nSubHi));
        uint leafCnt = uint(bitCount(nLeafLo) + bitCount(nLeafHi));
        {{(isV2
            ? """
        uint childShift = pc.treeCfg.y;
        uint outIdx = scratch.s[outNodeMapBase(maxNodes) + nodeIdx];
        shNewFirstVal = leafCnt > 0u ? atomicAdd(scratch.s[8], leafCnt) : 0u;
        if (childShift == 0u) {
            shNewFirstChild = 0u;
            // Store V2 leaf nodes backward in compactNodes (strictly disjoint from forward internals: internalCount + leafCount <= maxNodes)
            uint cn = compactNodesBase(maxNodes) + (maxNodes - 1u - outIdx) * 6u;
            scratch.s[cn + 0u] = nLeafLo;
            scratch.s[cn + 1u] = nLeafHi;
            scratch.s[cn + 2u] = shNewFirstVal;
            scratch.s[cn + 3u] = leafCnt;
        } else {
            // Children of childShift==2 are V2 leaves (counter s[9]); higher levels are V2 internals (counter s[7]).
            uint childCounterIdx = (childShift == 2u) ? 9u : 7u;
            shNewFirstChild = subCnt > 0u ? atomicAdd(scratch.s[childCounterIdx], subCnt) : 0u;
            uint cn = compactNodesBase(maxNodes) + outIdx * 6u;
            scratch.s[cn + 0u] = nSubLo;
            scratch.s[cn + 1u] = nSubHi;
            scratch.s[cn + 2u] = nLeafLo;
            scratch.s[cn + 3u] = nLeafHi;
            scratch.s[cn + 4u] = shNewFirstChild;
            scratch.s[cn + 5u] = shNewFirstVal;
        }
"""
            : """
        shNewFirstChild = subCnt > 0u ? atomicAdd(scratch.s[7], subCnt) : 0u;
        shNewFirstVal = leafCnt > 0u ? atomicAdd(scratch.s[8], leafCnt) : 0u;

        uint outIdx = scratch.s[outNodeMapBase(maxNodes) + nodeIdx];
        uint cn = compactNodesBase(maxNodes) + outIdx * 6u;
        scratch.s[cn + 0u] = nSubLo;
        scratch.s[cn + 1u] = nSubHi;
        scratch.s[cn + 2u] = nLeafLo;
        scratch.s[cn + 3u] = nLeafHi;
        scratch.s[cn + 4u] = shNewFirstChild;
        scratch.s[cn + 5u] = shNewFirstVal;
""")}}
    }
    barrier();

    if (newLeaf) {
        uint lPref = popcntPrefix64(nLeafLo, nLeafHi, b);
        scratch.s[compactValuesBase(maxNodes, maxValues) + shNewFirstVal + lPref] = mat;
    }

    if (newSub) {
        uint sPref = popcntPrefix64(nSubLo, nSubHi, b);
        scratch.s[outNodeMapBase(maxNodes) + oldChildIdx] = shNewFirstChild + sPref;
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
    uint maxValues = pc.maskLimits.w;
    uint rootSt = scratch.s[nodeStatusBase(maxNodes) + 0u];

    if (rootSt == 1u) {
        if (tid == 0u) {
            outputBuf.outWords[0] = makeWord0(pc.treeCfg.x, 0u); // Tree64StorageKind.Empty
            outputBuf.outWords[1] = 0u;
            outputBuf.outWords[2] = 0u;
            outputBuf.outWords[3] = 16u;
        }
        return;
    }
    if ((rootSt & 3u) == 2u) {
        if (tid == 0u) {
            outputBuf.outWords[0] = makeWord0(pc.treeCfg.x, 1u); // Tree64StorageKind.Uniform
            outputBuf.outWords[1] = 0u;
            outputBuf.outWords[2] = 1u;
            outputBuf.outWords[3] = 16u;
            outputBuf.outWords[4] = (rootSt >> 2u) & 0xFFFFu;
        }
        return;
    }

    uint nodeCount = scratch.s[7];
    uint valueCount = scratch.s[8];
    uint cnBase = compactNodesBase(maxNodes);
    uint cvBase = compactValuesBase(maxNodes, maxValues);
    uint valuesByteOffset = 16u + nodeCount * 24u;
    uint valuesWordOffset = valuesByteOffset >> 2u;

    if (tid == 0u) {
        outputBuf.outWords[0] = makeWord0(pc.treeCfg.x, 2u); // Tree64StorageKind.Tree
        outputBuf.outWords[1] = nodeCount;
        outputBuf.outWords[2] = valueCount;
        outputBuf.outWords[3] = valuesByteOffset;
    }

    uint nodeWords = nodeCount * 6u;
    for (uint i = tid; i < nodeWords; i += stride) {
        outputBuf.outWords[4u + i] = scratch.s[cnBase + i];
    }

    uint packedValueWords = (valueCount + 1u) >> 1u;
    for (uint i = tid; i < packedValueWords; i += stride) {
        uint lo = scratch.s[cvBase + i * 2u] & 0xFFFFu;
        uint hi = (i * 2u + 1u < valueCount) ? (scratch.s[cvBase + i * 2u + 1u] & 0xFFFFu) : 0u;
        outputBuf.outWords[valuesWordOffset + i] = lo | (hi << 16u);
    }
}
""";

    private static string BuildFinalizeV2Glsl() => $$"""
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

// Magic 'V'=0x56, FormatVersion=2 (low nibble), SizeCode(ushort)=1 (high nibble) -> byte1 = 0x12
uint makeWord0V2(uint levels, uint kind) {
    return 0x56u | (0x12u << 8u) | ((levels & 0xFFu) << 16u) | (kind << 24u);
}

void main() {
    uint tid = gl_GlobalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * 256u;
    uint maxNodes = pc.maskLimits.z;
    uint maxValues = pc.maskLimits.w;
    uint rootSt = scratch.s[nodeStatusBase(maxNodes) + 0u];

    if (rootSt == 1u) {
        if (tid == 0u) {
            outputBuf.outWords[0] = makeWord0V2(pc.treeCfg.x, 0u); // Tree64StorageKind.Empty
            outputBuf.outWords[1] = 0u;
            outputBuf.outWords[2] = 0u;
            outputBuf.outWords[3] = 32u;
            outputBuf.outWords[4] = 0u;
            outputBuf.outWords[5] = 32u;
            outputBuf.outWords[6] = 0u;
            outputBuf.outWords[7] = 0u;
        }
        return;
    }
    if ((rootSt & 3u) == 2u) {
        if (tid == 0u) {
            outputBuf.outWords[0] = makeWord0V2(pc.treeCfg.x, 1u); // Tree64StorageKind.Uniform
            outputBuf.outWords[1] = 0u;
            outputBuf.outWords[2] = 1u;
            outputBuf.outWords[3] = 32u;
            outputBuf.outWords[4] = 0u;
            outputBuf.outWords[5] = 32u;
            outputBuf.outWords[6] = 0u;
            outputBuf.outWords[7] = 0u;
            outputBuf.outWords[8] = (rootSt >> 2u) & 0xFFFFu;
        }
        return;
    }

    uint internalCount = scratch.s[7];
    uint valueCount = scratch.s[8];
    uint leafCount = scratch.s[9];
    uint cnBase = compactNodesBase(maxNodes);
    uint cvBase = compactValuesBase(maxNodes, maxValues);
    uint leafNodesByteOffset = 32u + internalCount * 32u;
    uint valuesByteOffset = leafNodesByteOffset + leafCount * 16u;
    uint leafWordBase = leafNodesByteOffset >> 2u;
    uint valuesWordOffset = valuesByteOffset >> 2u;

    if (tid == 0u) {
        outputBuf.outWords[0] = makeWord0V2(pc.treeCfg.x, 2u); // Tree64StorageKind.Tree
        outputBuf.outWords[1] = internalCount;
        outputBuf.outWords[2] = valueCount;
        outputBuf.outWords[3] = valuesByteOffset;
        outputBuf.outWords[4] = leafCount;
        outputBuf.outWords[5] = leafNodesByteOffset;
        outputBuf.outWords[6] = 0u;
        outputBuf.outWords[7] = 0u;
    }

    // Emit 32-byte (8-word) cache-line-aligned internal nodes:
    for (uint n = tid; n < internalCount; n += stride) {
        uint src = cnBase + n * 6u;
        uint dst = 8u + n * 8u;
        outputBuf.outWords[dst + 0u] = scratch.s[src + 0u];
        outputBuf.outWords[dst + 1u] = scratch.s[src + 1u];
        outputBuf.outWords[dst + 2u] = scratch.s[src + 2u];
        outputBuf.outWords[dst + 3u] = scratch.s[src + 3u];
        outputBuf.outWords[dst + 4u] = scratch.s[src + 4u];
        outputBuf.outWords[dst + 5u] = scratch.s[src + 5u];
        outputBuf.outWords[dst + 6u] = 0u;
        outputBuf.outWords[dst + 7u] = 0u;
    }

    // Emit 16-byte (4-word) cache-line-aligned leaf nodes (read from backward scratch slots):
    for (uint l = tid; l < leafCount; l += stride) {
        uint src = cnBase + (maxNodes - 1u - l) * 6u;
        uint dst = leafWordBase + l * 4u;
        outputBuf.outWords[dst + 0u] = scratch.s[src + 0u];
        outputBuf.outWords[dst + 1u] = scratch.s[src + 1u];
        outputBuf.outWords[dst + 2u] = scratch.s[src + 2u];
        outputBuf.outWords[dst + 3u] = scratch.s[src + 3u];
    }

    uint packedValueWords = (valueCount + 1u) >> 1u;
    for (uint i = tid; i < packedValueWords; i += stride) {
        uint lo = scratch.s[cvBase + i * 2u] & 0xFFFFu;
        uint hi = (i * 2u + 1u < valueCount) ? (scratch.s[cvBase + i * 2u + 1u] & 0xFFFFu) : 0u;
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

    [DoesNotReturn]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowScratchTooSmall(ulong needScratch, int levels) =>
        throw new ArgumentException($"Scratch buffer needs {needScratch} bytes for levels={levels}.", "binding");

    [DoesNotReturn]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowOutputTooSmall(ulong needOut, int levels) =>
        throw new ArgumentException($"Output buffer needs {needOut} bytes for levels={levels}.", "binding");

    [DoesNotReturn]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowArgOutOfRange(string paramName) =>
        throw new ArgumentOutOfRangeException(paramName);

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void UploadOriginsInline(CommandBuffer cmd, Binding binding, int originSlots, double originX, double originY, double originZ)
    {
        Unsafe.SkipInit(out OriginInline32 inlineBuf);
        Span<OctaveOrigin> used = ((Span<OctaveOrigin>)inlineBuf)[..originSlots];
        if (_materialGraph.TotalOctaveCount > 0)
            _materialGraph.FillOctaveOrigins(originX, originY, originZ, used);
        else
            used[0] = default;
        fixed (OctaveOrigin* pOrigins = used)
        {
            _vk.CmdUpdateBuffer(cmd, binding.FrameBuffer, binding.FrameOffset,
                (ulong)(originSlots * sizeof(OctaveOrigin)), pOrigins);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void UploadOriginsPooled(CommandBuffer cmd, Binding binding, int originSlots, double originX, double originY, double originZ)
    {
        OctaveOrigin[] rented = ArrayPool<OctaveOrigin>.Shared.Rent(originSlots);
        try
        {
            Span<OctaveOrigin> used = rented.AsSpan(0, originSlots);
            if (_materialGraph.TotalOctaveCount > 0)
                _materialGraph.FillOctaveOrigins(originX, originY, originZ, used);
            else
                used[0] = default;
            fixed (OctaveOrigin* pOrigins = used)
            {
                _vk.CmdUpdateBuffer(cmd, binding.FrameBuffer, binding.FrameOffset,
                    (ulong)(originSlots * sizeof(OctaveOrigin)), pOrigins);
            }
        }
        finally
        {
            ArrayPool<OctaveOrigin>.Shared.Return(rented);
        }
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
        ulong needOut = RequiredOutputBytes(levels, _formatVersion);
        if (binding.ScratchCapacity < needScratch)
            ThrowScratchTooSmall(needScratch, levels);
        if (binding.OutputCapacity < needOut)
            ThrowOutputTooSmall(needOut, levels);
        if ((uint)minLeafLevel > (uint)levels)
            ThrowArgOutOfRange(nameof(minLeafLevel));
        if (!float.IsFinite(step) || step <= 0f)
            ThrowArgOutOfRange(nameof(step));

        // 1. Upload compact 32-byte chunk-relative planetary octave origins inline with ZERO heap allocations:
        int originSlots = _totalOriginSlots;
        if (originSlots <= 32)
            UploadOriginsInline(cmd, binding, originSlots, originX, originY, originZ);
        else
            UploadOriginsPooled(cmd, binding, originSlots, originX, originY, originZ);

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

        // 3. Top-down indirect level evaluation:
        uint pingPong = 0u;
        int maxDepth = 0;
        for (int d = 0, s = rootShift; s >= 0; d++, s -= 2)
        {
            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.DrawIndirectBit,
                AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit | AccessFlags.IndirectCommandReadBit);

            ulong activeMask = (s == rootShift) ? rootMask : ulong.MaxValue;
            pc.ChildShift = (uint)s;
            pc.PingPong = pingPong;
            pc.ActiveMaskLo = (uint)activeMask;
            pc.ActiveMaskHi = (uint)(activeMask >> 32);
            pc.DepthIdx = (uint)d;

            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _evalLevelPipeline);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
            if (d == 0)
                _vk.CmdDispatch(cmd, 1, 1, 1);
            else
                _vk.CmdDispatchIndirect(cmd, binding.ScratchBuffer, binding.ScratchOffset + 16ul);

            maxDepth = d;
            pingPong ^= 1u;
            if (s <= minLeafLevel || s == 0)
                break;

            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit);

            pc.SubMode = 1u; // advanceEval
            pc.DepthIdx = (uint)d;
            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _initAndStepPipeline);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
            _vk.CmdDispatch(cmd, 1, 1, 1);
        }

        // 4. Bottom-up empty & uniform collapse (deepestParent .. 0) using pre-baked indirect structs (0 prep dispatches!):
        for (int d = maxDepth - 1; d >= 0; d--)
        {
            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.DrawIndirectBit,
                AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit | AccessFlags.IndirectCommandReadBit);

            ulong activeMask = (d == 0) ? rootMask : ulong.MaxValue;
            pc.ActiveMaskLo = (uint)activeMask;
            pc.ActiveMaskHi = (uint)(activeMask >> 32);
            pc.DepthIdx = (uint)d;
            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _collapseLevelPipeline);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
            if (d == 0)
                _vk.CmdDispatch(cmd, 1, 1, 1);
            else
                _vk.CmdDispatchIndirect(cmd, binding.ScratchBuffer, binding.ScratchOffset + 64ul + (ulong)d * 12ul);
        }

        // 5. Top-down live node & value compaction (0 .. maxDepth) using pre-baked indirect structs (0 prep dispatches!):
        for (int d = 0; d <= maxDepth; d++)
        {
            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.DrawIndirectBit,
                AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit | AccessFlags.IndirectCommandReadBit);

            pc.ChildShift = (uint)(rootShift - d * 2);
            pc.DepthIdx = (uint)d;
            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _compactLevelPipeline);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
            if (d == 0)
                _vk.CmdDispatch(cmd, 1, 1, 1);
            else
                _vk.CmdDispatchIndirect(cmd, binding.ScratchBuffer, binding.ScratchOffset + 64ul + (ulong)d * 12ul);
        }

        // 6. Finalize exact compacted Tree64<ushort> packet in OutputBuffer:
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

    /// <summary>
    /// Records a wave-batched multi-chunk GPU <c>Tree64&lt;ushort&gt;</c> generation sequence across all chunks in
    /// <paramref name="requests"/>, interleaving all chunks per tree level so the entire wave shares a single
    /// pipeline bind and single GPU barrier per depth and saturates all GPU compute units concurrently.
    /// </summary>
    public void RecordBatch(
        CommandBuffer cmd,
        ReadOnlySpan<Binding> bindings,
        ReadOnlySpan<Tree64ChunkRequest> requests,
        int levels)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bindings.Length != requests.Length)
            throw new ArgumentException("Bindings and requests spans must have equal length.", nameof(requests));
        int count = requests.Length;
        if (count == 0) return;
        if (count == 1)
        {
            var r = requests[0];
            Record(cmd, bindings[0], levels, r.OriginX, r.OriginY, r.OriginZ, r.Step, r.MinLeafLevel);
            return;
        }

        ulong needScratch = RequiredScratchBytes(levels, out uint maxNodes, out uint maxValues);
        ulong needOut = RequiredOutputBytes(levels, _formatVersion);
        int deepestMinLeaf = levels;
        for (int c = 0; c < count; c++)
        {
            var b = bindings[c];
            ArgumentNullException.ThrowIfNull(b);
            if (b.ScratchCapacity < needScratch)
                ThrowScratchTooSmall(needScratch, levels);
            if (b.OutputCapacity < needOut)
                ThrowOutputTooSmall(needOut, levels);
            var r = requests[c];
            if ((uint)r.MinLeafLevel > (uint)levels)
                ThrowArgOutOfRange(nameof(requests));
            if (!float.IsFinite(r.Step) || r.Step <= 0f)
                ThrowArgOutOfRange(nameof(requests));
            if (r.MinLeafLevel < deepestMinLeaf)
                deepestMinLeaf = r.MinLeafLevel;
        }

        // 1. Upload all chunk octave origins before a single shared Transfer -> Compute barrier:
        int originSlots = _totalOriginSlots;
        for (int c = 0; c < count; c++)
        {
            var r = requests[c];
            if (originSlots <= 32)
                UploadOriginsInline(cmd, bindings[c], originSlots, r.OriginX, r.OriginY, r.OriginZ);
            else
                UploadOriginsPooled(cmd, bindings[c], originSlots, r.OriginX, r.OriginY, r.OriginZ);
        }

        Barrier(cmd, PipelineStageFlags.TransferBit, AccessFlags.TransferWriteBit,
            PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit);

        int rootShift = (levels - 1) & ~1;
        ulong rootMask = (levels & 1) != 0 ? 0x0000_0000_0033_0033UL : ulong.MaxValue;
        var pc = new TreePush
        {
            Levels = (uint)levels,
            ChildShift = (uint)rootShift,
            PingPong = 0u,
            ActiveMaskLo = (uint)rootMask,
            ActiveMaskHi = (uint)(rootMask >> 32),
            MaxNodes = maxNodes,
            MaxValues = maxValues,
            SubMode = 0u
        };

        // 2. Initialize all chunk root queues & counters in one wave:
        _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _initAndStepPipeline);
        for (int c = 0; c < count; c++)
        {
            var set = bindings[c].Set;
            _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
            _vk.CmdDispatch(cmd, 1, 1, 1);
        }

        // 3. Top-down indirect level evaluation across the entire batch (1 barrier & 1 pipeline bind per depth!):
        uint pingPong = 0u;
        int maxDepth = 0;
        for (int d = 0, s = rootShift; s >= 0; d++, s -= 2)
        {
            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.DrawIndirectBit,
                AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit | AccessFlags.IndirectCommandReadBit);

            ulong activeMask = (s == rootShift) ? rootMask : ulong.MaxValue;
            pc.ChildShift = (uint)s;
            pc.PingPong = pingPong;
            pc.ActiveMaskLo = (uint)activeMask;
            pc.ActiveMaskHi = (uint)(activeMask >> 32);
            pc.DepthIdx = (uint)d;

            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _evalLevelPipeline);
            for (int c = 0; c < count; c++)
            {
                var b = bindings[c];
                var r = requests[c];
                pc.OriginXf = (float)r.OriginX;
                pc.OriginYf = (float)r.OriginY;
                pc.OriginZf = (float)r.OriginZ;
                pc.Step = r.Step;
                pc.MinLeafShift = (uint)r.MinLeafLevel;
                var set = b.Set;
                _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
                _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
                if (d == 0)
                    _vk.CmdDispatch(cmd, 1, 1, 1);
                else
                    _vk.CmdDispatchIndirect(cmd, b.ScratchBuffer, b.ScratchOffset + 16ul);
            }

            maxDepth = d;
            pingPong ^= 1u;
            if (s <= deepestMinLeaf || s == 0)
                break;

            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit);

            pc.SubMode = 1u; // advanceEval
            pc.DepthIdx = (uint)d;
            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _initAndStepPipeline);
            for (int c = 0; c < count; c++)
            {
                var set = bindings[c].Set;
                _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
                _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
                _vk.CmdDispatch(cmd, 1, 1, 1);
            }
        }

        // 4. Bottom-up empty & uniform collapse across the entire batch:
        for (int d = maxDepth - 1; d >= 0; d--)
        {
            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.DrawIndirectBit,
                AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit | AccessFlags.IndirectCommandReadBit);

            ulong activeMask = (d == 0) ? rootMask : ulong.MaxValue;
            pc.ActiveMaskLo = (uint)activeMask;
            pc.ActiveMaskHi = (uint)(activeMask >> 32);
            pc.DepthIdx = (uint)d;
            ulong indOff = 64ul + (ulong)d * 12ul;

            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _collapseLevelPipeline);
            for (int c = 0; c < count; c++)
            {
                var b = bindings[c];
                var set = b.Set;
                _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
                _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
                if (d == 0)
                    _vk.CmdDispatch(cmd, 1, 1, 1);
                else
                    _vk.CmdDispatchIndirect(cmd, b.ScratchBuffer, b.ScratchOffset + indOff);
            }
        }

        // 5. Top-down live node & value compaction across the entire batch:
        for (int d = 0; d <= maxDepth; d++)
        {
            Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
                PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.DrawIndirectBit,
                AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit | AccessFlags.IndirectCommandReadBit);

            pc.ChildShift = (uint)(rootShift - d * 2);
            pc.DepthIdx = (uint)d;
            ulong indOff = 64ul + (ulong)d * 12ul;

            _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _compactLevelPipeline);
            for (int c = 0; c < count; c++)
            {
                var b = bindings[c];
                var set = b.Set;
                _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
                _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
                if (d == 0)
                    _vk.CmdDispatch(cmd, 1, 1, 1);
                else
                    _vk.CmdDispatchIndirect(cmd, b.ScratchBuffer, b.ScratchOffset + indOff);
            }
        }

        // 6. Finalize all compacted Tree64<ushort> packets in one wave:
        Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
            PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit);

        pc.ActiveMaskLo = (uint)rootMask;
        pc.ActiveMaskHi = (uint)(rootMask >> 32);
        uint finalizeGroups = (count >= 8 && levels <= 6) ? 16u : 64u;
        _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _finalizePipeline);
        for (int c = 0; c < count; c++)
        {
            var set = bindings[c].Set;
            _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
            _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(TreePush), &pc);
            _vk.CmdDispatch(cmd, finalizeGroups, 1, 1);
        }

        Barrier(cmd, PipelineStageFlags.ComputeShaderBit, AccessFlags.ShaderWriteBit,
            PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.FragmentShaderBit | PipelineStageFlags.TransferBit,
            AccessFlags.ShaderReadBit | AccessFlags.TransferReadBit);
    }

    /// <summary>Computes the exact byte slice length of a GPU-written <c>Tree64&lt;ushort&gt;</c> packet (Format v1 or v2) from its first 4 header words.</summary>
    public static int ReadEncodedByteLength(ReadOnlySpan<uint> headerWords)
    {
        if (headerWords.Length < 4)
            throw new ArgumentException("At least 4 header words are required.", nameof(headerWords));
        uint w0 = headerWords[0];
        uint ver = (w0 >> 8) & 0x0Fu;
        uint kind = w0 >> 24;
        if (kind == (uint)Tree64StorageKind.Empty) return ver == 2u ? 32 : 16;
        if (kind == (uint)Tree64StorageKind.Uniform) return ver == 2u ? 36 : 20;
        uint valueCount = headerWords[2];
        uint valuesByteOffset = headerWords[3];
        return checked((int)((valuesByteOffset + valueCount * 2u + 3u) & ~3u));
    }

    /// <summary>
    /// Creates a zero-copy, zero-allocation trusted <see cref="Tree64Span{T}"/> directly over a GPU-written
    /// 32-bit word buffer (Format v1 or v2) using O(1) header checks instead of an O(nodes + values) topology walk.
    /// </summary>
    public static Tree64Span<ushort> ReadTrustedSpan(ReadOnlySpan<uint> outputWords)
    {
        int byteLen = ReadEncodedByteLength(outputWords);
        return Tree64Span<ushort>.CreateTrusted(MemoryMarshal.AsBytes(outputWords).Slice(0, byteLen));
    }

    /// <summary>
    /// Creates a zero-copy, zero-allocation trusted <see cref="Tree64Span{T}"/> directly over a GPU-written
    /// byte buffer (Format v1 or v2) using O(1) header checks instead of an O(nodes + values) topology walk.
    /// </summary>
    public static Tree64Span<ushort> ReadTrustedSpan(ReadOnlySpan<byte> outputBytes)
    {
        int byteLen = ReadEncodedByteLength(MemoryMarshal.Cast<byte, uint>(outputBytes));
        return Tree64Span<ushort>.CreateTrusted(outputBytes.Slice(0, byteLen));
    }

    /// <summary>
    /// Copies the exact GPU-written packet slice (Format v1 or v2) into an owned <see cref="Tree64{T}"/>
    /// using O(1) trusted header validation instead of an O(nodes + values) full topology walk.
    /// </summary>
    public static Tree64<ushort> ReadTrustedTree(ReadOnlySpan<uint> outputWords)
    {
        int byteLen = ReadEncodedByteLength(outputWords);
        return Tree64<ushort>.FromTrustedEncoded(MemoryMarshal.AsBytes(outputWords).Slice(0, byteLen));
    }

    /// <summary>
    /// Copies the exact GPU-written packet slice (Format v1 or v2) into an owned <see cref="Tree64{T}"/>
    /// using O(1) trusted header validation instead of an O(nodes + values) full topology walk.
    /// </summary>
    public static Tree64<ushort> ReadTrustedTree(ReadOnlySpan<byte> outputBytes)
    {
        int byteLen = ReadEncodedByteLength(MemoryMarshal.Cast<byte, uint>(outputBytes));
        return Tree64<ushort>.FromTrustedEncoded(outputBytes.Slice(0, byteLen));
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
        if (_collapseLevelPipeline.Handle != 0) _vk.DestroyPipeline(_device, _collapseLevelPipeline, null);
        if (_compactLevelPipeline.Handle != 0) _vk.DestroyPipeline(_device, _compactLevelPipeline, null);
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
