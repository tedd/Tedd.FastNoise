using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace Tedd.FastNoise2.Gpu;

/// <summary>32-byte ray query input for <see cref="VulkanTree64RayTracer"/>.</summary>
[StructLayout(LayoutKind.Sequential, Size = 32)]
public struct GpuRayQuery
{
    /// <summary>Ray origin in local voxel coordinates (<c>[0, SideLength)</c>).</summary>
    public Vector3 Origin;
    /// <summary>Maximum ray distance (<c>tMax &gt; 0</c>).</summary>
    public float MaxDistance;
    /// <summary>Ray direction vector.</summary>
    public Vector3 Direction;
    /// <summary>Reserved padding.</summary>
    public float Padding;
}

/// <summary>16-byte GPU ray hit result matching <c>Tedd.Voxtree.Tree64RayHit&lt;ushort&gt;</c>.</summary>
[StructLayout(LayoutKind.Sequential, Size = 16)]
public struct GpuRayHitResult
{
    /// <summary>Hit distance <c>t &gt;= 0</c>, or <c>-1.0f</c> on a miss.</summary>
    public float Distance;
    /// <summary>Low 16 bits = hit <see cref="ushort"/> material ID (0 on miss); bits 16..23 = leaf LOD level.</summary>
    public uint MaterialAndLod;
    /// <summary>Packed hit leaf origin: <c>x | (y &lt;&lt; 10) | (z &lt;&lt; 20)</c>.</summary>
    public uint PackedCell;
    /// <summary>Packed hit normal (<c>(nx+1) | ((ny+1)&lt;&lt;2) | ((nz+1)&lt;&lt;4)</c>) and <c>(steps &lt;&lt; 8)</c>.</summary>
    public uint NormalAndSteps;

    /// <summary>True when the ray intersected a non-zero leaf.</summary>
    public readonly bool Hit => Distance >= 0f && Material != 0;
    /// <summary>Hit material ID.</summary>
    public readonly ushort Material => (ushort)(MaterialAndLod & 0xFFFFu);
    /// <summary>Hit leaf LOD shift (<c>0</c> for <c>1^3</c>, <c>2</c> for <c>4^3</c>, etc.).</summary>
    public readonly int LodLevel => (int)((MaterialAndLod >> 16) & 0xFFu);
    /// <summary>Hit X voxel coordinate.</summary>
    public readonly int X => (int)(PackedCell & 0x3FFu);
    /// <summary>Hit Y voxel coordinate.</summary>
    public readonly int Y => (int)((PackedCell >> 10) & 0x3FFu);
    /// <summary>Hit Z voxel coordinate.</summary>
    public readonly int Z => (int)((PackedCell >> 20) & 0x3FFu);
    /// <summary>Outward normal X (<c>-1, 0, 1</c>).</summary>
    public readonly sbyte NormalX => (sbyte)((int)(NormalAndSteps & 3u) - 1);
    /// <summary>Outward normal Y (<c>-1, 0, 1</c>).</summary>
    public readonly sbyte NormalY => (sbyte)((int)((NormalAndSteps >> 2) & 3u) - 1);
    /// <summary>Outward normal Z (<c>-1, 0, 1</c>).</summary>
    public readonly sbyte NormalZ => (sbyte)((int)((NormalAndSteps >> 4) & 3u) - 1);
    /// <summary>DDA steps executed.</summary>
    public readonly int Steps => (int)(NormalAndSteps >> 8);
}

/// <summary>
/// Real-time Vulkan compute hierarchical DDA raytracer operating directly on any GPU-resident
/// <c>Tedd.Voxtree.Tree64&lt;ushort&gt;</c> storage buffer (whether generated on GPU by <see cref="VulkanTree64Producer"/>
/// or uploaded from CPU <c>Tree64&lt;ushort&gt;.AsWords()</c>).
/// </summary>
public sealed unsafe class VulkanTree64RayTracer : IDisposable
{
    private readonly Vk _vk;
    private readonly Device _device;
    private DescriptorSetLayout _setLayout;
    private DescriptorPool _pool;
    private PipelineLayout _layout;
    private Pipeline _rayBatchPipeline;
    private bool _disposed;

    /// <summary>GLSL 450 hierarchical 64-tree DDA helper functions reusable in custom fragment or ray-query shaders.</summary>
    public const string Tree64TraversalGlsl = """
int t64_popcntPrefix(uint lo, uint hi, uint bit) {
    if (bit < 32u) return bitCount(lo & ((1u << bit) - 1u));
    return bitCount(lo) + bitCount(hi & ((1u << (bit - 32u)) - 1u));
}

uint t64_readU16(uint valuesWordOffset, uint index) {
    uint w = treeBuf.words[valuesWordOffset + (index >> 1u)];
    return ((index & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
}
""";

    /// <summary>Creates and compiles the GPU 64-tree raytracer pipeline.</summary>
    public VulkanTree64RayTracer(Vk vk, Device device, uint maxBindings = 128)
    {
        ArgumentNullException.ThrowIfNull(vk);
        _vk = vk;
        _device = device;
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
            var pushRange = new PushConstantRange(ShaderStageFlags.ComputeBit, 0, sizeof(uint) * 4);
            var layoutInfo = new PipelineLayoutCreateInfo
            {
                SType = StructureType.PipelineLayoutCreateInfo,
                SetLayoutCount = 1,
                PSetLayouts = &setLayout,
                PushConstantRangeCount = 1,
                PPushConstantRanges = &pushRange
            };
            Check(vk.CreatePipelineLayout(device, in layoutInfo, null, out _layout));

            byte[] spirv = CompileRayShader();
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
                    Check(vk.CreateComputePipelines(device, default, 1, in pipeInfo, null, out _rayBatchPipeline));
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

    /// <summary>Compiles the standalone SPIR-V 64-tree raytracer shader (callable without a Vulkan device).</summary>
    public static byte[] CompileRayShader() => GlslCompiler2.CompileCompute(BuildRayGlsl(), "fn2_tree64_ray.comp");

    private static string BuildRayGlsl() => """
#version 450
layout(local_size_x = 64) in;

struct RayQuery { vec3 origin; float maxDist; vec3 dir; float pad; };
struct RayHit { float dist; uint matLod; uint packedCell; uint normSteps; };

layout(set = 0, binding = 0, std430) readonly buffer TreeBuffer { uint words[]; } treeBuf;
layout(set = 0, binding = 1, std430) readonly buffer RayBuffer { RayQuery rays[]; } rayBuf;
layout(set = 0, binding = 2, std430) writeonly buffer HitBuffer { RayHit hits[]; } hitBuf;
layout(push_constant) uniform Push { uvec4 counts; } pc; // x = rayCount

uint readU16(uint valuesWordOffset, uint index) {
    uint w = treeBuf.words[valuesWordOffset + (index >> 1u)];
    return ((index & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
}

uint popcntPrefix64(uint lo, uint hi, uint bit) {
    uint loMask = (bit < 32u) ? ((1u << bit) - 1u) : 0xFFFFFFFFu;
    uint hiMask = (bit < 32u) ? 0u : ((1u << (bit - 32u)) - 1u);
    return uint(bitCount(lo & loMask) + bitCount(hi & hiMask));
}

int reconcileCell(int lower, int size, float origin, float dir, float invDir, float t) {
    int hi = lower + size - 1;
    int c = clamp(int(floor(origin + dir * t)), lower, hi);
    if (dir > 0.0) {
        while (c < hi && (float(c + 1) - origin) * invDir <= t) c++;
        while (c > lower && (float(c) - origin) * invDir > t) c--;
    } else {
        while (c > lower && (float(c) - origin) * invDir <= t) c--;
        while (c < hi && (float(c + 1) - origin) * invDir > t) c++;
    }
    return c;
}

int entryCoordStatic(float pos, int side) {
    return clamp(int(floor(pos)), 0, side - 1);
}

uint packNormalSteps(ivec3 n, int steps) {
    return uint(n.x + 1) | (uint(n.y + 1) << 2u) | (uint(n.z + 1) << 4u) | (uint(steps) << 8u);
}

void main() {
    uint rIdx = gl_GlobalInvocationID.x;
    if (rIdx >= pc.counts.x) return;

    RayQuery rq = rayBuf.rays[rIdx];
    RayHit miss = RayHit(-1.0, 0u, 0u, 0u);

    uint w0 = treeBuf.words[0];
    if ((w0 & 0xFFu) != 0x56u || rq.maxDist <= 0.0 || dot(rq.dir, rq.dir) <= 0.0) {
        hitBuf.hits[rIdx] = miss;
        return;
    }

    int levels = int((w0 >> 16u) & 0xFFu);
    uint kind = w0 >> 24u;
    int side = 1 << levels;
    float sideF = float(side);

    // Slab intersection with [0, side)^3:
    float enter = -1e30, leave = 1e30;
    ivec3 entryN = ivec3(0);
    for (int ax = 0; ax < 3; ++ax) {
        float o = rq.origin[ax], d = rq.dir[ax];
        if (abs(d) < 1e-20) {
            if (o < 0.0 || o >= sideF) { hitBuf.hits[rIdx] = miss; return; }
        } else {
            float inv = 1.0 / d;
            float a = (0.0 - o) * inv;
            float b = (sideF - o) * inv;
            float nearT = min(a, b), farT = max(a, b);
            if (nearT > enter) {
                enter = nearT;
                entryN = ivec3(0);
                entryN[ax] = d > 0.0 ? -1 : 1;
            }
            leave = min(leave, farT);
        }
    }

    leave = min(leave, rq.maxDist);
    float t = max(enter, 0.0);
    if (leave <= t || kind == 0u) {
        hitBuf.hits[rIdx] = miss;
        return;
    }

    ivec3 norm = enter >= 0.0 ? entryN : ivec3(0);
    bool isV2 = ((w0 >> 8u) & 0x0Fu) == 2u;
    uint valWordOff = treeBuf.words[3] >> 2u;

    if (kind == 1u) {
        uint uMat = readU16(valWordOff, 0u);
        if (uMat == 0u) { hitBuf.hits[rIdx] = miss; return; }
        hitBuf.hits[rIdx] = RayHit(t, uMat | (uint(levels) << 16u), 0u, packNormalSteps(norm, 1));
        return;
    }

    bvec3 move = greaterThanEqual(abs(rq.dir), vec3(1e-20));
    vec3 inv = vec3(
        move.x ? 1.0 / rq.dir.x : 0.0,
        move.y ? 1.0 / rq.dir.y : 0.0,
        move.z ? 1.0 / rq.dir.z : 0.0);

    // Zero-local-memory 3-level nested register-resident DDA fast path for levels == 6 (64^3, Format v1 & v2):
    if (levels == 6) {
        uint leafWordBase = isV2 ? (treeBuf.words[5u] >> 2u) : 0u;
        uint rNb = isV2 ? 8u : 4u;
        uint rCLo = treeBuf.words[rNb + 0u], rCHi = treeBuf.words[rNb + 1u];
        uint rLLo = treeBuf.words[rNb + 2u], rLHi = treeBuf.words[rNb + 3u];
        if ((rCLo | rCHi | rLLo | rLHi) == 0u) { hitBuf.hits[rIdx] = miss; return; }
        uint rFirstChild = treeBuf.words[rNb + 4u], rFirstVal = treeBuf.words[rNb + 5u];

        vec3 absInv = vec3(move.x ? abs(inv.x) : 1e30, move.y ? abs(inv.y) : 1e30, move.z ? abs(inv.z) : 1e30);
        ivec3 stepDir = ivec3(rq.dir.x > 0.0 ? 1 : -1, rq.dir.y > 0.0 ? 1 : -1, rq.dir.z > 0.0 ? 1 : -1);
        ivec3 posStep = ivec3(rq.dir.x > 0.0 ? 1 : 0, rq.dir.y > 0.0 ? 1 : 0, rq.dir.z > 0.0 ? 1 : 0);
        ivec3 maxEdge = ivec3(posStep.x != 0 ? 3 : 0, posStep.y != 0 ? 3 : 0, posStep.z != 0 ? 3 : 0);
        ivec3 minEdge = ivec3(3) - maxEdge;

        float t0 = t;
        ivec3 n0 = norm;
        vec3 p0 = rq.origin + rq.dir * t0;
        ivec3 lc0 = clamp(ivec3(floor(p0 * 0.0625)), ivec3(0), ivec3(3));
        vec3 tDelta0 = absInv * 16.0;
        vec3 tMax0 = vec3(
            move.x ? (float((lc0.x + posStep.x) << 4) - rq.origin.x) * inv.x : 1e30,
            move.y ? (float((lc0.y + posStep.y) << 4) - rq.origin.y) * inv.y : 1e30,
            move.z ? (float((lc0.z + posStep.z) << 4) - rq.origin.z) * inv.z : 1e30);
        if (move.x) {
            if (tMax0.x <= t0 && lc0.x != maxEdge.x) { lc0.x += stepDir.x; tMax0.x += tDelta0.x; }
            else if ((tMax0.x - tDelta0.x) > t0 && lc0.x != minEdge.x) { lc0.x -= stepDir.x; tMax0.x -= tDelta0.x; }
        }
        if (move.y) {
            if (tMax0.y <= t0 && lc0.y != maxEdge.y) { lc0.y += stepDir.y; tMax0.y += tDelta0.y; }
            else if ((tMax0.y - tDelta0.y) > t0 && lc0.y != minEdge.y) { lc0.y -= stepDir.y; tMax0.y -= tDelta0.y; }
        }
        if (move.z) {
            if (tMax0.z <= t0 && lc0.z != maxEdge.z) { lc0.z += stepDir.z; tMax0.z += tDelta0.z; }
            else if ((tMax0.z - tDelta0.z) > t0 && lc0.z != minEdge.z) { lc0.z -= stepDir.z; tMax0.z -= tDelta0.z; }
        }

        vec3 tDelta1 = absInv * 4.0;
        int fastSteps = 0;

        while (true) {
            uint b0 = uint((lc0.x << 4) | (lc0.y << 2) | lc0.z);
            uint bit0 = 1u << (b0 & 31u);
            if ((((b0 < 32u) ? rLLo : rLHi) & bit0) != 0u) {
                fastSteps++;
                uint mat = readU16(valWordOff, rFirstVal + popcntPrefix64(rLLo, rLHi, b0));
                ivec3 bx = lc0 << 4;
                uint pCell = uint(bx.x) | (uint(bx.y) << 10u) | (uint(bx.z) << 20u);
                hitBuf.hits[rIdx] = RayHit(t0, mat | (4u << 16u), pCell, packNormalSteps(n0, fastSteps));
                return;
            }
            float tNext0 = min(tMax0.x, min(tMax0.y, tMax0.z));
            if ((((b0 < 32u) ? rCLo : rCHi) & bit0) != 0u) {
                float tLeave1 = min(leave, tNext0);
                uint mNode = rFirstChild + popcntPrefix64(rCLo, rCHi, b0);
                uint mNb = isV2 ? (8u + (mNode << 3u)) : (4u + mNode * 6u);
                uint mCLo = treeBuf.words[mNb + 0u], mCHi = treeBuf.words[mNb + 1u];
                uint mLLo = treeBuf.words[mNb + 2u], mLHi = treeBuf.words[mNb + 3u];
                if ((mCLo | mCHi | mLLo | mLHi) != 0u) {
                    uint mFirstChild = treeBuf.words[mNb + 4u], mFirstVal = treeBuf.words[mNb + 5u];
                    ivec3 box1 = lc0 << 4;
                    float t1 = t0; ivec3 n1 = n0;
                    vec3 p1 = rq.origin + rq.dir * t1;
                    ivec3 lc1 = clamp(ivec3(floor((p1 - vec3(box1)) * 0.25)), ivec3(0), ivec3(3));
                    vec3 tMax1 = vec3(
                        move.x ? (float(box1.x + ((lc1.x + posStep.x) << 2)) - rq.origin.x) * inv.x : 1e30,
                        move.y ? (float(box1.y + ((lc1.y + posStep.y) << 2)) - rq.origin.y) * inv.y : 1e30,
                        move.z ? (float(box1.z + ((lc1.z + posStep.z) << 2)) - rq.origin.z) * inv.z : 1e30);
                    if (move.x) {
                        if (tMax1.x <= t1 && lc1.x != maxEdge.x) { lc1.x += stepDir.x; tMax1.x += tDelta1.x; }
                        else if ((tMax1.x - tDelta1.x) > t1 && lc1.x != minEdge.x) { lc1.x -= stepDir.x; tMax1.x -= tDelta1.x; }
                    }
                    if (move.y) {
                        if (tMax1.y <= t1 && lc1.y != maxEdge.y) { lc1.y += stepDir.y; tMax1.y += tDelta1.y; }
                        else if ((tMax1.y - tDelta1.y) > t1 && lc1.y != minEdge.y) { lc1.y -= stepDir.y; tMax1.y -= tDelta1.y; }
                    }
                    if (move.z) {
                        if (tMax1.z <= t1 && lc1.z != maxEdge.z) { lc1.z += stepDir.z; tMax1.z += tDelta1.z; }
                        else if ((tMax1.z - tDelta1.z) > t1 && lc1.z != minEdge.z) { lc1.z -= stepDir.z; tMax1.z -= tDelta1.z; }
                    }

                    while (true) {
                        uint b1 = uint((lc1.x << 4) | (lc1.y << 2) | lc1.z);
                        uint bit1 = 1u << (b1 & 31u);
                        if ((((b1 < 32u) ? mLLo : mLHi) & bit1) != 0u) {
                            fastSteps++;
                            uint mat = readU16(valWordOff, mFirstVal + popcntPrefix64(mLLo, mLHi, b1));
                            ivec3 bx = box1 | (lc1 << 2);
                            uint pCell = uint(bx.x) | (uint(bx.y) << 10u) | (uint(bx.z) << 20u);
                            hitBuf.hits[rIdx] = RayHit(t1, mat | (2u << 16u), pCell, packNormalSteps(n1, fastSteps));
                            return;
                        }
                        float tNext1 = min(tMax1.x, min(tMax1.y, tMax1.z));
                        if ((((b1 < 32u) ? mCLo : mCHi) & bit1) != 0u) {
                            float tLeave2 = min(tLeave1, tNext1);
                            uint lNode = mFirstChild + popcntPrefix64(mCLo, mCHi, b1);
                            uint lLLo, lLHi, lFirstVal;
                            if (isV2) {
                                uint lNb = leafWordBase + (lNode << 2u);
                                lLLo = treeBuf.words[lNb + 0u];
                                lLHi = treeBuf.words[lNb + 1u];
                                lFirstVal = treeBuf.words[lNb + 2u];
                            } else {
                                uint lNb = 4u + lNode * 6u;
                                lLLo = treeBuf.words[lNb + 2u];
                                lLHi = treeBuf.words[lNb + 3u];
                                lFirstVal = treeBuf.words[lNb + 5u];
                            }
                            if ((lLLo | lLHi) != 0u) {
                                ivec3 box2 = box1 | (lc1 << 2);
                                float t2 = t1; ivec3 n2 = n1;
                                vec3 p2 = rq.origin + rq.dir * t2;
                                ivec3 lc2 = clamp(ivec3(floor(p2)) - box2, ivec3(0), ivec3(3));
                                vec3 tMax2 = vec3(
                                    move.x ? (float(box2.x + lc2.x + posStep.x) - rq.origin.x) * inv.x : 1e30,
                                    move.y ? (float(box2.y + lc2.y + posStep.y) - rq.origin.y) * inv.y : 1e30,
                                    move.z ? (float(box2.z + lc2.z + posStep.z) - rq.origin.z) * inv.z : 1e30);
                                if (move.x) {
                                    if (tMax2.x <= t2 && lc2.x != maxEdge.x) { lc2.x += stepDir.x; tMax2.x += absInv.x; }
                                    else if ((tMax2.x - absInv.x) > t2 && lc2.x != minEdge.x) { lc2.x -= stepDir.x; tMax2.x -= absInv.x; }
                                }
                                if (move.y) {
                                    if (tMax2.y <= t2 && lc2.y != maxEdge.y) { lc2.y += stepDir.y; tMax2.y += absInv.y; }
                                    else if ((tMax2.y - absInv.y) > t2 && lc2.y != minEdge.y) { lc2.y -= stepDir.y; tMax2.y -= absInv.y; }
                                }
                                if (move.z) {
                                    if (tMax2.z <= t2 && lc2.z != maxEdge.z) { lc2.z += stepDir.z; tMax2.z += absInv.z; }
                                    else if ((tMax2.z - absInv.z) > t2 && lc2.z != minEdge.z) { lc2.z -= stepDir.z; tMax2.z -= absInv.z; }
                                }

                                while (true) {
                                    fastSteps++;
                                    uint b2 = uint((lc2.x << 4) | (lc2.y << 2) | lc2.z);
                                    if ((((b2 < 32u) ? lLLo : lLHi) & (1u << (b2 & 31u))) != 0u) {
                                        uint mat = readU16(valWordOff, lFirstVal + popcntPrefix64(lLLo, lLHi, b2));
                                        ivec3 bx = box2 | lc2;
                                        uint pCell = uint(bx.x) | (uint(bx.y) << 10u) | (uint(bx.z) << 20u);
                                        hitBuf.hits[rIdx] = RayHit(t2, mat, pCell, packNormalSteps(n2, fastSteps));
                                        return;
                                    }
                                    float tNext2 = min(tMax2.x, min(tMax2.y, tMax2.z));
                                    if (tNext2 >= tLeave2) break;
                                    t2 = max(t2, tNext2); n2 = ivec3(0);
                                    if (tMax2.x <= tNext2) { lc2.x += stepDir.x; tMax2.x += absInv.x; n2.x = -stepDir.x; }
                                    if (tMax2.y <= tNext2) { lc2.y += stepDir.y; tMax2.y += absInv.y; if (n2.x == 0) n2.y = -stepDir.y; }
                                    if (tMax2.z <= tNext2) { lc2.z += stepDir.z; tMax2.z += absInv.z; if (n2.x == 0 && n2.y == 0) n2.z = -stepDir.z; }
                                    if (((uint(lc2.x) | uint(lc2.y) | uint(lc2.z)) & ~3u) != 0u) break;
                                }
                            }
                        } else {
                            fastSteps++;
                        }
                        if (tNext1 >= tLeave1) break;
                        t1 = max(t1, tNext1); n1 = ivec3(0);
                        if (tMax1.x <= tNext1) { lc1.x += stepDir.x; tMax1.x += tDelta1.x; n1.x = -stepDir.x; }
                        if (tMax1.y <= tNext1) { lc1.y += stepDir.y; tMax1.y += tDelta1.y; if (n1.x == 0) n1.y = -stepDir.y; }
                        if (tMax1.z <= tNext1) { lc1.z += stepDir.z; tMax1.z += tDelta1.z; if (n1.x == 0 && n1.y == 0) n1.z = -stepDir.z; }
                        if (((uint(lc1.x) | uint(lc1.y) | uint(lc1.z)) & ~3u) != 0u) break;
                    }
                }
            } else {
                fastSteps++;
            }
            if (tNext0 >= leave) { hitBuf.hits[rIdx] = miss; return; }
            t0 = max(t0, tNext0); n0 = ivec3(0);
            if (tMax0.x <= tNext0) { lc0.x += stepDir.x; tMax0.x += tDelta0.x; n0.x = -stepDir.x; }
            if (tMax0.y <= tNext0) { lc0.y += stepDir.y; tMax0.y += tDelta0.y; if (n0.x == 0) n0.y = -stepDir.y; }
            if (tMax0.z <= tNext0) { lc0.z += stepDir.z; tMax0.z += tDelta0.z; if (n0.x == 0 && n0.y == 0) n0.z = -stepDir.z; }
            if (((uint(lc0.x) | uint(lc0.y) | uint(lc0.z)) & ~3u) != 0u) { hitBuf.hits[rIdx] = miss; return; }
        }
    }

    ivec3 c = ivec3(
        move.x ? reconcileCell(0, side, rq.origin.x, rq.dir.x, inv.x, t) : entryCoordStatic(rq.origin.x, side),
        move.y ? reconcileCell(0, side, rq.origin.y, rq.dir.y, inv.y, t) : entryCoordStatic(rq.origin.y, side),
        move.z ? reconcileCell(0, side, rq.origin.z, rq.dir.z, inv.z, t) : entryCoordStatic(rq.origin.z, side));

    uint leafWordBaseGen = isV2 ? (treeBuf.words[5u] >> 2u) : 0u;
    uint stNode[6];
    int stShift[6];
    ivec3 stBox[6];
    int rootShift = levels <= 1 ? 0 : ((levels - 1) & ~1);
    uint curNode = 0u;
    int curShift = rootShift;
    ivec3 curBox = ivec3(0);
    int depth = 0;
    int steps = 0;
    int budget = 3 * side + 8;

    while (steps < budget && t < leave && all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, ivec3(side)))) {
        while (depth > 0) {
            int domMask = ~((4 << curShift) - 1);
            if ((((c.x ^ curBox.x) | (c.y ^ curBox.y) | (c.z ^ curBox.z)) & domMask) == 0) break;
            depth--;
            curNode = stNode[depth];
            curShift = stShift[depth];
            curBox = stBox[depth];
        }

        while (true) {
            uint cLo, cHi, lLo, lHi, firstChild, firstVal;
            if (isV2) {
                if (curShift == 0) {
                    uint nb = leafWordBaseGen + (curNode << 2u);
                    cLo = 0u; cHi = 0u; firstChild = 0u;
                    lLo = treeBuf.words[nb + 0u]; lHi = treeBuf.words[nb + 1u];
                    firstVal = treeBuf.words[nb + 2u];
                } else {
                    uint nb = 8u + (curNode << 3u);
                    cLo = treeBuf.words[nb + 0u]; cHi = treeBuf.words[nb + 1u];
                    lLo = treeBuf.words[nb + 2u]; lHi = treeBuf.words[nb + 3u];
                    firstChild = treeBuf.words[nb + 4u]; firstVal = treeBuf.words[nb + 5u];
                }
            } else {
                uint nb = 4u + curNode * 6u;
                cLo = treeBuf.words[nb + 0u]; cHi = treeBuf.words[nb + 1u];
                lLo = treeBuf.words[nb + 2u]; lHi = treeBuf.words[nb + 3u];
                firstChild = treeBuf.words[nb + 4u]; firstVal = treeBuf.words[nb + 5u];
            }

            uint b = uint((((c.x >> curShift) & 3) << 4) | (((c.y >> curShift) & 3) << 2) | ((c.z >> curShift) & 3));
            bool isChild = (b < 32u) ? ((cLo & (1u << b)) != 0u) : ((cHi & (1u << (b - 32u))) != 0u);

            if (isChild) {
                stNode[depth] = curNode;
                stShift[depth] = curShift;
                stBox[depth] = curBox;
                depth++;
                int alignM = ~((1 << curShift) - 1);
                curBox = c & ivec3(alignM);
                curNode = firstChild + popcntPrefix64(cLo, cHi, b);
                curShift -= 2;
                continue;
            }

            steps++;
            int bSize = 1 << curShift;
            ivec3 bx = c & ivec3(~(bSize - 1));
            bool isLeaf = (b < 32u) ? ((lLo & (1u << b)) != 0u) : ((lHi & (1u << (b - 32u))) != 0u);
            if (isLeaf) {
                uint mat = readU16(valWordOff, firstVal + popcntPrefix64(lLo, lHi, b));
                uint pCell = uint(bx.x) | (uint(bx.y) << 10u) | (uint(bx.z) << 20u);
                hitBuf.hits[rIdx] = RayHit(t, mat | (uint(curShift) << 16u), pCell, packNormalSteps(norm, steps));
                return;
            }

            float tx = move.x ? (float(rq.dir.x > 0.0 ? bx.x + bSize : bx.x) - rq.origin.x) * inv.x : 1e30;
            float ty = move.y ? (float(rq.dir.y > 0.0 ? bx.y + bSize : bx.y) - rq.origin.y) * inv.y : 1e30;
            float tz = move.z ? (float(rq.dir.z > 0.0 ? bx.z + bSize : bx.z) - rq.origin.z) * inv.z : 1e30;
            float tNext = min(tx, min(ty, tz));
            if (tNext >= leave) { hitBuf.hits[rIdx] = miss; return; }
            t = max(t, tNext);

            norm = ivec3(0);
            if (move.x && tx <= tNext) {
                c.x = rq.dir.x > 0.0 ? bx.x + bSize : bx.x - 1;
                norm.x = rq.dir.x > 0.0 ? -1 : 1;
            } else if (bSize > 1 && move.x) {
                c.x = reconcileCell(bx.x, bSize, rq.origin.x, rq.dir.x, inv.x, t);
            }

            if (move.y && ty <= tNext) {
                c.y = rq.dir.y > 0.0 ? bx.y + bSize : bx.y - 1;
                if (norm.x == 0) norm.y = rq.dir.y > 0.0 ? -1 : 1;
            } else if (bSize > 1 && move.y) {
                c.y = reconcileCell(bx.y, bSize, rq.origin.y, rq.dir.y, inv.y, t);
            }

            if (move.z && tz <= tNext) {
                c.z = rq.dir.z > 0.0 ? bx.z + bSize : bx.z - 1;
                if (norm.x == 0 && norm.y == 0) norm.z = rq.dir.z > 0.0 ? -1 : 1;
            } else if (bSize > 1 && move.z) {
                c.z = reconcileCell(bx.z, bSize, rq.origin.z, rq.dir.z, inv.z, t);
            }
            break;
        }
    }

    hitBuf.hits[rIdx] = miss;
}
""";

    /// <summary>Binds a GPU-resident <c>Tree64&lt;ushort&gt;</c> buffer, a ray query buffer, and a hit output buffer.</summary>
    public Binding Bind(
        Buffer treeBuffer, ulong treeBytes,
        Buffer rayBuffer, ulong rayBytes,
        Buffer hitBuffer, ulong hitBytes,
        ulong treeOffset = 0, ulong rayOffset = 0, ulong hitOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var layout = _setLayout;
        var alloc = new DescriptorSetAllocateInfo
        {
            SType = StructureType.DescriptorSetAllocateInfo,
            DescriptorPool = _pool,
            DescriptorSetCount = 1,
            PSetLayouts = &layout
        };
        Check(_vk.AllocateDescriptorSets(_device, in alloc, out var set));

        var tInfo = new DescriptorBufferInfo(treeBuffer, treeOffset, treeBytes);
        var rInfo = new DescriptorBufferInfo(rayBuffer, rayOffset, rayBytes);
        var hInfo = new DescriptorBufferInfo(hitBuffer, hitOffset, hitBytes);
        WriteDescriptorSet* writes = stackalloc WriteDescriptorSet[3]
        {
            new() { SType = StructureType.WriteDescriptorSet, DstSet = set, DstBinding = 0, DescriptorCount = 1, DescriptorType = DescriptorType.StorageBuffer, PBufferInfo = &tInfo },
            new() { SType = StructureType.WriteDescriptorSet, DstSet = set, DstBinding = 1, DescriptorCount = 1, DescriptorType = DescriptorType.StorageBuffer, PBufferInfo = &rInfo },
            new() { SType = StructureType.WriteDescriptorSet, DstSet = set, DstBinding = 2, DescriptorCount = 1, DescriptorType = DescriptorType.StorageBuffer, PBufferInfo = &hInfo }
        };
        _vk.UpdateDescriptorSets(_device, 3, writes, 0, null);
        return new Binding(this, set, rayBytes, hitBytes);
    }

    /// <summary>Records hierarchical 64-tree GPU raytracing for <paramref name="rayCount"/> rays.</summary>
    public void RecordRays(CommandBuffer cmd, Binding binding, int rayCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(binding);
        if (rayCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(rayCount));
        if (binding.RayBytes < (ulong)rayCount * (ulong)sizeof(GpuRayQuery)
            || binding.HitBytes < (ulong)rayCount * (ulong)sizeof(GpuRayHitResult))
            throw new ArgumentException("Ray or hit buffer capacity is smaller than rayCount.", nameof(binding));

        uint* pc = stackalloc uint[4] { (uint)rayCount, 0u, 0u, 0u };
        var set = binding.Set;
        _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _rayBatchPipeline);
        _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _layout, 0, 1, in set, 0, null);
        _vk.CmdPushConstants(cmd, _layout, ShaderStageFlags.ComputeBit, 0, 16, pc);
        _vk.CmdDispatch(cmd, ((uint)rayCount + 63u) / 64u, 1, 1);

        var post = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.TransferReadBit
        };
        _vk.CmdPipelineBarrier(cmd, PipelineStageFlags.ComputeShaderBit,
            PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit, 0, 1, in post, 0, null, 0, null);
    }

    private static void Check(Result r)
    {
        if (r != Result.Success) throw new InvalidOperationException($"Vulkan error: {r}");
    }

    /// <summary>Releases Vulkan pipeline and descriptor pool.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_rayBatchPipeline.Handle != 0) _vk.DestroyPipeline(_device, _rayBatchPipeline, null);
        if (_layout.Handle != 0) _vk.DestroyPipelineLayout(_device, _layout, null);
        if (_pool.Handle != 0) _vk.DestroyDescriptorPool(_device, _pool, null);
        if (_setLayout.Handle != 0) _vk.DestroyDescriptorSetLayout(_device, _setLayout, null);
    }

    /// <summary>Descriptor binding for <see cref="VulkanTree64RayTracer"/>.</summary>
    public sealed class Binding : IDisposable
    {
        internal readonly VulkanTree64RayTracer Owner;
        internal readonly DescriptorSet Set;
        internal readonly ulong RayBytes;
        internal readonly ulong HitBytes;
        private bool _disposed;

        internal Binding(VulkanTree64RayTracer owner, DescriptorSet set, ulong rayBytes, ulong hitBytes)
        {
            Owner = owner; Set = set; RayBytes = rayBytes; HitBytes = hitBytes;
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
