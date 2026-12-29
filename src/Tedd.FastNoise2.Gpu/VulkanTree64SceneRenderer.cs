using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;
using Tedd.Voxtree;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace Tedd.FastNoise2.Gpu;

/// <summary>
/// 16-byte L1-resident (<c>uvec4</c>) chunk directory record for <see cref="VulkanTree64SceneRenderer"/>.
/// Maps a 3D world chunk slot <c>(cx, cy, cz)</c> to a contiguous word offset in a shared VRAM <c>Tree64&lt;ushort&gt;</c> arena
/// plus exact 1-voxel-tight occupied chunk-local sub-AABB bounds for zero-VRAM-read empty-space rejection.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 16)]
public readonly struct GpuSceneChunkEntry
{
    /// <summary>Sentinel value indicating an empty (all-air) chunk with zero VRAM arena reads.</summary>
    public const uint EmptySentinel = 0xFFFF_FFFFu;

    /// <summary>High-bit flag indicating a uniform solid chunk whose low 16 bits hold the material ID.</summary>
    public const uint UniformFlag = 0x8000_0000u;

    /// <summary>Flag in <see cref="BoundsMinPacked"/> bit 24 indicating full-chunk unbounded AABB (used for <c>levels &gt; 8</c>).</summary>
    public const uint UnboundedSubAabbFlag = 0x0100_0000u;

    /// <summary>Flag in <see cref="BoundsMinPacked"/> bit 25 indicating a Binary Format v2 <c>Tree64&lt;ushort&gt;</c> packet.</summary>
    public const uint FormatV2Flag = 0x0200_0000u;

    /// <summary>
    /// Word offset into the shared <c>Tree64</c> arena, <see cref="EmptySentinel"/> for an empty chunk,
    /// or <c><see cref="UniformFlag"/> | material</c> for a uniform solid chunk.
    /// </summary>
    public readonly uint WordOffsetOrUniform;

    /// <summary>
    /// Low 28 bits = absolute word offset of the chunk's packed <c>ushort</c> value array inside the arena;
    /// high 4 bits = chunk tree <c>levels</c> (<c>1..10</c>).
    /// </summary>
    public readonly uint ValuesWordBaseAndLevels;

    /// <summary>
    /// Packed inclusive minimum occupied chunk-local voxel corner (<c>minX | (minY &lt;&lt; 8) | (minZ &lt;&lt; 16)</c>),
    /// or <see cref="UnboundedSubAabbFlag"/> for chunks wider than 256 voxels.
    /// </summary>
    public readonly uint BoundsMinPacked;

    /// <summary>
    /// Packed inclusive maximum occupied chunk-local voxel corner (<c>maxX | (maxY &lt;&lt; 8) | (maxZ &lt;&lt; 16)</c>).
    /// </summary>
    public readonly uint BoundsMaxPacked;

    /// <summary>Creates a raw chunk directory entry with full-chunk sub-AABB bounds.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public GpuSceneChunkEntry(uint wordOffsetOrUniform, uint valuesWordBaseAndLevels)
        : this(wordOffsetOrUniform, valuesWordBaseAndLevels,
            FullBoundsMin((int)(valuesWordBaseAndLevels >> 28)),
            FullBoundsMax((int)(valuesWordBaseAndLevels >> 28)))
    {
    }

    /// <summary>Creates a raw chunk directory entry with explicit packed sub-AABB bounds.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public GpuSceneChunkEntry(uint wordOffsetOrUniform, uint valuesWordBaseAndLevels, uint boundsMinPacked, uint boundsMaxPacked)
    {
        WordOffsetOrUniform = wordOffsetOrUniform;
        ValuesWordBaseAndLevels = valuesWordBaseAndLevels;
        BoundsMinPacked = boundsMinPacked;
        BoundsMaxPacked = boundsMaxPacked;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint FullBoundsMin(int levels) => levels > 8 ? UnboundedSubAabbFlag : 0u;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint FullBoundsMax(int levels)
    {
        if (levels is <= 0 or > 8) return 0x00FF_FFFFu;
        uint m = (1u << levels) - 1u;
        return m | (m << 8) | (m << 16);
    }

    /// <summary>An empty (all-air) chunk entry.</summary>
    public static GpuSceneChunkEntry Empty => new(EmptySentinel, 0u, 0u, 0u);

    /// <summary>Creates a uniform solid chunk entry.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static GpuSceneChunkEntry Uniform(ushort material, int levels) =>
        new(UniformFlag | material, ((uint)levels & 0xFu) << 28, FullBoundsMin(levels), FullBoundsMax(levels));

    /// <summary>
    /// Builds a directory entry from a chunk's <c>Tree64&lt;ushort&gt;</c> header words (Format v1 or v2) and its word offset inside the arena
    /// (uses full-chunk bounds; prefer <see cref="FromEncodedPacket"/> to compute exact 1-voxel-tight occupied sub-AABB bounds).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static GpuSceneChunkEntry FromEncodedHeader(uint arenaWordOffset, ReadOnlySpan<uint> headerWords, ushort uniformValue = 0)
    {
        if (headerWords.Length < 4)
            throw new ArgumentException("At least 4 header words are required.", nameof(headerWords));
        uint w0 = headerWords[0];
        bool isV2 = ((w0 >> 8) & 0x0Fu) == 2u;
        int levels = (int)((w0 >> 16) & 0xFFu);
        uint kind = w0 >> 24;
        if (kind == (uint)Tree64StorageKind.Empty || headerWords[2] == 0u)
            return Empty;
        if (kind == (uint)Tree64StorageKind.Uniform)
        {
            int valWord = (int)(headerWords[3] >> 2);
            ushort mat = uniformValue != 0 ? uniformValue : (headerWords.Length > valWord ? (ushort)(headerWords[valWord] & 0xFFFFu) : (ushort)0);
            return mat == 0 ? Empty : Uniform(mat, levels);
        }
        uint valuesWordBase = arenaWordOffset + (headerWords[3] >> 2);
        uint meta = (valuesWordBase & 0x0FFF_FFFFu) | (((uint)levels & 0xFu) << 28);
        uint minPacked = FullBoundsMin(levels) | (isV2 ? FormatV2Flag : 0u);
        uint maxPacked = FullBoundsMax(levels);
        if (isV2 && levels == 6)
            maxPacked |= (headerWords[1] & 0xFFu) << 24;
        return new GpuSceneChunkEntry(arenaWordOffset, meta, minPacked, maxPacked);
    }

    /// <summary>
    /// Builds a directory entry from a full encoded <c>Tree64&lt;ushort&gt;</c> word packet (Format v1 or v2), computing the exact
    /// 1-voxel-tight occupied chunk-local sub-AABB via branch-and-bound tree scanning so GPU rays skip empty regions
    /// of partially occupied chunks with zero VRAM arena reads.
    /// </summary>
    public static GpuSceneChunkEntry FromEncodedPacket(uint arenaWordOffset, ReadOnlySpan<uint> encodedWords)
    {
        if (encodedWords.Length < 4)
            throw new ArgumentException("At least 4 header words are required.", nameof(encodedWords));
        uint w0 = encodedWords[0];
        bool isV2 = ((w0 >> 8) & 0x0Fu) == 2u;
        int levels = (int)((w0 >> 16) & 0xFFu);
        uint kind = w0 >> 24;
        if (kind == (uint)Tree64StorageKind.Empty || encodedWords[2] == 0u)
            return Empty;
        if (kind == (uint)Tree64StorageKind.Uniform)
        {
            int valWord = (int)(encodedWords[3] >> 2);
            ushort mat = encodedWords.Length > valWord ? (ushort)(encodedWords[valWord] & 0xFFFFu) : (ushort)0;
            return mat == 0 ? Empty : Uniform(mat, levels);
        }

        uint valuesWordBase = arenaWordOffset + (encodedWords[3] >> 2);
        uint meta = (valuesWordBase & 0x0FFF_FFFFu) | (((uint)levels & 0xFu) << 28);
        uint v2Flag = isV2 ? FormatV2Flag : 0u;
        uint v2IntPack = (isV2 && levels == 6) ? ((encodedWords[1] & 0xFFu) << 24) : 0u;

        if (levels is < 1 or > 8)
            return new GpuSceneChunkEntry(arenaWordOffset, meta, FullBoundsMin(levels) | v2Flag, FullBoundsMax(levels) | v2IntPack);

        if (!isV2 && encodedWords[1] == 0u)
            return new GpuSceneChunkEntry(arenaWordOffset, meta, FullBoundsMin(levels), FullBoundsMax(levels));
        if (isV2 && (encodedWords.Length < 8 || (encodedWords[1] == 0u && encodedWords[4] == 0u)))
            return new GpuSceneChunkEntry(arenaWordOffset, meta, FullBoundsMin(levels) | v2Flag, FullBoundsMax(levels) | v2IntPack);

        int minX = int.MaxValue, minY = int.MaxValue, minZ = int.MaxValue;
        int maxX = int.MinValue, maxY = int.MinValue, maxZ = int.MinValue;
        int rootShift = levels <= 1 ? 0 : ((levels - 1) & ~1);
        if (isV2)
        {
            uint leafWordOff = encodedWords[5] >> 2;
            ScanOccupiedBoundsV2(encodedWords, leafWordOff, 0u, rootShift, 0, 0, 0,
                ref minX, ref minY, ref minZ, ref maxX, ref maxY, ref maxZ);
        }
        else
        {
            ScanOccupiedBounds(encodedWords, 0u, rootShift, 0, 0, 0,
                ref minX, ref minY, ref minZ, ref maxX, ref maxY, ref maxZ);
        }
        if (minX > maxX)
            return Empty;

        uint minPacked = ((uint)minX | ((uint)minY << 8) | ((uint)minZ << 16)) | v2Flag;
        uint maxPacked = ((uint)maxX | ((uint)maxY << 8) | ((uint)maxZ << 16)) | v2IntPack;
        return new GpuSceneChunkEntry(arenaWordOffset, meta, minPacked, maxPacked);
    }

    private static void ScanOccupiedBoundsV2(
        ReadOnlySpan<uint> words,
        uint leafWordOff,
        uint nodeIdx,
        int shift,
        int bx, int by, int bz,
        ref int minX, ref int minY, ref int minZ,
        ref int maxX, ref int maxY, ref int maxZ)
    {
        if (shift == 0)
        {
            int lb = (int)(leafWordOff + (nodeIdx << 2));
            ulong leafMask0 = words[lb] | ((ulong)words[lb + 1] << 32);
            while (leafMask0 != 0UL)
            {
                int bit = BitOperations.TrailingZeroCount(leafMask0);
                leafMask0 &= leafMask0 - 1UL;
                int lx = bx + ((bit >> 4) & 3);
                int ly = by + ((bit >> 2) & 3);
                int lz = bz + (bit & 3);
                if (lx < minX) minX = lx;
                if (lx > maxX) maxX = lx;
                if (ly < minY) minY = ly;
                if (ly > maxY) maxY = ly;
                if (lz < minZ) minZ = lz;
                if (lz > maxZ) maxZ = lz;
            }
            return;
        }

        int nb = 8 + (int)(nodeIdx << 3);
        ulong childMask = words[nb] | ((ulong)words[nb + 1] << 32);
        ulong leafMask = words[nb + 2] | ((ulong)words[nb + 3] << 32);
        int bSize = 1 << shift;
        int bSpan = bSize - 1;

        ulong lm = leafMask;
        while (lm != 0UL)
        {
            int bit = BitOperations.TrailingZeroCount(lm);
            lm &= lm - 1UL;
            int lx = bx + (((bit >> 4) & 3) << shift);
            int ly = by + (((bit >> 2) & 3) << shift);
            int lz = bz + ((bit & 3) << shift);
            if (lx < minX) minX = lx;
            if (lx + bSpan > maxX) maxX = lx + bSpan;
            if (ly < minY) minY = ly;
            if (ly + bSpan > maxY) maxY = ly + bSpan;
            if (lz < minZ) minZ = lz;
            if (lz + bSpan > maxZ) maxZ = lz + bSpan;
        }

        if (childMask != 0UL)
        {
            uint firstChild = words[nb + 4];
            uint childOrd = 0u;
            ulong cm = childMask;
            while (cm != 0UL)
            {
                int bit = BitOperations.TrailingZeroCount(cm);
                cm &= cm - 1UL;
                int cx = bx + (((bit >> 4) & 3) << shift);
                int cy = by + (((bit >> 2) & 3) << shift);
                int cz = bz + ((bit & 3) << shift);
                if (cx < minX || cx + bSpan > maxX ||
                    cy < minY || cy + bSpan > maxY ||
                    cz < minZ || cz + bSpan > maxZ)
                {
                    ScanOccupiedBoundsV2(words, leafWordOff, firstChild + childOrd, shift - 2, cx, cy, cz,
                        ref minX, ref minY, ref minZ, ref maxX, ref maxY, ref maxZ);
                }
                childOrd++;
            }
        }
    }

    private static void ScanOccupiedBounds(
        ReadOnlySpan<uint> words,
        uint nodeIdx,
        int shift,
        int bx, int by, int bz,
        ref int minX, ref int minY, ref int minZ,
        ref int maxX, ref int maxY, ref int maxZ)
    {
        int nb = 4 + (int)nodeIdx * 6;
        ulong childMask = words[nb] | ((ulong)words[nb + 1] << 32);
        ulong leafMask = words[nb + 2] | ((ulong)words[nb + 3] << 32);
        int bSize = 1 << shift;
        int bSpan = bSize - 1;

        ulong lm = leafMask;
        while (lm != 0UL)
        {
            int bit = BitOperations.TrailingZeroCount(lm);
            lm &= lm - 1UL;
            int lx = bx + (((bit >> 4) & 3) << shift);
            int ly = by + (((bit >> 2) & 3) << shift);
            int lz = bz + ((bit & 3) << shift);
            if (lx < minX) minX = lx;
            if (lx + bSpan > maxX) maxX = lx + bSpan;
            if (ly < minY) minY = ly;
            if (ly + bSpan > maxY) maxY = ly + bSpan;
            if (lz < minZ) minZ = lz;
            if (lz + bSpan > maxZ) maxZ = lz + bSpan;
        }

        if (childMask != 0UL && shift >= 2)
        {
            uint firstChild = words[nb + 4];
            uint childOrd = 0u;
            ulong cm = childMask;
            while (cm != 0UL)
            {
                int bit = BitOperations.TrailingZeroCount(cm);
                cm &= cm - 1UL;
                int cx = bx + (((bit >> 4) & 3) << shift);
                int cy = by + (((bit >> 2) & 3) << shift);
                int cz = bz + ((bit & 3) << shift);
                if (cx < minX || cx + bSpan > maxX ||
                    cy < minY || cy + bSpan > maxY ||
                    cz < minZ || cz + bSpan > maxZ)
                {
                    ScanOccupiedBounds(words, firstChild + childOrd, shift - 2, cx, cy, cz,
                        ref minX, ref minY, ref minZ, ref maxX, ref maxY, ref maxZ);
                }
                childOrd++;
            }
        }
    }
}

/// <summary>Camera and shading parameters for direct GPU full-scene rendering via <see cref="VulkanTree64SceneRenderer"/>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct GpuSceneCamera
{
    /// <summary>Camera position in world voxel coordinates.</summary>
    public Vector3 Origin;
    /// <summary>Normalized camera forward vector.</summary>
    public Vector3 Forward;
    /// <summary>Normalized camera right vector.</summary>
    public Vector3 Right;
    /// <summary>Normalized camera up vector.</summary>
    public Vector3 Up;
    /// <summary>Tangent of half the vertical field of view (<c>tan(fovY / 2)</c>).</summary>
    public float TanHalfFovY;
    /// <summary>Maximum ray march distance in voxels.</summary>
    public float MaxDistance;
    /// <summary>Normalized directional sun vector (defaults to <c>normalize(0.55, 0.72, 0.42)</c> if zero).</summary>
    public Vector3 SunDirection;
    /// <summary>Distance at which atmospheric fog reaches 100% (defaults to <c>1350f</c> if &lt;= 0).</summary>
    public float FogDistance;
    /// <summary>Optional rendering flags (bit 0: trace directional sun shadows).</summary>
    public uint Flags;
}

/// <summary>
/// Real-time multi-chunk Vulkan compute scene renderer traversing a 3D world grid of GPU-resident
/// <c>Tedd.Voxtree.Tree64&lt;ushort&gt;</c> chunks packed into a single contiguous VRAM arena.
/// </summary>
public sealed unsafe class VulkanTree64SceneRenderer : IDisposable
{
    private readonly Vk _vk;
    private readonly Device _device;
    private DescriptorSetLayout _rayBatchSetLayout;
    private DescriptorSetLayout _cameraSetLayout;
    private DescriptorPool _pool;
    private PipelineLayout _rayBatchLayout;
    private PipelineLayout _cameraLayout;
    private Pipeline _rayBatchPipeline;
    private Pipeline _cameraFast64Pipeline;
    private Pipeline _cameraGeneralPipeline;
    private bool _disposed;

    [StructLayout(LayoutKind.Sequential)]
    private struct RayBatchPush
    {
        public uint RayCount, GridX, GridY, GridZ;
        public uint ChunkLevels, Pad1, Pad2, Pad3;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct CameraPush
    {
        public Vector4 CamOriginMaxDist; // xyz = origin, w = maxDist
        public Vector4 RayCornerFog;     // xyz = forward - halfW*right + halfH*up, w = invFogDist
        public Vector4 RayStepU;         // xyz = (2*halfW / width) * right, w = uintBitsToFloat(width)
        public Vector4 RayStepV;         // xyz = (-2*halfH / height) * up, w = uintBitsToFloat(height)
        public uint GridX, GridY, GridZ, ChunkLevels;
        public Vector4 SunAndFlags;      // xyz = sunDir, w = uintBitsToFloat(flags)
    }

    /// <summary>Creates and compiles the multi-chunk GPU 64-tree scene renderer pipelines.</summary>
    public VulkanTree64SceneRenderer(Vk vk, Device device, uint maxBindings = 64)
    {
        ArgumentNullException.ThrowIfNull(vk);
        ArgumentOutOfRangeException.ThrowIfZero(maxBindings);
        _vk = vk;
        _device = device;
        try
        {
            DescriptorSetLayoutBinding* bindings = stackalloc DescriptorSetLayoutBinding[4]
            {
                new(0, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit),
                new(1, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit),
                new(2, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit),
                new(3, DescriptorType.StorageBuffer, 1, ShaderStageFlags.ComputeBit)
            };
            var setInfo = new DescriptorSetLayoutCreateInfo
            {
                SType = StructureType.DescriptorSetLayoutCreateInfo,
                BindingCount = 4,
                PBindings = bindings
            };
            Check(vk.CreateDescriptorSetLayout(device, in setInfo, null, out _rayBatchSetLayout));

            var camSetInfo = new DescriptorSetLayoutCreateInfo
            {
                SType = StructureType.DescriptorSetLayoutCreateInfo,
                BindingCount = 3,
                PBindings = bindings
            };
            Check(vk.CreateDescriptorSetLayout(device, in camSetInfo, null, out _cameraSetLayout));

            var poolSize = new DescriptorPoolSize(DescriptorType.StorageBuffer, maxBindings * 7);
            var poolInfo = new DescriptorPoolCreateInfo
            {
                SType = StructureType.DescriptorPoolCreateInfo,
                MaxSets = maxBindings * 2,
                Flags = DescriptorPoolCreateFlags.FreeDescriptorSetBit,
                PoolSizeCount = 1,
                PPoolSizes = &poolSize
            };
            Check(vk.CreateDescriptorPool(device, in poolInfo, null, out _pool));

            var setLayout = _rayBatchSetLayout;
            var pushRange = new PushConstantRange(ShaderStageFlags.ComputeBit, 0, (uint)sizeof(RayBatchPush));
            var layoutInfo = new PipelineLayoutCreateInfo
            {
                SType = StructureType.PipelineLayoutCreateInfo,
                SetLayoutCount = 1,
                PSetLayouts = &setLayout,
                PushConstantRangeCount = 1,
                PPushConstantRanges = &pushRange
            };
            Check(vk.CreatePipelineLayout(device, in layoutInfo, null, out _rayBatchLayout));

            var camSetLayout = _cameraSetLayout;
            var camPushRange = new PushConstantRange(ShaderStageFlags.ComputeBit, 0, (uint)sizeof(CameraPush));
            var camLayoutInfo = new PipelineLayoutCreateInfo
            {
                SType = StructureType.PipelineLayoutCreateInfo,
                SetLayoutCount = 1,
                PSetLayouts = &camSetLayout,
                PushConstantRangeCount = 1,
                PPushConstantRanges = &camPushRange
            };
            Check(vk.CreatePipelineLayout(device, in camLayoutInfo, null, out _cameraLayout));

            _rayBatchPipeline = CreateComputePipeline(CompileSceneRayBatchShader(), _rayBatchLayout);
            _cameraFast64Pipeline = CreateComputePipeline(CompileSceneCameraFast64Shader(), _cameraLayout);
            _cameraGeneralPipeline = CreateComputePipeline(CompileSceneCameraShader(), _cameraLayout);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Compiles the standalone SPIR-V multi-chunk ray-batch scene shader.</summary>
    public static byte[] CompileSceneRayBatchShader() => GlslCompiler2.CompileCompute(BuildSceneRayBatchGlsl(), "fn2_scene_raybatch.comp");

    /// <summary>Compiles the standalone SPIR-V direct GPU camera raygen + shaded RGBA8 scene shader (all chunk levels + shadows).</summary>
    public static byte[] CompileSceneCameraShader() => GlslCompiler2.CompileCompute(BuildSceneCameraGlsl(fast64Only: false), "fn2_scene_camera.comp");

    /// <summary>Compiles the dedicated zero-local-memory SPIR-V shader specialized for 64^3 chunks (levels==6, primary shading).</summary>
    public static byte[] CompileSceneCameraFast64Shader() => GlslCompiler2.CompileCompute(BuildSceneCameraGlsl(fast64Only: true), "fn2_scene_camera_fast64.comp");

    private Pipeline CreateComputePipeline(byte[] spirv, PipelineLayout layout)
    {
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
                    Layout = layout
                };
                Check(_vk.CreateComputePipelines(_device, default, 1, in pipeInfo, null, out var pipe));
                return pipe;
            }
            finally
            {
                _vk.DestroyShaderModule(_device, module, null);
            }
        }
    }

    private const string Fast64OnlyHelpersGlsl = """
uint readU16(uint valWordBase, uint index) {
    uint w = arena.words[valWordBase + (index >> 1u)];
    return ((index & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
}

uint popcntPrefix64(uint lo, uint hi, uint bit) {
    uint loMask = (bit < 32u) ? ((1u << bit) - 1u) : 0xFFFFFFFFu;
    uint hiMask = (bit < 32u) ? 0u : ((1u << (bit - 32u)) - 1u);
    return uint(bitCount(lo & loMask) + bitCount(hi & hiMask));
}

// Zero-local-memory, register-resident 3-level nested 4x4x4 DDA specialized for levels == 6 (64^3 chunks, Format v1 & v2).
// In Format v2: 32B aligned internal nodes (<< 3u) and 16B aligned leaf nodes (<< 2u), zero extra VRAM header reads.
bool traceChunkTree64Fast64(
    uint treeWordBase, uint valWordBase, bool isV2, uint leafWordBase,
    vec3 localOrigin, vec3 dir, vec3 inv, vec3 absInv, ivec3 stepDir, ivec3 posStep, bvec3 move,
    float tStart, float tLeave, ivec3 entryNorm,
    out float outDist, out uint outMat, out uint outLod, out ivec3 outCell, out ivec3 outNorm)
{
    uint rNb = treeWordBase + (isV2 ? 8u : 4u);
    uint rCLo = arena.words[rNb + 0u];
    uint rCHi = arena.words[rNb + 1u];
    uint rLLo = arena.words[rNb + 2u];
    uint rLHi = arena.words[rNb + 3u];
    if ((rCLo | rCHi | rLLo | rLHi) == 0u) return false;
    uint rFirstChild = arena.words[rNb + 4u];
    uint rFirstVal = arena.words[rNb + 5u];

    ivec3 maxEdge = ivec3(posStep.x != 0 ? 3 : 0, posStep.y != 0 ? 3 : 0, posStep.z != 0 ? 3 : 0);
    ivec3 minEdge = ivec3(3) - maxEdge;

    float t0 = tStart;
    ivec3 n0 = entryNorm;
    vec3 p0 = localOrigin + dir * t0;
    ivec3 lc0 = clamp(ivec3(floor(p0 * 0.0625)), ivec3(0), ivec3(3));
    vec3 tDelta0 = absInv * 16.0;
    vec3 tMax0 = vec3(
        move.x ? (float((lc0.x + posStep.x) << 4) - localOrigin.x) * inv.x : 1e30,
        move.y ? (float((lc0.y + posStep.y) << 4) - localOrigin.y) * inv.y : 1e30,
        move.z ? (float((lc0.z + posStep.z) << 4) - localOrigin.z) * inv.z : 1e30);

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

    while (true) {
        uint b0 = uint((lc0.x << 4) | (lc0.y << 2) | lc0.z);
        uint bit0 = 1u << (b0 & 31u);
        uint rLeafW = (b0 < 32u) ? rLLo : rLHi;
        if ((rLeafW & bit0) != 0u) {
            outDist = t0;
            outMat = readU16(valWordBase, rFirstVal + popcntPrefix64(rLLo, rLHi, b0));
            outLod = 4u;
            outCell = lc0 << 4;
            outNorm = n0;
            return true;
        }

        float tNext0 = min(tMax0.x, min(tMax0.y, tMax0.z));
        uint rChildW = (b0 < 32u) ? rCLo : rCHi;
        if ((rChildW & bit0) != 0u) {
            float tLeave1 = min(tLeave, tNext0);
            uint mNode = rFirstChild + popcntPrefix64(rCLo, rCHi, b0);
            uint mNb = isV2 ? (treeWordBase + 8u + (mNode << 3u)) : (treeWordBase + 4u + mNode * 6u);
            uint mCLo = arena.words[mNb + 0u];
            uint mCHi = arena.words[mNb + 1u];
            uint mLLo = arena.words[mNb + 2u];
            uint mLHi = arena.words[mNb + 3u];

            if ((mCLo | mCHi | mLLo | mLHi) != 0u) {
                uint mFirstChild = arena.words[mNb + 4u];
                uint mFirstVal = arena.words[mNb + 5u];
                ivec3 box1 = lc0 << 4;
                float t1 = t0;
                ivec3 n1 = n0;
                vec3 p1 = localOrigin + dir * t1;
                ivec3 lc1 = clamp(ivec3(floor((p1 - vec3(box1)) * 0.25)), ivec3(0), ivec3(3));
                vec3 tMax1 = vec3(
                    move.x ? (float(box1.x + ((lc1.x + posStep.x) << 2)) - localOrigin.x) * inv.x : 1e30,
                    move.y ? (float(box1.y + ((lc1.y + posStep.y) << 2)) - localOrigin.y) * inv.y : 1e30,
                    move.z ? (float(box1.z + ((lc1.z + posStep.z) << 2)) - localOrigin.z) * inv.z : 1e30);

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
                    uint mLeafW = (b1 < 32u) ? mLLo : mLHi;
                    if ((mLeafW & bit1) != 0u) {
                        outDist = t1;
                        outMat = readU16(valWordBase, mFirstVal + popcntPrefix64(mLLo, mLHi, b1));
                        outLod = 2u;
                        outCell = box1 | (lc1 << 2);
                        outNorm = n1;
                        return true;
                    }

                    float tNext1 = min(tMax1.x, min(tMax1.y, tMax1.z));
                    uint mChildW = (b1 < 32u) ? mCLo : mCHi;
                    if ((mChildW & bit1) != 0u) {
                        float tLeave2 = min(tLeave1, tNext1);
                        uint lNode = mFirstChild + popcntPrefix64(mCLo, mCHi, b1);
                        uint lLLo, lLHi, lFirstVal;
                        if (isV2) {
                            uint lNb = leafWordBase + (lNode << 2u);
                            lLLo = arena.words[lNb + 0u];
                            lLHi = arena.words[lNb + 1u];
                            lFirstVal = arena.words[lNb + 2u];
                        } else {
                            uint lNb = treeWordBase + 4u + lNode * 6u;
                            lLLo = arena.words[lNb + 2u];
                            lLHi = arena.words[lNb + 3u];
                            lFirstVal = arena.words[lNb + 5u];
                        }
                        if ((lLLo | lLHi) != 0u) {
                            ivec3 box2 = box1 | (lc1 << 2);
                            float t2 = t1;
                            ivec3 n2 = n1;
                            vec3 p2 = localOrigin + dir * t2;
                            ivec3 lc2 = clamp(ivec3(floor(p2)) - box2, ivec3(0), ivec3(3));
                            vec3 tMax2 = vec3(
                                move.x ? (float(box2.x + lc2.x + posStep.x) - localOrigin.x) * inv.x : 1e30,
                                move.y ? (float(box2.y + lc2.y + posStep.y) - localOrigin.y) * inv.y : 1e30,
                                move.z ? (float(box2.z + lc2.z + posStep.z) - localOrigin.z) * inv.z : 1e30);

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
                                uint b2 = uint((lc2.x << 4) | (lc2.y << 2) | lc2.z);
                                uint lLeafW = (b2 < 32u) ? lLLo : lLHi;
                                if ((lLeafW & (1u << (b2 & 31u))) != 0u) {
                                    outDist = t2;
                                    outMat = readU16(valWordBase, lFirstVal + popcntPrefix64(lLLo, lLHi, b2));
                                    outLod = 0u;
                                    outCell = box2 | lc2;
                                    outNorm = n2;
                                    return true;
                                }
                                float tNext2 = min(tMax2.x, min(tMax2.y, tMax2.z));
                                if (tNext2 >= tLeave2) break;
                                t2 = max(t2, tNext2);
                                n2 = ivec3(0);
                                if (tMax2.x <= tNext2) { lc2.x += stepDir.x; tMax2.x += absInv.x; n2.x = -stepDir.x; }
                                if (tMax2.y <= tNext2) { lc2.y += stepDir.y; tMax2.y += absInv.y; if (n2.x == 0) n2.y = -stepDir.y; }
                                if (tMax2.z <= tNext2) { lc2.z += stepDir.z; tMax2.z += absInv.z; if (n2.x == 0 && n2.y == 0) n2.z = -stepDir.z; }
                                if (((uint(lc2.x) | uint(lc2.y) | uint(lc2.z)) & ~3u) != 0u) break;
                            }
                        }
                    }

                    if (tNext1 >= tLeave1) break;
                    t1 = max(t1, tNext1);
                    n1 = ivec3(0);
                    if (tMax1.x <= tNext1) { lc1.x += stepDir.x; tMax1.x += tDelta1.x; n1.x = -stepDir.x; }
                    if (tMax1.y <= tNext1) { lc1.y += stepDir.y; tMax1.y += tDelta1.y; if (n1.x == 0) n1.y = -stepDir.y; }
                    if (tMax1.z <= tNext1) { lc1.z += stepDir.z; tMax1.z += tDelta1.z; if (n1.x == 0 && n1.y == 0) n1.z = -stepDir.z; }
                    if (((uint(lc1.x) | uint(lc1.y) | uint(lc1.z)) & ~3u) != 0u) break;
                }
            }
        }

        if (tNext0 >= tLeave) return false;
        t0 = max(t0, tNext0);
        n0 = ivec3(0);
        if (tMax0.x <= tNext0) { lc0.x += stepDir.x; tMax0.x += tDelta0.x; n0.x = -stepDir.x; }
        if (tMax0.y <= tNext0) { lc0.y += stepDir.y; tMax0.y += tDelta0.y; if (n0.x == 0) n0.y = -stepDir.y; }
        if (tMax0.z <= tNext0) { lc0.z += stepDir.z; tMax0.z += tDelta0.z; if (n0.x == 0 && n0.y == 0) n0.z = -stepDir.z; }
        if (((uint(lc0.x) | uint(lc0.y) | uint(lc0.z)) & ~3u) != 0u) return false;
    }
    return false;
}
""";

    private const string GenericFallbackHelperGlsl = """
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

bool traceChunkTree64Generic(
    uint treeWordBase, uint valWordBase, int levels, bool isV2,
    vec3 localOrigin, vec3 dir, vec3 inv, bvec3 move,
    float tStart, float tLeave, ivec3 entryNorm,
    out float outDist, out uint outMat, out uint outLod, out ivec3 outCell, out ivec3 outNorm)
{
    int side = 1 << levels;
    float t = tStart;
    ivec3 norm = entryNorm;
    uint leafWordBase = isV2 ? (treeWordBase + (arena.words[treeWordBase + 5u] >> 2u)) : 0u;

    ivec3 c = ivec3(
        move.x ? reconcileCell(0, side, localOrigin.x, dir.x, inv.x, t) : clamp(int(floor(localOrigin.x)), 0, side - 1),
        move.y ? reconcileCell(0, side, localOrigin.y, dir.y, inv.y, t) : clamp(int(floor(localOrigin.y)), 0, side - 1),
        move.z ? reconcileCell(0, side, localOrigin.z, dir.z, inv.z, t) : clamp(int(floor(localOrigin.z)), 0, side - 1));

    uint stNode[6];
    int stShift[6];
    ivec3 stBox[6];
    int rootShift = levels <= 1 ? 0 : ((levels - 1) & ~1);
    uint curNode = 0u;
    int curShift = rootShift;
    ivec3 curBox = ivec3(0);
    int depth = 0;
    int budget = 3 * side + 8;
    int localSteps = 0;

    while (localSteps < budget && t < tLeave && all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, ivec3(side)))) {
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
                    uint nb = leafWordBase + (curNode << 2u);
                    cLo = 0u; cHi = 0u; firstChild = 0u;
                    lLo = arena.words[nb + 0u]; lHi = arena.words[nb + 1u];
                    firstVal = arena.words[nb + 2u];
                } else {
                    uint nb = treeWordBase + 8u + (curNode << 3u);
                    cLo = arena.words[nb + 0u]; cHi = arena.words[nb + 1u];
                    lLo = arena.words[nb + 2u]; lHi = arena.words[nb + 3u];
                    firstChild = arena.words[nb + 4u]; firstVal = arena.words[nb + 5u];
                }
            } else {
                uint nb = treeWordBase + 4u + curNode * 6u;
                cLo = arena.words[nb + 0u]; cHi = arena.words[nb + 1u];
                lLo = arena.words[nb + 2u]; lHi = arena.words[nb + 3u];
                firstChild = arena.words[nb + 4u]; firstVal = arena.words[nb + 5u];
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

            localSteps++;
            int bSize = 1 << curShift;
            ivec3 bx = c & ivec3(~(bSize - 1));
            bool isLeaf = (b < 32u) ? ((lLo & (1u << b)) != 0u) : ((lHi & (1u << (b - 32u))) != 0u);
            if (isLeaf) {
                outDist = t;
                outMat = readU16(valWordBase, firstVal + popcntPrefix64(lLo, lHi, b));
                outLod = uint(curShift);
                outCell = bx;
                outNorm = norm;
                return true;
            }

            float tx = move.x ? (float(dir.x > 0.0 ? bx.x + bSize : bx.x) - localOrigin.x) * inv.x : 1e30;
            float ty = move.y ? (float(dir.y > 0.0 ? bx.y + bSize : bx.y) - localOrigin.y) * inv.y : 1e30;
            float tz = move.z ? (float(dir.z > 0.0 ? bx.z + bSize : bx.z) - localOrigin.z) * inv.z : 1e30;
            float tNext = min(tx, min(ty, tz));
            if (tNext >= tLeave) return false;
            t = max(t, tNext);

            norm = ivec3(0);
            if (move.x && tx <= tNext) {
                c.x = dir.x > 0.0 ? bx.x + bSize : bx.x - 1;
                norm.x = dir.x > 0.0 ? -1 : 1;
            } else if (bSize > 1 && move.x) {
                c.x = reconcileCell(bx.x, bSize, localOrigin.x, dir.x, inv.x, t);
            }

            if (move.y && ty <= tNext) {
                c.y = dir.y > 0.0 ? bx.y + bSize : bx.y - 1;
                if (norm.x == 0) norm.y = dir.y > 0.0 ? -1 : 1;
            } else if (bSize > 1 && move.y) {
                c.y = reconcileCell(bx.y, bSize, localOrigin.y, dir.y, inv.y, t);
            }

            if (move.z && tz <= tNext) {
                c.z = dir.z > 0.0 ? bx.z + bSize : bx.z - 1;
                if (norm.x == 0 && norm.y == 0) norm.z = dir.z > 0.0 ? -1 : 1;
            } else if (bSize > 1 && move.z) {
                c.z = reconcileCell(bx.z, bSize, localOrigin.z, dir.z, inv.z, t);
            }
            break;
        }
    }
    return false;
}
""";

    private const string FastTraceTree64HelpersGlsl = Fast64OnlyHelpersGlsl + "\n" + GenericFallbackHelperGlsl;

    private static string BuildSceneRayBatchGlsl() => $$"""
#version 450
layout(local_size_x = 64) in;

struct RayQuery { vec3 origin; float maxDist; vec3 dir; float pad; };
struct RayHit { float dist; uint matLod; uint packedCell; uint normSteps; };

layout(set = 0, binding = 0, std430) readonly buffer ChunkDirBuffer { uvec4 entries[]; } chunkDir;
layout(set = 0, binding = 1, std430) readonly buffer TreeArenaBuffer { uint words[]; } arena;
layout(set = 0, binding = 2, std430) readonly buffer RayBuffer { RayQuery rays[]; } rayBuf;
layout(set = 0, binding = 3, std430) writeonly buffer HitBuffer { RayHit hits[]; } hitBuf;

layout(push_constant) uniform Push {
    uvec4 rayGrid;     // x = rayCount, y = gridX, z = gridY, w = gridZ
    uvec4 chunkCfg;    // x = chunkLevels
} pc;

{{FastTraceTree64HelpersGlsl}}

uint packNormalSteps(ivec3 n, int steps) {
    return uint(n.x + 1) | (uint(n.y + 1) << 2u) | (uint(n.z + 1) << 4u) | (uint(min(steps, 16777215)) << 8u);
}

void main() {
    uint rIdx = gl_GlobalInvocationID.x;
    if (rIdx >= pc.rayGrid.x) return;

    RayQuery rq = rayBuf.rays[rIdx];
    RayHit miss = RayHit(-1.0, 0u, 0u, 0u);
    if (rq.maxDist <= 0.0 || dot(rq.dir, rq.dir) <= 0.0) {
        hitBuf.hits[rIdx] = miss;
        return;
    }

    int gridX = int(pc.rayGrid.y);
    int gridY = int(pc.rayGrid.z);
    int gridZ = int(pc.rayGrid.w);
    int chunkLevels = int(pc.chunkCfg.x);
    int chunkSide = 1 << chunkLevels;
    float sideF = float(chunkSide);
    vec3 worldMax = vec3(float(gridX) * sideF, float(gridY) * sideF, float(gridZ) * sideF);

    float enter = -1e30, leave = 1e30;
    ivec3 entryN = ivec3(0);
    for (int ax = 0; ax < 3; ++ax) {
        float o = rq.origin[ax], d = rq.dir[ax];
        if (abs(d) < 1e-20) {
            if (o < 0.0 || o >= worldMax[ax]) { hitBuf.hits[rIdx] = miss; return; }
        } else {
            float invA = 1.0 / d;
            float a = (0.0 - o) * invA;
            float b = (worldMax[ax] - o) * invA;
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
    if (leave <= t) {
        hitBuf.hits[rIdx] = miss;
        return;
    }

    bvec3 move = greaterThanEqual(abs(rq.dir), vec3(1e-20));
    vec3 inv = vec3(
        move.x ? 1.0 / rq.dir.x : 0.0,
        move.y ? 1.0 / rq.dir.y : 0.0,
        move.z ? 1.0 / rq.dir.z : 0.0);
    vec3 absInv = vec3(
        move.x ? abs(inv.x) : 1e30,
        move.y ? abs(inv.y) : 1e30,
        move.z ? abs(inv.z) : 1e30);
    ivec3 stepDir = ivec3(rq.dir.x > 0.0 ? 1 : -1, rq.dir.y > 0.0 ? 1 : -1, rq.dir.z > 0.0 ? 1 : -1);
    ivec3 posStep = ivec3(rq.dir.x > 0.0 ? 1 : 0, rq.dir.y > 0.0 ? 1 : 0, rq.dir.z > 0.0 ? 1 : 0);

    float invSide = 1.0 / sideF;
    vec3 oScaled = rq.origin * invSide;
    vec3 dScaled = rq.dir * invSide;
    vec3 invScaled = inv * sideF;

    ivec3 cc = ivec3(
        move.x ? reconcileCell(0, gridX, oScaled.x, dScaled.x, invScaled.x, t) : clamp(int(floor(oScaled.x)), 0, gridX - 1),
        move.y ? reconcileCell(0, gridY, oScaled.y, dScaled.y, invScaled.y, t) : clamp(int(floor(oScaled.y)), 0, gridY - 1),
        move.z ? reconcileCell(0, gridZ, oScaled.z, dScaled.z, invScaled.z, t) : clamp(int(floor(oScaled.z)), 0, gridZ - 1));

    vec3 tMax = vec3(
        move.x ? (float(cc.x + posStep.x) * sideF - rq.origin.x) * inv.x : 1e30,
        move.y ? (float(cc.y + posStep.y) * sideF - rq.origin.y) * inv.y : 1e30,
        move.z ? (float(cc.z + posStep.z) * sideF - rq.origin.z) * inv.z : 1e30);
    vec3 tDelta = absInv * sideF;

    ivec3 chunkNorm = enter >= 0.0 ? entryN : ivec3(0);
    int totalSteps = 0;
    int maxChunkSteps = gridX + gridY + gridZ + 4;

    for (int cs = 0; cs < maxChunkSteps && t < leave; ++cs) {
        if (cc.x < 0 || cc.x >= gridX || cc.y < 0 || cc.y >= gridY || cc.z < 0 || cc.z >= gridZ)
            break;

        float tNextChunk = min(tMax.x, min(tMax.y, tMax.z));
        float tChunkLeave = min(leave, tNextChunk);

        uint dirIdx = uint(cc.x + gridX * (cc.y + gridY * cc.z));
        uvec4 ce = chunkDir.entries[dirIdx];
        totalSteps++;

        if (ce.x != 0xFFFFFFFFu) {
            if ((ce.x & 0x80000000u) != 0u) {
                uint uMat = ce.x & 0xFFFFu;
                uint lv = ce.y >> 28u;
                hitBuf.hits[rIdx] = RayHit(t, uMat | (lv << 16u), 0u, packNormalSteps(chunkNorm, totalSteps));
                return;
            }
            vec3 localOrigin = rq.origin - vec3(float(cc.x) * sideF, float(cc.y) * sideF, float(cc.z) * sideF);
            float tSubEnter = t;
            float tSubLeave = tChunkLeave;
            ivec3 subNorm = chunkNorm;
            bool hitSub = true;
            if ((ce.z & 0x01000000u) == 0u) {
                vec3 bMin = vec3(float(ce.z & 255u), float((ce.z >> 8u) & 255u), float((ce.z >> 16u) & 255u));
                vec3 bMax = vec3(float((ce.w & 255u) + 1u), float(((ce.w >> 8u) & 255u) + 1u), float(((ce.w >> 16u) & 255u) + 1u));
                float tx0 = -1e30, tx1 = 1e30;
                if (move.x) {
                    tx0 = ((posStep.x != 0 ? bMin.x : bMax.x) - localOrigin.x) * inv.x;
                    tx1 = ((posStep.x != 0 ? bMax.x : bMin.x) - localOrigin.x) * inv.x;
                } else if (localOrigin.x < bMin.x || localOrigin.x >= bMax.x) { hitSub = false; }
                float ty0 = -1e30, ty1 = 1e30;
                if (move.y) {
                    ty0 = ((posStep.y != 0 ? bMin.y : bMax.y) - localOrigin.y) * inv.y;
                    ty1 = ((posStep.y != 0 ? bMax.y : bMin.y) - localOrigin.y) * inv.y;
                } else if (localOrigin.y < bMin.y || localOrigin.y >= bMax.y) { hitSub = false; }
                float tz0 = -1e30, tz1 = 1e30;
                if (move.z) {
                    tz0 = ((posStep.z != 0 ? bMin.z : bMax.z) - localOrigin.z) * inv.z;
                    tz1 = ((posStep.z != 0 ? bMax.z : bMin.z) - localOrigin.z) * inv.z;
                } else if (localOrigin.z < bMin.z || localOrigin.z >= bMax.z) { hitSub = false; }
                if (hitSub) {
                    float enterBox = max(tx0, max(ty0, tz0));
                    tSubLeave = min(tChunkLeave, min(tx1, min(ty1, tz1)));
                    if (enterBox > tSubEnter) {
                        tSubEnter = enterBox;
                        subNorm = ivec3(0);
                        if (move.x && tx0 >= enterBox) subNorm.x = -stepDir.x;
                        else if (move.y && ty0 >= enterBox) subNorm.y = -stepDir.y;
                        else if (move.z && tz0 >= enterBox) subNorm.z = -stepDir.z;
                    }
                    hitSub = (tSubEnter < tSubLeave);
                }
            }
            if (hitSub) {
                int lv = int(ce.y >> 28u);
                bool isV2 = (ce.z & 0x02000000u) != 0u;
                uint leafWBase = ce.x + 8u + ((ce.w >> 24u) << 3u);
                float hd; uint hm; uint hl; ivec3 hc; ivec3 hn;
                bool ok = (lv == 6)
                    ? traceChunkTree64Fast64(ce.x, ce.y & 0x0FFFFFFFu, isV2, leafWBase, localOrigin, rq.dir, inv, absInv, stepDir, posStep, move, tSubEnter, tSubLeave, subNorm, hd, hm, hl, hc, hn)
                    : traceChunkTree64Generic(ce.x, ce.y & 0x0FFFFFFFu, lv, isV2, localOrigin, rq.dir, inv, move, tSubEnter, tSubLeave, subNorm, hd, hm, hl, hc, hn);
                if (ok) {
                    uint pCell = uint(hc.x) | (uint(hc.y) << 10u) | (uint(hc.z) << 20u);
                    hitBuf.hits[rIdx] = RayHit(hd, hm | (hl << 16u), pCell, packNormalSteps(hn, totalSteps));
                    return;
                }
            }
        }

        if (tNextChunk >= leave) break;
        t = max(t, tNextChunk);
        chunkNorm = ivec3(0);
        if (tMax.x <= tNextChunk) { cc.x += stepDir.x; tMax.x += tDelta.x; chunkNorm.x = -stepDir.x; }
        if (tMax.y <= tNextChunk) { cc.y += stepDir.y; tMax.y += tDelta.y; if (chunkNorm.x == 0) chunkNorm.y = -stepDir.y; }
        if (tMax.z <= tNextChunk) { cc.z += stepDir.z; tMax.z += tDelta.z; if (chunkNorm.x == 0 && chunkNorm.y == 0) chunkNorm.z = -stepDir.z; }
    }

    hitBuf.hits[rIdx] = miss;
}
""";

    private static string BuildSceneCameraGlsl(bool fast64Only) => $$"""
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ChunkDirBuffer { uvec4 entries[]; } chunkDir;
layout(set = 0, binding = 1, std430) readonly buffer TreeArenaBuffer { uint words[]; } arena;
layout(set = 0, binding = 2, std430) writeonly buffer RgbaBuffer { uint pixels[]; } rgbaBuf;

layout(push_constant) uniform CameraPush {
    vec4 camOriginMaxDist;
    vec4 rayCornerFog;
    vec4 rayStepU;
    vec4 rayStepV;
    uvec4 gridAndChunk;
    vec4 sunAndFlags;
} pc;

{{(fast64Only ? Fast64OnlyHelpersGlsl : FastTraceTree64HelpersGlsl)}}

uint packRgba(vec3 c) {
    uvec3 u = uvec3(clamp(c, 0.0, 1.0) * 255.0 + 0.5);
    return u.r | (u.g << 8u) | (u.b << 16u) | 0xFF000000u;
}

bool traceWorld(vec3 origin, vec3 dir, float maxDist, out float hitDist, out uint hitMat, out ivec3 hitNorm) {
    int gridX = int(pc.gridAndChunk.x);
    int gridY = int(pc.gridAndChunk.y);
    int gridZ = int(pc.gridAndChunk.z);
    {{(fast64Only ? "const float sideF = 64.0; const float invSide = 0.015625;" : "int chunkSide = 1 << int(pc.gridAndChunk.w); float sideF = float(chunkSide); float invSide = 1.0 / sideF;")}}
    vec3 worldMax = vec3(float(gridX) * sideF, float(gridY) * sideF, float(gridZ) * sideF);

    float enter = -1e30, leave = 1e30;
    ivec3 entryN = ivec3(0);
    for (int ax = 0; ax < 3; ++ax) {
        float o = origin[ax], d = dir[ax];
        if (abs(d) < 1e-20) {
            if (o < 0.0 || o >= worldMax[ax]) return false;
        } else {
            float invA = 1.0 / d;
            float a = (0.0 - o) * invA;
            float b = (worldMax[ax] - o) * invA;
            float nearT = min(a, b), farT = max(a, b);
            if (nearT > enter) {
                enter = nearT;
                entryN = ivec3(0);
                entryN[ax] = d > 0.0 ? -1 : 1;
            }
            leave = min(leave, farT);
        }
    }

    leave = min(leave, maxDist);
    float t = max(enter, 0.0);
    if (leave <= t) return false;

    bvec3 move = greaterThanEqual(abs(dir), vec3(1e-20));
    vec3 inv = vec3(
        move.x ? 1.0 / dir.x : 0.0,
        move.y ? 1.0 / dir.y : 0.0,
        move.z ? 1.0 / dir.z : 0.0);
    vec3 absInv = vec3(
        move.x ? abs(inv.x) : 1e30,
        move.y ? abs(inv.y) : 1e30,
        move.z ? abs(inv.z) : 1e30);
    ivec3 stepDir = ivec3(dir.x > 0.0 ? 1 : -1, dir.y > 0.0 ? 1 : -1, dir.z > 0.0 ? 1 : -1);
    ivec3 posStep = ivec3(dir.x > 0.0 ? 1 : 0, dir.y > 0.0 ? 1 : 0, dir.z > 0.0 ? 1 : 0);

    vec3 pStart = origin + dir * t;
    ivec3 cc = clamp(ivec3(floor(pStart * invSide)), ivec3(0), ivec3(gridX - 1, gridY - 1, gridZ - 1));
    vec3 tDelta = absInv * sideF;
    vec3 tMax = vec3(
        move.x ? (float(cc.x + posStep.x) * sideF - origin.x) * inv.x : 1e30,
        move.y ? (float(cc.y + posStep.y) * sideF - origin.y) * inv.y : 1e30,
        move.z ? (float(cc.z + posStep.z) * sideF - origin.z) * inv.z : 1e30);

    if (move.x) {
        if (tMax.x <= t && cc.x != (posStep.x != 0 ? gridX - 1 : 0)) { cc.x += stepDir.x; tMax.x += tDelta.x; }
        else if ((tMax.x - tDelta.x) > t && cc.x != (posStep.x != 0 ? 0 : gridX - 1)) { cc.x -= stepDir.x; tMax.x -= tDelta.x; }
    }
    if (move.y) {
        if (tMax.y <= t && cc.y != (posStep.y != 0 ? gridY - 1 : 0)) { cc.y += stepDir.y; tMax.y += tDelta.y; }
        else if ((tMax.y - tDelta.y) > t && cc.y != (posStep.y != 0 ? 0 : gridY - 1)) { cc.y -= stepDir.y; tMax.y -= tDelta.y; }
    }
    if (move.z) {
        if (tMax.z <= t && cc.z != (posStep.z != 0 ? gridZ - 1 : 0)) { cc.z += stepDir.z; tMax.z += tDelta.z; }
        else if ((tMax.z - tDelta.z) > t && cc.z != (posStep.z != 0 ? 0 : gridZ - 1)) { cc.z -= stepDir.z; tMax.z -= tDelta.z; }
    }

    ivec3 chunkNorm = enter >= 0.0 ? entryN : ivec3(0);
    int maxChunkSteps = gridX + gridY + gridZ + 4;

    for (int cs = 0; cs < maxChunkSteps && t < leave; ++cs) {
        if (cc.x < 0 || cc.x >= gridX || cc.y < 0 || cc.y >= gridY || cc.z < 0 || cc.z >= gridZ)
            break;

        float tNextChunk = min(tMax.x, min(tMax.y, tMax.z));
        float tChunkLeave = min(leave, tNextChunk);

        uint dirIdx = uint(cc.x + gridX * (cc.y + gridY * cc.z));
        uvec4 ce = chunkDir.entries[dirIdx];

        if (ce.x != 0xFFFFFFFFu) {
            if ((ce.x & 0x80000000u) != 0u) {
                hitDist = t;
                hitMat = ce.x & 0xFFFFu;
                hitNorm = chunkNorm;
                return true;
            }
            vec3 localOrigin = origin - vec3(float(cc.x) * sideF, float(cc.y) * sideF, float(cc.z) * sideF);
            float tSubEnter = t;
            float tSubLeave = tChunkLeave;
            ivec3 subNorm = chunkNorm;
            bool hitSub = true;
            {{(fast64Only ? "" : "if ((ce.z & 0x01000000u) == 0u)")}} {
                vec3 bMin = vec3(float(ce.z & 255u), float((ce.z >> 8u) & 255u), float((ce.z >> 16u) & 255u));
                vec3 bMax = vec3(float((ce.w & 255u) + 1u), float(((ce.w >> 8u) & 255u) + 1u), float(((ce.w >> 16u) & 255u) + 1u));
                float tx0 = -1e30, tx1 = 1e30;
                if (move.x) {
                    tx0 = ((posStep.x != 0 ? bMin.x : bMax.x) - localOrigin.x) * inv.x;
                    tx1 = ((posStep.x != 0 ? bMax.x : bMin.x) - localOrigin.x) * inv.x;
                } else if (localOrigin.x < bMin.x || localOrigin.x >= bMax.x) { hitSub = false; }
                float ty0 = -1e30, ty1 = 1e30;
                if (move.y) {
                    ty0 = ((posStep.y != 0 ? bMin.y : bMax.y) - localOrigin.y) * inv.y;
                    ty1 = ((posStep.y != 0 ? bMax.y : bMin.y) - localOrigin.y) * inv.y;
                } else if (localOrigin.y < bMin.y || localOrigin.y >= bMax.y) { hitSub = false; }
                float tz0 = -1e30, tz1 = 1e30;
                if (move.z) {
                    tz0 = ((posStep.z != 0 ? bMin.z : bMax.z) - localOrigin.z) * inv.z;
                    tz1 = ((posStep.z != 0 ? bMax.z : bMin.z) - localOrigin.z) * inv.z;
                } else if (localOrigin.z < bMin.z || localOrigin.z >= bMax.z) { hitSub = false; }
                if (hitSub) {
                    float enterBox = max(tx0, max(ty0, tz0));
                    tSubLeave = min(tChunkLeave, min(tx1, min(ty1, tz1)));
                    if (enterBox > tSubEnter) {
                        tSubEnter = enterBox;
                        subNorm = ivec3(0);
                        if (move.x && tx0 >= enterBox) subNorm.x = -stepDir.x;
                        else if (move.y && ty0 >= enterBox) subNorm.y = -stepDir.y;
                        else if (move.z && tz0 >= enterBox) subNorm.z = -stepDir.z;
                    }
                    hitSub = (tSubEnter < tSubLeave);
                }
            }
            if (hitSub) {
                uint hl; ivec3 hc;
                bool isV2 = (ce.z & 0x02000000u) != 0u;
                uint leafWBase = ce.x + 8u + ((ce.w >> 24u) << 3u);
                {{(fast64Only
                    ? "bool ok = traceChunkTree64Fast64(ce.x, ce.y & 0x0FFFFFFFu, isV2, leafWBase, localOrigin, dir, inv, absInv, stepDir, posStep, move, tSubEnter, tSubLeave, subNorm, hitDist, hitMat, hl, hc, hitNorm);"
                    : "int lv = int(ce.y >> 28u); bool ok = (lv == 6) ? traceChunkTree64Fast64(ce.x, ce.y & 0x0FFFFFFFu, isV2, leafWBase, localOrigin, dir, inv, absInv, stepDir, posStep, move, tSubEnter, tSubLeave, subNorm, hitDist, hitMat, hl, hc, hitNorm) : traceChunkTree64Generic(ce.x, ce.y & 0x0FFFFFFFu, lv, isV2, localOrigin, dir, inv, move, tSubEnter, tSubLeave, subNorm, hitDist, hitMat, hl, hc, hitNorm);")}}
                if (ok) return true;
            }
        }

        if (tNextChunk >= leave) break;
        t = max(t, tNextChunk);
        chunkNorm = ivec3(0);
        if (tMax.x <= tNextChunk) { cc.x += stepDir.x; tMax.x += tDelta.x; chunkNorm.x = -stepDir.x; }
        if (tMax.y <= tNextChunk) { cc.y += stepDir.y; tMax.y += tDelta.y; if (chunkNorm.x == 0) chunkNorm.y = -stepDir.y; }
        if (tMax.z <= tNextChunk) { cc.z += stepDir.z; tMax.z += tDelta.z; if (chunkNorm.x == 0 && chunkNorm.y == 0) chunkNorm.z = -stepDir.z; }
    }
    return false;
}

void main() {
    uint width = floatBitsToUint(pc.rayStepU.w);
    uint height = floatBitsToUint(pc.rayStepV.w);
    uvec2 pix = gl_GlobalInvocationID.xy;
    if (pix.x >= width || pix.y >= height) return;

    vec3 dir = normalize(pc.rayCornerFog.xyz + (float(pix.x) + 0.5) * pc.rayStepU.xyz + (float(pix.y) + 0.5) * pc.rayStepV.xyz);
    vec3 sky = mix(vec3(0.72, 0.84, 0.96), vec3(0.22, 0.45, 0.82), clamp(dir.y * 1.4 + 0.1, 0.0, 1.0));

    float hitDist;
    uint hitMat;
    ivec3 hitNorm;
    if (!traceWorld(pc.camOriginMaxDist.xyz, dir, pc.camOriginMaxDist.w, hitDist, hitMat, hitNorm)) {
        rgbaBuf.pixels[pix.y * width + pix.x] = packRgba(sky);
        return;
    }

    vec3 n = vec3(hitNorm);
    float ndl = max(0.0, dot(n, pc.sunAndFlags.xyz));
    float shadow = 1.0;
{{(fast64Only ? "" : """
    uint flags = floatBitsToUint(pc.sunAndFlags.w);
    if ((flags & 1u) != 0u && ndl > 0.0) {
        vec3 hitPos = pc.camOriginMaxDist.xyz + dir * hitDist + n * 0.02;
        float sd; uint sm; ivec3 sn;
        if (traceWorld(hitPos, pc.sunAndFlags.xyz, 256.0, sd, sm, sn))
            shadow = 0.25;
    }
""")}}

    vec3 albedo = vec3(0.50, 0.50, 0.52);
    if (hitMat == 2u) albedo = vec3(0.28, 0.58, 0.24);
    else if (hitMat == 3u) albedo = vec3(0.92, 0.95, 0.98);
    else if (hitMat == 4u) albedo = vec3(0.82, 0.76, 0.56);
    else if (hitMat == 5u) albedo = vec3(0.14, 0.42, 0.72);

    vec3 col = albedo * (0.28 + 0.72 * ndl * shadow);
    float fog = clamp(hitDist * pc.rayCornerFog.w, 0.0, 1.0);
    col = mix(col, sky, fog * fog);
    rgbaBuf.pixels[pix.y * width + pix.x] = packRgba(col);
}
""";

    private static CameraPush BuildCameraPush(
        in GpuSceneCamera camera,
        int gridX, int gridY, int gridZ,
        int chunkLevels,
        int width, int height)
    {
        float aspect = (float)width / height;
        float halfH = camera.TanHalfFovY;
        float halfW = halfH * aspect;
        Vector3 corner = camera.Forward - halfW * camera.Right + halfH * camera.Up;
        Vector3 stepU = (2f * halfW / width) * camera.Right;
        Vector3 stepV = (-2f * halfH / height) * camera.Up;
        Vector3 sun = camera.SunDirection.LengthSquared() > 1e-6f
            ? Vector3.Normalize(camera.SunDirection)
            : Vector3.Normalize(new Vector3(0.55f, 0.72f, 0.42f));
        float invFog = 1f / (camera.FogDistance > 0f ? camera.FogDistance : 1350f);

        return new CameraPush
        {
            CamOriginMaxDist = new Vector4(camera.Origin, camera.MaxDistance),
            RayCornerFog = new Vector4(corner, invFog),
            RayStepU = new Vector4(stepU, BitConverter.UInt32BitsToSingle((uint)width)),
            RayStepV = new Vector4(stepV, BitConverter.UInt32BitsToSingle((uint)height)),
            GridX = (uint)gridX,
            GridY = (uint)gridY,
            GridZ = (uint)gridZ,
            ChunkLevels = (uint)chunkLevels,
            SunAndFlags = new Vector4(sun, BitConverter.UInt32BitsToSingle(camera.Flags))
        };
    }

    /// <summary>Binds a packed chunk directory, VRAM Tree64 arena, and direct RGBA8 output framebuffer.</summary>
    public CameraBinding BindCameraOutput(
        Buffer chunkDirBuffer, ulong chunkDirBytes,
        Buffer treeArenaBuffer, ulong treeArenaBytes,
        Buffer rgbaBuffer, ulong rgbaBytes,
        ulong chunkDirOffset = 0, ulong treeArenaOffset = 0, ulong rgbaOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var layout = _cameraSetLayout;
        var alloc = new DescriptorSetAllocateInfo
        {
            SType = StructureType.DescriptorSetAllocateInfo,
            DescriptorPool = _pool,
            DescriptorSetCount = 1,
            PSetLayouts = &layout
        };
        Check(_vk.AllocateDescriptorSets(_device, in alloc, out var set));

        DescriptorBufferInfo* infos = stackalloc DescriptorBufferInfo[3]
        {
            new(chunkDirBuffer, chunkDirOffset, chunkDirBytes),
            new(treeArenaBuffer, treeArenaOffset, treeArenaBytes),
            new(rgbaBuffer, rgbaOffset, rgbaBytes)
        };
        WriteDescriptorSet* writes = stackalloc WriteDescriptorSet[3];
        for (uint i = 0; i < 3; i++)
        {
            writes[i] = new WriteDescriptorSet
            {
                SType = StructureType.WriteDescriptorSet,
                DstSet = set,
                DstBinding = i,
                DescriptorCount = 1,
                DescriptorType = DescriptorType.StorageBuffer,
                PBufferInfo = infos + i
            };
        }
        _vk.UpdateDescriptorSets(_device, 3, writes, 0, null);
        return new CameraBinding(this, set, rgbaBytes);
    }

    /// <summary>
    /// Records a single-pass GPU camera-raygen + multi-chunk Tree64 DDA + shaded RGBA8 frame render in 8x8 2D tiles.
    /// Zero CPU ray generation and zero ray-buffer uploads are required.
    /// </summary>
    public void RecordRenderCamera(
        CommandBuffer cmd,
        CameraBinding binding,
        in GpuSceneCamera camera,
        int gridX, int gridY, int gridZ,
        int chunkLevels,
        int width, int height)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(binding);
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (gridX <= 0 || gridY <= 0 || gridZ <= 0) throw new ArgumentOutOfRangeException(nameof(gridX));
        if (chunkLevels is < 1 or > 10) throw new ArgumentOutOfRangeException(nameof(chunkLevels));
        if (binding.RgbaBytes < (ulong)width * (ulong)height * sizeof(uint))
            throw new ArgumentException("RGBA buffer capacity is smaller than width * height * 4 bytes.", nameof(binding));

        var pc = BuildCameraPush(in camera, gridX, gridY, gridZ, chunkLevels, width, height);

        var pipe = (chunkLevels == 6 && (camera.Flags & 1u) == 0u) ? _cameraFast64Pipeline : _cameraGeneralPipeline;
        var set = binding.Set;
        _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, pipe);
        _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _cameraLayout, 0, 1, in set, 0, null);
        _vk.CmdPushConstants(cmd, _cameraLayout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(CameraPush), &pc);
        _vk.CmdDispatch(cmd, ((uint)width + 7u) / 8u, ((uint)height + 7u) / 8u, 1u);

        var post = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.TransferReadBit
        };
        _vk.CmdPipelineBarrier(cmd, PipelineStageFlags.ComputeShaderBit,
            PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit, 0, 1, in post, 0, null, 0, null);
    }

    /// <summary>Binds a packed chunk directory, VRAM Tree64 arena, ray query buffer, and hit output buffer.</summary>
    public RayBatchBinding BindRayBatch(
        Buffer chunkDirBuffer, ulong chunkDirBytes,
        Buffer treeArenaBuffer, ulong treeArenaBytes,
        Buffer rayBuffer, ulong rayBytes,
        Buffer hitBuffer, ulong hitBytes,
        ulong chunkDirOffset = 0, ulong treeArenaOffset = 0, ulong rayOffset = 0, ulong hitOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var layout = _rayBatchSetLayout;
        var alloc = new DescriptorSetAllocateInfo
        {
            SType = StructureType.DescriptorSetAllocateInfo,
            DescriptorPool = _pool,
            DescriptorSetCount = 1,
            PSetLayouts = &layout
        };
        Check(_vk.AllocateDescriptorSets(_device, in alloc, out var set));

        DescriptorBufferInfo* infos = stackalloc DescriptorBufferInfo[4]
        {
            new(chunkDirBuffer, chunkDirOffset, chunkDirBytes),
            new(treeArenaBuffer, treeArenaOffset, treeArenaBytes),
            new(rayBuffer, rayOffset, rayBytes),
            new(hitBuffer, hitOffset, hitBytes)
        };
        WriteDescriptorSet* writes = stackalloc WriteDescriptorSet[4];
        for (uint i = 0; i < 4; i++)
        {
            writes[i] = new WriteDescriptorSet
            {
                SType = StructureType.WriteDescriptorSet,
                DstSet = set,
                DstBinding = i,
                DescriptorCount = 1,
                DescriptorType = DescriptorType.StorageBuffer,
                PBufferInfo = infos + i
            };
        }
        _vk.UpdateDescriptorSets(_device, 4, writes, 0, null);
        return new RayBatchBinding(this, set, rayBytes, hitBytes);
    }

    /// <summary>Records a single-pass two-level hierarchical scene raytrace across the full chunk grid.</summary>
    public void RecordRayBatch(
        CommandBuffer cmd,
        RayBatchBinding binding,
        int gridX, int gridY, int gridZ,
        int chunkLevels,
        int rayCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(binding);
        if (rayCount <= 0) throw new ArgumentOutOfRangeException(nameof(rayCount));
        if (gridX <= 0 || gridY <= 0 || gridZ <= 0) throw new ArgumentOutOfRangeException(nameof(gridX));
        if (chunkLevels is < 1 or > 10) throw new ArgumentOutOfRangeException(nameof(chunkLevels));
        if (binding.RayBytes < (ulong)rayCount * (ulong)sizeof(GpuRayQuery)
            || binding.HitBytes < (ulong)rayCount * (ulong)sizeof(GpuRayHitResult))
            throw new ArgumentException("Ray or hit buffer capacity is smaller than rayCount.", nameof(binding));

        var pc = new RayBatchPush
        {
            RayCount = (uint)rayCount,
            GridX = (uint)gridX,
            GridY = (uint)gridY,
            GridZ = (uint)gridZ,
            ChunkLevels = (uint)chunkLevels
        };
        var set = binding.Set;
        _vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, _rayBatchPipeline);
        _vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, _rayBatchLayout, 0, 1, in set, 0, null);
        _vk.CmdPushConstants(cmd, _rayBatchLayout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(RayBatchPush), &pc);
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

    /// <summary>Releases Vulkan pipelines, layouts, and descriptor pool.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_cameraGeneralPipeline.Handle != 0) _vk.DestroyPipeline(_device, _cameraGeneralPipeline, null);
        if (_cameraFast64Pipeline.Handle != 0) _vk.DestroyPipeline(_device, _cameraFast64Pipeline, null);
        if (_rayBatchPipeline.Handle != 0) _vk.DestroyPipeline(_device, _rayBatchPipeline, null);
        if (_cameraLayout.Handle != 0) _vk.DestroyPipelineLayout(_device, _cameraLayout, null);
        if (_rayBatchLayout.Handle != 0) _vk.DestroyPipelineLayout(_device, _rayBatchLayout, null);
        if (_pool.Handle != 0) _vk.DestroyDescriptorPool(_device, _pool, null);
        if (_cameraSetLayout.Handle != 0) _vk.DestroyDescriptorSetLayout(_device, _cameraSetLayout, null);
        if (_rayBatchSetLayout.Handle != 0) _vk.DestroyDescriptorSetLayout(_device, _rayBatchSetLayout, null);
    }

    /// <summary>Descriptor binding for <see cref="VulkanTree64SceneRenderer.RecordRenderCamera"/>.</summary>
    public sealed class CameraBinding : IDisposable
    {
        internal readonly VulkanTree64SceneRenderer Owner;
        internal readonly DescriptorSet Set;
        internal readonly ulong RgbaBytes;
        private bool _disposed;

        internal CameraBinding(VulkanTree64SceneRenderer owner, DescriptorSet set, ulong rgbaBytes)
        {
            Owner = owner; Set = set; RgbaBytes = rgbaBytes;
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

    /// <summary>Descriptor binding for <see cref="VulkanTree64SceneRenderer.RecordRayBatch"/>.</summary>
    public sealed class RayBatchBinding : IDisposable
    {
        internal readonly VulkanTree64SceneRenderer Owner;
        internal readonly DescriptorSet Set;
        internal readonly ulong RayBytes;
        internal readonly ulong HitBytes;
        private bool _disposed;

        internal RayBatchBinding(VulkanTree64SceneRenderer owner, DescriptorSet set, ulong rayBytes, ulong hitBytes)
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
