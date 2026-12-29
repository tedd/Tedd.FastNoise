# Tedd.FastNoise2.Gpu

Pure-`FP32` Vulkan compute noise, wave-batched top-down GPU `Tree64<ushort>` sparse voxel terrain
compilation with bottom-up collapse and live compaction, and real-time multi-chunk hierarchical DDA
voxel raytracing.

Targets .NET 10, uses Silk.NET Vulkan and shaderc, and shares the exact 32-bit word-aligned
`Tedd.Voxtree` `Tree64<ushort>` binary layout between VRAM, CPU, and disk. Requires no
`shaderFloat64`.

```powershell
dotnet add package Tedd.FastNoise2.Gpu
```

## Components

- **`VulkanNoiseProducer2`:** Compiles `FastNoiseGenerator2` / `CompiledGraph2` into pure-`FP32`
  SPIR-V compute pipelines for bulk 2D/3D GPU noise fields.
- **`VulkanTree64Producer`:** Zero-CPU-roundtrip `vkCmdDispatchIndirect` top-down GPU `Tree64<ushort>`
  builder with bottom-up empty/uniform collapse, live node/value compaction (`~2.8×` smaller VRAM
  footprint), zero-allocation `[InlineArray(32)]` staging, and wave-batched `RecordBatch`
  (`68,230` compacted `64³` chunks/s = `17.9 GVoxels/s` on RTX 4090).
- **`VulkanTree64RayTracer`:** Single-chunk hierarchical 64-tree GPU DDA raytracer with
  register-resident 3-level nested `4×4×4` traversal (`traceChunkTree64Fast64`, `0.108 ms` GPU at
  1080p on RTX 4090).
- **`VulkanTree64SceneRenderer`:** Multi-chunk GPU scene renderer reading a contiguous `Tree64` VRAM
  arena through 16-byte L1-resident `uvec4` `GpuSceneChunkEntry` descriptors with exact 1-voxel-tight
  occupied sub-AABB culling (`FromEncodedPacket`), GPU push-constant frustum raygen, `8×8` coherent
  tiles, zero-local-memory fast-64 pipeline, and optional real-time directional sun shadows.

## Measured throughput (NVIDIA GeForce RTX 4090, 512 chunks = `1,024×128×1,024` = `134.2M` voxels)

- **Full-scene 1080p (`1920×1080`):** `0.302 ms` GPU (`3,311 FPS`, `6.87 BRays/s`), `0.513 ms` (`1,950 FPS`) 10-block fresh-process confirmatory (`323×` over multi-dispatch baseline), `0.457 ms` GPU (`2,189 FPS`) with directional sun shadows.
- **Full-scene native 4K (`3840×2160`):** `0.858 ms` steady-state (`1,166 FPS`), `1.176 ms` (`850 FPS`) 10-block fresh-process confirmatory (`618×` over baseline).
- **64-chunk compacted LOD 0 generation (`RecordBatch`):** `0.938 ms` GPU (`68,230 chunks/s`, `17.9 GVoxels/s`, `0 B/op` producer allocations).

## Quick start

```csharp
using Tedd.FastNoise2.Gpu;

// 1. Generate compacted Tree64<ushort> chunks in wave-batched GPU passes
using var producer = new VulkanTree64Producer(vk, device, compiledGraph);
producer.RecordBatch(commandBuffer, bindings, requests, maxLevels: 6);

// 2. Register each chunk into a contiguous VRAM arena with 1-voxel-tight sub-AABB culling
GpuSceneChunkEntry entry = GpuSceneChunkEntry.FromEncodedPacket(arenaBaseWord, encodedWords);

// 3. Render a multi-chunk scene directly to an RGBA8 storage buffer in one compute pass
using var renderer = new VulkanTree64SceneRenderer(vk, device);
renderer.RecordRenderCamera(commandBuffer, binding, width: 1920, height: 1080,
    gridX: 16, gridY: 2, gridZ: 16, chunkLevels: 6, in camera);
```

See the full documentation, visual renders, and DotNetLab confirmatory benchmarks at
[tedd.no/Tedd.FastNoise](https://tedd.no/Tedd.FastNoise/#fastnoise2).
