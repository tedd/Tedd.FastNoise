# FastNoise2 CPU & Vulkan GPU Renderer Benchmarks

## Environment & Methodology

- **Host CPU:** AMD Ryzen 9 5950X (16 cores / 32 logical processors, 2 CCDs)
- **GPU:** NVIDIA GeForce RTX 4090 (Vulkan 1.3, pure `FP32` compute — no `shaderFloat64`)
- **Runtime:** `.NET 10.0.16`, Windows x64, Release builds
- **Full-Scene Target:** `16 × 2 × 16 = 512` chunks of `64³` voxels = **`1,024 × 128 × 1,024` (`134,217,728` voxels)** of procedural hills, alpine ridges, 3D overhangs, carved 3D caves, snow/grass/sand/stone/water, and mixed LODs (`minLeafLevel = 0` near camera, `2` distant), with a moving orbit camera every frame.
- **Verification:** All GPU renders verified against an independent CPU `Tree64<ushort>.Raycast` scene oracle (`576/576 = 100.00%` exact RGBA match); compacted GPU `Tree64<ushort>` buffers verified for structural validity (`Tree64.IsWellFormed()`) and `100.000%` voxel parity against CPU `Voxtree64Compiler`.
- **Statistical Protocol:** DotNetLab `compare_builds` in `confirmatory` mode across **10 interleaved fresh-process blocks** (`bin-baseline` vs `bin-candidate-p6`, deterministic seed `42`), plus EventPipe CPU and allocation profiling captures before and after optimization.

---

## 1. Confirmatory 10-Block Fresh-Process GPU Results

| Scenario | Baseline Mean | Optimized Mean | Steady-State / Pure GPU | Speedup | Statistics |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`gpu.full_scene.render_1080p`** *(512 chunks, `1920×1080`)* | `165.64 ms` (`6.04 FPS`) | **`0.513 ms` (`1,950 FPS`)** | `0.328 ms` wall (`3,053 FPS`) · **`0.302 ms` GPU (`3,311 FPS`)** | **`323×` mean** (`345×` geo, `-99.71%`) | `SNR=55.5`, `p=1.01e-12`, `zero_overlap=true` |
| **`gpu.full_scene.render_4k`** *(512 chunks, `3840×2160`)* | `726.65 ms` (`1.38 FPS`) | **`1.176 ms` (`850 FPS`)** | **`0.858 ms` wall (`1,166 FPS`)** | **`618×` mean** (`629×` geo, `-99.84%`) | `SNR=98.4`, `p=5.88e-15`, `zero_overlap=true` |
| **`gpu.single_chunk.raytrace_1080p`** *(`64³`, `1920×1080`)* | `0.418 ms` (`2,392 FPS`) | **`0.211 ms` (`4,729 FPS`)** | **`0.108 ms` GPU** | **`1.98×`** (`-49.44%`) | `SNR=48.8`, `p=3.22e-12`, `zero_overlap=true` |
| **`gpu.full_scene.generate_64chunks`** *(LOD 0 + collapse/compact)* | `3.223 ms` (`161.9 KB/op`) | **`3.065 ms` (`0.05 B/op`)** | **`0.938 ms` GPU (`68,230 chunks/s`, `17.9 GVoxels/s`)** | **`-4.95%` wall / `-18.14%` CPU** *(producing `~2.8×` smaller trees)* | `p=0.00015`, CPU cycles `zero_overlap=true` |
| **`gpu.single_chunk.generate_lod0`** *(single `64³` chunk)* | `0.139 ms` (`2,592 B/op`) | `0.175 ms` (`0 B/op`) | `0 B/op` producer allocs | `+35 µs` trade-off *(buys `~2.8×` smaller trees & `-20%` render time)* | `build-cmp-8ac3868c31c640898f605869dbb17755` |

### Directional Sun Shadows (`Flags = 1`, primary + shadow ray per pixel, `1920×1080`)

| View | Pure GPU Time | Effective GPU FPS |
| :--- | ---: | ---: |
| Benchmark Frame 0 (`fn2-scene-shadows-1080p.png`) | **`0.457 ms`** | **`2,189 FPS`** |
| Orbit Frame 96 — Alpine Peaks & Valley Lake (`fn2-scene-orbit-shadows-1080p.png`) | **`0.446 ms`** | **`2,240 FPS`** |
| Low-Altitude Valley Close-Up | **`0.301 ms`** | **`3,328 FPS`** |

---

## 2. Multi-Pass GPU Optimization Progression (`1920×1080` Full Scene)

| Pass | Optimization | Measured Effect | Disposition |
| :--- | :--- | :--- | :--- |
| **Baseline** | Multi-dispatch per-chunk compositor (`421` dispatches, `66 MB` CPU raygen/upload, `33 MB` hit writeback) | `165.64 ms` (`6.04 FPS`) | Baseline |
| **Pass 1** | Single-pass `VulkanTree64SceneRenderer` + contiguous VRAM `TreeArenaBuffer` | `151.28 → 24.00 ms` (`6.30×`) | Kept |
| **Pass 2** | GPU push-constant frustum raygen + `8×8` coherent tiles + direct RGBA8 output + empty-chunk skip | `26.01 → 3.69 ms` (`7.05×`, `-98.8%` CPU cycles) | Kept |
| **Pass 3** | Register-resident 3-level nested `4×4×4` DDA (`traceChunkTree64Fast64`) eliminating local-memory stack spills | `3.30 → 1.30 ms` (`2.53×`, `>100×` cumulative) | Kept |
| **Pass 4** | 1/8-res coarse depth prepass | `+10.3%` regression (extra compute barrier + uncollapsed air subtrees) | Reverted |
| **Pass 4B** | Dedicated zero-local-memory `_cameraFast64Pipeline` (`levels == 6`) + static submit delegate | `168 → 0 B/op`, removed general-path local-memory reservation | Kept |
| **Pass 5A** | GPU bottom-up empty & uniform collapse + top-down live compaction with pre-baked indirect dispatch buffers | Chunks `~2.8×` smaller (`389 → 138 KB`), 1080p `-19.5%` (`0.460 → 0.370 ms`), 4K `-21.8%` | Kept |
| **Pass 5B-1** | Prebaked octave matrices + `[InlineArray(32)]` zero-alloc `FillGpuFrames` + `[DoesNotReturn]` throw helpers | Producer allocs `161,856 → 0 B/op`, `-11.55%` CPU cycles | Kept |
| **Pass 5B-2** | Demand-scheduled dead-branch GLSL + `4×4` shared 2D column cache | Neutral (`+1.5%`, `p=1.0`; serial generation was ~90% barrier-bound) | Reverted |
| **Pass 5B-3** | Wave-batched `VulkanTree64Producer.RecordBatch` collapsing `768` barriers → `12` wave barriers | `generate_64chunks` `-39.4%` wall (`5.019 → 3.044 ms`), `0.938 ms` GPU, `-48.0%` CPU cycles | Kept |
| **Pass 6** | 16-byte L1-resident `uvec4` `GpuSceneChunkEntry` with exact 1-voxel-tight occupied sub-AABB (`FromEncodedPacket`) | 1080p `-18.9%` (`0.404 → 0.328 ms`, `0.302 ms` GPU), 4K `-31.0%` (`1.254 → 0.858 ms`) | Kept |

### EventPipe Allocation & GC Diff (Before vs After)

- **Sampled allocations:** `103.58 MB → 0.60 MB` (**`-99.51%`** rate)
- **GC cycles:** `6 → 0` (**`-100%`**)
- **Max GC pause:** `10.13 ms → 0.527 ms` (**`-94.8%`**)

---

## 3. CPU `FastNoise2` Benchmarks (Ryzen 9 5950X, 32 Threads)

### Top-Down Sparse `Tree64<ushort>` Compilation (`64³` = `262,144` voxels, Terrain + Overhangs + 3D Caves)

| Pipeline | Median Time | Speedup vs v1 | Encoded Size |
| :--- | ---: | ---: | ---: |
| Baseline (`Tedd.FastNoise` v1 dense arrays → `Octree<ushort>`) | `3.696 ms` | `1.0×` | `55,854 B` |
| **`FastNoise2` Top-Down → `Tree64<ushort>` (LOD 0 / `1³`, zero dense buffer)** | **`3.463 ms`** | **`1.1×`** | `127,508 B` *(word-aligned GPU layout)* |
| **`FastNoise2` Top-Down → `Tree64<ushort>` (LOD 2 / `4³` distant chunk)** | **`0.275 ms`** | **`13.4×`** | **`4,208 B`** (`13.3×` smaller) |
| **`FastNoise2` Top-Down → `Tree64<ushort>` (Empty sky chunk, O(1) root collapse)** | **`0.215 ms`** | **`17.2×`** | **`16 B`** |

### Raw 3D Volume Fill (`16 × 256 × 16` = `65,536` voxels, 4-octave fBm at `X, Z = 5,000,100`)

| Generator | 1-Core AVX2 SIMD | 32-Thread Parallel |
| :--- | ---: | ---: |
| `Tedd.FastNoise` v1 (`OpenSimplex2`) | `1.866 ms` | `0.762 ms` |
| **`FastNoise2` `Gradient` (Rotated Octaves)** | **`1.219 ms` (`1.5×`)** | **`0.236 ms` (`3.2×`)** |
| **`FastNoise2` `Gradient` (Axis-Aligned, plane-cached)** | **`0.458 ms` (`4.1×`)** | **`0.147 ms` (`5.2×`)** |
| **`FastNoise2` `Value` (Plane-cached)** | **`0.292 ms` (`6.4×`)** | **`0.061 ms` (`12.5×`)** |
