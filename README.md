# Tedd.FastNoise

[![CI](https://github.com/tedd/Tedd.FastNoise/actions/workflows/ci.yml/badge.svg)](https://github.com/tedd/Tedd.FastNoise/actions/workflows/ci.yml)
[![NuGet](https://img.shields.io/nuget/v/Tedd.FastNoise.svg)](https://www.nuget.org/packages/Tedd.FastNoise/)
[![Docs](https://img.shields.io/badge/docs-github%20pages-blue)](https://tedd.no/Tedd.FastNoise/)

Deterministic coherent noise for voxel worlds and terrain, built for bulk generation.

Perlin, OpenSimplex2, Value and Cellular noise in 2D and 3D, with fractal layering, domain warping,
a fusing layer stack and level-of-detail control. Single-point sampling when you need one value;
SIMD and multi-core volume fills when you need a million.

The algorithms started as a port of [FastNoiseLite](https://github.com/Auburn/FastNoiseLite), with
the generation loop rebuilt around filling buffers instead of answering one question at a time.
Where the two still agree, the port is verified against the original; where this library goes
further, it goes further.

```csharp
var noise = new NoiseGenerator(seed: 1337)
{
    NoiseType = NoiseType.OpenSimplex2,
    FractalType = FractalType.FBm,
    Octaves = 5,
    Frequency = 0.005f,
};

// One 16x16x256 world column, vectorised across every core.
var density = new float[16 * 256 * 16];
noise.Fill(density, new GridRegion3D(chunkX * 16, 0, chunkZ * 16, 16, 256, 16));
```

---

## Install

### FastNoise2 (FMA/AVX2, Top-Down `Tree64` & Real-Time Vulkan Raytracing)

```bash
dotnet add package Tedd.FastNoise2
dotnet add package Tedd.FastNoise2.Gpu
```

`Tedd.FastNoise2` adds FMA/AVX2 noise kernels with pure-`FP32` planetary coordinates, analytical 3D
derivatives, zero-mean LOD fractals, interval-bound `ProceduralGraph2` DAGs, and zero-dense-buffer
top-down `Tedd.Voxtree` `Tree64<ushort>` compilation. `Tedd.FastNoise2.Gpu` adds pure-`FP32` Vulkan
compute noise (no `shaderFloat64`), wave-batched GPU `Tree64` generation with bottom-up collapse
and compaction, and the `VulkanTree64SceneRenderer` multi-chunk DDA raytracer.

### FastNoise v1 (FastNoiseLite-Compatible Bit-Exact CPU & 4³ Brick GPU)

```bash
dotnet add package Tedd.FastNoise
```

For v1 Vulkan compute generation into GPU buffers:

```bash
dotnet add package Tedd.FastNoise.Gpu
```

The GPU packages include their respective CPU library as a dependency. The CPU packages need no graphics driver.

Targets .NET 10. Optional .NET 11 preview validation uses `-p:EnableNet11=true` until it ships.

---

## Why this exists

A noise library that only offers `GetNoise(x, y, z)` forces you to call it once per voxel. That
throws away the two things that make bulk generation fast: sixteen lanes of a vector register doing
the same arithmetic on adjacent coordinates, and the fact that a chunk's worth of samples is
independent work that can be spread across cores. Neither is available to a function that returns
one float.

So the primary API here is a fill:

- `Fill(destination, region)` for a rectangle or a box of samples
- a **layer stack** that runs several noise sources against coordinates held in registers, instead
  of a buffer per source
- a **level-of-detail policy** that drops octaves the sample grid cannot represent

Single-point sampling is still there, and still matches the reference exactly. It is just not where
the speed is.

---

## What you get

### Every CPU backend produces identical bytes

Scalar, SIMD and parallel fills are bit-for-bit equal, on x86 and on ARM, at any vector width. This
is a hard guarantee, and the test suite asserts it directly rather than checking values are close.

It matters because a float is usually compared against a threshold — `density > 0` decides whether
a voxel is stone or air — and a one-ULP disagreement between a client with AVX-512 and a server on
the scalar fallback is a whole block of disagreement about the world.

Two consequences fall out of that promise:

- The kernels are written **once**, generically over an operation set, and instantiated per lane
  width. Scalar and SIMD cannot drift because they are the same source.
- Fused multiply-add is deliberately **not** used. It would be faster and it would change results
  by a fraction of an ULP relative to a machine without it.

### A port that was checked, not hoped at

The kernels here are not transcriptions. Branchy corner selection became mask arithmetic, loops were
unrolled, the whole thing was made generic over lane width -- and every one of those rewrites is a
chance to change a value by an ULP and never notice.

So an unmodified copy of FastNoiseLite is vendored into the test project as an oracle, and
`CompatibilityTests` compares every kernel against it for exact equality across the full matrix of
noise types, fractal types, cellular variants, rotations and domain warps. That is what makes the
rewrites safe to make. It found two real bugs while this was being built, both float association
differences invisible to a tolerance-based test.

Those tests describe the port as it stands today, not a promise about tomorrow. This library will
diverge from upstream as it grows -- new algorithms, better quality, features FastNoiseLite has no
reason to carry -- and where it does, the corresponding oracle test goes with it. Pin a version if
you need output stability.

### Layer stacks that fuse

A world is built from layers: continents, then mountains, then hills, then surface detail, then a
mask that keeps the detail out of the ocean.

```csharp
var stack = new NoiseStack { Lod = LodPolicy.Automatic with { CullLayers = true } };

stack.Add(new NoiseLayer
{
    Source = new NoiseGenerator(1) { Frequency = 0.0002f, FractalType = FractalType.FBm, Octaves = 4 },
    FeatureSize = 2000f,
    Name = "continents",
});

stack.Add(new NoiseLayer
{
    Source = new NoiseGenerator(2) { Frequency = 0.002f, FractalType = FractalType.Ridged, Octaves = 5 },
    Blend = LayerBlend.Add,
    Amplitude = 0.4f,
    FeatureSize = 200f,
    Name = "mountains",
});

stack.Add(new NoiseLayer
{
    Source = new NoiseGenerator(3) { Frequency = 0.05f, NoiseType = NoiseType.Value },
    Amplitude = 0.02f,
    FeatureSize = 8f,
    Name = "surface detail",
});

var world = stack.Compile();          // immutable, thread-safe, hand it to workers
world.Fill(heights, new GridRegion2D(0, 0, 512, 512));
```

The obvious way to combine layers is to fill a buffer per layer and then walk the buffers adding
them up. Eight layers over a 512×512 tile means eight full passes writing a megabyte each, then a
ninth reading it all back.

`Compile()` flattens the stack into a flat array of layer plans, and the fill runs every layer
against the coordinates currently in a vector register, blending into an accumulator that never
leaves the register file. Total memory traffic is one write per output value regardless of layer
count.

Blends: `Add`, `Subtract`, `Multiply`, `Min`, `Max`, `Replace`, `Lerp`. The first layer to survive
culling initialises the accumulator; its blend is ignored.

### Zoom levels that cost what they should

Sampling an eight-octave fractal every 512 world units is not just wasteful, it is wrong. Octaves
with a wavelength below the sample spacing contribute aliasing, not detail — and when the camera
moves, the aliasing changes, so the distant landscape boils.

`LodPolicy` drops octaves the sample grid cannot carry, and (with `CullLayers`) skips whole layers
whose `FeatureSize` is below the spacing:

```csharp
var noise = new NoiseGenerator(1337)
{
    FractalType = FractalType.FBm,
    Octaves = 8,
    Lod = LodPolicy.Automatic,
};

noise.Fill(closeUp,  new GridRegion2D(0, 0, 256, 256, Step: 1f));      // all 8 octaves
noise.Fill(fromOrbit, new GridRegion2D(0, 0, 256, 256, Step: 4096f));  // 1 octave, and correct
```

`FadeLastOctave` ramps the finest surviving octave's amplitude across the cull boundary, so detail
appears smoothly as you approach rather than popping in. The ramp continues past the base octave:
once even the coarsest octave is finer than the sample grid, its amplitude falls to zero and the
field flattens to its mean.

That last part matters more than it sounds. The obvious alternative — keep one octave at full
amplitude so the field never vanishes — is what makes a zoomed-out view *keep its mountain peaks*.
Those are not mountains any more; they are the aliased remains of an octave the grid cannot carry,
and as the camera moves they slide and change shape instead of flattening. Pulling back should
smooth the landscape, exactly as the smallest mip of a texture is its average colour rather than one
arbitrarily chosen texel. If a view goes flat, that is the honest answer: nothing in the
configuration has features large enough to be visible at that spacing.

The normalisation constant is deliberately *not* recomputed for the reduced octave count —
renormalising would make the coarse rendering of a landscape a different height from the fine one,
and the terrain would visibly breathe as you flew toward it.

Off by default, because with it off the output is bit-identical to FastNoiseLite at any step.

`CompiledNoiseStack.DescribeActiveLayers(step)` tells you what a given zoom level will actually
evaluate, so you can check a policy does what you meant.

### Procedural graphs

`Tedd.FastNoise.Procedural` represents complete mathematical composites, not just noise stacks.
Typed inputs, noise, arithmetic, comparisons, conditionals, integer hashes and constant lookups
form an immutable multi-output program. Compilation folds constants, shares identical expressions
and removes unreachable nodes. Arithmetic order and binary32/binary64 boundaries remain explicit;
algebraic reassociation and multiply-add contraction are not enabled.

```csharp
using Tedd.FastNoise;
using Tedd.FastNoise.Procedural;

var noise = new NoiseGenerator(1337) { Frequency = 0.003f, FractalType = FractalType.FBm, Octaves = 4 };
var graph = new ProceduralGraph();
var x = graph.Input(0, ProceduralType.Float32);
var y = graph.Input(1, ProceduralType.Float32);
var z = graph.Input(2, ProceduralType.Float32);
var height = graph.Noise3D(noise, x, y, z) * graph.Constant(96f) + graph.Constant(64f);
var terrain = graph.Compile(height - y);
terrain.Evaluate(new double[] { 10, 20, 30 }, new double[1]);
```

Retain compiled programs across calls. `Fill` consumes interleaved input records and produces
interleaved output records using a generated SIMD delegate where available. Scalar execution uses
a generated delegate; NativeAOT uses the scalar interpreter fallback. `Stack3D` imports an existing
compiled stack with its LOD plan resolved at the requested spacing. Expose only necessary outputs
to allow elimination of unused fields. Specialize configuration and LOD constants when building
the graph; ordinary runtime inputs are not treated as constants.

The GPU package compiles the same graph into specialized GLSL/SPIR-V. Graph construction does
not make arbitrary C# methods GPU-executable: express their pure operations through graph nodes
and retain orchestration and stateful work outside the graph.

`ProceduralGeometry.IntersectsBox` and `IntersectsBoxShell` compose solid and hollow geometry
using half-open minimum/maximum XYZ tuples. They test positive-volume overlap with an entire voxel
footprint, so thin walls between sample centers remain represented at coarse resolution. Empty or
reversed bounds have no coverage. Combine these predicates with seeded layout expressions and
`Select` to produce material IDs; the same expressions compile for scalar, SIMD and GPU execution.

### Planetary terrain recipes

`ProceduralGraph` is the generic algorithm builder, not a fixed Earth preset. Applications supply
the seed, layers, relief, climate, biome thresholds and material rules as graph expressions.
FastNoise owns the typed intermediate representation, mathematical folding, shared-expression
elimination, LOD-resolved noise and CPU/GPU compilation. No Forcecraft dependency is required.

The [planet recipe sample](samples/Tedd.FastNoise.Gpu.Sample/PlanetRecipe.cs) composes continents,
ridged mountains, optional detail, moisture, surface materials and sea level. Its column graph
returns elevation and moisture; its voxel graph consumes those fields and signed elevation to
select air, stone, grass, sand, snow or water. These are illustrative Earth-like rules, not
Forcecraft's complete Earth generator. The same pattern accepts an application's own recipe.

```csharp
// Host policy becomes a specialization constant, not a per-voxel decision.
var resolvedDetail = graph.Select(graph.Constant(step <= detailCutoff), detail, graph.Constant(0d));
var elevation = continents * graph.Constant(relief) + resolvedDetail;
var columns = graph.Compile(elevation, moisture);
// Reuse columns.Evaluate/Fill on CPU, or pass columns plus a material graph to
// VulkanGraphTerrainProducer for column reuse and device-resident packed bricks.
```

Folding removes constant arithmetic and unreachable branches, not just intermediate memory
traffic. Repeated expressions share one node. Strict floating-point order is retained: the
compiler does not generally rewrite `(x * a) * b` to `x * (a * b)` or assume `x * 0` is zero.
CPU delegates and GPU shaders are specialized once per immutable recipe/LOD and then reused.
Runtime GPU specialization generates GLSL and compiles optimized SPIR-V; it is not a graph
interpreter running one instruction at a time on the device. Compilation has an up-front cost,
and fewer operations or transfers do not guarantee a faster complete workload.

### GPU, when you have one

`INoiseAccelerator` is the extension point: register one and `NoiseBackend.Gpu` routes large fills
to it. With none registered, `Gpu` silently means `Parallel`, and an accelerator can decline any
individual fill (too small, unsupported configuration) and get the CPU path instead. The fallback
chain is `Gpu → Parallel → Simd → Scalar`, and every link is tested.

For GPU-resident output, the optional [Tedd.FastNoise.Gpu](src/Tedd.FastNoise.Gpu/README.md)
project provides a Vulkan compute producer. `RecordNoise` writes float fields; `RecordTerrain`
writes compact voxel bricks compatible with Forcecraft10's production renderer. Both use
caller-owned devices, command buffers and storage buffers, with no required readback.

Create a LOD-resolved request with `noise.CreateRequest(region)` and pass it to the producer.
OpenSimplex2, Perlin and Value support None, FBm, Ridged and PingPong fractals. This explicit GPU
API is separate from `NoiseBackend.Gpu`; cross-device GPU bit equivalence is not guaranteed.

```csharp
// Reuse the renderer's Vulkan device and a StorageBuffer | TransferDst output buffer.
// Retain these objects until submitted GPU work has completed.
using var producer = new VulkanNoiseProducer(vk, physicalDevice, device);
using var output = producer.BindOutput(buffer, VoxelTerrainSettings.RequiredBytes(32));
var request = noise.CreateRequest(new GridRegion3D(0, 0, 0, 32, 32, 32, Step: 8));
producer.RecordTerrain(commandBuffer, output, request,
    new VoxelTerrainSettings(Height: 64, Amplitude: 96));
```

Use `Tedd.FastNoise.Gpu` for the Vulkan types above. A terrain cell is solid where
`noise * Amplitude + Height - worldY * VerticalScale > 0`. The output uses a directory of 4³
bricks, omits empty bricks and stores uniform bricks as one cell. It provides one opaque material;
the host supplies chunk eligibility, world rules, rendering and resource synchronization.

### Runnable samples

The [Vulkan sample](samples/Tedd.FastNoise.Gpu.Sample/README.md) includes complete headless device
setup, float-field generation, terrain generation at three LODs and packed-brick decoding:

```bash
dotnet run -c Release --project samples/Tedd.FastNoise.Gpu.Sample -- artifacts/gpu-sample
```

It also executes the composite planetary recipe at three LODs, checks every GPU material against
the same CPU graph, and saves top-down material maps and inspectable generated GLSL. The graph
sample requires Vulkan `shaderFloat64`. Readback is used only to validate and save sample output;
the library's generation path does not require it. For CPU examples, generate the documentation gallery:

```bash
dotnet run -c Release --project tools/Tedd.FastNoise.Gallery -- artifacts/gallery
```

---

## API

### Sampling one point

```csharp
float v2 = noise.GetNoise(x, y);
float v3 = noise.GetNoise(x, y, z);
```

### Sampling many points

```csharp
noise.GetNoise(xs, ys, destination);       // one value per (xs[i], ys[i])
noise.GetNoise(xs, ys, zs, destination);   // one value per (xs[i], ys[i], zs[i])
```

For points that do not form a regular grid, or that must match coordinates you compute yourself: a
voxel run along an arbitrary axis, a scaled axis, positions converted from integers. Every value is
bit-identical to the single-point call for the same coordinates, computed in SIMD groups on the
calling thread. A region fill remains the better choice for whole grids and volumes.

### Filling a region

```csharp
noise.Fill(destination, new GridRegion2D(originX, originY, width, height, step));
noise.Fill(destination, new GridRegion3D(originX, originY, originZ, width, height, depth, step));

float[] created = noise.Create(region);                        // allocates for you
noise.Fill(destination, region, NoiseBackend.Simd);            // force a backend
GridRegion3D chunk = GridRegion3D.Chunk(cx, cy, cz, size: 16); // one chunk of a chunked world
```

Results are written X-fastest: `destination[x + width * (y + height * z)]`. Nothing in the library
assumes which world axis is up.

### Settings

Same names and defaults as FastNoiseLite: `Seed`, `Frequency`, `NoiseType`, `RotationType3D`,
`FractalType`, `Octaves`, `Lacunarity`, `Gain`, `WeightedStrength`, `PingPongStrength`,
`CellularDistanceFunction`, `CellularReturnType`, `CellularJitter`, `DomainWarpType`,
`DomainWarpAmplitude`. Plus `Lod` and `ParallelThreshold`.

### Noise types

| Type | Cost | Use it for |
| --- | --- | --- |
| `OpenSimplex2` | moderate | The default. No axis alignment, so it holds up in 3D density fields. |
| `OpenSimplex2S` | high | Smoother variant. Bulk fills and point batches accelerate on AVX2; layer stacks remain scalar (see below). |
| `Perlin` | low | Heightmaps, where mild axis alignment does not show. |
| `Value` | lowest | Anything that gets thresholded or quantised: ore scatter, per-block variation. |
| `ValueCubic` | highest | Smooth low-frequency fields. Reads 64 lattice points per 3D sample. |
| `Cellular` | high | Caves, ore pockets, biome regions, cracks. |

`OpenSimplex2S` selects its corners with a rank comparison chain, and lanes in a vector disagree
about which branch to take. Bulk `Fill` and span `GetNoise` batches accelerate `OpenSimplex2S` on
AVX2 using a branchless 2D kernel and `VPTEST` all-zero corner-skipping in 3D, producing output
bit-identical to the scalar reference (falling back to the scalar reference on non-AVX2 CPUs).
`CompiledNoiseStack` still fuses layers as a lane-width-agnostic unit, so a stack containing an
`OpenSimplex2S` layer executes on the scalar path; `CompiledNoiseStack.IsVectorised` reports when
that happens.

---

## FastNoise2 & Real-Time Vulkan `Tree64` GPU Benchmarks

`Tedd.FastNoise2` and `Tedd.FastNoise2.Gpu` (`2.0.0`) share the 32-bit word-aligned `Tedd.Voxtree`
`Tree64<ushort>` binary layout across CPU, disk, and VRAM. Both CPU AVX2 kernels and pure-`FP32`
Vulkan compute shaders evaluate identical procedural terrain recipes to within `~1e-4` millions of
voxels from `(0, 0, 0)` without `shaderFloat64`.

### Live Vulkan GPU — 10-Block Fresh-Process Confirmatory Results (NVIDIA GeForce RTX 4090, .NET 10.0.16)

Full-scene workload: **`16 × 2 × 16 = 512` chunks of `64³` voxels (`1,024 × 128 × 1,024` = `134,217,728` voxels)**
with hills, alpine ridges, 3D overhangs, carved 3D caves, mixed LOD 0/2, and a moving orbit camera
verified `576/576` (`100.00%`) against an independent CPU `Tree64<ushort>.Raycast` oracle
([full methodology and pass breakdown](Research/2026-12-29%20fastnoise2-gpu-renderer/README.md)):

| Scenario | Baseline Mean | Confirmatory Mean | Steady-State / Pure GPU | Speedup |
| --- | ---: | ---: | ---: | ---: |
| **`gpu.full_scene.render_1080p`** *(512 chunks, `1920×1080`)* | `165.64 ms` (`6.04 FPS`) | **`0.513 ms` (`1,950 FPS`)** | `0.328 ms` wall · **`0.302 ms` GPU (`3,311 FPS`)** | **`323×` mean** (`345×` geo) |
| **`gpu.full_scene.render_4k`** *(512 chunks, `3840×2160`)* | `726.65 ms` (`1.38 FPS`) | **`1.176 ms` (`850 FPS`)** | **`0.858 ms` wall (`1,166 FPS`)** | **`618×` mean** (`629×` geo) |
| **`gpu.single_chunk.raytrace_1080p`** *(`64³`, `2.07M` rays)* | `0.418 ms` (`2,392 FPS`) | **`0.211 ms` (`4,729 FPS`)** | **`0.108 ms` GPU** | **`1.98×`** |
| **`gpu.full_scene.generate_64chunks`** *(LOD 0 + collapse/compact)* | `3.223 ms` wall · `0.938 ms` v2.0 GPU | **`1.72–1.89 ms` wall (`0 B/op`)** | **`0.490 ms` V2 / `0.488 ms` V1 GPU (`131k chunks/s`, `34.3 GVoxels/s`; `0.290 ms` / `221k chunks/s` 2-layer slice)** | **`1.91×` GPU** vs v2.0 · `~2.8×` smaller trees |

- **Directional Sun Shadows (`Flags = 1`, 1080p full scene):** `0.457 ms` GPU (`2,189 FPS`) on benchmark frame 0, `0.446 ms` GPU (`2,240 FPS`) on orbit frame 96.
- **EventPipe Allocations & GC:** `103.58 MB → 0.60 MB` sampled allocations (`-99.51%`), `6 → 0` GC cycles, max GC pause `10.13 ms → 0.527 ms` (`-94.8%`).

### FastNoise2 vs FastNoise (v1) — Head-to-Head Summary (`208a2b4`, Ryzen 9 5950X + RTX 4090)

Interactive side-by-side charts and full 80-case matrix live at [tedd.no/Tedd.FastNoise/#compare](https://tedd.no/Tedd.FastNoise/#compare):

| Workload | `Tedd.FastNoise` (v1) | `Tedd.FastNoise2` (v2) | Speedup (v1 / v2) |
| --- | ---: | ---: | ---: |
| **CPU Compiled 3D Terrain+Cave Graph** (`64³`, 1T SIMD) | `24.050 ms` | **`4.875 ms`** *(auto-hoisted AVX2 IL)* | **`4.93×`** |
| **CPU Compiled 3D Terrain+Cave Graph** (`64³`, 32T Parallel) | `1.151 ms` | **`0.484 ms`** *(auto-hoisted AVX2 IL)* | **`2.38×`** |
| **GPU Compiled 3D Terrain+Cave Graph** (`64×64³`, RTX 4090) | *(requires `shaderFloat64`)* | **`0.298 ms` batch (`4.65 µs/chunk`, `56.4 GVox/s`)** | **`247×`** vs v1 32T CPU |
| **CPU `64³` Sparse Voxel Tree** (LOD 0 / `1³`, Terrain+Caves) | `3.250 ms` *(Octree)* · `1.214 ms` *(dense Tree64)* | **`0.987 ms`** *(staged)* · **`1.063 ms`** *(volume)* | **`3.3×`** vs Octree · **`1.23×`** vs dense |
| **CPU `64³` Sparse Voxel Tree** (LOD 2 / `4³` distant) | `3.250 ms` *(Octree)* · `1.214 ms` *(dense Tree64)* | **`0.041 ms`** (`4,268 B`, `37.6×` smaller) | **`79.5×`** vs Octree · **`29.7×`** vs dense |
| **CPU `64³` Empty Sky Chunk** (`O(1)` root interval collapse) | `1.204 ms` *(dense → Tree64)* | **`0.0023 ms` (`2.3 µs`, `16 B`)** | **`1,413×`** vs Octree · **`523×`** vs dense |
| **GPU `64×64³` Wave-Batched `Tree64`** (RTX 4090, Format V2) | *(CPU-only in v1)* | **`0.490 ms` LOD 0 (`7.65 µs/chunk`, `131k/s`)** · **`0.110 ms` LOD 2** · **`0.091 ms` sky** | **`425×`** per chunk vs v1 Octree |
| **Vulkan GPU Raw 3D `Simplex` / `Gradient`** (`64³` fBm ×4) | `10,138 µs` (`OpenSimplex2`) · `20,179 µs` (`Perlin`) | **`9.2 µs`** (`Simplex`) · **`8.7–8.8 µs`** (`Gradient`, `30 GVox/s`) | **`1,107×` – `2,316×`** |
| **Vulkan GPU Raw 3D `Value`** (`64³` fBm ×4) | **`7.2 µs`** | `8.2 µs` *(baked)* · `10.2 µs` *(dynamic)* | `0.88×` *(tied ±1 µs)* |
| **Raw CPU 3D `Simplex` SIMD** (`16×256×16`, Single / fBm ×4) | `0.777 ms` / `1.609 ms` (`OpenSimplex2`) | **`0.407 ms` / `1.438 ms`** (`Simplex`) | **`1.91×` / `1.12×`** |
| **Raw CPU Standalone 32T `Perlin`/`Value` Fill** (`16×256×16` fBm ×4) | **`0.047 ms` / `0.033 ms`** *(L3 `NoiseWorkPool`)* | `0.134 ms` / `0.086 ms` *(double-origin `Parallel.For`)* | v1 **`2.6×–2.8×`** faster |

---

## Performance

The [CPU benchmark graphs](https://tedd.no/Tedd.FastNoise/#benchmarks) compare point loops and
scalar, SIMD, and parallel fills across six kernels, single-octave and four-octave fBm signals,
and equally sized 2D/3D fields (65,536 samples each). The
[raw observations](Research/2026-12-29%20access-matrix-1/raw.csv) and
[reproduction notes](Research/2026-12-29%20access-matrix-1/README.md) accompany the published
medians and dispersion. These are host-specific measurements (AMD Ryzen 9 5950X, 32 logical
processors across two L3 domains, .NET 10.0.16, High priority with ~14.5% background CPU activity),
not latency guarantees.

### 3D · 16 × 256 × 16 (65,536 samples) — fBm ×4

| Kernel | Point loop | Scalar fill | SIMD fill | Parallel fill | Parallel vs Point |
| --- | ---: | ---: | ---: | ---: | ---: |
| `OpenSimplex2` | 21.475 ms | 19.202 ms | 1.634 ms | **0.134 ms** | **159.8×** |
| `OpenSimplex2S` | 14.708 ms | 16.255 ms | 4.689 ms | **0.337 ms** | **43.6×** |
| `Perlin` | 12.690 ms | 10.175 ms | 0.379 ms | **0.045 ms** | **280.1×** |
| `Value` | 5.918 ms | 5.784 ms | 0.105 ms | **0.025 ms** | **241.6×** |
| `ValueCubic` | 41.314 ms | 39.699 ms | 0.294 ms | **0.035 ms** | **1,177.0×** |
| `Cellular` | 63.355 ms | 63.505 ms | 1.171 ms | **0.097 ms** | **651.8×** |

### 2D · 256 × 256 (65,536 samples) — fBm ×4

| Kernel | Point loop | Scalar fill | SIMD fill | Parallel fill | Parallel vs Point |
| --- | ---: | ---: | ---: | ---: | ---: |
| `OpenSimplex2` | 7.960 ms | 6.227 ms | 0.916 ms | **0.077 ms** | **103.9×** |
| `OpenSimplex2S` | 8.607 ms | 8.680 ms | 1.755 ms | **0.135 ms** | **63.7×** |
| `Perlin` | 4.192 ms | 3.748 ms | 0.238 ms | **0.038 ms** | **108.9×** |
| `Value` | 4.786 ms | 3.729 ms | 0.169 ms | **0.027 ms** | **178.6×** |
| `ValueCubic` | 10.800 ms | 9.655 ms | 0.297 ms | **0.045 ms** | **241.1×** |
| `Cellular` | 22.937 ms | 17.595 ms | 0.706 ms | **0.088 ms** | **260.7×** |

All 1,248 timed observations match the single-point reference bit for bit with zero managed
allocations per fill.

### Execution architecture

- **L3-cache-aware dynamic work pool (`HardwareTopology`, `NoiseWorkPool`):** Discovers L3 cache
  domains via `GetLogicalProcessorInformationEx(RelationCache)` on Windows (and adapts cleanly on
  Linux/macOS), confines shard threads to the last L3 domain when it has enough logical threads
  (`BitOperations.PopCount(mask) >= shardCount`) to avoid Core 0 DPCs and cross-CCD Infinity Fabric
  coherence bouncing, amortizes 3D stencil halos with coarse Y-band chunking, and dynamically scales
  active shards and work-stealing across domains based on workload cost and real-time host
  contention — with zero managed allocations per dispatch.
- **Specialized AVX2 kernels & L1/Z-slab cache tiling:** Unswitched generic grid/fractal policies,
  gather-free AVX2 2D/3D gradients, 3D Y-band Z-slab cross-slice caching and 4-plane Cellular
  straddling (`GridFillRowCache`), octave-outer L1-tiled `VPTEST` cached-cell and X-straddle 2D
  `OpenSimplex2`/`OpenSimplex2S` kernels, uniform-octant and low-spill 3D `OpenSimplex2S`, 16 KiB
  L1-slab `StackFill` blending, direct AVX2 fBm/ridged calls with contiguous loads in
  `CompiledProceduralGraph`, and a direct single-octave `GetNoise` fast path.

The 3D OpenSimplex2 kernel requests optimized JIT code on its first invocation. In eight fresh
.NET 11 processes on a Ryzen 9 5950X, generating the first eight native 32³ Forcecraft underground
chunks took a median of 548 ms, down from 716 ms. Both builds generated identical chunk bytes.
After warmup the same batch took 89 ms and 97 ms respectively.

What it measures, and against what:

| Benchmark | Question |
| --- | --- |
| `PointSampling` | Does writing the kernels generically over a lane-width abstraction cost anything? The scalar path should tie with the hand-written reference running identical arithmetic. |
| `Heightmap2D` | What does a 2D fill cost across scalar, SIMD and parallel, against FastNoiseLite called per sample and against the frozen 2020 implementation in `archive/v1`? |
| `VoxelVolume3D` | What does one 16x16x256 world column cost, per noise type? |
| `LayerFusion` | Does fusing layers into one pass beat a buffer per layer? Should widen with layer count, since the naive version is bound by memory traffic the fused one never generates. |
| `LevelOfDetail` | What does band-limiting actually save at each zoom level? |
| `GatherStrategy` | Hardware `vgatherdps` against a spill-and-index loop for the gradient table reads. |

Run them:

```bash
dotnet run -c Release --project src/Tedd.FastNoise.Benchmark -- --filter "*"
```

Or one at a time:

```bash
dotnet run -c Release --project src/Tedd.FastNoise.Benchmark -- --filter "*Heightmap2D*"
```

---

## The designer

A Windows app for building a stack visually instead of guessing at frequencies and recompiling.

![The designer](docs/designer.png)

- **2D map** — the field as an image, in greyscale, terrain, diverging or viridis colours, with an
  optional solid/empty mask at a threshold so you can see exactly where terrain would cut.
- **3D heightmap** — the same field displaced into terrain, lit and rotatable.
- **3D volume** — a 3D field thresholded into voxels and meshed from its exposed faces, rotatable.
- **Layers** — add, reorder, blend, and toggle layers with every generator setting live.
- **Zoom sweep** — drag the sample spacing from sub-block to orbital and watch which layers and
  octaves survive level-of-detail culling, and what the fill costs. The selected world-space centre
  stays fixed while terrain elevation contracts with the horizontal scale.
- **Generated C#** — the code that reproduces whatever is on screen, ready to paste.

Drag to orbit, right-drag to pan, wheel to zoom. Every preview shows its own fill time and
throughput, so it doubles as a rough profiler for a configuration.

Download the latest build from
[Releases](https://github.com/tedd/Tedd.FastNoise/releases/latest), or build it yourself:

```bash
dotnet run -c Release --project src/Tedd.FastNoise.Designer
```

---

## How the repository is laid out

```
src/Tedd.FastNoise/            v1 bit-identical CPU noise library
src/Tedd.FastNoise.Gpu/        v1 Vulkan noise and 4³ packed brick producer
src/Tedd.FastNoise.Gpu.Tests/  v1 shader compilation, GPU agreement and payload tests
src/Tedd.FastNoise.Tests/      v1 xUnit suite, including vendored FastNoiseLite oracle
src/Tedd.FastNoise2/           FastNoise2 FMA/AVX2 noise, ProceduralGraph2, and top-down Tree64 compiler
src/Tedd.FastNoise2.Gpu/       pure-FP32 Vulkan noise, wave-batched Tree64 producer, and multi-chunk raytracer
src/Tedd.FastNoise2.Tests/     FastNoise2 CPU, derivative, interval-bound, and Tree64 compiler tests
src/Tedd.FastNoise2.Gpu.Tests/ FastNoise2 SPIR-V and live Vulkan GPU parity & scene renderer tests
src/Tedd.FastNoise.Benchmark/  BenchmarkDotNet
src/Tedd.FastNoise.Designer/   the WPF designer
src/Tedd.FastNoise.Designer.Tests/  Windows-only designer geometry tests
tools/Tedd.FastNoise.Gallery/  renders the sample images for the documentation site
samples/Tedd.FastNoise.Gpu.Sample/  runnable Vulkan field and terrain examples
docs/                          the GitHub Pages site
archive/v1/                    the 2020 implementation, frozen
```

`archive/v1` is not dead code kept out of sentiment. It is the fixed reference point every
performance claim is measured against; it is retargeted to a supported framework and otherwise
untouched, because a moving baseline measures nothing.

The same discipline applies to the benchmark project: each class documents the question it answers,
and nothing lands in the library on the strength of an argument that it ought to be faster.

### Building

```bash
dotnet build src/Tedd.FastNoise.slnx -c Release
dotnet test src/Tedd.FastNoise.Tests -c Release
dotnet test src/Tedd.FastNoise.Tests -c Release -f net11.0 -p:EnableNet11=true   # needs the .NET 11 SDK
```

---

## Releasing

Run validation locally before publishing. With PowerShell 7, the .NET 10 SDK and a Vulkan compute
device, this command builds, tests, packs both libraries and refreshes the website samples:

```powershell
pwsh -File tools/Validate-Release.ps1 -Gpu -Gallery
```

It includes the Windows designer tests on Windows. Omit `-Gallery` to preserve the existing images;
omit both switches for CPU and shader compilation checks without a Vulkan device. Validate GPU
changes with `-Gpu` before release. Review and commit the generated `docs/gallery/*.png` files with
the source changes. Binary sample payloads remain local.

`ci.yml` is manual-only, for occasional Linux, ARM64, Windows and .NET 11 preview verification.
Pushes and pull requests do not start hosted tests. Routine validation and sample generation run
locally; the deployment workflows only package and publish.

Pushing `main` to **`deploy`** automatically publishes:

- matching `1.0.x` versions of `Tedd.FastNoise` and `Tedd.FastNoise.Gpu`, plus matching `2.0.x`
  versions of `Tedd.FastNoise2` and `Tedd.FastNoise2.Gpu`, using GitHub OIDC trusted publishing
- the GitHub Pages site from `docs/` whenever `docs/**` changes
- (on manual `workflow_dispatch` with `include_designer`) a GitHub release carrying the
  self-contained Windows designer

`pages.yml` publishes the committed `docs/` files when documentation changes reach **`deploy`**.
It installs no .NET or Vulkan runtime and generates no samples on hosted runners. Documentation
updates therefore do not require a package release.

The `<Version>` value supplies the release line and minimum patch version. Packaging selects the
next unused stable patch across both NuGet packages. Rerunning only the publication job reuses the
existing package artifacts and version.
After local validation and merging to `main`, publish the site and dispatch the package release:

```bash
git push origin main:deploy
gh workflow run nuget-publish.yml --ref deploy
```

NuGet.org must trust repository `tedd/Tedd.FastNoise` and workflow file `nuget-publish.yml` for both packages. No persistent
NuGet API key is stored. GitHub Pages must use **GitHub Actions** as its source.

---

## Not done yet

- **GPU coverage.** The Vulkan producers support OpenSimplex2, Perlin and Value, including
  supported stacks imported through `ProceduralGraph.Stack2D/Stack3D`. Graphs require
  `shaderFloat64`; Float64 power and other noise types are unsupported on GPU. A host-readback
  `INoiseAccelerator` adapter is not implemented.
- **Domain warp in bulk.** `DomainWarp` works per point, via the reference implementation. There is
  no vectorised warp inside the fill loop yet, so warping a whole region means warping coordinates
  yourself and sampling per point.
- **4D noise.** FastNoiseLite does not have it either; it would be useful for looping animation.

---

## Licence

Apache-2.0 — see [LICENSE](LICENSE).

Incorporates FastNoiseLite by Jordan Peck under the MIT licence; see
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for what is used and where.
