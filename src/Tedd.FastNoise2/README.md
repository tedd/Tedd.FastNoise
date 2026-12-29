# Tedd.FastNoise2

High-throughput FMA/AVX2 SIMD procedural noise, analytical 3D derivatives, interval-bound expression
graphs, and zero-dense-buffer top-down `Tedd.Voxtree` `Tree64<ushort>` sparse voxel compilation for
real-time raytraced voxel worlds.

Targets .NET 10 (with optional .NET 11 preview builds). Requires no graphics driver.

```powershell
dotnet add package Tedd.FastNoise2
```

For pure-`FP32` Vulkan compute noise, wave-batched GPU `Tree64` terrain generation, and real-time
multi-chunk GPU voxel raytracing:

```powershell
dotnet add package Tedd.FastNoise2.Gpu
```

## Key capabilities

- **Pure-`FP32` planetary coordinates:** Modular-prime `double -> (int32 primedCell + float32 frac)`
  decomposition keeps CPU AVX2 and GPU Vulkan shaders agreeing to `~1e-4` millions of voxels from
  the world origin without `shaderFloat64`.
- **AVX2 + FMA kernels (`FastNoiseGenerator2`):** `Gradient`, `Simplex`, `Value`, and seam-free
  8-cell `Cellular` kernels with Z/Y-plane lattice caching, analytical 3D derivatives
  (`GetNoiseWithDerivatives`), slope erosion, and rigorous 3D box bounds (`EvaluateBoxBounds3D`).
- **Zero-mean LOD fractals:** `FBm`, `Ridged`, and `Billow` fractals preserve mean terrain height
  across octave cutoffs so distant LOD chunks do not shift elevation as octaves drop out.
- **Compiled DAG with interval pruning (`ProceduralGraph2`, `CompiledGraph2`):** Constant folding,
  CSE deduplication, compile-time dead-branch skip bitmasks (`Select`, `And`, `Or`), 8-lane
  `vmovmskps` AVX2 execution, and automatic `FloatInterval` spatial range propagation.
- **Zero-dense-buffer top-down `Tree64<ushort>` compiler (`Voxtree64Compiler`):** Compiles terrain
  with overhangs and 3D caves directly into shared CPU/disk/GPU `Tedd.Voxtree` 64-trees with
  work-stealing parallel root-subtree builds and `minLeafLevel` LOD cutoffs.

## Quick start

```csharp
using Tedd.FastNoise2;
using Tedd.FastNoise2.Procedural;
using Tedd.FastNoise2.Voxtree;

var g = new ProceduralGraph2();
var x = g.Input(0);
var y = g.Input(1);
var z = g.Input(2);

var hills = g.Noise2D(new FastNoiseGenerator2(1337)
{
    NoiseType = NoiseType2.Gradient,
    FractalType = FractalType2.FBm,
    Frequency = 0.004f,
    Octaves = 4
}, x, z);

var surface = g.Constant(32f) + hills * g.Constant(24f);
var material = g.Select(g.LessThanOrEqual(y, surface), g.Material(2), g.Material(0));
var compiled = g.Compile(material);

// Zero-dense-buffer top-down 64^3 sparse Tree64<ushort> (LOD 0 = 1^3, LOD 2 = 4^3)
var tree = Voxtree64Compiler.CompileVolume(compiled, levels: 6, originX: 0, originY: 0, originZ: 0, step: 1f, minLeafLevel: 0);
```

See the full documentation and benchmark results at [tedd.no/Tedd.FastNoise](https://tedd.no/Tedd.FastNoise/#fastnoise2).
