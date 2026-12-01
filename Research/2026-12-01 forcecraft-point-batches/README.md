# Point batches for Forcecraft's underground noise

Date: 2026-12-01. Host: Linux x64 VM, Intel Xeon (AVX2 path, `Vector<float>.Count` = 8), .NET 11.0.0-preview.7.26381.103.
Goal stated by the owner: make FastNoise, as Forcecraft uses it, ten times faster. Outcome: not reached; see below.

## Observation

EventPipe CPU captures taken through DotNetLab (`cpu-diagnostic`, 15 to 20 s) of Forcecraft Earth generation
(`EarthFiller.TrySampleLodNode`, seed 1337, +Y face, default configuration with expeditions disabled) showed:

| Share of sampled thread time | Native chunks | LOD 2 |
| --- | ---: | ---: |
| Per-voxel block rules (`FillVoxelsCore`) | 96.7 % | 91.8 % |
| `DepthCaveField.Carves` | 67.6 % | 65.7 % |
| Any FastNoise frame on the stack | 70.1 % | not computed |

Forcecraft called `NoiseGenerator.GetNoise(x, y, z)` once per voxel for up to thirteen two-octave OpenSimplex2
fields. The coordinates follow a face's up axis and one field scales Y, so no `GridRegion3D` expresses them.

## Change

`NoiseGenerator.GetNoise(xs, ys, zs, destination)` and its 2D form sample caller-supplied points in SIMD groups
and return the single-point bits. Forcecraft samples each field once per 32-voxel run, lazily, and keeps its
scalar block rules.

## Results

DotNetLab calibrated live benchmarks, three fresh processes per arm in balanced order, 15 measured batches each,
one operation = four vertical chunk stacks. Every batch was validated against block hashes retained from the
unmodified build. Values are the mean of run means; the range is the slowest baseline run over the fastest
candidate run and the reverse.

| Workload | Baseline ms/op | Candidate ms/op | Ratio | Range |
| --- | ---: | ---: | ---: | --- |
| Native chunks (stride 1) | 1422.6 | 309.1 | 4.60 | 4.44 to 4.90 |
| LOD 2 (stride 4) | 153.1 | 52.7 | 2.91 | 2.68 to 3.13 |
| LOD 5 (stride 32) | 22.3 | 64.3 | inconclusive | bimodal runs in both arms |

FastNoise time per native operation, from the capture shares above and below: about 994 ms before (69.9 %) and
about 162 ms after (52.4 %), a ratio of about 6.1. This figure combines two separately measured quantities and
carries the uncertainty of both.

## Limits

- The comparison is descriptive. DotNetLab refuses a formal contrast between different builds in live mode, and
  fresh normal-build confirmation needs both treatments compiled into the entry assembly, which was not done.
- DotNetLab's trace parser needs a delegated cgroup v2 subtree that this host lacks; captures were converted
  with `dotnet-trace` and summarised from the speedscope output.
- LOD 5 never reaches the changed code (the underground rules are off at that stride). Its batches are a few
  milliseconds each, flagged `iteration_too_short`; six-operation batches showed 25 to 34 ms against 24 to 40 ms.
- One CPU, one seed, one face. No AMD or ARM measurement.

## Rejected

- Batching Forcecraft's surface slope graph per column: slower on columns with few land samples, because the
  batch evaluates every sample while the point path evaluates only those that need a slope.
- 512-bit `Vector<T>` (`DOTNET_MaxVectorTBitWidth=512`): slower, because lookups fall back to the software gather.
- Routing OpenSimplex2 point batches through the packed gradient decode was kept but showed no measurable
  difference on this host; its benefit on processors with slow gathers is a hypothesis.

## Reproduction

Build `Harness.csproj` once against the unmodified Forcecraft checkout and once against the changed one, copy
`expected-hashes.txt` beside each output, then run `FnxHarness.dll <DotNetLab workspace>` and measure
`earth-native`, `earth-lod2` and `earth-lod5` with `create_live_benchmark_plan` and `live_benchmark`.
`--time <scenario> <operations> <rounds>` gives a quick wall-clock probe; `--emit <file> <operations>` rewrites the hashes.
