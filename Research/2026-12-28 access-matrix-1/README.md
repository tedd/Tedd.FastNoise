# FastNoise CPU benchmarks

## Field generation

The [website charts](https://tedd.no/Tedd.FastNoise/#benchmarks) compare six noise algorithms on a 256 × 256 tile and a 16 × 256 × 16 volume. Each field has 65,536 samples. The matrix covers single-octave noise and four-octave fBm through four access paths. The point loop calls the single-point overload once per coordinate. The other paths use scalar, SIMD or parallel fills.

The 28 December 2026 run used revision `1d2394d714c43d07adcfd179e7bd6b078c8a9e46` and .NET 10.0.16 on an AMD Ryzen 9 5950X with 32 logical processors across two L3 cache domains (CCDs). The Release process ran at High priority with ReadyToRun and tiered compilation disabled. [Host activity](host-activity.json) estimates competing CPU use at 37.9% on average and 91.3% at peak (a brief spike near second 6). Scheduling and background activity affect parallel timings.

Each case used eight warmups and 13 timed calls in one process. The destination was preallocated and checksum calculation ran outside the timed interval. The chart shows the median and interpolated 10th and 90th percentiles. All 1,248 [observations](raw.csv) matched the corresponding bit-exact checksums from 12 December and 1 December 2026.

### Summary medians (65,536 samples, fBm ×4)

**3D · 16 × 256 × 16 (fBm ×4)**

| Kernel | Point loop | Scalar fill | SIMD fill | Parallel fill | Parallel vs Point | Parallel vs 12 Dec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OpenSimplex2` | 23.156 ms | 20.616 ms | 1.640 ms | 0.141 ms | 163.6× | 3.33× |
| `OpenSimplex2S` | 16.469 ms | 16.051 ms | 5.267 ms | 0.395 ms | 41.7× | 3.08× |
| `Perlin` | 13.753 ms | 12.606 ms | 0.810 ms | 0.064 ms | 215.6× | 7.82× |
| `Value` | 8.717 ms | 7.154 ms | 0.347 ms | 0.038 ms | 226.4× | 9.99× |
| `ValueCubic` | 40.656 ms | 43.904 ms | 3.598 ms | 0.140 ms | 291.0× | 6.14× |
| `Cellular` | 62.772 ms | 61.820 ms | 1.752 ms | 0.145 ms | 434.1× | 10.52× |

**2D · 256 × 256 (fBm ×4)**

| Kernel | Point loop | Scalar fill | SIMD fill | Parallel fill | Parallel vs Point | Parallel vs 12 Dec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OpenSimplex2` | 7.359 ms | 6.608 ms | 1.234 ms | 0.092 ms | 79.6× | 3.94× |
| `OpenSimplex2S` | 8.779 ms | 8.310 ms | 3.060 ms | 0.238 ms | 36.9× | 2.92× |
| `Perlin` | 6.641 ms | 5.240 ms | 0.356 ms | 0.059 ms | 113.1× | 7.24× |
| `Value` | 5.190 ms | 3.889 ms | 0.197 ms | 0.027 ms | 194.4× | 11.13× |
| `ValueCubic` | 12.257 ms | 9.870 ms | 0.309 ms | 0.049 ms | 251.7× | 7.61× |
| `Cellular` | 24.677 ms | 20.514 ms | 0.900 ms | 0.115 ms | 214.2× | 5.21× |

### Key changes since 12 December 2026

- **L3-cache-aware dynamic work pool (`HardwareTopology`, `NoiseWorkPool`):** Discovers L3 cache domains via `GetLogicalProcessorInformationEx(RelationCache)` and confines shard threads to the last L3 domain when `BitOperations.PopCount(mask) >= shardCount`, avoiding Core 0 DPCs and cross-CCD Infinity Fabric coherence bouncing, while dynamically scaling shard counts and work-stealing across domains under heavy fills or host load with zero managed allocations.
- **Unswitched generic policies and gather-free AVX2 kernels:** Specialized generic struct policies eliminate per-vector switches and per-row integer divisions; `GradCoord2Avx2` and `GradCoord3Avx2` replace table gathers with in-register AVX2 permute/blend arithmetic (`vcvttps2dq`, `vblendvps`).
- **L1-tiled row-invariant and sliding cell caches (`GridFillRowCache`):** Precomputes Y/Z-invariant lattice hashes and reuses straddling-X cell evaluations for 2D/3D `Value`, `ValueCubic`, `Perlin`, and `Cellular`.
- **AVX2 `OpenSimplex2S` and inlined `OpenSimplex2` octave loops:** Bulk `Fill` and point batches accelerate `OpenSimplex2S` with branchless 2D and `VPTEST` all-zero corner-skipping 3D AVX2 kernels; `OpenSimplex2` inlines its 2-pass 3D octave loop with zero inner calls or `vzeroupper` transitions.
- **L1-slab `StackFill`, batched procedural graphs, and single-octave `GetNoise`:** Fused layer stacks tile into 16 KiB L1-resident row slabs, wide procedural graphs loop batches inside the compiled delegate, and single-octave `GetNoise` dispatches directly to compact leaf kernels.

To reproduce the field matrix on Windows, run the [PowerShell wrapper](../2026-12-01%20access-matrix-1/run.ps1) from the recorded revision with PowerShell 7 and the .NET SDK.

```powershell
& 'Research/2026-12-01 access-matrix-1/run.ps1' -OutputDirectory 'D:/Workspaces/AI/fastnoise-web-benchmarks-reproduction'
```
