# FastNoise CPU benchmarks

## Field generation

The [website charts](https://tedd.no/Tedd.FastNoise/#benchmarks) compare six noise algorithms on a 256 × 256 tile and a 16 × 256 × 16 volume. Each field has 65,536 samples. The matrix covers single-octave noise and four-octave fBm through four access paths. The point loop calls the single-point overload once per coordinate. The other paths use scalar, SIMD or parallel fills.

The 29 December 2026 run used revision `d42c0ff3a45c343ee50bd3f34525a537c0744440` and .NET 10.0.16 on an AMD Ryzen 9 5950X with 32 logical processors across two L3 cache domains (CCDs). The Release process ran at High priority with ReadyToRun and tiered compilation disabled. [Host activity](host-activity.json) estimates competing CPU use at 14.5% on average and 24.2% at peak. Scheduling and background activity affect parallel timings.

Each case used eight warmups and 13 timed calls in one process. The destination was preallocated and checksum calculation ran outside the timed interval. The chart shows the median and interpolated 10th and 90th percentiles. All 1,248 [observations](raw.csv) matched the corresponding bit-exact checksums from 28 December, 12 December, and 1 December 2026.

### Summary medians (65,536 samples, fBm ×4)

**3D · 16 × 256 × 16 (fBm ×4)**

| Kernel | Point loop | Scalar fill | SIMD fill | Parallel fill | Parallel vs Point | Parallel vs 28 Dec | Parallel vs 12 Dec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OpenSimplex2` | 21.475 ms | 19.202 ms | 1.634 ms | 0.134 ms | 159.8× | 1.05× | 3.50× |
| `OpenSimplex2S` | 14.708 ms | 16.255 ms | 4.689 ms | 0.337 ms | 43.6× | 1.17× | 3.60× |
| `Perlin` | 12.690 ms | 10.175 ms | 0.379 ms | 0.045 ms | 280.1× | 1.41× | 11.01× |
| `Value` | 5.918 ms | 5.784 ms | 0.105 ms | 0.025 ms | 241.6× | 1.57× | 15.70× |
| `ValueCubic` | 41.314 ms | 39.699 ms | 0.294 ms | 0.035 ms | 1,177.0× | 3.98× | 24.43× |
| `Cellular` | 63.355 ms | 63.505 ms | 1.171 ms | 0.097 ms | 651.8× | 1.49× | 15.65× |

**2D · 256 × 256 (fBm ×4)**

| Kernel | Point loop | Scalar fill | SIMD fill | Parallel fill | Parallel vs Point | Parallel vs 28 Dec | Parallel vs 12 Dec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OpenSimplex2` | 7.960 ms | 6.227 ms | 0.916 ms | 0.077 ms | 103.9× | 1.21× | 4.76× |
| `OpenSimplex2S` | 8.607 ms | 8.680 ms | 1.755 ms | 0.135 ms | 63.7× | 1.76× | 5.13× |
| `Perlin` | 4.192 ms | 3.748 ms | 0.238 ms | 0.038 ms | 108.9× | 1.52× | 11.04× |
| `Value` | 4.786 ms | 3.729 ms | 0.169 ms | 0.027 ms | 178.6× | 1.00× | 11.09× |
| `ValueCubic` | 10.800 ms | 9.655 ms | 0.297 ms | 0.045 ms | 241.1× | 1.09× | 8.27× |
| `Cellular` | 22.937 ms | 17.595 ms | 0.706 ms | 0.088 ms | 260.7× | 1.31× | 6.82× |

### Key changes since 28 December 2026 (Round 2)

- **3D Y-band Z-slab cross-slice caching (`GridFillRowCache`, `NoiseGenerator.Fill`):** Partitions 3D regular fills by Y-bands across all Z slices so `Value`, `ValueCubic`, `Perlin`, and `Cellular` amortize Z-slab lattice hashes, 4-plane cubic interpolation rings, gather-free `Perlin3D` gradients, and 4-plane Cellular straddling across consecutive Z slices (`12.25×` SIMD / `3.98×` parallel on 3D `ValueCubic` fBm×4; `18.86×` SIMD / `8.95×` parallel on 3D `ValueCubic` Single; `3.32×` SIMD on 3D `Value`; `2.14×` SIMD on 3D `Perlin`; `1.50×` SIMD / `1.49×` parallel on 3D `Cellular`).
- **Coarse Y-band halo amortization (`NoiseWorkPool`, `RowScheduler`):** Dispatches 3D `ValueCubic` Y-bands with `minChunkSize: 4` so parallel workers amortize its 4-plane Y-stencil halo across consecutive rows instead of recomputing 3 halo planes per single row (`0.035 ms` / 1.87B samples/s on 3D `ValueCubic` fBm×4).
- **Octave-outer L1-tiled frequency-unswitched 2D `OpenSimplex2` and `OpenSimplex2S` (`GridFillOpenSimplex2`, `OpenSimplex2SKernel`):** Adds 256-float L1 tiles with `VPTEST` 0-hash cached-cell fast paths for low-frequency octaves and branchless scalar-gradient X-straddle kernels for medium-frequency octaves (`1.74×` SIMD / `1.76×` parallel on 2D `OpenSimplex2S` fBm×4; `1.35×` SIMD / `1.21×` parallel on 2D `OpenSimplex2` fBm×4), plus uniform-octant and sub-4 KiB stack-frame (zero `__chkstk`) 3D `OpenSimplex2S` (`1.12×` SIMD / `1.17×` parallel).
- **Direct AVX2 `OpenSimplex2` fBm/ridged calls & contiguous loads in `CompiledProceduralGraph` (`ProceduralWideRuntime`, `GridFillOpenSimplex2`, `FractalKernel`):** Emits compile-time direct static calls to inlined 3D `OpenSimplex2` single/fBm/ridged AVX2 kernels with stride-1 contiguous AVX loads/stores (`1.24×`–`2.76×` on 3D procedural terrain graphs).

To reproduce the field matrix on Windows, run the [PowerShell wrapper](../2026-12-01%20access-matrix-1/run.ps1) from the recorded revision with PowerShell 7 and the .NET SDK.

```powershell
& 'Research/2026-12-01 access-matrix-1/run.ps1' -OutputDirectory 'D:/Workspaces/AI/fastnoise-web-benchmarks-reproduction'
```
