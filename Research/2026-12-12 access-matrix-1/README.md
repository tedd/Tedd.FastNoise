# FastNoise CPU benchmarks

## Field generation

The [website charts](https://tedd.no/Tedd.FastNoise/#benchmarks) compare six noise algorithms on a 256 × 256 tile and a 16 × 256 × 16 volume. Each field has 65,536 samples. The matrix covers single-octave noise and four-octave fBm through four access paths. The point loop calls the single-point overload once per coordinate. The other paths use scalar, SIMD or parallel fills.

The 12 December 2026 run used revision `5e0b566d38e3c9a6ba6fed9879474188de4ab09c` and .NET 10.0.16 on an AMD Ryzen 9 5950X with 32 logical processors. The Release process ran at High priority with ReadyToRun and tiered compilation disabled. [Host activity](host-activity.json) estimates competing CPU use at 37.4% on average and 46.5% at peak. Scheduling and background activity affect parallel timings.

Each case used eight warmups and 13 timed calls in one process. The destination was preallocated and checksum calculation ran outside the timed interval. The chart shows the median and interpolated 10th and 90th percentiles. All 1,248 [observations](raw.csv) matched the corresponding checksums from 1 December.

To reproduce the field matrix on Windows, run the [PowerShell wrapper](../2026-12-01%20access-matrix-1/run.ps1) from the recorded revision with PowerShell 7 and the .NET SDK. Use an exclusive file handle on `%TEMP%\Tedd.DotNetLab\measurement.lock` when sharing the host with other benchmarks.

```powershell
& 'Research/2026-12-01 access-matrix-1/run.ps1' -OutputDirectory 'D:/Workspaces/AI/fastnoise-web-benchmarks-reproduction'
```

## Short 3D point batches

A separate DotNetLab comparison measured the 3D span overload of `GetNoise` on .NET 11.0.1 x64 with eight float lanes. It compared [the scalar fallback](https://github.com/tedd/Tedd.FastNoise/tree/058daf4) with [masked AVX loads and stores](https://github.com/tedd/Tedd.FastNoise/commit/e25972f). The harness compiled the library sources into each Release executable.

One operation samples the final one through seven voxels of a 32-voxel column for each of four Forcecraft underground fields. The column uses X = −1731, Y = −937 through −906 and Z = 418. Each length contributes once per field, for 28 calls and 112 samples. [PointBatchTests](../../src/Tedd.FastNoise.Tests/PointBatchTests.cs) specifies the seeds, frequencies, octave counts and Y scaling. Each validation compared all 112 float bit patterns against single-point sampling and required zero managed allocations on the executing thread for an additional sweep.

Across 16 randomized pairs of fresh processes, each with ten warmup batches and 12,000 operations per timed run, the geometric mean of paired elapsed-time ratios was 0.545. The estimated reduction was **45.5%** (97.5% confidence interval from 40.8% to 49.8%). This workload weights the seven short lengths equally. The result applies to those batches only. Whole-column generation depends on how often each length occurs.
