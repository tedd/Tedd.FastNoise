window.fastNoise2Benchmarks = {
  "generatedAt": "2026-12-29T15:00:00+01:00",
  "runtime": ".NET 10.0.16",
  "cpu": "AMD Ryzen 9 5950X (16C / 32T)",
  "gpu": "NVIDIA GeForce RTX 4090 (Vulkan, pure FP32)",
  "progression1080p": [
    { "stage": "Baseline", "detail": "421 per-chunk dispatches + CPU raygen/upload", "ms": 165.64, "fps": 6.0, "factor": "1.0×" },
    { "stage": "Pass 1", "detail": "Single-pass VulkanTree64SceneRenderer + VRAM arena", "ms": 24.00, "fps": 41.7, "factor": "6.9×" },
    { "stage": "Pass 2", "detail": "GPU push-constant raygen + 8×8 tiles + RGBA8", "ms": 3.69, "fps": 271, "factor": "44.9×" },
    { "stage": "Pass 3", "detail": "Register-resident 3-level 4×4×4 DDA (fast-64)", "ms": 1.30, "fps": 769, "factor": "127×" },
    { "stage": "Pass 4B", "detail": "Zero-local-memory fast-64 pipeline + 0 B submit", "ms": 0.460, "fps": 2174, "factor": "360×" },
    { "stage": "Pass 5A", "detail": "GPU bottom-up collapse & compaction (~2.8× smaller)", "ms": 0.370, "fps": 2703, "factor": "448×" },
    { "stage": "Pass 6", "detail": "16-byte uvec4 exact 1-voxel-tight sub-AABB culling", "ms": 0.328, "fps": 3053, "factor": "505× (0.302 ms GPU)" }
  ]
};
