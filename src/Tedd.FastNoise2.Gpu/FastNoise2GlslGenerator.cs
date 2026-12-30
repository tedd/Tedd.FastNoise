using System;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Tedd.FastNoise2.Internal;
using Tedd.FastNoise2.Procedural;

namespace Tedd.FastNoise2.Gpu;

/// <summary>
/// 80-byte GPU-uploaded octave frame (5 x 16B std430-aligned vec4s), used by dynamic <see cref="VulkanNoiseProducer2"/>.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 80)]
internal struct GpuOctaveFrameStd430
{
    public uint Seed, BasePx, BasePy, BasePz;
    public float FracX, FracY, FracZ, Amplitude;
    public float M00, M01, M02, Frequency;
    public float M10, M11, M12, Pad1;
    public float M20, M21, M22;
    public uint Flags; // bit0=isRotated, bit1=useHermite, bit2=zeroMeanSub

    public static GpuOctaveFrameStd430 From3D(in OctaveFrame3D f, bool zeroMeanSub) => new()
    {
        Seed = unchecked((uint)f.Seed),
        BasePx = unchecked((uint)f.BasePrimedX),
        BasePy = unchecked((uint)f.BasePrimedY),
        BasePz = unchecked((uint)f.BasePrimedZ),
        FracX = f.FracX,
        FracY = f.FracY,
        FracZ = f.FracZ,
        Amplitude = f.Amplitude,
        M00 = f.M00, M01 = f.M01, M02 = f.M02, Frequency = f.Frequency,
        M10 = f.M10, M11 = f.M11, M12 = f.M12, Pad1 = 0f,
        M20 = f.M20, M21 = f.M21, M22 = f.M22,
        Flags = (f.IsRotated ? 1u : 0u) | (f.UseHermite ? 2u : 0u) | (zeroMeanSub ? 4u : 0u)
    };

    public static GpuOctaveFrameStd430 From2D(in OctaveFrame2D f, bool zeroMeanSub) => new()
    {
        Seed = unchecked((uint)f.Seed),
        BasePx = unchecked((uint)f.BasePrimedX),
        BasePy = unchecked((uint)f.BasePrimedY),
        BasePz = 0u,
        FracX = f.FracX,
        FracY = f.FracY,
        FracZ = 0f,
        Amplitude = f.Amplitude,
        M00 = f.M00, M01 = f.M01, M02 = 0f, Frequency = f.Frequency,
        M10 = f.M10, M11 = f.M11, M12 = 0f, Pad1 = 0f,
        M20 = 0f, M21 = 0f, M22 = 1f,
        Flags = (f.IsRotated ? 1u : 0u) | (f.UseHermite ? 2u : 0u) | (zeroMeanSub ? 4u : 0u)
    };
}

/// <summary>
/// Generates pure-<c>float32</c> fast-math GLSL 450 kernels, constant-baked unrolled graph evaluators,
/// Y-tiled 2D-in-3D hoisted grid batch shaders, point-batch shaders, and interval-pruning functions.
/// </summary>
public static class FastNoise2GlslGenerator
{
    /// <summary>Default vertical tile height used by GPU 2D-in-3D hoisted grid kernels.</summary>
    internal const uint DefaultHoistYTile = 16u;

    internal const string IntervalMathGlsl = """
vec2 fn2_imul(vec2 a, vec2 b) {
    float p0 = a.x * b.x, p1 = a.x * b.y, p2 = a.y * b.x, p3 = a.y * b.y;
    return vec2(min(min(p0, p1), min(p2, p3)), max(max(p0, p1), max(p2, p3)));
}
vec2 fn2_isqr(vec2 a) {
    float m1 = a.x * a.x, m2 = a.y * a.y;
    return vec2((a.x <= 0.0 && a.y >= 0.0) ? 0.0 : min(m1, m2), max(m1, m2));
}
vec2 fn2_iabs(vec2 a) {
    float m1 = abs(a.x), m2 = abs(a.y);
    return vec2((a.x <= 0.0 && a.y >= 0.0) ? 0.0 : min(m1, m2), max(m1, m2));
}
vec2 fn2_idiv(vec2 a, vec2 b) {
    if (b.x <= 0.0 && b.y >= 0.0) return vec2(-1e12, 1e12);
    return fn2_imul(a, vec2(1.0 / b.y, 1.0 / b.x));
}
""";

    /// <summary>Core table-free pure-FP32 GLSL noise library matching <c>FastKernels2</c>.</summary>
    public const string CoreKernelsGlsl = """
const uint FN2_PRIME_X = 501125321u;
const uint FN2_PRIME_Y = 1136930381u;
const uint FN2_PRIME_Z = 1720413743u;
const uint FN2_MIXER1 = 0x27D4EB2Du;
const uint FN2_MIXER2 = 0x85EBCA6Bu;
const float FN2_INT_TO_UNIT = 1.0 / 2147483648.0;
const float FN2_GRAD_SCALE_2D = 1.41421356;
const float FN2_GRAD_SCALE_3D = 1.15470054;
const float FN2_F2 = 0.3660254037844386;
const float FN2_G2 = 0.2113248654051871;
const float FN2_SIMPLEX_SCALE_2D = 70.148058;
const float FN2_F3 = 0.3333333432674408;
const float FN2_G3 = 0.1666666716337204;
const float FN2_SIMPLEX_SCALE_3D = 27.32;
const float FN2_RIDGED_BIAS = 0.34;

struct Fn2OctaveFrame {
    uvec4 seedPrimed; // x=seed, y=basePx, z=basePy, w=basePz
    vec4 fracAmp;     // xyz=frac, w=amplitude
    vec4 m0Freq;      // xyz=m0, w=frequency
    vec4 m1;          // xyz=m1
    vec3 m2;          // xyz=m2
    uint flags;       // bit0=rotated, bit1=hermite, bit2=zeroMeanSub
};

// 32-byte compact chunk-relative origin state for constant-baked compiled graph shaders.
struct Fn2OctaveOrigin {
    uvec4 basePrimed; // xyz=basePrimed, w=pad
    vec4 frac;        // xyz=frac, w=pad
};

uint fn2_hash2(uint seed, uint xp, uint yp) {
    uint h = (seed ^ xp ^ yp) * FN2_MIXER1;
    h ^= h >> 15u;
    h *= FN2_MIXER2;
    return h ^ (h >> 13u);
}

uint fn2_hash3(uint seed, uint xp, uint yp, uint zp) {
    uint h = (seed ^ xp ^ yp ^ zp) * FN2_MIXER1;
    h ^= h >> 15u;
    h *= FN2_MIXER2;
    return h ^ (h >> 13u);
}

float fn2_flipSign(float val, uint signMsb) {
    return uintBitsToFloat(floatBitsToUint(val) ^ (signMsb & 0x80000000u));
}

float fn2_smooth(float t, bool hermite) {
    if (hermite) return (t * t) * (3.0 - 2.0 * t);
    return (t * t * t) * (t * (t * 6.0 - 15.0) + 10.0);
}

float fn2_gradDot2(uint seed, uint xp, uint yp, float xd, float yd) {
    uint h = fn2_hash2(seed, xp, yp);
    return fn2_flipSign(xd, h) + fn2_flipSign(yd, h << 1u);
}

float fn2_gradDot3(uint seed, uint xp, uint yp, uint zp, float xd, float yd, float zd) {
    uint h = fn2_hash3(seed, xp, yp, zp);
    return (fn2_flipSign(xd, h) + fn2_flipSign(yd, h << 1u)) + fn2_flipSign(zd, h << 2u);
}

float fn2_gradient2(uint seed, uint bpx, uint bpy, float ux, float uy, bool hermite) {
    float fx = floor(ux), fy = floor(uy);
    uint ix = uint(int(fx)), iy = uint(int(fy));
    float xd0 = ux - fx, yd0 = uy - fy;
    float xd1 = xd0 - 1.0, yd1 = yd0 - 1.0;
    float sx = fn2_smooth(xd0, hermite), sy = fn2_smooth(yd0, hermite);
    uint x0 = bpx + ix * FN2_PRIME_X, y0 = bpy + iy * FN2_PRIME_Y;
    uint x1 = x0 + FN2_PRIME_X, y1 = y0 + FN2_PRIME_Y;
    float xf0 = mix(fn2_gradDot2(seed, x0, y0, xd0, yd0), fn2_gradDot2(seed, x1, y0, xd1, yd0), sx);
    float xf1 = mix(fn2_gradDot2(seed, x0, y1, xd0, yd1), fn2_gradDot2(seed, x1, y1, xd1, yd1), sx);
    return mix(xf0, xf1, sy) * FN2_GRAD_SCALE_2D;
}

float fn2_value2(uint seed, uint bpx, uint bpy, float ux, float uy) {
    float fx = floor(ux), fy = floor(uy);
    uint ix = uint(int(fx)), iy = uint(int(fy));
    float sx = fn2_smooth(ux - fx, true), sy = fn2_smooth(uy - fy, true);
    uint x0 = bpx + ix * FN2_PRIME_X, y0 = bpy + iy * FN2_PRIME_Y;
    uint x1 = x0 + FN2_PRIME_X, y1 = y0 + FN2_PRIME_Y;
    float v00 = float(int(fn2_hash2(seed, x0, y0))) * FN2_INT_TO_UNIT;
    float v10 = float(int(fn2_hash2(seed, x1, y0))) * FN2_INT_TO_UNIT;
    float v01 = float(int(fn2_hash2(seed, x0, y1))) * FN2_INT_TO_UNIT;
    float v11 = float(int(fn2_hash2(seed, x1, y1))) * FN2_INT_TO_UNIT;
    return mix(mix(v00, v10, sx), mix(v01, v11, sx), sy);
}

float fn2_simplex2(uint seed, uint bpx, uint bpy, float xs, float ys) {
    float fi = floor(xs), fj = floor(ys);
    uint i = uint(int(fi)), j = uint(int(fj));
    float xi = xs - fi, yi = ys - fj;
    float t = (xi + yi) * FN2_G2;
    float x0 = xi - t, y0 = yi - t;
    uint i0 = bpx + i * FN2_PRIME_X, j0 = bpy + j * FN2_PRIME_Y;
    bool xGeY = x0 >= y0;
    float x1 = x0 - (xGeY ? 1.0 : 0.0) + FN2_G2;
    float y1 = y0 - (xGeY ? 0.0 : 1.0) + FN2_G2;
    uint i1 = i0 + (xGeY ? FN2_PRIME_X : 0u);
    uint j1 = j0 + (xGeY ? 0u : FN2_PRIME_Y);
    float x2 = x0 + (2.0 * FN2_G2 - 1.0);
    float y2 = y0 + (2.0 * FN2_G2 - 1.0);
    float a0 = max(0.0, 0.5 - x0*x0 - y0*y0); a0 *= a0;
    float a1 = max(0.0, 0.5 - x1*x1 - y1*y1); a1 *= a1;
    float a2 = max(0.0, 0.5 - x2*x2 - y2*y2); a2 *= a2;
    float n = (a0*a0)*fn2_gradDot2(seed, i0, j0, x0, y0)
            + (a1*a1)*fn2_gradDot2(seed, i1, j1, x1, y1)
            + (a2*a2)*fn2_gradDot2(seed, i0 + FN2_PRIME_X, j0 + FN2_PRIME_Y, x2, y2);
    return n * FN2_SIMPLEX_SCALE_2D;
}

float fn2_cellDist2(uint seed, uint xp, uint yp, float cx, float cy, float rx, float ry) {
    uint h = fn2_hash2(seed, xp, yp);
    uint hy = h * FN2_MIXER1;
    float dx = (cx + float(int(h)) * (0.25 * FN2_INT_TO_UNIT)) - rx;
    float dy = (cy + float(int(hy)) * (0.25 * FN2_INT_TO_UNIT)) - ry;
    return dx*dx + dy*dy;
}

float fn2_cellular2(uint seed, uint bpx, uint bpy, float ux, float uy) {
    float sx = ux - 0.5, sy = uy - 0.5;
    float fx = floor(sx), fy = floor(sy);
    uint ix = uint(int(fx)), iy = uint(int(fy));
    float rx = sx - fx, ry = sy - fy;
    uint x0 = bpx + ix * FN2_PRIME_X, y0 = bpy + iy * FN2_PRIME_Y;
    uint x1 = x0 + FN2_PRIME_X, y1 = y0 + FN2_PRIME_Y;
    float d2 = min(
        min(fn2_cellDist2(seed, x0, y0, 0.0, 0.0, rx, ry), fn2_cellDist2(seed, x1, y0, 1.0, 0.0, rx, ry)),
        min(fn2_cellDist2(seed, x0, y1, 0.0, 1.0, rx, ry), fn2_cellDist2(seed, x1, y1, 1.0, 1.0, rx, ry)));
    return min(0.75, sqrt(d2)) * (2.0 / 0.75) - 1.0;
}

float fn2_gradient3(uint seed, uint bpx, uint bpy, uint bpz, float ux, float uy, float uz, bool hermite) {
    float fx = floor(ux), fy = floor(uy), fz = floor(uz);
    uint ix = uint(int(fx)), iy = uint(int(fy)), iz = uint(int(fz));
    float xd0 = ux - fx, yd0 = uy - fy, zd0 = uz - fz;
    float xd1 = xd0 - 1.0, yd1 = yd0 - 1.0, zd1 = zd0 - 1.0;
    float sx = fn2_smooth(xd0, hermite), sy = fn2_smooth(yd0, hermite), sz = fn2_smooth(zd0, hermite);
    uint x0 = bpx + ix * FN2_PRIME_X, y0 = bpy + iy * FN2_PRIME_Y, z0 = bpz + iz * FN2_PRIME_Z;
    uint x1 = x0 + FN2_PRIME_X, y1 = y0 + FN2_PRIME_Y, z1 = z0 + FN2_PRIME_Z;
    float xf00 = mix(fn2_gradDot3(seed, x0, y0, z0, xd0, yd0, zd0), fn2_gradDot3(seed, x1, y0, z0, xd1, yd0, zd0), sx);
    float xf10 = mix(fn2_gradDot3(seed, x0, y1, z0, xd0, yd1, zd0), fn2_gradDot3(seed, x1, y1, z0, xd1, yd1, zd0), sx);
    float xf01 = mix(fn2_gradDot3(seed, x0, y0, z1, xd0, yd0, zd1), fn2_gradDot3(seed, x1, y0, z1, xd1, yd0, zd1), sx);
    float xf11 = mix(fn2_gradDot3(seed, x0, y1, z1, xd0, yd1, zd1), fn2_gradDot3(seed, x1, y1, z1, xd1, yd1, zd1), sx);
    return mix(mix(xf00, xf10, sy), mix(xf01, xf11, sy), sz) * FN2_GRAD_SCALE_3D;
}

float fn2_value3(uint seed, uint bpx, uint bpy, uint bpz, float ux, float uy, float uz) {
    float fx = floor(ux), fy = floor(uy), fz = floor(uz);
    uint ix = uint(int(fx)), iy = uint(int(fy)), iz = uint(int(fz));
    float sx = fn2_smooth(ux - fx, true), sy = fn2_smooth(uy - fy, true), sz = fn2_smooth(uz - fz, true);
    uint x0 = bpx + ix * FN2_PRIME_X, y0 = bpy + iy * FN2_PRIME_Y, z0 = bpz + iz * FN2_PRIME_Z;
    uint x1 = x0 + FN2_PRIME_X, y1 = y0 + FN2_PRIME_Y, z1 = z0 + FN2_PRIME_Z;
    float xf00 = mix(float(int(fn2_hash3(seed, x0, y0, z0))) * FN2_INT_TO_UNIT, float(int(fn2_hash3(seed, x1, y0, z0))) * FN2_INT_TO_UNIT, sx);
    float xf10 = mix(float(int(fn2_hash3(seed, x0, y1, z0))) * FN2_INT_TO_UNIT, float(int(fn2_hash3(seed, x1, y1, z0))) * FN2_INT_TO_UNIT, sx);
    float xf01 = mix(float(int(fn2_hash3(seed, x0, y0, z1))) * FN2_INT_TO_UNIT, float(int(fn2_hash3(seed, x1, y0, z1))) * FN2_INT_TO_UNIT, sx);
    float xf11 = mix(float(int(fn2_hash3(seed, x0, y1, z1))) * FN2_INT_TO_UNIT, float(int(fn2_hash3(seed, x1, y1, z1))) * FN2_INT_TO_UNIT, sx);
    return mix(mix(xf00, xf10, sy), mix(xf01, xf11, sy), sz);
}

float fn2_simplexCorner3(uint seed, uint xp, uint yp, uint zp, float dx, float dy, float dz) {
    float a = max(0.0, 0.5 - dx*dx - dy*dy - dz*dz);
    float a2 = a * a;
    return (a2 * a) * fn2_gradDot3(seed, xp, yp, zp, dx, dy, dz);
}

float fn2_simplex3(uint seed, uint bpx, uint bpy, uint bpz, float xs, float ys, float zs) {
    float fi = floor(xs), fj = floor(ys), fk = floor(zs);
    uint i = uint(int(fi)), j = uint(int(fj)), k = uint(int(fk));
    float xi = xs - fi, yi = ys - fj, zi = zs - fk;
    float t = (xi + yi + zi) * FN2_G3;
    float x0 = xi - t, y0 = yi - t, z0 = zi - t;
    bool xGeY = x0 >= y0, yGeZ = y0 >= z0, xGeZ = x0 >= z0;
    bool i1 = xGeY && xGeZ;
    bool j1 = (!xGeY) && yGeZ;
    bool k1 = !(i1 || j1);
    bool i2 = xGeY || xGeZ;
    bool j2 = (!xGeY) || yGeZ;
    bool k2 = (!xGeZ) || (!yGeZ);
    float x1 = x0 - (i1 ? 1.0 : 0.0) + FN2_G3;
    float y1 = y0 - (j1 ? 1.0 : 0.0) + FN2_G3;
    float z1 = z0 - (k1 ? 1.0 : 0.0) + FN2_G3;
    float x2 = x0 - (i2 ? 1.0 : 0.0) + 2.0 * FN2_G3;
    float y2 = y0 - (j2 ? 1.0 : 0.0) + 2.0 * FN2_G3;
    float z2 = z0 - (k2 ? 1.0 : 0.0) + 2.0 * FN2_G3;
    float x3 = x0 + (3.0 * FN2_G3 - 1.0);
    float y3 = y0 + (3.0 * FN2_G3 - 1.0);
    float z3 = z0 + (3.0 * FN2_G3 - 1.0);
    uint p0x = bpx + i * FN2_PRIME_X, p0y = bpy + j * FN2_PRIME_Y, p0z = bpz + k * FN2_PRIME_Z;
    float n = fn2_simplexCorner3(seed, p0x, p0y, p0z, x0, y0, z0)
            + fn2_simplexCorner3(seed, p0x + (i1 ? FN2_PRIME_X : 0u), p0y + (j1 ? FN2_PRIME_Y : 0u), p0z + (k1 ? FN2_PRIME_Z : 0u), x1, y1, z1)
            + fn2_simplexCorner3(seed, p0x + (i2 ? FN2_PRIME_X : 0u), p0y + (j2 ? FN2_PRIME_Y : 0u), p0z + (k2 ? FN2_PRIME_Z : 0u), x2, y2, z2)
            + fn2_simplexCorner3(seed, p0x + FN2_PRIME_X, p0y + FN2_PRIME_Y, p0z + FN2_PRIME_Z, x3, y3, z3);
    return n * FN2_SIMPLEX_SCALE_3D;
}

float fn2_cellDist3(uint seed, uint xp, uint yp, uint zp, float cx, float cy, float cz, float rx, float ry, float rz) {
    uint hx = fn2_hash3(seed, xp, yp, zp);
    uint hy = hx * FN2_MIXER1;
    uint hz = hy * FN2_MIXER2;
    float jit = 0.25 * FN2_INT_TO_UNIT;
    float dx = (cx + float(int(hx)) * jit) - rx;
    float dy = (cy + float(int(hy)) * jit) - ry;
    float dz = (cz + float(int(hz)) * jit) - rz;
    return dx*dx + dy*dy + dz*dz;
}

float fn2_cellular3(uint seed, uint bpx, uint bpy, uint bpz, float ux, float uy, float uz) {
    float sx = ux - 0.5, sy = uy - 0.5, sz = uz - 0.5;
    float fx = floor(sx), fy = floor(sy), fz = floor(sz);
    uint ix = uint(int(fx)), iy = uint(int(fy)), iz = uint(int(fz));
    float rx = sx - fx, ry = sy - fy, rz = sz - fz;
    uint x0 = bpx + ix * FN2_PRIME_X, y0 = bpy + iy * FN2_PRIME_Y, z0 = bpz + iz * FN2_PRIME_Z;
    uint x1 = x0 + FN2_PRIME_X, y1 = y0 + FN2_PRIME_Y, z1 = z0 + FN2_PRIME_Z;
    float d0 = min(
        min(fn2_cellDist3(seed, x0, y0, z0, 0.0, 0.0, 0.0, rx, ry, rz), fn2_cellDist3(seed, x1, y0, z0, 1.0, 0.0, 0.0, rx, ry, rz)),
        min(fn2_cellDist3(seed, x0, y1, z0, 0.0, 1.0, 0.0, rx, ry, rz), fn2_cellDist3(seed, x1, y1, z0, 1.0, 1.0, 0.0, rx, ry, rz)));
    float d1 = min(
        min(fn2_cellDist3(seed, x0, y0, z1, 0.0, 0.0, 1.0, rx, ry, rz), fn2_cellDist3(seed, x1, y0, z1, 1.0, 0.0, 1.0, rx, ry, rz)),
        min(fn2_cellDist3(seed, x0, y1, z1, 0.0, 1.0, 1.0, rx, ry, rz), fn2_cellDist3(seed, x1, y1, z1, 1.0, 1.0, 1.0, rx, ry, rz)));
    return min(0.75, sqrt(min(d0, d1))) * (2.0 / 0.75) - 1.0;
}

float fn2_shape(float n, uint fractalType, bool zeroMeanSub) {
    if (fractalType == 2u) return (zeroMeanSub ? (1.0 - FN2_RIDGED_BIAS) : 1.0) - 2.0 * abs(n);
    if (fractalType == 3u) return 2.0 * abs(n) + (zeroMeanSub ? (-1.0 + FN2_RIDGED_BIAS) : -1.0);
    return n;
}

float fn2_sampleFrame2(Fn2OctaveFrame f, uint noiseType, uint fractalType, float lx, float ly) {
    bool rot = (f.flags & 1u) != 0u;
    bool hermite = (f.flags & 2u) != 0u;
    bool zm = (f.flags & 4u) != 0u;
    float ux = rot ? (lx * f.m0Freq.x + ly * f.m0Freq.y + f.fracAmp.x) : (lx * f.m0Freq.x + f.fracAmp.x);
    float uy = rot ? (lx * f.m1.x + ly * f.m1.y + f.fracAmp.y) : (ly * f.m1.y + f.fracAmp.y);
    float n = 0.0;
    if (noiseType == 0u) n = fn2_gradient2(f.seedPrimed.x, f.seedPrimed.y, f.seedPrimed.z, ux, uy, hermite);
    else if (noiseType == 1u) n = fn2_simplex2(f.seedPrimed.x, f.seedPrimed.y, f.seedPrimed.z, ux, uy);
    else if (noiseType == 2u) n = fn2_value2(f.seedPrimed.x, f.seedPrimed.y, f.seedPrimed.z, ux, uy);
    else n = fn2_cellular2(f.seedPrimed.x, f.seedPrimed.y, f.seedPrimed.z, ux, uy);
    return fn2_shape(n, fractalType, zm);
}

float fn2_sampleFrame3(Fn2OctaveFrame f, uint noiseType, uint fractalType, float lx, float ly, float lz) {
    bool rot = (f.flags & 1u) != 0u;
    bool hermite = (f.flags & 2u) != 0u;
    bool zm = (f.flags & 4u) != 0u;
    float ux = rot ? (lx * f.m0Freq.x + ly * f.m0Freq.y + lz * f.m0Freq.z + f.fracAmp.x) : (lx * f.m0Freq.x + f.fracAmp.x);
    float uy = rot ? (lx * f.m1.x + ly * f.m1.y + lz * f.m1.z + f.fracAmp.y) : (ly * f.m1.y + f.fracAmp.y);
    float uz = rot ? (lx * f.m2.x + ly * f.m2.y + lz * f.m2.z + f.fracAmp.z) : (lz * f.m2.z + f.fracAmp.z);
    float n = 0.0;
    if (noiseType == 0u) n = fn2_gradient3(f.seedPrimed.x, f.seedPrimed.y, f.seedPrimed.z, f.seedPrimed.w, ux, uy, uz, hermite);
    else if (noiseType == 1u) n = fn2_simplex3(f.seedPrimed.x, f.seedPrimed.y, f.seedPrimed.z, f.seedPrimed.w, ux, uy, uz);
    else if (noiseType == 2u) n = fn2_value3(f.seedPrimed.x, f.seedPrimed.y, f.seedPrimed.z, f.seedPrimed.w, ux, uy, uz);
    else n = fn2_cellular3(f.seedPrimed.x, f.seedPrimed.y, f.seedPrimed.z, f.seedPrimed.w, ux, uy, uz);
    return fn2_shape(n, fractalType, zm);
}

// Interval arithmetic helpers (vec2: x = min, y = max)
vec2 fn2_imul(vec2 a, vec2 b) {
    float p0 = a.x * b.x, p1 = a.x * b.y, p2 = a.y * b.x, p3 = a.y * b.y;
    return vec2(min(min(p0, p1), min(p2, p3)), max(max(p0, p1), max(p2, p3)));
}
vec2 fn2_isqr(vec2 a) {
    float m1 = a.x * a.x, m2 = a.y * a.y;
    return vec2((a.x <= 0.0 && a.y >= 0.0) ? 0.0 : min(m1, m2), max(m1, m2));
}
vec2 fn2_iabs(vec2 a) {
    float m1 = abs(a.x), m2 = abs(a.y);
    return vec2((a.x <= 0.0 && a.y >= 0.0) ? 0.0 : min(m1, m2), max(m1, m2));
}
vec2 fn2_idiv(vec2 a, vec2 b) {
    if (b.x <= 0.0 && b.y >= 0.0) return vec2(-1e12, 1e12);
    return fn2_imul(a, vec2(1.0 / b.y, 1.0 / b.x));
}
vec2 fn2_shapeInterval(vec2 raw, uint fractalType, bool zm, float octAmp) {
    vec2 s = raw;
    if (fractalType == 2u) {
        float absLo = (raw.x <= 0.0 && raw.y >= 0.0) ? 0.0 : min(abs(raw.x), abs(raw.y));
        float absHi = max(abs(raw.x), abs(raw.y));
        float bias = zm ? FN2_RIDGED_BIAS : 0.0;
        s = vec2((1.0 - bias) - 2.0 * absHi, (1.0 - bias) - 2.0 * absLo);
    } else if (fractalType == 3u) {
        float absLo = (raw.x <= 0.0 && raw.y >= 0.0) ? 0.0 : min(abs(raw.x), abs(raw.y));
        float absHi = max(abs(raw.x), abs(raw.y));
        float bias = zm ? FN2_RIDGED_BIAS : 0.0;
        s = vec2(2.0 * absLo - 1.0 + bias, 2.0 * absHi - 1.0 + bias);
    }
    return octAmp >= 0.0 ? (s * octAmp) : vec2(s.y * octAmp, s.x * octAmp);
}
""";

    /// <summary>
    /// Generates inspectable constant-baked pure-<c>float32</c> GLSL functions <c>evalGraphPoint</c> and
    /// <c>evalGraphInterval</c> for <see cref="VulkanTree64Producer"/>, reading compact 32-byte <c>Fn2OctaveOrigin</c>
    /// entries from <c>frameBuf.origins[]</c>.
    /// </summary>
    public static string GenerateGraphFunctions(CompiledGraph2 graph, out int totalOriginSlots)
    {
        ArgumentNullException.ThrowIfNull(graph);
        totalOriginSlots = Math.Max(1, graph.OctaveTemplates.Length);

        var sb = new StringBuilder(4096);

        // 1. Constant-baked unrolled point evaluation function:
        sb.AppendLine("float evalGraphPoint(vec3 localPos, vec3 worldOriginF) {");
        EmitPointNodes(sb, graph, yFilterMode: 0, indent: "    ",
            inputExpr: static idx => idx switch
            {
                0 => "(worldOriginF.x + localPos.x)",
                1 => "(worldOriginF.y + localPos.y)",
                2 => "(worldOriginF.z + localPos.z)",
                _ => "0.0"
            },
            originBufName: "frameBuf.origins",
            originBaseExpr: "0u",
            localPosName: "localPos");
        sb.Append("    return n").Append(graph.Outputs[0]).AppendLine(";");
        sb.AppendLine("}");

        // 2. Constant-baked interval evaluation function for GPU top-down sparse 64-tree pruning:
        sb.AppendLine("vec2 evalGraphInterval(vec2 lx, vec2 ly, vec2 lz, vec3 worldOriginF) {");
        EmitIntervalNodes(sb, graph, indent: "    ",
            inputExpr: static idx => idx switch
            {
                0 => "(vec2(worldOriginF.x) + lx)",
                1 => "(vec2(worldOriginF.y) + ly)",
                2 => "(vec2(worldOriginF.z) + lz)",
                _ => "vec2(0.0)"
            },
            originBaseExpr: "0u",
            envelopeOnly: false);
        sb.Append("    return b").Append(graph.Outputs[0]).AppendLine(";");
        sb.AppendLine("}");

        return sb.ToString();
    }

    /// <summary>
    /// Generates an O(1) noise-free whole-chunk interval envelope evaluator (<c>evalRootEnvelope</c>)
    /// using compile-time hard amplitude bounds for instant empty/uniform root collapse in <c>initAndStep</c>.
    /// </summary>
    internal static string GenerateRootEnvelopeFunction(CompiledGraph2 graph)
    {
        ArgumentNullException.ThrowIfNull(graph);
        var sb = new StringBuilder(1024);
        sb.AppendLine(IntervalMathGlsl);
        sb.AppendLine("vec2 evalRootEnvelope(vec2 lx, vec2 ly, vec2 lz, vec3 worldOriginF) {");
        EmitIntervalNodes(sb, graph, indent: "    ",
            inputExpr: static idx => idx switch
            {
                0 => "(vec2(worldOriginF.x) + lx)",
                1 => "(vec2(worldOriginF.y) + ly)",
                2 => "(vec2(worldOriginF.z) + lz)",
                _ => "vec2(0.0)"
            },
            originBaseExpr: "0u",
            envelopeOnly: true);
        sb.Append("    return b").Append(graph.Outputs[0]).AppendLine(";");
        sb.AppendLine("}");
        return sb.ToString();
    }

    /// <summary>
    /// Generates branchless constant-baked pure-<c>float32</c> GLSL functions for 2D-in-3D auto-hoisted GPU Tree64 compilation:
    /// <c>evalColGraph</c> for the single-dispatch <c>16x16</c> column prepass, and <c>evalHoistedPoint</c> /
    /// <c>evalHoistedInterval</c> for the hoisted top-down voxel levels reading precomputed column values and
    /// exact min/max intervals instead of re-evaluating 2D noise.
    /// </summary>
    internal static void GenerateColumnHoistFunctions(
        CompiledGraph2 colGraph,
        CompiledGraph2 voxGraph,
        out string colPrepassFunctions,
        out string hoistedEvalFunctions,
        out int colOriginSlots,
        out int voxOriginSlots)
    {
        ArgumentNullException.ThrowIfNull(colGraph);
        ArgumentNullException.ThrowIfNull(voxGraph);
        int k = colGraph.OutputCount;
        colOriginSlots = colGraph.OctaveTemplates.Length;
        voxOriginSlots = voxGraph.OctaveTemplates.Length;
        string voxBaseExpr = $"{colOriginSlots}u";

        var colSb = new StringBuilder(2048);
        colSb.AppendLine($"void evalColGraph(vec3 localPos, vec3 worldOriginF, out float colOut[{k}]) {{");
        EmitPointNodes(colSb, colGraph, yFilterMode: 0, indent: "    ",
            inputExpr: static idx => idx switch
            {
                0 => "(worldOriginF.x + localPos.x)",
                1 => "(worldOriginF.y + localPos.y)",
                2 => "(worldOriginF.z + localPos.z)",
                _ => "0.0"
            },
            originBufName: "frameBuf.origins",
            originBaseExpr: "0u",
            localPosName: "localPos");
        for (int c = 0; c < k; c++)
            colSb.Append("    colOut[").Append(c).Append("] = n").Append(colGraph.Outputs[c]).AppendLine(";");
        colSb.AppendLine("}");
        colPrepassFunctions = colSb.ToString();

        var voxSb = new StringBuilder(4096);
        voxSb.AppendLine($"float evalHoistedPoint(vec3 localPos, vec3 worldOriginF, float colIn[{k}]) {{");
        EmitPointNodes(voxSb, voxGraph, yFilterMode: 0, indent: "    ",
            inputExpr: static idx => idx switch
            {
                0 => "(worldOriginF.x + localPos.x)",
                1 => "(worldOriginF.y + localPos.y)",
                2 => "(worldOriginF.z + localPos.z)",
                _ => $"colIn[{idx - 3}]"
            },
            originBufName: "frameBuf.origins",
            originBaseExpr: voxBaseExpr,
            localPosName: "localPos");
        voxSb.Append("    return n").Append(voxGraph.Outputs[0]).AppendLine(";");
        voxSb.AppendLine("}");

        voxSb.AppendLine($"vec2 evalHoistedInterval(vec2 lx, vec2 ly, vec2 lz, vec3 worldOriginF, vec2 colIn[{k}]) {{");
        EmitIntervalNodes(voxSb, voxGraph, indent: "    ",
            inputExpr: static idx => idx switch
            {
                0 => "(vec2(worldOriginF.x) + lx)",
                1 => "(vec2(worldOriginF.y) + ly)",
                2 => "(vec2(worldOriginF.z) + lz)",
                _ => $"colIn[{idx - 3}]"
            },
            originBaseExpr: voxBaseExpr,
            envelopeOnly: false);
        voxSb.Append("    return b").Append(voxGraph.Outputs[0]).AppendLine(";");
        voxSb.AppendLine("}");
        hoistedEvalFunctions = voxSb.ToString();
    }

    private static void EmitIntervalNodes(
        StringBuilder sb,
        CompiledGraph2 graph,
        string indent,
        Func<int, string> inputExpr,
        string originBaseExpr,
        bool envelopeOnly)
    {
        var flat = graph.FlatInstructions;
        var templates = graph.OctaveTemplates;
        for (int i = 0; i < flat.Length; i++)
        {
            ref readonly var n = ref flat[i];
            sb.Append(indent).Append("vec2 b").Append(i).Append(" = ");
            switch (n.Op)
            {
                case GraphOp2.Constant:
                    sb.Append($"vec2({Lit(n.Constant)}, {Lit(n.Constant)});\n");
                    break;
                case GraphOp2.Input:
                    sb.Append(inputExpr(n.InputIndex)).AppendLine(";");
                    break;
                case GraphOp2.Add: sb.Append($"(b{n.A} + b{n.B});\n"); break;
                case GraphOp2.Subtract:
                    sb.Append(n.A == n.B ? "vec2(0.0);\n" : $"vec2(b{n.A}.x - b{n.B}.y, b{n.A}.y - b{n.B}.x);\n");
                    break;
                case GraphOp2.Multiply:
                    sb.Append(n.A == n.B ? $"fn2_isqr(b{n.A});\n" : $"fn2_imul(b{n.A}, b{n.B});\n");
                    break;
                case GraphOp2.MultiplyAdd:
                    sb.Append(n.A == n.B ? $"(fn2_isqr(b{n.A}) + b{n.C});\n" : $"(fn2_imul(b{n.A}, b{n.B}) + b{n.C});\n");
                    break;
                case GraphOp2.Divide: sb.Append($"fn2_idiv(b{n.A}, b{n.B});\n"); break;
                case GraphOp2.Negate: sb.Append($"vec2(-b{n.A}.y, -b{n.A}.x);\n"); break;
                case GraphOp2.Abs: sb.Append($"fn2_iabs(b{n.A});\n"); break;
                case GraphOp2.Min: sb.Append($"min(b{n.A}, b{n.B});\n"); break;
                case GraphOp2.Max: sb.Append($"max(b{n.A}, b{n.B});\n"); break;
                case GraphOp2.Floor: sb.Append($"floor(b{n.A});\n"); break;
                case GraphOp2.Sqrt: sb.Append($"sqrt(max(vec2(0.0), b{n.A}));\n"); break;
                case GraphOp2.LessThan:
                    sb.Append($"(b{n.A}.y < b{n.B}.x ? vec2(1.0) : (b{n.A}.x >= b{n.B}.y ? vec2(0.0) : vec2(0.0, 1.0)));\n");
                    break;
                case GraphOp2.LessThanOrEqual:
                    sb.Append($"(b{n.A}.y <= b{n.B}.x ? vec2(1.0) : (b{n.A}.x > b{n.B}.y ? vec2(0.0) : vec2(0.0, 1.0)));\n");
                    break;
                case GraphOp2.GreaterThan:
                    sb.Append($"(b{n.A}.x > b{n.B}.y ? vec2(1.0) : (b{n.A}.y <= b{n.B}.x ? vec2(0.0) : vec2(0.0, 1.0)));\n");
                    break;
                case GraphOp2.GreaterThanOrEqual:
                    sb.Append($"(b{n.A}.x >= b{n.B}.y ? vec2(1.0) : (b{n.A}.y < b{n.B}.x ? vec2(0.0) : vec2(0.0, 1.0)));\n");
                    break;
                case GraphOp2.And:
                    sb.Append($"(((b{n.A}.x == 0.0 && b{n.A}.y == 0.0) || (b{n.B}.x == 0.0 && b{n.B}.y == 0.0)) ? vec2(0.0) : (((b{n.A}.x > 0.0 || b{n.A}.y < 0.0) && (b{n.B}.x > 0.0 || b{n.B}.y < 0.0)) ? vec2(1.0) : vec2(0.0, 1.0)));\n");
                    break;
                case GraphOp2.Or:
                    sb.Append($"(((b{n.A}.x > 0.0 || b{n.A}.y < 0.0) || (b{n.B}.x > 0.0 || b{n.B}.y < 0.0)) ? vec2(1.0) : (((b{n.A}.x == 0.0 && b{n.A}.y == 0.0) && (b{n.B}.x == 0.0 && b{n.B}.y == 0.0)) ? vec2(0.0) : vec2(0.0, 1.0)));\n");
                    break;
                case GraphOp2.Not:
                    sb.Append($"((b{n.A}.x > 0.0 || b{n.A}.y < 0.0) ? vec2(0.0) : ((b{n.A}.x == 0.0 && b{n.A}.y == 0.0) ? vec2(1.0) : vec2(0.0, 1.0)));\n");
                    break;
                case GraphOp2.Select:
                    sb.Append($"((b{n.A}.x > 0.0 || b{n.A}.y < 0.0) ? b{n.B} : ((b{n.A}.x == 0.0 && b{n.A}.y == 0.0) ? b{n.C} : vec2(min(b{n.B}.x, b{n.C}.x), max(b{n.B}.y, b{n.C}.y))));\n");
                    break;
                case GraphOp2.Noise2D:
                    if (envelopeOnly)
                        EmitConstantEnvelopeNoise(sb, is3D: false, in n, templates);
                    else
                        EmitIntervalNoise2D(sb, i, in n, templates, originBaseExpr);
                    break;
                default: // Noise3D
                    if (envelopeOnly)
                        EmitConstantEnvelopeNoise(sb, is3D: true, in n, templates);
                    else
                        EmitIntervalNoise3D(sb, i, in n, templates, originBaseExpr);
                    break;
            }
        }
    }

    private static void EmitConstantEnvelopeNoise(
        StringBuilder sb, bool is3D, in CompiledGraph2.FlatInst n, ReadOnlySpan<GraphOctaveTemplate> templates)
    {
        if (n.OctaveCount == 0)
        {
            sb.AppendLine("vec2(0.0);");
            return;
        }
        float hardAmp = is3D ? FastKernels2.HardMaxAmplitude3D(n.NoiseType) : FastKernels2.HardMaxAmplitude2D(n.NoiseType);
        var raw = new FloatInterval(-hardAmp, hardAmp);
        FloatInterval tot = new(0f, 0f);
        for (int o = 0; o < n.OctaveCount; o++)
        {
            ref readonly var t = ref templates[n.FirstOctave + o];
            tot += CompiledGraph2.ShapeUnshapedInterval(raw, t.FractalType, t.ZeroMeanSub, t.Amplitude);
        }
        float pad = 2e-4f + MathF.Max(MathF.Abs(tot.Min), MathF.Abs(tot.Max)) * 1e-4f;
        sb.Append($"vec2({Lit(tot.Min - pad)}, {Lit(tot.Max + pad)});\n");
    }

    /// <summary>
    /// Generates a complete constant-baked pure-<c>float32</c> GLSL 450 compute shader for 2D/3D grids and
    /// single-dispatch multi-region batches, with automatic Y-tiled 2D-in-3D column hoisting when applicable.
    /// </summary>
    public static string GenerateGridBatchShader(
        CompiledGraph2 graph,
        GraphDataLayout2 outputLayout,
        out bool usesColumnHoisting,
        out uint yTileSize)
    {
        ArgumentNullException.ThrowIfNull(graph);
        if (graph.InputCount > 3)
            throw new ArgumentException($"Grid shader requires at most 3 inputs (graph requires {graph.InputCount}).", nameof(graph));

        var flat = graph.FlatInstructions;
        var deps = graph.NodeDependencies;
        bool anyYInvNoise = false;
        if (graph.InputCount == 3)
        {
            for (int i = 0; i < flat.Length; i++)
            {
                if ((deps[i] & (CompiledGraph2.DepY | CompiledGraph2.DepOther)) == 0
                    && flat[i].Op is GraphOp2.Noise2D or GraphOp2.Noise3D)
                {
                    anyYInvNoise = true;
                    break;
                }
            }
        }

        usesColumnHoisting = anyYInvNoise;
        yTileSize = usesColumnHoisting ? DefaultHoistYTile : 1u;

        uint totalOcts = (uint)Math.Max(1, graph.OctaveTemplates.Length);
        int outCount = graph.OutputCount;

        var sb = new StringBuilder(8192);
        sb.AppendLine("#version 450");
        sb.AppendLine("layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;");
        sb.AppendLine(CoreKernelsGlsl);
        sb.AppendLine("""
struct Fn2GridChunk {
    vec4 originStep; // xyz=worldOriginF, w=step
    uvec4 dimsOut;   // x=width, y=height, z=depth, w=outputElemOffset
};
layout(set = 0, binding = 0, std430) readonly buffer OriginBuffer { Fn2OctaveOrigin origins[]; } originBuf;
layout(set = 0, binding = 1, std430) readonly buffer ChunkBuffer { Fn2GridChunk chunks[]; } chunkBuf;
layout(set = 0, binding = 2, std430) writeonly buffer OutputBuffer { float values[]; } outBuf;
layout(push_constant) uniform Push { uvec4 gridInfo; } pc; // x=chunkCount, y=zSlicesPerChunk
""");

        sb.AppendLine("void main() {");
        if (usesColumnHoisting)
        {
            sb.AppendLine("    uint x = gl_GlobalInvocationID.x;");
            sb.AppendLine("    uint z = gl_GlobalInvocationID.y;");
            sb.AppendLine("    uint zLin = gl_GlobalInvocationID.z;");
            sb.AppendLine("    uint chunkIdx = zLin / pc.gridInfo.y;");
            sb.AppendLine("    uint yTile = zLin - chunkIdx * pc.gridInfo.y;");
            sb.AppendLine("    if (chunkIdx >= pc.gridInfo.x) return;");
            sb.AppendLine("    Fn2GridChunk ch = chunkBuf.chunks[chunkIdx];");
            sb.AppendLine($"    uint yStart = yTile * {yTileSize}u;");
            sb.AppendLine("    if (x >= ch.dimsOut.x || z >= ch.dimsOut.z || yStart >= ch.dimsOut.y) return;");
            sb.AppendLine("    float step = ch.originStep.w;");
            sb.AppendLine("    vec3 worldOriginF = ch.originStep.xyz;");
            sb.AppendLine("    float lx = float(x) * step;");
            sb.AppendLine("    float lz = float(z) * step;");
            sb.AppendLine("    vec3 lpCol = vec3(lx, 0.0, lz);");
            sb.AppendLine($"    uint originBase = chunkIdx * {totalOcts}u;");
            sb.AppendLine("    uint sampleStride = ch.dimsOut.x * ch.dimsOut.y * ch.dimsOut.z;");
            sb.AppendLine();
            sb.AppendLine("    // Hoisted Y-invariant 2D subgraph (evaluated ONCE per Y-tile into registers):");
            EmitPointNodes(sb, graph,
                yFilterMode: 1,
                indent: "    ",
                inputExpr: static idx => idx switch
                {
                    0 => "(worldOriginF.x + lx)",
                    2 => "(worldOriginF.z + lz)",
                    _ => "0.0"
                },
                originBufName: "originBuf.origins",
                originBaseExpr: "originBase",
                localPosName: "lpCol");
            sb.AppendLine();
            sb.AppendLine($"    uint yEnd = min(ch.dimsOut.y, yStart + {yTileSize}u);");
            sb.AppendLine("    for (uint y = yStart; y < yEnd; ++y) {");
            sb.AppendLine("        vec3 lp = vec3(lx, float(y) * step, lz);");
            EmitPointNodes(sb, graph,
                yFilterMode: 2,
                indent: "        ",
                inputExpr: static idx => idx switch
                {
                    0 => "(worldOriginF.x + lp.x)",
                    1 => "(worldOriginF.y + lp.y)",
                    2 => "(worldOriginF.z + lp.z)",
                    _ => "0.0"
                },
                originBufName: "originBuf.origins",
                originBaseExpr: "originBase",
                localPosName: "lp");
            sb.AppendLine("        uint sampleIdx = x + ch.dimsOut.x * (y + ch.dimsOut.y * z);");
            EmitStoreOutputsGlsl(sb, graph, outputLayout, indent: "        ",
                baseOffsetExpr: "ch.dimsOut.w", sampleIdxExpr: "sampleIdx", sampleStrideExpr: "sampleStride");
            sb.AppendLine("    }");
        }
        else
        {
            sb.AppendLine("    uint x = gl_GlobalInvocationID.x;");
            sb.AppendLine("    uint y = gl_GlobalInvocationID.y;");
            sb.AppendLine("    uint zLin = gl_GlobalInvocationID.z;");
            sb.AppendLine("    uint chunkIdx = zLin / pc.gridInfo.y;");
            sb.AppendLine("    uint z = zLin - chunkIdx * pc.gridInfo.y;");
            sb.AppendLine("    if (chunkIdx >= pc.gridInfo.x) return;");
            sb.AppendLine("    Fn2GridChunk ch = chunkBuf.chunks[chunkIdx];");
            sb.AppendLine("    if (x >= ch.dimsOut.x || y >= ch.dimsOut.y || z >= ch.dimsOut.z) return;");
            sb.AppendLine("    float step = ch.originStep.w;");
            sb.AppendLine("    vec3 worldOriginF = ch.originStep.xyz;");
            sb.AppendLine("    vec3 lp = vec3(float(x) * step, float(y) * step, float(z) * step);");
            sb.AppendLine($"    uint originBase = chunkIdx * {totalOcts}u;");
            sb.AppendLine("    uint sampleStride = ch.dimsOut.x * ch.dimsOut.y * ch.dimsOut.z;");
            EmitPointNodes(sb, graph, yFilterMode: 0, indent: "    ",
                inputExpr: static idx => idx switch
                {
                    0 => "(worldOriginF.x + lp.x)",
                    1 => "(worldOriginF.y + lp.y)",
                    2 => "(worldOriginF.z + lp.z)",
                    _ => "0.0"
                },
                originBufName: "originBuf.origins",
                originBaseExpr: "originBase",
                localPosName: "lp");
            sb.AppendLine("    uint sampleIdx = x + ch.dimsOut.x * (y + ch.dimsOut.y * z);");
            EmitStoreOutputsGlsl(sb, graph, outputLayout, indent: "    ",
                baseOffsetExpr: "ch.dimsOut.w", sampleIdxExpr: "sampleIdx", sampleStrideExpr: "sampleStride");
        }
        sb.AppendLine("}");
        return sb.ToString();
    }

    /// <summary>
    /// Generates a complete constant-baked pure-<c>float32</c> GLSL 450 compute shader for arbitrary point batches,
    /// supporting planar or interleaved inputs and outputs plus planetary <see cref="double"/> origin anchoring.
    /// </summary>
    public static string GeneratePointsBatchShader(
        CompiledGraph2 graph,
        GraphDataLayout2 inputLayout,
        GraphDataLayout2 outputLayout)
    {
        ArgumentNullException.ThrowIfNull(graph);
        int inCount = graph.InputCount;

        var sb = new StringBuilder(8192);
        sb.AppendLine("#version 450");
        sb.AppendLine("layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;");
        sb.AppendLine(CoreKernelsGlsl);
        sb.AppendLine("""
layout(set = 0, binding = 0, std430) readonly buffer OriginBuffer { Fn2OctaveOrigin origins[]; } originBuf;
layout(set = 0, binding = 1, std430) readonly buffer InputBuffer { float inputs[]; } inBuf;
layout(set = 0, binding = 2, std430) writeonly buffer OutputBuffer { float values[]; } outBuf;
layout(push_constant) uniform Push { vec4 worldOriginPad; uvec4 countInfo; } pc; // countInfo.x = sampleCount
""");

        sb.AppendLine("void main() {");
        sb.AppendLine("    uint idx = gl_GlobalInvocationID.x;");
        sb.AppendLine("    uint sampleCount = pc.countInfo.x;");
        sb.AppendLine("    if (idx >= sampleCount) return;");
        sb.AppendLine("    vec3 worldOriginF = pc.worldOriginPad.xyz;");

        string ReadCh(int ch) => inputLayout == GraphDataLayout2.Planar
            ? $"inBuf.inputs[{ch}u * sampleCount + idx]"
            : $"inBuf.inputs[idx * {Math.Max(1, inCount)}u + {ch}u]";

        string lx = inCount > 0 ? ReadCh(0) : "0.0";
        string ly = inCount > 1 ? ReadCh(1) : "0.0";
        string lz = inCount > 2 ? ReadCh(2) : "0.0";
        sb.AppendLine($"    vec3 lp = vec3({lx}, {ly}, {lz});");

        EmitPointNodes(sb, graph, yFilterMode: 0, indent: "    ",
            inputExpr: idx => idx switch
            {
                0 => "(worldOriginF.x + lp.x)",
                1 => "(worldOriginF.y + lp.y)",
                2 => "(worldOriginF.z + lp.z)",
                _ => ReadCh(idx)
            },
            originBufName: "originBuf.origins",
            originBaseExpr: "0u",
            localPosName: "lp");

        EmitStoreOutputsGlsl(sb, graph, outputLayout, indent: "    ",
            baseOffsetExpr: "0u", sampleIdxExpr: "idx", sampleStrideExpr: "sampleCount");
        sb.AppendLine("}");
        return sb.ToString();
    }

    private static void EmitStoreOutputsGlsl(
        StringBuilder sb,
        CompiledGraph2 graph,
        GraphDataLayout2 outputLayout,
        string indent,
        string baseOffsetExpr,
        string sampleIdxExpr,
        string sampleStrideExpr)
    {
        int k = graph.OutputCount;
        var outs = graph.Outputs;
        if (outputLayout == GraphDataLayout2.Planar)
        {
            for (int c = 0; c < k; c++)
            {
                string planeOff = c == 0 ? sampleIdxExpr : $"({c}u * {sampleStrideExpr} + {sampleIdxExpr})";
                string dstIdx = baseOffsetExpr == "0u" ? planeOff : $"({baseOffsetExpr} + {planeOff})";
                sb.Append(indent).Append("outBuf.values[").Append(dstIdx).Append("] = n").Append(outs[c]).AppendLine(";");
            }
        }
        else
        {
            for (int c = 0; c < k; c++)
            {
                string interOff = k == 1 ? sampleIdxExpr : (c == 0 ? $"({sampleIdxExpr} * {k}u)" : $"({sampleIdxExpr} * {k}u + {c}u)");
                string dstIdx = baseOffsetExpr == "0u" ? interOff : $"({baseOffsetExpr} + {interOff})";
                sb.Append(indent).Append("outBuf.values[").Append(dstIdx).Append("] = n").Append(outs[c]).AppendLine(";");
            }
        }
    }

    private static void EmitPointNodes(
        StringBuilder sb,
        CompiledGraph2 graph,
        int yFilterMode, // 0=all, 1=Y-invariant only, 2=Y-dependent only
        string indent,
        Func<int, string> inputExpr,
        string originBufName,
        string originBaseExpr,
        string localPosName)
    {
        var flat = graph.FlatInstructions;
        var templates = graph.OctaveTemplates;
        var deps = graph.NodeDependencies;

        for (int i = 0; i < flat.Length; i++)
        {
            if (yFilterMode == 1 && (deps[i] & CompiledGraph2.DepY) != 0)
                continue;
            if (yFilterMode == 2 && (deps[i] & CompiledGraph2.DepY) == 0)
                continue;

            ref readonly var n = ref flat[i];
            sb.Append(indent).Append("float n").Append(i).Append(" = ");
            switch (n.Op)
            {
                case GraphOp2.Constant:
                    sb.Append(Lit(n.Constant)).AppendLine(";");
                    break;
                case GraphOp2.Input:
                    sb.Append(inputExpr(n.InputIndex)).AppendLine(";");
                    break;
                case GraphOp2.Add: sb.Append($"(n{n.A} + n{n.B});\n"); break;
                case GraphOp2.Subtract: sb.Append($"(n{n.A} - n{n.B});\n"); break;
                case GraphOp2.Multiply: sb.Append($"(n{n.A} * n{n.B});\n"); break;
                case GraphOp2.MultiplyAdd: sb.Append($"fma(n{n.A}, n{n.B}, n{n.C});\n"); break;
                case GraphOp2.Divide: sb.Append($"(n{n.A} / n{n.B});\n"); break;
                case GraphOp2.Negate: sb.Append($"(-n{n.A});\n"); break;
                case GraphOp2.Abs: sb.Append($"abs(n{n.A});\n"); break;
                case GraphOp2.Min: sb.Append($"min(n{n.A}, n{n.B});\n"); break;
                case GraphOp2.Max: sb.Append($"max(n{n.A}, n{n.B});\n"); break;
                case GraphOp2.Floor: sb.Append($"floor(n{n.A});\n"); break;
                case GraphOp2.Sqrt: sb.Append($"sqrt(max(0.0, n{n.A}));\n"); break;
                case GraphOp2.LessThan: sb.Append($"(n{n.A} < n{n.B} ? 1.0 : 0.0);\n"); break;
                case GraphOp2.LessThanOrEqual: sb.Append($"(n{n.A} <= n{n.B} ? 1.0 : 0.0);\n"); break;
                case GraphOp2.GreaterThan: sb.Append($"(n{n.A} > n{n.B} ? 1.0 : 0.0);\n"); break;
                case GraphOp2.GreaterThanOrEqual: sb.Append($"(n{n.A} >= n{n.B} ? 1.0 : 0.0);\n"); break;
                case GraphOp2.And: sb.Append($"((n{n.A} != 0.0 && n{n.B} != 0.0) ? 1.0 : 0.0);\n"); break;
                case GraphOp2.Or: sb.Append($"((n{n.A} != 0.0 || n{n.B} != 0.0) ? 1.0 : 0.0);\n"); break;
                case GraphOp2.Not: sb.Append($"(n{n.A} == 0.0 ? 1.0 : 0.0);\n"); break;
                case GraphOp2.Select: sb.Append($"(n{n.A} != 0.0 ? n{n.B} : n{n.C});\n"); break;
                case GraphOp2.Noise2D:
                    EmitUnrolledNoiseGlsl(sb, i, is3D: false, in n, templates, indent, originBufName, originBaseExpr, localPosName);
                    break;
                default: // Noise3D
                    EmitUnrolledNoiseGlsl(sb, i, is3D: true, in n, templates, indent, originBufName, originBaseExpr, localPosName);
                    break;
            }
        }
    }

    private static void EmitUnrolledNoiseGlsl(
        StringBuilder sb,
        int nodeId,
        bool is3D,
        in CompiledGraph2.FlatInst n,
        ReadOnlySpan<GraphOctaveTemplate> templates,
        string indent,
        string originBufName,
        string originBaseExpr,
        string localPosName)
    {
        int count = n.OctaveCount;
        sb.AppendLine("0.0;");
        if (count == 0) return;

        string cx = n.IsAffineFolded ? $"{localPosName}.x" : $"n{n.A}";
        string cy = n.IsAffineFolded ? $"{localPosName}.y" : $"n{n.B}";
        string cz = n.IsAffineFolded ? $"{localPosName}.z" : (is3D ? $"n{n.C}" : "0.0");

        for (int o = 0; o < count; o++)
        {
            int slot = n.FirstOctave + o;
            ref readonly var t = ref templates[slot];
            sb.Append(indent).AppendLine("{");

            string bpx = "0u", bpy = "0u", bpz = "0u";
            string fx = "0.0", fy = "0.0", fz = "0.0";
            if (t.IsAffineFolded)
            {
                string slotExpr = originBaseExpr == "0u" ? $"{slot}u" : $"({originBaseExpr} + {slot}u)";
                sb.Append(indent).Append("    Fn2OctaveOrigin _o = ").Append(originBufName).Append('[').Append(slotExpr).AppendLine("];");
                bpx = "_o.basePrimed.x"; bpy = "_o.basePrimed.y"; bpz = "_o.basePrimed.z";
                fx = "_o.frac.x"; fy = "_o.frac.y"; fz = "_o.frac.z";
            }

            string ux = BuildLinearExpr(cx, cy, cz, t.M00, t.M01, t.M02, t.IsAffineFolded ? fx : null);
            string uy = BuildLinearExpr(cx, cy, cz, t.M10, t.M11, t.M12, t.IsAffineFolded ? fy : null);
            string seedLit = $"{unchecked((uint)t.Seed)}u";
            string hermLit = t.UseHermite ? "true" : "false";

            string call;
            if (!is3D)
            {
                call = t.NoiseType switch
                {
                    NoiseType2.Gradient => $"fn2_gradient2({seedLit}, {bpx}, {bpy}, {ux}, {uy}, {hermLit})",
                    NoiseType2.Simplex => $"fn2_simplex2({seedLit}, {bpx}, {bpy}, {ux}, {uy})",
                    NoiseType2.Value => $"fn2_value2({seedLit}, {bpx}, {bpy}, {ux}, {uy})",
                    _ => $"fn2_cellular2({seedLit}, {bpx}, {bpy}, {ux}, {uy})"
                };
            }
            else
            {
                string uz = BuildLinearExpr(cx, cy, cz, t.M20, t.M21, t.M22, t.IsAffineFolded ? fz : null);
                call = t.NoiseType switch
                {
                    NoiseType2.Gradient => $"fn2_gradient3({seedLit}, {bpx}, {bpy}, {bpz}, {ux}, {uy}, {uz}, {hermLit})",
                    NoiseType2.Simplex => $"fn2_simplex3({seedLit}, {bpx}, {bpy}, {bpz}, {ux}, {uy}, {uz})",
                    NoiseType2.Value => $"fn2_value3({seedLit}, {bpx}, {bpy}, {bpz}, {ux}, {uy}, {uz})",
                    _ => $"fn2_cellular3({seedLit}, {bpx}, {bpy}, {bpz}, {ux}, {uy}, {uz})"
                };
            }

            string shaped;
            if (t.FractalType == FractalType2.Ridged)
            {
                float c = t.ZeroMeanSub ? (1f - FastKernels2.RidgedZeroMeanBias) : 1f;
                shaped = $"fma(-2.0, abs({call}), {Lit(c)})";
            }
            else if (t.FractalType == FractalType2.Billow)
            {
                float c = t.ZeroMeanSub ? (-1f + FastKernels2.RidgedZeroMeanBias) : -1f;
                shaped = $"fma(2.0, abs({call}), {Lit(c)})";
            }
            else
            {
                shaped = call;
            }

            if (o == 0)
            {
                sb.Append(indent).Append("    n").Append(nodeId).Append(" = ");
                if (t.Amplitude == 1f) sb.Append(shaped).AppendLine(";");
                else sb.Append(shaped).Append(" * ").Append(Lit(t.Amplitude)).AppendLine(";");
            }
            else
            {
                sb.Append(indent).Append("    n").Append(nodeId).Append(" = fma(")
                    .Append(shaped).Append(", ").Append(Lit(t.Amplitude)).Append(", n").Append(nodeId).AppendLine(");");
            }

            sb.Append(indent).AppendLine("}");
        }
    }

    private static void EmitIntervalNoise2D(
        StringBuilder sb, int nodeId, in CompiledGraph2.FlatInst n, ReadOnlySpan<GraphOctaveTemplate> templates, string originBaseExpr)
    {
        sb.AppendLine("vec2(0.0);");
        int count = n.OctaveCount;
        if (count == 0) return;

        string ia = n.IsAffineFolded ? "lx" : $"b{n.A}";
        string ib = n.IsAffineFolded ? "ly" : $"b{n.B}";
        string ic = n.IsAffineFolded ? "lz" : "vec2(0.0)";
        float hardAmp = FastKernels2.HardMaxAmplitude2D(n.NoiseType);
        float hardLip = FastKernels2.HardLipschitz2D(n.NoiseType);

        sb.AppendLine("    {");
        sb.AppendLine($"        vec2 ia = {ia}, ib = {ib}, ic = {ic};");
        sb.AppendLine("        float cx = 0.5 * (ia.x + ia.y), cy = 0.5 * (ib.x + ib.y), cz = 0.5 * (ic.x + ic.y);");
        sb.AppendLine("        float hx = 0.5 * (ia.y - ia.x), hy = 0.5 * (ib.y - ib.x), hz = 0.5 * (ic.y - ic.x);");
        sb.AppendLine("        vec2 tot = vec2(0.0);");

        for (int o = 0; o < count; o++)
        {
            int slot = n.FirstOctave + o;
            ref readonly var t = ref templates[slot];
            sb.AppendLine("        {");
            string bpx = "0u", bpy = "0u", fx = "0.0", fy = "0.0";
            if (t.IsAffineFolded)
            {
                string slotExpr = originBaseExpr == "0u" ? $"{slot}u" : $"({originBaseExpr} + {slot}u)";
                sb.AppendLine($"            Fn2OctaveOrigin _o = frameBuf.origins[{slotExpr}];");
                bpx = "_o.basePrimed.x"; bpy = "_o.basePrimed.y";
                fx = "_o.frac.x"; fy = "_o.frac.y";
            }

            string dp0 = BuildAbsDot("hx", "hy", "hz", t.Pre00, t.Pre01, t.Pre02);
            string dp1 = BuildAbsDot("hx", "hy", "hz", t.Pre10, t.Pre11, t.Pre12);
            sb.AppendLine($"            float dp0 = {dp0}, dp1 = {dp1};");
            sb.AppendLine($"            float swing = {Lit(hardLip)} * sqrt(dp0 * dp0 + dp1 * dp1);");
            sb.AppendLine("            vec2 raw;");
            sb.AppendLine($"            if (swing >= {Lit(hardAmp)}) raw = vec2(-{Lit(hardAmp)}, {Lit(hardAmp)});");
            sb.AppendLine("            else {");
            string ux = BuildLinearExpr("cx", "cy", "cz", t.M00, t.M01, t.M02, t.IsAffineFolded ? fx : null);
            string uy = BuildLinearExpr("cx", "cy", "cz", t.M10, t.M11, t.M12, t.IsAffineFolded ? fy : null);
            string seedLit = $"{unchecked((uint)t.Seed)}u";
            string call = t.NoiseType switch
            {
                NoiseType2.Gradient => $"fn2_gradient2({seedLit}, {bpx}, {bpy}, {ux}, {uy}, {(t.UseHermite ? "true" : "false")})",
                NoiseType2.Simplex => $"fn2_simplex2({seedLit}, {bpx}, {bpy}, {ux}, {uy})",
                NoiseType2.Value => $"fn2_value2({seedLit}, {bpx}, {bpy}, {ux}, {uy})",
                _ => $"fn2_cellular2({seedLit}, {bpx}, {bpy}, {ux}, {uy})"
            };
            sb.AppendLine($"                float cv = {call};");
            sb.AppendLine($"                raw = vec2(max(-{Lit(hardAmp)}, cv - swing), min({Lit(hardAmp)}, cv + swing));");
            sb.AppendLine("            }");
            sb.AppendLine($"            tot += fn2_shapeInterval(raw, {(uint)t.FractalType}u, {(t.ZeroMeanSub ? "true" : "false")}, {Lit(t.Amplitude)});");
            sb.AppendLine("        }");
        }

        sb.AppendLine("        float pad = 2e-4 + max(abs(tot.x), abs(tot.y)) * 1e-4;");
        sb.AppendLine($"        b{nodeId} = vec2(tot.x - pad, tot.y + pad);");
        sb.AppendLine("    }");
    }

    private static void EmitIntervalNoise3D(
        StringBuilder sb, int nodeId, in CompiledGraph2.FlatInst n, ReadOnlySpan<GraphOctaveTemplate> templates, string originBaseExpr)
    {
        sb.AppendLine("vec2(0.0);");
        int count = n.OctaveCount;
        if (count == 0) return;

        string ia = n.IsAffineFolded ? "lx" : $"b{n.A}";
        string ib = n.IsAffineFolded ? "ly" : $"b{n.B}";
        string ic = n.IsAffineFolded ? "lz" : $"b{n.C}";
        float hardAmp = FastKernels2.HardMaxAmplitude3D(n.NoiseType);
        float hardLip = FastKernels2.HardLipschitz3D(n.NoiseType);
        bool forceEnv = n.ErosionStrength > 0f;

        sb.AppendLine("    {");
        sb.AppendLine($"        vec2 ia = {ia}, ib = {ib}, ic = {ic};");
        sb.AppendLine("        float cx = 0.5 * (ia.x + ia.y), cy = 0.5 * (ib.x + ib.y), cz = 0.5 * (ic.x + ic.y);");
        sb.AppendLine("        float hx = 0.5 * (ia.y - ia.x), hy = 0.5 * (ib.y - ib.x), hz = 0.5 * (ic.y - ic.x);");
        sb.AppendLine("        vec2 tot = vec2(0.0);");

        for (int o = 0; o < count; o++)
        {
            int slot = n.FirstOctave + o;
            ref readonly var t = ref templates[slot];
            sb.AppendLine("        {");
            string bpx = "0u", bpy = "0u", bpz = "0u", fx = "0.0", fy = "0.0", fz = "0.0";
            if (t.IsAffineFolded)
            {
                string slotExpr = originBaseExpr == "0u" ? $"{slot}u" : $"({originBaseExpr} + {slot}u)";
                sb.AppendLine($"            Fn2OctaveOrigin _o = frameBuf.origins[{slotExpr}];");
                bpx = "_o.basePrimed.x"; bpy = "_o.basePrimed.y"; bpz = "_o.basePrimed.z";
                fx = "_o.frac.x"; fy = "_o.frac.y"; fz = "_o.frac.z";
            }

            string dp0 = BuildAbsDot("hx", "hy", "hz", t.Pre00, t.Pre01, t.Pre02);
            string dp1 = BuildAbsDot("hx", "hy", "hz", t.Pre10, t.Pre11, t.Pre12);
            string dp2 = BuildAbsDot("hx", "hy", "hz", t.Pre20, t.Pre21, t.Pre22);
            sb.AppendLine($"            float dp0 = {dp0}, dp1 = {dp1}, dp2 = {dp2};");
            sb.AppendLine($"            float swing = {Lit(hardLip)} * sqrt(dp0 * dp0 + dp1 * dp1 + dp2 * dp2);");
            sb.AppendLine("            vec2 raw;");
            sb.AppendLine($"            if ({(forceEnv ? "true" : $"swing >= {Lit(hardAmp)}")}) raw = vec2(-{Lit(hardAmp)}, {Lit(hardAmp)});");
            sb.AppendLine("            else {");
            string ux = BuildLinearExpr("cx", "cy", "cz", t.M00, t.M01, t.M02, t.IsAffineFolded ? fx : null);
            string uy = BuildLinearExpr("cx", "cy", "cz", t.M10, t.M11, t.M12, t.IsAffineFolded ? fy : null);
            string uz = BuildLinearExpr("cx", "cy", "cz", t.M20, t.M21, t.M22, t.IsAffineFolded ? fz : null);
            string seedLit = $"{unchecked((uint)t.Seed)}u";
            string call = t.NoiseType switch
            {
                NoiseType2.Gradient => $"fn2_gradient3({seedLit}, {bpx}, {bpy}, {bpz}, {ux}, {uy}, {uz}, {(t.UseHermite ? "true" : "false")})",
                NoiseType2.Simplex => $"fn2_simplex3({seedLit}, {bpx}, {bpy}, {bpz}, {ux}, {uy}, {uz})",
                NoiseType2.Value => $"fn2_value3({seedLit}, {bpx}, {bpy}, {bpz}, {ux}, {uy}, {uz})",
                _ => $"fn2_cellular3({seedLit}, {bpx}, {bpy}, {bpz}, {ux}, {uy}, {uz})"
            };
            sb.AppendLine($"                float cv = {call};");
            sb.AppendLine($"                raw = vec2(max(-{Lit(hardAmp)}, cv - swing), min({Lit(hardAmp)}, cv + swing));");
            sb.AppendLine("            }");
            sb.AppendLine($"            tot += fn2_shapeInterval(raw, {(uint)t.FractalType}u, {(t.ZeroMeanSub ? "true" : "false")}, {Lit(t.Amplitude)});");
            sb.AppendLine("        }");
        }

        sb.AppendLine("        float pad = 2e-4 + max(abs(tot.x), abs(tot.y)) * 1e-4;");
        sb.AppendLine($"        b{nodeId} = vec2(tot.x - pad, tot.y + pad);");
        sb.AppendLine("    }");
    }

    private static string BuildLinearExpr(string vx, string vy, string vz, float m0, float m1, float m2, string? bias)
    {
        string? acc = bias;
        void Add(string v, float m)
        {
            if (m == 0f) return;
            if (acc is null)
                acc = m == 1f ? v : $"({v} * {Lit(m)})";
            else
                acc = $"fma({v}, {Lit(m)}, {acc})";
        }
        Add(vz, m2);
        Add(vy, m1);
        Add(vx, m0);
        return acc ?? "0.0";
    }

    private static string BuildAbsDot(string hx, string hy, string hz, float p0, float p1, float p2)
    {
        string? acc = null;
        void Add(string h, float p)
        {
            float ap = MathF.Abs(p);
            if (ap == 0f) return;
            string term = ap == 1f ? h : $"({Lit(ap)} * {h})";
            acc = acc is null ? term : $"({acc} + {term})";
        }
        Add(hx, p0);
        Add(hy, p1);
        Add(hz, p2);
        return acc ?? "0.0";
    }

    internal static string Lit(float v)
    {
        string s = v.ToString("R", CultureInfo.InvariantCulture);
        if (!s.Contains('.') && !s.Contains('E') && !s.Contains('e'))
            s += ".0";
        return s;
    }
}
