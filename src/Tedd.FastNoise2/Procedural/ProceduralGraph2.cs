using System;
using System.Collections.Generic;
using System.Numerics;

namespace Tedd.FastNoise2.Procedural;

/// <summary>Operations supported by <see cref="ProceduralGraph2"/> for shared CPU SIMD, interval pruning, and GPU GLSL compilation.</summary>
public enum GraphOp2 : byte
{
    /// <summary>Compile-time float32 constant.</summary>
    Constant = 0,
    /// <summary>Runtime input channel (0=X, 1=Y, 2=Z for spatial graphs, or column outputs + elevation for staged graphs).</summary>
    Input = 1,
    /// <summary><c>A + B</c>.</summary>
    Add = 2,
    /// <summary><c>A - B</c>.</summary>
    Subtract = 3,
    /// <summary><c>A * B</c> (recognizes <c>A == B</c> as non-negative square during interval propagation).</summary>
    Multiply = 4,
    /// <summary><c>A / B</c>.</summary>
    Divide = 5,
    /// <summary><c>-A</c>.</summary>
    Negate = 6,
    /// <summary><c>|A|</c>.</summary>
    Abs = 7,
    /// <summary><c>min(A, B)</c>.</summary>
    Min = 8,
    /// <summary><c>max(A, B)</c>.</summary>
    Max = 9,
    /// <summary><c>floor(A)</c>.</summary>
    Floor = 10,
    /// <summary><c>sqrt(max(0, A))</c>.</summary>
    Sqrt = 11,
    /// <summary><c>A &lt; B ? 1 : 0</c>.</summary>
    LessThan = 12,
    /// <summary><c>A &lt;= B ? 1 : 0</c>.</summary>
    LessThanOrEqual = 13,
    /// <summary><c>A &gt; B ? 1 : 0</c>.</summary>
    GreaterThan = 14,
    /// <summary><c>A &gt;= B ? 1 : 0</c>.</summary>
    GreaterThanOrEqual = 15,
    /// <summary><c>(A != 0 &amp;&amp; B != 0) ? 1 : 0</c>.</summary>
    And = 16,
    /// <summary><c>(A != 0 || B != 0) ? 1 : 0</c>.</summary>
    Or = 17,
    /// <summary><c>(A == 0) ? 1 : 0</c>.</summary>
    Not = 18,
    /// <summary><c>A != 0 ? B : C</c>.</summary>
    Select = 19,
    /// <summary>2D noise evaluated on coordinate expressions <c>(A, B)</c>.</summary>
    Noise2D = 20,
    /// <summary>3D noise evaluated on coordinate expressions <c>(A, B, C)</c>.</summary>
    Noise3D = 21,
    /// <summary>Fused multiply-add <c>fma(A, B, C) = A * B + C</c>.</summary>
    MultiplyAdd = 22
}

/// <summary>
/// Compile-time folded affine coordinate transform <c>u = A * [X, Y, Z]^T + T</c> attached to a <see cref="GraphOp2.Noise2D"/>
/// or <see cref="GraphOp2.Noise3D"/> node. Composed in <see cref="double"/> precision directly into each octave's lattice matrix
/// so scaled, rotated, sheared, or offset coordinate chains execute with zero extra runtime arithmetic and full planetary precision.
/// </summary>
public readonly record struct GraphAffineTransform(
    bool Is3D,
    double A00, double A01, double A02, double T0,
    double A10, double A11, double A12, double T1,
    double A20, double A21, double A22, double T2)
{
    /// <summary>Bitmask of spatial axes referenced: bit0=X, bit1=Y, bit2=Z.</summary>
    public byte AxisMask
    {
        get
        {
            byte m = 0;
            if (A00 != 0.0 || A10 != 0.0 || (Is3D && A20 != 0.0)) m |= 1;
            if (A01 != 0.0 || A11 != 0.0 || (Is3D && A21 != 0.0)) m |= 2;
            if (A02 != 0.0 || A12 != 0.0 || (Is3D && A22 != 0.0)) m |= 4;
            return m;
        }
    }

    /// <summary>Highest spatial input channel index (<c>0..2</c>) referenced by this transform, or <c>-1</c> if constant.</summary>
    public int MaxInputIndex
    {
        get
        {
            byte m = AxisMask;
            if ((m & 4) != 0) return 2;
            if ((m & 2) != 0) return 1;
            if ((m & 1) != 0) return 0;
            return -1;
        }
    }

    internal static GraphAffineTransform Create2D(
        double a00, double a01, double a02, double t0,
        double a10, double a11, double a12, double t1) =>
        new(false, Normalize(a00), Normalize(a01), Normalize(a02), Normalize(t0),
            Normalize(a10), Normalize(a11), Normalize(a12), Normalize(t1),
            0.0, 0.0, 0.0, 0.0);

    internal static GraphAffineTransform Create3D(
        double a00, double a01, double a02, double t0,
        double a10, double a11, double a12, double t1,
        double a20, double a21, double a22, double t2) =>
        new(true, Normalize(a00), Normalize(a01), Normalize(a02), Normalize(t0),
            Normalize(a10), Normalize(a11), Normalize(a12), Normalize(t1),
            Normalize(a20), Normalize(a21), Normalize(a22), Normalize(t2));

    private static double Normalize(double v) => v == 0.0 ? 0.0 : v;
}

/// <summary>Immutable snapshot of a noise generator embedded inside a <see cref="CompiledGraph2"/> node.</summary>
public readonly record struct GraphNoiseSpec2(
    int Seed,
    NoiseType2 NoiseType,
    FractalType2 FractalType,
    OctaveRotationMode OctaveRotation,
    float Frequency,
    int ActiveOctaves,
    float Lacunarity,
    float Gain,
    float FractalBounding,
    float LastOctaveFade,
    float ErosionStrength,
    float AmplitudeScale = 1f,
    GraphAffineTransform? AffineTransform = null)
{
    internal static GraphNoiseSpec2 Capture(FastNoiseGenerator2 gen, float step)
    {
        ArgumentNullException.ThrowIfNull(gen);
        var (active, fade) = gen.ResolveLod(step);
        return new GraphNoiseSpec2(
            gen.Seed,
            gen.NoiseType,
            gen.FractalType,
            gen.OctaveRotation,
            gen.Frequency,
            active,
            gen.Lacunarity,
            gen.Gain,
            gen.FractalType == FractalType2.None ? 1f : gen.FractalBounding,
            fade,
            gen.ErosionStrength);
    }
}

/// <summary>One instruction node in a compiled <see cref="CompiledGraph2"/> DAG.</summary>
public sealed class GraphNode2
{
    internal GraphNode2(int id, GraphOp2 op, int a = -1, int b = -1, int c = -1,
        float constant = 0f, int inputIndex = -1, GraphNoiseSpec2? noise = null)
    {
        Id = id;
        Op = op;
        A = a;
        B = b;
        C = c;
        Constant = constant;
        InputIndex = inputIndex;
        Noise = noise;
    }

    /// <summary>Topological node index in <see cref="CompiledGraph2.Nodes"/>.</summary>
    public int Id { get; }
    /// <summary>Operation executed by this node.</summary>
    public GraphOp2 Op { get; }
    /// <summary>First operand node index, or <c>-1</c>.</summary>
    public int A { get; }
    /// <summary>Second operand node index, or <c>-1</c>.</summary>
    public int B { get; }
    /// <summary>Third operand node index, or <c>-1</c>.</summary>
    public int C { get; }
    /// <summary>Literal value when <see cref="Op"/> is <see cref="GraphOp2.Constant"/>.</summary>
    public float Constant { get; }
    /// <summary>Zero-based input channel index when <see cref="Op"/> is <see cref="GraphOp2.Input"/>.</summary>
    public int InputIndex { get; }
    /// <summary>Captured LOD-resolved noise configuration for <see cref="GraphOp2.Noise2D"/> and <see cref="GraphOp2.Noise3D"/>.</summary>
    public GraphNoiseSpec2? Noise { get; }
}

/// <summary>Handle to a node inside a <see cref="ProceduralGraph2"/> builder, with arithmetic operator overloads.</summary>
public readonly struct GraphValue2
{
    internal readonly ProceduralGraph2 Graph;
    internal readonly int NodeId;

    internal GraphValue2(ProceduralGraph2 graph, int nodeId)
    {
        Graph = graph;
        NodeId = nodeId;
    }

    /// <summary><c>a + b</c>.</summary>
    public static GraphValue2 operator +(GraphValue2 a, GraphValue2 b) => a.Graph.Binary(GraphOp2.Add, a, b);
    /// <summary><c>a - b</c>.</summary>
    public static GraphValue2 operator -(GraphValue2 a, GraphValue2 b) => a.Graph.Binary(GraphOp2.Subtract, a, b);
    /// <summary><c>a * b</c>.</summary>
    public static GraphValue2 operator *(GraphValue2 a, GraphValue2 b) => a.Graph.Binary(GraphOp2.Multiply, a, b);
    /// <summary><c>a / b</c>.</summary>
    public static GraphValue2 operator /(GraphValue2 a, GraphValue2 b) => a.Graph.Binary(GraphOp2.Divide, a, b);
    /// <summary><c>-a</c>.</summary>
    public static GraphValue2 operator -(GraphValue2 a) => a.Graph.Unary(GraphOp2.Negate, a);
}

/// <summary>
/// Builds pure-<c>float32</c> procedural terrain and material DAGs with constant folding, common-subexpression elimination,
/// dead-node pruning, automatic spatial <see cref="FloatInterval"/> propagation, CPU SIMD execution, and GPU GLSL compilation.
/// </summary>
public sealed class ProceduralGraph2
{
    private readonly List<GraphNode2> _nodes = new();
    private readonly Dictionary<(GraphOp2 Op, int A, int B, int C, int ConstBits, GraphNoiseSpec2? Noise), int> _cse = new();
    private int _maxInputIndex = -1;

    /// <summary>References runtime input channel <paramref name="index"/> (0=X, 1=Y, 2=Z by convention for 3D spatial graphs).</summary>
    public GraphValue2 Input(int index)
    {
        if (index < 0 || index > 64)
            throw new ArgumentOutOfRangeException(nameof(index));
        if (index > _maxInputIndex)
            _maxInputIndex = index;
        return AddOrReuse(GraphOp2.Input, -1, -1, -1, 0f, index, null);
    }

    /// <summary>Creates a compile-time float32 constant.</summary>
    public GraphValue2 Constant(float value)
    {
        if (!float.IsFinite(value))
            throw new ArgumentOutOfRangeException(nameof(value), "Graph constants must be finite.");
        // Normalize -0.0f to +0.0f for clean CSE.
        if (value == 0f) value = 0f;
        return AddOrReuse(GraphOp2.Constant, -1, -1, -1, value, -1, null);
    }

    /// <summary>Creates an integer material ID constant (represented losslessly as an integer-valued float32 up to 16,777,216).</summary>
    public GraphValue2 Material(uint materialId)
    {
        if (materialId > 65535u)
            throw new ArgumentOutOfRangeException(nameof(materialId), "Material IDs must fit in 16 bits (0..65535).");
        return Constant(materialId);
    }

    /// <summary>Absolute value <c>|a|</c>.</summary>
    public GraphValue2 Abs(GraphValue2 a) => Unary(GraphOp2.Abs, a);
    /// <summary>Floor <c>floor(a)</c>.</summary>
    public GraphValue2 Floor(GraphValue2 a) => Unary(GraphOp2.Floor, a);
    /// <summary>Clamped square root <c>sqrt(max(0, a))</c>.</summary>
    public GraphValue2 Sqrt(GraphValue2 a) => Unary(GraphOp2.Sqrt, a);
    /// <summary>Minimum <c>min(a, b)</c>.</summary>
    public GraphValue2 Min(GraphValue2 a, GraphValue2 b) => Binary(GraphOp2.Min, a, b);
    /// <summary>Maximum <c>max(a, b)</c>.</summary>
    public GraphValue2 Max(GraphValue2 a, GraphValue2 b) => Binary(GraphOp2.Max, a, b);
    /// <summary>Clamps <paramref name="x"/> to <c>[min, max]</c>.</summary>
    public GraphValue2 Clamp(GraphValue2 x, float min, float max) => Min(Constant(max), Max(Constant(min), x));
    /// <summary>Linear interpolation <c>a + t * (b - a)</c> (folds constant weights for octave amplitude folding).</summary>
    public GraphValue2 Lerp(GraphValue2 a, GraphValue2 b, GraphValue2 t)
    {
        ValidateOwner(a); ValidateOwner(b); ValidateOwner(t);
        var tn = _nodes[t.NodeId];
        if (tn.Op == GraphOp2.Constant)
        {
            float c = tn.Constant;
            if (c == 0f) return a;
            if (c == 1f) return b;
            return a * Constant(1f - c) + b * Constant(c);
        }
        return a + t * (b - a);
    }

    /// <summary>Fused multiply-add <c>fma(a, b, c) = a * b + c</c>.</summary>
    public GraphValue2 MultiplyAdd(GraphValue2 a, GraphValue2 b, GraphValue2 c)
    {
        ValidateOwner(a); ValidateOwner(b); ValidateOwner(c);
        var na = _nodes[a.NodeId]; var nb = _nodes[b.NodeId]; var nc = _nodes[c.NodeId];
        if (na.Op == GraphOp2.Constant && nb.Op == GraphOp2.Constant && nc.Op == GraphOp2.Constant)
        {
            float folded = MathF.FusedMultiplyAdd(na.Constant, nb.Constant, nc.Constant);
            if (float.IsFinite(folded)) return Constant(folded);
        }
        int idA = a.NodeId, idB = b.NodeId;
        if (idA > idB) (idA, idB) = (idB, idA);
        return AddOrReuse(GraphOp2.MultiplyAdd, idA, idB, c.NodeId, 0f, -1, null);
    }

    /// <summary>Scales 2D coordinates <c>(x * sx, y * sy)</c> (folded into downstream noise octave matrices at compile time).</summary>
    public (GraphValue2 X, GraphValue2 Y) Scale2D(GraphValue2 x, GraphValue2 y, float sx, float sy) =>
        (x * Constant(sx), y * Constant(sy));

    /// <summary>Translates 2D coordinates <c>(x + tx, y + ty)</c> (folded into downstream noise origin decomposition at compile time).</summary>
    public (GraphValue2 X, GraphValue2 Y) Translate2D(GraphValue2 x, GraphValue2 y, float tx, float ty) =>
        (x + Constant(tx), y + Constant(ty));

    /// <summary>Rotates 2D coordinates counterclockwise by <paramref name="angleRadians"/> (folded into downstream noise octave matrices).</summary>
    public (GraphValue2 X, GraphValue2 Y) Rotate2D(GraphValue2 x, GraphValue2 y, float angleRadians)
    {
        (float s, float c) = MathF.SinCos(angleRadians);
        return Transform2D(x, y, c, -s, 0f, s, c, 0f);
    }

    /// <summary>Applies an arbitrary 2D affine transform <c>(m00*x + m01*y + tx, m10*x + m11*y + ty)</c> (folded into downstream noise matrices).</summary>
    public (GraphValue2 X, GraphValue2 Y) Transform2D(
        GraphValue2 x, GraphValue2 y,
        float m00, float m01, float tx,
        float m10, float m11, float ty) =>
        (x * Constant(m00) + y * Constant(m01) + Constant(tx),
         x * Constant(m10) + y * Constant(m11) + Constant(ty));

    /// <summary>Scales 3D coordinates <c>(x * sx, y * sy, z * sz)</c> (folded into downstream noise octave matrices at compile time).</summary>
    public (GraphValue2 X, GraphValue2 Y, GraphValue2 Z) Scale3D(GraphValue2 x, GraphValue2 y, GraphValue2 z, float sx, float sy, float sz) =>
        (x * Constant(sx), y * Constant(sy), z * Constant(sz));

    /// <summary>Translates 3D coordinates <c>(x + tx, y + ty, z + tz)</c> (folded into downstream noise origin decomposition at compile time).</summary>
    public (GraphValue2 X, GraphValue2 Y, GraphValue2 Z) Translate3D(GraphValue2 x, GraphValue2 y, GraphValue2 z, float tx, float ty, float tz) =>
        (x + Constant(tx), y + Constant(ty), z + Constant(tz));

    /// <summary>Rotates 3D coordinates around the X axis by <paramref name="angleRadians"/> (folded into downstream noise matrices).</summary>
    public (GraphValue2 X, GraphValue2 Y, GraphValue2 Z) RotateX(GraphValue2 x, GraphValue2 y, GraphValue2 z, float angleRadians)
    {
        (float s, float c) = MathF.SinCos(angleRadians);
        return Transform3D(x, y, z, 1f, 0f, 0f, 0f, 0f, c, -s, 0f, 0f, s, c, 0f);
    }

    /// <summary>Rotates 3D coordinates around the Y axis by <paramref name="angleRadians"/> (folded into downstream noise matrices).</summary>
    public (GraphValue2 X, GraphValue2 Y, GraphValue2 Z) RotateY(GraphValue2 x, GraphValue2 y, GraphValue2 z, float angleRadians)
    {
        (float s, float c) = MathF.SinCos(angleRadians);
        return Transform3D(x, y, z, c, 0f, s, 0f, 0f, 1f, 0f, 0f, -s, 0f, c, 0f);
    }

    /// <summary>Rotates 3D coordinates around the Z axis by <paramref name="angleRadians"/> (folded into downstream noise matrices).</summary>
    public (GraphValue2 X, GraphValue2 Y, GraphValue2 Z) RotateZ(GraphValue2 x, GraphValue2 y, GraphValue2 z, float angleRadians)
    {
        (float s, float c) = MathF.SinCos(angleRadians);
        return Transform3D(x, y, z, c, -s, 0f, 0f, s, c, 0f, 0f, 0f, 0f, 1f, 0f);
    }

    /// <summary>
    /// Applies a <see cref="Matrix4x4"/> affine transform matching <see cref="Vector3.Transform(Vector3, Matrix4x4)"/>
    /// (<c>[x, y, z, 1] * matrix</c>, folded into downstream noise octave matrices at compile time).
    /// </summary>
    public (GraphValue2 X, GraphValue2 Y, GraphValue2 Z) Transform3D(GraphValue2 x, GraphValue2 y, GraphValue2 z, in Matrix4x4 matrix) =>
        Transform3D(x, y, z,
            matrix.M11, matrix.M21, matrix.M31, matrix.M41,
            matrix.M12, matrix.M22, matrix.M32, matrix.M42,
            matrix.M13, matrix.M23, matrix.M33, matrix.M43);

    /// <summary>Applies an explicit 3x4 affine matrix <c>A * [x, y, z]^T + t</c> (folded into downstream noise octave matrices).</summary>
    public (GraphValue2 X, GraphValue2 Y, GraphValue2 Z) Transform3D(
        GraphValue2 x, GraphValue2 y, GraphValue2 z,
        float m00, float m01, float m02, float tx,
        float m10, float m11, float m12, float ty,
        float m20, float m21, float m22, float tz) =>
        (x * Constant(m00) + y * Constant(m01) + z * Constant(m02) + Constant(tx),
         x * Constant(m10) + y * Constant(m11) + z * Constant(m12) + Constant(ty),
         x * Constant(m20) + y * Constant(m21) + z * Constant(m22) + Constant(tz));

    /// <summary>Cubic Hermite smoothstep between <paramref name="edge0"/> and <paramref name="edge1"/>.</summary>
    public GraphValue2 SmoothStep(float edge0, float edge1, GraphValue2 x)
    {
        float invSpan = 1f / (edge1 - edge0);
        var t = Clamp((x - Constant(edge0)) * Constant(invSpan), 0f, 1f);
        return t * t * (Constant(3f) - Constant(2f) * t);
    }

    /// <summary><c>a &lt; b</c>.</summary>
    public GraphValue2 LessThan(GraphValue2 a, GraphValue2 b) => Binary(GraphOp2.LessThan, a, b);
    /// <summary><c>a &lt;= b</c>.</summary>
    public GraphValue2 LessThanOrEqual(GraphValue2 a, GraphValue2 b) => Binary(GraphOp2.LessThanOrEqual, a, b);
    /// <summary><c>a &gt; b</c>.</summary>
    public GraphValue2 GreaterThan(GraphValue2 a, GraphValue2 b) => Binary(GraphOp2.GreaterThan, a, b);
    /// <summary><c>a &gt;= b</c>.</summary>
    public GraphValue2 GreaterThanOrEqual(GraphValue2 a, GraphValue2 b) => Binary(GraphOp2.GreaterThanOrEqual, a, b);
    /// <summary>Logical AND.</summary>
    public GraphValue2 And(GraphValue2 a, GraphValue2 b) => Binary(GraphOp2.And, a, b);
    /// <summary>Logical OR.</summary>
    public GraphValue2 Or(GraphValue2 a, GraphValue2 b) => Binary(GraphOp2.Or, a, b);
    /// <summary>Logical NOT.</summary>
    public GraphValue2 Not(GraphValue2 a) => Unary(GraphOp2.Not, a);

    /// <summary>Conditional select <c>condition != 0 ? ifTrue : ifFalse</c> (folds at compile time if condition is constant).</summary>
    public GraphValue2 Select(GraphValue2 condition, GraphValue2 ifTrue, GraphValue2 ifFalse)
    {
        ValidateOwner(condition); ValidateOwner(ifTrue); ValidateOwner(ifFalse);
        var cNode = _nodes[condition.NodeId];
        if (cNode.Op == GraphOp2.Constant)
            return cNode.Constant != 0f ? ifTrue : ifFalse;
        if (ifTrue.NodeId == ifFalse.NodeId)
            return ifTrue;
        return AddOrReuse(GraphOp2.Select, condition.NodeId, ifTrue.NodeId, ifFalse.NodeId, 0f, -1, null);
    }

    /// <summary>Evaluates a 2D noise generator at LOD spacing <paramref name="step"/>.</summary>
    public GraphValue2 Noise2D(FastNoiseGenerator2 generator, GraphValue2 x, GraphValue2 y, float step = 1f)
    {
        ValidateOwner(x); ValidateOwner(y);
        var spec = GraphNoiseSpec2.Capture(generator, step);
        if (spec.LastOctaveFade <= 0f && spec.ActiveOctaves <= 1)
            return Constant(0f);
        return AddOrReuse(GraphOp2.Noise2D, x.NodeId, y.NodeId, -1, 0f, -1, spec);
    }

    /// <summary>Evaluates a 3D noise generator at LOD spacing <paramref name="step"/>.</summary>
    public GraphValue2 Noise3D(FastNoiseGenerator2 generator, GraphValue2 x, GraphValue2 y, GraphValue2 z, float step = 1f)
    {
        ValidateOwner(x); ValidateOwner(y); ValidateOwner(z);
        var spec = GraphNoiseSpec2.Capture(generator, step);
        if (spec.LastOctaveFade <= 0f && spec.ActiveOctaves <= 1)
            return Constant(0f);
        return AddOrReuse(GraphOp2.Noise3D, x.NodeId, y.NodeId, z.NodeId, 0f, -1, spec);
    }

    /// <summary>
    /// Optimizes and compiles the reachable subgraph for the requested outputs into an immutable <see cref="CompiledGraph2"/>
    /// with folded affine coordinate matrices, folded noise amplitudes, fused FMA operations, and specialized CPU SIMD kernels.
    /// </summary>
    public CompiledGraph2 Compile(params ReadOnlySpan<GraphValue2> outputs)
    {
        if (outputs.IsEmpty)
            throw new ArgumentException("At least one graph output is required.", nameof(outputs));
        var rawOutIds = new int[outputs.Length];
        for (int i = 0; i < outputs.Length; i++)
        {
            ValidateOwner(outputs[i]);
            rawOutIds[i] = outputs[i].NodeId;
        }

        var (optNodes, optOuts, inputCount) = GraphOptimizer2.Optimize(_nodes, rawOutIds);
        return new CompiledGraph2(optNodes, optOuts, inputCount);
    }

    internal GraphValue2 Unary(GraphOp2 op, GraphValue2 a)
    {
        ValidateOwner(a);
        var na = _nodes[a.NodeId];
        if (na.Op == GraphOp2.Constant)
        {
            float c = na.Constant;
            float folded = op switch
            {
                GraphOp2.Negate => -c,
                GraphOp2.Abs => MathF.Abs(c),
                GraphOp2.Floor => MathF.Floor(c),
                GraphOp2.Sqrt => MathF.Sqrt(MathF.Max(0f, c)),
                GraphOp2.Not => c == 0f ? 1f : 0f,
                _ => float.NaN
            };
            if (float.IsFinite(folded))
                return Constant(folded);
        }
        return AddOrReuse(op, a.NodeId, -1, -1, 0f, -1, null);
    }

    internal GraphValue2 Binary(GraphOp2 op, GraphValue2 a, GraphValue2 b)
    {
        ValidateOwner(a); ValidateOwner(b);
        var na = _nodes[a.NodeId];
        var nb = _nodes[b.NodeId];
        if (na.Op == GraphOp2.Constant && nb.Op == GraphOp2.Constant)
        {
            float ca = na.Constant, cb = nb.Constant;
            float folded = op switch
            {
                GraphOp2.Add => ca + cb,
                GraphOp2.Subtract => ca - cb,
                GraphOp2.Multiply => ca * cb,
                GraphOp2.Divide => cb != 0f ? ca / cb : float.NaN,
                GraphOp2.Min => MathF.Min(ca, cb),
                GraphOp2.Max => MathF.Max(ca, cb),
                GraphOp2.LessThan => ca < cb ? 1f : 0f,
                GraphOp2.LessThanOrEqual => ca <= cb ? 1f : 0f,
                GraphOp2.GreaterThan => ca > cb ? 1f : 0f,
                GraphOp2.GreaterThanOrEqual => ca >= cb ? 1f : 0f,
                GraphOp2.And => (ca != 0f && cb != 0f) ? 1f : 0f,
                GraphOp2.Or => (ca != 0f || cb != 0f) ? 1f : 0f,
                _ => float.NaN
            };
            if (float.IsFinite(folded))
                return Constant(folded);
        }

        // Canonicalize commutative operand order for CSE (keeping A == B intact for square detection).
        int idA = a.NodeId, idB = b.NodeId;
        if (idA > idB && op is GraphOp2.Add or GraphOp2.Multiply or GraphOp2.Min or GraphOp2.Max or GraphOp2.And or GraphOp2.Or)
            (idA, idB) = (idB, idA);

        return AddOrReuse(op, idA, idB, -1, 0f, -1, null);
    }

    private GraphValue2 AddOrReuse(
        GraphOp2 op, int a, int b, int c, float constant, int inputIdx, GraphNoiseSpec2? noise)
    {
        int constKey = op == GraphOp2.Input ? inputIdx : BitConverter.SingleToInt32Bits(constant);
        var key = (op, a, b, c, constKey, noise);
        if (_cse.TryGetValue(key, out int existing))
            return new GraphValue2(this, existing);

        int id = _nodes.Count;
        _nodes.Add(new GraphNode2(id, op, a, b, c, constant, inputIdx, noise));
        _cse[key] = id;
        return new GraphValue2(this, id);
    }

    private void ValidateOwner(GraphValue2 value)
    {
        if (!ReferenceEquals(value.Graph, this))
            throw new ArgumentException("GraphValue2 belongs to a different ProceduralGraph2 instance.");
    }
}
