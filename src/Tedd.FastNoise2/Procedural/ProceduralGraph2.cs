using System;
using System.Collections.Generic;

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
    Noise3D = 21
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
    float ErosionStrength)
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
    /// <summary>Linear interpolation <c>a + t * (b - a)</c>.</summary>
    public GraphValue2 Lerp(GraphValue2 a, GraphValue2 b, GraphValue2 t) => a + t * (b - a);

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

    /// <summary>Compiles the reachable subgraph for the requested outputs into an immutable <see cref="CompiledGraph2"/>.</summary>
    public CompiledGraph2 Compile(params ReadOnlySpan<GraphValue2> outputs)
    {
        if (outputs.IsEmpty)
            throw new ArgumentException("At least one graph output is required.", nameof(outputs));
        foreach (var o in outputs)
            ValidateOwner(o);

        // Estimate subtree evaluation cost so commutative And/Or visit cheap guard conditions before expensive 3D noise branches.
        var cost = new int[_nodes.Count];
        for (int i = 0; i < _nodes.Count; i++)
        {
            var n = _nodes[i];
            int self = n.Op switch
            {
                GraphOp2.Noise3D => 100 * Math.Max(1, n.Noise!.Value.ActiveOctaves),
                GraphOp2.Noise2D => 40 * Math.Max(1, n.Noise!.Value.ActiveOctaves),
                _ => 1
            };
            cost[i] = self
                + (n.A >= 0 ? cost[n.A] : 0)
                + (n.B >= 0 ? cost[n.B] : 0)
                + (n.C >= 0 ? cost[n.C] : 0);
        }

        // Mark reachable nodes via DFS and emit compact topological order.
        var remap = new int[_nodes.Count];
        Array.Fill(remap, -1);
        var compiled = new List<GraphNode2>(_nodes.Count);

        int Visit(int oldId)
        {
            if (remap[oldId] >= 0)
                return remap[oldId];
            var n = _nodes[oldId];
            int aOrig = n.A, bOrig = n.B;
            if (n.Op is GraphOp2.And or GraphOp2.Or && aOrig >= 0 && bOrig >= 0 && cost[aOrig] > cost[bOrig])
                (aOrig, bOrig) = (bOrig, aOrig);
            int na = aOrig >= 0 ? Visit(aOrig) : -1;
            int nb = bOrig >= 0 ? Visit(bOrig) : -1;
            int nc = n.C >= 0 ? Visit(n.C) : -1;
            int newId = compiled.Count;
            compiled.Add(new GraphNode2(newId, n.Op, na, nb, nc, n.Constant, n.InputIndex, n.Noise));
            remap[oldId] = newId;
            return newId;
        }

        var outIds = new int[outputs.Length];
        for (int i = 0; i < outputs.Length; i++)
            outIds[i] = Visit(outputs[i].NodeId);

        int maxIn = -1;
        foreach (var n in compiled)
            if (n.Op == GraphOp2.Input && n.InputIndex > maxIn)
                maxIn = n.InputIndex;

        return new CompiledGraph2(compiled.ToArray(), outIds, maxIn + 1);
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
