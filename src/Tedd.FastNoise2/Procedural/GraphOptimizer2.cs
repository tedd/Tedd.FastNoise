using System;
using System.Collections.Generic;

namespace Tedd.FastNoise2.Procedural;

/// <summary>
/// Compile-time optimizer for <see cref="ProceduralGraph2"/>:
/// folds algebraic identities, constant/linear chains, affine coordinate transforms into noise octave matrices,
/// scalar layer weights into noise octave amplitudes, and <c>a * b + c</c> into hardware <see cref="GraphOp2.MultiplyAdd"/>.
/// </summary>
internal static class GraphOptimizer2
{
    private readonly record struct OptNode(
        GraphOp2 Op,
        int A,
        int B,
        int C,
        float Constant,
        int InputIndex,
        GraphNoiseSpec2? Noise);

    private readonly record struct AffineExpr(bool IsAffine, double Cx, double Cy, double Cz, double T)
    {
        public static AffineExpr NonAffine => default;
        public static AffineExpr FromConst(double v) => new(true, 0.0, 0.0, 0.0, v);
        public static AffineExpr FromInput(int idx) => idx switch
        {
            0 => new(true, 1.0, 0.0, 0.0, 0.0),
            1 => new(true, 0.0, 1.0, 0.0, 0.0),
            2 => new(true, 0.0, 0.0, 1.0, 0.0),
            _ => NonAffine
        };

        public bool IsConstant => IsAffine && Cx == 0.0 && Cy == 0.0 && Cz == 0.0;
        public static AffineExpr operator +(AffineExpr a, AffineExpr b) => new(true, a.Cx + b.Cx, a.Cy + b.Cy, a.Cz + b.Cz, a.T + b.T);
        public static AffineExpr operator -(AffineExpr a, AffineExpr b) => new(true, a.Cx - b.Cx, a.Cy - b.Cy, a.Cz - b.Cz, a.T - b.T);
        public static AffineExpr operator -(AffineExpr a) => new(true, -a.Cx, -a.Cy, -a.Cz, -a.T);
        public static AffineExpr operator *(AffineExpr a, double s) => new(true, a.Cx * s, a.Cy * s, a.Cz * s, a.T * s);
    }

    private sealed class DagBuilder
    {
        private readonly List<OptNode> _nodes = new();
        private readonly Dictionary<(GraphOp2 Op, int A, int B, int C, int Key, GraphNoiseSpec2? Noise), int> _cse = new();

        public int Count => _nodes.Count;
        public OptNode this[int id] => _nodes[id];

        public int Const(float value)
        {
            if (value == 0f) value = 0f;
            return AddRaw(new OptNode(GraphOp2.Constant, -1, -1, -1, value, -1, null));
        }

        public int Input(int index) =>
            AddRaw(new OptNode(GraphOp2.Input, -1, -1, -1, 0f, index, null));

        public int Noise(GraphOp2 op, int a, int b, int c, in GraphNoiseSpec2 spec)
        {
            if (spec.AmplitudeScale == 0f || (spec.LastOctaveFade <= 0f && spec.ActiveOctaves <= 1))
                return Const(0f);
            return AddRaw(new OptNode(op, a, b, c, 0f, -1, spec));
        }

        public bool IsConst(int id, out float value)
        {
            var n = _nodes[id];
            if (n.Op == GraphOp2.Constant)
            {
                value = n.Constant;
                return true;
            }
            value = 0f;
            return false;
        }

        private bool IsMulByConst(int id, out int inner, out float c)
        {
            var n = _nodes[id];
            if (n.Op == GraphOp2.Multiply)
            {
                if (IsConst(n.B, out c)) { inner = n.A; return true; }
                if (IsConst(n.A, out c)) { inner = n.B; return true; }
            }
            inner = -1; c = 0f;
            return false;
        }

        private bool IsAddConst(int id, out int inner, out float c)
        {
            var n = _nodes[id];
            if (n.Op == GraphOp2.Add)
            {
                if (IsConst(n.B, out c)) { inner = n.A; return true; }
                if (IsConst(n.A, out c)) { inner = n.B; return true; }
            }
            inner = -1; c = 0f;
            return false;
        }

        public int Emit(GraphOp2 op, int a, int b = -1, int c = -1, float constant = 0f, int inputIndex = -1, GraphNoiseSpec2? noise = null)
        {
            switch (op)
            {
                case GraphOp2.Constant: return Const(constant);
                case GraphOp2.Input: return Input(inputIndex);
                case GraphOp2.Noise2D:
                case GraphOp2.Noise3D:
                    return Noise(op, a, b, c, noise!.Value);
                case GraphOp2.Negate: return Negate(a);
                case GraphOp2.Add: return Add(a, b);
                case GraphOp2.Subtract: return Subtract(a, b);
                case GraphOp2.Multiply: return Multiply(a, b);
                case GraphOp2.Divide: return Divide(a, b);
                case GraphOp2.MultiplyAdd: return MultiplyAdd(a, b, c);
                case GraphOp2.Abs: return Abs(a);
                case GraphOp2.Min: return MinMax(GraphOp2.Min, a, b);
                case GraphOp2.Max: return MinMax(GraphOp2.Max, a, b);
                case GraphOp2.Select: return Select(a, b, c);
                case GraphOp2.Floor:
                    if (IsConst(a, out float cf)) return Const(MathF.Floor(cf));
                    return AddRaw(new OptNode(op, a, -1, -1, 0f, -1, null));
                case GraphOp2.Sqrt:
                    if (IsConst(a, out float cs)) return Const(MathF.Sqrt(MathF.Max(0f, cs)));
                    return AddRaw(new OptNode(op, a, -1, -1, 0f, -1, null));
                case GraphOp2.Not:
                    if (IsConst(a, out float cn)) return Const(cn == 0f ? 1f : 0f);
                    return AddRaw(new OptNode(op, a, -1, -1, 0f, -1, null));
                case GraphOp2.LessThan:
                case GraphOp2.LessThanOrEqual:
                case GraphOp2.GreaterThan:
                case GraphOp2.GreaterThanOrEqual:
                case GraphOp2.And:
                case GraphOp2.Or:
                    return EmitLogicOrCompare(op, a, b);
                default:
                    return AddRaw(new OptNode(op, a, b, c, constant, inputIndex, noise));
            }
        }

        private int Negate(int a)
        {
            if (IsConst(a, out float ca)) return Const(-ca);
            var na = _nodes[a];
            if (na.Op == GraphOp2.Negate) return na.A;
            if (IsMulByConst(a, out int inner, out float k) && float.IsFinite(-k))
                return Multiply(inner, Const(-k));
            return AddRaw(new OptNode(GraphOp2.Negate, a, -1, -1, 0f, -1, null));
        }

        private int Abs(int a)
        {
            if (IsConst(a, out float ca)) return Const(MathF.Abs(ca));
            var na = _nodes[a];
            if (na.Op == GraphOp2.Negate) return Abs(na.A);
            if (na.Op == GraphOp2.Abs) return a;
            return AddRaw(new OptNode(GraphOp2.Abs, a, -1, -1, 0f, -1, null));
        }

        private int MinMax(GraphOp2 op, int a, int b)
        {
            if (a == b) return a;
            if (IsConst(a, out float ca) && IsConst(b, out float cb))
                return Const(op == GraphOp2.Min ? MathF.Min(ca, cb) : MathF.Max(ca, cb));
            if (a > b) (a, b) = (b, a);
            return AddRaw(new OptNode(op, a, b, -1, 0f, -1, null));
        }

        private int Add(int a, int b)
        {
            if (IsConst(a, out float ca) && IsConst(b, out float cb) && float.IsFinite(ca + cb))
                return Const(ca + cb);
            if (IsConst(b, out float cb0) && cb0 == 0f) return a;
            if (IsConst(a, out float ca0) && ca0 == 0f) return b;
            if (a == b) return Multiply(a, Const(2f));

            // Canonicalize constant to right operand:
            if (IsConst(a, out _)) (a, b) = (b, a);

            // (x + c1) + c2 -> x + (c1 + c2)
            if (IsConst(b, out float c2) && IsAddConst(a, out int ax, out float c1) && float.IsFinite(c1 + c2))
                return Add(ax, Const(c1 + c2));

            // a + (-b) -> a - b; (-a) + b -> b - a
            if (_nodes[b].Op == GraphOp2.Negate) return Subtract(a, _nodes[b].A);
            if (_nodes[a].Op == GraphOp2.Negate) return Subtract(b, _nodes[a].A);

            // Combine like linear terms: x*c1 + x*c2 -> x*(c1+c2), x*c1 + x -> x*(c1+1)
            if (IsMulByConst(a, out int ma, out float ka))
            {
                if (IsMulByConst(b, out int mb, out float kb) && ma == mb && float.IsFinite(ka + kb))
                    return Multiply(ma, Const(ka + kb));
                if (ma == b && float.IsFinite(ka + 1f))
                    return Multiply(ma, Const(ka + 1f));
            }
            if (IsMulByConst(b, out int mb2, out float kb2) && mb2 == a && float.IsFinite(kb2 + 1f))
                return Multiply(mb2, Const(kb2 + 1f));

            // (x + c1) + (y + c2) -> (x + y) + (c1 + c2)
            if (IsAddConst(a, out int x1, out float k1) && IsAddConst(b, out int y1, out float k2) && float.IsFinite(k1 + k2))
                return Add(Add(x1, y1), Const(k1 + k2));

            if (a > b) (a, b) = (b, a);
            return AddRaw(new OptNode(GraphOp2.Add, a, b, -1, 0f, -1, null));
        }

        private int Subtract(int a, int b)
        {
            if (a == b) return Const(0f);
            if (IsConst(a, out float ca) && IsConst(b, out float cb) && float.IsFinite(ca - cb))
                return Const(ca - cb);
            if (IsConst(b, out float cb0))
            {
                if (cb0 == 0f) return a;
                // Canonicalize a - c -> a + (-c) so chained offsets and FMA fold uniformly.
                return Add(a, Const(-cb0));
            }
            if (IsConst(a, out float ca0) && ca0 == 0f) return Negate(b);
            if (_nodes[b].Op == GraphOp2.Negate) return Add(a, _nodes[b].A);

            // Combine like linear terms:
            if (IsMulByConst(a, out int ma, out float ka))
            {
                if (IsMulByConst(b, out int mb, out float kb) && ma == mb && float.IsFinite(ka - kb))
                    return Multiply(ma, Const(ka - kb));
                if (ma == b && float.IsFinite(ka - 1f))
                    return Multiply(ma, Const(ka - 1f));
            }
            if (IsMulByConst(b, out int mb2, out float kb2) && mb2 == a && float.IsFinite(1f - kb2))
                return Multiply(mb2, Const(1f - kb2));

            return AddRaw(new OptNode(GraphOp2.Subtract, a, b, -1, 0f, -1, null));
        }

        private int Multiply(int a, int b)
        {
            if (IsConst(a, out float ca) && IsConst(b, out float cb) && float.IsFinite(ca * cb))
                return Const(ca * cb);
            if (IsConst(a, out _)) (a, b) = (b, a);

            if (IsConst(b, out float k))
            {
                if (k == 0f) return Const(0f);
                if (k == 1f) return a;
                if (k == -1f) return Negate(a);

                // (-x) * k -> x * (-k)
                if (_nodes[a].Op == GraphOp2.Negate && float.IsFinite(-k))
                    return Multiply(_nodes[a].A, Const(-k));

                // (x * c1) * c2 -> x * (c1 * c2)
                if (IsMulByConst(a, out int inner, out float c1) && float.IsFinite(c1 * k))
                    return Multiply(inner, Const(c1 * k));

                // (x + c1) * c2 -> x * c2 + (c1 * c2) — collapses stacked linear Amplitude/Offset/Lerp chains!
                if (IsAddConst(a, out int addInner, out float off) && float.IsFinite(off * k))
                    return Add(Multiply(addInner, Const(k)), Const(off * k));

                // ((x * c1) + (y * c2)) * k -> x * (c1*k) + y * (c2*k) (strictly reduces multiply count!)
                if (_nodes[a].Op is GraphOp2.Add or GraphOp2.Subtract
                    && CanAbsorbMultiply(_nodes[a].A) && CanAbsorbMultiply(_nodes[a].B))
                {
                    int lhs = Multiply(_nodes[a].A, Const(k));
                    int rhs = Multiply(_nodes[a].B, Const(k));
                    return _nodes[a].Op == GraphOp2.Add ? Add(lhs, rhs) : Subtract(lhs, rhs);
                }
            }

            if (_nodes[a].Op == GraphOp2.Negate && _nodes[b].Op == GraphOp2.Negate)
                return Multiply(_nodes[a].A, _nodes[b].A);

            if (a > b) (a, b) = (b, a);
            return AddRaw(new OptNode(GraphOp2.Multiply, a, b, -1, 0f, -1, null));
        }

        private bool CanAbsorbMultiply(int id)
        {
            var n = _nodes[id];
            return n.Op == GraphOp2.Constant
                || n.Op == GraphOp2.Negate
                || IsMulByConst(id, out _, out _);
        }

        private int Divide(int a, int b)
        {
            if (IsConst(a, out float ca) && IsConst(b, out float cb) && cb != 0f && float.IsFinite(ca / cb))
                return Const(ca / cb);
            if (IsConst(b, out float k) && k != 0f)
            {
                if (k == 1f) return a;
                if (k == -1f) return Negate(a);
                float inv = 1f / k;
                if (float.IsNormal(inv))
                    return Multiply(a, Const(inv));
            }
            return AddRaw(new OptNode(GraphOp2.Divide, a, b, -1, 0f, -1, null));
        }

        private int MultiplyAdd(int a, int b, int c)
        {
            if (IsConst(a, out float ca) && IsConst(b, out float cb) && IsConst(c, out float cc))
            {
                float f = MathF.FusedMultiplyAdd(ca, cb, cc);
                if (float.IsFinite(f)) return Const(f);
            }
            if ((IsConst(a, out float a0) && a0 == 0f) || (IsConst(b, out float b0) && b0 == 0f))
                return c;
            if (IsConst(c, out float c0) && c0 == 0f)
                return Multiply(a, b);
            if (IsConst(a, out float a1) && a1 == 1f)
                return Add(b, c);
            if (IsConst(b, out float b1) && b1 == 1f)
                return Add(a, c);
            if (IsConst(a, out float am1) && am1 == -1f)
                return Subtract(c, b);
            if (IsConst(b, out float bm1) && bm1 == -1f)
                return Subtract(c, a);
            if (IsConst(a, out float ca2) && IsConst(b, out float cb2) && float.IsFinite(ca2 * cb2))
                return Add(c, Const(ca2 * cb2));

            if (a > b) (a, b) = (b, a);
            return AddRaw(new OptNode(GraphOp2.MultiplyAdd, a, b, c, 0f, -1, null));
        }

        private int Select(int cond, int ifTrue, int ifFalse)
        {
            if (ifTrue == ifFalse) return ifTrue;
            if (IsConst(cond, out float cc)) return cc != 0f ? ifTrue : ifFalse;
            if (_nodes[cond].Op == GraphOp2.Not) return Select(_nodes[cond].A, ifFalse, ifTrue);
            return AddRaw(new OptNode(GraphOp2.Select, cond, ifTrue, ifFalse, 0f, -1, null));
        }

        private int EmitLogicOrCompare(GraphOp2 op, int a, int b)
        {
            if (IsConst(a, out float ca) && IsConst(b, out float cb))
            {
                float r = op switch
                {
                    GraphOp2.LessThan => ca < cb ? 1f : 0f,
                    GraphOp2.LessThanOrEqual => ca <= cb ? 1f : 0f,
                    GraphOp2.GreaterThan => ca > cb ? 1f : 0f,
                    GraphOp2.GreaterThanOrEqual => ca >= cb ? 1f : 0f,
                    GraphOp2.And => (ca != 0f && cb != 0f) ? 1f : 0f,
                    GraphOp2.Or => (ca != 0f || cb != 0f) ? 1f : 0f,
                    _ => float.NaN
                };
                if (float.IsFinite(r)) return Const(r);
            }

            if (op == GraphOp2.And)
            {
                if ((IsConst(a, out float a0) && a0 == 0f) || (IsConst(b, out float b0) && b0 == 0f))
                    return Const(0f);
                if (a > b) (a, b) = (b, a);
            }
            else if (op == GraphOp2.Or)
            {
                if ((IsConst(a, out float a1) && a1 != 0f) || (IsConst(b, out float b1) && b1 != 0f))
                    return Const(1f);
                if (a > b) (a, b) = (b, a);
            }

            return AddRaw(new OptNode(op, a, b, -1, 0f, -1, null));
        }

        private int AddRaw(in OptNode node)
        {
            int key = node.Op == GraphOp2.Input ? node.InputIndex : BitConverter.SingleToInt32Bits(node.Constant);
            var cseKey = (node.Op, node.A, node.B, node.C, key, node.Noise);
            if (_cse.TryGetValue(cseKey, out int existing))
                return existing;
            int id = _nodes.Count;
            _nodes.Add(node);
            _cse[cseKey] = id;
            return id;
        }
    }

    public static (GraphNode2[] Nodes, int[] Outputs, int InputCount) Optimize(
        IReadOnlyList<GraphNode2> rawNodes,
        ReadOnlySpan<int> rawOutputs)
    {
        // Step 0: Initial algebraic simplification & canonicalization.
        var cur = new OptNode[rawNodes.Count];
        for (int i = 0; i < rawNodes.Count; i++)
        {
            var n = rawNodes[i];
            cur[i] = new OptNode(n.Op, n.A, n.B, n.C, n.Constant, n.InputIndex, n.Noise);
        }
        int[] outs = rawOutputs.ToArray();

        (cur, outs) = SimplifyPass(cur, outs);

        // Step 1: Fold affine coordinate expressions A*(x,y,z)+t directly into Noise2D/Noise3D specs.
        (cur, outs) = FoldAffineNoiseCoordinatesPass(cur, outs);

        // Step 2: Fold constant layer weights / negations into Noise2D/Noise3D octave amplitudes, then re-simplify.
        (cur, outs) = FoldNoiseAmplitudesPass(cur, outs);
        (cur, outs) = SimplifyPass(cur, outs);

        // Step 2b: Short-circuit comparisons on sums of squares (a*a + b*b < c -> (a*a < c) && (a*a + b*b < c))
        // so expensive second noise terms (e.g. caveB) are skipped whenever a*a already decides the predicate.
        (cur, outs) = ShortCircuitSumOfSquaresPass(cur, outs);

        // Step 3: Fuse a*b + c and a - b*k into single-instruction MultiplyAdd (FMA).
        (cur, outs) = FuseMultiplyAddPass(cur, outs);

        // Step 4: Final compact topological emit with guard-cost ordering.
        return FinalizeTopological(cur, outs);
    }

    private static (OptNode[] Nodes, int[] Outputs) SimplifyPass(OptNode[] src, int[] srcOuts)
    {
        var b = new DagBuilder();
        var map = new int[src.Length];
        Array.Fill(map, -1);

        int Visit(int id)
        {
            if (map[id] >= 0) return map[id];
            var n = src[id];
            int na = n.A >= 0 ? Visit(n.A) : -1;
            int nb = n.B >= 0 ? Visit(n.B) : -1;
            int nc = n.C >= 0 ? Visit(n.C) : -1;
            int res = b.Emit(n.Op, na, nb, nc, n.Constant, n.InputIndex, n.Noise);
            map[id] = res;
            return res;
        }

        int[] newOuts = new int[srcOuts.Length];
        for (int i = 0; i < srcOuts.Length; i++)
            newOuts[i] = Visit(srcOuts[i]);

        return Extract(b, newOuts);
    }

    private static (OptNode[] Nodes, int[] Outputs) FoldAffineNoiseCoordinatesPass(OptNode[] src, int[] srcOuts)
    {
        // Analyze every node in topological order for exact affine representation cX*X + cY*Y + cZ*Z + T.
        var affine = new AffineExpr[src.Length];
        var computed = new bool[src.Length];

        AffineExpr Analyze(int id)
        {
            if (computed[id]) return affine[id];
            computed[id] = true;
            var n = src[id];
            AffineExpr res = n.Op switch
            {
                GraphOp2.Constant => AffineExpr.FromConst(n.Constant),
                GraphOp2.Input => AffineExpr.FromInput(n.InputIndex),
                GraphOp2.Negate => Analyze(n.A) is { IsAffine: true } a ? -a : AffineExpr.NonAffine,
                GraphOp2.Add => (Analyze(n.A), Analyze(n.B)) is ({ IsAffine: true } a, { IsAffine: true } b) ? a + b : AffineExpr.NonAffine,
                GraphOp2.Subtract => (Analyze(n.A), Analyze(n.B)) is ({ IsAffine: true } a, { IsAffine: true } b) ? a - b : AffineExpr.NonAffine,
                GraphOp2.Multiply => AnalyzeMul(Analyze(n.A), Analyze(n.B)),
                GraphOp2.Divide => AnalyzeDiv(Analyze(n.A), Analyze(n.B)),
                GraphOp2.MultiplyAdd => AnalyzeFma(Analyze(n.A), Analyze(n.B), Analyze(n.C)),
                _ => AffineExpr.NonAffine
            };
            affine[id] = res;
            return res;
        }

        static AffineExpr AnalyzeMul(AffineExpr a, AffineExpr b)
        {
            if (!a.IsAffine || !b.IsAffine) return AffineExpr.NonAffine;
            if (a.IsConstant) return b * a.T;
            if (b.IsConstant) return a * b.T;
            return AffineExpr.NonAffine;
        }

        static AffineExpr AnalyzeDiv(AffineExpr a, AffineExpr b)
        {
            if (!a.IsAffine || !b.IsConstant || b.T == 0.0) return AffineExpr.NonAffine;
            return a * (1.0 / b.T);
        }

        static AffineExpr AnalyzeFma(AffineExpr a, AffineExpr b, AffineExpr c)
        {
            if (!c.IsAffine) return AffineExpr.NonAffine;
            var p = AnalyzeMul(a, b);
            return p.IsAffine ? p + c : AffineExpr.NonAffine;
        }

        var b = new DagBuilder();
        var map = new int[src.Length];
        Array.Fill(map, -1);

        int Visit(int id)
        {
            if (map[id] >= 0) return map[id];
            var n = src[id];
            if (n.Op == GraphOp2.Noise2D && n.Noise is { } spec2 && spec2.AffineTransform is null && n.A >= 0 && n.B >= 0)
            {
                var ax = Analyze(n.A);
                var ay = Analyze(n.B);
                if (ax.IsAffine && ay.IsAffine)
                {
                    var tf = GraphAffineTransform.Create2D(
                        ax.Cx, ax.Cy, ax.Cz, ax.T,
                        ay.Cx, ay.Cy, ay.Cz, ay.T);
                    var foldedSpec = spec2 with { AffineTransform = tf };
                    return map[id] = b.Noise(GraphOp2.Noise2D, -1, -1, -1, in foldedSpec);
                }
            }
            else if (n.Op == GraphOp2.Noise3D && n.Noise is { } spec3 && spec3.AffineTransform is null && n.A >= 0 && n.B >= 0 && n.C >= 0)
            {
                var ax = Analyze(n.A);
                var ay = Analyze(n.B);
                var az = Analyze(n.C);
                if (ax.IsAffine && ay.IsAffine && az.IsAffine)
                {
                    var tf = GraphAffineTransform.Create3D(
                        ax.Cx, ax.Cy, ax.Cz, ax.T,
                        ay.Cx, ay.Cy, ay.Cz, ay.T,
                        az.Cx, az.Cy, az.Cz, az.T);
                    var foldedSpec = spec3 with { AffineTransform = tf };
                    return map[id] = b.Noise(GraphOp2.Noise3D, -1, -1, -1, in foldedSpec);
                }
            }

            int na = n.A >= 0 ? Visit(n.A) : -1;
            int nb = n.B >= 0 ? Visit(n.B) : -1;
            int nc = n.C >= 0 ? Visit(n.C) : -1;
            return map[id] = b.Emit(n.Op, na, nb, nc, n.Constant, n.InputIndex, n.Noise);
        }

        int[] newOuts = new int[srcOuts.Length];
        for (int i = 0; i < srcOuts.Length; i++)
            newOuts[i] = Visit(srcOuts[i]);

        return Extract(b, newOuts);
    }

    private static (OptNode[] Nodes, int[] Outputs) FoldNoiseAmplitudesPass(OptNode[] src, int[] srcOuts)
    {
        int[] refs = CountReachableUses(src, srcOuts);

        var b = new DagBuilder();
        var map = new int[src.Length];
        Array.Fill(map, -1);

        int Visit(int id)
        {
            if (map[id] >= 0) return map[id];
            var n = src[id];

            if (n.Op == GraphOp2.Multiply)
            {
                int noiseId = -1;
                float weight = 0f;
                if (src[n.A].Op is GraphOp2.Noise2D or GraphOp2.Noise3D && src[n.B].Op == GraphOp2.Constant)
                {
                    noiseId = n.A;
                    weight = src[n.B].Constant;
                }
                else if (src[n.B].Op is GraphOp2.Noise2D or GraphOp2.Noise3D && src[n.A].Op == GraphOp2.Constant)
                {
                    noiseId = n.B;
                    weight = src[n.A].Constant;
                }

                if (noiseId >= 0 && refs[noiseId] == 1 && float.IsFinite(weight))
                {
                    var nn = src[noiseId];
                    float newScale = nn.Noise!.Value.AmplitudeScale * weight;
                    if (float.IsFinite(newScale))
                    {
                        int nna = nn.A >= 0 ? Visit(nn.A) : -1;
                        int nnb = nn.B >= 0 ? Visit(nn.B) : -1;
                        int nnc = nn.C >= 0 ? Visit(nn.C) : -1;
                        var spec = nn.Noise.Value with { AmplitudeScale = newScale };
                        return map[id] = b.Noise(nn.Op, nna, nnb, nnc, in spec);
                    }
                }
            }
            else if (n.Op == GraphOp2.Negate && src[n.A].Op is GraphOp2.Noise2D or GraphOp2.Noise3D && refs[n.A] == 1)
            {
                var nn = src[n.A];
                int nna = nn.A >= 0 ? Visit(nn.A) : -1;
                int nnb = nn.B >= 0 ? Visit(nn.B) : -1;
                int nnc = nn.C >= 0 ? Visit(nn.C) : -1;
                var spec = nn.Noise!.Value with { AmplitudeScale = -nn.Noise.Value.AmplitudeScale };
                return map[id] = b.Noise(nn.Op, nna, nnb, nnc, in spec);
            }

            int na = n.A >= 0 ? Visit(n.A) : -1;
            int nb = n.B >= 0 ? Visit(n.B) : -1;
            int nc = n.C >= 0 ? Visit(n.C) : -1;
            return map[id] = b.Emit(n.Op, na, nb, nc, n.Constant, n.InputIndex, n.Noise);
        }

        int[] newOuts = new int[srcOuts.Length];
        for (int i = 0; i < srcOuts.Length; i++)
            newOuts[i] = Visit(srcOuts[i]);

        return Extract(b, newOuts);
    }

    private static (OptNode[] Nodes, int[] Outputs) ShortCircuitSumOfSquaresPass(OptNode[] src, int[] srcOuts)
    {
        int len = src.Length;
        int[] refs = CountReachableUses(src, srcOuts);

        // Track provably finite subtrees (noise + constants + bounded ops) and noise cost so we only
        // insert short-circuit guards when b*b >= 0 is guaranteed finite and skipping b saves real noise work.
        var isFinite = new bool[len];
        var noiseCost = new int[len];
        for (int i = 0; i < len; i++)
        {
            var n = src[i];
            int cA = n.A >= 0 ? noiseCost[n.A] : 0;
            int cB = n.B >= 0 ? noiseCost[n.B] : 0;
            int cC = n.C >= 0 ? noiseCost[n.C] : 0;
            noiseCost[i] = n.Op switch
            {
                GraphOp2.Noise3D => 100 * Math.Max(1, n.Noise!.Value.ActiveOctaves) + cA + cB + cC,
                GraphOp2.Noise2D => 40 * Math.Max(1, n.Noise!.Value.ActiveOctaves) + cA + cB + cC,
                _ => cA + cB + cC
            };

            isFinite[i] = n.Op switch
            {
                GraphOp2.Constant => float.IsFinite(n.Constant),
                GraphOp2.Noise2D or GraphOp2.Noise3D => true,
                GraphOp2.Negate or GraphOp2.Abs or GraphOp2.Floor or GraphOp2.Sqrt or GraphOp2.Not => isFinite[n.A],
                GraphOp2.Min or GraphOp2.Max or GraphOp2.LessThan or GraphOp2.LessThanOrEqual
                    or GraphOp2.GreaterThan or GraphOp2.GreaterThanOrEqual or GraphOp2.And or GraphOp2.Or =>
                    isFinite[n.A] && isFinite[n.B],
                GraphOp2.Select => isFinite[n.B] && isFinite[n.C],
                _ => false
            };
        }

        static bool IsSquare(OptNode[] nodes, int id, out int baseId)
        {
            var n = nodes[id];
            if (n.Op == GraphOp2.Multiply && n.A == n.B && n.A >= 0)
            {
                baseId = n.A;
                return true;
            }
            baseId = -1;
            return false;
        }

        var b = new DagBuilder();
        var map = new int[len];
        Array.Fill(map, -1);

        int Visit(int id)
        {
            if (map[id] >= 0) return map[id];
            var n = src[id];

            if (n.Op is GraphOp2.LessThan or GraphOp2.LessThanOrEqual or GraphOp2.GreaterThan or GraphOp2.GreaterThanOrEqual)
            {
                // Match either (a*a + b*b) <op> thresh or thresh <op> (a*a + b*b).
                bool sumOnLeft = false;
                int sumId = -1, threshId = -1;
                if (src[n.A].Op == GraphOp2.Add && refs[n.A] == 1 && IsSquare(src, src[n.A].A, out int la) && IsSquare(src, src[n.A].B, out int lb))
                {
                    sumOnLeft = true;
                    sumId = n.A;
                    threshId = n.B;
                }
                else if (src[n.B].Op == GraphOp2.Add && refs[n.B] == 1 && IsSquare(src, src[n.B].A, out la) && IsSquare(src, src[n.B].B, out lb))
                {
                    sumOnLeft = false;
                    sumId = n.B;
                    threshId = n.A;
                }
                else
                {
                    la = lb = -1;
                }

                if (sumId >= 0 && la != lb)
                {
                    // Pick the guarded first term (firstBase) and the skippable second term (skipBase).
                    // We can skip skipBase iff skipBase is provably finite (so skipBase^2 >= 0) and has noise work.
                    bool canSkipB = isFinite[lb] && noiseCost[lb] > 0;
                    bool canSkipA = isFinite[la] && noiseCost[la] > 0;

                    int firstBase = -1, skipBase = -1;
                    if (canSkipB && (!canSkipA || noiseCost[la] <= noiseCost[lb]))
                    {
                        firstBase = la;
                        skipBase = lb;
                    }
                    else if (canSkipA)
                    {
                        firstBase = lb;
                        skipBase = la;
                    }

                    if (firstBase >= 0)
                    {
                        int vFirst = Visit(firstBase);
                        int vSkip = Visit(skipBase);
                        int vThresh = Visit(threshId);

                        int aa = b.Emit(GraphOp2.Multiply, vFirst, vFirst);
                        int bb = b.Emit(GraphOp2.Multiply, vSkip, vSkip);
                        int sum = b.Emit(GraphOp2.Add, aa, bb);

                        // sum < c  or sum <= c (equivalently c > sum or c >= sum): And(aa < c, sum < c)
                        // sum > c  or sum >= c (equivalently c < sum or c <= sum): Or(aa > c, sum > c)
                        bool isUpperBound = sumOnLeft
                            ? (n.Op is GraphOp2.LessThan or GraphOp2.LessThanOrEqual)
                            : (n.Op is GraphOp2.GreaterThan or GraphOp2.GreaterThanOrEqual);

                        int guardCmp = sumOnLeft
                            ? b.Emit(n.Op, aa, vThresh)
                            : b.Emit(n.Op, vThresh, aa);
                        int fullCmp = sumOnLeft
                            ? b.Emit(n.Op, sum, vThresh)
                            : b.Emit(n.Op, vThresh, sum);

                        return map[id] = b.Emit(isUpperBound ? GraphOp2.And : GraphOp2.Or, guardCmp, fullCmp);
                    }
                }
            }

            int na = n.A >= 0 ? Visit(n.A) : -1;
            int nb = n.B >= 0 ? Visit(n.B) : -1;
            int nc = n.C >= 0 ? Visit(n.C) : -1;
            return map[id] = b.Emit(n.Op, na, nb, nc, n.Constant, n.InputIndex, n.Noise);
        }

        int[] newOuts = new int[srcOuts.Length];
        for (int i = 0; i < srcOuts.Length; i++)
            newOuts[i] = Visit(srcOuts[i]);

        return Extract(b, newOuts);
    }

    private static (OptNode[] Nodes, int[] Outputs) FuseMultiplyAddPass(OptNode[] src, int[] srcOuts)
    {
        int[] refs = CountReachableUses(src, srcOuts);

        var b = new DagBuilder();
        var map = new int[src.Length];
        Array.Fill(map, -1);

        int Visit(int id)
        {
            if (map[id] >= 0) return map[id];
            var n = src[id];

            if (n.Op == GraphOp2.Add)
            {
                if (src[n.A].Op == GraphOp2.Multiply && refs[n.A] == 1)
                {
                    var m = src[n.A];
                    return map[id] = b.Emit(GraphOp2.MultiplyAdd, Visit(m.A), Visit(m.B), Visit(n.B));
                }
                if (src[n.B].Op == GraphOp2.Multiply && refs[n.B] == 1)
                {
                    var m = src[n.B];
                    return map[id] = b.Emit(GraphOp2.MultiplyAdd, Visit(m.A), Visit(m.B), Visit(n.A));
                }
            }
            else if (n.Op == GraphOp2.Subtract && src[n.B].Op == GraphOp2.Multiply && refs[n.B] == 1)
            {
                var m = src[n.B];
                if (src[m.B].Op == GraphOp2.Constant)
                    return map[id] = b.Emit(GraphOp2.MultiplyAdd, Visit(m.A), b.Const(-src[m.B].Constant), Visit(n.A));
                if (src[m.A].Op == GraphOp2.Constant)
                    return map[id] = b.Emit(GraphOp2.MultiplyAdd, Visit(m.B), b.Const(-src[m.A].Constant), Visit(n.A));
            }

            int na = n.A >= 0 ? Visit(n.A) : -1;
            int nb = n.B >= 0 ? Visit(n.B) : -1;
            int nc = n.C >= 0 ? Visit(n.C) : -1;
            return map[id] = b.Emit(n.Op, na, nb, nc, n.Constant, n.InputIndex, n.Noise);
        }

        int[] newOuts = new int[srcOuts.Length];
        for (int i = 0; i < srcOuts.Length; i++)
            newOuts[i] = Visit(srcOuts[i]);

        return Extract(b, newOuts);
    }

    private static int[] CountReachableUses(OptNode[] src, int[] srcOuts)
    {
        var visited = new bool[src.Length];
        var refs = new int[src.Length];

        void Mark(int id)
        {
            refs[id]++;
            if (visited[id]) return;
            visited[id] = true;
            var n = src[id];
            if (n.A >= 0) Mark(n.A);
            if (n.B >= 0) Mark(n.B);
            if (n.C >= 0) Mark(n.C);
        }

        for (int i = 0; i < srcOuts.Length; i++)
            Mark(srcOuts[i]);
        return refs;
    }

    private static (OptNode[] Nodes, int[] Outputs) Extract(DagBuilder b, int[] outs)
    {
        var arr = new OptNode[b.Count];
        for (int i = 0; i < b.Count; i++)
            arr[i] = b[i];
        return (arr, outs);
    }

    private static (GraphNode2[] Nodes, int[] Outputs, int InputCount) FinalizeTopological(OptNode[] src, int[] srcOuts)
    {
        var cost = new int[src.Length];
        for (int i = 0; i < src.Length; i++)
        {
            var n = src[i];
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

        var remap = new int[src.Length];
        Array.Fill(remap, -1);
        var compiled = new List<GraphNode2>(src.Length);

        int Visit(int oldId)
        {
            if (remap[oldId] >= 0)
                return remap[oldId];
            var n = src[oldId];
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

        var outIds = new int[srcOuts.Length];
        for (int i = 0; i < srcOuts.Length; i++)
            outIds[i] = Visit(srcOuts[i]);

        int maxIn = -1;
        foreach (var n in compiled)
        {
            if (n.Op == GraphOp2.Input && n.InputIndex > maxIn)
                maxIn = n.InputIndex;
            else if (n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D && n.Noise is { AffineTransform: { } tf })
            {
                int m = tf.MaxInputIndex;
                if (m > maxIn) maxIn = m;
            }
        }

        return (compiled.ToArray(), outIds, maxIn + 1);
    }
}
