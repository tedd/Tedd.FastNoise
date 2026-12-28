// Compiles immutable procedural DAGs into straight-line typed delegates and validates buffer boundaries.
// Shared expressions become locals, so independent outputs reuse arithmetic instead of reinterpreting nodes per sample.
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Linq.Expressions;
using System.Numerics;
using System.Runtime.CompilerServices;
using Tedd.FastNoise.Internal;

namespace Tedd.FastNoise.Procedural;

/// <summary>A reusable, immutable procedural program with explicit ordered arithmetic.</summary>
/// <remarks>Execution is thread-safe and sequential generated execution is allocation-free. Compilation generates dynamic CPU code when
/// supported; NativeAOT uses a scalar interpreter with pooled scratch space and reports this through <see cref="UsesDynamicCode"/>.
/// Inputs and outputs use doubles as a lossless wire representation for float, 32-bit integers and Boolean.
/// Nodes retain their declared arithmetic precision. Dynamic branches may evaluate both pure dependency arms.</remarks>
public sealed class CompiledProceduralGraph
{
    private delegate void Executor(ReadOnlySpan<double> inputs, Span<double> outputs);
    private delegate void BatchExecutor(ReadOnlySpan<double> inputs, Span<double> outputs, int groupCount);
    private readonly Executor _execute;
    private readonly BatchExecutor? _executeWideBatch;
    private readonly ProceduralNode[] _nodes;
    private readonly int[] _outputs;
    private readonly ProceduralNoise?[] _noise;

    internal CompiledProceduralGraph(ProceduralNode[] nodes, int[] outputs, int builderNodeCount)
    {
        _nodes = nodes; _outputs = outputs;
        Nodes = Array.AsReadOnly(nodes); Outputs = Array.AsReadOnly(outputs);
        BuilderNodeCount = builderNodeCount;
        InputCount = nodes.Where(n => n.Operation == ProceduralOperation.Input).Select(n => n.InputIndex + 1).DefaultIfEmpty().Max();
        UsesDynamicCode = RuntimeFeature.IsDynamicCodeSupported;
        _noise = nodes.Select(n => n.NoiseRequest is { } request ? new ProceduralNoise(request) : null).ToArray();
        _execute = UsesDynamicCode ? Compile() : EvaluateInterpreted;
        _executeWideBatch = UsesDynamicCode && Vector.IsHardwareAccelerated ? CompileWideBatch() : null;
    }

    /// <summary>Optimized, compacted, topologically ordered instructions shared by all backends.</summary>
    public IReadOnlyList<ProceduralNode> Nodes { get; }
    /// <summary>Node indices written to output slots, in caller-declared order.</summary>
    public IReadOnlyList<int> Outputs { get; }
    /// <summary>Minimum input record width, including gaps in numbered inputs.</summary>
    public int InputCount { get; }
    /// <summary>Output record width.</summary>
    public int OutputCount => _outputs.Length;
    /// <summary>Builder node count before unreachable-node elimination.</summary>
    public int BuilderNodeCount { get; }
    /// <summary>Whether CPU execution uses a generated delegate rather than the AOT interpreter fallback.</summary>
    public bool UsesDynamicCode { get; }
    /// <summary>Whether bulk execution has a full-width generated SIMD path.</summary>
    public bool IsVectorised => _executeWideBatch is not null;

    /// <summary>Evaluates one record; generated CPU code neither allocates nor traverses the DAG.</summary>
    public void Evaluate(ReadOnlySpan<double> inputs, Span<double> outputs)
    {
        if (inputs.Length < InputCount) throw new ArgumentException("Input record is too short.", nameof(inputs));
        if (outputs.Length < OutputCount) throw new ArgumentException("Output record is too short.", nameof(outputs));
        _execute(inputs, outputs);
    }

    /// <summary>Evaluates tightly interleaved records; inputs and outputs must not overlap.</summary>
    /// <remarks>Scalar disables SIMD. Parallel partitions sufficiently large batches across CPU workers;
    /// other backend selections use a single CPU thread with SIMD when available. Explicit GPU recording lives
    /// in Tedd.FastNoise.Gpu, allowing callers to retain generated data on the device.</remarks>
    public void Fill(ReadOnlySpan<double> inputs, Span<double> outputs, int sampleCount, NoiseBackend backend = NoiseBackend.Auto)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(sampleCount);
        if (inputs.Length < checked(sampleCount * InputCount)) throw new ArgumentException("Input buffer is too short.", nameof(inputs));
        if (outputs.Length < checked(sampleCount * OutputCount)) throw new ArgumentException("Output buffer is too short.", nameof(outputs));
        if (inputs.Overlaps(outputs)) throw new ArgumentException("Bulk input and output buffers must not overlap.", nameof(outputs));
        if (backend == NoiseBackend.Parallel && sampleCount >= 2048 && Environment.ProcessorCount > 1)
        {
            FillParallel(inputs, outputs, sampleCount);
            return;
        }
        FillSequential(inputs, outputs, sampleCount, backend != NoiseBackend.Scalar);
    }

    private void FillSequential(ReadOnlySpan<double> inputs, Span<double> outputs, int sampleCount, bool wide)
    {
        int i = 0;
        if (wide && _executeWideBatch is not null)
        {
            int lanes = Vector<float>.Count;
            int groups = sampleCount / lanes;
            if (groups > 0)
            {
                _executeWideBatch(inputs, outputs, groups);
                i = groups * lanes;
            }
        }
        for (; i < sampleCount; i++)
            _execute(inputs.Slice(i * InputCount, InputCount), outputs.Slice(i * OutputCount, OutputCount));
    }

    private unsafe struct ParallelGraphState
    {
        public double* InputOrigin;
        public double* OutputOrigin;
        public int Lanes;
        public int TotalGroups;
        public int SampleCount;
        public int InputCount;
        public int OutputCount;
    }

    private static unsafe void ExecuteGraphGroups(object? target, nint statePtr, int firstGroup, int groupCount)
    {
        CompiledProceduralGraph graph = (CompiledProceduralGraph)target!;
        ref ParallelGraphState s = ref *(ParallelGraphState*)statePtr;
        int lastGroup = firstGroup + groupCount;
        int first = firstGroup * s.Lanes;
        int count = lastGroup == s.TotalGroups ? s.SampleCount - first : groupCount * s.Lanes;
        graph.FillSequential(
            new ReadOnlySpan<double>(s.InputOrigin + first * s.InputCount, count * s.InputCount),
            new Span<double>(s.OutputOrigin + first * s.OutputCount, count * s.OutputCount),
            count,
            wide: true);
    }

    private unsafe void FillParallel(ReadOnlySpan<double> inputs, Span<double> outputs, int sampleCount)
    {
        int lanes = _executeWideBatch is null ? 1 : Vector<float>.Count;
        int groups = sampleCount / lanes;
        if (groups <= 1)
        {
            FillSequential(inputs, outputs, sampleCount, wide: true);
            return;
        }

        long costPerSample = 0;
        for (int i = 0; i < _nodes.Length; i++)
        {
            ProceduralNode n = _nodes[i];
            if (n.NoiseRequest is { } req)
            {
                costPerSample += NoiseWorkPool.EstimateKernelCost(req.NoiseType, req.FractalType == FractalType.None ? 1 : req.Octaves, n.Operation == ProceduralOperation.Noise3D);
            }
        }
        long workUnits = (long)sampleCount * Math.Max(4, costPerSample + (_nodes.Length >> 3));

        // Partition whole SIMD groups so every record uses exactly the same SIMD/scalar path as
        // a sequential fill. Only the final range may contain the original scalar tail.
        fixed (double* inputOrigin = inputs)
        fixed (double* outputOrigin = outputs)
        {
            ParallelGraphState state = new()
            {
                InputOrigin = inputOrigin,
                OutputOrigin = outputOrigin,
                Lanes = lanes,
                TotalGroups = groups,
                SampleCount = sampleCount,
                InputCount = InputCount,
                OutputCount = OutputCount,
            };

            NoiseWorkPool.Execute(groups, workUnits, &ExecuteGraphGroups, this, (nint)(&state));
        }
    }

    private BatchExecutor CompileWideBatch()
    {
        var inputs = Expression.Parameter(typeof(ReadOnlySpan<double>), "inputs");
        var outputs = Expression.Parameter(typeof(Span<double>), "outputs");
        var groupCount = Expression.Parameter(typeof(int), "groupCount");
        var g = Expression.Variable(typeof(int), "g");
        var inBase = Expression.Variable(typeof(int), "inBase");
        var outBase = Expression.Variable(typeof(int), "outBase");
        var locals = _nodes.Select(n => Expression.Variable(ProceduralWideRuntime.ClrType(n.Type), $"v{n.Id}")).ToArray();
        var breakLabel = Expression.Label("end");
        int lanes = Vector<float>.Count;

        List<Expression> iterBody =
        [
            Expression.IfThen(Expression.GreaterThanOrEqual(g, groupCount), Expression.Break(breakLabel)),
        ];

        foreach (var node in _nodes)
        {
            Expression value = node.Operation == ProceduralOperation.Input
                ? ProceduralWideRuntime.ReadAt(inputs, inBase, node.InputIndex, InputCount, node.Type)
                : ProceduralWideRuntime.Emit(node, id => locals[id], id => _nodes[id].Type);
            iterBody.Add(Expression.Assign(locals[node.Id], value));
        }

        for (int i = 0; i < _outputs.Length; i++)
            iterBody.Add(ProceduralRuntime.Call(typeof(ProceduralWideRuntime), nameof(ProceduralWideRuntime.WriteAt),
                outputs, outBase, Expression.Constant(i), Expression.Constant(OutputCount),
                ProceduralWideRuntime.ToOutput(locals[_outputs[i]], _nodes[_outputs[i]].Type)));

        iterBody.Add(Expression.PreIncrementAssign(g));
        if (InputCount > 0) iterBody.Add(Expression.AddAssign(inBase, Expression.Constant(lanes * InputCount)));
        if (OutputCount > 0) iterBody.Add(Expression.AddAssign(outBase, Expression.Constant(lanes * OutputCount)));

        var allLocals = new ParameterExpression[locals.Length + 3];
        allLocals[0] = g;
        allLocals[1] = inBase;
        allLocals[2] = outBase;
        Array.Copy(locals, 0, allLocals, 3, locals.Length);

        var body = Expression.Block(
            allLocals,
            Expression.Assign(g, Expression.Constant(0)),
            Expression.Assign(inBase, Expression.Constant(0)),
            Expression.Assign(outBase, Expression.Constant(0)),
            Expression.Loop(Expression.Block(iterBody), breakLabel));

        return Expression.Lambda<BatchExecutor>(body, inputs, outputs, groupCount).Compile();
    }

    private Executor Compile()
    {
        var inputs = Expression.Parameter(typeof(ReadOnlySpan<double>), "inputs");
        var outputs = Expression.Parameter(typeof(Span<double>), "outputs");
        var locals = _nodes.Select(n => Expression.Variable(ProceduralRuntime.ClrType(n.Type), $"n{n.Id}")).ToArray();
        List<Expression> body = [];
        foreach (var node in _nodes)
        {
            Expression value = node.Operation == ProceduralOperation.Input
                ? ProceduralRuntime.FromBoundary(ProceduralRuntime.Call(typeof(ProceduralRuntime), nameof(ProceduralRuntime.Read), inputs, Expression.Constant(node.InputIndex)), node.Type)
                : ProceduralRuntime.Emit(node, id => locals[id]);
            body.Add(Expression.Assign(locals[node.Id], value));
        }
        for (int i = 0; i < _outputs.Length; i++)
            body.Add(ProceduralRuntime.Call(typeof(ProceduralRuntime), nameof(ProceduralRuntime.Write),
                outputs, Expression.Constant(i), ProceduralRuntime.ToBoundary(locals[_outputs[i]])));
        return Expression.Lambda<Executor>(Expression.Block(locals, body), inputs, outputs).Compile();
    }

    internal void EvaluateInterpreted(ReadOnlySpan<double> inputs, Span<double> outputs)
    {
        double[] scratch = ArrayPool<double>.Shared.Rent(_nodes.Length);
        try
        {
            foreach (var node in _nodes)
            {
                scratch[node.Id] = node.Operation == ProceduralOperation.Input
                    ? ProceduralRuntime.ConvertBoundary(inputs[node.InputIndex], node.Type)
                    : ProceduralRuntime.EvaluateNode(node, node.A < 0 ? 0 : scratch[node.A], node.B < 0 ? 0 : scratch[node.B],
                        node.C < 0 ? 0 : scratch[node.C], node.A < 0 ? node.Type : _nodes[node.A].Type, _noise[node.Id]);
            }
            for (int i = 0; i < _outputs.Length; i++) outputs[i] = scratch[_outputs[i]];
        }
        finally { ArrayPool<double>.Shared.Return(scratch); }
    }
}
