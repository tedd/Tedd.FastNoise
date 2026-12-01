// Purpose: reproduce Forcecraft's Earth terrain generation as repeatable DotNetLab scenarios.
// Responsibilities: generate unseen chunk stacks per operation, hash every emitted block, compare with retained baseline hashes.
// Design intent: the same source builds against the baseline and the candidate checkout; the hash table is the independent oracle.
using System.Diagnostics;
using System.IO.Hashing;
using System.Runtime.InteropServices;
using Tedd.DotNetLab.Contracts;
using Tedd.DotNetLab.Harness;
using Tedd.Forcecraft.Common.Fluids;
using Tedd.Forcecraft.Common.Models;
using Tedd.Forcecraft.Common.Models.Lod;
using Tedd.Forcecraft.Common.Models.Theme;
using Tedd.Forcecraft.RegionServer.Modules.WorldGenerator.Earth.Alpha2.Generators;
using Tedd.Forcecraft.Server.Common.Config;
using Tedd.Forcecraft.WorldGeneration;

string hashFile = Path.Combine(AppContext.BaseDirectory, "expected-hashes.txt");
if (args.Length > 0 && args[0] == "--emit")
{
    // --emit <file> <ops>: write per-operation hashes of every scenario from this build.
    int ops = int.Parse(args[2]);
    using var w = new StreamWriter(args[1]);
    foreach (var s in Scenarios(null))
    {
        s.Prepare(null); s.Reset(null); s.ExecuteBatch(ops);
        w.WriteLine($"{s.Describe().Id} {string.Join(',', s.Hashes.Take(ops).Select(h => h.ToString("x16")))}");
    }
    return;
}
if (args.Length > 0 && args[0] == "--time")
{
    // --time <scenario> <ops> <rounds>: plain wall-clock probe for quick iteration; not evidence.
    var s = Scenarios(hashFile).First(x => x.Describe().Id == args[1]);
    int ops = int.Parse(args[2]), rounds = int.Parse(args[3]);
    s.Prepare(null);
    for (int r = 0; r < rounds; r++)
    {
        s.Reset(null);
        long t = Stopwatch.GetTimestamp(); s.ExecuteBatch(ops);
        double ms = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
        var v = s.Validate();
        Console.WriteLine($"{args[1]} round {r}: {ms / ops:F3} ms/op valid={v}");
    }
    return;
}
if (args.Length > 0 && args[0] == "--spin")
{
    // --spin <scenario> <seconds>: sustained workload for standalone EventPipe capture.
    var s = Scenarios(hashFile).First(x => x.Describe().Id == args[1]);
    s.Prepare(null);
    Console.WriteLine($"PID={Environment.ProcessId}");
    var until = Stopwatch.GetTimestamp() + (long)(double.Parse(args[2]) * Stopwatch.Frequency);
    while (Stopwatch.GetTimestamp() < until) { s.Reset(null); s.ExecuteBatch(64); }
    return;
}

var registry = new ScenarioRegistry();
foreach (var s in Scenarios(hashFile)) registry.Register(s);
bool owned = args[0] == "--harness";
var host = new HarnessHost(registry, args[owned ? 1 : 0], new InlineDispatcher(), null);
if (owned) await host.RunOwnedAsync();
else { Console.WriteLine($"PID={Environment.ProcessId}"); await host.ListenAsync(CancellationToken.None); }

static EarthScenario[] Scenarios(string hashFile) =>
[
    new EarthScenario("earth-native", 0, hashFile),
    new EarthScenario("earth-lod2", 2, hashFile),
    new EarthScenario("earth-lod5", 5, hashFile),
];

/// <summary>One operation generates every node of four unseen vertical stacks through the surface and underground bands.</summary>
sealed class EarthScenario(string id, int level, string hashFile) : ISynchronousScenario
{
    private const int Seed = 1337;
    private const int StacksPerOperation = 4;
    private EarthFiller _filler;
    private SurfaceFrame _frame;
    private readonly ushort[] _buffer = new ushort[LodChunkAggregator.VoxelCount];
    private ulong[] _expected = [];
    public readonly List<ulong> Hashes = [];
    private int _next;

    public ScenarioDescriptor Describe() => new(id, "4", $"earth-seed{Seed}-posy-level{level}-default-config-no-expeditions-side{SurfaceColumn.Side}",
        ResetLevel.LogicalState, ThreadAffinity.Any, false, "four generated vertical node stacks",
        new[] { "baseline", "candidate", "entry-a", "entry-b" }, Array.Empty<string>(), new Dictionary<string, int>());

    public void Prepare(ScenarioContext context)
    {
        if (hashFile != null && File.Exists(hashFile))
            foreach (var line in File.ReadLines(hashFile))
            {
                var parts = line.Split(' ');
                if (parts[0] == id) _expected = parts[1].Split(',').Select(h => Convert.ToUInt64(h, 16)).ToArray();
            }
    }

    public void Reset(ResetContext context)
    {
        // A fresh generator discards the column cache so every batch performs identical work.
        var named = new Dictionary<string, BlockThemeDefinition>();
        var typed = new Dictionary<ushort, BlockThemeDefinition>();
        BlockThemeDefinition Resolve(string name)
        {
            if (named.TryGetValue(name, out var definition)) return definition;
            var variant = new BlockStateVariantData { BlockType = new BlockType((ushort)named.Count), Name = name, Model = "cube", Weight = 1 };
            definition = new BlockThemeDefinition(new BlockStates { Name = name, Variants = new() }, variant, null);
            named.Add(name, definition); typed.Add(variant.BlockType.Type, definition);
            return definition;
        }
        Resolve("air");
        // Expedition structures need the shipped theme's block models; the synthetic palette omits them.
        var config = new RegionServerConfig();
        config.Terrain.Expeditions.Enabled = false;
        _filler = new EarthFiller();
        _filler.Init(new WorldGenerationContext(config, Resolve, t => typed[t.Type], FluidCatalog.Default), Seed);
        _filler.Start();
        _frame = _filler.Planet.Frame(CubeFace.PosY);
        // A generator compiles its surface-slope graph on first use and then lives for the whole server
        // session. Trigger the scalar and the bulk kernels once here, so a short batch measures steady
        // generation rather than start-up. Both builds receive the identical warm-up.
        var lazy = typeof(EarthFiller).GetField("_surfaceSlope", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(_filler);
        var graph = (Tedd.FastNoise.Procedural.CompiledProceduralGraph)lazy.GetType().GetProperty("Value")!.GetValue(lazy);
        var inputs = new double[64 * 3]; var outputs = new double[64];
        for (int i = 0; i < 64; i++) { inputs[i * 3] = i * 17; inputs[i * 3 + 1] = _frame.SeaLevelRadiusBlocks; inputs[i * 3 + 2] = i * 31; }
        graph.Evaluate(inputs.AsSpan(0, 3), outputs);
        graph.Fill(inputs, outputs, 64);
        Hashes.Clear(); _next = 0;
    }

    public long ExecuteBatch(int operationCount)
    {
        int size = 1 << level, side = SurfaceColumn.Side * size;
        int radius = _frame.SeaLevelRadiusBlocks;
        // Cover 416 blocks below the datum (deepest caves and veins) through 192 above it (mountains).
        int low = FloorDiv(radius - 416, side), high = FloorDiv(radius + 192, side);
        for (int op = 0; op < operationCount; op++)
        {
            var hash = new XxHash64();
            // Several stacks per operation, so a single-operation batch still spans varied terrain.
            for (int stack = 0; stack < StacksPerOperation; stack++, _next++)
            {
                // A deterministic walk over distinct columns; the stride keeps successive stacks apart.
                int cu = (_next % 64 * 7 - 200) * size, cv = (_next / 64 * 5 + 37) * size;
                for (int cy = low; cy <= high; cy++)
                {
                    var node = new LodNode(level, new ChunkId(cu, cy * size, cv));
                    if (!_filler.TrySampleLodNode(node, _buffer)) throw new InvalidOperationException("Node was not sampled.");
                    hash.Append(MemoryMarshal.AsBytes(_buffer.AsSpan()));
                }
            }
            Hashes.Add(hash.GetCurrentHashAsUInt64());
        }
        return operationCount;
    }

    public ValidationResult Validate()
    {
        int checkedCount = Math.Min(Hashes.Count, _expected.Length);
        if (checkedCount == 0) return new(false, "No retained baseline hash covers this run.");
        for (int i = 0; i < checkedCount; i++)
            if (Hashes[i] != _expected[i]) return new(false, $"Operation {i} emitted blocks that differ from the retained baseline.");
        return new(true, $"{checkedCount} operations match the retained baseline block hashes.");
    }

    public void Cleanup() { _filler = null; }
    private static int FloorDiv(int a, int b) => (int)Math.Floor((double)a / b);
}
