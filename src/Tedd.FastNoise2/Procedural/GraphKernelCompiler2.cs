using System;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Tedd.FastNoise2.Internal;

namespace Tedd.FastNoise2.Procedural;

/// <summary>
/// Startup-compiled AVX2+FMA native IL kernel generator for <see cref="CompiledGraph2"/>.
/// Emits straight-line <see cref="Vector256{T}"/> machine code with unrolled, constant-baked octave math,
/// hoisted row-invariant expressions, YMM register locals, <c>vfmadd</c> fusion, and <c>vmovmskps</c> branch skips.
/// </summary>
internal static unsafe class GraphKernelCompiler2
{
    public delegate void Avx2GridRowKernel(
        OctaveOrigin* origins,
        float originXf,
        float originYf,
        float originZf,
        float lxStart,
        float step,
        float ly,
        float lz,
        float** extraInPtrs,
        float** planarOutPtrs,
        float* interleavedOut,
        int vectorCount);

    public delegate void Avx2PointsKernel(
        OctaveOrigin* origins,
        float originXf,
        float originYf,
        float originZf,
        float** planarInPtrs,
        float* interleavedIn,
        float** planarOutPtrs,
        float* interleavedOut,
        int vectorCount);

    public delegate void Avx2PlanarPointsKernel(
        OctaveOrigin* origins,
        float originXf,
        float originYf,
        float originZf,
        float** planarInPtrs,
        float* singleOut,
        int vectorCount);

    public delegate void Avx2Brick64Kernel(
        GraphOctaveTemplate* templates,
        OctaveOrigin* origins,
        float originXf,
        float originYf,
        float originZf,
        float bx0,
        float by0,
        float bz0,
        float vStep,
        float** extraCol16Ptrs,
        float* out64);

    public delegate void Avx2IntervalBrick64Kernel(
        GraphOctaveTemplate* templates,
        OctaveOrigin* origins,
        float originXf,
        float originYf,
        float originZf,
        float bx0,
        float by0,
        float bz0,
        float childStep,
        float extent,
        float** extraColMin16Ptrs,
        float** extraColMax16Ptrs,
        float* outLo64,
        float* outHi64);

    [StructLayout(LayoutKind.Explicit, Size = 256)]
    private struct Brick64Buf
    {
        [FieldOffset(0)] public float E0;
    }

    // Cached static reflection handles (all statically known types — 100% trim-safe):
    private static readonly Type VecF = typeof(Vector256<float>);
    private static readonly Type VecI = typeof(Vector256<int>);
    private static readonly MethodInfo VecFZero = typeof(Vector256<float>).GetProperty(nameof(Vector256<float>.Zero))!.GetMethod!;
    private static readonly MethodInfo VecCreateF = typeof(Vector256).GetMethod(nameof(Vector256.Create), [typeof(float)])!;
    private static readonly MethodInfo VecCreateI = typeof(Vector256).GetMethod(nameof(Vector256.Create), [typeof(int)])!;

    private static readonly MethodInfo AvxAdd = typeof(Avx).GetMethod(nameof(Avx.Add), [VecF, VecF])!;
    private static readonly MethodInfo AvxSub = typeof(Avx).GetMethod(nameof(Avx.Subtract), [VecF, VecF])!;
    private static readonly MethodInfo AvxMul = typeof(Avx).GetMethod(nameof(Avx.Multiply), [VecF, VecF])!;
    private static readonly MethodInfo AvxDiv = typeof(Avx).GetMethod(nameof(Avx.Divide), [VecF, VecF])!;
    private static readonly MethodInfo AvxXor = typeof(Avx).GetMethod(nameof(Avx.Xor), [VecF, VecF])!;
    private static readonly MethodInfo AvxAnd = typeof(Avx).GetMethod(nameof(Avx.And), [VecF, VecF])!;
    private static readonly MethodInfo AvxOr = typeof(Avx).GetMethod(nameof(Avx.Or), [VecF, VecF])!;
    private static readonly MethodInfo AvxAndNot = typeof(Avx).GetMethod(nameof(Avx.AndNot), [VecF, VecF])!;
    private static readonly MethodInfo AvxMin = typeof(Avx).GetMethod(nameof(Avx.Min), [VecF, VecF])!;
    private static readonly MethodInfo AvxMax = typeof(Avx).GetMethod(nameof(Avx.Max), [VecF, VecF])!;
    private static readonly MethodInfo AvxFloor = typeof(Avx).GetMethod(nameof(Avx.Floor), [VecF])!;
    private static readonly MethodInfo AvxSqrt = typeof(Avx).GetMethod(nameof(Avx.Sqrt), [VecF])!;
    private static readonly MethodInfo AvxCmpLt = typeof(Avx).GetMethod(nameof(Avx.CompareLessThan), [VecF, VecF])!;
    private static readonly MethodInfo AvxCmpLe = typeof(Avx).GetMethod(nameof(Avx.CompareLessThanOrEqual), [VecF, VecF])!;
    private static readonly MethodInfo AvxCmpGt = typeof(Avx).GetMethod(nameof(Avx.CompareGreaterThan), [VecF, VecF])!;
    private static readonly MethodInfo AvxCmpGe = typeof(Avx).GetMethod(nameof(Avx.CompareGreaterThanOrEqual), [VecF, VecF])!;
    private static readonly MethodInfo AvxCmpEq = typeof(Avx).GetMethod(nameof(Avx.CompareEqual), [VecF, VecF])!;
    private static readonly MethodInfo AvxCmpNe = typeof(Avx).GetMethod(nameof(Avx.CompareNotEqual), [VecF, VecF])!;
    private static readonly MethodInfo AvxBlendVar = typeof(Avx).GetMethod(nameof(Avx.BlendVariable), [VecF, VecF, VecF])!;
    private static readonly MethodInfo AvxMoveMask = typeof(Avx).GetMethod(nameof(Avx.MoveMask), [VecF])!;
    private static readonly MethodInfo AvxLoad = typeof(Avx).GetMethod(nameof(Avx.LoadVector256), [typeof(float*)])!;
    private static readonly MethodInfo AvxStore = typeof(Avx).GetMethod(nameof(Avx.Store), [typeof(float*), VecF])!;

    private static readonly MethodInfo FmaMulAdd = typeof(Fma).GetMethod(nameof(Fma.MultiplyAdd), [VecF, VecF, VecF])!;
    private static readonly MethodInfo FmaMulAddNeg = typeof(Fma).GetMethod(nameof(Fma.MultiplyAddNegated), [VecF, VecF, VecF])!;
    private static readonly MethodInfo MathFma = typeof(MathF).GetMethod(nameof(MathF.FusedMultiplyAdd), [typeof(float), typeof(float), typeof(float)])!;

    private static readonly MethodInfo KernelRamp = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.Ramp), [typeof(float), typeof(float)])!;
    private static readonly MethodInfo SampleGrad2 = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.SampleGradient2), [VecI, VecI, VecI, VecF, VecF, typeof(bool)])!;
    private static readonly MethodInfo SampleSimp2 = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.SampleSimplex2), [VecI, VecI, VecI, VecF, VecF])!;
    private static readonly MethodInfo SampleVal2 = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.SampleValue2), [VecI, VecI, VecI, VecF, VecF])!;
    private static readonly MethodInfo SampleCell2 = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.SampleCellular2), [VecI, VecI, VecI, VecF, VecF])!;
    private static readonly MethodInfo SampleGrad3 = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.SampleGradient3), [VecI, VecI, VecI, VecI, VecF, VecF, VecF, typeof(bool)])!;
    private static readonly MethodInfo SampleSimp3 = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.SampleSimplex3), [VecI, VecI, VecI, VecI, VecF, VecF, VecF])!;
    private static readonly MethodInfo SampleVal3 = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.SampleValue3), [VecI, VecI, VecI, VecI, VecF, VecF, VecF])!;
    private static readonly MethodInfo SampleCell3 = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.SampleCellular3), [VecI, VecI, VecI, VecI, VecF, VecF, VecF])!;
    private static readonly MethodInfo Brick64ZVecHelper = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.Brick64ZVec), [typeof(float), typeof(float)])!;
    private static readonly MethodInfo Brick64YLoVecHelper = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.Brick64YLoVec), [typeof(float), typeof(float)])!;
    private static readonly MethodInfo Brick64YHiVecHelper = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.Brick64YHiVec), [typeof(float), typeof(float)])!;
    private static readonly MethodInfo LoadBroadcast128Helper = typeof(Avx2Kernels2).GetMethod(nameof(Avx2Kernels2.LoadBroadcast128), [typeof(float*)])!;
    private static readonly MethodInfo EvalSimplex3NodeBrick64Helper = typeof(Avx2Kernels2).GetMethod(
        nameof(Avx2Kernels2.EvalSimplex3NodeBrick64),
        [typeof(GraphOctaveTemplate*), typeof(OctaveOrigin*), typeof(int), typeof(float), typeof(float), typeof(float), typeof(float), typeof(float*)])!;
    private static readonly MethodInfo EvalIntervalGrad3Affine8Helper = typeof(Avx2Kernels2).GetMethod(
        nameof(Avx2Kernels2.EvalIntervalGrad3Affine8),
        [typeof(GraphOctaveTemplate*), typeof(OctaveOrigin*), typeof(int), VecF, VecF, VecF, typeof(float), VecF.MakeByRefType(), VecF.MakeByRefType()])!;
    private static readonly MethodInfo EvalIntervalSimplex3Affine8Helper = typeof(Avx2Kernels2).GetMethod(
        nameof(Avx2Kernels2.EvalIntervalSimplex3Affine8),
        [typeof(GraphOctaveTemplate*), typeof(OctaveOrigin*), typeof(int), VecF, VecF, VecF, typeof(float), VecF.MakeByRefType(), VecF.MakeByRefType()])!;
    private static readonly MethodInfo EvalIntervalNoise3DAffine8Helper = typeof(Avx2Kernels2).GetMethod(
        nameof(Avx2Kernels2.EvalIntervalNoise3DAffine8),
        [typeof(GraphOctaveTemplate*), typeof(OctaveOrigin*), typeof(int), VecF, VecF, VecF, typeof(float), VecF.MakeByRefType(), VecF.MakeByRefType()])!;
    private static readonly MethodInfo EvalIntervalNoise2DAffine8Helper = typeof(Avx2Kernels2).GetMethod(
        nameof(Avx2Kernels2.EvalIntervalNoise2DAffine8),
        [typeof(GraphOctaveTemplate*), typeof(OctaveOrigin*), typeof(int), VecF, VecF, VecF, typeof(float), VecF.MakeByRefType(), VecF.MakeByRefType()])!;
    private static readonly MethodInfo IntervalMultiplyHelper = typeof(Avx2Kernels2).GetMethod(
        nameof(Avx2Kernels2.IntervalMultiplyAvx2),
        [VecF, VecF, VecF, VecF, VecF.MakeByRefType(), VecF.MakeByRefType()])!;
    private static readonly MethodInfo IntervalDivideHelper = typeof(Avx2Kernels2).GetMethod(
        nameof(Avx2Kernels2.IntervalDivideAvx2),
        [VecF, VecF, VecF, VecF, VecF.MakeByRefType(), VecF.MakeByRefType()])!;
    private static readonly int TemplateSize = sizeof(GraphOctaveTemplate);

    private static readonly MethodInfo LoadInterleavedHelper = typeof(GraphKernelCompiler2).GetMethod(nameof(LoadInterleaved8), BindingFlags.Static | BindingFlags.NonPublic)!;
    private static readonly MethodInfo StoreInterleaved2Helper = typeof(GraphKernelCompiler2).GetMethod(nameof(StoreInterleaved2), BindingFlags.Static | BindingFlags.NonPublic)!;
    private static readonly MethodInfo StoreInterleaved4Helper = typeof(GraphKernelCompiler2).GetMethod(nameof(StoreInterleaved4), BindingFlags.Static | BindingFlags.NonPublic)!;
    private static readonly MethodInfo StoreInterleavedChannelHelper = typeof(GraphKernelCompiler2).GetMethod(nameof(StoreInterleavedChannel), BindingFlags.Static | BindingFlags.NonPublic)!;

    private static readonly int OriginSize = sizeof(OctaveOrigin);
    private static readonly int OffBasePx = (int)System.Runtime.InteropServices.Marshal.OffsetOf<OctaveOrigin>(nameof(OctaveOrigin.BasePx));
    private static readonly int OffBasePy = (int)System.Runtime.InteropServices.Marshal.OffsetOf<OctaveOrigin>(nameof(OctaveOrigin.BasePy));
    private static readonly int OffBasePz = (int)System.Runtime.InteropServices.Marshal.OffsetOf<OctaveOrigin>(nameof(OctaveOrigin.BasePz));
    private static readonly int OffFracX = (int)System.Runtime.InteropServices.Marshal.OffsetOf<OctaveOrigin>(nameof(OctaveOrigin.FracX));
    private static readonly int OffFracY = (int)System.Runtime.InteropServices.Marshal.OffsetOf<OctaveOrigin>(nameof(OctaveOrigin.FracY));
    private static readonly int OffFracZ = (int)System.Runtime.InteropServices.Marshal.OffsetOf<OctaveOrigin>(nameof(OctaveOrigin.FracZ));

    public static bool CanCompile(CompiledGraph2 graph)
    {
        if (!Avx2Kernels2.IsSupported || !RuntimeFeature.IsDynamicCodeSupported)
            return false;

        // Erosion requires derivative-tracking per-octave fallback; fall back to flat SIMD path if present or graph is huge.
        var flat = graph.FlatInstructions;
        if (flat.Length == 0 || flat.Length > 256 || graph.OctaveTemplates.Length > 128)
            return false;
        for (int i = 0; i < flat.Length; i++)
        {
            if (flat[i].Op == GraphOp2.Noise3D && flat[i].ErosionStrength > 0f)
                return false;
        }
        return true;
    }

    private static bool CanCompileIntervalBrick64(CompiledGraph2 graph)
    {
        if (graph.OutputCount != 1 || graph.InputCount > 11)
            return false;
        var flat = graph.FlatInstructions;
        for (int i = 0; i < flat.Length; i++)
        {
            if (flat[i].Op is GraphOp2.Noise2D or GraphOp2.Noise3D && !flat[i].IsAffineFolded)
                return false;
        }
        return true;
    }

    [UnconditionalSuppressMessage("AOT", "IL3050", Justification = "Guarded by RuntimeFeature.IsDynamicCodeSupported in CanCompile; NativeAOT uses AOT-safe SIMD fallback.")]
    public static (Avx2GridRowKernel GridRow, Avx2PointsKernel Points, Avx2PlanarPointsKernel? PlanarPoints, Avx2Brick64Kernel? Brick64, Avx2IntervalBrick64Kernel? IntervalBrick64) CompileAll(CompiledGraph2 graph)
    {
        bool singleOut = graph.OutputCount == 1;
        return (
            CompileGridRow(graph),
            CompilePoints(graph),
            singleOut ? CompilePlanarPoints(graph) : null,
            (singleOut && graph.InputCount <= 11) ? CompileBrick64(graph) : null,
            CanCompileIntervalBrick64(graph) ? CompileIntervalBrick64(graph) : null);
    }

    private static LocalBuilder?[] AllocateNodeLocals(
        ILGenerator il,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat,
        System.Collections.Generic.IReadOnlyList<int> outputs,
        bool[] hoisted)
    {
        int nLen = flat.Length;
        var lastUse = new int[nLen];
        Array.Fill(lastUse, -1);

        for (int j = 0; j < nLen; j++)
        {
            ref readonly var n = ref flat[j];
            if (n.Op == GraphOp2.Constant) continue;
            if (n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D && n.IsAffineFolded) continue;
            if (n.A >= 0) lastUse[n.A] = j;
            if (n.B >= 0) lastUse[n.B] = j;
            if (n.C >= 0) lastUse[n.C] = j;
        }
        for (int o = 0; o < outputs.Count; o++)
            lastUse[outputs[o]] = nLen;

        var locs = new LocalBuilder?[nLen];
        var freeSlots = new System.Collections.Generic.Stack<LocalBuilder>(16);

        for (int i = 0; i < nLen; i++)
        {
            ref readonly var n = ref flat[i];
            if (n.Op == GraphOp2.Constant)
                continue;

            if (hoisted[i])
            {
                locs[i] = il.DeclareLocal(VecF);
                continue;
            }

            locs[i] = freeSlots.Count > 0 ? freeSlots.Pop() : il.DeclareLocal(VecF);

            if (!(n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D && n.IsAffineFolded))
            {
                int a = n.A, b = n.B, c = n.C;
                if (a >= 0 && lastUse[a] == i && !hoisted[a] && flat[a].Op != GraphOp2.Constant)
                    freeSlots.Push(locs[a]!);
                if (b >= 0 && b != a && lastUse[b] == i && !hoisted[b] && flat[b].Op != GraphOp2.Constant)
                    freeSlots.Push(locs[b]!);
                if (c >= 0 && c != a && c != b && lastUse[c] == i && !hoisted[c] && flat[c].Op != GraphOp2.Constant)
                    freeSlots.Push(locs[c]!);
            }

            if (lastUse[i] < 0)
                freeSlots.Push(locs[i]!);
        }

        return locs;
    }

    private static void EmitLoadNode(
        ILGenerator il,
        int nodeId,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat,
        LocalBuilder?[] locs,
        LocalBuilder vZero,
        LocalBuilder vOne)
    {
        ref readonly var n = ref flat[nodeId];
        if (n.Op == GraphOp2.Constant)
        {
            if (n.Constant == 0f)
                il.Emit(OpCodes.Ldloc, vZero);
            else if (n.Constant == 1f)
                il.Emit(OpCodes.Ldloc, vOne);
            else
            {
                il.Emit(OpCodes.Ldc_R4, n.Constant);
                il.Emit(OpCodes.Call, VecCreateF);
            }
        }
        else
        {
            il.Emit(OpCodes.Ldloc, locs[nodeId]!);
        }
    }

    [UnconditionalSuppressMessage("AOT", "IL3050", Justification = "Guarded by RuntimeFeature.IsDynamicCodeSupported in CanCompile.")]
    private static Avx2GridRowKernel CompileGridRow(CompiledGraph2 graph)
    {
        var dm = new DynamicMethod(
            $"Fn2GridRow_{graph.Nodes.Count}_{graph.OutputCount}",
            typeof(void),
            [
                typeof(OctaveOrigin*), // arg 0: origins
                typeof(float),         // arg 1: originXf
                typeof(float),         // arg 2: originYf
                typeof(float),         // arg 3: originZf
                typeof(float),         // arg 4: lxStart
                typeof(float),         // arg 5: step
                typeof(float),         // arg 6: ly
                typeof(float),         // arg 7: lz
                typeof(float**),       // arg 8: extraInPtrs
                typeof(float**),       // arg 9: planarOutPtrs
                typeof(float*),        // arg 10: interleavedOut
                typeof(int)            // arg 11: vectorCount
            ],
            typeof(GraphKernelCompiler2).Module,
            skipVisibility: true);
        dm.InitLocals = false;

        ILGenerator il = dm.GetILGenerator();
        var flat = graph.FlatInstructions;
        var templates = graph.OctaveTemplates;
        var deps = graph.NodeDependencies;
        var outputs = graph.Outputs;
        int nLen = flat.Length;
        int oLen = templates.Length;

        // Shared vector constants:
        LocalBuilder vZero = il.DeclareLocal(VecF);
        LocalBuilder vOne = il.DeclareLocal(VecF);
        LocalBuilder vSignMask = il.DeclareLocal(VecF);
        LocalBuilder vTmp = il.DeclareLocal(VecF);
        LocalBuilder vLx = il.DeclareLocal(VecF);
        LocalBuilder vStep8 = il.DeclareLocal(VecF);
        LocalBuilder vLy = il.DeclareLocal(VecF);
        LocalBuilder vLz = il.DeclareLocal(VecF);
        LocalBuilder vIdx = il.DeclareLocal(typeof(int));
        LocalBuilder elemOff = il.DeclareLocal(typeof(nint));

        il.Emit(OpCodes.Call, VecFZero);
        il.Emit(OpCodes.Stloc, vZero);
        il.Emit(OpCodes.Ldc_R4, 1f);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vOne);
        il.Emit(OpCodes.Ldc_R4, -0.0f);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vSignMask);

        // vLx = Ramp(lxStart, step), vStep8 = Create(8f * step), vLy = Create(ly), vLz = Create(lz)
        il.Emit(OpCodes.Ldarg_S, (byte)4);
        il.Emit(OpCodes.Ldarg_S, (byte)5);
        il.Emit(OpCodes.Call, KernelRamp);
        il.Emit(OpCodes.Stloc, vLx);

        il.Emit(OpCodes.Ldarg_S, (byte)5);
        il.Emit(OpCodes.Ldc_R4, 8f);
        il.Emit(OpCodes.Mul);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vStep8);

        il.Emit(OpCodes.Ldarg_S, (byte)6);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vLy);

        il.Emit(OpCodes.Ldarg_S, (byte)7);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vLz);

        // Determine guard skipping (only for graphs <= 64 nodes with actual skippable ops):
        ulong skippableMask = 0UL;
        bool useSkip = nLen <= 64;
        if (useSkip)
        {
            for (int i = 0; i < nLen; i++)
                skippableMask |= flat[i].SkipWhenAllZero | flat[i].SkipWhenAllNonZero;
        }
        bool hasSkips = skippableMask != 0UL;
        LocalBuilder? skipMaskLoc = hasSkips ? il.DeclareLocal(typeof(ulong)) : null;
        LocalBuilder? mmLoc = hasSkips ? il.DeclareLocal(typeof(int)) : null;

        // Hoist per-octave scalar row bases BEFORE the X-loop for affine-folded noise octaves!
        var rbX = new LocalBuilder?[oLen];
        var rbY = new LocalBuilder?[oLen];
        var rbZ = new LocalBuilder?[oLen];
        for (int s = 0; s < oLen; s++)
        {
            ref readonly var t = ref templates[s];
            if (!t.IsAffineFolded) continue;

            rbX[s] = il.DeclareLocal(typeof(float));
            EmitRowBaseScalar(il, s, OffFracX, t.M01, t.M02, argLy: 6, argLz: 7);
            il.Emit(OpCodes.Stloc, rbX[s]!);

            rbY[s] = il.DeclareLocal(typeof(float));
            EmitRowBaseScalar(il, s, OffFracY, t.M11, t.M12, argLy: 6, argLz: 7);
            il.Emit(OpCodes.Stloc, rbY[s]!);

            if (t.Is3D)
            {
                rbZ[s] = il.DeclareLocal(typeof(float));
                EmitRowBaseScalar(il, s, OffFracZ, t.M21, t.M22, argLy: 6, argLz: 7);
                il.Emit(OpCodes.Stloc, rbZ[s]!);
            }
        }

        // Precompute loop-invariant nodes (constants are inlined at use sites; Y/Z-only nodes hoisted):
        var hoisted = new bool[nLen];
        for (int i = 0; i < nLen; i++)
        {
            if (flat[i].Op == GraphOp2.Constant)
            {
                hoisted[i] = true;
                continue;
            }
            bool isSkippable = hasSkips && ((skippableMask & (1UL << i)) != 0);
            if (isSkippable) continue;
            bool operandsHoisted =
                (flat[i].A < 0 || hoisted[flat[i].A]) &&
                (flat[i].B < 0 || hoisted[flat[i].B]) &&
                (flat[i].C < 0 || hoisted[flat[i].C]);
            if (!operandsHoisted) continue;
            byte d = deps[i];
            if ((d & (CompiledGraph2.DepX | CompiledGraph2.DepOther)) == 0)
                hoisted[i] = true;
        }

        var nodeLocs = AllocateNodeLocals(il, flat, outputs, hoisted);

        for (int i = 0; i < nLen; i++)
        {
            if (hoisted[i] && flat[i].Op != GraphOp2.Constant)
            {
                EmitNodeBody(
                    il, flat, i, templates, nodeLocs,
                    vZero, vOne, vSignMask, vTmp,
                    isGridMode: true, vLx, vLy, vLz,
                    rbX, rbY, rbZ,
                    argOrigins: 0, argOx: 1, argOy: 2, argOz: 3,
                    argExtraOrPlanarIn: 8, argInterleavedIn: 255, inputCount: graph.InputCount,
                    elemOff: elemOff, vIdx: vIdx,
                    skipMaskLoc: null,
                    planarOnlyPtrs: null, vOrigX: null, vOrigY: null, vOrigZ: null);
            }
        }

        // Check vectorCount <= 0 -> return:
        Label endLoop = il.DefineLabel();
        Label loopStart = il.DefineLabel();
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Stloc, vIdx);
        il.Emit(OpCodes.Ldarg_S, (byte)11);
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Ble, endLoop);

        // Main loop over 8-lane vectors along X:
        il.MarkLabel(loopStart);

        // elemOff = (nint)vIdx << 3 (in floats; byte offset = elemOff * 4)
        il.Emit(OpCodes.Ldloc, vIdx);
        il.Emit(OpCodes.Ldc_I4_3);
        il.Emit(OpCodes.Shl);
        il.Emit(OpCodes.Conv_I);
        il.Emit(OpCodes.Stloc, elemOff);

        if (hasSkips)
        {
            il.Emit(OpCodes.Ldc_I8, 0L);
            il.Emit(OpCodes.Stloc, skipMaskLoc!);
        }

        for (int i = 0; i < nLen; i++)
        {
            if (hoisted[i]) continue;

            ref readonly var inst = ref flat[i];
            Label? skipNodeLbl = null;
            if (hasSkips && (skippableMask & (1UL << i)) != 0)
            {
                skipNodeLbl = il.DefineLabel();
                il.Emit(OpCodes.Ldloc, skipMaskLoc!);
                il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << i)));
                il.Emit(OpCodes.And);
                il.Emit(OpCodes.Brtrue, skipNodeLbl.Value);
            }

            EmitNodeBody(
                il, flat, i, templates, nodeLocs,
                vZero, vOne, vSignMask, vTmp,
                isGridMode: true, vLx, vLy, vLz,
                rbX, rbY, rbZ,
                argOrigins: 0, argOx: 1, argOy: 2, argOz: 3,
                argExtraOrPlanarIn: 8, argInterleavedIn: 255, inputCount: graph.InputCount,
                elemOff: elemOff, vIdx: vIdx,
                skipMaskLoc: hasSkips ? skipMaskLoc : null,
                planarOnlyPtrs: null, vOrigX: null, vOrigY: null, vOrigZ: null);

            if (hasSkips && (inst.SkipWhenAllZero | inst.SkipWhenAllNonZero) != 0)
                EmitUpdateSkipMask(il, nodeLocs[i]!, vZero, mmLoc!, skipMaskLoc!, inst.SkipWhenAllZero, inst.SkipWhenAllNonZero);

            if (skipNodeLbl.HasValue)
                il.MarkLabel(skipNodeLbl.Value);
        }

        // Write outputs (planar or interleaved):
        EmitStoreOutputs(il, flat, outputs, nodeLocs, vZero, vOne, argPlanarOut: 9, argInterleavedOut: 10, elemOff, vIdx);

        // vLx = Avx.Add(vLx, vStep8); if (++vIdx < vectorCount) goto loopStart;
        il.Emit(OpCodes.Ldloc, vLx);
        il.Emit(OpCodes.Ldloc, vStep8);
        il.Emit(OpCodes.Call, AvxAdd);
        il.Emit(OpCodes.Stloc, vLx);

        il.Emit(OpCodes.Ldloc, vIdx);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Dup);
        il.Emit(OpCodes.Stloc, vIdx);
        il.Emit(OpCodes.Ldarg_S, (byte)11);
        il.Emit(OpCodes.Blt, loopStart);

        il.MarkLabel(endLoop);
        il.Emit(OpCodes.Ret);

        return dm.CreateDelegate<Avx2GridRowKernel>();
    }

    [UnconditionalSuppressMessage("AOT", "IL3050", Justification = "Guarded by RuntimeFeature.IsDynamicCodeSupported in CanCompile.")]
    private static Avx2PointsKernel CompilePoints(CompiledGraph2 graph)
    {
        var dm = new DynamicMethod(
            $"Fn2Points_{graph.Nodes.Count}_{graph.OutputCount}",
            typeof(void),
            [
                typeof(OctaveOrigin*), // arg 0: origins
                typeof(float),         // arg 1: originXf
                typeof(float),         // arg 2: originYf
                typeof(float),         // arg 3: originZf
                typeof(float**),       // arg 4: planarInPtrs
                typeof(float*),        // arg 5: interleavedIn
                typeof(float**),       // arg 6: planarOutPtrs
                typeof(float*),        // arg 7: interleavedOut
                typeof(int)            // arg 8: vectorCount
            ],
            typeof(GraphKernelCompiler2).Module,
            skipVisibility: true);
        dm.InitLocals = false;

        ILGenerator il = dm.GetILGenerator();
        var flat = graph.FlatInstructions;
        var templates = graph.OctaveTemplates;
        var deps = graph.NodeDependencies;
        var outputs = graph.Outputs;
        int nLen = flat.Length;

        LocalBuilder vZero = il.DeclareLocal(VecF);
        LocalBuilder vOne = il.DeclareLocal(VecF);
        LocalBuilder vSignMask = il.DeclareLocal(VecF);
        LocalBuilder vTmp = il.DeclareLocal(VecF);
        LocalBuilder vIn0 = il.DeclareLocal(VecF);
        LocalBuilder vIn1 = il.DeclareLocal(VecF);
        LocalBuilder vIn2 = il.DeclareLocal(VecF);
        LocalBuilder vIdx = il.DeclareLocal(typeof(int));
        LocalBuilder elemOff = il.DeclareLocal(typeof(nint));

        il.Emit(OpCodes.Call, VecFZero);
        il.Emit(OpCodes.Stloc, vZero);
        il.Emit(OpCodes.Ldc_R4, 1f);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vOne);
        il.Emit(OpCodes.Ldc_R4, -0.0f);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vSignMask);

        // Determine which of spatial inputs 0, 1, 2 are actually used:
        byte usedSpatial = 0;
        for (int i = 0; i < nLen; i++)
            usedSpatial |= deps[i];

        ulong skippableMask = 0UL;
        if (nLen <= 64)
        {
            for (int i = 0; i < nLen; i++)
                skippableMask |= flat[i].SkipWhenAllZero | flat[i].SkipWhenAllNonZero;
        }
        bool hasSkips = skippableMask != 0UL;
        LocalBuilder? skipMaskLoc = hasSkips ? il.DeclareLocal(typeof(ulong)) : null;
        LocalBuilder? mmLoc = hasSkips ? il.DeclareLocal(typeof(int)) : null;

        // Precompute pure-constant nodes outside the loop (GraphOp2.Constant is inlined at use sites):
        var hoisted = new bool[nLen];
        for (int i = 0; i < nLen; i++)
        {
            if (flat[i].Op == GraphOp2.Constant)
            {
                hoisted[i] = true;
                continue;
            }
            bool operandsHoisted =
                (flat[i].A < 0 || hoisted[flat[i].A]) &&
                (flat[i].B < 0 || hoisted[flat[i].B]) &&
                (flat[i].C < 0 || hoisted[flat[i].C]);
            if (operandsHoisted && deps[i] == 0 && (!hasSkips || (skippableMask & (1UL << i)) == 0))
                hoisted[i] = true;
        }

        var nodeLocs = AllocateNodeLocals(il, flat, outputs, hoisted);

        for (int i = 0; i < nLen; i++)
        {
            if (hoisted[i] && flat[i].Op != GraphOp2.Constant)
            {
                EmitNodeBody(
                    il, flat, i, templates, nodeLocs,
                    vZero, vOne, vSignMask, vTmp,
                    isGridMode: false, vIn0, vIn1, vIn2,
                    rbX: null, rbY: null, rbZ: null,
                    argOrigins: 0, argOx: 1, argOy: 2, argOz: 3,
                    argExtraOrPlanarIn: 4, argInterleavedIn: 5, inputCount: graph.InputCount,
                    elemOff: elemOff, vIdx: vIdx,
                    skipMaskLoc: null,
                    planarOnlyPtrs: null, vOrigX: null, vOrigY: null, vOrigZ: null);
            }
        }

        Label endLoop = il.DefineLabel();
        Label loopStart = il.DefineLabel();
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Stloc, vIdx);
        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Ble, endLoop);

        il.MarkLabel(loopStart);

        il.Emit(OpCodes.Ldloc, vIdx);
        il.Emit(OpCodes.Ldc_I4_3);
        il.Emit(OpCodes.Shl);
        il.Emit(OpCodes.Conv_I);
        il.Emit(OpCodes.Stloc, elemOff);

        // Load needed spatial input channels 0, 1, 2:
        if ((usedSpatial & CompiledGraph2.DepX) != 0 && graph.InputCount > 0)
            EmitLoadInputChannel(il, 0, graph.InputCount, argPlanarIn: 4, argInterleavedIn: 5, elemOff, vIdx, vIn0);
        else { il.Emit(OpCodes.Ldloc, vZero); il.Emit(OpCodes.Stloc, vIn0); }

        if ((usedSpatial & CompiledGraph2.DepY) != 0 && graph.InputCount > 1)
            EmitLoadInputChannel(il, 1, graph.InputCount, argPlanarIn: 4, argInterleavedIn: 5, elemOff, vIdx, vIn1);
        else { il.Emit(OpCodes.Ldloc, vZero); il.Emit(OpCodes.Stloc, vIn1); }

        if ((usedSpatial & CompiledGraph2.DepZ) != 0 && graph.InputCount > 2)
            EmitLoadInputChannel(il, 2, graph.InputCount, argPlanarIn: 4, argInterleavedIn: 5, elemOff, vIdx, vIn2);
        else { il.Emit(OpCodes.Ldloc, vZero); il.Emit(OpCodes.Stloc, vIn2); }

        if (hasSkips)
        {
            il.Emit(OpCodes.Ldc_I8, 0L);
            il.Emit(OpCodes.Stloc, skipMaskLoc!);
        }

        for (int i = 0; i < nLen; i++)
        {
            if (hoisted[i]) continue;

            ref readonly var inst = ref flat[i];
            Label? skipNodeLbl = null;
            if (hasSkips && (skippableMask & (1UL << i)) != 0)
            {
                skipNodeLbl = il.DefineLabel();
                il.Emit(OpCodes.Ldloc, skipMaskLoc!);
                il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << i)));
                il.Emit(OpCodes.And);
                il.Emit(OpCodes.Brtrue, skipNodeLbl.Value);
            }

            EmitNodeBody(
                il, flat, i, templates, nodeLocs,
                vZero, vOne, vSignMask, vTmp,
                isGridMode: false, vIn0, vIn1, vIn2,
                rbX: null, rbY: null, rbZ: null,
                argOrigins: 0, argOx: 1, argOy: 2, argOz: 3,
                argExtraOrPlanarIn: 4, argInterleavedIn: 5, inputCount: graph.InputCount,
                elemOff: elemOff, vIdx: vIdx,
                skipMaskLoc: hasSkips ? skipMaskLoc : null,
                planarOnlyPtrs: null, vOrigX: null, vOrigY: null, vOrigZ: null);

            if (hasSkips && (inst.SkipWhenAllZero | inst.SkipWhenAllNonZero) != 0)
                EmitUpdateSkipMask(il, nodeLocs[i]!, vZero, mmLoc!, skipMaskLoc!, inst.SkipWhenAllZero, inst.SkipWhenAllNonZero);

            if (skipNodeLbl.HasValue)
                il.MarkLabel(skipNodeLbl.Value);
        }

        EmitStoreOutputs(il, flat, outputs, nodeLocs, vZero, vOne, argPlanarOut: 6, argInterleavedOut: 7, elemOff, vIdx);

        il.Emit(OpCodes.Ldloc, vIdx);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Dup);
        il.Emit(OpCodes.Stloc, vIdx);
        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Blt, loopStart);

        il.MarkLabel(endLoop);
        il.Emit(OpCodes.Ret);

        return dm.CreateDelegate<Avx2PointsKernel>();
    }

    [UnconditionalSuppressMessage("AOT", "IL3050", Justification = "Guarded by RuntimeFeature.IsDynamicCodeSupported in CanCompile.")]
    private static Avx2PlanarPointsKernel CompilePlanarPoints(CompiledGraph2 graph)
    {
        var dm = new DynamicMethod(
            $"Fn2PlanarPts_{graph.Nodes.Count}_{graph.OutputCount}",
            typeof(void),
            [
                typeof(OctaveOrigin*), // arg 0: origins
                typeof(float),         // arg 1: originXf
                typeof(float),         // arg 2: originYf
                typeof(float),         // arg 3: originZf
                typeof(float**),       // arg 4: planarInPtrs
                typeof(float*),        // arg 5: singleOut
                typeof(int)            // arg 6: vectorCount
            ],
            typeof(GraphKernelCompiler2).Module,
            skipVisibility: true);
        dm.InitLocals = false;

        ILGenerator il = dm.GetILGenerator();
        var flat = graph.FlatInstructions;
        var templates = graph.OctaveTemplates;
        var deps = graph.NodeDependencies;
        var outputs = graph.Outputs;
        int nLen = flat.Length;

        LocalBuilder vZero = il.DeclareLocal(VecF);
        LocalBuilder vOne = il.DeclareLocal(VecF);
        LocalBuilder vSignMask = il.DeclareLocal(VecF);
        LocalBuilder vTmp = il.DeclareLocal(VecF);
        LocalBuilder vIn0 = il.DeclareLocal(VecF);
        LocalBuilder vIn1 = il.DeclareLocal(VecF);
        LocalBuilder vIn2 = il.DeclareLocal(VecF);
        LocalBuilder byteOff = il.DeclareLocal(typeof(nint));
        LocalBuilder byteEnd = il.DeclareLocal(typeof(nint));

        il.Emit(OpCodes.Call, VecFZero);
        il.Emit(OpCodes.Stloc, vZero);
        il.Emit(OpCodes.Ldc_R4, 1f);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vOne);

        // Only initialize vSignMask if any node actually needs it:
        bool needsSignMask = false;
        bool needOrigX = false, needOrigY = false, needOrigZ = false;
        byte usedSpatial = 0;
        var channelUsed = new bool[graph.InputCount];
        for (int i = 0; i < nLen; i++)
        {
            ref readonly var n = ref flat[i];
            usedSpatial |= deps[i];
            if (n.Op is GraphOp2.Negate or GraphOp2.Abs)
                needsSignMask = true;
            else if (n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D && n.FractalType is FractalType2.Ridged or FractalType2.Billow)
                needsSignMask = true;
            else if (n.Op == GraphOp2.Input)
            {
                if (n.InputIndex == 0) needOrigX = true;
                else if (n.InputIndex == 1) needOrigY = true;
                else if (n.InputIndex == 2) needOrigZ = true;
                if ((uint)n.InputIndex < (uint)channelUsed.Length)
                    channelUsed[n.InputIndex] = true;
            }
        }
        for (int s = 0; s < templates.Length; s++)
        {
            ref readonly var t = ref templates[s];
            if (t.FractalType is FractalType2.Ridged or FractalType2.Billow)
                needsSignMask = true;
            if (t.IsAffineFolded)
            {
                if ((t.M00 != 0f || t.M10 != 0f || t.M20 != 0f) && channelUsed.Length > 0) channelUsed[0] = true;
                if ((t.M01 != 0f || t.M11 != 0f || t.M21 != 0f) && channelUsed.Length > 1) channelUsed[1] = true;
                if ((t.M02 != 0f || t.M12 != 0f || t.M22 != 0f) && channelUsed.Length > 2) channelUsed[2] = true;
            }
        }
        if ((usedSpatial & CompiledGraph2.DepX) != 0 && channelUsed.Length > 0) channelUsed[0] = true;
        if ((usedSpatial & CompiledGraph2.DepY) != 0 && channelUsed.Length > 1) channelUsed[1] = true;
        if ((usedSpatial & CompiledGraph2.DepZ) != 0 && channelUsed.Length > 2) channelUsed[2] = true;

        if (needsSignMask)
        {
            il.Emit(OpCodes.Ldc_R4, -0.0f);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vSignMask);
        }

        // Hoist origin vector broadcasts outside the 8-vector loop (only for axes actually read by Input nodes):
        LocalBuilder? vOrigX = null, vOrigY = null, vOrigZ = null;
        if (needOrigX)
        {
            vOrigX = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_1);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vOrigX);
        }
        if (needOrigY)
        {
            vOrigY = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_2);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vOrigY);
        }
        if (needOrigZ)
        {
            vOrigZ = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_3);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vOrigZ);
        }

        // Hoist planar input channel pointers outside the vector loop (eliminates double-indirection per vector!):
        var chPtrLocs = new LocalBuilder?[graph.InputCount];
        for (int ch = 0; ch < graph.InputCount; ch++)
        {
            if (!channelUsed[ch]) continue;
            var pLoc = il.DeclareLocal(typeof(float*));
            chPtrLocs[ch] = pLoc;
            il.Emit(OpCodes.Ldarg_S, (byte)4);
            if (ch != 0)
            {
                il.Emit(OpCodes.Ldc_I4, ch * sizeof(nint));
                il.Emit(OpCodes.Add);
            }
            il.Emit(OpCodes.Ldind_I);
            il.Emit(OpCodes.Stloc, pLoc);
        }

        ulong skippableMask = 0UL;
        if (nLen <= 64)
        {
            for (int i = 0; i < nLen; i++)
                skippableMask |= flat[i].SkipWhenAllZero | flat[i].SkipWhenAllNonZero;
        }
        bool hasSkips = skippableMask != 0UL;
        LocalBuilder? skipMaskLoc = hasSkips ? il.DeclareLocal(typeof(ulong)) : null;
        LocalBuilder? mmLoc = hasSkips ? il.DeclareLocal(typeof(int)) : null;

        var hoisted = new bool[nLen];
        for (int i = 0; i < nLen; i++)
        {
            if (flat[i].Op == GraphOp2.Constant)
            {
                hoisted[i] = true;
                continue;
            }
            bool operandsHoisted =
                (flat[i].A < 0 || hoisted[flat[i].A]) &&
                (flat[i].B < 0 || hoisted[flat[i].B]) &&
                (flat[i].C < 0 || hoisted[flat[i].C]);
            if (operandsHoisted && deps[i] == 0 && (!hasSkips || (skippableMask & (1UL << i)) == 0))
                hoisted[i] = true;
        }

        var nodeLocs = AllocateNodeLocals(il, flat, outputs, hoisted);

        for (int i = 0; i < nLen; i++)
        {
            if (hoisted[i] && flat[i].Op != GraphOp2.Constant)
            {
                EmitNodeBody(
                    il, flat, i, templates, nodeLocs,
                    vZero, vOne, vSignMask, vTmp,
                    isGridMode: false, vIn0, vIn1, vIn2,
                    rbX: null, rbY: null, rbZ: null,
                    argOrigins: 0, argOx: 1, argOy: 2, argOz: 3,
                    argExtraOrPlanarIn: 4, argInterleavedIn: 255, inputCount: graph.InputCount,
                    elemOff: byteOff, vIdx: byteOff,
                    skipMaskLoc: null,
                    planarOnlyPtrs: chPtrLocs, vOrigX: vOrigX, vOrigY: vOrigY, vOrigZ: vOrigZ);
            }
        }

        Label endLoop = il.DefineLabel();
        Label loopStart = il.DefineLabel();
        il.Emit(OpCodes.Ldarg_S, (byte)6);
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Ble, endLoop);

        // byteOff = 0; byteEnd = (nint)vectorCount << 5 (32 bytes per Vector256<float>):
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Conv_I);
        il.Emit(OpCodes.Stloc, byteOff);
        il.Emit(OpCodes.Ldarg_S, (byte)6);
        il.Emit(OpCodes.Conv_I);
        il.Emit(OpCodes.Ldc_I4_5);
        il.Emit(OpCodes.Shl);
        il.Emit(OpCodes.Stloc, byteEnd);

        il.MarkLabel(loopStart);

        // Direct planar vector loads using hoisted pointers + byteOff (zero null checks, zero movsxd):
        if (chPtrLocs.Length > 0 && chPtrLocs[0] is not null)
        {
            il.Emit(OpCodes.Ldloc, chPtrLocs[0]!);
            il.Emit(OpCodes.Ldloc, byteOff);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Call, AvxLoad);
            il.Emit(OpCodes.Stloc, vIn0);
        }
        if (chPtrLocs.Length > 1 && chPtrLocs[1] is not null)
        {
            il.Emit(OpCodes.Ldloc, chPtrLocs[1]!);
            il.Emit(OpCodes.Ldloc, byteOff);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Call, AvxLoad);
            il.Emit(OpCodes.Stloc, vIn1);
        }
        if (chPtrLocs.Length > 2 && chPtrLocs[2] is not null)
        {
            il.Emit(OpCodes.Ldloc, chPtrLocs[2]!);
            il.Emit(OpCodes.Ldloc, byteOff);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Call, AvxLoad);
            il.Emit(OpCodes.Stloc, vIn2);
        }

        if (hasSkips)
        {
            il.Emit(OpCodes.Ldc_I8, 0L);
            il.Emit(OpCodes.Stloc, skipMaskLoc!);
        }

        for (int i = 0; i < nLen; i++)
        {
            if (hoisted[i]) continue;

            ref readonly var inst = ref flat[i];
            Label? skipNodeLbl = null;
            if (hasSkips && (skippableMask & (1UL << i)) != 0)
            {
                skipNodeLbl = il.DefineLabel();
                il.Emit(OpCodes.Ldloc, skipMaskLoc!);
                il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << i)));
                il.Emit(OpCodes.And);
                il.Emit(OpCodes.Brtrue, skipNodeLbl.Value);
            }

            EmitNodeBody(
                il, flat, i, templates, nodeLocs,
                vZero, vOne, vSignMask, vTmp,
                isGridMode: false, vIn0, vIn1, vIn2,
                rbX: null, rbY: null, rbZ: null,
                argOrigins: 0, argOx: 1, argOy: 2, argOz: 3,
                argExtraOrPlanarIn: 4, argInterleavedIn: 255, inputCount: graph.InputCount,
                elemOff: byteOff, vIdx: byteOff,
                skipMaskLoc: hasSkips ? skipMaskLoc : null,
                planarOnlyPtrs: chPtrLocs, vOrigX: vOrigX, vOrigY: vOrigY, vOrigZ: vOrigZ);

            if (hasSkips && (inst.SkipWhenAllZero | inst.SkipWhenAllNonZero) != 0)
                EmitUpdateSkipMask(il, nodeLocs[i]!, vZero, mmLoc!, skipMaskLoc!, inst.SkipWhenAllZero, inst.SkipWhenAllNonZero);

            if (skipNodeLbl.HasValue)
                il.MarkLabel(skipNodeLbl.Value);
        }

        // Direct single contiguous output store: Avx.Store((float*)((byte*)singleOut + byteOff), output0)
        il.Emit(OpCodes.Ldarg_S, (byte)5);
        il.Emit(OpCodes.Ldloc, byteOff);
        il.Emit(OpCodes.Add);
        EmitLoadNode(il, outputs[0], flat, nodeLocs, vZero, vOne);
        il.Emit(OpCodes.Call, AvxStore);

        // byteOff += 32; if (byteOff < byteEnd) goto loopStart;
        il.Emit(OpCodes.Ldloc, byteOff);
        il.Emit(OpCodes.Ldc_I4, 32);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Dup);
        il.Emit(OpCodes.Stloc, byteOff);
        il.Emit(OpCodes.Ldloc, byteEnd);
        il.Emit(OpCodes.Blt, loopStart);

        il.MarkLabel(endLoop);
        il.Emit(OpCodes.Ret);

        return dm.CreateDelegate<Avx2PlanarPointsKernel>();
    }

    [UnconditionalSuppressMessage("AOT", "IL3050", Justification = "Guarded by RuntimeFeature.IsDynamicCodeSupported in CanCompile.")]
    private static Avx2Brick64Kernel CompileBrick64(CompiledGraph2 graph)
    {
        var dm = new DynamicMethod(
            $"Fn2Brick64_{graph.Nodes.Count}_{graph.OutputCount}",
            typeof(void),
            [
                typeof(GraphOctaveTemplate*), // arg 0: templates
                typeof(OctaveOrigin*),        // arg 1: origins
                typeof(float),                // arg 2: originXf
                typeof(float),                // arg 3: originYf
                typeof(float),                // arg 4: originZf
                typeof(float),                // arg 5: bx0
                typeof(float),                // arg 6: by0
                typeof(float),                // arg 7: bz0
                typeof(float),                // arg 8: vStep
                typeof(float**),              // arg 9: extraCol16Ptrs (ch >= 3 -> ch - 3, 16 floats [bx*4+bz])
                typeof(float*)                // arg 10: out64
            ],
            typeof(GraphKernelCompiler2).Module,
            skipVisibility: true);
        dm.InitLocals = false;

        ILGenerator il = dm.GetILGenerator();
        var flat = graph.FlatInstructions;
        var templates = graph.OctaveTemplates;
        var deps = graph.NodeDependencies;
        var outputs = graph.Outputs;
        int nLen = flat.Length;

        LocalBuilder vZero = il.DeclareLocal(VecF);
        LocalBuilder vOne = il.DeclareLocal(VecF);
        LocalBuilder vSignMask = il.DeclareLocal(VecF);
        LocalBuilder vTmp = il.DeclareLocal(VecF);
        LocalBuilder vIn0 = il.DeclareLocal(VecF); // current vx
        LocalBuilder vIn1 = il.DeclareLocal(VecF); // current vy (vYLo or vYHi)
        LocalBuilder vIn2 = il.DeclareLocal(VecF); // constant vZ
        LocalBuilder vYLo = il.DeclareLocal(VecF);
        LocalBuilder vYHi = il.DeclareLocal(VecF);
        LocalBuilder vXStep = il.DeclareLocal(VecF);
        LocalBuilder byteOff = il.DeclareLocal(typeof(nint));
        LocalBuilder bxIdx = il.DeclareLocal(typeof(int));
        LocalBuilder yHalfIdx = il.DeclareLocal(typeof(int));

        il.Emit(OpCodes.Call, VecFZero);
        il.Emit(OpCodes.Stloc, vZero);
        il.Emit(OpCodes.Ldc_R4, 1f);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vOne);

        bool needsSignMask = false;
        bool needOrigX = false, needOrigY = false, needOrigZ = false;
        var extraUsed = new bool[Math.Max(0, graph.InputCount - 3)];
        for (int i = 0; i < nLen; i++)
        {
            ref readonly var n = ref flat[i];
            if (n.Op is GraphOp2.Negate or GraphOp2.Abs)
                needsSignMask = true;
            else if (n.Op == GraphOp2.Input)
            {
                if (n.InputIndex == 0) needOrigX = true;
                else if (n.InputIndex == 1) needOrigY = true;
                else if (n.InputIndex == 2) needOrigZ = true;
                else if (n.InputIndex >= 3 && (n.InputIndex - 3) < extraUsed.Length)
                    extraUsed[n.InputIndex - 3] = true;
            }
        }
        for (int s = 0; s < templates.Length; s++)
            if (templates[s].FractalType is FractalType2.Ridged or FractalType2.Billow)
                needsSignMask = true;

        if (needsSignMask)
        {
            il.Emit(OpCodes.Ldc_R4, -0.0f);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vSignMask);
        }

        // Precompute constant Z vector, YLo/YHi vectors, XStep vector, and initial vIn0 = bx0:
        il.Emit(OpCodes.Ldarg_S, (byte)7);
        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Call, Brick64ZVecHelper);
        il.Emit(OpCodes.Stloc, vIn2);

        il.Emit(OpCodes.Ldarg_S, (byte)6);
        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Call, Brick64YLoVecHelper);
        il.Emit(OpCodes.Stloc, vYLo);

        il.Emit(OpCodes.Ldarg_S, (byte)6);
        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Call, Brick64YHiVecHelper);
        il.Emit(OpCodes.Stloc, vYHi);

        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vXStep);

        LocalBuilder? vOrigX = null, vOrigY = null, vOrigZ = null;
        if (needOrigX)
        {
            vOrigX = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_2);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vOrigX);
        }
        if (needOrigY)
        {
            vOrigY = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_3);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vOrigY);
        }
        if (needOrigZ)
        {
            vOrigZ = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_S, (byte)4);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vOrigZ);
        }

        // Hoist extra column pointers (ch >= 3 -> index ch - 3) and allocate per-bx broadcast vector locals:
        var extraPtrLocs = new LocalBuilder?[extraUsed.Length];
        var extraVecLocs = new LocalBuilder?[graph.InputCount];
        for (int e = 0; e < extraUsed.Length; e++)
        {
            if (!extraUsed[e]) continue;
            var pLoc = il.DeclareLocal(typeof(float*));
            extraPtrLocs[e] = pLoc;
            extraVecLocs[3 + e] = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_S, (byte)9);
            if (e != 0)
            {
                il.Emit(OpCodes.Ldc_I4, e * sizeof(nint));
                il.Emit(OpCodes.Add);
            }
            il.Emit(OpCodes.Ldind_I);
            il.Emit(OpCodes.Stloc, pLoc);
        }

        ulong skippableMask = 0UL;
        if (nLen <= 64)
        {
            for (int i = 0; i < nLen; i++)
                skippableMask |= flat[i].SkipWhenAllZero | flat[i].SkipWhenAllNonZero;
        }
        bool hasSkips = skippableMask != 0UL;
        LocalBuilder? skipMaskLoc = hasSkips ? il.DeclareLocal(typeof(ulong)) : null;
        LocalBuilder? mmLoc = hasSkips ? il.DeclareLocal(typeof(int)) : null;

        var hoisted = new bool[nLen];
        for (int i = 0; i < nLen; i++)
        {
            if (flat[i].Op == GraphOp2.Constant)
            {
                hoisted[i] = true;
                continue;
            }
            bool operandsHoisted =
                (flat[i].A < 0 || hoisted[flat[i].A]) &&
                (flat[i].B < 0 || hoisted[flat[i].B]) &&
                (flat[i].C < 0 || hoisted[flat[i].C]);
            if (operandsHoisted && deps[i] == 0 && (!hasSkips || (skippableMask & (1UL << i)) == 0))
                hoisted[i] = true;
        }

        // Pre-evaluate unconditional affine-folded 3D Simplex nodes across all 64 voxels in one hoisted call
        // so the 8-vector loop has ZERO non-inlined calls and ZERO vextractf128/vinsertf128 spills!
        var preEvalBufs = new LocalBuilder?[nLen];
        for (int i = 0; i < nLen; i++)
        {
            ref readonly var inst = ref flat[i];
            if (!hoisted[i]
                && inst.Op == GraphOp2.Noise3D
                && inst.NoiseType == NoiseType2.Simplex
                && inst.IsAffineFolded
                && inst.OctaveCount > 0
                && (!hasSkips || (skippableMask & (1UL << i)) == 0))
            {
                var bufLoc = il.DeclareLocal(typeof(Brick64Buf));
                preEvalBufs[i] = bufLoc;

                // EvalSimplex3NodeBrick64(templates + firstOctave, origins + firstOctave, octaveCount, bx0, by0, bz0, vStep, &bufLoc)
                il.Emit(OpCodes.Ldarg_0);
                if (inst.FirstOctave != 0)
                {
                    il.Emit(OpCodes.Ldc_I4, inst.FirstOctave * TemplateSize);
                    il.Emit(OpCodes.Add);
                }
                il.Emit(OpCodes.Ldarg_1);
                if (inst.FirstOctave != 0)
                {
                    il.Emit(OpCodes.Ldc_I4, inst.FirstOctave * OriginSize);
                    il.Emit(OpCodes.Add);
                }
                il.Emit(OpCodes.Ldc_I4, inst.OctaveCount);
                il.Emit(OpCodes.Ldarg_S, (byte)5);
                il.Emit(OpCodes.Ldarg_S, (byte)6);
                il.Emit(OpCodes.Ldarg_S, (byte)7);
                il.Emit(OpCodes.Ldarg_S, (byte)8);
                il.Emit(OpCodes.Ldloca, bufLoc);
                il.Emit(OpCodes.Conv_U);
                il.Emit(OpCodes.Call, EvalSimplex3NodeBrick64Helper);
            }
        }

        var nodeLocs = AllocateNodeLocals(il, flat, outputs, hoisted);

        for (int i = 0; i < nLen; i++)
        {
            if (hoisted[i] && flat[i].Op != GraphOp2.Constant)
            {
                EmitNodeBody(
                    il, flat, i, templates, nodeLocs,
                    vZero, vOne, vSignMask, vTmp,
                    isGridMode: false, vIn0, vIn1, vIn2,
                    rbX: null, rbY: null, rbZ: null,
                    argOrigins: 1, argOx: 2, argOy: 3, argOz: 4,
                    argExtraOrPlanarIn: 9, argInterleavedIn: 255, inputCount: graph.InputCount,
                    elemOff: byteOff, vIdx: byteOff,
                    skipMaskLoc: null,
                    planarOnlyPtrs: null, vOrigX: vOrigX, vOrigY: vOrigY, vOrigZ: vOrigZ,
                    brickExtraVecs: extraVecLocs);
            }
        }

        // Initial vIn0 = Vector256.Create(bx0); byteOff = 0; bxIdx = 0;
        il.Emit(OpCodes.Ldarg_S, (byte)5);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vIn0);

        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Conv_I);
        il.Emit(OpCodes.Stloc, byteOff);

        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Stloc, bxIdx);

        Label bxLoopStart = il.DefineLabel();
        Label yHalfLoopStart = il.DefineLabel();
        il.MarkLabel(bxLoopStart);

        // Broadcast extra 4-float column rows ONCE per bx slice (reused for both yHalf=0 and yHalf=1!):
        for (int e = 0; e < extraUsed.Length; e++)
        {
            if (!extraUsed[e]) continue;
            il.Emit(OpCodes.Ldloc, extraPtrLocs[e]!);
            il.Emit(OpCodes.Ldloc, bxIdx);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Ldc_I4_4);
            il.Emit(OpCodes.Shl); // bx * 16 bytes (4 floats)
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Call, LoadBroadcast128Helper);
            il.Emit(OpCodes.Stloc, extraVecLocs[3 + e]!);
        }

        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Stloc, yHalfIdx);
        il.Emit(OpCodes.Ldloc, vYLo);
        il.Emit(OpCodes.Stloc, vIn1);

        il.MarkLabel(yHalfLoopStart);

        if (hasSkips)
        {
            il.Emit(OpCodes.Ldc_I8, 0L);
            il.Emit(OpCodes.Stloc, skipMaskLoc!);
        }

        for (int i = 0; i < nLen; i++)
        {
            if (hoisted[i]) continue;

            ref readonly var inst = ref flat[i];
            Label? skipNodeLbl = null;
            if (hasSkips && (skippableMask & (1UL << i)) != 0)
            {
                skipNodeLbl = il.DefineLabel();
                il.Emit(OpCodes.Ldloc, skipMaskLoc!);
                il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << i)));
                il.Emit(OpCodes.And);
                il.Emit(OpCodes.Brtrue, skipNodeLbl.Value);
            }

            if (preEvalBufs[i] is { } preBuf)
            {
                il.Emit(OpCodes.Ldloca, preBuf);
                il.Emit(OpCodes.Conv_U);
                il.Emit(OpCodes.Ldloc, byteOff);
                il.Emit(OpCodes.Add);
                il.Emit(OpCodes.Call, AvxLoad);
                il.Emit(OpCodes.Stloc, nodeLocs[i]!);
            }
            else
            {
                EmitNodeBody(
                    il, flat, i, templates, nodeLocs,
                    vZero, vOne, vSignMask, vTmp,
                    isGridMode: false, vIn0, vIn1, vIn2,
                    rbX: null, rbY: null, rbZ: null,
                    argOrigins: 1, argOx: 2, argOy: 3, argOz: 4,
                    argExtraOrPlanarIn: 9, argInterleavedIn: 255, inputCount: graph.InputCount,
                    elemOff: byteOff, vIdx: byteOff,
                    skipMaskLoc: hasSkips ? skipMaskLoc : null,
                    planarOnlyPtrs: null, vOrigX: vOrigX, vOrigY: vOrigY, vOrigZ: vOrigZ,
                    brickExtraVecs: extraVecLocs);
            }

            if (hasSkips && (inst.SkipWhenAllZero | inst.SkipWhenAllNonZero) != 0)
                EmitUpdateSkipMask(il, nodeLocs[i]!, vZero, mmLoc!, skipMaskLoc!, inst.SkipWhenAllZero, inst.SkipWhenAllNonZero);

            if (skipNodeLbl.HasValue)
                il.MarkLabel(skipNodeLbl.Value);
        }

        // Store 8 output floats: Avx.Store((float*)((byte*)out64 + byteOff), output0)
        il.Emit(OpCodes.Ldarg_S, (byte)10);
        il.Emit(OpCodes.Ldloc, byteOff);
        il.Emit(OpCodes.Add);
        EmitLoadNode(il, outputs[0], flat, nodeLocs, vZero, vOne);
        il.Emit(OpCodes.Call, AvxStore);

        // byteOff += 32;
        il.Emit(OpCodes.Ldloc, byteOff);
        il.Emit(OpCodes.Ldc_I4, 32);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Stloc, byteOff);

        // if (++yHalfIdx < 2) { vIn1 = vYHi; goto yHalfLoopStart; }
        il.Emit(OpCodes.Ldloc, yHalfIdx);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Dup);
        il.Emit(OpCodes.Stloc, yHalfIdx);
        il.Emit(OpCodes.Ldc_I4_2);
        Label afterYHalf = il.DefineLabel();
        il.Emit(OpCodes.Bge, afterYHalf);
        il.Emit(OpCodes.Ldloc, vYHi);
        il.Emit(OpCodes.Stloc, vIn1);
        il.Emit(OpCodes.Br, yHalfLoopStart);

        il.MarkLabel(afterYHalf);

        // vIn0 = Avx.Add(vIn0, vXStep); if (++bxIdx < 4) goto bxLoopStart;
        il.Emit(OpCodes.Ldloc, bxIdx);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Dup);
        il.Emit(OpCodes.Stloc, bxIdx);
        il.Emit(OpCodes.Ldc_I4_4);
        Label endBrick = il.DefineLabel();
        il.Emit(OpCodes.Bge, endBrick);
        il.Emit(OpCodes.Ldloc, vIn0);
        il.Emit(OpCodes.Ldloc, vXStep);
        il.Emit(OpCodes.Call, AvxAdd);
        il.Emit(OpCodes.Stloc, vIn0);
        il.Emit(OpCodes.Br, bxLoopStart);

        il.MarkLabel(endBrick);
        il.Emit(OpCodes.Ret);

        return dm.CreateDelegate<Avx2Brick64Kernel>();
    }

    private static (LocalBuilder?[] Lo, LocalBuilder?[] Hi) AllocateIntervalNodeLocals(
        ILGenerator il,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat,
        System.Collections.Generic.IReadOnlyList<int> outputs)
    {
        int nLen = flat.Length;
        var lastUse = new int[nLen];
        Array.Fill(lastUse, -1);

        for (int j = 0; j < nLen; j++)
        {
            ref readonly var n = ref flat[j];
            if (n.Op == GraphOp2.Constant) continue;
            if (n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D && n.IsAffineFolded) continue;
            if (n.A >= 0) lastUse[n.A] = j;
            if (n.B >= 0) lastUse[n.B] = j;
            if (n.C >= 0) lastUse[n.C] = j;
        }
        for (int o = 0; o < outputs.Count; o++)
            lastUse[outputs[o]] = nLen;

        var loLocs = new LocalBuilder?[nLen];
        var hiLocs = new LocalBuilder?[nLen];
        var freeSlots = new System.Collections.Generic.Stack<(LocalBuilder Lo, LocalBuilder Hi)>(16);

        for (int i = 0; i < nLen; i++)
        {
            ref readonly var n = ref flat[i];
            if (n.Op == GraphOp2.Constant)
                continue;

            var (loLoc, hiLoc) = freeSlots.Count > 0 ? freeSlots.Pop() : (il.DeclareLocal(VecF), il.DeclareLocal(VecF));
            loLocs[i] = loLoc;
            hiLocs[i] = hiLoc;

            if (!(n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D && n.IsAffineFolded))
            {
                int a = n.A, b = n.B, c = n.C;
                if (a >= 0 && lastUse[a] == i && flat[a].Op != GraphOp2.Constant)
                    freeSlots.Push((loLocs[a]!, hiLocs[a]!));
                if (b >= 0 && b != a && lastUse[b] == i && flat[b].Op != GraphOp2.Constant)
                    freeSlots.Push((loLocs[b]!, hiLocs[b]!));
                if (c >= 0 && c != a && c != b && lastUse[c] == i && flat[c].Op != GraphOp2.Constant)
                    freeSlots.Push((loLocs[c]!, hiLocs[c]!));
            }

            if (lastUse[i] < 0)
                freeSlots.Push((loLocs[i]!, hiLocs[i]!));
        }

        return (loLocs, hiLocs);
    }

    private static void EmitLoadIntervalSide(
        ILGenerator il,
        int nodeId,
        bool isHi,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat,
        LocalBuilder?[] loLocs,
        LocalBuilder?[] hiLocs,
        LocalBuilder vZero,
        LocalBuilder vOne)
    {
        ref readonly var n = ref flat[nodeId];
        if (n.Op == GraphOp2.Constant)
        {
            if (n.Constant == 0f) il.Emit(OpCodes.Ldloc, vZero);
            else if (n.Constant == 1f) il.Emit(OpCodes.Ldloc, vOne);
            else
            {
                il.Emit(OpCodes.Ldc_R4, n.Constant);
                il.Emit(OpCodes.Call, VecCreateF);
            }
        }
        else
        {
            il.Emit(OpCodes.Ldloc, isHi ? hiLocs[nodeId]! : loLocs[nodeId]!);
        }
    }

    [UnconditionalSuppressMessage("AOT", "IL3050", Justification = "Guarded by RuntimeFeature.IsDynamicCodeSupported in CanCompile.")]
    private static Avx2IntervalBrick64Kernel CompileIntervalBrick64(CompiledGraph2 graph)
    {
        var dm = new DynamicMethod(
            $"Fn2Interval64_{graph.Nodes.Count}_{graph.OutputCount}",
            typeof(void),
            [
                typeof(GraphOctaveTemplate*), // arg 0: templates
                typeof(OctaveOrigin*),        // arg 1: origins
                typeof(float),                // arg 2: originXf
                typeof(float),                // arg 3: originYf
                typeof(float),                // arg 4: originZf
                typeof(float),                // arg 5: bx0
                typeof(float),                // arg 6: by0
                typeof(float),                // arg 7: bz0
                typeof(float),                // arg 8: childStep
                typeof(float),                // arg 9: extent
                typeof(float**),              // arg 10: extraColMin16Ptrs
                typeof(float**),              // arg 11: extraColMax16Ptrs
                typeof(float*),               // arg 12: outLo64
                typeof(float*)                // arg 13: outHi64
            ],
            typeof(GraphKernelCompiler2).Module,
            skipVisibility: true);
        dm.InitLocals = false;

        ILGenerator il = dm.GetILGenerator();
        var flat = graph.FlatInstructions;
        var outputs = graph.Outputs;
        int nLen = flat.Length;

        LocalBuilder vZero = il.DeclareLocal(VecF);
        LocalBuilder vOne = il.DeclareLocal(VecF);
        LocalBuilder vSignMask = il.DeclareLocal(VecF);
        LocalBuilder vTmp0 = il.DeclareLocal(VecF);
        LocalBuilder vTmp1 = il.DeclareLocal(VecF);
        LocalBuilder vTmp2 = il.DeclareLocal(VecF);
        LocalBuilder vTmp3 = il.DeclareLocal(VecF);
        LocalBuilder vXLo = il.DeclareLocal(VecF);
        LocalBuilder vYLo = il.DeclareLocal(VecF);
        LocalBuilder vZLo = il.DeclareLocal(VecF);
        LocalBuilder vYBaseLo = il.DeclareLocal(VecF);
        LocalBuilder vYBaseHi = il.DeclareLocal(VecF);
        LocalBuilder vXStep = il.DeclareLocal(VecF);
        LocalBuilder vExtent = il.DeclareLocal(VecF);
        LocalBuilder vHalfExt = il.DeclareLocal(VecF);
        LocalBuilder halfExtScalar = il.DeclareLocal(typeof(float));
        LocalBuilder byteOff = il.DeclareLocal(typeof(nint));
        LocalBuilder bxIdx = il.DeclareLocal(typeof(int));
        LocalBuilder yHalfIdx = il.DeclareLocal(typeof(int));

        il.Emit(OpCodes.Call, VecFZero);
        il.Emit(OpCodes.Stloc, vZero);
        il.Emit(OpCodes.Ldc_R4, 1f);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vOne);

        bool needsSignMask = false;
        bool needOrigX = false, needOrigY = false, needOrigZ = false;
        bool hasAnyNoise = false;
        var extraUsed = new bool[Math.Max(0, graph.InputCount - 3)];
        for (int i = 0; i < nLen; i++)
        {
            ref readonly var n = ref flat[i];
            if (n.Op is GraphOp2.Negate or GraphOp2.Abs)
                needsSignMask = true;
            else if (n.Op is GraphOp2.Noise2D or GraphOp2.Noise3D)
                hasAnyNoise = true;
            else if (n.Op == GraphOp2.Input)
            {
                if (n.InputIndex == 0) needOrigX = true;
                else if (n.InputIndex == 1) needOrigY = true;
                else if (n.InputIndex == 2) needOrigZ = true;
                else if (n.InputIndex >= 3 && (n.InputIndex - 3) < extraUsed.Length)
                    extraUsed[n.InputIndex - 3] = true;
            }
        }

        if (needsSignMask)
        {
            il.Emit(OpCodes.Ldc_R4, -0.0f);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vSignMask);
        }

        // Precompute box geometry vectors:
        il.Emit(OpCodes.Ldarg_S, (byte)7);
        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Call, Brick64ZVecHelper);
        il.Emit(OpCodes.Stloc, vZLo);

        il.Emit(OpCodes.Ldarg_S, (byte)6);
        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Call, Brick64YLoVecHelper);
        il.Emit(OpCodes.Stloc, vYBaseLo);

        il.Emit(OpCodes.Ldarg_S, (byte)6);
        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Call, Brick64YHiVecHelper);
        il.Emit(OpCodes.Stloc, vYBaseHi);

        il.Emit(OpCodes.Ldarg_S, (byte)8);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vXStep);

        il.Emit(OpCodes.Ldarg_S, (byte)9);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vExtent);

        LocalBuilder? vCz = null;
        if (hasAnyNoise)
        {
            il.Emit(OpCodes.Ldarg_S, (byte)9);
            il.Emit(OpCodes.Ldc_R4, 0.5f);
            il.Emit(OpCodes.Mul);
            il.Emit(OpCodes.Dup);
            il.Emit(OpCodes.Stloc, halfExtScalar);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vHalfExt);

            vCz = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldloc, vZLo);
            il.Emit(OpCodes.Ldloc, vHalfExt);
            il.Emit(OpCodes.Call, AvxAdd);
            il.Emit(OpCodes.Stloc, vCz);
        }

        LocalBuilder? vOrigX = null, vOrigY = null, vOrigZ = null;
        if (needOrigX)
        {
            vOrigX = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_2);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vOrigX);
        }
        if (needOrigY)
        {
            vOrigY = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_3);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vOrigY);
        }
        if (needOrigZ)
        {
            vOrigZ = il.DeclareLocal(VecF);
            il.Emit(OpCodes.Ldarg_S, (byte)4);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Stloc, vOrigZ);
        }

        // Hoist extra column min/max pointers (ch >= 3 -> index ch - 3):
        var extraMinPtrs = new LocalBuilder?[extraUsed.Length];
        var extraMaxPtrs = new LocalBuilder?[extraUsed.Length];
        var extraMinVecs = new LocalBuilder?[graph.InputCount];
        var extraMaxVecs = new LocalBuilder?[graph.InputCount];
        for (int e = 0; e < extraUsed.Length; e++)
        {
            if (!extraUsed[e]) continue;
            var pMin = il.DeclareLocal(typeof(float*));
            var pMax = il.DeclareLocal(typeof(float*));
            extraMinPtrs[e] = pMin;
            extraMaxPtrs[e] = pMax;
            extraMinVecs[3 + e] = il.DeclareLocal(VecF);
            extraMaxVecs[3 + e] = il.DeclareLocal(VecF);

            il.Emit(OpCodes.Ldarg_S, (byte)10);
            if (e != 0) { il.Emit(OpCodes.Ldc_I4, e * sizeof(nint)); il.Emit(OpCodes.Add); }
            il.Emit(OpCodes.Ldind_I);
            il.Emit(OpCodes.Stloc, pMin);

            il.Emit(OpCodes.Ldarg_S, (byte)11);
            if (e != 0) { il.Emit(OpCodes.Ldc_I4, e * sizeof(nint)); il.Emit(OpCodes.Add); }
            il.Emit(OpCodes.Ldind_I);
            il.Emit(OpCodes.Stloc, pMax);
        }

        ulong skippableMask = 0UL;
        if (nLen <= 64)
        {
            for (int i = 0; i < nLen; i++)
                skippableMask |= flat[i].SkipWhenAllZero | flat[i].SkipWhenAllNonZero;
        }
        bool hasSkips = skippableMask != 0UL;
        LocalBuilder? skipMaskLoc = hasSkips ? il.DeclareLocal(typeof(ulong)) : null;

        var (loLocs, hiLocs) = AllocateIntervalNodeLocals(il, flat, outputs);

        // Initial vXLo = Create(bx0); byteOff = 0; bxIdx = 0;
        il.Emit(OpCodes.Ldarg_S, (byte)5);
        il.Emit(OpCodes.Call, VecCreateF);
        il.Emit(OpCodes.Stloc, vXLo);

        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Conv_I);
        il.Emit(OpCodes.Stloc, byteOff);

        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Stloc, bxIdx);

        Label bxLoopStart = il.DefineLabel();
        Label yHalfLoopStart = il.DefineLabel();
        il.MarkLabel(bxLoopStart);

        // Broadcast extra 4-float column min/max rows ONCE per bx slice:
        for (int e = 0; e < extraUsed.Length; e++)
        {
            if (!extraUsed[e]) continue;
            il.Emit(OpCodes.Ldloc, extraMinPtrs[e]!);
            il.Emit(OpCodes.Ldloc, bxIdx);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Ldc_I4_4);
            il.Emit(OpCodes.Shl);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Call, LoadBroadcast128Helper);
            il.Emit(OpCodes.Stloc, extraMinVecs[3 + e]!);

            il.Emit(OpCodes.Ldloc, extraMaxPtrs[e]!);
            il.Emit(OpCodes.Ldloc, bxIdx);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Ldc_I4_4);
            il.Emit(OpCodes.Shl);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Call, LoadBroadcast128Helper);
            il.Emit(OpCodes.Stloc, extraMaxVecs[3 + e]!);
        }

        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Stloc, yHalfIdx);
        il.Emit(OpCodes.Ldloc, vYBaseLo);
        il.Emit(OpCodes.Stloc, vYLo);

        il.MarkLabel(yHalfLoopStart);

        if (hasSkips)
        {
            il.Emit(OpCodes.Ldc_I8, 0L);
            il.Emit(OpCodes.Stloc, skipMaskLoc!);
        }

        for (int i = 0; i < nLen; i++)
        {
            ref readonly var inst = ref flat[i];
            if (inst.Op == GraphOp2.Constant) continue;

            Label? skipNodeLbl = null;
            if (hasSkips && (skippableMask & (1UL << i)) != 0)
            {
                skipNodeLbl = il.DefineLabel();
                il.Emit(OpCodes.Ldloc, skipMaskLoc!);
                il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << i)));
                il.Emit(OpCodes.And);
                il.Emit(OpCodes.Brtrue, skipNodeLbl.Value);
            }

            EmitIntervalNodeBody(
                il, flat, i, loLocs, hiLocs,
                vZero, vOne, vSignMask, vTmp0, vTmp1, vTmp2, vTmp3,
                vXLo, vYLo, vZLo, vExtent, vHalfExt, halfExtScalar, vCz,
                vOrigX, vOrigY, vOrigZ, extraMinVecs, extraMaxVecs, skipMaskLoc);

            if (hasSkips && (inst.SkipWhenAllZero | inst.SkipWhenAllNonZero) != 0)
                EmitUpdateIntervalSkipMask(il, loLocs[i]!, hiLocs[i]!, vZero, skipMaskLoc!, inst.SkipWhenAllZero, inst.SkipWhenAllNonZero);

            if (skipNodeLbl.HasValue)
                il.MarkLabel(skipNodeLbl.Value);
        }

        // Store 8 output (lo, hi) floats:
        il.Emit(OpCodes.Ldarg_S, (byte)12);
        il.Emit(OpCodes.Ldloc, byteOff);
        il.Emit(OpCodes.Add);
        EmitLoadIntervalSide(il, outputs[0], isHi: false, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Call, AvxStore);

        il.Emit(OpCodes.Ldarg_S, (byte)13);
        il.Emit(OpCodes.Ldloc, byteOff);
        il.Emit(OpCodes.Add);
        EmitLoadIntervalSide(il, outputs[0], isHi: true, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Call, AvxStore);

        // byteOff += 32;
        il.Emit(OpCodes.Ldloc, byteOff);
        il.Emit(OpCodes.Ldc_I4, 32);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Stloc, byteOff);

        // if (++yHalfIdx < 2) { vYLo = vYBaseHi; goto yHalfLoopStart; }
        il.Emit(OpCodes.Ldloc, yHalfIdx);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Dup);
        il.Emit(OpCodes.Stloc, yHalfIdx);
        il.Emit(OpCodes.Ldc_I4_2);
        Label afterYHalf = il.DefineLabel();
        il.Emit(OpCodes.Bge, afterYHalf);
        il.Emit(OpCodes.Ldloc, vYBaseHi);
        il.Emit(OpCodes.Stloc, vYLo);
        il.Emit(OpCodes.Br, yHalfLoopStart);

        il.MarkLabel(afterYHalf);

        // vXLo = Avx.Add(vXLo, vXStep); if (++bxIdx < 4) goto bxLoopStart;
        il.Emit(OpCodes.Ldloc, bxIdx);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Dup);
        il.Emit(OpCodes.Stloc, bxIdx);
        il.Emit(OpCodes.Ldc_I4_4);
        Label endIntervalBrick = il.DefineLabel();
        il.Emit(OpCodes.Bge, endIntervalBrick);
        il.Emit(OpCodes.Ldloc, vXLo);
        il.Emit(OpCodes.Ldloc, vXStep);
        il.Emit(OpCodes.Call, AvxAdd);
        il.Emit(OpCodes.Stloc, vXLo);
        il.Emit(OpCodes.Br, bxLoopStart);

        il.MarkLabel(endIntervalBrick);
        il.Emit(OpCodes.Ret);

        return dm.CreateDelegate<Avx2IntervalBrick64Kernel>();
    }

    private static void EmitIntervalNodeBody(
        ILGenerator il,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat,
        int nodeId,
        LocalBuilder?[] loLocs, LocalBuilder?[] hiLocs,
        LocalBuilder vZero, LocalBuilder vOne, LocalBuilder vSignMask,
        LocalBuilder vTmp0, LocalBuilder vTmp1, LocalBuilder vTmp2, LocalBuilder vTmp3,
        LocalBuilder vXLo, LocalBuilder vYLo, LocalBuilder vZLo,
        LocalBuilder vExtent, LocalBuilder vHalfExt, LocalBuilder halfExtScalar, LocalBuilder? vCz,
        LocalBuilder? vOrigX, LocalBuilder? vOrigY, LocalBuilder? vOrigZ,
        LocalBuilder?[] extraMinVecs, LocalBuilder?[] extraMaxVecs,
        LocalBuilder? skipMaskLoc)
    {
        ref readonly var inst = ref flat[nodeId];
        LocalBuilder dstLo = loLocs[nodeId]!;
        LocalBuilder dstHi = hiLocs[nodeId]!;

        switch (inst.Op)
        {
            case GraphOp2.Constant:
                break;

            case GraphOp2.Input:
                if (inst.InputIndex is 0 or 1 or 2)
                {
                    LocalBuilder vOrig = inst.InputIndex == 0 ? vOrigX! : (inst.InputIndex == 1 ? vOrigY! : vOrigZ!);
                    LocalBuilder vCoord = inst.InputIndex == 0 ? vXLo : (inst.InputIndex == 1 ? vYLo : vZLo);
                    il.Emit(OpCodes.Ldloc, vOrig);
                    il.Emit(OpCodes.Ldloc, vCoord);
                    il.Emit(OpCodes.Call, AvxAdd);
                    il.Emit(OpCodes.Dup);
                    il.Emit(OpCodes.Stloc, dstLo);
                    il.Emit(OpCodes.Ldloc, vExtent);
                    il.Emit(OpCodes.Call, AvxAdd);
                    il.Emit(OpCodes.Stloc, dstHi);
                }
                else
                {
                    il.Emit(OpCodes.Ldloc, extraMinVecs[inst.InputIndex]!);
                    il.Emit(OpCodes.Stloc, dstLo);
                    il.Emit(OpCodes.Ldloc, extraMaxVecs[inst.InputIndex]!);
                    il.Emit(OpCodes.Stloc, dstHi);
                }
                break;

            case GraphOp2.Add:
                EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                EmitLoadIntervalSide(il, inst.B, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxAdd);
                il.Emit(OpCodes.Stloc, dstLo);
                EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                EmitLoadIntervalSide(il, inst.B, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxAdd);
                il.Emit(OpCodes.Stloc, dstHi);
                break;

            case GraphOp2.Subtract:
                if (inst.A == inst.B)
                {
                    il.Emit(OpCodes.Ldloc, vZero);
                    il.Emit(OpCodes.Stloc, dstLo);
                    il.Emit(OpCodes.Ldloc, vZero);
                    il.Emit(OpCodes.Stloc, dstHi);
                }
                else
                {
                    // Store dstLo into vTmp0 first in case dstLo aliases one of the inputs!
                    EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                    EmitLoadIntervalSide(il, inst.B, true, flat, loLocs, hiLocs, vZero, vOne);
                    il.Emit(OpCodes.Call, AvxSub);
                    il.Emit(OpCodes.Stloc, vTmp0);
                    EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                    EmitLoadIntervalSide(il, inst.B, false, flat, loLocs, hiLocs, vZero, vOne);
                    il.Emit(OpCodes.Call, AvxSub);
                    il.Emit(OpCodes.Stloc, dstHi);
                    il.Emit(OpCodes.Ldloc, vTmp0);
                    il.Emit(OpCodes.Stloc, dstLo);
                }
                break;

            case GraphOp2.Multiply:
                EmitIntervalMultiply(il, inst.A, inst.B, flat, loLocs, hiLocs, vZero, vOne, vTmp0, vTmp1, vTmp2, dstLo, dstHi);
                break;

            case GraphOp2.MultiplyAdd:
                EmitIntervalMultiply(il, inst.A, inst.B, flat, loLocs, hiLocs, vZero, vOne, vTmp0, vTmp1, vTmp2, vTmp0, vTmp1);
                il.Emit(OpCodes.Ldloc, vTmp0);
                EmitLoadIntervalSide(il, inst.C, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxAdd);
                il.Emit(OpCodes.Stloc, vTmp2);
                il.Emit(OpCodes.Ldloc, vTmp1);
                EmitLoadIntervalSide(il, inst.C, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxAdd);
                il.Emit(OpCodes.Stloc, dstHi);
                il.Emit(OpCodes.Ldloc, vTmp2);
                il.Emit(OpCodes.Stloc, dstLo);
                break;

            case GraphOp2.Divide:
                EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                EmitLoadIntervalSide(il, inst.B, false, flat, loLocs, hiLocs, vZero, vOne);
                EmitLoadIntervalSide(il, inst.B, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Ldloca, dstLo);
                il.Emit(OpCodes.Ldloca, dstHi);
                il.Emit(OpCodes.Call, IntervalDivideHelper);
                break;

            case GraphOp2.Negate:
                EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Ldloc, vSignMask);
                il.Emit(OpCodes.Call, AvxXor);
                il.Emit(OpCodes.Stloc, vTmp0);
                EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Ldloc, vSignMask);
                il.Emit(OpCodes.Call, AvxXor);
                il.Emit(OpCodes.Stloc, dstHi);
                il.Emit(OpCodes.Ldloc, vTmp0);
                il.Emit(OpCodes.Stloc, dstLo);
                break;

            case GraphOp2.Abs:
                // hasZero = (aLo <= 0) & (aHi >= 0); m1 = |aLo|, m2 = |aHi|; lo = AndNot(hasZero, Min(m1, m2)), hi = Max(m1, m2)
                EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Ldloc, vZero);
                il.Emit(OpCodes.Call, AvxCmpLe);
                EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Ldloc, vZero);
                il.Emit(OpCodes.Call, AvxCmpGe);
                il.Emit(OpCodes.Call, AvxAnd);
                il.Emit(OpCodes.Stloc, vTmp2);

                il.Emit(OpCodes.Ldloc, vSignMask);
                EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxAndNot);
                il.Emit(OpCodes.Stloc, vTmp0);

                il.Emit(OpCodes.Ldloc, vSignMask);
                EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxAndNot);
                il.Emit(OpCodes.Stloc, vTmp1);

                il.Emit(OpCodes.Ldloc, vTmp2);
                il.Emit(OpCodes.Ldloc, vTmp0);
                il.Emit(OpCodes.Ldloc, vTmp1);
                il.Emit(OpCodes.Call, AvxMin);
                il.Emit(OpCodes.Call, AvxAndNot);
                il.Emit(OpCodes.Stloc, dstLo);

                il.Emit(OpCodes.Ldloc, vTmp0);
                il.Emit(OpCodes.Ldloc, vTmp1);
                il.Emit(OpCodes.Call, AvxMax);
                il.Emit(OpCodes.Stloc, dstHi);
                break;

            case GraphOp2.Min:
                EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                EmitLoadIntervalSide(il, inst.B, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMin);
                il.Emit(OpCodes.Stloc, dstLo);
                EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                EmitLoadIntervalSide(il, inst.B, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMin);
                il.Emit(OpCodes.Stloc, dstHi);
                break;

            case GraphOp2.Max:
                EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                EmitLoadIntervalSide(il, inst.B, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMax);
                il.Emit(OpCodes.Stloc, dstLo);
                EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                EmitLoadIntervalSide(il, inst.B, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMax);
                il.Emit(OpCodes.Stloc, dstHi);
                break;

            case GraphOp2.Floor:
                EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxFloor);
                il.Emit(OpCodes.Stloc, dstLo);
                EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxFloor);
                il.Emit(OpCodes.Stloc, dstHi);
                break;

            case GraphOp2.Sqrt:
                il.Emit(OpCodes.Ldloc, vZero);
                EmitLoadIntervalSide(il, inst.A, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMax);
                il.Emit(OpCodes.Call, AvxSqrt);
                il.Emit(OpCodes.Stloc, dstLo);
                il.Emit(OpCodes.Ldloc, vZero);
                EmitLoadIntervalSide(il, inst.A, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMax);
                il.Emit(OpCodes.Call, AvxSqrt);
                il.Emit(OpCodes.Stloc, dstHi);
                break;

            case GraphOp2.LessThan:
                // defTrue = aHi < bLo; defFalse = aLo >= bHi
                EmitIntervalCompare(il, inst.A, inst.B, aTrueHi: true, bTrueHi: false, AvxCmpLt, aFalseHi: false, bFalseHi: true, AvxCmpGe, flat, loLocs, hiLocs, vZero, vOne, vTmp0, dstLo, dstHi);
                break;
            case GraphOp2.LessThanOrEqual:
                // defTrue = aHi <= bLo; defFalse = aLo > bHi
                EmitIntervalCompare(il, inst.A, inst.B, aTrueHi: true, bTrueHi: false, AvxCmpLe, aFalseHi: false, bFalseHi: true, AvxCmpGt, flat, loLocs, hiLocs, vZero, vOne, vTmp0, dstLo, dstHi);
                break;
            case GraphOp2.GreaterThan:
                // defTrue = aLo > bHi; defFalse = aHi <= bLo
                EmitIntervalCompare(il, inst.A, inst.B, aTrueHi: false, bTrueHi: true, AvxCmpGt, aFalseHi: true, bFalseHi: false, AvxCmpLe, flat, loLocs, hiLocs, vZero, vOne, vTmp0, dstLo, dstHi);
                break;
            case GraphOp2.GreaterThanOrEqual:
                // defTrue = aLo >= bHi; defFalse = aHi < bLo
                EmitIntervalCompare(il, inst.A, inst.B, aTrueHi: false, bTrueHi: true, AvxCmpGe, aFalseHi: true, bFalseHi: false, AvxCmpLt, flat, loLocs, hiLocs, vZero, vOne, vTmp0, dstLo, dstHi);
                break;

            case GraphOp2.Not:
                // aTrue = (aLo > 0) | (aHi < 0); aFalse = (aLo == 0) & (aHi == 0); lo = aFalse & 1, hi = AndNot(aTrue, 1)
                EmitIntervalTruthMasks(il, inst.A, flat, loLocs, hiLocs, vZero, vOne, vTmp0, vTmp1);
                il.Emit(OpCodes.Ldloc, vTmp1);
                il.Emit(OpCodes.Ldloc, vOne);
                il.Emit(OpCodes.Call, AvxAnd);
                il.Emit(OpCodes.Stloc, dstLo);
                il.Emit(OpCodes.Ldloc, vTmp0);
                il.Emit(OpCodes.Ldloc, vOne);
                il.Emit(OpCodes.Call, AvxAndNot);
                il.Emit(OpCodes.Stloc, dstHi);
                break;

            case GraphOp2.And:
                EmitIntervalLogical(il, isAnd: true, inst.A, inst.B, flat, loLocs, hiLocs, vZero, vOne, vTmp0, vTmp1, vTmp2, vTmp3, skipMaskLoc, dstLo, dstHi);
                break;

            case GraphOp2.Or:
                EmitIntervalLogical(il, isAnd: false, inst.A, inst.B, flat, loLocs, hiLocs, vZero, vOne, vTmp0, vTmp1, vTmp2, vTmp3, skipMaskLoc, dstLo, dstHi);
                break;

            case GraphOp2.Select:
                EmitIntervalSelect(il, inst.A, inst.B, inst.C, flat, loLocs, hiLocs, vZero, vOne, vTmp0, vTmp1, vTmp2, skipMaskLoc, dstLo, dstHi);
                break;

            case GraphOp2.Noise2D:
            case GraphOp2.Noise3D:
                // EvalIntervalNoise{2D|3D}Affine8(templates + firstOctave, origins + firstOctave, octCount, cx, cy, cz, halfExt, out dstLo, out dstHi)
                il.Emit(OpCodes.Ldarg_0);
                if (inst.FirstOctave != 0) { il.Emit(OpCodes.Ldc_I4, inst.FirstOctave * TemplateSize); il.Emit(OpCodes.Add); }
                il.Emit(OpCodes.Ldarg_1);
                if (inst.FirstOctave != 0) { il.Emit(OpCodes.Ldc_I4, inst.FirstOctave * OriginSize); il.Emit(OpCodes.Add); }
                il.Emit(OpCodes.Ldc_I4, inst.OctaveCount);
                il.Emit(OpCodes.Ldloc, vXLo);
                il.Emit(OpCodes.Ldloc, vHalfExt);
                il.Emit(OpCodes.Call, AvxAdd);
                il.Emit(OpCodes.Ldloc, vYLo);
                il.Emit(OpCodes.Ldloc, vHalfExt);
                il.Emit(OpCodes.Call, AvxAdd);
                il.Emit(OpCodes.Ldloc, vCz!);
                il.Emit(OpCodes.Ldloc, halfExtScalar);
                il.Emit(OpCodes.Ldloca, dstLo);
                il.Emit(OpCodes.Ldloca, dstHi);
                MethodInfo noiseHelper = inst.Op == GraphOp2.Noise2D
                    ? EvalIntervalNoise2DAffine8Helper
                    : inst.NoiseType switch
                    {
                        NoiseType2.Gradient => EvalIntervalGrad3Affine8Helper,
                        NoiseType2.Simplex => EvalIntervalSimplex3Affine8Helper,
                        _ => EvalIntervalNoise3DAffine8Helper
                    };
                il.Emit(OpCodes.Call, noiseHelper);
                break;
        }
    }

    private static void EmitIntervalMultiply(
        ILGenerator il, int a, int b,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] loLocs, LocalBuilder?[] hiLocs,
        LocalBuilder vZero, LocalBuilder vOne,
        LocalBuilder vTmp0, LocalBuilder vTmp1, LocalBuilder vTmp2,
        LocalBuilder dstLo, LocalBuilder dstHi)
    {
        if (a == b)
        {
            // Square: hasZero = (aLo <= 0) & (aHi >= 0); m1 = aLo*aLo, m2 = aHi*aHi; lo = AndNot(hasZero, Min(m1, m2)), hi = Max(m1, m2)
            EmitLoadIntervalSide(il, a, false, flat, loLocs, hiLocs, vZero, vOne);
            il.Emit(OpCodes.Ldloc, vZero);
            il.Emit(OpCodes.Call, AvxCmpLe);
            EmitLoadIntervalSide(il, a, true, flat, loLocs, hiLocs, vZero, vOne);
            il.Emit(OpCodes.Ldloc, vZero);
            il.Emit(OpCodes.Call, AvxCmpGe);
            il.Emit(OpCodes.Call, AvxAnd);
            il.Emit(OpCodes.Stloc, vTmp2);

            EmitLoadIntervalSide(il, a, false, flat, loLocs, hiLocs, vZero, vOne);
            il.Emit(OpCodes.Dup);
            il.Emit(OpCodes.Call, AvxMul);
            il.Emit(OpCodes.Stloc, vTmp0);

            EmitLoadIntervalSide(il, a, true, flat, loLocs, hiLocs, vZero, vOne);
            il.Emit(OpCodes.Dup);
            il.Emit(OpCodes.Call, AvxMul);
            il.Emit(OpCodes.Stloc, vTmp1);

            il.Emit(OpCodes.Ldloc, vTmp2);
            il.Emit(OpCodes.Ldloc, vTmp0);
            il.Emit(OpCodes.Ldloc, vTmp1);
            il.Emit(OpCodes.Call, AvxMin);
            il.Emit(OpCodes.Call, AvxAndNot);
            // Leave lo on eval stack so dstLo aliasing vTmp0 cannot clobber vTmp0 before AvxMax!

            il.Emit(OpCodes.Ldloc, vTmp0);
            il.Emit(OpCodes.Ldloc, vTmp1);
            il.Emit(OpCodes.Call, AvxMax);
            il.Emit(OpCodes.Stloc, dstHi);
            il.Emit(OpCodes.Stloc, dstLo);
            return;
        }

        if (flat[b].Op == GraphOp2.Constant || flat[a].Op == GraphOp2.Constant)
        {
            int varId = flat[b].Op == GraphOp2.Constant ? a : b;
            float k = flat[b].Op == GraphOp2.Constant ? flat[b].Constant : flat[a].Constant;
            if (k >= 0f)
            {
                EmitLoadIntervalSide(il, varId, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Ldc_R4, k);
                il.Emit(OpCodes.Call, VecCreateF);
                il.Emit(OpCodes.Call, AvxMul);
                il.Emit(OpCodes.Stloc, dstLo);

                EmitLoadIntervalSide(il, varId, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Ldc_R4, k);
                il.Emit(OpCodes.Call, VecCreateF);
                il.Emit(OpCodes.Call, AvxMul);
                il.Emit(OpCodes.Stloc, dstHi);
            }
            else
            {
                EmitLoadIntervalSide(il, varId, true, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Ldc_R4, k);
                il.Emit(OpCodes.Call, VecCreateF);
                il.Emit(OpCodes.Call, AvxMul);
                il.Emit(OpCodes.Stloc, vTmp2);

                EmitLoadIntervalSide(il, varId, false, flat, loLocs, hiLocs, vZero, vOne);
                il.Emit(OpCodes.Ldc_R4, k);
                il.Emit(OpCodes.Call, VecCreateF);
                il.Emit(OpCodes.Call, AvxMul);
                il.Emit(OpCodes.Stloc, dstHi);

                il.Emit(OpCodes.Ldloc, vTmp2);
                il.Emit(OpCodes.Stloc, dstLo);
            }
            return;
        }

        EmitLoadIntervalSide(il, a, false, flat, loLocs, hiLocs, vZero, vOne);
        EmitLoadIntervalSide(il, a, true, flat, loLocs, hiLocs, vZero, vOne);
        EmitLoadIntervalSide(il, b, false, flat, loLocs, hiLocs, vZero, vOne);
        EmitLoadIntervalSide(il, b, true, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Ldloca, dstLo);
        il.Emit(OpCodes.Ldloca, dstHi);
        il.Emit(OpCodes.Call, IntervalMultiplyHelper);
    }

    private static void EmitIntervalCompare(
        ILGenerator il, int a, int b,
        bool aTrueHi, bool bTrueHi, MethodInfo trueCmp,
        bool aFalseHi, bool bFalseHi, MethodInfo falseCmp,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] loLocs, LocalBuilder?[] hiLocs,
        LocalBuilder vZero, LocalBuilder vOne, LocalBuilder vTmp0,
        LocalBuilder dstLo, LocalBuilder dstHi)
    {
        EmitLoadIntervalSide(il, a, aTrueHi, flat, loLocs, hiLocs, vZero, vOne);
        EmitLoadIntervalSide(il, b, bTrueHi, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Call, trueCmp);
        il.Emit(OpCodes.Ldloc, vOne);
        il.Emit(OpCodes.Call, AvxAnd);
        il.Emit(OpCodes.Stloc, vTmp0);

        EmitLoadIntervalSide(il, a, aFalseHi, flat, loLocs, hiLocs, vZero, vOne);
        EmitLoadIntervalSide(il, b, bFalseHi, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Call, falseCmp);
        il.Emit(OpCodes.Ldloc, vOne);
        il.Emit(OpCodes.Call, AvxAndNot);
        il.Emit(OpCodes.Stloc, dstHi);

        il.Emit(OpCodes.Ldloc, vTmp0);
        il.Emit(OpCodes.Stloc, dstLo);
    }

    private static void EmitIntervalTruthMasks(
        ILGenerator il, int id,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] loLocs, LocalBuilder?[] hiLocs,
        LocalBuilder vZero, LocalBuilder vOne, LocalBuilder outTrueMask, LocalBuilder outFalseMask)
    {
        // outTrueMask = (lo > 0) | (hi < 0)
        EmitLoadIntervalSide(il, id, false, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vZero);
        il.Emit(OpCodes.Call, AvxCmpGt);
        EmitLoadIntervalSide(il, id, true, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vZero);
        il.Emit(OpCodes.Call, AvxCmpLt);
        il.Emit(OpCodes.Call, AvxOr);
        il.Emit(OpCodes.Stloc, outTrueMask);

        // outFalseMask = (lo == 0) & (hi == 0)
        EmitLoadIntervalSide(il, id, false, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vZero);
        il.Emit(OpCodes.Call, AvxCmpEq);
        EmitLoadIntervalSide(il, id, true, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vZero);
        il.Emit(OpCodes.Call, AvxCmpEq);
        il.Emit(OpCodes.Call, AvxAnd);
        il.Emit(OpCodes.Stloc, outFalseMask);
    }

    private static void EmitIntervalLogical(
        ILGenerator il, bool isAnd, int a, int b,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] loLocs, LocalBuilder?[] hiLocs,
        LocalBuilder vZero, LocalBuilder vOne,
        LocalBuilder vTmp0, LocalBuilder vTmp1, LocalBuilder vTmp2, LocalBuilder vTmp3,
        LocalBuilder? skipMaskLoc, LocalBuilder dstLo, LocalBuilder dstHi)
    {
        Label? done = null;
        if (skipMaskLoc is not null && b < 64)
        {
            Label evalBoth = il.DefineLabel();
            done = il.DefineLabel();
            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << b)));
            il.Emit(OpCodes.And);
            il.Emit(OpCodes.Brfalse, evalBoth);
            il.Emit(OpCodes.Ldloc, isAnd ? vZero : vOne);
            il.Emit(OpCodes.Stloc, dstLo);
            il.Emit(OpCodes.Ldloc, isAnd ? vZero : vOne);
            il.Emit(OpCodes.Stloc, dstHi);
            il.Emit(OpCodes.Br, done.Value);
            il.MarkLabel(evalBoth);
        }

        EmitIntervalTruthMasks(il, a, flat, loLocs, hiLocs, vZero, vOne, vTmp0, vTmp1);
        EmitIntervalTruthMasks(il, b, flat, loLocs, hiLocs, vZero, vOne, vTmp2, vTmp3);

        // And: resTrue = aTrue & bTrue, resFalse = aFalse | bFalse
        // Or:  resTrue = aTrue | bTrue, resFalse = aFalse & bFalse
        il.Emit(OpCodes.Ldloc, vTmp0);
        il.Emit(OpCodes.Ldloc, vTmp2);
        il.Emit(OpCodes.Call, isAnd ? AvxAnd : AvxOr);
        il.Emit(OpCodes.Ldloc, vOne);
        il.Emit(OpCodes.Call, AvxAnd);
        il.Emit(OpCodes.Stloc, dstLo);

        il.Emit(OpCodes.Ldloc, vTmp1);
        il.Emit(OpCodes.Ldloc, vTmp3);
        il.Emit(OpCodes.Call, isAnd ? AvxOr : AvxAnd);
        il.Emit(OpCodes.Ldloc, vOne);
        il.Emit(OpCodes.Call, AvxAndNot);
        il.Emit(OpCodes.Stloc, dstHi);

        if (done.HasValue)
            il.MarkLabel(done.Value);
    }

    private static void EmitIntervalSelect(
        ILGenerator il, int cond, int ifTrue, int ifFalse,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] loLocs, LocalBuilder?[] hiLocs,
        LocalBuilder vZero, LocalBuilder vOne,
        LocalBuilder vTmp0, LocalBuilder vTmp1, LocalBuilder vTmp2,
        LocalBuilder? skipMaskLoc, LocalBuilder dstLo, LocalBuilder dstHi)
    {
        Label? done = null;
        if (skipMaskLoc is not null && ifTrue < 64 && ifFalse < 64)
        {
            Label checkTrueSkipped = il.DefineLabel();
            Label doBlend = il.DefineLabel();
            done = il.DefineLabel();

            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << ifFalse)));
            il.Emit(OpCodes.And);
            il.Emit(OpCodes.Brfalse, checkTrueSkipped);
            EmitLoadIntervalSide(il, ifTrue, false, flat, loLocs, hiLocs, vZero, vOne);
            il.Emit(OpCodes.Stloc, dstLo);
            EmitLoadIntervalSide(il, ifTrue, true, flat, loLocs, hiLocs, vZero, vOne);
            il.Emit(OpCodes.Stloc, dstHi);
            il.Emit(OpCodes.Br, done.Value);

            il.MarkLabel(checkTrueSkipped);
            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << ifTrue)));
            il.Emit(OpCodes.And);
            il.Emit(OpCodes.Brfalse, doBlend);
            EmitLoadIntervalSide(il, ifFalse, false, flat, loLocs, hiLocs, vZero, vOne);
            il.Emit(OpCodes.Stloc, dstLo);
            EmitLoadIntervalSide(il, ifFalse, true, flat, loLocs, hiLocs, vZero, vOne);
            il.Emit(OpCodes.Stloc, dstHi);
            il.Emit(OpCodes.Br, done.Value);

            il.MarkLabel(doBlend);
        }

        EmitIntervalTruthMasks(il, cond, flat, loLocs, hiLocs, vZero, vOne, vTmp0, vTmp1);

        // dstLo = Blend(Blend(Min(bLo, cLo), cLo, cFalse), bLo, cTrue) -> stage in vTmp2 in case dstLo aliases b/c
        EmitLoadIntervalSide(il, ifTrue, false, flat, loLocs, hiLocs, vZero, vOne);
        EmitLoadIntervalSide(il, ifFalse, false, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Call, AvxMin);
        EmitLoadIntervalSide(il, ifFalse, false, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vTmp1);
        il.Emit(OpCodes.Call, AvxBlendVar);
        EmitLoadIntervalSide(il, ifTrue, false, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vTmp0);
        il.Emit(OpCodes.Call, AvxBlendVar);
        il.Emit(OpCodes.Stloc, vTmp2);

        // dstHi = Blend(Blend(Max(bHi, cHi), cHi, cFalse), bHi, cTrue)
        EmitLoadIntervalSide(il, ifTrue, true, flat, loLocs, hiLocs, vZero, vOne);
        EmitLoadIntervalSide(il, ifFalse, true, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Call, AvxMax);
        EmitLoadIntervalSide(il, ifFalse, true, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vTmp1);
        il.Emit(OpCodes.Call, AvxBlendVar);
        EmitLoadIntervalSide(il, ifTrue, true, flat, loLocs, hiLocs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vTmp0);
        il.Emit(OpCodes.Call, AvxBlendVar);
        il.Emit(OpCodes.Stloc, dstHi);

        il.Emit(OpCodes.Ldloc, vTmp2);
        il.Emit(OpCodes.Stloc, dstLo);

        if (done.HasValue)
            il.MarkLabel(done.Value);
    }

    private static void EmitUpdateIntervalSkipMask(
        ILGenerator il, LocalBuilder loLoc, LocalBuilder hiLoc, LocalBuilder vZero,
        LocalBuilder skipMaskLoc, ulong skipZero, ulong skipNonZero)
    {
        Label done = il.DefineLabel();
        if (skipZero != 0UL)
        {
            Label notAllZero = il.DefineLabel();
            il.Emit(OpCodes.Ldloc, loLoc);
            il.Emit(OpCodes.Ldloc, vZero);
            il.Emit(OpCodes.Call, AvxCmpEq);
            il.Emit(OpCodes.Ldloc, hiLoc);
            il.Emit(OpCodes.Ldloc, vZero);
            il.Emit(OpCodes.Call, AvxCmpEq);
            il.Emit(OpCodes.Call, AvxAnd);
            il.Emit(OpCodes.Call, AvxMoveMask);
            il.Emit(OpCodes.Ldc_I4, 0xFF);
            il.Emit(OpCodes.Bne_Un, notAllZero);
            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)skipZero));
            il.Emit(OpCodes.Or);
            il.Emit(OpCodes.Stloc, skipMaskLoc);
            il.Emit(OpCodes.Br, done);
            il.MarkLabel(notAllZero);
        }

        if (skipNonZero != 0UL)
        {
            il.Emit(OpCodes.Ldloc, loLoc);
            il.Emit(OpCodes.Ldloc, vZero);
            il.Emit(OpCodes.Call, AvxCmpGt);
            il.Emit(OpCodes.Ldloc, hiLoc);
            il.Emit(OpCodes.Ldloc, vZero);
            il.Emit(OpCodes.Call, AvxCmpLt);
            il.Emit(OpCodes.Call, AvxOr);
            il.Emit(OpCodes.Call, AvxMoveMask);
            il.Emit(OpCodes.Ldc_I4, 0xFF);
            il.Emit(OpCodes.Bne_Un, done);
            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)skipNonZero));
            il.Emit(OpCodes.Or);
            il.Emit(OpCodes.Stloc, skipMaskLoc);
        }

        il.MarkLabel(done);
    }

    private static void EmitRowBaseScalar(
        ILGenerator il, int slot, int fracOff, float mY, float mZ, byte argLy, byte argLz)
    {
        if (mY != 0f && mZ != 0f)
        {
            il.Emit(OpCodes.Ldarg_S, argLy);
            il.Emit(OpCodes.Ldc_R4, mY);
            il.Emit(OpCodes.Ldarg_S, argLz);
            il.Emit(OpCodes.Ldc_R4, mZ);
            EmitLoadOriginFloat(il, 0, slot, fracOff);
            il.Emit(OpCodes.Call, MathFma);
            il.Emit(OpCodes.Call, MathFma);
        }
        else if (mY != 0f)
        {
            il.Emit(OpCodes.Ldarg_S, argLy);
            il.Emit(OpCodes.Ldc_R4, mY);
            EmitLoadOriginFloat(il, 0, slot, fracOff);
            il.Emit(OpCodes.Call, MathFma);
        }
        else if (mZ != 0f)
        {
            il.Emit(OpCodes.Ldarg_S, argLz);
            il.Emit(OpCodes.Ldc_R4, mZ);
            EmitLoadOriginFloat(il, 0, slot, fracOff);
            il.Emit(OpCodes.Call, MathFma);
        }
        else
        {
            EmitLoadOriginFloat(il, 0, slot, fracOff);
        }
    }

    private static void EmitLoadOriginInt(ILGenerator il, byte argOrigins, int slot, int fieldOffset)
    {
        il.Emit(OpCodes.Ldarg_S, argOrigins);
        int byteOff = slot * OriginSize + fieldOffset;
        if (byteOff != 0)
        {
            il.Emit(OpCodes.Ldc_I4, byteOff);
            il.Emit(OpCodes.Add);
        }
        il.Emit(OpCodes.Ldind_I4);
    }

    private static void EmitLoadOriginFloat(ILGenerator il, byte argOrigins, int slot, int fieldOffset)
    {
        il.Emit(OpCodes.Ldarg_S, argOrigins);
        int byteOff = slot * OriginSize + fieldOffset;
        if (byteOff != 0)
        {
            il.Emit(OpCodes.Ldc_I4, byteOff);
            il.Emit(OpCodes.Add);
        }
        il.Emit(OpCodes.Ldind_R4);
    }

    private static void EmitLoadInputChannel(
        ILGenerator il, int channel, int inputCount,
        byte argPlanarIn, byte argInterleavedIn,
        LocalBuilder elemOff, LocalBuilder vIdx, LocalBuilder dstLoc)
    {
        Label useInterleaved = il.DefineLabel();
        Label done = il.DefineLabel();

        il.Emit(OpCodes.Ldarg_S, argPlanarIn);
        il.Emit(OpCodes.Brfalse, useInterleaved);

        // Planar load: Avx.LoadVector256(planarInPtrs[channel] + elemOff)
        il.Emit(OpCodes.Ldarg_S, argPlanarIn);
        if (channel != 0)
        {
            il.Emit(OpCodes.Ldc_I4, channel * sizeof(nint));
            il.Emit(OpCodes.Add);
        }
        il.Emit(OpCodes.Ldind_I);
        il.Emit(OpCodes.Ldloc, elemOff);
        il.Emit(OpCodes.Ldc_I4_2);
        il.Emit(OpCodes.Shl);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Call, AvxLoad);
        il.Emit(OpCodes.Stloc, dstLoc);
        il.Emit(OpCodes.Br, done);

        il.MarkLabel(useInterleaved);
        il.Emit(OpCodes.Ldarg_S, argInterleavedIn);
        il.Emit(OpCodes.Ldloc, vIdx);
        il.Emit(OpCodes.Ldc_I4, channel);
        il.Emit(OpCodes.Ldc_I4, inputCount);
        il.Emit(OpCodes.Call, LoadInterleavedHelper);
        il.Emit(OpCodes.Stloc, dstLoc);

        il.MarkLabel(done);
    }

    private static void EmitNodeBody(
        ILGenerator il,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat,
        int nodeId,
        ReadOnlySpan<GraphOctaveTemplate> templates,
        LocalBuilder?[] locs,
        LocalBuilder vZero, LocalBuilder vOne, LocalBuilder vSignMask, LocalBuilder vTmp,
        bool isGridMode,
        LocalBuilder vIn0, LocalBuilder vIn1, LocalBuilder vIn2,
        LocalBuilder?[]? rbX, LocalBuilder?[]? rbY, LocalBuilder?[]? rbZ,
        byte argOrigins, byte argOx, byte argOy, byte argOz,
        byte argExtraOrPlanarIn, byte argInterleavedIn, int inputCount,
        LocalBuilder elemOff, LocalBuilder vIdx,
        LocalBuilder? skipMaskLoc,
        LocalBuilder?[]? planarOnlyPtrs,
        LocalBuilder? vOrigX, LocalBuilder? vOrigY, LocalBuilder? vOrigZ,
        LocalBuilder?[]? brickExtraVecs = null)
    {
        ref readonly var inst = ref flat[nodeId];
        switch (inst.Op)
        {
            case GraphOp2.Constant:
                // Constants are inlined directly at use sites via EmitLoadNode.
                break;

            case GraphOp2.Input:
                if (inst.InputIndex is 0 or 1 or 2)
                {
                    LocalBuilder? vOrig = inst.InputIndex == 0 ? vOrigX : (inst.InputIndex == 1 ? vOrigY : vOrigZ);
                    LocalBuilder vCoord = inst.InputIndex == 0 ? vIn0 : (inst.InputIndex == 1 ? vIn1 : vIn2);
                    if (vOrig is not null)
                    {
                        il.Emit(OpCodes.Ldloc, vOrig);
                    }
                    else
                    {
                        byte argOrig = inst.InputIndex == 0 ? argOx : (inst.InputIndex == 1 ? argOy : argOz);
                        il.Emit(OpCodes.Ldarg_S, argOrig);
                        il.Emit(OpCodes.Call, VecCreateF);
                    }
                    il.Emit(OpCodes.Ldloc, vCoord);
                    il.Emit(OpCodes.Call, AvxAdd);
                    il.Emit(OpCodes.Stloc, locs[nodeId]!);
                }
                else if (brickExtraVecs is not null)
                {
                    il.Emit(OpCodes.Ldloc, brickExtraVecs[inst.InputIndex]!);
                    il.Emit(OpCodes.Stloc, locs[nodeId]!);
                }
                else if (planarOnlyPtrs is not null)
                {
                    // Planar-only fast path: elemOff is already a byte offset, channel pointer is hoisted.
                    il.Emit(OpCodes.Ldloc, planarOnlyPtrs[inst.InputIndex]!);
                    il.Emit(OpCodes.Ldloc, elemOff);
                    il.Emit(OpCodes.Add);
                    il.Emit(OpCodes.Call, AvxLoad);
                    il.Emit(OpCodes.Stloc, locs[nodeId]!);
                }
                else if (isGridMode)
                {
                    // Extra channel (3+) from extraInPtrs[InputIndex - 3] + elemOff
                    int extraIdx = inst.InputIndex - 3;
                    il.Emit(OpCodes.Ldarg_S, argExtraOrPlanarIn);
                    if (extraIdx != 0)
                    {
                        il.Emit(OpCodes.Ldc_I4, extraIdx * sizeof(nint));
                        il.Emit(OpCodes.Add);
                    }
                    il.Emit(OpCodes.Ldind_I);
                    il.Emit(OpCodes.Ldloc, elemOff);
                    il.Emit(OpCodes.Ldc_I4_2);
                    il.Emit(OpCodes.Shl);
                    il.Emit(OpCodes.Add);
                    il.Emit(OpCodes.Call, AvxLoad);
                    il.Emit(OpCodes.Stloc, locs[nodeId]!);
                }
                else
                {
                    EmitLoadInputChannel(il, inst.InputIndex, inputCount, argExtraOrPlanarIn, argInterleavedIn, elemOff, vIdx, locs[nodeId]!);
                }
                break;

            case GraphOp2.Add:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                EmitLoadNode(il, inst.B, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxAdd);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.Subtract:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                EmitLoadNode(il, inst.B, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxSub);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.Multiply:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                EmitLoadNode(il, inst.B, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMul);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.MultiplyAdd:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                EmitLoadNode(il, inst.B, flat, locs, vZero, vOne);
                EmitLoadNode(il, inst.C, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, FmaMulAdd);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.Divide:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                EmitLoadNode(il, inst.B, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxDiv);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.Negate:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Ldloc, vSignMask);
                il.Emit(OpCodes.Call, AvxXor);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.Abs:
                il.Emit(OpCodes.Ldloc, vSignMask);
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxAndNot);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.Min:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                EmitLoadNode(il, inst.B, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMin);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.Max:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                EmitLoadNode(il, inst.B, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMax);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.Floor:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxFloor);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.Sqrt:
                il.Emit(OpCodes.Ldloc, vZero);
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, AvxMax);
                il.Emit(OpCodes.Call, AvxSqrt);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.LessThan:
                EmitCompare(il, AvxCmpLt, inst.A, inst.B, flat, locs, vZero, vOne, locs[nodeId]!);
                break;
            case GraphOp2.LessThanOrEqual:
                EmitCompare(il, AvxCmpLe, inst.A, inst.B, flat, locs, vZero, vOne, locs[nodeId]!);
                break;
            case GraphOp2.GreaterThan:
                EmitCompare(il, AvxCmpGt, inst.A, inst.B, flat, locs, vZero, vOne, locs[nodeId]!);
                break;
            case GraphOp2.GreaterThanOrEqual:
                EmitCompare(il, AvxCmpGe, inst.A, inst.B, flat, locs, vZero, vOne, locs[nodeId]!);
                break;

            case GraphOp2.Not:
                EmitLoadNode(il, inst.A, flat, locs, vZero, vOne);
                il.Emit(OpCodes.Ldloc, vZero);
                il.Emit(OpCodes.Call, AvxCmpEq);
                il.Emit(OpCodes.Ldloc, vOne);
                il.Emit(OpCodes.Call, AvxAnd);
                il.Emit(OpCodes.Stloc, locs[nodeId]!);
                break;

            case GraphOp2.And:
                EmitLogical(il, isAnd: true, inst.A, inst.B, flat, locs, vZero, vOne, skipMaskLoc, locs[nodeId]!);
                break;

            case GraphOp2.Or:
                EmitLogical(il, isAnd: false, inst.A, inst.B, flat, locs, vZero, vOne, skipMaskLoc, locs[nodeId]!);
                break;

            case GraphOp2.Select:
                EmitSelect(il, inst.A, inst.B, inst.C, flat, locs, vZero, vOne, skipMaskLoc, locs[nodeId]!);
                break;

            case GraphOp2.Noise2D:
                EmitNoise(
                    il, is3D: false, in inst, flat, templates, locs,
                    vZero, vOne, vSignMask, vTmp, isGridMode, vIn0, vIn1, vIn2,
                    rbX, rbY, rbZ, argOrigins, locs[nodeId]!);
                break;

            case GraphOp2.Noise3D:
                EmitNoise(
                    il, is3D: true, in inst, flat, templates, locs,
                    vZero, vOne, vSignMask, vTmp, isGridMode, vIn0, vIn1, vIn2,
                    rbX, rbY, rbZ, argOrigins, locs[nodeId]!);
                break;
        }
    }

    private static void EmitCompare(
        ILGenerator il, MethodInfo cmp, int a, int b,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] locs,
        LocalBuilder vZero, LocalBuilder vOne, LocalBuilder dst)
    {
        EmitLoadNode(il, a, flat, locs, vZero, vOne);
        EmitLoadNode(il, b, flat, locs, vZero, vOne);
        il.Emit(OpCodes.Call, cmp);
        il.Emit(OpCodes.Ldloc, vOne);
        il.Emit(OpCodes.Call, AvxAnd);
        il.Emit(OpCodes.Stloc, dst);
    }

    private static void EmitLogical(
        ILGenerator il, bool isAnd, int a, int b,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] locs,
        LocalBuilder vZero, LocalBuilder vOne, LocalBuilder? skipMaskLoc, LocalBuilder dst)
    {
        Label? done = null;
        if (skipMaskLoc is not null && b < 64)
        {
            Label evalBoth = il.DefineLabel();
            done = il.DefineLabel();
            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << b)));
            il.Emit(OpCodes.And);
            il.Emit(OpCodes.Brfalse, evalBoth);
            il.Emit(OpCodes.Ldloc, isAnd ? vZero : vOne);
            il.Emit(OpCodes.Stloc, dst);
            il.Emit(OpCodes.Br, done.Value);
            il.MarkLabel(evalBoth);
        }

        EmitLoadNode(il, a, flat, locs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vZero);
        il.Emit(OpCodes.Call, AvxCmpNe);
        EmitLoadNode(il, b, flat, locs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vZero);
        il.Emit(OpCodes.Call, AvxCmpNe);
        il.Emit(OpCodes.Call, isAnd ? AvxAnd : AvxOr);
        il.Emit(OpCodes.Ldloc, vOne);
        il.Emit(OpCodes.Call, AvxAnd);
        il.Emit(OpCodes.Stloc, dst);

        if (done.HasValue)
            il.MarkLabel(done.Value);
    }

    private static void EmitSelect(
        ILGenerator il, int cond, int ifTrue, int ifFalse,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] locs,
        LocalBuilder vZero, LocalBuilder vOne, LocalBuilder? skipMaskLoc, LocalBuilder dst)
    {
        Label? done = null;
        if (skipMaskLoc is not null && ifTrue < 64 && ifFalse < 64)
        {
            Label checkTrueSkipped = il.DefineLabel();
            Label doBlend = il.DefineLabel();
            done = il.DefineLabel();

            // If ifFalse was skipped -> result = ifTrue
            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << ifFalse)));
            il.Emit(OpCodes.And);
            il.Emit(OpCodes.Brfalse, checkTrueSkipped);
            EmitLoadNode(il, ifTrue, flat, locs, vZero, vOne);
            il.Emit(OpCodes.Stloc, dst);
            il.Emit(OpCodes.Br, done.Value);

            il.MarkLabel(checkTrueSkipped);
            // If ifTrue was skipped -> result = ifFalse
            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)(1UL << ifTrue)));
            il.Emit(OpCodes.And);
            il.Emit(OpCodes.Brfalse, doBlend);
            EmitLoadNode(il, ifFalse, flat, locs, vZero, vOne);
            il.Emit(OpCodes.Stloc, dst);
            il.Emit(OpCodes.Br, done.Value);

            il.MarkLabel(doBlend);
        }

        // Avx.BlendVariable(ifFalse, ifTrue, CompareNotEqual(cond, zero))
        EmitLoadNode(il, ifFalse, flat, locs, vZero, vOne);
        EmitLoadNode(il, ifTrue, flat, locs, vZero, vOne);
        EmitLoadNode(il, cond, flat, locs, vZero, vOne);
        il.Emit(OpCodes.Ldloc, vZero);
        il.Emit(OpCodes.Call, AvxCmpNe);
        il.Emit(OpCodes.Call, AvxBlendVar);
        il.Emit(OpCodes.Stloc, dst);

        if (done.HasValue)
            il.MarkLabel(done.Value);
    }

    private static void EmitUpdateSkipMask(
        ILGenerator il, LocalBuilder condLoc, LocalBuilder vZero,
        LocalBuilder mmLoc, LocalBuilder skipMaskLoc, ulong skipZero, ulong skipNonZero)
    {
        il.Emit(OpCodes.Ldloc, condLoc);
        il.Emit(OpCodes.Ldloc, vZero);
        il.Emit(OpCodes.Call, AvxCmpNe);
        il.Emit(OpCodes.Call, AvxMoveMask);
        il.Emit(OpCodes.Stloc, mmLoc);

        Label done = il.DefineLabel();
        if (skipZero != 0UL)
        {
            Label notZero = il.DefineLabel();
            il.Emit(OpCodes.Ldloc, mmLoc);
            il.Emit(OpCodes.Brtrue, notZero);
            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)skipZero));
            il.Emit(OpCodes.Or);
            il.Emit(OpCodes.Stloc, skipMaskLoc);
            il.Emit(OpCodes.Br, done);
            il.MarkLabel(notZero);
        }

        if (skipNonZero != 0UL)
        {
            il.Emit(OpCodes.Ldloc, mmLoc);
            il.Emit(OpCodes.Ldc_I4, 0xFF);
            il.Emit(OpCodes.Bne_Un, done);
            il.Emit(OpCodes.Ldloc, skipMaskLoc);
            il.Emit(OpCodes.Ldc_I8, unchecked((long)skipNonZero));
            il.Emit(OpCodes.Or);
            il.Emit(OpCodes.Stloc, skipMaskLoc);
        }

        il.MarkLabel(done);
    }

    private static void EmitNoise(
        ILGenerator il, bool is3D, in CompiledGraph2.FlatInst inst,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat,
        ReadOnlySpan<GraphOctaveTemplate> templates, LocalBuilder?[] locs,
        LocalBuilder vZero, LocalBuilder vOne, LocalBuilder vSignMask, LocalBuilder vTmp,
        bool isGridMode, LocalBuilder vIn0, LocalBuilder vIn1, LocalBuilder vIn2,
        LocalBuilder?[]? rbX, LocalBuilder?[]? rbY, LocalBuilder?[]? rbZ,
        byte argOrigins, LocalBuilder dstLoc)
    {
        int count = inst.OctaveCount;
        if (count == 0)
        {
            il.Emit(OpCodes.Ldloc, vZero);
            il.Emit(OpCodes.Stloc, dstLoc);
            return;
        }

        for (int o = 0; o < count; o++)
        {
            int slot = inst.FirstOctave + o;
            ref readonly var t = ref templates[slot];

            // 1. Seed & BasePrimed vector broadcasts:
            il.Emit(OpCodes.Ldc_I4, t.Seed);
            il.Emit(OpCodes.Call, VecCreateI);
            EmitLoadOriginInt(il, argOrigins, slot, OffBasePx);
            il.Emit(OpCodes.Call, VecCreateI);
            EmitLoadOriginInt(il, argOrigins, slot, OffBasePy);
            il.Emit(OpCodes.Call, VecCreateI);
            if (is3D)
            {
                EmitLoadOriginInt(il, argOrigins, slot, OffBasePz);
                il.Emit(OpCodes.Call, VecCreateI);
            }

            // 2. Folded affine coordinate evaluation ux, uy[, uz]:
            if (isGridMode && t.IsAffineFolded && rbX is not null)
            {
                EmitAxisFromRowBase(il, vIn0, t.M00, rbX[slot]!);
                EmitAxisFromRowBase(il, vIn0, t.M10, rbY![slot]!);
                if (is3D) EmitAxisFromRowBase(il, vIn0, t.M20, rbZ![slot]!);
            }
            else
            {
                EmitAxisFull(il, inst.IsAffineFolded, inst.A, inst.B, is3D ? inst.C : -1, flat, locs, vIn0, vIn1, vIn2, t.M00, t.M01, t.M02, argOrigins, slot, OffFracX, t.IsAffineFolded, vZero, vOne, vTmp);
                EmitAxisFull(il, inst.IsAffineFolded, inst.A, inst.B, is3D ? inst.C : -1, flat, locs, vIn0, vIn1, vIn2, t.M10, t.M11, t.M12, argOrigins, slot, OffFracY, t.IsAffineFolded, vZero, vOne, vTmp);
                if (is3D) EmitAxisFull(il, inst.IsAffineFolded, inst.A, inst.B, inst.C, flat, locs, vIn0, vIn1, vIn2, t.M20, t.M21, t.M22, argOrigins, slot, OffFracZ, t.IsAffineFolded, vZero, vOne, vTmp);
            }

            // 3. Specialized unrolled kernel call (zero runtime switch!):
            if (!is3D)
            {
                switch (t.NoiseType)
                {
                    case NoiseType2.Gradient:
                        il.Emit(t.UseHermite ? OpCodes.Ldc_I4_1 : OpCodes.Ldc_I4_0);
                        il.Emit(OpCodes.Call, SampleGrad2);
                        break;
                    case NoiseType2.Simplex:
                        il.Emit(OpCodes.Call, SampleSimp2);
                        break;
                    case NoiseType2.Value:
                        il.Emit(OpCodes.Call, SampleVal2);
                        break;
                    default:
                        il.Emit(OpCodes.Call, SampleCell2);
                        break;
                }
            }
            else
            {
                switch (t.NoiseType)
                {
                    case NoiseType2.Gradient:
                        il.Emit(t.UseHermite ? OpCodes.Ldc_I4_1 : OpCodes.Ldc_I4_0);
                        il.Emit(OpCodes.Call, SampleGrad3);
                        break;
                    case NoiseType2.Simplex:
                        il.Emit(OpCodes.Call, SampleSimp3);
                        break;
                    case NoiseType2.Value:
                        il.Emit(OpCodes.Call, SampleVal3);
                        break;
                    default:
                        il.Emit(OpCodes.Call, SampleCell3);
                        break;
                }
            }

            // 4. Inline fractal shaping (zero instructions for None / FBm!):
            if (t.FractalType == FractalType2.Ridged)
            {
                il.Emit(OpCodes.Stloc, vTmp);
                il.Emit(OpCodes.Ldloc, vSignMask);
                il.Emit(OpCodes.Ldloc, vTmp);
                il.Emit(OpCodes.Call, AvxAndNot);
                il.Emit(OpCodes.Ldc_R4, 2f);
                il.Emit(OpCodes.Call, VecCreateF);
                float c = t.ZeroMeanSub ? (1f - FastKernels2.RidgedZeroMeanBias) : 1f;
                il.Emit(OpCodes.Ldc_R4, c);
                il.Emit(OpCodes.Call, VecCreateF);
                il.Emit(OpCodes.Call, FmaMulAddNeg);
            }
            else if (t.FractalType == FractalType2.Billow)
            {
                il.Emit(OpCodes.Stloc, vTmp);
                il.Emit(OpCodes.Ldloc, vSignMask);
                il.Emit(OpCodes.Ldloc, vTmp);
                il.Emit(OpCodes.Call, AvxAndNot);
                il.Emit(OpCodes.Ldc_R4, 2f);
                il.Emit(OpCodes.Call, VecCreateF);
                float c = t.ZeroMeanSub ? (-1f + FastKernels2.RidgedZeroMeanBias) : -1f;
                il.Emit(OpCodes.Ldc_R4, c);
                il.Emit(OpCodes.Call, VecCreateF);
                il.Emit(OpCodes.Call, FmaMulAdd);
            }

            // 5. Folded amplitude scale + accumulate into dstLoc:
            if (o == 0)
            {
                if (t.Amplitude != 1f)
                {
                    il.Emit(OpCodes.Ldc_R4, t.Amplitude);
                    il.Emit(OpCodes.Call, VecCreateF);
                    il.Emit(OpCodes.Call, AvxMul);
                }
                il.Emit(OpCodes.Stloc, dstLoc);
            }
            else
            {
                il.Emit(OpCodes.Ldc_R4, t.Amplitude);
                il.Emit(OpCodes.Call, VecCreateF);
                il.Emit(OpCodes.Ldloc, dstLoc);
                il.Emit(OpCodes.Call, FmaMulAdd);
                il.Emit(OpCodes.Stloc, dstLoc);
            }
        }
    }

    private static void EmitAxisFromRowBase(ILGenerator il, LocalBuilder vLx, float m0, LocalBuilder rbLoc)
    {
        if (m0 != 0f)
        {
            il.Emit(OpCodes.Ldloc, vLx);
            il.Emit(OpCodes.Ldc_R4, m0);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Ldloc, rbLoc);
            il.Emit(OpCodes.Call, VecCreateF);
            il.Emit(OpCodes.Call, FmaMulAdd);
        }
        else
        {
            il.Emit(OpCodes.Ldloc, rbLoc);
            il.Emit(OpCodes.Call, VecCreateF);
        }
    }

    private static void EmitAxisFull(
        ILGenerator il,
        bool isAffineFolded,
        int nodeA, int nodeB, int nodeC,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] locs,
        LocalBuilder vIn0, LocalBuilder vIn1, LocalBuilder vIn2,
        float m0, float m1, float m2,
        byte argOrigins, int slot, int fracOff,
        bool hasFrac, LocalBuilder vZero, LocalBuilder vOne, LocalBuilder vTmp)
    {
        bool hasAcc = false;
        if (hasFrac)
        {
            EmitLoadOriginFloat(il, argOrigins, slot, fracOff);
            il.Emit(OpCodes.Call, VecCreateF);
            hasAcc = true;
        }

        static void EmitLoadCoord(
            ILGenerator il, bool isAffineFolded, int nodeA, int nodeB, int nodeC,
            ReadOnlySpan<CompiledGraph2.FlatInst> flat, LocalBuilder?[] locs,
            LocalBuilder vIn0, LocalBuilder vIn1, LocalBuilder vIn2, LocalBuilder vZero, LocalBuilder vOne,
            int axis)
        {
            if (isAffineFolded)
            {
                il.Emit(OpCodes.Ldloc, axis == 0 ? vIn0 : (axis == 1 ? vIn1 : vIn2));
            }
            else
            {
                int nid = axis == 0 ? nodeA : (axis == 1 ? nodeB : nodeC);
                if (nid >= 0)
                    EmitLoadNode(il, nid, flat, locs, vZero, vOne);
                else
                    il.Emit(OpCodes.Ldloc, vZero);
            }
        }

        for (int pass = 0; pass < 3; pass++)
        {
            int axis = 2 - pass;
            float coeff = axis == 2 ? m2 : (axis == 1 ? m1 : m0);
            if (coeff == 0f) continue;
            if (!hasAcc)
            {
                EmitLoadCoord(il, isAffineFolded, nodeA, nodeB, nodeC, flat, locs, vIn0, vIn1, vIn2, vZero, vOne, axis);
                if (coeff != 1f)
                {
                    il.Emit(OpCodes.Ldc_R4, coeff);
                    il.Emit(OpCodes.Call, VecCreateF);
                    il.Emit(OpCodes.Call, AvxMul);
                }
                hasAcc = true;
            }
            else
            {
                il.Emit(OpCodes.Stloc, vTmp);
                EmitLoadCoord(il, isAffineFolded, nodeA, nodeB, nodeC, flat, locs, vIn0, vIn1, vIn2, vZero, vOne, axis);
                il.Emit(OpCodes.Ldc_R4, coeff);
                il.Emit(OpCodes.Call, VecCreateF);
                il.Emit(OpCodes.Ldloc, vTmp);
                il.Emit(OpCodes.Call, FmaMulAdd);
            }
        }

        if (!hasAcc)
            il.Emit(OpCodes.Ldloc, vZero);
    }

    private static void EmitStoreOutputs(
        ILGenerator il,
        ReadOnlySpan<CompiledGraph2.FlatInst> flat,
        System.Collections.Generic.IReadOnlyList<int> outputs,
        LocalBuilder?[] locs,
        LocalBuilder vZero, LocalBuilder vOne,
        byte argPlanarOut, byte argInterleavedOut,
        LocalBuilder elemOff, LocalBuilder vIdx)
    {
        int k = outputs.Count;
        Label doInterleaved = il.DefineLabel();
        Label done = il.DefineLabel();

        il.Emit(OpCodes.Ldarg_S, argPlanarOut);
        il.Emit(OpCodes.Brfalse, doInterleaved);

        // Planar stores: Avx.Store(planarOutPtrs[c] + elemOff, output[c])
        for (int c = 0; c < k; c++)
        {
            il.Emit(OpCodes.Ldarg_S, argPlanarOut);
            if (c != 0)
            {
                il.Emit(OpCodes.Ldc_I4, c * sizeof(nint));
                il.Emit(OpCodes.Add);
            }
            il.Emit(OpCodes.Ldind_I);
            il.Emit(OpCodes.Ldloc, elemOff);
            il.Emit(OpCodes.Ldc_I4_2);
            il.Emit(OpCodes.Shl);
            il.Emit(OpCodes.Add);
            EmitLoadNode(il, outputs[c], flat, locs, vZero, vOne);
            il.Emit(OpCodes.Call, AvxStore);
        }
        il.Emit(OpCodes.Br, done);

        il.MarkLabel(doInterleaved);
        if (k == 1)
        {
            il.Emit(OpCodes.Ldarg_S, argInterleavedOut);
            il.Emit(OpCodes.Ldloc, elemOff);
            il.Emit(OpCodes.Ldc_I4_2);
            il.Emit(OpCodes.Shl);
            il.Emit(OpCodes.Add);
            EmitLoadNode(il, outputs[0], flat, locs, vZero, vOne);
            il.Emit(OpCodes.Call, AvxStore);
        }
        else if (k == 2)
        {
            il.Emit(OpCodes.Ldarg_S, argInterleavedOut);
            il.Emit(OpCodes.Ldloc, vIdx);
            EmitLoadNode(il, outputs[0], flat, locs, vZero, vOne);
            EmitLoadNode(il, outputs[1], flat, locs, vZero, vOne);
            il.Emit(OpCodes.Call, StoreInterleaved2Helper);
        }
        else if (k == 4)
        {
            il.Emit(OpCodes.Ldarg_S, argInterleavedOut);
            il.Emit(OpCodes.Ldloc, vIdx);
            EmitLoadNode(il, outputs[0], flat, locs, vZero, vOne);
            EmitLoadNode(il, outputs[1], flat, locs, vZero, vOne);
            EmitLoadNode(il, outputs[2], flat, locs, vZero, vOne);
            EmitLoadNode(il, outputs[3], flat, locs, vZero, vOne);
            il.Emit(OpCodes.Call, StoreInterleaved4Helper);
        }
        else
        {
            for (int c = 0; c < k; c++)
            {
                il.Emit(OpCodes.Ldarg_S, argInterleavedOut);
                il.Emit(OpCodes.Ldloc, vIdx);
                il.Emit(OpCodes.Ldc_I4, c);
                il.Emit(OpCodes.Ldc_I4, k);
                EmitLoadNode(il, outputs[c], flat, locs, vZero, vOne);
                il.Emit(OpCodes.Call, StoreInterleavedChannelHelper);
            }
        }

        il.MarkLabel(done);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> LoadInterleaved8(float* src, int vecIdx, int channel, int stride)
    {
        float* p = src + ((nint)vecIdx << 3) * stride + channel;
        if (stride == 1)
            return Avx.LoadVector256(p);
        nint s = stride;
        nint s2 = s + s;
        nint s3 = s2 + s;
        float* p4 = p + (s2 + s2);
        return Vector256.Create(
            p[0], p[s], p[s2], p[s3],
            p4[0], p4[s], p4[s2], p4[s3]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreInterleaved2(float* dst, int vecIdx, Vector256<float> a, Vector256<float> b)
    {
        float* p = dst + ((nint)vecIdx << 4);
        Vector256<float> lo = Avx.UnpackLow(a, b);
        Vector256<float> hi = Avx.UnpackHigh(a, b);
        Avx.Store(p, Avx2.Permute2x128(lo, hi, 0x20));
        Avx.Store(p + 8, Avx2.Permute2x128(lo, hi, 0x31));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreInterleaved4(
        float* dst, int vecIdx,
        Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        float* p = dst + ((nint)vecIdx << 5);
        Vector256<float> t0 = Avx.UnpackLow(a, b);
        Vector256<float> t1 = Avx.UnpackHigh(a, b);
        Vector256<float> t2 = Avx.UnpackLow(c, d);
        Vector256<float> t3 = Avx.UnpackHigh(c, d);
        Vector256<float> q0 = Avx.Shuffle(t0, t2, 0x44);
        Vector256<float> q1 = Avx.Shuffle(t0, t2, 0xEE);
        Vector256<float> q2 = Avx.Shuffle(t1, t3, 0x44);
        Vector256<float> q3 = Avx.Shuffle(t1, t3, 0xEE);
        Avx.Store(p, Avx2.Permute2x128(q0, q1, 0x20));
        Avx.Store(p + 8, Avx2.Permute2x128(q2, q3, 0x20));
        Avx.Store(p + 16, Avx2.Permute2x128(q0, q1, 0x31));
        Avx.Store(p + 24, Avx2.Permute2x128(q2, q3, 0x31));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreInterleavedChannel(float* dst, int vecIdx, int channel, int stride, Vector256<float> v)
    {
        float* tmp = stackalloc float[8];
        Avx.Store(tmp, v);
        float* p = dst + ((nint)vecIdx << 3) * stride + channel;
        nint s = stride;
        p[0] = tmp[0]; p += s;
        p[0] = tmp[1]; p += s;
        p[0] = tmp[2]; p += s;
        p[0] = tmp[3]; p += s;
        p[0] = tmp[4]; p += s;
        p[0] = tmp[5]; p += s;
        p[0] = tmp[6]; p += s;
        p[0] = tmp[7];
    }
}
