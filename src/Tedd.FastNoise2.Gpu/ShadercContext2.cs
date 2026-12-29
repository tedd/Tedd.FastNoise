using System;
using System.Runtime.InteropServices;
using System.Text;
using Silk.NET.Core.Contexts;
using Silk.NET.Shaderc;

namespace Tedd.FastNoise2.Gpu;

internal sealed class ShadercContext2 : INativeContext
{
    private static readonly nint Handle = NativeLibrary.Load(
        OperatingSystem.IsWindows() ? "shaderc_shared.dll" :
        OperatingSystem.IsMacOS() ? "libshaderc_shared.dylib" : "libshaderc_shared.so",
        typeof(Shaderc).Assembly, null);

    public nint GetProcAddress(string proc, int? slot = null) => NativeLibrary.GetExport(Handle, proc);
    public bool TryGetProcAddress(string proc, out nint address, int? slot = null) =>
        NativeLibrary.TryGetExport(Handle, proc, out address);
    public void Dispose() { }
}

internal static unsafe class GlslCompiler2
{
    /// <summary>Compiles GLSL 450 compute source into optimized Vulkan SPIR-V with full fast-math/FMA enabled.</summary>
    public static byte[] CompileCompute(string source, string fileName = "fastnoise2.comp")
    {
        using var context = new ShadercContext2();
        using var shaderc = new Shaderc(context);
        var compiler = shaderc.CompilerInitialize();
        var options = shaderc.CompileOptionsInitialize();
        try
        {
            if (compiler == null || options == null)
                throw new InvalidOperationException("Failed to initialize shaderc compiler.");

            shaderc.CompileOptionsSetOptimizationLevel(options, OptimizationLevel.Performance);
            byte[] utf8 = Encoding.UTF8.GetBytes(source);
            byte[] nameBytes = Encoding.UTF8.GetBytes(fileName + "\0");
            byte[] entryBytes = "main\0"u8.ToArray();

            fixed (byte* pSrc = utf8)
            fixed (byte* pName = nameBytes)
            fixed (byte* pEntry = entryBytes)
            {
                var result = shaderc.CompileIntoSpv(
                    compiler, pSrc, (nuint)utf8.Length, ShaderKind.ComputeShader, pName, pEntry, options);
                if (result == null)
                    throw new InvalidOperationException("Shaderc returned null compilation result.");
                try
                {
                    if (shaderc.ResultGetCompilationStatus(result) != CompilationStatus.Success)
                    {
                        string msg = Marshal.PtrToStringUTF8((nint)shaderc.ResultGetErrorMessage(result)) ?? "Unknown GLSL error.";
                        throw new InvalidOperationException($"GLSL compilation failed ({fileName}): {msg}");
                    }
                    int len = checked((int)shaderc.ResultGetLength(result));
                    return new ReadOnlySpan<byte>(shaderc.ResultGetBytes(result), len).ToArray();
                }
                finally
                {
                    shaderc.ResultRelease(result);
                }
            }
        }
        finally
        {
            if (options != null) shaderc.CompileOptionsRelease(options);
            if (compiler != null) shaderc.CompilerRelease(compiler);
        }
    }
}
