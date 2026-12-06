// Stores optimized compute modules in a caller-selected directory. Graph and terrain
// producers can recover checked shader bytes across processes and create device-local pipelines.
using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using Tedd.FastNoise.Procedural;

namespace Tedd.FastNoise.Gpu;

/// <summary>Reuses optimized graph and terrain SPIR-V across devices and application launches.</summary>
/// <remarks>Use a trusted local directory. Missing, damaged or unwritable entries fall back to
/// normal compilation. The application owns cache lifetime and may remove entries between runs.</remarks>
public sealed class VulkanGraphShaderCache
{
    // Why: The source covers the graph, embedded noise routines and terrain parameters. The directory
    // version covers compiler settings that are absent from the GLSL, including performance optimization.
    private const string Version = "fastnoise-graph-shaderc-perf-v1";
    private readonly string _directory;
    private readonly ConditionalWeakTable<CompiledProceduralGraph, Lazy<byte[]>> _columns = new();

    /// <summary>Chooses the parent directory for FastNoise's versioned shader cache.</summary>
    public VulkanGraphShaderCache(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        _directory = Path.Combine(Path.GetFullPath(directory), Version);
    }

    internal byte[] CompileGraph(CompiledProceduralGraph graph) =>
        _columns.GetValue(graph, key => new Lazy<byte[]>(() =>
            Compile(VulkanGraphShaderCompiler.GenerateSource(key)))).Value;

    internal byte[] Compile(string source)
    {
        byte[] key = SHA256.HashData(Encoding.UTF8.GetBytes(source));
        string path = Path.Combine(_directory, Convert.ToHexStringLower(key) + ".bin");
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            Span<byte> header = stackalloc byte[2 * SHA256.HashSizeInBytes + sizeof(int)];
            stream.ReadExactly(header);
            int length = BinaryPrimitives.ReadInt32LittleEndian(header[(2 * SHA256.HashSizeInBytes)..]);
            if (length >= 20 && length % 4 == 0 && length == stream.Length - header.Length &&
                header[..SHA256.HashSizeInBytes].SequenceEqual(key))
            {
                byte[] module = GC.AllocateUninitializedArray<byte>(length);
                stream.ReadExactly(module);
                if (BinaryPrimitives.ReadUInt32LittleEndian(module) == 0x07230203 &&
                    SHA256.HashData(module).AsSpan().SequenceEqual(header.Slice(SHA256.HashSizeInBytes, SHA256.HashSizeInBytes)))
                    return module;
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }

        byte[] compiled = VulkanNoiseProducer.CompileSource(source, optimize: true);
        string temporary = path + "." + Guid.NewGuid().ToString("N");
        try
        {
            Directory.CreateDirectory(_directory);
            using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                stream.Write(key);
                stream.Write(SHA256.HashData(compiled));
                Span<byte> length = stackalloc byte[sizeof(int)];
                BinaryPrimitives.WriteInt32LittleEndian(length, compiled.Length);
                stream.Write(length);
                stream.Write(compiled);
            }
            // Why: Other processes may compile the same graph concurrently. Readers only see an
            // entire source-bound module, including when an invalid entry is being repaired.
            File.Move(temporary, path, overwrite: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        finally
        {
            try { File.Delete(temporary); }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
        return compiled;
    }
}
