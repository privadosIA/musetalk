using System.Runtime.InteropServices;

namespace MuseTalk.Core.Pipeline;

/// <summary>
/// The NVIDIA runtime a CUDA build carries beside the application (<c>cuda-runtime/</c>, put there by <c>tools/bundle_cuda_runtime.sh</c>), so that a machine needs only the
/// driver, as for the TorchSharp ports of the family. ONNX Runtime's CUDA provider has no library search path of its own, so on Linux the libraries are loaded by their full
/// path before the provider is asked for; the dynamic loader then finds them by name when the provider and cuDNN ask for them. On Windows the DLLs sit next to the executable
/// and are found as they are. With no such folder (a CPU build, or a machine with CUDA installed) this does nothing and the system's libraries are used.
/// </summary>
public static class CudaRuntime
{
    public const string FolderName = "cuda-runtime";
    public const string EnvironmentVariable = "MUSETALK_CUDA_RUNTIME";

    /// <summary>In the order they depend on each other: the CUDA runtime, cuBLAS, cuRAND, and cuDNN (whose own parts find each other in their folder).</summary>
    internal static readonly string[] Libraries = ["libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13", "libcurand.so.10", "libcudnn.so.9"];

    private static readonly Lazy<string?> Loaded = new(() => Preload(Folder()));

    /// <summary>The bundled folder, or null if there is none.</summary>
    public static string? Folder() => Folder(Environment.GetEnvironmentVariable(EnvironmentVariable), AppContext.BaseDirectory);

    internal static string? Folder(string? custom, string applicationFolder)
    {
        var folder = custom is { Length: > 0 } ? custom : Path.Combine(applicationFolder, FolderName);
        return Directory.Exists(folder) ? Path.GetFullPath(folder) : null;
    }

    /// <summary>Loads the bundled libraries once; null if there is nothing to load or all went well, otherwise what could not be loaded.</summary>
    public static string? EnsureLoaded() => Loaded.Value;

    internal static string? Preload(string? folder)
    {
        if (folder is null || !OperatingSystem.IsLinux()) return null;
        var failed = new List<string>();
        foreach (var name in Libraries)
        {
            var path = Path.Combine(folder, name);
            if (!File.Exists(path)) { failed.Add($"{name} is not in {folder}"); continue; }
            if (!NativeLibrary.TryLoad(path, out _)) failed.Add($"{name} in {folder} could not be loaded (is it for this CUDA version and this CPU?)");
        }
        return failed.Count == 0 ? null : string.Join("; ", failed);
    }
}
