using System.Security.Cryptography;
using System.Text.Json;

namespace MuseTalk.Core.Pipeline;

/// <summary>Which BlazeFace finds the face (MediaPipe's two detectors): the full range one is the default, the short range one is asked for by name.</summary>
public enum FaceDetectorKind { FullRange, ShortRange }

/// <summary>The ONNX files the pipeline needs, in one models folder (made by <c>tools/export_onnx.py</c>), for one precision of the three big networks and one face detector.</summary>
public sealed record ModelSet(string Folder, string Precision, FaceDetectorKind Detector = FaceDetectorKind.FullRange)
{
    public const string Fp32 = "fp32", Fp16 = "fp16";
    public const string FullRangeDetectorFile = "face_detector_full_range.onnx", ShortRangeDetectorFile = "face_detector.onnx";

    /// <summary>The detector's file: only the chosen one is required, checked and loaded.</summary>
    public string FaceDetector => Path.Combine(Folder, Detector == FaceDetectorKind.ShortRange ? ShortRangeDetectorFile : FullRangeDetectorFile);
    public string FaceLandmarker => Path.Combine(Folder, "face_landmarker.onnx");
    public string Whisper => Path.Combine(Folder, $"whisper_tiny_encoder.{Precision}.onnx");
    public string VaeEncoder => Path.Combine(Folder, $"vae_encoder.{Precision}.onnx");
    public string VaeDecoder => Path.Combine(Folder, $"vae_decoder.{Precision}.onnx");
    public string UNet => Path.Combine(Folder, $"unet.{Precision}.onnx");

    /// <summary>Every file the pipeline opens, with the weights that live beside the UNet's graph.</summary>
    public IReadOnlyList<string> Files => [FaceDetector, FaceLandmarker, Whisper, VaeEncoder, VaeDecoder, UNet, UNet + ".data"];

    /// <summary>The detector as the user names it (<c>--face-detector full|short</c>); null or empty is the default.</summary>
    public static FaceDetectorKind ParseDetector(string? name) => name?.ToLowerInvariant() switch
    {
        null or "" or "full" => FaceDetectorKind.FullRange,
        "short" => FaceDetectorKind.ShortRange,
        _ => throw new ArgumentException($"face detector '{name}' is not full or short", nameof(name)),
    };

    /// <summary>The file named <c>models.json</c> that the export writes beside the models: name, size and SHA-256 of each.</summary>
    public string Manifest => Path.Combine(Folder, "models.json");

    public static ModelSet Open(string? folder, string precision = Fp32, FaceDetectorKind detector = FaceDetectorKind.FullRange)
    {
        if (precision is not (Fp32 or Fp16)) throw new ArgumentException($"precision '{precision}' is not fp32 or fp16", nameof(precision));
        var full = ModelsFolder.Resolve(folder ?? Environment.GetEnvironmentVariable(ModelsFolder.EnvironmentVariable))
            ?? throw new DirectoryNotFoundException(
                $"no models folder: pass --models <folder> or set {ModelsFolder.EnvironmentVariable} (the folder tools/export_onnx.py writes; the repository holds no weights)");
        return new ModelSet(full, precision, detector);
    }

    /// <summary>The required files that are not in the folder (the UNet's external weights count only if its graph says so, which the check cannot know: it is judged by size in <see cref="ModelCheck"/>).</summary>
    public IReadOnlyList<string> Missing() => Files.Where(f => !File.Exists(f) && !f.EndsWith(".data", StringComparison.Ordinal)).Select(Path.GetFileName).ToList()!;
}

/// <summary>What the manifest says about one file and what is on disk.</summary>
public sealed record FileCheck(string File, bool Present, bool? SizeMatches, bool? HashMatches, string? Problem)
{
    public bool Ok => Present && SizeMatches != false && HashMatches != false && Problem is null;
}

/// <summary>
/// <c>musetalk check</c>: the models are there, as many bytes as the manifest says and, unless asked not to, the SHA-256 it says. The manifest travels with the
/// models, so this finds a damaged or half-copied folder, not a folder of the wrong models.
/// </summary>
public static class ModelCheck
{
    public static IReadOnlyList<FileCheck> Run(ModelSet models, bool hash = true, Action<string>? progress = null)
    {
        Dictionary<string, (long Size, string Sha)>? manifest = null;
        string? manifestProblem = null;
        if (!File.Exists(models.Manifest)) manifestProblem = "models.json is not in the folder, so sizes and hashes cannot be checked";
        else
        {
            try
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(models.Manifest));
                manifest = doc.RootElement.GetProperty("models").EnumerateArray()
                    .ToDictionary(e => e.GetProperty("file").GetString()!, e => (e.GetProperty("size").GetInt64(), e.GetProperty("sha256").GetString()!));
            }
            catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException)
            {
                manifestProblem = $"models.json cannot be read ({e.Message})";
            }
        }

        var results = new List<FileCheck>();
        foreach (var path in models.Files)
        {
            var name = Path.GetFileName(path);
            var external = name.EndsWith(".data", StringComparison.Ordinal);
            if (!File.Exists(path))
            {
                // the weights beside a graph exist only for the big models; the manifest says whether this one has them
                if (external && (manifest is null || !manifest.ContainsKey(name))) continue; // without a manifest it cannot be known
                results.Add(new FileCheck(name, false, null, null, "missing"));
                continue;
            }
            if (manifest is null) { results.Add(new FileCheck(name, true, null, null, manifestProblem)); continue; }
            if (!manifest.TryGetValue(name, out var expected)) { results.Add(new FileCheck(name, true, null, null, "not in models.json")); continue; }

            var size = new FileInfo(path).Length == expected.Size;
            bool? same = null;
            if (size && hash)
            {
                progress?.Invoke($"hashing {name}");
                same = Sha256(path).Equals(expected.Sha, StringComparison.OrdinalIgnoreCase);
            }
            results.Add(new FileCheck(name, true, size, same, size ? (same == false ? "SHA-256 differs from models.json" : null) : "size differs from models.json"));
        }
        return results;
    }

    public static string Sha256(string path)
    {
        using var f = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(f));
    }
}
