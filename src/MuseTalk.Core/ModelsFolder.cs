namespace MuseTalk.Core;

/// <summary>Where the ONNX models live. They are never in the repository; the folder comes from MUSETALK_MODELS.</summary>
public static class ModelsFolder
{
    public const string EnvironmentVariable = "MUSETALK_MODELS";

    /// <summary>The full path of <paramref name="path"/> if it names an existing folder; otherwise null.</summary>
    public static string? Resolve(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return null;
        var full = Path.GetFullPath(path);
        return Directory.Exists(full) ? full : null;
    }

    public static string? FromEnvironment() => Resolve(Environment.GetEnvironmentVariable(EnvironmentVariable));
}
