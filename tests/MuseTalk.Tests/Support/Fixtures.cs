namespace MuseTalk.Tests.Support;

/// <summary>
/// Where the reference fixtures are: <c>tests/fixtures</c> of the repository, or the folder in MUSETALK_FIXTURES (used to try the tests with
/// provisional references before the golden run of the server is in the repository).
/// </summary>
public static class Fixtures
{
    public const string EnvironmentVariable = "MUSETALK_FIXTURES";

    /// <summary>The folders searched, in order: MUSETALK_FIXTURES if set, then tests/fixtures of the repository.</summary>
    public static IReadOnlyList<string> Roots { get; } = Locate();

    public static string Root => Roots[0];

    /// <summary>The first existing file with that relative path, or the path in the first folder if none exists.</summary>
    public static string Path(string relative) =>
        Roots.Select(r => System.IO.Path.Combine(r, relative)).FirstOrDefault(File.Exists) ?? System.IO.Path.Combine(Roots[0], relative);

    public static bool Exists(string relative) => Roots.Any(r => File.Exists(System.IO.Path.Combine(r, relative)));

    private static List<string> Locate()
    {
        var roots = new List<string>();
        var env = Environment.GetEnvironmentVariable(EnvironmentVariable);
        if (!string.IsNullOrWhiteSpace(env)) roots.Add(System.IO.Path.GetFullPath(env));
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = System.IO.Path.Combine(dir.FullName, "tests", "fixtures");
            if (Directory.Exists(candidate)) { roots.Add(candidate); break; }
        }
        if (roots.Count == 0) roots.Add(System.IO.Path.Combine(AppContext.BaseDirectory, "fixtures"));
        return roots;
    }
}

/// <summary>
/// A test that needs fixture files of the golden run and, optionally, model files (named in <see cref="Models"/>, read from MUSETALK_MODELS);
/// skipped, saying which are missing, when they are not there.
/// </summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class RequiresFixturesAttribute(params string[] files) : FactAttribute
{
    /// <summary>Model files (relative to the models folder) the test also needs.</summary>
    public string[] Models { get; set; } = [];

    public override string? Skip
    {
        get
        {
            var notes = new List<string>();
            var missing = files.Where(f => !Fixtures.Exists(f)).ToArray();
            if (missing.Length > 0)
                notes.Add($"needs fixtures of the golden run (task 0.3) in {string.Join(" or ", Fixtures.Roots)}: {string.Join(", ", missing)}");
            if (Models.Length > 0)
            {
                var folder = MuseTalk.Core.ModelsFolder.FromEnvironment();
                var absent = Models.Where(m => folder is null || !File.Exists(System.IO.Path.Combine(folder, m))).ToArray();
                if (absent.Length > 0)
                    notes.Add($"needs models in {MuseTalk.Core.ModelsFolder.EnvironmentVariable}: {string.Join(", ", absent)}");
            }
            return notes.Count == 0 ? null : string.Join("; ", notes);
        }
        set { }
    }
}

public static class ModelPaths
{
    public static string Folder => MuseTalk.Core.ModelsFolder.FromEnvironment()!;
    public static string Path(string file) => System.IO.Path.Combine(Folder, file);
}

public static class Compare
{
    public static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length) throw new ArgumentException($"lengths {a.Length} and {b.Length} differ");
        double dot = 0, na = 0, nb = 0;
        for (var i = 0; i < a.Length; i++) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-30);
    }

    public static double MaxAbs(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double max = 0;
        for (var i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs((double)a[i] - b[i]));
        return max;
    }
}
