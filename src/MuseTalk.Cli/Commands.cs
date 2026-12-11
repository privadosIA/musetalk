using System.Diagnostics;
using System.Globalization;
using Microsoft.ML.OnnxRuntime;
using MuseTalk.Core.Face;
using MuseTalk.Core.Pipeline;

namespace MuseTalk.Cli;

/// <summary>The command line. Exit codes: 0 done, 1 the work failed (the message says why), 2 the command line is wrong.</summary>
public static class Commands
{
    public const int Ok = 0, Failed = 1, Usage = 2;

    private const string Help = """
        Lip re-sync with MuseTalk 1.5 on ONNX Runtime (no Python).

        Usage: musetalk <command> [options]

        Commands:
          lipsync --video <in.mp4> --audio <vocals.wav> --out <out.mp4>
                  Re-syncs the face's mouth to the audio. The output has the input's frames, rate, size and
                  duration, and no audio (mux it afterwards).
              --models <dir>       folder with the ONNX files (default: $MUSETALK_MODELS)
              --precision <p>      fp32 (default) or fp16: which export of the three big networks to load
              --device <d>         auto (default), cuda, directml, coreml or cpu. auto takes the first of
                                   cuda, directml that loads, else the CPU (never coreml: it is no faster
                                   than the CPU on a Mac, ask for it by name); a named device that does
                                   not load falls back to the CPU, and the log says so
              --device-id <n>      which GPU for cuda or directml (default 0)
              --face-detector <d>  full (default: BlazeFace full range) or short (BlazeFace short range)
              --face-hold <n>      frames with no face found that follow the previous frame's face before the frames
                                   pass untouched (default 12, about half a second; 0 turns it off)
              --lip-color <0..1>   how far the lips are matched to the clip's colour; 0 is off (default 1)
              --bbox-shift <px>    MuseTalk's bbox_shift: moves the face box's upper edge (default 0)
              --batch <n>          frames per UNet run (default 8)
              --quiet              no progress on stderr
          check   Models present, their size and SHA-256 against models.json, ffmpeg, and the runtime's providers.
              --models <dir>  --precision <p>  --device <d>  --device-id <n>  --face-detector <d>
              --no-hash            skip the SHA-256 (the size is still checked; the hash of a 3 GB file takes seconds)
          --version
        """;

    public static int Run(string[] args, TextWriter stdout, TextWriter stderr)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help" or "help") { stdout.WriteLine($"musetalk {Program.Version()}"); stdout.WriteLine(Help); return Ok; }
        if (args[0] == "--version") { stdout.WriteLine(Program.Version()); return Ok; }

        try
        {
            return args[0] switch
            {
                "lipsync" => LipSync(args[1..], stderr),
                "check" => Check(args[1..], stdout),
                _ => Fail(stderr, $"unknown command '{args[0]}'. Try --help.", Usage),
            };
        }
        catch (UsageException e) { return Fail(stderr, e.Message, Usage); }
        catch (Exception e) when (e is IOException or InvalidDataException or InvalidOperationException or ArgumentException or OnnxRuntimeException or UnauthorizedAccessException)
        {
            return Fail(stderr, e.Message, Failed);
        }
    }

    private static int LipSync(string[] args, TextWriter stderr)
    {
        var o = Options.Parse(args, valued: ["--video", "--audio", "--out", "--models", "--precision", "--device", "--device-id", "--face-detector", "--face-hold", "--lip-color", "--bbox-shift", "--batch"], flags: ["--quiet"]);
        var video = o.Required("--video");
        var audio = o.Required("--audio");
        var output = o.Required("--out");
        var strength = o.Number("--lip-color", 1.0);
        var shift = (int)o.Number("--bbox-shift", 0);
        var batch = (int)o.Number("--batch", 8);
        var hold = (int)o.Number("--face-hold", FaceTracker.DefaultHold);
        var detector = Detector(o.Value("--face-detector"));
        CheckDeviceName(o.Value("--device"));
        if (hold < 0) throw new UsageException("--face-hold is at least 0");
        if (strength is < 0 or > 1) throw new UsageException("--lip-color is between 0 and 1");
        if (batch < 1) throw new UsageException("--batch is at least 1");
        if (!File.Exists(video)) throw new FileNotFoundException($"video file not found: {video}", video);
        if (!File.Exists(audio)) throw new FileNotFoundException($"audio file not found: {audio}", audio);
        if (Path.GetFullPath(output) == Path.GetFullPath(video)) throw new UsageException("--out is the input video: it would be overwritten");
        if (Path.GetDirectoryName(Path.GetFullPath(output)) is { } dir && !Directory.Exists(dir)) throw new DirectoryNotFoundException($"the folder of --out does not exist: {dir}");

        var models = ModelSet.Open(o.Value("--models"), o.Value("--precision") ?? ModelSet.Fp32, detector);
        using var pipeline = new LipSyncPipeline(models, DeviceSelection.Select(o.Value("--device"), (int)o.Number("--device-id", 0)));
        var result = pipeline.Run(new LipSyncOptions(video, audio, output, strength, shift, batch, hold), o.Flag("--quiet") ? null : m => stderr.WriteLine($"musetalk: {m}"));
        stderr.WriteLine($"musetalk: {output}: {result.Frames} frames, {result.Width}x{result.Height}, {result.Fps:0.###} fps, {result.VideoSeconds:0.##} s, {result.Timings.Total:0.#} s of work");
        return Ok;
    }

    private static int Check(string[] args, TextWriter stdout)
    {
        var o = Options.Parse(args, valued: ["--models", "--precision", "--device", "--device-id", "--face-detector"], flags: ["--no-hash"]);
        CheckDeviceName(o.Value("--device"));
        var models = ModelSet.Open(o.Value("--models"), o.Value("--precision") ?? ModelSet.Fp32, Detector(o.Value("--face-detector")));
        stdout.WriteLine($"models: {models.Folder} ({models.Precision})");
        var failed = false;
        foreach (var f in ModelCheck.Run(models, !o.Flag("--no-hash")))
        {
            var state = f.Problem is not null ? $"PROBLEM, {f.Problem}" : f.HashMatches == true ? "ok, size and SHA-256 match" : f.SizeMatches == true ? "ok, size matches (hash not checked)" : "present";
            stdout.WriteLine($"  {f.File,-34} {state}");
            failed |= !f.Ok;
        }
        foreach (var tool in new[] { "ffmpeg", "ffprobe" })
        {
            var version = ToolVersion(Environment.GetEnvironmentVariable(tool == "ffmpeg" ? "MUSETALK_FFMPEG" : "MUSETALK_FFPROBE") is { Length: > 0 } t ? t : tool);
            stdout.WriteLine($"  {tool,-34} {version ?? "NOT FOUND (install it or set MUSETALK_" + tool.ToUpperInvariant() + ")"}");
            failed |= version is null;
        }
        var device = DeviceSelection.Select(o.Value("--device"), (int)o.Number("--device-id", 0));
        stdout.WriteLine($"device: {device.Device}" + (device.Device == DeviceSelection.Cpu && device.Requested == DeviceSelection.Cpu ? "" : $" (asked for {device.Requested})") + (device.Fallback is null ? "" : $"; {device.Fallback}"));
        stdout.WriteLine($"runtime: ONNX Runtime {typeof(OrtEnv).Assembly.GetName().Version?.ToString(3)}; providers in this build: {string.Join(", ", OrtEnv.Instance().GetAvailableProviders())}");
        stdout.WriteLine(failed ? "check: PROBLEMS found" : "check: ok");
        return failed ? Failed : Ok;
    }

    private static FaceDetectorKind Detector(string? name)
    {
        try { return ModelSet.ParseDetector(name); }
        catch (ArgumentException) { throw new UsageException($"--face-detector '{name}' is not full or short"); }
    }

    private static void CheckDeviceName(string? name)
    {
        if (name is not null && !DeviceSelection.Names.Contains(name.ToLowerInvariant()))
            throw new UsageException($"--device '{name}' is not one of: {string.Join(", ", DeviceSelection.Names)}");
    }

    private static string? ToolVersion(string tool)
    {
        try
        {
            var psi = new ProcessStartInfo(tool, "-version") { RedirectStandardOutput = true, RedirectStandardError = true };
            using var p = Process.Start(psi)!;
            var first = p.StandardOutput.ReadLine();
            p.StandardOutput.ReadToEnd();
            p.WaitForExit();
            return p.ExitCode == 0 ? first : null;
        }
        catch (System.ComponentModel.Win32Exception) { return null; }
    }

    private static int Fail(TextWriter stderr, string message, int code)
    {
        stderr.WriteLine($"musetalk: {message}");
        return code;
    }

    private sealed class UsageException(string message) : Exception(message);

    private sealed class Options
    {
        private readonly Dictionary<string, string> _values = [];
        private readonly HashSet<string> _flags = [];

        public static Options Parse(string[] args, string[] valued, string[] flags)
        {
            var o = new Options();
            for (var i = 0; i < args.Length; i++)
            {
                var a = args[i];
                if (flags.Contains(a)) o._flags.Add(a);
                else if (valued.Contains(a))
                {
                    if (i + 1 >= args.Length) throw new UsageException($"{a} needs a value");
                    o._values[a] = args[++i];
                }
                else throw new UsageException($"unknown option '{a}'. Try --help.");
            }
            return o;
        }

        public string? Value(string name) => _values.GetValueOrDefault(name);
        public bool Flag(string name) => _flags.Contains(name);
        public string Required(string name) => Value(name) ?? throw new UsageException($"{name} is required");
        public double Number(string name, double fallback) =>
            Value(name) is not { } text ? fallback
            : double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var n) ? n
            : throw new UsageException($"{name} '{text}' is not a number");
    }
}
