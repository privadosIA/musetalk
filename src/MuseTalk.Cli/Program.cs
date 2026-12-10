using System.Reflection;

namespace MuseTalk.Cli;

public static class Program
{
    public static int Main(string[] args)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
        {
            Console.WriteLine($"musetalk {Version()}");
            Console.WriteLine("Lip re-sync with MuseTalk 1.5 on ONNX Runtime (no Python).");
            Console.WriteLine();
            Console.WriteLine("Usage: musetalk <command> [options]");
            Console.WriteLine("Commands (lipsync and check arrive with tasks 5.x of the port-musetalk change; none is available yet):");
            Console.WriteLine("  lipsync   --video <in.mp4> --audio <vocals.wav> --out <out.mp4>");
            Console.WriteLine("  check     models present and their hashes, device");
            return 0;
        }

        if (args[0] is "--version")
        {
            Console.WriteLine(Version());
            return 0;
        }

        Console.Error.WriteLine($"musetalk: unknown or not yet implemented command '{args[0]}'. Try --help.");
        return 2;
    }

    private static string Version() =>
        typeof(Program).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "0.0.0";
}
