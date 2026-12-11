using System.Reflection;

namespace MuseTalk.Cli;

public static class Program
{
    public static int Main(string[] args) => Commands.Run(args, Console.Out, Console.Error);

    public static string Version() =>
        typeof(Program).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "0.0.0";
}
