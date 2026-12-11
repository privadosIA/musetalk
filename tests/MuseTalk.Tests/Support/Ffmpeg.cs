using System.Diagnostics;
using System.Globalization;

namespace MuseTalk.Tests.Support;

/// <summary>ffmpeg and ffprobe for building test clips and measuring outputs.</summary>
public static class Ffmpeg
{
    public static string Run(string tool, params string[] args)
    {
        var psi = new ProcessStartInfo(tool) { RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var a in args) psi.ArgumentList.Add(a);
        using var p = Process.Start(psi)!;
        var error = p.StandardError.ReadToEndAsync();
        var output = p.StandardOutput.ReadToEnd();
        p.WaitForExit();
        if (p.ExitCode != 0) throw new InvalidOperationException($"{tool} {string.Join(' ', args)}: {error.Result.Trim()}");
        return output.Trim();
    }

    public static void Make(params string[] args) => Run("ffmpeg", ["-v", "error", "-y", .. args]);

    public sealed record Streams(int Frames, double Duration, double Fps, int Width, int Height, int AudioStreams, string Codec, string PixelFormat);

    public static Streams Describe(string path)
    {
        var v = Run("ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets,width,height,r_frame_rate,duration,codec_name,pix_fmt", "-of", "csv=p=0", path).Split(',');
        // csv order follows the stream's own order of fields: codec, width, height, pix_fmt, r_frame_rate, duration, nb_read_packets
        var rate = v[4].Split('/');
        var audio = Run("ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", path);
        return new Streams(int.Parse(v[6], CultureInfo.InvariantCulture), double.Parse(v[5], CultureInfo.InvariantCulture),
            double.Parse(rate[0], CultureInfo.InvariantCulture) / double.Parse(rate[1], CultureInfo.InvariantCulture),
            int.Parse(v[1], CultureInfo.InvariantCulture), int.Parse(v[2], CultureInfo.InvariantCulture), audio.Length == 0 ? 0 : audio.Split('\n').Length, v[0], v[3]);
    }
}

/// <summary>A folder under the system's temp that is removed when the test is done.</summary>
public sealed class TempFolder : IDisposable
{
    public string Path { get; } = Directory.CreateTempSubdirectory("musetalk-test-").FullName;
    public string File(string name) => System.IO.Path.Combine(Path, name);
    public void Dispose() { try { Directory.Delete(Path, true); } catch (IOException) { } }
}
