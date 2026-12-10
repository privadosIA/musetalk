using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace MuseTalk.Core.Video;

/// <summary>One decoded frame, RGB24, row by row.</summary>
public sealed record RgbFrame(byte[] Data, int Width, int Height);

public sealed record VideoInfo(int Width, int Height, double Fps);

/// <summary>Decodes video with ffmpeg as a process (Veritmo ships it; MUSETALK_FFMPEG / MUSETALK_FFPROBE override the names), as the original does with ffmpeg.</summary>
public static class FfmpegVideo
{
    private static string Tool(string variable, string name) =>
        Environment.GetEnvironmentVariable(variable) is { Length: > 0 } path ? path : name;

    public static VideoInfo Probe(string path)
    {
        var psi = new ProcessStartInfo(Tool("MUSETALK_FFPROBE", "ffprobe")) { RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var a in new[] { "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", path })
            psi.ArgumentList.Add(a);
        using var p = Process.Start(psi) ?? throw new InvalidOperationException("ffprobe did not start");
        var json = p.StandardOutput.ReadToEnd();
        var error = p.StandardError.ReadToEnd();
        p.WaitForExit();
        if (p.ExitCode != 0) throw new InvalidDataException($"{path}: ffprobe failed: {error.Trim()}");

        using var doc = JsonDocument.Parse(json);
        var streams = doc.RootElement.GetProperty("streams");
        if (streams.GetArrayLength() == 0) throw new InvalidDataException($"{path}: no video stream");
        var s = streams[0];
        var rate = s.GetProperty("r_frame_rate").GetString()!.Split('/');
        var fps = double.Parse(rate[0], CultureInfo.InvariantCulture) / (rate.Length > 1 ? double.Parse(rate[1], CultureInfo.InvariantCulture) : 1);
        return new VideoInfo(s.GetProperty("width").GetInt32(), s.GetProperty("height").GetInt32(), fps);
    }

    public static IEnumerable<RgbFrame> ReadFrames(string path, VideoInfo info)
    {
        var psi = new ProcessStartInfo(Tool("MUSETALK_FFMPEG", "ffmpeg")) { RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var a in new[] { "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-" }) psi.ArgumentList.Add(a);
        using var p = Process.Start(psi) ?? throw new InvalidOperationException("ffmpeg did not start");
        var errorTask = p.StandardError.ReadToEndAsync();
        var size = info.Width * info.Height * 3;
        var stream = p.StandardOutput.BaseStream;
        while (true)
        {
            var buffer = new byte[size];
            var read = 0;
            while (read < size)
            {
                var n = stream.Read(buffer, read, size - read);
                if (n == 0) break;
                read += n;
            }
            if (read < size) break; // end of video (a partial last frame is dropped)
            yield return new RgbFrame(buffer, info.Width, info.Height);
        }
        p.WaitForExit();
        if (p.ExitCode != 0) throw new InvalidDataException($"{path}: ffmpeg failed: {errorTask.Result.Trim()}");
    }
}
