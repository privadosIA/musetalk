using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace MuseTalk.Core.Video;

/// <summary>One decoded frame, RGB24, row by row.</summary>
public sealed record RgbFrame(byte[] Data, int Width, int Height);

/// <summary>Size and frame rate of the first video stream; <see cref="Rate"/> is the rate as ffprobe gives it ("30000/1001"), which the writer passes on so the output keeps it exactly.</summary>
public sealed record VideoInfo(int Width, int Height, double Fps, string Rate = "");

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
        return new VideoInfo(s.GetProperty("width").GetInt32(), s.GetProperty("height").GetInt32(), fps, string.Join('/', rate));
    }

    public static IEnumerable<RgbFrame> ReadFrames(string path, VideoInfo info)
    {
        var psi = new ProcessStartInfo(Tool("MUSETALK_FFMPEG", "ffmpeg")) { RedirectStandardOutput = true, RedirectStandardError = true };
        // -fps_mode passthrough: the frames as the file has them. By default ffmpeg converts to a constant rate from time 0 and, when the video starts a frame
        // late (a clip with a longer audio track, as Wan's), repeats the first frame, so the output had a frame more and each one came one place late.
        foreach (var a in new[] { "-v", "error", "-i", path, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-" }) psi.ArgumentList.Add(a);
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

    /// <summary>The number of frames, from the packets of the stream (no decoding, so it is quick). For H.264 in MP4 a packet is a frame.</summary>
    public static int CountFrames(string path)
    {
        var psi = new ProcessStartInfo(Tool("MUSETALK_FFPROBE", "ffprobe")) { RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var a in new[] { "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path })
            psi.ArgumentList.Add(a);
        using var p = Process.Start(psi) ?? throw new InvalidOperationException("ffprobe did not start");
        var text = p.StandardOutput.ReadToEnd().Trim();
        var error = p.StandardError.ReadToEnd();
        p.WaitForExit();
        if (p.ExitCode != 0 || !int.TryParse(text, CultureInfo.InvariantCulture, out var count)) throw new InvalidDataException($"{path}: could not count the frames: {error.Trim()}");
        return count;
    }
}

/// <summary>
/// Encodes RGB frames as H.264 in yuv420p at the given rate with ffmpeg, without audio (the caller muxes it, design D1.8). It writes to
/// <c>path.part</c> and renames on <see cref="Complete"/>, so a failed run leaves no half-written output under the final name.
/// </summary>
public sealed class VideoWriter : IDisposable
{
    private readonly Process _ffmpeg;
    private readonly Task<string> _errors;
    private readonly string _final, _part;
    private readonly int _frameSize;
    private bool _completed;

    public int Written { get; private set; }

    public VideoWriter(string path, VideoInfo info, int crf = 18)
    {
        if (info.Width % 2 != 0 || info.Height % 2 != 0)
            throw new ArgumentException($"{info.Width}x{info.Height}: yuv420p needs even sides. Scale or crop the clip first; the output keeps the input's size.", nameof(info));
        _final = Path.GetFullPath(path);
        _part = _final + ".part";
        _frameSize = info.Width * info.Height * 3;
        var rate = info.Rate.Length > 0 ? info.Rate : info.Fps.ToString("R", CultureInfo.InvariantCulture);
        var psi = new ProcessStartInfo(Environment.GetEnvironmentVariable("MUSETALK_FFMPEG") is { Length: > 0 } t ? t : "ffmpeg")
        { RedirectStandardInput = true, RedirectStandardError = true, RedirectStandardOutput = true };
        foreach (var a in new[]
        {
            "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", $"{info.Width}x{info.Height}", "-framerate", rate, "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", crf.ToString(CultureInfo.InvariantCulture), "-pix_fmt", "yuv420p", "-fps_mode", "cfr", "-r", rate,
            "-movflags", "+faststart", "-f", "mp4", _part,
        }) psi.ArgumentList.Add(a);
        _ffmpeg = Process.Start(psi) ?? throw new InvalidOperationException("ffmpeg did not start");
        _errors = _ffmpeg.StandardError.ReadToEndAsync();
        _ffmpeg.StandardOutput.ReadToEndAsync();
    }

    public void Write(RgbFrame frame)
    {
        if (frame.Data.Length != _frameSize) throw new ArgumentException($"frame of {frame.Data.Length} bytes, {_frameSize} expected", nameof(frame));
        try { _ffmpeg.StandardInput.BaseStream.Write(frame.Data, 0, frame.Data.Length); }
        catch (IOException) { throw new InvalidOperationException($"ffmpeg stopped while writing {_final}: {_errors.Result.Trim()}"); }
        Written++;
    }

    /// <summary>Closes the stream, waits for ffmpeg and puts the file under its final name.</summary>
    public void Complete()
    {
        _ffmpeg.StandardInput.Close();
        _ffmpeg.WaitForExit();
        if (_ffmpeg.ExitCode != 0) throw new InvalidOperationException($"ffmpeg failed writing {_final}: {_errors.Result.Trim()}");
        File.Move(_part, _final, overwrite: true);
        _completed = true;
    }

    public void Dispose()
    {
        if (!_completed)
        {
            try { if (!_ffmpeg.HasExited) _ffmpeg.Kill(); } catch (InvalidOperationException) { }
            try { File.Delete(_part); } catch (IOException) { }
        }
        _ffmpeg.Dispose();
    }
}
