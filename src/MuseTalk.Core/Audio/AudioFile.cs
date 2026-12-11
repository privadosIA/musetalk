using System.Diagnostics;
using System.Globalization;

namespace MuseTalk.Core.Audio;

/// <summary>Reads an audio file for the pipeline: WAV by <see cref="WavReader"/>, any other format decoded by ffmpeg at the file's own sample rate and mixed to mono.</summary>
public static class AudioFile
{
    public static AudioClip Read(string path)
    {
        if (!File.Exists(path)) throw new FileNotFoundException($"audio file not found: {path}", path);
        var head = new byte[12];
        using (var f = File.OpenRead(path)) _ = f.Read(head, 0, head.Length);
        if (head.AsSpan(0, 4).SequenceEqual("RIFF"u8) && head.AsSpan(8, 4).SequenceEqual("WAVE"u8)) return WavReader.Read(path);
        return ReadWithFfmpeg(path);
    }

    private static AudioClip ReadWithFfmpeg(string path)
    {
        var rate = ProbeRate(path);
        var psi = new ProcessStartInfo(Environment.GetEnvironmentVariable("MUSETALK_FFMPEG") is { Length: > 0 } t ? t : "ffmpeg") { RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var a in new[] { "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", rate.ToString(CultureInfo.InvariantCulture), "-f", "f32le", "-" }) psi.ArgumentList.Add(a);
        using var p = Process.Start(psi) ?? throw new InvalidOperationException("ffmpeg did not start");
        var errors = p.StandardError.ReadToEndAsync();
        using var buffer = new MemoryStream();
        p.StandardOutput.BaseStream.CopyTo(buffer);
        p.WaitForExit();
        if (p.ExitCode != 0) throw new InvalidDataException($"{path}: ffmpeg could not decode the audio: {errors.Result.Trim()}");
        var bytes = buffer.ToArray();
        var samples = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, samples, 0, samples.Length * 4);
        return new AudioClip(samples, rate);
    }

    private static int ProbeRate(string path)
    {
        var psi = new ProcessStartInfo(Environment.GetEnvironmentVariable("MUSETALK_FFPROBE") is { Length: > 0 } t ? t : "ffprobe") { RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var a in new[] { "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "csv=p=0", path }) psi.ArgumentList.Add(a);
        using var p = Process.Start(psi) ?? throw new InvalidOperationException("ffprobe did not start");
        var text = p.StandardOutput.ReadToEnd().Trim();
        var error = p.StandardError.ReadToEnd();
        p.WaitForExit();
        if (p.ExitCode != 0 || !int.TryParse(text, CultureInfo.InvariantCulture, out var rate) || rate <= 0) throw new InvalidDataException($"{path}: no audio stream ({error.Trim()})");
        return rate;
    }
}
