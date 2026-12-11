using MuseTalk.Core.Video;

namespace MuseTalk.Tests.Support;

public static class Images
{
    /// <summary>A PNG as RGB (decoded by ffmpeg, which the face tests need anyway).</summary>
    public static RgbFrame ReadPng(string path) => FfmpegVideo.ReadFrames(path, FfmpegVideo.Probe(path)).First();

    /// <summary>PSNR in dB between two images of the same size over all channels (infinite when equal).</summary>
    public static double Psnr(RgbFrame a, RgbFrame b)
    {
        if (a.Data.Length != b.Data.Length) throw new ArgumentException("images of different sizes");
        double squares = 0;
        for (var i = 0; i < a.Data.Length; i++) { var d = a.Data[i] - b.Data[i]; squares += d * d; }
        return squares == 0 ? double.PositiveInfinity : 10 * Math.Log10(255.0 * 255 * a.Data.Length / squares);
    }
}
