using MuseTalk.Core.Audio;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Audio;

public class LogMelTests(ITestOutputHelper output)
{
    [Fact]
    public void Silence_is_one_constant()
    {
        var mel = WhisperLogMel.Compute(new float[16000]);
        Assert.Equal(WhisperLogMel.NMels * WhisperLogMel.NFrames, mel.Length);
        // log10(1e-10) = -10 everywhere, the maximum is -10 too, the floor is -18: (-10 + 4) / 4
        Assert.All(mel, v => Assert.Equal(-1.5f, v, 6));
    }

    [Fact]
    public void A_longer_segment_than_30_seconds_is_refused() =>
        Assert.Throws<ArgumentException>(() => WhisperLogMel.Compute(new float[WhisperLogMel.NSamples + 1]));

    [Fact]
    public void A_tone_lights_up_the_expected_mel_bin()
    {
        var x = new float[32000];
        for (var i = 0; i < x.Length; i++) x[i] = (float)Math.Sin(2 * Math.PI * 1000.0 * i / 16000);
        var mel = WhisperLogMel.Compute(x);
        var frame = 50;
        var best = Enumerable.Range(0, WhisperLogMel.NMels).MaxBy(m => mel[m * WhisperLogMel.NFrames + frame]);
        // 1000 Hz is mel 15 on the Slaney scale; the 80 bins span 0..8000 Hz (mel 0..~45.2), so the bin is about 15 / 45.2 * 81 - 1
        Assert.InRange(best, 24, 28);
    }

    [RequiresFixtures("cpu-fp32/audio16k.npy", "cpu-fp32/mel.npy")]
    public void Parity_on_the_originals_16k_signal()
    {
        var audio = NpyReader.Read(Fixtures.Path("cpu-fp32/audio16k.npy")).Data;
        var reference = NpyReader.Read(Fixtures.Path("cpu-fp32/mel.npy")); // (80, 256): the first 256 frames
        var mel = WhisperLogMel.Compute(audio);

        var ours = new float[reference.Length];
        var frames = reference.Shape[1];
        for (var m = 0; m < WhisperLogMel.NMels; m++)
            Array.Copy(mel, m * WhisperLogMel.NFrames, ours, m * frames, frames);

        var cos = Compare.Cosine(ours, reference.Data);
        var max = Compare.MaxAbs(ours, reference.Data);
        output.WriteLine($"mel parity: cos {cos:F8}, max abs {max:e2}");
        Assert.True(cos >= 0.9999, $"cos {cos}");
        Assert.True(max < 1e-4, $"max abs {max:e2}");
    }
}
