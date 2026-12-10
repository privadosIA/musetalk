using MuseTalk.Core.Audio;
using MuseTalk.Tests.Support;

namespace MuseTalk.Tests.Audio;

public class WavReaderTests
{
    private static byte[] Wav(int channels, int rate, params short[] interleaved)
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        var dataBytes = interleaved.Length * 2;
        w.Write("RIFF"u8); w.Write(36 + dataBytes); w.Write("WAVE"u8);
        w.Write("fmt "u8); w.Write(16); w.Write((short)1); w.Write((short)channels); w.Write(rate); w.Write(rate * channels * 2); w.Write((short)(channels * 2)); w.Write((short)16);
        w.Write("data"u8); w.Write(dataBytes);
        foreach (var s in interleaved) w.Write(s);
        return ms.ToArray();
    }

    [Fact]
    public void Reads_mono_pcm16_scaled_to_minus_one_one()
    {
        var clip = WavReader.Read(Wav(1, 16000, 0, 16384, -32768, 32767));
        Assert.Equal(16000, clip.SampleRate);
        Assert.Equal(new[] { 0f, 0.5f, -1f, 32767 / 32768f }, clip.Samples);
    }

    [Fact]
    public void Mixes_stereo_to_mono_by_the_mean()
    {
        var clip = WavReader.Read(Wav(2, 44100, 16384, -16384, 32767, 0));
        Assert.Equal(2, clip.Samples.Length);
        Assert.Equal(0f, clip.Samples[0], 6);
        Assert.Equal(32767 / 65536f, clip.Samples[1], 6);
    }

    [Fact]
    public void Rejects_a_file_that_is_not_wave() =>
        Assert.Throws<InvalidDataException>(() => WavReader.Read(new byte[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, "x.wav"));

    [Fact]
    public void Reads_the_fixture_stem()
    {
        var path = Fixtures.Path("voice.wav");
        if (!File.Exists(path)) return; // the unit tests above do not need it
        var clip = WavReader.Read(path);
        Assert.Equal(44100, clip.SampleRate);
        Assert.Equal(88200, clip.Samples.Length); // 2 s
    }
}
