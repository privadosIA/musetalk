using MuseTalk.Core.Audio;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Audio;

public class ResamplerTests(ITestOutputHelper output)
{
    [Fact]
    public void Same_rate_is_a_copy()
    {
        var x = new[] { 0.1f, -0.2f, 0.3f };
        Assert.Equal(x, PolyphaseResampler.Resample(x, 16000, 16000));
    }

    [Theory]
    [InlineData(44100, 16000, 88200, 32000)]
    [InlineData(48000, 16000, 48000, 16000)]
    [InlineData(22050, 16000, 22050, 16000)]
    [InlineData(8000, 16000, 100, 200)]
    public void Output_length_is_the_ceiling_of_the_ratio(int from, int to, int n, int expected) =>
        Assert.Equal(expected, PolyphaseResampler.Resample(new float[n], from, to).Length);

    [Theory]
    [InlineData(44100, 440.0)]
    [InlineData(48000, 1000.0)]
    [InlineData(22050, 3000.0)]
    public void A_sine_below_the_band_keeps_its_amplitude_and_phase(int rate, double hz)
    {
        var n = rate; // 1 s
        var x = new float[n];
        for (var i = 0; i < n; i++) x[i] = (float)(0.5 * Math.Sin(2 * Math.PI * hz * i / rate));
        var y = PolyphaseResampler.Resample(x, rate, 16000);

        double worst = 0; // compare away from the ends (the filter sees zeros outside the signal)
        for (var m = 1600; m < y.Length - 1600; m++)
            worst = Math.Max(worst, Math.Abs(y[m] - 0.5 * Math.Sin(2 * Math.PI * hz * m / 16000)));
        Assert.True(worst < 1e-4, $"worst error {worst:g3}");
    }

    [Fact]
    public void A_sine_above_the_output_nyquist_is_removed()
    {
        const int rate = 48000;
        var x = new float[rate];
        for (var i = 0; i < x.Length; i++) x[i] = (float)Math.Sin(2 * Math.PI * 10000.0 * i / rate); // 10 kHz, over 8 kHz
        var y = PolyphaseResampler.Resample(x, rate, 16000);
        var peak = y.Skip(1600).Take(y.Length - 3200).Max(Math.Abs);
        Assert.True(peak < 1e-4, $"peak {peak:g3} (more than -80 dB)");
    }

    [RequiresFixtures("cpu-fp32/audio16k.npy", "voice.wav")]
    public void Against_the_originals_16k_signal_on_the_fixture()
    {
        var ours = PolyphaseResampler.Resample(WavReader.Read(Fixtures.Path("voice.wav")).Samples, 44100, 16000);
        var reference = NpyReader.Read(Fixtures.Path("cpu-fp32/audio16k.npy")).Data;
        Assert.Equal(reference.Length, ours.Length);

        double err = 0, energy = 0;
        for (var i = 0; i < ours.Length; i++) { err += Math.Pow(ours[i] - reference[i], 2); energy += Math.Pow(reference[i], 2); }
        var rel = Math.Sqrt(err / energy);
        output.WriteLine($"samples {ours.Length}; relative RMS error against libsoxr (via librosa): {rel:e2} ({20 * Math.Log10(rel):F1} dB); max abs {Compare.MaxAbs(ours, reference):e2}");
        Assert.True(rel < 1e-2, $"relative RMS error {rel:e2}");
    }
}
