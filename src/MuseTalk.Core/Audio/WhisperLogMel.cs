namespace MuseTalk.Core.Audio;

/// <summary>
/// The log-mel spectrogram of Whisper, as the Hugging Face <c>WhisperFeatureExtractor</c> (the one MuseTalk uses) computes it:
/// the audio is padded with zeros to 30 s, STFT with a periodic Hann window of 400 samples and a hop of 160 (centred, reflect padding),
/// power spectrum, 80 Slaney mel filters (0 to 8000 Hz), log10 with a floor of 1e-10, the last frame dropped, clamped to 8 below the maximum, then (x + 4) / 4.
/// </summary>
public static class WhisperLogMel
{
    public const int SampleRate = 16000;
    public const int NFft = 400;
    public const int Hop = 160;
    public const int NMels = 80;
    public const int NSamples = 30 * SampleRate;       // 480000
    public const int NFrames = NSamples / Hop;         // 3000
    private const int Bins = NFft / 2 + 1;             // 201

    private static readonly Lazy<double[]> Window = new(() =>
    {
        var w = new double[NFft];
        for (var i = 0; i < NFft; i++) w[i] = 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / NFft); // periodic
        return w;
    });

    private static readonly Lazy<(double[] Cos, double[] Sin)> Dft = new(() =>
    {
        var c = new double[Bins * NFft];
        var s = new double[Bins * NFft];
        for (var k = 0; k < Bins; k++)
            for (var i = 0; i < NFft; i++)
            {
                var a = 2 * Math.PI * ((long)k * i % NFft) / NFft;
                c[k * NFft + i] = Math.Cos(a);
                s[k * NFft + i] = Math.Sin(a);
            }
        return (c, s);
    });

    private static readonly Lazy<double[]> MelFilters = new(BuildMelFilters); // [mel * Bins + bin]

    /// <summary>Returns the 80 x 3000 matrix as one array, row-major by mel bin: the (1, 80, 3000) input of the encoder.</summary>
    public static float[] Compute(ReadOnlySpan<float> audio)
    {
        if (audio.Length > NSamples)
            throw new ArgumentException($"at most {NSamples} samples (30 s) per segment; cut longer audio first", nameof(audio));

        var padded = new double[NSamples]; // zero padding to 30 s
        for (var i = 0; i < audio.Length; i++) padded[i] = audio[i];

        // frames that can be non-zero: the window of frame f starts at f * Hop - NFft / 2
        var realFrames = Math.Min(NFrames, (audio.Length + NFft / 2 + Hop - 1) / Hop + 1);
        var power = new double[NFrames * Bins]; // frames beyond the signal stay 0
        var (cos, sin) = Dft.Value;
        var window = Window.Value;

        Parallel.For(0, realFrames, () => new double[NFft], (f, _, frame) =>
        {
            var start = f * Hop - NFft / 2;
            for (var i = 0; i < NFft; i++) frame[i] = padded[Reflect(start + i)] * window[i];
            for (var k = 0; k < Bins; k++)
            {
                double re = 0, im = 0;
                var row = k * NFft;
                for (var i = 0; i < NFft; i++) { re += frame[i] * cos[row + i]; im -= frame[i] * sin[row + i]; }
                power[f * Bins + k] = re * re + im * im;
            }
            return frame;
        }, _ => { });

        var mel = new double[NMels * NFrames];
        var filters = MelFilters.Value;
        var max = double.NegativeInfinity;
        Parallel.For(0, NMels, m =>
        {
            for (var f = 0; f < NFrames; f++)
            {
                double acc = 0;
                if (f < realFrames)
                    for (var k = 0; k < Bins; k++) acc += filters[m * Bins + k] * power[f * Bins + k];
                mel[m * NFrames + f] = Math.Log10(Math.Max(1e-10, acc));
            }
        });
        foreach (var v in mel) if (v > max) max = v;

        var result = new float[NMels * NFrames];
        var floor = max - 8.0;
        for (var i = 0; i < result.Length; i++) result[i] = (float)((Math.Max(mel[i], floor) + 4.0) / 4.0);
        return result;
    }

    private static int Reflect(int i)
    {
        if (i < 0) i = -i;
        if (i >= NSamples) i = 2 * (NSamples - 1) - i;
        return i;
    }

    private static double HzToMel(double hz) => hz >= 1000.0 ? 15.0 + Math.Log(hz / 1000.0) * (27.0 / Math.Log(6.4)) : 3.0 * hz / 200.0;
    private static double MelToHz(double mel) => mel >= 15.0 ? 1000.0 * Math.Exp(Math.Log(6.4) / 27.0 * (mel - 15.0)) : 200.0 * mel / 3.0;

    /// <summary>transformers.audio_utils.mel_filter_bank(201, 80, 0, 8000, 16000, norm="slaney", mel_scale="slaney"), transposed to [mel, bin].</summary>
    private static double[] BuildMelFilters()
    {
        var points = new double[NMels + 2];
        double melMin = HzToMel(0), melMax = HzToMel(SampleRate / 2.0);
        for (var i = 0; i < points.Length; i++) points[i] = MelToHz(melMin + (melMax - melMin) * i / (points.Length - 1));

        var filters = new double[NMels * Bins];
        for (var m = 0; m < NMels; m++)
        {
            double lo = points[m], mid = points[m + 1], hi = points[m + 2];
            var enorm = 2.0 / (hi - lo);
            for (var k = 0; k < Bins; k++)
            {
                var freq = (SampleRate / 2.0) * k / (Bins - 1);
                var down = -(lo - freq) / (mid - lo);   // = (freq - lo) / (mid - lo)
                var upSlope = (hi - freq) / (hi - mid);
                filters[m * Bins + k] = Math.Max(0, Math.Min(down, upSlope)) * enorm;
            }
        }
        return filters;
    }
}
