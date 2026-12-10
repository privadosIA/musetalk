namespace MuseTalk.Core.Audio;

/// <summary>
/// Polyphase sample-rate converter with a Kaiser-windowed sinc, passband to 95 % of the output Nyquist and 100 dB of stopband (the specification of
/// libsoxr's "HQ", which the original reaches through librosa; libsoxr is LGPL and another filter cannot match it to 1e-4, see design D1.2).
/// Zero-phase: the filter's delay is compensated, and the signal is taken as zero outside its ends.
/// </summary>
public static class PolyphaseResampler
{
    public const double Passband = 0.95;
    public const double StopbandDb = 100.0;

    public static float[] Resample(ReadOnlySpan<float> x, int inputRate, int outputRate)
    {
        if (inputRate <= 0 || outputRate <= 0) throw new ArgumentOutOfRangeException(nameof(inputRate), "sample rates must be positive");
        if (inputRate == outputRate) return x.ToArray();

        var g = Gcd(inputRate, outputRate);
        int up = outputRate / g, down = inputRate / g;
        var filter = Design(inputRate, outputRate, up);
        var n = x.Length;
        var outLength = (int)Math.Ceiling((double)n * up / down);
        var result = new float[outLength];
        var h = filter.Taps;
        var half = (h.Length - 1) / 2;
        var xs = x.ToArray(); // the parallel loop cannot capture a span

        Parallel.For(0, outLength, m =>
        {
            var centre = (long)m * down + half;       // position in the upsampled signal, shifted by the delay of the filter
            var j = (int)Math.Min(centre / up, n - 1L); // latest input sample whose tap falls inside the filter
            var tap = (int)(centre - (long)j * up);      // its tap index (phase + k * up for the next ones)
            var acc = 0.0;
            for (; j >= 0 && tap < h.Length; j--, tap += up) acc += h[tap] * xs[j];
            result[m] = (float)acc;
        });
        return result;
    }

    private sealed record Filter(double[] Taps);

    private static readonly Dictionary<(int, int), Filter> Cache = new();

    private static Filter Design(int inputRate, int outputRate, int up)
    {
        lock (Cache)
        {
            if (Cache.TryGetValue((inputRate, outputRate), out var cached)) return cached;
            double fs = (double)inputRate * up;                      // rate of the conceptual upsampled signal
            var nyquistOut = Math.Min(inputRate, outputRate) / 2.0;
            double fPass = Passband * nyquistOut, fStop = nyquistOut;
            var cutoff = 0.5 * (fPass + fStop);

            // Kaiser's formulas (as scipy.signal.kaiserord): beta and the length for the transition width
            var beta = 0.1102 * (StopbandDb - 8.7);
            var width = (fStop - fPass) / (fs / 2);                  // fraction of the Nyquist of the upsampled rate
            var taps = (int)Math.Ceiling((StopbandDb - 7.95) / (2.285 * Math.PI * width)) + 1;
            if (taps % 2 == 0) taps++;
            var half = (taps - 1) / 2;

            var h = new double[taps];
            var i0Beta = BesselI0(beta);
            var wc = 2 * cutoff / fs;                                 // normalised cutoff (1 = the upsampled Nyquist)
            double sum = 0;
            for (var k = 0; k < taps; k++)
            {
                var t = k - half;
                var sinc = t == 0 ? wc : Math.Sin(Math.PI * wc * t) / (Math.PI * t);
                var r = (double)t / half;
                var window = BesselI0(beta * Math.Sqrt(Math.Max(0, 1 - r * r))) / i0Beta;
                h[k] = sinc * window;
                sum += h[k];
            }
            for (var k = 0; k < taps; k++) h[k] *= up / sum;          // unity gain at DC after the zero stuffing

            return Cache[(inputRate, outputRate)] = new Filter(h);
        }
    }

    private static double BesselI0(double x)
    {
        double sum = 1, term = 1, q = x * x / 4;
        for (var k = 1; k < 500; k++)
        {
            term *= q / ((double)k * k);
            sum += term;
            if (term < sum * 1e-17) break;
        }
        return sum;
    }

    private static int Gcd(int a, int b) { while (b != 0) (a, b) = (b, a % b); return a; }
}
