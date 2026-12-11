namespace MuseTalk.Core.Face;

/// <summary>
/// <c>cv2.resize(..., interpolation=cv2.INTER_LANCZOS4)</c> as OpenCV does it on 8-bit images: eight taps around the source position of each output pixel
/// (the kernel is not widened when shrinking, so there is no anti-aliasing), horizontal pass in float, then vertical, edges replicated, rounded to nearest even.
/// MuseTalk crops the face with it, so the crop only matches the original's with the same filter.
/// </summary>
public static class Lanczos4
{
    private const int Taps = 8;
    private const float FloatEpsilon = 1.1920929e-07f;
    private static readonly double S45 = 0.70710678118654752440084436210485;
    private static readonly double[,] Cs = { { 1, 0 }, { -S45, -S45 }, { 0, 1 }, { S45, -S45 }, { -1, 0 }, { S45, S45 }, { 0, -1 }, { -S45, S45 } };

    /// <summary>Resizes the region (x0, y0, width, height) of an RGB24 image (<paramref name="stride"/> pixels per row) to dstWidth x dstHeight.</summary>
    public static byte[] Resize(byte[] image, int stride, int x0, int y0, int width, int height, int dstWidth, int dstHeight)
    {
        var (xFirst, xWeights) = Prepare(width, dstWidth);
        var (yFirst, yWeights) = Prepare(height, dstHeight);

        // horizontal pass, every source row of the region
        var rows = new float[height * dstWidth * 3];
        Parallel.For(0, height, y =>
        {
            var rowStart = ((y0 + y) * stride + x0) * 3;
            for (var dx = 0; dx < dstWidth; dx++)
                for (var c = 0; c < 3; c++)
                {
                    var sum = 0f;
                    for (var k = 0; k < Taps; k++)
                        sum += xWeights[dx * Taps + k] * image[rowStart + Math.Clamp(xFirst[dx] + k, 0, width - 1) * 3 + c];
                    rows[(y * dstWidth + dx) * 3 + c] = sum;
                }
        });

        // vertical pass
        var result = new byte[dstHeight * dstWidth * 3];
        Parallel.For(0, dstHeight, dy =>
        {
            for (var i = 0; i < dstWidth * 3; i++)
            {
                var sum = 0f;
                for (var k = 0; k < Taps; k++) sum += yWeights[dy * Taps + k] * rows[Math.Clamp(yFirst[dy] + k, 0, height - 1) * dstWidth * 3 + i];
                result[dy * dstWidth * 3 + i] = (byte)Math.Clamp((int)Math.Round(sum, MidpointRounding.ToEven), 0, 255);
            }
        });
        return result;
    }

    /// <summary>For each output index: the first of its eight source indices (may fall outside: replicated) and the eight weights.</summary>
    private static (int[] First, float[] Weights) Prepare(int srcSize, int dstSize)
    {
        var scale = (double)srcSize / dstSize;
        var first = new int[dstSize];
        var weights = new float[dstSize * Taps];
        var coefficients = new double[Taps];
        for (var d = 0; d < dstSize; d++)
        {
            var fx = (float)((d + 0.5) * scale - 0.5);
            var sx = (int)Math.Floor(fx);
            fx -= sx;
            first[d] = sx - 3;
            Coefficients(fx, coefficients);
            for (var k = 0; k < Taps; k++) weights[d * Taps + k] = (float)coefficients[k];
        }
        return (first, weights);
    }

    /// <summary>OpenCV's <c>interpolateLanczos4</c>: sinc(x) sinc(x / 4) written with sines and cosines of multiples of pi / 4, normalised to sum 1.</summary>
    private static void Coefficients(double alpha, double[] c)
    {
        if (alpha < FloatEpsilon)
        {
            Array.Clear(c);
            c[3] = 1;
            return;
        }
        var y0 = -(alpha + 3) * Math.PI * 0.25;
        double s0 = Math.Sin(y0), c0 = Math.Cos(y0), sum = 0;
        for (var i = 0; i < Taps; i++)
        {
            var y = -(alpha + 3 - i) * Math.PI * 0.25;
            c[i] = (Cs[i, 0] * s0 + Cs[i, 1] * c0) / (y * y);
            sum += c[i];
        }
        sum = 1 / sum;
        for (var i = 0; i < Taps; i++) c[i] *= sum;
    }
}
