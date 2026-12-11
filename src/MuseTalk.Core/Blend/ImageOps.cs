using MuseTalk.Core.Video;

namespace MuseTalk.Core.Blend;

/// <summary>The two OpenCV operations the original's blend uses, with the same arithmetic: <c>cv2.resize</c> (bilinear) and <c>cv2.GaussianBlur</c>.</summary>
public static class ImageOps
{
    private const int CoefficientBits = 11, CoefficientScale = 1 << CoefficientBits;

    /// <summary>
    /// <c>cv2.resize(image, (width, height))</c> with its default, bilinear, on an 8-bit image with <paramref name="channels"/> channels: 11-bit fixed-point
    /// weights, horizontal pass then vertical, rounded at the end; the edge pixels are replicated.
    /// </summary>
    public static byte[] ResizeBilinear(byte[] src, int srcWidth, int srcHeight, int width, int height, int channels = 3)
    {
        var (xi, xa) = Positions(srcWidth, width);
        var (yi, ya) = Positions(srcHeight, height);
        var rows = new int[srcHeight * width * channels];
        Parallel.For(0, srcHeight, y =>
        {
            for (var x = 0; x < width; x++)
                for (var c = 0; c < channels; c++)
                {
                    var s0 = src[(y * srcWidth + xi[x]) * channels + c];
                    var s1 = src[(y * srcWidth + Math.Min(xi[x] + 1, srcWidth - 1)) * channels + c];
                    rows[(y * width + x) * channels + c] = s0 * xa[2 * x] + s1 * xa[2 * x + 1];
                }
        });
        var result = new byte[height * width * channels];
        Parallel.For(0, height, y =>
        {
            var r0 = yi[y] * width * channels;
            var r1 = Math.Min(yi[y] + 1, srcHeight - 1) * width * channels;
            for (var i = 0; i < width * channels; i++)
            {
                var v = (rows[r0 + i] * (long)ya[2 * y] + rows[r1 + i] * (long)ya[2 * y + 1] + (1 << 21)) >> 22;
                result[y * width * channels + i] = (byte)Math.Clamp(v, 0, 255);
            }
        });
        return result;
    }

    private static (int[] First, int[] Weights) Positions(int srcSize, int dstSize)
    {
        var scale = (double)srcSize / dstSize;
        var first = new int[dstSize];
        var weights = new int[dstSize * 2];
        for (var d = 0; d < dstSize; d++)
        {
            var fx = (float)((d + 0.5) * scale - 0.5);
            var sx = (int)Math.Floor(fx);
            fx -= sx;
            if (sx < 0) { fx = 0; sx = 0; }
            if (sx >= srcSize - 1) { fx = 0; sx = srcSize - 1; }
            first[d] = sx;
            weights[2 * d] = (int)Math.Round((1f - fx) * CoefficientScale, MidpointRounding.ToEven);
            weights[2 * d + 1] = (int)Math.Round(fx * CoefficientScale, MidpointRounding.ToEven);
        }
        return (first, weights);
    }

    /// <summary><c>cv2.GaussianBlur(mask, (k, k), 0)</c> on a one-channel 8-bit image: sigma from the kernel size, reflected (101) borders.</summary>
    public static byte[] GaussianBlur(byte[] image, int width, int height, int kernel)
    {
        if (kernel < 1 || kernel % 2 == 0) throw new ArgumentException("the kernel size must be odd", nameof(kernel));
        var sigma = 0.3 * ((kernel - 1) * 0.5 - 1) + 0.8;
        var radius = kernel / 2;
        var weights = new float[kernel];
        double sum = 0;
        for (var i = 0; i < kernel; i++) { var d = i - radius; weights[i] = (float)Math.Exp(-d * d / (2 * sigma * sigma)); sum += weights[i]; }
        for (var i = 0; i < kernel; i++) weights[i] = (float)(weights[i] / sum);

        var horizontal = new float[width * height];
        Parallel.For(0, height, y =>
        {
            for (var x = 0; x < width; x++)
            {
                float acc = 0;
                for (var k = -radius; k <= radius; k++) acc += weights[k + radius] * image[y * width + Reflect(x + k, width)];
                horizontal[y * width + x] = acc;
            }
        });
        var result = new byte[width * height];
        Parallel.For(0, height, y =>
        {
            for (var x = 0; x < width; x++)
            {
                float acc = 0;
                for (var k = -radius; k <= radius; k++) acc += weights[k + radius] * horizontal[Reflect(y + k, height) * width + x];
                result[y * width + x] = (byte)Math.Clamp((int)Math.Round(acc, MidpointRounding.ToEven), 0, 255);
            }
        });
        return result;
    }

    /// <summary>BORDER_REFLECT_101: gfedcb|abcdefgh|gfedcba, without repeating the edge pixel.</summary>
    private static int Reflect(int i, int size)
    {
        if (size == 1) return 0;
        while ((uint)i >= (uint)size) i = i < 0 ? -i : 2 * (size - 1) - i;
        return i;
    }
}
