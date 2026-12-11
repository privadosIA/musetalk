using MuseTalk.Core.Face;
using MuseTalk.Core.Video;

namespace MuseTalk.Core.Blend;

/// <summary>Per-channel mean and standard deviation in CIE Lab.</summary>
public readonly record struct LabStatistics(double MeanL, double MeanA, double MeanB, double StdL, double StdA, double StdB);

/// <summary>
/// Lip colour (design D1.7), the one visible flaw of the study: MuseTalk's lips come out a little off the colour of the clip's. After the blend, the colour
/// statistics of the lips (mean and standard deviation in Lab, per channel) are matched to those of the same lips in the input frame, by a strength between 0
/// (off, the frame as it came) and 1. The statistics are taken on the lip *ring* (outer contour minus inner contour), so an open mouth, with teeth and a dark
/// inside the input does not have, is not pulled towards the closed one; the correction is applied in full inside the outer lip contour and fades out beyond it.
/// The ring of each frame comes from that frame's own landmarks (the output's are the landmarker run on the blended frame).
/// </summary>
public static class LipColor
{
    /// <summary>The outer and inner lip contours of the mesh, each as a closed loop (MediaPipe's FACEMESH_LIPS).</summary>
    public static readonly int[] OuterLip = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
    public static readonly int[] InnerLip = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191];

    /// <summary>The factor between the output's spread of a channel and the input's is kept within these, so a flat ring cannot blow up the contrast.</summary>
    public const double MinScale = 0.75, MaxScale = 1.33;
    private const int MinRingPixels = 30;

    /// <summary>Mean and standard deviation of the lip ring in Lab; <c>null</c> if the ring has almost no pixels (lips out of the frame, or a collapsed contour).</summary>
    public static LabStatistics? RingStatistics(RgbFrame frame, FaceLandmarks landmarks)
    {
        var window = Window(frame, landmarks);
        var ring = Ring(landmarks, window);
        return Statistics(frame, window, ring, out _);
    }

    /// <summary>Returns the output frame with its lips matched to the input's; the output is not modified. Strength 0 returns an exact copy.</summary>
    public static RgbFrame Match(RgbFrame input, FaceLandmarks inputLandmarks, RgbFrame output, FaceLandmarks outputLandmarks, double strength)
    {
        if (strength < 0 || strength > 1) throw new ArgumentOutOfRangeException(nameof(strength), "the strength is between 0 and 1");
        var result = new RgbFrame((byte[])output.Data.Clone(), output.Width, output.Height);
        if (strength == 0) return result;

        var inWindow = Window(input, inputLandmarks);
        var outWindow = Window(output, outputLandmarks);
        if (Statistics(input, inWindow, Ring(inputLandmarks, inWindow), out _) is not { } want) return result;
        if (Statistics(output, outWindow, Ring(outputLandmarks, outWindow), out _) is not { } have) return result;

        double Scale(double wantStd, double haveStd) => Math.Clamp(wantStd / Math.Max(haveStd, 1e-6), MinScale, MaxScale);
        double sl = Scale(want.StdL, have.StdL), sa = Scale(want.StdA, have.StdA), sb = Scale(want.StdB, have.StdB);

        // the correction applies to the whole outer lip region of the output and fades out beyond its edge
        var region = Region(outputLandmarks, outWindow, OuterLip);
        var lipWidth = Math.Abs(outputLandmarks.X[291] - outputLandmarks.X[61]);
        var kernel = Math.Max(3, (int)(0.12 * lipWidth) | 1);
        var feather = ImageOps.GaussianBlur(region, outWindow.Width, outWindow.Height, kernel);
        // full correction inside the lips (the statistics were taken there), fading out beyond their edge
        var weight = new byte[region.Length];
        for (var i = 0; i < weight.Length; i++) weight[i] = Math.Max(region[i], feather[i]);

        for (var y = 0; y < outWindow.Height; y++)
            for (var x = 0; x < outWindow.Width; x++)
            {
                var w = weight[y * outWindow.Width + x] / 255.0 * strength;
                if (w <= 0) continue;
                var o = ((outWindow.Y + y) * output.Width + outWindow.X + x) * 3;
                var (l, a, b) = Lab.FromRgb(output.Data[o], output.Data[o + 1], output.Data[o + 2]);
                var l2 = want.MeanL + (l - have.MeanL) * sl;
                var a2 = want.MeanA + (a - have.MeanA) * sa;
                var b2 = want.MeanB + (b - have.MeanB) * sb;
                var (r, g, bl) = Lab.ToRgb(l + (l2 - l) * w, a + (a2 - a) * w, b + (b2 - b) * w);
                result.Data[o] = r; result.Data[o + 1] = g; result.Data[o + 2] = bl;
            }
        return result;
    }

    private readonly record struct Box(int X, int Y, int Width, int Height);

    /// <summary>The lips' bounding box, grown by half its width each side (room for the feathered edge), inside the frame.</summary>
    private static Box Window(RgbFrame frame, FaceLandmarks l)
    {
        double x0 = double.MaxValue, y0 = double.MaxValue, x1 = double.MinValue, y1 = double.MinValue;
        foreach (var v in OuterLip) { x0 = Math.Min(x0, l.X[v]); x1 = Math.Max(x1, l.X[v]); y0 = Math.Min(y0, l.Y[v]); y1 = Math.Max(y1, l.Y[v]); }
        var pad = (x1 - x0) * 0.5;
        int left = Math.Max(0, (int)Math.Floor(x0 - pad)), top = Math.Max(0, (int)Math.Floor(y0 - pad));
        int right = Math.Min(frame.Width, (int)Math.Ceiling(x1 + pad)), bottom = Math.Min(frame.Height, (int)Math.Ceiling(y1 + pad));
        return new Box(left, top, Math.Max(0, right - left), Math.Max(0, bottom - top));
    }

    private static byte[] Region(FaceLandmarks l, Box window, int[] loop)
    {
        var mask = new byte[window.Width * window.Height];
        if (window.Width == 0 || window.Height == 0) return mask;
        // Fill works on square images: a square canvas of the window's larger side, then cropped by the stride
        var side = Math.Max(window.Width, window.Height);
        var square = new byte[side * side];
        LandmarkMask.Fill(square, side, loop.Select(v => ((double)l.X[v] - window.X, (double)l.Y[v] - window.Y)).ToList(), 255);
        for (var y = 0; y < window.Height; y++) Array.Copy(square, y * side, mask, y * window.Width, window.Width);
        return mask;
    }

    private static byte[] Ring(FaceLandmarks l, Box window)
    {
        var ring = Region(l, window, OuterLip);
        var inner = Region(l, window, InnerLip);
        for (var i = 0; i < ring.Length; i++) if (inner[i] != 0) ring[i] = 0;
        return ring;
    }

    private static LabStatistics? Statistics(RgbFrame frame, Box window, byte[] ring, out int count)
    {
        double sl = 0, sa = 0, sb = 0, ql = 0, qa = 0, qb = 0;
        count = 0;
        for (var y = 0; y < window.Height; y++)
            for (var x = 0; x < window.Width; x++)
            {
                if (ring[y * window.Width + x] == 0) continue;
                var o = ((window.Y + y) * frame.Width + window.X + x) * 3;
                var (l, a, b) = Lab.FromRgb(frame.Data[o], frame.Data[o + 1], frame.Data[o + 2]);
                sl += l; sa += a; sb += b; ql += l * l; qa += a * a; qb += b * b;
                count++;
            }
        if (count < MinRingPixels) return null;
        double ml = sl / count, ma = sa / count, mb = sb / count;
        return new LabStatistics(ml, ma, mb, Math.Sqrt(Math.Max(0, ql / count - ml * ml)), Math.Sqrt(Math.Max(0, qa / count - ma * ma)), Math.Sqrt(Math.Max(0, qb / count - mb * mb)));
    }
}

/// <summary>sRGB (D65) to CIE Lab and back.</summary>
public static class Lab
{
    private const double Xn = 0.95047, Yn = 1.0, Zn = 1.08883;

    public static (double L, double A, double B) FromRgb(byte r, byte g, byte b)
    {
        double R = Linear(r / 255.0), G = Linear(g / 255.0), B = Linear(b / 255.0);
        double x = 0.4124564 * R + 0.3575761 * G + 0.1804375 * B;
        double y = 0.2126729 * R + 0.7151522 * G + 0.0721750 * B;
        double z = 0.0193339 * R + 0.1191920 * G + 0.9503041 * B;
        double fx = F(x / Xn), fy = F(y / Yn), fz = F(z / Zn);
        return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz));
    }

    public static (byte R, byte G, byte B) ToRgb(double l, double a, double b)
    {
        double fy = (l + 16) / 116, fx = fy + a / 500, fz = fy - b / 200;
        double x = Xn * FInverse(fx), y = Yn * FInverse(fy), z = Zn * FInverse(fz);
        double r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
        double g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
        double bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
        return (Byte(Gamma(r)), Byte(Gamma(g)), Byte(Gamma(bl)));
    }

    private static byte Byte(double v) => (byte)Math.Clamp((int)Math.Round(v * 255, MidpointRounding.ToEven), 0, 255);
    private static double Linear(double c) => c <= 0.04045 ? c / 12.92 : Math.Pow((c + 0.055) / 1.055, 2.4);
    private static double Gamma(double c) => c <= 0.0031308 ? 12.92 * c : 1.055 * Math.Pow(Math.Max(c, 0), 1 / 2.4) - 0.055;
    private static double F(double t) => t > 216.0 / 24389 ? Math.Cbrt(t) : (24389.0 / 27 * t + 16) / 116;
    private static double FInverse(double t) => t * t * t > 216.0 / 24389 ? t * t * t : (116 * t - 16) / (24389.0 / 27);
}
