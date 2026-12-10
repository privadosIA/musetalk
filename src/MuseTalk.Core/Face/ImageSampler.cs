using MuseTalk.Core.Video;

namespace MuseTalk.Core.Face;

/// <summary>A rectangle of the image, possibly rotated (radians, clockwise in image coordinates), centre and size in pixels.</summary>
public readonly record struct RotatedRect(double CenterX, double CenterY, double Width, double Height, double Rotation);

/// <summary>Copies a rotated rectangle of an image into a tensor (NHWC, three channels) by bilinear sampling, like MediaPipe's ImageToTensor.</summary>
public static class ImageSampler
{
    /// <summary>
    /// Output pixel (x, y) takes the colour at <c>centre + R(rotation) * ((u - 0.5) * width, (v - 0.5) * height)</c> with <c>u = (x + 0.5) / outWidth</c>;
    /// outside the image the pixel is 0. Values are mapped from [0, 255] to [low, high].
    /// </summary>
    public static float[] Sample(RgbFrame image, RotatedRect rect, int outWidth, int outHeight, float low, float high)
    {
        var result = new float[outWidth * outHeight * 3];
        double cos = Math.Cos(rect.Rotation), sin = Math.Sin(rect.Rotation);
        var scale = (high - low) / 255f;
        var w = image.Width;
        var h = image.Height;
        var data = image.Data;

        Parallel.For(0, outHeight, y =>
        {
            var v = ((y + 0.5) / outHeight - 0.5) * rect.Height;
            for (var x = 0; x < outWidth; x++)
            {
                var u = ((x + 0.5) / outWidth - 0.5) * rect.Width;
                var sx = rect.CenterX + u * cos - v * sin - 0.5; // pixel i covers [i, i + 1): its centre is at i + 0.5
                var sy = rect.CenterY + u * sin + v * cos - 0.5;
                int x0 = (int)Math.Floor(sx), y0 = (int)Math.Floor(sy);
                double fx = sx - x0, fy = sy - y0;
                var o = (y * outWidth + x) * 3;
                for (var c = 0; c < 3; c++)
                {
                    var value = Pixel(data, w, h, x0, y0, c) * (1 - fx) * (1 - fy) + Pixel(data, w, h, x0 + 1, y0, c) * fx * (1 - fy)
                              + Pixel(data, w, h, x0, y0 + 1, c) * (1 - fx) * fy + Pixel(data, w, h, x0 + 1, y0 + 1, c) * fx * fy;
                    result[o + c] = (float)(low + value * scale);
                }
            }
        });
        return result;
    }

    private static double Pixel(byte[] data, int w, int h, int x, int y, int c) =>
        (uint)x < (uint)w && (uint)y < (uint)h ? data[(y * w + x) * 3 + c] : 0;
}
