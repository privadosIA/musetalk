using MuseTalk.Core.Face;
using MuseTalk.Core.Video;

namespace MuseTalk.Core.Blend;

/// <summary>
/// Pastes the generated face back into the frame as MuseTalk 1.5's <c>get_image_blending</c> does: the 256x256 output is resized to the face box
/// (with <see cref="FaceCrop.ExtraMargin"/> below), and composited through a mask that lives in a square crop of 1.5 times the box.
/// </summary>
public static class FaceBlender
{
    public const double Expand = 1.5;
    public const double UpperBoundaryRatio = 0.5;

    /// <summary><c>get_crop_box</c>: the box's centre (integer division), plus and minus <c>int(max(w, h) // 2 * expand)</c>.</summary>
    public static FaceBox CropBox(FaceBox box, double expand = Expand)
    {
        var xc = FloorDiv(box.X1 + box.X2, 2);
        var yc = FloorDiv(box.Y1 + box.Y2, 2);
        var s = (int)(Math.Max(box.Width, box.Height) / 2 * expand);
        return new FaceBox(xc - s, yc - s, xc + s, yc + s);
    }

    /// <summary>The face box the original works with: the box of the rule plus the extra margin below, limited to the frame.</summary>
    public static FaceBox WithMargin(FaceBox box, int frameHeight, int extraMargin = FaceCrop.ExtraMargin) =>
        box with { Y2 = Math.Min(box.Y2 + extraMargin, frameHeight) };

    /// <summary>
    /// The mask the original builds from a segmentation, in the square crop: the region inside the face box only, its lower half only
    /// (<see cref="UpperBoundaryRatio"/>), blurred with a Gaussian of about 5 % of the crop's size. <paramref name="region"/> is 0/255 in crop coordinates.
    /// </summary>
    public static byte[] Feather(byte[] region, FaceBox faceBox, FaceBox cropBox)
    {
        var size = cropBox.Width;
        var clipped = new byte[size * size];
        int fx1 = Math.Max(0, faceBox.X1 - cropBox.X1), fx2 = Math.Min(size, faceBox.X2 - cropBox.X1);
        int fy1 = Math.Max(0, faceBox.Y1 - cropBox.Y1), fy2 = Math.Min(size, faceBox.Y2 - cropBox.Y1);
        var top = Math.Max(fy1, (int)(size * UpperBoundaryRatio));
        for (var y = top; y < fy2; y++)
            for (var x = fx1; x < fx2; x++)
                clipped[y * size + x] = region[y * size + x];
        var kernel = (int)(0.05 * size) / 2 * 2 + 1; // int(0.05 * W // 2 * 2) + 1, W an integer
        return ImageOps.GaussianBlur(clipped, size, size, kernel);
    }

    /// <summary>
    /// <paramref name="generated"/> is the decoder's 256x256 image, <paramref name="mask"/> the feathered mask of the crop box (one byte per pixel).
    /// Returns a new frame; the input is not touched.
    /// </summary>
    public static RgbFrame Blend(RgbFrame frame, RgbFrame generated, FaceBox faceBox, FaceBox cropBox, byte[] mask)
    {
        var size = cropBox.Width;
        if (mask.Length != size * size) throw new ArgumentException($"the mask has {mask.Length} values, the crop box is {size}x{size}", nameof(mask));
        var face = ImageOps.ResizeBilinear(generated.Data, generated.Width, generated.Height, faceBox.Width, faceBox.Height);

        var result = new RgbFrame((byte[])frame.Data.Clone(), frame.Width, frame.Height);
        for (var y = Math.Max(faceBox.Y1, 0); y < Math.Min(faceBox.Y2, frame.Height); y++)
        {
            var cy = y - cropBox.Y1;
            if ((uint)cy >= (uint)size) continue;
            for (var x = Math.Max(faceBox.X1, 0); x < Math.Min(faceBox.X2, frame.Width); x++)
            {
                var cx = x - cropBox.X1;
                if ((uint)cx >= (uint)size) continue;
                int m = mask[cy * size + cx];
                var f = ((y - faceBox.Y1) * faceBox.Width + (x - faceBox.X1)) * 3;
                var o = (y * frame.Width + x) * 3;
                for (var c = 0; c < 3; c++) result.Data[o + c] = Mix(frame.Data[o + c], face[f + c], m);
            }
        }
        return result;
    }

    /// <summary>PIL's paste through a mask: <c>(below * (255 - m) + above * m)</c> divided by 255 with its rounding.</summary>
    private static byte Mix(int below, int above, int m)
    {
        var t = below * (255 - m) + above * m + 128;
        return (byte)(((t >> 8) + t) >> 8);
    }

    private static int FloorDiv(int a, int b) => (int)Math.Floor(a / (double)b);
}
