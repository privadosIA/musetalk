using MuseTalk.Core.Face;

namespace MuseTalk.Core.Blend;

/// <summary>
/// Where the landmark mask is drawn and how wide it is (fractions of the crop's size). The three defaults were picked on the fixture by a small grid search
/// against the original's masks (mean IoU 0.895 over the kept frames): one face, so they are a starting point, not a measurement of every face.
/// </summary>
public sealed record LandmarkMaskOptions
{
    /// <summary>Half width of the mask around the box's centre column, as a fraction of the crop's size (the original keeps the cheeks out: its cheek mask is 90 px of 512, 0.176, each side of the centre, and it erodes the rest; the fit found 0.175).</summary>
    public double HalfWidth { get; init; } = 0.175;
    /// <summary>How far below the jaw line the mask reaches (the original's segmentation is dilated downwards over the chin).</summary>
    public double ChinExtension { get; init; } = 0.01;
    /// <summary>Mesh vertices around the nostrils that are cut out of the mask (the original removes the nose class).</summary>
    public int[] NoseVertices { get; init; } = [129, 358, 98, 327, 2];
    /// <summary>How far the nose cut-out grows beyond its vertices, as a fraction of the crop's size.</summary>
    public double NosePadding { get; init; } = 0.0;
}

/// <summary>
/// The default mask of the port (design D1.6): drawn from the Face Landmarker's own vertices instead of the original's BiSeNet face parser, which has no licence
/// for use (<c>THIRD_PARTY.md</c>). The region is the lower face inside the jaw line, between the cheeks, without the nostrils; the box, the lower half and the
/// feathering are applied afterwards by <see cref="FaceBlender.Feather"/>, as the original does with its mask.
/// </summary>
public static class LandmarkMask
{
    /// <summary>The jaw line of the mesh from one ear to the other, through the chin (the lower half of MediaPipe's face oval).</summary>
    public static readonly int[] Jaw = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454];

    /// <summary>The region as 0/255 in the crop's coordinates (one byte per pixel, <c>cropBox.Width</c> square).</summary>
    public static byte[] Region(FaceLandmarks landmarks, FaceBox faceBox, FaceBox cropBox, LandmarkMaskOptions? options = null)
    {
        options ??= new LandmarkMaskOptions();
        var size = cropBox.Width;
        var mask = new byte[size * size];

        // the jaw line, closed above by the top of the crop's lower half (anything higher is cut afterwards anyway)
        var shift = options.ChinExtension * size;
        var polygon = new List<(double X, double Y)>();
        foreach (var v in Jaw) polygon.Add((landmarks.X[v] - cropBox.X1, landmarks.Y[v] - cropBox.Y1 + (v is 152 or 148 or 377 or 176 or 149 or 400 ? shift : 0)));
        var top = size * 0.4;
        polygon.Add((polygon[^1].X, top));
        polygon.Add((polygon[0].X, top));
        Fill(mask, size, polygon, 255);

        // between the cheeks: columns around the centre of the box
        var centre = (faceBox.X1 + faceBox.X2) / 2.0 - cropBox.X1;
        var left = (int)Math.Round(centre - options.HalfWidth * size);
        var right = (int)Math.Round(centre + options.HalfWidth * size);
        for (var y = 0; y < size; y++)
            for (var x = 0; x < size; x++)
                if (x < left || x >= right) mask[y * size + x] = 0;

        // the nostrils: the convex hull of their vertices, grown a little, taken out
        var nose = Hull(options.NoseVertices.Select(v => (X: (double)landmarks.X[v] - cropBox.X1, Y: (double)landmarks.Y[v] - cropBox.Y1)).ToList());
        if (options.NosePadding > 0)
        {
            var (cx, cy) = (nose.Average(p => p.X), nose.Average(p => p.Y));
            var pad = options.NosePadding * size;
            nose = nose.Select(p => { var (dx, dy) = (p.X - cx, p.Y - cy); var d = Math.Max(1e-9, Math.Sqrt(dx * dx + dy * dy)); return (p.X + dx / d * pad, p.Y + dy / d * pad); }).ToList();
        }
        Fill(mask, size, nose, 0);
        return mask;
    }

    /// <summary>Fills the inside of a polygon (even-odd rule) at the centres of the pixels.</summary>
    internal static void Fill(byte[] image, int size, IReadOnlyList<(double X, double Y)> polygon, byte value)
    {
        if (polygon.Count < 3) return;
        var crossings = new List<double>();
        for (var y = 0; y < size; y++)
        {
            var yc = y + 0.5;
            crossings.Clear();
            for (var i = 0; i < polygon.Count; i++)
            {
                var (a, b) = (polygon[i], polygon[(i + 1) % polygon.Count]);
                if ((a.Y <= yc && b.Y > yc) || (b.Y <= yc && a.Y > yc))
                    crossings.Add(a.X + (yc - a.Y) / (b.Y - a.Y) * (b.X - a.X));
            }
            crossings.Sort();
            for (var c = 0; c + 1 < crossings.Count; c += 2)
            {
                var x0 = Math.Max(0, (int)Math.Ceiling(crossings[c] - 0.5));
                var x1 = Math.Min(size - 1, (int)Math.Ceiling(crossings[c + 1] - 0.5) - 1);
                for (var x = x0; x <= x1; x++) image[y * size + x] = value;
            }
        }
    }

    /// <summary>Convex hull (Andrew's monotone chain), counter-clockwise.</summary>
    internal static List<(double X, double Y)> Hull(List<(double X, double Y)> points)
    {
        var p = points.OrderBy(q => q.X).ThenBy(q => q.Y).ToList();
        if (p.Count < 3) return p;
        double Cross((double X, double Y) o, (double X, double Y) a, (double X, double Y) b) => (a.X - o.X) * (b.Y - o.Y) - (a.Y - o.Y) * (b.X - o.X);
        var hull = new List<(double X, double Y)>();
        foreach (var q in p) { while (hull.Count >= 2 && Cross(hull[^2], hull[^1], q) <= 0) hull.RemoveAt(hull.Count - 1); hull.Add(q); }
        var lower = hull.Count + 1;
        for (var i = p.Count - 2; i >= 0; i--) { while (hull.Count >= lower && Cross(hull[^2], hull[^1], p[i]) <= 0) hull.RemoveAt(hull.Count - 1); hull.Add(p[i]); }
        hull.RemoveAt(hull.Count - 1);
        return hull;
    }
}
