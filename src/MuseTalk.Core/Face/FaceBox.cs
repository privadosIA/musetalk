using MuseTalk.Core.Video;

namespace MuseTalk.Core.Face;

/// <summary>A box in image pixels: left, top, right, bottom (right and bottom excluded, as a numpy slice).</summary>
public readonly record struct FaceBox(int X1, int Y1, int X2, int Y2)
{
    public int Width => X2 - X1;
    public int Height => Y2 - Y1;

    /// <summary>A detector's box, truncated to pixels as MuseTalk's own fallback box is.</summary>
    public static FaceBox From(FaceDetection d) => new((int)d.XMin, (int)d.YMin, (int)d.XMax, (int)d.YMax);
}

/// <summary>
/// The box rule of MuseTalk 1.5 (<c>get_landmark_and_bbox</c> of the pinned commit, <c>third_party/REVISION</c>), ported unchanged. Of the 68 DWPose face
/// points it uses four quantities only: min x, max x, max y and point 29 (with <c>bbox_shift</c> added to its y). The caller supplies them, from the
/// original's points (tests) or from <see cref="LandmarkMap"/> (the port).
/// </summary>
public static class FaceBoxRule
{
    /// <summary>
    /// The landmark box, or <c>null</c> when it is not suitable (empty, or starting left of the image): the original then uses its detector's box instead.
    /// <paramref name="yMax"/> is the largest y of all the points. (The original edits point 29 in place, so a shift past the chin also moves the chin;
    /// either way the box then has no height and is not suitable, so the port does not copy that.)
    /// </summary>
    public static FaceBox? FromQuantities(int xMin, int xMax, int yMax, int y29, int bboxShift)
    {
        var shifted = y29 + bboxShift;
        var halfFaceDistance = yMax - shifted;
        var upper = Math.Max(0, shifted - halfFaceDistance);
        var box = new FaceBox(xMin, upper, xMax, yMax);
        return box.Height <= 0 || box.Width <= 0 || box.X1 < 0 ? null : box;
    }

    /// <summary>The landmark box if suitable, else the detector's; <c>null</c> when there is neither (no face: the frame is left as it is).</summary>
    public static FaceBox? Resolve(int xMin, int xMax, int yMax, int y29, int bboxShift, FaceBox? detectorBox) =>
        FromQuantities(xMin, xMax, yMax, y29, bboxShift) ?? detectorBox;

    /// <summary>The box of a frame from the 478 landmarks of the replacement model (design D1.3).</summary>
    public static FaceBox? FromLandmarks(FaceLandmarks landmarks, int bboxShift, FaceBox? detectorBox = null)
    {
        var (xMin, xMax, yMax, y29) = LandmarkMap.Quantities(landmarks);
        return Resolve(xMin, xMax, yMax, y29, bboxShift, detectorBox);
    }
}

/// <summary>
/// Which mesh vertices stand for the four quantities of the box rule. Fitted on data by <c>tools/fit_landmark_map.py</c> against the original's DWPose
/// points on the fixture (<c>tools/landmark_map.json</c>; a test keeps the two equal), not written from memory.
/// </summary>
public static class LandmarkMap
{
    public static readonly int[] XMin = [227];
    public static readonly int[] XMax = [356];
    public static readonly int[] YMax = [148];
    public static readonly int[] Y29 = [450, 355];

    /// <summary>The four values in whole pixels (the original truncates its float points to int32; the fit was made against those).</summary>
    public static (int XMin, int XMax, int YMax, int Y29) Quantities(FaceLandmarks l) =>
        (Pixel(l.X, XMin), Pixel(l.X, XMax), Pixel(l.Y, YMax), Pixel(l.Y, Y29));

    private static int Pixel(float[] axis, int[] vertices) => (int)Math.Round(vertices.Average(v => (double)axis[v]), MidpointRounding.AwayFromZero);
}

/// <summary>The face crop of MuseTalk 1.5: the box (plus <see cref="ExtraMargin"/> below), resized to 256x256 without keeping the aspect ratio.</summary>
public static class FaceCrop
{
    public const int Size = 256;
    /// <summary>Added to the bottom of the box in version 1.5 (<c>extra_margin</c> of <c>inference.py</c>), limited to the frame's height.</summary>
    public const int ExtraMargin = 10;

    public static RgbFrame Extract(RgbFrame frame, FaceBox box, int extraMargin = ExtraMargin)
    {
        var y2 = Math.Min(box.Y2 + extraMargin, frame.Height);
        // numpy slicing clamps to the image
        int x1 = Math.Clamp(box.X1, 0, frame.Width), x2 = Math.Clamp(box.X2, 0, frame.Width), y1 = Math.Clamp(box.Y1, 0, frame.Height);
        if (x2 <= x1 || y2 <= y1) throw new ArgumentException($"the box {box} leaves nothing of a {frame.Width}x{frame.Height} frame");
        var data = Lanczos4.Resize(frame.Data, frame.Width, x1, y1, x2 - x1, y2 - y1, Size, Size);
        return new RgbFrame(data, Size, Size);
    }
}
