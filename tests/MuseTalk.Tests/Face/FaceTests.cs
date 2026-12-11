using MuseTalk.Core.Face;
using MuseTalk.Core.Video;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Face;

public class FaceTests(ITestOutputHelper output)
{
    private const string Detector = "face_detector_full_range.onnx";   // the default detector
    private const string ShortDetector = "face_detector.onnx";
    private const string Landmarker = "face_landmarker.onnx";

    // ---------------------------------------------------------------- without models
    [Fact]
    public void The_anchors_are_896_and_start_at_the_first_cell_centre()
    {
        var anchors = BlazeFaceDetector.Anchors;
        Assert.Equal(BlazeFaceDetector.AnchorCount, anchors.Length);
        Assert.Equal((0.03125, 0.03125), anchors[0]); // cell (0,0) of a 16x16 map
        Assert.Equal(anchors[0], anchors[1]);         // two anchors per cell
        Assert.Equal((0.5 / 16 + 1.0 / 16, 0.03125), anchors[2]);
        Assert.Equal(512, Array.FindIndex(anchors, a => a != anchors[0] && a.X == 1 / 16.0 && a.Y == 1 / 16.0) is var i && i >= 0 ? 512 : -1);
        Assert.Equal((0.0625, 0.0625), anchors[512]);  // first cell of the 8x8 maps, 6 anchors per cell
        Assert.Equal(anchors[512], anchors[517]);
        Assert.NotEqual(anchors[512], anchors[518]);
    }

    [Fact]
    public void The_full_range_variant_has_2304_anchors_one_per_cell_of_a_48x48_map()
    {
        var full = BlazeFaceVariant.FullRange;
        Assert.Equal(192, full.InputSize);
        Assert.Equal(2304, full.AnchorCount);
        Assert.Equal((0.5 / 48, 0.5 / 48), full.Anchors[0]);                    // cell (0,0)
        Assert.Equal((1.5 / 48, 0.5 / 48), full.Anchors[1]);                    // the next cell: one anchor per cell, so no repeats
        Assert.Equal((47.5 / 48, 47.5 / 48), full.Anchors[^1]);
        Assert.Equal(2304, full.Anchors.Distinct().Count());
        // the short range one is untouched
        Assert.Equal(896, BlazeFaceVariant.ShortRange.AnchorCount);
        Assert.Equal(BlazeFaceDetector.Anchors, BlazeFaceVariant.ShortRange.Anchors);
    }

    [Fact]
    public void A_model_is_told_apart_by_the_size_of_its_input_and_any_other_is_refused()
    {
        Assert.Same(BlazeFaceVariant.ShortRange, BlazeFaceVariant.ForInputSize(128));
        Assert.Same(BlazeFaceVariant.FullRange, BlazeFaceVariant.ForInputSize(192));
        Assert.Throws<InvalidDataException>(() => BlazeFaceVariant.ForInputSize(256));
    }

    [Fact]
    public void A_full_range_output_decodes_to_the_box_and_keypoints_it_encodes()
    {
        var variant = BlazeFaceVariant.FullRange;
        var regressors = new float[variant.AnchorCount * 16];
        var scores = Enumerable.Repeat(-10f, variant.AnchorCount).ToArray();
        // anchor 1000 is cell (x 40, y 20) of the 48x48 map; it says: centre shifted by (+9.6, -19.2) px of the 192 input, a box of 48x96 px, the eyes 19.2 px either side of the centre
        const int anchor = 1000;
        var (ax, ay) = variant.Anchors[anchor];
        Assert.Equal((40.5 / 48, 20.5 / 48), (ax, ay));
        var o = anchor * 16;
        regressors[o] = 9.6f; regressors[o + 1] = -19.2f; regressors[o + 2] = 48f; regressors[o + 3] = 96f;
        regressors[o + 4] = -19.2f; regressors[o + 6] = 19.2f;                // keypoints 0 and 1: left and right of the centre, same height
        scores[anchor] = 4f;

        // a 384x192 image: the letterbox is a 384 px square centred on it (the longest side is 384, so 1 input pixel is 2 image pixels)
        var square = new RotatedRect(192, 96, 384, 384, 0);
        var faces = BlazeFaceDetector.Decode(regressors, scores, square, variant);

        var face = Assert.Single(faces);
        Assert.Equal(1 / (1 + Math.Exp(-4)), face.Score, 4);
        double cx = 0 + (ax + 9.6 / 192) * 384, cy = -96 + (ay - 19.2 / 192) * 384;   // the square's left is 0 and its top -96
        Assert.Equal(cx - 48, face.XMin, 4);                                            // w = 48/192 = 0.25 of the square: 96 px
        Assert.Equal(cx + 48, face.XMax, 4);
        Assert.Equal(cy - 96, face.YMin, 4);                                            // h = 96/192 = 0.5 of the square: 192 px
        Assert.Equal(cy + 96, face.YMax, 4);
        var keypointsY = -96 + ay * 384;                                                // the keypoints are offsets from the anchor, not from the box centre
        Assert.Equal((ax - 0.1) * 384, face.Keypoints[0].X, 4);
        Assert.Equal((ax + 0.1) * 384, face.Keypoints[1].X, 4);
        Assert.Equal(keypointsY, face.Keypoints[0].Y, 4);
        Assert.Equal(keypointsY, face.Keypoints[1].Y, 4);
    }

    [Fact]
    public void Suppression_merges_overlapping_detections_by_score_and_keeps_separate_ones()
    {
        (double, double)[] Kp(double v) => Enumerable.Repeat((v, v), 6).ToArray();
        var a = new FaceDetection(0, 0, 10, 10, Kp(5), 0.9);
        var b = new FaceDetection(1, 1, 11, 11, Kp(6), 0.3);
        var far = new FaceDetection(50, 50, 60, 60, Kp(55), 0.8);
        var kept = BlazeFaceDetector.WeightedNms([b, far, a]);
        Assert.Equal(2, kept.Count);
        Assert.Equal(0.9, kept[0].Score);                                   // the best score is kept
        Assert.Equal((0 * 0.9 + 1 * 0.3) / 1.2, kept[0].XMin, 9);           // the box is the weighted mean
        Assert.Equal((5 * 0.9 + 6 * 0.3) / 1.2, kept[0].Keypoints[0].X, 9);
        Assert.Equal(50, kept[1].XMin, 9);
    }

    [Fact]
    public void The_region_of_a_detection_is_squared_scaled_and_rotated_by_the_eye_line()
    {
        (double, double)[] Kp(double x0, double y0, double x1, double y1) => [(x0, y0), (x1, y1), (0, 0), (0, 0), (0, 0), (0, 0)];
        var level = FaceLandmarker.RoiFromDetection(new FaceDetection(100, 200, 180, 300, Kp(120, 230, 160, 230), 1));
        Assert.Equal((140, 250), (level.CenterX, level.CenterY));
        Assert.Equal(100 * 1.5, level.Width, 9);   // the longest side, times 1.5
        Assert.Equal(level.Width, level.Height, 9);
        Assert.Equal(0, level.Rotation, 9);

        var tilted = FaceLandmarker.RoiFromDetection(new FaceDetection(100, 200, 180, 300, Kp(120, 230, 160, 270), 1));
        Assert.Equal(Math.PI / 4, tilted.Rotation, 9); // the second eye is lower: clockwise 45 degrees
    }

    [Fact]
    public void Sampling_a_rotated_rectangle_follows_the_rotation()
    {
        // an image with a bright vertical bar at x = 56..63 (wide enough for the samples, 5 pixels apart); a region rotated 90 degrees clockwise sees it as a horizontal bar
        var frame = new RgbFrame(new byte[100 * 100 * 3], 100, 100);
        for (var y = 0; y < 100; y++) for (var x = 56; x < 64; x++) for (var c = 0; c < 3; c++) frame.Data[(y * 100 + x) * 3 + c] = 255;
        var straight = ImageSampler.Sample(frame, new RotatedRect(50, 50, 100, 100, 0), 20, 20, 0, 1);
        var turned = ImageSampler.Sample(frame, new RotatedRect(50, 50, 100, 100, Math.PI / 2), 20, 20, 0, 1);
        // output column c looks at source x = (c + 0.5) * 5: the bar falls on columns 11 (57.5) and 12 (62.5)
        var column = Enumerable.Range(0, 20).MaxBy(c => straight[(10 * 20 + c) * 3]);
        Assert.InRange(column, 11, 12);
        // the grid turned 90 degrees clockwise: output-right looks at image-down and output-down at image-left, so source x = 50 - v: the bar at x = 56..63
        // is seen above the centre, on the output rows 7 (v = -12.5) and 8 (v = -7.5)
        var row = Enumerable.Range(0, 20).MaxBy(r => turned[(r * 20 + 10) * 3]);
        Assert.InRange(row, 7, 8);
        Assert.True(straight[(10 * 20 + 3) * 3] < 0.1f && turned[(15 * 20 + 10) * 3] < 0.1f);
    }

    // ---------------------------------------------------------------- with the models and the fixtures
    private static List<RgbFrame> Frames(string clip)
    {
        var path = Fixtures.Path(clip);
        return FfmpegVideo.ReadFrames(path, FfmpegVideo.Probe(path)).ToList();
    }

    [RequiresFixtures("clip.mp4", "landmarks478.npy", Models = [Detector, Landmarker])]
    public void Landmarks_against_MediaPipes_own_on_the_fixture() => LandmarksAgainstMediaPipe(Detector);

    [RequiresFixtures("clip.mp4", "landmarks478.npy", Models = [ShortDetector, Landmarker])]
    public void Landmarks_against_MediaPipes_own_on_the_fixture_with_the_short_range_detector() => LandmarksAgainstMediaPipe(ShortDetector);

    private void LandmarksAgainstMediaPipe(string detector)
    {
        var reference = NpyReader.Read(Fixtures.Path("landmarks478.npy")); // (50, 478, 3): x, y, z in pixels
        var frames = Frames("clip.mp4");
        Assert.Equal(reference.Shape[0], frames.Count);

        using var tracker = new FaceTracker(new BlazeFaceDetector(ModelPaths.Path(detector)), new FaceLandmarker(ModelPaths.Path(Landmarker)));
        var errors = new double[frames.Count * FaceLandmarks.Count];
        var worstFrame = 0.0;
        for (var f = 0; f < frames.Count; f++)
        {
            var l = tracker.Process(frames[f]) ?? throw new Xunit.Sdk.XunitException($"frame {f}: no face");
            var frameWorst = 0.0;
            for (var i = 0; i < FaceLandmarks.Count; i++)
            {
                var o = (f * FaceLandmarks.Count + i) * 3;
                var e = Math.Sqrt(Math.Pow(l.X[i] - reference.Data[o], 2) + Math.Pow(l.Y[i] - reference.Data[o + 1], 2));
                errors[f * FaceLandmarks.Count + i] = e;
                frameWorst = Math.Max(frameWorst, e);
            }
            worstFrame = Math.Max(worstFrame, frameWorst);
        }
        Array.Sort(errors);
        output.WriteLine($"landmarks against MediaPipe (VIDEO mode), {detector}, {frames.Count} frames x 478 points: mean {errors.Average():F3} px, median {errors[errors.Length / 2]:F3}, " +
                         $"p99 {errors[(int)(errors.Length * 0.99)]:F3}, max {errors[^1]:F3}; detector runs {tracker.Detections}");
        Assert.True(errors.Average() < 2.0, $"mean error {errors.Average():F3} px");
    }

    [RequiresFixtures("clip.mp4", Models = [Detector, ShortDetector])]
    public void The_full_range_detector_finds_the_fixtures_face_where_the_short_range_one_does()
    {
        var frames = Frames("clip.mp4");
        using var full = new BlazeFaceDetector(ModelPaths.Path(Detector));
        using var shortRange = new BlazeFaceDetector(ModelPaths.Path(ShortDetector));
        Assert.Same(BlazeFaceVariant.FullRange, full.Variant);
        Assert.Same(BlazeFaceVariant.ShortRange, shortRange.Variant);
        var worst = 1.0;
        var checkedFrames = 0;
        for (var f = 0; f < frames.Count; f += 5)
        {
            var a = full.Detect(frames[f]);
            var b = shortRange.Detect(frames[f]);
            Assert.NotEmpty(a);
            Assert.NotEmpty(b);
            var iou = Iou(a[0], b[0]);
            worst = Math.Min(worst, iou);
            checkedFrames++;
        }
        output.WriteLine($"full range against short range on the fixture, {checkedFrames} frames: lowest IoU of the best boxes {worst:F3}");
        Assert.True(worst >= 0.7, $"lowest IoU {worst:F3}");
    }

    private static double Iou(FaceDetection a, FaceDetection b)
    {
        var w = Math.Min(a.XMax, b.XMax) - Math.Max(a.XMin, b.XMin);
        var h = Math.Min(a.YMax, b.YMax) - Math.Max(a.YMin, b.YMin);
        if (w <= 0 || h <= 0) return 0;
        var inter = w * h;
        return inter / ((a.XMax - a.XMin) * (a.YMax - a.YMin) + (b.XMax - b.XMin) * (b.YMax - b.YMin) - inter);
    }

    [RequiresFixtures("clip.mp4", Models = [Detector, Landmarker])]
    public void Landmarks_follow_the_face_when_the_image_is_rotated()
    {
        // The same frame turned 25 degrees: its landmarks must be the original ones turned by the same angle (this checks the sign of the alignment
        // on a tilted face, which the nearly frontal fixture cannot).
        var frame = Frames("clip.mp4")[25];
        const double angle = 25 * Math.PI / 180;
        var turned = Rotate(frame, angle);

        using var a = new FaceTracker(new BlazeFaceDetector(ModelPaths.Path(Detector)), new FaceLandmarker(ModelPaths.Path(Landmarker)));
        using var b = new FaceTracker(new BlazeFaceDetector(ModelPaths.Path(Detector)), new FaceLandmarker(ModelPaths.Path(Landmarker)));
        var l0 = a.Process(frame)!;
        var l1 = b.Process(turned)!;
        double cx = frame.Width / 2.0, cy = frame.Height / 2.0, cos = Math.Cos(angle), sin = Math.Sin(angle);
        var total = 0.0;
        var worst = 0.0;
        for (var i = 0; i < FaceLandmarks.Count; i++)
        {
            double dx = l0.X[i] - cx, dy = l0.Y[i] - cy;
            double ex = cx + dx * cos - dy * sin, ey = cy + dx * sin + dy * cos;
            var e = Math.Sqrt(Math.Pow(l1.X[i] - ex, 2) + Math.Pow(l1.Y[i] - ey, 2));
            total += e; worst = Math.Max(worst, e);
        }
        output.WriteLine($"rotated by 25 degrees: mean error {total / FaceLandmarks.Count:F2} px, max {worst:F2} px; roi rotation {l1.Roi.Rotation * 180 / Math.PI:F1} degrees");
        Assert.True(total / FaceLandmarks.Count < 4.0, $"mean error {total / FaceLandmarks.Count:F2} px");
    }

    /// <summary>The frame turned clockwise by <paramref name="angle"/> around its centre (zero outside).</summary>
    private static RgbFrame Rotate(RgbFrame frame, double angle)
    {
        // sampling the source with the inverse rotation: a region the size of the image, rotated by -angle, gives the image turned by +angle
        var data = ImageSampler.Sample(frame, new RotatedRect(frame.Width / 2.0, frame.Height / 2.0, frame.Width, frame.Height, -angle), frame.Width, frame.Height, 0f, 255f);
        return new RgbFrame(data.Select(v => (byte)Math.Clamp(Math.Round(v), 0, 255)).ToArray(), frame.Width, frame.Height);
    }
}
