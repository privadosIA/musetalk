using System.Runtime.InteropServices;
using System.Text.Json;
using MuseTalk.Core.Face;
using MuseTalk.Core.Video;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Face;

public class FaceBoxTests(ITestOutputHelper output)
{
    private const string Detector = "face_detector_full_range.onnx";   // the default detector
    private const string Landmarker = "face_landmarker.onnx";

    // ---------------------------------------------------------------- the rule, without fixtures
    [Fact]
    public void The_box_is_mirrored_around_point_29_up_to_the_chin()
    {
        // y29 = 300 and the chin at 400: the top is 300 - (400 - 300) = 200
        Assert.Equal(new FaceBox(100, 200, 500, 400), FaceBoxRule.FromQuantities(100, 500, 400, 300, 0));
    }

    [Fact]
    public void Bbox_shift_moves_point_29_and_with_it_the_top()
    {
        // +7: y29 = 307, distance to the chin 93, top 307 - 93 = 214; -7: y29 = 293, distance 107, top 186
        Assert.Equal(214, FaceBoxRule.FromQuantities(100, 500, 400, 300, 7)!.Value.Y1);
        Assert.Equal(186, FaceBoxRule.FromQuantities(100, 500, 400, 300, -7)!.Value.Y1);
    }

    [Fact]
    public void The_top_is_never_above_the_image()
    {
        Assert.Equal(0, FaceBoxRule.FromQuantities(100, 500, 400, 150, 0)!.Value.Y1); // 150 - 250 < 0
    }

    [Fact]
    public void A_shift_that_takes_point_29_to_the_chin_or_below_leaves_no_box()
    {
        Assert.Null(FaceBoxRule.FromQuantities(100, 500, 400, 395, 5));  // point 29 on the chin: no height
        Assert.Null(FaceBoxRule.FromQuantities(100, 500, 400, 395, 15)); // below it
    }

    [Theory]
    [InlineData(100, 100, 400, 300)]  // no width
    [InlineData(-3, 500, 400, 300)]   // starts left of the image
    [InlineData(100, 500, 300, 300)]  // no height
    public void A_box_that_is_not_suitable_gives_way_to_the_detectors(int xMin, int xMax, int yMax, int y29)
    {
        Assert.Null(FaceBoxRule.FromQuantities(xMin, xMax, yMax, y29, 0));
        var fallback = new FaceBox(10, 20, 110, 220);
        Assert.Equal(fallback, FaceBoxRule.Resolve(xMin, xMax, yMax, y29, 0, fallback));
        Assert.Null(FaceBoxRule.Resolve(xMin, xMax, yMax, y29, 0, null)); // no face at all
    }

    // ---------------------------------------------------------------- the resize, without fixtures
    [Fact]
    public void Lanczos4_keeps_a_flat_image_flat_and_a_same_size_resize_unchanged()
    {
        var flat = Enumerable.Repeat((byte)77, 40 * 30 * 3).ToArray();
        Assert.All(Lanczos4.Resize(flat, 40, 0, 0, 40, 30, 17, 23), v => Assert.Equal(77, v));

        var random = new Random(1);
        var image = new byte[32 * 32 * 3];
        random.NextBytes(image);
        Assert.Equal(image, Lanczos4.Resize(image, 32, 0, 0, 32, 32, 32, 32));
    }

    [Fact]
    public void Lanczos4_reads_the_region_and_not_the_rest_of_the_image()
    {
        var image = new byte[20 * 20 * 3];
        for (var y = 0; y < 20; y++) for (var x = 0; x < 20; x++) for (var c = 0; c < 3; c++) image[(y * 20 + x) * 3 + c] = (byte)(x is >= 5 and < 15 && y is >= 5 and < 15 ? 200 : 10);
        Assert.All(Lanczos4.Resize(image, 20, 5, 5, 10, 10, 4, 4), v => Assert.Equal(200, v));
    }

    [Fact]
    public void The_crop_is_256_square_and_its_bottom_gets_the_extra_margin_up_to_the_frame()
    {
        // 100 wide, 60 high at the left and 100 high below: a box 0..60 plus 10 px of margin sees 70 rows
        var data = new byte[200 * 200 * 3];
        for (var y = 0; y < 200; y++) for (var x = 0; x < 200; x++) data[(y * 200 + x) * 3] = (byte)(y < 70 ? 255 : 0);
        var frame = new RgbFrame(data, 200, 200);
        var crop = FaceCrop.Extract(frame, new FaceBox(0, 0, 100, 60));
        Assert.Equal((256, 256), (crop.Width, crop.Height));
        Assert.Equal(255, crop.Data[(255 * 256 + 10) * 3]); // the last row still inside the 70 rows
        // at the bottom edge of the frame the margin is cut
        var edge = FaceCrop.Extract(frame, new FaceBox(0, 150, 100, 195));
        Assert.Equal(0, edge.Data[(255 * 256 + 10) * 3]);
    }

    // ---------------------------------------------------------------- the map and the fixtures
    [Fact]
    public void The_vertices_in_code_are_the_ones_the_fit_chose()
    {
        var path = FindUp("tools/landmark_map.json");
        if (path is null) { output.WriteLine("tools/landmark_map.json not found: skipped"); return; }
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        int[] Read(string name) => doc.RootElement.GetProperty("quantities").GetProperty(name).GetProperty("vertices").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        Assert.Equal(Read("x_min"), LandmarkMap.XMin);
        Assert.Equal(Read("x_max"), LandmarkMap.XMax);
        Assert.Equal(Read("y_max"), LandmarkMap.YMax);
        Assert.Equal(Read("y29"), LandmarkMap.Y29);
    }

    [RequiresFixtures("cpu-fp32/landmarks68.npy", "cpu-fp32/boxes_original.npy")]
    public void The_rule_on_the_originals_landmarks_gives_the_originals_boxes_exactly()
    {
        var landmarks = NpyReader.Read(Fixtures.Path("cpu-fp32/landmarks68.npy")); // (50, 68, 2)
        var boxes = NpyReader.Read(Fixtures.Path("cpu-fp32/boxes_original.npy"));  // (50, 4)
        var wrong = new List<int>();
        for (var f = 0; f < landmarks.Shape[0]; f++)
        {
            var (xMin, xMax, yMax, y29) = Quantities(landmarks, f);
            var ours = FaceBoxRule.FromQuantities(xMin, xMax, yMax, y29, 0);
            var original = new FaceBox((int)boxes.Data[f * 4], (int)boxes.Data[f * 4 + 1], (int)boxes.Data[f * 4 + 2], (int)boxes.Data[f * 4 + 3]);
            if (ours != original) wrong.Add(f);
        }
        output.WriteLine($"box rule on the original's 68 points: {landmarks.Shape[0] - wrong.Count}/{landmarks.Shape[0]} boxes equal the original's");
        Assert.Empty(wrong);
    }

    [RequiresFixtures("clip.mp4", "cpu-fp32/boxes_original.npy", "cpu-fp32/frame_indices.npy")]
    public void The_crop_of_the_originals_box_equals_the_originals_crop()
    {
        var boxes = NpyReader.Read(Fixtures.Path("cpu-fp32/boxes_original.npy"));
        var kept = NpyReader.Read(Fixtures.Path("cpu-fp32/frame_indices.npy")).Data.Select(v => (int)v).ToArray();
        var clip = Fixtures.Path("clip.mp4");
        var frames = FfmpegVideo.ReadFrames(clip, FfmpegVideo.Probe(clip)).ToList();

        var worst = 0;
        var psnrWorst = double.MaxValue;
        foreach (var f in kept)
        {
            var box = new FaceBox((int)boxes.Data[f * 4], (int)boxes.Data[f * 4 + 1], (int)boxes.Data[f * 4 + 2], (int)boxes.Data[f * 4 + 3]);
            var ours = FaceCrop.Extract(frames[f], box);
            var path = Fixtures.Path($"cpu-fp32/crops/{f:D8}.png");
            var reference = FfmpegVideo.ReadFrames(path, FfmpegVideo.Probe(path)).First();
            Assert.Equal((256, 256), (reference.Width, reference.Height));
            long squares = 0;
            for (var i = 0; i < ours.Data.Length; i++)
            {
                var d = Math.Abs(ours.Data[i] - reference.Data[i]);
                worst = Math.Max(worst, d);
                squares += d * d;
            }
            psnrWorst = Math.Min(psnrWorst, 10 * Math.Log10(255.0 * 255 / Math.Max(1e-9, squares / (double)ours.Data.Length)));
        }
        output.WriteLine($"crops of {kept.Length} frames against the original's: largest difference {worst} levels, worst PSNR {psnrWorst:F1} dB");
        // The reference crops were made on x86-64. OpenCV itself, run on an arm64 Mac over the same decoded frames, is 48.3 dB from them (ffmpeg's and OpenCV's decodes
        // are bit-identical there, and this port's Lanczos lands at 48.2), so on other architectures the bar is 47 dB: it still catches a wrong box or filter.
        var bar = RuntimeInformation.ProcessArchitecture == Architecture.X64 ? 50 : 47;
        Assert.True(psnrWorst >= bar, $"worst PSNR {psnrWorst:F1} dB (bar {bar} dB on {RuntimeInformation.ProcessArchitecture}), largest difference {worst}");
    }

    [RequiresFixtures("clip.mp4", "cpu-fp32/landmarks68.npy", Models = [Detector, Landmarker])]
    public void Boxes_from_the_replacement_landmarks_against_the_originals_are_reported_per_edge()
    {
        var original = NpyReader.Read(Fixtures.Path("cpu-fp32/landmarks68.npy"));
        var clip = Fixtures.Path("clip.mp4");
        var frames = FfmpegVideo.ReadFrames(clip, FfmpegVideo.Probe(clip)).ToList();
        using var tracker = new FaceTracker(new BlazeFaceDetector(ModelPaths.Path(Detector)), new FaceLandmarker(ModelPaths.Path(Landmarker)));
        var landmarks = frames.Select(f => tracker.Process(f) ?? throw new Xunit.Sdk.XunitException("no face")).ToList();

        foreach (var shift in new[] { -7, 0, 7 })
        {
            var sum = new double[4];
            var max = new double[4];
            for (var f = 0; f < frames.Count; f++)
            {
                var (xMin, xMax, yMax, y29) = Quantities(original, f);
                var want = FaceBoxRule.FromQuantities(xMin, xMax, yMax, y29, shift)!.Value;
                var got = FaceBoxRule.FromLandmarks(landmarks[f], shift)!.Value;
                double[] d = [Math.Abs(got.X1 - want.X1), Math.Abs(got.Y1 - want.Y1), Math.Abs(got.X2 - want.X2), Math.Abs(got.Y2 - want.Y2)];
                for (var e = 0; e < 4; e++) { sum[e] += d[e]; max[e] = Math.Max(max[e], d[e]); }
            }
            var n = frames.Count;
            output.WriteLine($"bbox_shift {shift,2}: left {sum[0] / n:F2} (max {max[0]:F0}), top {sum[1] / n:F2} ({max[1]:F0}), right {sum[2] / n:F2} ({max[2]:F0}), bottom {sum[3] / n:F2} ({max[3]:F0}) px");
            // measure, not gate (design D1.3): a loose sanity bound, the replacement models are judged by the PSNR of task 4.1
            Assert.All(sum, s => Assert.True(s / n < 4.0, $"mean edge difference {s / n:F2} px at bbox_shift {shift}"));
        }
    }

    private static (int XMin, int XMax, int YMax, int Y29) Quantities(NpyArray landmarks68, int frame)
    {
        int xMin = int.MaxValue, xMax = int.MinValue, yMax = int.MinValue;
        for (var p = 0; p < 68; p++)
        {
            var o = (frame * 68 + p) * 2;
            xMin = Math.Min(xMin, (int)landmarks68.Data[o]); xMax = Math.Max(xMax, (int)landmarks68.Data[o]); yMax = Math.Max(yMax, (int)landmarks68.Data[o + 1]);
        }
        return (xMin, xMax, yMax, (int)landmarks68.Data[(frame * 68 + 29) * 2 + 1]);
    }

    private static string? FindUp(string relative)
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, relative);
            if (File.Exists(candidate)) return candidate;
        }
        return null;
    }
}
